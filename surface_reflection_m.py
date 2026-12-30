import numpy as np

def surface_reflection_m(m, isrf, brdf, mug, wg, ng1, nmu, azg, waz, nga):

    '''
    Computes the m-th Fourier moment of the surface reflection operator for a set
    of incident Gaussian zeniths (nodes) and a set of reflected zeniths.

    Parameters
    ----------
        m : integer
            zero-based Fourier order

        isrf : integer
            surface model index, isrf > 0: 1 - Lambertian, 2 - RTLS, 3 - Ocean
        
        brdf : float [nmu, ng1, nga]
            BRDF values
        
        mug, wg : float [ng1]
            positive (downward) Gaussian zeniths and corresponding weights
            
        ng1 : integer
            number of Gaussian nodes in hemisphere
            
        nmu : integer
            number of upward zeniths
        
        azg, waz : float [nga]
            Gaussian azimuths (0 to 2*pi, in radians) and corresponding weights
            
        nga : integer
            number of Gaussian azimuths (order of integration)

    Returns
    -------
        srefm : float [nmu, ng1]
            weighted m-th Fourier moment of the BRDF between Gaussian incident
            and reflected zenith cosines.
            
    Note
    ----
        1) Calling program makes sure isrf > 0.
        2) Specific mui --> mur pairs are defined by 'brdf' on input.
        3) This function calculates the surface reflection matrix, Rs.
           See [1], specifically Eq.(37), for relevant code snippets.
        4) For m > 0, the factor of 2.0 in 2.0/two_pi is preserved on purpose. 

    Reference
    ---------
        1. Korkin S, and Lyapustin A, JQSRT, 309: 108663, 2023
           https://doi.org/10.1016/j.jqsrt.2023.108663
    '''
    
    srefm = np.zeros((nmu, ng1))
    two_pi = 2.0 * np.pi

    if m > 0:
        for imu in range(nmu):
            for ig in range(ng1):
                srefm[imu, ig] = ( 2.0 * mug[ig] * wg[ig] * 
                                  np.dot(waz, brdf[imu, ig, :] * 
                                         np.cos(m * azg)) / two_pi )
    else:
        if isrf > 1:
            for imu in range(nmu):
                for ig in range(ng1):
                    srefm[imu, ig] = ( 2.0 * mug[ig] * wg[ig] * 
                                      np.dot(waz, brdf[imu, ig, :]) / two_pi )
        else: # isrf == 1
            srfa = brdf[0, 0, 0] # other values are the same
            for imu in range(nmu):
                srefm[imu, :] = 2.0 * srfa * mug * wg
            # note: srefm[:] = 2.0 * srfa * mug * wg -- avoids the imu-loop
        
        # end: if isrf == 1 else isrf > 1

    return srefm
# LOC: 18
#-EOF-