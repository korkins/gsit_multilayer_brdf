import numpy as np

def surface_brdf_m(m, isrf, brdf, nmu, azg, waz, nga):

    '''
    Computes the m-th Fourier moment of the surface model, simulating reflection
    from one incident zenith angle into a set of reflected zenith angles.
    
    Parameters
    ----------
        m : integer
            zero-based Fourier order

        isrf : integer
            surface model index, isrf > 0: 1 - Lambertian, 2 - RTLS, 3 - Ocean
        
        brdf : float [nmu, nga]
            BRDF values
            
        nmu : integer
            number of reflection (upward) zeniths
        
        azg, waz : float [nga]
            Gaussian nodes (0 : 2*pi) and weights over azimuth (in radians)
            
        nga : integer
            number of Gaussian azimuth nodes (order of integration)

    Returns
    -------
        brdfm : float [nmu]
            m-th Fourier moment of the BRDF for one 'mui' and multiple 'mur'

    Note
    ----
        1) Specific mui --> mur pairs are defined by 'brdf' on input
        2) Lambertian surface (isrf = 1) is included for consistency
        3) If Lambertian is dropped, 'isrf' becomes unnecessary on input
        4) The caller checks for isrf > 0; the function does not check it
    '''
    
    brdfm = np.zeros(nmu)
    two_pi = 2.0 * np.pi
    
    if m > 0:
        for imu in range(nmu):
            brdfm[imu] = np.dot(waz, brdf[imu, :] * np.cos(m * azg)) / two_pi

    else:
        if isrf > 1:
            for imu in range(nmu):
                brdfm[imu] = np.dot(waz, brdf[imu, :]) / two_pi

        else: # isrf == 1
            srfa = brdf[0, 0] # other values are the same
            brdfm[:] = srfa
        # end if isrf == 1
    # end if m > 0

    return brdfm
# LOC: 15
#-EOF-