import numpy as np

def surface_contribution(tau, nlr, brdf, mu0, mu, nmu, naz):  

    '''
    Computes the direct contribution of the surface-reflected solar beam at all
    atmospheric levels and upward directions.

    Parameters
    ----------
        tau : float [nlr]
            optical thickness of atmospheric layers

        nlr : integer
            number of atmospheric layers

        brdf : float [nmu, naz]
            surface BRDF for solar incidence and specified upward directions

        mu0 : float
            cosine of solar zenith angle; mu0 > 0

        mu : float [nmu]
            cosines of upward zenith angles; mu < 0

        nmu : integer
            number of upward directions

        naz : integer
            number of relative azimuths

    Returns
    -------
        Isrf : float [nlr+1, nmu, naz]
            direct surface contribution at all levels and upward directions

    Note
    ----
        1) TOA solar irradiance: Fo = 1.0
        2) BRDF values correspond to the specified incident and reflected directions
    '''
    
    nlv = nlr + 1
    tau0 = np.sum(tau)
    Tsun = np.exp(-tau0 / mu0)
    
    Isrf = np.zeros((nlv, nmu, naz))
    
    Isrf[nlv - 1, :, :] = brdf * mu0 * Tsun / np.pi
    for ilv in range(nlv - 2, -1, -1):
        ilr = ilv
        taui = tau[ilr]
        Tup = np.exp(taui / mu)

        for imu in range(nmu):
            Isrf[ilv, imu, :] = Isrf[ilv + 1, imu, :] * Tup[imu]

    return Isrf
# LOC: 14
#-EOF-