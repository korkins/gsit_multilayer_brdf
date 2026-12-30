import numpy as np
from scipy import special as sp # erfc(x)

def surface_waves(wspd, mui, mur, azr, naz):
    '''
    Computes the shadowing (scaling) factor for a wind-roughened surface.

    Parameters
    ----------
        wspd : float
            wind speed at 10 meters above the surface (m/s)

        mui : float
            cosine of solar zenith angle; mui > 0 (downward)

        mur : float
            cosine of viewing zenith angle; mur < 0 (upward)

        azr : float [naz]
            relative azimuth angle (rad); glint direction: azr = 0

        naz : integer
            number of relative azimuth angles

    Returns
    -------
        shadowf : float [naz]
            shadowing factor for a wind-roughened surface

    Notes
    -----
        1. Different authors [1-6] use different expressions for the squared
           slope parameter 'sigma2'. Two commonly used forms are:

            sigma2 = 5.12e-3 * wspd + 3.0e-3  <--  used in the current fucntion 
            sigma2 = 5.34e-3 * wspd
        
        2. The function does not check whether mui and mur are simultaneously
           close to zero (see mu_sum below).

    References
    ----------
        1. Cox C, Munk W, JOSA (1954), 44: 838-850
               https://doi.org/10.1364/JOSA.44.000838
        2. Nakajima T, Tanaka M, JQSRT (1983), 29: 521-537
               https://doi.org/10.1016/0022-4073(83)90129-2
        3. Gordon HR, Wang M, Appl.Opt. (1992), 31: 4247-4260
               https://doi.org/10.1364/AO.31.004247
        4. Mishchenko MI, Travis LD, JGR (1997), 102: 16989-17013
               https://doi.org/10.1029/96JD02425
        5. Lyapustin AI, Appl.Opt. (2005), 44: 7764-7772
               https://doi.org/10.1364/AO.44.007764
        6. Ota et al., JQSRT (2010), 111: 878-894
               https://doi.org/10.1016/j.jqsrt.2009.11.021
    '''

    nadir = 1.0e-8
    sqrpi = np.sqrt(np.pi)
    
    # slope distribution
    sigma2 = 5.12e-3 * wspd + 3.0e-3
    sigma = np.sqrt(sigma2)

    mup = -mur
    caz = np.cos(azr)
    
    smui = np.sqrt(1.0 - mui**2)
    if smui < nadir:
        fi = 0.0
    else:
        x = mui / smui / sigma
        fi = np.exp(-x**2) / (sqrpi * x)
        fi = 0.5 * (fi - sp.erfc(x))
    # end if smui < nadir

    smur = np.sqrt(1.0 - mup**2)
    if smur < nadir:
        fr = 0.0
    else:
        x = mup / smur / sigma
        fr = np.exp(-x**2) / (sqrpi * x)
        fr = 0.5 * (fr - sp.erfc(x))
    # end if smur < nadir

    c2inc = mui * mup - smui * smur * caz
    mu_sum = mui + mup
    a = (1.0 + c2inc) / mu_sum**2
    p = (a**2) * np.exp((1.0 - 2.0 * a) / sigma2) / (mup * sigma2)
    
    shadowf = p / mui / (1.0 + fi + fr)

    return shadowf
# LOC: 29
#-EOF-
