import numpy as np
from polynomial_legendre import polynomial_legendre
from polynomial_schmidt_m import polynomial_schmidt_m

def source_integrate_up_m(m, mu, Ig05, mug, wg, ng2, dtau, mask,
                                 nlr, nlv, ssa, xk, nlro, nk,
                                 Igboa, isrf, wsrfm_gu):
    '''
    Computes the m-th Fourier moment of the 2+ scattering intensity, I2m, at a
    user-defined upward direction mu < 0 and at all atmospheric levels using
    integration of the source function technique.

    Parameters
    ----------
        m : integer
            zero-based Fourier moment: m = 0, 1, ... nm-1

        mu : float
            cos(upward view zenith angle) < 0

        Ig05 : float [nlr, ng2]
            m-th Fourier moment for total scattering intensity at the Gaussian
            nodes, averaged at the middle of a layer ilr (hence 05)

        mug, wg : float [ng2]
            Gaussian nodes, mug, and weights, wg, in the entire sphere;
            upward directions, mug[0:ng1] < 0, come first; ng1 = ng2 / 2

        ng2 : integer
            total number of Gaussian nodes (order of Gaussian quadrature)

        dtau : float [nlr]
            optical thickness of layer elements

        mask : integer [nlr]
            optical layer index: ilro = mask[ilr]

        nlr, nlv : integer
            number of layer elements and their levels (boundaries); nlv = nlr + 1

        ssa : float [nlro]
            single scattering albedo in optical layers

        xk : float [nlro, nk]
            phase function expansion moments in optical layers; (2k+1) included

        nlro : integer
            number of optical layers; nlro <= nlr

        nk : integer
            number of expansion moments used to compute I2m

        Igboa : float [ng1]
            m-th Fourier moment of the total downward intensity at BOA and
            at the Gaussian nodes, mug[ng1:ng2] > 0

        isrf : integer
            surface model index: 0 - black, 1 - Lambertian, 2 - RTLS, 3 - Ocean
            
        wsrfm_gu : float [ng2 // 2]
            weighted m-th Fourier moment of BRDF from 'mug' to 'mu'

    Returns
    -------
        I2up : float [nlv]
            m-th Fourier moment for multiple (2+) scattering solution at all
            levels and one user-defined zenith direction

    Notes
    -----
        1. Single scattering and direct sunbeam bouncing are dropped here
        2. Not yet scaled by 1/4pi for TOA irradiance (flux) Fo = 1

    References
    ----------
        1. https://doi.org/10.1016/j.cpc.2021.108198
    '''

    I2up = np.zeros(nlv)

    pk = np.zeros((ng2, nk))    # Legendre or Schmidt polynomials
    wpij = np.zeros((nlro, ng2)) # weighted m-th moment of phase function pm(mu, mug)

    # Precompute Legendre Pk(x) or Schmidt Qkm(x) polynomials, depending on m
    if m == 0:
        pku = polynomial_legendre(mu, nk - 1) # mu < 0
        for ig in range(ng2):
            pk[ig, :] = polynomial_legendre(mug[ig], nk - 1)
    else:
        pku = polynomial_schmidt_m(m, mu, nk - 1)
        for ig in range(ng2):
            pk[ig, :] = polynomial_schmidt_m(m, mug[ig], nk - 1)
    # end: if m = 0

    # Precompute the weighted m-th Fourier moment of the phase function for
    # the user direction mu, all Gaussian directions mug, and in all optical layers
    for ilro in range(nlro):
        xmom = xk[ilro, :]
        for ig in range(ng2):
            wpij[ilro, ig] = wg[ig] * np.dot(xmom, pku * pk[ig, :])
    # end: for ilro

    if (isrf == 1 and m == 0) or isrf > 1:
        I2up[nlv - 1] = np.dot(wsrfm_gu, Igboa)

    for ilv in range(nlv - 2, -1, -1):
        ilr = ilv                  # layer element index (for readability)
        ilro = mask[ilr]

        J = 0.5 * ssa[ilro] * np.dot(wpij[ilro, :], Ig05[ilr])

        Tup = np.exp(dtau[ilr] / mu) # mu < 0: up     
        I2up[ilv] = I2up[ilv + 1] * Tup + J * (1.0 - Tup)
    # end: for ilv up

    return I2up
# LOC: 30
#-EOF-