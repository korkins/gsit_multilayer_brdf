import numpy as np

from surface_brdf import surface_brdf
from surface_brdf_m import surface_brdf_m
from split_optical_tau import split_optical_tau
from single_scattering import single_scattering
from gauss_nodes_weights import gauss_nodes_weights
from surface_reflection_m import surface_reflection_m
from surface_contribution import surface_contribution
from gauss_seidel_iterations_m import gauss_seidel_iterations_m
from source_integrate_up_m import source_integrate_up_m
from source_integrate_down_m import source_integrate_down_m

def gauss_seidel_iterations(ng1, nm, nit, dtau_max,               # accuracy parameters
                            mu0, muup, nup, mudn, ndn, azr, naz,  # solar-view geometry
                            tau, ssa, xk, nlro, nxk,              # atmosphere
                            isrf, psrf, npsrf, nga):              # surface
    '''
    Solves the scalar RTE at all levels of a vertically inhomogeneous atmosphere
    over a reflecting surface using the method of Gauss-Seidel iterations.

    Parameters
    ----------
        ng1 : integer
             number of Gaussian nodes per hemisphere

        nm : integer
             total number of the Fourier moments: m = 0, 1, ... nm-1

        nit : integer
            number of iterations

        dtau_max : float
            maximum integration step in optical thickness; ~ 0.01

        mu0 : float
             cos(solar zenith angle) > 0

        muup : float [nup]
            cos(upward zenith angles) < 0

        nup : integer
            number of upward zenith angles

        mudn : float [ndn]
            cos(downward zenith angles) > 0

        ndn : integer
             number of downward zenith angles

        azr : float [naz]
            relative azimuth angles, in radians: azr = 0 (pi) - forward (back) scattering

        naz : integer
             number of relative azimuth angles

        tau, ssa : float [nlro]
            layer optical thickness and single scattering albedo (from TOA to BOA)

        xk : float [nlro, nxk]
            layer phase function expansion moments (on fast dimension); (2k+1) included

        nlro : integer
             number of optical layers

        nxk : integer
            total number of the phase function expansion moments

        isrf : integer
            surface model index: 1 - Lambertian, 2 - RTLS, 3 - Ocean
        
        psrf : float [npsrf]
            array of surface model parameters (depends on isrf - see below)

        npsrf : integer
            number of surface model parameters
                
        nga : integer
            number of Gausian nodes over relative azimith for surface Fourier expansion 

    Returns
    -------
        Iup : float [nlro+1, nup, naz]
            total scattering solution at upward directions and all levels

        Idn : float [nlro+1, ndn, naz]
            total scattering solution at downward directions and all levels

    Note
    ----
        1. TOA irradiance (flux) Fo = 1
        2. I1dn[0, ...] = 0 - TOA boundary condition
        3. I1up[nlr, ...] = 0 if srfa = 0 - BOA boundary condition
        4. nm <= ng2 = 2 * ng1
        5. same nxk is assumed in all optical layers

    Reference
    ---------
        1. https://doi.org/10.1016/j.cpc.2021.108198
    '''
  
    # Exact single scattering solution, I1[nlv, nmu, naz] - also defines shape of I2__
    I1up, I1dn = single_scattering(tau, ssa, nlro, xk, nxk, mu0, muup, nup,
                                   mudn, ndn, azr, naz)
    if isrf > 0:
        # Add direct solar beam reflection (single "scattering") from surface
        cs0 = np.array([mu0])
        brdf_su = surface_brdf(isrf, psrf, npsrf, cs0, 1, muup, nup, azr, naz)
        Isrf = surface_contribution(tau, nlro, brdf_su, mu0, muup, nup, naz)
        I1up += Isrf

    # Calculate multiple (2+) scattering in the Fourier m-domain
    if nm > 0:
        mup, w = gauss_nodes_weights(0.0, 1.0, ng1)
        mug = np.concatenate((-mup, mup))
        wg = np.concatenate((w, w))
        ng2 = ng1 * 2

        if isrf == 0:
            # Dummy arguments: not used for black surface, yet passed to functions
            srfm_sg = np.zeros(ng1)
            srefm_gg = np.zeros((ng1, ng1))
            srefm_gu = np.zeros((nup, ng1)) # must be initialized with correct nup

        else: # isrf > 0
            azg, waz = gauss_nodes_weights(0.0, 2.0 * np.pi, nga)
            brdf_gg = surface_brdf(isrf, psrf, npsrf, mug[ng1:ng2], ng1, mug[0:ng1], ng1, azg, nga)
            brdf_gu = surface_brdf(isrf, psrf, npsrf, mug[ng1:ng2], ng1, muup, nup, azg, nga)
            brdf_sg = surface_brdf(isrf, psrf, npsrf, cs0, 1, mug[0:ng1], ng1, azg, nga)
    
        # Regrid tau for numerical integration over it
        nlr, dtau, mask, ndtau = split_optical_tau(dtau_max, tau, nlro)
        nlv = nlr + 1
    
        # Direct attenuations
        Tsun = np.ones(nlv)
        Texp = np.ones((nlr, ng1))
        tau0 = 0.0
        for ilr in range(nlr):
            tau0 = tau0 + dtau[ilr]
            Tsun[ilr + 1] = np.exp(-tau0 / mu0)
            Texp[ilr,  :] = np.exp(-dtau[ilr] / mup)

        # Source function integration and Fourier summation: multiple (2+) scattering
        Igboa = np.zeros(ng1)
        Img05 = np.zeros((nlr, ng2))
        I2up = np.zeros((nlv, nup, naz))
        I2dn = np.zeros((nlv, ndn, naz))
    
        # Begin Fourier m-loop for 2+ scattering using only necessary 'xk'
        nk = min(nxk, ng2)
        deltm0 = 1.0
        for m in range(nm):
            kron_cmaz = deltm0 * np.cos(m * azr)

            if isrf > 0:
                srfm_sg = surface_brdf_m(m, isrf, brdf_sg, ng1, azg, waz, nga)
                srefm_gg = surface_reflection_m(m, isrf, brdf_gg, mug[ng1:ng2], 
                                                    wg[ng1:ng2], ng1, ng1,
                                                    azg, waz, nga)

            # Get total scattering at Gaussian nodes
            Imup, Imdn = gauss_seidel_iterations_m(m, nit, mu0, mug, wg, ng1, ng2,
                                                       dtau, Texp, mask, nlr, Tsun, nlv,
                                                       ssa, xk[:, 0:nk], nlro, nk,
                                                       isrf, srefm_gg, srfm_sg)

            # Midlayer solution for source function integration
            for ilv in range(nlv - 1):
                Img05[ilv, 0:ng1] = 0.5 * (Imup[ilv, :] + Imup[ilv + 1, :])   # Iup05
                Img05[ilv, ng1:ng2] = 0.5 * (Imdn[ilv, :] + Imdn[ilv + 1, :]) # Idn05

            # Downward multiple scattering solution at the user zeniths
            for imu in range(ndn):
                mu = mudn[imu]
                I2mdn = source_integrate_down_m(m, mu, Img05, mug, wg, ng2,
                                                    dtau, mask, nlr, nlv,
                                                    ssa, xk[:, 0:nk], nlro, nk)

                for ilv in range(nlv):
                    I2dn[ilv, imu, :] += I2mdn[ilv] * kron_cmaz # inefficient use of indices - see below

            # Upward multiple scattering solution at the user zeniths
            if isrf > 0 and nup > 0:
                Igboa = Imdn[nlv - 1, :]
                srefm_gu = surface_reflection_m(m, isrf, brdf_gu, mup, w, ng1, nup, azg, waz, nga)

            for imu in range(nup):
                mu = muup[imu]

                I2mup = source_integrate_up_m(m, mu, Img05, mug, wg, ng2,
                                                  dtau, mask, nlr, nlv,
                                                  ssa, xk[:, 0:nk], nlro, nk,
                                                  Igboa, isrf, srefm_gu[imu, :])
                for ilv in range(nlv):
                    I2up[ilv, imu, :] += I2mup[ilv] * kron_cmaz # inefficient use of indices - see below

            if m == 0:
                deltm0 = 2.0
            print(f"(in gauss_seidel_iterations) m = {m}") # indicates the code is running
        # end Fourier m-loop

        # Calculate total scattering at user-defined (input, optical) levels
        nlvo = nlro + 1
        Iup = np.zeros((nlvo, nup, naz))
        Idn = np.zeros((nlvo, ndn, naz))
        for ilvo in range(nlvo):
            ilv = np.sum(ndtau[0:ilvo])
            Iup[ilvo, :, :] = I1up[ilvo, :, :] + I2up[ilv, :, :]
            Idn[ilvo, :, :] = I1dn[ilvo, :, :] + I2dn[ilv, :, :]
        # end: for ilvo

    else: # nm = 0
        Iup = I1up
        Idn = I1dn
    # if nm > 0 else

    return Iup, Idn
# LOC: 81
#-EOF-