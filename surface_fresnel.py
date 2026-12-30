import numpy as np

def surface_fresnel(refre, mui, mur, azr, naz):
    
    '''
    Computes the Fresnel reflectance coefficient for a flat dielectric surface.

    Parameters
    ----------
        refre : float
            real refractive index of the surface medium

        mui  : float
            cosine of solar zenith angle; mui > 0 (downward)

        mur  : float
            cosine of viewing zenith angle; mur < 0 (upward)

        azr  : float [naz]
            relative azimuth angle (rad); glint direction: azr = 0

        naz  : integer
            number of relative azimuth angles

    Returns
    -------
        fr : float [naz]
            Fresnel reflectance

    Note
    -----
        1. Imaginary part of refractive index is ignored.
        2. Refractive index of air is assumed to be 1.0

    Reference
    ----------
        1. https://en.wikipedia.org/wiki/Fresnel_equations
        2. Ota et al., JQSRT (2010), 111: 878-894: Appendix A
           https://doi.org/10.1016/j.jqsrt.2009.11.021
    '''

    caz = np.cos(azr)
    smui = np.sqrt(1.0 - mui**2)
    smur = np.sqrt(1.0 - mur**2)

    # 2*reflection_angle = pi - "scattering angle"
    # cos(pi - "scattering_angle") = -cos("scattereing_angle")
    cinc2 = -mui * mur - smui * smur * caz
    
    # cos(x)*cos(x) = ( 1 + cos(2x) ) / 2
    c2inc = 0.5 + 0.5 * cinc2
    cinc = np.sqrt(c2inc)

    refre2 = refre**2
    ca = np.sqrt(refre2 - 1.0 + c2inc)
    cb = refre2 * cinc
    rl = (cb - ca) / (cb + ca)     # sqrt(Rp) - parallel
    rr = (cinc - ca) / (cinc + ca) # sqrt(Rs) - perpendicular

    fr = 0.5 * (rl**2 + rr**2)

    return fr
# LOC: 12
#-EOF-