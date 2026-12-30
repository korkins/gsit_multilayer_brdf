import numpy as np

def surface_rtls(kl, kv, kg, mui, mur, azr, naz):
    '''
    Computes the RTLS surface reflection for an incident-reflected ray pair.
    
    Parameters
    ----------
        kl, kv, kg   : float
            kernel weights
        
        mui : float
            cosine of solar zenith angle; mui > 0 (downward)

        mur : float
            cosine of viewing zenith angle; mur < 0 (upward)

        azr : float [naz]
            relative azimuth angle (rad); hot spot: azr = pi

        naz : integer
            number of relative azimuth angles

    Returns
    -------
        rtls : float [naz]
            brdf(mui, mur, azr) = kl + kv * fv(...) + kg * fg(...)

    Note
    ----
        1. Use one unit weight and set others to zero to generate kernel functions.
        2. In satellite geometry, the relative azimuth is often defined as

               azr_satellite = azr_rt + pi.

           In this case, the hot spot occurs at azr_satellite = 0.
           This function uses the RT definition of azr as input.
        3. Values of mui and |mur| below 0.03 are set to 0.03 (see 'minc' below)
        4. 'kl' is non negative, 'kv' and 'kg' can arguably be negative.
        5. RTLS < 0 is possible; the function avoids it by setting negative
           values to zero.
        6. SHARM [1] cuts mui and -mur at 0.03; MYSTIC does not  
        
    Reference
    ---------
        1. Lyapustin AI, Appl.Opt. (2005), 44: 7764-7772
               https://doi.org/10.1364/AO.44.007764
    '''

    eps = 1.0e-12
    br = 1.0
    minc = -0.03 # negative value here forces the use of mui and -mur as is
    hb = 2.0
    pi = np.pi
    ip = 1.0 / pi
    pi2 = 0.50 * pi
    pi4 = 0.25 * pi

    ca = -np.cos(azr) # RT vs satellite definition of azimuth
    ci = max(mui, minc)
    si = np.sqrt(1.0 - ci**2)
    ti = si / ci
    cr = max(-mur, minc)
    sr = np.sqrt(1.0 - cr**2)
    tr = sr / cr
    cx = ci * cr + si * sr * ca
    cx = np.clip(cx, -1.0, 1.0)
    sx = np.sqrt(1.0 - cx**2)
    x = np.arccos(cx)

#   Volumetric kernel
    if abs(kv) > eps:
        fv = ((pi2 - x) * cx + sx) / (ci + cr) - pi4
    else:
        fv = np.zeros(naz)

#   Geometric kernel
    if abs(kg) > eps:
        ti = br * ti
        ti2 = ti**2
        ci = 1.0 / np.sqrt(ti2 + 1.0)
        si = np.sqrt(1.0 - ci * ci)
        tr = br * tr
        tr2 = tr * tr
        cr = 1.0 / np.sqrt(tr2 + 1.0)
        sr = np.sqrt(1.0 - cr**2)
        cx = ci * cr + si * sr * ca
        cx = np.clip(cx, -1.0, 1.0)

        ic = 1.0 / ci + 1.0 / cr
        g2 = np.abs(ti2 + tr2 - 2.0 * ti * tr * ca)
        ct = hb * np.sqrt(g2 + ti2 * tr2 * (1.0 - ca * ca)) / ic
        ct = np.clip(ct, -1.0, 1.0)
        t = np.arccos(ct)
        o = ip * (t - np.sqrt(1.0 - ct**2) * ct) * ic

        fg = o - ic + 0.5 * (1.0 + cx) / ci / cr
    else:
        fg = np.zeros(naz)

#   Lambertian kernel
    if kl < eps:
        kl = 0.0

    rtls = np.full(naz, kl) + kv * fv + kg * fg
    rtls[rtls < 0.0] = 0.0
    return rtls
# LOC: 50
#-EOF-