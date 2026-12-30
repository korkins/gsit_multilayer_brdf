import numpy as np

from surface_rtls import surface_rtls
from surface_waves import surface_waves
from surface_fresnel import surface_fresnel

def surface_brdf(isrf, psrf, npsrf, mudn, ndn, muup, nup, azr, naz):  

    '''
    Computes BRDFs for a set of incident and reflected rays.
    
    Parameters
    ----------
        isrf : integer
            surface model index: 1 - Lambertian, 2 - RTLS, 3 - Ocean
        
        psrf : float [npsrf]
            array of surface model parameters (depends on isrf - see below)

        npsrf : integer
            number of surface model parameters
            
        mudn : float [ndn]
            downward (incident) zenith angle cosines, mudn > 0
            
        ndn : integer
            number of downward zeniths
            
        muup : float [nup]
            upward (reflected) zenith angle cosines, muup < 0
                
        nup : integer
            number of upward zeniths
        
        azr: float [naz]
            relative azimuth angle in radians; glint: azr = 0
            
        naz : integer
            number of azimuths

    Returns
    -------
        brdf :  float [nup, naz] if ndn == 1, otherwise [nup, ndn, naz]
            BRDF array
            
    Note
    ----
        1) Azimuth is in the fastest dimension for efficient expansion over it.
        2) Downward 'mu' is the 2nd fastest for efficient simulation of reflection
           if ndn > 1.
        3) If ndn == 1, the 2nd dimension is squeezed.
        4) Sequence of 'mu' inputs are arranged in a natural order:
           incident first, then reflected.
        5) RAM usage - example:
               64(ndn) x 64(nup) x 256(naz) x 8 bytes = 8 MB
           Not demanding, even for dense angular grids.
        6) Adding another BRDF model is straightforward
        7) Caller makes sure isrf > 0
    '''
    
    brdf = np.zeros((nup, ndn, naz))
    
    if isrf == 1:
        srfa = psrf[0]
        brdf[:] = srfa

    elif isrf == 2:
        kl = psrf[0]
        kv = psrf[1]
        kg = psrf[2]
        
        for iup in range(nup):
            mur = muup[iup]
            for idn in range(ndn):
                mui = mudn[idn]
                brdf[iup, idn, :] = surface_rtls(kl, kv, kg, mui, mur, azr, naz)
        # end: for iup

    elif isrf == 3:
        wspd  = psrf[0]
        refre = psrf[1]
        
        for iup in range(nup):
            mur = muup[iup]
            for idn in range(ndn):
                mui = mudn[idn]
                waves = surface_waves(wspd, mui, mur, azr, naz)
                fresnel = surface_fresnel(refre, mui, mur, azr, naz)
                brdf[iup, idn, :] = waves * fresnel
        # end: for iup
    else:
        print("\n(in surface_brdf): WARNING -- invalid surface model index 'isrf'; brdf = 0 is returned")
    
    if ndn == 1:
        brdf = np.squeeze(brdf, axis=1) # drop ndn dimension

    return brdf
# LOC: 33
#-EOF-