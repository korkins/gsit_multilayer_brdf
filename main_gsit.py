import time
import numpy as np
from gauss_seidel_iterations import gauss_seidel_iterations

# Benchmark case ID:
#   1 - Rayleigh profile over black surface
#   2 - Rayleigh and gas profiles over black surface
#   3 - Rayleigh, gas, and aerosol profiles over black surface
#   4 - Case 3 over Lambertian surface, srfa = 0.3
#   5 - Case 3 over RTLS: kl=0.330, kv=0.053, kg=0.066; diffuse albedo ~0.25
#   6 - Case 3 over Ocean surface: wind_speed = 2 m/s, n ~= 1.343

case_id = 6
run_single_scattering = False

# common data
rootdir =  "./benchmark_data"

if run_single_scattering:
    scatdir = "single_scattering"
    suffix = "ss"
else:
    scatdir = "total_scattering"
    suffix = "ts"

# accuracy parameters
# - step over tau
dtau_max = 0.01
# - number of iterations
nit = 10

# Rayleigh scattering & depolarization factor
depf = 0.03
d = (1.0 - depf) / (1.0 + 0.5 * depf) # if depf = 0 then d = 1 ... 
xk_ray = np.array([1.0, 0.0, 0.5*d])  # ... and xkr[k=2] = 0.5 - ok
nk_ray = len(xk_ray)

vza_up = np.arange(180.0, 95.0 - 1.0, -5.0)
vza_dn = np.arange(85.0, 0.0 - 1.0, -5.0)
azd = np.array([0.0, 45.0, 90.0, 135.0, 180.0])

nup = len(vza_up)
ndn = len(vza_dn)
nvz = nup + ndn
naz = len(azd)

fname_bmrk_toa = "mystic_scal_toa_" + suffix + ".txt"
fname_bmrk_h15 = "mystic_scal_h15_" + suffix + ".txt"
fname_bmrk_h01 = "mystic_scal_h01_" + suffix + ".txt"
fname_bmrk_boa = "mystic_scal_boa_" + suffix + ".txt"

npsrf = 3
psrf = np.zeros(npsrf)

if case_id == 1:
    print("Test case 1: Rayleigh only")
    
    sza = 60.0
    ng1 = 8
    nm = 3
    
    subdir = "case1_ray"
    path = rootdir + '/' + scatdir + '/' + subdir
    print("path:", path)    
    
    file = 'tau_ray.txt'
    fpath = rootdir + '/' + file
    dat = np.loadtxt(fpath, skiprows=1)
    hkm = dat[:, 0]
    nhkm = len(hkm)
        
    tau_ray = dat[:, 1]
    tau_gas = np.zeros_like(tau_ray)
    tau_aer = np.zeros_like(tau_ray)
    ssa_aer = 0.0 # not an array
        
    xk_aer = np.zeros_like(xk_ray)
    nk_aer = nk_ray
    nxk = max(nk_ray, nk_aer)
    
    isrf = 0
    nga = 0
    
    if run_single_scattering:
        nm = 0
        print("WARNING: Single Scattering Mode ON; nm = ", nm)

elif case_id == 2:
    print("Test case 2: Rayleigh and Gas")
    
    sza = 60.0
    ng1 = 8
    nm = 3
    
    subdir = "case2_ray_gas"
    path = rootdir + '/' + scatdir + '/' + subdir
    print("path:", path)    
    
    file = 'tau_ray_gas.txt'
    fpath = rootdir + '/' + file
    dat = np.loadtxt(fpath, skiprows=1)
    hkm = dat[:, 0]
    nhkm = len(hkm)
        
    tau_ray = dat[:, 1]
    tau_gas = dat[:, 3]
    tau_aer = np.zeros_like(tau_ray)
    ssa_aer = 0.0 # not an array
        
    xk_aer = np.zeros_like(xk_ray)
    nk_aer = nk_ray
    nxk = max(nk_ray, nk_aer)
    
    isrf = 0
    nga = 0
    
    if run_single_scattering:
        nm = 0
        print("WARNING: Single Scattering Mode ON; nm = ", nm)
    
elif case_id == 3:

    print("Test 3: Rayleigh, Gas, and Aerosol")
    
    sza = 30.0   # note different SZA
    ng1 = 32
    nm = 16
    
    subdir = "case3_ray_gas_aer"
    path = rootdir + '/' + scatdir + '/' + subdir
    print("path:", path)    
    
    file = 'tau_ray_gas_aer.txt'
    fpath = rootdir + '/' + file
    dat = np.loadtxt(fpath, skiprows=1)
    hkm = dat[:, 0]
    nhkm = len(hkm)
        
    tau_ray = dat[:, 1]
    tau_gas = dat[:, 3]
    tau_aer = dat[:, 5]
    ssa_aer = 0.787581
    
    file = 'xk1000_0838.txt'
    fpath = rootdir + '/' + file  
    dat = np.loadtxt(fpath, skiprows=1)
    xk_aer = dat[:, 1]
    nk_aer = len(xk_aer)
    nxk = max(nk_ray, nk_aer)
    
    isrf = 0
    nga = 0
    
    if run_single_scattering:
        nm = 0
        print("WARNING: Single Scattering Mode ON; nm = ", nm)

elif case_id == 4:
    print("Test 4: Rayleigh, Gas, Aerosol, and Lambertian Surface")
    
    sza = 30.0
    ng1 = 32
    nm = 16
    
    subdir = "case4_ray_gas_aer_lambert"
    path = rootdir + '/' + scatdir + '/' + subdir
    print("path:", path)   
    
    file = 'tau_ray_gas_aer.txt'
    fpath = rootdir + '/' + file
    dat = np.loadtxt(fpath, skiprows=1)
    hkm = dat[:, 0]
    nhkm = len(hkm)

    tau_ray = dat[:, 1]
    tau_gas = dat[:, 3]
    tau_aer = dat[:, 5]
    ssa_aer = 0.787581
    
    file = 'xk1000_0838.txt'
    fpath = rootdir + '/' + file  
    dat = np.loadtxt(fpath, skiprows=1)
    xk_aer = dat[:, 1]
    nk_aer = len(xk_aer)
    nxk = max(nk_ray, nk_aer)
    
    isrf = 1
    srfa = 0.3
    psrf[0] = srfa
    nga = 1 # nga = 0 is not allowed
    
    if run_single_scattering:
        nm = 0
        print("WARNING: Single Scattering Mode ON; nm = ", nm)
        
elif case_id == 5:
    print("Test 5: Rayleigh, Gas, Aerosol, and RTLS Surface")
    
    sza = 30.0
    ng1 = 32
    nm = 16
    
    subdir = "case5_ray_gas_aer_rtls"
    path = rootdir + '/' + scatdir + '/' + subdir
    print("path:", path)   
    
    file = 'tau_ray_gas_aer.txt'
    fpath = rootdir + '/' + file
    dat = np.loadtxt(fpath, skiprows=1)
    hkm = dat[:, 0]
    nhkm = len(hkm)

    tau_ray = dat[:, 1]
    tau_gas = dat[:, 3]
    tau_aer = dat[:, 5]
    ssa_aer = 0.787581
    
    file = 'xk1000_0838.txt'
    fpath = rootdir + '/' + file  
    dat = np.loadtxt(fpath, skiprows=1)
    xk_aer = dat[:, 1]
    nk_aer = len(xk_aer)
    nxk = max(nk_ray, nk_aer)
    
    isrf = 2
    kl = 0.330
    kv = 0.053
    kg = 0.066
    # white sky albedo Aws = 0.249
    
    #kl = 0.660
    #kv = 0.106
    #kg = 0.132
    # white sky albedo Aws = 0.498
    
    nga = 64
    
    psrf[0] =  kl
    psrf[1] =  kv
    psrf[2] =  kg
    
    if run_single_scattering:
        nga = 1 # nga = 0 is not allowed
        nm = 0
        print("WARNING: Single Scattering Mode ON; nm = ", nm)
        
else:
    print("Test 6: Rayleigh, Gas, Aerosol, and Ocean Surface")
    
    sza = 30.0
    ng1 = 32
    nm = 16
    
    subdir = "case6_ray_gas_aer_ocean"
    path = rootdir + '/' + scatdir + '/' + subdir
    print("path:", path)   
    
    file = 'tau_ray_gas_aer.txt'
    fpath = rootdir + '/' + file
    dat = np.loadtxt(fpath, skiprows=1)
    hkm = dat[:, 0]
    nhkm = len(hkm)

    tau_ray = dat[:, 1]
    tau_gas = dat[:, 3]
    tau_aer = dat[:, 5]
    ssa_aer = 0.787581
    
    file = 'xk1000_0838.txt'
    fpath = rootdir + '/' + file  
    dat = np.loadtxt(fpath, skiprows=1)
    xk_aer = dat[:, 1]
    nk_aer = len(xk_aer)
    nxk = max(nk_ray, nk_aer)
    
    isrf = 3
    srfa = 0.0 # not used
    wind_speed = 2.0 # m/s
    refre = 1.342667
    
    nga = 50
    
    psrf[0] =  wind_speed
    psrf[1] =  refre
    
    if run_single_scattering:
        nga = 1 # nga = 0 is not allowed
        nm = 0
        print("WARNING 1: Single Scattering Mode ON; nm = ", nm)
        print("WARNING 2: Upward single scattering at BOA is VERY low at some directions")
    
# --- Read and shape benchmark data ---
I_bmrk_toa = np.loadtxt(path + '/' + fname_bmrk_toa)[:, 3].reshape(naz, nup).T
I_bmrk_h15 = np.loadtxt(path + '/' + fname_bmrk_h15)[:, 3].reshape(naz, nvz).T
I_bmrk_h01 = np.loadtxt(path + '/' + fname_bmrk_h01)[:, 3].reshape(naz, nvz).T
if case_id < 4:
    I_bmrk_boa = np.loadtxt(path + '/' + fname_bmrk_boa)[:, 3].reshape(naz, ndn).T
else:
    I_bmrk_boa = np.loadtxt(path + '/' + fname_bmrk_boa)[:, 3].reshape(naz, nvz).T

# --- Begin calculations ---
t0 = time.time()

# --- Convert individual components to total tau & ssa ---
tau_sca_aer = ssa_aer * tau_aer[1:]
tau_abs_aer = np.maximum(tau_aer[1:] - tau_sca_aer, 0.0)
tau_sca = tau_ray[1:] + tau_sca_aer
tau_abs = tau_gas[1:] + tau_abs_aer
tau = tau_sca + tau_abs    
nlro = len(tau)
nlvo = nlro + 1
ssa = tau_sca / tau
tau0 = np.sum(tau)
print(f"tau0 = {tau0:9.6f}")

# --- Mix rayleigh & aerosol ---
xk = np.zeros((nlro, nxk))
for ilro in range(nlro):
    wray = tau_ray[ilro + 1] / tau_sca[ilro]
    waer = max(0.0, 1.0 - wray)
    for ik in range(nk_ray):
        xk[ilro, ik] = wray * xk_ray[ik] + waer * xk_aer[ik]
    for ik in range(nk_ray, nxk):
        xk[ilro, ik] = waer * xk_aer[ik]
        
# --- Solar-view geometry ---
rad = np.pi / 180.0
mu0 = np.cos(sza * rad)
muup = np.cos(vza_up * rad)
mudn = np.cos(vza_dn * rad)
azr = azd * rad

# --- Solve RTE ---
Iup, Idn = gauss_seidel_iterations(ng1, nm, nit, dtau_max, 
                                   mu0, muup, nup, mudn, ndn, azr, naz, 
                                   tau, ssa, xk, nlro, nxk, 
                                   isrf, psrf, npsrf, nga)
print() # one empty line

# --- Accuracy analysis ---
rerr = 100.0*np.abs(Iup[0, :, :]/I_bmrk_toa - 1.0)
emax = np.amax(rerr)
eavr = np.average(rerr)
print(f"TOA: emax = {emax: .2f} %, eavr = {eavr: .2f} %")

Iupdn_h15 = np.vstack([Iup[nlvo-16, :, :], Idn[nlvo-16, :, :]]) # h=15km <--> nlv-16

rerr = 100.0*np.abs(Iupdn_h15/I_bmrk_h15 - 1.0)
emax = np.amax(rerr)
eavr = np.average(rerr)
print(f"H15: emax = {emax: .2f} %, eavr = {eavr: .2f} %")

Iupdn_h01 = np.vstack([Iup[nlvo-2, :, :], Idn[nlvo-2, :, :]]) # h=1km <--> nlv-2

rerr = 100.0*np.abs(Iupdn_h01/I_bmrk_h01 - 1.0)
emax = np.amax(rerr)
eavr = np.average(rerr)
print(f"H01: emax = {emax: .2f} %, eavr = {eavr: .2f} %")

if case_id < 4:
    # Black surface, boundary condition: Iboa_up = 0; no data in the benchamrk
    Iboa = Idn[nlvo-1, :, :]
else:
    # Reflecting surface: Iboa_up > 0; benchamrk contains data
    Iboa = np.vstack([Iup[nlvo-1, :, :], Idn[nlvo-1, :, :]])

# in the Single Scattering mode, pure RTLS may give negative values which are
#     forced to be 0.0 in RT code. The mask removes these values from comparison
mask = I_bmrk_boa != 0.0 
rerr = 100.0*np.abs(Iboa[mask] / I_bmrk_boa[mask] - 1.0)
emax = np.amax(rerr)
eavr = np.average(rerr)
print(f"BOA: emax = {emax: .2f} %, eavr = {eavr: .2f} %")

# --- Elapsed Time ---
elapsed_time_sec = time.time() - t0

hours = int(elapsed_time_sec // 3600)
minutes = int((elapsed_time_sec % 3600) // 60)
seconds = elapsed_time_sec % 60  # keeps fraction

print(f"elapsed time: {hours:02d}:{minutes:02d}:{seconds:04.1f}")

# Copy-paste code pattern to quickly print GSIT values
#for ivz in range(nvz):
#    print(('{:.4e} ' * 5).format(*Iboa[ivz, :]))
#-EOF-