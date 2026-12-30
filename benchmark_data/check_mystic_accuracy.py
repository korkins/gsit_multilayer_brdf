import numpy as np

print("\nCheck MYSTIC accuracy: (3 * std / rad) * 100 %\n")

tests = ["case1_ray", "case2_ray_gas", "case3_ray_gas_aer", "case4_ray_gas_aer_lambert", "case5_ray_gas_aer_rtls", "case6_ray_gas_aer_ocean"] 
scattering_modes = ["multiple_scattering", "single_scattering"]
levels = ["toa", "h15", "h01", "boa"]

for scattering_mode in scattering_modes:
    if scattering_mode == "multiple_scattering":
        suffix = "ms"
    else:
        suffix = "ss"
        
    for test in tests:
        for level in levels:
            fpath = "./" + scattering_mode + "/" + test + "/" + "mystic_scal_" + level + "_" + suffix + ".txt"

            dat = np.loadtxt(fpath) # np.loadtxt ignores lines starting with #
            rad = dat[:, 3]
            std = dat[:, 4]
            
            mask = rad > 0.0
            ratio = 300.0 * std[mask] / rad[mask]

            print(f"{fpath}")
            print(f"  max: {np.max(ratio):.2f} %")
            print(f"  avg: {np.mean(ratio):.2f} %")
        print("\n")
    print("\n")
#-eof-