import numpy as np
import os

level = "boa"

rad_file = "RT_rad_scal_" + level + "_ms.out_b3"
std_file = "RT_std_scal_" + level + "_ms.out_b3"
out_file = "mystic_scal_" + level + "_ms.txt"

rad = np.loadtxt(rad_file)
std = np.loadtxt(std_file)

data = np.column_stack((rad, std[:, 3]))

name, ext = os.path.splitext(rad_file)

np.savetxt(
    out_file,
    data,
    fmt = ["%6.2f", "%7.2f", "%7.2f", "%13.6e", "%13.6e"],
    header="columns: sza, raz, vza, rad, std; method: monte carlo (100M photons)"
)

print(f"Output: {out_file}")

#-eof-