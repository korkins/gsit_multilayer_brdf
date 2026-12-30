# Tutorial Radiative Transfer Code GSIT for Multilayer Atmospheres over BRDFs

## Overview

This repository provides a Python implementation of the **Gauss–Seidel Iterative Technique (GSIT)** for solving the scalar radiative transfer equation in a vertically inhomogeneous (multilayer) atmosphere over BRDF. The code computes radiation intensity fields throughout the atmosphere, including internal levels.

---

## Brief Instructions

In `main_gsit.py`, set `run_single_scattering = False` (default option) on **line 14**, and select one of the six benchmark test cases on **line 13**:

### Case 1 — Rayleigh atmosphere

* **TOA**: emax = 0.06 %, eavr = 0.02 %
* **H15**: emax = 0.20 %, eavr = 0.06 %
* **H01**: emax = 0.24 %, eavr = 0.07 %
* **BOA**: emax = 0.05 %, eavr = 0.02 %

### Case 2 — Rayleigh + Gas absorption

* **TOA**: emax = 0.04 %, eavr = 0.01 %
* **H15**: emax = 0.05 %, eavr = 0.02 %
* **H01**: emax = 0.10 %, eavr = 0.01 %
* **BOA**: emax = 0.04 %, eavr = 0.01 %

### Case 3 — Rayleigh + Gas absorption + Aerosol (dust)

* **TOA**: emax = 0.05 %, eavr = 0.01 %
* **H15**: emax = 0.10 %, eavr = 0.02 %
* **H01**: emax = 0.26 %, eavr = 0.05 %
* **BOA**: emax = 0.42 %, eavr = 0.06 %

### Case 4 — Case 3 + Lambertian surface

* **TOA**: emax = 0.06 %, eavr = 0.01 %
* **H15**: emax = 0.09 %, eavr = 0.02 %
* **H01**: emax = 0.19 %, eavr = 0.03 %
* **BOA**: emax = 0.34 %, eavr = 0.03 %

### Case 5 — Case 3 + RTLS

* **TOA**: emax = 0.04 %, eavr = 0.01 %
* **H15**: emax = 0.10 %, eavr = 0.02 %
* **H01**: emax = 0.17 %, eavr = 0.03 %
* **BOA**: emax = 0.32 %, eavr = 0.04 %

### Case 6 — Case 3 + Ocean (default option to run)

* **TOA**: emax = 0.05 %, eavr = 0.01 %
* **H15**: emax = 0.10 %, eavr = 0.02 %
* **H01**: emax = 0.23 %, eavr = 0.05 %
* **BOA**: emax = 0.52 %, eavr = 0.09 %
---

## Benchmark Notes

* TOA, H15, H01, and BOA: top of atmosphere, 15 and 1 km above the atmosphere bottom, and bottom of atmosphere, respectively.
* Here, emax and eavr denote the maximum and average relative deviations.
* Errors are computed against the Monte Carlo model **MYSTIC** (part of libRadtran: https://www.libradtran.org).
* Errors are computed using default accuracy parameters: in `main_gsit.py` see `if case_id` (line 55); in the Reference paper (below) see Table 3B. 
* Cases 1–3 correspond to benchmark cases B1–B3 from the IPRT intercomparison (https://www.meteo.physik.uni-muenchen.de/~iprt/doku.php?id=intercomparisons:intercomparisons).
* Cases 4–6 use the three-component atmosphere from Case 3 (new Monte Carlo results).
* The original IPRT benchmark includes polarization; here, Monte Carlo simulations were performed with **polarization disabled**.

---

## Code Structure (Tree & LOC)

```
main_gsit (LOC: not counted)
|
+-gauss_seidel_iterations (81)
                        |
                        +-single_scattering (59)
                        |                  |
                        |                  +-single_scattering_up (4)
                        |                  |
                        |                  +-single_scattering_down (10)
                        |
                        +-surface_brdf (33)
                        |            |
                        |            +-surface_rtls (50)
                        |            |
                        |            +-surface_waves (29)
                        |            |
                        |            +-surface_fresnel (12)
                        |
                        +-surface_contribution (14)
                        |
                        +-gauss_nodes_weights (27)
                        |
                        +-split_optical_tau (19)
                        |
      { beginning of the Fourier m-loop }
                        |
                        +-surface_brdf_m (17)
                        |
                        +-surface_reflection_m (18) 
                        |
                        +-gauss_seidel_iterations_m (75)
                        |                         |
                        |                         +-polynomial_legendre (10)
                        |                         |
                        |                         +-polynomial_schmidt (16)
                        |                         |
                        |                         +-single_scattering_up_m (4)
                        |                         |
                        |                         +-single_scattering_down_m (13)
                        |
                        +-source_function_integrate_down (26)
                        |                              |
                        |                              +-polynomial_legendre
                        |                              |
                        |                              +-polynomial_schmidt
                        |
                        +-surface_reflection_m
                        |
                        +-source_function_integrate_up (30)
                        |                             |
                        |                             +-polynomial_legendre
                        |                             |
               { end of the m-loop }                  +-polynomial_schmidt
```

**Total executable lines of code (LOC): 547**

---

## Reference

The theoretical background for the GSIT method (single-layer formulation) is described in:

* Korkin S, Sayer AM, Ibrahim A, Kramarova N, and Lyapustin A, A Practical Guide to Writing a Radiative Transfer Code: Multilayer Atmosphere over BRDFs,
_Computer Physics Communications_, Vol: TBD, 2027.
https://doi.org/10.1016/j.cpc.2027.TBD.
The submitted version is available in the `manuscript` folder in the root directory.

* The theoretical background for the GSIT method (single-layer formulation) is described in:
Korkin S, Sayer AM, Ibrahim A, and Lyapustin A, A Practical Guide to Writing a Radiative Transfer Code,
_Computer Physics Communications_, 271: 108198, 2022.
https://doi.org/10.1016/j.cpc.2027.108198.
https://github.com/korkins/gsit

---

## Errata, Modifications, and Notes:
1) The package (code + benchmark *.txt files) was developed on Windows
2) The code is designed for clarity and prototyping, with structure suitable for later translation to C/Fortran if needed.

---

## Acknowledgments:

* ChatGPT helped create this README file
