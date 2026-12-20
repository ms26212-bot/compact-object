# Neutron Star Equations of State (TOV Solver)



A Python codebase for solving the Tolman–Oppenheimer–Volkoff (TOV) equations in geometric units (G = c = 1) using an adaptive 4th-order Runge–Kutta (RK4) integrator with Numba acceleration, comparing tabulated nuclear Equations of State (EoS) against multi-messenger astrophysical constraints.



## Project Structure:


neutron-star-eos/

├── data/                # Tabulated EoS CSVs (SLy4, APR4, MPA1, MS1) \& observational constraints JSON

├── figures/             # Generated Mass–Radius plots

├── src/

│   ├── units.py         # CGS <-> geometric unit conversions

│   ├── eos.py           # Polytropic & tabulated EoS interpolation + sound speed (c\s^2)

│   └── tov.py           # Adaptive RK4 TOV solver & Numba-accelerated sweeps

├── tests/               # Pytest verification suite (Newtonian limit, SciPy comparison)

├── run_tabulated.py     # Main script: computes M-R curves, summary table, and constraint plot

└── requirements.txt

##SETUP AND USAGE:

INSTALL DEPENDENCIES: pip install -r requirements.txt
VERIFICATION TEST: python -m pytest -v
GENERATE TABLE AND MASS RADIUS PLOT: python run_tabulated.py

##VERIFICATION AND PERFORMANCE:
ACCURACY: Verified against scipy.integrate and the exact Newtonian Gamma = 2 analytical polytrope solution (tests/tov_test.py)
PERFORMANCE: Numba @njit compilation accelerates a 100-star sweep from 0.5231 s (pure Python) to 0.0042 s (~125x speedup) with 0.000e+00 relative difference in R and M.

##KEY TAKEAWAYS:

RULED OUT: `MS1` is too stiff (R_1.4 = 14.87 km) and is ruled out by GW170817.
CASUALTY: Only `SLy4` remains strictly causal; `APR4`, `MPA1`, and `MS1` become superluminal before reaching M_max
QUALIFICATION: Because Table 1 mixes confidence levels (68% mass floor, 68%/95% Gaussian NICER ellipses, 90% GW170817 band) and shares the Fonseca et al. (2021) radio prior between the mass floor and NICER PSR J0740+6620, this comparison serves as an exploratory screening test rather than a formal joint Bayesian analysis.