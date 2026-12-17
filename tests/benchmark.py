import time
import numpy as np
from src.eos import PolytropeEOS
from src.tov import integrate_star, integrate_star_poly_jit, sweep_polytrope_jit

K = 100.0
gamma = 2.0
eos = PolytropeEOS(K=K, gamma=gamma)
P_c_grid = np.geomspace(1e-7, 1e-2, 100)

py_res = integrate_star(1e-4, eos)
jit_R, jit_M = integrate_star_poly_jit(1e-4, K, gamma)

print(f"Rel diff R: {abs(py_res['R'] - jit_R) / py_res['R']:.3e}")
print(f"Rel diff M: {abs(py_res['M'] - jit_M) / py_res['M']:.3e}")

t0 = time.perf_counter()
for P_c in P_c_grid:
    integrate_star(P_c, eos)
t_py = time.perf_counter() - t0

sweep_polytrope_jit(P_c_grid[:2], K, gamma)

t0 = time.perf_counter()
R_jit, M_jit = sweep_polytrope_jit(P_c_grid, K, gamma)
t_jit = time.perf_counter() - t0

print(f"Python 100-star sweep: {t_py:.4f} s")
print(f"Numba  100-star sweep: {t_jit:.4f} s")
print(f"Speedup: {t_py / t_jit:.1f}x")