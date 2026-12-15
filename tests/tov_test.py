# tests/test_tov.py
import numpy as np
from src.eos import PolytropeEOS
from src.tov import solve_tov

K = 100.0
gamma = 2.0
eos = PolytropeEOS(K=K, gamma=gamma)

rho_c_low = 1e-6  # Low density -> Newtonian regime
M_num, R_num, r_arr, m_arr, P_arr = solve_tov(rho_c=rho_c_low, eos=eos, dr=1e-3)

R_exact = np.sqrt(np.pi * K / 2.0)
rel_error = abs(R_num - R_exact) / R_exact

print(f"Numerical Radius : {R_num:.6f}")
print(f"Analytical Radius: {R_exact:.6f}")
print(f"Relative Error   : {rel_error:.2e}")

assert rel_error < 1e-3, "TOV solver failed to match the Newtonian Lane-Emden radius!"

rho_c_high = 1.28e-3  
M_rel, R_rel, _, _, _ = solve_tov(rho_c=rho_c_high, eos=eos, dr=1e-3)
print(f"\nRelativistic Star -> M = {M_rel:.4f}, R = {R_rel:.4f}")
assert M_rel > 0 and R_rel > 0

print("\nAll TOV tests passed!")