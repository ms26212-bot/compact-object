import numpy as np
from src.eos import PolytropeEOS
from src.tov import solve_tov

M_SUN_KM = 1.476625 

eos = PolytropeEOS(K=100.0, gamma=2.0)
rho_c_values = np.logspace(-4, -2.2, 20)

masses = []
radii = []

print(f"{'rho_c (km^-2)':>14} | {'Mass (M_sun)':>12} | {'Radius (km)':>11}")
print("-" * 44)

for rho_c in rho_c_values:
    M_geom, R_km, _, _, _ = solve_tov(rho_c=rho_c, eos=eos, dr=1e-3)
    M_solar = M_geom / M_SUN_KM

    masses.append(M_solar)
    radii.append(R_km)
    print(f"{rho_c:14.4e} | {M_solar:12.4f} | {R_km:11.4f}")

max_idx = np.argmax(masses)
print("-" * 44)
print(f"Max Mass (OV Limit): {masses[max_idx]:.4f} M_sun at R = {radii[max_idx]:.4f} km")