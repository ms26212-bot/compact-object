from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.tov import sweep_polytrope_jit
from src.units import km_to_msun, geom_to_cgs_density

K = 100.0
gamma = 2.0

rho_c = np.logspace(-4, -2.0, 200)
P_c = K * (rho_c ** gamma)

R_tov, M_tov_km = sweep_polytrope_jit(P_c, K, gamma, newtonian=False)
R_newt, M_newt_km = sweep_polytrope_jit(P_c, K, gamma, newtonian=True)

M_tov = km_to_msun(M_tov_km)
M_newt = km_to_msun(M_newt_km)
rho_c_cgs = geom_to_cgs_density(rho_c)

idx_max = int(np.argmax(M_tov))
M_max = M_tov[idx_max]
R_max = R_tov[idx_max]
rho_max_cgs = rho_c_cgs[idx_max]

R_lane_emden = np.sqrt(np.pi * K / 2.0)
rel_err_R = np.max(np.abs(R_newt - R_lane_emden) / R_lane_emden)

print(f"TOV M_max: {M_max:.4f} M_sun at R = {R_max:.3f} km, rho_c = {rho_max_cgs:.3e} g/cm^3")
print(f"Newtonian n=1 radius: exact = {R_lane_emden:.6f} km, max rel err = {rel_err_R:.3e}")

root = Path(__file__).resolve().parent.parent
data_dir = root / "data"
fig_dir = root / "figures"
data_dir.mkdir(exist_ok=True)
fig_dir.mkdir(exist_ok=True)

table = np.column_stack([rho_c, rho_c_cgs, P_c, R_tov, M_tov, R_newt, M_newt])
np.savetxt(
    data_dir / "polytrope_sweep.csv",
    table,
    delimiter=",",
    header="rho_c_geom,rho_c_cgs,P_c_geom,R_tov_km,M_tov_msun,R_newt_km,M_newt_msun",
    comments="",
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

ax1.plot(R_tov[:idx_max + 1], M_tov[:idx_max + 1], "b-", lw=2, label="TOV Stable ($dM/d\\rho_c > 0$)")
ax1.plot(R_tov[idx_max:], M_tov[idx_max:], "r--", lw=2, label="TOV Unstable ($dM/d\\rho_c < 0$)")
ax1.plot(R_newt, M_newt, "k:", lw=1.8, label="Newtonian ($n=1$)")
ax1.plot(R_max, M_max, "ko", ms=6, label=f"$M_{{\\max}} = {M_max:.2f}\\,M_\\odot$")
ax1.set_xlabel("Radius $R$ (km)")
ax1.set_ylabel("Mass $M$ ($M_\\odot$)")
ax1.set_title("Polytrope ($K=100$, $\\Gamma=2$): Mass-Radius")
ax1.set_ylim(0, 1.35 * M_max)
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=8.5)

ax2.semilogx(rho_c_cgs[:idx_max + 1], M_tov[:idx_max + 1], "b-", lw=2, label="TOV Stable")
ax2.semilogx(rho_c_cgs[idx_max:], M_tov[idx_max:], "r--", lw=2, label="TOV Unstable")
ax2.semilogx(rho_c_cgs, M_newt, "k:", lw=1.8, label="Newtonian")
ax2.semilogx(rho_max_cgs, M_max, "ko", ms=6)
ax2.axvline(rho_max_cgs, color="gray", ls="-.", lw=1, alpha=0.7)
ax2.set_xlabel("Central Density $\\rho_c$ (g cm$^{-3}$)")
ax2.set_ylabel("Mass $M$ ($M_\\odot$)")
ax2.set_title("Stability Curve ($M$ vs. $\\rho_c$)")
ax2.set_ylim(0, 1.35 * M_max)
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=8.5)

fig.tight_layout()
fig.savefig(fig_dir / "polytrope_mr_stability.png", dpi=300)
plt.show()