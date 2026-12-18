import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

from src.eos import eval_cs2_from_p, load_eos_csv
from src.tov import sweep_tabulated_jit
from src.units import km_to_msun

with open("data/observational_constraints.json") as f:
    obs = json.load(f)

j0740 = obs["pulsar_mass_floor"]["band_1sigma_Msun"]
gw = obs["gw170817"]["radius_1p4"]

fig, ax = plt.subplots(figsize=(8, 6))
ax.axhspan(j0740[0], j0740[1], color="gray", alpha=0.25, label="PSR J0740+6620")

for key, col in [("PSR_J0030+0451", "orange"), ("PSR_J0740+6620", "cyan")]:
    e = obs["nicer"][key]["ellipses"]["1sigma"]
    ax.add_patch(
        Ellipse(
            (e["center_R_km"], e["center_M_Msun"]),
            2 * e["semi_major"],
            2 * e["semi_minor"],
            angle=e["angle_deg"],
            color=col,
            alpha=0.25,
            label=key,
        )
    )

ax.errorbar(gw["R_km"], 1.4, xerr=gw["half_width_km"], fmt="ks", capsize=4, label="GW170817")

print(f"{'EOS':<6} {'M_max':>7} {'R_1.4':>7} {'max_cs2':>8}")
for name in ["SLy4", "APR4", "MPA1", "MS1"]:
    knots, coeffs, p_min, p_max = load_eos_csv(f"data/eos_{name}.csv")
    p_c = np.geomspace(1e-6, min(p_max * 0.99, 5e-3), 120)

    r, m_km = sweep_tabulated_jit(p_c, knots, coeffs, p_min)
    m = km_to_msun(m_km)

    ok = np.isfinite(r) & np.isfinite(m) & (m > 0)
    p_c, r, m = p_c[ok], r[ok], m[ok]

    i_max = int(np.argmax(m))
    r_stable, m_stable = r[: i_max + 1], m[: i_max + 1]
    r_14 = float(np.interp(1.4, m_stable, r_stable))
    max_cs2 = max(eval_cs2_from_p(p, knots, coeffs) for p in p_c[: i_max + 1])

    print(f"{name:<6} {m[i_max]:7.3f} {r_14:7.2f} {max_cs2:8.3f}")
    ax.plot(r_stable, m_stable, lw=2, label=name)

ax.set_xlim(8, 17)
ax.set_ylim(0.5, 3.0)
ax.set_xlabel("Radius (km)")
ax.set_ylabel("Mass (M_sun)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/tabulated_mr.png", dpi=200)