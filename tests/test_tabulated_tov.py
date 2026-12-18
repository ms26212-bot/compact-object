import numpy as np

from src.eos import PolytropeEOS, build_pchip_table
from src.tov import integrate_star_poly_jit, sweep_tabulated_jit


def test_tabulated_matches_polytrope():
    K = 100.0
    gamma = 2.0
    eos = PolytropeEOS(K=K, gamma=gamma)
    rho = np.geomspace(1e-12, 5e-3, 600)
    p = np.array([eos.pressure(r) for r in rho])
    eps = np.array([eos.energy_density(pi) for pi in p])

    knots, coeffs, p_min, _ = build_pchip_table(p, eps)
    rho_c = np.geomspace(2e-4, 3e-3, 15)
    p_c = np.array([eos.pressure(r) for r in rho_c])

    r_tab, m_tab = sweep_tabulated_jit(p_c, knots, coeffs, p_min)
    r_poly = np.empty_like(r_tab)
    m_poly = np.empty_like(m_tab)
    for i, pc in enumerate(p_c):
        r_poly[i], m_poly[i] = integrate_star_poly_jit(pc, K, gamma)

    assert np.allclose(r_tab, r_poly, rtol=5e-4, atol=0.0)
    assert np.allclose(m_tab, m_poly, rtol=5e-4, atol=0.0)