import numpy as np
from scipy.interpolate import PchipInterpolator

from src.eos import (
    PolytropeEOS,
    build_pchip_table,
    eval_cs2_from_p,
    eval_eps_from_p,
)


def test_pchip_matches_scipy_and_polytrope():
    gamma = 2.0
    eos = PolytropeEOS(K=100.0, gamma=gamma)
    rho = np.geomspace(1e-10, 5e-3, 400)
    p = np.array([eos.pressure(r) for r in rho])
    eps = np.array([eos.energy_density(pi) for pi in p])

    knots, coeffs, p_min, p_max = build_pchip_table(p, eps)
    ref = PchipInterpolator(np.log(p), np.log(eps))

    p_test = np.geomspace(p_min * 1.01, p_max * 0.99, 500)
    eps_jit = np.array([eval_eps_from_p(val, knots, coeffs) for val in p_test])
    eps_ref = np.exp(ref(np.log(p_test)))

    assert np.allclose(eps_jit, eps_ref, rtol=1e-12, atol=0.0)

    cs2_jit = np.array([eval_cs2_from_p(val, knots, coeffs) for val in p_test])
    cs2_exact = gamma * p_test / (eps_ref + p_test)

    assert np.all(cs2_jit > 0.0)
    assert np.all(cs2_jit <= 1.0)
    assert np.allclose(cs2_jit, cs2_exact, rtol=1e-3, atol=0.0)