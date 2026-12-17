import numpy as np
from scipy.integrate import solve_ivp

from src.eos import PolytropeEOS
from src.tov import initial_state, integrate_star, tov_rhs


def scipy_star(P_c, eos, newtonian=False):
    r0 = 1e-4
    P_floor = P_c * 1e-10
    y0 = initial_state(r0, P_c, eos, newtonian=newtonian)

    def hit_surface(r, y):
        return y[0] - P_floor

    hit_surface.terminal = True
    hit_surface.direction = -1

    sol = solve_ivp(
        lambda r, y: tov_rhs(r, y, eos, newtonian=newtonian),
        (r0, 1e4),
        y0,
        method="DOP853",
        events=hit_surface,
        rtol=1e-10,
        atol=1e-13,
    )
    return sol.t[-1], sol.y[1, -1]


def test_matches_scipy():
    eos = PolytropeEOS(K=100.0, gamma=2.0)
    P_c = 1.28e-3

    for newtonian in (False, True):
        res = integrate_star(P_c, eos, newtonian=newtonian, rtol=1e-9, atol=1e-12)
        R_ref, M_ref = scipy_star(P_c, eos, newtonian=newtonian)

        assert np.isclose(res["R"], R_ref, rtol=1e-4)
        assert np.isclose(res["M"], M_ref, rtol=1e-6)
        assert np.all(res["P"] > 0.0)
        assert res["P"][-1] <= P_c * 1e-10
        assert np.all(np.diff(res["r"]) > 0.0)


def test_newtonian_gamma2_exact():
    K = 100.0
    eos = PolytropeEOS(K=K, gamma=2.0)
    P_c = 1e-3
    rho_c = eos.rest_mass_density(P_c)

    res = integrate_star(P_c, eos, newtonian=True, rtol=1e-9, atol=1e-12)

    R_exact = np.sqrt(np.pi * K / 2.0)
    M_exact = (4.0 / np.pi) * (R_exact ** 3) * rho_c

    assert np.isclose(res["R"], R_exact, rtol=1e-4)
    assert np.isclose(res["M"], M_exact, rtol=1e-4)


def test_newtonian_limit_and_gr_suppression():
    eos = PolytropeEOS(K=100.0, gamma=2.0)

    low_gr = integrate_star(1e-7, eos, newtonian=False)
    low_nt = integrate_star(1e-7, eos, newtonian=True)
    assert np.isclose(low_gr["M"], low_nt["M"], rtol=5e-2)

    high_gr = integrate_star(5e-3, eos, newtonian=False)
    high_nt = integrate_star(5e-3, eos, newtonian=True)
    assert high_gr["M"] < high_nt["M"]