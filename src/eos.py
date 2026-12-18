import numpy as np
from numba import njit
from scipy.interpolate import PchipInterpolator

class PolytropeEOS:
    def __init__(self, K, gamma):
        self.K = K
        self.gamma = gamma

    def pressure(self, rho):
        if rho <= 0:
            return 0.0
        return self.K * (rho ** self.gamma)

    def rest_mass_density(self, P):
        if P <= 0:
            return 0.0
        return (P / self.K) ** (1.0 / self.gamma)

    def energy_density(self, P):
        if P <= 0:
            return 0.0
        rho = self.rest_mass_density(P)
        return rho + P / (self.gamma - 1.0)



def build_pchip_table(pressure, energy_density):
    order = np.argsort(pressure)
    p = pressure[order]
    eps = energy_density[order]

    mask = (p > 0.0) & (eps > 0.0)
    p = p[mask]
    eps = eps[mask]

    keep = np.concatenate(([True], np.diff(p) > 0.0))
    log_p = np.log(p[keep])
    log_eps = np.log(eps[keep])

    interp = PchipInterpolator(log_p, log_eps)
    knots = np.ascontiguousarray(interp.x, dtype=np.float64)
    coeffs = np.ascontiguousarray(interp.c, dtype=np.float64)
    return knots, coeffs, p[keep][0], p[keep][-1]


@njit
def eval_eps_from_p(p, knots, coeffs):
    lp = np.log(p)
    n = knots.shape[0]
    if lp <= knots[0]:
        idx = 0
    elif lp >= knots[n - 1]:
        idx = n - 2
    else:
        idx = np.searchsorted(knots, lp, side="right") - 1
        if idx < 0:
            idx = 0
        elif idx > n - 2:
            idx = n - 2

    dx = lp - knots[idx]
    c0 = coeffs[0, idx]
    c1 = coeffs[1, idx]
    c2 = coeffs[2, idx]
    c3 = coeffs[3, idx]
    log_eps = ((c0 * dx + c1) * dx + c2) * dx + c3
    return np.exp(log_eps)


@njit
def eval_cs2_from_p(p, knots, coeffs):
    lp = np.log(p)
    n = knots.shape[0]
    if lp <= knots[0]:
        idx = 0
    elif lp >= knots[n - 1]:
        idx = n - 2
    else:
        idx = np.searchsorted(knots, lp, side="right") - 1
        if idx < 0:
            idx = 0
        elif idx > n - 2:
            idx = n - 2

    dx = lp - knots[idx]
    c0 = coeffs[0, idx]
    c1 = coeffs[1, idx]
    c2 = coeffs[2, idx]
    c3 = coeffs[3, idx]
    log_eps = ((c0 * dx + c1) * dx + c2) * dx + c3
    dlog_eps_dlog_p = (3.0 * c0 * dx + 2.0 * c1) * dx + c2
    eps = np.exp(log_eps)
    return p / (eps * dlog_eps_dlog_p)

def load_eos_csv(filepath):
    data = np.loadtxt(filepath, delimiter=",", skiprows=1)
    p_geom = data[:, 3]
    eps_geom = data[:, 4]
    return build_pchip_table(p_geom, eps_geom)