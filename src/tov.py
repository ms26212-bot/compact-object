import numpy as np
from numba import njit
from src.eos import eval_eps_from_p


def tov_rhs(r, state, eos, newtonian=False):
    P, m = state
    if P <= 0.0:
        return np.array([0.0, 0.0])

    if newtonian:
        rho = eos.rest_mass_density(P)
        dm_dr = 4.0 * np.pi * (r ** 2) * rho
        dP_dr = -(rho * m) / (r ** 2)
    else:
        eps = eos.energy_density(P)
        dm_dr = 4.0 * np.pi * (r ** 2) * eps
        denom = r * (r - 2.0 * m)
        if denom <= 0.0:
            raise ValueError(f"Horizon encountered at r={r:.4e}, m={m:.4e}")
        dP_dr = -((eps + P) * (m + 4.0 * np.pi * (r ** 3) * P)) / denom

    return np.array([dP_dr, dm_dr])


def initial_state(r0, P_c, eos, newtonian=False):
    if newtonian:
        rho_c = eos.rest_mass_density(P_c)
        m0 = (4.0 / 3.0) * np.pi * (r0 ** 3) * rho_c
        P0 = P_c - (2.0 / 3.0) * np.pi * (rho_c ** 2) * (r0 ** 2)
    else:
        eps_c = eos.energy_density(P_c)
        m0 = (4.0 / 3.0) * np.pi * (r0 ** 3) * eps_c
        P0 = P_c - (2.0 / 3.0) * np.pi * (eps_c + P_c) * (eps_c + 3.0 * P_c) * (r0 ** 2)

    return np.array([P0, m0])


def rk4_step(func, r, y, h, *args):
    k1 = func(r, y, *args)
    k2 = func(r + 0.5 * h, y + 0.5 * h * k1, *args)
    k3 = func(r + 0.5 * h, y + 0.5 * h * k2, *args)
    k4 = func(r + h, y + h * k3, *args)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_star(
    P_c,
    eos,
    newtonian=False,
    r0=1e-4,
    h_init=1e-3,
    rtol=1e-8,
    atol=1e-12,
    P_surface_ratio=1e-10,
    max_steps=200_000,
):
    P_floor = P_c * P_surface_ratio
    r = r0
    y = initial_state(r0, P_c, eos, newtonian=newtonian)
    h = h_init

    radii = [r]
    pressures = [y[0]]
    masses = [y[1]]

    for _ in range(max_steps):
        if y[0] <= P_floor:
            break

        try:
            y_full = rk4_step(tov_rhs, r, y, h, eos, newtonian)
            y_half = rk4_step(tov_rhs, r, y, 0.5 * h, eos, newtonian)
            y_double = rk4_step(tov_rhs, r + 0.5 * h, y_half, 0.5 * h, eos, newtonian)
        except ValueError:
            h *= 0.5
            continue

        diff = (y_double - y_full) / 15.0
        y_next = y_double + diff

        if y_full[0] <= 0.0 or y_double[0] <= 0.0 or y_next[0] <= 0.0:
            h *= 0.5
            if h < 1e-12:
                break
            continue

        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_double))
        err_norm = np.max(np.abs(diff) / scale)

        if err_norm <= 1.0:
            y = y_next
            r += h
            radii.append(r)
            pressures.append(y[0])
            masses.append(y[1])

            factor = 5.0 if err_norm == 0.0 else min(5.0, 0.9 * (err_norm ** -0.2))
            h *= factor
        else:
            h *= max(0.1, 0.9 * (err_norm ** -0.25))

    return {
        "R": radii[-1],
        "M": masses[-1],
        "r": np.array(radii),
        "P": np.array(pressures),
        "m": np.array(masses),
    }

@njit
def _rhs_poly(r, P, m, K, gamma, newtonian):
    if P <= 0.0:
        return 0.0, 0.0

    rho = (P / K) ** (1.0 / gamma)
    if newtonian:
        return -(rho * m) / (r ** 2), 4.0 * np.pi * (r ** 2) * rho

    eps = rho + P / (gamma - 1.0)
    denom = r * (r - 2.0 * m)
    if denom <= 0.0:
        return np.nan, np.nan

    dP_dr = -((eps + P) * (m + 4.0 * np.pi * (r ** 3) * P)) / denom
    dm_dr = 4.0 * np.pi * (r ** 2) * eps
    return dP_dr, dm_dr


@njit
def _rk4_poly(r, P, m, h, K, gamma, newtonian):
    k1_P, k1_m = _rhs_poly(r, P, m, K, gamma, newtonian)
    k2_P, k2_m = _rhs_poly(r + 0.5 * h, P + 0.5 * h * k1_P, m + 0.5 * h * k1_m, K, gamma, newtonian)
    k3_P, k3_m = _rhs_poly(r + 0.5 * h, P + 0.5 * h * k2_P, m + 0.5 * h * k2_m, K, gamma, newtonian)
    k4_P, k4_m = _rhs_poly(r + h, P + h * k3_P, m + h * k3_m, K, gamma, newtonian)
    P_new = P + (h / 6.0) * (k1_P + 2.0 * k2_P + 2.0 * k3_P + k4_P)
    m_new = m + (h / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m)
    return P_new, m_new


@njit
def integrate_star_poly_jit(
    P_c,
    K,
    gamma,
    newtonian=False,
    r0=1e-4,
    h_init=1e-3,
    rtol=1e-8,
    atol=1e-12,
    P_surface_ratio=1e-10,
    max_steps=200_000,
):
    P_floor = P_c * P_surface_ratio
    r = r0
    h = h_init

    rho_c = (P_c / K) ** (1.0 / gamma)
    if newtonian:
        m = (4.0 / 3.0) * np.pi * (r0 ** 3) * rho_c
        P = P_c - (2.0 / 3.0) * np.pi * (rho_c ** 2) * (r0 ** 2)
    else:
        eps_c = rho_c + P_c / (gamma - 1.0)
        m = (4.0 / 3.0) * np.pi * (r0 ** 3) * eps_c
        P = P_c - (2.0 / 3.0) * np.pi * (eps_c + P_c) * (eps_c + 3.0 * P_c) * (r0 ** 2)

    for _ in range(max_steps):
        if P <= P_floor:
            break

        P_full, m_full = _rk4_poly(r, P, m, h, K, gamma, newtonian)
        P_half, m_half = _rk4_poly(r, P, m, 0.5 * h, K, gamma, newtonian)
        P_double, m_double = _rk4_poly(r + 0.5 * h, P_half, m_half, 0.5 * h, K, gamma, newtonian)

        dP = (P_double - P_full) / 15.0
        dm = (m_double - m_full) / 15.0
        P_next = P_double + dP
        m_next = m_double + dm

        if not (P_full > 0.0 and P_double > 0.0 and P_next > 0.0):
            h *= 0.5
            if h < 1e-12:
                break
            continue

        err_P = abs(dP) / (atol + rtol * max(abs(P), abs(P_double)))
        err_m = abs(dm) / (atol + rtol * max(abs(m), abs(m_double)))
        err_norm = max(err_P, err_m)

        if err_norm <= 1.0:
            P, m = P_next, m_next
            r += h
            h *= 5.0 if err_norm == 0.0 else min(5.0, 0.9 * (err_norm ** -0.2))
        else:
            h *= max(0.1, 0.9 * (err_norm ** -0.25))

    return r, m


@njit
def sweep_polytrope_jit(P_c_array, K, gamma, newtonian=False):
    n = len(P_c_array)
    R_arr = np.empty(n)
    M_arr = np.empty(n)
    for i in range(n):
        R_arr[i], M_arr[i] = integrate_star_poly_jit(P_c_array[i], K, gamma, newtonian)
    return R_arr, M_arr

@njit
def _rhs_tab(r, m, p, knots, coeffs):
    if p <= 0.0 or r <= 2.0 * m:
        return 0.0, 0.0
    eps = eval_eps_from_p(p, knots, coeffs)
    dm = 4.0 * np.pi * r * r * eps
    dp = -(eps + p) * (m + 4.0 * np.pi * r * r * r * p) / (r * (r - 2.0 * m))
    return dm, dp


@njit
def _rk4_tab(r, m, p, h, knots, coeffs):
    k1m, k1p = _rhs_tab(r, m, p, knots, coeffs)
    k2m, k2p = _rhs_tab(r + 0.5 * h, m + 0.5 * h * k1m, p + 0.5 * h * k1p, knots, coeffs)
    k3m, k3p = _rhs_tab(r + 0.5 * h, m + 0.5 * h * k2m, p + 0.5 * h * k2p, knots, coeffs)
    k4m, k4p = _rhs_tab(r + h, m + h * k3m, p + h * k3p, knots, coeffs)
    return (
        m + (h / 6.0) * (k1m + 2.0 * k2m + 2.0 * k3m + k4m),
        p + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p),
    )


@njit
def integrate_star_tab_jit(p_c, knots, coeffs, p_min, h=1e-3, r_max=100.0):
    p_surface = 1.05 * p_min
    if p_c <= p_surface:
        return 0.0, 0.0

    eps_c = eval_eps_from_p(p_c, knots, coeffs)
    r = 1e-4
    m = (4.0 / 3.0) * np.pi * r * r * r * eps_c
    p = p_c - (2.0 * np.pi / 3.0) * (eps_c + p_c) * (eps_c + 3.0 * p_c) * r * r

    while r < r_max:
        if r <= 2.0 * m:
            return np.nan, np.nan
        m_new, p_new = _rk4_tab(r, m, p, h, knots, coeffs)
        if p_new <= p_surface:
            frac = (p - p_surface) / (p - p_new)
            return r + frac * h, m + frac * (m_new - m)
        r += h
        m = m_new
        p = p_new

    return np.nan, np.nan


@njit
def sweep_tabulated_jit(p_c_values, knots, coeffs, p_min, h=1e-3):
    n = p_c_values.shape[0]
    radii = np.empty(n, dtype=np.float64)
    masses = np.empty(n, dtype=np.float64)
    for i in range(n):
        radii[i], masses[i] = integrate_star_tab_jit(p_c_values[i], knots, coeffs, p_min, h)
    return radii, masses