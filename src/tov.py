# src/tov.py
import numpy as np


def tov_rhs(r, state, eos):
    m, P = state
    if P <= 0.0 or r <= 0.0:
        return np.array([0.0, 0.0])

    eps = eos.energy_density(P)
    dm_dr = 4.0 * np.pi * (r ** 2) * eps
    dP_dr = -((eps + P) * (m + 4.0 * np.pi * (r ** 3) * P)) / (r * (r - 2.0 * m))
    return np.array([dm_dr, dP_dr])


def solve_tov(rho_c, eos, r0=1e-5, dr=1e-3, r_max=50.0):
    P_c = eos.pressure(rho_c)
    eps_c = eos.energy_density(P_c)

    r = r0
    m = (4.0 / 3.0) * np.pi * (r0 ** 3) * eps_c
    P = P_c
    state = np.array([m, P])

    P_surface = 1e-12 * P_c
    r_list = [r]
    m_list = [m]
    P_list = [P]

    while P > P_surface and r < r_max:
        k1 = tov_rhs(r, state, eos)
        k2 = tov_rhs(r + 0.5 * dr, state + 0.5 * dr * k1, eos)
        k3 = tov_rhs(r + 0.5 * dr, state + 0.5 * dr * k2, eos)
        k4 = tov_rhs(r + dr, state + dr * k3, eos)

        next_state = state + (dr / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        m_next, P_next = next_state

        if P_next <= P_surface:
            frac = (P - P_surface) / (P - P_next)
            R = r + frac * dr
            M = m + frac * (m_next - m)
            r_list.append(R)
            m_list.append(M)
            P_list.append(0.0)
            return M, R, np.array(r_list), np.array(m_list), np.array(P_list)

        r += dr
        state = next_state
        m, P = m_next, P_next
        r_list.append(r)
        m_list.append(m)
        P_list.append(P)

    raise RuntimeError("Solver reached r_max before finding the stellar surface.")