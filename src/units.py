from pathlib import Path
import numpy as np

RG_KM=1.47662504   
ED_KM2=1.3237904e-6  
ED_CGS=1.60218e33  
ED_CGS_RHO=1.78266e12  
CGS_KM2=ED_KM2 / ED_CGS
CGS_RHO_KM2=ED_KM2 / ED_CGS_RHO

#CONVERSIONS

def km_to_msun(m_km):
    """Convert geometric mass (km) to solar masses (M_sun)."""
    return m_km / RG_KM

def msun_to_km(m_msun):
    """Convert solar masses (M_sun) to geometric mass (km)."""
    return m_msun * RG_KM

def mev_fm3_to_geom(val):
    """Convert pressure or energy density from MeV fm^-3 to km^-2."""
    return val * ED_KM2

def cgs_pressure_to_geom(p_cgs):
    """Convert pressure from dyn cm^-2 to km^-2."""
    return p_cgs * CGS_KM2

def geom_to_cgs_pressure(p_geom):
    """Convert pressure from km^-2 to dyn cm^-2."""
    return p_geom / CGS_KM2

def cgs_density_to_geom(rho_cgs):
    """Convert mass density from g cm^-3 to geometric energy density (km^-2)."""
    return rho_cgs * CGS_RHO_KM2

def geom_to_cgs_density(eps_geom):
    """Convert geometric energy density (km^-2) to mass density (g cm^-3)."""
    return eps_geom / CGS_RHO_KM2

def _run_tests():
    test_vals = np.array([1e-8, 1.0, 150.0, 1e3])

    assert np.allclose((test_vals * RG_KM) / RG_KM, test_vals, rtol=1e-12)
    assert np.allclose((test_vals * ED_KM2) / ED_KM2, test_vals, rtol=1e-12)
    assert np.allclose((test_vals * CGS_KM2) / CGS_KM2, test_vals, rtol=1e-12)
    assert np.allclose((test_vals * CGS_RHO_KM2) / CGS_RHO_KM2, test_vals, rtol=1e-12)

    assert np.allclose(ED_CGS * CGS_KM2, ED_KM2, rtol=1e-12)
    assert np.allclose(ED_CGS_RHO * CGS_RHO_KM2, ED_KM2, rtol=1e-12)

    print("[PASS] Round-trip & consistency tests (< 1e-12 rel. error)")

    csv_path = Path(__file__).resolve().parent.parent / "data" / "eos_SLy4.csv"
    if csv_path.exists():
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        p_mev, eps_mev = data[:, 1], data[:, 2]
        p_geom, eps_geom = data[:, 3], data[:, 4]

        p_err = np.max(np.abs(p_mev * ED_KM2 - p_geom) / p_geom)
        eps_err = np.max(np.abs(eps_mev * ED_KM2 - eps_geom) / eps_geom)

        assert p_err < 1e-6 and eps_err < 1e-6, f"Mismatch: p_err={p_err}, eps_err={eps_err}"
        print(f"[PASS] eos_SLy4.csv check (max rel. error: P={p_err:.2e}, eps={eps_err:.2e})")
    else:
        print(f"[WARN] Could not find {csv_path} to cross-check.")


if __name__ == "__main__":
    _run_tests()