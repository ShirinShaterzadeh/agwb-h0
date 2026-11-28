#!/usr/bin/env python
# coding: utf-8

# In[1]:


# subtask_2_1_cosmology.py
# AGWB Forward Model — Subtask 2.1: Cosmological distance and Hubble rate utilities
# Validates against astropy at the 0.01% level.

import numpy as np
from scipy import integrate
from scipy.interpolate import interp1d

# --------------------------------------------------------------------------
# Physical and unit constants
# --------------------------------------------------------------------------
C_LIGHT   = 299792.458        # speed of light in km/s
MPC_TO_M  = 3.0857e22      # 1 Mpc in metres
GYR_TO_S  = 3.1558e16      # 1 Gyr in seconds
KM_S_MPC  = 1.0 / MPC_TO_M * 1e3   # (km/s/Mpc) -> s^-1

# --------------------------------------------------------------------------
# Core cosmological functions
# --------------------------------------------------------------------------

def E(z, Omega_m, w0=-1.0):
    """
    Dimensionless Hubble rate E(z) = H(z)/H0 for a flat w-CDM cosmology.

    Parameters
    ----------
    z       : float or array   redshift
    Omega_m : float            matter density parameter
    w0      : float            dark energy equation-of-state parameter

    Returns
    -------
    float or array — E(z)
    """
    z = np.asarray(z, dtype=float)
    Omega_de = 1.0 - Omega_m   # flat universe: Omega_k = 0
    return np.sqrt(
        Omega_m  * (1.0 + z)**3
        + Omega_de * (1.0 + z)**(3.0 * (1.0 + w0))
    )


def H_of_z(z, H0, Omega_m, w0=-1.0):
    """
    Hubble rate H(z) in km/s/Mpc.
    """
    return H0 * E(z, Omega_m, w0)


def comoving_distance(z_max, H0, Omega_m, w0=-1.0, limit=500):
    """
    Comoving distance d_C(z_max) in Mpc.
    Uses scipy.integrate.quad for a single evaluation.

    d_C = (c / H0) * integral_0^z_max  dz / E(z)
    """
    integrand = lambda z: 1.0 / E(z, Omega_m, w0)
    integral, _ = integrate.quad(integrand, 0.0, z_max, limit=limit)
    return (C_LIGHT / H0) * integral


def build_comoving_distance_interpolator(H0, Omega_m, w0=-1.0,
                                          z_max=10.0, n_points=2000):
    """
    Build a fast spline interpolator for d_C(z) and dV_c/dz.
    Call this once per cosmology; the returned callables are cheap.

    Returns
    -------
    dc_interp   : callable, d_C(z)  in Mpc
    dvdz_interp : callable, dV_c/dz in Mpc^3
    """
    z_grid = np.linspace(0.0, z_max, n_points)

    # Cumulative trapezoidal integration of 1/E(z) for comoving distance
    integrand_vals = 1.0 / E(z_grid, Omega_m, w0)
    # Use cumulative Simpson integration via cumulative_trapezoid
    from scipy.integrate import cumulative_trapezoid
    dc_vals = (C_LIGHT / H0) * cumulative_trapezoid(integrand_vals, z_grid, initial=0.0)

    # dV_c/dz = 4 pi d_C^2 c / H(z)   [Mpc^3 per unit redshift]
    H_vals  = H_of_z(z_grid, H0, Omega_m, w0)
    dvdz_vals = 4.0 * np.pi * dc_vals**2 * C_LIGHT / H_vals

    dc_interp   = interp1d(z_grid, dc_vals,   kind='cubic', bounds_error=False,
                            fill_value=(dc_vals[0], dc_vals[-1]))
    dvdz_interp = interp1d(z_grid, dvdz_vals, kind='cubic', bounds_error=False,
                            fill_value=(dvdz_vals[0], dvdz_vals[-1]))

    return dc_interp, dvdz_interp


# --------------------------------------------------------------------------
# Validation against astropy
# --------------------------------------------------------------------------

def validate_cosmology(H0=67.4, Omega_m=0.315, w0=-1.0, tol=1e-4):
    """
    Cross-check comoving distances against astropy.cosmology at several
    test redshifts. Raises AssertionError if relative error > tol.
    """
    try:
        from astropy.cosmology import FlatwCDM
        cosmo = FlatwCDM(H0=H0, Om0=Omega_m, w0=w0)
    except ImportError:
        print("astropy not available — skipping cross-validation.")
        return

    test_redshifts = [0.1, 0.5, 1.0, 2.0, 5.0]
    dc_interp, dvdz_interp = build_comoving_distance_interpolator(
        H0, Omega_m, w0
    )

    print(
        f"{'z':>6}  {'check':>18}  {'ours':>14}  "
        f"{'astropy':>14}  {'rel. err':>10}"
    )

    for z in test_redshifts:
        checks = [
            (
                "H(z)",
                float(H_of_z(z, H0, Omega_m, w0)),
                cosmo.H(z).value,  # km/s/Mpc
            ),
            (
                "d_C quad",
                float(comoving_distance(z, H0, Omega_m, w0)),
                cosmo.comoving_distance(z).value,  # Mpc
            ),
            (
                "d_C interp",
                float(dc_interp(z)),
                cosmo.comoving_distance(z).value,  # Mpc
            ),
            (
                "dV_c/dz",
                float(dvdz_interp(z)),
                4.0 * np.pi * cosmo.differential_comoving_volume(z).value,
                # Mpc^3 per unit redshift, integrated over the full sky
            ),
        ]

        for label, ours, astropy in checks:
            rel_err = abs(ours - astropy) / abs(astropy)
            status = "OK" if rel_err < tol else "FAIL"
            print(
                f"{z:6.1f}  {label:>18}  {ours:14.6g}  "
                f"{astropy:14.6g}  {rel_err:10.2e}  {status}"
            )
            assert rel_err < tol, (
                f"{label} error at z={z}: {rel_err:.2e} > tol={tol}"
            )

    print("Subtask 2.1 validation: PASSED\n")


if __name__ == "__main__":
    validate_cosmology()

import os
print(os.getcwd())


# In[ ]:




