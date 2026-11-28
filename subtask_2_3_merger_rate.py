#!/usr/bin/env python
# coding: utf-8

# In[3]:


# subtask_2_3_merger_rate.py
# AGWB Forward Model — Subtask 2.3: BBH merger rate density R(z)
#
# References:
#   Madau & Dickinson 2014, ARA&A 52, 415
#   Vitale et al. 2019, PRD 100, 123002
#   Abbott et al. 2023, PRX 13, 011048  — R0 = 17.9 Gpc^-3 yr^-1

"""BBH merger-rate density models for the AGWB forward model.

The SFR-delay option convolves the Madau-Dickinson cosmic star-formation
history with a log-normal binary delay-time distribution. The power-law option
is a phenomenological alternative.
"""

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import interp1d


GYR_TO_S = 3.1558e16
MPC_TO_M = 3.0857e22


def _dimensionless_hubble(z, Omega_m, w0):
    """Flat-wCDM E(z) = H(z)/H0, matching Subtask 2.1's convention."""
    z = np.asarray(z, dtype=float)
    Omega_de = 1.0 - Omega_m
    return np.sqrt(
        Omega_m * (1.0 + z) ** 3
        + Omega_de * (1.0 + z) ** (3.0 * (1.0 + w0))
    )


def sfr_madau_dickinson(z):
    """Unnormalized Madau-Dickinson (2014) cosmic SFR shape."""
    z = np.asarray(z, dtype=float)
    return (1.0 + z) ** 2.7 / (1.0 + ((1.0 + z) / 2.9) ** 5.6)


def _age_at_z(z, H0, Omega_m, w0, E_func):
    """Cosmic age at redshift z in Gyr, integrating the flat-wCDM history."""
    H0_s = H0 * 1e3 / MPC_TO_M
    integral, _ = quad(
        lambda zp: 1.0 / ((1.0 + zp) * float(E_func(zp))),
        z, np.inf, limit=300,
    )
    return integral / H0_s / GYR_TO_S


def _build_age_interpolator(H0, Omega_m, w0, E_func, z_max=15.0, n=600):
    """Return a fast callable for cosmic age t(z) in Gyr."""
    z_grid = np.linspace(0.0, z_max, n)
    H0_inv_s = 1.0 / (H0 * 1e3 / MPC_TO_M)
    ages = np.array([
        quad(
            lambda zp: 1.0 / ((1.0 + zp) * float(E_func(zp))),
            z, np.inf, limit=300,
        )[0] * H0_inv_s / GYR_TO_S
        for z in z_grid
    ])
    return interp1d(
        z_grid, ages, kind="cubic", bounds_error=False,
        fill_value=(ages[0], ages[-1]),
    )


def _z_from_age(age_gyr, age_interp, z_grid):
    """Invert the monotone cosmic-age table; clamp beyond its redshift range."""
    ages = np.asarray(age_interp(z_grid), dtype=float)
    # Reverse the arrays so age is increasing for interp1d.
    return float(interp1d(
        ages[::-1], z_grid[::-1], kind="linear", bounds_error=False,
        fill_value=(z_grid[-1], z_grid[0]),
    )(age_gyr))


def _lognorm_delay_pdf(td, mu_td=2.9, sigma_td=0.2):
    """Log-normal delay-time density in Gyr^-1, for td > 0."""
    td = np.asarray(td, dtype=float)
    safe_td = np.maximum(td, np.finfo(float).tiny)
    return np.where(
        td > 0.0,
        np.exp(-0.5 * ((np.log(safe_td) - np.log(mu_td)) / sigma_td) ** 2)
        / (safe_td * sigma_td * np.sqrt(2.0 * np.pi)),
        0.0,
    )


def build_merger_rate_interpolator(
    H0, Omega_m, w0=-1.0, R0=17.9, mu_td=2.9, sigma_td=0.2,
    td_min=0.05, td_max=14.0, z_max=10.0, n_z=600, mode="sfr_delay",
):
    """Build R(z) in Gpc^-3 yr^-1 for the selected rate-evolution model.

    ``mode='sfr_delay'`` convolves the Madau-Dickinson SFR with a log-normal
    delay-time distribution and normalizes the result to R(z=0)=R0.
    ``mode='power_law'`` accepts ``R0=(R0_value, kappa)`` and uses
    R(z)=R0_value*(1+z)**kappa (or kappa=2.7 when only a scalar is passed).
    """
    if H0 <= 0.0:
        raise ValueError("H0 must be positive.")
    if not 0.0 < Omega_m < 1.0:
        raise ValueError("Omega_m must lie strictly between 0 and 1.")
    if n_z < 4 or z_max <= 0.0:
        raise ValueError("Require z_max > 0 and n_z >= 4.")
    if td_min <= 0.0 or td_max <= td_min or mu_td <= 0.0 or sigma_td <= 0.0:
        raise ValueError("Delay-time parameters and bounds must be positive and ordered.")

    z_grid = np.linspace(0.0, z_max, n_z)
    if mode == "power_law":
        if isinstance(R0, (list, tuple)):
            R0_val, kappa = R0
        else:
            R0_val, kappa = R0, 2.7
        if R0_val < 0.0:
            raise ValueError("R0 must be non-negative.")
        R_vals = R0_val * (1.0 + z_grid) ** kappa
    elif mode == "sfr_delay":
        if not np.isscalar(R0) or R0 < 0.0:
            raise ValueError("For sfr_delay mode, R0 must be a non-negative scalar.")

        E_func = lambda z: _dimensionless_hubble(z, Omega_m, w0)
        z_age_max = max(50.0, z_max + 5.0)
        age_interp = _build_age_interpolator(
            H0, Omega_m, w0, E_func, z_max=z_age_max, n=1200,
        )
        z_fine = np.linspace(0.0, z_age_max, 2400)
        ages_fine = np.asarray(age_interp(z_fine), dtype=float)
        # np.interp requires increasing ages; cosmic age decreases with z.
        age_axis = ages_fine[::-1]
        redshift_axis = z_fine[::-1]
        gl_nodes, gl_weights = np.polynomial.legendre.leggauss(128)

        def rate_shape_at_merger(z_merger):
            age_merger = float(age_interp(z_merger))
            upper = min(td_max, age_merger)
            if upper <= td_min:
                return 0.0

            # Integrate in u = ln(td/mu_td)/sigma_td. In this variable the
            # log-normal measure is a standard normal, so fixed Gauss-Legendre
            # quadrature resolves the narrow delay distribution reliably.
            u_low = max(np.log(td_min / mu_td) / sigma_td, -12.0)
            u_high = min(np.log(upper / mu_td) / sigma_td, 12.0)
            if u_high <= u_low:
                return 0.0
            half_width = 0.5 * (u_high - u_low)
            midpoint = 0.5 * (u_high + u_low)
            u = midpoint + half_width * gl_nodes
            td = mu_td * np.exp(sigma_td * u)

            # Formation precedes merger: t_form = t_merger - t_delay.
            age_form = age_merger - td
            z_form = np.interp(age_form, age_axis, redshift_axis)
            sfr = sfr_madau_dickinson(z_form)
            standard_normal = np.exp(-0.5 * u**2) / np.sqrt(2.0 * np.pi)
            return float(half_width * np.sum(gl_weights * sfr * standard_normal))

        R_shape = np.array([rate_shape_at_merger(z) for z in z_grid])
        R_shape = np.maximum(R_shape, 0.0)
        R0_raw = float(R_shape[0])
        if R0_raw <= 0.0:
            raise ValueError("Delay model gives zero local rate; check delay bounds.")
        R_vals = R_shape * (float(R0) / R0_raw)
    else:
        raise ValueError("mode must be 'sfr_delay' or 'power_law'.")

    return interp1d(
        z_grid, R_vals, kind="cubic", bounds_error=False,
        fill_value=(R_vals[0], R_vals[-1]),
    )


def validate_merger_rate(H0=67.4, Omega_m=0.315, w0=-1.0, R0=17.9):
    """Check local normalization, positivity, and plausible peak location."""
    R_interp = build_merger_rate_interpolator(H0, Omega_m, w0, R0=R0)
    z_test = np.linspace(0.0, 8.0, 200)
    R_test = np.asarray(R_interp(z_test))
    assert np.all(np.isfinite(R_test)), "Non-finite merger rate."
    assert np.all(R_test > 0.0), "Merger rate must be positive over the tested range."

    R0_out = float(R_interp(0.0))
    assert abs(R0_out - R0) / R0 < 0.01, (
        f"R(0) = {R0_out:.2f}, expected {R0:.2f}"
    )
    z_peak = float(z_test[np.argmax(R_test)])
    assert 0.5 < z_peak < 4.0, f"R(z) peak at z={z_peak:.2f}, expected 0.5–4.0"

    print(f"R(0) = {R0_out:.2f} Gpc^-3 yr^-1 (target {R0:.2f})")
    print(f"R(z) peaks at z = {z_peak:.2f}")
    print("Subtask 2.3 validation: PASSED")


if __name__ == "__main__":
    validate_merger_rate()


# In[ ]:




