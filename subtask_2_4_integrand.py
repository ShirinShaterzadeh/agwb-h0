# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
"""Monte-Carlo mass average and cosmological AGWB integral (Subtask 2.4)."""

import numpy as np
from scipy.interpolate import interp1d

from subtask_2_2_mass_waveform import (
    bbh_primary_mass_pdf,
    bbh_mass_ratio_pdf,
    dE_GW_df,
)
from subtask_2_3_merger_rate import build_merger_rate_interpolator


G_SI = 6.67430e-11
C_SI = 299792458.0
MPC_SI = 3.085677581491367e22
GPC_SI = 1.0e3 * MPC_SI
YEAR_S = 365.25 * 24.0 * 3600.0


def critical_density(H0):
    """Critical mass density rho_c=3H0^2/(8 pi G), in kg/m^3."""
    if H0 <= 0.0:
        raise ValueError("H0 must be positive.")
    H0_si = H0 * 1e3 / MPC_SI
    return 3.0 * H0_si**2 / (8.0 * np.pi * G_SI)


def _draw_mass_samples(rng, n_samples, mass_params):
    """Draw independent m1 and q samples from the module's unnormalized PDFs."""
    params = dict(mass_params or {})
    beta_q = params.pop("beta_q", 1.1)
    m_min = params.get("m_min", 5.0)
    m_max = params.get("m_max", 87.0)
    mass_grid = np.linspace(m_min, m_max, 20000)
    density = bbh_primary_mass_pdf(mass_grid, **params)
    increments = 0.5 * (density[1:] + density[:-1]) * np.diff(mass_grid)
    cdf = np.concatenate(([0.0], np.cumsum(increments)))
    if not np.isfinite(cdf[-1]) or cdf[-1] <= 0.0:
        raise ValueError("Primary-mass PDF has zero or invalid normalization.")
    cdf /= cdf[-1]
    # Remove any repeated CDF entries caused by zero-density regions.
    keep = np.concatenate(([True], np.diff(cdf) > 0.0))
    m1 = np.interp(rng.random(n_samples), cdf[keep], mass_grid[keep])
    q = rng.random(n_samples) ** (1.0 / (beta_q + 1.0))
    return m1, q


def mc_mass_average_dE_df(f_s_grid, mass_params=None, n_samples=8000, seed=42):
    """Monte-Carlo estimate of <dE_GW/df_s> in J/Hz on a source-frequency grid.

    ``mass_params`` passes primary-mass PDF arguments (alpha, m_min, m_max,
    delta_m, mu_G, sigma_G, lambda_G) and may include ``beta_q`` for p(q).
    The returned array has the same shape/order as ``f_s_grid``.
    """
    f_s_grid = np.asarray(f_s_grid, dtype=float)
    if np.any(~np.isfinite(f_s_grid)) or np.any(f_s_grid < 0.0):
        raise ValueError("Source-frame frequencies must be finite and non-negative.")
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")

    rng = np.random.default_rng(seed)
    m1_samples, q_samples = _draw_mass_samples(rng, n_samples, mass_params)
    averages = np.zeros(f_s_grid.size, dtype=float)
    flat_f = f_s_grid.ravel()

    # Each event evaluates over the whole frequency grid, avoiding a separate
    # waveform call for every (frequency, event) pair.
    for m1, q in zip(m1_samples, q_samples):
        averages += dE_GW_df(flat_f, float(m1), float(m1 * q))
    averages /= float(n_samples)
    return averages.reshape(f_s_grid.shape)


def build_mass_average_interpolator(
    f_s_grid, mass_params=None, n_samples=8000, seed=42,
):
    """Precompute the Monte-Carlo mean spectrum and return its interpolator."""
    f_s_grid = np.asarray(f_s_grid, dtype=float)
    if f_s_grid.ndim != 1 or f_s_grid.size < 2:
        raise ValueError("f_s_grid must be a one-dimensional grid with >=2 points.")
    if np.any(np.diff(f_s_grid) <= 0.0):
        raise ValueError("f_s_grid must be strictly increasing.")
    average = mc_mass_average_dE_df(f_s_grid, mass_params, n_samples, seed)
    return interp1d(
        f_s_grid, average, kind="linear", bounds_error=False,
        fill_value=(average[0], average[-1]),
    )


def _E_flat_wcdm(z, Omega_m, w0):
    z = np.asarray(z, dtype=float)
    return np.sqrt(
        Omega_m * (1.0 + z) ** 3
        + (1.0 - Omega_m) * (1.0 + z) ** (3.0 * (1.0 + w0))
    )


def omega_gw(
    f_obs, H0, Omega_m, w0=-1.0, R0=17.9, z_max=10.0,
    mass_average_interp=None, merger_rate_interp=None,
    mass_params=None, n_samples=8000, seed=42,
    n_z=1200, n_f_s=600,
):
    """Compute dimensionless Omega_GW(f) for observed frequency/frequencies.

    Rates are converted from Gpc^-3 yr^-1 to m^-3 s^-1, H(z) to s^-1,
    and the result is divided by the critical energy density rho_c*c^2.
    Supply a precomputed ``mass_average_interp`` to reuse the expensive mass
    average across repeated calls.
    """
    f_obs = np.asarray(f_obs, dtype=float)
    if np.any(~np.isfinite(f_obs)) or np.any(f_obs <= 0.0):
        raise ValueError("Observed frequencies must be finite and positive.")
    if z_max <= 0.0 or n_z < 2:
        raise ValueError("Require z_max > 0 and n_z >= 2.")

    if merger_rate_interp is None:
        merger_rate_interp = build_merger_rate_interpolator(
            H0, Omega_m, w0, R0=R0, z_max=z_max,
        )
    z = np.linspace(0.0, z_max, n_z)
    rate_si = np.asarray(merger_rate_interp(z)) / (GPC_SI**3 * YEAR_S)
    H_si = (H0 * _E_flat_wcdm(z, Omega_m, w0)) * 1e3 / MPC_SI

    if mass_average_interp is None:
        fs_min = float(np.min(f_obs))
        fs_max = float(np.max(f_obs) * (1.0 + z_max))
        if fs_max <= fs_min:
            fs_max = fs_min * (1.0 + 1e-9)
        fs_grid = np.geomspace(fs_min, fs_max, n_f_s)
        mass_average_interp = build_mass_average_interpolator(
            fs_grid, mass_params=mass_params, n_samples=n_samples, seed=seed,
        )

    output = np.empty(f_obs.size, dtype=float)
    rho_c_energy = critical_density(H0) * C_SI**2
    for i, f in enumerate(f_obs.ravel()):
        f_source = f * (1.0 + z)
        avg_dE = np.asarray(mass_average_interp(f_source), dtype=float)
        integrand = rate_si * avg_dE / ((1.0 + z) * H_si)
        output[i] = f / rho_c_energy * np.trapz(integrand, z)
    result = output.reshape(f_obs.shape)
    return float(result) if result.ndim == 0 else result


if __name__ == "__main__":
    # Compare sample counts and estimate run-to-run Monte-Carlo scatter.
    f = np.geomspace(10.0, 1000.0, 40)
    fs = np.geomspace(f.min(), f.max() * 11.0, 600)
    rate_interp = build_merger_rate_interpolator(
        67.4, 0.315, -1.0, R0=17.9, z_max=10.0,
    )

    def calculate_with_samples(n_samples, seed):
        avg_interp = build_mass_average_interpolator(
            fs, n_samples=n_samples, seed=seed,
        )
        return omega_gw(
            f, 67.4, 0.315, -1.0, R0=17.9, z_max=10.0,
            mass_average_interp=avg_interp, merger_rate_interp=rate_interp,
        )

    omega_4000 = calculate_with_samples(4000, 42)
    omega_10000 = calculate_with_samples(10000, 42)
    higher_seed_results = np.stack([
        calculate_with_samples(10000, seed) for seed in (42, 43, 44)
    ])

    assert np.all(np.isfinite(omega_10000)) and np.all(omega_10000 >= 0.0)
    pair_change = np.abs(omega_10000 - omega_4000) / np.maximum(
        np.abs(omega_10000), 1e-300,
    )
    seed_mean = np.mean(higher_seed_results, axis=0)
    seed_std = np.std(higher_seed_results, axis=0, ddof=1)
    max_seed_spread = np.max(seed_std / np.maximum(np.abs(seed_mean), 1e-300))

    print("Omega values are finite and nonnegative.")
    print(f"Max relative change, 4,000 to 10,000 samples: {pair_change.max():.2%}")
    print(f"Max relative standard deviation across 10,000-sample seeds: {max_seed_spread:.2%}")
    print("\nf_obs [Hz]       Omega_GW (mean of 10,000-sample seeds)")
    for freq, value in zip(f, seed_mean):
        print(f"{freq:10.3f}    {value:.6e}")

    import matplotlib.pyplot as plt

    peak_index = np.argmax(seed_mean)

    plt.figure(figsize=(8, 5))
    plt.loglog(f, seed_mean, marker="o", markersize=4)
    plt.scatter(f[peak_index], seed_mean[peak_index], color="red", zorder=3)
    plt.annotate(
        f"Peak: {f[peak_index]:.1f} Hz",
       (f[peak_index], seed_mean[peak_index]),
       xytext=(10, 10),
       textcoords="offset points",
    )

    plt.xlabel("Observed frequency, f (Hz)")
    plt.ylabel(r"$\Omega_{\rm GW}(f)$")
    plt.title("Predicted AGWB spectrum")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()

# %%
import time
import numpy as np
from subtask_2_3_merger_rate import build_merger_rate_interpolator

f = np.array([25.0, 63.0, 250.0])
fs = np.geomspace(f.min(), f.max() * 11.0, 600)

# power-law rate model, R0 = 17.9 and alpha_z = 2.7
rate = build_merger_rate_interpolator(
    67.4, 0.315, -1.0, R0=(17.9, 2.7), z_max=10.0, mode="power_law"
)

t0 = time.time()
avg = build_mass_average_interpolator(fs, n_samples=4000, seed=42)
print("mass average build time (s):", time.time() - t0)

o60 = omega_gw(f, 60.0, 0.315, -1.0, mass_average_interp=avg, merger_rate_interp=rate)
o82 = omega_gw(f, 82.0, 0.315, -1.0, mass_average_interp=avg, merger_rate_interp=rate)

print("Omega_GW at 60 Hz:", o60)
print("ratio o60/o82:", o60 / o82)
print("expected (82/60)^3 =", (82 / 60) ** 3)

# %%
f = np.array([25.0, 63.0, 250.0])
fs = np.geomspace(25.0, 250.0 * 16.0, 600)
avg = build_mass_average_interpolator(fs, n_samples=4000, seed=42)

for alpha_z in (2.7, 3.5):
    for zmax in (6.0, 10.0, 15.0):
        rate = build_merger_rate_interpolator(
            67.4, 0.315, -1.0, R0=(17.9, alpha_z), z_max=zmax, mode="power_law"
        )
        o = omega_gw(f, 67.4, 0.315, -1.0, z_max=zmax,
                     mass_average_interp=avg, merger_rate_interp=rate)
        print(alpha_z, zmax, o)

# %%
