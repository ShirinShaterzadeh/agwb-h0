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

# %%


# subtask_2_2_mass_waveform.py
# AGWB Forward Model — Subtask 2.2: BBH mass function and IMRPhenomD energy spectrum
#
# References:
#   Khan et al. 2016, PRD 93, 044007   — IMRPhenomD
#   Ajith et al. 2008, PRD 77, 104017  — inspiral-merger-ringdown template
#   Abbott et al. 2023, PRX 13, 011048 — LVK O3b population (mass function

"""BBH mass distributions and a nonspinning Ajith-style energy spectrum.

The phenomenological frequency fits and waveform amplitude prescription are
those of Ajith et al. (2008). This is a simplified energy-spectrum model; it
is not the later IMRPhenomD waveform model.
"""

import numpy as np


# Physical constants in SI.
G_SI = 6.67430e-11       # m^3 kg^-1 s^-2
C_SI = 299792458.0       # m/s
M_SUN = 1.98847e30       # kg


def smoothing_function(m, m_min, delta_m):
    """LVK-style smooth turn-on from zero to one over [m_min, m_min+delta_m]."""
    m = np.asarray(m, dtype=float)
    if delta_m <= 0:
        return (m >= m_min).astype(float)

    x = (m - m_min) / delta_m
    result = np.zeros_like(x)
    result[x >= 1.0] = 1.0
    interior = (x > 0.0) & (x < 1.0)
    xi = x[interior]
    exponent = 1.0 / xi + 1.0 / (xi - 1.0)
    result[interior] = 1.0 / (1.0 + np.exp(np.clip(exponent, -745.0, 709.0)))
    return result


'''def bbh_primary_mass_pdf(
    m1, alpha=3.5, m_min=5.0, m_max=87.0, delta_m=4.0,
    mu_G=34.0, sigma_G=5.0, lambda_G=0.03,
):
    """Unnormalized LVK-style power-law plus Gaussian-peak primary-mass shape."""
    m1 = np.asarray(m1, dtype=float)
    positive = m1 > 0.0
    safe_m1 = np.where(positive, m1, 1.0)
    gaussian = np.exp(-0.5 * ((safe_m1 - mu_G) / sigma_G) ** 2)
    shape = safe_m1 ** (-alpha) * (1.0 + lambda_G * gaussian)
    shape *= smoothing_function(safe_m1, m_min, delta_m)
    valid = positive & (m1 <= m_max)
    return np.where(valid, shape, 0.0)
'''

#LVK powerlaw+peak mass waveform function

def bbh_primary_mass_pdf(
    m1, alpha=3.5, m_min=5.0, m_max=87.0, delta_m=4.0,
    mu_G=34.0, sigma_G=5.0, lambda_G=0.03,
):
    """LVK 'Power Law + Peak' primary-mass shape (Abbott et al. 2023):
    [(1 - lambda_G) P(m1) + lambda_G G(m1)] * S(m1).
    P is a power law normalized on [m_min, m_max]; G is a Gaussian normalized
    over the real line (the part below m_min is negligible for the allowed
    mu_G, sigma_G). The product with S is left unnormalized; the sampler
    normalizes it numerically."""
    m1 = np.asarray(m1, dtype=float)
    positive = m1 > 0.0
    safe_m1 = np.where(positive, m1, 1.0)

    if alpha == 1.0:
        pl_norm = np.log(m_max / m_min)
    else:
        pl_norm = (m_max ** (1.0 - alpha) - m_min ** (1.0 - alpha)) / (1.0 - alpha)
    powerlaw = safe_m1 ** (-alpha) / pl_norm
    gaussian = np.exp(-0.5 * ((safe_m1 - mu_G) / sigma_G) ** 2) / (sigma_G * np.sqrt(2.0 * np.pi))

    shape = (1.0 - lambda_G) * powerlaw + lambda_G * gaussian
    shape *= smoothing_function(safe_m1, m_min, delta_m)
    valid = positive & (m1 <= m_max)
    return np.where(valid, shape, 0.0)

def bbh_mass_ratio_pdf(q, beta_q=1.1):
    """Unnormalized mass-ratio shape p(q) proportional to q**beta_q."""
    q = np.asarray(q, dtype=float)
    valid = (q > 0.0) & (q <= 1.0)
    safe_q = np.where(valid, q, 1.0)
    return np.where(valid, safe_q**beta_q, 0.0)


def _ajith2008_frequencies(m1_msun, m2_msun):
    """Return (merger, ringdown, width, cutoff) fitted frequencies in Hz."""
    if m1_msun <= 0.0 or m2_msun <= 0.0:
        raise ValueError("Component masses must be positive.")

    total_mass_kg = (m1_msun + m2_msun) * M_SUN
    eta = (m1_msun * m2_msun) / (m1_msun + m2_msun) ** 2
    total_mass_seconds = G_SI * total_mass_kg / C_SI**3

    # Table I of Ajith et al. (2008): a*eta^2 + b*eta + c,
    # divided by pi times the total-mass time.
    fits = {
        "merger": (2.9740e-1, 4.4810e-2, 9.5560e-2),
        "ringdown": (5.9411e-1, 8.9794e-2, 1.9111e-1),
        "width": (5.0801e-1, 7.7515e-2, 2.2369e-2),
        "cutoff": (8.4845e-1, 1.2848e-1, 2.7299e-1),
    }

    def fitted_frequency(coefficients):
        a, b, c = coefficients
        return (a * eta**2 + b * eta + c) / (np.pi * total_mass_seconds)

    return tuple(fitted_frequency(fits[key]) for key in ("merger", "ringdown", "width", "cutoff"))


def _lorentzian(f, f0, sigma):
    """Ajith Lorentzian L(f; f0, sigma), normalized as in the fit."""
    return sigma / (2.0 * np.pi * ((f - f0) ** 2 + sigma**2 / 4.0))


def dE_GW_df(f_s, m1_msun, m2_msun):
    """Source-frame dE_GW/df_s in J/Hz using the Ajith 2008 amplitude shape."""
    if m1_msun <= 0.0 or m2_msun <= 0.0:
        raise ValueError("Component masses must be positive.")
    f_s = np.asarray(f_s, dtype=float)
    M_kg = (m1_msun + m2_msun) * M_SUN
    Mc_kg = ((m1_msun * m2_msun) ** (3.0 / 5.0) / (m1_msun + m2_msun) ** (1.0 / 5.0)) * M_SUN

    f_merg, f_ring, sigma, f_cut = _ajith2008_frequencies(m1_msun, m2_msun)
    # Newtonian inspiral energy spectrum; mass values are converted to kg.
    prefactor = (np.pi ** (2.0 / 3.0) / 3.0) * G_SI ** (2.0 / 3.0) * Mc_kg ** (5.0 / 3.0)
    safe_f = np.maximum(f_s, np.finfo(float).tiny)
    inspiral = prefactor * safe_f ** (-1.0 / 3.0)
    merger = inspiral * (safe_f / f_merg)

    # Match the Lorentzian strain amplitude continuously to the merger
    # amplitude at f_ring, then convert the squared amplitude ratio to energy.
    lorentzian_weight = (np.pi * sigma / 2.0) * (f_ring / f_merg) ** (-2.0 / 3.0)
    ring_f = np.maximum(safe_f, f_ring)
    ring_strain_shape = lorentzian_weight * _lorentzian(ring_f, f_ring, sigma)
    inspiral_strain_shape = (ring_f / f_merg) ** (-7.0 / 6.0)
    ringdown = inspiral * (ring_strain_shape / inspiral_strain_shape) ** 2

    spectrum = np.where(
        safe_f < f_merg,
        inspiral,
        np.where(safe_f < f_ring, merger, np.where(safe_f < f_cut, ringdown, 0.0)),
    )
    return np.where(f_s > 0.0, spectrum, 0.0)


def validate_mass_waveform():
    """Validate distribution shapes and key properties of the energy spectrum."""

    def trapezoid(y, x):
        return np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))

    # The PDFs are deliberately returned unnormalized; check their finite
    # positive normalization integrals and that normalization is well-defined.
    m_grid = np.linspace(0.0, 100.0, 10001)
    pdf = bbh_primary_mass_pdf(m_grid)
    norm = trapezoid(pdf, m_grid)
    assert np.all(np.isfinite(pdf)) and np.all(pdf >= 0.0)
    assert np.isfinite(norm) and norm > 0.0
    assert np.all(pdf[m_grid < 5.0] == 0.0)
    assert np.all(pdf[m_grid > 87.0] == 0.0)
    normalized_mass_pdf = pdf / norm
    assert np.isclose(trapezoid(normalized_mass_pdf, m_grid), 1.0, rtol=1e-8)

    q_grid = np.linspace(0.0, 1.0, 10001)
    q_pdf = bbh_mass_ratio_pdf(q_grid)
    q_norm = trapezoid(q_pdf, q_grid)
    assert np.all(np.isfinite(q_pdf)) and np.all(q_pdf >= 0.0)
    assert np.isclose(q_norm, 1.0 / (1.1 + 1.0), rtol=1e-6)
    normalized_q_pdf = q_pdf / q_norm
    assert np.isclose(trapezoid(normalized_q_pdf, q_grid), 1.0, rtol=1e-8)
    assert bbh_mass_ratio_pdf(-0.1) == 0.0
    assert bbh_mass_ratio_pdf(1.1) == 0.0

    # Spectrum checks for a fiducial equal-mass binary.
    f_grid = np.logspace(-2, 3, 2000)
    spectrum = dE_GW_df(f_grid, 30.0, 30.0)
    assert np.all(np.isfinite(spectrum)) and np.all(spectrum >= 0.0)
    assert dE_GW_df(0.0, 30.0, 30.0) == 0.0
    total_energy = trapezoid(spectrum, f_grid)
    radiated_energy_bound = 0.25 * 60.0 * M_SUN * C_SI**2
    assert total_energy < radiated_energy_bound

    f_merg, f_ring, sigma, f_cut = _ajith2008_frequencies(30.0, 30.0)
    assert 0.0 < f_merg < f_ring < f_cut
    assert sigma > 0.0

    # Check the expected inspiral (-1/3) and merger (+2/3) log-log slopes.
    inspiral_mask = (f_grid > 10.0) & (f_grid < min(50.0, 0.9 * f_merg))
    slope = np.polyfit(np.log(f_grid[inspiral_mask]), np.log(spectrum[inspiral_mask]), 1)[0]
    assert abs(slope + 1.0 / 3.0) < 0.05
    merger_mask = (f_grid > 1.1 * f_merg) & (f_grid < 0.9 * f_ring)
    merger_slope = np.polyfit(np.log(f_grid[merger_mask]), np.log(spectrum[merger_mask]), 1)[0]
    assert abs(merger_slope - 2.0 / 3.0) < 0.05

    # Verify spectrum continuity at the two piecewise joins. Evaluate just
    # below and above each join; the cutoff itself is intentionally abrupt.
    eps = 1e-7
    for transition in (f_merg, f_ring):
        left = float(dE_GW_df(transition * (1.0 - eps), 30.0, 30.0))
        right = float(dE_GW_df(transition * (1.0 + eps), 30.0, 30.0))
        rel_jump = abs(left - right) / max(abs(left), abs(right))
        assert rel_jump < 1e-5, f"Spectrum discontinuity at {transition:.6g} Hz"
    assert dE_GW_df(f_cut, 30.0, 30.0) == 0.0

    print(f"Primary-mass integral (unnormalized): {norm:.6g}  OK")
    print(f"Mass-ratio integral (unnormalized):  {q_norm:.6g}  OK")
    print(f"Total radiated energy: {total_energy:.3e} J  OK")
    print(f"Inspiral slope: {slope:.3f}; merger slope: {merger_slope:.3f}  OK")
    print(f"Transitions: f_merg={f_merg:.3f}, f_ring={f_ring:.3f}, f_cut={f_cut:.3f} Hz  OK")
    print("Subtask 2.2 validation: PASSED")


if __name__ == "__main__":
    validate_mass_waveform()


# %%
m = np.array([34.0])
print(bbh_primary_mass_pdf(m, lambda_G=0.03) / bbh_primary_mass_pdf(m, lambda_G=0.0))




# %%
