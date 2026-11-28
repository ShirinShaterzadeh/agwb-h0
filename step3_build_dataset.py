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
"""
Step 3 - Parameter-space sampling and training-dataset construction (AGWB -> H0).

Wired to the Step 2 modules (keep them in the same directory):
    subtask_2_2_mass_waveform.py, subtask_2_3_merger_rate.py, subtask_2_4_integrand.py

Usage:
    python step3_build_dataset.py benchmark      # time the forward model first
    python step3_build_dataset.py convergence    # numerical-resolution check
    python step3_build_dataset.py build          # train / val / grid -> HDF5
    python step3_build_dataset.py checks         # sanity-check plots
    python step3_build_dataset.py pca            # PCA on the training set
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")       # one BLAS thread per worker
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
import datetime
import subprocess
from pathlib import Path

import numpy as np
import h5py
from scipy.stats import qmc
from joblib import Parallel, delayed

from subtask_2_3_merger_rate import build_merger_rate_interpolator
from subtask_2_4_integrand import build_mass_average_interpolator, omega_gw

# ----------------------------------------------------------------------
# 0. MODEL CHOICES  (read the notes in the chat before changing these)
# ----------------------------------------------------------------------
# "sfr_delay": R(z) from Madau-Dickinson SFR * log-normal delay. alpha_z does not exist.
# "power_law": R(z) = R0 (1+z)^alpha_z. In this mode the spectrum depends on H0 only
#              through an overall factor H0^-3, so H0 and R0 are exactly degenerate.
RATE_MODE = "sfr_delay"
INCLUDE_BNS = False          # your forward model has no BNS term yet
Z_MAX = 10.0
N_MASS_MC = 8000             # as in Subtask 2.4
MASS_SEED = 42               # SAME seed for every sample, on purpose (see notes)
N_FS = 600

# ----------------------------------------------------------------------
# 1. PARAMETER SPACE
# ----------------------------------------------------------------------
# (name, lower, upper, sample_in_log10, fiducial)
# Fiducials = the defaults used in your Step 2 modules (R0 from Abbott+2023, alpha_z = 2.7 power-law default).
_ALL = [
    ("H0",       60.0,  82.0,  False, 67.4),
    ("Omega_m",  0.25,  0.38,  False, 0.315),
    ("w0",      -1.3,  -0.7,   False, -1.0),
    ("R0",       10.0, 100.0,  False, 17.9),
    ("alpha_z",  1.5,   3.5,   False, 2.7),
    ("alpha",    2.0,   5.0,   False, 3.5),
    ("mu_G",     28.0,  40.0,  False, 34.0),
    ("sigma_G",  3.0,   8.0,   False, 5.0),
    ("lambda_G", 0.0,   0.5,   False, 0.03),
    ("R_BNS",    100.0, 1000., False, 300.0),   # placeholder fiducial
]
PARAMS = [p for p in _ALL
          if not (p[0] == "alpha_z" and RATE_MODE != "power_law")
          and not (p[0] == "R_BNS" and not INCLUDE_BNS)]
PARAM_NAMES = [p[0] for p in PARAMS]
LOWER = np.array([p[1] for p in PARAMS])
UPPER = np.array([p[2] for p in PARAMS])
IS_LOG = np.array([p[3] for p in PARAMS])
FID_VEC = np.array([p[4] for p in PARAMS])
D = len(PARAMS)

FREQ = np.geomspace(1.0, 600.0, 200)     # Hz

SEED_TRAIN, SEED_VAL = 12345, 67890
N_TRAIN, N_VAL = 80_000, 20_000
GRID_SHAPE = (100, 50)                   # (H0, Omega_m) -> 5000 points

OUTDIR = Path("data")


# ----------------------------------------------------------------------
# 2. FORWARD MODEL  (thin wrapper around your Step 2 code)
# ----------------------------------------------------------------------
def forward_model(theta, n_mass=N_MASS_MC, n_z=1200, n_fs=N_FS):
    """theta (PARAM_NAMES order) -> Omega_GW on FREQ, shape (200,)."""
    p = dict(zip(PARAM_NAMES, theta))

    # source-frame frequency grid, same construction omega_gw uses internally
    fs_grid = np.geomspace(FREQ[0], FREQ[-1] * (1.0 + Z_MAX), n_fs)
    mass_params = dict(alpha=p["alpha"], mu_G=p["mu_G"],
                       sigma_G=p["sigma_G"], lambda_G=p["lambda_G"])
    avg = build_mass_average_interpolator(
        fs_grid, mass_params=mass_params, n_samples=n_mass, seed=MASS_SEED)

    # omega_gw() cannot select the rate mode, so build R(z) here and pass it in.
    if RATE_MODE == "power_law":
        rate = build_merger_rate_interpolator(
            p["H0"], p["Omega_m"], p["w0"], R0=(p["R0"], p["alpha_z"]),
            z_max=Z_MAX, mode="power_law")
    else:
        rate = build_merger_rate_interpolator(
            p["H0"], p["Omega_m"], p["w0"], R0=float(p["R0"]),
            z_max=Z_MAX, mode="sfr_delay")

    return omega_gw(FREQ, p["H0"], p["Omega_m"], p["w0"], z_max=Z_MAX,
                    mass_average_interp=avg, merger_rate_interp=rate, n_z=n_z)


# ----------------------------------------------------------------------
# 3. SAMPLERS
# ----------------------------------------------------------------------
def lhs_sample(n, seed):
    sampler = qmc.LatinHypercube(d=D, seed=seed)
    u = sampler.random(n)
    lo = np.where(IS_LOG, np.log10(np.where(IS_LOG, LOWER, 1.0)), LOWER)
    hi = np.where(IS_LOG, np.log10(np.where(IS_LOG, UPPER, 1.0)), UPPER)
    theta = qmc.scale(u, lo, hi)
    theta[:, IS_LOG] = 10.0 ** theta[:, IS_LOG]
    return theta


def grid_sample(shape=GRID_SHAPE):
    h0 = np.linspace(LOWER[0], UPPER[0], shape[0])
    om = np.linspace(LOWER[1], UPPER[1], shape[1])
    H, O = np.meshgrid(h0, om, indexing="ij")
    theta = np.tile(FID_VEC, (H.size, 1))
    theta[:, PARAM_NAMES.index("H0")] = H.ravel()
    theta[:, PARAM_NAMES.index("Omega_m")] = O.ravel()
    return theta


# ----------------------------------------------------------------------
# 4. EVALUATION
# ----------------------------------------------------------------------
def _eval_chunk(chunk):
    out = np.full((len(chunk), len(FREQ)), np.nan)
    for i, th in enumerate(chunk):
        try:
            out[i] = forward_model(th)
        except Exception:
            pass                       # stays NaN, flagged below
    return out


def compute_spectra(theta, n_jobs=-1, chunk_size=100):
    chunks = [theta[i:i + chunk_size] for i in range(0, len(theta), chunk_size)]
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_eval_chunk)(c) for c in chunks)
    omega = np.vstack(res)
    bad = ~(np.all(np.isfinite(omega), axis=1) & np.all(omega > 0.0, axis=1))
    print(f"  failed / non-finite / non-positive spectra: {bad.sum()} of {len(omega)}")
    return omega, bad


def benchmark(n=20):
    th = lhs_sample(n, 0)
    t0 = time.time()
    for x in th:
        forward_model(x)
    dt = (time.time() - t0) / n
    print(f"{dt:.2f} s / spectrum -> 105k spectra ~ {dt*105_000/3600:.0f} core-hours "
          f"({os.cpu_count()} cores available)")


def convergence(n=10):
    """Default numerical settings vs much finer ones, at random theta."""
    th = lhs_sample(n, 999)
    for x in th:
        a = forward_model(x)
        b = forward_model(x, n_mass=40_000, n_z=3000, n_fs=1500)
        print(f"max rel. diff = {np.max(abs(a / b - 1)):.2e}")


# ----------------------------------------------------------------------
# 5. HDF5 OUTPUT
# ----------------------------------------------------------------------
def git_info():
    try:
        h = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"]) != 0
    except Exception:
        h, dirty = "unknown", True
    return h, dirty


def write_h5(path, theta, omega, bad, seed, label):
    commit, dirty = git_info()
    keep = ~bad
    with h5py.File(path, "w") as f:
        f.create_dataset("theta", data=theta[keep], compression="gzip")
        f.create_dataset("Omega_GW", data=omega[keep], compression="gzip")
        f.create_dataset("freq_grid", data=FREQ)
        f.create_dataset("param_names", data=np.array(PARAM_NAMES, dtype="S"))
        f.create_dataset("param_lower", data=LOWER)
        f.create_dataset("param_upper", data=UPPER)
        f.create_dataset("param_fiducial", data=FID_VEC)
        f.attrs.update(dict(
            label=label, seed=-1 if seed is None else seed,
            n_requested=len(theta), n_failed=int(bad.sum()),
            code_commit=commit, code_dirty=dirty,
            created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            rate_mode=RATE_MODE, include_bns=INCLUDE_BNS, z_max=Z_MAX,
            n_mass_mc=N_MASS_MC, mass_seed=MASS_SEED, n_fs=N_FS,
            fixed_mass_params="m_min=5, m_max=87, delta_m=4, beta_q=1.1 (module defaults)",
            fixed_delay_params="mu_td=2.9 Gyr, sigma_td=0.2 (module defaults; sfr_delay only)",
            log_sampled=str([n for n, l in zip(PARAM_NAMES, IS_LOG) if l]),
            units="H0 km/s/Mpc; R Gpc^-3 yr^-1; masses Msun; freq Hz",
        ))
    if dirty:
        print("  WARNING: git working tree is dirty - commit before the production run.")


def build():
    OUTDIR.mkdir(exist_ok=True)
    sets = {
        "grid":  (grid_sample(), None),                      # smallest first: quick failure
        "val":   (lhs_sample(N_VAL, SEED_VAL), SEED_VAL),
        "train": (lhs_sample(N_TRAIN, SEED_TRAIN), SEED_TRAIN),
    }
    for name, (theta, seed) in sets.items():
        print(f"[{name}] {len(theta)} samples")
        omega, bad = compute_spectra(theta)
        write_h5(OUTDIR / f"agwb_{name}.h5", theta, omega, bad, seed, name)


# ----------------------------------------------------------------------
# 6. SANITY CHECKS
# ----------------------------------------------------------------------
REF_FREQS = [25.0, 63.0, 250.0]


def checks():
    import matplotlib.pyplot as plt
    idx = [int(np.argmin(abs(FREQ - f))) for f in REF_FREQS]
    k_H0, k_R0 = PARAM_NAMES.index("H0"), PARAM_NAMES.index("R0")

    # (a) one-at-a-time sweeps from the fiducial point
    ncol = 5
    fig, axes = plt.subplots(int(np.ceil(D / ncol)), ncol, figsize=(4 * ncol, 3.5 * np.ceil(D / ncol)))
    for k, ax in enumerate(axes.ravel()[:D]):
        sweep = np.tile(FID_VEC, (15, 1))
        sweep[:, k] = np.linspace(LOWER[k], UPPER[k], 15)
        om = np.array([forward_model(t) for t in sweep])
        for j, i in zip(REF_FREQS, idx):
            ax.plot(sweep[:, k], om[:, i], label=f"{j:g} Hz")
        ax.set_xlabel(PARAM_NAMES[k]); ax.set_yscale("log")
    axes.ravel()[0].legend()
    fig.tight_layout(); fig.savefig(OUTDIR / "sweeps.png", dpi=150)

    # (b) log-log slopes at the reference frequencies
    for name, k in (("H0", k_H0), ("R0", k_R0)):
        sw = np.tile(FID_VEC, (9, 1)); sw[:, k] = np.linspace(LOWER[k], UPPER[k], 9)
        om = np.array([forward_model(t) for t in sw])
        for j, i in zip(REF_FREQS, idx):
            s = np.polyfit(np.log(sw[:, k]), np.log(om[:, i]), 1)[0]
            print(f"d ln Omega / d ln {name} at {j:g} Hz = {s:.3f}")
    # Expect R0 -> +1 exactly (normalisation) and H0 -> -3 up to the weak rate-shape effect
    # in sfr_delay mode (exactly -3 in power_law mode). The DEPARTURE from -3 is the H0 signal.

    # mu_G feature shift: TODO, depends on which feature you track.

    # (c) marginal scatter from the LHS set
    with h5py.File(OUTDIR / "agwb_train.h5") as f:
        th, om = f["theta"][:5000], f["Omega_GW"][:5000]
    fig, axes = plt.subplots(3, D, figsize=(3.2 * D, 9))
    for r, i in enumerate(idx):
        for k in range(D):
            axes[r, k].scatter(th[:, k], om[:, i], s=1, alpha=0.3)
            axes[r, k].set_yscale("log"); axes[r, k].set_xlabel(PARAM_NAMES[k])
    fig.tight_layout(); fig.savefig(OUTDIR / "marginals.png", dpi=120)


# ----------------------------------------------------------------------
# 7. PCA (fit on train only)
# ----------------------------------------------------------------------
def pca(n_comp=20):
    with h5py.File(OUTDIR / "agwb_train.h5") as f:
        Y = np.log10(np.maximum(f["Omega_GW"][:], 1e-60))
    with h5py.File(OUTDIR / "agwb_val.h5") as f:
        Yv = np.log10(np.maximum(f["Omega_GW"][:], 1e-60))

    mean = Y.mean(axis=0)
    U, S, Vt = np.linalg.svd(Y - mean, full_matrices=False)
    var = S**2 / np.sum(S**2)
    print("cumulative variance:", np.cumsum(var)[:n_comp])       # verify the >99.5% claim
    comps = Vt[:n_comp]
    rec = ((Yv - mean) @ comps.T) @ comps + mean
    print("val RMS reconstruction error (dex):", np.sqrt(np.mean((rec - Yv) ** 2)))
    # NB: PC1 will mostly be the overall amplitude (R0 / H0^3). Look at the shape-only
    # spectra too (subtract the log-amplitude at a reference frequency) to see where
    # any H0 information beyond that amplitude actually lives.
    np.savez(OUTDIR / "pca_train.npz", mean=mean, components=comps, explained=var[:n_comp])


COMMANDS = {"benchmark": benchmark, "convergence": convergence, "build": build,
            "checks": checks, "pca": pca}

if __name__ == "__main__":
    # In Jupyter sys.argv is ['...', '-f', '<kernel.json>'], so only dispatch on a known command.
    # In a notebook, call the functions directly instead: benchmark(), convergence(), ...
    if len(sys.argv) > 1 and sys.argv[1] in COMMANDS:
        COMMANDS[sys.argv[1]]()
    else:
        print("Nothing run. Pass a command: " + ", ".join(COMMANDS)
              + "  (in a notebook, call e.g. benchmark() directly)")

# %%
benchmark()

# %%
convergence()

# %%
checks()

# %%
convergence()

# %%
