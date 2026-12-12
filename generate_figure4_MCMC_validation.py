# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q emcee corner pandas requests matplotlib numpy scipy

import os
import subprocess
import sys

# Auto-install dependencies cleanly if running in Google Colab / fresh environment
for _pkg in ("emcee", "corner", "pandas", "requests", "matplotlib", "numpy", "scipy"):
    try:
        __import__(_pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import requests
import numpy as np
import pandas as pd
import emcee
import corner
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve

# Deterministic RNG seeding for reproducible walker initialization & emcee moves
RNG_SEED = 42
np.random.seed(RNG_SEED)

print("--- VACUUM ELASTODYNAMICS: FULL JOINT MCMC (Pantheon+SH0ES + 31 CC, Sec. 8.5) ---")
print("MODE: DIRECT-SUM SINGLE-METRIC ENGINE (Eqs. 134-135, Analytic M_B Marginalization)")

LOCK_CMB_HFAST = False

# ==========================================
# 1. AUTO-DOWNLOADER (Pantheon+ & Covariance)
# ==========================================
DATA_URL = (
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/"
    "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat"
)
COV_URL = (
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/"
    "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov"
)

DATA_FILE = "Pantheon+SH0ES.dat"
COV_FILE = "Pantheon+SH0ES_STAT+SYS.cov"


def download_file(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(filename, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    f.write(chunk)
        print("Download complete.")
    else:
        print(f"Found {filename}, using local copy.")


download_file(DATA_URL, DATA_FILE)
download_file(COV_URL, COV_FILE)

# ==========================================
# 2. LOAD COSMIC CHRONOMETERS & PANTHEON+SH0ES
# ==========================================
hz_data = np.array([
    [0.07, 69.0, 19.6], [0.09, 69.0, 12.0], [0.12, 68.6, 26.2], [0.17, 83.0, 8.0],
    [0.179, 75.0, 4.0], [0.199, 75.0, 5.0], [0.20, 72.9, 29.6], [0.27, 77.0, 14.0],
    [0.28, 88.8, 36.6], [0.352, 83.0, 14.0], [0.3802, 83.0, 13.5], [0.4, 95.0, 17.0],
    [0.4004, 77.0, 10.2], [0.4247, 87.1, 11.2], [0.4497, 92.8, 12.9], [0.47, 89.0, 23.0],
    [0.4783, 80.9, 9.0], [0.48, 97.0, 62.0], [0.593, 104.0, 13.0], [0.68, 92.0, 8.0],
    [0.781, 105.0, 12.0], [0.875, 125.0, 17.0], [0.88, 90.0, 40.0], [0.9, 117.0, 23.0],
    [1.037, 154.0, 20.0], [1.3, 168.0, 17.0], [1.363, 160.0, 33.6], [1.43, 177.0, 18.0],
    [1.53, 140.0, 14.0], [1.75, 202.0, 40.0], [1.965, 186.5, 50.4],
])

print("Loading Pantheon+SH0ES Data...")
df = pd.read_csv(DATA_FILE, sep=r"\s+")

mask = (df["zHD"] > 0.01) | (df["IS_CALIBRATOR"] == 1)
df_sub = df[mask].reset_index(drop=True)

z_hd = df_sub["zHD"].to_numpy(dtype=float)
z_hel = df_sub["zHEL"].to_numpy(dtype=float)
m_b_corr = df_sub["m_b_corr"].to_numpy(dtype=float)
ceph_dist = df_sub["CEPH_DIST"].to_numpy(dtype=float)
is_cal = df_sub["IS_CALIBRATOR"].to_numpy(dtype=int) == 1

n_total = len(df_sub)
n_cal = int(np.sum(is_cal))
n_hf = n_total - n_cal
n_sn_cal = int(df_sub.loc[is_cal, "CID"].nunique()) if "CID" in df_sub.columns else 42
print(
    f"Loaded {n_total} SN light curves ({n_cal} calibrator curves across {n_sn_cal} SH0ES calibrator SNe "
    f"+ {n_hf} strictly non-calibrator Hubble-flow SNe at zHD > 0.01)."
)

print("Factorizing STAT+SYS Covariance Matrix via Cholesky Decomposition...")
raw_cov = np.fromfile(COV_FILE, sep=" ", dtype=float)

n_full = len(df)
if len(raw_cov) == n_full**2 + 1:
    cov_full = raw_cov[1:].reshape((n_full, n_full))
else:
    cov_full = raw_cov.reshape((n_full, n_full))

idx = np.where(mask)[0]
cov_sub = cov_full[np.ix_(idx, idx)]
del cov_full, raw_cov

cho_cov = cho_factor(cov_sub, lower=True)
inv_cov_sn = cho_solve(cho_cov, np.eye(n_total))
inv_cov_sn = 0.5 * (inv_cov_sn + inv_cov_sn.T)

ones_vec = np.ones(n_total, dtype=float)
w_ones = cho_solve(cho_cov, ones_vec)
A_norm = float(np.dot(ones_vec, w_ones))

P_marg = inv_cov_sn - np.outer(w_ones, w_ones) / A_norm
P_marg = 0.5 * (P_marg + P_marg.T)

delta_0 = np.empty(n_total, dtype=float)
delta_0[is_cal] = m_b_corr[is_cal] - ceph_dist[is_cal]
delta_0[~is_cal] = m_b_corr[~is_cal]

P_HH = np.ascontiguousarray(P_marg[np.ix_(~is_cal, ~is_cal)])
B_HF = np.ascontiguousarray((P_marg @ delta_0)[~is_cal])
C0_MARG = float(delta_0 @ (P_marg @ delta_0))
W_HF = np.ascontiguousarray(w_ones[~is_cal])
PROJ_0 = float(np.dot(w_ones, delta_0))
del inv_cov_sn, P_marg

# ==========================================
# 3. DIRECT-SUM SINGLE-METRIC VED ENGINE (SECS. 7.2 & 8.3.1, EQS. 134-135)
# ==========================================
C_LIGHT = 299792.458
Z_TRANS = 0.641                            # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                              # Derived transition width (Eq. 136)
Z_C = 1.0e6                                # Born-Infeld UV crossover benchmark (Sec. 7.11.1)
OM_EPOCH_I = 0.311608                      # Simple Cubic site percolation (Eq. 90)
OMEGA_R_PHYS = 4.1837e-5
TAU_CRIT = 1.0 / (2.0 * np.pi)             # Frenkel spinodal limit (Eq. 4)
SAFETY_MARGIN = 1.0 - 2.0 / 137.0          # Radiative safety margin (Eq. 61)
ZETA_SAT = TAU_CRIT * SAFETY_MARGIN        # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0               # 0.0522772 (Eq. 105)
B_VISC_THEORY = np.sqrt(1.0 - DELTA_OMEGA) # 0.9735106 (Eq. 107)

Y_MAX = 0.418 / 2.0                        # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                          # sin(theta_C) (Eq. 98)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)      # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)          # 1.216508 (Eq. 100)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO   # 0.1074296 (Sec. 3.2.2, Eq. 31)

H_FAST_THEORY = 75.6129                    # CMB theta_*-locked ceiling (Eq. 102)
H_LOCAL_THEORY = round(H_FAST_THEORY * B_VISC_THEORY, 2)       # 73.61 km s^-1 Mpc^-1 (Eq. 108)
OM_PHYS_THEORY = OM_EPOCH_I / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 (Eq. 104)
OM_EFF_THEORY = round(OM_PHYS_THEORY + DELTA_OMEGA, 4)         # 0.3226   (Eq. 106)


def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


# Inline '*' placement is bit-for-bit identical to original array and immune to Markdown '* ' -> '- ' corruption
Z_ASYMP = np.linspace(0.0, 2000.0, 100000)
S_ASYMP = safe_sigmoid((Z_TRANS - Z_ASYMP) / WIDTH)
_CREEP_ASYMP = np.concatenate([
    [0.0],
    np.cumsum(
        0.5 * (S_ASYMP[:-1] / (1.0 + Z_ASYMP[:-1]) + S_ASYMP[1:] / (1.0 + Z_ASYMP[1:])) * np.diff(Z_ASYMP)
    ),
])
F_DE_ASYMP = np.exp(-CREEP_COEFF * _CREEP_ASYMP)
F_DE_INF = float(F_DE_ASYMP[-1])
S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
G_POL_0 = 1.0 / (1.0 - DELTA_EFF * (1.0 - S_AT_0))

z_cc = hz_data[:, 0]
cc_obs = hz_data[:, 1]
cc_err = hz_data[:, 2]
z_hf = z_hd[~is_cal]
z_hel_hf = z_hel[~is_cal]

Z_MAX_INT = max(float(np.max(z_hf)), float(np.max(z_cc))) * 1.01
Z_GRID = np.linspace(0.0, Z_MAX_INT, 20000)
DZ_GRID = np.diff(Z_GRID)

S_GRID = safe_sigmoid((Z_TRANS - Z_GRID) / WIDTH)
GC_GRID = 1.0 / (1.0 - DELTA_EFF * (1.0 - S_GRID))
GP_GRID = 1.0 + (GC_GRID - 1.0) / np.sqrt(1.0 + ((1.0 + Z_GRID) / (1.0 + Z_C)) ** 8)
CUBED_GRID = (1.0 + Z_GRID) ** 3
QUART_GRID = (1.0 + Z_GRID) ** 4
F_DE_GRID = np.interp(Z_GRID, Z_ASYMP, F_DE_ASYMP)

IDX_HI = np.clip(np.searchsorted(Z_GRID, z_hf, side="right"), 1, len(Z_GRID) - 1)
IDX_LO = IDX_HI - 1
W_INTERP_HI = (z_hf - Z_GRID[IDX_LO]) / (Z_GRID[IDX_HI] - Z_GRID[IDX_LO])
W_INTERP_LO = 1.0 - W_INTERP_HI

S_CC = safe_sigmoid((Z_TRANS - z_cc) / WIDTH)
GC_CC = 1.0 / (1.0 - DELTA_EFF * (1.0 - S_CC))
GP_CC = 1.0 + (GC_CC - 1.0) / np.sqrt(1.0 + ((1.0 + z_cc) / (1.0 + Z_C)) ** 8)
CUBED_CC = (1.0 + z_cc) ** 3
QUART_CC = (1.0 + z_cc) ** 4
F_DE_CC = np.interp(z_cc, Z_ASYMP, F_DE_ASYMP)


def direct_sum_coeffs(H0_arr, Om_eff_arr):
    hl = H0_arr / 100.0
    Or_0 = OMEGA_R_PHYS / (hl ** 2)
    Om_phys = Om_eff_arr - DELTA_OMEGA

    if not LOCK_CMB_HFAST:
        Om_I_eff = G_EARLY * (1.0 - DELTA_OMEGA) * Om_phys
        C_I = (1.0 - Om_I_eff) / (1.0 - DELTA_OMEGA) - G_EARLY * Or_0
        ratio_sq = np.ones_like(H0_arr)
    else:
        ratio_sq = ((H_FAST_THEORY / H0_arr) ** 2) * (1.0 - DELTA_OMEGA)
        Or_ref = OMEGA_R_PHYS / (((H_FAST_THEORY * B_VISC_THEORY) / 100.0) ** 2)
        C_I = ratio_sq * ((1.0 - OM_EPOCH_I) / (1.0 - DELTA_OMEGA) - G_EARLY * Or_ref)

    Om_DE_0 = (
        1.0 - G_POL_0 * (Om_phys + Or_0) - DELTA_OMEGA * S_AT_0 - C_I * (1.0 - S_AT_0)
    ) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
    dOm_lat = C_I - Om_DE_0 * F_DE_INF
    return Om_phys, Or_0, Om_DE_0, dOm_lat, ratio_sq


def eval_batch_models(H0_arr, Om_eff_arr):
    Om_phys, Or_0, Om_DE_0, dOm_lat, ratio_sq = direct_sum_coeffs(H0_arr, Om_eff_arr)

    if not LOCK_CMB_HFAST:
        Om_cc_z = Om_phys[None, :]
        Om_grid_z = Om_phys[None, :]
    else:
        Om_cc_z = ratio_sq[None, :] * OM_PHYS_THEORY * (1.0 - S_CC[:, None]) + Om_phys[None, :] * S_CC[:, None]
        Om_grid_z = ratio_sq[None, :] * OM_PHYS_THEORY * (1.0 - S_GRID[:, None]) + Om_phys[None, :] * S_GRID[:, None]

    E2_cc = (
        GP_CC[:, None] * (Om_cc_z * CUBED_CC[:, None] + Or_0[None, :] * QUART_CC[:, None])
        + DELTA_OMEGA * S_CC[:, None] * CUBED_CC[:, None]
        + Om_DE_0[None, :] * F_DE_CC[:, None]
        + dOm_lat[None, :] * (1.0 - S_CC[:, None])
    )
    H_cc = H0_arr[None, :] * np.sqrt(np.maximum(E2_cc, 1.0e-12))

    E2_grid = (
        GP_GRID[:, None] * (Om_grid_z * CUBED_GRID[:, None] + Or_0[None, :] * QUART_GRID[:, None])
        + DELTA_OMEGA * S_GRID[:, None] * CUBED_GRID[:, None]
        + Om_DE_0[None, :] * F_DE_GRID[:, None]
        + dOm_lat[None, :] * (1.0 - S_GRID[:, None])
    )
    H_grid = H0_arr[None, :] * np.sqrt(np.maximum(E2_grid, 1.0e-12))

    inv_H = 1.0 / H_grid
    chi_c = np.vstack([
        np.zeros((1, len(H0_arr))),
        np.cumsum(0.5 * (inv_H[:-1, :] + inv_H[1:, :]) * DZ_GRID[:, None], axis=0),
    ])
    chi_hf = W_INTERP_LO[:, None] * chi_c[IDX_LO, :] + W_INTERP_HI[:, None] * chi_c[IDX_HI, :]
    dl_mpc = (1.0 + z_hel_hf[:, None]) * C_LIGHT * chi_hf
    mu_hf = 5.0 * np.log10(np.maximum(dl_mpc, 1.0e-10)) + 25.0
    return H_cc, mu_hf


def sn_chi2_and_mb_batch(mu_hf_mat):
    P_mu = P_HH @ mu_hf_mat
    chi2_marg = C0_MARG - 2.0 * (B_HF @ mu_hf_mat) + np.einsum("ij,ij->j", mu_hf_mat, P_mu)
    mb_best = (PROJ_0 - (W_HF @ mu_hf_mat)) / A_norm
    return chi2_marg, mb_best


# ==========================================
# 4. VECTORIZED JOINT LOG-POSTERIOR
# ==========================================
def log_probability_batch(params_2d):
    params_2d = np.atleast_2d(params_2d)
    H0_arr = params_2d[:, 0]
    Om_arr = params_2d[:, 1]

    valid = (H0_arr > 60.0) & (H0_arr < 80.0) & (Om_arr > 0.20) & (Om_arr < 0.50)
    log_prob = np.full(len(H0_arr), -np.inf, dtype=float)
    if not np.any(valid):
        return log_prob

    H_cc_v, mu_hf_v = eval_batch_models(H0_arr[valid], Om_arr[valid])
    chi2_cc_v = np.sum(((cc_obs[:, None] - H_cc_v) / cc_err[:, None]) ** 2, axis=0)
    chi2_sn_v, _ = sn_chi2_and_mb_batch(mu_hf_v)
    log_prob[valid] = -0.5 * (chi2_cc_v + chi2_sn_v)
    return log_prob


# ==========================================
# 5. ZERO-PARAMETER BENCHMARK & MCMC EXECUTION
# ==========================================
H_cc_th, mu_hf_th = eval_batch_models(
    np.array([H_FAST_THEORY * B_VISC_THEORY]),
    np.array([OM_PHYS_THEORY + DELTA_OMEGA]),
)
chi2_cc_theo = float(np.sum(((cc_obs - H_cc_th[:, 0]) / cc_err) ** 2))
chi2_sn_arr, mb_arr = sn_chi2_and_mb_batch(mu_hf_th)
chi2_sn_theo, mb_theo = float(chi2_sn_arr[0]), float(mb_arr[0])

print("\n--- ZERO-PARAMETER DIRECT-SUM BENCHMARK (k = 0) ---")
print(f"Theory Point: (H_local = {H_LOCAL_THEORY:.2f} km/s/Mpc, Omega_m^eff = {OM_EFF_THEORY:.4f})")
print(f"Cosmic Chronometers chi^2 (N=31): {chi2_cc_theo:.2f} (chi^2_nu = {chi2_cc_theo / 31.0:.2f}, Table 6 = 27.67)")
print(f"Pantheon+SH0ES Marg. chi^2:       {chi2_sn_theo:.2f} (Derived M_B = {mb_theo:.4f} mag)")

ndim = 2
nwalkers = 32
nsteps = 10000
burn_in = 2000

rng = np.random.RandomState(RNG_SEED)
p0 = np.array([73.0, 0.335]) + rng.normal(scale=[0.8, 0.015], size=(nwalkers, ndim))
init_state = emcee.State(p0, random_state=rng.get_state())

print(f"\nRunning {nwalkers} Walkers for {nsteps:,} Steps (vectorized BLAS batch mode)...")
sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability_batch, vectorize=True)
sampler.run_mcmc(init_state, nsteps, progress=True)

print("\n--- CONVERGENCE DIAGNOSTICS (Sec. 8.5: ~249x tau) ---")
tau = sampler.get_autocorr_time(discard=burn_in, tol=0)
print(f"Post-Burn-In Autocorrelation Time (tau): {tau}")
n_tau = (nsteps - burn_in) / np.max(tau)
if n_tau > 100.0:
    print(f"STATUS: Rigorous convergence ({n_tau:.0f}x max tau post burn-in).")
else:
    print(f"WARNING: Effective chain length is {n_tau:.1f}x max tau (<100x target).")

flat_samples = sampler.get_chain(discard=burn_in, thin=15, flat=True)
np.save("mcmc_flat_samples.npy", flat_samples)

labels = [r"$H_0^{\mathrm{local}}$", r"$\Omega_{m}^{\mathrm{eff}}$"]
theories = [H_LOCAL_THEORY, OM_EFF_THEORY]

print("\n--- FINAL DIRECT-SUM JOINT MCMC RESULTS (M_B Marginalized, Sec. 8.5) ---")
for i in range(ndim):
    p16, p50, p84 = np.percentile(flat_samples[:, i], [16, 50, 84])
    err_plus, err_minus = p84 - p50, p50 - p16
    sigma_eff = 0.5 * (err_plus + err_minus)
    tension = abs(p50 - theories[i]) / sigma_eff
    if i == 0:
        t_pl_prior = (p50 - 67.36) / np.hypot(err_minus, 0.54)
        t_pl_fixed = (p50 - 67.36) / err_minus
        t_shoes = abs(p50 - 73.04) / np.hypot(err_plus, 1.04)
        print(
            f"{labels[i]}: {p50:.3f} +{err_plus:.3f} / -{err_minus:.3f} "
            f"[Sec. 8.5 rounded: {p50:.2f} +{err_plus:.2f} / -{err_minus:.2f} km/s/Mpc] "
            f"| VED Theory = {theories[i]} ({tension:.2f} sigma)"
        )
        print(
            f"   -> External Comparison: +{t_pl_prior:.1f} sigma vs. Planck (67.36+/-0.54; "
            f"+{t_pl_fixed:.1f} sigma fixed) | {t_shoes:.2f} sigma vs. SH0ES (73.04+/-1.04)"
        )
    else:
        print(
            f"{labels[i]}: {p50:.3f} +{err_plus:.3f} / -{err_minus:.3f} "
            f"| VED Theory = {theories[i]} ({tension:.2f} sigma)"
        )

# --- Publication Corner Plot (Saved to Exact Section 8.5 / Figure 4 Filename) ---
fig = corner.corner(
    flat_samples,
    labels=labels,
    truths=theories,
    truth_color="#d62728",
    quantiles=[0.16, 0.50, 0.84],
    show_titles=True,
    title_fmt=".3f",
    title_kwargs={"fontsize": 12.5},
    label_kwargs={"fontsize": 13},
)
fig.set_size_inches(7.2, 7.0)
fig.subplots_adjust(top=0.88)
st = fig.suptitle(
    "Vacuum Elastodynamics: Direct-Sum Joint MCMC Posterior",
    fontsize=13.0,
    fontweight="bold",
    y=0.98,
)
for out_name in ("MCMC_Plot.png", "Joint_MCMC_Exact_Covariant.pdf"):
    fig.savefig(
        out_name,
        dpi=300,
        bbox_inches="tight",
        bbox_extra_artists=(st,),
        pad_inches=0.15,
    )
print("\nSaved unclipped corner plots to 'MCMC_Plot.png' (matches Sec. 8.5 / Fig. 4 LaTeX) and 'Joint_MCMC_Exact_Covariant.pdf'.")
plt.show()
