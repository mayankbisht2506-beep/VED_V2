# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q emcee corner pandas requests matplotlib numpy scipy tqdm

import os
import subprocess
import sys

# Auto-install dependencies cleanly if running in Google Colab / fresh environment
for _pkg in ("emcee", "corner", "pandas", "requests", "matplotlib", "numpy", "scipy", "tqdm"):
    try:
        __import__(_pkg)
    except ImportError as _exc:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])
        except Exception:
            raise RuntimeError(
                f"Missing required package '{_pkg}' in an offline environment. "
                f"Install dependencies with: pip install emcee corner pandas requests matplotlib numpy scipy tqdm"
            ) from _exc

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
print("MODE: DIRECT-SUM SINGLE-METRIC ENGINE (Eqs. 110-111, Analytic M_B Marginalization)")
print(
    "SCOPE: Tests CMB-blind late-time Static Thick-Seam Bingham calibration (Sec. 8.5); "
    "Planck PR4, DESI DR2, Thin-Seam Zener, and ISW gates are evaluated in "
    "audit_cmb_polarization_lensing_isw.py and ved_auto_download_and_verify.py."
)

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
        tmp_file = f"{filename}.part"
        print(f"Downloading {filename}...")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp_file, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    f.write(chunk)
        os.replace(tmp_file, filename)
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
host_col = next((c for c in ("HOST", "HOSTGAL_NAME") if c in df_sub.columns), None)
if host_col:
    n_hosts = int(df_sub.loc[is_cal, host_col].nunique())
elif "CEPH_DIST" in df_sub.columns:
    # Each of the 37 SH0ES host galaxies carries a unique Cepheid distance modulus in Pantheon+SH0ES.dat
    n_hosts = int(df_sub.loc[is_cal, "CEPH_DIST"].round(6).nunique())
else:
    n_hosts = 37
print(
    f"Loaded {n_total} SN light curves ({n_cal} calibrator curves across {n_sn_cal} SH0ES calibrator SNe "
    f"in {n_hosts} unique host galaxies + {n_hf} strictly non-calibrator Hubble-flow SNe at zHD > 0.01)."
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
# 3. DIRECT-SUM SINGLE-METRIC VED ENGINE (SECS. 7.2 & 8.3.1, EQS. 110-111)
# ==========================================
C_LIGHT = 299792.458
Z_TRANS = 0.641                            # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                              # Derived transition width (Eq. 112)
Z_C = 1.5e6                                # Post-BBN dielectric saturation benchmark (Sec. 7.11.1, Eq. 104)
OM_EPOCH_I = 0.311608                      # Simple Cubic site percolation (Eqs. 66, 68)
OMEGA_R_PHYS = 4.1837e-5                   # Relativistic radiation benchmark (<6.3e-5 |dH/H| vs. 0.06 eV FD nu at z<=2.3)
ALPHA_IR_INV = 137.035999                  # Thomson fine-structure anchor (Eq. 43)
TAU_CRIT = 1.0 / (2.0 * np.pi)             # Frenkel spinodal limit (Eq. 50)
SAFETY_MARGIN = 1.0 - 2.0 / ALPHA_IR_INV   # Pair-polarization factor (Eq. 51)
ZETA_SAT = TAU_CRIT * SAFETY_MARGIN        # 0.1568321 (Eq. 51)
DELTA_OMEGA = ZETA_SAT / 3.0               # 0.0522774 (Eq. 81)
B_VISC_THEORY = np.sqrt(1.0 - DELTA_OMEGA) # 0.9735105 (Eq. 83)

Y_MAX = 0.418 / 2.0                        # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                          # sin(theta_C) thick-seam ansatz (Eq. 74)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)      # 0.177975 (Eq. 75)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)          # 1.216508 (Eq. 76)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO   # 0.1074296 (Sec. 3.2.2, Eq. 31)

H_FAST_THEORY = 75.6129                    # CMB theta_*-locked ceiling (Eq. 78)
H_LOCAL_THEORY = round(H_FAST_THEORY * B_VISC_THEORY, 2)       # 73.61 km s^-1 Mpc^-1 (Eq. 84)
OM_PHYS_THEORY = OM_EPOCH_I / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 (Eq. 80)
OM_EFF_THEORY = round(OM_PHYS_THEORY + DELTA_OMEGA, 4)         # 0.3226   (Eq. 82)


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
# Exact z = 0 match to GP_GRID[0] (at Z_C = 1.5e6, x(z <= 2.3)^2 <= 1e-38 underflows below float64 eps)
GC_0 = 1.0 / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
G_POL_0 = 1.0 + (GC_0 - 1.0) / float(np.sqrt(1.0 + (1.0 / (1.0 + Z_C)) ** 8))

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

    if not LOCK_CMB_HFAST:
        dOm_pin = np.full_like(H0_arr, DELTA_OMEGA, dtype=float)
        Om_phys = Om_eff_arr - dOm_pin
        Om_I_eff = G_EARLY * (1.0 - dOm_pin) * Om_phys
        C_I = (1.0 - Om_I_eff) / (1.0 - dOm_pin) - G_EARLY * Or_0
    else:
        # Conserved physical matter density fixed by CMB-locked Epoch-I ceiling:
        # omega_m = p_c * h_fast^2 / g_early  =>  Om_phys(H0) = omega_m / h0^2
        ratio_sq = ((H_FAST_THEORY / H0_arr) ** 2) * (1.0 - DELTA_OMEGA)
        Om_phys = ratio_sq * OM_PHYS_THEORY
        dOm_pin = Om_eff_arr - Om_phys
        C_I = ratio_sq * ((1.0 - OM_EPOCH_I) / (1.0 - DELTA_OMEGA)) - G_EARLY * Or_0

    Om_DE_0 = (
        1.0 - G_POL_0 * (Om_phys + Or_0) - dOm_pin * S_AT_0 - C_I * (1.0 - S_AT_0)
    ) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
    dOm_lat = C_I - Om_DE_0 * F_DE_INF
    return Om_phys, dOm_pin, Or_0, Om_DE_0, dOm_lat


def eval_batch_models(H0_arr, Om_eff_arr):
    Om_phys, dOm_pin, Or_0, Om_DE_0, dOm_lat = direct_sum_coeffs(H0_arr, Om_eff_arr)

    E2_cc = (
        GP_CC[:, None] * (Om_phys[None, :] * CUBED_CC[:, None] + Or_0[None, :] * QUART_CC[:, None])
        + dOm_pin[None, :] * S_CC[:, None] * CUBED_CC[:, None]
        + Om_DE_0[None, :] * F_DE_CC[:, None]
        + dOm_lat[None, :] * (1.0 - S_CC[:, None])
    )
    H_cc = H0_arr[None, :] * np.sqrt(np.maximum(E2_cc, 1.0e-12))

    E2_grid = (
        GP_GRID[:, None] * (Om_phys[None, :] * CUBED_GRID[:, None] + Or_0[None, :] * QUART_GRID[:, None])
        + dOm_pin[None, :] * S_GRID[:, None] * CUBED_GRID[:, None]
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
    if LOCK_CMB_HFAST:
        ratio_sq_chk = ((H_FAST_THEORY / np.where(valid, H0_arr, H_LOCAL_THEORY)) ** 2) * (1.0 - DELTA_OMEGA)
        Om_phys_chk = ratio_sq_chk * OM_PHYS_THEORY
        valid = valid & (Om_phys_chk > 0.0) & (Om_arr >= Om_phys_chk)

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
    np.array([H_FAST_THEORY * B_VISC_THEORY, H_LOCAL_THEORY]),
    np.array([OM_PHYS_THEORY + DELTA_OMEGA, OM_EFF_THEORY]),
)
chi2_cc_theo = float(np.sum(((cc_obs - H_cc_th[:, 0]) / cc_err) ** 2))
chi2_cc_round = float(np.sum(((cc_obs - H_cc_th[:, 1]) / cc_err) ** 2))
chi2_sn_arr, mb_arr = sn_chi2_and_mb_batch(mu_hf_th)
chi2_sn_theo, mb_theo = float(chi2_sn_arr[0]), float(mb_arr[0])

print("\n--- ZERO-PARAMETER DIRECT-SUM BENCHMARK (k = 0) ---")
print(f"Theory Point: (H_local = {H_LOCAL_THEORY:.2f} km/s/Mpc, Omega_m^eff = {OM_EFF_THEORY:.4f})")
print(
    f"Cosmic Chronometers chi^2 (N=31): {chi2_cc_theo:.2f} "
    f"(chi^2_nu = {chi2_cc_theo / 31.0:.2f}, Table 7 = 27.67; rounded point = {chi2_cc_round:.2f})"
)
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
        t_shoes_quad = abs(p50 - 73.04) / np.hypot(err_plus, 1.04)
        t_shoes_fixed = abs(p50 - 73.04) / err_plus
        t_zener = abs(p50 - 72.31) / sigma_eff
        print(
            f"{labels[i]}: {p50:.3f} +{err_plus:.3f} / -{err_minus:.3f} "
            f"[Sec. 8.5 rounded: {p50:.2f} +{err_plus:.2f} / -{err_minus:.2f} km/s/Mpc] "
            f"| VED Thick-Bingham = {theories[i]} ({tension:.2f} sigma; Thick-Zener 72.31 = {t_zener:.2f} sigma)"
        )
        print(
            f"   -> External Comparison: +{t_pl_prior:.1f} sigma vs. Planck (67.36+/-0.54; "
            f"+{t_pl_fixed:.1f} sigma fixed) | {t_shoes_quad:.2f} sigma nominal overlap vs. SH0ES "
            f"(73.04+/-1.04; {t_shoes_fixed:.2f} sigma vs. fixed 73.04, shared Cepheid calibrators)"
        )
    else:
        t_thin = abs(p50 - OM_EPOCH_I) / sigma_eff
        print(
            f"{labels[i]}: {p50:.3f} +{err_plus:.3f} / -{err_minus:.3f} "
            f"| VED Thick-Seam = {theories[i]} ({tension:.2f} sigma; Thin-Seam p_c = {OM_EPOCH_I:.4f}, {t_thin:.2f} sigma)"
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
if plt.get_backend().lower() != "agg":
    plt.show()
else:
    plt.close(fig)
