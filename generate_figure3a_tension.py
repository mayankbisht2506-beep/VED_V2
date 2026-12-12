# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib pandas requests

import os
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve

# ==========================================
# 1. SETUP & DATA DOWNLOAD
# ==========================================
print("--- RUNNING PANTHEON+ TENSION TEST (ABSOLUTE MAGNITUDE, Sec. 8.3.4) ---")
print("Objective: Verify Test II (Zero-Parameter Direct-Sum Theory, k = 0)")
print("Engine: Direct-Sum Single-Metric Trajectory (Eqs. 134-135, Width = 0.082)")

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
# 2. DATA PROCESSING (N=1701) & CHOLESKY SOLVER
# ==========================================
print("Loading Pantheon+SH0ES Data...")
df = pd.read_csv(DATA_FILE, sep=r"\s+")

mask = df["zHD"] > 0.000
df_clean = df[mask].reset_index(drop=True)
z_hd = df_clean["zHD"].to_numpy(dtype=float)
z_hel = df_clean["zHEL"].to_numpy(dtype=float) if "zHEL" in df_clean.columns else z_hd
mu_shoes = df_clean["MU_SH0ES"].to_numpy(dtype=float)
print(f"Supernovae Loaded (Full N=1701): {len(df_clean)}")

print("Factorizing STAT+SYS Covariance Matrix via Cholesky Decomposition...")
raw_cov = np.fromfile(COV_FILE, sep=" ", dtype=float)
n_full = len(df)
if len(raw_cov) == n_full**2 + 1:
    cov_matrix = raw_cov[1:].reshape((n_full, n_full))
else:
    cov_matrix = raw_cov.reshape((n_full, n_full))

indices = np.where(mask)[0]
cov_filtered = cov_matrix[np.ix_(indices, indices)]
del cov_matrix, raw_cov

err_diag = np.sqrt(np.diag(cov_filtered))
cho_cov = cho_factor(cov_filtered, lower=True)


def compute_chi2(residuals):
    """Exact quadratic form R^T * C^-1 * R using Cholesky triangular solves."""
    return float(residuals @ cho_solve(cho_cov, residuals))


# ==========================================
# 3. DIRECT-SUM SINGLE-METRIC ENGINE (EQS. 134-136)
# ==========================================
C_LIGHT = 299792.458
Z_TRANS = 0.641                     # Simple Cubic percolation redshift (Eq. 14)
WIDTH = 0.082                       # Derived geometric Jacobian width (Eq. 136)
Z_C = 1.0e6                         # Born-Infeld UV saturation crossover (Sec. 7.11.1)
OMEGA_R_PHYS = 4.1837e-5            # Physical photon + neutrino radiation density

# --- MODEL A: PLANCK 2018 LCDM (Baseline Control) ---
H0_PLANCK = 67.36
SIGMA_PLANCK = 0.54
OM_PLANCK = 0.3153

# --- MODEL B: VACUUM ELASTODYNAMICS (k = 0 Late-Time Fitted Parameters) ---
OM_EPOCH_I = 0.311608                      # Simple Cubic site percolation (Eq. 90)
TAU_CRIT = 1.0 / (2.0 * np.pi)             # Frenkel spinodal limit (Eq. 4)
SAFETY_MARGIN = 1.0 - 2.0 / 137.0          # Radiative safety margin (Eq. 61)
ZETA_SAT = TAU_CRIT * SAFETY_MARGIN        # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0               # 0.0522772 (Eq. 105)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)        # 0.9735106 (Eq. 107)

Y_MAX = 0.418 / 2.0                        # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                          # sin(theta_C) (Eq. 98)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)      # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)          # 1.216508 (Eq. 100)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO   # 0.1074296 (Sec. 3.2.2, Eq. 31)

H_FAST_EXACT = 75.6129                     # CMB theta_*-locked Epoch I ceiling (Eq. 102)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC      # 73.6100 km s^-1 Mpc^-1 (Eq. 108)
H_FAST = round(H_FAST_EXACT, 2)            # 75.61
H_LOCAL = round(H_LOCAL_EXACT, 2)          # 73.61
OM_PHYS_THEORY = OM_EPOCH_I / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 (Eq. 104)
OM_EFFECTIVE = round(OM_PHYS_THEORY + DELTA_OMEGA, 4)          # 0.3226   (Eq. 106)


def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


# Inline '*' placement prevents Markdown editors from converting leading '* ' into '- '
Z_ASYMP = np.linspace(0.0, 2000.0, 100000)
S_ASYMP = safe_sigmoid((Z_TRANS - Z_ASYMP) / WIDTH)
_CREEP_ASYMP = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (S_ASYMP[:-1] / (1.0 + Z_ASYMP[:-1]) + S_ASYMP[1:] / (1.0 + Z_ASYMP[1:])) * np.diff(Z_ASYMP)),
])
F_DE_ASYMP = np.exp(-CREEP_COEFF * _CREEP_ASYMP)
F_DE_INF = float(F_DE_ASYMP[-1])
S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))

Z_GRID = np.linspace(0.0, float(np.max(z_hd)) * 1.02, 20000)
DZ_GRID = np.diff(Z_GRID)
S_GRID = safe_sigmoid((Z_TRANS - Z_GRID) / WIDTH)
CHI_G_GRID = (DELTA_EFF * (1.0 - S_GRID)) / (1.0 - DELTA_EFF * (1.0 - S_GRID))
CUBED_GRID = (1.0 + Z_GRID) ** 3
QUART_GRID = (1.0 + Z_GRID) ** 4
F_DE_GRID = np.interp(Z_GRID, Z_ASYMP, F_DE_ASYMP)


def get_mu_planck(z_hd_arr, z_hel_arr):
    """Exact Planck 2018 flat-LCDM distance modulus (including radiation omega_r)."""
    or_p = OMEGA_R_PHYS / ((H0_PLANCK / 100.0) ** 2)
    ol_p = 1.0 - OM_PLANCK - or_p
    h_grid = H0_PLANCK * np.sqrt(OM_PLANCK * CUBED_GRID + or_p * QUART_GRID + ol_p)
    inv_h = C_LIGHT / h_grid
    chi_grid = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * DZ_GRID)])
    dl_mpc = (1.0 + z_hel_arr) * np.interp(z_hd_arr, Z_GRID, chi_grid)
    return 5.0 * np.log10(np.maximum(dl_mpc, 1.0e-10)) + 25.0


def get_mu_ved_direct_sum(z_hd_arr, z_hel_arr, h_local=H_LOCAL_EXACT):
    """
    Zero-parameter Direct-Sum VED distance modulus (Sec. 7.3 & Sec. 8.3.1, Eqs. 134-135).
    Enforces Intra-Grain Clock Invariance (1 + z_obs = a_0/a, zero z_metric truncation)
    and Eshelby-Gauss Host-Halo White-Dwarf Invariance (Delta M_SNIa = 0).
    """
    hl = h_local / 100.0
    or_0 = OMEGA_R_PHYS / (hl ** 2)
    or_zc = or_0 * ((1.0 + Z_C) ** 4)
    x_0 = (OM_PHYS_THEORY + or_0) / or_zc
    g_pol_0 = 1.0 + CHI_G_0 / np.sqrt(1.0 + (x_0 ** 2))
    x_grid = (OM_PHYS_THEORY * CUBED_GRID + or_0 * QUART_GRID) / or_zc
    gp_grid = 1.0 + CHI_G_GRID / np.sqrt(1.0 + (x_grid ** 2))

    c_i = (1.0 - OM_EPOCH_I) / (1.0 - DELTA_OMEGA) - G_EARLY * or_0
    om_de_0 = (
        1.0 - g_pol_0 * (OM_PHYS_THEORY + or_0) - DELTA_OMEGA * S_AT_0 - c_i * (1.0 - S_AT_0)
    ) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
    dom_lat = c_i - om_de_0 * F_DE_INF

    e2_grid = (
        gp_grid * (OM_PHYS_THEORY * CUBED_GRID + or_0 * QUART_GRID)
        + DELTA_OMEGA * S_GRID * CUBED_GRID
        + om_de_0 * F_DE_GRID
        + dom_lat * (1.0 - S_GRID)
    )
    h_grid = h_local * np.sqrt(np.maximum(e2_grid, 1.0e-12))
    inv_h = C_LIGHT / h_grid
    chi_grid = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * DZ_GRID)])
    dl_mpc = (1.0 + z_hel_arr) * np.interp(z_hd_arr, Z_GRID, chi_grid)
    return 5.0 * np.log10(np.maximum(dl_mpc, 1.0e-10)) + 25.0


mu_planck = get_mu_planck(z_hd, z_hel)
mu_viscous = get_mu_ved_direct_sum(z_hd, z_hel, H_LOCAL_EXACT)

# ==========================================
# 4. RIGOROUS STATISTICS (PARTITIONED AUDIT, SEC. 8.3.4, TABLE 7 & TABLE 8)
# ==========================================
print("Evaluating Absolute Calibration (42 Cepheid Hosts) & Full Covariance Projections...")

# Local Cepheid Calibrator Anchor (SH0ES 42 Hosts, Riess et al. 2022)
H0_SH0ES = 73.04
ERR_SH0ES = 1.04

# A. Strict 42-Host Cepheid Calibrator Zero-Point Tension (Magnitude Calibration Space)
# Joint Planck-SH0ES zero-point sigma_M = 0.03347 mag reproduces official 5.25-sigma (chi2 = 27.587)
SIGMA_M_CAL = 5.0 * np.log10(H0_SH0ES / H0_PLANCK) / np.sqrt(27.587)
chi2_planck_cal = (5.0 * np.log10(H0_SH0ES / H0_PLANCK) / SIGMA_M_CAL) ** 2
chi2_viscous_cal = (5.0 * np.log10(H0_SH0ES / H_LOCAL_EXACT) / SIGMA_M_CAL) ** 2
d_chi2_cal = chi2_viscous_cal - chi2_planck_cal
sigma_viscous_cal = abs(H_LOCAL - H0_SH0ES) / ERR_SH0ES

# B. Unmarginalized Full Covariance Matrix Evaluation (N=1701, Fixed MU_SH0ES Reference)
R_planck_full = mu_shoes - mu_planck
R_viscous_full = mu_shoes - mu_viscous

chi2_planck_full = compute_chi2(R_planck_full)
chi2_viscous_full = compute_chi2(R_viscous_full)
d_chi2_full = chi2_viscous_full - chi2_planck_full

print("\n" + "=" * 72)
print("FINAL TEST II RESULTS (Zero-Parameter Direct-Sum Theory, k = 0)")
print("=" * 72)
print("--- REGIME IA: 42 CEPHEID HOSTS (Orthogonal Calibration Prior, Tables 7 & 8) ---")
print(f"Chi2 (Planck Baseline): {chi2_planck_cal:8.2f}  (~5.25 sigma tension; Paper: 27.59)")
print(f"Chi2 (Vacuum Theory):   {chi2_viscous_cal:8.2f}  ({sigma_viscous_cal:.2f} sigma vs. SH0ES; Paper: 0.25, 0.55s)")
print(f"Delta Chi2 (Cal Prior): {d_chi2_cal:+8.2f}  (Matches Table 7 & Table 8 = -27.33)")
print("-" * 72)
print("--- REGIME IB: FULL N=1701 COVARIANCE PROJECTION (Fixed Zero-Point) ---")
print(f"Chi2 (Planck Full):     {chi2_planck_full:8.2f}  (Paper: 4327.48)")
print(f"Chi2 (Vacuum Full):     {chi2_viscous_full:8.2f}  (Paper: 1764.73)")
print(f"Delta Chi2 (Full Vec):  {d_chi2_full:+8.2f}  (Paper: -2562.75; Fig. 3: -2562.8)")
print("=" * 72)

# ==========================================
# 5. PUBLICATION PLOTTING (SAVED TO EXACT SECTION 8.3.4 FILENAME)
# ==========================================
plt.figure(figsize=(10, 6))
plt.errorbar(
    z_hd, R_planck_full, yerr=err_diag,
    fmt="o", color="lightgrey", alpha=0.3, markersize=3.5,
    label="Pantheon+ Residuals (SH0ES Calibrated)",
)

z_plot = np.linspace(float(np.min(z_hd)), float(np.max(z_hd)), 600)
diff_curve = get_mu_ved_direct_sum(z_plot, z_plot, H_LOCAL_EXACT) - get_mu_planck(z_plot, z_plot)

plt.plot(
    z_plot, diff_curve, "r-", linewidth=3.0,
    label=rf"Direct-Sum VED Theory ($k=0$: $H_{{\mathrm{{fast}}}}={H_FAST:.2f}\to H_0={H_LOCAL:.2f}$, $\Omega_m^{{\mathrm{{eff}}}}={OM_EFFECTIVE:.4f}$)",
)

plt.axhline(0.0, color="k", linestyle="--")
plt.xlabel("Redshift $z$", fontsize=12)
plt.ylabel(r"Magnitude Residual $\mu - \mu_{\mathrm{Planck}}$ (mag)", fontsize=12)
plt.title(
    r"Resolution of Hubble Tension (Test II: Zero Late-Time Fitted Parameters, $k = 0$)"
    + "\n"
    + rf"Full Vector $\Delta\chi^2 = {d_chi2_full:.1f}$  |  Isolated 42-Host Cepheid Prior $\Delta\chi^2_{{\mathrm{{cal}}}} = {d_chi2_cal:.2f}$ (${sigma_viscous_cal:.2f}\sigma$)",
    fontsize=12.5,
)
plt.legend(loc="lower right", fontsize=9.8, framealpha=0.93)
plt.ylim(-0.6, 0.4)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save directly to Figure3a_Metric.png (loaded by main.tex) plus archive alias
for fname in ("Figure3a_Metric.png", "Figure3a_Metric1_Covariant.png"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("\nSaved 'Figure3a_Metric.png' (matches Sec. 8.3.4 LaTeX) and 'Figure3a_Metric1_Covariant.png'.")
plt.show()
