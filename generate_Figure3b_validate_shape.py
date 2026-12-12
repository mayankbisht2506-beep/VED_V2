# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib pandas requests

import os
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar

# ==========================================
# 1. SETUP & DATA DOWNLOAD
# ==========================================
print("--- RUNNING PANTHEON+ SHAPE CONSISTENCY TEST (TEST III, Sec. 8.3.5) ---")
print("Objective: Verify Marginalized Hubble-Flow Expansion Shape (Eq. 137, Tables 7 & 8)")
print("Engine: Direct-Sum Single-Metric Trajectory (Eqs. 134-136, Width = 0.082)")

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

df = pd.read_csv(DATA_FILE, sep=r"\s+")
raw_cov = np.fromfile(COV_FILE, sep=" ", dtype=float)
n_full = len(df)
if len(raw_cov) == n_full * n_full + 1:
    cov_full = raw_cov[1:].reshape((n_full, n_full))
else:
    cov_full = raw_cov.reshape((n_full, n_full))
del raw_cov

# ==========================================
# 2. DIRECT-SUM SINGLE-METRIC ENGINE (EQS. 134-136)
# ==========================================
C_LIGHT = 299792.458
Z_TRANS = 0.641                     # Simple Cubic percolation redshift (Eq. 14)
WIDTH = 0.082                       # Derived geometric Jacobian width (Eq. 136)
Z_C = 1.0e6                         # Born-Infeld UV saturation crossover (Sec. 7.11.1)
OMEGA_R_PHYS = 4.1837e-5            # Physical photon + neutrino radiation density

# Planck 2018 Baseline
H0_PLANCK = 67.36
OM_PLANCK = 0.3153

# Zero-Parameter VED Direct-Sum Constants (k = 0)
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
OM_PHYS_THEORY = OM_EPOCH_I / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 (Eq. 104)
OM_EFF_THEORY = round(OM_PHYS_THEORY + DELTA_OMEGA, 4)         # 0.3226   (Eq. 106)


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

Z_MAX_ALL = float(df["zHD"].max()) * 1.02
Z_GRID = np.linspace(0.0, Z_MAX_ALL, 20000)
DZ_GRID = np.diff(Z_GRID)
S_GRID = safe_sigmoid((Z_TRANS - Z_GRID) / WIDTH)
CHI_G_GRID = (DELTA_EFF * (1.0 - S_GRID)) / (1.0 - DELTA_EFF * (1.0 - S_GRID))
CUBED_GRID = (1.0 + Z_GRID) ** 3
QUART_GRID = (1.0 + Z_GRID) ** 4
F_DE_GRID = np.interp(Z_GRID, Z_ASYMP, F_DE_ASYMP)


def get_mu_lcdm(z_hd_arr, z_hel_arr, om_val, h0_val=H0_PLANCK):
    """Flat-LCDM distance modulus for arbitrary matter fraction om_val (with radiation)."""
    or_l = OMEGA_R_PHYS / ((h0_val / 100.0) ** 2)
    ol_l = 1.0 - om_val - or_l
    e2 = om_val * CUBED_GRID + or_l * QUART_GRID + ol_l
    h_grid = h0_val * np.sqrt(np.maximum(e2, 1.0e-12))
    inv_h = C_LIGHT / h_grid
    chi_grid = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * DZ_GRID)])
    dl_mpc = (1.0 + z_hel_arr) * np.interp(z_hd_arr, Z_GRID, chi_grid)
    return 5.0 * np.log10(np.maximum(dl_mpc, 1.0e-10)) + 25.0


def get_mu_ved_direct_sum(z_hd_arr, z_hel_arr, h_local=H_LOCAL_EXACT):
    """Zero-parameter Direct-Sum VED distance modulus (Eqs. 134-135, Delta M_SNIa = 0)."""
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


# ==========================================
# 3. EXACT ANALYTIC M_B-MARGINALIZED SHAPE AUDIT (SEC. 8.3.5, EQ. 137)
# ==========================================
def run_shape_audit(mask_bool, label_str, use_mb_corr=True):
    df_sub = df[mask_bool].reset_index(drop=True)
    idx = np.where(mask_bool)[0]
    cov_sub = cov_full[np.ix_(idx, idx)]
    cho_sub = cho_factor(cov_sub, lower=True)

    n_sub = len(df_sub)
    ones = np.ones(n_sub, dtype=float)
    w_ones = cho_solve(cho_sub, ones)
    a_norm = float(np.dot(ones, w_ones))

    z_hd_sub = df_sub["zHD"].to_numpy(dtype=float)
    z_hel_sub = df_sub["zHEL"].to_numpy(dtype=float) if "zHEL" in df_sub.columns else z_hd_sub
    y_obs = (
        df_sub["m_b_corr"].to_numpy(dtype=float)
        if (use_mb_corr and "m_b_corr" in df_sub.columns)
        else df_sub["MU_SH0ES"].to_numpy(dtype=float)
    )

    def analytic_marg_chi2(mu_model):
        r = y_obs - mu_model
        chi2_unmarg = float(r @ cho_solve(cho_sub, r))
        proj = float(np.dot(w_ones, r))
        best_shift = proj / a_norm
        chi2_marg = chi2_unmarg - (proj ** 2) / a_norm
        return chi2_marg, best_shift

    # 1. Fixed Planck 2018 LCDM (Om = 0.3153, Table 8 baseline)
    mu_pl = get_mu_lcdm(z_hd_sub, z_hel_sub, OM_PLANCK, H0_PLANCK)
    chi2_pl, shift_pl = analytic_marg_chi2(mu_pl)

    # 2. Best-Fit Flat LCDM (Om floated on Hubble flow: k_shape = 1, Eq. 137 & Table 7 baseline)
    res_opt = minimize_scalar(
        lambda om: analytic_marg_chi2(get_mu_lcdm(z_hd_sub, z_hel_sub, om, H0_PLANCK))[0],
        bounds=(0.15, 0.55),
        method="bounded",
        options={"xatol": 1.0e-6},
    )
    om_lcdm_opt = float(res_opt.x)
    mu_opt = get_mu_lcdm(z_hd_sub, z_hel_sub, om_lcdm_opt, H0_PLANCK)
    chi2_opt, shift_opt = analytic_marg_chi2(mu_opt)

    # 3. Zero-Parameter VED Direct-Sum Theory (k_shape = 0: 75.61 -> 73.61, Om_eff = 0.3226)
    mu_ved = get_mu_ved_direct_sum(z_hd_sub, z_hel_sub, H_LOCAL_EXACT)
    chi2_ved, shift_ved = analytic_marg_chi2(mu_ved)

    dchi2_vs_opt = chi2_ved - chi2_opt
    daic_vs_opt = dchi2_vs_opt - 2.0  # VED has k_shape = 0 vs. k_shape = 1 for floated-Om LCDM
    dchi2_vs_pl = chi2_ved - chi2_pl

    print(f"\n=== {label_str} (N = {n_sub}) ===")
    print(f"Planck LCDM (Om = 0.3153 fixed) Marg. Chi2:    {chi2_pl:.2f} (Paper: 1387.31)")
    print(f"Best-Fit LCDM (Om = {om_lcdm_opt:.4f} floated) Marg. Chi2: {chi2_opt:.2f} (Paper: 0.3324 / 1386.41)")
    print(f"VED Direct-Sum (k = 0, Om_eff = 0.3226) Chi2:  {chi2_ved:.2f} (Paper: 1388.66)")
    print(f"-> Delta Chi2 vs. Best-Fit LCDM (Eq. 137 / Tab 7): {dchi2_vs_opt:+.2f} (Delta AIC_opt = {daic_vs_opt:+.2f}; Paper: +2.25 / +0.25)")
    print(f"-> Delta Chi2 vs. Fixed Planck  (Eq. 137 / Tab 8): {dchi2_vs_pl:+.2f} (Paper: +1.34 for N=1580; +1.41 for N=1590)")

    return {
        "df": df_sub,
        "z_hd": z_hd_sub,
        "y_obs": y_obs,
        "err_diag": np.sqrt(np.diag(cov_sub)),
        "mu_pl": mu_pl,
        "shift_pl": shift_pl,
        "mu_opt": mu_opt,
        "shift_opt": shift_opt,
        "om_opt": om_lcdm_opt,
        "mu_ved": mu_ved,
        "shift_ved": shift_ved,
        "dchi2_vs_opt": dchi2_vs_opt,
        "daic_vs_opt": daic_vs_opt,
        "dchi2_vs_pl": dchi2_vs_pl,
    }


# Run primary strictly non-calibrator Hubble-flow audit (N = 1580, zero overlap with 42 Cepheid hosts)
mask_strict_hf = (df["zHD"] > 0.01) & (df["IS_CALIBRATOR"] == 0)
res_1580 = run_shape_audit(
    mask_strict_hf,
    "PRIMARY STRICT NON-CALIBRATOR HUBBLE FLOW (zHD > 0.01 & IS_CALIBRATOR == 0)",
    use_mb_corr=True,
)

# Also print inclusive zHD > 0.01 (N = 1590) check referenced parenthetically in Sec. 8.3.5 (Eq. 137)
mask_all_z001 = df["zHD"] > 0.01
res_1590 = run_shape_audit(
    mask_all_z001,
    "INCLUSIVE BULK FLOW CHECK (zHD > 0.01, includes 10 calibrator SNe)",
    use_mb_corr=False,
)

# Check exact curve amplitude across [0.01, 2.26]
z_dense = np.linspace(0.01, float(res_1580["z_hd"].max()), 600)
mu_v_dense = get_mu_ved_direct_sum(z_dense, z_dense, H_LOCAL_EXACT)
mu_pl_dense = get_mu_lcdm(z_dense, z_dense, OM_PLANCK, H0_PLANCK)
mu_opt_dense = get_mu_lcdm(z_dense, z_dense, res_1580["om_opt"], H0_PLANCK)

diff_pl_dense = (mu_v_dense + res_1580["shift_ved"]) - (mu_pl_dense + res_1580["shift_pl"])
diff_opt_dense = (mu_v_dense + res_1580["shift_ved"]) - (mu_opt_dense + res_1580["shift_opt"])
print(
    f"\nDirect-Sum Shape Span across [0.01, {z_dense[-1]:.2f}]: "
    f"vs. Planck max |diff| = {np.max(np.abs(diff_pl_dense)):.4f} mag (peak-to-peak {np.ptp(diff_pl_dense):.4f} mag; Paper: <=0.027 / 0.030); "
    f"vs. Best-Fit LCDM max |diff| = {np.max(np.abs(diff_opt_dense)):.4f} mag (Paper: <=0.010)"
)

# ==========================================
# 4. PUBLICATION PLOT (SAVED TO EXACT FIGURE 3 BOTTOM FILENAME)
# ==========================================
plt.figure(figsize=(10, 6))
resid_data_pl = res_1580["y_obs"] - (res_1580["mu_pl"] + res_1580["shift_pl"])
plt.errorbar(
    res_1580["z_hd"], resid_data_pl, yerr=res_1580["err_diag"],
    fmt="o", color="lightgrey", alpha=0.3, markersize=3.5,
    label=rf"Pantheon+ Hubble-Flow Residuals ($N = {len(res_1580['z_hd'])}$, $M_B$ Marginalized)",
)

plt.plot(
    z_dense, diff_pl_dense, "r-", linewidth=3.0,
    label=rf"Direct-Sum VED $-$ Planck $\Lambda$CDM ($\Delta\chi^2 = {res_1580['dchi2_vs_pl']:+.2f}$, $|\Delta\mu| \leq {np.max(np.abs(diff_pl_dense)):.3f}$ mag)",
)
plt.plot(
    z_dense, diff_opt_dense, "navy", linestyle="--", linewidth=2.2,
    label=rf"Direct-Sum VED $-$ Best-Fit $\Lambda$CDM ($\Omega_m={res_1580['om_opt']:.3f}$, $\Delta\chi^2_{{\mathrm{{opt}}}} = {res_1580['dchi2_vs_opt']:+.2f}$, $\Delta\mathrm{{AIC}} = {res_1580['daic_vs_opt']:+.2f}$)",
)

plt.axhline(0.0, color="k", linestyle=":")
plt.title(
    r"Pantheon+ Test III: Marginalized Hubble-Flow Shape Consistency ($z_{\mathrm{HD}} > 0.01$)"
    + "\n"
    + rf"$\Delta\chi^2_{{\mathrm{{Planck}}}} = {res_1580['dchi2_vs_pl']:+.2f}$ vs. Planck $\Lambda$CDM  |  $\Delta\chi^2_{{\mathrm{{opt}}}} = {res_1580['dchi2_vs_opt']:+.2f}$ ($\Delta\mathrm{{AIC}} = {res_1580['daic_vs_opt']:+.2f}$) vs. Floated-$\Omega_m$ $\Lambda$CDM",
    fontsize=12.2,
)
plt.xlabel(r"Redshift $z$", fontsize=12)
plt.ylabel(r"Marginalized Shape Residual $\Delta\mu(z)$ (mag)", fontsize=12)
plt.legend(fontsize=9.3, loc="lower left", framealpha=0.93)
plt.ylim(-0.25, 0.25)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save directly to Figure3b_Pantheon_Shape.png (loaded by main.tex) plus archive alias
for fname in ("Figure3b_Pantheon_Shape.png", "Figure3b_Pantheon_Shape_Test_Covariant.png"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("\nSaved 'Figure3b_Pantheon_Shape.png' (matches Secs. 8.3.4-8.3.5 / Fig. 3 Bottom LaTeX) and 'Figure3b_Pantheon_Shape_Test_Covariant.png'.")
plt.show()
