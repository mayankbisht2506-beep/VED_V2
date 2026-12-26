# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib requests

from pathlib import Path
import requests
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

# ==========================================
# 1. SETUP, CACHE DISCOVERY & DATA DOWNLOAD
# ==========================================
print("--- RUNNING PANTHEON+ TEST I: RAW STRESS TEST (N=1701, Sec. 8.3.3) ---")
print("Objective: Optimize Terminal H0 Pole for Maximum Headroom (Table 8)")
print("Engine: Direct-Sum Single-Metric Static Thick-Seam Trajectory (Eqs. 110-112, Delta M_SNIa = 0)")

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
COV_NPY_FILE = "Pantheon+SH0ES_STAT+SYS.cov.npy"


def resolve_or_download(url, filename):
    """Search working directory, ./data/, and ../data/ before downloading from GitHub."""
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    search_dirs = (Path.cwd(), Path.cwd() / "data", script_dir, script_dir / "data", script_dir.parent / "data")
    for base in search_dirs:
        candidate = base / filename
        if candidate.is_file():
            print(f"Found {filename} at '{candidate}', using local copy.")
            return candidate

    target = (Path.cwd() / "data" / filename) if (Path.cwd() / "data").is_dir() else (Path.cwd() / filename)
    print(f"Downloading {filename} -> '{target}'...")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(target, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                f.write(chunk)
    print("Download complete.")
    return target


def load_pantheon_dat(dat_path):
    """Pure-NumPy whitespace parser for Pantheon+SH0ES.dat (no pandas dependency required)."""
    with open(dat_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    header = lines[0].split()
    col_idx = {name: idx for idx, name in enumerate(header)}
    n_rows = len(lines) - 1

    float_cols = tuple(c for c in ("zHD", "zHEL", "MU_SH0ES") if c in col_idx)
    table = {c: np.empty(n_rows, dtype=float) for c in float_cols}
    for row_i, ln in enumerate(lines[1:]):
        parts = ln.split()
        for c in float_cols:
            table[c][row_i] = float(parts[col_idx[c]])
    return table


def load_pantheon_covariance(n_full):
    """Load 1701x1701 STAT+SYS covariance from fast .cov.npy cache if present, else parse .cov."""
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    search_dirs = (Path.cwd(), Path.cwd() / "data", script_dir, script_dir / "data", script_dir.parent / "data")
    for base in search_dirs:
        npy_cand = base / COV_NPY_FILE
        if npy_cand.is_file():
            cov_arr = np.load(npy_cand)
            if cov_arr.shape == (n_full, n_full):
                print(f"Loaded cached binary covariance '{npy_cand}'.")
                return cov_arr

    cov_path = resolve_or_download(COV_URL, COV_FILE)
    raw_cov = np.fromfile(cov_path, sep=" ", dtype=float)
    if len(raw_cov) == n_full * n_full + 1:
        cov_arr = raw_cov[1:].reshape((n_full, n_full))
    else:
        cov_arr = raw_cov.reshape((n_full, n_full))
    del raw_cov

    npy_out = cov_path.parent / COV_NPY_FILE
    if not npy_out.exists():
        try:
            np.save(npy_out, cov_arr)
        except OSError:
            pass
    return cov_arr


# ==========================================
# 2. DATA PROCESSING (N=1701) & CHOLESKY FACTORIZATION
# ==========================================
print("Loading Pantheon+SH0ES Data...")
dat_path = resolve_or_download(DATA_URL, DATA_FILE)
data_table = load_pantheon_dat(dat_path)
n_full = len(data_table["zHD"])

mask = data_table["zHD"] > 0.000
indices = np.where(mask)[0]
z_hd = data_table["zHD"][indices]
z_hel = data_table["zHEL"][indices] if "zHEL" in data_table else z_hd
mu_data = data_table["MU_SH0ES"][indices]
print(f"Supernovae loaded: {len(z_hd)} (Matches Paper N=1701)")

print("Factorizing STAT+SYS Covariance Matrix via Cholesky Decomposition...")
cov_matrix = load_pantheon_covariance(n_full)
cov_filtered = cov_matrix[np.ix_(indices, indices)]
del cov_matrix

err_diag = np.sqrt(np.diag(cov_filtered))
cho_cov = cho_factor(cov_filtered, lower=True)


def exact_chi2(residual_vec):
    """Computes R^T C^-1 R via exact Cholesky triangular solves without forming C^-1."""
    return float(residual_vec @ cho_solve(cho_cov, residual_vec))


# ==========================================
# 3. PHYSICS BASELINES: PLANCK 2018 & VED DIRECT-SUM (EQS. 110-112)
# ==========================================
C_LIGHT = 299792.458
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
OMEGA_R_PHYS = 4.1837e-5

# VED Static Thick-Seam Topological & Rheological Constants (Secs. 7.2 & 8.3.1, k = 0)
ALPHA_IR_INV = 137.035999                   # Frozen Thomson RG endpoint (Eq. 43)
Z_TRANS = 0.641                             # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                               # Transition width (Eq. 112)
Z_C = 1.5e6                                 # Post-BBN dielectric saturation crossover benchmark (Sec. 7.11.1)
OM_EPOCH_I = 0.311608                       # Simple Cubic site percolation (Eqs. 66, 68)
TAU_CRIT = 1.0 / (2.0 * np.pi)              # Frenkel spinodal limit (Eqs. 4, 50)
SAFETY_MARGIN = 1.0 - 2.0 / ALPHA_IR_INV    # Pair-polarization factor 1 - 2*alpha_IR (Eq. 51)
ZETA_SAT = TAU_CRIT * SAFETY_MARGIN         # 0.1568321 (Eq. 51)
DELTA_OMEGA = ZETA_SAT / 3.0                # 0.0522774 (Eq. 81)
B_VISC_THEORY = np.sqrt(1.0 - DELTA_OMEGA)  # 0.9735105 (Eq. 83)

Y_MAX = 0.418 / 2.0                         # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                           # sin(theta_C) thick-seam ansatz (Eq. 74)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)       # 0.177975 (Eq. 75)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)           # 1.216508 (Eq. 76)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO    # 0.1074296 (Sec. 3.2.2, Eq. 31)

H_FAST_THEORY = 75.6129                     # Primordial ceiling (Eq. 78)
H_LOCAL_THEORY = round(H_FAST_THEORY * B_VISC_THEORY, 2)        # 73.61 km/s/Mpc (Eq. 84)
OM_PHYS_THEORY = OM_EPOCH_I / (G_EARLY * (1.0 - DELTA_OMEGA))   # 0.270279 (Eq. 80)
OM_EFF_THEORY = round(OM_PHYS_THEORY + DELTA_OMEGA, 4)          # 0.3226   (Eq. 82)


def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


# Precompute asymptotic creep integral f_DE(infty) and 20,000-point quadrature grid.
# Keep '*' inline rather than at the start of continuation lines to avoid Markdown '* ' -> '- ' edits.
Z_ASYMP = np.linspace(0.0, 2000.0, 100000)
S_ASYMP = safe_sigmoid((Z_TRANS - Z_ASYMP) / WIDTH)
_CREEP_INT_ASYMP = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (S_ASYMP[:-1] / (1.0 + Z_ASYMP[:-1]) + S_ASYMP[1:] / (1.0 + Z_ASYMP[1:])) * np.diff(Z_ASYMP)),
])
F_DE_ASYMP = np.exp(-CREEP_COEFF * _CREEP_INT_ASYMP)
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


def get_mu_ved_direct_sum(z_hd_arr, z_hel_arr, h_local_opt):
    """
    Direct-Sum Single-Metric Static Thick-Seam VED distance modulus (Sec. 8.3.1, Eqs. 88-89, 110-111).
    Enforces Intra-Grain Clock Invariance (1 + z_obs = a_0/a, no z_metric truncation)
    and Eshelby-Gauss Host-Halo White-Dwarf Invariance (Delta M_SNIa = 0).
    """
    hl = h_local_opt / 100.0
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
    h_grid = h_local_opt * np.sqrt(np.maximum(e2_grid, 1.0e-12))
    inv_h = C_LIGHT / h_grid
    chi_grid = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * DZ_GRID)])
    dl_mpc = (1.0 + z_hel_arr) * np.interp(z_hd_arr, Z_GRID, chi_grid)
    return 5.0 * np.log10(np.maximum(dl_mpc, 1.0e-10)) + 25.0


# --- Evaluate Fixed Planck Baseline & Fixed Zero-Parameter VED Static Thick-Seam (73.61) ---
mu_planck = get_mu_planck(z_hd, z_hel)
R_planck = mu_data - mu_planck
chi2_planck = exact_chi2(R_planck)

mu_ved_theo = get_mu_ved_direct_sum(z_hd, z_hel, H_FAST_THEORY * B_VISC_THEORY)
chi2_ved_theo = exact_chi2(mu_data - mu_ved_theo)

# ==========================================
# 4. NELDER-MEAD HEADROOM OPTIMIZATION (TEST I, SEC. 8.3.3 & TABLE 8)
# ==========================================
print("Optimizing Terminal Expansion Pole H_local (Direct-Sum Static Thick-Seam Engine)...")


def objective_vacuum(h0_param):
    h_val = float(np.atleast_1d(h0_param)[0])
    if not (50.0 < h_val < 95.0):
        return 1.0e12
    mu_vac = get_mu_ved_direct_sum(z_hd, z_hel, h_val)
    return exact_chi2(mu_data - mu_vac)


res = minimize(
    objective_vacuum,
    x0=[73.0],
    method="Nelder-Mead",
    options={"xatol": 1.0e-5, "fatol": 1.0e-6},
)
best_H0 = float(np.atleast_1d(res.x)[0])
chi2_vac_opt = float(res.fun)
d_chi2_opt = chi2_vac_opt - chi2_planck
d_chi2_theo = chi2_ved_theo - chi2_planck

print("\n--- TEST I: RAW STRESS TEST RESULTS (N=1701, Secs. 8.3.3-8.3.4 & Table 8) ---")
print(f"Planck (67.36) Chi2:             {chi2_planck:.2f} (Paper: 4327.48)")
print(f"VED Floated-H0 Optimum:          H0 = {best_H0:.2f} km/s/Mpc (H_fast = {best_H0 / B_VISC_THEORY:.2f}; Paper: 73.42 / 75.42)")
print(f"VED Optimum Chi2:                {chi2_vac_opt:.2f} (Delta Chi2 = {d_chi2_opt:+.2f}; Paper: 1762.44 / -2565.05)")
print(f"VED Zero-Param Theory (73.61):   {chi2_ved_theo:.2f} (Delta Chi2 = {d_chi2_theo:+.2f}; Paper: 1764.73 / -2562.75)")

# ==========================================
# 5. PLOTTING
# ==========================================
fig = plt.figure(figsize=(10, 6))
plt.errorbar(
    z_hd, R_planck, yerr=err_diag,
    fmt="o", color="lightgrey", alpha=0.3, markersize=3.5,
    label="Pantheon+ Residuals (SH0ES Calibrated)",
)

z_sort = np.linspace(float(np.min(z_hd)), float(np.max(z_hd)), 600)
mu_pl_sort = get_mu_planck(z_sort, z_sort)
curve_opt = get_mu_ved_direct_sum(z_sort, z_sort, best_H0) - mu_pl_sort
curve_theo = get_mu_ved_direct_sum(z_sort, z_sort, H_FAST_THEORY * B_VISC_THEORY) - mu_pl_sort

plt.plot(
    z_sort, curve_opt, "r-", linewidth=2.6,
    label=rf"Floated-$H_0$ Direct-Sum Optimum ($H_0 = {best_H0:.2f}$, $\Delta\chi^2 = {d_chi2_opt:.1f}$)",
)
plt.plot(
    z_sort, curve_theo, "navy", linestyle="--", linewidth=2.2,
    label=rf"Zero-Param Static Thick-Seam ($H_{{\mathrm{{local}}}} = {H_LOCAL_THEORY:.2f}$, $\Omega_m^{{\mathrm{{eff}}}} = {OM_EFF_THEORY:.4f}$)",
)

plt.axhline(0.0, color="k", linestyle=":")
plt.xlabel("Redshift $z$", fontsize=12)
plt.ylabel(r"Magnitude Residual $\mu - \mu_{\mathrm{Planck}}$ (mag)", fontsize=12)
plt.title(
    rf"Pantheon+ Test I: Raw Stress Test ($N = {len(z_hd)}$, Static Thick-Seam)"
    + "\n"
    + rf"Direct-Sum Single-Metric Engine: $\Delta\chi^2 = {d_chi2_opt:.1f}$",
    fontsize=13.2,
)
plt.legend(loc="upper right", fontsize=9.8, framealpha=0.93)
plt.ylim(-0.6, 0.4)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("Figure_Test1_ExactCovariant_StressTest.png", dpi=300, bbox_inches="tight")
print("\nPlot saved as 'Figure_Test1_ExactCovariant_StressTest.png'.")
if "agg" not in matplotlib.get_backend().lower():
    plt.show()
plt.close(fig)
