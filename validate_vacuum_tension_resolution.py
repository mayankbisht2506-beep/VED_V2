#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib requests

import sys
sys.dont_write_bytecode = True

from pathlib import Path
import requests
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize, minimize_scalar

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v13): PANTHEON+ TEST I RAW STRESS AUDIT (SEC. 8.3)
# Dedicated Standalone Validation Module (Canonical Repo Name:
#   ved_sec8_3_pantheon_test1_stress_audit.py)
# Synchronized with main_updated_v6_8-v13.tex:
#   - Sec. 7.2 (Eqs. 69-79), Sec. 7.3 (Eqs. 83-84), Sec. 8.3.1 (Eqs. 105-107),
#     & Secs. 8.3.3-8.3.4 (Table 8): Evaluates the full Cholesky-factorized
#     1701x1701 STAT+SYS Pantheon+SH0ES likelihood (Delta M_SNIa === 0,
#     1 + z_obs === a_0/a) for Fixed Planck 2018 LCDM (67.36 -> chi^2 = 4327.48),
#     Floated-H_0 Direct-Sum VED Optimum (H_0 = 73.42, H_fast = 75.42 ->
#     chi^2 = 1762.44, Delta chi^2 = -2565.05), and k = 0 Static Thick-Seam
#     Bingham Theory (H_local = 73.61 -> chi^2 = 1764.73, Delta chi^2 = -2562.75).
#   - Sec. 7.10.4 (Table 5) & Sec. 8.3.5 (Table 8): Companion evaluation of the
#     k = 0 Hashin-Shtrikman Thin-Seam Floor endpoints (chi_g === 0, Omega_m,0 = p_c:
#     Pure Elastic w === -1 at H_0 = 67.47 -> chi^2_1701 ~ 4263.39, and Two-Branch
#     Zener [r_I = 1, r_0 = 1] at H_0 = 66.46--66.33 -> chi^2_1701 ~ 4883--4965,
#     alongside analytical M_B-marginalized N = 1580 Hubble-flow shape Delta chi^2).
# =============================================================================

SELF_TEST_MODE = "--self-test" in sys.argv

# ==========================================
# 1. SETUP, ATOMIC CACHE DISCOVERY & DATA DOWNLOAD
# ==========================================
print("--- RUNNING PANTHEON+ TEST I: RAW STRESS TEST (N=1701, Sec. 8.3.3) ---")
print("Objective: Optimize Terminal H0 Pole for Maximum Headroom (Table 8 & Table 5)")
print("Engine: Direct-Sum Single-Metric Trajectory (Eqs. 83-84, 105-107, Delta M_SNIa = 0)")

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
    """Search working directory, ./data/, and ../data/ before atomic download from GitHub."""
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    search_dirs = (Path.cwd(), Path.cwd() / "data", script_dir, script_dir / "data", script_dir.parent / "data")
    for base in search_dirs:
        candidate = base / filename
        if candidate.is_file() and candidate.stat().st_size > 0:
            print(f"Found {filename} at '{candidate}', using local copy.")
            return candidate

    target = (Path.cwd() / "data" / filename) if (Path.cwd() / "data").is_dir() else (Path.cwd() / filename)
    tmp_target = target.with_suffix(target.suffix + ".part")
    print(f"Downloading {filename} -> '{target}'...")
    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp_target, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
        tmp_target.replace(target)
    except Exception:
        tmp_target.unlink(missing_ok=True)
        raise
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
    has_calib = "IS_CALIBRATOR" in col_idx
    table = {c: np.empty(n_rows, dtype=float) for c in float_cols}
    if has_calib:
        table["IS_CALIBRATOR"] = np.empty(n_rows, dtype=int)

    for row_i, ln in enumerate(lines[1:]):
        parts = ln.split()
        for c in float_cols:
            table[c][row_i] = float(parts[col_idx[c]])
        if has_calib:
            table["IS_CALIBRATOR"][row_i] = int(float(parts[col_idx["IS_CALIBRATOR"]]))
    return table


def load_pantheon_covariance(n_full):
    """Load 1701x1701 STAT+SYS covariance from fast .cov.npy cache if present, else parse .cov."""
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    search_dirs = (Path.cwd(), Path.cwd() / "data", script_dir, script_dir / "data", script_dir.parent / "data")
    for base in search_dirs:
        npy_cand = base / COV_NPY_FILE
        if npy_cand.is_file():
            cov_arr = np.load(npy_cand)
            if cov_arr.shape == (n_full, n_full) and np.all(np.diag(cov_arr) > 0.0):
                print(f"Loaded cached binary covariance '{npy_cand}'.")
                return cov_arr

    cov_path = resolve_or_download(COV_URL, COV_FILE)
    raw_cov = np.fromfile(cov_path, sep=" ", dtype=float)
    if len(raw_cov) == n_full * n_full + 1:
        header_n = int(round(float(raw_cov[0])))
        assert header_n == n_full, f"Covariance header N={header_n} != data N={n_full}"
        cov_arr = raw_cov[1:].reshape((n_full, n_full))
    elif len(raw_cov) == n_full * n_full:
        cov_arr = raw_cov.reshape((n_full, n_full))
    else:
        raise ValueError(f"Unexpected covariance float count {len(raw_cov)} for N={n_full}")
    del raw_cov

    npy_out = cov_path.parent / COV_NPY_FILE
    if not npy_out.exists():
        tmp_npy = cov_path.parent / (COV_NPY_FILE + ".part")
        try:
            with open(tmp_npy, "wb") as fh:
                np.save(fh, cov_arr)
            tmp_npy.replace(npy_out)
        except OSError:
            tmp_npy.unlink(missing_ok=True)
    return cov_arr


def _generate_synthetic_self_test_files(base_dir, n_mock=120):
    """Writes a compact synthetic Pantheon+-format .dat and .cov pair for offline --self-test verification."""
    rng = np.random.default_rng(2026)
    z_m = np.sort(np.concatenate([rng.uniform(0.002, 0.017, 20), np.geomspace(0.018, 2.26, n_mock - 20)]))
    is_cal = np.zeros(n_mock, dtype=int)
    is_cal[:15] = 1
    # Synthetic SH0ES-anchored distance moduli around H_0 ~ 73.4 km/s/Mpc
    dl_approx = (299792.458 / 73.42) * z_m * (1.0 + 0.77 * z_m)
    mu_m = 5.0 * np.log10(dl_approx) + 25.0 + rng.normal(0.0, 0.11, size=n_mock)

    dat_p = base_dir / DATA_FILE
    with open(dat_p, "w", encoding="utf-8") as f:
        f.write("CID zHD zHEL MU_SH0ES IS_CALIBRATOR\n")
        for idx, (zv, muv, ic) in enumerate(zip(z_m, mu_m, is_cal)):
            f.write(f"SN{idx:04d} {zv:.6f} {zv:.6f} {muv:.6f} {ic}\n")

    sig = np.full(n_mock, 0.12)
    cov_m = np.diag(sig ** 2) + 0.0004 * np.ones((n_mock, n_mock))
    cov_p = base_dir / COV_FILE
    with open(cov_p, "w", encoding="utf-8") as f:
        f.write(f"{n_mock}\n")
        for val in cov_m.ravel():
            f.write(f"{val:.8e}\n")


if SELF_TEST_MODE:
    print("[SELF-TEST MODE] Generating synthetic offline Pantheon+-format dataset...")
    _generate_synthetic_self_test_files(Path.cwd())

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
is_calibrator = data_table["IS_CALIBRATOR"][indices] if "IS_CALIBRATOR" in data_table else None
print(f"Supernovae loaded: {len(z_hd)} (Paper N=1701)")

print("Factorizing STAT+SYS Covariance Matrix via Cholesky Decomposition...")
cov_matrix = load_pantheon_covariance(n_full)
cov_filtered = cov_matrix[np.ix_(indices, indices)]
del cov_matrix

err_diag = np.sqrt(np.diag(cov_filtered))
cho_cov = cho_factor(cov_filtered, lower=True)


def exact_chi2(residual_vec):
    """Computes R^T C^-1 R via exact Cholesky triangular solves without forming C^-1."""
    return float(residual_vec @ cho_solve(cho_cov, residual_vec))


# Prepare optional N = 1580 (zHD > 0.01 & IS_CALIBRATOR == 0) analytical M_B-marginalized solver (Sec. 8.3.5)
cho_sub_1580 = None
sub_1580_mask = None
ones_cinv_ones_1580 = None
if is_calibrator is not None:
    sub_1580_mask = (z_hd > 0.01) & (is_calibrator == 0)
    if int(np.sum(sub_1580_mask)) > 10:
        sub_idx = np.where(sub_1580_mask)[0]
        cov_sub = cov_filtered[np.ix_(sub_idx, sub_idx)]
        cho_sub_1580 = cho_factor(cov_sub, lower=True)
        ones_vec = np.ones(len(sub_idx), dtype=float)
        ones_cinv_ones_1580 = float(ones_vec @ cho_solve(cho_sub_1580, ones_vec))


def marginalized_shape_chi2_1580(mu_model_full):
    """Analytically marginalizes global zero-point M_B across strictly non-calibrator z_HD > 0.01 flow."""
    r_sub = mu_data[sub_1580_mask] - mu_model_full[sub_1580_mask]
    cinv_r = cho_solve(cho_sub_1580, r_sub)
    ones_cinv_r = float(np.sum(cinv_r))
    return float((r_sub @ cinv_r) - (ones_cinv_r ** 2) / ones_cinv_ones_1580)


# ==========================================
# 3. PHYSICS BASELINES: PLANCK 2018 & VED DUAL-SEAM ENGINE (EQS. 105-107)
# ==========================================
C_LIGHT = 299792.458
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
OMEGA_R_PHYS = 4.1837e-5

# VED Topological & Rheological Constants (Secs. 7.2, 7.10.4 & 8.3.1, Eqs. 69-79, 105-107)
ALPHA_IR_INV = 137.035999                   # Frozen Thomson RG endpoint (Eq. 38)
Z_TRANS = 0.641                             # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                               # Transition width (Eq. 107)
Z_C = 1.5e6                                 # Post-BBN square-root dielectric saturation (Sec. 7.11.1)
OM_EPOCH_I = 0.311608                       # Simple Cubic site percolation p_c (Eqs. 61, 63)
TAU_CRIT = 1.0 / (2.0 * np.pi)              # Frenkel spinodal limit (Eqs. 4, 45)
SAFETY_MARGIN = 1.0 - 2.0 / ALPHA_IR_INV    # Pair-polarization factor 1 - 2*alpha_IR (Eq. 46)
ZETA_SAT = TAU_CRIT * SAFETY_MARGIN         # 0.1568321 (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0                # 0.0522774 (Eq. 76; 0 on Thin-Seam Floor)
B_VISC_THEORY = np.sqrt(1.0 - DELTA_OMEGA)  # 0.9735105 (Eq. 78)

Y_MAX = 0.418 / 2.0                         # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                           # sin(theta_C) thick-seam ansatz (Eq. 69; 0 Thin-Seam)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)       # 0.177975 (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)           # 1.216508 (Eq. 71)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO    # 0.1074296 (Sec. 3.2.2, Eq. 26)

H_FAST_THEORY = 75.6129                     # Static Thick-Seam primordial ceiling (Eq. 73)
H_LOCAL_EXACT = H_FAST_THEORY * B_VISC_THEORY                   # 73.60995 km/s/Mpc (Eq. 79)
H_LOCAL_THEORY = round(H_LOCAL_EXACT, 2)                        # 73.61 km/s/Mpc
OM_PHYS_THEORY = OM_EPOCH_I / (G_EARLY * (1.0 - DELTA_OMEGA))   # 0.270279 (Eq. 75)
OM_EFF_THEORY = round(OM_PHYS_THEORY + DELTA_OMEGA, 4)          # 0.3226   (Eq. 77)

# Companion k = 0 Thin-Seam Floor theta_*-locked H_0 roots (Sec. 7.10.4, Table 5)
H0_THIN_PURE_ELASTIC = 67.4711              # Thin-Seam Pure Elastic w === -1 (Table 5: 67.47)
H0_THIN_2BZ_RI1 = 66.4562                   # Thin-Seam 2B Zener r_I = 1 (Table 5: 66.46)
H0_THIN_2BZ_R01 = 66.3298                   # Thin-Seam 2B Zener r_0 = 1 (Table 5: 66.33)


def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


# Integrate I(z) = int_0^z S(z')/(1+z') dz' directly on the fine 20,000-point Z_GRID
# (711 nodes per Delta_z = 0.082, zero coarse-to-fine linear interpolation kinks) plus a [z_max, 35] tail.
Z_GRID = np.linspace(0.0, float(np.max(z_hd)) * 1.02, 20000)
DZ_GRID = np.diff(Z_GRID)
S_GRID = safe_sigmoid((Z_TRANS - Z_GRID) / WIDTH)
CHI_G_GRID = (DELTA_EFF * (1.0 - S_GRID)) / (1.0 - DELTA_EFF * (1.0 - S_GRID))
CUBED_GRID = (1.0 + Z_GRID) ** 3
QUART_GRID = (1.0 + Z_GRID) ** 4

I_JAM_GRID = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (S_GRID[:-1] / (1.0 + Z_GRID[:-1]) + S_GRID[1:] / (1.0 + Z_GRID[1:])) * DZ_GRID),
])
F_DE_GRID = np.exp(-CREEP_COEFF * I_JAM_GRID)

_Z_TAIL = np.linspace(float(Z_GRID[-1]), 35.0, 8000)
_S_TAIL = safe_sigmoid((Z_TRANS - _Z_TAIL) / WIDTH)
_I_TAIL = float(np.sum(0.5 * (_S_TAIL[:-1] / (1.0 + _Z_TAIL[:-1]) + _S_TAIL[1:] / (1.0 + _Z_TAIL[1:])) * np.diff(_Z_TAIL)))
I_JAM_INF = float(I_JAM_GRID[-1]) + _I_TAIL
F_DE_INF = float(np.exp(-CREEP_COEFF * I_JAM_INF))
R0_FROM_RI1 = float(np.exp(-3.0 * ZETA_SAT * I_JAM_INF))        # 0.7937 (Epoch-I equipartition r_I = 1)
S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))

assert abs(float(F_DE_GRID[0]) - 1.0) < 1.0e-15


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
    Direct-Sum Single-Metric Static Thick-Seam VED distance modulus (Sec. 8.3.1, Eqs. 83-84, 105-106).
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
    assert abs(float(e2_grid[0]) - 1.0) < 1.0e-13, "Friedmann E^2(0) = 1 normalization violated!"
    h_grid = h_local_opt * np.sqrt(np.maximum(e2_grid, 1.0e-12))
    inv_h = C_LIGHT / h_grid
    chi_grid = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * DZ_GRID)])
    dl_mpc = (1.0 + z_hel_arr) * np.interp(z_hd_arr, Z_GRID, chi_grid)
    return 5.0 * np.log10(np.maximum(dl_mpc, 1.0e-10)) + 25.0


def get_mu_ved_thin_seam(z_hd_arr, z_hel_arr, h0_thin, r0_ratio=0.0):
    """
    Hashin-Shtrikman Thin-Seam Floor distance modulus (chi_g === 0, Delta_Omega_pin = 0,
    Omega_m,0 = p_c = 0.311608, Sec. 3.2.2 & Sec. 7.10.4 Table 5):
      - r0_ratio = 0.0: Thin-Seam Pure Elastic w === -1
      - r0_ratio > 0.0: Thin-Seam Two-Branch Zener thawing solid
    """
    hl = h0_thin / 100.0
    or_0 = OMEGA_R_PHYS / (hl ** 2)
    om_de_0 = 1.0 - OM_EPOCH_I - or_0
    if r0_ratio == 0.0:
        fde_grid = 1.0
    else:
        fde_grid = (1.0 + r0_ratio * np.exp(3.0 * ZETA_SAT * I_JAM_GRID)) / (1.0 + r0_ratio)
    e2_grid = OM_EPOCH_I * CUBED_GRID + or_0 * QUART_GRID + om_de_0 * fde_grid
    assert abs(float(e2_grid[0]) - 1.0) < 1.0e-13, "Thin-Seam E^2(0) = 1 normalization violated!"
    h_grid = h0_thin * np.sqrt(np.maximum(e2_grid, 1.0e-12))
    inv_h = C_LIGHT / h_grid
    chi_grid = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * DZ_GRID)])
    dl_mpc = (1.0 + z_hel_arr) * np.interp(z_hd_arr, Z_GRID, chi_grid)
    return 5.0 * np.log10(np.maximum(dl_mpc, 1.0e-10)) + 25.0


# --- Evaluate Fixed Planck Baseline, Static Thick-Seam (73.61) & Companion Thin-Seam Endpoints ---
mu_planck = get_mu_planck(z_hd, z_hel)
R_planck = mu_data - mu_planck
chi2_planck = exact_chi2(R_planck)

mu_ved_theo = get_mu_ved_direct_sum(z_hd, z_hel, H_LOCAL_EXACT)
chi2_ved_theo = exact_chi2(mu_data - mu_ved_theo)

mu_thin_el = get_mu_ved_thin_seam(z_hd, z_hel, H0_THIN_PURE_ELASTIC, r0_ratio=0.0)
mu_thin_2bz_ri = get_mu_ved_thin_seam(z_hd, z_hel, H0_THIN_2BZ_RI1, r0_ratio=R0_FROM_RI1)
mu_thin_2bz_r0 = get_mu_ved_thin_seam(z_hd, z_hel, H0_THIN_2BZ_R01, r0_ratio=1.0)

chi2_thin_el = exact_chi2(mu_data - mu_thin_el)
chi2_thin_2bz_ri = exact_chi2(mu_data - mu_thin_2bz_ri)
chi2_thin_2bz_r0 = exact_chi2(mu_data - mu_thin_2bz_r0)

# ==========================================
# 4. NELDER-MEAD + BRENT HEADROOM OPTIMIZATION (TEST I, SEC. 8.3.3 & TABLE 8)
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
    options={"xatol": 1.0e-6, "fatol": 1.0e-8},
)
res_brent = minimize_scalar(objective_vacuum, bounds=(55.0, 90.0), method="bounded", options={"xatol": 1.0e-8})

best_H0 = float(np.atleast_1d(res.x)[0])
chi2_vac_opt = float(res.fun)
d_chi2_opt = chi2_vac_opt - chi2_planck
d_chi2_theo = chi2_ved_theo - chi2_planck

assert abs(best_H0 - float(res_brent.x)) < 1.0e-3, "Nelder-Mead and Brent 1D optima diverged!"
if not SELF_TEST_MODE:
    assert len(z_hd) == 1701, f"Expected N=1701 Pantheon+ rows, got {len(z_hd)}"
    assert 4326.0 < chi2_planck < 4330.0
    assert 73.35 < best_H0 < 73.50 and 1761.0 < chi2_vac_opt < 1764.0
    assert 1763.5 < chi2_ved_theo < 1766.0
    assert 4250.0 < chi2_thin_el < 4278.0 and 4865.0 < chi2_thin_2bz_ri < chi2_thin_2bz_r0 < 4985.0

print("\n--- TEST I: RAW STRESS TEST RESULTS (N=1701, Secs. 8.3.3-8.3.4, Table 8 & Table 5) ---")
print(f"Planck (67.36) Chi2_1701:        {chi2_planck:.2f} (Paper: 4327.48)")
print(f"VED Floated-H0 Optimum:          H0 = {best_H0:.2f} km/s/Mpc (H_fast = {best_H0 / B_VISC_THEORY:.2f}; Paper: 73.42 / 75.42)")
print(f"VED Optimum Chi2_1701:           {chi2_vac_opt:.2f} (Delta Chi2 = {d_chi2_opt:+.2f}; Paper: 1762.44 / -2565.05)")
print(f"VED Thick-Seam Theory (73.61):   {chi2_ved_theo:.2f} (Delta Chi2 = {d_chi2_theo:+.2f}; Paper: 1764.73 / -2562.75)")
print("-" * 86)
print("[Companion k = 0 Thin-Seam Floor Endpoints (chi_g === 0, Sec. 7.10.4 Table 5)]")
print(f"Thin-Seam Pure Elastic (67.47):  Chi2_1701 = {chi2_thin_el:.2f} (Paper Table 5: 4263.39)")
print(
    f"Thin-Seam 2B Zener (66.46-66.33):Chi2_1701 = {chi2_thin_2bz_ri:.1f}--{chi2_thin_2bz_r0:.1f} "
    f"(Paper Table 5: 4883--4965; reflects SH0ES M_B anchor)"
)

if cho_sub_1580 is not None:
    n_sub = int(np.sum(sub_1580_mask))
    c2_m_pl = marginalized_shape_chi2_1580(mu_planck)
    dc2_m_thick = marginalized_shape_chi2_1580(mu_ved_theo) - c2_m_pl
    dc2_m_el = marginalized_shape_chi2_1580(mu_thin_el) - c2_m_pl
    dc2_m_2bz_ri = marginalized_shape_chi2_1580(mu_thin_2bz_ri) - c2_m_pl
    dc2_m_2bz_r0 = marginalized_shape_chi2_1580(mu_thin_2bz_r0) - c2_m_pl
    if not SELF_TEST_MODE and n_sub == 1580:
        assert 1.25 < dc2_m_thick < 1.45 and -1.40 < dc2_m_2bz_ri < dc2_m_2bz_r0 < -1.05, (
            f"Unexpected N=1580 shape Delta Chi2: thick={dc2_m_thick:+.4f}, "
            f"2BZ(r_I=1)={dc2_m_2bz_ri:+.4f}, 2BZ(r_0=1)={dc2_m_2bz_r0:+.4f}"
        )
    print(
        f"M_B-Marginalized Shape (N={n_sub}): Thick-Seam Delta Chi2 = {dc2_m_thick:+.2f} (Paper: +1.34) | "
        f"Thin Pure Elastic = {dc2_m_el:+.2f} (+0.44) | Thin 2B Zener [r_I=1, r_0=1] = {dc2_m_2bz_ri:+.2f} to {dc2_m_2bz_r0:+.2f} (-1.29 to -1.15)"
    )

# ==========================================
# 5. PLOTTING (PNG & PDF EXPORT)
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
curve_theo = get_mu_ved_direct_sum(z_sort, z_sort, H_LOCAL_EXACT) - mu_pl_sort
curve_thin_el = get_mu_ved_thin_seam(z_sort, z_sort, H0_THIN_PURE_ELASTIC, r0_ratio=0.0) - mu_pl_sort

plt.plot(
    z_sort, curve_opt, "r-", linewidth=2.6,
    label=rf"Floated-$H_0$ Direct-Sum Optimum ($H_0 = {best_H0:.2f}$, $\Delta\chi^2 = {d_chi2_opt:.1f}$)",
)
plt.plot(
    z_sort, curve_theo, "navy", linestyle="--", linewidth=2.2,
    label=rf"Zero-Param Static Thick-Seam ($H_{{\mathrm{{local}}}} = {H_LOCAL_THEORY:.2f}$, $\Omega_m^{{\mathrm{{eff}}}} = {OM_EFF_THEORY:.4f}$)",
)
plt.plot(
    z_sort, curve_thin_el, "teal", linestyle="-.", linewidth=1.8,
    label=rf"Zero-Param Thin-Seam Pure Elastic ($H_0 = {H0_THIN_PURE_ELASTIC:.2f}$, $\chi^2_{{1701}} = {chi2_thin_el:.1f}$)",
)

plt.axhline(0.0, color="k", linestyle=":")
plt.xlabel("Redshift $z$", fontsize=12)
plt.ylabel(r"Magnitude Residual $\mu - \mu_{\mathrm{Planck}}$ (mag)", fontsize=12)
plt.title(
    rf"Pantheon+ Test I: Raw Stress Test ($N = {len(z_hd)}$, Dual-Seam $k = 0$ Bracket)"
    + "\n"
    + rf"Direct-Sum Single-Metric Engine: $\Delta\chi^2 = {d_chi2_opt:.1f}$",
    fontsize=13.0,
)
plt.legend(loc="upper right", fontsize=9.2, framealpha=0.93)
plt.ylim(-0.6, 0.4)
plt.grid(True, alpha=0.3)
plt.tight_layout()
for fname in ("Figure_Test1_ExactCovariant_StressTest.png", "Figure_Test1_ExactCovariant_StressTest.pdf"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("\nPlots saved as 'Figure_Test1_ExactCovariant_StressTest.png' and 'Figure_Test1_ExactCovariant_StressTest.pdf'.")
if "agg" not in matplotlib.get_backend().lower():
    plt.show()
plt.close(fig)
