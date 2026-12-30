#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib requests

"""
Vacuum Elastodynamics (v6.8-v13) — Pantheon+ Test III Hubble-Flow Shape Audit
Dedicated Standalone Validation Module (Canonical Repo Name:
  ved_sec8_3_pantheon_test3_shape_audit.py)
Generates Figure 3 Bottom ('Figure3b_Pantheon_Shape.png', 'Figure3b_Pantheon_Shape.pdf',
and 'Figure3b_Pantheon_Shape_Test_Covariant.png') for Sections 7.10.4 & 8.3.5,
Tables 5, 8 & 9.

Synchronized with main_updated_v6_8-v13.tex:
- Evaluates M_B-marginalized non-calibrator Hubble-flow shape consistency (N = 1580,
  z_HD > 0.01 & IS_CALIBRATOR == 0; parenthetical N = 1590 check) across the full
  Tier II k = 0 Dual-Seam Cosmological Homogenization Bracket:
  * PR4/DR2/ISW-Viable Hashin-Shtrikman Thin-Seam Floor (chi_g = 0, dOm_pin = 0,
    Om_m,0 = p_c = 0.3116): Two-Branch Zener thawing [r_I = 1, r_0 = 1]
    (Delta chi^2_1580 = -1.29 to -1.15 on the (1+z)^4 grid [-1.30 to -1.16 under
    Table 5's 64-node Fermi-Dirac quadrature], outperforming floated-Om LCDM by
    Delta chi^2_opt = -0.39 to -0.25, Delta AIC_opt = -2.39 to -2.25) and Pure
    Elastic w = -1 (Delta chi^2_1580 = +0.44).
  * Static Thick-Seam Upper-Bound Ceiling (G_early = 1.2165 G_0, dOm = 0.0523,
    Om_m,0^eff = 0.3226): Bingham creep (chi^2_1580 = 1388.66, Delta chi^2_Planck = +1.34,
    Delta chi^2_opt = +2.25, Delta AIC_opt = +0.25).
- Unifies both seam branches on the direct fine-step 20,000-point Z_GRID integral
  (removing coarse Z_ASYMP linear-interpolation kinks), widens the logistic clip to
  [-500, 500] for analytically convergent improper quadrature, hardens atomic .part
  downloads/caches, and updates equation citations to v13.tex (Eqs. 4, 14-15, 26,
  38, 45-46, 61, 63, 69-71, 73, 75-79, 83-84, 99, 105-108; Tables 5, 8 & 9).
"""

import sys
sys.dont_write_bytecode = True

from pathlib import Path
import os
import requests
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar

SELF_TEST_MODE = "--self-test" in sys.argv

# ==========================================
# 1. SETUP, ATOMIC CACHE DISCOVERY & DATA DOWNLOAD
# ==========================================
print("--- RUNNING PANTHEON+ SHAPE CONSISTENCY TEST (TEST III, Secs. 7.10.4 & 8.3.5) ---")
print("Objective: Verify Marginalized Hubble-Flow Expansion Shape (Eq. 108, Tables 5, 8 & 9)")
print("Engine: Direct-Sum Single-Metric Dual-Seam k=0 Bracket (Thick-Seam Ceil. & Thin-Seam 2B Zener Floor)")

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
    """Search working directory, ./data/, script_dir/data/, and ../data/ before atomic download."""
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    search_dirs = (
        Path.cwd(),
        Path.cwd() / "data",
        script_dir,
        script_dir / "data",
        script_dir.parent,
        script_dir.parent / "data",
    )
    for base in search_dirs:
        candidate = base / filename
        if candidate.is_file() and candidate.stat().st_size > 0:
            print(f"Found {filename} at '{candidate}', using local copy.")
            return candidate

    target = (Path.cwd() / "data" / filename) if (Path.cwd() / "data").is_dir() else (Path.cwd() / filename)
    tmp_target = target.with_name(f"{filename}.part")
    print(f"Downloading {filename} -> '{target}'...")
    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp_target, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp_target, target)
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
    if "IS_CALIBRATOR" not in col_idx:
        raise KeyError(f"'IS_CALIBRATOR' column required in {dat_path}")
    n_rows = len(lines) - 1

    float_cols = tuple(c for c in ("zHD", "zHEL", "m_b_corr", "MU_SH0ES") if c in col_idx)
    table = {c: np.empty(n_rows, dtype=float) for c in float_cols}
    table["IS_CALIBRATOR"] = np.empty(n_rows, dtype=int)

    for row_i, ln in enumerate(lines[1:]):
        parts = ln.split()
        for c in float_cols:
            table[c][row_i] = float(parts[col_idx[c]])
        table["IS_CALIBRATOR"][row_i] = int(float(parts[col_idx["IS_CALIBRATOR"]]))
    return table


def load_pantheon_covariance(n_full):
    """Load 1701x1701 STAT+SYS covariance from fast .cov.npy cache if present, else parse .cov."""
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    search_dirs = (
        Path.cwd(),
        Path.cwd() / "data",
        script_dir,
        script_dir / "data",
        script_dir.parent,
        script_dir.parent / "data",
    )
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
        tmp_npy = cov_path.parent / f"{COV_NPY_FILE}.part"
        try:
            with open(tmp_npy, "wb") as fh:
                np.save(fh, cov_arr)
            os.replace(tmp_npy, npy_out)
        except OSError:
            tmp_npy.unlink(missing_ok=True)
    return cov_arr


def _generate_synthetic_self_test_files(base_dir):
    """Writes a compact synthetic Pantheon+-format .dat and .cov pair for offline --self-test CI runs."""
    rng = np.random.default_rng(2026)
    z_low_cal = rng.uniform(0.002, 0.009, 15)
    z_mid_cal = rng.uniform(0.0105, 0.0165, 10)
    z_hf = np.geomspace(0.011, 2.26, 120)
    z_all = np.concatenate([z_low_cal, z_mid_cal, z_hf])
    is_cal = np.array([1] * 25 + [0] * 120, dtype=int)
    n_tot = len(z_all)

    dl_approx = (299792.458 / 67.36) * z_all * (1.0 + 0.76 * z_all)
    mu_m = 5.0 * np.log10(dl_approx) + 25.0 + rng.normal(0.0, 0.11, size=n_tot)
    mb_m = mu_m - 19.253

    dat_p = base_dir / DATA_FILE
    with open(dat_p, "w", encoding="utf-8") as f:
        f.write("CID zHD zHEL m_b_corr MU_SH0ES IS_CALIBRATOR\n")
        for idx, (zv, mbv, muv, ic) in enumerate(zip(z_all, mb_m, mu_m, is_cal)):
            f.write(f"SN{idx:04d} {zv:.6f} {zv:.6f} {mbv:.6f} {muv:.6f} {ic}\n")

    sig = np.full(n_tot, 0.12)
    cov_m = np.diag(sig ** 2) + 0.0003 * np.ones((n_tot, n_tot))
    cov_p = base_dir / COV_FILE
    with open(cov_p, "w", encoding="utf-8") as f:
        f.write(f"{n_tot}\n")
        for val in cov_m.ravel():
            f.write(f"{val:.8e}\n")


if SELF_TEST_MODE:
    print("[SELF-TEST MODE] Generating synthetic offline Pantheon+-format dataset...")
    _generate_synthetic_self_test_files(Path.cwd())

dat_path = resolve_or_download(DATA_URL, DATA_FILE)
data_table = load_pantheon_dat(dat_path)
n_full = len(data_table["zHD"])
cov_full = load_pantheon_covariance(n_full)

# ==========================================
# 2. DUAL-SEAM DIRECT-SUM SINGLE-METRIC ENGINE (SECS. 3.2.2, 7.10.4 & 8.3.1)
# ==========================================
C_LIGHT = 299792.458
Z_TRANS = 0.641                     # Simple Cubic percolation redshift (Eq. 14)
WIDTH = 0.082                       # Derived geometric Jacobian width (Eq. 107)
Z_C = 1.5e6                         # Post-BBN dielectric saturation crossover benchmark (Sec. 7.11.1, Eq. 99)
OMEGA_R_PHYS = 4.1837e-5            # Physical photon + neutrino radiation density

# Planck 2018 Baseline
H0_PLANCK = 67.36
OM_PLANCK = 0.3153

# Zero-Late-Time-Parameter VED Constants (k = 0)
ALPHA_IR_INV = 137.035999                  # Frozen Thomson RG endpoint (Eq. 38)
OM_EPOCH_I = 0.311608                      # Simple Cubic site percolation p_c (Eqs. 61, 63)
TAU_CRIT = 1.0 / (2.0 * np.pi)             # Frenkel spinodal limit (Eqs. 4, 45)
SAFETY_MARGIN = 1.0 - 2.0 / ALPHA_IR_INV   # Pair-polarization factor 1 - 2*alpha_IR (Eq. 46)
ZETA_SAT = TAU_CRIT * SAFETY_MARGIN        # 0.1568321 (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0               # 0.0522774 (Eq. 76, Static Thick-Seam; 0 on Thin-Seam)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)        # 0.9735105 (Eq. 78)

Y_MAX = 0.418 / 2.0                        # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                          # sin(theta_C) thick-seam ansatz (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)      # 0.177975 (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)          # 1.216508 (Eq. 71)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO   # 0.1074296 (Sec. 3.2.2, Eq. 26)

H_FAST_EXACT = 75.6129                     # CMB theta_*-locked Thick-Seam ceiling (Eq. 73)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC      # 73.60995 km s^-1 Mpc^-1 (Eq. 79)
OM_PHYS_THEORY = OM_EPOCH_I / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 (Eq. 75)
OM_EFF_THEORY = round(OM_PHYS_THEORY + DELTA_OMEGA, 4)         # 0.3226   (Eq. 77)

# Thin-Seam Floor theta_*-locked poles (Table 5, Sec. 7.10.4: chi_g = 0, dOm_pin = 0, Om_m,0 = p_c)
H0_THIN_2BZ_R0 = 66.33                     # Two-Branch Zener observer-epoch equipartition (r_0 = 1)
H0_THIN_2BZ_RI = 66.46                     # Two-Branch Zener primordial equipartition (r_I = 1)
H0_THIN_ELASTIC = 67.47                    # Pure Elastic w = -1 limit (r_0 = 0)


def safe_sigmoid(x):
    """Float64-convergent logistic sigmoid (underflows cleanly to 0.0 for x <= -500)."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


# Exact asymptotic percolation integral I(infty) and unified 20,000-point redshift grid
# (711 nodes per Delta_z = 0.082 for BOTH Thin-Seam 2B Zener and Static Thick-Seam Bingham).
I_ASYMP_INF, _ = quad(
    lambda z: safe_sigmoid((Z_TRANS - z) / WIDTH) / (1.0 + z),
    0.0,
    np.inf,
    epsrel=1.0e-12,
)
R0_PRIMORDIAL_EQUIP = float(np.exp(-3.0 * ZETA_SAT * I_ASYMP_INF))  # r_0 = 0.7937 for r_I = 1
F_DE_INF = float(np.exp(-CREEP_COEFF * I_ASYMP_INF))                # 0.948603
S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))

Z_MAX_ALL = float(np.max(data_table["zHD"])) * 1.02
Z_GRID = np.linspace(0.0, Z_MAX_ALL, 20000)
DZ_GRID = np.diff(Z_GRID)
S_GRID = safe_sigmoid((Z_TRANS - Z_GRID) / WIDTH)
I_GRID = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (S_GRID[:-1] / (1.0 + Z_GRID[:-1]) + S_GRID[1:] / (1.0 + Z_GRID[1:])) * DZ_GRID),
])
F_DE_GRID = np.exp(-CREEP_COEFF * I_GRID)
CHI_G_GRID = (DELTA_EFF * (1.0 - S_GRID)) / (1.0 - DELTA_EFF * (1.0 - S_GRID))
CUBED_GRID = (1.0 + Z_GRID) ** 3
QUART_GRID = (1.0 + Z_GRID) ** 4

assert abs(float(F_DE_GRID[0]) - 1.0) < 1.0e-15


def get_mu_lcdm(z_hd_arr, z_hel_arr, om_val, h0_val=H0_PLANCK):
    """Flat-LCDM distance modulus for arbitrary matter fraction om_val (with radiation)."""
    or_l = OMEGA_R_PHYS / ((h0_val / 100.0) ** 2)
    ol_l = 1.0 - om_val - or_l
    e2 = om_val * CUBED_GRID + or_l * QUART_GRID + ol_l
    assert abs(float(e2[0]) - 1.0) < 1.0e-13, "LCDM E^2(0) = 1 normalization failed!"
    h_grid = h0_val * np.sqrt(np.maximum(e2, 1.0e-12))
    inv_h = C_LIGHT / h_grid
    chi_grid = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * DZ_GRID)])
    dl_mpc = (1.0 + z_hel_arr) * np.interp(z_hd_arr, Z_GRID, chi_grid)
    return 5.0 * np.log10(np.maximum(dl_mpc, 1.0e-10)) + 25.0


def get_mu_ved_direct_sum(z_hd_arr, z_hel_arr, h_local=H_LOCAL_EXACT):
    """Zero-parameter Direct-Sum Static Thick-Seam VED distance modulus (Eqs. 83-84, 105-106, Delta M_SNIa = 0)."""
    hl = h_local / 100.0
    or_0 = OMEGA_R_PHYS / (hl ** 2)
    or_zc = or_0 * ((1.0 + Z_C) ** 4)
    x_0 = (OM_PHYS_THEORY + or_0) / or_zc
    g_pol_0 = 1.0 + CHI_G_0 / np.hypot(1.0, x_0)
    x_grid = (OM_PHYS_THEORY * CUBED_GRID + or_0 * QUART_GRID) / or_zc
    gp_grid = 1.0 + CHI_G_GRID / np.hypot(1.0, x_grid)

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
    assert abs(float(e2_grid[0]) - 1.0) < 1.0e-13, "Thick-Seam E^2(0) = 1 normalization failed!"
    h_grid = h_local * np.sqrt(np.maximum(e2_grid, 1.0e-12))
    inv_h = C_LIGHT / h_grid
    chi_grid = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * DZ_GRID)])
    dl_mpc = (1.0 + z_hel_arr) * np.interp(z_hd_arr, Z_GRID, chi_grid)
    return 5.0 * np.log10(np.maximum(dl_mpc, 1.0e-10)) + 25.0


def get_mu_ved_thin_seam(z_hd_arr, z_hel_arr, r0_2bz=1.0, h0_thin=H0_THIN_2BZ_R0):
    """
    Zero-parameter Hashin-Shtrikman Thin-Seam Floor distance modulus (Secs. 3.2.2 & 7.10.4, Table 5).
    Enforces chi_g = 0, Delta_Omega_pin = 0, Om_m,0 = p_c = 0.311608, and covariantly conserved
    Two-Branch Zener thawing f_DE^2B(z) = (1 + r_0 * exp[3 * zeta_sat * I(z)]) / (1 + r_0)
    (reducing at r_0 = 0 directly to the Thin-Seam Pure Elastic w = -1 limit).
    """
    or_0 = OMEGA_R_PHYS / ((h0_thin / 100.0) ** 2)
    om_de_0 = 1.0 - OM_EPOCH_I - or_0
    f_de_2b = (1.0 + r0_2bz * np.exp(3.0 * ZETA_SAT * I_GRID)) / (1.0 + r0_2bz)
    e2_grid = OM_EPOCH_I * CUBED_GRID + or_0 * QUART_GRID + om_de_0 * f_de_2b
    assert abs(float(e2_grid[0]) - 1.0) < 1.0e-13, "Thin-Seam E^2(0) = 1 normalization failed!"
    h_grid = h0_thin * np.sqrt(np.maximum(e2_grid, 1.0e-12))
    inv_h = C_LIGHT / h_grid
    chi_grid = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * DZ_GRID)])
    dl_mpc = (1.0 + z_hel_arr) * np.interp(z_hd_arr, Z_GRID, chi_grid)
    return 5.0 * np.log10(np.maximum(dl_mpc, 1.0e-10)) + 25.0


# ==========================================
# 3. EXACT ANALYTIC M_B-MARGINALIZED SHAPE AUDIT (SECS. 7.10.4 & 8.3.5, EQ. 108)
# ==========================================
def run_shape_audit(mask_bool, label_str, use_mb_corr=True, is_primary_1580=True):
    idx = np.where(mask_bool)[0]
    cov_sub = cov_full[np.ix_(idx, idx)]
    cho_sub = cho_factor(cov_sub, lower=True)

    n_sub = len(idx)
    ones = np.ones(n_sub, dtype=float)
    w_ones = cho_solve(cho_sub, ones)
    a_norm = float(np.dot(ones, w_ones))

    z_hd_sub = data_table["zHD"][idx]
    z_hel_sub = data_table["zHEL"][idx] if "zHEL" in data_table else z_hd_sub
    y_obs = (
        data_table["m_b_corr"][idx]
        if (use_mb_corr and "m_b_corr" in data_table)
        else data_table["MU_SH0ES"][idx]
    )

    def analytic_marg_chi2(mu_model):
        r = y_obs - mu_model
        chi2_unmarg = float(r @ cho_solve(cho_sub, r))
        proj = float(np.dot(w_ones, r))
        best_shift = proj / a_norm
        chi2_marg = chi2_unmarg - (proj ** 2) / a_norm
        return chi2_marg, best_shift

    # 1. Fixed Planck 2018 LCDM (Om = 0.3153, Tables 5, 8 & 9 baseline)
    mu_pl = get_mu_lcdm(z_hd_sub, z_hel_sub, OM_PLANCK, H0_PLANCK)
    chi2_pl, shift_pl = analytic_marg_chi2(mu_pl)

    # 2. Best-Fit Flat LCDM (Om floated on Hubble flow: k_shape = 1, Eq. 108 & Table 8 baseline)
    res_opt = minimize_scalar(
        lambda om: analytic_marg_chi2(get_mu_lcdm(z_hd_sub, z_hel_sub, om, H0_PLANCK))[0],
        bounds=(0.15, 0.55),
        method="bounded",
        options={"xatol": 1.0e-6},
    )
    om_lcdm_opt = float(res_opt.x)
    mu_opt = get_mu_lcdm(z_hd_sub, z_hel_sub, om_lcdm_opt, H0_PLANCK)
    chi2_opt, shift_opt = analytic_marg_chi2(mu_opt)

    # 3. Zero-Parameter VED Static Thick-Seam Ceiling (k_shape = 0: 75.61 -> 73.61, Om_eff = 0.3226)
    mu_ved = get_mu_ved_direct_sum(z_hd_sub, z_hel_sub, H_LOCAL_EXACT)
    chi2_ved, shift_ved = analytic_marg_chi2(mu_ved)

    dchi2_vs_opt = chi2_ved - chi2_opt
    daic_vs_opt = dchi2_vs_opt - 2.0  # VED has k_shape = 0 vs. k_shape = 1 for floated-Om LCDM
    dchi2_vs_pl = chi2_ved - chi2_pl

    # 4. Zero-Parameter VED Thin-Seam Floor (k_shape = 0: 2B Zener [r_I=1, r_0=1] & Pure Elastic w=-1)
    mu_2bz_ri = get_mu_ved_thin_seam(z_hd_sub, z_hel_sub, R0_PRIMORDIAL_EQUIP, H0_THIN_2BZ_RI)
    chi2_2bz_ri, shift_2bz_ri = analytic_marg_chi2(mu_2bz_ri)
    dchi2_2bz_ri_pl = chi2_2bz_ri - chi2_pl
    dchi2_2bz_ri_opt = chi2_2bz_ri - chi2_opt

    mu_2bz_r0 = get_mu_ved_thin_seam(z_hd_sub, z_hel_sub, 1.0, H0_THIN_2BZ_R0)
    chi2_2bz_r0, shift_2bz_r0 = analytic_marg_chi2(mu_2bz_r0)
    dchi2_2bz_r0_pl = chi2_2bz_r0 - chi2_pl
    dchi2_2bz_r0_opt = chi2_2bz_r0 - chi2_opt

    mu_thin_el = get_mu_ved_thin_seam(z_hd_sub, z_hel_sub, 0.0, H0_THIN_ELASTIC)
    chi2_thin_el, shift_thin_el = analytic_marg_chi2(mu_thin_el)
    dchi2_thin_el_pl = chi2_thin_el - chi2_pl

    print(f"\n=== {label_str} (N = {n_sub}) ===")
    if is_primary_1580:
        print(f"Planck LCDM (Om = {OM_PLANCK:.4f} fixed) Marg. Chi2:        {chi2_pl:.2f} (Paper N=1580: 1387.31)")
        print(f"Best-Fit LCDM (Om = {om_lcdm_opt:.4f} floated) Marg. Chi2:     {chi2_opt:.2f} (Paper N=1580: 0.3324 / 1386.41)")
        print(f"VED Static Thick-Seam (k = 0, Om_eff = {OM_EFF_THEORY:.4f}) Chi2:  {chi2_ved:.2f} (Paper N=1580: 1388.66)")
        print(f"-> Thick-Seam Delta Chi2 vs. Best-Fit LCDM (Eq. 108 / Tab 8): {dchi2_vs_opt:+.2f} (Delta AIC_opt = {daic_vs_opt:+.2f}; Paper: +2.25 / +0.25)")
        print(f"-> Thick-Seam Delta Chi2 vs. Fixed Planck  (Eq. 108 / Tabs 8-9): {dchi2_vs_pl:+.2f} (Paper: +1.34 for N=1580)")
        print(
            f"VED Thin-Seam 2B Zener (k = 0, r_I = 1, w0 = -0.9306) Chi2: {chi2_2bz_ri:.2f} "
            f"(Delta Chi2_Planck = {dchi2_2bz_ri_pl:+.2f}, vs. Best-Fit = {dchi2_2bz_ri_opt:+.2f}, "
            f"Delta AIC_opt = {dchi2_2bz_ri_opt - 2.0:+.2f}; Paper Eq. 108 / Tab 8: -1.29 [Tab 5 FD: -1.30])"
        )
        print(
            f"VED Thin-Seam 2B Zener (k = 0, r_0 = 1, w0 = -0.9216) Chi2: {chi2_2bz_r0:.2f} "
            f"(Delta Chi2_Planck = {dchi2_2bz_r0_pl:+.2f}, vs. Best-Fit = {dchi2_2bz_r0_opt:+.2f}, "
            f"Delta AIC_opt = {dchi2_2bz_r0_opt - 2.0:+.2f}; Paper Eq. 108 / Tab 8: -1.15 [Tab 5 FD: -1.16])"
        )
        print(
            f"VED Thin-Seam Pure Elastic (k = 0, w = -1, Om_m = 0.3116) Chi2: {chi2_thin_el:.2f} "
            f"(Delta Chi2_Planck = {dchi2_thin_el_pl:+.2f}; Paper Sec. 8.3.5 / Tab 5: +0.44)"
        )
    else:
        print(f"Planck LCDM (Om = {OM_PLANCK:.4f} fixed) Marg. Chi2:        {chi2_pl:.2f}")
        print(f"Best-Fit LCDM (Om = {om_lcdm_opt:.4f} floated) Marg. Chi2:     {chi2_opt:.2f}")
        print(f"VED Static Thick-Seam (k = 0, Om_eff = {OM_EFF_THEORY:.4f}) Chi2:  {chi2_ved:.2f}")
        print(
            f"-> Parenthetical Inclusive Check (Eq. 108, N=1590): Thick-Seam Delta Chi2 vs. Planck = {dchi2_vs_pl:+.2f} "
            f"(Paper: +1.41); Thin-Seam 2B Zener [r_I=1, r_0=1] = [{dchi2_2bz_ri_pl:+.2f}, {dchi2_2bz_r0_pl:+.2f}] (Paper: -1.17 to -1.01)"
        )

    return {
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
        "shift_2bz_ri": shift_2bz_ri,
        "shift_2bz_r0": shift_2bz_r0,
        "dchi2_2bz_ri_pl": dchi2_2bz_ri_pl,
        "dchi2_2bz_r0_pl": dchi2_2bz_r0_pl,
        "dchi2_2bz_ri_opt": dchi2_2bz_ri_opt,
        "dchi2_2bz_r0_opt": dchi2_2bz_r0_opt,
        "shift_thin_el": shift_thin_el,
        "dchi2_thin_el_pl": dchi2_thin_el_pl,
    }


# Run primary strictly non-calibrator Hubble-flow audit (N = 1580, zero overlap with 42 Cepheid SNe across 37 hosts)
mask_strict_hf = (data_table["zHD"] > 0.01) & (data_table["IS_CALIBRATOR"] == 0)
res_1580 = run_shape_audit(
    mask_strict_hf,
    "PRIMARY STRICT NON-CALIBRATOR HUBBLE FLOW (zHD > 0.01 & IS_CALIBRATOR == 0)",
    use_mb_corr=True,
    is_primary_1580=True,
)

# Parenthetical inclusive zHD > 0.01 (N = 1590) sensitivity check referenced in Sec. 8.3.5 (Eq. 108)
mask_all_z001 = data_table["zHD"] > 0.01
res_1590 = run_shape_audit(
    mask_all_z001,
    "INCLUSIVE BULK FLOW CHECK (zHD > 0.01, includes 10 calibrator light curves in 0.01 < zHD <= 0.017)",
    use_mb_corr=False,
    is_primary_1580=False,
)

if not SELF_TEST_MODE:
    assert len(res_1580["z_hd"]) == 1580 and len(res_1590["z_hd"]) == 1590, (
        f"Expected N=1580 and N=1590 rows, got {len(res_1580['z_hd'])} and {len(res_1590['z_hd'])}"
    )
    assert 0.330 < res_1580["om_opt"] < 0.335
    assert abs(res_1580["dchi2_vs_pl"] - 1.34) < 0.05 and abs(res_1580["dchi2_vs_opt"] - 2.25) < 0.05
    assert -1.36 < res_1580["dchi2_2bz_ri_pl"] < res_1580["dchi2_2bz_r0_pl"] < -1.08
    assert abs(res_1580["dchi2_thin_el_pl"] - 0.44) < 0.05
    assert abs(res_1590["dchi2_vs_pl"] - 1.41) < 0.05
    assert -1.25 < res_1590["dchi2_2bz_ri_pl"] < res_1590["dchi2_2bz_r0_pl"] < -0.95

# Check exact curve amplitudes across [0.01, 2.26]
z_dense = np.linspace(0.01, float(np.max(res_1580["z_hd"])), 600)
mu_v_dense = get_mu_ved_direct_sum(z_dense, z_dense, H_LOCAL_EXACT)
mu_pl_dense = get_mu_lcdm(z_dense, z_dense, OM_PLANCK, H0_PLANCK)
mu_opt_dense = get_mu_lcdm(z_dense, z_dense, res_1580["om_opt"], H0_PLANCK)
mu_2bz_ri_dense = get_mu_ved_thin_seam(z_dense, z_dense, R0_PRIMORDIAL_EQUIP, H0_THIN_2BZ_RI)
mu_2bz_r0_dense = get_mu_ved_thin_seam(z_dense, z_dense, 1.0, H0_THIN_2BZ_R0)

diff_pl_dense = (mu_v_dense + res_1580["shift_ved"]) - (mu_pl_dense + res_1580["shift_pl"])
diff_opt_dense = (mu_v_dense + res_1580["shift_ved"]) - (mu_opt_dense + res_1580["shift_opt"])
diff_2bz_ri_pl_dense = (mu_2bz_ri_dense + res_1580["shift_2bz_ri"]) - (mu_pl_dense + res_1580["shift_pl"])
diff_2bz_r0_pl_dense = (mu_2bz_r0_dense + res_1580["shift_2bz_r0"]) - (mu_pl_dense + res_1580["shift_pl"])

centered_pl_halfspan = 0.5 * float(np.ptp(diff_pl_dense))
max_2bz_abs = max(float(np.max(np.abs(diff_2bz_ri_pl_dense))), float(np.max(np.abs(diff_2bz_r0_pl_dense))))
print(
    f"\nDirect-Sum Shape Span across [0.01, {z_dense[-1]:.2f}]:\n"
    f"  Static Thick-Seam vs. Planck max |diff| = {np.max(np.abs(diff_pl_dense)):.4f} mag "
    f"(peak-to-peak {np.ptp(diff_pl_dense):.4f} mag, centered +/-{centered_pl_halfspan:.3f} mag; Paper: <=0.027 / 0.030 / +-0.015);\n"
    f"  Static Thick-Seam vs. Best-Fit LCDM max |diff| = {np.max(np.abs(diff_opt_dense)):.4f} mag (Paper: <=0.010);\n"
    f"  Thin-Seam 2B Zener [r_I=1, r_0=1] vs. Planck max |diff| = {max_2bz_abs:.4f} mag "
    f"(peak-to-peak {np.ptp(diff_2bz_ri_pl_dense):.4f}-{np.ptp(diff_2bz_r0_pl_dense):.4f} mag; Paper: <=0.016 / ptp 0.024-0.027)"
)

# ==========================================
# 4. PUBLICATION PLOT (DUAL-SEAM k=0 BRACKET ON FIGURE 3 BOTTOM)
# ==========================================
fig, ax = plt.subplots(figsize=(10, 6))
resid_data_pl = res_1580["y_obs"] - (res_1580["mu_pl"] + res_1580["shift_pl"])
ax.errorbar(
    res_1580["z_hd"], resid_data_pl, yerr=res_1580["err_diag"],
    fmt="o", color="lightgrey", alpha=0.3, markersize=3.5,
    label=rf"Pantheon+ Hubble-Flow Residuals ($N = {len(res_1580['z_hd'])}$, $M_B$ Marginalized)",
)

d_2bz_lo = min(res_1580["dchi2_2bz_ri_pl"], res_1580["dchi2_2bz_r0_pl"])
d_2bz_hi = max(res_1580["dchi2_2bz_ri_pl"], res_1580["dchi2_2bz_r0_pl"])
ax.fill_between(
    z_dense, diff_2bz_ri_pl_dense, diff_2bz_r0_pl_dense,
    color="forestgreen", alpha=0.18,
)
ax.plot(
    z_dense, diff_2bz_r0_pl_dense, color="forestgreen", linestyle="-.", linewidth=2.7,
    label=(
        rf"Thin-Seam 2B Zener Floor ($k=0$, $[r_{{\mathrm{{I}}}}=1, r_0=1]$) $-$ Planck $\Lambda$CDM "
        rf"($\Delta\chi^2 = {d_2bz_lo:+.2f}$ to ${d_2bz_hi:+.2f}$, $|\Delta\mu| \leq {max_2bz_abs:.3f}$ mag)"
    ),
)

ax.plot(
    z_dense, diff_pl_dense, "r-", linewidth=2.8,
    label=(
        rf"Static Thick-Seam VED ($k=0$ Ceil.) $-$ Planck $\Lambda$CDM "
        rf"($\Delta\chi^2 = {res_1580['dchi2_vs_pl']:+.2f}$, $|\Delta\mu| \leq {np.max(np.abs(diff_pl_dense)):.3f}$ mag)"
    ),
)
ax.plot(
    z_dense, diff_opt_dense, "navy", linestyle="--", linewidth=2.1,
    label=(
        rf"Static Thick-Seam VED $-$ Best-Fit $\Lambda$CDM "
        rf"($\Omega_m={res_1580['om_opt']:.3f}$, $\Delta\chi^2_{{\mathrm{{opt}}}} = {res_1580['dchi2_vs_opt']:+.2f}$, "
        rf"$\Delta\mathrm{{AIC}} = {res_1580['daic_vs_opt']:+.2f}$)"
    ),
)

ax.axhline(0.0, color="k", linestyle=":")
ax.set_title(
    r"Pantheon+ Test III: Marginalized Hubble-Flow Shape Consistency ($z_{\mathrm{HD}} > 0.01$, $k = 0$ Dual-Seam Bracket)"
    + "\n"
    + rf"Thin-Seam 2B Zener $\Delta\chi^2_{{\mathrm{{Planck}}}} = {d_2bz_lo:+.2f}$ to ${d_2bz_hi:+.2f}$  |  "
    + rf"Static Thick-Seam $\Delta\chi^2_{{\mathrm{{Planck}}}} = {res_1580['dchi2_vs_pl']:+.2f}$ "
    + rf"($\Delta\chi^2_{{\mathrm{{opt}}}} = {res_1580['dchi2_vs_opt']:+.2f}$, $\Delta\mathrm{{AIC}} = {res_1580['daic_vs_opt']:+.2f}$)",
    fontsize=11.4,
)
ax.set_xlabel(r"Redshift $z$", fontsize=12)
ax.set_ylabel(r"Marginalized Shape Residual $\Delta\mu(z)$ (mag)", fontsize=12)
ax.legend(fontsize=8.8, loc="lower left", framealpha=0.94)
ax.set_ylim(-0.25, 0.25)
ax.grid(True, alpha=0.3)
fig.tight_layout()

# Save directly to Figure3b_Pantheon_Shape.png (loaded by main.tex), PDF vector, plus archive alias
for fname in ("Figure3b_Pantheon_Shape.png", "Figure3b_Pantheon_Shape.pdf", "Figure3b_Pantheon_Shape_Test_Covariant.png"):
    fig.savefig(fname, dpi=300, bbox_inches="tight")
print(
    "\nSaved 'Figure3b_Pantheon_Shape.png' (matches Secs. 7.10.4 & 8.3.5 / Fig. 3 Bottom LaTeX), "
    "'Figure3b_Pantheon_Shape.pdf', and 'Figure3b_Pantheon_Shape_Test_Covariant.png'."
)
if "agg" not in matplotlib.get_backend().lower():
    plt.show()
plt.close(fig)
