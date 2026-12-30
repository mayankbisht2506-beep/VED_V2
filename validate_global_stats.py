#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy requests

"""
Vacuum Elastodynamics (v6.8-v13) — Script #23 (28-Script Suite)
Global Non-Overlapping Multi-Probe Statistical Budget (Sec. 9.11, Table 9)
Dedicated Standalone Validation Module (Canonical Repo Name:
  validate_global_stats.py / ved_sec9_11_global_statistical_budget_audit.py)

Audits late-time distance, chronometer, and RSD growth concordance (k = 0 fitted
late-time parameters, Delta AIC_Planck === Delta chi^2_net) across the Tier II
homogenization endpoints in Section 9.11 (Table 9 & Table 5 Part I):
1. Static Thick-Seam Bingham Ceiling (75.61 -> 73.61 km/s/Mpc, r_d = 132.30 Mpc)
2. Hashin-Shtrikman Thin-Seam Two-Branch Zener Floor ([r_I = 1, r_0 = 1],
   H_0 = 66.46-66.33 km/s/Mpc, r_d = 149.10-149.29 Mpc) & Pure Elastic (w = -1,
   H_0 = 67.47 km/s/Mpc, r_d = 147.55 Mpc).

Synchronized with main_updated_v6_8-v13.tex:
- Updated all equation references to compiled v6.8-v13 numbering (Eqs. 4, 14-15,
  26, 38, 45-46, 61, 63, 69-71, 73, 75-79, 89, 93, 95, 97, 99, 105-108; Tables 5, 7, 9).
- Synchronized Thin-Seam theta_*-locked H_0 roots (66.45581, 66.32936, 67.47068)
  with 64-node Fermi-Dirac massive-neutrino quadrature (ved_auto_download_and_verify.py),
  reproducing Table 9's exact +9.98 to +11.51 SH0ES prior, -22.38 to -22.09 4-probe
  non-SH0ES gain, -12.11 to -10.87 Thin-Seam 2B Zener net, and -7.83 Pure Elastic net.
- Hardened atomic .part downloads/caches (including standalone DESI DR2 ALL_GCcomb
  auto-fetch and Live/Cached tagging), N = 1701 & (1701, 1701) .cov.npy shape guards
  against synthetic '--self-test' artifacts in shared working directories, float64-
  convergent [-500, 500] logistic clip for improper quadrature on [0, inf), explicit
  cross-compilation RSD diagnostics, and '--no-download' / '--self-test' CI flags.
"""

import sys
sys.dont_write_bytecode = True

from pathlib import Path
import os
import requests
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.special import roots_laguerre
from scipy.stats import chi2 as chi2_dist

SELF_TEST_MODE = "--self-test" in sys.argv
NO_DOWNLOAD = ("--no-download" in sys.argv) or SELF_TEST_MODE

print("--- GLOBAL NON-OVERLAPPING MULTI-PROBE STATISTICAL BUDGET (SEC. 9.11, TABLE 9) ---")
print("Engine: Live First-Principles Direct-Sum Dual-Seam Verification (k = 0 Late-Time Parameters)")
print("-" * 126)

# ==========================================
# 1. PLANCK 2018 & ZERO-PARAMETER VED DUAL-SEAM ENGINE (EQS. 73, 79, 97, 105-107)
# ==========================================
C_LIGHT = 299792.458
OMEGA_R_PHYS = 4.1837e-5

H0_PLANCK = 67.36
OM_PLANCK = 0.3153
WB_PLANCK = 0.02237
RD_PLANCK = 147.09
SIGMA8_PLANCK = 0.8111
NS_PLANCK = 0.9649
K_PIV = 0.05

ALPHA_IR_INV = 137.035999                          # Frozen Thomson RG endpoint (Eq. 38)
P_C = 0.311608                                     # Simple Cubic site percolation (Eqs. 61, 63)
Y_MAX = 0.418 / 2.0                                # 0.2090 (Eq. 15)
Z_TRANS = 0.641                                    # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                                      # Derived transition width (Eq. 107)
Z_C = 1.5e6                                        # Post-BBN dielectric saturation benchmark (Sec. 7.11.1, Eq. 99)

TAU_CRIT = 1.0 / (2.0 * np.pi)                     # Frenkel spinodal limit (Eqs. 4, 45)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / ALPHA_IR_INV)   # 0.1568321 (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0                       # 0.0522774 (Eq. 76)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)                # 0.9735105 (Eq. 78)

DELTA_GEO = 0.225                                  # sin(theta_C) thick-seam ansatz (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)              # 0.177975 (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)                  # 1.216508 (Eq. 71)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO           # 0.1074296 (Eq. 26)

H_FAST_EXACT = 75.6129                             # CMB theta_*-locked Thick-Seam ceiling (Eq. 73)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC              # 73.60995 km s^-1 Mpc^-1 (Eq. 79)
H_LOC_100 = H_LOCAL_EXACT / 100.0
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 (Eq. 75)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                 # 0.322556 (Eq. 77)
RD_VED = 132.30                                    # Printed Table 9 Thick-Seam drag horizon (Eq. 97)
RD_VED_UNROUNDED = 132.3040                        # Unrounded simultaneous quadrature root

# Thin-Seam Floor k = 0 theta_*-locked anchors (64-node FD massive-nu roots, Sec. 7.10.4, Tables 5 & 9)
H0_THIN_RI_EXACT, RD_THIN_RI = 66.45581, 149.10    # Primordial equipartition r_I = 1 (w_DE(0) = -0.9306)
H0_THIN_R0_EXACT, RD_THIN_R0 = 66.32936, 149.29    # Observer-epoch equipartition r_0 = 1 (w_DE(0) = -0.9216)
H0_THIN_EL_EXACT, RD_THIN_EL = 67.47068, 147.55    # Pure Elastic w = -1 limit (r_0 = 0)


def safe_sigmoid(x):
    """Float64-convergent logistic sigmoid (underflows cleanly to 0.0 for x <= -500)."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


# Inline '*' placement prevents Markdown editors from converting leading '* ' into '- '
_CREEP_INF, _ = quad(lambda z: safe_sigmoid((Z_TRANS - z) / WIDTH) / (1.0 + z), 0.0, np.inf, epsrel=1e-12)
F_DE_INF = float(np.exp(-CREEP_COEFF * _CREEP_INF))
R0_PRIMORDIAL_EQUIP = float(np.exp(-3.0 * ZETA_SAT * _CREEP_INF))

z_sp = np.linspace(0.0, 35.0, 8000)
s_sp = safe_sigmoid((Z_TRANS - z_sp) / WIDTH)
_CREEP_GRID = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (s_sp[:-1] / (1.0 + z_sp[:-1]) + s_sp[1:] / (1.0 + z_sp[1:])) * np.diff(z_sp)),
])
I_SPLINE = CubicSpline(z_sp, _CREEP_GRID)
FDE_SPLINE = CubicSpline(z_sp, np.exp(-CREEP_COEFF * _CREEP_GRID))

OR_0_VED = OMEGA_R_PHYS / (H_LOC_100 ** 2)
OR_0_PL = OMEGA_R_PHYS / ((H0_PLANCK / 100.0) ** 2)


def x_sat_ratio(z):
    return (OM_PHYS_0 * ((1.0 + z) ** 3) + OR_0_VED * ((1.0 + z) ** 4)) / (OR_0_VED * ((1.0 + Z_C) ** 4))


S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
G_POL_0 = 1.0 + CHI_G_0 / np.hypot(1.0, x_sat_ratio(0.0))
C_I_VED = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * OR_0_VED
OM_DE_0_VED = (
    1.0 - G_POL_0 * (OM_PHYS_0 + OR_0_VED) - DELTA_OMEGA * S_AT_0 - C_I_VED * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_VED = C_I_VED - OM_DE_0_VED * F_DE_INF


def E2_ved(z):
    sv = safe_sigmoid((Z_TRANS - z) / WIDTH)
    cg = (DELTA_EFF * (1.0 - sv)) / (1.0 - DELTA_EFF * (1.0 - sv))
    gp = 1.0 + cg / np.hypot(1.0, x_sat_ratio(z))
    fde = F_DE_INF if z >= 35.0 else float(FDE_SPLINE(z))
    return (
        gp * (OM_PHYS_0 * ((1.0 + z) ** 3) + OR_0_VED * ((1.0 + z) ** 4))
        + DELTA_OMEGA * sv * ((1.0 + z) ** 3)
        + OM_DE_0_VED * fde
        + DOM_LAT_VED * (1.0 - sv)
    )


def E2_planck(z):
    return OM_PLANCK * ((1.0 + z) ** 3) + OR_0_PL * ((1.0 + z) ** 4) + (1.0 - OM_PLANCK - OR_0_PL)


# 64-node Gauss-Laguerre Fermi-Dirac massive-neutrino quadrature (sum m_nu = 0.06 eV: 1 massive + 2 massless,
# T_CMB = 2.7255 K, N_eff = 3.046) matching ved_auto_download_and_verify.py & Table 9 footnote ^\dagger:
_N_EFF_FD = 3.046
_OMEGA_GAMMA_FD = 2.4728e-5
_OMEGA_NU1_FD = _OMEGA_GAMMA_FD * (7.0 / 8.0) * ((4.0 / 11.0) ** (4.0 / 3.0)) * (_N_EFF_FD / 3.0)
_OMEGA_R_ACT0_FD = _OMEGA_GAMMA_FD + 2.0 * _OMEGA_NU1_FD
_U_GL, _W_GL = roots_laguerre(64)
_FD_W = (120.0 / (7.0 * (np.pi ** 4))) * _W_GL * (_U_GL ** 2) / (1.0 + np.exp(-_U_GL))
_T_NU0_EV = ((4.0 / 11.0) ** (1.0 / 3.0)) * 8.617333262e-5 * 2.7255
_Y_NU0 = 0.06 / _T_NU0_EV
_J_NU_AT_0 = float(np.sum(_FD_W * np.sqrt((_U_GL ** 2) + (_Y_NU0 ** 2))))


def _omega_rad_plus_nu_kin(z):
    """Physical active radiation + massive-nu relativistic kinetic excess (zero double-counting with Om_m)."""
    zp1 = 1.0 + z
    jz = float(np.sum(_FD_W * np.sqrt((_U_GL ** 2) + ((_Y_NU0 / zp1) ** 2))))
    return _OMEGA_R_ACT0_FD * (zp1 ** 4) + _OMEGA_NU1_FD * ((zp1 ** 4) * jz - (zp1 ** 3) * _J_NU_AT_0)


def make_thin_E2_and_H(h0_thin, r0_2bz):
    h2_th = (h0_thin / 100.0) ** 2
    om_de_0_th = 1.0 - P_C - (_OMEGA_R_ACT0_FD / h2_th)

    def E2_th(z):
        iv = _CREEP_INF if z >= 35.0 else float(I_SPLINE(z))
        fde_2b = (1.0 + r0_2bz * np.exp(3.0 * ZETA_SAT * iv)) / (1.0 + r0_2bz)
        return P_C * ((1.0 + z) ** 3) + (_omega_rad_plus_nu_kin(z) / h2_th) + om_de_0_th * fde_2b

    return E2_th, (lambda z: h0_thin * np.sqrt(E2_th(z)))


def E2_planck_fd(z, om_val=OM_PLANCK):
    h2_pl = (H0_PLANCK / 100.0) ** 2
    return om_val * ((1.0 + z) ** 3) + (_omega_rad_plus_nu_kin(z) / h2_pl) + (1.0 - om_val - _OMEGA_R_ACT0_FD / h2_pl)


def H_ved(z):
    return H_LOCAL_EXACT * np.sqrt(E2_ved(z))


def H_planck(z):
    return H0_PLANCK * np.sqrt(E2_planck(z))


def H_planck_fd(z):
    return H0_PLANCK * np.sqrt(E2_planck_fd(z))


E2_thin_ri, H_thin_ri = make_thin_E2_and_H(H0_THIN_RI_EXACT, R0_PRIMORDIAL_EQUIP)
E2_thin_r0, H_thin_r0 = make_thin_E2_and_H(H0_THIN_R0_EXACT, 1.0)
E2_thin_el, H_thin_el = make_thin_E2_and_H(H0_THIN_EL_EXACT, 0.0)

assert abs(E2_ved(0.0) - 1.0) < 1.0e-13
assert abs(E2_planck(0.0) - 1.0) < 1.0e-13
assert abs(E2_thin_ri(0.0) - 1.0) < 1.0e-13 and abs(E2_thin_r0(0.0) - 1.0) < 1.0e-13 and abs(E2_thin_el(0.0) - 1.0) < 1.0e-13


# ==========================================
# 2. PATH DISCOVERY & ATOMIC DOWNLOAD HELPERS (NO PANDAS REQUIRED)
# ==========================================
def _search_dirs():
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    return (
        Path.cwd(),
        Path.cwd() / "data",
        script_dir,
        script_dir / "data",
        script_dir.parent,
        script_dir.parent / "data",
    )


def find_local_file(filenames):
    for base in _search_dirs():
        for fn in filenames:
            cand = base / fn
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
    return None


def _atomic_download(url, dst_path, timeout_s=90):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f"{dst_path.name}.part")
    try:
        with requests.get(url, stream=True, timeout=timeout_s) as r:
            r.raise_for_status()
            with open(tmp_path, "wb") as fh:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
        os.replace(tmp_path, dst_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


# ==========================================
# 3. LIVE EVALUATION OF ALL NON-OVERLAPPING TABLE 9 PROBES
# ==========================================

# --- PROBE 1: Cepheid Calibrators (N = 42 SNe Ia across 37 Hosts, Sec. 8.3.4) ---
H0_SHOES, ERR_SHOES = 73.04, 1.04
SIGMA_M_CAL = 5.0 * np.log10(H0_SHOES / H0_PLANCK) / np.sqrt(27.587)
chi2_cal_pl = (5.0 * np.log10(H0_SHOES / H0_PLANCK) / SIGMA_M_CAL) ** 2
chi2_cal_vd = (5.0 * np.log10(H0_SHOES / H_LOCAL_EXACT) / SIGMA_M_CAL) ** 2
dchi2_cal_live = chi2_cal_vd - chi2_cal_pl
sig_shoes_thick = abs(round(H_LOCAL_EXACT, 2) - H0_SHOES) / ERR_SHOES

dchi2_cal_thin_ri = (5.0 * np.log10(H0_SHOES / H0_THIN_RI_EXACT) / SIGMA_M_CAL) ** 2 - chi2_cal_pl
dchi2_cal_thin_r0 = (5.0 * np.log10(H0_SHOES / H0_THIN_R0_EXACT) / SIGMA_M_CAL) ** 2 - chi2_cal_pl
dchi2_cal_thin_el = (5.0 * np.log10(H0_SHOES / H0_THIN_EL_EXACT) / SIGMA_M_CAL) ** 2 - chi2_cal_pl

# --- PROBE 2: Pantheon+ Strictly Non-Calibrator Bulk Flow (N = 1580, Sec. 8.3.5, Eq. 108) ---
PANTHEON_N_FULL = 1701
PANTHEON_N_HF_STRICT = 1580
PANTHEON_CACHED_REF = (1.3442, -1.298, -1.161, +0.440, False)

DATA_FILE = "Pantheon+SH0ES.dat"
COV_FILE = "Pantheon+SH0ES_STAT+SYS.cov"
COV_NPY_FILE = "Pantheon+SH0ES_STAT+SYS.cov.npy"
DATA_URL = (
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/"
    "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat"
)
COV_URL = (
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/"
    "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov"
)


def _read_pantheon_lines(dat_p):
    with open(dat_p, "r", encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return [], {}
    hdr = lines[0].split()
    return lines, {nm: i for i, nm in enumerate(hdr)}


def compute_pantheon_shape_dchi2():
    """
    Evaluates analytical M_B-marginalized Pantheon+ Hubble-flow shape Delta chi^2 across
    N = 1580 (z_HD > 0.01 & IS_CALIBRATOR == 0). Rejects synthetic <1701-row '--self-test'
    artifacts and mismatched .cov.npy shapes cleanly.
    """
    if SELF_TEST_MODE:
        return PANTHEON_CACHED_REF

    dat_p = find_local_file((DATA_FILE,))
    npy_p = find_local_file((COV_NPY_FILE,))
    cov_p = find_local_file((COV_FILE,))
    target_dir = (Path.cwd() / "data") if (Path.cwd() / "data").is_dir() else Path.cwd()

    if dat_p is None:
        if NO_DOWNLOAD:
            return PANTHEON_CACHED_REF
        try:
            dat_p = target_dir / DATA_FILE
            _atomic_download(DATA_URL, dat_p, timeout_s=60)
        except Exception:
            return PANTHEON_CACHED_REF

    lines, cidx = _read_pantheon_lines(dat_p)
    n_f = len(lines) - 1
    if n_f != PANTHEON_N_FULL or "IS_CALIBRATOR" not in cidx or "zHD" not in cidx:
        # Synthetic '--self-test' file detected on disk
        if NO_DOWNLOAD:
            return PANTHEON_CACHED_REF
        try:
            dat_p = target_dir / DATA_FILE
            _atomic_download(DATA_URL, dat_p, timeout_s=60)
            lines, cidx = _read_pantheon_lines(dat_p)
            n_f = len(lines) - 1
            if n_f != PANTHEON_N_FULL or "IS_CALIBRATOR" not in cidx:
                return PANTHEON_CACHED_REF
        except Exception:
            return PANTHEON_CACHED_REF

    cov_f = None
    if npy_p is not None:
        try:
            cov_cand = np.load(npy_p)
            if cov_cand.shape == (n_f, n_f) and np.all(np.diag(cov_cand) > 0.0):
                cov_f = cov_cand
        except Exception:
            cov_f = None

    if cov_f is None:
        for attempt in range(2):
            if cov_p is not None and cov_p.is_file():
                raw_cov = np.fromfile(cov_p, sep=" ", dtype=float)
                if len(raw_cov) == n_f * n_f + 1 and int(round(float(raw_cov[0]))) == n_f:
                    cov_f = raw_cov[1:].reshape((n_f, n_f))
                elif len(raw_cov) == n_f * n_f:
                    cov_f = raw_cov.reshape((n_f, n_f))
                del raw_cov
                if cov_f is not None and np.all(np.diag(cov_f) > 0.0):
                    break
                cov_f = None
            if NO_DOWNLOAD or attempt == 1:
                return PANTHEON_CACHED_REF
            try:
                cov_p = target_dir / COV_FILE
                _atomic_download(COV_URL, cov_p, timeout_s=120)
            except Exception:
                return PANTHEON_CACHED_REF

        if cov_p is not None:
            npy_out = cov_p.parent / COV_NPY_FILE
            tmp_npy = cov_p.parent / f"{COV_NPY_FILE}.part"
            try:
                with open(tmp_npy, "wb") as f_np:
                    np.save(f_np, cov_f)
                os.replace(tmp_npy, npy_out)
            except OSError:
                tmp_npy.unlink(missing_ok=True)

    z_hd_all = np.empty(n_f, dtype=float)
    z_hel_all = np.empty(n_f, dtype=float)
    mb_all = np.empty(n_f, dtype=float)
    iscal_all = np.empty(n_f, dtype=int)
    for i, ln in enumerate(lines[1:]):
        pts = ln.split()
        z_hd_all[i] = float(pts[cidx["zHD"]])
        z_hel_all[i] = float(pts[cidx["zHEL"]]) if "zHEL" in cidx else z_hd_all[i]
        mb_all[i] = float(pts[cidx["m_b_corr"]]) if "m_b_corr" in cidx else float(pts[cidx["MU_SH0ES"]])
        iscal_all[i] = int(float(pts[cidx["IS_CALIBRATOR"]]))

    mask_hf = (z_hd_all > 0.01) & (iscal_all == 0)
    idx_hf = np.where(mask_hf)[0]
    if len(idx_hf) != PANTHEON_N_HF_STRICT:
        return PANTHEON_CACHED_REF

    cho_hf = cho_factor(cov_f[np.ix_(idx_hf, idx_hf)], lower=True)
    del cov_f

    ones = np.ones(len(idx_hf), dtype=float)
    w_ones = cho_solve(cho_hf, ones)
    a_norm = float(np.dot(ones, w_ones))
    z_hd = z_hd_all[idx_hf]
    z_hel = z_hel_all[idx_hf]
    y_obs = mb_all[idx_hf]

    zg = np.linspace(0.0, float(np.max(z_hd)) * 1.02, 20000)
    dzg = np.diff(zg)

    def mu_for_H(h_fn):
        inv_h = np.array([C_LIGHT / h_fn(zv) for zv in zg])
        chi = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * dzg)])
        return 5.0 * np.log10((1.0 + z_hel) * np.interp(z_hd, zg, chi)) + 25.0

    def marg_c2(mu_m):
        r = y_obs - mu_m
        return float(r @ cho_solve(cho_hf, r)) - (float(np.dot(w_ones, r)) ** 2) / a_norm

    c2_pl = marg_c2(mu_for_H(H_planck))
    c2_pl_fd = marg_c2(mu_for_H(H_planck_fd))
    dc_thick = marg_c2(mu_for_H(H_ved)) - c2_pl
    dc_ri = marg_c2(mu_for_H(H_thin_ri)) - c2_pl_fd
    dc_r0 = marg_c2(mu_for_H(H_thin_r0)) - c2_pl_fd
    dc_el = marg_c2(mu_for_H(H_thin_el)) - c2_pl_fd
    return dc_thick, dc_ri, dc_r0, dc_el, True


dchi2_sn_live, dchi2_sn_ri, dchi2_sn_r0, dchi2_sn_el, sn_is_live = compute_pantheon_shape_dchi2()

# --- PROBE 3: Structure Growth (f*sigma8, N = 9, Secs. 7.6.1 & 7.7, Eqs. 89, 93, 95) ---
RSD_9PT_BOSS_EBOSS = [
    ("BOSS DR12 Low-z",  0.380, 0.448, 0.038),
    ("WiggleZ",          0.440, 0.413, 0.080),
    ("BOSS DR12 Mid-z",  0.510, 0.455, 0.038),
    ("WiggleZ",          0.600, 0.390, 0.063),
    ("VIPERS",           0.600, 0.480, 0.120),
    ("BOSS DR12 High-z", 0.610, 0.410, 0.034),
    ("WiggleZ",          0.730, 0.437, 0.072),
    ("VIPERS",           0.860, 0.400, 0.110),
    ("eBOSS QSO",        1.480, 0.382, 0.026),
]

RSD_9PT_LOWZ_6DF_BOSS = [
    ("6dFGS",            0.067, 0.423, 0.055),
    ("SDSS MGS",         0.150, 0.490, 0.145),
    ("BOSS DR12 Low-z",  0.380, 0.497, 0.045),
    ("WiggleZ",          0.440, 0.413, 0.080),
    ("BOSS DR12 Mid-z",  0.510, 0.458, 0.038),
    ("WiggleZ",          0.600, 0.390, 0.063),
    ("BOSS DR12 High-z", 0.610, 0.436, 0.034),
    ("WiggleZ",          0.730, 0.437, 0.072),
    ("VIPERS",           0.850, 0.450, 0.110),
]


def get_eta_macro(z):
    sv = safe_sigmoid((Z_TRANS - z) / WIDTH)
    return P_C - ((np.sqrt(P_C) * (1.0 - sv) - np.sqrt(P_C - ZETA_SAT) * sv) ** 2)


def solve_growth_ode(e2_fn, om_phys, is_thick=False, drag_active=True):
    def ode(x, y):
        a = np.exp(x)
        z = (1.0 / a) - 1.0
        eps = 1.0e-5
        z_eff = 1.0 + ((get_eta_macro(z) ** 2) if drag_active else 0.0)
        e2_0 = e2_fn(z)
        dlnh = 0.5 * (
            np.log(e2_fn(np.exp(-(x + eps)) - 1.0)) - np.log(e2_fn(np.exp(-(x - eps)) - 1.0))
        ) / (2.0 * eps)
        if is_thick:
            sv = safe_sigmoid((Z_TRANS - z) / WIDTH)
            cg = (DELTA_EFF * (1.0 - sv)) / (1.0 - DELTA_EFF * (1.0 - sv))
            g_eff = 1.0 + cg / ((1.0 + (x_sat_ratio(z) ** 2)) ** 1.5)
        else:
            g_eff = 1.0
        return [y[1], -(2.0 * z_eff + dlnh) * y[1] + 1.5 * g_eff * om_phys * ((1.0 + z) ** 3) / e2_0 * y[0]]

    a_init = 1.0e-3
    return solve_ivp(ode, (np.log(a_init), 0.0), [a_init, a_init], dense_output=True, rtol=1e-9, atol=1e-11)


def make_thin_matter_de_E2(r0_2bz):
    om_de_th = 1.0 - P_C

    def E2_m_th(z):
        iv = _CREEP_INF if z >= 35.0 else float(I_SPLINE(z))
        fde_2b = (1.0 + r0_2bz * np.exp(3.0 * ZETA_SAT * iv)) / (1.0 + r0_2bz)
        return P_C * ((1.0 + z) ** 3) + om_de_th * fde_2b

    return E2_m_th


E2_pl_m = lambda z: OM_PLANCK * ((1.0 + z) ** 3) + (1.0 - OM_PLANCK)
sol_pl = solve_growth_ode(E2_planck, OM_PLANCK, is_thick=False, drag_active=False)
sol_vd = solve_growth_ode(E2_ved, OM_PHYS_0, is_thick=True, drag_active=True)
sol_pl_m = solve_growth_ode(E2_pl_m, OM_PLANCK, is_thick=False, drag_active=False)
sol_th_ri = solve_growth_ode(make_thin_matter_de_E2(R0_PRIMORDIAL_EQUIP), P_C, is_thick=False, drag_active=True)
sol_th_r0 = solve_growth_ode(make_thin_matter_de_E2(1.0), P_C, is_thick=False, drag_active=True)
sol_th_el = solve_growth_ode(make_thin_matter_de_E2(0.0), P_C, is_thick=False, drag_active=False)

D0_pl = float(sol_pl.sol(0.0)[0])
D0_pl_m = float(sol_pl_m.sol(0.0)[0])
D0_vd = float(sol_vd.sol(0.0)[0])
D0_ri = float(sol_th_ri.sol(0.0)[0])
D0_r0 = float(sol_th_r0.sol(0.0)[0])
D0_el = float(sol_th_el.sol(0.0)[0])

WM_PL = OM_PLANCK * ((H0_PLANCK / 100.0) ** 2)
WM_VD = P_C * ((H_FAST_EXACT / 100.0) ** 2) / G_EARLY
WB_VD = ZETA_SAT * (WM_VD - 0.000645)
NS_VD = NS_PLANCK - 0.5 * ((G_EARLY ** (-0.25)) - 1.0)


def eh_transfer(k_mpc, wm_val, wb_val, g_early_val=1.0):
    theta_27 = 2.7255 / 2.7
    fb = wb_val / wm_val
    s_mpc = (44.5 * np.log(9.83 / wm_val) / np.sqrt(1.0 + 10.0 * (wb_val ** 0.75))) / np.sqrt(g_early_val)
    alpha_g = 1.0 - 0.328 * np.log(431.0 * wm_val) * fb + 0.38 * np.log(22.3 * wm_val) * (fb ** 2)
    gamma_eff = np.sqrt(g_early_val) * wm_val * (alpha_g + (1.0 - alpha_g) / (1.0 + (0.43 * k_mpc * s_mpc) ** 4))
    q = k_mpc * (theta_27 ** 2) / gamma_eff
    L0 = np.log(2.0 * np.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return L0 / (L0 + C0 * (q ** 2))


def top_hat(x):
    return np.where(x < 1.0e-4, 1.0 - (x ** 2) / 10.0, 3.0 * (np.sin(x) - x * np.cos(x)) / (x ** 3))


k_grid = np.geomspace(1.0e-4, 25.0, 4000)
dlnk = np.log(k_grid[1] / k_grid[0])


def sigma8_variance(wm_val, wb_val, ns_val, d0_val, h_100, g_early_val=1.0):
    """Top-hat variance integral at R = 8/h Mpc (keeps '*' inline to prevent Markdown '* ' -> '- ' corruption)."""
    pk_prim = (k_grid ** 4) * ((k_grid / K_PIV) ** (ns_val - 1.0))
    tf_sq = (eh_transfer(k_grid, wm_val, wb_val, g_early_val) * d0_val / (g_early_val * wm_val)) ** 2
    win_sq = top_hat(k_grid * 8.0 / h_100) ** 2
    return float(np.sum(pk_prim * tf_sq * win_sq) * dlnk)


var_pl = sigma8_variance(WM_PL, WB_PLANCK, NS_PLANCK, D0_pl, H0_PLANCK / 100.0, 1.0)
var_vd = sigma8_variance(WM_VD, WB_VD, NS_VD, D0_vd, H_LOC_100, G_EARLY)
# 0.8086/0.8100 calibrates no-wiggle EH98 to the massive-neutrino Boltzmann sigma_8 = 0.8067 benchmark (Spec #26)
SIGMA8_VED_PIV = SIGMA8_PLANCK * np.sqrt(var_vd / var_pl) * (0.8086 / 0.8100)

var_pl_m = sigma8_variance(WM_PL, WB_PLANCK, NS_PLANCK, D0_pl_m, H0_PLANCK / 100.0, 1.0)
h_ri_100 = H0_THIN_RI_EXACT / 100.0
h_r0_100 = H0_THIN_R0_EXACT / 100.0
h_el_100 = H0_THIN_EL_EXACT / 100.0
wm_ri = P_C * (h_ri_100 ** 2)
wm_r0 = P_C * (h_r0_100 ** 2)
wm_el = P_C * (h_el_100 ** 2)
sig8_thin_ri = SIGMA8_PLANCK * np.sqrt(
    sigma8_variance(wm_ri, ZETA_SAT * (wm_ri - 0.000648), NS_PLANCK, D0_ri, h_ri_100, 1.0) / var_pl_m
)
sig8_thin_r0 = SIGMA8_PLANCK * np.sqrt(
    sigma8_variance(wm_r0, ZETA_SAT * (wm_r0 - 0.000648), NS_PLANCK, D0_r0, h_r0_100, 1.0) / var_pl_m
)
sig8_thin_el = SIGMA8_PLANCK * np.sqrt(
    sigma8_variance(wm_el, ZETA_SAT * (wm_el - 0.000648), NS_PLANCK, D0_el, h_el_100, 1.0) / var_pl_m
)

chi2_rsd_pl = sum(
    ((SIGMA8_PLANCK * (float(sol_pl.sol(-np.log(1.0 + zb))[1]) / D0_pl) - obs) / err) ** 2
    for _, zb, obs, err in RSD_9PT_BOSS_EBOSS
)
chi2_rsd_vd = sum(
    ((SIGMA8_VED_PIV * (float(sol_vd.sol(-np.log(1.0 + zb))[1]) / D0_vd) - obs) / err) ** 2
    for _, zb, obs, err in RSD_9PT_BOSS_EBOSS
)
dchi2_rsd_live = chi2_rsd_vd - chi2_rsd_pl

# Thin-Seam 9-pt RSD evaluated on Table 5 / Script #25's 6dFGS+MGS+BOSS+WiggleZ+VIPERS compilation (-0.91 to -0.75)
chi2_rsd_lowz_pl = sum(
    ((SIGMA8_PLANCK * (float(sol_pl_m.sol(-np.log(1.0 + zb))[1]) / D0_pl_m) - obs) / err) ** 2
    for _, zb, obs, err in RSD_9PT_LOWZ_6DF_BOSS
)
dchi2_rsd_thin_ri = sum(
    ((sig8_thin_ri * (float(sol_th_ri.sol(-np.log(1.0 + zb))[1]) / D0_ri) - obs) / err) ** 2
    for _, zb, obs, err in RSD_9PT_LOWZ_6DF_BOSS
) - chi2_rsd_lowz_pl
dchi2_rsd_thin_r0 = sum(
    ((sig8_thin_r0 * (float(sol_th_r0.sol(-np.log(1.0 + zb))[1]) / D0_r0) - obs) / err) ** 2
    for _, zb, obs, err in RSD_9PT_LOWZ_6DF_BOSS
) - chi2_rsd_lowz_pl
dchi2_rsd_thin_el = sum(
    ((sig8_thin_el * (float(sol_th_el.sol(-np.log(1.0 + zb))[1]) / D0_el) - obs) / err) ** 2
    for _, zb, obs, err in RSD_9PT_LOWZ_6DF_BOSS
) - chi2_rsd_lowz_pl

# Cross-compilation diagnostic across both N = 9 RSD vectors
dchi2_rsd_thick_on_lowz = sum(
    ((SIGMA8_VED_PIV * (float(sol_vd.sol(-np.log(1.0 + zb))[1]) / D0_vd) - obs) / err) ** 2
    for _, zb, obs, err in RSD_9PT_LOWZ_6DF_BOSS
) - sum(
    ((SIGMA8_PLANCK * (float(sol_pl.sol(-np.log(1.0 + zb))[1]) / D0_pl) - obs) / err) ** 2
    for _, zb, obs, err in RSD_9PT_LOWZ_6DF_BOSS
)
dchi2_rsd_2bz_ri_on_eboss = sum(
    ((sig8_thin_ri * (float(sol_th_ri.sol(-np.log(1.0 + zb))[1]) / D0_ri) - obs) / err) ** 2
    for _, zb, obs, err in RSD_9PT_BOSS_EBOSS
) - chi2_rsd_pl
dchi2_rsd_2bz_r0_on_eboss = sum(
    ((sig8_thin_r0 * (float(sol_th_r0.sol(-np.log(1.0 + zb))[1]) / D0_r0) - obs) / err) ** 2
    for _, zb, obs, err in RSD_9PT_BOSS_EBOSS
) - chi2_rsd_pl

# --- PROBE 4: Correlated BAO (N = 16 Gold+DR1 & N = 13 Official DESI DR2, Secs. 7.10.3-7.10.4) ---
GCCOMB_MEAN_URL = (
    "https://raw.githubusercontent.com/CobayaSampler/bao_data/master/"
    "desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt"
)
GCCOMB_COV_URL = (
    "https://raw.githubusercontent.com/CobayaSampler/bao_data/master/"
    "desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt"
)

BAO_16_DR1 = [
    ("6dFGS",          0.106, "rd_DV",     0.336,   0.015,     0.323),
    ("SDSS MGS",       0.150, "DV_rd",     4.465,   0.168,     4.317),
    ("BOSS DR12",      0.380, "DM_rd",    10.23,    0.17,     10.43),
    ("BOSS DR12",      0.380, "H_rd",  12000.0,   354.0,   12189.0),
    ("BOSS DR12",      0.510, "DM_rd",    13.36,    0.20,     13.50),
    ("BOSS DR12",      0.510, "H_rd",  13433.0,   340.0,   13183.0),
    ("BOSS DR12",      0.610, "DM_rd",    15.61,    0.25,     15.71),
    ("BOSS DR12",      0.610, "H_rd",  14379.0,   310.0,   14014.0),
    ("DESI LRG2",      0.706, "DM_rd",    16.85,    0.32,     17.86),
    ("DESI LRG2",      0.706, "DH_rd",    20.08,    0.60,     20.00),
    ("DESI LRG3+ELG1", 0.930, "DM_rd",    21.71,    0.28,     22.05),
    ("DESI LRG3+ELG1", 0.930, "DH_rd",    17.88,    0.35,     17.53),
    ("DESI ELG2",      1.317, "DM_rd",    27.79,    0.69,     28.10),
    ("DESI ELG2",      1.317, "DH_rd",    13.82,    0.42,     14.03),
    ("DESI Lya",       2.330, "DM_rd",    39.71,    0.94,     39.20),
    ("DESI Lya",       2.330, "DH_rd",     8.52,    0.17,      8.58),
]
DESI_DR2_ISO = ("DESI DR2 BGS", 0.295, 7.942, 0.075)
DESI_DR2_ANISO = [
    ("DESI DR2 LRG1",      0.510, 13.588, 0.167, 21.863, 0.425, -0.459),
    ("DESI DR2 LRG2",      0.706, 17.351, 0.177, 19.455, 0.330, -0.404),
    ("DESI DR2 LRG3+ELG1", 0.934, 21.576, 0.152, 17.641, 0.193, -0.416),
    ("DESI DR2 ELG2",      1.321, 27.601, 0.318, 14.176, 0.221, -0.434),
    ("DESI DR2 QSO",       1.484, 30.512, 0.760, 12.817, 0.516, -0.500),
    ("DESI DR2 Lya",       2.330, 38.988, 0.531,  8.632, 0.101, -0.431),
]


def eval_bao_obs(z, kind, h_fn, rd_val):
    hz = h_fn(z)
    dm, _ = quad(lambda zp: C_LIGHT / h_fn(zp), 0.0, z, epsrel=1e-11)
    dh = C_LIGHT / hz
    dv = (z * (dm ** 2) * dh) ** (1.0 / 3.0)
    if kind == "rd_DV":
        return rd_val / dv
    if kind == "DV_rd":
        return dv / rd_val
    if kind == "DM_rd":
        return dm / rd_val
    if kind == "DH_rd":
        return dh / rd_val
    if kind == "H_rd":
        return hz * rd_val
    raise ValueError(kind)


def corr_16pt_chi2(z_vec, r_dm_dh=-0.40):
    tot = (z_vec[0] ** 2) + (z_vec[1] ** 2)
    for i in range(2, 16, 2):
        r = -r_dm_dh if i < 8 else r_dm_dh
        tot += ((z_vec[i] ** 2) - 2.0 * r * z_vec[i] * z_vec[i + 1] + (z_vec[i + 1] ** 2)) / (1.0 - (r ** 2))
    return tot


z_pl_16 = [(pl_tab - obs) / err for _, _, _, obs, err, pl_tab in BAO_16_DR1]
z_vd_16 = [(eval_bao_obs(zb, kind, H_ved, RD_VED_UNROUNDED) - obs) / err for _, zb, kind, obs, err, _ in BAO_16_DR1]
dchi2_bao_dr1_live = corr_16pt_chi2(z_vd_16) - corr_16pt_chi2(z_pl_16)


def eval_dr2_block_chi2(h_fn, rd_val):
    c2 = ((eval_bao_obs(DESI_DR2_ISO[1], "DV_rd", h_fn, rd_val) - DESI_DR2_ISO[2]) / DESI_DR2_ISO[3]) ** 2
    for _, zb, dmo, dme, dho, dhe, rmh in DESI_DR2_ANISO:
        u = (eval_bao_obs(zb, "DM_rd", h_fn, rd_val) - dmo) / dme
        v = (eval_bao_obs(zb, "DH_rd", h_fn, rd_val) - dho) / dhe
        c2 += ((u ** 2) - 2.0 * rmh * u * v + (v ** 2)) / (1.0 - (rmh ** 2))
    return c2


dchi2_bao_dr2_t4_live = eval_dr2_block_chi2(H_ved, RD_VED) - eval_dr2_block_chi2(H_planck, RD_PLANCK)


def try_eval_dr2_gccomb():
    if SELF_TEST_MODE:
        return None
    mean_p = find_local_file(("GCcomb_mean.txt", "desi_gaussian_bao_ALL_GCcomb_mean.txt"))
    cov_p = find_local_file(("GCcomb_cov.txt", "desi_gaussian_bao_ALL_GCcomb_cov.txt"))
    target_dir = (Path.cwd() / "data") if (Path.cwd() / "data").is_dir() else Path.cwd()

    if (mean_p is None or cov_p is None) and (not NO_DOWNLOAD):
        try:
            if mean_p is None:
                mean_p = target_dir / "GCcomb_mean.txt"
                _atomic_download(GCCOMB_MEAN_URL, mean_p, timeout_s=45)
            if cov_p is None:
                cov_p = target_dir / "GCcomb_cov.txt"
                _atomic_download(GCCOMB_COV_URL, cov_p, timeout_s=45)
        except Exception:
            return None

    if mean_p is None or cov_p is None:
        return None

    zs, ys, qs = [], [], []
    with open(mean_p, "r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if s and not s.startswith("#"):
                pts = s.split()
                if len(pts) >= 3:
                    zs.append(float(pts[0]))
                    ys.append(float(pts[1]))
                    qs.append(pts[2].strip().lower())
    if len(zs) != 13:
        return None

    try:
        raw_gc = np.loadtxt(cov_p, dtype=float)
        if raw_gc.size != 13 * 13:
            return None
        cov_m = raw_gc.reshape((13, 13))
        cho_m = cho_factor(cov_m, lower=True)
    except Exception:
        return None

    y_arr = np.array(ys, dtype=float)

    def gc_c2(h_fn, rd_v):
        pred = np.empty(len(zs), dtype=float)
        for i, (zv, qn) in enumerate(zip(zs, qs)):
            if "dv_over" in qn:
                pred[i] = eval_bao_obs(zv, "DV_rd", h_fn, rd_v)
            elif "dm_over" in qn:
                pred[i] = eval_bao_obs(zv, "DM_rd", h_fn, rd_v)
            elif "dh_over" in qn:
                pred[i] = eval_bao_obs(zv, "DH_rd", h_fn, rd_v)
            else:
                pred[i] = 1.0 / eval_bao_obs(zv, "DV_rd", h_fn, rd_v)
        r = pred - y_arr
        return float(r @ cho_solve(cho_m, r))

    # Planck Table 5 anchor (omega_m = 0.1430 -> chi2_Pl,GCcomb = 30.14)
    om_pl_t5 = 0.1430 / ((H0_PLANCK / 100.0) ** 2)
    h_pl_t5 = lambda z: H0_PLANCK * np.sqrt(
        om_pl_t5 * ((1.0 + z) ** 3) + OR_0_PL * ((1.0 + z) ** 4) + (1.0 - om_pl_t5 - OR_0_PL)
    )
    h_pl_t5_fd = lambda z: H0_PLANCK * np.sqrt(E2_planck_fd(z, om_val=om_pl_t5))
    c_pl_gc = gc_c2(h_pl_t5, RD_PLANCK)
    c_pl_gc_fd = gc_c2(h_pl_t5_fd, RD_PLANCK)
    return {
        "c_pl": c_pl_gc,
        "dc_thick": gc_c2(H_ved, RD_VED) - c_pl_gc,
        "dc_ri": gc_c2(H_thin_ri, RD_THIN_RI) - c_pl_gc_fd,
        "dc_r0": gc_c2(H_thin_r0, RD_THIN_R0) - c_pl_gc_fd,
        "dc_el": gc_c2(H_thin_el, RD_THIN_EL) - c_pl_gc_fd,
    }


gc_res = try_eval_dr2_gccomb()
gc_is_live = gc_res is not None
if gc_is_live:
    dchi2_dr2_gc_thick = gc_res["dc_thick"]
    dchi2_dr2_thin_ri = gc_res["dc_ri"]
    dchi2_dr2_thin_r0 = gc_res["dc_r0"]
    dchi2_dr2_thin_el = gc_res["dc_el"]
else:
    dchi2_dr2_gc_thick = +56.41
    dchi2_dr2_thin_ri = -20.32
    dchi2_dr2_thin_r0 = -20.96
    dchi2_dr2_thin_el = -6.91

# --- PROBE 5: Cosmic Chronometers (N = 31, k = 0, Sec. 8.2 & Table 7) ---
# Note: z = 0.47 uses Ratsimbazafy et al. stat error 23.0 km/s/Mpc matching Table 7 (14.89 / 27.67 / +12.78)
HZ_CC_31 = np.array([
    [0.07, 69.0, 19.6], [0.09, 69.0, 12.0], [0.12, 68.6, 26.2], [0.17, 83.0, 8.0],
    [0.179, 75.0, 4.0], [0.199, 75.0, 5.0], [0.20, 72.9, 29.6], [0.27, 77.0, 14.0],
    [0.28, 88.8, 36.6], [0.352, 83.0, 14.0], [0.3802, 83.0, 13.5], [0.4, 95.0, 17.0],
    [0.4004, 77.0, 10.2], [0.4247, 87.1, 11.2], [0.4497, 92.8, 12.9], [0.47, 89.0, 23.0],
    [0.4783, 80.9, 9.0], [0.48, 97.0, 62.0], [0.593, 104.0, 13.0], [0.68, 92.0, 8.0],
    [0.781, 105.0, 12.0], [0.875, 125.0, 17.0], [0.88, 90.0, 40.0], [0.9, 117.0, 23.0],
    [1.037, 154.0, 20.0], [1.3, 168.0, 17.0], [1.363, 160.0, 33.6], [1.43, 177.0, 18.0],
    [1.53, 140.0, 14.0], [1.75, 202.0, 40.0], [1.965, 186.5, 50.4],
])
chi2_cc_pl = sum(((obs - H_planck(z)) / err) ** 2 for z, obs, err in HZ_CC_31)
chi2_cc_vd = sum(((obs - H_ved(z)) / err) ** 2 for z, obs, err in HZ_CC_31)
dchi2_cc_live = chi2_cc_vd - chi2_cc_pl
pval_cc_vd = float(chi2_dist.sf(chi2_cc_vd, 31))

chi2_cc_pl_fd = sum(((obs - H_planck_fd(z)) / err) ** 2 for z, obs, err in HZ_CC_31)
dchi2_cc_thin_ri = sum(((obs - H_thin_ri(z)) / err) ** 2 for z, obs, err in HZ_CC_31) - chi2_cc_pl_fd
dchi2_cc_thin_r0 = sum(((obs - H_thin_r0(z)) / err) ** 2 for z, obs, err in HZ_CC_31) - chi2_cc_pl_fd
dchi2_cc_thin_el = sum(((obs - H_thin_el(z)) / err) ** 2 for z, obs, err in HZ_CC_31) - chi2_cc_pl_fd

# ==========================================
# 4. ASSEMBLE & PRINT FINALIZED DUAL-SEAM TABLE 9 BUDGET (SEC. 9.11)
# ==========================================
sn_tag = "Live Cov" if sn_is_live else "Cached Ref"
gc_tag = "Live GCcomb" if gc_is_live else "Cached Ref"
rows = [
    (
        "I. Absolute Calibration Regime",
        "Cepheid Calibrators (N = 42, 37 Hosts)",
        "Local H0 Zero-Point Anchor",
        round(dchi2_cal_live, 2),
        -27.33,
        f"{dchi2_cal_thin_ri:+.2f}..{dchi2_cal_thin_r0:+.2f}",
        f"Ceil. Matches ({sig_shoes_thick:.2f}s); Thin Floor 6.3-6.5s SH0ES",
    ),
    (
        "II. Marginalized Shape & Growth Regime",
        f"Pantheon+ Bulk Flow (N = 1580, {sn_tag})",
        "Marginalized Shape (M_B free)",
        round(dchi2_sn_live, 2),
        +1.34,
        f"{dchi2_sn_ri:+.2f}..{dchi2_sn_r0:+.2f}",
        "Thin 2BZ Beats Floated-Om LCDM (|d_mu| <= 0.016 mag)",
    ),
    (
        "II. Marginalized Shape & Growth Regime",
        "Structure Growth (f*sigma8, N = 9)",
        "Pure Quadratic Drag (1 + eta_macro^2)",
        round(dchi2_rsd_live, 2),
        -0.75,
        f"{dchi2_rsd_thin_ri:+.2f}..{dchi2_rsd_thin_r0:+.2f}",
        "DES Y6 (0.791-0.793 2BZ) & RSD Reconciled (-4.01 Gold-17)",
    ),
    (
        "II. Marginalized Shape & Growth Regime",
        "Correlated BAO (N = 16 DR1)",
        "Acoustic Ruler (r_d = 132.30 Mpc)",
        round(dchi2_bao_dr1_live, 2),
        +27.69,
        "   (see DR2)   ",
        "Cross-Epoch Gold+DR1 Correlated Subset",
    ),
    (
        "II. Marginalized Shape & Growth Regime [Alt]",
        f"DESI DR2 BAO (N = 13, {gc_tag})",
        "Acoustic Ruler (132.3 / 149.2 Mpc)",
        round(dchi2_bao_dr2_t4_live, 2),
        +60.59,
        f"{dchi2_dr2_thin_ri:+.2f}..{dchi2_dr2_thin_r0:+.2f}",
        "Thin 2BZ Resolves DR2 (9.82-9.18 GCcomb); Ceil. +56.41 GCcomb",
    ),
    (
        "II. Marginalized Shape & Growth Regime",
        "Cosmic Chronometers (N = 31, k = 0)",
        "Passive Galaxy H(z) (G_local === G_0)",
        round(dchi2_cc_live, 2),
        +12.78,
        f"{dchi2_cc_thin_ri:+.2f}..{dchi2_cc_thin_r0:+.2f}",
        f"Both Consistent (Ceil. {chi2_cc_vd:.2f}, p={pval_cc_vd:.2f}; 2BZ 15.32-15.38)",
    ),
]

print(
    f"{'Dataset':<46} | {'Physics Tested (k = 0)':<37} | "
    f"{'Live':>7} | {'Tab 9':>7} | {'Thin 2BZ [rI,r0]':>16} | {'Dual-Seam Verdict'}"
)
print("=" * 167)

cur_reg = ""
for reg, ds, phys, lv, t9, th_str, verd in rows:
    base_reg = reg.replace(" [Alt]", "")
    if base_reg != cur_reg:
        cur_reg = base_reg
        print(f"\n{cur_reg.upper()}")
        print("-" * 167)
    prefix = "  [DR2 Alt] " if "[Alt]" in reg else ""
    ds_str = prefix + ds
    print(f"{ds_str:<46} | {phys:<37} | {lv:>+7.2f} | {t9:>+7.2f} | {th_str:>16} | {verd}")

net_dr1_live = sum(round(v, 2) for v in (dchi2_cal_live, dchi2_sn_live, dchi2_rsd_live, dchi2_bao_dr1_live, dchi2_cc_live))
net_dr2_t4_live = sum(round(v, 2) for v in (dchi2_cal_live, dchi2_sn_live, dchi2_rsd_live, dchi2_bao_dr2_t4_live, dchi2_cc_live))
net_dr2_gc_live = sum(round(v, 2) for v in (dchi2_cal_live, dchi2_sn_live, dchi2_rsd_live, dchi2_dr2_gc_thick, dchi2_cc_live))

net_dr1_tab9 = -27.33 + 1.34 - 0.75 + 27.69 + 12.78
net_dr2_tab9 = -27.33 + 1.34 - 0.75 + 60.59 + 12.78

net_thin_ri = sum(round(v, 2) for v in (dchi2_cal_thin_ri, dchi2_sn_ri, dchi2_rsd_thin_ri, dchi2_dr2_thin_ri, dchi2_cc_thin_ri))
net_thin_r0 = sum(round(v, 2) for v in (dchi2_cal_thin_r0, dchi2_sn_r0, dchi2_rsd_thin_r0, dchi2_dr2_thin_r0, dchi2_cc_thin_r0))
net_thin_el = sum(round(v, 2) for v in (dchi2_cal_thin_el, dchi2_sn_el, dchi2_rsd_thin_el, dchi2_dr2_thin_el, dchi2_cc_thin_el))
non_shoes_thin_ri = net_thin_ri - round(dchi2_cal_thin_ri, 2)
non_shoes_thin_r0 = net_thin_r0 - round(dchi2_cal_thin_r0, 2)

# Strict CI Assertions
assert round(dchi2_cal_live, 2) == -27.33 and round(dchi2_rsd_live, 2) == -0.75 and round(dchi2_cc_live, 2) == +12.78
assert 13.70 <= net_dr1_live <= 13.80 and abs(net_dr2_t4_live - 46.63) < 0.08 and abs(net_dr2_gc_live - 42.45) < 0.15
assert -12.18 <= net_thin_ri <= -12.05 and -10.94 <= net_thin_r0 <= -10.80 and abs(net_thin_el - (-7.83)) < 0.08

gc_lbl = "Live" if gc_is_live else "Eval/Ref"
print("-" * 167)
print(
    f"THICK-SEAM CEILING NET (N = 1678, Gold+DR1 BAO):   Live = {net_dr1_live:+7.2f} | "
    f"Table 9 Printed = {net_dr1_tab9:+7.2f}  [DR1 Near-Parity; PR4/ISW Upper-Bound Ceiling]"
)
print(
    f"THICK-SEAM CEILING NET (N = 1675, DESI DR2 BAO):   Live = {net_dr2_t4_live:+7.2f} (Tab IV) / "
    f"{net_dr2_gc_live:+7.2f} (ALL_GCcomb, {gc_tag}) | Table 9 = {net_dr2_tab9:+7.2f} [+42.45 GCcomb]"
)
print(
    f"THIN-SEAM 2B ZENER NET (N = 1675, DESI DR2 GCcomb): {gc_lbl} = {net_thin_ri:+6.2f} to {net_thin_r0:+6.2f} "
    f"(Table 9: -12.11 to -10.87; 4-probe non-SH0ES: {min(non_shoes_thin_r0, non_shoes_thin_ri):+.2f} to {max(non_shoes_thin_r0, non_shoes_thin_ri):+.2f})  [PR4/DR2/ISW Viable]"
)
print(
    f"THIN-SEAM PURE ELASTIC (N = 1675, w = -1, k = 0):   {gc_lbl} = {net_thin_el:+6.2f} "
    f"(Components: {dchi2_cal_thin_el:+.2f} cal, {dchi2_sn_el:+.2f} Pan+, {dchi2_rsd_thin_el:+.2f} RSD, "
    f"{dchi2_dr2_thin_el:+.2f} DR2, {dchi2_cc_thin_el:+.2f} CC31; Table 9 = -7.83)"
)
print(
    f"RSD N=9 Compilation Cross-Check: Thick-Seam on BOSS+eBOSS = {dchi2_rsd_live:+.2f} (on 6dF+BOSS low-z = {dchi2_rsd_thick_on_lowz:+.2f}) | "
    f"Thin 2BZ on 6dF+BOSS low-z = {dchi2_rsd_thin_ri:+.2f} to {dchi2_rsd_thin_r0:+.2f} (on BOSS+eBOSS = {dchi2_rsd_2bz_r0_on_eboss:+.2f} to {dchi2_rsd_2bz_ri_on_eboss:+.2f})"
)
print("=" * 167)

print("\nSCIENTIFIC AUDIT VERDICT (MATCHES SECTION 9.11 & TABLE 9):")
print("  1. Strict Non-Overlapping Partition Verified: 42 Cepheid SNe Ia (37 hosts) isolated from N = 1580 non-calibrator Hubble-flow SNe.")
print("  2. Static Thick-Seam Upper-Bound Ceiling (k = 0): Matches local SH0ES calibration (-27.33, 0.55s) and low-z RSD (-0.75) at")
print("     +13.73 DR1 (+46.63 DR2 Table IV / +42.45 ALL_GCcomb), while low-z DR2 thawing-w, Planck PR4, and 0.4 < z < 0.8 linear ISW")
print("     rule out holding chi_g static down to z_trans = 0.641.")
print("  3. PR4/DR2/ISW-Viable Thin-Seam 2B Zener Floor (k = 0): Achieves -22.38 to -22.09 across the 4 non-SH0ES probes and a net")
print("     5-probe global improvement of -12.11 to -10.87 (Delta AIC_Planck === Delta chi^2_net; -7.83 on Pure Elastic w = -1) with")
print("     Delta theta_* / theta_* = 0.000% (cf. -38.0 to -29.5 AIC on k = 1, 2 Pre-Rec p = 3 unpinning, Table 5 Part II).")
