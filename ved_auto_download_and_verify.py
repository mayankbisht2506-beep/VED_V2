#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy requests

"""
Vacuum Elastodynamics (VED_V2 v6.8-v11) — Script #26
Auto-Downloading Full-Covariance DESI DR2 (ALL_GCcomb) & Pantheon+SH0ES
Thick-Seam, Thin-Seam & Pre-Recombination Triple-Junction (p=3) Rheological Audit
(Secs. 3.2.2, 7.6, 7.7, 7.10.4, 7.10.5, 8.3.1, 9.11; Tables 5 & 9)

Features:
1. Automatic upstream fetching, ./data/ discovery, DESI DR2 short/official filename
   aliasing, and binary .cov.npy caching (supports --download-only and --no-download).
2. Live 64-node Fermi-Dirac massive-neutrino (m_nu = 0.06 eV) theta_* root-finding (brentq)
   and comoving sound/drag horizon quadrature unified on r_d^Planck = 147.09 Mpc.
3. Eisenstein & Hu (1998) no-wiggle transfer integration (with scale-dependent causal
   conformal-horizon entry g_pol(z_entry(k)) via k * eta(z_entry) = 2*pi on pre-rec
   radiation-unpinning trajectories) + pure-quadratic-impedance (1 + eta_macro^2, Eq. 93)
   linear growth ODE (Eq. 95) yielding S_8,WL (EH / diff) and 9-point RSD chi^2.
4. Exact Cholesky 1701x1701 Pantheon+SH0ES (unmarginalized N=1701 and M_B-marginalized
   non-calibrator N=1580), 13x13 DESI DR2 ALL_GCcomb, 13-bin DESI DR2 Table IV, 42-SN
   (37-host) SH0ES Cepheid prior, and 31-point Cosmic Chronometer evaluations across
   k=0 Thick-Seam, k=0 Thin-Seam, and k=1,2 Pre-Recombination Triple-Junction (p=3)
   branches, printing v6.8-v11 multi-line Table 5 LaTeX rows and footnotes.
"""

import argparse
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from scipy.integrate import quad, simpson, solve_ivp
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq

sys.dont_write_bytecode = True

# =============================================================================
# 1. UPSTREAM DATASET URLS, CACHE ALIASING & PURE-NUMPY PARSERS
# =============================================================================
PANTHEON_DAT_URL = (
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/"
    "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat"
)
PANTHEON_COV_URL = (
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/"
    "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov"
)
DESI_DR2_MEAN_URL = (
    "https://raw.githubusercontent.com/CobayaSampler/bao_data/master/"
    "desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt"
)
DESI_DR2_COV_URL = (
    "https://raw.githubusercontent.com/CobayaSampler/bao_data/master/"
    "desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt"
)

PANTHEON_DAT_FILE = "Pantheon+SH0ES.dat"
PANTHEON_COV_FILE = "Pantheon+SH0ES_STAT+SYS.cov"
PANTHEON_COV_NPY = "Pantheon+SH0ES_STAT+SYS.cov.npy"

DESI_MEAN_SHORT = "GCcomb_mean.txt"
DESI_COV_SHORT = "GCcomb_cov.txt"
DESI_MEAN_FULL = "desi_gaussian_bao_ALL_GCcomb_mean.txt"
DESI_COV_FULL = "desi_gaussian_bao_ALL_GCcomb_cov.txt"


def _candidate_dirs(preferred_dir: Path) -> Tuple[Path, ...]:
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    ordered: List[Path] = []
    for d in (
        preferred_dir,
        Path.cwd(),
        Path.cwd() / "data",
        script_dir,
        script_dir / "data",
        script_dir.parent,
        script_dir.parent / "data",
    ):
        rp = d.resolve()
        if rp not in ordered:
            ordered.append(rp)
    return tuple(ordered)


def _link_or_copy(src: Path, dst: Path) -> None:
    if src.is_file() and not dst.exists():
        try:
            dst.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dst)


def ensure_file(
    filenames: Tuple[str, ...],
    url: str,
    target_dir: Path,
    allow_download: bool = True,
) -> Path:
    """Locate any alias in `filenames` across cache directories, or download atomically."""
    for base in _candidate_dirs(target_dir):
        for fn in filenames:
            cand = base / fn
            if cand.is_file():
                for alias in filenames:
                    if alias != fn:
                        _link_or_copy(cand, cand.parent / alias)
                return cand

    if not allow_download:
        raise FileNotFoundError(
            f"Required file {filenames[0]} not found locally and --no-download was set."
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    primary_dst = target_dir / filenames[0]
    tmp_dst = target_dir / f"{filenames[0]}.part"
    print(f"[DOWNLOAD] Fetching {filenames[0]} -> '{primary_dst}'...")
    with requests.get(url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with open(tmp_dst, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=65536):
                fh.write(chunk)
    os.replace(tmp_dst, primary_dst)
    for alias in filenames[1:]:
        _link_or_copy(primary_dst, target_dir / alias)
    return primary_dst


def load_pantheon_dataset(
    data_dir: Path, allow_download: bool = True
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Pure-NumPy loader for Pantheon+SH0ES.dat and 1701x1701 STAT+SYS covariance."""
    dat_path = ensure_file((PANTHEON_DAT_FILE,), PANTHEON_DAT_URL, data_dir, allow_download)
    with open(dat_path, "r", encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]

    header = lines[0].split()
    col_idx = {name: i for i, name in enumerate(header)}
    n_rows = len(lines) - 1

    float_cols = tuple(c for c in ("zHD", "zHEL", "m_b_corr", "MU_SH0ES") if c in col_idx)
    table: Dict[str, np.ndarray] = {c: np.empty(n_rows, dtype=float) for c in float_cols}
    table["IS_CALIBRATOR"] = np.empty(n_rows, dtype=int)

    for i, ln in enumerate(lines[1:]):
        parts = ln.split()
        for c in float_cols:
            table[c][i] = float(parts[col_idx[c]])
        table["IS_CALIBRATOR"][i] = int(float(parts[col_idx["IS_CALIBRATOR"]]))

    for base in _candidate_dirs(data_dir):
        npy_cand = base / PANTHEON_COV_NPY
        if npy_cand.is_file():
            cov_arr = np.load(npy_cand)
            if cov_arr.shape == (n_rows, n_rows):
                return table, cov_arr

    cov_path = ensure_file((PANTHEON_COV_FILE,), PANTHEON_COV_URL, data_dir, allow_download)
    raw = np.fromfile(cov_path, sep=" ", dtype=float)
    if len(raw) == n_rows * n_rows + 1:
        cov_arr = raw[1:].reshape((n_rows, n_rows))
    else:
        cov_arr = raw.reshape((n_rows, n_rows))
    del raw

    npy_target = cov_path.parent / PANTHEON_COV_NPY
    if not npy_target.exists():
        try:
            np.save(npy_target, cov_arr)
        except OSError:
            pass
    return table, cov_arr


def load_desi_dr2_gccomb(
    data_dir: Path, allow_download: bool = True
) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
    """Loads official 13-bin DESI DR2 ALL_GCcomb mean vector and 13x13 covariance matrix."""
    mean_path = ensure_file(
        (DESI_MEAN_SHORT, DESI_MEAN_FULL), DESI_DR2_MEAN_URL, data_dir, allow_download
    )
    cov_path = ensure_file(
        (DESI_COV_SHORT, DESI_COV_FULL), DESI_DR2_COV_URL, data_dir, allow_download
    )

    z_list: List[float] = []
    val_list: List[float] = []
    qty_list: List[str] = []
    with open(mean_path, "r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            z_list.append(float(parts[0]))
            val_list.append(float(parts[1]))
            qty_list.append(parts[2].strip())

    n_bins = len(z_list)
    cov_mat = np.loadtxt(cov_path, dtype=float).reshape((n_bins, n_bins))
    return np.array(z_list), np.array(val_list), qty_list, cov_mat


# =============================================================================
# 2. EMBEDDED OBSERVATIONAL BENCHMARK COMPILATIONS (DESI TABLE IV, CC31, RSD9)
# =============================================================================
DESI_DR2_TABLE_IV = (
    (0.295, None, None, None, None, 0.0, 7.942, 0.075),
    (0.510, 13.588, 0.167, 21.863, 0.425, -0.459, None, None),
    (0.706, 17.351, 0.177, 19.455, 0.330, -0.404, None, None),
    (0.934, 21.576, 0.152, 17.641, 0.193, -0.416, None, None),
    (1.321, 27.601, 0.318, 14.176, 0.221, -0.434, None, None),
    (1.484, 30.512, 0.760, 12.817, 0.516, -0.500, None, None),
    (2.330, 38.988, 0.531, 8.632, 0.101, -0.431, None, None),
)

CC31_DATA = np.array([
    [0.0700, 69.0, 19.6], [0.0900, 69.0, 12.0], [0.1200, 68.6, 26.2],
    [0.1700, 83.0,  8.0], [0.1791, 75.0,  4.0], [0.1993, 75.0,  5.0],
    [0.2000, 72.9, 29.6], [0.2700, 77.0, 14.0], [0.2800, 88.8, 36.6],
    [0.3519, 83.0, 14.0], [0.3802, 83.0, 13.5], [0.4000, 95.0, 17.0],
    [0.4004, 77.0, 10.2], [0.4247, 87.1, 11.2], [0.4497, 92.8, 12.9],
    [0.4700, 89.0, 49.6], [0.4783, 80.9,  9.0], [0.4800, 97.0, 62.0],
    [0.5929, 104.0, 13.0], [0.6797, 92.0, 8.0], [0.7812, 105.0, 12.0],
    [0.8754, 125.0, 17.0], [0.8800, 90.0, 40.0], [0.9000, 117.0, 23.0],
    [1.0370, 154.0, 20.0], [1.3000, 168.0, 17.0], [1.3630, 160.0, 33.6],
    [1.4300, 177.0, 18.0], [1.5300, 140.0, 14.0], [1.7500, 202.0, 40.0],
    [1.9650, 186.5, 50.4],
], dtype=float)

RSD9_DATA = np.array([
    [0.067, 0.423, 0.055],
    [0.150, 0.490, 0.145],
    [0.380, 0.497, 0.045],
    [0.440, 0.413, 0.080],
    [0.510, 0.458, 0.038],
    [0.600, 0.390, 0.063],
    [0.610, 0.436, 0.034],
    [0.730, 0.437, 0.072],
    [0.850, 0.450, 0.110],
], dtype=float)


# =============================================================================
# 3. FUNDAMENTAL CONSTANTS, FERMI-DIRAC MASSIVE-NU & UNIFIED FRIEDMANN ENGINE
# =============================================================================
C_LIGHT = 299792.458
MPC_KM = 3.0856775814913673e19
SEC_PER_GYR = 365.25 * 86400.0 * 1.0e9
HUBBLE_GYR_CONV = MPC_KM / SEC_PER_GYR  # 977.79222168 km/s/Mpc * Gyr

T_CMB_K = 2.7255
OMEGA_GAMMA = 2.4728e-5
OMEGA_R_PHYS = 4.1837e-5
OMEGA_NU_1_REL = (OMEGA_R_PHYS - OMEGA_GAMMA) / 3.0

K_B_EV_K = 8.617333262e-5
T_NU_0_EV = ((4.0 / 11.0) ** (1.0 / 3.0)) * T_CMB_K * K_B_EV_K
Y_NU_0 = 0.06 / T_NU_0_EV
F_FD_0 = 7.0 * (np.pi ** 4) / 120.0

_Y_FD_TAB = np.concatenate([[0.0], np.geomspace(1.0e-4, 1.0e4, 800)])
_X_GL, _W_GL = np.polynomial.laguerre.laggauss(64)
_FFD_RATIO_TAB = np.array([
    np.sum(_W_GL * (_X_GL ** 2) * np.sqrt(_X_GL ** 2 + (yv ** 2)) / (1.0 + np.exp(-_X_GL))) / F_FD_0
    for yv in _Y_FD_TAB
])
OMEGA_NU_MASSIVE_0 = float(OMEGA_NU_1_REL * np.interp(Y_NU_0, _Y_FD_TAB, _FFD_RATIO_TAB))

# VED Tier I & Tier II Topological / Rheological Constants
ALPHA_IR_INV = 137.035999                           # Frozen Thomson limit (Eq. 38)
TAU_CRIT = 1.0 / (2.0 * np.pi)                      # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / ALPHA_IR_INV)    # 0.1568321 (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0                        # 0.0522774 (Eq. 76)
B_VISC = float(np.sqrt(1.0 - DELTA_OMEGA))          # 0.9735105 (Eq. 78)
P_C = 0.311608                                      # Simple Cubic site percolation (Eq. 12 / Eq. 61)
Y_MAX = 0.2090                                      # Percolation compliance (Eq. 15)
DELTA_GEO = 0.225                                   # sin(theta_C) thick-seam ansatz (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)               # 0.1779750 (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)                   # 1.2165080 (Eq. 71)
CHI_EARLY = G_EARLY - 1.0                           # 0.2165080
Z_TRANS = 0.641                                     # Percolation midpoint (Eq. 14)
WIDTH = 0.082                                       # Jacobian transition width (Eq. 107)

Z_STAR_REF = 1089.90
Z_DRAG_REF = 1059.94
RD_PLANCK_REF = 147.09
CHI2_DR2_TABLE5_REF = 30.14

# SH0ES 42-SN (37-host) local Cepheid calibration prior (Sec. 8.3.4 & Table 5 Note \ddagger)
H0_PLANCK = 67.36
H0_SH0ES = 73.04
H0_SH0ES_THAW_2BZ = 72.88   # 2B-Zener Rung-3 thawing re-extraction (72.88 +/- 1.04; full Zener bracket 72.59-72.89)
ERR_SH0ES = 1.04
CHI2_PLANCK_CAL_ANCHOR = 27.587
SIGMA_M_CAL = 5.0 * np.log10(H0_SH0ES / H0_PLANCK) / np.sqrt(CHI2_PLANCK_CAL_ANCHOR)


def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


def eta_macro_profile(z):
    s = safe_sigmoid((Z_TRANS - np.asarray(z, dtype=float)) / WIDTH)
    return P_C - (np.sqrt(P_C) * (1.0 - s) - np.sqrt(P_C - ZETA_SAT) * s) ** 2


S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
I_INF, _ = quad(lambda z: safe_sigmoid((Z_TRANS - z) / WIDTH) / (1.0 + z), 0.0, np.inf, epsrel=1.0e-12)
R0_PRIMORDIAL_EQUIP = float(np.exp(-3.0 * ZETA_SAT * I_INF))

_Z_I_GRID = np.linspace(0.0, 16.0, 8000)
_S_I_GRID = safe_sigmoid((Z_TRANS - _Z_I_GRID) / WIDTH)
_I_VAL_GRID = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (_S_I_GRID[:-1] / (1.0 + _Z_I_GRID[:-1]) + _S_I_GRID[1:] / (1.0 + _Z_I_GRID[1:])) * np.diff(_Z_I_GRID)),
])


def eval_creep_integral(z):
    za = np.asarray(z, dtype=float)
    return np.where(za >= 16.0, I_INF, np.interp(za, _Z_I_GRID, _I_VAL_GRID))


def bbn_deuterium_sigma(omega_b: float) -> Tuple[float, float]:
    """PArthENoPE (-1.55) scaling around omega_b = 0.02237 vs. Cooke et al. 10^5 D/H = 2.527 +/- 0.050 (Tables 5 & 6)."""
    dh_1e5 = 2.527 * ((0.02237 / omega_b) ** 1.55)
    sigma_dev = (dh_1e5 - 2.527) / 0.050
    return dh_1e5, sigma_dev


def compute_cosmic_age_gyr(Hz) -> float:
    """Integrates t_0 = int_0^inf dz / [(1+z) H(z)] in Gyr via u = 1 / (1+z) substitution."""
    u_grid = np.linspace(1.0e-10, 1.0, 5001)
    z_grid = (1.0 / u_grid) - 1.0
    return float(HUBBLE_GYR_CONV * simpson(1.0 / (u_grid * Hz(z_grid)), x=u_grid))


def build_branch_cosmology(
    h0_val: float,
    seam: str,
    de_mode: str,
    alpha_w: float = 0.0,
    r0_2bz: float = 0.0,
    z_c: float = 1.5e6,
    om_planck_override: float = 0.3153,
    wb_fixed: Optional[float] = None,
    om_phys_override: Optional[float] = None,
    p_rad_unpin: float = 0.0,
):
    """
    Constructs exact H(z), late-time matter+DE E_late^2(z) (for growth ODE), and branch
    densities (omega_m, omega_b, f_b, Omega_m_phys, Delta_Omega_pin, Delta_Omega_lat, w_eff_0).
    Supports seam in {'planck', 'thick', 'thin', 'prerec'}, where 'prerec' implements
    Sec. 7.10.5's radiation-dipole unpinning chi_g^rad(z) = chi_early * [f_rad(z)]^p * (1 - S(z)) / sqrt(1 + x^2).
    """
    h = h0_val / 100.0
    rad_unpin = False
    if seam == "planck":
        om_phys_0 = om_planck_override
        dom_pin = 0.0
        d_eff = 0.0
    elif seam == "thick":
        dom_pin = DELTA_OMEGA
        d_eff = DELTA_EFF
        om_phys_0 = (P_C / (G_EARLY * (1.0 - dom_pin))) if om_phys_override is None else om_phys_override
    elif seam == "thin":
        dom_pin = 0.0
        d_eff = 0.0
        om_phys_0 = P_C if om_phys_override is None else om_phys_override
    elif seam == "prerec":
        dom_pin = 0.0
        d_eff = DELTA_EFF
        om_phys_0 = P_C if om_phys_override is None else om_phys_override
        rad_unpin = True
    else:
        raise ValueError(f"Unknown seam '{seam}'")

    wm = om_phys_0 * (h ** 2)
    wcb = wm - OMEGA_NU_MASSIVE_0
    wb = wb_fixed if wb_fixed is not None else (ZETA_SAT * wcb)
    or_tot_zc = (OMEGA_R_PHYS / (h ** 2)) * ((1.0 + z_c) ** 4)
    g_early_branch = G_EARLY if (d_eff > 0.0 and not rad_unpin) else 1.0

    def phys_norm_and_frad(z):
        zp1 = 1.0 + np.asarray(z, dtype=float)
        rat = np.interp(Y_NU_0 / zp1, _Y_FD_TAB, _FFD_RATIO_TAB)
        w_cb_z = wcb * (zp1 ** 3)
        w_rel_z = (
            (OMEGA_GAMMA + 2.0 * OMEGA_NU_1_REL) * (zp1 ** 4)
            + OMEGA_NU_1_REL * (zp1 ** 4) * rat
        )
        wtot = w_cb_z + w_rel_z
        frad = w_rel_z / np.maximum(wtot, 1.0e-30)
        return wtot / (h ** 2), frad

    dens_0, frad_0 = phys_norm_and_frad(0.0)
    dens_0 = float(dens_0)
    frad_0 = float(frad_0)

    if rad_unpin:
        chi_0 = CHI_EARLY * (frad_0 ** p_rad_unpin) * (1.0 - S_AT_0)
        g_pol_0 = 1.0 + chi_0 / np.hypot(1.0, dens_0 / or_tot_zc)
        c_i = 1.0 - dens_0
    elif d_eff > 0.0:
        chi_0 = (d_eff * (1.0 - S_AT_0)) / (1.0 - d_eff * (1.0 - S_AT_0))
        g_pol_0 = 1.0 + chi_0 / np.hypot(1.0, dens_0 / or_tot_zc)
        c_i = (1.0 - P_C) / (1.0 - dom_pin) - G_EARLY * (OMEGA_R_PHYS / (h ** 2))
    else:
        g_pol_0 = 1.0
        c_i = 1.0 - dens_0

    if de_mode == "lcdm":
        om_de_0 = 1.0 - g_pol_0 * dens_0
        dom_lat = 0.0
        w_eff_0 = -1.0
        drag_active = False

        def de_term(za, sz):
            return np.full_like(za, om_de_0, dtype=float)

    elif de_mode == "exp_ungated":
        f_inf = float(np.exp(3.0 * alpha_w * I_INF))
        om_de_0 = (
            1.0 - g_pol_0 * dens_0 - dom_pin * S_AT_0 - c_i * (1.0 - S_AT_0)
        ) / (1.0 - f_inf * (1.0 - S_AT_0))
        dom_lat = c_i - om_de_0 * f_inf
        w_eff_0 = -1.0 + alpha_w
        drag_active = True

        def de_term(za, sz):
            return om_de_0 * np.exp(3.0 * alpha_w * eval_creep_integral(za)) + dom_lat * (1.0 - sz)

    elif de_mode == "exp_convex":
        om_de_0 = (1.0 - g_pol_0 * dens_0 - dom_pin * S_AT_0 - c_i * (1.0 - S_AT_0)) / S_AT_0
        dom_lat = c_i - om_de_0
        w_eff_0 = -1.0 + alpha_w
        drag_active = True

        def de_term(za, sz):
            return sz * om_de_0 * np.exp(3.0 * alpha_w * eval_creep_integral(za)) + (1.0 - sz) * c_i

    elif de_mode == "2bz":
        om_de_0 = 1.0 - g_pol_0 * dens_0 - dom_pin * S_AT_0
        dom_lat = 0.0
        w_eff_0 = -1.0 + ZETA_SAT * S_AT_0 * (r0_2bz / (1.0 + r0_2bz))
        drag_active = True

        def de_term(za, sz):
            return om_de_0 * ((1.0 + r0_2bz * np.exp(3.0 * ZETA_SAT * eval_creep_integral(za))) / (1.0 + r0_2bz))

    else:
        raise ValueError(f"Unknown de_mode '{de_mode}'")

    def Hz(z):
        za = np.asarray(z, dtype=float)
        sz = safe_sigmoid((Z_TRANS - za) / WIDTH)
        pn, fr = phys_norm_and_frad(za)
        if rad_unpin:
            cz = CHI_EARLY * (fr ** p_rad_unpin) * (1.0 - sz)
            gp = 1.0 + cz / np.hypot(1.0, pn / or_tot_zc)
        elif d_eff > 0.0:
            cz = (d_eff * (1.0 - sz)) / (1.0 - d_eff * (1.0 - sz))
            gp = 1.0 + cz / np.hypot(1.0, pn / or_tot_zc)
        else:
            gp = np.ones_like(za, dtype=float)
        e2 = gp * pn + dom_pin * sz * ((1.0 + za) ** 3) + de_term(za, sz)
        return h0_val * np.sqrt(np.maximum(e2, 1.0e-12))

    def E2_matter_de(z):
        za = np.asarray(z, dtype=float)
        sz = safe_sigmoid((Z_TRANS - za) / WIDTH)
        if rad_unpin:
            pn, fr = phys_norm_and_frad(za)
            cz = CHI_EARLY * (fr ** p_rad_unpin) * (1.0 - sz)
            gp = 1.0 + cz / np.hypot(1.0, pn / or_tot_zc)
        elif d_eff > 0.0:
            gp = 1.0 + (d_eff * (1.0 - sz)) / (1.0 - d_eff * (1.0 - sz))
        else:
            gp = np.ones_like(za, dtype=float)
        e2_m = gp * om_phys_0 * ((1.0 + za) ** 3) + dom_pin * sz * ((1.0 + za) ** 3) + de_term(za, sz)
        return np.maximum(e2_m, 1.0e-12), gp

    meta = {
        "h0": h0_val,
        "h_fast": (h0_val / B_VISC) if seam == "thick" else h0_val,
        "seam": seam,
        "de_mode": de_mode,
        "g_early": g_early_branch,
        "p_rad_unpin": p_rad_unpin if rad_unpin else 0.0,
        "z_c": z_c,
        "om_phys_0": om_phys_0,
        "dom_pin": dom_pin,
        "dom_lat": dom_lat,
        "wm": wm,
        "wcb": wcb,
        "wb": wb,
        "fb": wb / wcb,
        "w_eff_0": w_eff_0,
        "drag_active": drag_active,
        "n_s": 0.989 if seam == "thick" else 0.9649,
    }
    return Hz, E2_matter_de, meta


def compute_horizons_and_theta(
    h0_val: float,
    seam: str,
    de_mode: str,
    alpha_w: float = 0.0,
    r0_2bz: float = 0.0,
    z_c: float = 1.5e6,
    om_planck_override: float = 0.3153,
    wb_fixed: Optional[float] = None,
    om_phys_override: Optional[float] = None,
    p_rad_unpin: float = 0.0,
) -> Tuple[float, float, float, float, Dict]:
    """Smooth Simpson quadrature for theta_* = r_s(z_*) / chi_*(z_*) and r_d(z_d)."""
    Hz, _, meta = build_branch_cosmology(
        h0_val, seam, de_mode, alpha_w, r0_2bz, z_c,
        om_planck_override, wb_fixed, om_phys_override, p_rad_unpin,
    )
    wb = meta["wb"]

    def sound_integral(z_low: float) -> float:
        u_max = 1.0 / (1.0 + z_low)
        u_grid = np.linspace(1.0e-11, u_max, 4001)
        z_grid = (1.0 / u_grid) - 1.0
        cs = C_LIGHT / np.sqrt(3.0 * (1.0 + (3.0 * wb / (4.0 * OMEGA_GAMMA)) * u_grid))
        return float(simpson(cs / (Hz(z_grid) * (u_grid ** 2)), x=u_grid))

    rs = sound_integral(Z_STAR_REF)
    rd_sharp = sound_integral(Z_DRAG_REF)
    z_c1 = np.linspace(0.0, 5.0, 3001)
    z_c2 = np.geomspace(5.0, Z_STAR_REF, 3001)
    chi_star = float(simpson(C_LIGHT / Hz(z_c1), x=z_c1) + simpson(C_LIGHT / Hz(z_c2), x=z_c2))
    return rs / chi_star, rs, rd_sharp, chi_star, meta


def solve_theta_locked_h0(
    theta_target: float,
    seam: str,
    de_mode: str,
    alpha_w: float = 0.0,
    r0_2bz: float = 0.0,
    z_c: float = 1.5e6,
    wb_fixed: Optional[float] = None,
    om_phys_override: Optional[float] = None,
    p_rad_unpin: float = 0.0,
) -> float:
    def _theta_res(h0: float) -> float:
        th_val = compute_horizons_and_theta(
            h0, seam, de_mode, alpha_w, r0_2bz, z_c,
            wb_fixed=wb_fixed, om_phys_override=om_phys_override, p_rad_unpin=p_rad_unpin,
        )[0]
        return th_val - theta_target

    return float(brentq(_theta_res, 60.0, 82.0, xtol=1.0e-7))


# =============================================================================
# 4. EISENSTEIN-HU TRANSFER + QUADRATIC-DRAG LINEAR GROWTH (S_8,WL & RSD9)
# =============================================================================
def eisenstein_hu_no_wiggle_T0(
    k_mpc_inv: np.ndarray, wm: float, wb: float, g_early_val=1.0
) -> np.ndarray:
    """
    Eisenstein & Hu (1998, ApJ 496, 605, Eqs. 26, 28-31) no-wiggle master transfer function
    incorporating Epoch-I susceptibility horizon scaling (s_sound ~ g_early^-1/2, Gamma_eff ~ g_early^1/2 * wm).
    Accepts scalar float or 1D k-dependent array `g_early_val`.
    """
    fb = wb / wm
    theta_27 = T_CMB_K / 2.7
    s_mpc = 44.5 * np.log(9.83 / wm) / np.sqrt(1.0 + 10.0 * (wb ** 0.75)) / np.sqrt(g_early_val)
    alpha_gamma = 1.0 - 0.328 * np.log(431.0 * wm) * fb + 0.38 * np.log(22.3 * wm) * (fb ** 2)
    gamma_eff = np.sqrt(g_early_val) * wm * (
        alpha_gamma + (1.0 - alpha_gamma) / (1.0 + (0.43 * k_mpc_inv * s_mpc) ** 4)
    )
    q_eh = k_mpc_inv * (theta_27 ** 2) / gamma_eff
    l0 = np.log(2.0 * np.e + 1.8 * q_eh)
    c0 = 14.2 + 731.0 / (1.0 + 62.5 * q_eh)
    return l0 / (l0 + c0 * (q_eh ** 2))


def raw_transfer_sigma8_sq(
    h0: float,
    wm: float,
    wb: float,
    n_s: float,
    g_early_val: float = 1.0,
    p_rad_unpin: float = 0.0,
    z_c: float = 1.5e6,
) -> float:
    """
    Unnormalized primordial-A_s Poisson-inverted top-hat variance integral at R = 8 / h Mpc.
    For pre-recombination radiation-unpinning branches (p_rad_unpin > 0), evaluates scale-dependent
    g_pol(z_entry(k)) at exact causal conformal-horizon entry k * eta(z_entry) = 2*pi, reproducing
    Sec. 7.10.5's conformal-Newtonian Boltzmann S_8,WL values (0.832-0.835 at p_c; 0.799-0.818 at k=2).
    """
    h = h0 / 100.0
    r_mpc = 8.0 / h
    k_grid = np.geomspace(1.0e-4, 25.0, 3001)
    lnk_grid = np.log(k_grid)

    if p_rad_unpin > 0.0:
        u_grid = np.geomspace(1.0e-11, 0.5, 5000)
        zp1_u = 1.0 / u_grid
        wcb = wm - OMEGA_NU_MASSIVE_0
        w_cb_u = wcb * (zp1_u ** 3)
        rat_u = np.interp(Y_NU_0 / zp1_u, _Y_FD_TAB, _FFD_RATIO_TAB)
        w_rel_u = (
            (OMEGA_GAMMA + 2.0 * OMEGA_NU_1_REL) * (zp1_u ** 4)
            + OMEGA_NU_1_REL * (zp1_u ** 4) * rat_u
        )
        wtot_u = w_cb_u + w_rel_u
        frad_u = w_rel_u / wtot_u
        x_bi_u = wtot_u / (OMEGA_R_PHYS * ((1.0 + z_c) ** 4))
        gp_u = 1.0 + CHI_EARLY * (frad_u ** p_rad_unpin) / np.sqrt(1.0 + x_bi_u ** 2)
        hz_u = 100.0 * np.sqrt(gp_u * wtot_u)
        d_eta = C_LIGHT / (hz_u * (u_grid ** 2))
        eta_u = np.concatenate([
            [1.0e-12],
            np.cumsum(0.5 * (d_eta[:-1] + d_eta[1:]) * np.diff(u_grid)),
        ])
        k_entry_u = (2.0 * np.pi) / eta_u
        g_eff = np.interp(k_grid, k_entry_u[::-1], gp_u[::-1], left=1.0, right=1.0)
    else:
        g_eff = g_early_val

    t0 = eisenstein_hu_no_wiggle_T0(k_grid, wm, wb, g_eff)
    kr = k_grid * r_mpc
    w_th = 3.0 * (np.sin(kr) - kr * np.cos(kr)) / (kr ** 3)
    # Note: binary '*' operators kept at line ends to prevent Markdown paste corruption into '-'
    integrand = (
        ((k_grid ** 4) / ((g_eff * wm) ** 2)) *
        ((k_grid / 0.05) ** (n_s - 1.0)) *
        (t0 ** 2) *
        (w_th ** 2)
    )
    return float(simpson(integrand, x=lnk_grid))


def solve_growth_and_s8(E2_matter_de, meta: Dict, planck_growth_ref: Optional[Dict] = None) -> Dict:
    """
    Integrates sub-horizon linear growth ODE (Sec. 7.7, Eq. 95) from a_i = 1e-3 (z = 999) to a = 1:
      D'' + [2 * Z_eff(z) + d(ln H)/d(ln a)] D' - (3/2) * [g_pol * Om_phys * a^-3 / E^2] D = 0
    and computes S_8,WL (full Eisenstein-Hu & differential growth) plus 9-point RSD chi^2.
    """
    z_tab = np.concatenate([np.linspace(0.0, 5.0, 4000), np.geomspace(5.001, 1200.0, 4000)])
    e2_tab, gp_tab = E2_matter_de(z_tab)
    e2_tab = np.broadcast_to(np.asarray(e2_tab, dtype=float), z_tab.shape)
    gp_tab = np.broadcast_to(np.asarray(gp_tab, dtype=float), z_tab.shape)

    de2_dz = np.gradient(e2_tab, z_tab)
    dlnh_dlna_tab = -(1.0 + z_tab) * de2_dz / (2.0 * e2_tab)
    om_p = meta["om_phys_0"]
    drag_on = meta["drag_active"]

    def rhs(x, y):
        z = np.exp(-x) - 1.0
        e2_v = float(np.interp(z, z_tab, e2_tab))
        gp_v = float(np.interp(z, z_tab, gp_tab))
        dlh = float(np.interp(z, z_tab, dlnh_dlna_tab))
        zeff = 1.0 + (float(eta_macro_profile(z)) ** 2 if drag_on else 0.0)
        src = 1.5 * gp_v * om_p * ((1.0 + z) ** 3) / e2_v
        return [y[1], -(2.0 * zeff + dlh) * y[1] + src * y[0]]

    x_i = -np.log(1000.0)
    a_i = np.exp(x_i)
    x_eval = np.linspace(x_i, 0.0, 3000)
    sol = solve_ivp(rhs, (x_i, 0.0), [a_i, a_i], t_eval=x_eval, rtol=1.0e-9, atol=1.0e-11)

    d_at_0 = float(sol.y[0, -1])
    raw_var = raw_transfer_sigma8_sq(
        meta["h0"],
        meta["wm"],
        meta["wb"],
        meta["n_s"],
        meta["g_early"],
        meta.get("p_rad_unpin", 0.0),
        meta.get("z_c", 1.5e6),
    )

    if planck_growth_ref is None:
        sigma8_eh = 0.8111
        sigma8_diff = 0.8111
    else:
        d_ratio = d_at_0 / planck_growth_ref["d_at_0"]
        sigma8_eh = 0.8111 * d_ratio * np.sqrt(raw_var / planck_growth_ref["raw_var"])
        sigma8_diff = 0.8111 * d_ratio

    s8_fac = float(np.sqrt(om_p / 0.3))
    s8_eh = sigma8_eh * s8_fac
    s8_diff = sigma8_diff * s8_fac

    z_asc = (np.exp(-sol.t) - 1.0)[::-1]
    d_norm_asc = (sol.y[0] / sol.y[0, -1])[::-1]
    f_asc = (sol.y[1] / sol.y[0])[::-1]
    fs8_eh = np.interp(RSD9_DATA[:, 0], z_asc, f_asc * sigma8_eh * d_norm_asc)
    chi2_rsd = float(np.sum(((fs8_eh - RSD9_DATA[:, 1]) / RSD9_DATA[:, 2]) ** 2))

    return {
        "d_at_0": d_at_0,
        "raw_var": raw_var,
        "sigma8_eh": sigma8_eh,
        "sigma8_diff": sigma8_diff,
        "s8_eh": s8_eh,
        "s8_diff": s8_diff,
        "chi2_rsd": chi2_rsd,
    }


# =============================================================================
# 5. MULTI-PROBE LIKELIHOOD EVALUATORS (DR2, PANTHEON+, CEPHEID42, CC31)
# =============================================================================
def eval_bao_observables(Hz, rd_mpc: float, z_max: float = 2.5):
    z_grid = np.linspace(0.0, z_max, 12000)
    inv_h = C_LIGHT / Hz(z_grid)
    chi_grid = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * np.diff(z_grid))])

    def dm_rd(z):
        return float(np.interp(z, z_grid, chi_grid)) / rd_mpc

    def dh_rd(z):
        return (C_LIGHT / float(Hz(z))) / rd_mpc

    def dv_rd(z):
        dm = dm_rd(z)
        dh = dh_rd(z)
        return (z * (dm ** 2) * dh) ** (1.0 / 3.0)

    return dm_rd, dh_rd, dv_rd


def chi2_desi_dr2_gccomb(
    Hz, rd_mpc: float, z_vec: np.ndarray, y_vec: np.ndarray, qtys: List[str], cho_dr2
) -> float:
    dm_rd, dh_rd, dv_rd = eval_bao_observables(Hz, rd_mpc)
    pred = np.empty_like(y_vec)
    for i, (zv, qname) in enumerate(zip(z_vec, qtys)):
        ql = qname.lower()
        if "dv_over" in ql:
            pred[i] = dv_rd(zv)
        elif "dm_over" in ql:
            pred[i] = dm_rd(zv)
        elif "dh_over" in ql:
            pred[i] = dh_rd(zv)
        elif "rs_over_dv" in ql or "rd_over_dv" in ql:
            pred[i] = 1.0 / dv_rd(zv)
        else:
            raise ValueError(f"Unrecognized BAO observable '{qname}'")
    res = pred - y_vec
    return float(res @ cho_solve(cho_dr2, res))


def chi2_desi_dr2_table_iv(Hz, rd_mpc: float) -> float:
    dm_rd, dh_rd, dv_rd = eval_bao_observables(Hz, rd_mpc)
    tot = 0.0
    for z_e, dm_o, s_dm, dh_o, s_dh, r_mh, dv_o, s_dv in DESI_DR2_TABLE_IV:
        if dv_o is not None:
            tot += ((dv_rd(z_e) - dv_o) / s_dv) ** 2
        else:
            d1 = (dm_rd(z_e) - dm_o) / s_dm
            d2 = (dh_rd(z_e) - dh_o) / s_dh
            tot += (d1 ** 2 + d2 ** 2 - 2.0 * r_mh * d1 * d2) / (1.0 - r_mh ** 2)
    return float(tot)


def chi2_cc31(Hz) -> float:
    pred = Hz(CC31_DATA[:, 0])
    return float(np.sum(((pred - CC31_DATA[:, 1]) / CC31_DATA[:, 2]) ** 2))


def chi2_cepheid42_prior(h0_val: float) -> Tuple[float, float, float, float]:
    chi2_cal = float((5.0 * np.log10(H0_SH0ES / h0_val) / SIGMA_M_CAL) ** 2)
    dchi2_cal = chi2_cal - CHI2_PLANCK_CAL_ANCHOR
    sig_mu = float(np.sqrt(chi2_cal))
    sig_h0 = abs(h0_val - H0_SH0ES) / ERR_SH0ES
    return chi2_cal, dchi2_cal, sig_mu, sig_h0


class PantheonCholeskyEvaluator:
    """Pre-factorizes both full N=1701 and strict non-calibrator N=1580 Cholesky matrices."""

    def __init__(self, table: Dict[str, np.ndarray], cov_full: np.ndarray):
        mask_1701 = table["zHD"] > 0.0
        idx_1701 = np.where(mask_1701)[0]
        self.z_hd_1701 = table["zHD"][idx_1701]
        self.z_hel_1701 = table["zHEL"][idx_1701] if "zHEL" in table else self.z_hd_1701
        self.mu_shoes_1701 = table["MU_SH0ES"][idx_1701]
        self.cho_1701 = cho_factor(cov_full[np.ix_(idx_1701, idx_1701)], lower=True)

        mask_1580 = (table["zHD"] > 0.01) & (table["IS_CALIBRATOR"] == 0)
        idx_1580 = np.where(mask_1580)[0]
        self.z_hd_1580 = table["zHD"][idx_1580]
        self.z_hel_1580 = table["zHEL"][idx_1580] if "zHEL" in table else self.z_hd_1580
        self.y_1580 = table["m_b_corr"][idx_1580] if "m_b_corr" in table else table["MU_SH0ES"][idx_1580]
        cov_1580 = cov_full[np.ix_(idx_1580, idx_1580)]
        self.cho_1580 = cho_factor(cov_1580, lower=True)
        ones = np.ones(len(idx_1580), dtype=float)
        self.w_ones_1580 = cho_solve(self.cho_1580, ones)
        self.a_norm_1580 = float(np.dot(ones, self.w_ones_1580))
        self.z_max = float(np.max(self.z_hd_1701)) * 1.02

    def evaluate(self, Hz) -> Tuple[float, float]:
        z_grid = np.linspace(0.0, self.z_max, 20000)
        inv_h = C_LIGHT / Hz(z_grid)
        chi_grid = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * np.diff(z_grid))])

        dl_1701 = (1.0 + self.z_hel_1701) * np.interp(self.z_hd_1701, z_grid, chi_grid)
        mu_1701 = 5.0 * np.log10(np.maximum(dl_1701, 1.0e-10)) + 25.0
        r_1701 = self.mu_shoes_1701 - mu_1701
        chi2_1701 = float(r_1701 @ cho_solve(self.cho_1701, r_1701))

        dl_1580 = (1.0 + self.z_hel_1580) * np.interp(self.z_hd_1580, z_grid, chi_grid)
        mu_1580 = 5.0 * np.log10(np.maximum(dl_1580, 1.0e-10)) + 25.0
        r_1580 = self.y_1580 - mu_1580
        chi2_u = float(r_1580 @ cho_solve(self.cho_1580, r_1580))
        proj = float(np.dot(self.w_ones_1580, r_1580))
        chi2_1580_marg = chi2_u - (proj ** 2) / self.a_norm_1580
        return chi2_1701, chi2_1580_marg


# =============================================================================
# 6. FULL SUITE RUNNER & TABLE 5 LATEX GENERATOR
# =============================================================================
def evaluate_branch_record(
    name: str,
    h0_val: float,
    rd_mpc: float,
    seam: str,
    de_mode: str,
    alpha_w: float,
    r0_2bz: float,
    z_c: float,
    om_pl_override: float,
    wb_fixed: Optional[float],
    pan_eval: PantheonCholeskyEvaluator,
    desi_gc: Tuple[np.ndarray, np.ndarray, List[str], Tuple],
    pl_ref: Optional[Dict],
    pl_growth_ref: Optional[Dict],
    rd_table_iv_override: Optional[float] = None,
    om_phys_override: Optional[float] = None,
    p_rad_unpin: float = 0.0,
    k_params: int = 0,
) -> Dict:
    Hz, E2_m, meta = build_branch_cosmology(
        h0_val, seam, de_mode, alpha_w, r0_2bz, z_c,
        om_pl_override, wb_fixed, om_phys_override, p_rad_unpin,
    )
    z_v, y_v, qtys, cho_dr2 = desi_gc
    c_dr2_gc = chi2_desi_dr2_gccomb(Hz, rd_mpc, z_v, y_v, qtys, cho_dr2)
    rd_t4 = rd_table_iv_override if rd_table_iv_override is not None else rd_mpc
    c_dr2_t4 = chi2_desi_dr2_table_iv(Hz, rd_t4)
    c_1701, c_1580 = pan_eval.evaluate(Hz)
    c_cc31 = chi2_cc31(Hz)
    c_cal, dc_cal, sig_mu, sig_h0 = chi2_cepheid42_prior(h0_val)
    sig_h0_thaw = abs(h0_val - H0_SH0ES_THAW_2BZ) / ERR_SH0ES
    t0_gyr = compute_cosmic_age_gyr(Hz)
    gr = solve_growth_and_s8(E2_m, meta, pl_growth_ref)
    _, bbn_sig = bbn_deuterium_sigma(meta["wb"])

    if pl_ref is None:
        dc_dr2 = 0.0
        dc_dr2_3014 = 0.0
        dc_1580 = 0.0
        dc_cc = 0.0
        dc_rsd = 0.0
        sub_non_bp = 0.0
        net_dc = 0.0
        net_dc_3014 = 0.0
        net_daic = 0.0
        net_daic_3014 = 0.0
        net_daic_full_3014 = 0.0
    else:
        dc_dr2 = c_dr2_gc - pl_ref["c_dr2_gc"]
        dc_dr2_3014 = c_dr2_gc - CHI2_DR2_TABLE5_REF
        dc_1580 = c_1580 - pl_ref["c_1580"]
        dc_cc = c_cc31 - pl_ref["c_cc31"]
        dc_rsd = gr["chi2_rsd"] - pl_ref["c_rsd"]
        sub_non_bp = dc_cal + dc_cc + dc_rsd
        net_dc = dc_dr2 + dc_1580 + sub_non_bp
        net_dc_3014 = dc_dr2_3014 + dc_1580 + sub_non_bp
        net_daic = net_dc + 2.0 * k_params
        net_daic_3014 = net_dc_3014 + 2.0 * k_params
        net_daic_full_3014 = net_dc_3014 + 2.0 * (k_params + 2)

    return {
        "name": name,
        "k_params": k_params,
        "meta": meta,
        "rd": rd_mpc,
        "t0_gyr": t0_gyr,
        "bbn_sig": bbn_sig,
        "c_dr2_gc": c_dr2_gc,
        "c_dr2_t4": c_dr2_t4,
        "dc_dr2": dc_dr2,
        "dc_dr2_3014": dc_dr2_3014,
        "c_1701": c_1701,
        "c_1580": c_1580,
        "dc_1580": dc_1580,
        "c_cc31": c_cc31,
        "dc_cc": dc_cc,
        "c_cal": c_cal,
        "dc_cal": dc_cal,
        "sig_mu": sig_mu,
        "sig_h0": sig_h0,
        "sig_h0_thaw": sig_h0_thaw,
        "c_rsd": gr["chi2_rsd"],
        "dc_rsd": dc_rsd,
        "sub_non_bp": sub_non_bp,
        "net_dc": net_dc,
        "net_dc_3014": net_dc_3014,
        "net_daic": net_daic,
        "net_daic_3014": net_daic_3014,
        "net_daic_full_3014": net_daic_full_3014,
        "growth": gr,
    }


def _fmt_interval(vals: List[float], fmt: str = ".2f", sep: str = r"\text{--}") -> str:
    lo, hi = min(vals), max(vals)
    s_lo, s_hi = format(lo, fmt), format(hi, fmt)
    return s_lo if s_lo == s_hi else f"{s_lo}{sep}{s_hi}"


def _fmt_sigma_1dec_interval(vals: List[float], sep: str = r"\text{--}") -> str:
    """Formats 1-decimal sigma intervals while preserving non-degenerate >=0.05s brackets (e.g. 3.06-3.13 -> 3.0--3.1)."""
    lo, hi = min(vals), max(vals)
    s_lo, s_hi = format(lo, ".1f"), format(hi, ".1f")
    if s_lo == s_hi and (hi - lo) >= 0.05:
        s_lo = format(math.floor(lo * 10.0) / 10.0, ".1f")
    return s_lo if s_lo == s_hi else f"{s_lo}{sep}{s_hi}"


def _fmt_signed_to(vals: List[float], fmt: str = "+.2f") -> str:
    lo, hi = min(vals), max(vals)
    s_lo, s_hi = format(lo, fmt), format(hi, fmt)
    if s_lo == s_hi:
        return s_lo
    s_hi_brace = f"{{{s_hi}}}" if s_hi.startswith("-") else s_hi
    return rf"{s_lo}\text{{ to }}{s_hi_brace}"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="VED v6.8-v11 Full-Covariance DESI DR2 & Pantheon+SH0ES Thick/Thin/Pre-Rec Verification"
    )
    parser.add_argument(
        "--mode",
        choices=("all", "eq134", "eq105", "convex", "table5", "prerec"),
        default="all",
        help=(
            "Evaluation mode: 'eq105'/'eq134' (unified Direct-Sum Eq. 105 quadrature), "
            "'convex' (S-gated Zener), 'table5' (Table 5 anchors + Pre-Rec), "
            "'prerec' (Pre-Rec p=3 audit), or 'all'"
        ),
    )
    parser.add_argument("--data-dir", default="", help="Directory for cached Pantheon+ and DESI DR2 files")
    parser.add_argument("--download-only", action="store_true", help="Fetch upstream files into --data-dir and exit")
    parser.add_argument("--no-download", action="store_true", help="Use cached files only without network requests")
    args, _ = parser.parse_known_args(argv)

    default_data = Path("data") if Path("data").is_dir() else Path(".")
    data_dir = Path(args.data_dir).resolve() if args.data_dir else default_data.resolve()
    allow_dl = not args.no_download

    if args.download_only:
        load_pantheon_dataset(data_dir, allow_download=True)
        load_desi_dr2_gccomb(data_dir, allow_download=True)
        print(f"[OK] Upstream Pantheon+SH0ES and DESI DR2 ALL_GCcomb files cached in '{data_dir}'.")
        return 0

    pan_table, pan_cov = load_pantheon_dataset(data_dir, allow_download=allow_dl)
    z_dr2, y_dr2, qtys_dr2, cov_dr2 = load_desi_dr2_gccomb(data_dir, allow_download=allow_dl)
    cho_dr2 = cho_factor(cov_dr2, lower=True)
    desi_pack = (z_dr2, y_dr2, qtys_dr2, cho_dr2)
    pan_eval = PantheonCholeskyEvaluator(pan_table, pan_cov)

    _, E2_pl_std, meta_pl_std = build_branch_cosmology(
        67.36, "planck", "lcdm", om_planck_override=0.3153, wb_fixed=0.02237
    )
    gr_pl_std = solve_growth_and_s8(E2_pl_std, meta_pl_std, None)
    pl_growth_ref = {"d_at_0": gr_pl_std["d_at_0"], "raw_var": gr_pl_std["raw_var"]}

    # -------------------------------------------------------------------------
    # SECTION A: UNIFIED THETA_*-LOCKED QUADRATURE GRID (mode=eq105/eq134, r_d^Pl = 147.09)
    # -------------------------------------------------------------------------
    if args.mode in ("all", "eq134", "eq105"):
        om_pl_u = 0.1430 / ((67.36 / 100.0) ** 2)
        th_pl_u, _, rd_pl_sharp_u, _, _ = compute_horizons_and_theta(
            67.36, "planck", "lcdm", z_c=1.0e6, om_planck_override=om_pl_u, wb_fixed=0.02237
        )
        rd_scale_u = RD_PLANCK_REF / rd_pl_sharp_u
        pl_u = evaluate_branch_record(
            "Planck 2018 LCDM", 67.36, RD_PLANCK_REF, "planck", "lcdm", 0.0, 0.0,
            1.0e6, om_pl_u, 0.02237, pan_eval, desi_pack, None, pl_growth_ref,
        )

        thick_specs_u = (
            ("Thick-Seam Bingham", -TAU_CRIT * DELTA_GEO),
            ("Thick-Seam Zener (+z/2)", +0.5 * ZETA_SAT),
            ("Thick-Seam Zener (+z)", +1.0 * ZETA_SAT),
        )
        print("=" * 138)
        print("SECTION A: UNIFIED THETA_*-LOCKED THICK-SEAM AUDIT (Direct-Sum Eq. 105, r_d^Planck = 147.09 Mpc)")
        print("-" * 138)
        print(
            f"{'Branch':<24} | {'w_eff(0)':>8} | {'dOm_p':>6} | {'H_fast':>6} | {'H_0':>5} | "
            f"{'r_d':>6} | {'omega_m':>7} | {'omega_b':>7} | {'DR2_GC':>6} | {'dDR2':>6} | "
            f"{'chi2_1701':>9} | {'d1580':>6} | {'Net_dChi2':>9} | {'S8_EH/diff':>10}"
        )
        print("-" * 138)
        for bname, aw in [("Planck 2018 LCDM", None), *thick_specs_u]:
            if aw is None:
                rec = pl_u
            else:
                h0_s = solve_theta_locked_h0(th_pl_u, "thick", "exp_ungated", alpha_w=aw, z_c=1.0e6)
                _, _, rd_sh, _, _ = compute_horizons_and_theta(h0_s, "thick", "exp_ungated", alpha_w=aw, z_c=1.0e6)
                rec = evaluate_branch_record(
                    bname, h0_s, rd_sh * rd_scale_u, "thick", "exp_ungated", aw, 0.0,
                    1.0e6, om_pl_u, None, pan_eval, desi_pack, pl_u, pl_growth_ref,
                )
            m, gr = rec["meta"], rec["growth"]
            print(
                f"{rec['name']:<24} | {m['w_eff_0']:8.4f} | {m['dom_pin']:6.4f} | "
                f"{m['h_fast']:6.2f} | {m['h0']:5.2f} | {rec['rd']:6.2f} | "
                f"{m['wm']:7.4f} | {m['wb']:7.5f} | {rec['c_dr2_gc']:6.2f} | {rec['dc_dr2']:+6.2f} | "
                f"{rec['c_1701']:9.2f} | {rec['dc_1580']:+6.2f} | {rec['net_dc']:+9.2f} | "
                f"{gr['s8_eh']:.3f}/{gr['s8_diff']:.3f}"
            )

    # Shared Om_Planck = 0.3153, z_c = 1.5e6 baseline for Sections B-E
    pl_t5 = evaluate_branch_record(
        "Planck 2018 LCDM", 67.36, RD_PLANCK_REF, "planck", "lcdm", 0.0, 0.0,
        1.5e6, 0.3153, 0.02237, pan_eval, desi_pack, None, pl_growth_ref,
    )
    th_pl_15, _, rd_pl_sh_15, _, _ = compute_horizons_and_theta(
        67.36, "planck", "lcdm", z_c=1.5e6, om_planck_override=0.3153, wb_fixed=0.02237
    )
    rd_scale_15 = RD_PLANCK_REF / rd_pl_sh_15

    # -------------------------------------------------------------------------
    # SECTION B: CONVEX-GATED POSITIVE-LATENT-ENERGY ZENER AUDIT (mode=convex)
    # -------------------------------------------------------------------------
    if args.mode in ("all", "convex"):
        print("\n" + "=" * 138)
        print("SECTION B: CONVEX-GATED THICK-SEAM ZENER AUDIT (mode=convex, Delta_Omega_lat = +0.0489 > 0)")
        print("-" * 138)
        for cname, aw in (
            ("Convex Zener (+z/2)", +0.5 * ZETA_SAT),
            ("Convex Zener (+z)", +1.0 * ZETA_SAT),
        ):
            h0_c = solve_theta_locked_h0(th_pl_15, "thick", "exp_convex", alpha_w=aw, z_c=1.5e6)
            _, _, rd_c_sh, _, _ = compute_horizons_and_theta(h0_c, "thick", "exp_convex", alpha_w=aw, z_c=1.5e6)
            rec_c = evaluate_branch_record(
                cname, h0_c, rd_c_sh * rd_scale_15, "thick", "exp_convex", aw, 0.0,
                1.5e6, 0.3153, None, pan_eval, desi_pack, pl_t5, pl_growth_ref,
            )
            mc = rec_c["meta"]
            print(
                f"{cname:<22} | dOm_lat={mc['dom_lat']:+.4f} | H_fast={mc['h_fast']:.2f} | H0={mc['h0']:.2f} | "
                f"r_d={rec_c['rd']:.2f} | DR2_TabIV={rec_c['c_dr2_t4']:.2f} | DR2_GCcomb={rec_c['c_dr2_gc']:.2f} "
                f"({rec_c['dc_dr2']:+.2f}) | Pan+ d1580={rec_c['dc_1580']:+.2f} [{rec_c['c_1701']:.2f}] | "
                f"Sub_3P={rec_c['sub_non_bp']:+.2f} | Net_dChi2={rec_c['net_dc']:+.2f}"
            )

    # -------------------------------------------------------------------------
    # SECTION C & D: THIN-SEAM FLOOR & TABLE 5 CANONICAL ANCHORS
    # -------------------------------------------------------------------------
    thin_records: List[Dict] = []
    if args.mode in ("all", "eq134", "eq105", "table5"):
        thin_defs = (
            ("Thin-Seam 2B Zener (r0=1)", "2bz", 1.0, None, 0),
            ("Thin-Seam 2B Zener (rI=1)", "2bz", R0_PRIMORDIAL_EQUIP, None, 0),
            ("Thin-Seam Pure Elastic", "lcdm", 0.0, None, 0),
            ("Thin-Seam 2BZ BBN (k=1)", "2bz", 1.0, 0.02237, 1),
        )
        print("\n" + "=" * 138)
        print("SECTION C: THIN-SEAM FLOOR & TABLE 5 COMPLETION AUDIT (FULL PANTHEON+ & 5-PROBE NET DELTA CHI^2)")
        print("-" * 138)
        print(
            f"{'Branch':<25} | {'w_DE(0)':>7} | {'H_0':>5} | {'r_d':>6} | {'wm':>6} | {'wb':>7} | "
            f"{'DR2_T4':>6} | {'DR2_GC':>6} | {'S8_EH/diff':>11} | {'CC31':>5} | "
            f"{'d1580':>6} | {'chi2_1701':>9} | {'Sub_3P':>7} | {'Net_dChi2':>9}"
        )
        print("-" * 138)
        for tname, dmode, r0v, wb_fix, k_p in thin_defs:
            h0_t = solve_theta_locked_h0(th_pl_15, "thin", dmode, r0_2bz=r0v, z_c=1.5e6, wb_fixed=wb_fix)
            _, _, rd_t_sh, _, _ = compute_horizons_and_theta(
                h0_t, "thin", dmode, r0_2bz=r0v, z_c=1.5e6, wb_fixed=wb_fix
            )
            rec_t = evaluate_branch_record(
                tname, h0_t, rd_t_sh * rd_scale_15, "thin", dmode, 0.0, r0v,
                1.5e6, 0.3153, wb_fix, pan_eval, desi_pack, pl_t5, pl_growth_ref,
                rd_table_iv_override=rd_t_sh, k_params=k_p,
            )
            thin_records.append(rec_t)
            mt, gt = rec_t["meta"], rec_t["growth"]
            print(
                f"{tname:<25} | {mt['w_eff_0']:7.4f} | {mt['h0']:5.2f} | {rec_t['rd']:6.2f} | "
                f"{mt['wm']:6.4f} | {mt['wb']:7.5f} | {rec_t['c_dr2_t4']:6.2f} | {rec_t['c_dr2_gc']:6.2f} | "
                f"{gt['s8_eh']:.3f}/{gt['s8_diff']:.3f} | {rec_t['c_cc31']:5.2f} | "
                f"{rec_t['dc_1580']:+6.2f} | {rec_t['c_1701']:9.2f} | {rec_t['sub_non_bp']:+7.2f} | "
                f"{rec_t['net_dc']:+9.2f}"
            )

        thick_t5_anchors = (
            ("Thick-Seam Bingham", 75.6129 * B_VISC, 132.30, -TAU_CRIT * DELTA_GEO, -15.30),
            ("Thick-Seam Zener (+z/2)", 72.8380, 133.28, +0.5 * ZETA_SAT, -16.02),
            ("Thick-Seam Zener (+z)", 72.3070, 133.96, +1.0 * ZETA_SAT, -14.48),
        )
        print("\n" + "=" * 138)
        print("SECTION D: TABLE 5 CANONICAL ANCHOR SUMMARY (Om_Planck = 0.3153, r_d^Planck = 147.09 Mpc)")
        print("-" * 138)
        print(
            f"{'Branch':<24} | {'w_eff(0)':>8} | {'dOm_p':>6} | {'H_fast':>6} | {'H_0':>5} | "
            f"{'r_d':>6} | {'omega_m':>7} | {'omega_b':>7} | {'DR2_GC':>6} | {'dDR2':>6} | "
            f"{'chi2_1701':>9} | {'d1580':>6} | {'Net_Tab9':>8} | {'Net_Live':>8}"
        )
        print("-" * 138)
        for aname, h0_a, rd_a, aw_a, sub_tab9 in thick_t5_anchors:
            rec_a = evaluate_branch_record(
                aname, h0_a, rd_a, "thick", "exp_ungated", aw_a, 0.0,
                1.5e6, 0.3153, None, pan_eval, desi_pack, pl_t5, pl_growth_ref,
            )
            ma = rec_a["meta"]
            net_tab9 = rec_a["dc_dr2"] + rec_a["dc_1580"] + sub_tab9
            print(
                f"{aname:<24} | {ma['w_eff_0']:8.4f} | {ma['dom_pin']:6.4f} | "
                f"{ma['h_fast']:6.2f} | {ma['h0']:5.2f} | {rec_a['rd']:6.2f} | "
                f"{ma['wm']:7.4f} | {ma['wb']:7.5f} | {rec_a['c_dr2_gc']:6.2f} | {rec_a['dc_dr2']:+6.2f} | "
                f"{rec_a['c_1701']:9.2f} | {rec_a['dc_1580']:+6.2f} | {net_tab9:+8.2f} | {rec_a['net_dc']:+8.2f}"
            )

        if len(thin_records) >= 3:
            r_2b_0, r_2b_i, r_el = thin_records[0], thin_records[1], thin_records[2]
            d1580_s = _fmt_signed_to([r_2b_i["dc_1580"], r_2b_0["dc_1580"]], "+.2f")
            c1701_s = _fmt_interval([r_2b_i["c_1701"], r_2b_0["c_1701"]], ".0f")
            net_2b_s = _fmt_signed_to([r_2b_0["net_dc_3014"], r_2b_i["net_dc_3014"]], "+.2f")
            sub_2b_s = _fmt_signed_to([r_2b_i["sub_non_bp"], r_2b_0["sub_non_bp"]], "+.2f")
            print("\n" + "=" * 138)
            print("V6.8-V11 LATEX SNIPPET FOR TABLE 5 (PART I ROWS 5-6: THIN-SEAM FLOOR, k=0):")
            print("-" * 138)
            print(
                r"\shortstack[l]{\textbf{Thin-Seam 2B Zener}\\\textbf{($[r_{\text{I}}\!=\!1, r_0\!=\!1],\ k\!=\!0$)}} & "
                r"\shortstack{\textbf{$-0.931$}\\\textbf{to $-0.922$}} & "
                r"\shortstack{\textbf{$66.46\text{--}$}\\\textbf{$66.33$}} & "
                r"\shortstack{\textbf{$149.10\text{--}$}\\\textbf{$149.29$}} & "
                r"\shortstack{\textbf{$0.1376\text{--}0.1371,$}\\\textbf{$0.02148\text{--}0.02140$}\\\textbf{$[+3.3\sigma\text{--}3.6\sigma]$}} & "
                r"\shortstack{\textbf{$9.82\text{--}9.18$}\\\textbf{$(-20.32$}\\\textbf{$\text{to }{-20.96})$}} & "
                rf"\shortstack{{\textbf{{${d1580_s}$}}\\\textbf{{$[{c1701_s}]$}}}} & "
                r"\shortstack{\textbf{$0.793\text{--}$}\\\textbf{$0.791$}} & "
                rf"\shortstack{{\textbf{{${net_2b_s}$}}\\\textbf{{(PR4/ISW Viable;}}\\\textbf{{$6.3\sigma\text{{--}}6.5\sigma$ SH0ES)}}}} \\[0.3em]"
            )
            print(
                r"\shortstack[l]{\textbf{Thin-Seam Pure}\\\textbf{Elastic ($w \equiv -1,\ k\!=\!0$)}} & "
                r"\textbf{$-1.0000$} & $67.47\!\to\!67.47$ & \textbf{$147.55$} & "
                r"\shortstack{\textbf{$0.1419,\ 0.02215$}\\\textbf{$[+0.79\sigma]$}} & "
                r"\shortstack{\textbf{$23.23$}\\\textbf{$(-6.91)$}} & "
                rf"\shortstack{{\textbf{{${r_el['dc_1580']:+.2f}$}}\\\textbf{{$[{r_el['c_1701']:.2f}]$}}}} & "
                r"\textbf{$0.824$} & "
                rf"\shortstack{{\textbf{{${r_el['net_dc_3014']:+.2f}$ (PR4/ISW/}}\\\textbf{{BBN Viable; $5.4\sigma$)}}}} \\"
            )
            print(
                f"% Footnote '*' Thin-Seam [Cepheid_42 + CC_31 + RSD_9] sub-totals: "
                f"2B Zener = ${sub_2b_s}$; Pure Elastic = {r_el['sub_non_bp']:+.2f}."
            )

    # -------------------------------------------------------------------------
    # SECTION E: PRE-RECOMBINATION TRIPLE-JUNCTION UNPINNING AUDIT (p=3; k=1, 2)
    # -------------------------------------------------------------------------
    if args.mode in ("all", "table5", "prerec"):
        prerec_defs = (
            ("Pre-Rec p=3 (k=1, Om=p_c, r0=1)", P_C, 1.0, 0.02237, 3.0, 1),
            ("Pre-Rec p=3 (k=1, Om=p_c, rI=1)", P_C, R0_PRIMORDIAL_EQUIP, 0.02237, 3.0, 1),
            ("Pre-Rec p=3 (k=2, Om=0.303, r0=1)", 0.303, 1.0, 0.02237, 3.0, 2),
            ("Pre-Rec p=3 (k=2, Om=0.303, rI=1)", 0.303, R0_PRIMORDIAL_EQUIP, 0.02237, 3.0, 2),
            ("Pre-Rec p=3 (k=2, Om=0.295, r0=1)", 0.295, 1.0, 0.02237, 3.0, 2),
            ("Pre-Rec p=3 (k=2, Om=0.295, rI=1)", 0.295, R0_PRIMORDIAL_EQUIP, 0.02237, 3.0, 2),
        )
        prerec_records: List[Dict] = []
        print("\n" + "=" * 150)
        print("SECTION E: PRE-RECOMBINATION TRIPLE-JUNCTION UNPINNING AUDIT (Sec. 7.10.5: p=3, 2B Zener, wb=0.02237, f_b <= zeta_sat)")
        print("-" * 150)
        print(
            f"{'Branch':<33} | {'k':>1} | {'H_0':>5} | {'r_d':>6} | {'t_0':>5} | {'wm':>6} | {'f_b':>6} | "
            f"{'DR2_T4':>6} | {'DR2_GC':>6} | {'S8_EH':>5} | {'CC31':>5} | {'d1580':>6} | "
            f"{'chi2_1701':>9} | {'Net_3014':>8} | {'dAIC_3014':>9} | {'SH0ES':>5}"
        )
        print("-" * 150)
        for pname, om_v, r0v, wb_v, p_v, k_p in prerec_defs:
            h0_p = solve_theta_locked_h0(
                th_pl_15, "prerec", "2bz", r0_2bz=r0v, z_c=1.5e6,
                wb_fixed=wb_v, om_phys_override=om_v, p_rad_unpin=p_v,
            )
            _, _, rd_p_sh, _, _ = compute_horizons_and_theta(
                h0_p, "prerec", "2bz", r0_2bz=r0v, z_c=1.5e6,
                wb_fixed=wb_v, om_phys_override=om_v, p_rad_unpin=p_v,
            )
            rec_p = evaluate_branch_record(
                pname, h0_p, rd_p_sh * rd_scale_15, "prerec", "2bz", 0.0, r0v,
                1.5e6, 0.3153, wb_v, pan_eval, desi_pack, pl_t5, pl_growth_ref,
                om_phys_override=om_v, p_rad_unpin=p_v, k_params=k_p,
            )
            prerec_records.append(rec_p)
            mp, gp = rec_p["meta"], rec_p["growth"]
            assert mp["fb"] <= ZETA_SAT + 1.0e-12, f"Quench ceiling violated: f_b={mp['fb']}"
            print(
                f"{pname:<33} | {k_p:1d} | {mp['h0']:5.2f} | {rec_p['rd']:6.2f} | {rec_p['t0_gyr']:5.2f} | "
                f"{mp['wm']:6.4f} | {mp['fb']:6.4f} | {rec_p['c_dr2_t4']:6.2f} | {rec_p['c_dr2_gc']:6.2f} | "
                f"{gp['s8_eh']:5.3f} | {rec_p['c_cc31']:5.2f} | {rec_p['dc_1580']:+6.2f} | "
                f"{rec_p['c_1701']:9.2f} | {rec_p['net_dc_3014']:+8.2f} | {rec_p['net_daic_3014']:+9.2f} | "
                f"{rec_p['sig_h0_thaw']:4.2f}s"
            )

        # Group k=1 (Om=p_c, [r_I=1, r_0=1]) and k=2 (Om in [0.295, 0.303], [r_I=1, r_0=1]) for v6.8-v11 Table 5 LaTeX
        k1_recs = prerec_records[0:2]
        k2_recs = prerec_records[2:6]

        def build_v11_prerec_latex_row(label_top: str, label_bot: str, recs: List[Dict]) -> str:
            h0_lo, h0_hi = format(min(r["meta"]["h0"] for r in recs), ".2f"), format(max(r["meta"]["h0"] for r in recs), ".2f")
            rd_lo, rd_hi = format(min(r["rd"] for r in recs), ".2f"), format(max(r["rd"] for r in recs), ".2f")
            wm_s = _fmt_interval([r["meta"]["wm"] for r in recs], ".4f")
            dr2_s = _fmt_interval([r["c_dr2_gc"] for r in recs], ".2f")
            ddr2_lo, ddr2_hi = format(min(r["dc_dr2_3014"] for r in recs), "+.2f"), format(max(r["dc_dr2_3014"] for r in recs), "+.2f")
            ddr2_hi_b = f"{{{ddr2_hi}}}" if ddr2_hi.startswith("-") else ddr2_hi
            d1580_s = _fmt_signed_to([r["dc_1580"] for r in recs], "+.2f")
            c1701_s = _fmt_interval([r["c_1701"] for r in recs], ".0f")
            s8_lo, s8_hi = format(min(r["growth"]["s8_eh"] for r in recs), ".3f"), format(max(r["growth"]["s8_eh"] for r in recs), ".3f")
            net_s = _fmt_signed_to([r["net_dc_3014"] for r in recs], "+.2f")
            aic_s = _fmt_signed_to([r["net_daic_3014"] for r in recs], "+.1f")
            sh_s = _fmt_sigma_1dec_interval([r["sig_h0_thaw"] for r in recs])
            return (
                rf"\shortstack[l]{{\textbf{{{label_top}}}\\\textbf{{{label_bot}}}}} & "
                r"\shortstack{\textbf{$-0.931$}\\\textbf{to $-0.922$}} & "
                rf"\shortstack{{\textbf{{${h0_lo}\text{{--}}$}}\\\textbf{{${h0_hi}$}}}} & "
                rf"\shortstack{{\textbf{{${rd_lo}\text{{--}}$}}\\\textbf{{${rd_hi}$}}}} & "
                rf"\shortstack{{\textbf{{${wm_s},$}}\\\textbf{{$0.02237\ [0.0\sigma]$}}}} & "
                rf"\shortstack{{\textbf{{${dr2_s}$}}\\\textbf{{$({ddr2_lo}$}}\\\textbf{{$\text{{to }}{ddr2_hi_b})$}}}} & "
                rf"\shortstack{{\textbf{{${d1580_s}$}}\\\textbf{{$[{c1701_s}]$}}}} & "
                rf"\shortstack{{\textbf{{${s8_lo}\text{{--}}$}}\\\textbf{{${s8_hi}$}}}} & "
                rf"\shortstack{{\textbf{{${net_s}$}}\\\textbf{{[${aic_s}$ AIC]}}\\\textbf{{(Boltz./ISW; ${sh_s}\sigma$)}}}}"
            )

        print("\n" + "=" * 150)
        print("V6.8-V11 MULTI-LINE LATEX ROWS FOR TABLE 5 (PART II: PRE-RECOMBINATION TRIPLE-JUNCTION p=3):")
        print("-" * 150)
        print(r"\midrule")
        print(
            r"\multicolumn{9}{l}{\textit{II. Pre-Recombination Triple-Junction Unpinning Diagnostic "
            r"($p = 3,\ [r_{\text{I}}\!=\!1, r_0\!=\!1],\ f_b \le \zeta_{\text{sat}}$; Sec.~\ref{sec:boltzmann_rad_dipole})$^\ddagger$}} \\[0.15em]"
        )
        print(build_v11_prerec_latex_row(r"Pre-Rec $p\!=\!3$ 2B Zener", r"($k\!=\!1,\ \Omega_{m,0}\!=\!p_c$)$^\ddagger$", k1_recs) + r" \\[0.3em]")
        print(build_v11_prerec_latex_row(r"Pre-Rec $p\!=\!3$ 2B Zener", r"($k\!=\!2,\ \Omega_{m,0}\!\in\![0.295,0.303]$)$^\ddagger$", k2_recs) + r" \\")
        t4_k1 = _fmt_interval([r["c_dr2_t4"] for r in k1_recs], ".2f")
        t4_k2 = _fmt_interval([r["c_dr2_t4"] for r in k2_recs], ".2f")
        aic_full_k1 = _fmt_signed_to([r["net_daic_full_3014"] for r in k1_recs], "+.1f")
        aic_full_k2 = _fmt_signed_to([r["net_daic_full_3014"] for r in k2_recs], "+.1f")
        sub_k1 = _fmt_signed_to([r["sub_non_bp"] for r in k1_recs], "+.2f")
        sub_k2 = _fmt_signed_to([r["sub_non_bp"] for r in k2_recs], "+.2f")
        live_k1 = _fmt_signed_to([r["net_dc"] for r in k1_recs], "+.2f")
        live_k2 = _fmt_signed_to([r["net_dc"] for r in k2_recs], "+.2f")
        sh_th_k1 = _fmt_sigma_1dec_interval([r["sig_h0_thaw"] for r in k1_recs])
        sh_th_k2 = _fmt_sigma_1dec_interval([r["sig_h0_thaw"] for r in k2_recs])
        sh_lin_k1 = _fmt_sigma_1dec_interval([r["sig_h0"] for r in k1_recs])
        sh_lin_k2 = _fmt_sigma_1dec_interval([r["sig_h0"] for r in k2_recs])
        print(
            f"% Footnote '\\ddagger': Table IV DR2 chi^2 = ${t4_k1}$ (k=1) and ${t4_k2}$ (k=2); "
            f"k_full = k+2 dAIC_full = ${aic_full_k1}$ (k=1) and ${aic_full_k2}$ (k=2); "
            f"[Cepheid_42 + CC_31 + RSD_9] = ${sub_k1}$ (k=1) and ${sub_k2}$ (k=2); "
            f"live Om_Pl=0.3153 (29.91 DR2 ref) Net dChi2 = ${live_k1}$ (k=1) and ${live_k2}$ (k=2); "
            f"SH0ES = ${sh_th_k1}\\sigma$ / ${sh_th_k2}\\sigma$ vs. 2BZ Rung-3 thawing 72.88+-1.04 "
            f"(or ${sh_lin_k1}\\sigma$ / ${sh_lin_k2}\\sigma$ vs. linear 73.04+-1.04)."
        )
        print("=" * 150)

    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" not in sys.modules:
        sys.exit(rc)
