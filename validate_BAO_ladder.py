#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import expit

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v11): CROSS-EPOCH BAO & DESI DR2 BRANCH AUDIT
# Canonical Module: ved_sec7_10_bao_cross_epoch_dr2_audit.py
#
# Synchronized with main_updated_v6_8-v11.tex:
#   - Sec. 7.10.1 (Eq. 97), Sec. 7.10.3 & Table 4 (tab:bao_consensus):
#     16-Point Cross-Epoch Gold+DESI DR1 Compilation (0.106 <= z <= 2.330) on
#     the Static Thick-Seam Bingham Benchmark (H_fast = 75.61 -> H_local =
#     73.61 km/s/Mpc, r_d = 132.30 Mpc, k = 0):
#       * Reproduces all 16 row predictions and sigma-deviations verbatim.
#       * Reports both rounded-table precision (diag 37.31, corr 48.95 ~ 49.0,
#         Delta_chi^2 = +27.69 vs. Planck 21.26 ~ 21.3) and unrounded precision
#         (diag 37.41, corr 49.08, Delta_chi^2 = +27.82).
#   - Sec. 7.10.3, Sec. 7.10.4-7.10.5, Table 5 (tab:zener_branch) & Table 9
#     (tab:global_stats): Non-Overlapping 13-Bin Official DESI DR2 Table IV
#     Block-Covariance Audit Across All Tier II Rheological Branches:
#       * Planck 2018 LCDM (k = 0, r_d = 147.09 Mpc): chi^2 = 31.98 ~ 32.0
#         (32.02 w/ 64-node FD massive-nu; 30.14 on 8-dec ALL_GCcomb).
#       * Static Thick-Seam Bingham (k = 0, r_d = 132.30 Mpc): QSO z=1.484
#         chi^2 = 0.00, Lya z=2.330 chi^2 = 0.66, total chi^2 = 92.56 ~ 92.6
#         (Delta_chi^2 = +60.59; 86.55 / +56.41 on ALL_GCcomb).
#       * Thick-Seam Zener +zeta_sat (k = 0, r_d = 133.96-133.98 Mpc): lowers
#         16-pt Gold+DR1 corr chi^2 to 13.7 and DR2 Table IV chi^2 to 19.62
#         convex-gated (18.42 on ALL_GCcomb).
#       * Thin-Seam 2B Zener [r_I=1, r_0=1] (k = 0, chi_g === 0, r_d = 149.10
#         to 149.29 Mpc): DR2 Table IV chi^2 = 10.13-9.47 (9.82-9.18 GCcomb).
#       * Thin-Seam Pure Elastic w = -1 (k = 0, r_d = 147.55 Mpc): DR2 Table IV
#         chi^2 = 24.73 (23.23 on ALL_GCcomb).
#       * Pre-Rec p = 3 Triple-Junction Unpinning (k = 1, r_d = 142.23-142.31):
#         DR2 Table IV chi^2 = 9.37-9.93 (9.08-9.62 on ALL_GCcomb).
# =============================================================================

# --- 1. BAO DATASETS: 16-PT GOLD+DR1 (TABLE 4) & 13-BIN OFFICIAL DESI DR2 ---
BAO_DATA_16 = [
    # I. Post-Jamming Viscoelastic Regime (z < z_trans = 0.641)
    ("6dFGS",          0.106, "rd_DV",     0.336,   0.015,     0.323),
    ("SDSS MGS",       0.150, "DV_rd",     4.465,   0.168,     4.317),
    ("BOSS DR12",      0.380, "DM_rd",    10.23,    0.17,     10.43),
    ("BOSS DR12",      0.380, "H_rd",  12000.0,   354.0,   12189.0),
    ("BOSS DR12",      0.510, "DM_rd",    13.36,    0.20,     13.50),
    ("BOSS DR12",      0.510, "H_rd",  13433.0,   340.0,   13183.0),
    ("BOSS DR12",      0.610, "DM_rd",    15.61,    0.25,     15.71),
    ("BOSS DR12",      0.610, "H_rd",  14379.0,   310.0,   14014.0),
    # II. Pre-Jamming Superfluid Regime (z > z_trans = 0.641, DESI DR1)
    ("DESI LRG2",      0.706, "DM_rd",    16.85,    0.32,     17.86),
    ("DESI LRG2",      0.706, "DH_rd",    20.08,    0.60,     20.00),
    ("DESI LRG3+ELG1", 0.930, "DM_rd",    21.71,    0.28,     22.05),
    ("DESI LRG3+ELG1", 0.930, "DH_rd",    17.88,    0.35,     17.53),
    ("DESI ELG2",      1.317, "DM_rd",    27.79,    0.69,     28.10),
    ("DESI ELG2",      1.317, "DH_rd",    13.82,    0.42,     14.03),
    ("DESI Lya",       2.330, "DM_rd",    39.71,    0.94,     39.20),
    ("DESI Lya",       2.330, "DH_rd",     8.52,    0.17,      8.58),
]

# Official 13-Bin DESI DR2 Table IV Block-Covariance Release (Abdul-Karim et al. 2025)
DESI_DR2_ISO = ("DESI DR2 BGS", 0.295, 7.942, 0.075)  # DV / r_d
DESI_DR2_ANISO = [
    # (Tracer, z_eff, DM/rd, err_DM, DH/rd, err_DH, r_{DM,DH})
    ("DESI DR2 LRG1",      0.510, 13.588, 0.167, 21.863, 0.425, -0.459),
    ("DESI DR2 LRG2",      0.706, 17.351, 0.177, 19.455, 0.330, -0.404),
    ("DESI DR2 LRG3+ELG1", 0.934, 21.576, 0.152, 17.641, 0.193, -0.416),
    ("DESI DR2 ELG2",      1.321, 27.601, 0.318, 14.176, 0.221, -0.434),
    ("DESI DR2 QSO",       1.484, 30.512, 0.760, 12.817, 0.516, -0.500),
    ("DESI DR2 Lya",       2.330, 38.988, 0.531,  8.632, 0.101, -0.431),
]

# --- 2. PHYSICAL CONSTANTS & VED TOPOLOGICAL INVARIANTS ---
C_LIGHT = 299792.458
T_CMB = 2.7255
N_EFF = 3.046
OMEGA_R_PHYS = 4.1837e-5
OMEGA_GAMMA = OMEGA_R_PHYS / (1.0 + 0.22710731766 * N_EFF)

ALPHA_IR_INV = 137.035999                           # Frozen Thomson anchor (Eq. 38)
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
WB_PLANCK = 0.02237
RD_PLANCK = 147.09                                  # BAO Compton drag horizon [Mpc] (Eq. 97)
OR_0_PLANCK = OMEGA_R_PHYS / ((H0_PLANCK / 100.0) ** 2)

OM_EPOCH_I = 0.311608                               # Simple Cubic site percolation p_c (Eq. 12 / Eq. 61)
Z_TRANS_EXACT = (2.0 * (1.0 - OM_EPOCH_I) / OM_EPOCH_I) ** (1.0 / 3.0) - 1.0  # 0.640914 (Eq. 14)
Z_TRANS = 0.641                                     # Reference percolation midpoint (Sec. 8.3.1)
WIDTH = 0.082                                       # Jacobian transition width (Eq. 107)
Z_C = 1.5e6                                         # Post-BBN dielectric saturation benchmark (Eq. 99)
A_C = 1.0 / (1.0 + Z_C)
Z_STAR = 1089.90
A_STAR = 1.0 / (1.0 + Z_STAR)
Z_DRAG_FIXED = 1059.94
A_DRAG_FIXED = 1.0 / (1.0 + Z_DRAG_FIXED)

TAU_CRIT = 1.0 / (2.0 * np.pi)                      # Frenkel spinodal limit (Eq. 4)
SAFETY_MARGIN = 1.0 - 2.0 / ALPHA_IR_INV            # Radiative safety margin (Eqs. 38, 46)
ZETA_SAT = TAU_CRIT * SAFETY_MARGIN                 # 0.1568321 interfacial capacity (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0                        # 0.0522774 thick-seam pinned load (Eq. 76)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)                 # 0.9735105 viscous braking factor (Eq. 78)

Y_MAX = 0.418 / 2.0                                 # 0.2090 percolation compliance (Eq. 15)
DELTA_GEO = 0.225                                   # sin(theta_C) thick-seam ansatz (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)               # 0.177975 compliance shift (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)                   # 1.216508 Epoch I thick-seam ceiling (Eq. 71)
CHI_EARLY = G_EARLY - 1.0                           # 0.216508
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO            # 0.1074296 Bingham creep exponent (Eq. 26)

H_FAST_EXACT = 75.6129                              # CMB theta_*-locked ceiling (Eq. 73)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC               # 73.6100 km s^-1 Mpc^-1 (Eq. 79)
OM_PHYS_THEORY = OM_EPOCH_I / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270278 clustering matter (Eq. 75)
OM_EFF_THEORY = OM_PHYS_THEORY + DELTA_OMEGA                   # 0.322555 kinematic load (Eq. 77)
RD_VED_BINGHAM = 132.30                             # Simultaneous quadrature drag horizon (Eq. 97)
OMEGA_NU_BENCH = 0.00064

# 64-node Gauss-Laguerre Fermi-Dirac phase-space integral for sum(m_nu) = 0.06 eV
XS_LAG, WS_LAG = np.polynomial.laguerre.laggauss(64)
C_NU = 180.0 * 1.202056903159594 / (7.0 * (np.pi ** 4))
KB_TNU0_EV = 8.617333262e-5 * ((4.0 / 11.0) ** (1.0 / 3.0)) * T_CMB
Y0_NU = (0.06 / KB_TNU0_EV) * ((3.0 / N_EFF) ** 0.25)
OMEGA_NU_1 = (OMEGA_R_PHYS - OMEGA_GAMMA) / 3.0
OMEGA_NU_2 = 2.0 * OMEGA_NU_1
OMEGA_NU_0 = float(OMEGA_NU_1 * C_NU * Y0_NU)


def f_fd_norm(y):
    y_arr = np.atleast_1d(y)
    X, W = XS_LAG[None, :], WS_LAG[None, :]
    val = (8.0 / 7.0) * (15.0 / (np.pi ** 4)) * np.sum(
        W * (X ** 2) * np.sqrt((X ** 2) + (y_arr[:, None] ** 2)) / (1.0 + np.exp(-X)), axis=1
    )
    return float(val[0]) if np.ndim(y) == 0 else val


A_NU_TAB = np.concatenate([[0.0], np.geomspace(1.0e-8, 1.0, 1000)])
FD_A_SPL = CubicSpline(A_NU_TAB, f_fd_norm(Y0_NU * A_NU_TAB))


def make_jam_spline(z_tr):
    i_inf, _ = quad(lambda z: float(expit((z_tr - z) / WIDTH)) / (1.0 + z), 0.0, np.inf, epsrel=1.0e-13)
    z_sp = np.linspace(0.0, 35.0, 10000)
    s_sp = expit((z_tr - z_sp) / WIDTH)
    ig = s_sp / (1.0 + z_sp)
    cum = np.zeros_like(z_sp)
    cum[1:] = np.cumsum(0.5 * (ig[:-1] + ig[1:]) * np.diff(z_sp))
    return float(i_inf), CubicSpline(z_sp, cum)


_I_INF_REF, _I_SPL_REF = make_jam_spline(Z_TRANS)
_I_INF_EX, _I_SPL_EX = make_jam_spline(Z_TRANS_EXACT)

# Note: binary '*' kept inline / at line ends to prevent paste corruption into '-'
F_DE_INF = float(np.exp(-CREEP_COEFF * _I_INF_REF))
OR_0_VED = OMEGA_R_PHYS / ((H_LOCAL_EXACT / 100.0) ** 2)


def x_sat_ratio(z):
    return (OM_PHYS_THEORY * ((1.0 + z) ** 3) + OR_0_VED * ((1.0 + z) ** 4)) / (
        OR_0_VED * ((1.0 + Z_C) ** 4)
    )


S_AT_0 = float(expit(Z_TRANS / WIDTH))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
G_POL_0 = 1.0 + CHI_G_0 / np.sqrt(1.0 + (x_sat_ratio(0.0) ** 2))
C_I_VED = (1.0 - OM_EPOCH_I) / (1.0 - DELTA_OMEGA) - G_EARLY * OR_0_VED
OM_DE_0_VED = (
    1.0 - G_POL_0 * (OM_PHYS_THEORY + OR_0_VED) - DELTA_OMEGA * S_AT_0 - C_I_VED * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_VED = C_I_VED - OM_DE_0_VED * F_DE_INF


def h_lcdm_rel(z):
    """Standard flat LCDM background H(z) with total radiation OMEGA_R_PHYS (Table 4 & Sec. 7.10.3)."""
    return H0_PLANCK * float(np.sqrt(
        OM_PLANCK * ((1.0 + z) ** 3) + OR_0_PLANCK * ((1.0 + z) ** 4) + (1.0 - OM_PLANCK - OR_0_PLANCK)
    ))


def h_ved_thick_bingham_rel(z):
    """Direct-Sum Static Thick-Seam Bingham background H(z) (Eqs. 105-106, Table 4)."""
    s_val = float(expit((Z_TRANS - z) / WIDTH))
    chi_g = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
    gp = 1.0 + chi_g / np.sqrt(1.0 + (x_sat_ratio(z) ** 2))
    iz = _I_INF_REF if z >= 35.0 else float(_I_SPL_REF(z))
    fde = float(np.exp(-CREEP_COEFF * iz))
    e2 = (
        gp * (OM_PHYS_THEORY * ((1.0 + z) ** 3) + OR_0_VED * ((1.0 + z) ** 4))
        + DELTA_OMEGA * s_val * ((1.0 + z) ** 3)
        + OM_DE_0_VED * fde
        + DOM_LAT_VED * (1.0 - s_val)
    )
    return H_LOCAL_EXACT * float(np.sqrt(e2))


# --- 3. UNIFIED THETA_*-LOCKED 64-NODE FERMI-DIRAC MULTI-BRANCH BUILDER (TABLE 5) ---
def cs_over_c_a(a, wb_val):
    return 1.0 / np.sqrt(3.0 * (1.0 + (3.0 * wb_val / (4.0 * OMEGA_GAMMA)) * a))


def a4_mr_fd(a, wm_val):
    return (OMEGA_GAMMA + OMEGA_NU_2) + OMEGA_NU_1 * float(FD_A_SPL(a)) + (wm_val - OMEGA_NU_0) * a


def build_branch_a2H(
    h0,
    om0=OM_EPOCH_I,
    chi_mode="none",
    delta_om=0.0,
    de_mode="lambda",
    alpha_w=0.0,
    r0_2b=0.0,
    convex=False,
    z_tr=Z_TRANS,
    wb_ov=None,
):
    h = h0 / 100.0
    if chi_mode == "thick_seam":
        wm = OM_EPOCH_I * ((h / B_VISC) ** 2) / G_EARLY
        wb = ZETA_SAT * (wm - OMEGA_NU_0)
    else:
        wm = om0 * (h ** 2)
        wb = wb_ov if wb_ov is not None else ZETA_SAT * (wm - OMEGA_NU_BENCH)
    wcb = wm - OMEGA_NU_0
    i_inf, i_spl = (_I_INF_REF, _I_SPL_REF) if abs(z_tr - Z_TRANS) < 1.0e-9 else (_I_INF_EX, _I_SPL_EX)

    if de_mode == "lambda":
        fde_inf = 1.0
    elif de_mode == "single_exp":
        fde_inf = float(np.exp(3.0 * alpha_w * i_inf))
    elif de_mode == "two_branch":
        fde_inf = float((1.0 + r0_2b * np.exp(3.0 * ZETA_SAT * i_inf)) / (1.0 + r0_2b))
    else:
        raise ValueError(f"Unknown de_mode: {de_mode}")

    def fde_z(z):
        if de_mode == "lambda":
            return 1.0
        iz = i_inf if z >= 35.0 else float(i_spl(z))
        if de_mode == "single_exp":
            return float(np.exp(3.0 * alpha_w * iz))
        return float((1.0 + r0_2b * np.exp(3.0 * ZETA_SAT * iz)) / (1.0 + r0_2b))

    def gp_a(a):
        if a <= 0.0 or chi_mode == "none":
            return 1.0
        z = (1.0 / a) - 1.0
        sv = float(expit((z_tr - z) / WIDTH))
        a4m = OMEGA_R_PHYS + wcb * a
        if chi_mode == "thick_seam":
            cu = (DELTA_EFF * (1.0 - sv)) / (1.0 - DELTA_EFF * (1.0 - sv))
        else:
            fr = OMEGA_R_PHYS / a4m
            cu = CHI_EARLY * (fr ** 3) * (1.0 - sv)
        return float(1.0 + cu * (a ** 4) / np.sqrt((a ** 8) + ((a4m / OMEGA_R_PHYS) ** 2) * (A_C ** 8)))

    s0 = float(expit(z_tr / WIDTH))
    gp0 = gp_a(1.0)
    mr0 = a4_mr_fd(1.0, wm) / (h ** 2)
    or_rel0 = OMEGA_R_PHYS / (h ** 2)
    if chi_mode == "thick_seam":
        c_i = (1.0 - OM_EPOCH_I) / (1.0 - delta_om) - G_EARLY * or_rel0
        if convex:
            om_de0 = (1.0 - gp0 * mr0 - delta_om * s0 - c_i * (1.0 - s0)) / s0
            dom_lat = 0.0
        else:
            om_de0 = (1.0 - gp0 * mr0 - delta_om * s0 - c_i * (1.0 - s0)) / (1.0 - fde_inf * (1.0 - s0))
            dom_lat = c_i - om_de0 * fde_inf
    else:
        c_i = 0.0
        om_de0 = 1.0 - gp0 * mr0
        dom_lat = 0.0

    def a2H_fn(a):
        if a <= 0.0:
            return h0 * float(np.sqrt(or_rel0))
        z = (1.0 / a) - 1.0
        sv = float(expit((z_tr - z) / WIDTH))
        fde = fde_z(z)
        if chi_mode == "thick_seam" and convex:
            ovac = sv * om_de0 * fde + (1.0 - sv) * c_i
        elif chi_mode == "thick_seam":
            ovac = om_de0 * fde + dom_lat * (1.0 - sv)
        else:
            ovac = om_de0 * fde
        return h0 * float(np.sqrt(gp_a(a) * (a4_mr_fd(a, wm) / (h ** 2)) + delta_om * sv * a + ovac * (a ** 4)))

    return a2H_fn, float(wm), float(wb)


# --- 4. BAO OBSERVABLE & COVARIANCE EVALUATORS ---
def eval_kinematics(z, h_fn):
    hz = h_fn(z)
    dm, _ = quad(lambda zp: C_LIGHT / h_fn(zp), 0.0, z, epsrel=1.0e-10)
    dh = C_LIGHT / hz
    dv = (z * (dm ** 2) * dh) ** (1.0 / 3.0)
    return {"H": hz, "DM": dm, "DH": dh, "DV": dv}


def eval_observable(z, kind, h_fn, rd_val):
    kin = eval_kinematics(z, h_fn)
    if kind == "rd_DV":
        return rd_val / kin["DV"]
    if kind == "DV_rd":
        return kin["DV"] / rd_val
    if kind == "DM_rd":
        return kin["DM"] / rd_val
    if kind == "DH_rd":
        return kin["DH"] / rd_val
    if kind == "H_rd":
        return kin["H"] * rd_val
    raise ValueError(f"Unknown BAO observable type: {kind}")


def eval_16pt_correlated_chi2(z_vec, r_dm_dh=-0.40):
    """Applies r(DM/rd, DH/rd) = -0.40 (r(DM/rd, H*rd) = +0.40 on BOSS DR12) across 7 anisotropic pairs."""
    tot = (z_vec[0] ** 2) + (z_vec[1] ** 2)
    for i in range(2, 16, 2):
        r = -r_dm_dh if i < 8 else r_dm_dh
        u, v = z_vec[i], z_vec[i + 1]
        tot += (u ** 2 - 2.0 * r * u * v + v ** 2) / (1.0 - (r ** 2))
    return float(tot)


def eval_dr2_block_chi2(h_fn, rd_val):
    dv_bgs = eval_observable(DESI_DR2_ISO[1], "DV_rd", h_fn, rd_val)
    c2_tot = ((dv_bgs - DESI_DR2_ISO[2]) / DESI_DR2_ISO[3]) ** 2
    details = {}
    for name, zb, dm_o, dm_e, dh_o, dh_e, r_mh in DESI_DR2_ANISO:
        dm_th = eval_observable(zb, "DM_rd", h_fn, rd_val)
        dh_th = eval_observable(zb, "DH_rd", h_fn, rd_val)
        u, v = (dm_th - dm_o) / dm_e, (dh_th - dh_o) / dh_e
        c2_bin = (u ** 2 - 2.0 * r_mh * u * v + v ** 2) / (1.0 - (r_mh ** 2))
        c2_tot += c2_bin
        details[name] = (dm_th, dh_th, u, v, c2_bin)
    return float(c2_tot), details


# --- 5. EXECUTE CONSOLIDATED THREE-PART AUDIT ---
def run_bao_audit():
    print("=" * 112)
    print("VACUUM ELASTODYNAMICS (v6.8-v11): CROSS-EPOCH BAO (TABLE 4) & 13-BIN DESI DR2 MULTI-BRANCH AUDIT (TABLES 5 & 9)")
    print("=" * 112)
    assert abs(h_ved_thick_bingham_rel(0.0) / H_LOCAL_EXACT - 1.0) < 1.0e-12

    # PART I: 16-Point Gold+DESI DR1 Audit on Static Thick-Seam Bingham (Table 4 & Table 9)
    print("[Part I - 16-Point Cross-Epoch Gold+DESI DR1 Audit on Static Thick-Seam Bingham (0.106 <= z <= 2.330, Table 4)]")
    print(f"{'Survey':<15} | {'z':<5} | {'Type':<5} | {'Data':>9} | {'Planck':>8} | {'VED(k=0)':>8} | {'Sigma':>7}")
    print("-" * 74)

    chi2_pl_exact, chi2_pl_tab4, chi2_ved_unr, chi2_ved_rnd = 0.0, 0.0, 0.0, 0.0
    zvec_pltab, zvec_ved_unr, zvec_ved_rnd = [], [], []

    dm_dr1_z, dm_dr1_y, dm_dr1_e = [], [], []
    dh_dr1_z, dh_dr1_y, dh_dr1_e = [], [], []

    for idx, (survey, zb, kind, obs, err, pl_tab) in enumerate(BAO_DATA_16):
        if idx == 8:
            print("-" * 74)
        pred_p = eval_observable(zb, kind, h_lcdm_rel, RD_PLANCK)
        pred_v = eval_observable(zb, kind, h_ved_thick_bingham_rel, RD_VED_BINGHAM)

        fmt_d = f"{obs:.0f}" if kind == "H_rd" else (f"{obs:.3f}" if zb <= 0.15 else f"{obs:.2f}")
        fmt_p = f"{pred_p:.0f}" if kind == "H_rd" else (f"{pred_p:.3f}" if zb <= 0.15 else f"{pred_p:.2f}")
        fmt_v = f"{pred_v:.0f}" if kind == "H_rd" else (f"{pred_v:.3f}" if zb <= 0.15 else f"{pred_v:.2f}")
        pred_v_rnd = float(fmt_v)

        chi2_pl_exact += ((obs - pred_p) / err) ** 2
        chi2_pl_tab4 += ((obs - pl_tab) / err) ** 2
        chi2_ved_unr += ((obs - pred_v) / err) ** 2
        chi2_ved_rnd += ((obs - pred_v_rnd) / err) ** 2

        sig_v = (pred_v - obs) / err
        zvec_pltab.append((pl_tab - obs) / err)
        zvec_ved_unr.append(sig_v)
        zvec_ved_rnd.append((pred_v_rnd - obs) / err)

        if kind == "DM_rd":
            dm_dr1_z.append(zb); dm_dr1_y.append(obs); dm_dr1_e.append(err)
        elif kind == "DH_rd":
            dh_dr1_z.append(zb); dh_dr1_y.append(obs); dh_dr1_e.append(err)
        elif kind == "H_rd":
            dh_val = C_LIGHT / obs
            dh_err = dh_val * (err / obs)
            dh_dr1_z.append(zb); dh_dr1_y.append(dh_val); dh_dr1_e.append(dh_err)

        print(f"{survey:<15} | {zb:<5.3f} | {kind:<5} | {fmt_d:>9} | {fmt_p:>8} | {fmt_v:>8} | {sig_v:>+6.2f}s")

    chi2_pl_16_corr = eval_16pt_correlated_chi2(zvec_pltab, -0.40)
    chi2_ved_16_corr_rnd = eval_16pt_correlated_chi2(zvec_ved_rnd, -0.40)
    chi2_ved_16_corr_unr = eval_16pt_correlated_chi2(zvec_ved_unr, -0.40)

    print("-" * 74)
    print(
        f"  16-Pt Diagonal Chi2:   Planck = {chi2_pl_tab4:.2f} (strict {chi2_pl_exact:.2f}) | "
        f"VED = {chi2_ved_rnd:.2f} table-rounded ({chi2_ved_unr:.2f} unrounded; Table 4: 37.31)"
    )
    print(
        f"  16-Pt Correlated Chi2: Planck = {chi2_pl_16_corr:.1f} ({chi2_pl_16_corr:.2f}) | "
        f"VED = {chi2_ved_16_corr_rnd:.1f} ({chi2_ved_16_corr_rnd:.2f} rounded, Delta = {chi2_ved_16_corr_rnd - chi2_pl_16_corr:+.2f}; "
        f"{chi2_ved_16_corr_unr:.2f} unrounded, Delta = {chi2_ved_16_corr_unr - chi2_pl_16_corr:+.2f}; Table 9: +27.69)"
    )
    print("-" * 112)

    # PART II: Multi-Branch 13-Bin DESI DR2 Table IV Audit & Comparison to ALL_GCcomb (Secs. 7.10.3-7.10.5, Tables 5 & 9)
    chi2_dr2_pl_rel, _ = eval_dr2_block_chi2(h_lcdm_rel, RD_PLANCK)
    chi2_dr2_tb_rel, dr2_tb_bins = eval_dr2_block_chi2(h_ved_thick_bingham_rel, RD_VED_BINGHAM)
    qso_dm, qso_dh, _, _, qso_c2 = dr2_tb_bins["DESI DR2 QSO"]
    lya_dm, lya_dh, lya_u, lya_v, lya_c2 = dr2_tb_bins["DESI DR2 Lya"]

    # Solve theta_*-locked 64-node Fermi-Dirac trajectories across all Tier II branches
    a2H_pl_fd, _, _ = build_branch_a2H(H0_PLANCK, OM_PLANCK, wb_ov=WB_PLANCK)
    rs_pl_fd, _ = quad(lambda a: C_LIGHT * cs_over_c_a(a, WB_PLANCK) / a2H_pl_fd(a), 0.0, A_STAR, epsrel=1.0e-11)
    chi_pl_fd, _ = quad(lambda z: C_LIGHT * ((1.0 + z) ** (-2)) / a2H_pl_fd(1.0 / (1.0 + z)), 0.0, Z_STAR, epsrel=1.0e-11)
    theta_pl_fd = rs_pl_fd / chi_pl_fd
    a_drag_cal = 1.0 / (1.0 + brentq(
        lambda zd: quad(lambda a: C_LIGHT * cs_over_c_a(a, WB_PLANCK) / a2H_pl_fd(a), 0.0, 1.0 / (1.0 + zd), epsrel=1.0e-11)[0] - RD_PLANCK,
        1055.0, 1065.0,
    ))

    a2H_tb_fd, _, wb_tb_fd = build_branch_a2H(
        H_LOCAL_EXACT, OM_EPOCH_I, "thick_seam", DELTA_OMEGA, "single_exp", alpha_w=-(TAU_CRIT * DELTA_GEO)
    )
    rs_tb_fd, _ = quad(lambda a: C_LIGHT * cs_over_c_a(a, wb_tb_fd) / a2H_tb_fd(a), 0.0, A_STAR, points=[A_C], epsrel=1.0e-11)
    chi_tb_fd, _ = quad(lambda z: C_LIGHT * ((1.0 + z) ** (-2)) / a2H_tb_fd(1.0 / (1.0 + z)), 0.0, Z_STAR, epsrel=1.0e-11)
    theta_tb_fd = rs_tb_fd / chi_tb_fd

    def solve_locked_branch(th_target, use_cal_drag=True, **kw):
        def _obj(h0_tr):
            fn, _, wb = build_branch_a2H(h0_tr, **kw)
            rs, _ = quad(lambda a: C_LIGHT * cs_over_c_a(a, wb) / fn(a), 0.0, A_STAR, points=[A_C], epsrel=1.0e-11)
            ch, _ = quad(lambda z: C_LIGHT * ((1.0 + z) ** (-2)) / fn(1.0 / (1.0 + z)), 0.0, Z_STAR, epsrel=1.0e-11)
            return (rs / ch) - th_target

        h0_s = brentq(_obj, 62.0, 77.0, xtol=1.0e-9)
        fn, wm_s, wb_s = build_branch_a2H(h0_s, **kw)
        ad = a_drag_cal if use_cal_drag else A_DRAG_FIXED
        rd_s, _ = quad(lambda a: C_LIGHT * cs_over_c_a(a, wb_s) / fn(a), 0.0, ad, points=[A_C], epsrel=1.0e-11)
        H_z = lambda z, _fn=fn: _fn(1.0 / (1.0 + z)) * ((1.0 + z) ** 2)
        return h0_s, rd_s, H_z

    r0_from_rI1 = float(np.exp(-3.0 * ZETA_SAT * _I_INF_EX))
    H_pl_fd_z = lambda z: a2H_pl_fd(1.0 / (1.0 + z)) * ((1.0 + z) ** 2)
    H_tb_fd_z = lambda z: a2H_tb_fd(1.0 / (1.0 + z)) * ((1.0 + z) ** 2)

    h0_zh, rd_zh, H_zh = solve_locked_branch(theta_tb_fd, False, chi_mode="thick_seam", delta_om=DELTA_OMEGA, de_mode="single_exp", alpha_w=0.5 * ZETA_SAT)
    h0_zf, rd_zf, H_zf = solve_locked_branch(theta_tb_fd, False, chi_mode="thick_seam", delta_om=DELTA_OMEGA, de_mode="single_exp", alpha_w=ZETA_SAT, convex=False)
    h0_zc, rd_zc, H_zc = solve_locked_branch(theta_tb_fd, False, chi_mode="thick_seam", delta_om=DELTA_OMEGA, de_mode="single_exp", alpha_w=ZETA_SAT, convex=True)
    h0_rI, rd_rI, H_rI = solve_locked_branch(theta_pl_fd, True, chi_mode="none", de_mode="two_branch", r0_2b=r0_from_rI1, z_tr=Z_TRANS_EXACT)
    h0_r0, rd_r0, H_r0 = solve_locked_branch(theta_pl_fd, True, chi_mode="none", de_mode="two_branch", r0_2b=1.0, z_tr=Z_TRANS_EXACT)
    h0_w1, rd_w1, H_w1 = solve_locked_branch(theta_pl_fd, True, chi_mode="none", de_mode="lambda", z_tr=Z_TRANS_EXACT)
    h0_p3_r0, rd_p3_r0, H_p3_r0 = solve_locked_branch(theta_pl_fd, True, chi_mode="rad_p3", de_mode="two_branch", r0_2b=1.0, z_tr=Z_TRANS_EXACT, wb_ov=0.02237)
    h0_p3_rI, rd_p3_rI, H_p3_rI = solve_locked_branch(theta_pl_fd, True, chi_mode="rad_p3", de_mode="two_branch", r0_2b=r0_from_rI1, z_tr=Z_TRANS_EXACT, wb_ov=0.02237)

    print("[Part II - Official 13-Bin DESI DR2 Table IV Audit Across All Tier II Rheological Branches (Secs. 7.10.3-7.10.5)]")
    print(
        f"  Thick-Seam Bingham High-z Check: QSO (z=1.484) DM/rd={qso_dm:.2f}, DH/rd={qso_dh:.2f}, 2D chi^2={qso_c2:.2f} | "
        f"Lya (z=2.330) DM/rd={lya_dm:.2f} ({lya_u:+.2f}s), DH/rd={lya_dh:.2f} ({lya_v:+.2f}s), 2D chi^2={lya_c2:.2f}"
    )
    print(
        f"  Thick-Seam Bingham Table IV Sum: Planck = {chi2_dr2_pl_rel:.1f} ({chi2_dr2_pl_rel:.2f}) | "
        f"VED = {chi2_dr2_tb_rel:.1f} ({chi2_dr2_tb_rel:.2f}) -> Delta_chi^2 = {chi2_dr2_tb_rel - chi2_dr2_pl_rel:+.2f} (Table 9: +60.59)"
    )
    print("-" * 112)

    hdr = (
        f"{'Tier II Branch (theta_* Locked, FD Massive-Nu)':38s} | {'H0':5s} | {'r_d':6s} | "
        f"{'16-Pt Corr':10s} | {'DR2 Tab IV':10s} | {'Paper ALL_GCcomb'}"
    )
    print(hdr)
    print("-" * len(hdr))

    c_dr2_pl_fd, _ = eval_dr2_block_chi2(H_pl_fd_z, RD_PLANCK)
    branch_rows = [
        ("Planck 2018 LCDM (k=0)",               H0_PLANCK,     RD_PLANCK,      H_pl_fd_z, "30.14 (0.00)"),
        ("Static Thick-Seam Bingham (k=0)",      H_LOCAL_EXACT, RD_VED_BINGHAM, H_tb_fd_z, "86.55 (+56.41)"),
        ("Thick-Seam Zener +zeta/2 (k=0)",       h0_zh,         rd_zh,          H_zh,      "40.34 (+10.20)"),
        ("Thick-Seam Zener +zeta (k=0)",         h0_zf,         rd_zf,          H_zf,      "19.83 (-10.31)"),
        ("Thick-Seam Zener +zeta Convex (k=0)",  h0_zc,         rd_zc,          H_zc,      "18.42 (-11.72)"),
        ("Thin-Seam 2B Zener r_I=1 (k=0)",       h0_rI,         rd_rI,          H_rI,      " 9.82 (-20.32)"),
        ("Thin-Seam 2B Zener r_0=1 (k=0)",       h0_r0,         rd_r0,          H_r0,      " 9.18 (-20.96)"),
        ("Thin-Seam Pure Elastic w=-1 (k=0)",    h0_w1,         rd_w1,          H_w1,      "23.23 (-6.91)"),
        ("Pre-Rec p=3 2B Zener r_0=1 (k=1)",     h0_p3_r0,      rd_p3_r0,       H_p3_r0,   " 9.08 (-21.06)"),
        ("Pre-Rec p=3 2B Zener r_I=1 (k=1)",     h0_p3_rI,      rd_p3_rI,       H_p3_rI,   " 9.62 (-20.52)"),
    ]

    stats_cache = {}
    for bname, h0_b, rd_b, H_b, gc_txt in branch_rows:
        zv_b = [(eval_observable(zb, knd, H_b, rd_b) - obs) / err for _, zb, knd, obs, err, _ in BAO_DATA_16]
        c16_b = eval_16pt_correlated_chi2(zv_b, -0.40)
        cdr2_b, _ = eval_dr2_block_chi2(H_b, rd_b)
        stats_cache[bname] = (c16_b, cdr2_b)
        print(f"{bname:38s} | {h0_b:5.2f} | {rd_b:6.2f} | {c16_b:10.2f} | {cdr2_b:10.2f} | {gc_txt}")

    # Assertions verifying manuscript benchmarks across Secs. 7.10.3-7.10.5, Tables 4, 5 & 9
    assert round(chi2_ved_rnd, 2) == 37.31
    assert round(chi2_ved_16_corr_rnd - chi2_pl_16_corr, 2) == 27.69
    assert round(chi2_dr2_tb_rel - chi2_dr2_pl_rel, 2) == 60.59
    assert round(qso_c2, 2) == 0.00 and round(lya_c2, 2) == 0.66
    assert round(stats_cache["Thick-Seam Zener +zeta (k=0)"][0], 1) == 13.7
    assert 9.40 <= stats_cache["Thin-Seam 2B Zener r_0=1 (k=0)"][1] <= 9.55
    assert 10.05 <= stats_cache["Thin-Seam 2B Zener r_I=1 (k=0)"][1] <= 10.20
    assert round(stats_cache["Pre-Rec p=3 2B Zener r_0=1 (k=1)"][1], 2) == 9.37
    assert round(stats_cache["Pre-Rec p=3 2B Zener r_I=1 (k=1)"][1], 2) == 9.93

    print("=" * 112)

    # --- 6. TWO-PANEL CROSS-EPOCH VISUALIZATION (0.08 <= z <= 2.45) ---
    z_grid = np.linspace(0.08, 2.45, 300)
    dm_pl_c = [eval_observable(zv, "DM_rd", H_pl_fd_z, RD_PLANCK) for zv in z_grid]
    dm_tb_c = [eval_observable(zv, "DM_rd", h_ved_thick_bingham_rel, RD_VED_BINGHAM) for zv in z_grid]
    dm_zc_c = [eval_observable(zv, "DM_rd", H_zc, rd_zc) for zv in z_grid]
    dm_r0_c = [eval_observable(zv, "DM_rd", H_r0, rd_r0) for zv in z_grid]
    dm_p3_c = [eval_observable(zv, "DM_rd", H_p3_r0, rd_p3_r0) for zv in z_grid]

    dh_pl_c = [eval_observable(zv, "DH_rd", H_pl_fd_z, RD_PLANCK) for zv in z_grid]
    dh_tb_c = [eval_observable(zv, "DH_rd", h_ved_thick_bingham_rel, RD_VED_BINGHAM) for zv in z_grid]
    dh_zc_c = [eval_observable(zv, "DH_rd", H_zc, rd_zc) for zv in z_grid]
    dh_r0_c = [eval_observable(zv, "DH_rd", H_r0, rd_r0) for zv in z_grid]
    dh_p3_c = [eval_observable(zv, "DH_rd", H_p3_r0, rd_p3_r0) for zv in z_grid]

    dr2_z = [r[1] for r in DESI_DR2_ANISO]
    dr2_dm, dr2_dm_e = [r[2] for r in DESI_DR2_ANISO], [r[3] for r in DESI_DR2_ANISO]
    dr2_dh, dr2_dh_e = [r[4] for r in DESI_DR2_ANISO], [r[5] for r in DESI_DR2_ANISO]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.7))

    # Panel (a): Transverse Comoving BAO Distance D_M(z) / r_d
    ax1.axvline(Z_TRANS, color="darkorange", ls=":", lw=1.8, label=rf"Percolation Jamming ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")
    ax1.errorbar(
        dm_dr1_z, dm_dr1_y, yerr=dm_dr1_e, fmt="o", color="dimgray", alpha=0.65,
        capsize=3.2, markersize=4.8, label=r"BOSS DR12 + DESI DR1 ($D_M / r_d$, Table 4)", zorder=4,
    )
    ax1.errorbar(
        dr2_z, dr2_dm, yerr=dr2_dm_e, fmt="D", color="black",
        capsize=3.6, markersize=5.2, label=r"Official DESI DR2 ($D_M / r_d$)", zorder=5,
    )
    ax1.plot(z_grid, dm_pl_c, "k--", lw=2.0, label=rf"Planck $\Lambda$CDM ($H_0={H0_PLANCK}$, $r_d={RD_PLANCK}$ Mpc)")
    ax1.plot(z_grid, dm_r0_c, color="darkgreen", lw=2.3, label=rf"Thin-Seam 2B Zener $r_0=1$ ($r_d={rd_r0:.2f}$, $\chi^2_{{\mathrm{{DR2}}}}=9.18$)")
    ax1.plot(z_grid, dm_p3_c, color="royalblue", ls="-.", lw=2.0, label=rf"Pre-Rec $p=3$ 2B Zener $k=1$ ($r_d={rd_p3_r0:.2f}$, $\chi^2_{{\mathrm{{DR2}}}}=9.08$)")
    ax1.plot(z_grid, dm_zc_c, color="darkorange", ls="--", lw=1.9, label=rf"Thick-Seam Zener $+\zeta_{{\mathrm{{sat}}}}$ ($r_d={rd_zc:.2f}$, $\chi^2_{{\mathrm{{DR2}}}}=18.42$)")
    ax1.plot(z_grid, dm_tb_c, "r-", lw=2.4, label=rf"Thick-Seam Bingham ($75.61\to 73.61$, $r_d={RD_VED_BINGHAM:.2f}$ Mpc)")

    ax1.set_title(r"(a) Transverse BAO Scale $D_M(z) / r_d$ Across Tier II Branches", fontsize=11.6, fontweight="bold")
    ax1.set_xlabel(r"Redshift $z$", fontsize=11.3)
    ax1.set_ylabel(r"$D_M(z) / r_d$", fontsize=11.3)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="lower right", fontsize=7.7, framealpha=0.94)

    # Panel (b): Radial Hubble BAO Distance D_H(z) / r_d = c / [H(z) r_d]
    ax2.axvline(Z_TRANS, color="darkorange", ls=":", lw=1.8, label=rf"Percolation Jamming ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")
    ax2.errorbar(
        dh_dr1_z, dh_dr1_y, yerr=dh_dr1_e, fmt="s", color="dimgray", alpha=0.65,
        capsize=3.2, markersize=4.8, label=r"BOSS DR12 + DESI DR1 ($D_H / r_d$, Table 4)", zorder=4,
    )
    ax2.errorbar(
        dr2_z, dr2_dh, yerr=dr2_dh_e, fmt="D", color="black",
        capsize=3.6, markersize=5.2, label=r"Official DESI DR2 ($D_H / r_d$)", zorder=5,
    )
    ax2.plot(z_grid, dh_pl_c, "k--", lw=2.0, label=r"Planck $\Lambda$CDM ($\chi^2_{\mathrm{DR2}} = 30.14$ GCcomb)")
    ax2.plot(z_grid, dh_r0_c, color="darkgreen", lw=2.3, label=r"Thin-Seam 2B Zener $r_0=1$ ($\Delta\chi^2_{\mathrm{DR2}} = -20.96$)")
    ax2.plot(z_grid, dh_p3_c, color="royalblue", ls="-.", lw=2.0, label=r"Pre-Rec $p=3$ 2B Zener $k=1$ ($\Delta\chi^2_{\mathrm{DR2}} = -21.06$)")
    ax2.plot(z_grid, dh_zc_c, color="darkorange", ls="--", lw=1.9, label=r"Thick-Seam Zener $+\zeta_{\mathrm{sat}}$ ($\Delta\chi^2_{\mathrm{DR2}} = -11.72$)")
    ax2.plot(z_grid, dh_tb_c, "r-", lw=2.4, label=r"Thick-Seam Bingham ($w_{\mathrm{eff}}(0) = -1.036$)")

    ax2.set_title(r"(b) Radial BAO Scale $D_H(z) / r_d \equiv c / [H(z)r_d]$", fontsize=11.6, fontweight="bold")
    ax2.set_xlabel(r"Redshift $z$", fontsize=11.3)
    ax2.set_ylabel(r"$D_H(z) / r_d$", fontsize=11.3)
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

    fig.tight_layout()
    for fname in ("Figure_BAO_Unified_Audit_Exact.pdf", "Figure_BAO_Unified_Audit_Exact.png"):
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved 'Figure_BAO_Unified_Audit_Exact.pdf' and 'Figure_BAO_Unified_Audit_Exact.png'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_bao_audit()
