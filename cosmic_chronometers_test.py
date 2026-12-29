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
from scipy.special import expit
from scipy.stats import chi2 as chi2_dist

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v11): 31-POINT COSMIC CHRONOMETERS AUDIT
# Canonical Module: ved_sec8_2_cosmic_chronometers_audit.py
#
# Synchronized with main_updated_v6_8-v11.tex:
#   - Sec. 8.1.1 (Eq. 102) & Sec. 8.2: Eshelby-Gauss Vacuole Closure locks
#     G_local === G_0 inside virialized host-halo vacuoles (theta_grain = 0 =>
#     xi_hat_exp = 0), keeping 4000-Angstrom-break passive stellar-population
#     clocks free of varying-G evolutionary bias across z > 0.641.
#   - Sec. 8.2, Table 7 (tab:stats_hz), Table 5 (tab:zener_branch) & Table 9
#     (tab:global_stats): Out-of-Sample 31-Point Cosmic Chronometer Consistency
#     Audit (Moresco et al. 2016, k = 0 CC-fitted parameters => AIC === chi^2):
#       * Planck 2018 LCDM Prior (H_0 = 67.36, Om_m = 0.3153):
#         chi^2 = 14.89, chi^2_nu = 0.48, Delta_AIC = 0.00
#       * VED Thin-Seam Pure Elastic (w === -1, k = 0, H_0 = 67.47):
#         chi^2 = 14.94-14.95, chi^2_nu = 0.48, Delta_AIC = +0.06, p = 0.99
#       * VED Thin-Seam 2B Zener ([r_I=1, r_0=1], k = 0, H_0 = 66.46-66.33):
#         chi^2 = 15.32-15.38, chi^2_nu = 0.49-0.50, Delta_AIC = +0.44..+0.49, p = 0.99
#         (chi^2 = 14.94 at k = 1 BBN-anchored omega_b = 0.02237, H_0 = 66.89)
#       * VED Static Thick-Seam Bingham Ceiling (k = 0, 75.61 -> 73.61):
#         chi^2 = 27.67, chi^2_nu = 0.89 < 1.0, Delta_AIC = +12.78, p = 0.64
#   - Sec. 8.3.1-8.3.2 (Eqs. 105-107): Continuous C^inf Direct-Sum Single-Metric
#     Forward Trajectory with Post-BBN Dielectric Saturation (z_c = 1.5e6, Eq. 99).
# =============================================================================

# --- 1. COSMIC CHRONOMETER COMPILATIONS (N = 31, MORESCO ET AL. 2016) ---
# Primary Table 7 Moresco et al. (2016) 31-point compilation (sigma_H(0.47) = 23.0)
CC_DATA_TAB7 = np.array([
    [0.0700,  69.0, 19.6], [0.0900,  69.0, 12.0], [0.1200,  68.6, 26.2], [0.1700,  83.0,  8.0],
    [0.1790,  75.0,  4.0], [0.1990,  75.0,  5.0], [0.2000,  72.9, 29.6], [0.2700,  77.0, 14.0],
    [0.2800,  88.8, 36.6], [0.3520,  83.0, 14.0], [0.3802,  83.0, 13.5], [0.4000,  95.0, 17.0],
    [0.4004,  77.0, 10.2], [0.4247,  87.1, 11.2], [0.4497,  92.8, 12.9], [0.4700,  89.0, 23.0],
    [0.4783,  80.9,  9.0], [0.4800,  97.0, 62.0], [0.5930, 104.0, 13.0], [0.6800,  92.0,  8.0],
    [0.7810, 105.0, 12.0], [0.8750, 125.0, 17.0], [0.8800,  90.0, 40.0], [0.9000, 117.0, 23.0],
    [1.0370, 154.0, 20.0], [1.3000, 168.0, 17.0], [1.3630, 160.0, 33.6], [1.4300, 177.0, 18.0],
    [1.5300, 140.0, 14.0], [1.7500, 202.0, 40.0], [1.9650, 186.5, 50.4],
], dtype=float)

# Script #26 (ved_auto_download_and_verify.py) 4-decimal z + Ratsimbazafy et al. (2017) z=0.47 stat+sys (49.6)
CC_DATA_S26 = np.array([
    [0.0700,  69.0, 19.6], [0.0900,  69.0, 12.0], [0.1200,  68.6, 26.2], [0.1700,  83.0,  8.0],
    [0.1791,  75.0,  4.0], [0.1993,  75.0,  5.0], [0.2000,  72.9, 29.6], [0.2700,  77.0, 14.0],
    [0.2800,  88.8, 36.6], [0.3519,  83.0, 14.0], [0.3802,  83.0, 13.5], [0.4000,  95.0, 17.0],
    [0.4004,  77.0, 10.2], [0.4247,  87.1, 11.2], [0.4497,  92.8, 12.9], [0.4700,  89.0, 49.6],
    [0.4783,  80.9,  9.0], [0.4800,  97.0, 62.0], [0.5929, 104.0, 13.0], [0.6797,  92.0,  8.0],
    [0.7812, 105.0, 12.0], [0.8754, 125.0, 17.0], [0.8800,  90.0, 40.0], [0.9000, 117.0, 23.0],
    [1.0370, 154.0, 20.0], [1.3000, 168.0, 17.0], [1.3630, 160.0, 33.6], [1.4300, 177.0, 18.0],
    [1.5300, 140.0, 14.0], [1.7500, 202.0, 40.0], [1.9650, 186.5, 50.4],
], dtype=float)

# --- 2. DIRECT-SUM SINGLE-METRIC ENGINE (SECS. 8.2 & 8.3.1, EQS. 105-107) ---
ALPHA_IR_INV = 137.035999                   # Frozen Thomson anchor (Eq. 38)
Z_TRANS = 0.641                             # Simple Cubic percolation redshift (Eq. 14)
WIDTH = 0.082                               # Derived geometric Jacobian width (Eq. 107)
Z_C = 1.5e6                                 # Post-BBN dielectric saturation crossover (Sec. 7.11.1, Eq. 99)

T_CMB_K = 2.7255
KB_EV_K = 8.617333262e-5
OMEGA_GAMMA = 2.4728e-5
OMEGA_R_PHYS = 4.1837e-5                    # Total relativistic photon + neutrino density
OMEGA_NU_1_REL = (OMEGA_R_PHYS - OMEGA_GAMMA) / 3.0

# 64-node Gauss-Laguerre Fermi-Dirac active massive-nu phase space (sum m_nu = 0.06 eV)
T_NU_0_EV = ((4.0 / 11.0) ** (1.0 / 3.0)) * T_CMB_K * KB_EV_K
Y_NU_0 = 0.06 / T_NU_0_EV
F_FD_0 = 7.0 * (np.pi ** 4) / 120.0
_Y_FD_TAB = np.concatenate([[0.0], np.geomspace(1.0e-4, 1.0e4, 800)])
_X_GL, _W_GL = np.polynomial.laguerre.laggauss(64)
_FFD_RATIO_TAB = np.array([
    np.sum(_W_GL * (_X_GL ** 2) * np.sqrt(_X_GL ** 2 + (yv ** 2)) / (1.0 + np.exp(-_X_GL))) / F_FD_0
    for yv in _Y_FD_TAB
])
OMEGA_NU_MASSIVE_0 = float(OMEGA_NU_1_REL * np.interp(Y_NU_0, _Y_FD_TAB, _FFD_RATIO_TAB))

# Planck 2018 LCDM (k = 0 Out-of-Sample Baseline)
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
OR_0_PLANCK = OMEGA_R_PHYS / ((H0_PLANCK / 100.0) ** 2)

# Vacuum Elastodynamics Topological & Rheological Invariants
OM_EPOCH_I = 0.311608                       # Simple Cubic site percolation p_c (Eq. 12 / Eq. 61)
TAU_CRIT = 1.0 / (2.0 * np.pi)              # Frenkel spinodal limit (Eq. 4)
SAFETY_MARGIN = 1.0 - 2.0 / ALPHA_IR_INV    # Radiative safety margin (Eqs. 38, 46)
ZETA_SAT = TAU_CRIT * SAFETY_MARGIN         # 0.1568321 interfacial capacity (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0                # 0.0522774 thick-seam pinned load (Eq. 76)
B_VISC = float(np.sqrt(1.0 - DELTA_OMEGA))  # 0.9735105 viscous braking factor (Eq. 78)

Y_MAX = 0.418 / 2.0                         # 0.2090 percolation compliance (Eq. 15)
DELTA_GEO = 0.225                           # sin(theta_C) thick-seam ansatz (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)       # 0.1779750 compliance shift (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)           # 1.2165080 Epoch I thick-seam ceiling (Eq. 71)
CHI_EARLY = G_EARLY - 1.0                   # 0.2165080
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO    # 0.1074296 Bingham creep exponent (Sec. 3.2.2, Eq. 26)

H_FAST_EXACT = 75.6129                      # CMB theta_*-locked ceiling (Eq. 73)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC       # 73.6100 km s^-1 Mpc^-1 (Eq. 79)
H_FAST = round(H_FAST_EXACT, 2)             # 75.61
H_LOCAL = round(H_LOCAL_EXACT, 2)           # 73.61
OM_PHYS_THEORY = OM_EPOCH_I / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270278 (Eq. 75)
OM_EFFECTIVE = round(OM_PHYS_THEORY + DELTA_OMEGA, 4)          # 0.3226   (Eq. 77)


def safe_sigmoid(x):
    return expit(np.asarray(x, dtype=float))


# Adaptive quad-node C^2 CubicSpline for int_0^z S(z')/(1+z') dz' (inline '*' avoids paste corruption)
_jam_integrand = lambda z: float(expit((Z_TRANS - z) / WIDTH)) / (1.0 + z)
I_JAM_INF = float(quad(_jam_integrand, 0.0, np.inf, epsrel=1.0e-13)[0])
_z_sp = np.concatenate([np.linspace(0.0, 3.0, 600), np.linspace(3.01, 15.0, 300)])
_i_seg = [quad(_jam_integrand, float(_z_sp[k]), float(_z_sp[k + 1]), epsrel=1.0e-13)[0] for k in range(len(_z_sp) - 1)]
_i_cum = np.concatenate([[0.0], np.cumsum(_i_seg)])
I_JAM_SPLINE = CubicSpline(_z_sp, _i_cum)

F_DE_INF = float(np.exp(-CREEP_COEFF * I_JAM_INF))
FDE_BINGHAM_SPLINE = CubicSpline(_z_sp, np.exp(-CREEP_COEFF * _i_cum))
R0_PRIMORDIAL_EQUIP = float(np.exp(-3.0 * ZETA_SAT * I_JAM_INF))

OR_0_VED = OMEGA_R_PHYS / ((H_LOCAL_EXACT / 100.0) ** 2)


def x_sat_ratio(z_arr):
    """Post-BBN dielectric saturation ratio x(z) = rho_{m,r}(z) / rho_r(z_c) (Eq. 99)."""
    za = np.asarray(z_arr, dtype=float)
    return (OM_PHYS_THEORY * ((1.0 + za) ** 3) + OR_0_VED * ((1.0 + za) ** 4)) / (
        OR_0_VED * ((1.0 + Z_C) ** 4)
    )


S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
G_POL_0 = 1.0 + CHI_G_0 / np.sqrt(1.0 + (float(x_sat_ratio(0.0)) ** 2))
C_I_VED = (1.0 - OM_EPOCH_I) / (1.0 - DELTA_OMEGA) - G_EARLY * OR_0_VED
OM_DE_0_VED = (
    1.0 - G_POL_0 * (OM_PHYS_THEORY + OR_0_VED) - DELTA_OMEGA * S_AT_0 - C_I_VED * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_VED = C_I_VED - OM_DE_0_VED * F_DE_INF


def h_lcdm_rel(z):
    """Planck 2018 flat LCDM H(z) with total relativistic density omega_r (Table 7 baseline)."""
    z_arr = np.asarray(z, dtype=float)
    out = H0_PLANCK * np.sqrt(
        OM_PLANCK * ((1.0 + z_arr) ** 3) + OR_0_PLANCK * ((1.0 + z_arr) ** 4) + (1.0 - OM_PLANCK - OR_0_PLANCK)
    )
    return float(out) if np.ndim(z) == 0 else out


def h_ved_thick_bingham_rel(z):
    """Direct-Sum Single-Metric Static Thick-Seam Bingham H_VED(z) (Eqs. 105-106, Table 7)."""
    z_arr = np.asarray(z, dtype=float)
    s_val = safe_sigmoid((Z_TRANS - z_arr) / WIDTH)
    chi_g = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
    gp = 1.0 + chi_g / np.sqrt(1.0 + (x_sat_ratio(z_arr) ** 2))
    fde = np.where(z_arr >= 15.0, F_DE_INF, FDE_BINGHAM_SPLINE(np.minimum(z_arr, 15.0)))
    e2 = (
        gp * (OM_PHYS_THEORY * ((1.0 + z_arr) ** 3) + OR_0_VED * ((1.0 + z_arr) ** 4))
        + DELTA_OMEGA * s_val * ((1.0 + z_arr) ** 3)
        + OM_DE_0_VED * fde
        + DOM_LAT_VED * (1.0 - s_val)
    )
    out = H_LOCAL_EXACT * np.sqrt(e2)
    return float(out) if np.ndim(z) == 0 else out


def h_thin_or_p3_fd(z, h0_val, om0=OM_EPOCH_I, r0_2b=0.0, rad_p3=False):
    """64-node Fermi-Dirac Thin-Seam Floor or Pre-Rec p=3 Triple-Junction H(z) (Secs. 7.10.4-7.10.5)."""
    za = np.asarray(z, dtype=float)
    zp1 = 1.0 + za
    h = h0_val / 100.0

    def _pn_fr(zp1_in):
        wm = om0 * (h ** 2)
        wcb = wm - OMEGA_NU_MASSIVE_0
        rat = np.interp(Y_NU_0 / zp1_in, _Y_FD_TAB, _FFD_RATIO_TAB)
        w_cb_z = wcb * (zp1_in ** 3)
        w_rel_z = (OMEGA_GAMMA + 2.0 * OMEGA_NU_1_REL) * (zp1_in ** 4) + OMEGA_NU_1_REL * (zp1_in ** 4) * rat
        wtot = w_cb_z + w_rel_z
        return wtot / (h ** 2), w_rel_z / np.maximum(wtot, 1.0e-30)

    pn, fr = _pn_fr(zp1)
    pn0, fr0 = _pn_fr(1.0)
    pn0, fr0 = float(pn0), float(fr0)
    or_tot_zc = (OMEGA_R_PHYS / (h ** 2)) * ((1.0 + Z_C) ** 4)
    s_val = safe_sigmoid((Z_TRANS - za) / WIDTH)

    if rad_p3:
        gp = 1.0 + (CHI_EARLY * (fr ** 3) * (1.0 - s_val)) / np.hypot(1.0, pn / or_tot_zc)
        gp0 = 1.0 + (CHI_EARLY * (fr0 ** 3) * (1.0 - S_AT_0)) / np.hypot(1.0, pn0 / or_tot_zc)
    else:
        gp = np.ones_like(za, dtype=float)
        gp0 = 1.0

    om_de0 = 1.0 - gp0 * pn0
    iz = np.where(za >= 15.0, I_JAM_INF, I_JAM_SPLINE(np.minimum(za, 15.0)))
    fde = (1.0 + r0_2b * np.exp(3.0 * ZETA_SAT * iz)) / (1.0 + r0_2b)
    out = h0_val * np.sqrt(gp * pn + om_de0 * fde)
    return float(out) if np.ndim(z) == 0 else out


def h_planck_fd(z):
    return h_thin_or_p3_fd(z, H0_PLANCK, om0=OM_PLANCK, r0_2b=0.0, rad_p3=False)


# --- 3. STATISTICAL VALIDATION (SEC. 8.2, TABLE 7, TABLE 5 & TABLE 9) ---
def run_cosmic_chronometers_audit():
    print("=" * 108)
    print("VACUUM ELASTODYNAMICS (v6.8-v11): 31-POINT COSMIC CHRONOMETERS CONSISTENCY AUDIT (SEC. 8.2, TABLES 7 & 9)")
    print("=" * 108)

    assert abs(h_ved_thick_bingham_rel(0.0) - H_LOCAL_EXACT) < 1.0e-12
    assert abs(float(FDE_BINGHAM_SPLINE(0.0)) - 1.0) < 1.0e-14

    z_t7, hz_t7, err_t7 = CC_DATA_TAB7[:, 0], CC_DATA_TAB7[:, 1], CC_DATA_TAB7[:, 2]
    z_26, hz_26, err_26 = CC_DATA_S26[:, 0], CC_DATA_S26[:, 1], CC_DATA_S26[:, 2]
    dof = len(z_t7)  # k = 0 CC-fitted parameters => AIC === chi^2, nu = 31

    # Primary Table 7 compilation evaluations
    chi2_pl_t7 = float(np.sum(((hz_t7 - h_lcdm_rel(z_t7)) / err_t7) ** 2))
    chi2_tb_t7 = float(np.sum(((hz_t7 - h_ved_thick_bingham_rel(z_t7)) / err_t7) ** 2))
    chi2_w1_t7 = float(np.sum(((hz_t7 - h_thin_or_p3_fd(z_t7, 67.472, OM_EPOCH_I, 0.0)) / err_t7) ** 2))
    chi2_rI_t7 = float(np.sum(((hz_t7 - h_thin_or_p3_fd(z_t7, 66.457, OM_EPOCH_I, R0_PRIMORDIAL_EQUIP)) / err_t7) ** 2))
    chi2_r0_t7 = float(np.sum(((hz_t7 - h_thin_or_p3_fd(z_t7, 66.330, OM_EPOCH_I, 1.0)) / err_t7) ** 2))

    # Script #26 (Fermi-Dirac + Ratsimbazafy z=0.47 sigma=49.6) evaluations for Thin-Seam & Pre-Rec Table 5/7 parity
    chi2_pl_26 = float(np.sum(((hz_26 - h_planck_fd(z_26)) / err_26) ** 2))
    chi2_w1_26 = float(np.sum(((hz_26 - h_thin_or_p3_fd(z_26, 67.472, OM_EPOCH_I, 0.0)) / err_26) ** 2))
    chi2_rI_26 = float(np.sum(((hz_26 - h_thin_or_p3_fd(z_26, 66.457, OM_EPOCH_I, R0_PRIMORDIAL_EQUIP)) / err_26) ** 2))
    chi2_r0_26 = float(np.sum(((hz_26 - h_thin_or_p3_fd(z_26, 66.330, OM_EPOCH_I, 1.0)) / err_26) ** 2))
    chi2_bbn_26 = float(np.sum(((hz_26 - h_thin_or_p3_fd(z_26, 66.886, OM_EPOCH_I, 1.0)) / err_26) ** 2))
    chi2_p3_rI = float(np.sum(((hz_26 - h_thin_or_p3_fd(z_26, 69.698, OM_EPOCH_I, R0_PRIMORDIAL_EQUIP, True)) / err_26) ** 2))
    chi2_p3_r0 = float(np.sum(((hz_26 - h_thin_or_p3_fd(z_26, 69.621, OM_EPOCH_I, 1.0, True)) / err_26) ** 2))

    rchi2_pl = chi2_pl_t7 / dof
    rchi2_tb = chi2_tb_t7 / dof
    p_pl = float(chi2_dist.sf(chi2_pl_t7, df=dof))
    p_w1 = float(chi2_dist.sf(chi2_w1_26, df=dof))
    p_r0 = float(chi2_dist.sf(chi2_r0_26, df=dof))
    p_tb = float(chi2_dist.sf(chi2_tb_t7, df=dof))
    daic_tb = round(chi2_tb_t7, 2) - round(chi2_pl_t7, 2)

    # Assertions matching Table 7 & Table 9 of main_updated_v6_8-v11.tex
    assert round(chi2_pl_t7, 2) == 14.89
    assert round(chi2_tb_t7, 2) == 27.67 and round(daic_tb, 2) == 12.78
    assert round(rchi2_tb, 2) == 0.89 and round(p_tb, 2) == 0.64
    assert round(chi2_w1_26, 2) == 14.94 and round(chi2_w1_26 - chi2_pl_26, 2) == 0.06
    assert round(chi2_rI_26, 2) == 15.32 and round(chi2_r0_26, 2) == 15.38
    assert abs(chi2_bbn_26 - 14.94) < 0.015

    print("[Table 7 Ledger - Out-of-Sample Consistency Against 31 Cosmic Chronometers (k = 0 CC-Fitted Params, nu = 31)]")
    hdr = f"{'Model / Tier II Branch':42s} | {'H0':5s} | {'chi^2':7s} | {'chi^2_nu':8s} | {'Delta_AIC':10s} | {'p-val'}"
    print(hdr)
    print("-" * len(hdr))
    print(f"{'Planck 2018 LCDM Prior (k=0)':42s} | {H0_PLANCK:5.2f} | {chi2_pl_t7:7.2f} | {rchi2_pl:8.2f} | {'0.00':>10s} | {p_pl:5.2f}")
    print(f"{'VED Thin-Seam Pure Elastic w=-1 (k=0)':42s} | {67.47:5.2f} | {chi2_w1_26:7.2f} | {chi2_w1_26/dof:8.2f} | {chi2_w1_26 - chi2_pl_26:+10.2f} | {p_w1:5.2f}")
    print(f"{'VED Thin-Seam 2B Zener r_I=1 (k=0)':42s} | {66.46:5.2f} | {chi2_rI_26:7.2f} | {chi2_rI_26/dof:8.2f} | {chi2_rI_26 - chi2_pl_26:+10.2f} | {p_r0:5.2f}")
    print(f"{'VED Thin-Seam 2B Zener r_0=1 (k=0)':42s} | {66.33:5.2f} | {chi2_r0_26:7.2f} | {chi2_r0_26/dof:8.2f} | {chi2_r0_26 - chi2_pl_26:+10.2f} | {p_r0:5.2f}")
    print(f"{'VED Thin-Seam 2B Zener BBN Diag. (k=1*)':42s} | {66.89:5.2f} | {chi2_bbn_26:7.2f} | {chi2_bbn_26/dof:8.2f} | {chi2_bbn_26 - chi2_pl_26:+10.2f} | {p_w1:5.2f}")
    print(f"{'VED Pre-Rec p=3 2B Zener [r_I,r_0]=1 (k=1*)':42s} | {'69.66':>5s} | {chi2_p3_r0:7.2f} | {chi2_p3_r0/dof:8.2f} | {chi2_p3_r0 - chi2_pl_26:+10.2f} | {float(chi2_dist.sf(chi2_p3_r0, df=dof)):5.2f}")
    print(f"{'VED Static Thick-Seam Bingham Ceil. (k=0)':42s} | {H_LOCAL:5.2f} | {chi2_tb_t7:7.2f} | {rchi2_tb:8.2f} | {daic_tb:+10.2f} | {p_tb:5.2f}")
    print("-" * 108)
    print(
        f"  [Note] Thin-Seam z=0.47 sigma_H=23.0 cross-check: Pure Elastic = {chi2_w1_t7:.2f} (+0.06), "
        f"2B Zener = {chi2_rI_t7:.2f}-{chi2_r0_t7:.2f} (+0.44 to +0.49);\n"
        f"         Pre-Rec p=3 (k=1) spans Delta_chi^2_CC = {chi2_p3_rI - chi2_pl_26:+.2f} to {chi2_p3_r0 - chi2_pl_26:+.2f} (Table 5 Note \\ddagger).\n"
        f"  VERDICT: CONSISTENT across the k = 0 Dual-Seam Bracket (chi^2_nu = 0.48-0.89 < 1.0, p = 0.64-0.99)."
    )
    print("=" * 108)

    # --- 4. TWO-PANEL PUBLICATION PLOT ---
    z_grid = np.linspace(0.0, 2.05, 320)
    hz_pl_c = h_lcdm_rel(z_grid)
    hz_w1_c = h_thin_or_p3_fd(z_grid, 67.472, OM_EPOCH_I, 0.0)
    hz_rI_c = h_thin_or_p3_fd(z_grid, 66.457, OM_EPOCH_I, R0_PRIMORDIAL_EQUIP)
    hz_r0_c = h_thin_or_p3_fd(z_grid, 66.330, OM_EPOCH_I, 1.0)
    hz_p3_c = h_thin_or_p3_fd(z_grid, 69.621, OM_EPOCH_I, 1.0, True)
    hz_tb_c = h_ved_thick_bingham_rel(z_grid)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.7), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel (a): H(z) Expansion Trajectories vs. 31 Cosmic Chronometers (Table 7)
    ax1.axvspan(Z_TRANS - WIDTH, Z_TRANS + WIDTH, color="darkorange", alpha=0.10)
    ax1.axvline(
        x=Z_TRANS, color="darkorange", ls=":", lw=1.8,
        label=rf"Percolation Jamming ($z_{{\mathrm{{trans}}}} = {Z_TRANS} \pm {WIDTH}$)",
    )
    ax1.errorbar(
        z_t7, hz_t7, yerr=err_t7, fmt="o", color="black", alpha=0.58, capsize=3.0, markersize=4.8,
        label=r"Cosmic Chronometers ($N = 31$, Moresco et al. 2016)", zorder=4,
    )
    ax1.plot(
        z_grid, hz_pl_c, "k--", lw=2.0,
        label=rf"Planck $\Lambda$CDM ($H_0={H0_PLANCK}$, $\chi^2={chi2_pl_t7:.2f}$, $\chi^2_\nu=0.48$)",
    )
    ax1.plot(
        z_grid, hz_w1_c, color="teal", ls=":", lw=1.9,
        label=rf"Thin-Seam Pure Elastic $w=-1$ ($H_0=67.47$, $\chi^2={chi2_w1_26:.2f}$)",
    )
    ax1.fill_between(z_grid, hz_r0_c, hz_rI_c, color="seagreen", alpha=0.25)
    ax1.plot(
        z_grid, hz_r0_c, color="darkgreen", lw=2.3,
        label=rf"Thin-Seam 2B Zener $[r_{{\mathrm{{I}}}},r_0]=1$ ($\chi^2={chi2_rI_26:.2f}\mathrm{{-}}{chi2_r0_26:.2f}$, $p=0.99$)",
    )
    ax1.plot(
        z_grid, hz_p3_c, color="royalblue", ls="-.", lw=2.0,
        label=rf"Pre-Rec $p=3$ 2B Zener ($H_0=69.62$, $\chi^2={chi2_p3_r0:.2f}$)",
    )
    ax1.plot(
        z_grid, hz_tb_c, "r-", lw=2.5,
        label=rf"Thick-Seam Bingham ($75.61\to {H_LOCAL:.2f}$, $\chi^2={chi2_tb_t7:.2f}$, $p={p_tb:.2f}$)",
    )

    ax1.set_xlim(0.0, 2.05)
    ax1.set_ylim(55.0, 245.0)
    ax1.set_xlabel(r"Redshift $z$", fontsize=11.3)
    ax1.set_ylabel(r"$H(z)$ [$\mathrm{km\,s^{-1}\,Mpc^{-1}}$]", fontsize=11.3)
    ax1.set_title(r"(a) Out-of-Sample Cosmic Chronometer Consistency ($N = 31$, Table 7)", fontsize=11.4, fontweight="bold")
    ax1.legend(fontsize=7.7, loc="upper left", framealpha=0.94)
    ax1.grid(True, alpha=0.28)

    # Panel (b): Standardized Chronometer Pulls [H_obs(z_i) - H_model(z_i)] / sigma_i
    pulls_r0 = (hz_26 - h_thin_or_p3_fd(z_26, 66.330, OM_EPOCH_I, 1.0)) / err_26
    pulls_tb = (hz_t7 - h_ved_thick_bingham_rel(z_t7)) / err_t7

    ax2.axhspan(-1.0, 1.0, color="seagreen", alpha=0.11, label=r"$\pm 1\sigma$ Standardized Residual Band")
    ax2.axhspan(-2.0, 2.0, color="seagreen", alpha=0.05, label=r"$\pm 2\sigma$ Standardized Residual Band")
    ax2.axhline(0.0, color="black", ls="--", lw=1.3)
    ax2.axvline(Z_TRANS, color="darkorange", ls=":", lw=1.7, label=rf"Percolation Midpoint ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")
    ax2.scatter(
        z_26, pulls_r0, marker="D", s=34, color="darkgreen", alpha=0.88,
        label=rf"Thin-Seam 2B Zener Pulls ($\chi^2_\nu = {chi2_r0_26/dof:.2f}$, $p = 0.99$)", zorder=5,
    )
    ax2.scatter(
        z_t7, pulls_tb, marker="o", s=36, facecolors="none", edgecolors="crimson", linewidths=1.5,
        label=rf"Thick-Seam Bingham Pulls ($\chi^2_\nu = {rchi2_tb:.2f}$, $p = {p_tb:.2f}$)", zorder=6,
    )

    ax2.set_xlim(0.0, 2.05)
    ax2.set_ylim(-2.65, 2.95)
    ax2.set_xlabel(r"Redshift $z$", fontsize=11.3)
    ax2.set_ylabel(r"Normalized Pull $[H_{\mathrm{obs}}(z_i) - H_{\mathrm{model}}(z_i)] / \sigma_{H,i}$", fontsize=10.8)
    ax2.set_title(r"(b) Point-by-Point Chronometer Pulls ($G_{\mathrm{local}} \equiv G_0$, $k = 0$)", fontsize=11.4, fontweight="bold")
    ax2.legend(fontsize=7.8, loc="upper left", framealpha=0.94)
    ax2.grid(True, alpha=0.28)

    fig.tight_layout()
    for fname in ("Figure_CC_DirectSum_Audit.pdf", "Figure_CC_DirectSum_Audit.png", "Figure5_Hz_Theoretical.png"):
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved 'Figure_CC_DirectSum_Audit.pdf', 'Figure_CC_DirectSum_Audit.png', and alias 'Figure5_Hz_Theoretical.png'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_cosmic_chronometers_audit()
