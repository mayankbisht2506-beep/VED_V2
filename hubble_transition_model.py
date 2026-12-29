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
# VACUUM ELASTODYNAMICS (v6.8-v11): DIRECT-SUM HUBBLE TRANSITION & CC31 AUDIT
# Canonical Module: ved_sec8_3_hubble_transition_cc31_audit.py
#
# Synchronized with main_updated_v6_8-v11.tex:
#   - Sec. 7.2 (Eqs. 73-79) & Sec. 8.3.1-8.3.2 (Eqs. 105-107): Continuous
#     C^inf Direct-Sum Single-Metric Forward Model Across z_trans = 0.641 +- 0.082
#     with 64-Node Fermi-Dirac Active Massive-Neutrino Phase Space (m_nu = 0.06 eV):
#       * Static Thick-Seam Bingham Ceiling (k = 0): H_fast = 75.61 -> H_local
#         = 73.61 km/s/Mpc, Omega_{m,0}^phys = 0.2703 + Delta_Omega = 0.0523 ->
#         Omega_{m,0}^eff = 0.3226, C_I = 0.7263 (0.7264 zero-rad), Omega_{DE,0}
#         = 0.6773 (0.6774 zero-rad), Delta_Omega_lat = +0.0837 (+0.0838 zero-rad),
#         future NEC saturation a_{NEC,pin} = 1.274 (~1.28) -> Omega_{DE,inf} = 0.720.
#       * Microscopic Jacobian Transition Width (Eq. 107):
#         |dz / dPhi_stress|_{0.641} * (p_c - Y_max) = 0.795 * 0.1026 = 0.0816 ~ 0.082.
#       * Hashin-Shtrikman Thin-Seam Floor (chi_g === 0, Delta_Omega = 0,
#         Omega_{m,0} = p_c = 0.3116; Sec. 7.10.4 & Table 5): Pure Elastic w = -1
#         (H_0 = 67.47) & Two-Branch Zener [r_I=1, r_0=1] (H_0 = 66.46-66.33).
#       * Pre-Recombination p = 3 Triple-Junction Unpinning (Sec. 7.10.5, k = 1):
#         H_0 = 69.62-69.70 km/s/Mpc.
#   - Sec. 8.2 & Table 7 (tab:stats_hz): Out-of-Sample 31-Point Cosmic Chronometers
#     Consistency Audit (k = 0 CC-fitted parameters, G_local === G_0):
#       * Planck 2018 LCDM: chi^2 = 14.89 (chi^2_nu = 0.48)
#       * Thin-Seam Pure Elastic w = -1: chi^2 = 14.94 (Delta = +0.06, p = 0.99)
#       * Thin-Seam 2B Zener [r_I=1, r_0=1]: chi^2 = 15.32-15.38 (Delta = +0.44..+0.49)
#       * Static Thick-Seam Bingham Ceiling: chi^2 = 27.67 (Delta = +12.78,
#         chi^2_nu = 0.89 < 1.0, p = 0.64)
# =============================================================================

# --- 1. 31-POINT COSMIC CHRONOMETER DATASET (MORESCO ET AL., TABLE 7) ---
CC31_DATA = np.array([
    [0.0700,  69.0, 19.6], [0.0900,  69.0, 12.0], [0.1200,  68.6, 26.2],
    [0.1700,  83.0,  8.0], [0.1791,  75.0,  4.0], [0.1993,  75.0,  5.0],
    [0.2000,  72.9, 29.6], [0.2700,  77.0, 14.0], [0.2800,  88.8, 36.6],
    [0.3519,  83.0, 14.0], [0.3802,  83.0, 13.5], [0.4000,  95.0, 17.0],
    [0.4004,  77.0, 10.2], [0.4247,  87.1, 11.2], [0.4497,  92.8, 12.9],
    [0.4700,  89.0, 49.6], [0.4783,  80.9,  9.0], [0.4800,  97.0, 62.0],
    [0.5929, 104.0, 13.0], [0.6797,  92.0,  8.0], [0.7812, 105.0, 12.0],
    [0.8754, 125.0, 17.0], [0.8800,  90.0, 40.0], [0.9000, 117.0, 23.0],
    [1.0370, 154.0, 20.0], [1.3000, 168.0, 17.0], [1.3630, 160.0, 33.6],
    [1.4300, 177.0, 18.0], [1.5300, 140.0, 14.0], [1.7500, 202.0, 40.0],
    [1.9650, 186.5, 50.4],
], dtype=float)

# --- 2. PLANCK 2018, SH0ES, FERMI-DIRAC MASSIVE-NU & VED INVARIANTS ---
ALPHA_IR_INV = 137.035999                           # Frozen Thomson anchor (Eq. 38)
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
H0_SHOES = 73.04

T_CMB_K = 2.7255
KB_EV_K = 8.617333262e-5
OMEGA_GAMMA = 2.4728e-5
OMEGA_R_PHYS = 4.1837e-5
OMEGA_NU_1_REL = (OMEGA_R_PHYS - OMEGA_GAMMA) / 3.0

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

P_C = 0.311608                                      # Simple Cubic site percolation (Eq. 12 / Eq. 61)
Y_MAX = 0.418 / 2.0                                 # 0.2090 percolation compliance (Eq. 15)
Z_TRANS_EXACT = (2.0 * (1.0 - P_C) / P_C) ** (1.0 / 3.0) - 1.0  # 0.640914 (Eq. 14)
Z_TRANS = 0.641                                     # Percolation midpoint (Eq. 14 & Sec. 8.3.1)
WIDTH = 0.082                                       # Jacobian transition width (Eq. 107)
Z_C = 1.5e6                                         # Post-BBN dielectric saturation benchmark (Eq. 99)

TAU_CRIT = 1.0 / (2.0 * np.pi)                      # Frenkel spinodal limit (Eq. 4)
SAFETY_FAC = 1.0 - 2.0 / ALPHA_IR_INV               # 0.985405 radiative safety factor (Eqs. 38, 46)
ZETA_SAT = TAU_CRIT * SAFETY_FAC                    # 0.1568321 interfacial capacity (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0                        # 0.0522774 thick-seam pinned load (Eq. 76)
B_VISC = float(np.sqrt(1.0 - DELTA_OMEGA))          # 0.9735105 viscous braking factor (Eq. 78)

DELTA_GEO = 0.225                                   # sin(theta_C) thick-seam ansatz (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)               # 0.1779750 compliance shift (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)                   # 1.2165080 Epoch I thick-seam ceiling (Eq. 71)
CHI_EARLY = G_EARLY - 1.0                           # 0.2165080
ALPHA_BINGHAM = TAU_CRIT * DELTA_GEO                # 0.0358099 Bingham phantom index
CREEP_COEFF = 3.0 * ALPHA_BINGHAM                   # 0.1074296 Bingham creep exponent (Eq. 26)

H_FAST_EXACT = 75.6129                              # Primordial superfluid ceiling (Eq. 73)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC               # 73.6100 km s^-1 Mpc^-1 (Eq. 79)
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))   # 0.270278 true clustering matter (Eq. 75)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                  # 0.322555 effective late-time load (Eq. 77)


# --- 3. C^INF DIRECT-SUM SINGLE-METRIC ENGINE (EQS. 105-106) ---
def get_sigmoid(z):
    """Smooth C^inf percolation profile S(z) = [1 + exp(-(z_trans - z)/Delta_z)]^-1."""
    return expit((Z_TRANS - np.asarray(z, dtype=float)) / WIDTH)


def make_jam_spline(z_tr=Z_TRANS):
    """Adaptive quad-node CubicSpline for int_0^z S(z')/(1+z') dz' (exact to < 10^-13)."""
    integrand = lambda z: float(expit((z_tr - z) / WIDTH)) / (1.0 + z)
    i_inf, _ = quad(integrand, 0.0, np.inf, epsrel=1.0e-13)
    z_sp = np.concatenate([np.linspace(0.0, 3.0, 600), np.linspace(3.01, 30.0, 300)])
    seg = [quad(integrand, float(z_sp[k]), float(z_sp[k + 1]), epsrel=1.0e-13)[0] for k in range(len(z_sp) - 1)]
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    return float(i_inf), CubicSpline(z_sp, cum)


_I_INF_REF, _I_SPL_REF = make_jam_spline(Z_TRANS)
R0_PRIMORDIAL_EQUIP = float(np.exp(-3.0 * ZETA_SAT * _I_INF_REF))

# Note: binary '*' kept inline to prevent Markdown paste corruption into '-'
F_DE_INF = float(np.exp(-CREEP_COEFF * _I_INF_REF))
FDE_BINGHAM_SPLINE = CubicSpline(_I_SPL_REF.x, np.exp(-CREEP_COEFF * _I_SPL_REF(_I_SPL_REF.x)))

S_AT_0 = float(get_sigmoid(0.0))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))


def phys_matter_active_rad(z_arr, h0_val, om_phys_0):
    """
    Evaluates [Omega_{m,0}^phys (1+z)^3 + Omega_{r,0}^act(z) (1+z)^4] and radiation fraction f_rad(z)
    via 64-node Fermi-Dirac quadrature without double-counting 0.06 eV massive neutrinos (Eq. 105).
    """
    za = np.asarray(z_arr, dtype=float)
    zp1 = 1.0 + za
    h = h0_val / 100.0
    wm = om_phys_0 * (h ** 2)
    wcb = wm - OMEGA_NU_MASSIVE_0
    rat = np.interp(Y_NU_0 / zp1, _Y_FD_TAB, _FFD_RATIO_TAB)
    w_cb_z = wcb * (zp1 ** 3)
    w_rel_z = (OMEGA_GAMMA + 2.0 * OMEGA_NU_1_REL) * (zp1 ** 4) + OMEGA_NU_1_REL * (zp1 ** 4) * rat
    wtot = w_cb_z + w_rel_z
    frad = w_rel_z / np.maximum(wtot, 1.0e-30)
    return wtot / (h ** 2), frad


# Boundary-matched Thick-Seam Bingham parameters with active FD radiation and zero-radiation display check (Eq. 106)
_DENS_0_TB, _ = phys_matter_active_rad(0.0, H_LOCAL_EXACT, OM_PHYS_0)
_DENS_0_TB = float(_DENS_0_TB)
OR_TOT_ZC_TB = (OMEGA_R_PHYS / ((H_LOCAL_EXACT / 100.0) ** 2)) * ((1.0 + Z_C) ** 4)
G_POL_0 = 1.0 + CHI_G_0 / np.hypot(1.0, _DENS_0_TB / OR_TOT_ZC_TB)

C_I_VED = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * (OMEGA_R_PHYS / ((H_LOCAL_EXACT / 100.0) ** 2))
OM_DE_0_VED = (
    1.0 - G_POL_0 * _DENS_0_TB - DELTA_OMEGA * S_AT_0 - C_I_VED * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_VED = C_I_VED - OM_DE_0_VED * F_DE_INF

C_I_NORAD = (1.0 - P_C) / (1.0 - DELTA_OMEGA)
OM_DE_0_NORAD = (
    1.0 - G_POL_0 * OM_PHYS_0 - DELTA_OMEGA * S_AT_0 - C_I_NORAD * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_NORAD = C_I_NORAD - OM_DE_0_NORAD * F_DE_INF


def eval_thick_trajectory(z_array, h0_val=H_LOCAL_EXACT, alpha_w=-ALPHA_BINGHAM, convex_gate=False):
    """Evaluates Direct-Sum Thick-Seam H(z) for Bingham creep or Zener relaxation (Eqs. 105-106)."""
    za = np.asarray(z_array, dtype=float)
    h = h0_val / 100.0
    or_tot_0 = OMEGA_R_PHYS / (h ** 2)
    or_tot_zc = or_tot_0 * ((1.0 + Z_C) ** 4)

    pn, _ = phys_matter_active_rad(za, h0_val, OM_PHYS_0)
    pn0 = float(phys_matter_active_rad(0.0, h0_val, OM_PHYS_0)[0])
    s_val = get_sigmoid(za)
    chi_g = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
    gp = 1.0 + chi_g / np.hypot(1.0, pn / or_tot_zc)
    gp0 = 1.0 + CHI_G_0 / np.hypot(1.0, pn0 / or_tot_zc)

    iz = np.where(za >= 30.0, _I_INF_REF, _I_SPL_REF(np.minimum(za, 30.0)))
    fde = np.exp(3.0 * alpha_w * iz)
    fde_inf = float(np.exp(3.0 * alpha_w * _I_INF_REF))
    c_i = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * or_tot_0

    if convex_gate:
        om_de0 = (1.0 - gp0 * pn0 - DELTA_OMEGA * S_AT_0 - c_i * (1.0 - S_AT_0)) / S_AT_0
        ovac = s_val * om_de0 * fde + (1.0 - s_val) * c_i
    else:
        om_de0 = (
            1.0 - gp0 * pn0 - DELTA_OMEGA * S_AT_0 - c_i * (1.0 - S_AT_0)
        ) / (1.0 - fde_inf * (1.0 - S_AT_0))
        dom_lat = c_i - om_de0 * fde_inf
        ovac = om_de0 * fde + dom_lat * (1.0 - s_val)

    e2 = gp * pn + DELTA_OMEGA * s_val * ((1.0 + za) ** 3) + ovac
    return h0_val * np.sqrt(e2)


def eval_thin_or_p3_trajectory(z_array, h0_val, om0=P_C, r0_2b=0.0, rad_p3=False):
    """Evaluates covariantly conserved Thin-Seam Floor or Pre-Rec p=3 Triple-Junction H(z)."""
    za = np.asarray(z_array, dtype=float)
    h = h0_val / 100.0
    or_tot_zc = (OMEGA_R_PHYS / (h ** 2)) * ((1.0 + Z_C) ** 4)
    pn, fr = phys_matter_active_rad(za, h0_val, om0)
    pn0, fr0 = phys_matter_active_rad(0.0, h0_val, om0)
    pn0, fr0 = float(pn0), float(fr0)
    s_val = get_sigmoid(za)

    if rad_p3:
        gp = 1.0 + (CHI_EARLY * (fr ** 3) * (1.0 - s_val)) / np.hypot(1.0, pn / or_tot_zc)
        gp0 = 1.0 + (CHI_EARLY * (fr0 ** 3) * (1.0 - S_AT_0)) / np.hypot(1.0, pn0 / or_tot_zc)
    else:
        gp = np.ones_like(za, dtype=float)
        gp0 = 1.0

    om_de0 = 1.0 - gp0 * pn0
    iz = np.where(za >= 30.0, _I_INF_REF, _I_SPL_REF(np.minimum(za, 30.0)))
    fde = (1.0 + r0_2b * np.exp(3.0 * ZETA_SAT * iz)) / (1.0 + r0_2b)
    e2 = gp * pn + om_de0 * fde
    return h0_val * np.sqrt(e2)


def eval_planck_trajectory(z_array):
    za = np.asarray(z_array, dtype=float)
    pn, _ = phys_matter_active_rad(za, H0_PLANCK, OM_PLANCK)
    pn0 = float(phys_matter_active_rad(0.0, H0_PLANCK, OM_PLANCK)[0])
    return H0_PLANCK * np.sqrt(pn + (1.0 - pn0))


def eval_shoes_reference(z_array):
    za = np.asarray(z_array, dtype=float)
    return H0_SHOES * np.sqrt(0.30 * ((1.0 + za) ** 3) + 0.70)


def eval_unbraked_superfluid(z_array):
    za = np.asarray(z_array, dtype=float)
    pn_bare, _ = phys_matter_active_rad(za, H_FAST_EXACT, P_C / G_EARLY)
    pn0_bare = float(phys_matter_active_rad(0.0, H_FAST_EXACT, P_C / G_EARLY)[0])
    return H_FAST_EXACT * np.sqrt(G_EARLY * pn_bare + (1.0 - G_EARLY * pn0_bare))


# --- 4. EXECUTE TWO-STAGE TRANSITION & COSMIC CHRONOMETER AUDIT ---
def run_hubble_transition_audit():
    print("=" * 110)
    print("VACUUM ELASTODYNAMICS (v6.8-v11): DIRECT-SUM HUBBLE TRANSITION & 31-PT COSMIC CHRONOMETERS AUDIT (SECS. 8.2-8.3)")
    print("=" * 110)

    # Stage I: Direct-Sum Boundary Match, Spline Continuity, Future NEC Cap & Jacobian Width
    h_tb_0 = float(eval_thick_trajectory(0.0))
    f_sp_end = float(FDE_BINGHAM_SPLINE(30.0))
    assert abs(h_tb_0 - H_LOCAL_EXACT) < 1.0e-12, f"Terminal H(0) mismatch: {h_tb_0}"
    assert abs(float(FDE_BINGHAM_SPLINE(0.0)) - 1.0) < 1.0e-14
    assert abs(f_sp_end - F_DE_INF) < 1.0e-11

    # Bingham future NEC pin-cap scale factor & asymptotic Dark Energy ceiling (Sec. 8.3.1)
    a_nec_pin = float((SAFETY_FAC * DELTA_OMEGA / (ALPHA_BINGHAM * OM_DE_0_VED)) ** (1.0 / (3.0 * (1.0 + ALPHA_BINGHAM))))
    z_nec_pin = (1.0 / a_nec_pin) - 1.0
    om_de_at_cap = OM_DE_0_VED * (a_nec_pin ** CREEP_COEFF)
    om_de_inf_bingham = om_de_at_cap + SAFETY_FAC * DELTA_OMEGA * (a_nec_pin ** (-3.0))

    # Microscopic Jacobian transition width (Sec. 8.3.2, Eq. 107)
    dphi_dz_tr = 1.5 * P_C * ((1.0 + Z_TRANS_EXACT) ** 2)
    dz_dphi_tr = 1.0 / dphi_dz_tr
    dz_theo = dz_dphi_tr * (P_C - Y_MAX)

    print("[Stage I - Continuous Direct-Sum Boundary Match, NEC Cap & Jacobian Width (Secs. 7.2 & 8.3.1-8.3.2)]")
    print(
        f"  Thick-Seam Expansion Poles:        H_fast = {H_FAST_EXACT:.2f} ({H_FAST_EXACT:.4f}, Eq. 73) -> "
        f"H_local = {h_tb_0:.2f} km/s/Mpc (Eq. 79; Planck: {H0_PLANCK:.2f})"
    )
    print(
        f"  Late-Time Matter Density Split:    Omega_m,0^phys = {OM_PHYS_0:.4f} (Eq. 75) + Delta_Omega = {DELTA_OMEGA:.4f} "
        f"(Eq. 76) -> Omega_m,0^eff = {OM_EFF_0:.4f} (Eq. 77)"
    )
    print(
        f"  Boundary-Matched Latent Energy:    C_I = {C_I_VED:.4f} ({C_I_NORAD:.4f} zero-rad, +{(C_I_VED/OM_DE_0_VED - 1)*100:.2f}%) | "
        f"Omega_DE,0 = {OM_DE_0_VED:.4f} ({OM_DE_0_NORAD:.4f}) | Delta_Omega_lat = {DOM_LAT_VED:+.4f} ({DOM_LAT_NORAD:+.4f}, Eq. 106)"
    )
    print(
        f"  Bingham Future NEC Pin Cap:        a_NEC,pin = {a_nec_pin:.3f} (~1.28, z = {z_nec_pin:+.3f}) -> "
        f"Omega_DE,inf = {om_de_inf_bingham:.3f} (Sec. 8.3.1: 0.720)"
    )
    print(
        f"  Microscopic Jacobian Width:        |dz/dPhi_stress|_(0.641) = {dz_dphi_tr:.3f} * (p_c - Y_max = {P_C - Y_MAX:.4f}) -> "
        f"Delta_z_theo = {dz_theo:.3f} (Eq. 107: 0.082)"
    )
    print("-" * 110)

    # Stage II: Out-of-Sample 31-Point Cosmic Chronometers Consistency Check (Sec. 8.2 & Table 7)
    z_cc, h_cc, err_cc = CC31_DATA[:, 0], CC31_DATA[:, 1], CC31_DATA[:, 2]
    nu_dof = len(z_cc)  # k = 0 CC-fitted parameters -> nu = 31

    cc_models = [
        ("Planck 2018 LCDM Prior (k=0)",          eval_planck_trajectory(z_cc)),
        ("Thin-Seam Pure Elastic w=-1 (k=0)",     eval_thin_or_p3_trajectory(z_cc, 67.472, P_C, 0.0, False)),
        ("Thin-Seam 2B Zener r_I=1 (k=0)",        eval_thin_or_p3_trajectory(z_cc, 66.457, P_C, R0_PRIMORDIAL_EQUIP, False)),
        ("Thin-Seam 2B Zener r_0=1 (k=0)",        eval_thin_or_p3_trajectory(z_cc, 66.330, P_C, 1.0, False)),
        ("Pre-Rec p=3 2B Zener r_0=1 (k=1*)",     eval_thin_or_p3_trajectory(z_cc, 69.621, P_C, 1.0, True)),
        ("Static Thick-Seam Bingham Ceil. (k=0)", eval_thick_trajectory(z_cc, H_LOCAL_EXACT, -ALPHA_BINGHAM, False)),
        ("Thick-Seam Zener +zeta_sat (k=0)",      eval_thick_trajectory(z_cc, 72.307, +ZETA_SAT, False)),
    ]

    c2_pl = float(np.sum(((cc_models[0][1] - h_cc) / err_cc) ** 2))
    print("[Stage II - Out-of-Sample 31-Point Cosmic Chronometers H(z) Audit (Sec. 8.2, Table 7, nu = 31)]")
    hdr = f"{'Model / Tier II Branch':39s} | {'chi^2':7s} | {'chi^2/nu':8s} | {'Delta_chi^2':11s} | {'p-value'}"
    print(hdr)
    print("-" * len(hdr))

    c2_map = {}
    for mname, h_pred in cc_models:
        c2 = float(np.sum(((h_pred - h_cc) / err_cc) ** 2))
        c2_nu = c2 / nu_dof
        dc2 = c2 - c2_pl
        pval = float(chi2_dist.sf(c2, nu_dof))
        c2_map[mname] = (c2, dc2, c2_nu, pval)
        print(f"{mname:39s} | {c2:7.2f} | {c2_nu:8.2f} | {dc2:+11.2f} | {pval:7.2f}")

    # Assertions verifying Section 8.2 Table 7 and Section 8.3.1-8.3.2 benchmarks
    assert abs(c2_pl - 14.89) < 0.02
    assert abs(c2_map["Thin-Seam Pure Elastic w=-1 (k=0)"][0] - 14.94) < 0.02
    assert abs(c2_map["Thin-Seam Pure Elastic w=-1 (k=0)"][1] - 0.06) < 0.02
    assert abs(c2_map["Thin-Seam 2B Zener r_I=1 (k=0)"][0] - 15.32) < 0.02
    assert abs(c2_map["Thin-Seam 2B Zener r_0=1 (k=0)"][0] - 15.38) < 0.02
    assert abs(c2_map["Static Thick-Seam Bingham Ceil. (k=0)"][0] - 27.67) < 0.08
    assert abs(c2_map["Static Thick-Seam Bingham Ceil. (k=0)"][1] - 12.78) < 0.08
    assert round(dz_theo, 3) == 0.082 and round(om_de_inf_bingham, 3) == 0.720

    print("=" * 110)

    # --- 5. TWO-PANEL PUBLICATION FIGURE ---
    z_eval = np.linspace(0.0, 2.4, 500)
    H_lcdm = eval_planck_trajectory(z_eval)
    H_shoes = eval_shoes_reference(z_eval)
    H_sf = eval_unbraked_superfluid(z_eval)
    H_tb = eval_thick_trajectory(z_eval, H_LOCAL_EXACT, -ALPHA_BINGHAM, False)
    H_tz = eval_thick_trajectory(z_eval, 72.307, +ZETA_SAT, True)
    H_r0 = eval_thin_or_p3_trajectory(z_eval, 66.330, P_C, 1.0, False)
    H_rI = eval_thin_or_p3_trajectory(z_eval, 66.457, P_C, R0_PRIMORDIAL_EQUIP, False)
    H_w1 = eval_thin_or_p3_trajectory(z_eval, 67.472, P_C, 0.0, False)
    H_p3 = eval_thin_or_p3_trajectory(z_eval, 69.621, P_C, 1.0, True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Expansion History H(z) Across Tier II Branches & 31 Cosmic Chronometers
    ax1.axvspan(
        Z_TRANS - WIDTH, Z_TRANS + WIDTH, color="crimson", alpha=0.09,
        label=rf"Jamming Window ($z_{{\mathrm{{trans}}}} = {Z_TRANS} \pm {WIDTH}$)",
    )
    ax1.axvline(Z_TRANS, color="crimson", ls=":", lw=1.5, alpha=0.65)
    ax1.errorbar(
        z_cc, h_cc, yerr=err_cc, fmt="o", color="slategray", alpha=0.65,
        capsize=2.8, markersize=4.4, label=r"31 Cosmic Chronometers ($G_{\mathrm{local}} \equiv G_0$)", zorder=3,
    )
    ax1.plot(z_eval, H_lcdm, "k--", lw=2.0, label=rf"Planck 2018 $\Lambda$CDM ($H_0 = {H0_PLANCK}$, $\chi^2_{{\mathrm{{CC}}}} = 14.89$)")
    ax1.plot(z_eval, H_r0, color="darkgreen", lw=2.3, label=r"Thin-Seam 2B Zener ($H_0 = 66.33\mathrm{-}66.46$, $\chi^2_{\mathrm{CC}} = 15.32\mathrm{-}15.38$)")
    ax1.plot(z_eval, H_p3, color="royalblue", ls="-.", lw=2.0, label=r"Pre-Rec $p=3$ 2B Zener ($H_0 = 69.62$, $\chi^2_{\mathrm{CC}} = 16.51$)")
    ax1.plot(z_eval, H_shoes, "g:", lw=1.8, label=rf"SH0ES Distance Ladder ($H_0 = {H0_SHOES} \pm 1.04$)")
    ax1.plot(
        z_eval, H_sf, color="darkorange", ls="-.", lw=1.7, alpha=0.85,
        label=rf"Unbraked Epoch I Superfluid ($H_{{\mathrm{{fast}}}} = {H_FAST_EXACT:.2f}$, $\Omega_m^{{(\mathrm{{I}})}} = {P_C:.4f}$)",
    )
    ax1.plot(
        z_eval, H_tb, "r-", lw=2.6,
        label=rf"Thick-Seam Bingham ($H_0 = {H_tb[0]:.2f}$, $\Omega_m^{{\mathrm{{eff}}}} = {OM_EFF_0:.4f}$, $\chi^2_{{\mathrm{{CC}}}} = 27.67$)",
    )

    ax1.set_xlim(0.0, 2.0)
    ax1.set_ylim(58.0, 238.0)
    ax1.set_xlabel(r"Redshift $z$", fontsize=11.3)
    ax1.set_ylabel(r"$H(z)$ [$\mathrm{km\,s^{-1}\,Mpc^{-1}}$]", fontsize=11.3)
    ax1.set_title(r"(a) Direct-Sum Expansion Trajectories & Cosmic Chronometers", fontsize=11.5, fontweight="bold")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.94)

    # Panel (b): Fractional Expansion Shift H(z) / H_Planck(z) - 1 [%] Isolating Jamming Braking
    pct_sf = (H_sf / H_lcdm - 1.0) * 100.0
    pct_tb = (H_tb / H_lcdm - 1.0) * 100.0
    pct_tz = (H_tz / H_lcdm - 1.0) * 100.0
    pct_p3 = (H_p3 / H_lcdm - 1.0) * 100.0
    pct_w1 = (H_w1 / H_lcdm - 1.0) * 100.0
    pct_r0 = (H_r0 / H_lcdm - 1.0) * 100.0
    pct_rI = (H_rI / H_lcdm - 1.0) * 100.0

    ax2.axvspan(Z_TRANS - WIDTH, Z_TRANS + WIDTH, color="crimson", alpha=0.09)
    ax2.axvline(Z_TRANS, color="crimson", ls=":", lw=1.6, label=rf"Percolation Midpoint ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")
    ax2.axhline(0.0, color="black", ls="--", lw=1.4, label=r"Planck 2018 $\Lambda$CDM Baseline")
    ax2.plot(z_eval, pct_sf, color="darkorange", ls="-.", lw=1.7, label=r"Unbraked Thick-Seam Ceiling ($H_{\mathrm{fast}} = 75.61$)")
    ax2.plot(z_eval, pct_tb, "r-", lw=2.5, label=r"Thick-Seam Bingham ($75.61 \to 73.61$, $w_{\mathrm{eff}}(0) = -1.036$)")
    ax2.plot(z_eval, pct_tz, color="chocolate", ls="--", lw=2.0, label=r"Thick-Seam Zener $+\zeta_{\mathrm{sat}}$ ($74.27 \to 72.31$, Convex)")
    ax2.plot(z_eval, pct_p3, color="royalblue", ls="-.", lw=2.1, label=r"Pre-Rec $p=3$ 2B Zener ($H_0 = 69.62$, $k=1$)")
    ax2.plot(z_eval, pct_w1, color="teal", ls=":", lw=1.9, label=r"Thin-Seam Pure Elastic $w=-1$ ($H_0 = 67.47$)")
    ax2.fill_between(z_eval, pct_r0, pct_rI, color="seagreen", alpha=0.25)
    ax2.plot(z_eval, pct_r0, color="darkgreen", lw=2.2, label=r"Thin-Seam 2B Zener $[r_0,r_{\mathrm{I}}]=1$ ($66.33\mathrm{-}66.46$)")

    ax2.set_xlim(0.0, 2.4)
    ax2.set_ylim(-3.2, 17.6)
    ax2.set_xlabel(r"Redshift $z$", fontsize=11.3)
    ax2.set_ylabel(r"Fractional Shift $H(z) / H_{\mathrm{Planck}}(z) - 1$ [%]", fontsize=11.1)
    ax2.set_title(r"(b) $C^\infty$ Percolation Braking & Zener Thawing Split (Eq. 105)", fontsize=11.5, fontweight="bold")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", ncol=2, fontsize=6.9, columnspacing=0.9, framealpha=0.95)

    fig.tight_layout()
    for fname in ("Hubble_Transition_Updated.pdf", "Hubble_Transition_Updated.png"):
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved 'Hubble_Transition_Updated.pdf' and 'Hubble_Transition_Updated.png'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_hubble_transition_audit()
