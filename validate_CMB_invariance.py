#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

import math
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import quad, solve_ivp, trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import expit

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v11): DIRECT-SUM CMB CONSISTENCY & LENSING AUDIT
# Canonical Module: ved_sec7_10_cmb_consistency_audit.py
#
# Synchronized with main_updated_v6_8-v11.tex:
#   - Sec. 7.2.2 (Eqs. 72-73), Sec. 7.10.1-7.10.2 (Eqs. 97-98) & Sec. 8.3.1
#     (Eqs. 105-107): Simultaneous 64-node Gauss-Laguerre Fermi-Dirac Massive-Nu
#     Quadrature (sum m_nu = 0.06 eV, post-BBN dielectric saturation z_c = 1.5e6
#     preserving G_BBN === G_0, Eq. 101) at fixed reference z_* = 1089.90:
#       * Static Thick-Seam Bingham: H_fast = 75.61 -> H_local = 73.61 km/s/Mpc,
#         omega_m = 0.1464, omega_cb = 0.1458, omega_b = 0.02287 (Eqs. 64, 66),
#         r_s(z_*) = 129.92 Mpc (-10.05%), r_d = 132.30 Mpc (-10.06%),
#         chi_*(z_*) = 12,479.4 Mpc, Delta_theta_*/theta_Planck = 0.000%.
#       * Hashin-Shtrikman Thin-Seam Floor (chi_g === 0) & Pre-Rec p = 3
#         Triple-Junction Unpinning (Secs. 7.10.4-7.10.5 & Table 5):
#         H_0 = 66.33-67.47 km/s/Mpc (r_d = 147.55-149.29 Mpc) on Thin-Seam;
#         H_0 = 69.62-70.78 km/s/Mpc (r_d = 142.31-143.05 Mpc) on Pre-Rec p = 3.
#   - Sec. 7.6.2 (Eq. 91): Non-Relativistic Clustering-Matter Equality
#     (1 + z_eq = omega_cb / omega_r = 3485, z_eq = 3484 vs. Planck 3402;
#     1.034x 3D galaxy-survey P(k/h) turnover; preserved ell_eq = k_eq * chi_*).
#   - Sec. 7.6.3 (Eq. 92) & Sec. 7.10.2: Constant-Mass Silk Damping
#     (g_early^-1/4 = 0.9522 [-4.78%]; 0.9602 w/ full Kaiser baryon loading ->
#     auxiliary tilt n_s = 0.989), Peebles 3-Level Recombination & Planck PR4
#     Thomson-to-Hubble Gate (-7.3% bare, -8.14% fixed-X_e, +4.5% Peebles X_e
#     -> net -4.0% dkappa/H on Thick-Seam vs. 0.00% Thin-Seam / -0.7% Pre-Rec),
#     and Limber CMB Lensing Potential C_L^{phiphi} (A_lens^{phiphi} ~ 1.00
#     across L = 200-400; 0.92, 1.00, 1.05 at L = 60, 250, 800).
# =============================================================================

# --- 1. FUNDAMENTAL CONSTANTS & PLANCK 2018 REFERENCE ANCHORS ---
C_LIGHT = 299792.458
C_MS = 2.99792458e8
HBAR_JS = 1.054571817e-34
KB_JK = 1.380649e-23
KB_EV = 8.617333262e-5
EV_J = 1.602176634e-19
ME_KG = 9.1093837015e-31
MP_KG = 1.67262192369e-27
G_SI = 6.67430e-11
H100_S = 1.0e5 / 3.0856775814913673e22

T_CMB = 2.7255
N_EFF = 3.046
OMEGA_R_TOT = 4.1837e-5
OMEGA_GAMMA = OMEGA_R_TOT / (1.0 + 0.22710731766 * N_EFF)

ALPHA_IR_INV = 137.035999                           # Frozen Thomson anchor (Eq. 38)
H0_PLANCK = 67.36
H_PL_100 = H0_PLANCK / 100.0
OMEGA_M_PLANCK = 0.3153
OMEGA_B_PLANCK = 0.02237
WM_PLANCK_TAB1 = 0.1430                             # Planck 2018 Table 1 physical matter density (Sec. 7.1.2)
WM_PLANCK_OMH2 = OMEGA_M_PLANCK * (H_PL_100 ** 2)   # 0.143065 (fixed-Om_m grid)
OMEGA_NU_BENCH = 0.00064                            # Minimal 0.06 eV massive-nu benchmark (Eq. 64)
R_S_STAR_PLANCK_TAB = 144.43                        # Mpc (Eq. 97)
R_D_PLANCK_TAB = 147.09                             # Mpc (Eq. 97 & Table 5)
THETA_STAR_TARGET = 0.01041068                      # Reference z_* = 1089.90 quadrature target (100*theta_* = 1.0411)
NS_PLANCK = 0.9649
K_PIV = 0.05

Z_STAR = 1089.90                                    # Fixed reference recombination redshift (Secs. 1.2, 7.2.2, 7.10.1)
Z_DRAG = 1059.94
A_STAR = 1.0 / (1.0 + Z_STAR)
A_DRAG = 1.0 / (1.0 + Z_DRAG)

# 64-node Gauss-Laguerre Fermi-Dirac phase-space integral for sum(m_nu) = 0.06 eV
XS_LAG, WS_LAG = np.polynomial.laguerre.laggauss(64)
C_NU = 180.0 * 1.202056903159594 / (7.0 * (np.pi ** 4))
KB_TNU0_EV = KB_EV * ((4.0 / 11.0) ** (1.0 / 3.0)) * T_CMB
Y_NU0 = (0.06 / KB_TNU0_EV) * ((3.0 / N_EFF) ** 0.25)
OMEGA_NU_REL_1 = (OMEGA_R_TOT - OMEGA_GAMMA) / 3.0
OMEGA_NU_REL_2 = 2.0 * OMEGA_NU_REL_1
OMEGA_NU_MASSIVE_0 = float(OMEGA_NU_REL_1 * C_NU * Y_NU0)  # 0.0006452 (~0.00064, Eq. 64)


def f_fd_norm(y):
    """Normalized Fermi-Dirac energy density ratio rho_nu(y) / rho_nu,rel."""
    y_arr = np.atleast_1d(y)
    X, W = XS_LAG[None, :], WS_LAG[None, :]
    val = (8.0 / 7.0) * (15.0 / (np.pi ** 4)) * np.sum(
        W * (X ** 2) * np.sqrt((X ** 2) + (y_arr[:, None] ** 2)) / (1.0 + np.exp(-X)), axis=1
    )
    return float(val[0]) if np.ndim(y) == 0 else val


A_NU_TAB = np.concatenate([[0.0], np.geomspace(1.0e-8, 1.0, 1000)])
FD_SPLINE = CubicSpline(A_NU_TAB, f_fd_norm(Y_NU0 * A_NU_TAB))

# VED Topological & Rheological Invariants (Secs. 2.3, 3.2.2, 5.1, 7.1-7.2 & 8.3)
P_C = 0.311608                                      # Simple Cubic site percolation (Eq. 12 / Eq. 61)
TAU_CRIT = 1.0 / (2.0 * np.pi)                      # Frenkel spinodal limit (Eq. 4)
SAFETY_MARGIN = 1.0 - 2.0 / ALPHA_IR_INV            # Radiative safety factor (Eqs. 38, 46)
ZETA_SAT = TAU_CRIT * SAFETY_MARGIN                 # 0.1568321 interfacial capacity (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0                        # 0.0522774 thick-seam pinned load (Eq. 76)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)                 # 0.9735105 viscous braking factor (Eq. 78)

Y_MAX = 0.418 / 2.0                                 # 0.2090 percolation compliance (Eq. 15)
DELTA_GEO = 0.225                                   # sin(theta_C) thick-seam ansatz (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)               # 0.177975 compliance shift (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)                   # 1.216508 Epoch I thick-seam ceiling (Eq. 71)
CHI_EARLY = G_EARLY - 1.0                           # 0.216508
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO            # 0.1074296 Bingham creep exponent (Eq. 26)

Z_TRANS_EXACT = (2.0 * (1.0 - P_C) / P_C) ** (1.0 / 3.0) - 1.0  # 0.640914 (Eq. 14)
Z_TRANS = 0.641                                     # Reference percolation midpoint (Sec. 8.3.1)
WIDTH = 0.082                                       # Jacobian transition width (Eq. 107)
Z_C = 1.5e6                                         # Post-BBN dielectric saturation benchmark (Eq. 99)
A_C = 1.0 / (1.0 + Z_C)


def make_jam_spline(z_tr):
    i_inf, _ = quad(lambda z: float(expit((z_tr - z) / WIDTH)) / (1.0 + z), 0.0, np.inf, epsrel=1.0e-13)
    z_sp = np.linspace(0.0, 35.0, 12000)
    s_sp = expit((z_tr - z_sp) / WIDTH)
    ig = s_sp / (1.0 + z_sp)
    cum = np.zeros_like(z_sp)
    cum[1:] = np.cumsum(0.5 * (ig[:-1] + ig[1:]) * np.diff(z_sp))
    return float(i_inf), CubicSpline(z_sp, cum)


_I_INF_REF, _I_SPL_REF = make_jam_spline(Z_TRANS)
_I_INF_EX, _I_SPL_EX = make_jam_spline(Z_TRANS_EXACT)

# Note: binary '*' kept at line ends to prevent paste corruption into '-'
F_DE_INF = float(np.exp(-CREEP_COEFF * _I_INF_REF))
S_AT_0 = float(expit(Z_TRANS / WIDTH))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))


# --- 2. OVERFLOW-SAFE SCALE-FACTOR QUADRATURE KERNELS ---
def a4_rho_matter_rad(a, omega_m_val):
    """Returns a^4 * [rho_cb(a) + rho_rad_active(a)] / rho_crit(100), C^2-smooth down to a = 0."""
    omega_cb = omega_m_val - OMEGA_NU_MASSIVE_0
    f_nu = float(FD_SPLINE(a))
    return (OMEGA_GAMMA + OMEGA_NU_REL_2) + OMEGA_NU_REL_1 * f_nu + omega_cb * a


def cs_over_c_a(a, wb_val):
    """Baryon-photon plasma sound speed c_s(a) / c at constant intra-grain m_e, m_p (Eq. 88)."""
    r_b = (3.0 * wb_val / (4.0 * OMEGA_GAMMA)) * a
    return 1.0 / np.sqrt(3.0 * (1.0 + r_b))


def build_planck_a2H(wm_val=WM_PLANCK_TAB1):
    mr0 = a4_rho_matter_rad(1.0, wm_val) / (H_PL_100 ** 2)
    ol = 1.0 - mr0
    return lambda a: H0_PLANCK * np.sqrt((a4_rho_matter_rad(a, wm_val) / (H_PL_100 ** 2)) + ol * (a ** 4))


def build_thick_bingham_trajectory(H_fast_val):
    """Direct-Sum single-metric Static Thick-Seam Bingham trajectory a^2 H(a) (Eqs. 105-106)."""
    H_loc = H_fast_val * B_VISC
    hf = H_fast_val / 100.0
    hl = H_loc / 100.0

    wm_v = P_C * (hf ** 2) / G_EARLY
    wcb_v = wm_v - OMEGA_NU_MASSIVE_0
    wb_v = ZETA_SAT * wcb_v

    a4_mr_0 = a4_rho_matter_rad(1.0, wm_v)
    mr_0 = a4_mr_0 / (hl ** 2)
    or_0_rel = OMEGA_R_TOT / (hl ** 2)
    x_0 = a4_mr_0 * (A_C ** 4) / OMEGA_R_TOT
    g_pol_0 = 1.0 + CHI_G_0 / np.sqrt(1.0 + (x_0 ** 2))

    c_i = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * or_0_rel
    om_de_0 = (
        1.0 - g_pol_0 * mr_0 - DELTA_OMEGA * S_AT_0 - c_i * (1.0 - S_AT_0)
    ) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
    dom_lat = c_i - om_de_0 * F_DE_INF

    def a2_H_ved(a):
        if a <= 0.0:
            # Above post-BBN saturation crossover (a << A_C): g_pol -> 1.0 (G_BBN === G_0, Eq. 101)
            return H_loc * np.sqrt(or_0_rel)
        z = (1.0 / a) - 1.0
        s_val = float(expit((Z_TRANS - z) / WIDTH))
        chi_g = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
        a4_mr = a4_rho_matter_rad(a, wm_v)
        gp = 1.0 + chi_g * (a ** 4) / np.sqrt((a ** 8) + ((a4_mr / OMEGA_R_TOT) ** 2) * (A_C ** 8))
        iz = _I_INF_REF if z >= 35.0 else float(_I_SPL_REF(z))
        fde = float(np.exp(-CREEP_COEFF * iz))
        a4_e2 = (
            gp * (a4_mr / (hl ** 2))
            + DELTA_OMEGA * s_val * a
            + (om_de_0 * fde + dom_lat * (1.0 - s_val)) * (a ** 4)
        )
        return H_loc * np.sqrt(a4_e2)

    return a2_H_ved, H_loc, wm_v, wcb_v, wb_v


def build_thin_or_p3_a2H(H0_val, om0=P_C, r0_2b=0.0, wb_override=None, rad_p3=False):
    """Covariantly conserved Thin-Seam Floor or Pre-Rec p=3 Triple-Junction trajectory a^2 H(a)."""
    h = H0_val / 100.0
    wm_v = om0 * (h ** 2)
    wcb_v = wm_v - OMEGA_NU_MASSIVE_0
    wb_v = wb_override if wb_override is not None else (ZETA_SAT * (wm_v - OMEGA_NU_BENCH))
    or_0_rel = OMEGA_R_TOT / (h ** 2)

    def _gp_a(a):
        if a <= 0.0 or (not rad_p3):
            return 1.0
        z = (1.0 / a) - 1.0
        sv = float(expit((Z_TRANS_EXACT - z) / WIDTH))
        fr = OMEGA_R_TOT / (OMEGA_R_TOT + wcb_v * a)
        a4_mr = OMEGA_R_TOT + wcb_v * a
        return float(1.0 + CHI_EARLY * (fr ** 3) * (1.0 - sv) * (a ** 4) / np.sqrt((a ** 8) + ((a4_mr / OMEGA_R_TOT) ** 2) * (A_C ** 8)))

    mr_0 = a4_rho_matter_rad(1.0, wm_v) / (h ** 2)
    om_de_0 = 1.0 - _gp_a(1.0) * mr_0

    def a2_H_fn(a):
        if a <= 0.0:
            return H0_val * np.sqrt(or_0_rel)
        z = (1.0 / a) - 1.0
        iz = _I_INF_EX if z >= 35.0 else float(_I_SPL_EX(z))
        fde = float((1.0 + r0_2b * np.exp(3.0 * ZETA_SAT * iz)) / (1.0 + r0_2b))
        a4_e2 = _gp_a(a) * (a4_rho_matter_rad(a, wm_v) / (h ** 2)) + om_de_0 * fde * (a ** 4)
        return H0_val * np.sqrt(a4_e2)

    return a2_H_fn, wm_v, wcb_v, wb_v


# --- 3. SILK DAMPING, PEEBLES 3-LEVEL RECOMBINATION & LIMBER CMB LENSING ---
def silk_damping_kD_inv_sq_rel(wb_val, a2H_fn):
    """Kaiser (1983) / Hu-Sugiyama comoving photon-diffusion variance integral at constant sigma_T."""
    def integ(a):
        r_b = (3.0 * wb_val / (4.0 * OMEGA_GAMMA)) * a
        pol_visc = (r_b ** 2 + (16.0 / 15.0) * (1.0 + r_b)) / ((1.0 + r_b) ** 2)
        return C_LIGHT * (a ** 2) * pol_visc / (wb_val * a2H_fn(a))
    return float(quad(integ, 0.0, A_STAR, points=[A_C], epsrel=1.0e-10)[0])


def solve_peebles_recombination_xe(a2H_fn, wb_val, y_he=0.2451, z_ini=1650.0, z_end=700.0):
    """Integrates Peebles 3-level non-equilibrium H recombination (RECFAST Case-B fudge = 1.14)."""
    e_ion_j = 13.59843449 * EV_J
    e_2s_j = 0.75 * e_ion_j
    lam_2s = 8.22458
    lam_lya = (2.0 * math.pi * HBAR_JS * C_MS) / e_2s_j
    rho_crit_100 = 3.0 * (H100_S ** 2) / (8.0 * math.pi * G_SI)
    n_H0 = (wb_val * rho_crit_100) * (1.0 - y_he) / MP_KG

    def saha_xp(z):
        T = T_CMB * (1.0 + z)
        nH = n_H0 * ((1.0 + z) ** 3)
        rhs = ((ME_KG * KB_JK * T / (2.0 * math.pi * (HBAR_JS ** 2))) ** 1.5 / nH) * math.exp(-e_ion_j / (KB_JK * T))
        return (1.0 - 1.0 / rhs) if rhs > 1.0e8 else 0.5 * (math.sqrt(rhs ** 2 + 4.0 * rhs) - rhs)

    def alpha_B(T):
        t4 = T / 1.0e4
        return 1.14 * 1.0e-19 * (4.309 * (t4 ** (-0.6166))) / (1.0 + 0.6703 * (t4 ** 0.5300))

    def ode_x(x, y):
        zp1 = math.exp(-max(min(x, 0.0), -10.0))
        a = 1.0 / zp1
        xe = float(np.clip(y[0], 1.0e-9, 0.9999999))
        T = T_CMB * zp1
        nH = n_H0 * (zp1 ** 3)
        Hz_si = (a2H_fn(a) / (a ** 2)) * (H100_S / 100.0)
        ab = alpha_B(T)
        beta_B = ab * ((ME_KG * KB_JK * T / (2.0 * math.pi * (HBAR_JS ** 2))) ** 1.5) * math.exp(-0.25 * e_ion_j / (KB_JK * T))
        K_lya = (lam_lya ** 3) / (8.0 * math.pi * Hz_si)
        n1s = max((1.0 - xe) * nH, 1.0e-30)
        C_peeb = (1.0 + K_lya * lam_2s * n1s) / (1.0 + K_lya * (lam_2s + beta_B) * n1s)
        dxe_dt = C_peeb * (beta_B * (1.0 - xe) * math.exp(-e_2s_j / (KB_JK * T)) - nH * ab * (xe ** 2))
        return [dxe_dt / Hz_si]

    x_ini, x_end = -math.log(1.0 + z_ini), -math.log(1.0 + z_end)
    x_eval = np.linspace(x_ini, x_end, 2200)
    sol = solve_ivp(
        ode_x, (x_ini, x_end), [saha_xp(z_ini)], t_eval=x_eval,
        method="Radau", first_step=1.0e-4, max_step=0.005, rtol=1.0e-9, atol=1.0e-12,
    )
    return (np.exp(-x_eval) - 1.0)[::-1], sol.y[0, ::-1]


def eisenstein_hu_transfer(k_mpc, wm_val, wb_val, g_early_val=1.0):
    t27 = T_CMB / 2.7
    fb = wb_val / wm_val
    s_mpc = (44.5 * np.log(9.83 / wm_val) / np.sqrt(1.0 + 10.0 * (wb_val ** 0.75))) / np.sqrt(g_early_val)
    ag = 1.0 - 0.328 * np.log(431.0 * wm_val) * fb + 0.38 * np.log(22.3 * wm_val) * (fb ** 2)
    geff = np.sqrt(g_early_val) * wm_val * (ag + (1.0 - ag) / (1.0 + (0.43 * k_mpc * s_mpc) ** 4))
    q = k_mpc * (t27 ** 2) / geff
    L0 = np.log(2.0 * np.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return L0 / (L0 + C0 * (q ** 2))


def evaluate_limber_lensing_ratios(L_grid, a2H_pl, a2H_tb, a2H_r0, wm_tb, wb_tb, wm_r0, wb_r0, ns_tb):
    """Evaluates Limber CMB lensing spectrum ratio C_L^{phiphi} / C_L^{phiphi,Planck} (Sec. 7.6.3)."""
    z_l = np.concatenate([[0.0], np.geomspace(1.0e-3, Z_STAR, 1100)])
    a_l = 1.0 / (1.0 + z_l)
    x_l = -np.log(1.0 + z_l)

    def _branch_lensing_prep(a2H_fn, h0, om_phys, wm_v, wb_v, ns_v, mode="std"):
        Hz_arr = np.array([a2H_fn(av) / (av ** 2) for av in a_l])
        invH = C_LIGHT / Hz_arr
        chi_a = np.concatenate([[0.0], np.cumsum(0.5 * (invH[:-1] + invH[1:]) * np.diff(z_l))])

        def ode_g(x, y):
            a = math.exp(x)
            z = (1.0 / a) - 1.0
            eps = 1.0e-5
            ap, am = math.exp(x + eps), math.exp(x - eps)
            Hp = a2H_fn(ap) / (ap ** 2)
            Hm = a2H_fn(am) / (am ** 2)
            Hz = a2H_fn(a) / (a ** 2)
            dlnh = (math.log(Hp) - math.log(Hm)) / (2.0 * eps)
            ztr = Z_TRANS if mode == "thick" else Z_TRANS_EXACT
            sv = float(expit((ztr - z) / WIDTH))
            eta = (P_C - ((math.sqrt(P_C) * (1.0 - sv) - math.sqrt(P_C - ZETA_SAT) * sv) ** 2)) if mode != "std" else 0.0
            gp = (1.0 / (1.0 - DELTA_EFF * (1.0 - sv))) if mode == "thick" else 1.0
            src = 1.5 * gp * om_phys * ((h0 / Hz) ** 2) * ((1.0 + z) ** 3)
            return [y[1], -(2.0 * (1.0 + eta ** 2) + dlnh) * y[1] + src * y[0]]

        a_ini = 1.0e-2
        sol_g = solve_ivp(ode_g, (math.log(a_ini), 0.0), [a_ini, a_ini], dense_output=True, rtol=1.0e-10, atol=1.0e-12)
        d_arr = sol_g.sol(x_l)[0]
        if mode == "thick":
            gp_l = 1.0 / (1.0 - DELTA_EFF * (1.0 - expit((Z_TRANS - z_l) / WIDTH)))
            phi_fac = (gp_l / G_EARLY) * (1.0 + z_l) * d_arr
            ge_v = G_EARLY
        else:
            phi_fac = (1.0 + z_l) * d_arr
            ge_v = 1.0
        return chi_a, phi_fac, wm_v, wb_v, ns_v, ge_v

    om_phys_tb = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))
    prep_pl = _branch_lensing_prep(a2H_pl, H0_PLANCK, OMEGA_M_PLANCK, WM_PLANCK_OMH2, OMEGA_B_PLANCK, NS_PLANCK, "std")
    prep_tb = _branch_lensing_prep(a2H_tb, 75.6129 * B_VISC, om_phys_tb, wm_tb, wb_tb, ns_tb, "thick")
    prep_r0 = _branch_lensing_prep(a2H_r0, 66.331, P_C, wm_r0, wb_r0, NS_PLANCK, "thin_2bz")

    def _cl(Lv, prep):
        chi_a, pf, wm_v, wb_v, ns_v, ge_v = prep
        chi_s = chi_a[-1]
        m = (chi_a > 1.0) & (chi_a < chi_s)
        ch = chi_a[m]
        km = (Lv + 0.5) / ch
        tk = eisenstein_hu_transfer(km, wm_v, wb_v, ge_v)
        p_phi = ((km / K_PIV) ** (ns_v - 1.0)) * ((tk * pf[m]) ** 2)
        w_l = ((chi_s - ch) / (chi_s * ch)) ** 2
        return float(trapezoid(ch * w_l * p_phi, ch) / ((Lv + 0.5) ** 3))

    rat_tb = np.array([_cl(Lv, prep_tb) / _cl(Lv, prep_pl) for Lv in L_grid])
    rat_r0 = np.array([_cl(Lv, prep_r0) / _cl(Lv, prep_pl) for Lv in L_grid])
    return rat_tb, rat_r0


# --- 4. MAIN CONSOLIDATED AUDIT EXECUTION ---
def run_cmb_consistency_audit():
    print("=" * 110)
    print("VACUUM ELASTODYNAMICS (v6.8-v11): DIRECT-SUM CMB ACOUSTIC, RECOMBINATION & LENSING AUDIT (SECS. 7.6 & 7.10)")
    print("=" * 110)

    a2H_pl_t1 = build_planck_a2H(WM_PLANCK_TAB1)
    a2H_pl_om = build_planck_a2H(WM_PLANCK_OMH2)

    rs_pl, _ = quad(lambda a: C_LIGHT * cs_over_c_a(a, OMEGA_B_PLANCK) / a2H_pl_t1(a), 0.0, A_STAR, epsrel=1.0e-11)
    rd_pl, _ = quad(lambda a: C_LIGHT * cs_over_c_a(a, OMEGA_B_PLANCK) / a2H_pl_t1(a), 0.0, A_DRAG, epsrel=1.0e-11)
    chi_pl, _ = quad(lambda z: C_LIGHT * ((1.0 + z) ** (-2)) / a2H_pl_t1(1.0 / (1.0 + z)), 0.0, Z_STAR, epsrel=1.0e-11)

    # Simultaneous root solve for H_fast on Static Thick-Seam Bingham (Eqs. 72-73 & 97-98)
    def theta_residual(H_fast_trial):
        a2H_v, _, _, _, wb_v = build_thick_bingham_trajectory(H_fast_trial)
        rs_v, _ = quad(lambda a: C_LIGHT * cs_over_c_a(a, wb_v) / a2H_v(a), 0.0, A_STAR, points=[A_C], epsrel=1.0e-11)
        chi_v, _ = quad(lambda z: C_LIGHT * ((1.0 + z) ** (-2)) / a2H_v(1.0 / (1.0 + z)), 0.0, Z_STAR, epsrel=1.0e-11)
        return (rs_v / chi_v) - THETA_STAR_TARGET

    H_FAST_SOL = brentq(theta_residual, 70.0, 80.0, xtol=1.0e-10)
    a2H_ved, H_LOCAL_SOL, WM_VED, WCB_VED, WB_VED = build_thick_bingham_trajectory(H_FAST_SOL)
    assert abs(a2H_ved(1.0) / H_LOCAL_SOL - 1.0) < 1.0e-12, f"E^2(0) != 1: {a2H_ved(1.0) / H_LOCAL_SOL}"

    rs_ved, _ = quad(lambda a: C_LIGHT * cs_over_c_a(a, WB_VED) / a2H_ved(a), 0.0, A_STAR, points=[A_C], epsrel=1.0e-11)
    rd_ved, _ = quad(lambda a: C_LIGHT * cs_over_c_a(a, WB_VED) / a2H_ved(a), 0.0, A_DRAG, points=[A_C], epsrel=1.0e-11)
    chi_ved, _ = quad(lambda z: C_LIGHT * ((1.0 + z) ** (-2)) / a2H_ved(1.0 / (1.0 + z)), 0.0, Z_STAR, epsrel=1.0e-11)
    theta_ved = rs_ved / chi_ved
    err_theta_pct = (theta_ved / THETA_STAR_TARGET - 1.0) * 100.0

    rs_shift_pct = (round(rs_ved, 2) / R_S_STAR_PLANCK_TAB - 1.0) * 100.0
    rd_shift_pct = (round(rd_ved, 2) / R_D_PLANCK_TAB - 1.0) * 100.0

    # Solve Thin-Seam Floor & Pre-Rec p=3 acoustic locks on same fixed-Om_m Planck reference grid
    rs_pl_om, _ = quad(lambda a: C_LIGHT * cs_over_c_a(a, OMEGA_B_PLANCK) / a2H_pl_om(a), 0.0, A_STAR, epsrel=1.0e-11)
    chi_pl_om, _ = quad(lambda z: C_LIGHT * ((1.0 + z) ** (-2)) / a2H_pl_om(1.0 / (1.0 + z)), 0.0, Z_STAR, epsrel=1.0e-11)
    theta_pl_om = rs_pl_om / chi_pl_om
    a_drag_cal = 1.0 / (1.0 + brentq(
        lambda zd: quad(lambda a: C_LIGHT * cs_over_c_a(a, OMEGA_B_PLANCK) / a2H_pl_om(a), 0.0, 1.0 / (1.0 + zd), epsrel=1.0e-11)[0] - R_D_PLANCK_TAB,
        1055.0, 1065.0,
    ))
    r0_from_rI1 = float(np.exp(-3.0 * ZETA_SAT * _I_INF_EX))

    def solve_thin_h0(om0=P_C, r0_2b=0.0, wb_ov=None, rad_p3=False):
        def _obj(h0_tr):
            fn, _, _, wb_t = build_thin_or_p3_a2H(h0_tr, om0, r0_2b, wb_ov, rad_p3)
            rs_t, _ = quad(lambda a: C_LIGHT * cs_over_c_a(a, wb_t) / fn(a), 0.0, A_STAR, points=[A_C], epsrel=1.0e-11)
            ch_t, _ = quad(lambda z: C_LIGHT * ((1.0 + z) ** (-2)) / fn(1.0 / (1.0 + z)), 0.0, Z_STAR, epsrel=1.0e-11)
            return (rs_t / ch_t) - theta_pl_om
        h0_s = brentq(_obj, 60.0, 75.0, xtol=1.0e-9)
        fn, wm_t, wcb_t, wb_t = build_thin_or_p3_a2H(h0_s, om0, r0_2b, wb_ov, rad_p3)
        rd_t, _ = quad(lambda a: C_LIGHT * cs_over_c_a(a, wb_t) / fn(a), 0.0, a_drag_cal, points=[A_C], epsrel=1.0e-11)
        return h0_s, fn, wm_t, wcb_t, wb_t, rd_t

    h0_w1, a2H_w1, wm_w1, _, wb_w1, rd_w1 = solve_thin_h0(P_C, 0.0, None, False)
    h0_rI, a2H_rI, wm_rI, _, wb_rI, rd_rI = solve_thin_h0(P_C, r0_from_rI1, None, False)
    h0_r0, a2H_r0, wm_r0, _, wb_r0, rd_r0 = solve_thin_h0(P_C, 1.0, None, False)
    h0_p3, a2H_p3, wm_p3, _, wb_p3, rd_p3 = solve_thin_h0(P_C, 1.0, 0.02237, True)

    print("[Test 1 - Simultaneous Direct-Sum Acoustic Angle Lock Across Tier II Branches (Eqs. 72-73, 97-98, Table 5)]")
    print(f"  Thick-Seam Bingham Lock:   theta_* = {theta_ved:.7f} rad (Delta = {err_theta_pct:+.8f}%) | H(0)/H_local = {a2H_ved(1.0)/H_LOCAL_SOL:.6f}")
    print(f"  Thick-Seam Expansion Poles: H_fast = {H_FAST_SOL:.2f} ({H_FAST_SOL:.4f}) -> H_local = {H_LOCAL_SOL:.2f} km/s/Mpc (Paper: 75.61 -> 73.61)")
    print(f"  Thick-Seam Physical Omegas: omega_m = {WM_VED:.4f} | omega_cb = {WCB_VED:.4f} | omega_b = {WB_VED:.5f} (Paper: 0.1464, 0.1458, 0.02287)")
    print(f"  Thick-Seam Horizons & chi*: r_s = {rs_ved:.2f} Mpc ({rs_shift_pct:+.2f}%) | r_d = {rd_ved:.2f} Mpc ({rd_shift_pct:+.2f}%) | chi_* = {chi_ved:.1f} Mpc")
    print(
        f"  Viable Tier II Comparisons: Thin Pure Elastic w=-1 (H0={h0_w1:.2f}, rd={rd_w1:.2f} Mpc) | "
        f"Thin 2BZ [r_I,r_0]=1 (H0={h0_rI:.2f}-{h0_r0:.2f}, rd={rd_rI:.2f}-{rd_r0:.2f} Mpc) | "
        f"Pre-Rec p=3 k=1 (H0={h0_p3:.2f}, rd={rd_p3:.2f} Mpc)"
    )
    print("-" * 110)

    # Test 2: Silk Damping, Peebles 3-Level Recombination & Thomson-to-Hubble PR4 Gate (Secs. 7.6.3 & 7.10.2)
    ellD_ratio_analytic = G_EARLY ** (-0.25)  # 0.9522 (-4.78%)
    rSilk_sq_pl = silk_damping_kD_inv_sq_rel(OMEGA_B_PLANCK, a2H_pl_om)
    rSilk_sq_ved = silk_damping_kD_inv_sq_rel(WB_VED, a2H_ved)
    ellD_ratio_kaiser = (chi_ved / np.sqrt(rSilk_sq_ved)) / (chi_pl_om / np.sqrt(rSilk_sq_pl))
    delta_ns_comp = -0.5 * (ellD_ratio_analytic - 1.0)
    ns_ved_pred = NS_PLANCK + delta_ns_comp

    zg_pl, xe_pl = solve_peebles_recombination_xe(a2H_pl_om, OMEGA_B_PLANCK, y_he=0.2453)
    zg_tb, xe_tb = solve_peebles_recombination_xe(a2H_ved, WB_VED, y_he=0.2451)
    zg_r0, xe_r0 = solve_peebles_recombination_xe(a2H_r0, wb_r0, y_he=0.2448)
    zg_p3, xe_p3 = solve_peebles_recombination_xe(a2H_p3, wb_p3, y_he=0.2450)

    xe_pl_s = float(np.interp(Z_STAR, zg_pl, xe_pl))
    xe_tb_s = float(np.interp(Z_STAR, zg_tb, xe_tb))
    xe_p3_s = float(np.interp(Z_STAR, zg_p3, xe_p3))

    H_pl_star = a2H_pl_om(A_STAR) / (A_STAR ** 2)
    H_tb_star = a2H_ved(A_STAR) / (A_STAR ** 2)
    H_p3_star = a2H_p3(A_STAR) / (A_STAR ** 2)

    bare_th_pct = ((WB_VED / OMEGA_B_PLANCK) / np.sqrt(G_EARLY) - 1.0) * 100.0
    fix_xe_tb_pct = (((WB_VED * (1.0 - 0.2451)) / H_tb_star) / ((OMEGA_B_PLANCK * (1.0 - 0.2453)) / H_pl_star) - 1.0) * 100.0
    dxe_tb_pct = (xe_tb_s / xe_pl_s - 1.0) * 100.0
    net_dkh_tb_pct = ((1.0 + fix_xe_tb_pct / 100.0) * (1.0 + dxe_tb_pct / 100.0) - 1.0) * 100.0

    fix_xe_p3_pct = (((wb_p3 * (1.0 - 0.2450)) / H_p3_star) / ((OMEGA_B_PLANCK * (1.0 - 0.2453)) / H_pl_star) - 1.0) * 100.0
    dxe_p3_pct = (xe_p3_s / xe_pl_s - 1.0) * 100.0
    net_dkh_p3_pct = ((1.0 + fix_xe_p3_pct / 100.0) * (1.0 + dxe_p3_pct / 100.0) - 1.0) * 100.0

    print("[Test 2 - Constant-Mass Silk Damping, Tilt & Planck PR4 Thomson-to-Hubble Gate (Secs. 7.6.3 & 7.10.2)]")
    print(f"  Analytic & Kaiser ell_D:    g_early^(-1/4) = {ellD_ratio_analytic:.4f} ({(ellD_ratio_analytic - 1.0)*100:+.2f}%) | Full Kaiser = {ellD_ratio_kaiser:.4f} ({(ellD_ratio_kaiser - 1.0)*100:+.2f}%)")
    print(f"  Auxiliary Thick-Seam Tilt:  Delta n_s = +{delta_ns_comp:.4f} => n_s = {ns_ved_pred:.4f} (Paper Sec. 7.6.3: n_s ~ 0.989)")
    print(
        f"  Thick-Seam PR4 Gate (z_*):  Bare = {bare_th_pct:+.2f}% (-7.3%) | Fixed-X_e = {fix_xe_tb_pct:+.2f}% (-8.14%) | "
        f"Peebles dX_e = {dxe_tb_pct:+.2f}% (+4.50%) -> Net d[dkappa/H]_* = {net_dkh_tb_pct:+.2f}% (-4.01%)"
    )
    print(
        f"  Viable Early-z Comparison:  Thin-Seam lambda_G === 1 (0.00% G-shift) | "
        f"Pre-Rec p=3 k=1 Peebles dX_e = {dxe_p3_pct:+.2f}%, Net d[dkappa/H]_* = {net_dkh_p3_pct:+.2f}%"
    )
    print("-" * 110)

    # Test 3: Non-Relativistic Clustering Equality (omega_cb/omega_r) & Limber CMB Lensing C_L^{phiphi}
    wcb_pl_t1 = WM_PLANCK_TAB1 - OMEGA_NU_BENCH
    one_plus_zeq_pl = wcb_pl_t1 / OMEGA_R_TOT
    one_plus_zeq_ved = WCB_VED / OMEGA_R_TOT
    a_eq_pl = OMEGA_R_TOT / wcb_pl_t1
    a_eq_ved = OMEGA_R_TOT / WCB_VED
    k_eq_pl = (100.0 / C_LIGHT) * np.sqrt(2.0 / OMEGA_R_TOT) * wcb_pl_t1
    k_eq_ved = np.sqrt(G_EARLY) * (100.0 / C_LIGHT) * np.sqrt(2.0 / OMEGA_R_TOT) * WCB_VED
    ell_eq_ratio = (k_eq_ved * chi_ved) / (k_eq_pl * chi_pl)
    keq_over_h_ratio = (k_eq_ved / (H_LOCAL_SOL / 100.0)) / (k_eq_pl / H_PL_100)

    L_grid = np.geomspace(30.0, 1000.0, 90)
    L_pts = np.array([60.0, 200.0, 250.0, 400.0, 800.0])
    rat_tb_pts, rat_r0_pts = evaluate_limber_lensing_ratios(
        L_pts, a2H_pl_om, a2H_ved, a2H_r0, WM_VED, WB_VED, wm_r0, wb_r0, ns_ved_pred
    )
    rat_tb_curve, rat_r0_curve = evaluate_limber_lensing_ratios(
        L_grid, a2H_pl_om, a2H_ved, a2H_r0, WM_VED, WB_VED, wm_r0, wb_r0, ns_ved_pred
    )
    m_200_400 = (L_grid >= 200.0) & (L_grid <= 400.0)
    alens_200_400 = float(np.mean(rat_tb_curve[m_200_400]))

    print("[Test 3 - Non-Relativistic Equality (Sec. 7.6.2, Eq. 91) & Limber CMB Lensing C_L^{phiphi} (Sec. 7.6.3)]")
    print(
        f"  Equality 1 + z_eq = w_cb/w_r: Planck = {one_plus_zeq_pl:.1f} (z_eq = {one_plus_zeq_pl - 1.0:.0f}) -> "
        f"Thick-Seam VED = {one_plus_zeq_ved:.1f} (z_eq = {one_plus_zeq_ved - 1.0:.0f}; Paper: 3402 -> 3484)"
    )
    print(
        f"  Equality Multipole & Survey:  ell_eq^VED / ell_eq^Planck = {ell_eq_ratio:.4f} (Eq. 91) | "
        f"(k_eq/h)_VED / (k_eq/h)_Planck = {keq_over_h_ratio:.3f}x (Paper: 1.034x)"
    )
    print(
        f"  Limber CMB Lensing C_L^phiphi: L=(60, 250, 800) -> Thick-Seam = ({rat_tb_pts[0]:.2f}, {rat_tb_pts[2]:.2f}, {rat_tb_pts[4]:.2f}), "
        f"A_lens^phiphi[200..400] = {alens_200_400:.2f} (Paper: 0.92-0.93, 1.00, 1.05; A_lens ~ 1.00)"
    )
    print("=" * 110)

    # Assertions verifying manuscript benchmarks
    assert abs(err_theta_pct) < 1.0e-6
    assert round(H_FAST_SOL, 2) == 75.61 and round(H_LOCAL_SOL, 2) == 73.61
    assert abs(rs_ved - 129.92) < 0.01 and abs(rd_ved - 132.30) < 0.01 and abs(chi_ved - 12479.4) < 0.1
    assert round(ellD_ratio_analytic, 4) == 0.9522 and round(ellD_ratio_kaiser, 4) == 0.9602
    assert round(one_plus_zeq_pl - 1.0) == 3402 and round(one_plus_zeq_ved - 1.0) == 3484
    assert round(keq_over_h_ratio, 3) == 1.034
    assert 0.91 <= rat_tb_pts[0] <= 0.94 and 0.99 <= rat_tb_pts[2] <= 1.01 and 1.04 <= rat_tb_pts[4] <= 1.06

    # --- 5. TWO-PANEL PUBLICATION FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6))

    # Panel (a): Peebles 3-Level Ionization History Deviation X_e(z)/X_e^Planck(z) - 1
    z_rec_grid = np.linspace(800.0, 1500.0, 500)
    xe_pl_g = np.interp(z_rec_grid, zg_pl, xe_pl)
    dxe_tb_g = (np.interp(z_rec_grid, zg_tb, xe_tb) / xe_pl_g - 1.0) * 100.0
    dxe_r0_g = (np.interp(z_rec_grid, zg_r0, xe_r0) / xe_pl_g - 1.0) * 100.0
    dxe_p3_g = (np.interp(z_rec_grid, zg_p3, xe_p3) / xe_pl_g - 1.0) * 100.0

    ax1.axhline(0.0, color="black", ls="--", lw=1.4, label=r"Planck 2018 $\Lambda$CDM Baseline")
    ax1.axvline(Z_STAR, color="darkorange", ls=":", lw=1.7, label=rf"Recombination Reference ($z_* = {Z_STAR:.2f}$)")
    ax1.plot(
        z_rec_grid, dxe_r0_g, color="darkgreen", lw=2.2,
        label=r"Thin-Seam 2B Zener ($\lambda_G \equiv 1$, $G_{\mathrm{rec}} \equiv G_0$)",
    )
    ax1.plot(
        z_rec_grid, dxe_p3_g, color="royalblue", ls="-.", lw=2.1,
        label=rf"Pre-Rec $p=3$ Unpinning ($\Delta X_e(z_*) = {dxe_p3_pct:+.2f}\%$, net $\dot{{\kappa}}/H = {net_dkh_p3_pct:+.2f}\%$)",
    )
    ax1.plot(
        z_rec_grid, dxe_tb_g, color="crimson", lw=2.5,
        label=rf"Thick-Seam Bingham ($\Delta X_e(z_*) = {dxe_tb_pct:+.2f}\%$, net $\dot{{\kappa}}/H = {net_dkh_tb_pct:+.2f}\%$)",
    )

    ax1.set_xlim(1500.0, 800.0)
    ax1.set_xlabel(r"Redshift $z$ (Recombination Epoch)", fontsize=11.0)
    ax1.set_ylabel(r"Peebles Ionization Shift $\Delta X_e(z) / X_e^{\mathrm{Planck}}(z)$ [%]", fontsize=10.8)
    ax1.set_title(r"(a) Peebles 3-Level Recombination & PR4 $\dot{\kappa}/H$ Gate", fontsize=11.4, fontweight="bold")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper left", fontsize=7.8, framealpha=0.94)

    # Panel (b): Limber CMB Lensing Potential Ratio C_L^{phiphi} / C_L^{phiphi,Planck}
    ax2.axhline(1.0, color="black", ls="--", lw=1.4, label=r"Planck 2018 Lensing Baseline ($C_L^{\phi\phi,\mathrm{Pl}}$)")
    ax2.axvspan(200.0, 400.0, color="gold", alpha=0.14, label=rf"Peak Lensing S/N Window ($L = 200\mathrm{{-}}400$, $A_{{\mathrm{{lens}}}}^{{\phi\phi}} = {alens_200_400:.2f}$)")
    ax2.semilogx(
        L_grid, rat_r0_curve, color="darkgreen", lw=2.2,
        label=r"Thin-Seam 2B Zener $r_0=1$ ($n_s = 0.9649$, $\chi_g \equiv 0$)",
    )
    ax2.semilogx(
        L_grid, rat_tb_curve, color="crimson", lw=2.5,
        label=rf"Thick-Seam Bingham ($L=60,250,800 \to {rat_tb_pts[0]:.2f}, {rat_tb_pts[2]:.2f}, {rat_tb_pts[4]:.2f}$)",
    )

    ax2.set_xlim(30.0, 1000.0)
    ax2.set_ylim(0.84, 1.09)
    ax2.set_xlabel(r"CMB Lensing Multipole $L$", fontsize=11.0)
    ax2.set_ylabel(r"Limber Lensing Ratio $C_L^{\phi\phi,\mathrm{VED}} / C_L^{\phi\phi,\mathrm{Planck}}$", fontsize=10.8)
    ax2.set_title(r"(b) CMB Lensing Balance ($A_{\mathrm{lens}}^{\phi\phi} \approx 1.00$, Sec. 7.6.3)", fontsize=11.4, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.28)
    ax2.legend(loc="lower right", fontsize=7.9, framealpha=0.94)

    fig.tight_layout()
    for fname in ("Figure_CMB_Acoustic_Lensing_Consistency.pdf", "Figure_CMB_Acoustic_Lensing_Consistency.png"):
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved 'Figure_CMB_Acoustic_Lensing_Consistency.pdf' and 'Figure_CMB_Acoustic_Lensing_Consistency.png'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_cmb_consistency_audit()
