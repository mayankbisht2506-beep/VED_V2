#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, quad, simpson
from scipy.interpolate import CubicSpline
from scipy.special import expit

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v11): S8 WEAK-LENSING & RSD GROWTH AUDIT
# Canonical Module: ved_sec7_6_s8_weak_lensing_rsd_audit.py
#
# Synchronized with main_updated_v6_8-v11.tex:
#   - Sec. 7.6 (Eqs. 89-90), Sec. 7.6.1, Sec. 7.7 (Eqs. 93-95), Sec. 7.11.1
#     (Eq. 99) & Sec. 8.3.1 (Eqs. 105-107): Pure n = 2 Quadratic Perturbation
#     Impedance Z_eff(z) = 1 + eta_macro(z)^2 (max eta_macro = p_c = 0.311608;
#     eta_macro === 0 on non-dissipative Pure Elastic w = -1) Across All Tier II
#     Branches:
#       1) Static Thick-Seam Bingham Ceiling (k = 0, 75.61 -> 73.61 km/s/Mpc,
#          Omega_{m,0}^phys = 0.2703, Delta_Omega = 0.0523):
#            * f_linear(0) = 0.490, undamped halo infall f_infall(0) = 0.505
#            * sigma_{8,VED} = 0.815 (fixed-pivot 0.8061), sqrt(Om_phys/0.3)
#              = 0.9492 => S_{8,WL} = 0.773 (bracket [0.765, 0.776])
#            * 6dFGS f*sigma_8(0.067) = 0.419; 9-pt RSD Delta_chi^2 = -0.75
#              (-0.80 WiggleZ-cov); 18-pt Gold-2017 Delta_chi^2 = -4.01 (-4.06)
#       2) Thick-Seam Zener Relaxation (+zeta_sat/2 & +zeta_sat, k = 0, Table 5):
#            * S_{8,WL} = 0.751-0.754 (+zeta/2) and 0.742-0.751 (+zeta, EH/diff)
#       3) Hashin-Shtrikman Thin-Seam Floor (chi_g === 0, Delta_Omega_pin = 0,
#          Omega_{m,0}^phys = p_c = 0.3116, Sec. 7.10.4, Tables 3, 5 & 9):
#            * Two-Branch Zener [r_0=1, r_I=1] (k = 0): S_{8,WL} = 0.791-0.793
#              (0.806-0.808 diff; 0.791-0.794 w/ k = 1 BBN), 0.13-0.37 sigma
#              from DES Year 6 (0.789 +- 0.012), Table 5 9-pt RSD Delta_chi^2
#              = -0.91 to -0.75
#            * Pure Elastic w = -1 (k = 0, eta_macro === 0): S_{8,WL} = 0.824,
#              0.43-0.72 sigma from KiDS-Legacy, Table 5 9-pt RSD Delta_chi^2 = -0.31
#       4) Pre-Recombination p = 3 Triple-Junction Unpinning (Sec. 7.10.5 &
#          Table 5 Part II, causal conformal-horizon entry k*eta(z_entry) = 2*pi):
#            * k = 1 (Om_{m,0} = p_c): S_{8,WL} = 0.832-0.835, RSD -0.79..-0.60
#            * k = 2 (Om_{m,0} in [0.295, 0.303]): S_{8,WL} = 0.799-0.818,
#              RSD -0.99..-0.89
# =============================================================================

# --- 1. PARAMETERS: PLANCK 2018 vs. TIER II VED INVARIANTS ---
C_LIGHT = 299792.458
T_CMB_K = 2.7255
KB_EV_K = 8.617333262e-5
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
WB_PLANCK = 0.02237
SIGMA8_PLANCK = 0.8111                 # Planck 2018 Table 1
S8_PLANCK = 0.832                      # 0.8111 * sqrt(0.3153 / 0.3)
NS_PLANCK = 0.9649
OMEGA_GAMMA = 2.4728e-5
OMEGA_R_PHYS = 4.1837e-5
OMEGA_NU_1_REL = (OMEGA_R_PHYS - OMEGA_GAMMA) / 3.0
OMEGA_NU_BENCH = 0.00064               # Minimal sum m_nu = 0.06 eV benchmark (Sec. 7.1.2, Eq. 64)
K_PIV = 0.05                           # CMB scalar pivot [Mpc^-1]

# 64-node Gauss-Laguerre Fermi-Dirac massive-neutrino phase space (for Pre-Rec p=3 horizon entry)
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

# VED Topological & Rheological Invariants (Secs. 2.2.3, 3.2.2, 5.1, 7.1-7.2, 7.6-7.7 & 8.3.1)
Z_TRANS = 0.641                        # Jamming transition redshift (Eq. 14)
WIDTH = 0.082                          # Jacobian transition width (Eq. 107)
Z_C = 1.5e6                            # Post-BBN dielectric saturation benchmark (Sec. 7.11.1, Eq. 99)
P_C = 0.311608                         # Simple Cubic site percolation (Eqs. 12, 61, 63)
ALPHA_IR_INV = 137.035999              # Frozen Thomson fine-structure anchor (Eq. 38)
TAU_CRIT = 1.0 / (2.0 * np.pi)         # Frenkel spinodal limit (Eqs. 4, 45)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / ALPHA_IR_INV)  # 0.1568321 interfacial capacity (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0               # 0.0522774 unclustered pinned load on thick-seam (Eq. 76)
B_VISC = float(np.sqrt(1.0 - DELTA_OMEGA)) # 0.9735105 viscous braking factor (Eq. 78)

Y_MAX = 0.418 / 2.0                        # 0.2090 percolation compliance (Eq. 15)
DELTA_GEO = 0.225                          # sin(theta_C) thick-seam ansatz (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)      # 0.1779750 compliance shift (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)          # 1.2165080 Epoch I thick-seam ceiling (Eq. 71)
CHI_EARLY = G_EARLY - 1.0                  # 0.2165080
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO   # 0.1074296 Bingham creep exponent (Sec. 3.2.2, Eq. 26)

H_FAST_EXACT = 75.6129                     # Primordial thick-seam ceiling (Eq. 73)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC      # 73.60995 km s^-1 Mpc^-1 (Eq. 79)
H_LOC_100 = H_LOCAL_EXACT / 100.0
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270278 true clustering matter (Eq. 75)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                 # 0.322555 background kinematic load (Eq. 77)

WM_PLANCK = OM_PLANCK * ((H0_PLANCK / 100.0) ** 2)
WM_VED = P_C * ((H_FAST_EXACT / 100.0) ** 2) / G_EARLY  # 0.14645 (Eq. 64)
WB_VED = ZETA_SAT * (WM_VED - OMEGA_NU_BENCH)           # 0.02287 (Eq. 66)
NS_VED = NS_PLANCK - 0.5 * ((G_EARLY ** (-0.25)) - 1.0) # 0.98881 (Sec. 7.6.3, Eq. 92)

# Theta_*-locked dimensionless h = H_0 / 100 benchmarks across Thin-Seam, Thick-Zener & Pre-Rec p=3 (Table 5)
H_THIN_2BZ_R0 = 0.663294
H_THIN_2BZ_RI = 0.664558
H_THIN_2BZ_BBN_R0 = 0.668862
H_THIN_2BZ_BBN_RI = 0.669676
H_THIN_PURE_W1 = 0.674707
H_THICK_ZEN_HALF = 0.728380
H_THICK_ZEN_FULL = 0.723070

# Contemporary Stage-III Weak-Lensing Survey Benchmarks (Sec. 7.6, Table 3 & Table 5)
KIDS1000_MEAN, KIDS1000_LO, KIDS1000_HI = 0.759, 0.021, 0.024      # Asgari et al. (2021)
DES_Y3_MEAN, DES_Y3_ERR = 0.776, 0.017                             # DES Y3 Cosmic Shear
DES_Y6_MEAN, DES_Y6_ERR = 0.789, 0.012                             # DES Y6 3x2pt (2026)
KIDS_LEG_3PT_MEAN, KIDS_LEG_3PT_LO, KIDS_LEG_3PT_HI = 0.806, 0.023, 0.025  # Linke et al. (2026, 2pt+3pt)
KIDS_LEG_2PT_MEAN, KIDS_LEG_2PT_LO, KIDS_LEG_2PT_HI = 0.815, 0.021, 0.016  # Wright et al. (2025, 2pt)

# RSD Datasets:
# (A) 18-Point Gold-2017 Compilation (Nesseris et al. 2017, Eq. 89: Delta_chi^2 = -4.01)
RSD_GOLD_2017 = [
    ("6dFGS+SNIa",   0.020, 0.428, 0.0465), ("SNIa+IRAS",    0.020, 0.398, 0.065),
    ("2MASS",        0.020, 0.314, 0.048),  ("SDSS-veloc",   0.100, 0.370, 0.130),
    ("SDSS-MGS",     0.150, 0.490, 0.145),  ("2dFGRS",       0.170, 0.510, 0.060),
    ("GAMA",         0.180, 0.360, 0.090),  ("SDSS-LRG",     0.250, 0.3512, 0.0583),
    ("BOSS-LOWZ",    0.320, 0.384, 0.095),  ("SDSS-LRG",     0.370, 0.4602, 0.0378),
    ("GAMA",         0.380, 0.440, 0.060),  ("WiggleZ",      0.440, 0.413, 0.080),
    ("SDSS-CMASS",   0.590, 0.488, 0.060),  ("WiggleZ",      0.600, 0.390, 0.063),
    ("VIPERS",       0.600, 0.550, 0.120),  ("WiggleZ",      0.730, 0.437, 0.072),
    ("VIPERS",       0.860, 0.400, 0.110),  ("FastSound",    1.400, 0.482, 0.116),
]
# (B) 9-Point eBOSS/LOWZ/CMASS/WiggleZ/6dFGS Compilation (Eq. 89 & Table 9 Thick-Seam: Delta_chi^2 = -0.75)
RSD_SUBSET_9_EBOSS = [
    ("6dFGS",      0.067, 0.423, 0.055),
    ("SDSS-MGS",   0.150, 0.490, 0.145),
    ("BOSS-LOWZ",  0.320, 0.384, 0.095),
    ("SDSS-CMASS", 0.590, 0.488, 0.060),
    ("WiggleZ",    0.440, 0.413, 0.080),
    ("WiggleZ",    0.600, 0.390, 0.063),
    ("WiggleZ",    0.730, 0.437, 0.072),
    ("eBOSS LRG",  0.700, 0.473, 0.041),
    ("eBOSS QSO",  1.480, 0.462, 0.045),
]
# (C) 9-Point BOSS DR12 + WiggleZ + VIPERS + MGS + 6dFGS Compilation (Table 5 & Table 9 Thin-Seam / Pre-Rec)
RSD_SUBSET_9_DR12 = [
    ("6dFGS",      0.067, 0.423, 0.055),
    ("SDSS-MGS",   0.150, 0.490, 0.145),
    ("BOSS DR12",  0.380, 0.497, 0.045),
    ("WiggleZ",    0.440, 0.413, 0.080),
    ("BOSS DR12",  0.510, 0.458, 0.038),
    ("WiggleZ",    0.600, 0.390, 0.063),
    ("BOSS DR12",  0.610, 0.436, 0.034),
    ("WiggleZ",    0.730, 0.437, 0.072),
    ("VIPERS",     0.850, 0.450, 0.110),
]
RSD_KEY_TRACERS = [
    ("6dFGS",     0.067, 0.423, 0.055),
    ("BOSS DR12", 0.380, 0.497, 0.045),
    ("BOSS DR12", 0.510, 0.458, 0.038),
    ("BOSS DR12", 0.610, 0.436, 0.034),
    ("eBOSS LRG", 0.700, 0.473, 0.041),
    ("eBOSS QSO", 1.480, 0.462, 0.045),
]

# Published 3x3 WiggleZ covariance matrix across z = {0.44, 0.60, 0.73} (Blake et al. 2012; Nesseris et al. 2017)
WIGGLEZ_Z = [0.440, 0.600, 0.730]
WIGGLEZ_OBS = np.array([0.413, 0.390, 0.437])
WIGGLEZ_COV = 1.0e-3 * np.array([
    [6.400, 2.570, 0.000],
    [2.570, 3.969, 2.540],
    [0.000, 2.540, 5.184],
])
WIGGLEZ_INV_COV = np.linalg.inv(WIGGLEZ_COV)


# --- 2. DIRECT-SUM BACKGROUNDS & PURE QUADRATIC GROWTH ODE (EQS. 93-95, 105-106) ---
def safe_sigmoid(x):
    return expit(np.asarray(x, dtype=float))


# For all z >= 0 (a <= 1 < a_NEC,pin = 1.274), the Bingham slip branch of Eq. (26) is active
_I_INF, _ = quad(lambda z: float(expit((Z_TRANS - z) / WIDTH)) / (1.0 + z), 0.0, np.inf, epsrel=1.0e-13)
R0_FROM_RI1 = float(np.exp(-3.0 * ZETA_SAT * _I_INF))
F_DE_INF = float(np.exp(-CREEP_COEFF * _I_INF))

# Extend spline domain across z in [-0.05, 30.0] with exact knot at z = 0 so centered derivatives never extrapolate
_z_neg = np.linspace(-0.05, 0.0, 101, endpoint=False)
_z_pos = np.linspace(0.0, 30.0, 6500)
z_sp = np.concatenate([_z_neg, _z_pos])
s_sp = safe_sigmoid((Z_TRANS - z_sp) / WIDTH)
_i_raw = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (s_sp[:-1] / (1.0 + z_sp[:-1]) + s_sp[1:] / (1.0 + z_sp[1:])) * np.diff(z_sp)),
])
_i_grid = _i_raw - _i_raw[len(_z_neg)]
I_SPLINE = CubicSpline(z_sp, _i_grid)
FDE_SPLINE = CubicSpline(z_sp, np.exp(-CREEP_COEFF * _i_grid))

OR_0_VED = OMEGA_R_PHYS / (H_LOC_100 ** 2)
OR_0_PL = OMEGA_R_PHYS / ((H0_PLANCK / 100.0) ** 2)


def x_sat_ratio(z, om_p=OM_PHYS_0, or_0=OR_0_VED):
    """Post-BBN square-root dielectric saturation ratio x(z) = rho_{m,r}(z) / rho_r(z_c) (Eq. 99 & Sec. 8.3.1)."""
    return (om_p * ((1.0 + z) ** 3) + or_0 * ((1.0 + z) ** 4)) / (or_0 * ((1.0 + Z_C) ** 4))


S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
G_POL_0 = 1.0 + CHI_G_0 / np.hypot(1.0, x_sat_ratio(0.0))
C_I_VED = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * OR_0_VED
OM_DE_0_VED = (
    1.0 - G_POL_0 * (OM_PHYS_0 + OR_0_VED) - DELTA_OMEGA * S_AT_0 - C_I_VED * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_VED = C_I_VED - OM_DE_0_VED * F_DE_INF


def make_thick_E2(h_loc=H_LOC_100, alpha_w=-(TAU_CRIT * DELTA_GEO), matter_de_only=False):
    """Builds Direct-Sum Thick-Seam E^2(z) for Bingham (-0.0358) or Zener (+zeta/2, +zeta) (Eqs. 105-106)."""
    or0 = OMEGA_R_PHYS / (h_loc ** 2)
    f_inf = float(np.exp(3.0 * alpha_w * _I_INF))
    gp0 = 1.0 + CHI_G_0 / np.hypot(1.0, x_sat_ratio(0.0, OM_PHYS_0, or0))
    c_i = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * or0
    om_de0 = (1.0 - gp0 * (OM_PHYS_0 + or0) - DELTA_OMEGA * S_AT_0 - c_i * (1.0 - S_AT_0)) / (1.0 - f_inf * (1.0 - S_AT_0))
    dom_lat = c_i - om_de0 * f_inf

    def _E2(z):
        s_val = float(safe_sigmoid((Z_TRANS - z) / WIDTH))
        chi_g = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
        gp = 1.0 + chi_g / np.hypot(1.0, x_sat_ratio(z, OM_PHYS_0, or0))
        iz = _I_INF if z >= 30.0 else float(I_SPLINE(z))
        fde = float(np.exp(3.0 * alpha_w * iz))
        return (
            gp * (OM_PHYS_0 * ((1.0 + z) ** 3) + (0.0 if matter_de_only else or0 * ((1.0 + z) ** 4)))
            + DELTA_OMEGA * s_val * ((1.0 + z) ** 3)
            + om_de0 * fde
            + dom_lat * (1.0 - s_val)
        )

    return _E2


E2_ved = make_thick_E2(H_LOC_100, -(TAU_CRIT * DELTA_GEO))


def E2_planck(z):
    return OM_PLANCK * ((1.0 + z) ** 3) + OR_0_PL * ((1.0 + z) ** 4) + (1.0 - OM_PLANCK - OR_0_PL)


assert abs(E2_ved(0.0) - 1.0) < 1.0e-12, f"Direct-Sum E^2(0) normalization failed: {E2_ved(0.0)}"
assert abs(E2_planck(0.0) - 1.0) < 1.0e-12, f"Planck E^2(0) normalization failed: {E2_planck(0.0)}"


def get_macro_viscosity(z):
    """Macroscopic inter-grain viscosity trajectory eta_macro(z) peaking at p_c (Eq. 93)."""
    s_val = safe_sigmoid((Z_TRANS - z) / WIDTH)
    return P_C - ((np.sqrt(P_C) * (1.0 - s_val) - np.sqrt(P_C - ZETA_SAT) * s_val) ** 2)


def solve_linear_growth(
    mode="thick",
    h_val=H_LOC_100,
    om_phys=OM_PHYS_0,
    alpha_w=-(TAU_CRIT * DELTA_GEO),
    r0_2b=1.0,
    drag_on=True,
    a_init=1.0e-4,
):
    """
    Integrates Eq. (95) in x = ln(a) from radiation+matter Meszaros growing-mode ICs
    (delta_+(a) = a + (2/3)*a_eq, d delta_+/dx = a at a_init = 1e-4; or sub-horizon MD at a_init = 1e-3) to z = 0:
      d^2 delta / dx^2 + [2 * Z_eff(z) + d(ln H)/dx] d(delta)/dx
        = (3/2) * [1 + chi_diff(z)] * Omega_m,0^phys * (1+z)^3 / E^2(z) * delta
    with pure quadratic impedance Z_eff(z) = 1 + eta_macro(z)^2 (Eq. 93; eta_macro === 0 when W_bg === 0).
    """
    or_b = OMEGA_R_PHYS / (h_val ** 2)

    if mode == "thick":
        E2_fn = make_thick_E2(h_val, alpha_w, matter_de_only=(a_init >= 5.0e-4))
    elif mode in ("thin", "prerec_p3", "planck_fd"):
        om_use = OM_PLANCK if mode == "planck_fd" else om_phys
        h_use = (H0_PLANCK / 100.0) if mode == "planck_fd" else h_val
        wm_use = om_use * (h_use ** 2)
        wcb_use = wm_use - OMEGA_NU_MASSIVE_0
        or_zc_use = (OMEGA_R_PHYS / (h_use ** 2)) * ((1.0 + Z_C) ** 4)

        def _pn_fr(zp1):
            rat = float(np.interp(Y_NU_0 / zp1, _Y_FD_TAB, _FFD_RATIO_TAB))
            w_cb_z = wcb_use * (zp1 ** 3)
            w_rel_z = (OMEGA_GAMMA + 2.0 * OMEGA_NU_1_REL) * (zp1 ** 4) + OMEGA_NU_1_REL * (zp1 ** 4) * rat
            wtot = w_cb_z + w_rel_z
            return wtot / (h_use ** 2), w_rel_z / max(wtot, 1.0e-30)

        pn0, fr0 = _pn_fr(1.0)
        gp0 = (
            1.0 + (CHI_EARLY * (fr0 ** 3) * (1.0 - S_AT_0)) / np.hypot(1.0, pn0 / or_zc_use)
            if mode == "prerec_p3"
            else 1.0
        )
        om_de_b = 1.0 - gp0 * pn0

        def E2_fn(z):
            pn, fr = _pn_fr(1.0 + z)
            if mode == "prerec_p3":
                sv = float(safe_sigmoid((Z_TRANS - z) / WIDTH))
                gp = 1.0 + (CHI_EARLY * (fr ** 3) * (1.0 - sv)) / np.hypot(1.0, pn / or_zc_use)
            else:
                gp = 1.0
            iz = _I_INF if z >= 30.0 else float(I_SPLINE(z))
            fde = 1.0 if (r0_2b is None or mode == "planck_fd") else (1.0 + r0_2b * np.exp(3.0 * ZETA_SAT * iz)) / (1.0 + r0_2b)
            # Sub-horizon matter+DE denominator (E2_matter_de in Script #26; T(k) already encodes radiation stagnation)
            return gp * om_use * ((1.0 + z) ** 3) + om_de_b * fde
    else:
        E2_fn = E2_planck

    def ode(x, y):
        a = np.exp(x)
        z = (1.0 / a) - 1.0
        eps = 1.0e-5
        e2_0 = E2_fn(z)
        dlnh = 0.5 * (
            np.log(E2_fn(np.exp(-(x + eps)) - 1.0)) - np.log(E2_fn(np.exp(-(x - eps)) - 1.0))
        ) / (2.0 * eps)

        if mode in ("planck", "planck_fd"):
            return [y[1], -(2.0 + dlnh) * y[1] + 1.5 * OM_PLANCK * ((1.0 + z) ** 3) / e2_0 * y[0]]

        s_val = float(safe_sigmoid((Z_TRANS - z) / WIDTH))
        eta = float(get_macro_viscosity(z)) if drag_on else 0.0
        z_eff = 1.0 + (eta ** 2)
        if mode == "thick":
            chi_u = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
            g_eff = 1.0 + chi_u / ((1.0 + (x_sat_ratio(z, om_phys, or_b) ** 2)) ** 1.5)  # Eqs. (94)-(95)
        elif mode == "prerec_p3":
            fr = (or_b * ((1.0 + z) ** 4)) / (om_phys * ((1.0 + z) ** 3) + or_b * ((1.0 + z) ** 4))
            chi_u = CHI_EARLY * (fr ** 3) * (1.0 - s_val)
            g_eff = 1.0 + chi_u / ((1.0 + (x_sat_ratio(z, om_phys, or_b) ** 2)) ** 1.5)
        else:
            g_eff = 1.0
        source = 1.5 * g_eff * om_phys * ((1.0 + z) ** 3) / e2_0
        return [y[1], -(2.0 * z_eff + dlnh) * y[1] + source * y[0]]

    if mode in ("planck", "planck_fd"):
        a_eq = OR_0_PL / OM_PLANCK
    else:
        a_eq = or_b / om_phys
    y0 = [a_init + (2.0 / 3.0) * a_eq, a_init] if a_init <= 2.0e-4 else [a_init, a_init]
    return solve_ivp(ode, (np.log(a_init), 0.0), y0, dense_output=True, rtol=1.0e-9, atol=1.0e-11)


# --- 3. EISENSTEIN-HU P(k) TOP-HAT VARIANCE INTEGRAL (R = 8 h^-1 Mpc, SEC. 7.6 & TABLES 3, 5) ---
def eisenstein_hu_transfer(k_mpc, wm_val, wb_val, g_early_val=1.0):
    """Baryon-suppressed transfer function T(k) with Epoch I sqrt(g_early) horizon scaling."""
    theta_27 = T_CMB_K / 2.7
    fb = wb_val / wm_val
    s_mpc = (44.5 * np.log(9.83 / wm_val) / np.sqrt(1.0 + 10.0 * (wb_val ** 0.75))) / np.sqrt(g_early_val)
    alpha_g = 1.0 - 0.328 * np.log(431.0 * wm_val) * fb + 0.38 * np.log(22.3 * wm_val) * (fb ** 2)
    gamma_eff = np.sqrt(g_early_val) * wm_val * (alpha_g + (1.0 - alpha_g) / (1.0 + (0.43 * k_mpc * s_mpc) ** 4))
    q = k_mpc * (theta_27 ** 2) / gamma_eff
    L0 = np.log(2.0 * np.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return L0 / (L0 + C0 * (q ** 2))


def top_hat_window(x):
    x_arr = np.asarray(x, dtype=float)
    x_safe = np.where(x_arr < 1.0e-4, 1.0, x_arr)
    return np.where(
        x_arr < 1.0e-4, 1.0 - (x_arr ** 2) / 10.0, 3.0 * (np.sin(x_safe) - x_safe * np.cos(x_safe)) / (x_safe ** 3)
    )


def causal_entry_g_eff(k_arr, wm_val, p_exp=3.0):
    """Scale-dependent g_pol(z_entry(k)) at causal conformal-horizon entry k * eta(z_entry) = 2*pi (Sec. 7.10.5)."""
    u_grid = np.geomspace(1.0e-11, 0.5, 5000)
    zp1_u = 1.0 / u_grid
    wcb = wm_val - OMEGA_NU_MASSIVE_0
    w_cb_u = wcb * (zp1_u ** 3)
    rat_u = np.interp(Y_NU_0 / zp1_u, _Y_FD_TAB, _FFD_RATIO_TAB)
    w_rel_u = (OMEGA_GAMMA + 2.0 * OMEGA_NU_1_REL) * (zp1_u ** 4) + OMEGA_NU_1_REL * (zp1_u ** 4) * rat_u
    wtot_u = w_cb_u + w_rel_u
    frad_u = w_rel_u / wtot_u
    x_sat_u = wtot_u / (OMEGA_R_PHYS * ((1.0 + Z_C) ** 4))
    gp_u = 1.0 + CHI_EARLY * (frad_u ** p_exp) / np.sqrt(1.0 + (x_sat_u ** 2))
    hz_u = 100.0 * np.sqrt(gp_u * wtot_u)
    d_eta = C_LIGHT / (hz_u * (u_grid ** 2))
    eta_u = np.concatenate([[1.0e-12], np.cumsum(0.5 * (d_eta[:-1] + d_eta[1:]) * np.diff(u_grid))])
    k_entry_u = (2.0 * np.pi) / eta_u
    return np.interp(k_arr, k_entry_u[::-1], gp_u[::-1], left=1.0, right=1.0)


def asym_sigma_offset(val, mean, err_lo, err_hi):
    err = err_hi if val >= mean else err_lo
    return abs(val - mean) / err


def eval_fsigma8(sol_obj, s8_0, z_val):
    x = -np.log(1.0 + z_val)
    D_z, dD_dx = sol_obj.sol(x)
    return float((dD_dx / D_z) * s8_0 * (D_z / sol_obj.sol(0.0)[0]))


# --- 4. CONSOLIDATED MULTI-BRANCH EXECUTION & TWO-PANEL FIGURE ---
def run_s8_rsd_audit():
    print("=" * 112)
    print("VACUUM ELASTODYNAMICS (v6.8-v11): S8 WEAK-LENSING & RSD STRUCTURE-GROWTH AUDIT (SECS. 7.6-7.8, TABLES 3, 5 & 9)")
    print("=" * 112)
    print("Integrating Perturbation Growth ODEs (Meszaros IC at z = 9999 & Sub-Horizon MD Grid -> z = 0)...")

    # Primary Meszaros-IC growth trajectories (z = 9999 -> 0)
    sol_pl = solve_linear_growth(mode="planck", a_init=1.0e-4)
    sol_ved = solve_linear_growth(mode="thick", h_val=H_LOC_100, om_phys=OM_PHYS_0, drag_on=True, a_init=1.0e-4)
    sol_ved_infall = solve_linear_growth(mode="thick", h_val=H_LOC_100, om_phys=OM_PHYS_0, drag_on=False, a_init=1.0e-4)

    # Sub-horizon 64-node Fermi-Dirac MD grid (a_init = 1e-3, matching Script #26 / Tables 3, 5 & 9)
    sol_pl_fd = solve_linear_growth(mode="planck_fd", a_init=1.0e-3)
    sol_thin_r0 = solve_linear_growth(mode="thin", h_val=H_THIN_2BZ_R0, om_phys=P_C, r0_2b=1.0, drag_on=True, a_init=1.0e-3)
    sol_thin_ri = solve_linear_growth(mode="thin", h_val=H_THIN_2BZ_RI, om_phys=P_C, r0_2b=R0_FROM_RI1, drag_on=True, a_init=1.0e-3)
    sol_thin_bbn_ri = solve_linear_growth(mode="thin", h_val=H_THIN_2BZ_BBN_RI, om_phys=P_C, r0_2b=R0_FROM_RI1, drag_on=True, a_init=1.0e-3)
    sol_thin_w1 = solve_linear_growth(mode="thin", h_val=H_THIN_PURE_W1, om_phys=P_C, r0_2b=None, drag_on=False, a_init=1.0e-3)

    sol_pl_md = solve_linear_growth(mode="planck", a_init=1.0e-3)
    sol_zh_md = solve_linear_growth(mode="thick", h_val=H_THICK_ZEN_HALF, om_phys=OM_PHYS_0, alpha_w=+0.5 * ZETA_SAT, drag_on=True, a_init=1.0e-3)
    sol_zf_md = solve_linear_growth(mode="thick", h_val=H_THICK_ZEN_FULL, om_phys=OM_PHYS_0, alpha_w=+1.0 * ZETA_SAT, drag_on=True, a_init=1.0e-3)
    sol_p3_k1_r0 = solve_linear_growth(mode="prerec_p3", h_val=0.696209, om_phys=P_C, r0_2b=1.0, drag_on=True, a_init=1.0e-3)
    sol_p3_k1_ri = solve_linear_growth(mode="prerec_p3", h_val=0.696982, om_phys=P_C, r0_2b=R0_FROM_RI1, drag_on=True, a_init=1.0e-3)
    sol_p3_k2_lo = solve_linear_growth(mode="prerec_p3", h_val=0.707788, om_phys=0.295, r0_2b=1.0, drag_on=True, a_init=1.0e-3)
    sol_p3_k2_hi = solve_linear_growth(mode="prerec_p3", h_val=0.702896, om_phys=0.303, r0_2b=R0_FROM_RI1, drag_on=True, a_init=1.0e-3)

    D0_pl = float(sol_pl.sol(0.0)[0])
    D0_ved = float(sol_ved.sol(0.0)[0])
    f0_pl = float(sol_pl.sol(0.0)[1] / D0_pl)
    f0_ved = float(sol_ved.sol(0.0)[1] / D0_ved)
    f0_ved_infall = float(sol_ved_infall.sol(0.0)[1] / sol_ved_infall.sol(0.0)[0])
    growth_ratio = D0_ved / D0_pl

    k_grid = np.geomspace(1.0e-4, 25.0, 4000)
    lnk_grid = np.log(k_grid)
    R8_pl = 8.0 / (H0_PLANCK / 100.0)   # 11.88 Mpc
    R8_ved = 8.0 / H_LOC_100            # 10.87 Mpc

    def raw_sigma8_var(h_v, wm_v, wb_v, ns_v, g_eff_v):
        t0 = eisenstein_hu_transfer(k_grid, wm_v, wb_v, g_eff_v)
        w_th = top_hat_window(k_grid * (8.0 / h_v))
        # Binary '*' kept at line ends to prevent Markdown paste corruption
        ig = (
            ((k_grid ** 4) / ((g_eff_v * wm_v) ** 2)) *
            ((k_grid / K_PIV) ** (ns_v - 1.0)) *
            (t0 ** 2) *
            (w_th ** 2)
        )
        return float(simpson(ig, x=lnk_grid))

    raw_pl = raw_sigma8_var(H0_PLANCK / 100.0, WM_PLANCK, WB_PLANCK, NS_PLANCK, 1.0)
    raw_ved = raw_sigma8_var(H_LOC_100, WM_VED, WB_VED, NS_VED, G_EARLY)

    # Fixed comoving pivot A_s(k_piv = 0.05 Mpc^-1) vs. CMB angular-band-locked A_s (ell = 300 & ell_1 = 220, Eqs. 89-90)
    sigma8_ved_low = SIGMA8_PLANCK * growth_ratio * np.sqrt(raw_ved / raw_pl)   # 0.8061
    pr_1st_pl = ((220.0 / 13870.9) / K_PIV) ** (NS_PLANCK - 1.0)
    pr_1st_vd = ((220.0 / 12479.4) / K_PIV) ** (NS_VED - 1.0)
    pr_band_pl = ((300.0 / 13870.9) / K_PIV) ** (NS_PLANCK - 1.0)
    pr_band_vd = ((300.0 / 12479.4) / K_PIV) ** (NS_VED - 1.0)

    sigma8_ved_mid = sigma8_ved_low * np.sqrt(pr_band_pl / pr_band_vd)          # 0.8147 -> 0.815 (Eq. 89)
    sigma8_ved_high = sigma8_ved_low * np.sqrt(pr_1st_pl / pr_1st_vd)           # 0.8178 -> 0.818

    wl_mass_factor = float(np.sqrt(OM_PHYS_0 / 0.3))                            # 0.9492 (Sec. 7.6 & Table 3)
    s8_wl_low = sigma8_ved_low * wl_mass_factor                                 # 0.765
    s8_wl_mid = sigma8_ved_mid * wl_mass_factor                                 # 0.773 (Eq. 90)
    s8_wl_high = sigma8_ved_high * wl_mass_factor                               # 0.776

    # Thin-Seam Floor branches (Sec. 7.10.4, Table 3 & Table 5)
    def eval_branch_s8(sol_b, sol_ref, h_v, om_p, ns_v=NS_PLANCK, wb_ov=None, mode_g="unit"):
        wm_b = (P_C * ((h_v / B_VISC) ** 2) / G_EARLY) if mode_g == "thick" else (om_p * (h_v ** 2))
        wb_b = wb_ov if wb_ov is not None else (ZETA_SAT * (wm_b - OMEGA_NU_MASSIVE_0))
        if mode_g == "thick":
            g_arr = G_EARLY
        elif mode_g == "p3":
            g_arr = causal_entry_g_eff(k_grid, wm_b, 3.0)
        else:
            g_arr = 1.0
        d_rat = float(sol_b.sol(0.0)[0] / sol_ref.sol(0.0)[0])
        raw_b = raw_sigma8_var(h_v, wm_b, wb_b, ns_v, g_arr)
        sig8_eh = SIGMA8_PLANCK * d_rat * float(np.sqrt(raw_b / raw_pl))
        sig8_df = SIGMA8_PLANCK * d_rat
        fac = float(np.sqrt(om_p / 0.3))
        return sig8_eh, sig8_eh * fac, sig8_df * fac

    sig8_thin_r0, s8_thin_r0, s8_diff_r0 = eval_branch_s8(sol_thin_r0, sol_pl_fd, H_THIN_2BZ_R0, P_C)
    sig8_thin_ri, s8_thin_ri, s8_diff_ri = eval_branch_s8(sol_thin_ri, sol_pl_fd, H_THIN_2BZ_RI, P_C)
    _, s8_thin_bbn_ri, _ = eval_branch_s8(sol_thin_bbn_ri, sol_pl_fd, H_THIN_2BZ_BBN_RI, P_C, wb_ov=0.02237)
    sig8_thin_w1, s8_thin_w1, _ = eval_branch_s8(sol_thin_w1, sol_pl_fd, H_THIN_PURE_W1, P_C)
    s8_thin_2bz_mid = 0.5 * (s8_thin_r0 + s8_thin_ri)

    # Thick-Seam Zener & Pre-Rec p=3 branches (Table 5)
    _, s8_zh_eh, s8_zh_df = eval_branch_s8(sol_zh_md, sol_pl_fd, H_THICK_ZEN_HALF, OM_PHYS_0, ns_v=0.989, mode_g="thick")
    _, s8_zf_eh, s8_zf_df = eval_branch_s8(sol_zf_md, sol_pl_fd, H_THICK_ZEN_FULL, OM_PHYS_0, ns_v=0.989, mode_g="thick")
    sig8_p3_k1_r0, s8_p3_k1_r0, _ = eval_branch_s8(sol_p3_k1_r0, sol_pl_fd, 0.696209, P_C, wb_ov=0.02237, mode_g="p3")
    sig8_p3_k1_ri, s8_p3_k1_ri, _ = eval_branch_s8(sol_p3_k1_ri, sol_pl_fd, 0.696982, P_C, wb_ov=0.02237, mode_g="p3")
    sig8_p3_k2_lo, s8_p3_k2_lo, _ = eval_branch_s8(sol_p3_k2_lo, sol_pl_fd, 0.707788, 0.295, wb_ov=0.02237, mode_g="p3")
    sig8_p3_k2_hi, s8_p3_k2_hi, _ = eval_branch_s8(sol_p3_k2_hi, sol_pl_fd, 0.702896, 0.303, wb_ov=0.02237, mode_g="p3")
    s8_p3_k2_mid = 0.5 * (s8_p3_k2_lo + s8_p3_k2_hi)

    # RSD Likelihoods Across Gold-2017 (N=18), 9-Pt eBOSS (Eq. 89), and 9-Pt DR12 (Table 5 & Table 9)
    fs8_067_ved = eval_fsigma8(sol_ved, sigma8_ved_mid, 0.067)
    fs8_067_thin_r0 = eval_fsigma8(sol_thin_r0, sig8_thin_r0, 0.067)

    def rsd_chi2(dataset, sol_obj, sig8_0):
        return float(sum(((obs - eval_fsigma8(sol_obj, sig8_0, zb)) / err) ** 2 for _, zb, obs, err in dataset))

    chi2_sub9_eb_pl = rsd_chi2(RSD_SUBSET_9_EBOSS, sol_pl, SIGMA8_PLANCK)
    chi2_sub9_eb_ved = rsd_chi2(RSD_SUBSET_9_EBOSS, sol_ved, sigma8_ved_mid)
    chi2_gold18_pl = rsd_chi2(RSD_GOLD_2017, sol_pl, SIGMA8_PLANCK)
    chi2_gold18_ved = rsd_chi2(RSD_GOLD_2017, sol_ved, sigma8_ved_mid)

    # Full 3x3 WiggleZ block-covariance upgrade on Gold-2017 and 9-Pt eBOSS
    _th_wig_pl = np.array([eval_fsigma8(sol_pl, SIGMA8_PLANCK, z) for z in WIGGLEZ_Z])
    _th_wig_vd = np.array([eval_fsigma8(sol_ved, sigma8_ved_mid, z) for z in WIGGLEZ_Z])
    _wig_diag_pl = float(np.sum(((WIGGLEZ_OBS - _th_wig_pl) / np.sqrt(np.diag(WIGGLEZ_COV))) ** 2))
    _wig_diag_vd = float(np.sum(((WIGGLEZ_OBS - _th_wig_vd) / np.sqrt(np.diag(WIGGLEZ_COV))) ** 2))
    _wig_cov_pl = float((WIGGLEZ_OBS - _th_wig_pl) @ WIGGLEZ_INV_COV @ (WIGGLEZ_OBS - _th_wig_pl))
    _wig_cov_vd = float((WIGGLEZ_OBS - _th_wig_vd) @ WIGGLEZ_INV_COV @ (WIGGLEZ_OBS - _th_wig_vd))

    dchi2_sub9_eb = chi2_sub9_eb_ved - chi2_sub9_eb_pl
    dchi2_sub9_eb_cov = (chi2_sub9_eb_ved - _wig_diag_vd + _wig_cov_vd) - (chi2_sub9_eb_pl - _wig_diag_pl + _wig_cov_pl)
    dchi2_gold18 = chi2_gold18_ved - chi2_gold18_pl
    dchi2_gold18_cov = (chi2_gold18_ved - _wig_diag_vd + _wig_cov_vd) - (chi2_gold18_pl - _wig_diag_pl + _wig_cov_pl)

    # Table 5 & Table 9 9-Pt DR12 RSD Delta_chi^2 for Thin-Seam & Pre-Rec p=3
    chi2_dr12_pl = rsd_chi2(RSD_SUBSET_9_DR12, sol_pl_fd, SIGMA8_PLANCK)
    chi2_dr12_pl_md = chi2_dr12_pl
    dchi2_dr12_ri = rsd_chi2(RSD_SUBSET_9_DR12, sol_thin_ri, sig8_thin_ri) - chi2_dr12_pl
    dchi2_dr12_r0 = rsd_chi2(RSD_SUBSET_9_DR12, sol_thin_r0, sig8_thin_r0) - chi2_dr12_pl
    dchi2_dr12_w1 = rsd_chi2(RSD_SUBSET_9_DR12, sol_thin_w1, sig8_thin_w1) - chi2_dr12_pl
    dchi2_dr12_p3_r0 = rsd_chi2(RSD_SUBSET_9_DR12, sol_p3_k1_r0, sig8_p3_k1_r0) - chi2_dr12_pl_md
    dchi2_dr12_p3_ri = rsd_chi2(RSD_SUBSET_9_DR12, sol_p3_k1_ri, sig8_p3_k1_ri) - chi2_dr12_pl_md

    # Survey sigma offsets
    s8_thick_ref = round(s8_wl_mid, 3)  # 0.773
    sig_des_y3 = asym_sigma_offset(s8_thick_ref, DES_Y3_MEAN, DES_Y3_ERR, DES_Y3_ERR)
    sig_kids1000 = asym_sigma_offset(s8_thick_ref, KIDS1000_MEAN, KIDS1000_LO, KIDS1000_HI)
    sig_des_y6 = asym_sigma_offset(s8_thick_ref, DES_Y6_MEAN, DES_Y6_ERR, DES_Y6_ERR)
    sig_kids_leg_3pt = asym_sigma_offset(s8_thick_ref, KIDS_LEG_3PT_MEAN, KIDS_LEG_3PT_LO, KIDS_LEG_3PT_HI)
    sig_kids_leg_2pt = asym_sigma_offset(s8_thick_ref, KIDS_LEG_2PT_MEAN, KIDS_LEG_2PT_LO, KIDS_LEG_2PT_HI)

    sig_thin_des_y6_lo = asym_sigma_offset(s8_thin_r0, DES_Y6_MEAN, DES_Y6_ERR, DES_Y6_ERR)
    sig_thin_des_y6_hi = asym_sigma_offset(s8_thin_ri, DES_Y6_MEAN, DES_Y6_ERR, DES_Y6_ERR)
    sig_thin_kl_lo = asym_sigma_offset(s8_thin_ri, KIDS_LEG_3PT_MEAN, KIDS_LEG_3PT_LO, KIDS_LEG_3PT_HI)
    sig_thin_kl_hi = asym_sigma_offset(s8_thin_r0, KIDS_LEG_2PT_MEAN, KIDS_LEG_2PT_LO, KIDS_LEG_2PT_HI)

    # Assertions verifying manuscript Section 7.6, Table 3, Table 5 & Table 9 benchmarks
    max_eta = float(np.max(get_macro_viscosity(np.linspace(0.0, 3.0, 5000))))
    assert abs(max_eta - P_C) < 1.0e-6
    assert round(f0_ved, 3) == 0.490 and round(f0_ved_infall, 3) == 0.505
    assert round(sigma8_ved_mid, 3) == 0.815 and round(wl_mass_factor, 4) == 0.9492
    assert round(s8_wl_mid, 3) == 0.773 and round(s8_wl_low, 3) == 0.765 and round(s8_wl_high, 3) == 0.776
    assert round(s8_thin_r0, 3) == 0.791 and round(s8_thin_ri, 3) == 0.793 and round(s8_thin_w1, 3) == 0.824
    assert round(s8_zh_eh, 3) == 0.751 and round(s8_zh_df, 3) == 0.754
    assert round(s8_zf_eh, 3) == 0.742 and round(s8_zf_df, 3) == 0.751
    assert round(s8_p3_k1_r0, 3) == 0.832 and round(s8_p3_k1_ri, 3) == 0.835
    assert round(s8_p3_k2_lo, 3) == 0.799 and round(s8_p3_k2_hi, 3) == 0.818
    assert round(fs8_067_ved, 3) == 0.419
    assert round(dchi2_sub9_eb, 2) == -0.75 and round(dchi2_gold18, 2) == -4.01
    assert -0.92 <= dchi2_dr12_ri <= -0.89 and -0.76 <= dchi2_dr12_r0 <= -0.72 and round(dchi2_dr12_w1, 2) == -0.31

    print("\n[Stage I - Static Thick-Seam Bingham Growth & Weak-Lensing Audit (Secs. 7.6-7.7, Eqs. 89-90, 93-95)]")
    print(f"  1. Top-Hat Sphere Radius R_8:   {R8_pl:.2f} Mpc (Planck) -> {R8_ved:.2f} Mpc (Thick-Seam h = {H_LOC_100:.4f})")
    print(f"  2. Peak Jamming Viscosity:      max(eta_macro) = {max_eta:.6f} (p_c = {P_C:.6f}, Eq. 93)")
    print(f"  3. Linear Growth Suppression:   D_VED(0)/D_Planck(0) = {growth_ratio:.4f} ({(growth_ratio - 1)*100:+.2f}% Meszaros IC)")
    print(
        f"  4. Present-Day Growth Rate:     f_linear(0) = {f0_ved:.3f} (Undamped halo infall f_infall(0) = {f0_ved_infall:.3f}; "
        f"Sec. 7.6.1 = 0.490 / 0.505; Planck = {f0_pl:.3f})"
    )
    print(f"  5. Thick-Seam Amplitude:        sigma_8,VED = {sigma8_ved_mid:.3f} (fixed-pivot {sigma8_ved_low:.4f}; Eq. 89 = 0.815)")
    print(f"  6. Gravitating Mass Factor:     sqrt(Omega_m,0^phys / 0.3) = sqrt({OM_PHYS_0:.4f} / 0.3) = {wl_mass_factor:.4f} (Table 3)")
    print(f"  7. Static Thick-Seam S_8,WL:    S_8,WL = {s8_wl_mid:.3f} (exact {s8_wl_mid:.4f}, bracket [{s8_wl_low:.3f}, {s8_wl_high:.3f}], Eq. 90)")
    print(
        f"     -> Survey Offsets:           DES Y3 = {sig_des_y3:.2f}s | KiDS-1000 = {sig_kids1000:.2f}s | DES Y6 = {sig_des_y6:.2f}s | "
        f"KiDS-Legacy 2+3pt = {sig_kids_leg_3pt:.2f}s | KiDS-Legacy 2pt = {sig_kids_leg_2pt:.2f}s"
    )
    print(
        f"  8. Thick-Seam RSD Concordance:  f*sigma_8(0.067) = {fs8_067_ved:.3f} (6dFGS 0.423 +- 0.055) | "
        f"9-Pt eBOSS dChi2 = {dchi2_sub9_eb:+.2f} (WigCov {dchi2_sub9_eb_cov:+.2f}) | Gold-2017 (N=18) dChi2 = {dchi2_gold18:+.2f} (WigCov {dchi2_gold18_cov:+.2f})"
    )
    print("-" * 112)

    print("[Stage II - Full Tier II Multi-Branch S_8,WL & 9-Point DR12 RSD Ledger (Tables 3, 5, 9 & 10)]")
    print(
        f"  * Thin-Seam 2B Zener [r_0=1, r_I=1] (k=0): S_8,WL = {s8_thin_r0:.3f}-{s8_thin_ri:.3f} (diff {s8_diff_r0:.3f}-{s8_diff_ri:.3f}; "
        f"w/ k=1 BBN: {s8_thin_r0:.3f}-{s8_thin_bbn_ri:.3f}) -> {sig_thin_des_y6_lo:.2f}s-{sig_thin_des_y6_hi:.2f}s vs. DES Y6, "
        f"{sig_thin_kl_lo:.2f}s-{sig_thin_kl_hi:.2f}s vs. KiDS-Legacy | 9-Pt DR12 RSD dChi2 = {dchi2_dr12_ri:+.2f} to {dchi2_dr12_r0:+.2f} "
        f"(f*sigma_8(0.067) = {fs8_067_thin_r0:.3f})"
    )
    print(
        f"  * Thin-Seam Pure Elastic w=-1 (k=0):       S_8,WL = {s8_thin_w1:.3f} (eta_macro === 0) | 9-Pt DR12 RSD dChi2 = {dchi2_dr12_w1:+.2f}"
    )
    print(
        f"  * Thick-Seam Zener (+zeta/2 & +zeta, k=0): S_8,WL = {s8_zh_eh:.3f}-{s8_zh_df:.3f} (+zeta/2) | {s8_zf_eh:.3f}-{s8_zf_df:.3f} (+zeta, EH/diff)"
    )
    print(
        f"  * Pre-Rec p=3 Triple-Junction (k=1, 2):    k=1 (Om=p_c) S_8,WL = {s8_p3_k1_r0:.3f}-{s8_p3_k1_ri:.3f} "
        f"(RSD dChi2 = {dchi2_dr12_p3_r0:+.2f} to {dchi2_dr12_p3_ri:+.2f}) | k=2 (Om in [0.295,0.303]) S_8,WL = {s8_p3_k2_lo:.3f}-{s8_p3_k2_hi:.3f}"
    )
    print("=" * 112)

    # --- 5. TWO-PANEL PUBLICATION FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.0))

    # Panel (a): Weak-Lensing S_8 Across Tier II Branches vs. Stage-III Survey Benchmarks (Tables 3 & 5)
    labels_s8 = [
        "Planck 2018\n(CMB)",
        "VED Thin\n($w=-1$)",
        "KiDS-Leg.\n(2pt 2025)",
        "VED Pre-Rec\n($p=3, k=2$)",
        "KiDS-Leg.\n(2+3pt 2026)",
        "VED Thin\n(2B Zener)",
        "DES Y6\n(3x2pt 2026)",
        "DES Y3\n(Shear)",
        "VED Thick\n(Bingham)",
        "KiDS-1000\n(Shear)",
    ]
    means_s8 = [
        S8_PLANCK,
        s8_thin_w1,
        KIDS_LEG_2PT_MEAN,
        s8_p3_k2_mid,
        KIDS_LEG_3PT_MEAN,
        s8_thin_2bz_mid,
        DES_Y6_MEAN,
        DES_Y3_MEAN,
        s8_wl_mid,
        KIDS1000_MEAN,
    ]
    errs_lo = [
        0.013,
        0.001,
        KIDS_LEG_2PT_LO,
        s8_p3_k2_mid - s8_p3_k2_lo,
        KIDS_LEG_3PT_LO,
        s8_thin_2bz_mid - s8_thin_r0,
        DES_Y6_ERR,
        DES_Y3_ERR,
        s8_wl_mid - s8_wl_low,
        KIDS1000_LO,
    ]
    errs_hi = [
        0.013,
        0.001,
        KIDS_LEG_2PT_HI,
        s8_p3_k2_hi - s8_p3_k2_mid,
        KIDS_LEG_3PT_HI,
        s8_thin_ri - s8_thin_2bz_mid,
        DES_Y6_ERR,
        DES_Y3_ERR,
        s8_wl_high - s8_wl_mid,
        KIDS1000_HI,
    ]
    cols_s8 = [
        "black", "slategray", "darkorange", "mediumblue", "goldenrod",
        "darkgreen", "navy", "royalblue", "crimson", "teal",
    ]

    for idx in range(len(means_s8)):
        ax1.errorbar(
            idx,
            means_s8[idx],
            yerr=[[errs_lo[idx]], [errs_hi[idx]]],
            fmt="o",
            color=cols_s8[idx],
            capsize=4.6,
            markersize=7.6,
            elinewidth=1.8,
            zorder=5,
        )
        ax1.bar(idx, means_s8[idx], width=0.44, color=cols_s8[idx], alpha=0.12)

    ax1.axhspan(
        DES_Y6_MEAN - DES_Y6_ERR,
        DES_Y6_MEAN + DES_Y6_ERR,
        color="navy",
        alpha=0.10,
        label=r"DES Y6 $3\times 2\mathrm{pt}$ $1\sigma$ ($0.789 \pm 0.012$)",
    )
    ax1.axhline(DES_Y6_MEAN, color="navy", ls="--", alpha=0.35)
    ax1.annotate(
        f"Thin 2BZ: {s8_thin_r0:.3f}\u2013{s8_thin_ri:.3f}",
        xy=(5, s8_thin_2bz_mid),
        xytext=(2.65, 0.738),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="darkgreen", alpha=0.93),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.18", color="darkgreen", lw=1.4),
        fontsize=8.3,
        color="darkgreen",
        fontweight="bold",
    )
    ax1.annotate(
        rf"Thick Ceil.: ${s8_wl_mid:.3f}$" + "\n" + rf"($\Omega_{{m,0}}^{{\mathrm{{phys}}}} = {OM_PHYS_0:.4f}$)",
        xy=(8, s8_wl_mid),
        xytext=(6.05, 0.823),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="crimson", alpha=0.93),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.18", color="crimson", lw=1.4),
        fontsize=8.3,
        color="crimson",
        fontweight="bold",
    )
    ax1.set_xticks(range(len(labels_s8)))
    ax1.set_xticklabels(labels_s8, fontsize=7.8, rotation=16, ha="right")
    ax1.set_ylim(0.72, 0.865)
    ax1.set_ylabel(r"Weak-Lensing Parameter $S_8 \equiv \sigma_8\sqrt{\Omega_{m,0}^{\mathrm{phys}}/0.3}$", fontsize=10.8)
    ax1.set_title(r"(a) Tier II Weak-Lensing $S_8$ vs. Stage-III Survey Benchmarks", fontsize=11.6, fontweight="bold")
    ax1.grid(axis="y", alpha=0.30)
    ax1.legend(loc="upper right", fontsize=8.3, framealpha=0.94)

    # Panel (b): Redshift-Space Distortion f*sigma_8(z) Trajectory Across Tier II Branches
    z_plot = np.linspace(0.0, 1.55, 250)
    fs8_pl_curve = [eval_fsigma8(sol_pl, SIGMA8_PLANCK, zv) for zv in z_plot]
    fs8_vd_curve = [eval_fsigma8(sol_ved, sigma8_ved_mid, zv) for zv in z_plot]
    fs8_th_curve = [eval_fsigma8(sol_thin_r0, sig8_thin_r0, zv) for zv in z_plot]
    fs8_p3_curve = [eval_fsigma8(sol_p3_k2_lo, sig8_p3_k2_lo, zv) for zv in z_plot]

    ax2.axvline(Z_TRANS, color="darkorange", ls=":", lw=1.8, label=rf"Jamming Transition ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")
    ax2.errorbar(
        [r[1] for r in RSD_GOLD_2017],
        [r[2] for r in RSD_GOLD_2017],
        yerr=[r[3] for r in RSD_GOLD_2017],
        fmt="o",
        color="grey",
        alpha=0.45,
        markersize=4.5,
        capsize=2.5,
        label="Gold-2017 RSD ($N = 18$)",
    )
    ax2.errorbar(
        [r[1] for r in RSD_KEY_TRACERS],
        [r[2] for r in RSD_KEY_TRACERS],
        yerr=[r[3] for r in RSD_KEY_TRACERS],
        fmt="s",
        color="black",
        markersize=5.5,
        capsize=3.5,
        label="6dFGS + BOSS DR12 + eBOSS",
        zorder=5,
    )
    ax2.plot(z_plot, fs8_pl_curve, "k--", lw=2.0, label=r"Planck $\Lambda$CDM ($\eta_{\mathrm{macro}} = 0$)")
    ax2.plot(
        z_plot, fs8_th_curve, color="darkgreen", ls="-.", lw=2.2,
        label=rf"VED Thin-Seam 2B Zener ($S_8 = {s8_thin_r0:.3f}\mathrm{{-}}{s8_thin_ri:.3f}$, $\Delta\chi^2_9 = {dchi2_dr12_ri:+.2f}$)",
    )
    ax2.plot(
        z_plot, fs8_p3_curve, color="mediumblue", ls=":", lw=2.1,
        label=rf"VED Pre-Rec $p=3$ ($k=2$, $S_8 = {s8_p3_k2_lo:.3f}$)",
    )
    ax2.plot(
        z_plot, fs8_vd_curve, "r-", lw=2.5,
        label=rf"VED Thick-Seam Bingham ($S_8 = {s8_wl_mid:.3f}$, $\Delta\chi^2_{{18}} = {dchi2_gold18:+.2f}$)",
    )

    ax2.set_xlabel(r"Redshift $z$", fontsize=11.3)
    ax2.set_ylabel(r"RSD Growth Rate $f\sigma_8(z)$", fontsize=11.3)
    ax2.set_title(r"(b) Redshift-Space Distortion $f\sigma_8(z)$ Consistency (Eq. 95)", fontsize=11.6, fontweight="bold")
    ax2.set_ylim(0.24, 0.62)
    ax2.grid(alpha=0.30)
    ax2.legend(loc="lower right", fontsize=7.9, framealpha=0.94)

    fig.tight_layout()
    for fname in ("S8_Resolution_Proof_Updated.pdf", "S8_Resolution_Proof_Updated.png"):
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    print("\nSaved 'S8_Resolution_Proof_Updated.pdf' and 'S8_Resolution_Proof_Updated.png'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_s8_rsd_audit()
