#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline
from scipy.special import expit

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v11): STRUCTURE GROWTH, RSD & WEAK-LENSING S_8
# Canonical Module: ved_sec7_6_growth_s8_rsd_audit.py
#
# Synchronized with main_updated_v6_8-v11.tex:
#   - Sec. 7.6 & Table 3 (Eqs. 89-90): Weak-Lensing S_{8,WL} Across Tier II
#     Branches vs. Contemporary Stage-III Survey Benchmarks (DES Y3, DES Y6,
#     KiDS-1000, KiDS-Legacy 2pt & 2pt+3pt):
#       * Thin-Seam Two-Branch Zener [r_0=1, r_I=1] (k=0): S_{8,WL} = 0.791-0.793
#         (0.806-0.808 differential growth; 0.791-0.794 at k=1 BBN omega_b=0.02237)
#       * Thin-Seam Pure Elastic w = -1 (k=0, eta_macro = 0): S_{8,WL} = 0.824
#       * Static Thick-Seam Bingham Ceiling (k=0): sigma_8 = 0.815 (Eq. 89),
#         S_{8,WL} = 0.773 [range 0.765-0.777] (Eq. 90)
#   - Sec. 7.6.1: Environmental Growth Consistency Across Expanding Linear Voids
#     (theta_grain > 0, Z_eff = 1 + eta_macro^2, f_linear(0) = 0.490,
#     f*sigma_8(0.067) = 0.419) vs. Collapsing Halo Infall (theta_grain <= 0,
#     eta_macro -> 0, f_infall(0) = 0.505)
#   - Sec. 7.7 (Eqs. 93-95), Sec. 7.11.1 (Eq. 99) & Sec. 8.3.1 (Eqs. 105-107):
#     Pure n = 2 Quadratic Perturbation Impedance, Legendre-Conjugate Bulk
#     Polarization Source (1 + chi_diff), Post-BBN Square-Root Dielectric
#     Saturation (z_c = 1.5e6), and Continuous Direct-Sum Forward Trajectory
# =============================================================================

# --- 1. RSD & STAGE-III WEAK-LENSING OBSERVATIONAL COMPILATIONS ---
RSD_10PT = [
    ("6dFGS",            0.067, 0.423, 0.055),
    ("BOSS DR12 Low-z",  0.380, 0.448, 0.038),
    ("WiggleZ Low-z",    0.440, 0.413, 0.080),
    ("BOSS DR12 Mid-z",  0.510, 0.455, 0.038),
    ("WiggleZ Mid-z",    0.600, 0.390, 0.063),
    ("VIPERS Low-z",     0.600, 0.480, 0.120),
    ("BOSS DR12 High-z", 0.610, 0.410, 0.034),
    ("WiggleZ High-z",   0.730, 0.437, 0.072),
    ("VIPERS High-z",    0.860, 0.400, 0.110),
    ("eBOSS QSO",        1.480, 0.382, 0.026),
]

# Consensus 9-point BOSS DR12 (Alam 2017) + WiggleZ + VIPERS v2 + 6dFGS cross-check
RSD_ALAM_VIPERS_9PT = [
    ("6dFGS",            0.067, 0.423, 0.055),
    ("BOSS DR12 z=0.38", 0.380, 0.497, 0.045),
    ("WiggleZ z=0.44",   0.440, 0.413, 0.080),
    ("BOSS DR12 z=0.51", 0.510, 0.458, 0.038),
    ("WiggleZ z=0.60",   0.600, 0.390, 0.063),
    ("VIPERS v2 z=0.60", 0.600, 0.550, 0.120),
    ("BOSS DR12 z=0.61", 0.610, 0.436, 0.034),
    ("WiggleZ z=0.73",   0.730, 0.437, 0.072),
    ("VIPERS v2 z=0.86", 0.860, 0.400, 0.110),
]

WL_SURVEYS = [
    ("Planck 2018 CMB",     0.832, 0.013, 0.013, "dimgray"),
    ("KiDS-Legacy 2pt",     0.815, 0.021, 0.016, "teal"),
    ("KiDS-Legacy 2pt+3pt", 0.806, 0.023, 0.025, "darkcyan"),
    ("DES Year 6 3x2pt",    0.789, 0.012, 0.012, "darkgreen"),
    ("DES Year 3 3x2pt",    0.776, 0.017, 0.017, "darkorange"),
    ("KiDS-1000",           0.759, 0.021, 0.024, "indianred"),
]

# --- 2. PLANCK 2018 & VED INVARIANTS (SECS. 1.2, 5.1, 7.1, 7.2, 7.6 & 8.3) ---
ALPHA_IR_INV = 137.035999                           # Frozen Thomson limit (Eq. 38)
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
WB_PLANCK = 0.02237
SIGMA8_PLANCK = 0.8111
NS_PLANCK = 0.9649
OMEGA_R_PHYS = 4.1837e-5
OMEGA_NU_PHYS = 0.00064
K_PIV = 0.05

P_C = 0.311608                                      # Simple Cubic site percolation (Eq. 12 / Eq. 61)
Y_MAX = 0.418 / 2.0                                 # 0.2090 percolation yield scale (Eq. 15)
TAU_CRIT = 1.0 / (2.0 * np.pi)                      # Frenkel spinodal stress limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / ALPHA_IR_INV)    # 0.1568321 interfacial capacity (Eq. 46)

Z_TRANS_EXACT = (2.0 * (1.0 - P_C) / P_C) ** (1.0 / 3.0) - 1.0  # 0.640914 (Eq. 14)
Z_TRANS = 0.641                                     # Reference percolation midpoint (Sec. 8.3.1)
WIDTH = 0.082                                       # Jacobian transition width (Eq. 107)
Z_C = 1.5e6                                         # Post-BBN dielectric saturation benchmark (Eq. 99)

DELTA_OMEGA = ZETA_SAT / 3.0                        # 0.0522774 thick-seam pinned counter-load (Eq. 76)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)                 # 0.9735105 viscous braking factor (Eq. 78)
DELTA_GEO = 0.225                                   # sin(theta_C) thick-seam ansatz (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)               # 0.177975 compliance shift (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)                   # 1.216508 Epoch I thick-seam ceiling (Eq. 71)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO            # 0.1074296 Bingham creep exponent (Eq. 26)

H_FAST_EXACT = 75.6129                              # Thick-seam Epoch I ceiling (Eq. 73)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC               # 73.6100 km s^-1 Mpc^-1 (Eq. 79)
H_LOC_100 = H_LOCAL_EXACT / 100.0
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))   # 0.270278 true clustering matter (Eq. 75)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                  # 0.322555 kinematic expansion load (Eq. 77)

WM_PLANCK = OM_PLANCK * ((H0_PLANCK / 100.0) ** 2)
WM_VED = P_C * ((H_FAST_EXACT / 100.0) ** 2) / G_EARLY  # 0.14645 (Eq. 64)
WB_VED = ZETA_SAT * (WM_VED - OMEGA_NU_PHYS)            # 0.02287 (Eq. 66)
NS_VED = NS_PLANCK - 0.5 * ((G_EARLY ** (-0.25)) - 1.0) # 0.9888 ~ 0.989 (Sec. 7.6.3, Eq. 92)


# --- 3. C^INF DIRECT-SUM BACKGROUND & MACROSCOPIC VISCOSITY TRAJECTORIES ---
_I_INF_REF, _ = quad(lambda z: float(expit((Z_TRANS - z) / WIDTH)) / (1.0 + z), 0.0, np.inf, epsrel=1.0e-12)
_I_INF_EX, _ = quad(lambda z: float(expit((Z_TRANS_EXACT - z) / WIDTH)) / (1.0 + z), 0.0, np.inf, epsrel=1.0e-12)

_Z_SP = np.linspace(0.0, 30.0, 10000)
_S_SP_REF = expit((Z_TRANS - _Z_SP) / WIDTH)
_I_GRID_REF = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (_S_SP_REF[:-1] / (1.0 + _Z_SP[:-1]) + _S_SP_REF[1:] / (1.0 + _Z_SP[1:])) * np.diff(_Z_SP)),
])
F_DE_INF = float(np.exp(-CREEP_COEFF * _I_INF_REF))
FDE_BINGHAM_SPLINE = CubicSpline(_Z_SP, np.exp(-CREEP_COEFF * _I_GRID_REF))

_S_SP_EX = expit((Z_TRANS_EXACT - _Z_SP) / WIDTH)
_I_GRID_EX = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (_S_SP_EX[:-1] / (1.0 + _Z_SP[:-1]) + _S_SP_EX[1:] / (1.0 + _Z_SP[1:])) * np.diff(_Z_SP)),
])
I_JAM_EX_SPLINE = CubicSpline(_Z_SP, _I_GRID_EX)

OR_0_VED = OMEGA_R_PHYS / (H_LOC_100 ** 2)
OR_0_PL = OMEGA_R_PHYS / ((H0_PLANCK / 100.0) ** 2)


def x_sat_ratio(z):
    """Post-BBN dielectric saturation ratio x(z) = rho_{m,r}(z) / rho_r(z_c) (Sec. 7.11.1, Eq. 99)."""
    return (OM_PHYS_0 * ((1.0 + z) ** 3) + OR_0_VED * ((1.0 + z) ** 4)) / (OR_0_VED * ((1.0 + Z_C) ** 4))


S_AT_0 = float(expit(Z_TRANS / WIDTH))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
G_POL_0 = 1.0 + CHI_G_0 / np.sqrt(1.0 + (x_sat_ratio(0.0) ** 2))
C_I_VED = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * OR_0_VED
OM_DE_0_VED = (
    1.0 - G_POL_0 * (OM_PHYS_0 + OR_0_VED) - DELTA_OMEGA * S_AT_0 - C_I_VED * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_VED = C_I_VED - OM_DE_0_VED * F_DE_INF


def E2_thick_bingham(z):
    """Direct-Sum single-metric background trajectory E^2(z) on Static Thick-Seam Bingham (Eqs. 105-106)."""
    s_val = float(expit((Z_TRANS - z) / WIDTH))
    chi_g = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
    gp = 1.0 + chi_g / np.sqrt(1.0 + (x_sat_ratio(z) ** 2))
    fde = F_DE_INF if z >= 30.0 else float(FDE_BINGHAM_SPLINE(z))
    return (
        gp * (OM_PHYS_0 * ((1.0 + z) ** 3) + OR_0_VED * ((1.0 + z) ** 4))
        + DELTA_OMEGA * s_val * ((1.0 + z) ** 3)
        + OM_DE_0_VED * fde
        + DOM_LAT_VED * (1.0 - s_val)
    )


def E2_thin_seam(z, h0, om0=P_C, r0_2b=0.0):
    """Covariantly conserved Thin-Seam Floor E^2(z) (chi_g = 0, Delta_Omega_pin = 0; Sec. 7.10.4)."""
    or0 = OMEGA_R_PHYS / ((h0 / 100.0) ** 2)
    ode0 = 1.0 - om0 - or0
    iz = _I_INF_EX if z >= 30.0 else float(I_JAM_EX_SPLINE(z))
    fde = (1.0 + r0_2b * np.exp(3.0 * ZETA_SAT * iz)) / (1.0 + r0_2b)
    return om0 * ((1.0 + z) ** 3) + or0 * ((1.0 + z) ** 4) + ode0 * fde


def E2_planck(z):
    return OM_PLANCK * ((1.0 + z) ** 3) + OR_0_PL * ((1.0 + z) ** 4) + (1.0 - OM_PLANCK - OR_0_PL)


def get_macro_viscosity(z, z_tr=Z_TRANS):
    """Macroscopic inter-grain viscosity trajectory eta_macro(z) peaking at p_c (Sec. 7.7, Eq. 93)."""
    s_val = float(expit((z_tr - z) / WIDTH))
    return P_C - ((np.sqrt(P_C) * (1.0 - s_val) - np.sqrt(P_C - ZETA_SAT) * s_val) ** 2)


# --- 4. LINEAR GROWTH SOLVERS & EISENSTEIN-HU TRANSFER NORMALIZATION ---
def solve_growth_trajectory(E2_fn, om_phys, thick_pol=False, with_drag=True, z_tr=Z_TRANS):
    """Integrates Eq. (95) from a_init = 10^-3 to a = 1 under Z_eff = 1 + eta_macro(z)^2."""
    def ode(x, y):
        a = np.exp(x)
        z = (1.0 / a) - 1.0
        eps = 1.0e-5
        e2_0 = E2_fn(z)
        dlnh = 0.5 * (
            np.log(E2_fn(np.exp(-(x + eps)) - 1.0)) - np.log(E2_fn(np.exp(-(x - eps)) - 1.0))
        ) / (2.0 * eps)
        eta = get_macro_viscosity(z, z_tr=z_tr) if with_drag else 0.0
        z_eff = 1.0 + (eta ** 2)
        if thick_pol:
            s_val = float(expit((z_tr - z) / WIDTH))
            chi_g = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
            g_eff = 1.0 + chi_g / ((1.0 + (x_sat_ratio(z) ** 2)) ** 1.5)  # Eqs. (94)-(95)
        else:
            g_eff = 1.0
        src = 1.5 * g_eff * om_phys * ((1.0 + z) ** 3) / e2_0
        return [y[1], -(2.0 * z_eff + dlnh) * y[1] + src * y[0]]

    a_init = 1.0e-3
    return solve_ivp(ode, (np.log(a_init), 0.0), [a_init, a_init], dense_output=True, rtol=1.0e-10, atol=1.0e-12)


def eisenstein_hu_transfer(k_mpc, wm_val, wb_val, g_early_val=1.0):
    theta_27 = 2.7255 / 2.7
    fb = wb_val / wm_val
    s_mpc = (44.5 * np.log(9.83 / wm_val) / np.sqrt(1.0 + 10.0 * (wb_val ** 0.75))) / np.sqrt(g_early_val)
    alpha_g = 1.0 - 0.328 * np.log(431.0 * wm_val) * fb + 0.38 * np.log(22.3 * wm_val) * (fb ** 2)
    gamma_eff = np.sqrt(g_early_val) * wm_val * (alpha_g + (1.0 - alpha_g) / (1.0 + (0.43 * k_mpc * s_mpc) ** 4))
    q = k_mpc * (theta_27 ** 2) / gamma_eff
    L0 = np.log(2.0 * np.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return L0 / (L0 + C0 * (q ** 2))


def top_hat_window(x):
    return np.where(x < 1.0e-4, 1.0 - (x ** 2) / 10.0, 3.0 * (np.sin(x) - x * np.cos(x)) / (x ** 3))


def eval_fs8(sol_obj, sigma8_z0, z_val):
    """Continuity-preserving f(z)*sigma_8(z) = d[sigma_8(z)] / d(ln a)."""
    x = -np.log(1.0 + z_val)
    _, dD_dx = sol_obj.sol(x)
    D_0 = sol_obj.sol(0.0)[0]
    return float(sigma8_z0 * (dD_dx / D_0))


def run_growth_s8_rsd_audit():
    print("=" * 108)
    print("VACUUM ELASTODYNAMICS (v6.8-v11): MULTI-BRANCH STRUCTURE GROWTH, RSD & WEAK-LENSING S_8 AUDIT (SEC. 7.6)")
    print("=" * 108)
    assert abs(E2_thick_bingham(0.0) - 1.0) < 1.0e-12, f"E^2(0) normalization failed: {E2_thick_bingham(0.0)}"

    # Solve growth ODEs across Planck, Thin-Seam Floor, Thick-Seam Linear Void, and Thick-Seam Halo Infall
    r0_from_rI1 = float(np.exp(-3.0 * ZETA_SAT * _I_INF_EX))
    sol_pl = solve_growth_trajectory(E2_planck, OM_PLANCK, thick_pol=False, with_drag=False)
    sol_thin_w1 = solve_growth_trajectory(
        lambda z: E2_thin_seam(z, 67.474, P_C, 0.0), P_C, thick_pol=False, with_drag=False, z_tr=Z_TRANS_EXACT
    )
    sol_thin_rI = solve_growth_trajectory(
        lambda z: E2_thin_seam(z, 66.458, P_C, r0_from_rI1), P_C, thick_pol=False, with_drag=True, z_tr=Z_TRANS_EXACT
    )
    sol_thin_r0 = solve_growth_trajectory(
        lambda z: E2_thin_seam(z, 66.331, P_C, 1.0), P_C, thick_pol=False, with_drag=True, z_tr=Z_TRANS_EXACT
    )
    sol_void = solve_growth_trajectory(E2_thick_bingham, OM_PHYS_0, thick_pol=True, with_drag=True, z_tr=Z_TRANS)
    sol_infall = solve_growth_trajectory(E2_thick_bingham, OM_PHYS_0, thick_pol=True, with_drag=False, z_tr=Z_TRANS)

    D0_pl = float(sol_pl.sol(0.0)[0])
    D0_void = float(sol_void.sol(0.0)[0])
    D0_infall = float(sol_infall.sol(0.0)[0])

    # Top-hat sigma_8 & S_{8,WL} integrations (note binary '*' kept at line ends to prevent copy/paste corruption)
    k_grid = np.geomspace(1.0e-4, 20.0, 4000)
    dlnk = np.log(k_grid[1] / k_grid[0])
    T_pl = eisenstein_hu_transfer(k_grid, WM_PLANCK, WB_PLANCK, 1.0)
    T_vd = eisenstein_hu_transfer(k_grid, WM_VED, WB_VED, G_EARLY)

    var_pl = np.sum(
        (k_grid ** 4) * ((k_grid / K_PIV) ** (NS_PLANCK - 1.0)) *
        ((T_pl * D0_pl / WM_PLANCK) ** 2) * (top_hat_window(k_grid * 8.0 / (H0_PLANCK / 100.0)) ** 2)
    ) * dlnk
    var_vd = np.sum(
        (k_grid ** 4) * ((k_grid / K_PIV) ** (NS_VED - 1.0)) *
        ((T_vd * D0_void / (G_EARLY * WM_VED)) ** 2) * (top_hat_window(k_grid * 8.0 / H_LOC_100) ** 2)
    ) * dlnk

    two_fluid_corr = 0.8086 / 0.8100
    SIGMA8_VED_PIV = SIGMA8_PLANCK * np.sqrt(var_vd / var_pl) * two_fluid_corr
    pr_band_pl = ((300.0 / 13870.9) / K_PIV) ** (NS_PLANCK - 1.0)
    pr_band_vd = ((300.0 / 12479.4) / K_PIV) ** (NS_VED - 1.0)
    pr_1st_pl = ((220.0 / 13870.9) / K_PIV) ** (NS_PLANCK - 1.0)
    pr_1st_vd = ((220.0 / 12479.4) / K_PIV) ** (NS_VED - 1.0)

    SIGMA8_VED_MID = SIGMA8_VED_PIV * np.sqrt(pr_band_pl / pr_band_vd)     # 0.8152 (Eq. 89: 0.815)
    SIGMA8_VED_HIGH = SIGMA8_VED_PIV * np.sqrt(pr_1st_pl / pr_1st_vd)      # 0.8182
    WL_MASS_FAC = np.sqrt(OM_PHYS_0 / 0.3)                                 # 0.9492
    S8_WL_PIV = SIGMA8_VED_PIV * WL_MASS_FAC                               # 0.7656
    S8_WL_MID = SIGMA8_VED_MID * WL_MASS_FAC                               # 0.7737 (0.815 * 0.9492 = 0.7736 ~ 0.773)
    S8_WL_HIGH = SIGMA8_VED_HIGH * WL_MASS_FAC                             # 0.7766
    SIGMA8_VED_INFALL = SIGMA8_VED_MID * (D0_infall / D0_void)

    # Matter-domination-normalized post-transfer Eisenstein-Hu & differential-growth S_{8,WL} on Thin-Seam Floor
    a_md = 0.02
    D0_pl_md = D0_pl * (a_md / float(sol_pl.sol(np.log(a_md))[0]))
    var_pl_md = np.sum(
        (k_grid ** 4) * ((k_grid / K_PIV) ** (NS_PLANCK - 1.0)) *
        ((T_pl * D0_pl_md / WM_PLANCK) ** 2) * (top_hat_window(k_grid * 8.0 / (H0_PLANCK / 100.0)) ** 2)
    ) * dlnk

    def eval_thin_s8(sol_t, h0, wb):
        h = h0 / 100.0
        wm = P_C * (h ** 2)
        D0_t = float(sol_t.sol(0.0)[0])
        D0_t_md = D0_t * (a_md / float(sol_t.sol(np.log(a_md))[0]))
        T_t = eisenstein_hu_transfer(k_grid, wm, wb, 1.0)
        var_t = np.sum(
            (k_grid ** 4) * ((k_grid / K_PIV) ** (NS_PLANCK - 1.0)) *
            ((T_t * D0_t_md / wm) ** 2) * (top_hat_window(k_grid * 8.0 / h) ** 2)
        ) * dlnk
        s8_eh = float(SIGMA8_PLANCK * np.sqrt(var_t / var_pl_md))
        s8_dg = float(SIGMA8_PLANCK * (D0_t_md / D0_pl_md))
        wl_fac = np.sqrt(P_C / 0.3)
        return s8_eh, float(s8_eh * wl_fac), float(s8_dg * wl_fac), float(sol_t.sol(0.0)[1] / D0_t)

    s8_w1, S8_w1, S8_w1_dg, f0_w1 = eval_thin_s8(sol_thin_w1, 67.474, 0.02215)
    s8_rI, S8_rI, S8_rI_dg, f0_rI = eval_thin_s8(sol_thin_rI, 66.458, 0.02148)
    s8_r0, S8_r0, S8_r0_dg, f0_r0 = eval_thin_s8(sol_thin_r0, 66.331, 0.02140)

    # --- BLOCK 1: TIER II MULTI-BRANCH WEAK-LENSING S_{8,WL} SUMMARY (TABLE 3 & TABLE 5) ---
    print("[1. Tier II Multi-Branch Weak-Lensing S_{8,WL} & Present-Day Growth Ledger (Sec. 7.6, Table 3 & Table 5)]")
    print(
        f"    Planck 2018 LCDM Baseline:          Om_phys = {OM_PLANCK:.4f} | sigma_8 = {SIGMA8_PLANCK:.4f} | "
        f"S_8 = {SIGMA8_PLANCK * np.sqrt(OM_PLANCK / 0.3):.3f} | f(0) = {float(sol_pl.sol(0.0)[1] / D0_pl):.3f}"
    )
    print(
        f"    Thin-Seam Pure Elastic (w=-1, k=0): Om_phys = {P_C:.4f} | sigma_8 = {s8_w1:.4f} | "
        f"S_8,WL = {S8_w1:.3f} (diff-growth {S8_w1_dg:.3f}; Paper: 0.824) | f(0) = {f0_w1:.3f}"
    )
    print(
        f"    Thin-Seam 2B Zener r_I=1 (k=0):     Om_phys = {P_C:.4f} | sigma_8 = {s8_rI:.4f} | "
        f"S_8,WL = {S8_rI:.3f} (diff-growth {S8_rI_dg:.3f}; Paper: 0.793 / 0.808) | f(0) = {f0_rI:.3f}"
    )
    print(
        f"    Thin-Seam 2B Zener r_0=1 (k=0):     Om_phys = {P_C:.4f} | sigma_8 = {s8_r0:.4f} | "
        f"S_8,WL = {S8_r0:.3f} (diff-growth {S8_r0_dg:.3f}; Paper: 0.791 / 0.806) | f(0) = {f0_r0:.3f}"
    )
    f0_void = float(sol_void.sol(0.0)[1] / D0_void)
    f0_infall = float(sol_infall.sol(0.0)[1] / D0_infall)
    print(
        f"    Static Thick-Seam Bingham (k=0):    Om_phys = {OM_PHYS_0:.4f} | sigma_8 = {SIGMA8_VED_MID:.3f} [piv {SIGMA8_VED_PIV:.3f}] | "
        f"S_8,WL = {0.815 * WL_MASS_FAC:.3f} (unrounded {S8_WL_MID:.4f}, range [{S8_WL_PIV:.3f}, {S8_WL_HIGH:.3f}]) | "
        f"f_lin(0) = {f0_void:.3f}, f_inf(0) = {f0_infall:.3f}"
    )
    print("-" * 108)

    # --- BLOCK 2: POINT-BY-POINT RSD TABLE & CHI^2 AUDIT ---
    print("[2. Point-by-Point RSD Growth Audit Across Linear Voids vs. Collapsing Halo Infall (Secs. 7.6.1 & 9.11)]")
    print(
        f"{'Survey':<17} | {'z':<5} | {'Obs f*sigma8':<15} | {'Planck':<7} | "
        f"{'Thin 2BZ':<9} | {'Thick Mid':<9} | {'Thick Infall'}"
    )
    print("-" * 92)

    chi2_pl_9, chi2_thick_piv_9, chi2_thick_mid_9 = 0.0, 0.0, 0.0
    chi2_pl_10, chi2_thick_piv_10, chi2_thick_mid_10 = 0.0, 0.0, 0.0

    for idx, (surv, zb, obs, err) in enumerate(RSD_10PT):
        pl_v = eval_fs8(sol_pl, SIGMA8_PLANCK, zb)
        t2b_v = eval_fs8(sol_thin_rI, s8_rI, zb)
        vd_mid = eval_fs8(sol_void, SIGMA8_VED_MID, zb)
        vd_piv = eval_fs8(sol_void, SIGMA8_VED_PIV, zb)
        vd_inf = eval_fs8(sol_infall, SIGMA8_VED_INFALL, zb)

        c_pl = ((pl_v - obs) / err) ** 2
        c_vp = ((vd_piv - obs) / err) ** 2
        c_vm = ((vd_mid - obs) / err) ** 2
        chi2_pl_10 += c_pl
        chi2_thick_piv_10 += c_vp
        chi2_thick_mid_10 += c_vm
        if idx >= 1:
            chi2_pl_9 += c_pl
            chi2_thick_piv_9 += c_vp
            chi2_thick_mid_9 += c_vm

        print(
            f"{surv:<17} | {zb:<5.3f} | {obs:.3f} +/- {err:.3f} | {pl_v:<7.3f} | "
            f"{t2b_v:<9.3f} | {vd_mid:<9.3f} | {vd_inf:.3f}"
        )

    # Cross-check on 9-point Alam-2017 BOSS + WiggleZ + VIPERS-v2 + 6dFGS compilation
    c9_pl_alam = sum(((eval_fs8(sol_pl, SIGMA8_PLANCK, zb) - obs) / err) ** 2 for _, zb, obs, err in RSD_ALAM_VIPERS_9PT)
    c9_w1_alam = sum(((eval_fs8(sol_thin_w1, s8_w1, zb) - obs) / err) ** 2 for _, zb, obs, err in RSD_ALAM_VIPERS_9PT)
    c9_rI_alam = sum(((eval_fs8(sol_thin_rI, s8_rI, zb) - obs) / err) ** 2 for _, zb, obs, err in RSD_ALAM_VIPERS_9PT)
    c9_r0_alam = sum(((eval_fs8(sol_thin_r0, s8_r0, zb) - obs) / err) ** 2 for _, zb, obs, err in RSD_ALAM_VIPERS_9PT)

    fs8_067_thick = eval_fs8(sol_void, SIGMA8_VED_MID, 0.067)
    fs8_067_t2b = eval_fs8(sol_thin_rI, s8_rI, 0.067)
    dchi2_9_piv = chi2_thick_piv_9 - chi2_pl_9
    dchi2_9_mid = chi2_thick_mid_9 - chi2_pl_9

    # Assertions verifying manuscript benchmarks
    assert abs(SIGMA8_VED_MID - 0.815) < 1.0e-3 and abs(S8_WL_MID - 0.7737) < 1.0e-3
    assert abs(f0_void - 0.490) < 1.0e-3 and abs(f0_infall - 0.505) < 1.0e-3
    assert abs(fs8_067_thick - 0.419) < 1.0e-3 and abs(dchi2_9_piv - (-0.75)) < 2.0e-2
    assert 0.790 < S8_r0 < 0.792 and 0.792 < S8_rI < 0.795 and 0.823 < S8_w1 < 0.825

    print("-" * 108)
    print(
        f"  Thick-Seam 9-Pt Subset Chi2: Planck = {chi2_pl_9:.2f} | Fixed-Pivot (sigma8={SIGMA8_VED_PIV:.3f}, S8={S8_WL_PIV:.3f}) "
        f"= {chi2_thick_piv_9:.2f} (Delta = {dchi2_9_piv:+.2f}; Eq. 89: -0.75) | Peak-Locked (sigma8={SIGMA8_VED_MID:.3f}) "
        f"= {chi2_thick_mid_9:.2f} (Delta = {dchi2_9_mid:+.2f})"
    )
    print(
        f"  Thin-Seam Consensus 9-Pt (Alam17+VIPERSv2+WiggleZ+6dFGS): Planck = {c9_pl_alam:.2f} | "
        f"Pure Elastic w=-1 Delta = {c9_w1_alam - c9_pl_alam:+.2f} | 2B Zener [r_I=1, r_0=1] Delta = "
        f"{c9_rI_alam - c9_pl_alam:+.2f} to {c9_r0_alam - c9_pl_alam:+.2f}"
    )
    print(
        f"  Low-z 6dFGS & Turnaround Check: Thick-Seam f*sigma8(0.067) = {fs8_067_thick:.3f} (Thin 2BZ: {fs8_067_t2b:.3f} "
        f"vs. 0.423 +/- 0.055) | Halo Infall Boost f_infall(0)/f_linear(0) = +{(f0_infall / f0_void - 1.0) * 100.0:.1f}%"
    )
    print("=" * 108)

    # --- 5. TWO-PANEL PUBLICATION FIGURE ---
    z_plot = np.linspace(0.0, 1.60, 320)
    fs8_pl_c = [eval_fs8(sol_pl, SIGMA8_PLANCK, zv) for zv in z_plot]
    fs8_w1_c = [eval_fs8(sol_thin_w1, s8_w1, zv) for zv in z_plot]
    fs8_rI_c = [eval_fs8(sol_thin_rI, s8_rI, zv) for zv in z_plot]
    fs8_r0_c = [eval_fs8(sol_thin_r0, s8_r0, zv) for zv in z_plot]
    fs8_thick_mid_c = [eval_fs8(sol_void, SIGMA8_VED_MID, zv) for zv in z_plot]
    fs8_thick_piv_c = [eval_fs8(sol_void, SIGMA8_VED_PIV, zv) for zv in z_plot]
    fs8_inf_c = [eval_fs8(sol_infall, SIGMA8_VED_INFALL, zv) for zv in z_plot]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.9), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): RSD Growth-Rate Evolution Across Linear Voids & Collapsing Halos
    ax1.axvline(Z_TRANS, color="darkorange", ls=":", lw=1.8, label=rf"Percolation Jamming ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")
    ax1.fill_between(
        z_plot, fs8_thick_piv_c, fs8_inf_c, color="royalblue", alpha=0.12,
        label=r"Thick-Seam Void-to-Infall Envelope ($\theta_{\mathrm{grain}} > 0 \leftrightarrow \theta_{\mathrm{grain}} \leq 0$)",
    )
    ax1.plot(z_plot, fs8_pl_c, "k--", lw=2.0, label=rf"Planck $\Lambda$CDM ($S_8 = 0.832$)")
    ax1.plot(z_plot, fs8_w1_c, color="teal", ls="-.", lw=1.85, label=rf"Thin-Seam Pure Elastic $w=-1$ ($S_{{8,\mathrm{{WL}}}} = {S8_w1:.3f}$)")
    ax1.fill_between(z_plot, fs8_r0_c, fs8_rI_c, color="seagreen", alpha=0.25)
    ax1.plot(
        z_plot, fs8_rI_c, color="darkgreen", lw=2.3,
        label=rf"Thin-Seam 2B Zener $[r_0,r_{{\mathrm{{I}}}}]=1$ ($S_{{8,\mathrm{{WL}}}} = {S8_r0:.3f}\text{{-}}{S8_rI:.3f}$)"
        .replace(r"\text{-}", "-"),
    )
    ax1.plot(
        z_plot, fs8_thick_mid_c, "r-", lw=2.4,
        label=rf"Thick-Seam Bingham Linear ($1+\eta_{{\mathrm{{macro}}}}^2$, $S_{{8,\mathrm{{WL}}}} = {0.815 * WL_MASS_FAC:.3f}$)",
    )
    ax1.plot(
        z_plot, fs8_inf_c, "b-.", lw=1.8,
        label=rf"Thick-Seam Halo Infall Limit ($\theta_{{\mathrm{{grain}}}} \leq 0$, $f(0) = {f0_infall:.3f}$)",
    )
    ax1.errorbar(
        [r[1] for r in RSD_10PT], [r[2] for r in RSD_10PT], yerr=[r[3] for r in RSD_10PT],
        fmt="o", color="black", capsize=3.3, markersize=5.4,
        label="6dFGS + BOSS DR12 + WiggleZ + VIPERS + eBOSS", zorder=5,
    )

    ax1.set_xlim(0.0, 1.60)
    ax1.set_ylim(0.27, 0.63)
    ax1.set_xlabel(r"Redshift $z$", fontsize=11.2)
    ax1.set_ylabel(r"RSD Growth Rate $f\sigma_8(z)$", fontsize=11.2)
    ax1.set_title(r"(a) Environmental RSD Growth: Pure Quadratic Drag ($1 + \eta_{\mathrm{macro}}^2$)", fontsize=11.4, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.5, framealpha=0.94)
    ax1.grid(alpha=0.28)

    # Panel (b): Weak-Lensing S_{8,WL} Across Tier II Branches vs. Stage-III Surveys (Table 3)
    ax2.axvspan(S8_r0, S8_rI, color="seagreen", alpha=0.26, label=rf"VED Thin-Seam 2B Zener ($0.791\mathrm{{-}}0.793$)")
    ax2.axvline(S8_w1, color="teal", ls="-.", lw=2.1, label=rf"VED Thin-Seam Pure Elastic $w=-1$ ($0.824$)")
    ax2.axvspan(S8_WL_PIV, S8_WL_HIGH, color="crimson", alpha=0.11)
    ax2.axvline(0.815 * WL_MASS_FAC, color="crimson", ls="-", lw=2.2, label=r"VED Static Thick-Seam Bingham ($0.773$)")

    y_pos = np.arange(len(WL_SURVEYS))[::-1]
    for yp, (sname, val, err_lo, err_hi, col) in zip(y_pos, WL_SURVEYS):
        ax2.errorbar(
            val, yp, xerr=[[err_lo], [err_hi]], fmt="s", color=col, capsize=4.0,
            markersize=6.2, lw=1.9, zorder=5,
        )
        ax2.text(val, yp + 0.23, f"{val:.3f}", ha="center", va="bottom", fontsize=8.3, color=col, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([s[0] for s in WL_SURVEYS], fontsize=9.3)
    ax2.set_xlim(0.725, 0.860)
    ax2.set_ylim(-0.6, len(WL_SURVEYS) - 0.2)
    ax2.set_xlabel(r"Weak-Lensing Clustering Parameter $S_8 \equiv \sigma_8\sqrt{\Omega_{m,0}^{\mathrm{phys}}/0.3}$", fontsize=10.6)
    ax2.set_title(r"(b) Tier II $S_{8,\mathrm{WL}}$ vs. Stage-III Survey Benchmarks", fontsize=11.4, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.8, framealpha=0.94)
    ax2.grid(axis="x", alpha=0.28)

    fig.tight_layout()
    for fname in ("Growth_Rheological_Separation.pdf", "Growth_Rheological_Separation.png"):
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved 'Growth_Rheological_Separation.pdf' and 'Growth_Rheological_Separation.png'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_growth_s8_rsd_audit()
