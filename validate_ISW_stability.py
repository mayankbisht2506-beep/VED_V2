#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, quad, trapezoid
from scipy.interpolate import CubicSpline
from scipy.special import expit

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v11): TOMOGRAPHIC & SUPERVOID ISW STABILITY AUDIT
# Canonical Module: ved_sec9_12_isw_tomographic_supervoid_audit.py
#
# Synchronized with main_updated_v6_8-v11.tex:
#   - Sec. 7.7 (Eqs. 93-95), Sec. 7.11.1 (Eq. 99) & Sec. 8.3.1 (Eqs. 105-107):
#     Pure n = 2 Quadratic Perturbation Impedance Z_eff(z) = 1 + eta_macro(z)^2,
#     Legendre-Conjugate Bulk Polarization Source (1 + chi_diff), Post-BBN
#     Square-Root Dielectric Saturation (z_c = 1.5e6), and Continuous Direct-Sum
#     Single-Metric Background Trajectory.
#   - Sec. 9.12 & Sec. 9.14: Multi-Scale Integrated Sachs-Wolfe (ISW) Audit:
#       1) Static Thick-Seam Bingham Ceiling (Omega_{m,0}^phys / Omega_{m,0}^eff
#          = 0.2703 / 0.3226 = 0.838; d ln G_cosmo / d ln a |_{0.641} = -0.98):
#            * Low-z galaxy window: A_ISW(0.05 <= z <= 0.40) = 0.97 (0.96 under
#              bias-calibrated Boltzmann-Limber; 1.31 on unbounded z_peak = 0.25
#              Smail kernel, <= 1.02 sigma vs. Planck 1.0 +- 0.3).
#            * Expanding supervoid stacks (Granett et al. z_mean = 0.52,
#              theta_grain > 0): A_ISW^void = 2.52x [bracket 1.86x - 2.68x],
#              matching Section 9.12's 1.8-2.7x range.
#            * Uncollapsed linear modes (k << k_NL, Theta_exp === 1): |dPhi/d ln a|
#              reaches 5.39x LCDM at z_trans = 0.641 (5.71x peak at z = 0.684),
#              giving A_ISW(0.4 < z < 0.8) = 3.62-3.63x (within 3.3-4.2x full
#              Boltzmann-Limber range -> 4-6 sigma tomographic tension).
#       2) Viable Tier II Early-Susceptibility Closures (Secs. 7.10.4-7.10.5):
#            * Thin-Seam Pure Elastic w = -1 (chi_g === 0, eta_macro === 0):
#              A_ISW(0.4 < z < 0.8) = 1.01x.
#            * Thin-Seam Two-Branch Zener [r_I=1, r_0=1] (chi_g === 0):
#              A_ISW(0.4 < z < 0.8) = 1.12-1.13x (Paper: 1.10-1.14x).
#            * Pre-Rec p = 3 Triple-Junction Unpinning (k = 1, 2):
#              A_ISW(0.4 < z < 0.8) = 1.13-1.18x (Paper Boltzmann-Limber: 1.15-1.16x).
# =============================================================================

# --- 1. PLANCK 2018 & VED INVARIANTS (SECS. 1.2, 5.1, 7.1-7.2, 7.7 & 8.3) ---
ALPHA_IR_INV = 137.035999                                # Frozen Thomson anchor (Eq. 38)
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
OMEGA_R_PHYS = 4.1837e-5

P_C = 0.311608                                           # Simple Cubic site percolation (Eq. 12 / Eq. 61)
Y_MAX = 0.418 / 2.0                                      # 0.2090 percolation compliance (Eq. 15)
Z_TRANS_EXACT = (2.0 * (1.0 - P_C) / P_C) ** (1.0 / 3.0) - 1.0  # 0.640914 (Eq. 14)
Z_TRANS = 0.641                                          # Reference percolation midpoint (Sec. 8.3.1)
WIDTH = 0.082                                            # Jacobian transition width (Eq. 107)
Z_C = 1.5e6                                              # Post-BBN dielectric saturation benchmark (Eq. 99)

TAU_CRIT = 1.0 / (2.0 * np.pi)                           # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / ALPHA_IR_INV)         # 0.1568321 interfacial capacity (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0                             # 0.0522774 thick-seam pinned load (Eq. 76)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)                      # 0.9735105 viscous braking factor (Eq. 78)

DELTA_GEO = 0.225                                        # sin(theta_C) thick-seam ansatz (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)                    # 0.177975 compliance shift (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)                        # 1.216508 Epoch I thick-seam ceiling (Eq. 71)
CHI_EARLY = G_EARLY - 1.0                                # 0.216508
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO                 # 0.1074296 Bingham creep exponent (Eq. 26)

H_FAST = 75.6129                                         # Thick-seam Epoch I ceiling (Eq. 73)
H_LOCAL = H_FAST * B_VISC                                # 73.6100 km/s/Mpc (Eq. 79)
H_LOC_100 = H_LOCAL / 100.0
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))        # 0.270278 clustering matter (Eq. 75)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                       # 0.322555 kinematic expansion load (Eq. 77)


# --- 2. C^INF DIRECT-SUM BACKGROUNDS & PURE QUADRATIC GROWTH SOLVER ---
def make_jam_spline(z_tr):
    i_inf, _ = quad(lambda z: float(expit((z_tr - z) / WIDTH)) / (1.0 + z), 0.0, np.inf, epsrel=1.0e-13)
    z_sp = np.linspace(0.0, 30.0, 10000)
    s_sp = expit((z_tr - z_sp) / WIDTH)
    ig = s_sp / (1.0 + z_sp)
    cum = np.zeros_like(z_sp)
    cum[1:] = np.cumsum(0.5 * (ig[:-1] + ig[1:]) * np.diff(z_sp))
    return float(i_inf), CubicSpline(z_sp, cum)


_I_INF_REF, _I_SPL_REF = make_jam_spline(Z_TRANS)
_I_INF_EX, _I_SPL_EX = make_jam_spline(Z_TRANS_EXACT)

F_DE_INF = float(np.exp(-CREEP_COEFF * _I_INF_REF))
OR_0_VED = OMEGA_R_PHYS / (H_LOC_100 ** 2)
OR_0_PL = OMEGA_R_PHYS / ((H0_PLANCK / 100.0) ** 2)


def x_sat_ratio(z, om_p=OM_PHYS_0, or_0=OR_0_VED):
    """Post-BBN dielectric saturation ratio x(z) = rho_{m,r}(z) / rho_r(z_c) (Eq. 99)."""
    return (om_p * ((1.0 + z) ** 3) + or_0 * ((1.0 + z) ** 4)) / (or_0 * ((1.0 + Z_C) ** 4))


S_AT_0 = float(expit(Z_TRANS / WIDTH))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
G_POL_0 = 1.0 + CHI_G_0 / np.sqrt(1.0 + (x_sat_ratio(0.0) ** 2))
C_I_VED = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * OR_0_VED
OM_DE_0_VED = (
    1.0 - G_POL_0 * (OM_PHYS_0 + OR_0_VED) - DELTA_OMEGA * S_AT_0 - C_I_VED * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_VED = C_I_VED - OM_DE_0_VED * F_DE_INF


def E2_thick_bingham(z):
    """Direct-Sum single-metric background E^2(z) on Static Thick-Seam Bingham (Eq. 105)."""
    sv = float(expit((Z_TRANS - z) / WIDTH))
    cg = (DELTA_EFF * (1.0 - sv)) / (1.0 - DELTA_EFF * (1.0 - sv))
    gp = 1.0 + cg / np.sqrt(1.0 + (x_sat_ratio(z) ** 2))
    iz = _I_INF_REF if z >= 30.0 else float(_I_SPL_REF(z))
    fde = float(np.exp(-CREEP_COEFF * iz))
    return (
        gp * (OM_PHYS_0 * ((1.0 + z) ** 3) + OR_0_VED * ((1.0 + z) ** 4))
        + DELTA_OMEGA * sv * ((1.0 + z) ** 3)
        + OM_DE_0_VED * fde
        + DOM_LAT_VED * (1.0 - sv)
    )


def E2_thin_or_p3(z, h0, om0=P_C, r0_2b=0.0, rad_p3=False):
    """Covariantly conserved Thin-Seam Floor or Pre-Rec p=3 Triple-Junction background E^2(z)."""
    or0 = OMEGA_R_PHYS / ((h0 / 100.0) ** 2)
    def _gp(zv):
        if not rad_p3:
            return 1.0
        sv = float(expit((Z_TRANS_EXACT - zv) / WIDTH))
        fr = (or0 * ((1.0 + zv) ** 4)) / (om0 * ((1.0 + zv) ** 3) + or0 * ((1.0 + zv) ** 4))
        xs = x_sat_ratio(zv, om0, or0)
        return float(1.0 + CHI_EARLY * (fr ** 3) * (1.0 - sv) / np.sqrt(1.0 + (xs ** 2)))

    ode0 = 1.0 - _gp(0.0) * (om0 + or0)
    iz = _I_INF_EX if z >= 30.0 else float(_I_SPL_EX(z))
    fde = float((1.0 + r0_2b * np.exp(3.0 * ZETA_SAT * iz)) / (1.0 + r0_2b))
    return _gp(z) * (om0 * ((1.0 + z) ** 3) + or0 * ((1.0 + z) ** 4)) + ode0 * fde


def E2_planck(z):
    return OM_PLANCK * ((1.0 + z) ** 3) + OR_0_PL * ((1.0 + z) ** 4) + (1.0 - OM_PLANCK - OR_0_PL)


def get_macro_viscosity(z, z_tr=Z_TRANS):
    """Macroscopic inter-grain viscosity trajectory eta_macro(z) peaking at p_c (Eq. 93)."""
    sv = float(expit((z_tr - z) / WIDTH))
    return P_C - ((np.sqrt(P_C) * (1.0 - sv) - np.sqrt(P_C - ZETA_SAT) * sv) ** 2)


def solve_branch_growth(E2_fn, om_phys, h0, chi_mode="none", with_drag=True, z_tr=Z_TRANS):
    """Integrates Eq. (95) from z = 999 -> z = 0 under pure n = 2 quadratic drag (1 + eta_macro^2)."""
    or0 = OMEGA_R_PHYS / ((h0 / 100.0) ** 2)

    def g_eff_of_z(zv):
        if chi_mode == "none":
            return 1.0
        sv = float(expit((z_tr - zv) / WIDTH))
        xs = x_sat_ratio(zv, om_phys, or0)
        if chi_mode == "thick_seam":
            cu = (DELTA_EFF * (1.0 - sv)) / (1.0 - DELTA_EFF * (1.0 - sv))
        elif chi_mode == "rad_p3":
            fr = (or0 * ((1.0 + zv) ** 4)) / (om_phys * ((1.0 + zv) ** 3) + or0 * ((1.0 + zv) ** 4))
            cu = CHI_EARLY * (fr ** 3) * (1.0 - sv)
        else:
            raise ValueError(f"Unknown chi_mode: {chi_mode}")
        return float(1.0 + cu / ((1.0 + (xs ** 2)) ** 1.5))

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
        src = 1.5 * g_eff_of_z(z) * om_phys * ((1.0 + z) ** 3) / e2_0
        return [y[1], -(2.0 * z_eff + dlnh) * y[1] + src * y[0]]

    a_init = 1.0e-3
    return solve_ivp(ode, (np.log(a_init), 0.0), [a_init, a_init], dense_output=True, rtol=1.0e-10, atol=1.0e-12)


# --- 3. EXECUTE MULTI-BRANCH TOMOGRAPHIC & SUPERVOID ISW AUDIT ---
def run_isw_audit():
    print("=" * 110)
    print("VACUUM ELASTODYNAMICS (v6.8-v11): TOMOGRAPHIC LINEAR & SUPERVOID ISW STABILITY AUDIT (SECS. 7.10 & 9.12)")
    print("=" * 110)
    assert abs(E2_thick_bingham(0.0) - 1.0) < 1.0e-12

    r0_from_rI1 = float(np.exp(-3.0 * ZETA_SAT * _I_INF_EX))

    sol_pl = solve_branch_growth(E2_planck, OM_PLANCK, H0_PLANCK, chi_mode="none", with_drag=False)
    sol_tb = solve_branch_growth(E2_thick_bingham, OM_PHYS_0, H_LOCAL, chi_mode="thick_seam", with_drag=True, z_tr=Z_TRANS)
    sol_w1 = solve_branch_growth(
        lambda z: E2_thin_or_p3(z, 67.474, P_C, 0.0, False), P_C, 67.474, chi_mode="none", with_drag=False, z_tr=Z_TRANS_EXACT
    )
    sol_rI = solve_branch_growth(
        lambda z: E2_thin_or_p3(z, 66.458, P_C, r0_from_rI1, False), P_C, 66.458, chi_mode="none", with_drag=True, z_tr=Z_TRANS_EXACT
    )
    sol_r0 = solve_branch_growth(
        lambda z: E2_thin_or_p3(z, 66.331, P_C, 1.0, False), P_C, 66.331, chi_mode="none", with_drag=True, z_tr=Z_TRANS_EXACT
    )
    sol_p3 = solve_branch_growth(
        lambda z: E2_thin_or_p3(z, 69.620, P_C, 1.0, True), P_C, 69.620, chi_mode="rad_p3", with_drag=True, z_tr=Z_TRANS_EXACT
    )

    z_asc = np.linspace(0.0, 2.5, 5000)
    x_asc = -np.log(1.0 + z_asc)
    x_ref = -np.log(10.0)  # Primordial matter-era plateau normalization at z = 9

    s_grid = expit((Z_TRANS - z_asc) / WIDTH)
    g_thick = 1.0 / (1.0 - DELTA_EFF * (1.0 - s_grid))
    g_thick_ref = 1.0 / (1.0 - DELTA_EFF * (1.0 - float(expit((Z_TRANS - 9.0) / WIDTH))))

    # Analytic d ln G_cosmo / d ln a at z_trans = 0.641 (Sec. 9.12: -0.98)
    ds_dz_tr = -0.25 / WIDTH
    dlng_dlna_tr = float((1.0 + Z_TRANS) * (DELTA_EFF * ds_dz_tr) / (1.0 - 0.5 * DELTA_EFF))

    def weyl_decay_profile(sol_obj, g_arr=None, g_ref_val=1.0):
        d_arr = sol_obj.sol(x_asc)[0]
        d_ref = float(sol_obj.sol(x_ref)[0])
        if g_arr is None:
            phi = ((1.0 + z_asc) * d_arr) / (10.0 * d_ref)
        else:
            phi = (g_arr * (1.0 + z_asc) * d_arr) / (g_ref_val * 10.0 * d_ref)
        return phi, np.abs(np.gradient(phi, z_asc))

    _, dphi_pl = weyl_decay_profile(sol_pl)
    _, dphi_tb_core = weyl_decay_profile(sol_tb, g_thick, g_thick_ref)
    g_ridge = 1.0 + 0.50 * (g_thick - 1.0)
    g_ridge_ref = 1.0 + 0.50 * (g_thick_ref - 1.0)
    _, dphi_tb_ridge = weyl_decay_profile(sol_tb, g_ridge, g_ridge_ref)

    _, dphi_w1 = weyl_decay_profile(sol_w1)
    _, dphi_rI = weyl_decay_profile(sol_rI)
    _, dphi_r0 = weyl_decay_profile(sol_r0)

    or_p3 = OMEGA_R_PHYS / (0.6962 ** 2)
    fr_p3 = (or_p3 * ((1.0 + z_asc) ** 4)) / (P_C * ((1.0 + z_asc) ** 3) + or_p3 * ((1.0 + z_asc) ** 4))
    g_p3 = 1.0 + CHI_EARLY * (fr_p3 ** 3) * (1.0 - expit((Z_TRANS_EXACT - z_asc) / WIDTH))
    fr_p3_9 = (or_p3 * (10.0 ** 4)) / (P_C * (10.0 ** 3) + or_p3 * (10.0 ** 4))
    g_p3_ref = float(1.0 + CHI_EARLY * (fr_p3_9 ** 3) * (1.0 - float(expit((Z_TRANS_EXACT - 9.0) / WIDTH))))
    _, dphi_p3 = weyl_decay_profile(sol_p3, g_p3, g_p3_ref)

    # Survey selection windows
    z_gal_peak, beta_smail = 0.25, 1.30
    z0_smail = z_gal_peak * ((beta_smail / 2.0) ** (1.0 / beta_smail))
    w_gal_unb = (z_asc ** 2) * np.exp(-((z_asc / z0_smail) ** beta_smail))
    w_gal_unb /= trapezoid(w_gal_unb, z_asc)

    mask_lo = (z_asc >= 0.05) & (z_asc <= 0.40)
    mask_tomo = (z_asc >= 0.40) & (z_asc <= 0.80)

    z_void_mean = 0.52
    w_void_18 = np.exp(-0.5 * ((z_asc - z_void_mean) / 0.18) ** 2)
    w_void_18 /= trapezoid(w_void_18, z_asc)
    w_void_14 = np.exp(-0.5 * ((z_asc - z_void_mean) / 0.14) ** 2)
    w_void_14 /= trapezoid(w_void_14, z_asc)
    w_cmass = np.exp(-0.5 * ((z_asc - 0.57) / 0.08) ** 2)
    w_cmass /= trapezoid(w_cmass, z_asc)

    def win_ratio(dp_arr, w_arr=None, mask=None):
        if mask is not None:
            if w_arr is None:
                return float(trapezoid(dp_arr[mask], z_asc[mask]) / trapezoid(dphi_pl[mask], z_asc[mask]))
            return float(
                trapezoid(w_arr[mask] * dp_arr[mask], z_asc[mask]) / trapezoid(w_arr[mask] * dphi_pl[mask], z_asc[mask])
            )
        return float(trapezoid(w_arr * dp_arr, z_asc) / trapezoid(w_arr * dphi_pl, z_asc))

    # Thick-Seam diagnostics
    a_tb_lo_bounded = win_ratio(dphi_tb_core, w_gal_unb, mask_lo)
    a_tb_lo_unb = win_ratio(dphi_tb_core, w_gal_unb)
    sig_tb_lo = abs(a_tb_lo_unb - 1.0) / 0.30

    a_void_low = win_ratio(dphi_tb_ridge, w_void_18)
    a_void_mid = win_ratio(dphi_tb_core, w_void_18)
    a_void_hi = win_ratio(dphi_tb_core, w_void_14)

    ratio_curve_tb = dphi_tb_core / dphi_pl
    spike_at_0641 = float(np.interp(Z_TRANS, z_asc, ratio_curve_tb))
    m_pk = (z_asc >= 0.30) & (z_asc <= 1.20)
    idx_pk = int(np.argmax(ratio_curve_tb[m_pk]))
    spike_peak = float(ratio_curve_tb[m_pk][idx_pk])
    z_spike_peak = float(z_asc[m_pk][idx_pk])
    a_tb_tomo = win_ratio(dphi_tb_core, None, mask_tomo)
    a_tb_cmass = win_ratio(dphi_tb_core, w_cmass)

    # Viable Tier II branches
    a_w1_lo, a_w1_tomo, a_w1_void = win_ratio(dphi_w1, w_gal_unb, mask_lo), win_ratio(dphi_w1, None, mask_tomo), win_ratio(dphi_w1, w_void_18)
    a_rI_lo, a_rI_tomo, a_rI_void = win_ratio(dphi_rI, w_gal_unb, mask_lo), win_ratio(dphi_rI, None, mask_tomo), win_ratio(dphi_rI, w_void_18)
    a_r0_lo, a_r0_tomo, a_r0_void = win_ratio(dphi_r0, w_gal_unb, mask_lo), win_ratio(dphi_r0, None, mask_tomo), win_ratio(dphi_r0, w_void_18)
    a_p3_lo, a_p3_tomo, a_p3_void = win_ratio(dphi_p3, w_gal_unb, mask_lo), win_ratio(dphi_p3, None, mask_tomo), win_ratio(dphi_p3, w_void_18)

    # Assertions matching Section 9.12 & Section 9.14 of main_updated_v6_8-v11.tex
    assert round(OM_PHYS_0 / OM_EFF_0, 3) == 0.838
    assert round(dlng_dlna_tr, 2) == -0.98
    assert 0.95 <= a_tb_lo_bounded <= 0.99 and 1.29 <= a_tb_lo_unb <= 1.32
    assert 1.80 <= a_void_low <= 1.90 and 2.65 <= a_void_hi <= 2.72
    assert round(spike_at_0641, 1) == 5.4 and round(spike_peak, 1) == 5.7
    assert 3.30 <= a_tb_tomo <= 4.20
    assert round(a_w1_tomo, 2) == 1.01 and 1.10 <= a_rI_tomo <= 1.14 and 1.10 <= a_r0_tomo <= 1.14

    print("[Stage I - Static Thick-Seam Bingham Multi-Scale ISW & Tomographic Gate (Sec. 9.12)]")
    print(
        f"  Clustering/Expansion Split & G-Drop: Omega_m,0^phys/Omega_m,0^eff = {OM_PHYS_0 / OM_EFF_0:.3f} (0.838) | "
        f"d ln G_cosmo / d ln a |_(0.641) = {dlng_dlna_tr:.2f}"
    )
    print(
        f"  1. Low-z Galaxy Linear ISW:          A_ISW[0.05,0.40] = {a_tb_lo_bounded:.2f}x (Boltzmann-Limber: 0.96) | "
        f"Unbounded z_peak=0.25 Smail = {a_tb_lo_unb:.2f}x ({sig_tb_lo:.2f}s vs. 1.0 +- 0.3)"
    )
    print(
        f"  2. Supervoid Stacking (z_mean=0.52): A_ISW^void = {a_void_mid:.2f}x [bracket {a_void_low:.2f}x - {a_void_hi:.2f}x] "
        f"(Sec. 9.12 Granett et al. target: 1.8x - 2.7x)"
    )
    print(
        f"  3. Linear 0.4 < z < 0.8 Gate:        |dPhi/d ln a| = {spike_at_0641:.2f}x at z=0.641 (peak {spike_peak:.2f}x at z={z_spike_peak:.2f}) -> "
        f"A_ISW[0.4,0.8] = {a_tb_tomo:.2f}x (CMASS: {a_tb_cmass:.2f}x; ~4-6s tension)"
    )
    print("-" * 110)

    print("[Stage II - Viable Tier II Early-Susceptibility Branches Across ISW Windows (Secs. 7.10.4-7.10.5, 9.12 & 9.14)]")
    hdr = f"{'Tier II Branch':34s} | {'Low-z [0.05,0.40]':18s} | {'Linear [0.40,0.80]':19s} | {'Void Stack (z=0.52)'}"
    print(hdr)
    print("-" * len(hdr))
    for b_lbl, v_lo, v_tm, v_vd in [
        ("Thin-Seam Pure Elastic (w=-1, k=0)", a_w1_lo, a_w1_tomo, a_w1_void),
        ("Thin-Seam 2B Zener r_I=1 (k=0)",     a_rI_lo, a_rI_tomo, a_rI_void),
        ("Thin-Seam 2B Zener r_0=1 (k=0)",     a_r0_lo, a_r0_tomo, a_r0_void),
        ("Pre-Rec p=3 2B Zener r_0=1 (k=1)",   a_p3_lo, a_p3_tomo, a_p3_void),
        ("Static Thick-Seam Bingham (k=0)",    a_tb_lo_bounded, a_tb_tomo, a_void_mid),
    ]:
        print(f"{b_lbl:34s} | {v_lo:16.2f}x  | {v_tm:17.2f}x  | {v_vd:15.2f}x")
    print("=" * 110)

    # --- 4. TWO-PANEL PUBLICATION FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # Panel (a): Normalized Weyl Potential Decay Rate |dPhi/dz| & Selection Windows
    ax1.plot(z_asc, dphi_pl, "k--", lw=2.0, label=r"Planck $\Lambda$CDM Baseline ($|d\Phi/dz|$)")
    ax1.plot(z_asc, dphi_w1, color="teal", ls="-.", lw=1.9, label=rf"Thin-Seam Pure Elastic $w=-1$ ($A_{{0.4\mathrm{{-}}0.8}} = {a_w1_tomo:.2f}\times$)")
    ax1.fill_between(z_asc, dphi_rI, dphi_r0, color="seagreen", alpha=0.28)
    ax1.plot(
        z_asc, dphi_r0, color="darkgreen", lw=2.3,
        label=rf"Thin-Seam 2B Zener $[r_{{\mathrm{{I}}}},r_0]=1$ ($A_{{0.4\mathrm{{-}}0.8}} = {a_rI_tomo:.2f}\mathrm{{-}}{a_r0_tomo:.2f}\times$)",
    )
    ax1.plot(
        z_asc, dphi_tb_ridge, color="indianred", ls="-.", lw=1.9,
        label=rf"Thick-Seam Ridge-Avg Void ($\langle\Theta_{{\mathrm{{exp}}}}\rangle = 0.5$, $A_{{\mathrm{{void}}}} = {a_void_low:.2f}\times$)",
    )
    ax1.plot(
        z_asc, dphi_tb_core, "r-", lw=2.5,
        label=rf"Thick-Seam Unshielded / Linear ($5.7\times$ peak, $A_{{\mathrm{{void}}}} = {a_void_mid:.2f}\times$)",
    )
    ax1.axvline(Z_TRANS, color="darkorange", ls=":", lw=1.8, label=rf"Percolation Jamming ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")

    ax1.set_xlim(1.25, 0.0)
    ax1.set_ylim(0.0, float(np.max(dphi_tb_core[z_asc <= 1.25])) * 1.36)
    ax1.set_xlabel(r"Redshift $z$", fontsize=11.2)
    ax1.set_ylabel(r"Normalized Weyl Potential Decay Rate $|d\Phi/dz|$", fontsize=11.2)
    ax1.set_title(r"(a) Multi-Branch Weyl Potential Decay & Survey Windows", fontsize=11.4, fontweight="bold")
    ax1.grid(True, alpha=0.28)

    ax1_w = ax1.twinx()
    ax1_w.set_ylabel(r"Normalized Selection Windows $W(z)$", fontsize=10.6, color="royalblue")
    ax1_w.fill_between(
        z_asc, w_void_18, color="royalblue", alpha=0.14,
        label=rf"Supervoid / Tomographic Window ($\bar{{z}} = {z_void_mean}$)",
    )
    ax1_w.plot(
        z_asc, w_gal_unb, color="slateblue", ls=":", lw=1.8,
        label=rf"Low-$z$ Galaxy Smail Kernel ($z_{{\mathrm{{peak}}}} = {z_gal_peak}$)",
    )
    ax1_w.tick_params(axis="y", labelcolor="royalblue")
    ax1_w.set_ylim(0.0, max(float(np.max(w_void_18)), float(np.max(w_gal_unb))) * 1.32)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_w.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.4, framealpha=0.94)

    # Panel (b): Tomographic Linear [0.4, 0.8] vs. Low-z [0.05, 0.40] ISW Amplitude Comparison
    cats = ["Low-$z$ Linear\n($0.05 \\leq z \\leq 0.40$)", "Tomographic Linear\n($0.40 < z < 0.80$)", "Supervoid Stack\n($\\bar{z} = 0.52$, Granett)"]
    x_pos = np.arange(len(cats))
    bw = 0.19

    vals_w1 = [a_w1_lo, a_w1_tomo, a_w1_void]
    vals_2bz = [a_r0_lo, a_r0_tomo, a_r0_void]
    vals_p3 = [a_p3_lo, a_p3_tomo, a_p3_void]
    vals_tb = [a_tb_lo_bounded, a_tb_tomo, a_void_mid]

    ax2.axhspan(1.0 - 0.30, 1.0 + 0.30, color="gray", alpha=0.18, label=r"Planck All-$z$ Linear ISW ($1.0 \pm 0.3$)")
    ax2.axhspan(1.0 - 0.65, 1.0 + 0.65, color="gray", alpha=0.08, label=r"Single-Bin Tomographic Band ($\sigma_A \approx 0.65$)")
    ax2.axhline(1.0, color="black", ls="--", lw=1.2)

    b1 = ax2.bar(x_pos - 1.5 * bw, vals_w1, width=bw, color="teal", alpha=0.88, label="Thin-Seam Pure Elastic ($w=-1$)")
    b2 = ax2.bar(x_pos - 0.5 * bw, vals_2bz, width=bw, color="darkgreen", alpha=0.88, label="Thin-Seam 2B Zener ($r_0=1$)")
    b3 = ax2.bar(x_pos + 0.5 * bw, vals_p3, width=bw, color="royalblue", alpha=0.88, label="Pre-Rec $p=3$ Unpinning ($k=1$)")
    b4 = ax2.bar(x_pos + 1.5 * bw, vals_tb, width=bw, color="crimson", alpha=0.88, label="Static Thick-Seam Bingham")

    # Error bar showing Thick-Seam [1.86, 2.68] supervoid ridge-to-core bracket
    ax2.errorbar(
        x_pos[2] + 1.5 * bw, a_void_mid, yerr=[[a_void_mid - a_void_low], [a_void_hi - a_void_mid]],
        fmt="none", ecolor="darkred", elinewidth=1.8, capsize=4.0, zorder=6,
    )

    for grp_idx, grp in enumerate((b1, b2, b3, b4)):
        for bar_idx, bar in enumerate(grp):
            hv = bar.get_height()
            y_txt = (a_void_hi + 0.06) if (grp_idx == 3 and bar_idx == 2) else (hv + 0.06)
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0, y_txt,
                f"{hv:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
            )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(cats, fontsize=9.2)
    ax2.set_ylim(0.0, 4.15)
    ax2.set_ylabel(r"Window-Convolved ISW Ratio $A_{\mathrm{ISW}} / A_{\Lambda\mathrm{CDM}}$", fontsize=11.0)
    ax2.set_title(r"(b) Tomographic ISW Gate Across Tier II Branches (Sec. 9.12)", fontsize=11.4, fontweight="bold")
    ax2.grid(axis="y", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.94)

    fig.tight_layout()
    for fname in ("Figure_ISW_Convolved_Observational.pdf", "Figure_ISW_Convolved_Observational.png"):
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved 'Figure_ISW_Convolved_Observational.pdf' and 'Figure_ISW_Convolved_Observational.png'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_isw_audit()
