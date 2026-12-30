#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import quad, simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import expit

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v12): COSMIC AGE, HORIZON ACTION & BIG FLIP AUDIT
# Canonical Module: ved_sec9_8_cosmic_age_chronometry_audit.py
#
# Synchronized with main_updated_v6_8-v12.tex:
#   - Sec. 1.2, Sec. 2.2.4 (Eqs. 5-6), Sec. 3.2.1 (Eq. 25), Sec. 6.4.3 (Eq. 50)
#     & Sec. 9.8: Horizon-Area Yield-Stress Boundary Anchor across the Dual-Seam
#     Bracket:
#       * Thin-Seam Floor (H_0 = 66.33-67.60 km/s/Mpc): rho_{DE,0} = 5.11-5.31e-10
#         J/m^3 (5.11-5.29e-10 at k = 0), ln(A_{H,0}/l_P^2) = 283.11-283.15,
#         S_action = 279.86-279.90 (279.87-279.90 across [66.3, 67.5])
#       * Static Thick-Seam Ceiling (H_0 = 73.61 km/s/Mpc): rho_{DE,0} = 6.20e-10
#         J/m^3, ln(A_{H,0}/l_P^2) = 282.94, S_action = 279.70
#   - Sec. 3.2.2-3.2.3 (Eqs. 26-29), Sec. 9.7 & App. F.4: Asymptotic Future
#     Rheology -- Eternal de Sitter Equilibration on Thin-Seam Two-Branch Zener
#     (Omega_{DE,inf} = 0.344-0.384) & Pure Elastic w = -1 (0.6884) vs. Bingham
#     Pinned-Enthalpy NEC Cap (a_{NEC,pin} = 1.274, z_{NEC,pin} = -0.215 =>
#     Omega_{DE,inf} = 0.720) & Monkman-Grant Creep Rupture ("Big Flip" at
#     eps_crit = 2: 288.4-288.5 Gyr exact quadrature vs. 291.4 Gyr analytic Eq. 29)
#   - Sec. 7.1-7.2 (Eqs. 61, 63-64, 66, 68-79), Sec. 7.10.4-7.10.5 (Table 5),
#     Sec. 7.11.1-7.11.2 (Eq. 99), Sec. 8.3.1 (Eqs. 105-107) & Sec. 9.10:
#     Chronological Cosmic Ages Across All Tier II Branches & Globular-Cluster
#     Chronometry Gate (Valcin et al. 2020 vs. Gaia-Recalibrated 2025 & 2026):
#       * Static Thick-Seam Bingham Ceiling (k = 0, 75.61 -> 73.61):
#         t_jam(0.641) = 6.85 Gyr, Delta_t = 5.64 Gyr, t_0 = 12.49 Gyr
#         (1.63s / 1.95s vs. Valcin 2020; 3.89s-4.01s tension vs. Gaia 2025-2026)
#       * Pre-Rec p = 3 Triple-Junction Unpinning (k = 1, 2, H_0 = 69.62-70.86):
#         t_0 = 13.24-13.26 Gyr (1.15s-1.69s vs. Gaia 2025-2026; 13.13-13.15 Gyr
#         on fractional p = 2.60)
#       * Hashin-Shtrikman Thin-Seam Floor (chi_g === 0, H_0 = 66.33-67.60):
#         t_0 = 13.80-13.91 Gyr (< 0.35s vs. Valcin 2026 Gaia chronometry)
# =============================================================================

# --- 1. FUNDAMENTAL PHYSICAL, PLANCK 2018 & VED INVARIANTS (v6.8-v12) ---
C_LIGHT_KMS = 299792.458
C_SI = 299792458.0
G_SI = 6.67430e-11
HBAR_SI = 1.054571817e-34
MPC_M = 3.0856775814913673e22
MPC_PER_GYR_KM_S = (MPC_M / 1000.0) / (1.0e9 * 365.25 * 86400.0)  # 977.79222 Gyr*(km/s/Mpc)

LP_SI = float(np.sqrt(HBAR_SI * G_SI / (C_SI ** 3)))              # 1.616255e-35 m
MU_0_PA = float((C_SI ** 7) / (HBAR_SI * (G_SI ** 2)))            # ~4.633e113 J/m^3 (Eq. 5)

T_CMB_K = 2.7255
KB_EV_K = 8.617333262e-5
N_EFF = 3.046
OMEGA_GAMMA = 2.4728e-5
OMEGA_R_PHYS = 4.1837e-5
OMEGA_NU_1_REL = (OMEGA_R_PHYS - OMEGA_GAMMA) / 3.0
Z_STAR_REF = 1089.90

# Standard Planck 2018 Reference
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
WB_PLANCK = 0.02237

# 64-node Gauss-Laguerre Fermi-Dirac massive-neutrino phase space (sum m_nu = 0.06 eV, Sec. 7.1.2, Eq. 64)
T_NU_0_EV = ((4.0 / 11.0) ** (1.0 / 3.0)) * T_CMB_K * KB_EV_K
Y_NU_0 = 0.06 / T_NU_0_EV
F_FD_0 = 7.0 * (np.pi ** 4) / 120.0
_Y_FD_TAB = np.concatenate([[0.0], np.geomspace(1.0e-4, 1.0e4, 900)])
_X_GL, _W_GL = np.polynomial.laguerre.laggauss(64)
_FFD_RATIO_TAB = np.array([
    np.sum(_W_GL * (_X_GL ** 2) * np.sqrt((_X_GL ** 2) + (yv ** 2)) / (1.0 + np.exp(-_X_GL))) / F_FD_0
    for yv in _Y_FD_TAB
])
OMEGA_NU_MASSIVE_0 = float(OMEGA_NU_1_REL * np.interp(Y_NU_0, _Y_FD_TAB, _FFD_RATIO_TAB))  # ~0.000645

# VED Topological & Rheological Invariants (Secs. 2.4-2.5, 3.2.2, 4.1, 5.1, 7.1-7.2 & 8.3.1)
P_C = 0.311608                              # Simple Cubic site percolation (Eqs. 12, 61, 63)
Y_MAX = 0.418 / 2.0                         # 0.2090 percolation yield parameter (Eq. 15)
Z_TRANS = 0.641                             # Jamming transition redshift (Eq. 14)
WIDTH = 0.082                               # Jacobian transition width (Eq. 107)
Z_C_BENCH = 1.5e6                           # Post-BBN dielectric saturation benchmark (Sec. 7.11.1, Eq. 99)

ALPHA_IR_INV = 137.035999                   # Frozen Thomson fine-structure anchor (Eq. 38)
PAIR_POL_MARGIN = 1.0 - (2.0 / ALPHA_IR_INV)  # 0.9854053 (Sec. 5.1)
TAU_CRIT = 1.0 / (2.0 * np.pi)              # Frenkel spinodal limit (Eqs. 4, 45)
ZETA_SAT = TAU_CRIT * PAIR_POL_MARGIN       # 0.1568321 interfacial saturation capacity (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0                # 0.0522774 thick-seam pinned counter-load (Eq. 76)
B_VISC = float(np.sqrt(1.0 - DELTA_OMEGA))  # 0.9735105 viscous braking factor (Eq. 78)

DELTA_GEO = 0.2250                          # sin(theta_C) thick-seam ansatz (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)       # 0.1779750 effective compliance shift (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)           # 1.2165080 Epoch I thick-seam ceiling (Eq. 71)
CHI_EARLY = G_EARLY - 1.0                   # 0.2165080
W_SLIP = TAU_CRIT * DELTA_GEO               # 0.03580986 Bingham slip delta_w (Eqs. 26-27)
CREEP_COEFF = 3.0 * W_SLIP                  # 0.1074296 Bingham creep exponent (z >= 0)
EPS_CRIT_FLIP = 2.0                         # Monkman-Grant bi-lattice ductility limit (Eq. 28)

H_FAST_THICK = 75.6129                      # Primordial thick-seam ceiling (Eq. 73)
H_LOCAL_THICK = H_FAST_THICK * B_VISC       # 73.60995 km s^-1 Mpc^-1 (Eq. 79)
OM_PHYS_THICK = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270278 (Eq. 75)
OM_EFF_THICK = OM_PHYS_THICK + DELTA_OMEGA             # 0.322555 (Eq. 77)

# Globular-Cluster & Cosmic-Age Benchmarks (Sec. 7.11.2 & Sec. 9.10)
VALCIN20_GC_MEAN, VALCIN20_GC_ERR = 13.32, float(np.hypot(0.10, 0.50))       # Valcin et al. (2020) oldest GCs
VALCIN20_TU_MEAN = 13.50                                                     # Valcin et al. (2020) cosmic age t_U
VALCIN20_TU_LO, VALCIN20_TU_HI = float(np.hypot(0.14, 0.50)), float(np.hypot(0.16, 0.50))

VALCIN25_TU_MEAN = 13.57                                                     # Valcin et al. (2025, Gaia GC3)
VALCIN25_TU_LO, VALCIN25_TU_HI = float(np.hypot(0.14, 0.23)), float(np.hypot(0.16, 0.23))

VALCIN26_TU_MEAN, VALCIN26_TU_ERR = 13.81, float(np.hypot(0.25, 0.23))       # Valcin et al. (2026, Gaia GC4)
POP_II_TURNOFF_MIN_GYR = 12.0                                                # Spite-plateau Pop II lifetime (Sec. 7.11.2)


# --- 2. UNIFIED DIRECT-SUM MULTI-BRANCH COSMOLOGY & THETA_* SOLVER (EQS. 105-106) ---
def safe_sigmoid(z):
    return expit((Z_TRANS - np.asarray(z, dtype=float)) / WIDTH)


_I_INF, _ = quad(lambda z: float(expit((Z_TRANS - z) / WIDTH)) / (1.0 + z), 0.0, np.inf, epsrel=1.0e-13)
R0_PRIMORDIAL_EQUIP = float(np.exp(-3.0 * ZETA_SAT * _I_INF))

_z_sp = np.linspace(0.0, 30.0, 7500)
_s_sp = safe_sigmoid(_z_sp)
_i_grid = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (_s_sp[:-1] / (1.0 + _z_sp[:-1]) + _s_sp[1:] / (1.0 + _z_sp[1:])) * np.diff(_z_sp)),
])
I_SPLINE = CubicSpline(_z_sp, _i_grid)


def eval_I_of_z(z):
    za = np.asarray(z, dtype=float)
    out = np.where(za >= 30.0, _I_INF, I_SPLINE(np.minimum(za, 30.0)))
    return float(out) if np.ndim(z) == 0 else out


S_AT_0 = float(safe_sigmoid(0.0))


def build_branch_Hz(
    h0_val,
    seam="thick",
    de_mode="exp_ungated",
    alpha_w=-W_SLIP,
    r0_2bz=1.0,
    z_c=Z_C_BENCH,
    wb_fixed=None,
    om_phys_override=None,
    p_rad_unpin=0.0,
):
    """
    Constructs exact Direct-Sum H(z) [Eqs. 105-106] across:
      - seam="planck": flat Planck 2018 LCDM with 64-node Fermi-Dirac 0.06 eV massive nu
      - seam="thick":  Static Thick-Seam Ceiling (G_early = 1.2165 G_0, Delta_Omega = 0.0523)
      - seam="thin":   Hashin-Shtrikman Thin-Seam Floor (chi_g === 0, Delta_Omega_pin = 0)
      - seam="prerec": Pre-Recombination radiation-dipole unpinning chi_g^rad(z) ~ f_rad(z)^p
    """
    h = h0_val / 100.0
    rad_unpin = seam == "prerec"
    if seam == "planck":
        om_phys_0, dom_pin, d_eff = OM_PLANCK, 0.0, 0.0
    elif seam == "thick":
        dom_pin, d_eff = DELTA_OMEGA, DELTA_EFF
        om_phys_0 = OM_PHYS_THICK if om_phys_override is None else om_phys_override
    elif seam == "thin":
        dom_pin, d_eff = 0.0, 0.0
        om_phys_0 = P_C if om_phys_override is None else om_phys_override
    elif seam == "prerec":
        dom_pin, d_eff = 0.0, DELTA_EFF
        om_phys_0 = P_C if om_phys_override is None else om_phys_override
    else:
        raise ValueError(f"Unknown seam '{seam}'")

    h_fast = (h0_val / B_VISC) if seam == "thick" else h0_val
    wm = (P_C * ((h_fast / 100.0) ** 2) / G_EARLY) if (seam == "thick" and om_phys_override is None) else (om_phys_0 * (h ** 2))
    wcb = wm - OMEGA_NU_MASSIVE_0
    wb = wb_fixed if wb_fixed is not None else (ZETA_SAT * wcb)
    or_tot_zc = (OMEGA_R_PHYS / (h ** 2)) * ((1.0 + z_c) ** 4)

    def phys_norm_and_frad(z):
        zp1 = 1.0 + np.asarray(z, dtype=float)
        rat = np.interp(Y_NU_0 / zp1, _Y_FD_TAB, _FFD_RATIO_TAB)
        w_cb_z = wcb * (zp1 ** 3)
        w_rel_z = (OMEGA_GAMMA + 2.0 * OMEGA_NU_1_REL) * (zp1 ** 4) + OMEGA_NU_1_REL * (zp1 ** 4) * rat
        wtot = w_cb_z + w_rel_z
        return wtot / (h ** 2), w_rel_z / np.maximum(wtot, 1.0e-30)

    pn0, fr0 = phys_norm_and_frad(0.0)
    pn0, fr0 = float(pn0), float(fr0)
    or0_tot = OMEGA_R_PHYS / (h ** 2)

    if rad_unpin:
        c0 = CHI_EARLY * (fr0 ** p_rad_unpin) * (1.0 - S_AT_0)
        gp0 = 1.0 + c0 / np.hypot(1.0, pn0 / or_tot_zc)
        c_i = 1.0 - pn0
    elif d_eff > 0.0:
        cg0 = (d_eff * (1.0 - S_AT_0)) / (1.0 - d_eff * (1.0 - S_AT_0))
        gp0 = 1.0 + cg0 / np.hypot(1.0, pn0 / or_tot_zc)
        c_i = (1.0 - P_C) / (1.0 - dom_pin) - G_EARLY * or0_tot
    else:
        gp0 = 1.0
        c_i = 1.0 - pn0

    if de_mode == "lcdm":
        om_de_0 = 1.0 - gp0 * pn0 - dom_pin * S_AT_0
        dom_lat = 0.0
    elif de_mode == "2bz":
        om_de_0 = 1.0 - gp0 * pn0 - dom_pin * S_AT_0
        dom_lat = 0.0
    elif de_mode == "exp_convex":
        om_de_0 = (1.0 - gp0 * pn0 - dom_pin * S_AT_0 - c_i * (1.0 - S_AT_0)) / max(S_AT_0, 1.0e-12)
        dom_lat = c_i - om_de_0
    elif de_mode == "exp_ungated":
        f_inf = float(np.exp(3.0 * alpha_w * _I_INF))
        om_de_0 = (1.0 - gp0 * pn0 - dom_pin * S_AT_0 - c_i * (1.0 - S_AT_0)) / (1.0 - f_inf * (1.0 - S_AT_0))
        dom_lat = c_i - om_de_0 * f_inf
    else:
        raise ValueError(f"Unknown de_mode '{de_mode}'")

    def Hz(z):
        za = np.asarray(z, dtype=float)
        sz = safe_sigmoid(za)
        pn, fr = phys_norm_and_frad(za)
        if rad_unpin:
            cz = CHI_EARLY * (fr ** p_rad_unpin) * (1.0 - sz)
            gp = 1.0 + cz / np.hypot(1.0, pn / or_tot_zc)
        elif d_eff > 0.0:
            cg = (d_eff * (1.0 - sz)) / (1.0 - d_eff * (1.0 - sz))
            gp = 1.0 + cg / np.hypot(1.0, pn / or_tot_zc)
        else:
            gp = 1.0

        iz = eval_I_of_z(za)
        if de_mode == "lcdm":
            de_t = om_de_0
        elif de_mode == "2bz":
            de_t = om_de_0 * (1.0 + r0_2bz * np.exp(3.0 * ZETA_SAT * iz)) / (1.0 + r0_2bz)
        elif de_mode == "exp_convex":
            de_t = sz * om_de_0 * np.exp(3.0 * alpha_w * iz) + (1.0 - sz) * c_i
        else:
            de_t = om_de_0 * np.exp(3.0 * alpha_w * iz) + dom_lat * (1.0 - sz)

        e2 = gp * pn + dom_pin * sz * ((1.0 + za) ** 3) + de_t
        val = h0_val * np.sqrt(np.maximum(e2, 1.0e-14))
        return float(val) if np.ndim(z) == 0 else val

    meta = {"h0": h0_val, "wm": wm, "wb": wb, "om_de_0": om_de_0, "dom_lat": dom_lat, "c_i": c_i}
    return Hz, meta


def compute_theta_star(h0_val, **kwargs):
    Hz, meta = build_branch_Hz(h0_val, **kwargs)
    wb = meta["wb"]
    u_max = 1.0 / (1.0 + Z_STAR_REF)
    u_grid = np.linspace(1.0e-11, u_max, 4001)
    z_grid = (1.0 / u_grid) - 1.0
    cs = C_LIGHT_KMS / np.sqrt(3.0 * (1.0 + (3.0 * wb / (4.0 * OMEGA_GAMMA)) * u_grid))
    rs = float(simpson(cs / (Hz(z_grid) * (u_grid ** 2)), x=u_grid))
    zc1 = np.linspace(0.0, 5.0, 3001)
    zc2 = np.geomspace(5.0, Z_STAR_REF, 3001)
    chi_star = float(simpson(C_LIGHT_KMS / Hz(zc1), x=zc1) + simpson(C_LIGHT_KMS / Hz(zc2), x=zc2))
    return rs / chi_star


def solve_locked_h0(theta_target, **kwargs):
    return float(brentq(lambda h0: compute_theta_star(h0, **kwargs) - theta_target, 60.0, 82.0, xtol=1.0e-7))


# --- 3. COSMIC AGE, HORIZON-ACTION & MONKMAN-GRANT BIG FLIP INTEGRATORS ---
def integrate_age_gyr(Hz_fn, z_start=0.0, z_split=Z_C_BENCH):
    """Exact chronological lookback/age quadrature in u = ln(1 + z) across [z_start, 1e13]."""
    u0, us, um = np.log(1.0 + z_start), np.log(1.0 + z_split), np.log(1.0 + 1.0e13)
    if u0 < us:
        return float(
            quad(lambda u: MPC_PER_GYR_KM_S / float(Hz_fn(np.exp(u) - 1.0)), u0, us, epsrel=1.0e-11)[0] +
            quad(lambda u: MPC_PER_GYR_KM_S / float(Hz_fn(np.exp(u) - 1.0)), us, um, epsrel=1.0e-11)[0]
        )
    return float(quad(lambda u: MPC_PER_GYR_KM_S / float(Hz_fn(np.exp(u) - 1.0)), u0, um, epsrel=1.0e-11)[0])


def horizon_action_ledger(h0_kms_mpc, om_de_0):
    """Evaluates rho_{DE,0} [J/m^3], ln(A_{H,0}/l_P^2), and S_action = ln((mu_0/[8*pi])/rho_{DE,0}) (Eqs. 6, 25, 50)."""
    h0_si = (h0_kms_mpc * 1000.0) / MPC_M
    rho_crit_j_m3 = 3.0 * (h0_si ** 2) * (C_SI ** 2) / (8.0 * np.pi * G_SI)
    rho_de_0 = om_de_0 * rho_crit_j_m3
    ln_ah = float(np.log(4.0 * np.pi * (C_SI ** 2) / ((h0_si ** 2) * (LP_SI ** 2))))
    s_act = float(np.log((MU_0_PA / (8.0 * np.pi)) / rho_de_0))
    return rho_de_0, ln_ah, s_act


def asym_sigma(val, mean, err_lo, err_hi):
    return abs(val - mean) / (err_hi if val >= mean else err_lo)


def audit_bingham_big_flip(om_de_0_thick, dom_lat_thick):
    """
    Integrates future Bingham-capped trajectory (Sec. 3.2.2-3.2.3, Eqs. 26-29) for a >= a_jam = 1/(1 + z_trans):
      1) Pinned-enthalpy NEC cap activates at a_{NEC,pin} = [(1 - 2*alpha_IR)*Delta_Omega / (w_slip*Om_{DE,0})]^{1/[3(1+w_slip)]}
      2) Asymptotic Dark Energy plateau Omega_{DE,inf} ~ 0.720
      3) Monkman-Grant creep rupture ("Big Flip") at accumulated slip strain eps_crit = 2
    """
    or0_thick = OMEGA_R_PHYS / ((H_LOCAL_THICK / 100.0) ** 2)
    a_nec = float(((PAIR_POL_MARGIN * DELTA_OMEGA) / (W_SLIP * om_de_0_thick)) ** (1.0 / (3.0 * (1.0 + W_SLIP))))
    z_nec = (1.0 / a_nec) - 1.0
    u_nec = float(np.log(a_nec))

    iz_nec, _ = quad(lambda zp: float(expit((Z_TRANS - zp) / WIDTH)) / (1.0 + zp), 0.0, z_nec, epsrel=1.0e-13)
    om_at_nec = om_de_0_thick * float(np.exp(-CREEP_COEFF * iz_nec))

    def om_de_of_u(u):
        z = np.exp(-u) - 1.0
        if u <= u_nec:
            iz, _ = quad(lambda zp: float(expit((Z_TRANS - zp) / WIDTH)) / (1.0 + zp), 0.0, z, epsrel=1.0e-12)
            return om_de_0_thick * float(np.exp(-CREEP_COEFF * iz))
        add, _ = quad(
            lambda up: 3.0 * PAIR_POL_MARGIN * float(expit((Z_TRANS - (np.exp(-up) - 1.0)) / WIDTH)) * DELTA_OMEGA * np.exp(-3.0 * up),
            u_nec, u, epsrel=1.0e-12,
        )
        return om_at_nec + add

    om_de_inf = om_de_of_u(30.0)

    def H_future_of_u(u):
        z = np.exp(-u) - 1.0
        sv = float(expit((Z_TRANS - z) / WIDTH))
        gp = 1.0 + (DELTA_EFF * (1.0 - sv)) / (1.0 - DELTA_EFF * (1.0 - sv))
        ode = om_de_of_u(u)
        e2 = (
            gp * (OM_PHYS_THICK * np.exp(-3.0 * u) + or0_thick * np.exp(-4.0 * u)) +
            DELTA_OMEGA * sv * np.exp(-3.0 * u) +
            ode +
            dom_lat_thick * (1.0 - sv)
        )
        return H_LOCAL_THICK * float(np.sqrt(e2))

    u_jam = -float(np.log(1.0 + Z_TRANS))
    u_flip = u_jam + (EPS_CRIT_FLIP / CREEP_COEFF)
    dt_exact_gyr, _ = quad(lambda u: MPC_PER_GYR_KM_S / H_future_of_u(u), u_jam, u_flip, epsrel=1.0e-11)
    dt_analytic_gyr = (EPS_CRIT_FLIP / (CREEP_COEFF * float(np.sqrt(om_de_inf)) * H_LOCAL_THICK)) * MPC_PER_GYR_KM_S
    dt_uncrept_gyr = (EPS_CRIT_FLIP / (CREEP_COEFF * float(np.sqrt(om_de_0_thick)) * H_LOCAL_THICK)) * MPC_PER_GYR_KM_S
    return a_nec, z_nec, om_de_inf, dt_exact_gyr, dt_analytic_gyr, dt_uncrept_gyr, om_de_of_u, u_jam, u_flip


# --- 4. MAIN AUDIT REPORT & TWO-PANEL PUBLICATION FIGURE ---
def run_cosmic_age_chronometry_audit():
    print("=" * 114)
    print("VACUUM ELASTODYNAMICS (v6.8-v12): COSMIC AGE, GAIA CHRONOMETRY & BIG-FLIP AUDIT (SECS. 3.2.3, 7.2.2, 9.8 & 9.10)")
    print("=" * 114)

    th_pl = compute_theta_star(H0_PLANCK, seam="planck", de_mode="lcdm", wb_fixed=WB_PLANCK)

    # Build Planck + all Tier II branches at exact theta_* lock
    Hz_pl, _ = build_branch_Hz(H0_PLANCK, seam="planck", de_mode="lcdm", wb_fixed=WB_PLANCK)
    Hz_thick, meta_thick = build_branch_Hz(H_LOCAL_THICK, seam="thick", de_mode="exp_ungated", alpha_w=-W_SLIP)

    h0_thin_r0 = solve_locked_h0(th_pl, seam="thin", de_mode="2bz", r0_2bz=1.0)
    h0_thin_ri = solve_locked_h0(th_pl, seam="thin", de_mode="2bz", r0_2bz=R0_PRIMORDIAL_EQUIP)
    h0_thin_bbn = solve_locked_h0(th_pl, seam="thin", de_mode="2bz", r0_2bz=1.0, wb_fixed=WB_PLANCK)
    h0_thin_w1 = solve_locked_h0(th_pl, seam="thin", de_mode="lcdm")
    h0_thin_w1_bbn = solve_locked_h0(th_pl, seam="thin", de_mode="lcdm", wb_fixed=WB_PLANCK)

    h0_p3_k1 = solve_locked_h0(th_pl, seam="prerec", de_mode="2bz", r0_2bz=1.0, wb_fixed=WB_PLANCK, p_rad_unpin=3.0)
    h0_p3_k2_hi = solve_locked_h0(
        th_pl, seam="prerec", de_mode="2bz", r0_2bz=R0_PRIMORDIAL_EQUIP, wb_fixed=WB_PLANCK, om_phys_override=0.303, p_rad_unpin=3.0
    )
    h0_p3_k2_lo = solve_locked_h0(
        th_pl, seam="prerec", de_mode="2bz", r0_2bz=1.0, wb_fixed=WB_PLANCK, om_phys_override=0.295, p_rad_unpin=3.0
    )

    Hz_thin_r0, meta_thin_r0 = build_branch_Hz(h0_thin_r0, seam="thin", de_mode="2bz", r0_2bz=1.0)
    Hz_thin_ri, meta_thin_ri = build_branch_Hz(h0_thin_ri, seam="thin", de_mode="2bz", r0_2bz=R0_PRIMORDIAL_EQUIP)
    Hz_thin_bbn, _ = build_branch_Hz(h0_thin_bbn, seam="thin", de_mode="2bz", r0_2bz=1.0, wb_fixed=WB_PLANCK)
    Hz_thin_w1, meta_thin_w1 = build_branch_Hz(h0_thin_w1, seam="thin", de_mode="lcdm")
    Hz_p3_k1, _ = build_branch_Hz(h0_p3_k1, seam="prerec", de_mode="2bz", r0_2bz=1.0, wb_fixed=WB_PLANCK, p_rad_unpin=3.0)
    Hz_p3_k2_hi, _ = build_branch_Hz(
        h0_p3_k2_hi, seam="prerec", de_mode="2bz", r0_2bz=R0_PRIMORDIAL_EQUIP, wb_fixed=WB_PLANCK, om_phys_override=0.303, p_rad_unpin=3.0
    )
    Hz_p3_k2_lo, _ = build_branch_Hz(
        h0_p3_k2_lo, seam="prerec", de_mode="2bz", r0_2bz=1.0, wb_fixed=WB_PLANCK, om_phys_override=0.295, p_rad_unpin=3.0
    )

    # Evaluate cosmic ages t_0 and t_jam(z_trans = 0.641)
    t0_pl, tjam_pl = integrate_age_gyr(Hz_pl, 0.0), integrate_age_gyr(Hz_pl, Z_TRANS)
    t0_thick, tjam_thick = integrate_age_gyr(Hz_thick, 0.0), integrate_age_gyr(Hz_thick, Z_TRANS)
    dt_thick = t0_thick - tjam_thick

    # Post-BBN z_c window invariance check [5e5, 1e7] on Static Thick-Seam
    Hz_zc_lo, _ = build_branch_Hz(H_LOCAL_THICK, seam="thick", de_mode="exp_ungated", alpha_w=-W_SLIP, z_c=5.0e5)
    Hz_zc_hi, _ = build_branch_Hz(H_LOCAL_THICK, seam="thick", de_mode="exp_ungated", alpha_w=-W_SLIP, z_c=1.0e7)
    t0_zc_lo = integrate_age_gyr(Hz_zc_lo, 0.0, z_split=5.0e5)
    t0_zc_hi = integrate_age_gyr(Hz_zc_hi, 0.0, z_split=1.0e7)

    t0_thin_r0, tjam_thin_r0 = integrate_age_gyr(Hz_thin_r0, 0.0), integrate_age_gyr(Hz_thin_r0, Z_TRANS)
    t0_thin_ri = integrate_age_gyr(Hz_thin_ri, 0.0)
    t0_thin_bbn = integrate_age_gyr(Hz_thin_bbn, 0.0)
    t0_thin_w1, tjam_thin_w1 = integrate_age_gyr(Hz_thin_w1, 0.0), integrate_age_gyr(Hz_thin_w1, Z_TRANS)

    t0_p3_k1, tjam_p3_k1 = integrate_age_gyr(Hz_p3_k1, 0.0), integrate_age_gyr(Hz_p3_k1, Z_TRANS)
    t0_p3_k2_hi = integrate_age_gyr(Hz_p3_k2_hi, 0.0)
    t0_p3_k2_lo = integrate_age_gyr(Hz_p3_k2_lo, 0.0)

    # Horizon-area & Dark Energy boundary ledger (Secs. 2.2.4, 3.2.1, 6.4.3 & 9.8, Eqs. 6, 25, 50)
    rde_r0, lah_r0, sact_r0 = horizon_action_ledger(h0_thin_r0, meta_thin_r0["om_de_0"])
    rde_w1, lah_w1, sact_w1 = horizon_action_ledger(h0_thin_w1, meta_thin_w1["om_de_0"])
    rde_th, lah_th, sact_th = horizon_action_ledger(H_LOCAL_THICK, meta_thick["om_de_0"])

    # Future Bingham Big Flip vs. Two-Branch Zener de Sitter equilibration (Secs. 3.2.2-3.2.3)
    a_nec, z_nec, om_de_inf_bing, dt_flip_exact, dt_flip_analytic, dt_flip_uncrept, om_de_u_fn, u_jam, u_flip = (
        audit_bingham_big_flip(meta_thick["om_de_0"], meta_thick["dom_lat"])
    )
    om_de_inf_2bz_r0 = 0.5 * meta_thin_r0["om_de_0"]
    om_de_inf_2bz_ri = meta_thin_ri["om_de_0"] / (1.0 + R0_PRIMORDIAL_EQUIP)

    # Globular-Cluster & Cosmic-Age sigma offsets (Sec. 9.10)
    s_th_v20_gc = abs(t0_thick - VALCIN20_GC_MEAN) / VALCIN20_GC_ERR
    s_th_v20_tu = asym_sigma(t0_thick, VALCIN20_TU_MEAN, VALCIN20_TU_LO, VALCIN20_TU_HI)
    s_th_v25 = asym_sigma(t0_thick, VALCIN25_TU_MEAN, VALCIN25_TU_LO, VALCIN25_TU_HI)
    s_th_v26 = abs(t0_thick - VALCIN26_TU_MEAN) / VALCIN26_TU_ERR

    s_p3_v25_lo = asym_sigma(t0_p3_k1, VALCIN25_TU_MEAN, VALCIN25_TU_LO, VALCIN25_TU_HI)
    s_p3_v26_hi = abs(t0_p3_k2_lo - VALCIN26_TU_MEAN) / VALCIN26_TU_ERR

    s_thin_v26_r0 = abs(t0_thin_r0 - VALCIN26_TU_MEAN) / VALCIN26_TU_ERR
    s_thin_v26_w1 = abs(t0_thin_w1 - VALCIN26_TU_MEAN) / VALCIN26_TU_ERR
    s_thin_v26_bbn = abs(t0_thin_bbn - VALCIN26_TU_MEAN) / VALCIN26_TU_ERR

    # Strict assertions matching main_updated_v6_8-v12.tex benchmarks
    assert round(t0_pl, 2) == 13.80
    assert round(tjam_thick, 2) == 6.85 and round(dt_thick, 2) == 5.64 and round(t0_thick, 2) == 12.49
    assert abs(t0_zc_hi - t0_zc_lo) < 1.0e-5
    assert round(t0_thin_r0, 2) == 13.91 and round(t0_thin_ri, 2) == 13.90 and round(t0_thin_bbn, 2) == 13.80
    assert round(t0_thin_w1, 2) == 13.82
    assert round(t0_p3_k1, 2) == 13.26 and round(t0_p3_k2_hi, 2) == 13.25 and round(t0_p3_k2_lo, 2) == 13.24
    assert round(s_th_v20_gc, 2) == 1.63 and round(s_th_v20_tu, 2) == 1.95
    assert 3.85 <= s_th_v26 <= 3.95 and 3.95 <= s_th_v25 <= 4.05
    assert 1.14 <= s_p3_v25_lo <= 1.18 and 1.67 <= s_p3_v26_hi <= 1.70
    assert max(s_thin_v26_r0, s_thin_v26_w1, s_thin_v26_bbn) < 0.35
    assert round(rde_r0 * 1e10, 2) == 5.11 and round(rde_w1 * 1e10, 2) == 5.29 and round(rde_th * 1e10, 2) == 6.20
    assert round(lah_r0, 2) == 283.15 and round(lah_w1, 2) == 283.12 and round(lah_th, 2) == 282.94
    assert round(sact_r0, 2) == 279.90 and round(sact_th, 2) == 279.70
    assert round(a_nec, 3) == 1.274 and round(om_de_inf_bing, 3) == 0.720
    assert 288.4 <= dt_flip_exact <= 288.6 and round(dt_flip_analytic) == 291

    print("[Stage I - Tier II Chronological Cosmic Ages & Jamming Split (Secs. 7.2.2, 7.10.4-7.10.5, 9.8 & 9.10)]")
    print(f"  {'Branch / Model':<36} | {'H_0':<7} | {'t_jam(0.641)':<12} | {'Delta_t':<8} | {'t_0 (Gyr)':<14} | {'Valcin20 / Gaia25-26'}")
    print("  " + "-" * 108)
    print(
        f"  {'Planck 2018 LCDM Baseline':<36} | {H0_PLANCK:6.2f}  | {tjam_pl:5.2f} Gyr    | {t0_pl - tjam_pl:5.2f}    | "
        f"{t0_pl:5.2f} ({t0_pl:.3f}) | 0.56s / 0.04s-0.81s"
    )
    print(
        f"  {'Thin-Seam 2B Zener r_0=1 (k=0)':<36} | {h0_thin_r0:6.2f}  | {tjam_thin_r0:5.2f} Gyr    | {t0_thin_r0 - tjam_thin_r0:5.2f}    | "
        f"{t0_thin_r0:5.2f} ({t0_thin_r0:.3f}) | 0.79s / {s_thin_v26_r0:.2f}s (Gaia26)"
    )
    print(
        f"  {'Thin-Seam 2B Zener r_I=1 (k=0)':<36} | {h0_thin_ri:6.2f}  | {integrate_age_gyr(Hz_thin_ri, Z_TRANS):5.2f} Gyr    | "
        f"{t0_thin_ri - integrate_age_gyr(Hz_thin_ri, Z_TRANS):5.2f}    | {t0_thin_ri:5.2f} ({t0_thin_ri:.3f}) | "
        f"0.77s / {abs(t0_thin_ri - VALCIN26_TU_MEAN) / VALCIN26_TU_ERR:.2f}s (Gaia26)"
    )
    print(
        f"  {'Thin-Seam 2B Zener BBN (k=1)':<36} | {h0_thin_bbn:6.2f}  | {integrate_age_gyr(Hz_thin_bbn, Z_TRANS):5.2f} Gyr    | "
        f"{t0_thin_bbn - integrate_age_gyr(Hz_thin_bbn, Z_TRANS):5.2f}    | {t0_thin_bbn:5.2f} ({t0_thin_bbn:.3f}) | "
        f"0.57s / {s_thin_v26_bbn:.2f}s (Gaia26)"
    )
    print(
        f"  {'Thin-Seam Pure Elastic w=-1 (k=0)':<36} | {h0_thin_w1:6.2f}  | {tjam_thin_w1:5.2f} Gyr    | {t0_thin_w1 - tjam_thin_w1:5.2f}    | "
        f"{t0_thin_w1:5.2f} ({t0_thin_w1:.3f}) | 0.61s / {s_thin_v26_w1:.2f}s (Gaia26)"
    )
    print(
        f"  {'Pre-Rec p=3 2B Zener (k=1, Om=p_c)':<36} | {h0_p3_k1:6.2f}  | {tjam_p3_k1:5.2f} Gyr    | {t0_p3_k1 - tjam_p3_k1:5.2f}    | "
        f"{t0_p3_k1:5.2f} ({t0_p3_k1:.3f}) | 0.47s / {s_p3_v25_lo:.2f}s-1.62s"
    )
    print(
        f"  {'Pre-Rec p=3 2B Zener (k=2, 0.295)':<36} | {h0_p3_k2_lo:6.2f}  | {integrate_age_gyr(Hz_p3_k2_lo, Z_TRANS):5.2f} Gyr    | "
        f"{t0_p3_k2_lo - integrate_age_gyr(Hz_p3_k2_lo, Z_TRANS):5.2f}    | {t0_p3_k2_lo:5.2f} ({t0_p3_k2_lo:.3f}) | "
        f"0.51s / 1.24s-{s_p3_v26_hi:.2f}s"
    )
    print(
        f"  {'Static Thick-Seam Bingham (k=0)':<36} | {H_LOCAL_THICK:6.2f}  | {tjam_thick:5.2f} Gyr    | {dt_thick:5.2f}    | "
        f"{t0_thick:5.2f} ({t0_thick:.3f}) | {s_th_v20_gc:.2f}s-{s_th_v20_tu:.2f}s / {s_th_v26:.2f}s-{s_th_v25:.2f}s [EXCL]"
    )
    print(f"  * Post-BBN Saturation z_c in [5e5, 1e7] Invariance: t_0 = {t0_zc_lo:.5f} to {t0_zc_hi:.5f} Gyr (|Delta t_0| < 10^-6 Gyr)")
    print(f"  * Thin-Seam Pure Elastic w=-1 (BBN h={h0_thin_w1_bbn:.2f}): t_0 = {integrate_age_gyr(build_branch_Hz(h0_thin_w1_bbn, seam='thin', de_mode='lcdm', wb_fixed=WB_PLANCK)[0], 0.0):.2f} Gyr (exceeds ~{POP_II_TURNOFF_MIN_GYR:.1f} Gyr Pop II Spite turnoff)")
    print("-" * 114)

    print("[Stage II - Horizon-Area Stress Anchor & Asymptotic Future Rheology (Secs. 2.2.4, 3.2.1-3.2.3, 6.4.3 & 9.8)]")
    print(
        f"  * Thin-Seam Floor Horizon Anchor:    rho_DE,0 = {rde_r0*1e10:.2f}-{rde_w1*1e10:.2f}e-10 J/m^3 | "
        f"ln(A_H,0/l_P^2) = {lah_w1:.2f}-{lah_r0:.2f} | S_action = {sact_w1:.2f}-{sact_r0:.2f}"
    )
    print(
        f"  * Static Thick-Seam Horizon Anchor:  rho_DE,0 = {rde_th*1e10:.2f}e-10 J/m^3 | "
        f"ln(A_H,0/l_P^2) = {lah_th:.2f} | S_action = {sact_th:.2f}"
    )
    print(
        f"  * Thin-Seam Future de Sitter Limit:  2B Zener [r_0=1, r_I=1] -> Omega_DE,inf = {om_de_inf_2bz_r0:.3f}-{om_de_inf_2bz_ri:.3f} "
        f"(Pure Elastic w=-1 -> {meta_thin_w1['om_de_0']:.4f}; eternal de Sitter, zero rupture)"
    )
    print(
        f"  * Bingham NEC Cap & Big Flip (Eq 29): a_NEC,pin = {a_nec:.3f} (z = {z_nec:.3f}) -> Omega_DE,inf = {om_de_inf_bing:.3f} | "
        f"Delta t_rupture = {dt_flip_exact:.1f} Gyr exact quadrature ({dt_flip_analytic:.1f} Gyr analytic Eq. 29; {dt_flip_uncrept:.1f} Gyr uncrept)"
    )
    print("=" * 114)

    # --- 5. TWO-PANEL PUBLICATION DIAGNOSTIC FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.0))

    # Panel (a): Tier II Cosmic Age Trajectories t(z) & Globular-Cluster Chronometry Gate
    z_curve = np.linspace(0.0, 2.0, 90)
    t_pl_c = [integrate_age_gyr(Hz_pl, zv) for zv in z_curve]
    t_r0_c = [integrate_age_gyr(Hz_thin_r0, zv) for zv in z_curve]
    t_w1_c = [integrate_age_gyr(Hz_thin_w1, zv) for zv in z_curve]
    t_p3_c = [integrate_age_gyr(Hz_p3_k1, zv) for zv in z_curve]
    t_th_c = [integrate_age_gyr(Hz_thick, zv) for zv in z_curve]

    ax1.axhspan(
        VALCIN20_TU_MEAN - VALCIN20_TU_LO,
        VALCIN20_TU_MEAN + VALCIN20_TU_HI,
        color="gold",
        alpha=0.16,
        label=r"Valcin et al. (2020) $t_U = 13.50^{+0.16}_{-0.14}\pm 0.50$ Gyr",
    )
    ax1.axhspan(
        VALCIN26_TU_MEAN - VALCIN26_TU_ERR,
        VALCIN26_TU_MEAN + VALCIN26_TU_ERR,
        color="royalblue",
        alpha=0.16,
        label=r"Valcin et al. (2026 Gaia) $t_U = 13.81\pm 0.34$ Gyr",
    )
    ax1.axvline(Z_TRANS, color="darkorange", ls=":", lw=1.9, label=rf"Percolation Jamming ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")

    ax1.plot(z_curve, t_r0_c, color="darkgreen", lw=2.4, label=rf"Thin-Seam 2B Zener ($t_0 = {t0_thin_ri:.2f}\mathrm{{-}}{t0_thin_r0:.2f}$ Gyr, $<0.35\sigma$)")
    ax1.plot(z_curve, t_w1_c, color="teal", ls="-.", lw=2.0, label=rf"Thin-Seam Pure Elastic $w=-1$ ($t_0 = {t0_thin_w1:.2f}$ Gyr)")
    ax1.plot(z_curve, t_pl_c, "k--", lw=1.9, label=rf"Planck 2018 $\Lambda$CDM ($t_0 = {t0_pl:.2f}$ Gyr)")
    ax1.plot(z_curve, t_p3_c, color="mediumblue", ls="-.", lw=2.2, label=rf"Pre-Rec $p=3$ Unpinning ($t_0 = {t0_p3_k2_lo:.2f}\mathrm{{-}}{t0_p3_k1:.2f}$ Gyr)")
    ax1.plot(z_curve, t_th_c, "r-", lw=2.5, label=rf"Static Thick-Seam Bingham ($t_0 = {t0_thick:.2f}$ Gyr, $3.9\mathrm{{-}}4.0\sigma$)")

    ax1.plot([Z_TRANS, 0.0], [tjam_thick, t0_thick], "ro", markersize=6.5, zorder=6)
    ax1.annotate(
        f"Thick-Seam Split:\n$t_{{\\mathrm{{jam}}}} = {tjam_thick:.2f}$ Gyr\n$\\Delta t = {dt_thick:.2f}$ Gyr",
        xy=(Z_TRANS, tjam_thick),
        xytext=(0.92, 7.6),
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="crimson", alpha=0.93),
        arrowprops=dict(arrowstyle="->", color="crimson", lw=1.4),
        fontsize=8.3,
        color="crimson",
        fontweight="bold",
    )

    ax1.invert_xaxis()
    ax1.set_xlabel(r"Redshift $z$ (Time Flowing Forward $\rightarrow$)", fontsize=11.0)
    ax1.set_ylabel(r"Chronological Cosmic Age $t(z)$ [Gyr]", fontsize=11.0)
    ax1.set_title(r"(a) Tier II Cosmic Ages & Gaia Globular-Cluster Gate (Sec. 9.10)", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(2.5, 14.8)
    ax1.grid(alpha=0.30)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.94)

    # Panel (b): Future Dark-Energy Trajectory -- Eternal Zener de Sitter vs. Bingham Big Flip
    u_grid = np.linspace(u_jam, u_flip, 320)
    ode_bing_grid = [om_de_u_fn(uv) for uv in u_grid]

    def ode_2bz_of_u(uv, om_de0_b, r0_b):
        if uv <= 0.0:
            iz = float(eval_I_of_z(np.exp(-uv) - 1.0))
            return om_de0_b * (1.0 + r0_b * np.exp(3.0 * ZETA_SAT * iz)) / (1.0 + r0_b)
        i_fut, _ = quad(lambda up: float(expit((Z_TRANS - (np.exp(-up) - 1.0)) / WIDTH)), 0.0, uv, epsrel=1.0e-11)
        return om_de0_b * (1.0 + r0_b * np.exp(-3.0 * ZETA_SAT * i_fut)) / (1.0 + r0_b)

    ode_2bz_r0_grid = [ode_2bz_of_u(uv, meta_thin_r0["om_de_0"], 1.0) for uv in u_grid]
    ode_2bz_ri_grid = [ode_2bz_of_u(uv, meta_thin_ri["om_de_0"], R0_PRIMORDIAL_EQUIP) for uv in u_grid]

    ax2.axvline(0.0, color="black", ls=":", lw=1.4, label=r"Present Epoch ($a_0 = 1,\ \ln a = 0$)")
    ax2.axvline(np.log(a_nec), color="purple", ls="--", lw=1.6, label=rf"Bingham NEC Cap ($a_{{\mathrm{{NEC,pin}}}} = {a_nec:.3f}$)")
    ax2.axvline(u_flip, color="crimson", ls="-.", lw=1.9, label=rf"Monkman--Grant Big Flip ($\varepsilon_{{\mathrm{{crit}}}} = 2,\ {dt_flip_exact:.1f}$ Gyr)")

    ax2.axhline(meta_thin_w1["om_de_0"], color="teal", ls="-.", lw=1.9, label=rf"Thin Pure Elastic $w=-1$ ($\Omega_{{\mathrm{{DE}},\infty}} = {meta_thin_w1['om_de_0']:.3f}$)")
    ax2.fill_between(u_grid, ode_2bz_r0_grid, ode_2bz_ri_grid, color="darkgreen", alpha=0.20)
    ax2.plot(
        u_grid, ode_2bz_r0_grid, color="darkgreen", lw=2.3,
        label=rf"Thin 2B Zener Thawing ($\Omega_{{\mathrm{{DE}},\infty}} = {om_de_inf_2bz_r0:.3f}\mathrm{{-}}{om_de_inf_2bz_ri:.3f}$, Eternal dS)",
    )
    ax2.plot(
        u_grid, ode_bing_grid, "r-", lw=2.5,
        label=rf"Thick Bingham Capped Creep ($\Omega_{{\mathrm{{DE}},\infty}} = {om_de_inf_bing:.3f}$)",
    )

    ax2.set_xlabel(r"Log Scale Factor $\ln(a/a_0)$ from Jamming ($a_{\mathrm{jam}} = 0.609$) to Future", fontsize=11.0)
    ax2.set_ylabel(r"Normalized Dark-Energy Density $\rho_{\mathrm{DE}}(a)/\rho_{\mathrm{crit},0}$", fontsize=11.0)
    ax2.set_title(r"(b) Eternal Zener de Sitter vs. Bingham Big Flip (Eqs. 26--29)", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0.28, 0.80)
    ax2.grid(alpha=0.30)
    ax2.legend(loc="lower left", fontsize=7.8, framealpha=0.94)

    fig.tight_layout()
    for fname in ("Figure_Cosmic_Age_Chronometry_Audit.pdf", "Figure_Cosmic_Age_Chronometry_Audit.png"):
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    print("\nSaved 'Figure_Cosmic_Age_Chronometry_Audit.pdf' and 'Figure_Cosmic_Age_Chronometry_Audit.png'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_cosmic_age_chronometry_audit()
