#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy

import sys
sys.dont_write_bytecode = True

import numpy as np
from scipy.integrate import quad
from scipy.optimize import root_scalar
from scipy.interpolate import CubicSpline

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v12): TEST 1 SINGLE-METRIC TOPOLOGICAL ROOT AUDIT
# Dedicated Standalone Validation Module (Canonical Repo Name:
#   ved_sec7_2_direct_sum_topological_root_audit.py)
# Synchronized with main_updated_v6_8-v12.tex:
#   - Sec. 7.1-7.2 (Eqs. 61-79), Sec. 7.10 (Eqs. 96-97), Sec. 8.3.1 (Eqs. 105-107)
#     & Sec. 9.10: Solves exact single-metric acoustic-scale quadrature
#     chi_*^VED(H_fast) = r_s^VED(z_*; H_fast) / theta_* across the k = 0 Tier II
#     homogenization bracket (Static Thick-Seam Bingham Ceiling alongside the
#     Hashin-Shtrikman Thin-Seam Two-Branch Zener [r_I = 1, r_0 = 1] and Pure
#     Elastic w === -1 Floor endpoints audited in Sec. 7.10.4, Table 4).
#   - Fixes the silent `*` -> `-` operator corruption in F_DE_INF and FDE_SPLINE
#     so f_DE(0) === 1.0 and Friedmann normalization E^2(0) === 1.0 hold to
#     machine precision (< 1e-13).
# =============================================================================

print("--- TEST 1: EXACT SINGLE-METRIC TOPOLOGICAL ROOT (DIRECT-SUM ENGINE) ---")
print("Objective: Solve chi_*^VED(H_fast) = r_s^VED(z_*; H_fast) / theta_* (Eqs. 69-79, 97, 105-107)")

# ==========================================
# 1. PHYSICAL & PLANCK 2018 REFERENCE ANCHORS (Sec. 1.2 & Sec. 7.2.2)
# ==========================================
C_LIGHT = 299792.458
T_CMB = 2.7255
N_EFF = 3.046
OMEGA_R_PHYS = 4.1837e-5
OMEGA_GAMMA = OMEGA_R_PHYS / (1.0 + 0.22710731766 * N_EFF)  # 2.47297e-5
OMEGA_NU_1 = (OMEGA_R_PHYS - OMEGA_GAMMA) / 3.0
OMEGA_NU_2 = 2.0 * OMEGA_NU_1

H0_PLANCK = 67.36
OM_PLANCK = 0.3153
WB_PLANCK = 0.02237
THETA_STAR_FIXED = 0.01041109          # Planck 2018 acoustic scale (100*theta_* = 1.04110)
Z_STAR_BENCH = 1089.92                 # Primary Test-1 recombination node (~1089.90 in Sec. 7.2.2)
Z_STAR_TABLE4 = 1089.90                # Reference recombination node for Table 4 (Sec. 7.10.4)
Z_DRAG = 1059.94                       # BAO Compton drag redshift
RD_PLANCK_REF = 147.09                 # Planck 2018 Table 2 drag-horizon reference [Mpc]
RS_PLANCK_REF = 144.43                 # Planck 2018 Table 2 sound-horizon reference [Mpc]

# Exact 64-node Gauss-Laguerre Fermi-Dirac phase-space integral for sum(m_nu) = 0.06 eV
# Note: (e^x + 1)^(-1) === e^(-x) / (1 + e^(-x)), absorbing e^(-x) into laggauss weights W_i.
XS_LAG, WS_LAG = np.polynomial.laguerre.laggauss(64)
C_NU = 180.0 * 1.202056903159594 / (7.0 * (np.pi ** 4))
KB_TNU0_EV = 8.617333262e-5 * ((4.0 / 11.0) ** (1.0 / 3.0)) * T_CMB
Y0_NU = (0.06 / KB_TNU0_EV) * ((3.0 / N_EFF) ** 0.25)
OMEGA_NU_0 = OMEGA_NU_1 * C_NU * Y0_NU  # 0.000645 (Sec. 7.1.2)


def f_fd_norm(y):
    y_arr = np.atleast_1d(y)
    X = XS_LAG[None, :]
    W = WS_LAG[None, :]
    val = (8.0 / 7.0) * (15.0 / (np.pi ** 4)) * np.sum(
        W * (X ** 2) * np.sqrt((X ** 2) + (y_arr[:, None] ** 2)) / (1.0 + np.exp(-X)), axis=1
    )
    return float(val[0]) if np.ndim(y) == 0 else val


def omega_r_act_phys(z):
    """Active relativistic physical density omega_r^act(z) without double-counting omega_nu,0."""
    y = Y0_NU / (1.0 + z)
    tot_rad_mnu = (OMEGA_GAMMA + OMEGA_NU_2 + OMEGA_NU_1 * f_fd_norm(y)) * ((1.0 + z) ** 4)
    return (tot_rad_mnu - OMEGA_NU_0 * ((1.0 + z) ** 3)) / ((1.0 + z) ** 4)


def cs_plasma(z, wb_val):
    rb = 0.75 * wb_val / (OMEGA_GAMMA * (1.0 + z))
    return C_LIGHT / np.sqrt(3.0 * (1.0 + rb))


def integrate_sound_horizon(H_func, wb_val, z_low, z_split=1.5e6):
    def integ_u(u):
        z = np.exp(u) - 1.0
        return (1.0 + z) * cs_plasma(z, wb_val) / H_func(z)

    u0, u1, u2 = np.log(1.0 + z_low), np.log(1.0 + z_split), np.log(1.0 + 1.0e12)
    return quad(integ_u, u0, u1, epsrel=1e-12)[0] + quad(integ_u, u1, u2, epsrel=1e-12)[0]


assert abs(f_fd_norm(0.0) - 1.0) < 1.0e-12, "Gauss-Laguerre ultra-relativistic limit failed!"

# ==========================================
# 2. VED TOPOLOGICAL & RHEOLOGICAL INVARIANTS (Secs. 2.4-2.5, 5.1, 7.1-7.2, 8.3.1)
# ==========================================
ALPHA_IR_INV = 137.035999                   # Frozen Thomson anchor (Sec. 4.1, Eq. 38)
P_C = 0.311608                              # Simple Cubic site percolation (Eq. 61 & Eq. 171)
Y_MAX = 0.418 / 2.0                         # 0.2090 (Eq. 15)
Z_TRANS = 0.641                             # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                               # Transition width (Eq. 107)
Z_C = 1.5e6                                 # Post-BBN square-root dielectric saturation (Sec. 7.11.1)

TAU_CRIT = 1.0 / (2.0 * np.pi)              # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / ALPHA_IR_INV)  # 0.1568321 (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0                # 0.0522774 pinned counter-load (Eq. 76; 0 Thin-Seam)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)         # 0.9735105 viscous braking factor (Eq. 78)

DELTA_GEO = 0.2250                          # sin(theta_C) thick-seam ansatz (Eq. 69; 0 Thin-Seam)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)       # 0.177975 (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)           # 1.216508 (Eq. 71)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO    # 0.1074296 (Eq. 26 for z >= 0)
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 (Eq. 75)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                 # 0.322556 (Eq. 77)


def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


I_JAM_INF = float(quad(lambda z: safe_sigmoid((Z_TRANS - z) / WIDTH) / (1.0 + z), 0.0, np.inf, epsrel=1e-12)[0])
F_DE_INF = float(np.exp(-CREEP_COEFF * I_JAM_INF))

z_sp = np.linspace(0.0, 25.0, 6000)
s_sp = safe_sigmoid((Z_TRANS - z_sp) / WIDTH)
I_JAM_GRID = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (s_sp[:-1] / (1.0 + z_sp[:-1]) + s_sp[1:] / (1.0 + z_sp[1:])) * np.diff(z_sp)),
])
I_JAM_SPLINE = CubicSpline(z_sp, I_JAM_GRID)
FDE_SPLINE = CubicSpline(z_sp, np.exp(-CREEP_COEFF * I_JAM_GRID))
S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))

assert abs(float(FDE_SPLINE(0.0)) - 1.0) < 1.0e-15, "f_DE(0) must equal 1.0!"

# ==========================================
# 3. SINGLE-METRIC DIRECT-SUM ENGINE & ROOT SOLVERS (EQS. 72, 105-106 & TABLE 4)
# ==========================================
WM_PL = OM_PLANCK * ((H0_PLANCK / 100.0) ** 2)
MPC_PER_GYR_KM_S = 3.0856775814913673e19 / (1.0e9 * 365.25 * 86400.0)


def H_planck(z):
    h100_2 = WM_PL * ((1.0 + z) ** 3) + omega_r_act_phys(z) * ((1.0 + z) ** 4) + (
        (H0_PLANCK / 100.0) ** 2 - WM_PL - omega_r_act_phys(0.0)
    )
    return 100.0 * np.sqrt(h100_2)


chi_planck = quad(lambda z: C_LIGHT / H_planck(z), 0.0, Z_STAR_BENCH, epsrel=1e-12)[0]
rs_planck = integrate_sound_horizon(H_planck, WB_PLANCK, Z_STAR_BENCH, Z_C)
rd_planck = integrate_sound_horizon(H_planck, WB_PLANCK, Z_DRAG, Z_C)

chi_pl_t4 = quad(lambda z: C_LIGHT / H_planck(z), 0.0, Z_STAR_TABLE4, epsrel=1e-12)[0]
rs_pl_t4 = integrate_sound_horizon(H_planck, WB_PLANCK, Z_STAR_TABLE4, Z_C)
rd_pl_t4 = integrate_sound_horizon(H_planck, WB_PLANCK, Z_DRAG, Z_C)
THETA_STAR_PLANCK_GRID = rs_pl_t4 / chi_pl_t4
RD_GRID_SCALE = RD_PLANCK_REF / rd_pl_t4


def build_thick_seam_bingham(h_fast_val, z_c_val=Z_C):
    """Static Thick-Seam Bingham Ceiling Direct-Sum trajectory (Sec. 8.3.1, Eqs. 105-106)."""
    h_loc = h_fast_val * B_VISC
    h100 = h_loc / 100.0
    wm_v = P_C * ((h_fast_val / 100.0) ** 2) / G_EARLY
    wcb_v = wm_v - OMEGA_NU_0
    wb_v = ZETA_SAT * wcb_v

    or0_act = omega_r_act_phys(0.0) / (h100 ** 2)
    or0_tot = OMEGA_R_PHYS / (h100 ** 2)

    def x_sat(z):
        return (OM_PHYS_0 * ((1.0 + z) ** 3) + (omega_r_act_phys(z) / (h100 ** 2)) * ((1.0 + z) ** 4)) / (
            or0_tot * ((1.0 + z_c_val) ** 4)
        )

    chi_g0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
    gp0 = 1.0 + chi_g0 / np.sqrt(1.0 + (x_sat(0.0) ** 2))
    c_I = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * or0_tot
    om_de0 = (
        1.0 - gp0 * (OM_PHYS_0 + or0_act) - DELTA_OMEGA * S_AT_0 - c_I * (1.0 - S_AT_0)
    ) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
    dom_lat = c_I - om_de0 * F_DE_INF

    def H_ved(z):
        sv = safe_sigmoid((Z_TRANS - z) / WIDTH)
        cg = (DELTA_EFF * (1.0 - sv)) / (1.0 - DELTA_EFF * (1.0 - sv))
        gp = 1.0 + cg / np.sqrt(1.0 + (x_sat(z) ** 2))
        fde = F_DE_INF if z >= 25.0 else float(FDE_SPLINE(z))
        e2 = (
            gp * (OM_PHYS_0 * ((1.0 + z) ** 3) + (omega_r_act_phys(z) / (h100 ** 2)) * ((1.0 + z) ** 4))
            + DELTA_OMEGA * sv * ((1.0 + z) ** 3)
            + om_de0 * fde
            + dom_lat * (1.0 - sv)
        )
        return h_loc * np.sqrt(e2)

    return H_ved, wm_v, wcb_v, wb_v, om_de0, dom_lat


def build_thin_seam_branch(h0_val, r0_ratio=0.0):
    """
    Hashin-Shtrikman Thin-Seam Floor trajectory (chi_g === 0, Delta_Omega_pin = 0, Omega_m,0 = p_c):
      - r0_ratio = 0.0: Non-dissipative Thin-Seam Pure Elastic sub-branch (w_DE === -1)
      - r0_ratio > 0.0: Covariantly conserved Two-Branch Zener thawing solid (Sec. 3.2.2 & Sec. 7.10.4)
    """
    h100 = h0_val / 100.0
    wm_v = P_C * (h100 ** 2)
    wcb_v = wm_v - OMEGA_NU_0
    wb_v = ZETA_SAT * wcb_v
    or0_act = omega_r_act_phys(0.0) / (h100 ** 2)
    om_de0 = 1.0 - P_C - or0_act
    w_de0 = -1.0 + ZETA_SAT * S_AT_0 * (r0_ratio / (1.0 + r0_ratio))

    def H_thin(z):
        if r0_ratio == 0.0:
            fde = 1.0
        else:
            iz = I_JAM_INF if z >= 25.0 else float(I_JAM_SPLINE(z))
            fde = (1.0 + r0_ratio * np.exp(3.0 * ZETA_SAT * iz)) / (1.0 + r0_ratio)
        e2 = P_C * ((1.0 + z) ** 3) + (omega_r_act_phys(z) / (h100 ** 2)) * ((1.0 + z) ** 4) + om_de0 * fde
        return h0_val * np.sqrt(e2)

    return H_thin, wm_v, wcb_v, wb_v, om_de0, w_de0


# (A) Primary Test-1 Root: Static Thick-Seam Bingham Ceiling (z_* = 1089.92, z_c = 1.0e6 & 1.5e6)
def _thick_residual(h_fast_guess, z_star_val=Z_STAR_BENCH, theta_target=THETA_STAR_FIXED, z_c_val=1.0e6):
    H_v, _, _, wb_v, _, _ = build_thick_seam_bingham(h_fast_guess, z_c_val=z_c_val)
    chi_v = quad(lambda z: C_LIGHT / H_v(z), 0.0, z_star_val, epsrel=1e-11)[0]
    rs_v = integrate_sound_horizon(H_v, wb_v, z_star_val, z_c_val)
    return (rs_v / chi_v) - theta_target


H_FAST_EXACT = root_scalar(
    lambda g: _thick_residual(g, Z_STAR_BENCH, THETA_STAR_FIXED, 1.0e6), bracket=[72.0, 79.0], xtol=1e-11
).root
H0_LOCAL_PREDICTED = H_FAST_EXACT * B_VISC

H_ved_opt, wm_opt, wcb_opt, wb_opt, om_de_opt, dom_lat_opt = build_thick_seam_bingham(H_FAST_EXACT, z_c_val=1.0e6)
chi_ved = quad(lambda z: C_LIGHT / H_ved_opt(z), 0.0, Z_STAR_BENCH, epsrel=1e-12)[0]
rs_ved = integrate_sound_horizon(H_ved_opt, wb_opt, Z_STAR_BENCH, 1.0e6)
rd_ved = integrate_sound_horizon(H_ved_opt, wb_opt, Z_DRAG, 1.0e6)

t0_gyr = quad(lambda z: MPC_PER_GYR_KM_S / ((1.0 + z) * H_ved_opt(z)), 0.0, np.inf, epsrel=1e-11)[0]
tjam_gyr = quad(lambda z: MPC_PER_GYR_KM_S / ((1.0 + z) * H_ved_opt(z)), Z_TRANS, np.inf, epsrel=1e-11)[0]

# Cross-check z_c = 1.5e6 benchmark sensitivity (< 0.015 km/s/Mpc)
H_FAST_ZC15 = root_scalar(
    lambda g: _thick_residual(g, Z_STAR_TABLE4, THETA_STAR_FIXED, Z_C), bracket=[72.0, 79.0], xtol=1e-11
).root

# (B) Companion k = 0 Thin-Seam Floor Endpoints on the Unified r_d^Planck = 147.09 Mpc Table-4 Grid
R0_FROM_RI1 = float(np.exp(-3.0 * ZETA_SAT * I_JAM_INF))  # 0.7937 (Epoch-I equipartition r_I = 1)
thin_branches = []
for b_label, r0_v in [
    ("Thin-Seam 2B Zener (r_I=1, k=0)", R0_FROM_RI1),
    ("Thin-Seam 2B Zener (r_0=1, k=0)", 1.0),
    ("Thin-Seam Pure Elastic (w=-1, k=0)", 0.0),
]:
    h0_sol = root_scalar(
        lambda h: (
            integrate_sound_horizon(build_thin_seam_branch(h, r0_v)[0], build_thin_seam_branch(h, r0_v)[3], Z_STAR_TABLE4, Z_C)
            / quad(lambda z: C_LIGHT / build_thin_seam_branch(h, r0_v)[0](z), 0.0, Z_STAR_TABLE4, epsrel=1e-11)[0]
        ) - THETA_STAR_PLANCK_GRID,
        bracket=[63.0, 71.0], xtol=1e-11,
    ).root
    Ht_fn, wm_t, wcb_t, wb_t, omde_t, w0_t = build_thin_seam_branch(h0_sol, r0_v)
    assert abs(Ht_fn(0.0) - h0_sol) < 1.0e-12
    rd_t = integrate_sound_horizon(Ht_fn, wb_t, Z_DRAG, Z_C) * RD_GRID_SCALE
    t0_t = quad(lambda z: MPC_PER_GYR_KM_S / ((1.0 + z) * Ht_fn(z)), 0.0, np.inf, epsrel=1e-11)[0]
    thin_branches.append((b_label, w0_t, h0_sol, rd_t, wm_t, wb_t, t0_t))

# Strict CI Assertions preventing silent operator or normalization regressions
assert abs(H_ved_opt(0.0) - H0_LOCAL_PREDICTED) < 1.0e-11, "Friedmann z=0 normalization E^2(0)=1 broken!"
assert abs((rs_ved / chi_ved) - THETA_STAR_FIXED) < 1.0e-11, "Thick-seam acoustic scale root failed!"
assert 75.60 <= H_FAST_EXACT <= 75.63 and 73.60 <= H0_LOCAL_PREDICTED <= 73.63
assert abs(H_FAST_ZC15 - H_FAST_EXACT) < 0.02
assert abs(thin_branches[0][2] - 66.46) < 0.01 and abs(thin_branches[1][2] - 66.33) < 0.01
assert abs(thin_branches[2][2] - 67.47) < 0.01

# ==========================================
# 4. RESULTS (MATCHING SECS. 7.1-7.2, 7.10.1-7.10.4, 8.3.1 & 9.10)
# ==========================================
print("-" * 88)
print("[A. Static Thick-Seam Bingham Upper-Bound Ceiling (k = 0, Secs. 7.2 & 8.3.1)]")
print(f"Topological Percolation p_c:     {P_C:.6f}  |  g_early = {G_EARLY:.4f}  |  f_DE(0) = {float(FDE_SPLINE(0.0)):.6f}")
print(f"Physical Matter & Baryon:        omega_m = {wm_opt:.4f} (cb: {wcb_opt:.4f})  |  omega_b = {wb_opt:.5f}")
print(f"Late-Time Density Split:         Omega_m^phys = {OM_PHYS_0:.4f} + Delta_Omega = {DELTA_OMEGA:.4f} -> Omega_m^eff = {OM_EFF_0:.4f}")
print(f"Boundary Match (E^2(0) === 1):   Omega_DE,0 = {om_de_opt:.4f}  |  Delta_Omega_lat = {dom_lat_opt:+.4f}  |  H(0) = {H_ved_opt(0.0):.4f}")
print(f"Planck 2018 Quadrature Baseline: chi_* = {chi_planck:.1f} Mpc  |  r_s = {rs_planck:.2f} Mpc  |  r_d = {rd_planck:.2f} Mpc (Table 2: 147.09)")
print(
    f"VED Direct-Sum Horizons:         chi_* = {chi_ved:.1f} Mpc  |  r_s = {rs_ved:.2f} Mpc "
    f"({(rs_ved/rs_planck - 1)*100:+.2f}% grid / {(rs_ved/RS_PLANCK_REF - 1)*100:+.2f}% ref)  |  "
    f"r_d = {rd_ved:.2f} Mpc ({(rd_ved/rd_planck - 1)*100:+.2f}% grid / {(rd_ved/RD_PLANCK_REF - 1)*100:+.2f}% ref)"
)
print(f"Exact Primordial Ceiling:        H_fast  = {H_FAST_EXACT:.2f} km/s/Mpc ({H_FAST_EXACT:.4f}; z_c=1.5e6: {H_FAST_ZC15:.4f})")
print(f"Viscous Braking Factor B_visc:   {B_VISC:.4f} (-{(1.0 - B_VISC)*100:.2f}%)")
print(f"Exact Local Hubble Constant:     H_local = {H0_LOCAL_PREDICTED:.2f} km/s/Mpc ({H0_LOCAL_PREDICTED:.4f})")
print(f"Chronological Cosmic Age:        t_0 = {t0_gyr:.2f} Gyr (t_jam = {tjam_gyr:.2f} Gyr, Delta_t = {t0_gyr - tjam_gyr:.2f} Gyr)")
print("-" * 88)
print("[B. Companion k = 0 Hashin-Shtrikman Thin-Seam Floor Endpoints (chi_g === 0, Sec. 7.10.4 Table 4)]")
print(f"{'Branch Endpoint (k = 0)':<36} | {'w_DE(0)':>8} | {'H_0':>7} | {'r_d [Mpc]':>9} | {'omega_m':>7} | {'omega_b':>8} | {'t_0 [Gyr]':>9}")
print("-" * 88)
for b_lbl, w0_v, h0_v, rd_v, wm_v, wb_v, t0_v in thin_branches:
    print(f"{b_lbl:<36} | {w0_v:8.4f} | {h0_v:7.2f} | {rd_v:9.2f} | {wm_v:7.4f} | {wb_v:8.5f} | {t0_v:9.2f}")
print("-" * 88)
