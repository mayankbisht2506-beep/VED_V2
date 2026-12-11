import numpy as np
from scipy.integrate import quad
from scipy.optimize import root_scalar
from scipy.interpolate import CubicSpline

print("--- TEST 1: EXACT SINGLE-METRIC TOPOLOGICAL ROOT (DIRECT-SUM ENGINE) ---")
print("Objective: Solve chi_*^VED(H_fast) = r_s^VED(z_*; H_fast) / theta_* (Eqs. 101-108, 126, 134-135)")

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
THETA_STAR = 0.01041109                # Planck 2018 acoustic scale (100*theta_* = 1.04110)
Z_STAR = 1089.92                       # Recombination redshift (~1089.9, Sec. 7.2.1)
Z_DRAG = 1059.94                       # BAO Compton drag redshift

# Exact 64-node Gauss-Laguerre Fermi-Dirac phase-space integral for sum(m_nu) = 0.06 eV
XS_LAG, WS_LAG = np.polynomial.laguerre.laggauss(64)
C_NU = 180.0 * 1.202056903159594 / (7.0 * (np.pi ** 4))
KB_TNU0_EV = 8.617333262e-5 * ((4.0 / 11.0) ** (1.0 / 3.0)) * T_CMB
Y0_NU = (0.06 / KB_TNU0_EV) * ((3.0 / N_EFF) ** 0.25)
OMEGA_NU_0 = OMEGA_NU_1 * C_NU * Y0_NU  # 0.000645 (Eq. 93)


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


def integrate_sound_horizon(H_func, wb_val, z_low, z_split=1.0e6):
    def integ_u(u):
        z = np.exp(u) - 1.0
        return (1.0 + z) * cs_plasma(z, wb_val) / H_func(z)

    u0, u1, u2 = np.log(1.0 + z_low), np.log(1.0 + z_split), np.log(1.0 + 1.0e12)
    return quad(integ_u, u0, u1, epsrel=1e-12)[0] + quad(integ_u, u1, u2, epsrel=1e-12)[0]


# ==========================================
# 2. VED TOPOLOGICAL & RHEOLOGICAL INVARIANTS (Secs. 2.4-2.5, 5.1, 7.1-7.2, 8.3.1)
# ==========================================
P_C = 0.311608                              # Simple Cubic site percolation (Eq. 90)
Y_MAX = 0.418 / 2.0                         # 0.2090 (Eq. 15)
Z_TRANS = 0.641                             # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                               # Transition width (Eq. 136)
Z_C = 1.0e6                                 # Born-Infeld saturation crossover (Sec. 7.11.1)

TAU_CRIT = 1.0 / (2.0 * np.pi)              # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / 137.0)   # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0                # 0.0522772 pinned counter-load (Eq. 105)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)         # 0.9735106 viscous braking factor (Eq. 107)

DELTA_GEO = 0.2250                          # sin(theta_C) (Eq. 98)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)       # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)           # 1.216508 (Eq. 100)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO    # 0.1074296 (Eq. 31 for z >= 0)
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 (Eq. 104)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                 # 0.322556 (Eq. 106)


def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


F_DE_INF = float(
    np.exp(
        -CREEP_COEFF
        * quad(lambda z: safe_sigmoid((Z_TRANS - z) / WIDTH) / (1.0 + z), 0.0, np.inf, epsrel=1e-12)[0]
    )
)
z_sp = np.linspace(0.0, 25.0, 6000)
s_sp = safe_sigmoid((Z_TRANS - z_sp) / WIDTH)
FDE_SPLINE = CubicSpline(
    z_sp,
    np.exp(
        -CREEP_COEFF
        * np.concatenate([
            [0.0],
            np.cumsum(0.5 * (s_sp[:-1] / (1.0 + z_sp[:-1]) + s_sp[1:] / (1.0 + z_sp[1:])) * np.diff(z_sp)),
        ])
    ),
)
S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))


# ==========================================
# 3. SINGLE-METRIC DIRECT-SUM ENGINE & ROOT SOLVER (EQS. 101, 134-135)
# ==========================================
WM_PL = OM_PLANCK * ((H0_PLANCK / 100.0) ** 2)


def H_planck(z):
    h100_2 = WM_PL * ((1.0 + z) ** 3) + omega_r_act_phys(z) * ((1.0 + z) ** 4) + (
        (H0_PLANCK / 100.0) ** 2 - WM_PL - omega_r_act_phys(0.0)
    )
    return 100.0 * np.sqrt(h100_2)


chi_planck = quad(lambda z: C_LIGHT / H_planck(z), 0.0, Z_STAR, epsrel=1e-12)[0]
rs_planck = integrate_sound_horizon(H_planck, WB_PLANCK, Z_STAR)
rd_planck = integrate_sound_horizon(H_planck, WB_PLANCK, Z_DRAG)


def build_ved_trajectory(h_fast_val):
    h_loc = h_fast_val * B_VISC
    h100 = h_loc / 100.0
    wm_v = P_C * ((h_fast_val / 100.0) ** 2) / G_EARLY
    wcb_v = wm_v - OMEGA_NU_0
    wb_v = ZETA_SAT * wcb_v

    or0_act = omega_r_act_phys(0.0) / (h100 ** 2)
    or0_tot = OMEGA_R_PHYS / (h100 ** 2)

    def x_bi(z):
        return (OM_PHYS_0 * ((1.0 + z) ** 3) + (omega_r_act_phys(z) / (h100 ** 2)) * ((1.0 + z) ** 4)) / (
            or0_tot * ((1.0 + Z_C) ** 4)
        )

    chi_g0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
    gp0 = 1.0 + chi_g0 / np.sqrt(1.0 + (x_bi(0.0) ** 2))
    c_I = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * or0_tot
    om_de0 = (
        1.0 - gp0 * (OM_PHYS_0 + or0_act) - DELTA_OMEGA * S_AT_0 - c_I * (1.0 - S_AT_0)
    ) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
    dom_lat = c_I - om_de0 * F_DE_INF

    def H_ved(z):
        sv = safe_sigmoid((Z_TRANS - z) / WIDTH)
        cg = (DELTA_EFF * (1.0 - sv)) / (1.0 - DELTA_EFF * (1.0 - sv))
        gp = 1.0 + cg / np.sqrt(1.0 + (x_bi(z) ** 2))
        fde = F_DE_INF if z >= 25.0 else float(FDE_SPLINE(z))
        e2 = (
            gp * (OM_PHYS_0 * ((1.0 + z) ** 3) + (omega_r_act_phys(z) / (h100 ** 2)) * ((1.0 + z) ** 4))
            + DELTA_OMEGA * sv * ((1.0 + z) ** 3)
            + om_de0 * fde
            + dom_lat * (1.0 - sv)
        )
        return h_loc * np.sqrt(e2)

    return H_ved, wm_v, wcb_v, wb_v, om_de0, dom_lat


def acoustic_angle_residual(h_fast_guess):
    H_v, _, _, wb_v, _, _ = build_ved_trajectory(h_fast_guess)
    chi_v = quad(lambda z: C_LIGHT / H_v(z), 0.0, Z_STAR, epsrel=1e-11)[0]
    rs_v = integrate_sound_horizon(H_v, wb_v, Z_STAR, Z_C)
    return (rs_v / chi_v) - THETA_STAR


sol = root_scalar(acoustic_angle_residual, bracket=[72.0, 79.0], xtol=1e-10)
H_FAST_EXACT = sol.root
H0_LOCAL_PREDICTED = H_FAST_EXACT * B_VISC

H_ved_opt, wm_opt, wcb_opt, wb_opt, om_de_opt, dom_lat_opt = build_ved_trajectory(H_FAST_EXACT)
chi_ved = quad(lambda z: C_LIGHT / H_ved_opt(z), 0.0, Z_STAR, epsrel=1e-12)[0]
rs_ved = integrate_sound_horizon(H_ved_opt, wb_opt, Z_STAR, Z_C)
rd_ved = integrate_sound_horizon(H_ved_opt, wb_opt, Z_DRAG, Z_C)

MPC_PER_GYR_KM_S = 3.0856775814913673e19 / (1.0e9 * 365.25 * 86400.0)
t0_gyr = quad(lambda z: MPC_PER_GYR_KM_S / ((1.0 + z) * H_ved_opt(z)), 0.0, np.inf, epsrel=1e-11)[0]
tjam_gyr = quad(lambda z: MPC_PER_GYR_KM_S / ((1.0 + z) * H_ved_opt(z)), Z_TRANS, np.inf, epsrel=1e-11)[0]

# ==========================================
# 4. RESULTS (MATCHING SECS. 7.1-7.2, 7.10, 8.3.1 & 9.10)
# ==========================================
print("-" * 72)
print(f"Topological Percolation p_c:     {P_C:.6f}  |  g_early = {G_EARLY:.4f}")
print(f"Physical Matter & Baryon:        omega_m = {wm_opt:.4f} (cb: {wcb_opt:.4f})  |  omega_b = {wb_opt:.5f}")
print(f"Late-Time Density Split:         Omega_m^phys = {OM_PHYS_0:.4f} + Delta_Omega = {DELTA_OMEGA:.4f} -> Omega_m^eff = {OM_EFF_0:.4f}")
print(f"Planck 2018 Baseline:            chi_* = {chi_planck:.1f} Mpc  |  r_s = {rs_planck:.2f} Mpc  |  r_d = {rd_planck:.2f} Mpc")
print(f"VED Direct-Sum Horizons:         chi_* = {chi_ved:.1f} Mpc  |  r_s = {rs_ved:.2f} Mpc ({(rs_ved/144.43 - 1)*100:+.2f}%)  |  r_d = {rd_ved:.2f} Mpc ({(rd_ved/147.09 - 1)*100:+.2f}%)")
print("-" * 72)
print(f"Exact Primordial Ceiling:        H_fast  = {H_FAST_EXACT:.2f} km/s/Mpc ({H_FAST_EXACT:.4f})")
print(f"Viscous Braking Factor B_visc:   {B_VISC:.4f} (-{(1.0 - B_VISC)*100:.2f}%)")
print(f"Exact Local Hubble Constant:     H_local = {H0_LOCAL_PREDICTED:.2f} km/s/Mpc ({H0_LOCAL_PREDICTED:.4f})")
print(f"Chronological Cosmic Age:        t_0 = {t0_gyr:.2f} Gyr (t_jam = {tjam_gyr:.2f} Gyr, Delta_t = {t0_gyr - tjam_gyr:.2f} Gyr)")
print("-" * 72)
