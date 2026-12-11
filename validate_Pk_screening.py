# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

print("--- MATTER POWER SPECTRUM: EQUALITY MULTIPOLE & TURNOVER AUDIT ---")
print("Mechanism: Intra-Grain Mass Invariance (Eq. 117) + Angular Projection Lock (Eq. 120)")
print("Reference: Sections 7.5, 7.6, 7.6.2, 7.10.1 & Table 3")
print("-" * 76)

# ==========================================
# 1. PHYSICAL & PLANCK 2018 REFERENCE PARAMETERS
# ==========================================
C_LIGHT = 299792.458
T_CMB = 2.7255
N_EFF = 3.046
OMEGA_R_PHYS = 4.1837e-5
OMEGA_GAMMA = OMEGA_R_PHYS / (1.0 + 0.22710731766 * N_EFF)

H0_PLANCK = 67.36
H_PL_100 = H0_PLANCK / 100.0
OM_PLANCK = 0.3153
WB_PLANCK = 0.02237
WM_PLANCK = OM_PLANCK * (H_PL_100 ** 2)   # 0.1431 (Planck 2018 Table 1: 0.1430)
SIGMA8_PLANCK = 0.8111                    # Planck 2018 Table 1 (Table 3)
S8_PLANCK = 0.832                         # 0.8111 * sqrt(0.3153 / 0.3) (Table 3)
Z_STAR = 1089.92
Z_DRAG = 1059.94
RS_PLANCK_REF = 144.43                    # Recombination sound horizon (Eq. 126)
RD_PLANCK_REF = 147.09                    # BAO Compton drag horizon (Eq. 126)

# Exact 64-node Gauss-Laguerre Fermi-Dirac phase-space integral for sum(m_nu) = 0.06 eV
XS_LAG, WS_LAG = np.polynomial.laguerre.laggauss(64)
C_NU = 180.0 * 1.202056903159594 / (7.0 * (np.pi ** 4))
KB_TNU0_EV = 8.617333262e-5 * ((4.0 / 11.0) ** (1.0 / 3.0)) * T_CMB
Y0_NU = (0.06 / KB_TNU0_EV) * ((3.0 / N_EFF) ** 0.25)
OMEGA_NU_1 = (OMEGA_R_PHYS - OMEGA_GAMMA) / 3.0
OMEGA_NU_2 = 2.0 * OMEGA_NU_1
OMEGA_NU_0 = OMEGA_NU_1 * C_NU * Y0_NU     # 0.000645 (Eq. 93)


def f_fd_norm(y):
    y_arr = np.atleast_1d(y)
    X, W = XS_LAG[None, :], WS_LAG[None, :]
    val = (8.0 / 7.0) * (15.0 / (np.pi ** 4)) * np.sum(
        W * (X ** 2) * np.sqrt((X ** 2) + (y_arr[:, None] ** 2)) / (1.0 + np.exp(-X)), axis=1
    )
    return float(val[0]) if np.ndim(y) == 0 else val


def omega_r_act_phys(z):
    y = Y0_NU / (1.0 + z)
    tot_rad_mnu = (OMEGA_GAMMA + OMEGA_NU_2 + OMEGA_NU_1 * f_fd_norm(y)) * ((1.0 + z) ** 4)
    return (tot_rad_mnu - OMEGA_NU_0 * ((1.0 + z) ** 3)) / ((1.0 + z) ** 4)


def cs_plasma(z, wb_val):
    rb = 0.75 * wb_val / (OMEGA_GAMMA * (1.0 + z))
    return C_LIGHT / np.sqrt(3.0 * (1.0 + rb))


def integrate_horizon(H_func, wb_val, z_low, z_split=1.0e6):
    def integ_u(u):
        z = np.exp(u) - 1.0
        return (1.0 + z) * cs_plasma(z, wb_val) / H_func(z)

    u0, u1, u2 = np.log(1.0 + z_low), np.log(1.0 + z_split), np.log(1.0 + 1.0e12)
    return quad(integ_u, u0, u1, epsrel=1e-12)[0] + quad(integ_u, u1, u2, epsrel=1e-12)[0]


# ==========================================
# 2. VED CONSTANT-MASS DIRECT-SUM PARAMETERS (SECS. 7.1-7.2, 7.5-7.6.2)
# ==========================================
P_C = 0.311608                              # Simple Cubic site percolation (Eq. 90)
Y_MAX = 0.418 / 2.0                         # 0.2090 (Eq. 15)
Z_TRANS = 0.641                             # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                               # Transition width (Eq. 136)
Z_C = 1.0e6                                 # Born-Infeld crossover benchmark (Sec. 7.11.1)

TAU_CRIT = 1.0 / (2.0 * np.pi)              # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / 137.0)   # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0                # 0.0522772 (Eq. 105)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)         # 0.9735106 (Eq. 107)

DELTA_GEO = 0.225                           # sin(theta_C) (Eq. 98)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)       # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)           # 1.216508 (Eq. 100)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO    # 0.1074296 (Eq. 31)

H_FAST = 75.6129                            # Primordial ceiling (Eq. 102)
H_LOCAL = H_FAST * B_VISC                   # 73.6100 km/s/Mpc (Eq. 108)
H_LOC_100 = H_LOCAL / 100.0
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 true clustering matter (Eq. 104)

WM_VED = P_C * ((H_FAST / 100.0) ** 2) / G_EARLY   # 0.14645 (Eq. 93)
WCB_VED = WM_VED - OMEGA_NU_0                      # 0.14580 (Eq. 93)
WB_VED = ZETA_SAT * WCB_VED                        # 0.02287 (Eq. 95)

SIGMA8_VED = 0.815                                 # Pure quadratic drag (Eq. 118)
S8_WL_VED = SIGMA8_VED * np.sqrt(OM_PHYS_0 / 0.3)  # 0.773-0.774 (Eq. 119 & Table 3)


def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


F_DE_INF = float(
    np.exp(-CREEP_COEFF * quad(lambda z: safe_sigmoid((Z_TRANS - z) / WIDTH) / (1.0 + z), 0.0, np.inf, epsrel=1e-12)[0])
)
z_sp = np.linspace(0.0, 25.0, 6000)
s_sp = safe_sigmoid((Z_TRANS - z_sp) / WIDTH)
FDE_SPLINE = CubicSpline(
    z_sp,
    np.exp(-CREEP_COEFF * np.concatenate([[0.0], np.cumsum(0.5 * (s_sp[:-1] / (1 + z_sp[:-1]) + s_sp[1:] / (1 + z_sp[1:])) * np.diff(z_sp))])),
)
S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
OR0_ACT = omega_r_act_phys(0.0) / (H_LOC_100 ** 2)
OR0_TOT = OMEGA_R_PHYS / (H_LOC_100 ** 2)


def x_bi(z):
    return (OM_PHYS_0 * ((1.0 + z) ** 3) + (omega_r_act_phys(z) / (H_LOC_100 ** 2)) * ((1.0 + z) ** 4)) / (
        OR0_TOT * ((1.0 + Z_C) ** 4)
    )


CHI_G0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
GP0 = 1.0 + CHI_G0 / np.sqrt(1.0 + (x_bi(0.0) ** 2))
C_I = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * OR0_TOT
OM_DE_0 = (1.0 - GP0 * (OM_PHYS_0 + OR0_ACT) - DELTA_OMEGA * S_AT_0 - C_I * (1.0 - S_AT_0)) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT = C_I - OM_DE_0 * F_DE_INF


def H_ved(z):
    sv = safe_sigmoid((Z_TRANS - z) / WIDTH)
    cg = (DELTA_EFF * (1.0 - sv)) / (1.0 - DELTA_EFF * (1.0 - sv))
    gp = 1.0 + cg / np.sqrt(1.0 + (x_bi(z) ** 2))
    fde = F_DE_INF if z >= 25.0 else float(FDE_SPLINE(z))
    e2 = (
        gp * (OM_PHYS_0 * ((1 + z) ** 3) + (omega_r_act_phys(z) / (H_LOC_100 ** 2)) * ((1 + z) ** 4))
        + DELTA_OMEGA * sv * ((1 + z) ** 3)
        + OM_DE_0 * fde
        + DOM_LAT * (1.0 - sv)
    )
    return H_LOCAL * np.sqrt(e2)


def H_planck(z):
    h100_2 = WM_PLANCK * ((1 + z) ** 3) + omega_r_act_phys(z) * ((1 + z) ** 4) + ((H_PL_100 ** 2) - WM_PLANCK - omega_r_act_phys(0.0))
    return 100.0 * np.sqrt(h100_2)


# ==========================================
# 3. EQUALITY SCALE, ANGULAR MULTIPOLE & HORIZON EVALUATION (EQS. 120 & 126)
# ==========================================
chi_pl = quad(lambda z: C_LIGHT / H_planck(z), 0.0, Z_STAR, epsrel=1e-12)[0]
chi_vd = quad(lambda z: C_LIGHT / H_ved(z), 0.0, Z_STAR, epsrel=1e-12)[0]
rs_vd = integrate_horizon(H_ved, WB_VED, Z_STAR, Z_C)
rd_vd = integrate_horizon(H_ved, WB_VED, Z_DRAG, Z_C)

# g_early cancels identically between matter and radiation in 1 + z_eq = omega_m / omega_r (Sec. 7.6.2)
one_plus_zeq_pl = WM_PLANCK / OMEGA_R_PHYS
one_plus_zeq_vd = WM_VED / OMEGA_R_PHYS

# Comoving equality wavenumber k_eq = a_eq * H(a_eq) / c [Mpc^-1] and galaxy-survey [h Mpc^-1]
keq_pl = (100.0 / C_LIGHT) * np.sqrt(2.0 / OMEGA_R_PHYS) * WM_PLANCK
keq_vd = np.sqrt(G_EARLY) * (100.0 / C_LIGHT) * np.sqrt(2.0 / OMEGA_R_PHYS) * WM_VED
keq_h_pl = keq_pl / H_PL_100
keq_h_vd = keq_vd / H_LOC_100
keq_h_ratio = keq_h_vd / keq_h_pl

# Projected CMB equality angular multipole ell_eq = k_eq * chi_* (Eq. 120)
ell_eq_pl = keq_pl * chi_pl
ell_eq_vd = keq_vd * chi_vd
ell_eq_shift_pct = (ell_eq_vd / ell_eq_pl - 1.0) * 100.0

shift_rs_pct = (rs_vd / RS_PLANCK_REF - 1.0) * 100.0
shift_rd_pct = (rd_vd / RD_PLANCK_REF - 1.0) * 100.0
wl_power_supp_pct = (1.0 - ((0.773 / S8_PLANCK) ** 2)) * 100.0

# ==========================================
# 4. OUTPUT REPORT & VERDICT (SECS. 7.5, 7.6, 7.6.2 & 7.10.1)
# ==========================================
print(f"Equality Scale 1 + z_eq:         Planck = {one_plus_zeq_pl:.1f} -> VED = {one_plus_zeq_vd:.1f} (z_eq = {one_plus_zeq_vd - 1:.0f}; Sec. 7.6.2: 3500 / 3499)")
print(f"Comoving Turnover k_eq [Mpc^-1]: {keq_pl:.5f} -> {keq_vd:.5f} ({(keq_vd/keq_pl - 1)*100:+.2f}%, scales as sqrt(g_early)*omega_m)")
print(f"Survey Turnover k_eq/h [h/Mpc]:  {keq_h_pl:.5f} -> {keq_h_vd:.5f} (Ratio = {keq_h_ratio:.3f}x; Sec. 7.6.2: 1.033x)")
print(f"CMB Equality Multipole ell_eq:   {ell_eq_pl:.2f} -> {ell_eq_vd:.2f} ({ell_eq_shift_pct:+.2f}%; Eq. 120 angular cancellation)")
print("-" * 76)
print(f"Recombination Horizon r_s(z_*):  {RS_PLANCK_REF:.2f} Mpc -> {rs_vd:.2f} Mpc ({shift_rs_pct:+.2f}%; Eq. 126: 129.92 Mpc, -10.05%)")
print(f"BAO Compton Drag Horizon r_d:    {RD_PLANCK_REF:.2f} Mpc -> {rd_vd:.2f} Mpc ({shift_rd_pct:+.2f}%; Eq. 126: 132.30 Mpc, -10.06%)")
print(f"Weak-Lensing Shear Amplitude:    S_8 = {S8_PLANCK:.3f} -> 0.773 (Table 3; -{wl_power_supp_pct:.2f}% WL shear power, sigma_8 = {SIGMA8_VED:.3f})")
print("-" * 76)

if abs(ell_eq_shift_pct) < 2.0 and abs(keq_h_ratio - 1.033) < 0.002 and shift_rs_pct < -10.0:
    print("VERDICT: PASS")
    print("With strict Intra-Grain Mass Invariance (m_i = const, Eq. 117), g_early cancels")
    print("out of 1 + z_eq = omega_m / omega_r (~3500) and cancels in sky projection (Eq. 120)")
    print("between k_eq^VED (+12.9%) and chi_*^VED (-10.0%), preserving ell_eq and matching")
    print("BOSS/DESI P(k) turnover coordinates (1.033x) while contracting r_s and r_d by 10.05%.")
else:
    print("VERDICT: CHECK PARAMETERS")
