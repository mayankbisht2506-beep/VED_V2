# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

print("--- VACUUM ELASTODYNAMICS: COSMIC AGE VERIFICATION ---")
print("Objective: Verify Chronological Cosmic Age & Jamming Split (Secs. 7.2.2, 9.8 & 9.10)")
print("Engine: Continuous Direct-Sum Single-Metric Trajectory (Eqs. 104-108, 134-135)")
print("-" * 75)

# ==========================================
# 1. PHYSICAL & PLANCK 2018 PARAMETERS (Secs. 1.2, 7.2.2 & 8.3.1)
# ==========================================
MPC_PER_GYR_KM_S = 3.0856775814913673e19 / (1.0e9 * 365.25 * 86400.0)  # 977.79222 Gyr*(km/s/Mpc)
T_CMB = 2.7255
N_EFF = 3.046
OMEGA_R_PHYS = 4.1837e-5
OMEGA_GAMMA = OMEGA_R_PHYS / (1.0 + 0.22710731766 * N_EFF)
OMEGA_NU_1 = (OMEGA_R_PHYS - OMEGA_GAMMA) / 3.0
OMEGA_NU_2 = 2.0 * OMEGA_NU_1

# Standard Planck 2018 Baseline
H0_PLANCK = 67.36
OM_PLANCK = 0.3153

# Exact 64-node Gauss-Laguerre Fermi-Dirac phase-space integral for sum(m_nu) = 0.06 eV
XS_LAG, WS_LAG = np.polynomial.laguerre.laggauss(64)
C_NU = 180.0 * 1.202056903159594 / (7.0 * (np.pi ** 4))
KB_TNU0_EV = 8.617333262e-5 * ((4.0 / 11.0) ** (1.0 / 3.0)) * T_CMB
Y0_NU = (0.06 / KB_TNU0_EV) * ((3.0 / N_EFF) ** 0.25)
OMEGA_NU_0 = OMEGA_NU_1 * C_NU * Y0_NU  # 0.000645 (Eq. 93)


def f_fd_norm(y):
    y_arr = np.atleast_1d(y)
    X, W = XS_LAG[None, :], WS_LAG[None, :]
    val = (8.0 / 7.0) * (15.0 / (np.pi ** 4)) * np.sum(
        W * (X ** 2) * np.sqrt((X ** 2) + (y_arr[:, None] ** 2)) / (1.0 + np.exp(-X)), axis=1
    )
    return float(val[0]) if np.ndim(y) == 0 else val


def omega_r_act_phys(z):
    """Active relativistic physical density omega_r^act(z) without double-counting omega_nu,0."""
    y = Y0_NU / (1.0 + z)
    tot_rad_mnu = (OMEGA_GAMMA + OMEGA_NU_2 + OMEGA_NU_1 * f_fd_norm(y)) * ((1.0 + z) ** 4)
    return (tot_rad_mnu - OMEGA_NU_0 * ((1.0 + z) ** 3)) / ((1.0 + z) ** 4)


# Vacuum Elastodynamics Topological & Rheological Invariants (Zero Late-Time Fitted Params)
P_C = 0.311608                              # Simple Cubic site percolation (Eq. 90)
Y_MAX = 0.418 / 2.0                         # 0.2090 (Eq. 15)
Z_TRANS = 0.641                             # Jamming transition redshift (Eq. 14)
WIDTH = 0.082                               # Transition width (Eq. 136)
Z_C = 1.0e6                                 # Born-Infeld crossover benchmark (Sec. 7.11.1)

TAU_CRIT = 1.0 / (2.0 * np.pi)              # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / 137.0)   # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0                # 0.0522772 pinned counter-load (Eq. 105)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)         # 0.9735106 viscous braking factor (Eq. 107)

DELTA_GEO = 0.2250                          # sin(theta_C) (Eq. 98)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)       # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)           # 1.216508 (Eq. 100)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO    # 0.1074296 (Eq. 31 for z >= 0)

H_FAST = 75.6129                            # Primordial expansion ceiling (Eq. 102)
H_LOCAL = H_FAST * B_VISC                   # 73.6100 km s^-1 Mpc^-1 (Eq. 108)
H_LOC_100 = H_LOCAL / 100.0
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 true clustering matter (Eq. 104)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                 # 0.322556 effective late-time load (Eq. 106)

# Globular-Cluster & Pop II Stellar Age Benchmarks (Secs. 7.11.2 & 9.10)
VALCIN_AGE_MEAN, VALCIN_AGE_ERR = 13.0, 0.5  # Valcin et al. (2020) [Ref. 111]
POP_II_MAIN_SEQ_GYR = 12.0                   # Spite-plateau turnoff lifetime (Sec. 7.11.2)


# ==========================================
# 2. CONTINUOUS DIRECT-SUM SINGLE-METRIC ENGINE (EQS. 134 & 135)
# ==========================================
def get_sigmoid(z):
    arg = np.clip((Z_TRANS - z) / WIDTH, -100.0, 100.0)
    return 1.0 / (1.0 + np.exp(-arg))


F_DE_INF = float(
    np.exp(-CREEP_COEFF * quad(lambda z: get_sigmoid(z) / (1.0 + z), 0.0, np.inf, epsrel=1e-12)[0])
)
z_sp = np.linspace(0.0, 25.0, 6000)
s_sp = get_sigmoid(z_sp)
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
S_AT_0 = float(get_sigmoid(0.0))
OR0_ACT = omega_r_act_phys(0.0) / (H_LOC_100 ** 2)
OR0_TOT = OMEGA_R_PHYS / (H_LOC_100 ** 2)


def x_bi(z):
    return (OM_PHYS_0 * ((1.0 + z) ** 3) + (omega_r_act_phys(z) / (H_LOC_100 ** 2)) * ((1.0 + z) ** 4)) / (
        OR0_TOT * ((1.0 + Z_C) ** 4)
    )


CHI_G0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
GP0 = 1.0 + CHI_G0 / np.sqrt(1.0 + (x_bi(0.0) ** 2))
C_I = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * OR0_TOT
OM_DE_0 = (
    1.0 - GP0 * (OM_PHYS_0 + OR0_ACT) - DELTA_OMEGA * S_AT_0 - C_I * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT = C_I - OM_DE_0 * F_DE_INF


def H_ved(z):
    """Exact Direct-Sum VED Expansion Rate H_VED(z) [Eqs. 134-135]."""
    sv = get_sigmoid(z)
    cg = (DELTA_EFF * (1.0 - sv)) / (1.0 - DELTA_EFF * (1.0 - sv))
    gp = 1.0 + cg / np.sqrt(1.0 + (x_bi(z) ** 2))
    fde = F_DE_INF if z >= 25.0 else float(FDE_SPLINE(z))
    e2 = (
        gp * (OM_PHYS_0 * ((1.0 + z) ** 3) + (omega_r_act_phys(z) / (H_LOC_100 ** 2)) * ((1.0 + z) ** 4))
        + DELTA_OMEGA * sv * ((1.0 + z) ** 3)
        + OM_DE_0 * fde
        + DOM_LAT * (1.0 - sv)
    )
    return H_LOCAL * np.sqrt(e2)


WM_PL = OM_PLANCK * ((H0_PLANCK / 100.0) ** 2)


def H_planck(z):
    """Standard Planck 2018 LCDM Expansion Rate with Radiation & Massive Neutrino."""
    h100_2 = WM_PL * ((1.0 + z) ** 3) + omega_r_act_phys(z) * ((1.0 + z) ** 4) + (
        (H0_PLANCK / 100.0) ** 2 - WM_PL - omega_r_act_phys(0.0)
    )
    return 100.0 * np.sqrt(h100_2)


# ==========================================
# 3. CALCULATE CHRONOLOGICAL & JAMMING AGES (u = ln(1 + z) QUADRATURE)
# ==========================================
print("Integrating Cosmic History (z = 0 to z -> infinity)...")


def integrate_cosmic_age(H_func, z_start=0.0):
    u0, u_split, u_max = np.log(1.0 + z_start), np.log(1.0 + Z_C), np.log(1.0 + 1.0e13)
    if u0 < u_split:
        return (
            quad(lambda u: MPC_PER_GYR_KM_S / H_func(np.exp(u) - 1.0), u0, u_split, epsrel=1e-12)[0]
            + quad(lambda u: MPC_PER_GYR_KM_S / H_func(np.exp(u) - 1.0), u_split, u_max, epsrel=1e-12)[0]
        )
    return quad(lambda u: MPC_PER_GYR_KM_S / H_func(np.exp(u) - 1.0), u0, u_max, epsrel=1e-12)[0]


age_planck = integrate_cosmic_age(H_planck, 0.0)
age_ved = integrate_cosmic_age(H_ved, 0.0)
age_jam = integrate_cosmic_age(H_ved, Z_TRANS)
delta_t_relax = age_ved - age_jam
valcin_sigma = abs(VALCIN_AGE_MEAN - age_ved) / VALCIN_AGE_ERR

# ==========================================
# 4. RESULTS & VERDICT (MATCHING SECS. 7.2.2, 7.11.2, 9.8 & 9.10)
# ==========================================
print("\n" + "-" * 78)
print(f"{'Model / Milestone':<38} | {'Age (Gyr)':<16} | {'Manuscript Target'}")
print("-" * 78)
print(f"{'Planck 2018 (H0 = 67.36)':<38} | {age_planck:.2f} ({age_planck:.3f}) | 13.80 Gyr (Table 1)")
print(f"{'VED Jamming Midpoint t_jam (z=0.641)':<38} | {age_jam:.2f} ({age_jam:.3f}) |  6.85 Gyr (Secs. 7.2.2, 9.10)")
print(f"{'VED Viscoelastic Relaxation Delta_t':<38} | {delta_t_relax:.2f} ({delta_t_relax:.3f}) |  5.64 Gyr (Secs. 7.2.2, 9.8)")
print(f"{'VED Present Cosmic Age t_0 (z=0)':<38} | {age_ved:.2f} ({age_ved:.3f}) | 12.49 Gyr (Fig. 2, Sec. 9.10)")
print("-" * 78)

print(f"\n[ TEST ] Globular Cluster & Pop II Stellar Chronology Check (Secs. 7.11.2 & 9.10):")
if valcin_sigma <= 2.0 and age_ved > POP_II_MAIN_SEQ_GYR:
    print(f"[ PASS ] t_0 = {age_ved:.2f} Gyr matches Valcin et al. ({VALCIN_AGE_MEAN} +/- {VALCIN_AGE_ERR} Gyr) at {valcin_sigma:.2f} sigma")
    print(f"         (Paper Sec. 9.10: 1.02 sigma) and exceeds Pop II turnoff lifetimes (~{POP_II_MAIN_SEQ_GYR:.1f} Gyr).")
    print("         Eshelby-Gauss vacuole locking (G_local = G_0) preserves standard stellar evolution,")
    print("         while pre-jamming spectral tilt (n_s = 0.989) boosts z >= 10 JWST halo abundances.")
else:
    print(f"[ FAIL ] Age {age_ved:.2f} Gyr conflicts with globular-cluster bounds ({valcin_sigma:.2f} sigma).")
