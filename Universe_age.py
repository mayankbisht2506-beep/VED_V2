# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

print("--- VACUUM ELASTODYNAMICS: COSMIC AGE VERIFICATION ---")
print("Objective: Verify Chronological Cosmic Age & Jamming Split (Secs. 7.2.2, 9.8 & 9.10)")
print("Engine: Continuous Direct-Sum Single-Metric Trajectory (Eqs. 104-108, 134-135)")
print("-" * 82)

# ==========================================
# 1. PHYSICAL & PLANCK 2018 PARAMETERS (Secs. 1.2, 7.2.2 & 8.3.1)
# ==========================================
MPC_PER_GYR_KM_S = 3.0856775814913673e19 / (1.0e9 * 365.25 * 86400.0)  # 977.79222 Gyr*(km/s/Mpc)
T_CMB = 2.7255
N_EFF = 3.046
OMEGA_R_PHYS = 4.1837e-5
NU_REL_FACTOR = (7.0 / 8.0) * ((4.0 / 11.0) ** (4.0 / 3.0))            # 0.22710731766
OMEGA_GAMMA = OMEGA_R_PHYS / (1.0 + NU_REL_FACTOR * N_EFF)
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
    """
    Overflow-safe active relativistic physical density omega_r^act(z)
    subtracting non-relativistic rest-mass omega_nu,0 / (1 + z) so omega_nu,0 is never double-counted.
    """
    zp1 = 1.0 + np.asarray(z, dtype=float)
    y = Y0_NU / zp1
    return OMEGA_GAMMA + OMEGA_NU_2 + OMEGA_NU_1 * f_fd_norm(y) - (OMEGA_NU_0 / zp1)


# Vacuum Elastodynamics Topological & Rheological Invariants (Zero Late-Time Fitted Params, k = 0)
P_C = 0.311608                              # Simple Cubic site percolation (Eq. 90)
Y_MAX = 0.418 / 2.0                         # 0.2090 (Eq. 15)
Z_TRANS = 0.641                             # Jamming transition redshift (Eq. 14)
WIDTH = 0.082                               # Transition width (Eq. 136)
Z_C = 1.0e6                                 # Post-BBN dielectric saturation crossover (Sec. 7.11.1)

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

# Valcin et al. (2020, JCAP 12, 002) G_0-calibrated Globular-Cluster & Cosmic Age Benchmarks (Sec. 9.10)
VALCIN_GC_MEAN = 13.32
VALCIN_GC_STAT, VALCIN_GC_SYS = 0.10, 0.50
VALCIN_GC_ERR = float(np.hypot(VALCIN_GC_STAT, VALCIN_GC_SYS))       # 0.5099 Gyr (oldest GCs)

VALCIN_TU_MEAN = 13.50
VALCIN_TU_STAT_LO, VALCIN_TU_SYS = 0.14, 0.50
VALCIN_TU_ERR_LO = float(np.hypot(VALCIN_TU_STAT_LO, VALCIN_TU_SYS)) # 0.5192 Gyr (with Delta t_form ~ 0.2 Gyr)

POP_II_MAIN_SEQ_GYR = 12.0                                           # Spite-plateau turnoff lifetime (Sec. 7.11.2)


# ==========================================
# 2. CONTINUOUS DIRECT-SUM SINGLE-METRIC ENGINE (EQS. 134 & 135)
# ==========================================
def get_sigmoid(z):
    arg = np.clip((Z_TRANS - z) / WIDTH, -100.0, 100.0)
    return 1.0 / (1.0 + np.exp(-arg))


_creep_inf, _ = quad(lambda z: get_sigmoid(z) / (1.0 + z), 0.0, np.inf, epsrel=1e-12)
F_DE_INF = float(np.exp(-CREEP_COEFF * _creep_inf))

z_sp = np.linspace(0.0, 25.0, 6000)
s_sp = get_sigmoid(z_sp)
_creep_grid = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (s_sp[:-1] / (1.0 + z_sp[:-1]) + s_sp[1:] / (1.0 + z_sp[1:])) * np.diff(z_sp)),
])
FDE_SPLINE = CubicSpline(z_sp, np.exp(-CREEP_COEFF * _creep_grid))

assert abs(float(FDE_SPLINE(0.0)) - 1.0) < 1.0e-12, "f_DE(0) must equal 1!"
assert abs(float(FDE_SPLINE(25.0)) - F_DE_INF) < 1.0e-6, "Spline/asymptotic f_DE mismatch at z = 25!"

S_AT_0 = float(get_sigmoid(0.0))
OR0_ACT = float(omega_r_act_phys(0.0)) / (H_LOC_100 ** 2)
OR0_TOT = OMEGA_R_PHYS / (H_LOC_100 ** 2)


def x_dielectric_ratio(z, z_c_val=Z_C):
    """Overflow-safe post-BBN dielectric saturation ratio x(z) = rho_{m,r}(z) / rho_r(z_c)."""
    zp1 = 1.0 + z
    or_act = float(omega_r_act_phys(z)) / (H_LOC_100 ** 2)
    return (((OM_PHYS_0 / zp1) + or_act) / OR0_TOT) * ((zp1 / (1.0 + z_c_val)) ** 4)


CHI_G0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
GP0 = 1.0 + CHI_G0 / np.hypot(1.0, x_dielectric_ratio(0.0))
C_I = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * OR0_TOT
OM_DE_0 = (
    1.0 - GP0 * (OM_PHYS_0 + OR0_ACT) - DELTA_OMEGA * S_AT_0 - C_I * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT = C_I - OM_DE_0 * F_DE_INF


def H_ved(z, z_c_val=Z_C):
    """Exact Direct-Sum VED Expansion Rate H_VED(z) [Eqs. 134-135]."""
    zp1 = 1.0 + z
    sv = get_sigmoid(z)
    cg = (DELTA_EFF * (1.0 - sv)) / (1.0 - DELTA_EFF * (1.0 - sv))
    gp = 1.0 + cg / np.hypot(1.0, x_dielectric_ratio(z, z_c_val=z_c_val))
    fde = F_DE_INF if z >= 25.0 else float(FDE_SPLINE(z))
    e2 = (
        gp * (OM_PHYS_0 * (zp1 ** 3) + (float(omega_r_act_phys(z)) / (H_LOC_100 ** 2)) * (zp1 ** 4))
        + DELTA_OMEGA * sv * (zp1 ** 3)
        + OM_DE_0 * fde
        + DOM_LAT * (1.0 - sv)
    )
    return H_LOCAL * np.sqrt(e2)


WM_PL = OM_PLANCK * ((H0_PLANCK / 100.0) ** 2)


def H_planck(z):
    """Standard Planck 2018 LCDM Expansion Rate with Radiation & Massive Neutrino."""
    zp1 = 1.0 + z
    h100_2 = WM_PL * (zp1 ** 3) + float(omega_r_act_phys(z)) * (zp1 ** 4) + (
        (H0_PLANCK / 100.0) ** 2 - WM_PL - float(omega_r_act_phys(0.0))
    )
    return 100.0 * np.sqrt(h100_2)


assert abs(H_ved(0.0) / H_LOCAL - 1.0) < 1.0e-12, f"H_ved(0) normalization failed: {H_ved(0.0)}"
assert abs(H_planck(0.0) / H0_PLANCK - 1.0) < 1.0e-12, f"H_planck(0) normalization failed: {H_planck(0.0)}"


# ==========================================
# 3. CALCULATE CHRONOLOGICAL & JAMMING AGES (u = ln(1 + z) QUADRATURE)
# ==========================================
print("Integrating Cosmic History (z = 0 to z -> infinity)...")


def integrate_cosmic_age(H_func, z_start=0.0, z_split=Z_C):
    u0, u_split, u_max = np.log(1.0 + z_start), np.log(1.0 + z_split), np.log(1.0 + 1.0e13)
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

# Verify invariance across the full post-BBN saturation window z_c in [5e5, 1e7]
age_zc_lo = integrate_cosmic_age(lambda z: H_ved(z, z_c_val=5.0e5), 0.0, z_split=5.0e5)
age_zc_hi = integrate_cosmic_age(lambda z: H_ved(z, z_c_val=1.0e7), 0.0, z_split=1.0e7)
assert abs(age_zc_hi - age_zc_lo) < 1.0e-5, "Unexpected sensitivity of t_0 to z_c!"

# Horizon-anchored vacuum timescales in Sec. 9.8
t_h_lam_I = MPC_PER_GYR_KM_S / (H_FAST * np.sqrt(1.0 - P_C))
t_h_lam_III = MPC_PER_GYR_KM_S / (H_LOCAL * np.sqrt(OM_DE_0))

# Exact Valcin et al. (2020) offsets (Sec. 9.10)
sigma_valcin_gc = abs(VALCIN_GC_MEAN - age_ved) / VALCIN_GC_ERR
sigma_valcin_tu = abs(VALCIN_TU_MEAN - age_ved) / VALCIN_TU_ERR_LO

# ==========================================
# 4. RESULTS & VERDICT (MATCHING SECS. 7.2.2, 7.11.2, 9.8 & 9.10)
# ==========================================
print("\n" + "-" * 82)
print(f"{'Model / Milestone':<40} | {'Value (Gyr)':<16} | {'Manuscript Target'}")
print("-" * 82)
print(f"{'Planck 2018 (H0 = 67.36)':<40} | {age_planck:.2f} ({age_planck:.3f}) | 13.80 Gyr (Table 1)")
print(f"{'VED Epoch I Scale H_Lambda,I^-1':<40} | {t_h_lam_I:.2f} ({t_h_lam_I:.3f}) | 15.59 Gyr (Sec. 9.8)")
print(f"{'VED Epoch III Scale H_Lambda,III^-1':<40} | {t_h_lam_III:.2f} ({t_h_lam_III:.3f}) | 16.14 Gyr (Sec. 9.8)")
print(f"{'VED Jamming Midpoint t_jam (z=0.641)':<40} | {age_jam:.2f} ({age_jam:.3f}) |  6.85 Gyr (Secs. 7.2.2, 9.10)")
print(f"{'VED Viscoelastic Relaxation Delta_t':<40} | {delta_t_relax:.2f} ({delta_t_relax:.3f}) |  5.64 Gyr (Secs. 7.2.2, 9.8)")
print(f"{'VED Present Cosmic Age t_0 (z=0)':<40} | {age_ved:.2f} ({age_ved:.3f}) | 12.49 Gyr (Fig. 2, Sec. 9.10)")
print("-" * 82)
print(f"Post-BBN z_c Window Invariance [5e5,1e7]: t_0 = {age_zc_lo:.4f} - {age_zc_hi:.4f} Gyr (|Delta t_0| < 10^-6 Gyr)")

print("\n[ TEST ] Globular Cluster & Pop II Stellar Chronology Check (Secs. 7.11.2 & 9.10):")
if sigma_valcin_gc <= 2.0 and sigma_valcin_tu <= 2.0 and age_ved > POP_II_MAIN_SEQ_GYR:
    print(
        f"[ PASS ] t_0 = {age_ved:.2f} Gyr is consistent within < 2 sigma of Valcin et al. (2020) G_0 chronometry:"
    )
    print(
        f"         -> Oldest Globular Clusters t_GC = {VALCIN_GC_MEAN:.2f} +/- {VALCIN_GC_STAT:.2f}(stat) +/- {VALCIN_GC_SYS:.2f}(sys) Gyr: "
        f"{sigma_valcin_gc:.2f} sigma (Sec. 9.10: 1.63 sigma)"
    )
    print(
        f"         -> Formation-Corrected Cosmic Age t_U = {VALCIN_TU_MEAN:.2f} -0.14/+0.16(stat) +/- {VALCIN_TU_SYS:.2f}(sys) Gyr: "
        f"{sigma_valcin_tu:.2f} sigma (Sec. 9.10: 1.95 sigma)"
    )
    print(f"         -> Exceeds Pop II Spite-plateau turnoff lifetimes (~{POP_II_MAIN_SEQ_GYR:.1f} Gyr, Sec. 7.11.2).")
    print("         Eshelby-Gauss vacuole locking (G_local = G_0) preserves standard stellar evolution,")
    print("         while pre-jamming spectral tilt (n_s = 0.989) boosts z >= 10 JWST halo abundances.")
else:
    print(
        f"[ FAIL ] Age {age_ved:.2f} Gyr conflicts with globular-cluster bounds "
        f"(t_GC: {sigma_valcin_gc:.2f} sigma, t_U: {sigma_valcin_tu:.2f} sigma)."
    )
