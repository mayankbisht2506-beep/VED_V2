# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import quad, solve_ivp, trapezoid
from scipy.special import erf, kve
from scipy.ndimage import gaussian_filter1d

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8): SECTION 6.6-6.7.4 & PREDICTION #1 SUITE
# Asymmetric Dirac Bi-Sublattice Vacancy Recoil, Annual Modulation, Sideband,
# Planck-Perturbative 2HDM+a Depletion & Liquid Argon Null
# Synchronized with main_updated_v6_8.tex:
#   - Sec. 2.3.3 (Eq. 11): Collisionless Halo Self-Scattering Gate
#   - Sec. 4.4 (Eqs. 48-49): Multiple-Point Higgs Criticality & Planck-Perturbative
#     2HDM+a Window (y_5(2 TeV) in [0.38, 0.44], y_5(M_P) ~ 0.43 < sqrt(4*pi))
#   - Sec. 6.6 (Eqs. 57-58) & App. L.1-L.4 (Eqs. 177-182): Symmetric-Phase Cosserat
#     Baseline Mass M_0 (dM_0/dv === 0) & UV-Analytic chi_S Singlet-Portal Splitting delta
#   - Sec. 6.7.4 (Eqs. 60-64), App. B.4.2 (Eqs. 139-140) & Sec. 10.3 (Prediction #1):
#     LUX-ZEPLIN 2.84 t-yr ROI (Annual Avg, 280-Day LZ Calendar & Static June Ceiling),
#     Winter ROI Shutoff, [270, 450] keV 3rd Helm Lobe Sideband, DarkSide-20k Liquid
#     Argon Kinematic Cutoff, & Relativistic Bessel K_1/K_2 Gondolo-Gelmini Depletion
# =============================================================================

# --- 1. FUNDAMENTAL CONSTANTS & VED v6.8 PARAMETERS ---
G_F = 1.1663788e-5               # Fermi constant [GeV^-2]
HBAR_C_GEV_CM = 1.973269804e-14  # hbar * c [GeV * cm]
HBAR_C_MEV_FM = 197.3269804      # hbar * c [MeV * fm]
HBAR_GEV_S = 6.582119569e-25     # hbar [GeV * s]
GEV_TO_GRAM = 1.78266192e-24     # 1 GeV/c^2 in grams [g]
C_KM_S = 299792.458              # Speed of light [km / s]
C_CM_S = C_KM_S * 1.0e5          # Speed of light [cm / s]
GEV2_TO_CM3_S = (HBAR_C_GEV_CM**2) * C_CM_S  # 1 GeV^-2 * c in [cm^3 / s]
AMU_GEV = 0.93149410242          # Atomic mass unit [GeV]
M_E_GEV = 0.00051099895          # Electron mass [GeV]
M_N_GEV = 0.9395654205           # Neutron mass [GeV]
M_Z_GEV = 91.1876                # Z-boson pole mass [GeV]
N_AVOGADRO = 6.02214076e23       # Avogadro constant [mol^-1]
SEC_PER_YEAR = 365.25 * 86400.0  # Seconds per Julian year [s]

# Top-down RG Thomson anchor & Multiple-Point Higgs pole benchmark (Secs. 4.1, 4.4)
ALPHA_IR_INV = 137.035999        # Frozen Thomson endpoint (Sec. 4.1, Eq. 43)
ALPHA_EM_MZ_INV = 127.90         # MS-bar electromagnetic coupling at M_Z (Table 1)
ALPHA_S_MZ = 0.1180              # Strong coupling at M_Z (Sec. 1.2)
V_EW_GEV = 246.22                # Electroweak Higgs VEV [GeV] (Sec. 4.2)
M_T_GEV = 172.7                  # Top-quark pole mass [GeV] (Sec. 1.2)
M_H_POLE_GEV = 125.25            # Multiple-Point tangency Higgs pole mass [GeV] (Eqs. 48-49)
M_PHI_2HDM_GEV = 2150.0          # Heavy custodial 2HDM mass benchmark [GeV] (Sec. 4.4)

# Symmetric-phase (v = 0) Cosserat Dark Matter mass M_0 (Sec. 6.6, Eq. 57: dM_0/dv === 0)
# Anchored strictly in the unbroken symmetric phase independently of M_W or M_H(v).
Z_EFF_BCC = 8
MU_COSS_MIN_GEV, MU_COSS_BENCH_GEV, MU_COSS_MAX_GEV = 106.25, 125.3, 162.50
M_0_MIN_GEV = Z_EFF_BCC * MU_COSS_MIN_GEV      # 850.0 GeV
M_DM_GEV = Z_EFF_BCC * MU_COSS_BENCH_GEV       # 1002.4 GeV (Sec. 6.6 benchmark, Eq. 57)
M_0_MAX_GEV = Z_EFF_BCC * MU_COSS_MAX_GEV      # 1300.0 GeV
DELTA_M_EW_GEV = 0.355                         # +355 MeV 1-loop charged doublet split

# UV-analytic t-channel singlet-rotor (chi_S) portal splitting (Sec. 6.6 Eq. 58 & App. L.1-L.4 Eqs. 177-182)
LAMBDA_EFF_MIN_GEV = (V_EW_GEV**2) / 378.0e-6   # 1.60382e8 GeV (text: 1.604e8 GeV -> 378.0 keV)
LAMBDA_EFF_BENCH_GEV = (V_EW_GEV**2) / 360.2e-6 # 1.68307e8 GeV (text: 1.683e8 GeV -> 360.2 keV)
DELTA_BENCH_KEV = ((V_EW_GEV**2) / LAMBDA_EFF_BENCH_GEV) * 1.0e6  # 360.20 keV (Eqs. 58, 182)
DELTA_MAX_KEV = ((V_EW_GEV**2) / LAMBDA_EFF_MIN_GEV) * 1.0e6      # 378.00 keV

# Standalone internal A_1^8 subset E_8 BPS core action reference (App. L.5 Eq. 188)
M_PL_GEV = 1.2209e19
M_PLANCK_RED_GEV = M_PL_GEV / np.sqrt(8.0 * np.pi)
S_TOP_E8 = 16.0 * np.pi
E8_INSTANTON_SCALE_KEV = M_PLANCK_RED_GEV * 1.0e6 * np.exp(-S_TOP_E8)  # 360.20 keV

# Weak mixing angle benchmarks: Z-pole MS-bar vs. low-Q^2 polarized e-scattering limit
SIN2_THETA_W_MZ = 0.23122
SIN2_THETA_W_LOWQ = 0.23867

# Vector-like Dirac off-diagonal Z^0 single-neutron cross section (Sec. 6.7.4 Eq. 62 & App. B.4.2 Eq. 140)
MU_N_GEV = (M_DM_GEV * M_N_GEV) / (M_DM_GEV + M_N_GEV)
SIGMA_N0_CM2 = ((G_F**2) * (MU_N_GEV**2) / (2.0 * np.pi)) * (HBAR_C_GEV_CM**2)  # 7.43e-39 cm^2

# Natural Xenon isotopic composition (all 9 stable/observationally stable IUPAC isotopes):
# (mass_number_A, atomic_mass_amu, IUPAC_abundance_fraction)
XENON_ISOTOPES = [
    (124, 123.905893, 0.00095),
    (126, 125.904274, 0.00089),
    (128, 127.903531, 0.01910),
    (129, 128.904781, 0.26401),
    (130, 129.903509, 0.04071),
    (131, 130.905084, 0.21232),
    (132, 131.904155, 0.26909),
    (134, 133.905395, 0.10436),
    (136, 135.907219, 0.08857),
]
_total_ab = sum(ab for _, _, ab in XENON_ISOTOPES)
XENON_ISOTOPES = [(A, m_amu, ab / _total_ab) for A, m_amu, ab in XENON_ISOTOPES]


# --- 2. NUCLEAR STRUCTURE, KINEMATICS, HALO & 2HDM+a PORTAL FUNCTIONS ---

def nuclear_mass_gev(A_amu, Z):
    """Nuclear rest mass [GeV] from atomic mass [amu] subtracting electron rest masses."""
    return A_amu * AMU_GEV - Z * M_E_GEV


def weak_nuclear_charge_sq(Z, N, sin2_tw=SIN2_THETA_W_MZ):
    """Coherent vector Z^0 weak nuclear charge squared Q_W^2 = [N - (1 - 4 sin^2 theta_W) Z]^2."""
    return (N - (1.0 - 4.0 * sin2_tw) * Z) ** 2


def helm_form_factor_sq(E_R_keV, A_num, M_A_GeV, shell_model_floor=0.0):
    """
    Lewin-Smith (1996) Helm nuclear form factor squared F_Helm^2(q).
    Optional shell_model_floor models multipole S_00(q) softening of Bessel zeros (Freese et al. 2026).
    """
    E_R_GeV = np.maximum(np.asarray(E_R_keV, dtype=float), 0.0) * 1.0e-6
    q_GeV = np.sqrt(2.0 * M_A_GeV * E_R_GeV)
    q_fm_inv = (q_GeV * 1.0e3) / HBAR_C_MEV_FM

    c_fm = 1.23 * (A_num ** (1.0 / 3.0)) - 0.60
    a_fm = 0.52
    s_fm = 0.90
    R1_fm = np.sqrt(c_fm**2 + (7.0 / 3.0) * (np.pi**2) * (a_fm**2) - 5.0 * (s_fm**2))

    x = q_fm_inv * R1_fm
    x_safe = np.where(x < 1.0e-6, 1.0, x)
    j1_over_x = np.where(
        x < 1.0e-6,
        1.0 / 3.0,
        (np.sin(x_safe) - x_safe * np.cos(x_safe)) / (x_safe**3),
    )
    F_helm = 3.0 * j1_over_x * np.exp(-0.5 * (q_fm_inv * s_fm) ** 2)
    F_sq = F_helm**2
    if shell_model_floor > 0.0:
        F_sq = F_sq + shell_model_floor * np.exp(-0.5 * (q_fm_inv * s_fm) ** 2)
    return F_sq


def vmin_inelastic_km_s(E_R_keV, M_A_GeV, M_DM=M_DM_GEV, delta_keV=DELTA_BENCH_KEV):
    """Minimum lab dark-matter speed [km/s] required for recoil E_R [keV] with splitting delta [keV] (Eq. 64)."""
    E_R_GeV = np.maximum(np.asarray(E_R_keV, dtype=float), 1.0e-9) * 1.0e-6
    delta_GeV = delta_keV * 1.0e-6
    mu_A_GeV = (M_DM * M_A_GeV) / (M_DM + M_A_GeV)
    v_over_c = (1.0 / np.sqrt(2.0 * M_A_GeV * E_R_GeV)) * ((M_A_GeV * E_R_GeV / mu_A_GeV) + delta_GeV)
    return v_over_c * C_KM_S


def earth_galactic_speed_km_s(day_of_year, v_0=238.0):
    """Full 3D Earth speed v_E(t) [km/s] in the Galactic rest frame (McCabe 2014; Baxter et al. 2021)."""
    v_sun = np.array([11.1, v_0 + 12.24, 7.25])
    e1 = np.array([0.9941, 0.1088, 0.0042])
    e2 = np.array([-0.0504, 0.4946, -0.8677])
    v_orb = 29.79
    phase = 2.0 * np.pi * (np.asarray(day_of_year, dtype=float) - 80.0) / 365.25
    v_vec = v_sun[:, None] + v_orb * (e1[:, None] * np.cos(phase) + e2[:, None] * np.sin(phase))
    speeds = np.linalg.norm(v_vec, axis=0)
    return float(speeds[0]) if np.ndim(day_of_year) == 0 else speeds


def shm_mean_inverse_speed_cm_s(v_min_km_s, v_E_km_s, v_0=238.0, v_esc=530.0):
    """
    Analytic Standard Halo Model velocity integral eta(v_min) = int_{v > v_min} [f(v)/v] d^3v
    returned in units of (cm/s)^-1.
    """
    v_min = np.asarray(v_min_km_s, dtype=float)
    z_esc = v_esc / v_0
    N_esc = erf(z_esc) - (2.0 / np.sqrt(np.pi)) * z_esc * np.exp(-(z_esc**2))

    eta_km_s_inv = np.zeros_like(v_min, dtype=float)

    mask_low = v_min < (v_esc - v_E_km_s)
    if np.any(mask_low):
        vm = v_min[mask_low]
        term_low = erf((vm + v_E_km_s) / v_0) - erf((vm - v_E_km_s) / v_0)
        corr_low = (4.0 / np.sqrt(np.pi)) * (v_E_km_s / v_0) * np.exp(-(z_esc**2))
        eta_km_s_inv[mask_low] = (term_low - corr_low) / (2.0 * N_esc * v_E_km_s)

    mask_tail = (v_min >= (v_esc - v_E_km_s)) & (v_min <= (v_esc + v_E_km_s))
    if np.any(mask_tail):
        vm = v_min[mask_tail]
        term_tail = erf(z_esc) - erf((vm - v_E_km_s) / v_0)
        corr_tail = (2.0 / np.sqrt(np.pi)) * ((v_esc + v_E_km_s - vm) / v_0) * np.exp(-(z_esc**2))
        eta_km_s_inv[mask_tail] = (term_tail - corr_tail) / (2.0 * N_esc * v_E_km_s)

    return eta_km_s_inv * 1.0e-5  # (km/s)^-1 -> (cm/s)^-1


def differential_rate_per_tonne_yr_kev(
    E_R_keV,
    A_num,
    A_amu,
    Z,
    v_E_km_s,
    v_0=238.0,
    v_esc=530.0,
    rho_DM_GeV_cm3=0.35,
    M_DM=M_DM_GEV,
    delta_keV=DELTA_BENCH_KEV,
    sin2_tw=SIN2_THETA_W_MZ,
    nr_efficiency=0.82,
    shell_model_floor=0.0,
):
    """Differential event rate dR/dE_R in [events / (tonne * yr * keV)] for a single target isotope (Eq. 63)."""
    M_A_GeV = nuclear_mass_gev(A_amu, Z)
    N_neutrons = A_num - Z
    Q_W_sq = weak_nuclear_charge_sq(Z, N_neutrons, sin2_tw=sin2_tw)
    F_sq = helm_form_factor_sq(E_R_keV, A_num, M_A_GeV, shell_model_floor=shell_model_floor)

    v_min = vmin_inelastic_km_s(E_R_keV, M_A_GeV, M_DM=M_DM, delta_keV=delta_keV)
    eta_cm_s = shm_mean_inverse_speed_cm_s(v_min, v_E_km_s, v_0=v_0, v_esc=v_esc)

    mu_n = (M_DM * M_N_GEV) / (M_DM + M_N_GEV)
    sigma_n0 = ((G_F**2) * (mu_n**2) / (2.0 * np.pi)) * (HBAR_C_GEV_CM**2)

    N_targets_per_tonne = (1.0e6 / A_amu) * N_AVOGADRO
    n_DM_cm3 = rho_DM_GeV_cm3 / M_DM
    kinematic_pref = ((M_A_GeV * sigma_n0 * (C_CM_S**2)) / (2.0 * (mu_n**2))) * 1.0e-6

    rate_per_sec_kev = N_targets_per_tonne * n_DM_cm3 * kinematic_pref * Q_W_sq * F_sq * eta_cm_s
    return nr_efficiency * SEC_PER_YEAR * rate_per_sec_kev


def xenon_natural_differential_rate(
    E_R_keV,
    v_0=238.0,
    v_esc=530.0,
    rho_DM_GeV_cm3=0.35,
    M_DM=M_DM_GEV,
    delta_keV=DELTA_BENCH_KEV,
    sin2_tw=SIN2_THETA_W_MZ,
    nr_efficiency=0.82,
    shell_model_floor=0.0,
    days_array=None,
):
    """
    Isotope-weighted differential recoil rate in natural Liquid Xenon averaged over days_array.
    Defaults to a 73-point uniform 365.25-day annual calendar (pass days_array=[152.9] for static June peak,
    or the 280-live-day WS2022+WS2024 schedule for LUX-ZEPLIN livetime weighting).
    """
    if days_array is None:
        days_array = np.linspace(0.0, 365.25, 73, endpoint=False)
    v_E_list = np.atleast_1d(earth_galactic_speed_km_s(days_array, v_0=v_0))
    total_rate = np.zeros_like(np.asarray(E_R_keV, dtype=float))

    for v_E in v_E_list:
        iso_rate = np.zeros_like(total_rate)
        for A_num, A_amu, frac in XENON_ISOTOPES:
            iso_rate += frac * differential_rate_per_tonne_yr_kev(
                E_R_keV,
                A_num=A_num,
                A_amu=A_amu,
                Z=54,
                v_E_km_s=float(v_E),
                v_0=v_0,
                v_esc=v_esc,
                rho_DM_GeV_cm3=rho_DM_GeV_cm3,
                M_DM=M_DM,
                delta_keV=delta_keV,
                sin2_tw=sin2_tw,
                nr_efficiency=nr_efficiency,
                shell_model_floor=shell_model_floor,
            )
        total_rate += iso_rate / len(v_E_list)

    return total_rate


def evolve_y5_rge_to_planck(y5_init, mu_start=2070.0, mu_end=M_PL_GEV):
    """
    Integrates the 1-loop singlet-pseudoscalar Yukawa RGE (Sec. 4.4):
      16 * pi^2 * d(y_5)/d(ln mu) = y_5 * [11 * y_5^2 - (9/2) * g_2^2 - (3/2) * g_Y^2]
    across Table 1's piecewise electroweak thresholds up to M_P (detecting any sub-Planckian Landau pole).
    """
    a2_mz_inv = ALPHA_EM_MZ_INV * SIN2_THETA_W_MZ
    ay_mz_inv = ALPHA_EM_MZ_INV * (1.0 - SIN2_THETA_W_MZ)

    def inv_alphas_ew(mu):
        a2 = a2_mz_inv - (-23.0 / 6.0) / (2.0 * np.pi) * np.log(min(mu, M_T_GEV) / M_Z_GEV)
        ay = ay_mz_inv - (+103.0 / 18.0) / (2.0 * np.pi) * np.log(min(mu, M_T_GEV) / M_Z_GEV)
        if mu > M_T_GEV:
            u1 = min(mu, M_DM_GEV)
            a2 -= (-19.0 / 6.0) / (2.0 * np.pi) * np.log(u1 / M_T_GEV)
            ay -= (+41.0 / 6.0) / (2.0 * np.pi) * np.log(u1 / M_T_GEV)
        if mu > M_DM_GEV:
            u2 = min(mu, M_PHI_2HDM_GEV)
            a2 -= (-11.0 / 6.0) / (2.0 * np.pi) * np.log(u2 / M_DM_GEV)
            ay -= (+49.0 / 6.0) / (2.0 * np.pi) * np.log(u2 / M_DM_GEV)
        if mu > M_PHI_2HDM_GEV:
            a2 -= (-5.0 / 3.0) / (2.0 * np.pi) * np.log(mu / M_PHI_2HDM_GEV)
            ay -= (+25.0 / 3.0) / (2.0 * np.pi) * np.log(mu / M_PHI_2HDM_GEV)
        return a2, ay

    def ode(t, y):
        mu = np.exp(t)
        a2_inv, ay_inv = inv_alphas_ew(mu)
        g2_sq = 4.0 * np.pi / a2_inv
        gy_sq = 4.0 * np.pi / ay_inv
        return [(y[0] / (16.0 * (np.pi**2))) * (11.0 * (y[0] ** 2) - 4.5 * g2_sq - 1.5 * gy_sq)]

    def landau_pole(t, y):
        return y[0] - 4.0 * np.pi

    landau_pole.terminal = True
    sol = solve_ivp(ode, (np.log(mu_start), np.log(mu_end)), [y5_init], events=landau_pole, rtol=1e-9, atol=1e-11)
    return float(np.exp(sol.t[-1])), float(sol.y[0, -1]), int(sol.status)


def portal_2hdm_a_widths_and_sigmav(
    zeta_u,
    sin_theta_a,
    m_a0_gev=2070.0,
    y5_portal=0.42,
    m_t_eff_gev=M_T_GEV,
    M_DM=M_DM_GEV,
    delta_keV=DELTA_BENCH_KEV,
    x_freeze=25.0,
    use_relativistic_bessel=True,
):
    """
    Computes Gamma(a -> DM DM_bar) [split & degenerate] and the Gondolo-Gelmini thermally
    averaged 1S0 s-wave co-annihilation cross section <sigma_eff v> [cm^3/s] at x_f = M_DM / T_f
    including 1 / N_deg = 1 / 4 Griest-Seckel dilution across (Psi_1, Psi_2, eta_A^+, eta_B^-)
    within the Planck-perturbative window y_5(2 TeV) in [0.38, 0.44], zeta_u in [0.50, 0.75]
    (Secs. 4.4 & 6.7.4). Supports both exact relativistic Bessel K_1/K_2 and NR Maxwell-Boltzmann kernels.
    """
    cos_theta_a = np.sqrt(1.0 - sin_theta_a**2)
    g_dm_sq = (y5_portal * cos_theta_a) ** 2
    g_top = zeta_u * sin_theta_a * (m_t_eff_gev / V_EW_GEV)

    dm_masses = [
        M_DM,
        M_DM + delta_keV * 1.0e-6,
        M_DM + DELTA_M_EW_GEV,
        M_DM + DELTA_M_EW_GEV,
    ]
    gamma_dm_split = sum(
        (g_dm_sq / (8.0 * np.pi)) * m_a0_gev * np.sqrt(1.0 - 4.0 * (m_i**2) / (m_a0_gev**2))
        for m_i in dm_masses
    )
    gamma_dm_deg = 4.0 * (g_dm_sq / (8.0 * np.pi)) * m_a0_gev * np.sqrt(
        1.0 - 4.0 * (M_DM**2) / (m_a0_gev**2)
    )
    gamma_tt = 3.0 * (g_top**2 / (8.0 * np.pi)) * m_a0_gev * np.sqrt(
        1.0 - 4.0 * (M_T_GEV**2) / (m_a0_gev**2)
    )
    gamma_tot = gamma_dm_split + gamma_tt
    k2_scaled = kve(2, x_freeze)

    def gg_integrand(u):
        s = 4.0 * (M_DM**2) * (1.0 + u)
        beta_t = np.sqrt(1.0 - 4.0 * (M_T_GEV**2) / s)
        num = (3.0 * s / (8.0 * np.pi)) * beta_t * g_dm_sq * (g_top**2)
        den = (s - m_a0_gev**2) ** 2 + (m_a0_gev * gamma_tot) ** 2
        sig_v_mol = 0.25 * (num / den)  # 4 diagonal channels / 16 co-annihilating pairs
        if use_relativistic_bessel:
            beta_dm = np.sqrt(u / (1.0 + u))
            sigma_s = sig_v_mol / (2.0 * beta_dm)
            z = 2.0 * x_freeze * np.sqrt(1.0 + u)
            weight = (4.0 * x_freeze / (k2_scaled**2)) * u * np.sqrt(1.0 + u) * kve(1, z) * np.exp(
                2.0 * x_freeze - z
            )
            return sigma_s * weight
        boltz = (2.0 / np.sqrt(np.pi)) * (x_freeze**1.5) * np.sqrt(u) * np.exp(-x_freeze * u)
        return sig_v_mol * boltz

    sv_gev2, _ = quad(gg_integrand, 1.0e-12, 2.5, limit=200)
    return gamma_dm_split, gamma_dm_deg, sv_gev2 * GEV2_TO_CM3_S


# --- 3. MAIN AUDIT EXECUTION & PLOTTING ---

def run_dm_direct_detection_audit():
    print("=" * 88)
    print("VACUUM ELASTODYNAMICS (v6.8): ASYMMETRIC DIRAC DARK MATTER SUITE (SECS. 6.6-6.7.4)")
    print("=" * 88)

    # 1. Symmetric-Phase Cosserat Mass M_0, UV-Analytic chi_S Singlet Portal & Halo Gates
    p_h_basis = 0.5 * np.ones((2, 2))
    m_mat = M_DM_GEV * np.eye(2) + (DELTA_BENCH_KEV * 1.0e-6) * p_h_basis
    eigvals = np.sort(np.linalg.eigvalsh(m_mat))
    m_psi1_gev, m_psi2_gev = eigvals[0], eigvals[1]
    split_eig_kev = (m_psi2_gev - m_psi1_gev) * 1.0e6
    unitarity_ceil_gev = 4.0 * np.pi * LAMBDA_EFF_BENCH_GEV

    v_self_kms = np.sqrt(8.0 * (DELTA_BENCH_KEV * 1.0e-6) / M_DM_GEV) * C_KM_S
    mu_dm_self_gev = 0.5 * M_DM_GEV
    sigma_self_over_m_cm2_g = (
        ((G_F**2) * (mu_dm_self_gev**2) / np.pi) * (HBAR_C_GEV_CM**2) / (M_DM_GEV * GEV_TO_GRAM)
    )
    mu_12_gev_inv = 4.0e-7
    tau_gamma_s = HBAR_GEV_S / ((mu_12_gev_inv**2) * ((DELTA_BENCH_KEV * 1.0e-6) ** 3) / np.pi)

    print("[1. Symmetric-Phase Cosserat Mass, UV-Analytic chi_S Portal & Halo Gates]")
    print(f"    Multiple-Point Higgs Pole (M_H): {M_H_POLE_GEV:.2f} GeV (Sec. 4.4, Eqs. 48-49; coupled 2HDM+DM RG)")
    print(
        f"    Symmetric-Phase M_0 (v = 0):     {M_DM_GEV:.1f} GeV [8 * {MU_COSS_BENCH_GEV:.1f} GeV; bracket "
        f"{M_0_MIN_GEV/1e3:.2f}-{M_0_MAX_GEV/1e3:.2f} TeV, dM_0/dv === 0] (Eq. 57)"
    )
    print(
        f"    UV-Analytic chi_S Portal Scale:  Lambda_eff = {LAMBDA_EFF_BENCH_GEV:.3e} GeV "
        f"(bracket [{LAMBDA_EFF_MIN_GEV:.3e}, {LAMBDA_EFF_BENCH_GEV:.3e}] GeV; 4*pi*Lambda = {unitarity_ceil_gev:.2e} GeV)"
    )
    print(
        f"    Rank-1 Longitudinal Splitting:   delta = v^2 / Lambda_eff = {split_eig_kev:.2f} keV "
        f"(bracket [{DELTA_BENCH_KEV:.1f}, {DELTA_MAX_KEV:.1f}] keV; y_h11^tree = y_h12^tree === 0) (Eqs. 58, 182)"
    )
    print(
        f"    Standalone E8 BPS Core Action:   S_top = 16*pi (M_P_bar * e^-16pi = {E8_INSTANTON_SCALE_KEV:.2f} keV, App. L.5 Eq. 188)"
    )
    print(f"    Dirac Z^0 Single-Neutron sigma0: {SIGMA_N0_CM2:.3e} cm^2 (Sec. 6.7.4 Eq. 62 & App. B Eq. 140: 7.43e-39 cm^2)")
    print(f"    Self-Scattering Gate (Eq. 11):   v_rel >= {v_self_kms:.1f} km/s | sigma/M = {sigma_self_over_m_cm2_g:.2e} cm^2/g")
    print(f"    Excited Decay (Psi2->Psi1+gam):  tau_gamma = {tau_gamma_s:.2f} s => v*tau ~ {500.0*tau_gamma_s:.0f} km >> 1.5 m TPC")
    print("-" * 88)

    # 2. Nuclear Form-Factor, M_0 Bracket Stability & [270, 450] keV Sideband Geometry
    A_xe_amu_mean = sum(m_amu * ab for _, m_amu, ab in XENON_ISOTOPES)
    A_xe_num_mean = sum(A_num * ab for A_num, _, ab in XENON_ISOTOPES)
    A_xe_paper_ref = 131.3
    M_xe_mean = nuclear_mass_gev(A_xe_amu_mean, 54)
    mu_xe = (M_DM_GEV * M_xe_mean) / (M_DM_GEV + M_xe_mean)
    mu_xe_min = (M_0_MIN_GEV * M_xe_mean) / (M_0_MIN_GEV + M_xe_mean)
    mu_xe_max = (M_0_MAX_GEV * M_xe_mean) / (M_0_MAX_GEV + M_xe_mean)

    QW2_mZ = weak_nuclear_charge_sq(54, A_xe_paper_ref - 54, SIN2_THETA_W_MZ)
    QW2_lowQ = weak_nuclear_charge_sq(54, A_xe_paper_ref - 54, SIN2_THETA_W_LOWQ)
    QW2_131_mZ = weak_nuclear_charge_sq(54, 131 - 54, SIN2_THETA_W_MZ)
    QW2_131_lowQ = weak_nuclear_charge_sq(54, 131 - 54, SIN2_THETA_W_LOWQ)
    F2_248 = float(helm_form_factor_sq(248.0, A_xe_paper_ref, M_xe_mean))
    F2_350 = float(helm_form_factor_sq(350.0, A_xe_paper_ref, M_xe_mean))

    vmin_248 = float(vmin_inelastic_km_s(248.0, M_xe_mean, M_DM=M_DM_GEV))
    vmin_248_m0_min = float(vmin_inelastic_km_s(248.0, M_xe_mean, M_DM=M_0_MIN_GEV))
    vmin_248_m0_max = float(vmin_inelastic_km_s(248.0, M_xe_mean, M_DM=M_0_MAX_GEV))
    dvmin_pct_low = (vmin_248_m0_max / vmin_248 - 1.0) * 100.0
    dvmin_pct_high = (vmin_248_m0_min / vmin_248 - 1.0) * 100.0

    ER_opt_keV = (mu_xe / M_xe_mean) * DELTA_BENCH_KEV
    vmin_opt_kms = float(vmin_inelastic_km_s(ER_opt_keV, M_xe_mean))

    c_xe = 1.23 * (A_xe_paper_ref ** (1.0 / 3.0)) - 0.60
    R1_xe = np.sqrt(c_xe**2 + (7.0 / 3.0) * (np.pi**2) * (0.52**2) - 5.0 * (0.90**2))
    q_248_fm_inv = (np.sqrt(2.0 * M_xe_mean * 248.0e-6) * 1.0e3) / HBAR_C_MEV_FM
    q_node2_GeV = (7.7252518 / R1_xe) * HBAR_C_MEV_FM * 1.0e-3
    ER_node2_keV = ((q_node2_GeV**2) / (2.0 * M_xe_mean)) * 1.0e6

    print("[2. Xenon Form-Factor Pinch, M_0 Bracket Stability & [270, 450] keV Sideband]")
    print(f"    Natural Xe (<m>={A_xe_amu_mean:.3f} u, <A>={A_xe_num_mean:.2f}): M_Xe = {M_xe_mean:.2f} GeV, mu_Xe = {mu_xe:.2f} GeV")
    print(
        f"    M_0 in [0.85, 1.30] TeV Check:   mu_Xe in [{mu_xe_min:.1f}, {mu_xe_max:.1f}] GeV | "
        f"Delta v_min(248) in [{dvmin_pct_low:+.2f}%, {dvmin_pct_high:+.2f}%] (< +-1.1%, Sec. 6.6)"
    )
    print(f"    Helm Radius R_1 (A=131.3):       {R1_xe:.3f} fm (q*R_1 at 248 keV = {q_248_fm_inv * R1_xe:.3f})")
    print(f"    F_Helm^2(248 keV):               {F2_248:.3e} (Paper: 1.58e-4)")
    print(
        f"    Coherent Product Q_W^2 * F^2:    {QW2_mZ * F2_248:.3f} - {QW2_lowQ * F2_248:.3f} "
        f"(N=77 131Xe * 1.58e-4: {QW2_131_mZ * 1.58e-4:.2f} - {QW2_131_lowQ * 1.58e-4:.2f})"
    )
    print(f"    2nd Helm Diffraction Zero:       E_R = {ER_node2_keV:.1f} keV (Paper: 278.5 keV)")
    print(f"    Required v_min(248 keV):         {vmin_248:.1f} km/s (Eq. 64; Paper: ~777 km/s)")
    print(f"    Global Kinematic Optimum:        E_R,opt = {ER_opt_keV:.1f} keV, min(v_min) = {vmin_opt_kms:.1f} km/s")
    print(f"    3rd Helm Lobe Rebound (350 keV): F_Helm^2(350 keV) = {F2_350:.2e} (Paper: 1.73e-4)")
    print("-" * 88)

    # 3. Gaia DR3 Escape-Speed Integration (2.84 t-yr): Annual Avg, 280-Day LZ Calendar & Static June Peak
    ER_calc = np.linspace(50.0, 550.0, 2501)
    dE = ER_calc[1] - ER_calc[0]
    lz_exposure_tyr = 2.84
    sigma_bins = 23.0 / dE

    # Full-year 73-point uniform annual average
    dR_low_full = xenon_natural_differential_rate(
        ER_calc, v_0=238.0, v_esc=526.8, rho_DM_GeV_cm3=0.30,
        sin2_tw=SIN2_THETA_W_MZ, nr_efficiency=0.82, shell_model_floor=0.0,
    )
    dR_high_full = xenon_natural_differential_rate(
        ER_calc, v_0=238.0, v_esc=530.0, rho_DM_GeV_cm3=0.40,
        sin2_tw=SIN2_THETA_W_LOWQ, nr_efficiency=0.85, shell_model_floor=0.0,
    )
    dR_low_sm_full = gaussian_filter1d(dR_low_full, sigma=sigma_bins, mode="constant", cval=0.0)
    dR_high_sm_full = gaussian_filter1d(dR_high_full, sigma=sigma_bins, mode="constant", cval=0.0)

    # LUX-ZEPLIN 280-live-day multi-season calendar (60d WS2022 Dec 23-May 11 + 220d WS2024 Mar 27-Apr 1)
    days_lz_280 = np.concatenate([
        np.linspace(-8.0, 131.0, 60) % 365.25,
        np.linspace(86.0, 86.0 + 371.0, 220) % 365.25,
    ])
    dR_lz280_lo = xenon_natural_differential_rate(
        ER_calc, v_0=238.0, v_esc=526.8, rho_DM_GeV_cm3=0.30,
        sin2_tw=SIN2_THETA_W_MZ, nr_efficiency=0.82, days_array=days_lz_280,
    )
    dR_lz280_hi = xenon_natural_differential_rate(
        ER_calc, v_0=238.0, v_esc=530.0, rho_DM_GeV_cm3=0.40,
        sin2_tw=SIN2_THETA_W_LOWQ, nr_efficiency=0.85, days_array=days_lz_280,
    )

    # Static June peak Earth-velocity ceiling (day = 152.9, v_E = 266.5 km/s)
    days_june_peak = np.array([152.9])
    dR_june_lo = xenon_natural_differential_rate(
        ER_calc, v_0=238.0, v_esc=526.8, rho_DM_GeV_cm3=0.30,
        sin2_tw=SIN2_THETA_W_MZ, nr_efficiency=0.82, days_array=days_june_peak,
    )
    dR_june_hi = xenon_natural_differential_rate(
        ER_calc, v_0=238.0, v_esc=530.0, rho_DM_GeV_cm3=0.40,
        sin2_tw=SIN2_THETA_W_LOWQ, nr_efficiency=0.85, days_array=days_june_peak,
    )

    # Separate true E_R <= 270 keV vs. 3rd-lobe resolution feed-down (E_R > 270 keV) into smeared ROI
    dR_high_true_le270_sm = gaussian_filter1d(
        np.where(ER_calc <= 270.0, dR_high_full, 0.0), sigma=sigma_bins, mode="constant", cval=0.0
    )
    dR_high_feed_gt270_sm = gaussian_filter1d(
        np.where(ER_calc > 270.0, dR_high_full, 0.0), sigma=sigma_bins, mode="constant", cval=0.0
    )

    mask_plot = (ER_calc >= 150.0) & (ER_calc <= 450.0)
    ER_grid = ER_calc[mask_plot]
    dR_low, dR_high = dR_low_full[mask_plot], dR_high_full[mask_plot]
    dR_low_smeared, dR_high_smeared = dR_low_sm_full[mask_plot], dR_high_sm_full[mask_plot]

    mask_roi = (ER_grid >= 175.0) & (ER_grid <= 270.0)
    mask_roi_full = (ER_calc >= 175.0) & (ER_calc <= 270.0)
    mask_sideband = (ER_grid >= 270.0) & (ER_grid <= 450.0)
    mask_sideband_full = (ER_calc >= 270.0) & (ER_calc <= 450.0)
    mask_full_le270 = ER_calc <= 270.0

    N_roi_low = lz_exposure_tyr * trapezoid(dR_low_smeared[mask_roi], ER_grid[mask_roi])
    N_roi_high = lz_exposure_tyr * trapezoid(dR_high_smeared[mask_roi], ER_grid[mask_roi])
    N_roi_unsm_low = lz_exposure_tyr * trapezoid(dR_low[mask_roi], ER_grid[mask_roi])
    N_roi_unsm_high = lz_exposure_tyr * trapezoid(dR_high[mask_roi], ER_grid[mask_roi])
    N_lz280_lo = lz_exposure_tyr * trapezoid(
        gaussian_filter1d(dR_lz280_lo, sigma=sigma_bins, mode="constant", cval=0.0)[mask_roi_full],
        ER_calc[mask_roi_full],
    )
    N_lz280_hi = lz_exposure_tyr * trapezoid(
        gaussian_filter1d(dR_lz280_hi, sigma=sigma_bins, mode="constant", cval=0.0)[mask_roi_full],
        ER_calc[mask_roi_full],
    )
    N_june_lo = lz_exposure_tyr * trapezoid(
        gaussian_filter1d(dR_june_lo, sigma=sigma_bins, mode="constant", cval=0.0)[mask_roi_full],
        ER_calc[mask_roi_full],
    )
    N_june_hi = lz_exposure_tyr * trapezoid(
        gaussian_filter1d(dR_june_hi, sigma=sigma_bins, mode="constant", cval=0.0)[mask_roi_full],
        ER_calc[mask_roi_full],
    )
    N_high_true_le270 = lz_exposure_tyr * trapezoid(dR_high_true_le270_sm[mask_roi_full], ER_calc[mask_roi_full])
    N_high_feed_gt270 = lz_exposure_tyr * trapezoid(dR_high_feed_gt270_sm[mask_roi_full], ER_calc[mask_roi_full])
    N_le270_low = lz_exposure_tyr * trapezoid(dR_low_sm_full[mask_full_le270], ER_calc[mask_full_le270])
    N_le270_high = lz_exposure_tyr * trapezoid(dR_high_sm_full[mask_full_le270], ER_calc[mask_full_le270])

    sb_ratio_hi = trapezoid(dR_high[mask_sideband], ER_grid[mask_sideband]) / trapezoid(dR_high[mask_roi], ER_grid[mask_roi])
    sb_ratio_lo = trapezoid(dR_low[mask_sideband], ER_grid[mask_sideband]) / trapezoid(dR_low[mask_roi], ER_grid[mask_roi])

    # Winter ROI shutoff duration across mean 131.3Xe (E_R <= 270 keV vs. global all-E_R optimum 321.0 keV)
    days_fine = np.linspace(0.0, 365.25, 7305, endpoint=False)
    v_E_fine = earth_galactic_speed_km_s(days_fine, v_0=238.0)
    vmin_270_mean = float(vmin_inelastic_km_s(270.0, M_xe_mean))
    shutoff_roi_530_mo = float(np.mean((530.0 + v_E_fine) < vmin_270_mean) * 12.0)
    shutoff_roi_527_mo = float(np.mean((526.8 + v_E_fine) < vmin_270_mean) * 12.0)
    shutoff_glob_530_mo = float(np.mean((530.0 + v_E_fine) < vmin_opt_kms) * 12.0)
    shutoff_glob_527_mo = float(np.mean((526.8 + v_E_fine) < vmin_opt_kms) * 12.0)

    # Tree-level chi_S portal upper-window benchmark (delta = 378.0 keV at SHM v_esc = 550-555 km/s, Sec. 6.7.4)
    dR_378_lo = xenon_natural_differential_rate(
        ER_calc, v_0=238.0, v_esc=550.0, rho_DM_GeV_cm3=0.35,
        delta_keV=DELTA_MAX_KEV, sin2_tw=SIN2_THETA_W_MZ, nr_efficiency=0.82,
    )
    dR_378_hi = xenon_natural_differential_rate(
        ER_calc, v_0=238.0, v_esc=555.0, rho_DM_GeV_cm3=0.40,
        delta_keV=DELTA_MAX_KEV, sin2_tw=SIN2_THETA_W_LOWQ, nr_efficiency=0.85,
    )
    N_roi_378_lo = lz_exposure_tyr * trapezoid(
        gaussian_filter1d(dR_378_lo, sigma=sigma_bins, mode="constant", cval=0.0)[mask_roi_full],
        ER_calc[mask_roi_full],
    )
    N_roi_378_hi = lz_exposure_tyr * trapezoid(
        gaussian_filter1d(dR_378_hi, sigma=sigma_bins, mode="constant", cval=0.0)[mask_roi_full],
        ER_calc[mask_roi_full],
    )
    sb_ratio_378_550 = (
        trapezoid(dR_378_lo[mask_sideband_full], ER_calc[mask_sideband_full])
        / trapezoid(dR_378_lo[mask_roi_full], ER_calc[mask_roi_full])
    )
    ER_opt_378 = (mu_xe / M_xe_mean) * DELTA_MAX_KEV

    days_yr = np.linspace(0.0, 365.25, 73, endpoint=False)
    v_E_yr = earth_galactic_speed_km_s(days_yr, v_0=238.0)
    v_E_june16 = earth_galactic_speed_km_s(167.0, v_0=238.0)

    print("[3. LUX-ZEPLIN Gaia DR3 ROI (E_R in [175, 270] keV), Annual Modulation & Sideband (2.84 t-yr)]")
    print(f"    Gaia DR3 Lab v_max Band (530):   {530.0 + np.min(v_E_yr):.1f} - {530.0 + np.max(v_E_yr):.1f} km/s (June 16: {530.0 + v_E_june16:.1f} km/s)")
    print(
        f"    365-Day Annual-Avg ROI Yield:    {N_roi_low:.2f} - {N_roi_high:.2f} convolved "
        f"(unsmeared: {N_roi_unsm_low:.2f} - {N_roi_unsm_high:.2f}; E_R<=270 tail: {N_le270_low:.2f} - {N_le270_high:.2f})"
    )
    print(
        f"    LZ 280-Day Calendar vs. June:    LZ-280d = {N_lz280_lo:.2f} - {N_lz280_hi:.2f} events | "
        f"Static June Peak = {N_june_lo:.2f} - {N_june_hi:.2f} (Avg/June = {N_roi_low/N_june_lo:.2f}-{N_roi_high/N_june_hi:.2f})"
    )
    print(
        f"    Winter Shutoff (131.3Xe, 530..526.8): ROI [175,270] = {shutoff_roi_530_mo:.1f} - {shutoff_roi_527_mo:.1f} mo "
        f"(Global all-E_R: {shutoff_glob_530_mo:.1f} - {shutoff_glob_527_mo:.1f} mo)"
    )
    print(
        f"    Upper-Band S1_c=600 phd Split:   {N_high_true_le270:.2f} from true E_R<=270 keV + "
        f"{N_high_feed_gt270:.2f} feed-down from 3rd lobe (Rodd et al. 2026)"
    )
    print(f"    Unattenuated [270,450] Sideband: {sb_ratio_hi:.2f}x - {sb_ratio_lo:.2f}x WIMP-ROI raw rate (Paper Sec. 6.7.4: >= 3x)")
    print(
        f"    Upper Portal Split (378 keV):    N_ROI(v_esc=550-555, annual avg) = {N_roi_378_lo:.2f}-{N_roi_378_hi:.2f} events | "
        f"E_R,opt = {ER_opt_378:.1f} keV | Sideband(550) = {sb_ratio_378_550:.1f}x"
    )
    print("-" * 88)

    # 4. Binary Falsification Test: Liquid Argon (40Ar, DarkSide-20k, 200 tonne-yr)
    A_ar_num, A_ar_amu, Z_ar = 40, 39.962383, 18
    M_ar = nuclear_mass_gev(A_ar_amu, Z_ar)
    mu_ar = (M_DM_GEV * M_ar) / (M_DM_GEV + M_ar)
    v_max_bench = 806.0
    E_cm_max_xe_keV = 0.5 * mu_xe * ((v_max_bench / C_KM_S) ** 2) * 1.0e6
    E_cm_max_ar_keV = 0.5 * mu_ar * ((v_max_bench / C_KM_S) ** 2) * 1.0e6
    E_cm_max_ar_inf_m0_keV = 0.5 * 37.2 * ((v_max_bench / C_KM_S) ** 2) * 1.0e6
    v_thresh_ar_km_s = C_KM_S * np.sqrt((2.0 * DELTA_BENCH_KEV * 1.0e-6) / mu_ar)

    ER_ar_grid = np.linspace(1.0, 500.0, 1000)
    dR_argon_peak = differential_rate_per_tonne_yr_kev(
        ER_ar_grid, A_ar_num, A_ar_amu, Z_ar, v_E_km_s=float(np.max(v_E_yr)),
        v_0=238.0, v_esc=555.0, rho_DM_GeV_cm3=0.40, M_DM=M_0_MAX_GEV,
    )
    N_darkside_200tyr = 200.0 * trapezoid(dR_argon_peak, ER_ar_grid)

    print("[4. Binary Target-Mass Falsification Test: Liquid Argon (DarkSide-20k)]")
    print(f"    Xenon Max E_CM (at 806 km/s):    {E_cm_max_xe_keV:.1f} keV > {DELTA_BENCH_KEV:.1f} keV (OPEN)")
    print(
        f"    Argon Max E_CM (at 806 km/s):    {E_cm_max_ar_keV:.1f} keV (all-M_0 ceiling: < {E_cm_max_ar_inf_m0_keV:.1f} keV << {DELTA_BENCH_KEV:.1f} keV, CLOSED)"
    )
    print(f"    Argon Velocity Threshold:        {v_thresh_ar_km_s:.1f} km/s >> v_max,lab (Paper: 1343 km/s)")
    print(f"    DarkSide-20k Yield (200 t-yr):   {N_darkside_200tyr:.6f} events (Kinematic Cutoff Across All M_0)")
    print("-" * 88)

    # 5. Planck-Perturbative 2HDM+a Depletion (Secs. 4.4 & 6.7.4) & IceCube Solar-Capture Safeguard
    _, y5_at_mp, st_42 = evolve_y5_rge_to_planck(0.42)
    mu_landau_115, _, st_115 = evolve_y5_rge_to_planck(1.15)
    assert st_42 == 0 and y5_at_mp < np.sqrt(4.0 * np.pi), "y_5 = 0.42 failed Planck perturbativity!"
    assert st_115 == 1, "Legacy y_5 = 1.15 expected to trigger sub-Planckian Landau pole!"

    gam_lo, _, _ = portal_2hdm_a_widths_and_sigmav(zeta_u=0.7143, sin_theta_a=0.42, y5_portal=0.40)
    gam_hi, _, _ = portal_2hdm_a_widths_and_sigmav(zeta_u=0.70, sin_theta_a=0.30, y5_portal=0.42)
    _, _, sv_bessel_lo = portal_2hdm_a_widths_and_sigmav(
        zeta_u=0.70, sin_theta_a=0.30, y5_portal=0.40, use_relativistic_bessel=True
    )
    _, _, sv_bessel_hi = portal_2hdm_a_widths_and_sigmav(
        zeta_u=0.75, sin_theta_a=0.40, y5_portal=0.44, use_relativistic_bessel=True
    )
    _, _, sv_nrmb_hi = portal_2hdm_a_widths_and_sigmav(
        zeta_u=0.75, sin_theta_a=0.40, y5_portal=0.44, use_relativistic_bessel=False
    )
    sv_therm = 4.25e-26  # canonical 1 TeV asymmetric/Dirac thermal relic benchmark [cm^3 / s]

    M_fe = nuclear_mass_gev(55.934937, 26)
    mu_fe = (M_DM_GEV * M_fe) / (M_DM_GEV + M_fe)
    v_thresh_fe_km_s = C_KM_S * np.sqrt((2.0 * DELTA_BENCH_KEV * 1.0e-6) / mu_fe)

    print("[5. Planck-Perturbative 2HDM+a Depletion & IceCube Solar-Capture Safety (Secs. 4.4 & 6.7.4)]")
    print(
        f"    1-Loop y_5 Perturbativity Gate:  y_5(2.07 TeV) = 0.42 -> y_5(M_P) = {y5_at_mp:.3f} < sqrt(4*pi) "
        f"(vs. legacy y_5=1.15 Landau pole at {mu_landau_115:.2e} GeV)"
    )
    print(
        f"    2HDM+a Width (m_a = 2.07 TeV):   Gamma(a -> DM DM_bar) = {gam_lo:.2f} - {gam_hi:.2f} GeV "
        f"across y_5 in [0.40, 0.42], sin(theta_a) in [0.30, 0.42] (Paper: 10.8 - 13.2 GeV)"
    )
    print(
        f"    Bessel Gondolo-Gelmini <sigma v>: {sv_bessel_lo:.2e} - {sv_bessel_hi:.2e} cm^3/s [NR-MB ceiling: {sv_nrmb_hi:.2e}] "
        f"({sv_bessel_lo/sv_therm:.0f}x-{sv_nrmb_hi/sv_therm:.0f}x thermal => n_bar/n << 10^-11)"
    )
    print(f"    Solar 56Fe Capture Threshold:    {v_thresh_fe_km_s:.1f} km/s (< v_esc,solar_core ~ 1385 km/s)")
    print("    Discrete Z_4^vac & P_M = -1:     m_Maj === 0, n_Psi1_bar/n_Psi1 << 10^-11 => Solar <sigma*v> = 0")
    print("=" * 88)

    # --- 6. TWO-PANEL PUBLICATION FIGURE (INCLUDES [270, 450] keV 3RD HELM LOBE SIDEBAND) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    # Panel (a): Kinematic Threshold Map v_min(E_R) for Xenon, Iron, and Argon
    ER_kin = np.linspace(40.0, 450.0, 600)
    ax1.plot(ER_kin, vmin_inelastic_km_s(ER_kin, M_xe_mean), "navy", lw=2.3,
             label=r"Liquid Xenon (${}^{131}\mathrm{Xe}$, $\mu_{\mathrm{Xe}} = 109.0\ \mathrm{GeV}$)")
    ax1.plot(ER_kin, vmin_inelastic_km_s(ER_kin, M_fe), "darkorange", ls="-.", lw=1.9,
             label=r"Solar Iron (${}^{56}\mathrm{Fe}$, $\mu_{\mathrm{Fe}} = 49.4\ \mathrm{GeV}$)")
    ax1.plot(ER_kin, vmin_inelastic_km_s(ER_kin, M_ar), "crimson", ls="--", lw=2.2,
             label=r"Liquid Argon (${}^{40}\mathrm{Ar}$, $\mu_{\mathrm{Ar}} = 35.9\ \mathrm{GeV}$)")

    vmax_lo = 526.8 + float(np.min(v_E_yr))
    vmax_hi = 530.0 + float(np.max(v_E_yr))
    ax1.axhspan(vmax_lo, vmax_hi, color="gold", alpha=0.35,
                label=rf"Gaia DR3 Lab $v_{{\max}}(t)$ Band ({vmax_lo:.0f}-{vmax_hi:.0f} km/s)")
    ax1.axvline(ER_node2_keV, color="slategray", ls=":", lw=1.6,
                label=rf"Xe 2nd Helm Zero (${ER_node2_keV:.1f}\ \mathrm{{keV}}$)")

    ax1.set_title(r"(a) Endothermic Kinematic Gate ($\delta = v^2/\Lambda_{\mathrm{eff}} = 360.2\ \mathrm{keV}$)", fontsize=11.6, fontweight="bold")
    ax1.set_xlabel(r"Nuclear Recoil Energy $E_R$ [keV]", fontsize=11)
    ax1.set_ylabel(r"Minimum Dark-Matter Speed $v_{\min}(E_R)$ [km/s]", fontsize=11)
    ax1.set_xlim(40.0, 450.0)
    ax1.set_ylim(720.0, 1650.0)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.4, framealpha=0.93)

    # Panel (b): LUX-ZEPLIN 2.84 tonne-yr Annual-Averaged Spectrum Across ROI [175, 270] & Sideband [270, 450]
    dN_raw_mid = lz_exposure_tyr * 0.5 * (dR_low + dR_high)
    dN_low_sm = lz_exposure_tyr * dR_low_smeared
    dN_high_sm = lz_exposure_tyr * dR_high_smeared

    ax2.plot(ER_grid, dN_raw_mid, color="steelblue", ls="--", lw=1.6,
             label="Unsmeared Annual-Avg Xe Spectrum (2nd & 3rd Lobes)")
    ax2.fill_between(
        ER_grid, dN_low_sm, dN_high_sm, color="royalblue", alpha=0.28,
        label=rf"Gaia DR3 Annual-Avg ROI Band ($N_{{\mathrm{{ROI}}}} = {N_roi_low:.2f}-{N_roi_high:.2f}$ events)",
    )
    ax2.plot(ER_grid, 0.5 * (dN_low_sm + dN_high_sm), color="navy", lw=2.2,
             label=r"VED Mean Reconstructed Spectrum ($\sigma_{E_R} = 23\ \mathrm{keV}$)")
    ax2.plot(ER_grid, np.zeros_like(ER_grid), color="crimson", lw=2.0,
             label="Liquid Argon Prediction (0.000 events, All Windows)")

    ax2.axvline(248.0, color="darkgreen", lw=2.0, label=r"Observed Event $\mathrm{LZ230616}$ ($248 \pm 23\ \mathrm{keV}$)")
    ax2.axvspan(248.0 - 23.0, 248.0 + 23.0, color="limegreen", alpha=0.13)
    ax2.axvline(270.0, color="darkorchid", ls=":", lw=1.8, label=r"LZ WIMP-ROI Cutoff ($S1_c = 600\ \mathrm{phd} \approx 270\ \mathrm{keV}$)")
    ax2.axvspan(270.0, 450.0, color="plum", alpha=0.10)

    ax2.set_title(r"(b) LUX-ZEPLIN $2.84\ \mathrm{t\cdot yr}$ ROI & High-Energy Sideband", fontsize=11.6, fontweight="bold")
    ax2.set_xlabel(r"Nuclear Recoil Energy $E_R$ [keV]", fontsize=11)
    ax2.set_ylabel(r"Expected Yield $dN/dE_R$ [events / keV in $2.84\ \mathrm{t\cdot yr}$]", fontsize=11)
    ax2.set_xlim(150.0, 450.0)
    ax2.set_ylim(-0.003, max(float(np.max(dN_raw_mid)), float(np.max(dN_high_sm))) * 1.22)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=7.9, framealpha=0.94)

    plt.tight_layout()
    for fname in ("Figure_DM_Xenon_vs_Argon.png", "Figure_DM_Xenon_vs_Argon.pdf"):
        plt.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved publication plot to 'Figure_DM_Xenon_vs_Argon.png' and 'Figure_DM_Xenon_vs_Argon.pdf'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_dm_direct_detection_audit()
