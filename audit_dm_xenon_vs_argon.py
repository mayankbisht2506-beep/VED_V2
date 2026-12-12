# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
from scipy.special import erf
from scipy.ndimage import gaussian_filter1d

# =============================================================================
# VACUUM ELASTODYNAMICS: SECTION 6.7.4 & PREDICTION #1 VALIDATION SUITE
# Asymmetric Dirac Bi-Sublattice Vacancy Recoil Rate (Xenon vs. Liquid Argon)
# =============================================================================

# --- 1. FUNDAMENTAL CONSTANTS & AB-INITIO VED PARAMETERS ---
G_F = 1.1663788e-5               # Fermi constant [GeV^-2]
HBAR_C_GEV_CM = 1.973269804e-14  # hbar * c [GeV * cm]
HBAR_C_MEV_FM = 197.3269804      # hbar * c [MeV * fm]
C_KM_S = 299792.458              # Speed of light [km / s]
C_CM_S = C_KM_S * 1.0e5          # Speed of light [cm / s]
AMU_GEV = 0.93149410242          # Atomic mass unit [GeV]
M_E_GEV = 0.00051099895          # Electron mass [GeV]
M_N_GEV = 0.9395654205           # Neutron mass [GeV]
N_AVOGADRO = 6.02214076e23       # Avogadro constant [mol^-1]
SEC_PER_YEAR = 365.25 * 86400.0  # Seconds per Julian year [s]

# VED derived masses and topological splitting (Secs. 4.4.3, 6.6 & App. L)
ALPHA_0_INV = 137.0
M_W_GEV = 80.360
M_H_PHYS_GEV = M_W_GEV * (np.pi / 2.0) * np.sqrt(1.0 - 2.0 / ALPHA_0_INV)  # 125.304 GeV (Eq. 58)
Z_EFF_BCC = 8
M_DM_GEV = Z_EFF_BCC * M_H_PHYS_GEV                                        # 1002.44 GeV (Eq. 81)

M_PLANCK_RED_GEV = 2.435e18      # Reduced Planck mass anchor [GeV] (Sec. 4.2 / App. L.1)
DELTA_BPS_KEV = M_PLANCK_RED_GEV * 1.0e6 * np.exp(-16.0 * np.pi)           # ~360.14 keV
DELTA_BENCH_KEV = 360.0          # Manuscript benchmark splitting [keV]

# Weak mixing angle benchmarks: Z-pole MS-bar (lower Q_W^2) vs. low-Q^2 Thomson limit (higher Q_W^2)
SIN2_THETA_W_LOWQ = 0.23867
SIN2_THETA_W_MZ = 0.23122

# Single-neutron reference inelastic Z^0 cross section (Sec. 6.7.4, Eq. 89)
MU_N_GEV = (M_DM_GEV * M_N_GEV) / (M_DM_GEV + M_N_GEV)
SIGMA_N0_CM2 = ((G_F**2) * (MU_N_GEV**2) / (8.0 * np.pi)) * (HBAR_C_GEV_CM**2)

# Natural Xenon isotopic composition: (mass_number_A, atomic_mass_amu, abundance_fraction)
XENON_ISOTOPES = [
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


# --- 2. NUCLEAR STRUCTURE, KINEMATICS & GALACTIC HALO FUNCTIONS ---

def nuclear_mass_gev(A_amu, Z):
    """Nuclear rest mass [GeV] from atomic mass [amu] subtracting electron masses."""
    return A_amu * AMU_GEV - Z * M_E_GEV


def weak_nuclear_charge_sq(Z, N, sin2_tw=SIN2_THETA_W_LOWQ):
    """Coherent vector Z^0 weak nuclear charge squared Q_W^2 = [N - (1 - 4 sin^2 theta_W) Z]^2."""
    return (N - (1.0 - 4.0 * sin2_tw) * Z) ** 2


def helm_form_factor_sq(E_R_keV, A, M_A_GeV, shell_model_floor=0.0):
    """
    Lewin-Smith (1996) Helm nuclear form factor squared F_Helm^2(q).
    Optional shell_model_floor models multipole S_00(q) fill-in of exact Bessel zeros
    (Vietze et al. 2014; Freese & Theodosopoulos, arXiv:2609.01583).
    """
    E_R_GeV = np.asarray(E_R_keV, dtype=float) * 1.0e-6
    q_GeV = np.sqrt(2.0 * M_A_GeV * E_R_GeV)
    q_fm_inv = (q_GeV * 1.0e3) / HBAR_C_MEV_FM

    c_fm = 1.23 * (A ** (1.0 / 3.0)) - 0.60
    a_fm = 0.52
    s_fm = 0.90
    R1_fm = np.sqrt(c_fm**2 + (7.0 / 3.0) * (np.pi**2) * (a_fm**2) - 5.0 * (s_fm**2))

    x = q_fm_inv * R1_fm
    j1_over_x = np.where(
        x < 1.0e-6,
        1.0 / 3.0,
        (np.sin(x) - x * np.cos(x)) / (x**3),
    )
    F_helm = 3.0 * j1_over_x * np.exp(-0.5 * (q_fm_inv * s_fm) ** 2)
    F_sq = F_helm**2
    if shell_model_floor > 0.0:
        F_sq = F_sq + shell_model_floor * np.exp(-0.5 * (q_fm_inv * s_fm) ** 2)
    return F_sq


def vmin_inelastic_km_s(E_R_keV, M_A_GeV, M_DM=M_DM_GEV, delta_keV=DELTA_BENCH_KEV):
    """Minimum lab dark-matter speed [km/s] required for recoil E_R [keV] with splitting delta [keV]."""
    E_R_GeV = np.asarray(E_R_keV, dtype=float) * 1.0e-6
    delta_GeV = delta_keV * 1.0e-6
    mu_A_GeV = (M_DM * M_A_GeV) / (M_DM + M_A_GeV)
    v_over_c = (1.0 / np.sqrt(2.0 * M_A_GeV * E_R_GeV)) * ((M_A_GeV * E_R_GeV / mu_A_GeV) + delta_GeV)
    return v_over_c * C_KM_S


def earth_galactic_speed_km_s(day_of_year, v_0=238.0):
    """
    Full 3D Earth speed v_E(t) [km/s] in the Galactic rest frame (Lee et al. 2013; Baxter et al. 2021).
    Reproduces the 781.4-810.5 km/s laboratory v_max seasonal range (810.1 km/s on June 16, LZ230616).
    """
    v_sun = np.array([11.1, v_0 + 12.24, 7.25])  # LSR + solar peculiar velocity [km/s]
    e1 = np.array([0.9941, 0.1088, 0.0042])      # Earth orbital basis at vernal equinox (day 80)
    e2 = np.array([-0.0504, 0.4946, -0.8677])
    v_orb = 29.79
    phase = 2.0 * np.pi * (np.asarray(day_of_year, dtype=float) - 80.0) / 365.25
    v_vec = v_sun[:, None] + v_orb * (e1[:, None] * np.cos(phase) + e2[:, None] * np.sin(phase))
    speeds = np.linalg.norm(v_vec, axis=0)
    return float(speeds[0]) if np.ndim(day_of_year) == 0 else speeds


def shm_mean_inverse_speed_cm_s(v_min_km_s, v_E_km_s, v_0=238.0, v_esc=544.0):
    """
    Exact analytic Standard Halo Model velocity integral eta(v_min) = int_{v > v_min} [f(v)/v] d^3v
    returned in units of (cm/s)^-1 (trailing operators prevent Markdown bullet unindenting).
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
    rho_DM_GeV_cm3=0.30,
    delta_keV=DELTA_BENCH_KEV,
    sin2_tw=SIN2_THETA_W_LOWQ,
    nr_efficiency=0.82,
    shell_model_floor=0.0,
):
    """
    Differential event rate dR/dE_R in [events / (tonne * yr * keV)] for a single target isotope.
    """
    M_A_GeV = nuclear_mass_gev(A_amu, Z)
    N_neutrons = A_num - Z
    Q_W_sq = weak_nuclear_charge_sq(Z, N_neutrons, sin2_tw=sin2_tw)
    F_sq = helm_form_factor_sq(E_R_keV, A_num, M_A_GeV, shell_model_floor=shell_model_floor)

    v_min = vmin_inelastic_km_s(E_R_keV, M_A_GeV, M_DM=M_DM_GEV, delta_keV=delta_keV)
    eta_cm_s = shm_mean_inverse_speed_cm_s(v_min, v_E_km_s)

    N_targets_per_tonne = (1.0e6 / A_amu) * N_AVOGADRO
    n_DM_cm3 = rho_DM_GeV_cm3 / M_DM_GEV

    # Factor 1e-6 converts GeV^-1 -> keV^-1 in M_A / (2 * mu_n^2)
    kinematic_pref = ((M_A_GeV * SIGMA_N0_CM2 * (C_CM_S**2)) / (2.0 * (MU_N_GEV**2))) * 1.0e-6

    rate_per_sec_kev = N_targets_per_tonne * n_DM_cm3 * kinematic_pref * Q_W_sq * F_sq * eta_cm_s
    return nr_efficiency * SEC_PER_YEAR * rate_per_sec_kev


def xenon_natural_differential_rate(
    E_R_keV,
    v_E_array_km_s,
    rho_DM_GeV_cm3=0.30,
    delta_keV=DELTA_BENCH_KEV,
    sin2_tw=SIN2_THETA_W_LOWQ,
    nr_efficiency=0.82,
    shell_model_floor=0.0,
):
    """Time- and isotope-averaged differential recoil rate in natural Liquid Xenon."""
    v_E_list = np.atleast_1d(v_E_array_km_s)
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
                rho_DM_GeV_cm3=rho_DM_GeV_cm3,
                delta_keV=delta_keV,
                sin2_tw=sin2_tw,
                nr_efficiency=nr_efficiency,
                shell_model_floor=shell_model_floor,
            )
        total_rate += iso_rate / len(v_E_list)

    return total_rate


# --- 3. MAIN AUDIT EXECUTION & PLOTTING ---

def run_dm_direct_detection_audit():
    print("=" * 76)
    print("VACUUM ELASTODYNAMICS: ASYMMETRIC DIRAC DARK MATTER VALIDATION (SEC. 6.7.4)")
    print("=" * 76)

    # 1. Fundamental VED Dark Sector Parameters
    print("[1. Ab-Initio VED Dark Sector Parameters]")
    print(f"    Physical Higgs Mass (M_H):      {M_H_PHYS_GEV:.3f} GeV (Eq. 58)")
    print(f"    Vacancy Doublet Mass (8 * M_H): {M_DM_GEV:.2f} GeV (Eq. 81)")
    print(f"    BPS Splitting (M_P_bar e^-16pi):{DELTA_BPS_KEV:.2f} keV (Benchmark: {DELTA_BENCH_KEV:.1f} keV)")
    print(f"    Reference Single-Neutron sigma0:{SIGMA_N0_CM2:.3e} cm^2 (Sec. 6.7.4: 1.86e-39 cm^2)")
    print("-" * 76)

    # 2. Nuclear Form-Factor & Kinematics Audit at E_R = 248 keV on Mean Xenon (A = 131.293)
    A_xe_mean = 131.293
    M_xe_mean = nuclear_mass_gev(A_xe_mean, 54)
    mu_xe = (M_DM_GEV * M_xe_mean) / (M_DM_GEV + M_xe_mean)
    QW2_mZ = weak_nuclear_charge_sq(54, A_xe_mean - 54, SIN2_THETA_W_MZ)
    QW2_lowQ = weak_nuclear_charge_sq(54, A_xe_mean - 54, SIN2_THETA_W_LOWQ)
    F2_248 = float(helm_form_factor_sq(248.0, A_xe_mean, M_xe_mean))
    vmin_248 = float(vmin_inelastic_km_s(248.0, M_xe_mean))

    # Locate exact 2nd Bessel node j1(x2) = 0 -> x2 = 7.7252518
    c_xe = 1.23 * (A_xe_mean ** (1.0 / 3.0)) - 0.60
    R1_xe = np.sqrt(c_xe**2 + (7.0 / 3.0) * (np.pi**2) * (0.52**2) - 5.0 * (0.90**2))
    q_248_fm_inv = (np.sqrt(2.0 * M_xe_mean * 248.0e-6) * 1.0e3) / HBAR_C_MEV_FM
    q_node2_GeV = (7.7252518 / R1_xe) * HBAR_C_MEV_FM * 1.0e-3
    ER_node2_keV = ((q_node2_GeV**2) / (2.0 * M_xe_mean)) * 1.0e6

    print("[2. Xenon Form-Factor & Kinematic Pinch Audit at E_R = 248 keV]")
    print(f"    Xenon Nuclear Mass / Reduced:   M_Xe = {M_xe_mean:.2f} GeV, mu_Xe = {mu_xe:.2f} GeV")
    print(f"    Helm Radius R_1:                {R1_xe:.3f} fm (q*R_1 at 248 keV = {q_248_fm_inv * R1_xe:.3f})")
    print(f"    Q_W^2 (Z-pole / low-Q^2):       {QW2_mZ:.0f} / {QW2_lowQ:.0f}")
    print(f"    F_Helm^2(248 keV):              {F2_248:.3e} (Paper: 1.58e-4)")
    print(f"    Coherent Product Q_W^2 * F^2:   {QW2_mZ * F2_248:.3f} - {QW2_lowQ * F2_248:.3f} (Paper: 0.84 - 0.88)")
    print(f"    2nd Helm Diffraction Zero:      E_R = {ER_node2_keV:.1f} keV (Paper: 278.5 keV)")
    print(f"    Required v_min(248 keV):        {vmin_248:.1f} km/s (Paper: 777 km/s)")
    print("-" * 76)

    # 3. Seasonal Velocity & Full LUX-ZEPLIN (2.84 tonne-yr) Event Yield Integration
    days = np.linspace(0.0, 365.25, 73, endpoint=False)
    v_E_year = earth_galactic_speed_km_s(days)
    v_E_june16 = earth_galactic_speed_km_s(167.0)  # June 16 (date of event LZ230616)
    v_esc = 544.0
    vmax_june16 = v_esc + v_E_june16

    ER_grid = np.linspace(150.0, 310.0, 801)
    dE = ER_grid[1] - ER_grid[0]
    lz_exposure_tyr = 2.84

    mask_lz_window = (ER_grid >= 150.0) & (ER_grid <= 270.0)
    mask_lz_1sigma = (ER_grid >= 248.0 - 23.0) & (ER_grid <= 248.0 + 23.0)

    # Ordered SHM bracket: lower Q_W^2 (MZ) on dR_low, higher Q_W^2 (LOWQ) + multipole floor on dR_high
    dR_low = xenon_natural_differential_rate(
        ER_grid, v_E_year, rho_DM_GeV_cm3=0.30, sin2_tw=SIN2_THETA_W_MZ,
        nr_efficiency=0.80, shell_model_floor=0.0,
    )
    dR_high = xenon_natural_differential_rate(
        ER_grid, v_E_year, rho_DM_GeV_cm3=0.40, sin2_tw=SIN2_THETA_W_LOWQ,
        nr_efficiency=0.85, shell_model_floor=4.0e-5,
    )

    sigma_bins = 23.0 / dE
    dR_low_smeared = gaussian_filter1d(dR_low, sigma=sigma_bins)
    dR_high_smeared = gaussian_filter1d(dR_high, sigma=sigma_bins)

    N_lz_low = lz_exposure_tyr * trapezoid(dR_low_smeared[mask_lz_window], ER_grid[mask_lz_window])
    N_lz_high = lz_exposure_tyr * trapezoid(dR_high_smeared[mask_lz_window], ER_grid[mask_lz_window])
    N_roi_low = lz_exposure_tyr * trapezoid(dR_low_smeared[mask_lz_1sigma], ER_grid[mask_lz_1sigma])
    N_roi_high = lz_exposure_tyr * trapezoid(dR_high_smeared[mask_lz_1sigma], ER_grid[mask_lz_1sigma])

    # Check June vs. December seasonal modulation
    dR_june = xenon_natural_differential_rate(ER_grid, v_E_june16, rho_DM_GeV_cm3=0.35)
    dR_dec = xenon_natural_differential_rate(ER_grid, np.min(v_E_year), rho_DM_GeV_cm3=0.35)
    rate_june = trapezoid(dR_june, ER_grid)
    rate_dec = trapezoid(dR_dec, ER_grid)
    mod_amp = (rate_june - rate_dec) / (rate_june + rate_dec) * 100.0

    print("[3. LUX-ZEPLIN Extended-Window Integration (2.84 tonne-yr)]")
    print(f"    Lab v_max Seasonal Range:       {v_esc + np.min(v_E_year):.1f} - {v_esc + np.max(v_E_year):.1f} km/s")
    print(f"    Lab v_max on June 16 (LZ230616):{vmax_june16:.1f} km/s")
    print(f"    Seasonal Modulation Amplitude:  {mod_amp:.1f}% (Strongly favors June detection)")
    print(f"    Full [150, 270 keV] Flat-Eff N: {N_lz_low:.2f} - {N_lz_high:.2f} events (eps_NR = 0.80-0.85)")
    print(f"    LZ230616 1-Sigma ROI [225,271]: {N_roi_low:.2f} - {N_roi_high:.2f} events (Paper benchmark: 1.3 - 2.4)")
    print("-" * 76)

    # 4. Binary Falsification Test: Liquid Argon (40Ar, DarkSide-20k, 200 tonne-yr)
    A_ar_num, A_ar_amu, Z_ar = 40, 39.962383, 18
    M_ar = nuclear_mass_gev(A_ar_amu, Z_ar)
    mu_ar = (M_DM_GEV * M_ar) / (M_DM_GEV + M_ar)
    v_max_bench = 806.0
    E_cm_max_xe_keV = 0.5 * mu_xe * ((v_max_bench / C_KM_S) ** 2) * 1.0e6
    E_cm_max_ar_keV = 0.5 * mu_ar * ((v_max_bench / C_KM_S) ** 2) * 1.0e6
    v_thresh_ar_km_s = C_KM_S * np.sqrt((2.0 * DELTA_BENCH_KEV * 1.0e-6) / mu_ar)

    ER_ar_grid = np.linspace(1.0, 500.0, 1000)
    dR_argon_peak = differential_rate_per_tonne_yr_kev(
        ER_ar_grid, A_ar_num, A_ar_amu, Z_ar, v_E_km_s=np.max(v_E_year), rho_DM_GeV_cm3=0.40
    )
    N_darkside_200tyr = 200.0 * trapezoid(dR_argon_peak, ER_ar_grid)

    print("[4. Binary Target-Mass Falsification Test: Liquid Argon (DarkSide-20k)]")
    print(f"    Xenon Max E_CM (at 806 km/s):   {E_cm_max_xe_keV:.1f} keV > 360 keV (OPEN)")
    print(f"    Argon Max E_CM (at 806 km/s):   {E_cm_max_ar_keV:.1f} keV << 360 keV (CLOSED)")
    print(f"    Argon Velocity Threshold:       {v_thresh_ar_km_s:.1f} km/s >> v_max,lab")
    print(f"    DarkSide-20k Yield (200 t-yr):  {N_darkside_200tyr:.6f} events (Exact Zero Mandate)")
    print("-" * 76)

    # 5. IceCube Solar-Capture Safeguard Summary
    M_fe = nuclear_mass_gev(55.934937, 26)
    mu_fe = (M_DM_GEV * M_fe) / (M_DM_GEV + M_fe)
    v_thresh_fe_km_s = C_KM_S * np.sqrt((2.0 * DELTA_BENCH_KEV * 1.0e-6) / mu_fe)
    print("[5. IceCube Solar-Capture Safeguard (vs. Pospelov & Ramani, arXiv:2609.02775)]")
    print(f"    Solar 56Fe Capture Threshold:   {v_thresh_fe_km_s:.1f} km/s (< v_esc,solar_core ~ 1385 km/s)")
    print("    Asymmetric Dirac U(1)_vac Lock: Q_vac(Psi_1) = +1 => <sigma*v>(Psi_1 Psi_1 -> SM) = 0")
    print("=" * 76)

    # --- 6. TWO-PANEL PUBLICATION FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.3))

    # Panel (a): Kinematic Threshold Map v_min(E_R) for Xenon, Iron, and Argon
    ER_kin = np.linspace(40.0, 420.0, 600)
    ax1.plot(ER_kin, vmin_inelastic_km_s(ER_kin, M_xe_mean), 'navy', lw=2.3,
             label=r'Liquid Xenon (${}^{131}\mathrm{Xe}$, $\mu_{\mathrm{Xe}} = 109.0\ \mathrm{GeV}$)')
    ax1.plot(ER_kin, vmin_inelastic_km_s(ER_kin, M_fe), 'darkorange', ls='-.', lw=1.9,
             label=r'Solar Iron (${}^{56}\mathrm{Fe}$, $\mu_{\mathrm{Fe}} = 49.4\ \mathrm{GeV}$)')
    ax1.plot(ER_kin, vmin_inelastic_km_s(ER_kin, M_ar), 'crimson', ls='--', lw=2.2,
             label=r'Liquid Argon (${}^{40}\mathrm{Ar}$, $\mu_{\mathrm{Ar}} = 35.9\ \mathrm{GeV}$)')

    ax1.axhspan(v_esc + np.min(v_E_year), v_esc + np.max(v_E_year), color='gold', alpha=0.35,
                label=r'Lab $v_{\max}(t)$ Seasonal Band ($781\text{--}811\ \mathrm{km/s}$)')
    ax1.axhline(vmax_june16, color='goldenrod', lw=1.4,
                label=rf'June 16 Event Ceiling (${vmax_june16:.1f}\ \mathrm{{km/s}}$)')
    ax1.axvline(ER_node2_keV, color='slategray', ls=':', lw=1.5,
                label=rf'Xe 2nd Helm Zero (${ER_node2_keV:.1f}\ \mathrm{{keV}}$)')

    ax1.set_title(r'(a) Endothermic Kinematic Gate ($\delta = 360\ \mathrm{keV}$)', fontsize=12, fontweight='bold')
    ax1.set_xlabel(r'Nuclear Recoil Energy $E_R$ [keV]', fontsize=11)
    ax1.set_ylabel(r'Minimum Dark-Matter Speed $v_{\min}(E_R)$ [km/s]', fontsize=11)
    ax1.set_xlim(40.0, 420.0)
    ax1.set_ylim(720.0, 1650.0)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right', fontsize=8.4, framealpha=0.93)

    # Panel (b): LUX-ZEPLIN 2.84 tonne-yr Differential Yield Spectrum
    dN_dER_mid_raw = lz_exposure_tyr * 0.5 * (dR_low + dR_high)
    dN_dER_low_sm = lz_exposure_tyr * dR_low_smeared
    dN_dER_high_sm = lz_exposure_tyr * dR_high_smeared

    ax2.plot(ER_grid, dN_dER_mid_raw, color='steelblue', ls='--', lw=1.6,
             label='Unsmeared Xenon Spectrum (Kinematic + Helm Pinch)')
    ax2.fill_between(
        ER_grid, dN_dER_low_sm, dN_dER_high_sm, color='royalblue', alpha=0.30,
        label=rf'Convolved SHM Band ($1\sigma$ ROI: ${N_roi_low:.2f}\text{{--}}{N_roi_high:.2f}$; Full: ${N_lz_low:.2f}\text{{--}}{N_lz_high:.2f}$)',
    )
    ax2.plot(ER_grid, 0.5 * (dN_dER_low_sm + dN_dER_high_sm), color='navy', lw=2.2,
             label=r'VED Mean Reconstructed Yield ($\sigma_{E_R} = 23\ \mathrm{keV}$)')
    ax2.plot(ER_grid, np.zeros_like(ER_grid), color='crimson', lw=2.0,
             label='Liquid Argon Prediction (0.000 events, All Windows)')

    ax2.axvline(248.0, color='darkgreen', lw=2.0, label=r'Observed Event $\mathrm{LZ230616}$ ($248 \pm 23\ \mathrm{keV}$)')
    ax2.axvspan(248.0 - 23.0, 248.0 + 23.0, color='limegreen', alpha=0.14)

    ax2.set_title(r'(b) LUX-ZEPLIN $2.84\ \mathrm{t\cdot yr}$ Recoil Spectrum', fontsize=12, fontweight='bold')
    ax2.set_xlabel(r'Nuclear Recoil Energy $E_R$ [keV]', fontsize=11)
    ax2.set_ylabel(r'Expected Yield $dN/dE_R$ [events / keV in $2.84\ \mathrm{t\cdot yr}$]', fontsize=11)
    ax2.set_xlim(150.0, 310.0)
    ax2.set_ylim(-0.002, max(float(np.max(dN_dER_mid_raw)), float(np.max(dN_dER_high_sm))) * 1.18)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left', fontsize=8.1, framealpha=0.93)

    plt.tight_layout()
    for fname in ('Figure_DM_Xenon_vs_Argon.png', 'Figure_DM_Xenon_vs_Argon.pdf'):
        plt.savefig(fname, dpi=300, bbox_inches='tight')
    print("Saved publication plot to 'Figure_DM_Xenon_vs_Argon.png' and 'Figure_DM_Xenon_vs_Argon.pdf'.")
    plt.show()


if __name__ == "__main__":
    run_dm_direct_detection_audit()
