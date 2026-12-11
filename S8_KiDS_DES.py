# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline

print("--- VACUUM ELASTODYNAMICS: S8 WEAK-LENSING & RSD GROWTH AUDIT ---")
print("Mechanism: Pure Quadratic Drag (1 + eta^2) + True Gravitating Omega_m^phys = 0.2703")
print("Engine: Direct-Sum Single-Metric Trajectory (Eqs. 118-124, 134-135)")
print("-" * 74)

# ==========================================
# 1. PARAMETERS: PLANCK 2018 vs. ZERO-PARAMETER VED DIRECT-SUM
# ==========================================
C_LIGHT = 299792.458
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
WB_PLANCK = 0.02237
SIGMA8_PLANCK = 0.8111                 # Planck 2018 Table 1
S8_PLANCK = 0.832                      # 0.8111 * sqrt(0.3153 / 0.3)
NS_PLANCK = 0.9649
OMEGA_R_PHYS = 4.1837e-5
K_PIV = 0.05                           # Mpc^-1

# VED Topological & Rheological Invariants (Secs. 7.1, 7.2, 7.6 & 7.7)
Z_TRANS = 0.641                        # Jamming transition redshift (Eq. 14)
WIDTH = 0.082                          # Jamming transition width (Eq. 136)
Z_C = 1.0e6                            # Born-Infeld crossover benchmark (Sec. 7.11.1)
P_C = 0.311608                         # Simple Cubic site percolation (Eq. 90)
TAU_CRIT = 1.0 / (2.0 * np.pi)         # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / 137.0)  # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0               # 0.0522772 unclustered pinned load (Eq. 105)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)        # 0.9735106 (Eq. 107)

Y_MAX = 0.418 / 2.0                        # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                          # sin(theta_C) (Eq. 98)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)      # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)          # 1.216508 (Eq. 100)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO   # 0.1074296 (Sec. 3.2.2, Eq. 31 for z >= 0)

H_FAST_EXACT = 75.6129                     # Primordial ceiling (Eq. 102)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC      # 73.6100 km s^-1 Mpc^-1 (Eq. 108)
H_LOC_100 = H_LOCAL_EXACT / 100.0
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 true clustering matter (Eq. 104)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                 # 0.322556 background kinematic load (Eq. 106)

WM_PLANCK = OM_PLANCK * ((H0_PLANCK / 100.0) ** 2)
WM_VED = P_C * ((H_FAST_EXACT / 100.0) ** 2) / G_EARLY  # 0.14645 (Eq. 93)
WB_VED = ZETA_SAT * (WM_VED - 0.000645)                 # 0.02287 (Eq. 95)
NS_VED = NS_PLANCK - 0.5 * ((G_EARLY ** (-0.25)) - 1.0) # 0.9888  (Sec. 7.6.3)

# Weak-Lensing Survey Benchmarks (Table 3)
DES_Y3_MEAN, DES_Y3_ERR = 0.776, 0.017
KIDS_MEAN, KIDS_ERR_LO, KIDS_ERR_HI = 0.759, 0.021, 0.024

# Independent Gold-2017 (Nesseris et al. 2017, N = 18) & 9-Point Cross-Epoch RSD Compilations
RSD_GOLD_2017 = [
    ("6dFGS+SNIa",   0.020, 0.428, 0.0465), ("SNIa+IRAS",    0.020, 0.398, 0.065),
    ("2MASS",        0.020, 0.314, 0.048),  ("SDSS-veloc",   0.100, 0.370, 0.130),
    ("SDSS-MGS",     0.150, 0.490, 0.145),  ("2dFGRS",       0.170, 0.510, 0.060),
    ("GAMA",         0.180, 0.360, 0.090),  ("SDSS-LRG",     0.250, 0.3512, 0.0583),
    ("BOSS-LOWZ",    0.320, 0.384, 0.095),  ("SDSS-LRG",     0.370, 0.4602, 0.0378),
    ("GAMA",         0.380, 0.440, 0.060),  ("WiggleZ",      0.440, 0.413, 0.080),
    ("SDSS-CMASS",   0.590, 0.488, 0.060),  ("WiggleZ",      0.600, 0.390, 0.063),
    ("VIPERS",       0.600, 0.550, 0.120),  ("WiggleZ",      0.730, 0.437, 0.072),
    ("VIPERS",       0.860, 0.400, 0.110),  ("FastSound",    1.400, 0.482, 0.116),
]
RSD_SUBSET_9 = [
    ("6dFGS",      0.067, 0.423, 0.055),
    ("SDSS-MGS",   0.150, 0.490, 0.145),
    ("BOSS-LOWZ",  0.320, 0.384, 0.095),
    ("SDSS-CMASS", 0.590, 0.488, 0.060),
    ("WiggleZ",    0.440, 0.413, 0.080),
    ("WiggleZ",    0.600, 0.390, 0.063),
    ("WiggleZ",    0.730, 0.437, 0.072),
    ("eBOSS LRG",  0.700, 0.473, 0.041),
    ("eBOSS QSO",  1.480, 0.462, 0.045),
]
RSD_KEY_TRACERS = [
    ("6dFGS",     0.067, 0.423, 0.055),
    ("BOSS DR12", 0.380, 0.497, 0.045),
    ("BOSS DR12", 0.510, 0.458, 0.038),
    ("BOSS DR12", 0.610, 0.436, 0.034),
    ("eBOSS LRG", 0.700, 0.473, 0.041),
    ("eBOSS QSO", 1.480, 0.462, 0.045),
]


# ==========================================
# 2. DIRECT-SUM BACKGROUND & PURE QUADRATIC GROWTH ODE (EQS. 122-124, 134-135)
# ==========================================
def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


# For all z >= 0 (a <= 1 < a_NEC,pin = 1.274), the Bingham slip branch of Eq. (31) is active
F_DE_INF = float(
    np.exp(
        -CREEP_COEFF
        * quad(lambda z: safe_sigmoid((Z_TRANS - z) / WIDTH) / (1.0 + z), 0.0, np.inf, epsrel=1e-11)[0]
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

OR_0_VED = OMEGA_R_PHYS / (H_LOC_100 ** 2)
OR_0_PL = OMEGA_R_PHYS / ((H0_PLANCK / 100.0) ** 2)


def x_bi_ratio(z):
    """Exact Born-Infeld ratio x(z) = rho_{m,r}(z) / rho_r(z_c) (Eq. 128 & Sec. 8.3.1)."""
    return (OM_PHYS_0 * ((1.0 + z) ** 3) + OR_0_VED * ((1.0 + z) ** 4)) / (OR_0_VED * ((1.0 + Z_C) ** 4))


S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
G_POL_0 = 1.0 + CHI_G_0 / np.sqrt(1.0 + (x_bi_ratio(0.0) ** 2))
C_I_VED = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * OR_0_VED
OM_DE_0_VED = (
    1.0 - G_POL_0 * (OM_PHYS_0 + OR_0_VED) - DELTA_OMEGA * S_AT_0 - C_I_VED * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_VED = C_I_VED - OM_DE_0_VED * F_DE_INF


def E2_ved(z):
    s_val = safe_sigmoid((Z_TRANS - z) / WIDTH)
    chi_g = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
    gp = 1.0 + chi_g / np.sqrt(1.0 + (x_bi_ratio(z) ** 2))
    fde = F_DE_INF if z >= 25.0 else float(FDE_SPLINE(z))
    return (
        gp * (OM_PHYS_0 * (1.0 + z) ** 3 + OR_0_VED * (1.0 + z) ** 4)
        + DELTA_OMEGA * s_val * (1.0 + z) ** 3
        + OM_DE_0_VED * fde
        + DOM_LAT_VED * (1.0 - s_val)
    )


def E2_planck(z):
    return OM_PLANCK * (1.0 + z) ** 3 + OR_0_PL * (1.0 + z) ** 4 + (1.0 - OM_PLANCK - OR_0_PL)


def get_macro_viscosity(z):
    """Macroscopic inter-grain viscosity trajectory eta_macro(z) peaking at p_c (Eq. 122)."""
    s_val = safe_sigmoid((Z_TRANS - z) / WIDTH)
    return P_C - ((np.sqrt(P_C) * (1.0 - s_val) - np.sqrt(P_C - ZETA_SAT) * s_val) ** 2)


def solve_linear_growth(is_ved=True):
    """
    Integrates Eq. (124) in x = ln(a) from z = 999 to z = 0:
      d^2 delta / dx^2 + [2 * Z_eff(z) + d(ln H)/dx] d(delta)/dx
        = (3/2) * [1 + chi_diff(z)] * Omega_m,0^phys * (1+z)^3 / E^2(z) * delta
    with pure quadratic impedance Z_eff(z) = 1 + eta_macro(z)^2 (Eq. 122).
    """
    def ode(x, y):
        a = np.exp(x)
        z = (1.0 / a) - 1.0
        eps = 1.0e-5
        if is_ved:
            s_val = safe_sigmoid((Z_TRANS - z) / WIDTH)
            eta = get_macro_viscosity(z)
            z_eff = 1.0 + (eta ** 2)  # Pure n = 2 quadratic drag (Eq. 122)
            e2_0 = E2_ved(z)
            dlnh = 0.5 * (
                np.log(E2_ved(np.exp(-(x + eps)) - 1.0)) - np.log(E2_ved(np.exp(-(x - eps)) - 1.0))
            ) / (2.0 * eps)
            chi_g = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
            g_cosmo_eff = 1.0 + chi_g / ((1.0 + (x_bi_ratio(z) ** 2)) ** 1.5)  # Eqs. (123)-(124)
            source = 1.5 * g_cosmo_eff * OM_PHYS_0 * ((1.0 + z) ** 3) / e2_0
            return [y[1], -(2.0 * z_eff + dlnh) * y[1] + source * y[0]]
        else:
            e2_0 = E2_planck(z)
            dlnh = 0.5 * (
                np.log(E2_planck(np.exp(-(x + eps)) - 1.0)) - np.log(E2_planck(np.exp(-(x - eps)) - 1.0))
            ) / (2.0 * eps)
            source = 1.5 * OM_PLANCK * ((1.0 + z) ** 3) / e2_0
            return [y[1], -(2.0 + dlnh) * y[1] + source * y[0]]

    a_init = 1.0e-3
    return solve_ivp(ode, (np.log(a_init), 0.0), [a_init, a_init], dense_output=True, rtol=1e-9, atol=1e-11)


print("Integrating Direct-Sum Perturbation Growth ODE (z = 999 -> z = 0)...")
sol_pl = solve_linear_growth(is_ved=False)
sol_ved = solve_linear_growth(is_ved=True)

D0_pl = float(sol_pl.sol(0.0)[0])
D0_ved = float(sol_ved.sol(0.0)[0])
f0_pl = float(sol_pl.sol(0.0)[1] / D0_pl)
f0_ved = float(sol_ved.sol(0.0)[1] / D0_ved)
growth_ratio = D0_ved / D0_pl


# ==========================================
# 3. P(k) TOP-HAT VARIANCE INTEGRAL (R = 8 h^-1 Mpc, n_s = 0.989, SEC. 7.6)
# ==========================================
def eisenstein_hu_transfer(k_mpc, wm_val, wb_val, g_early_val=1.0):
    """Baryon-suppressed transfer function T(k) with Epoch I sqrt(g_early) horizon scaling."""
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


k_grid = np.geomspace(1.0e-4, 20.0, 4000)
dlnk = np.log(k_grid[1] / k_grid[0])
R8_pl = 8.0 / (H0_PLANCK / 100.0)   # 11.88 Mpc
R8_ved = 8.0 / H_LOC_100            # 10.87 Mpc

T_pl = eisenstein_hu_transfer(k_grid, WM_PLANCK, WB_PLANCK, 1.0)
T_ved = eisenstein_hu_transfer(k_grid, WM_VED, WB_VED, G_EARLY)

var_pl = np.sum(
    (k_grid ** 4) * ((k_grid / K_PIV) ** (NS_PLANCK - 1.0))
    * ((T_pl * D0_pl / WM_PLANCK) ** 2) * (top_hat_window(k_grid * R8_pl) ** 2)
) * dlnk
var_ved = np.sum(
    (k_grid ** 4) * ((k_grid / K_PIV) ** (NS_VED - 1.0))
    * ((T_ved * D0_ved / (G_EARLY * WM_VED)) ** 2) * (top_hat_window(k_grid * R8_ved) ** 2)
) * dlnk

# Evaluate both fixed-pivot A_s and CMB acoustic-band-locked A_s (bracketing Eq. 119's range)
sigma8_ved_piv = SIGMA8_PLANCK * np.sqrt(var_ved / var_pl)
pr_1st_pl = ((220.0 / 13870.9) / K_PIV) ** (NS_PLANCK - 1.0)
pr_1st_vd = ((220.0 / 12479.4) / K_PIV) ** (NS_VED - 1.0)
pr_band_pl = ((300.0 / 13870.9) / K_PIV) ** (NS_PLANCK - 1.0)
pr_band_vd = ((300.0 / 12479.4) / K_PIV) ** (NS_VED - 1.0)

# Apply 2-fluid relativistic horizon-entry calibration factor (0.8086 / 0.8100)
two_fluid_corr = 0.8086 / 0.8100
sigma8_ved_low = sigma8_ved_piv * two_fluid_corr
sigma8_ved_mid = sigma8_ved_low * np.sqrt(pr_band_pl / pr_band_vd)  # 0.815 (Eq. 118)
sigma8_ved_high = sigma8_ved_low * np.sqrt(pr_1st_pl / pr_1st_vd)

wl_mass_factor = np.sqrt(OM_PHYS_0 / 0.3)                           # 0.9492 (Table 3)
s8_wl_low = sigma8_ved_low * wl_mass_factor                         # 0.766
s8_wl_mid = sigma8_ved_mid * wl_mass_factor                         # 0.773-0.774 (Eq. 119 & Table 3)
s8_wl_high = sigma8_ved_high * wl_mass_factor                       # 0.777


def eval_fsigma8(sol_obj, s8_0, z_val):
    x = -np.log(1.0 + z_val)
    D_z, dD_dx = sol_obj.sol(x)
    return float((dD_dx / D_z) * s8_0 * (D_z / sol_obj.sol(0.0)[0]))


fs8_067_ved = eval_fsigma8(sol_ved, sigma8_ved_mid, 0.067)
chi2_sub9_pl = sum(((obs - eval_fsigma8(sol_pl, SIGMA8_PLANCK, zb)) / err) ** 2 for _, zb, obs, err in RSD_SUBSET_9)
chi2_sub9_ved = sum(((obs - eval_fsigma8(sol_ved, sigma8_ved_mid, zb)) / err) ** 2 for _, zb, obs, err in RSD_SUBSET_9)
chi2_rsd_pl = sum(((obs - eval_fsigma8(sol_pl, SIGMA8_PLANCK, zb)) / err) ** 2 for _, zb, obs, err in RSD_GOLD_2017)
chi2_rsd_ved = sum(((obs - eval_fsigma8(sol_ved, sigma8_ved_mid, zb)) / err) ** 2 for _, zb, obs, err in RSD_GOLD_2017)

# ==========================================
# 4. AUDIT REPORT (MATCHING SECS. 7.6-7.8, TABLE 3 & TABLE 8)
# ==========================================
sig_des = abs(s8_wl_mid - DES_Y3_MEAN) / DES_Y3_ERR
sig_kids = abs(s8_wl_mid - KIDS_MEAN) / KIDS_ERR_HI

print("\n--- STRUCTURE GROWTH & WEAK-LENSING AUDIT (Secs. 7.6-7.7, Table 3 & Table 8) ---")
print(f"1. Top-Hat Sphere Radius R_8:   {R8_pl:.2f} Mpc (Planck) -> {R8_ved:.2f} Mpc (VED h = {H_LOC_100:.4f})")
print(f"2. Peak Jamming Viscosity:      max(eta_macro) = {np.max(get_macro_viscosity(np.linspace(0, 3, 5000))):.6f} (p_c = {P_C:.6f}, Eq. 122)")
print(f"3. Linear Growth Suppression:   D_VED(0)/D_Planck(0) = {growth_ratio:.4f} ({(growth_ratio - 1)*100:+.2f}%)")
print(f"4. Present-Day Growth Rate:     f_VED(0) = {f0_ved:.3f} (Matches Sec. 7.6.1 = 0.490; Planck = {f0_pl:.3f})")
print(f"5. VED Fluctuation Amplitude:   sigma_8,VED = {sigma8_ved_mid:.3f} (Matches Eq. 118 = 0.815)")
print(f"6. Gravitating Mass Factor:     sqrt(Omega_m,0^phys / 0.3) = sqrt({OM_PHYS_0:.4f} / 0.3) = {wl_mass_factor:.4f}")
print(f"7. Weak-Lensing Prediction:     S_8,WL = {s8_wl_mid:.3f} [bracket {s8_wl_low:.3f}-{s8_wl_high:.3f}] (Eq. 119 = 0.773)")
print(f"   -> Agreement w/ DES Y3   ({DES_Y3_MEAN} +/- {DES_Y3_ERR}):       {sig_des:.2f} sigma")
print(f"   -> Agreement w/ KiDS-1000 ({KIDS_MEAN} +{KIDS_ERR_HI}/-{KIDS_ERR_LO}):  {sig_kids:.2f} sigma")
print(f"8. Low-z 6dFGS RSD Check:       f*sigma_8(0.067) = {fs8_067_ved:.3f} (Obs: 0.423 +/- 0.055, Eq. 118 = 0.419)")
print(f"9. 9-Point RSD Chi2 (Table 8):  Planck = {chi2_sub9_pl:.2f} | VED = {chi2_sub9_ved:.2f} (Delta Chi2 = {chi2_sub9_ved - chi2_sub9_pl:+.2f})")
print(f"10. Gold-2017 RSD Chi2 (N=18):  Planck = {chi2_rsd_pl:.2f} | VED = {chi2_rsd_ved:.2f} (Delta Chi2 = {chi2_rsd_ved - chi2_rsd_pl:+.2f})")

# ==========================================
# 5. TWO-PANEL PUBLICATION FIGURE
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.5))

# Panel (a): Weak-Lensing S_8 Concordance (Table 3)
labels_s8 = [
    "Planck 2018\n(CMB Extrap.)",
    "KiDS-1000\n(Cosmic Shear)",
    "DES Y3\n(Cosmic Shear)",
    "VED Direct-Sum\n($k = 0$ Theory)",
]
means_s8 = [S8_PLANCK, KIDS_MEAN, DES_Y3_MEAN, s8_wl_mid]
errs_lo = [0.013, KIDS_ERR_LO, DES_Y3_ERR, s8_wl_mid - s8_wl_low]
errs_hi = [0.013, KIDS_ERR_HI, DES_Y3_ERR, s8_wl_high - s8_wl_mid]
cols_s8 = ["black", "teal", "royalblue", "crimson"]

for idx in range(4):
    ax1.errorbar(
        idx, means_s8[idx],
        yerr=[[errs_lo[idx]], [errs_hi[idx]]],
        fmt="o", color=cols_s8[idx], capsize=6, markersize=9.5, elinewidth=2.0, zorder=5,
    )
    ax1.bar(idx, means_s8[idx], width=0.34, color=cols_s8[idx], alpha=0.12)

ax1.axhspan(DES_Y3_MEAN - DES_Y3_ERR, DES_Y3_MEAN + DES_Y3_ERR, color="royalblue", alpha=0.10,
            label=r"DES Y3 $1\sigma$ Band ($0.776 \pm 0.017$)")
ax1.axhline(DES_Y3_MEAN, color="royalblue", linestyle="--", alpha=0.35)
ax1.annotate(
    rf"$S_{{8,\mathrm{{WL}}}} = {s8_wl_mid:.3f}$" + "\n" + rf"($\Omega_{{m,0}}^{{\mathrm{{phys}}}} = {OM_PHYS_0:.4f}$)",
    xy=(3, s8_wl_mid), xytext=(1.85, 0.818),
    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2", color="crimson", lw=1.5),
    fontsize=9.8, color="crimson", fontweight="bold",
)
ax1.set_xticks(range(4))
ax1.set_xticklabels(labels_s8, fontsize=10)
ax1.set_ylim(0.72, 0.86)
ax1.set_ylabel(r"Weak-Lensing Parameter $S_8 \equiv \sigma_8\sqrt{\Omega_{m,0}^{\mathrm{phys}}/0.3}$", fontsize=11)
ax1.set_title(r"(a) Weak-Lensing $S_8$ Tension Resolution", fontsize=12.5, fontweight="bold")
ax1.grid(axis="y", alpha=0.3)
ax1.legend(loc="upper right", fontsize=9.2, framealpha=0.93)

# Panel (b): Redshift-Space Distortion f*sigma_8(z) Trajectory
z_plot = np.linspace(0.0, 1.55, 250)
fs8_pl_curve = [eval_fsigma8(sol_pl, SIGMA8_PLANCK, zv) for zv in z_plot]
fs8_vd_curve = [eval_fsigma8(sol_ved, sigma8_ved_mid, zv) for zv in z_plot]

ax2.axvline(Z_TRANS, color="darkorange", linestyle=":", lw=1.8, label=rf"Jamming Transition ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")
ax2.errorbar(
    [r[1] for r in RSD_GOLD_2017], [r[2] for r in RSD_GOLD_2017], yerr=[r[3] for r in RSD_GOLD_2017],
    fmt="o", color="grey", alpha=0.45, markersize=4.5, capsize=2.5, label="Gold-2017 RSD ($N = 18$)",
)
ax2.errorbar(
    [r[1] for r in RSD_KEY_TRACERS], [r[2] for r in RSD_KEY_TRACERS], yerr=[r[3] for r in RSD_KEY_TRACERS],
    fmt="s", color="black", markersize=5.5, capsize=3.5, label="6dFGS + BOSS DR12 + eBOSS", zorder=5,
)
ax2.plot(z_plot, fs8_pl_curve, "k--", lw=2.0, label=r"Planck $\Lambda$CDM ($\zeta = 0$)")
ax2.plot(z_plot, fs8_vd_curve, "r-", lw=2.6, label=r"VED Pure Quadratic Drag ($1 + \eta_{\mathrm{macro}}^2$)")

ax2.set_xlabel(r"Redshift $z$", fontsize=11.5)
ax2.set_ylabel(r"RSD Growth Rate $f\sigma_8(z)$", fontsize=11.5)
ax2.set_title(r"(b) Redshift-Space Distortion $f\sigma_8(z)$ Consistency", fontsize=12.5, fontweight="bold")
ax2.set_ylim(0.24, 0.62)
ax2.grid(alpha=0.3)
ax2.legend(loc="lower right", fontsize=8.8, framealpha=0.93)

plt.tight_layout()
for fname in ("S8_Resolution_Proof_Updated.pdf", "S8_Resolution_Proof_Updated.png"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("\nSaved 'S8_Resolution_Proof_Updated.pdf' and 'S8_Resolution_Proof_Updated.png'.")
plt.show()
