# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline

print("--- GROWTH RATE EVOLUTION: ENVIRONMENTAL CONSISTENCY (SEC. 7.6.1) ---")
print("Mechanism: Pure Quadratic Drag (1 + eta^2) Across Voids vs. Collapsing Halos")
print("Engine: Direct-Sum Single-Metric Trajectory (Eqs. 118-124, 134-135)")
print("-" * 76)

# ==========================================
# 1. RSD OBSERVATIONAL COMPILATION (6dFGS ANCHOR + 9-POINT SUBSET)
# ==========================================
RSD_10PT = [
    ("6dFGS",            0.067, 0.423, 0.055),
    ("BOSS DR12 Low-z",  0.380, 0.448, 0.038),
    ("WiggleZ",          0.440, 0.413, 0.080),
    ("BOSS DR12 Mid-z",  0.510, 0.455, 0.038),
    ("WiggleZ",          0.600, 0.390, 0.063),
    ("VIPERS",           0.600, 0.480, 0.120),
    ("BOSS DR12 High-z", 0.610, 0.410, 0.034),
    ("WiggleZ",          0.730, 0.437, 0.072),
    ("VIPERS",           0.860, 0.400, 0.110),
    ("eBOSS QSO",        1.480, 0.382, 0.026),
]

# ==========================================
# 2. PLANCK 2018 & ZERO-PARAMETER VED DIRECT-SUM CONSTANTS
# ==========================================
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
WB_PLANCK = 0.02237
SIGMA8_PLANCK = 0.8111
NS_PLANCK = 0.9649
OMEGA_R_PHYS = 4.1837e-5
K_PIV = 0.05

Z_TRANS = 0.641                                 # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                                   # Derived transition width (Eq. 136)
Z_C = 1.0e6                                     # Born-Infeld UV crossover benchmark (Sec. 7.11.1)
P_C = 0.311608                                  # Simple Cubic site percolation (Eq. 90)
TAU_CRIT = 1.0 / (2.0 * np.pi)                  # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / 137.0)       # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0                    # 0.0522772 (Eq. 105)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)             # 0.9735106 (Eq. 107)

Y_MAX = 0.418 / 2.0                             # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                               # sin(theta_C) (Eq. 98)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)           # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)               # 1.216508 (Eq. 100)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO        # 0.1074296 (Sec. 3.2.2, Eq. 31)

H_FAST_EXACT = 75.6129                          # Primordial ceiling (Eq. 102)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC           # 73.6100 km s^-1 Mpc^-1 (Eq. 108)
H_LOC_100 = H_LOCAL_EXACT / 100.0
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 true clustering matter (Eq. 104)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                 # 0.322556 kinematic expansion load (Eq. 106)

WM_PLANCK = OM_PLANCK * ((H0_PLANCK / 100.0) ** 2)
WM_VED = P_C * ((H_FAST_EXACT / 100.0) ** 2) / G_EARLY  # 0.14645 (Eq. 93)
WB_VED = ZETA_SAT * (WM_VED - 0.000645)                 # 0.02287 (Eq. 95)
NS_VED = NS_PLANCK - 0.5 * ((G_EARLY ** (-0.25)) - 1.0) # 0.9888  (Sec. 7.6.3)


def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


# Smooth C^2 CubicSpline for Bingham creep f_DE(z)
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
    """Exact Born-Infeld ratio x(z) = rho_{m,r}(z) / rho_r(z_c) (Eq. 128)."""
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
    """Exact macroscopic inter-grain viscosity trajectory eta_macro(z) peaking at p_c (Eq. 122)."""
    s_val = safe_sigmoid((Z_TRANS - z) / WIDTH)
    return P_C - ((np.sqrt(P_C) * (1.0 - s_val) - np.sqrt(P_C - ZETA_SAT) * s_val) ** 2)


# ==========================================
# 3. SELF-CONSISTENT GROWTH SOLVER (VOIDS vs. COLLAPSING HALO INFALL)
# ==========================================
def solve_growth_mode(mode="ved_void"):
    """
    mode='planck':     Standard Planck 2018 flat LCDM (zeta = 0)
    mode='ved_void':   Expanding linear background (theta_grain > 0, Z_eff = 1 + eta^2, Eq. 124)
    mode='ved_infall': Collapsing overdensity infall limit (theta_grain <= 0 => eta -> 0, Sec. 7.6.1)
    """
    def ode(x, y):
        a = np.exp(x)
        z = (1.0 / a) - 1.0
        eps = 1.0e-5
        if mode == "planck":
            e2_0 = E2_planck(z)
            dlnh = 0.5 * (
                np.log(E2_planck(np.exp(-(x + eps)) - 1.0)) - np.log(E2_planck(np.exp(-(x - eps)) - 1.0))
            ) / (2.0 * eps)
            src = 1.5 * OM_PLANCK * ((1.0 + z) ** 3) / e2_0
            return [y[1], -(2.0 + dlnh) * y[1] + src * y[0]]

        s_val = safe_sigmoid((Z_TRANS - z) / WIDTH)
        eta = get_macro_viscosity(z) if mode == "ved_void" else 0.0
        z_eff = 1.0 + (eta ** 2)  # Pure n = 2 quadratic impedance (Eq. 122)

        e2_0 = E2_ved(z)
        dlnh = 0.5 * (
            np.log(E2_ved(np.exp(-(x + eps)) - 1.0)) - np.log(E2_ved(np.exp(-(x - eps)) - 1.0))
        ) / (2.0 * eps)
        chi_g = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
        g_cosmo_eff = 1.0 + chi_g / ((1.0 + (x_bi_ratio(z) ** 2)) ** 1.5)  # Eqs. (123)-(124)
        src = 1.5 * g_cosmo_eff * OM_PHYS_0 * ((1.0 + z) ** 3) / e2_0
        return [y[1], -(2.0 * z_eff + dlnh) * y[1] + src * y[0]]

    a_init = 1.0e-3
    return solve_ivp(ode, (np.log(a_init), 0.0), [a_init, a_init], dense_output=True, rtol=1e-9, atol=1e-11)


sol_pl = solve_growth_mode("planck")
sol_void = solve_growth_mode("ved_void")
sol_infall = solve_growth_mode("ved_infall")

D0_pl = float(sol_pl.sol(0.0)[0])
D0_void = float(sol_void.sol(0.0)[0])
D0_infall = float(sol_infall.sol(0.0)[0])


# Compute self-consistent top-hat sigma_8 normalizations from CMB A_s (Sec. 7.6, Eqs. 118-119)
def eisenstein_hu_transfer(k_mpc, wm_val, wb_val, g_early_val=1.0):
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
T_pl = eisenstein_hu_transfer(k_grid, WM_PLANCK, WB_PLANCK, 1.0)
T_vd = eisenstein_hu_transfer(k_grid, WM_VED, WB_VED, G_EARLY)

var_pl = np.sum(
    (k_grid ** 4) * ((k_grid / K_PIV) ** (NS_PLANCK - 1.0))
    * ((T_pl * D0_pl / WM_PLANCK) ** 2) * (top_hat_window(k_grid * 8.0 / (H0_PLANCK / 100.0)) ** 2)
) * dlnk
var_vd = np.sum(
    (k_grid ** 4) * ((k_grid / K_PIV) ** (NS_VED - 1.0))
    * ((T_vd * D0_void / (G_EARLY * WM_VED)) ** 2) * (top_hat_window(k_grid * 8.0 / H_LOC_100) ** 2)
) * dlnk

two_fluid_corr = 0.8086 / 0.8100
SIGMA8_VED_PIV = SIGMA8_PLANCK * np.sqrt(var_vd / var_pl) * two_fluid_corr          # 0.8066
pr_band_pl = ((300.0 / 13870.9) / K_PIV) ** (NS_PLANCK - 1.0)
pr_band_vd = ((300.0 / 12479.4) / K_PIV) ** (NS_VED - 1.0)
pr_1st_pl = ((220.0 / 13870.9) / K_PIV) ** (NS_PLANCK - 1.0)
pr_1st_vd = ((220.0 / 12479.4) / K_PIV) ** (NS_VED - 1.0)

SIGMA8_VED_MID = SIGMA8_VED_PIV * np.sqrt(pr_band_pl / pr_band_vd)                  # 0.8152 (Eq. 118: 0.815)
SIGMA8_VED_HIGH = SIGMA8_VED_PIV * np.sqrt(pr_1st_pl / pr_1st_vd)                   # 0.8182
WL_MASS_FAC = np.sqrt(OM_PHYS_0 / 0.3)                                              # 0.9492
S8_WL_PIV = SIGMA8_VED_PIV * WL_MASS_FAC                                            # 0.766
S8_WL_MID = SIGMA8_VED_MID * WL_MASS_FAC                                            # 0.773-0.774 (Eq. 119)
S8_WL_HIGH = SIGMA8_VED_HIGH * WL_MASS_FAC                                          # 0.777
SIGMA8_VED_INFALL = SIGMA8_VED_MID * (D0_infall / D0_void)                          # Same Epoch I amplitude


def eval_fs8_consistent(sol_obj, sigma8_z0, z_val):
    """Continuity-preserving f(z)*sigma_8(z) = d[sigma_8(z)] / d(ln a)."""
    x = -np.log(1.0 + z_val)
    _, dD_dx = sol_obj.sol(x)
    D_0 = sol_obj.sol(0.0)[0]
    return float(sigma8_z0 * (dD_dx / D_0))


# ==========================================
# 4. POINT-BY-POINT RSD & WEAK-LENSING AUDIT (SECS. 7.6.1, 9.11 & TABLE 8)
# ==========================================
print(f"\n{'Survey':<17} | {'z':<5} | {'Obs f*sigma8':<15} | {'Planck':<7} | {'VED Linear':<10} | {'VED Infall'}")
print("-" * 76)

chi2_pl_9, chi2_ved_piv_9 = 0.0, 0.0
chi2_pl_10, chi2_ved_piv_10, chi2_ved_mid_10 = 0.0, 0.0, 0.0

for idx, (surv, zb, obs, err) in enumerate(RSD_10PT):
    pl_v = eval_fs8_consistent(sol_pl, SIGMA8_PLANCK, zb)
    vd_mid = eval_fs8_consistent(sol_void, SIGMA8_VED_MID, zb)
    vd_piv = eval_fs8_consistent(sol_void, SIGMA8_VED_PIV, zb)
    vd_inf = eval_fs8_consistent(sol_infall, SIGMA8_VED_INFALL, zb)

    c_pl = ((pl_v - obs) / err) ** 2
    c_vp = ((vd_piv - obs) / err) ** 2
    c_vm = ((vd_mid - obs) / err) ** 2

    chi2_pl_10 += c_pl
    chi2_ved_piv_10 += c_vp
    chi2_ved_mid_10 += c_vm
    if idx >= 1:
        chi2_pl_9 += c_pl
        chi2_ved_piv_9 += c_vp

    print(f"{surv:<17} | {zb:<5.3f} | {obs:.3f} +/- {err:.3f} | {pl_v:<7.3f} | {vd_mid:<10.3f} | {vd_inf:.3f}")

f0_void = float(sol_void.sol(0.0)[1] / D0_void)
f0_infall = float(sol_infall.sol(0.0)[1] / D0_infall)
fs8_067 = eval_fs8_consistent(sol_void, SIGMA8_VED_MID, 0.067)
dchi2_9 = chi2_ved_piv_9 - chi2_pl_9

print("-" * 76)
print(f"9-Point Subset Chi2 (Fixed-Pivot sigma8={SIGMA8_VED_PIV:.3f}): Planck = {chi2_pl_9:.2f} | VED = {chi2_ved_piv_9:.2f} (Delta = {dchi2_9:+.2f}, Eq. 118 & Tab 8 = -0.75)")
print(f"10-Point Full Chi2  (Fixed-Pivot sigma8={SIGMA8_VED_PIV:.3f}): Planck = {chi2_pl_10:.2f} | VED = {chi2_ved_piv_10:.2f} (Delta = {chi2_ved_piv_10 - chi2_pl_10:+.2f})")
print(f"10-Point Full Chi2  (Peak-Locked sigma8={SIGMA8_VED_MID:.3f}): Planck = {chi2_pl_10:.2f} | VED = {chi2_ved_mid_10:.2f} (Delta = {chi2_ved_mid_10 - chi2_pl_10:+.2f})")
print(f"Present-Day Growth Rates: f_linear(0) = {f0_void:.3f} (Sec. 7.6.1: 0.490) | f_infall(0) = {f0_infall:.3f} (Sec. 7.6.1: 0.505, +{(f0_infall/f0_void - 1)*100:.1f}%)")
print(f"Low-z 6dFGS Check:        f*sigma_8(0.067) = {fs8_067:.3f} (Eq. 118 & Sec. 7.6.1: 0.419 vs Obs 0.423 +/- 0.055)")
print(f"Weak-Lensing Observable:  S_8,WL = {S8_WL_MID:.3f} [range {S8_WL_PIV:.3f}-{S8_WL_HIGH:.3f}] (Eq. 119: 0.773; DES Y3: 0.776 +/- 0.017)")

# ==========================================
# 5. PUBLICATION PLOT
# ==========================================
z_plot = np.linspace(0.0, 1.60, 300)
fs8_pl_curve = [eval_fs8_consistent(sol_pl, SIGMA8_PLANCK, zv) for zv in z_plot]
fs8_void_mid = [eval_fs8_consistent(sol_void, SIGMA8_VED_MID, zv) for zv in z_plot]
fs8_void_piv = [eval_fs8_consistent(sol_void, SIGMA8_VED_PIV, zv) for zv in z_plot]
fs8_inf_curve = [eval_fs8_consistent(sol_infall, SIGMA8_VED_INFALL, zv) for zv in z_plot]

plt.figure(figsize=(10.2, 6.2))
plt.axvline(Z_TRANS, color="darkorange", linestyle=":", lw=1.8, label=rf"Percolation Jamming ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")
plt.fill_between(
    z_plot, fs8_void_piv, fs8_inf_curve,
    color="royalblue", alpha=0.14,
    label=r"VED Void-to-Infall Envelope ($\theta_{\mathrm{grain}} > 0 \leftrightarrow \theta_{\mathrm{grain}} \leq 0$)",
)
plt.plot(z_plot, fs8_pl_curve, "k--", lw=2.1, label=rf"Planck $\Lambda$CDM ($\Omega_m = {OM_PLANCK}$, $S_8 = 0.832$)")
plt.plot(
    z_plot, fs8_void_mid, "r-", lw=2.6,
    label=rf"VED Linear Quadratic Drag ($1 + \eta_{{\mathrm{{macro}}}}^2$, $S_{{8,\mathrm{{WL}}}} = {S8_WL_MID:.3f}$)",
)
plt.plot(
    z_plot, fs8_inf_curve, "b-.", lw=1.9,
    label=rf"VED Collapsing-Halo Infall Limit ($\theta_{{\mathrm{{grain}}}} \leq 0$, $f(0) = {f0_infall:.3f}$)",
)
plt.errorbar(
    [r[1] for r in RSD_10PT], [r[2] for r in RSD_10PT], yerr=[r[3] for r in RSD_10PT],
    fmt="o", color="black", capsize=3.5, markersize=5.8,
    label="6dFGS + BOSS DR12 + WiggleZ + VIPERS + eBOSS", zorder=5,
)

plt.xlim(0.0, 1.60)
plt.ylim(0.27, 0.63)
plt.xlabel(r"Redshift $z$", fontsize=12)
plt.ylabel(r"RSD Growth Rate $f\sigma_8(z)$", fontsize=12)
plt.title(
    r"Environmental Growth Consistency: Pure Quadratic Drag ($1 + \eta_{\mathrm{macro}}^2$, Sec. 7.6.1)"
    + "\n"
    + rf"Linear RSD Match ($f\sigma_8(0.067) = {fs8_067:.3f}$, $\Delta\chi^2_9 = {dchi2_9:+.2f}$) + Weak-Lensing $S_{{8,\mathrm{{WL}}}} = {S8_WL_MID:.3f}$",
    fontsize=12.4,
)
plt.legend(loc="upper right", fontsize=8.9, framealpha=0.94)
plt.grid(alpha=0.3)
plt.tight_layout()

for fname in ("Growth_Rheological_Separation.pdf", "Growth_Rheological_Separation.png"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("\nSaved 'Growth_Rheological_Separation.pdf' and 'Growth_Rheological_Separation.png'.")
plt.show()
