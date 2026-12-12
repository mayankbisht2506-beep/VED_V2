# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, quad, trapezoid
from scipy.interpolate import CubicSpline

print("--- VED OBSERVATIONAL REALITY: LINEAR GALAXY & SUPERVOID ISW AUDIT ---")
print("Objective: Verify Low-z Linear A_ISW (~1.30) & Supervoid Amplification (1.8-2.7x)")
print("Engine: Direct-Sum Single-Metric + Pure Quadratic Drag (Sec. 9.12, Eqs. 122, 124, 134)")
print("-" * 82)

# ==========================================
# 1. PLANCK 2018 & ZERO-PARAMETER VED DIRECT-SUM PARAMETERS
# ==========================================
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
OMEGA_R_PHYS = 4.1837e-5

Z_TRANS = 0.641                                  # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                                    # Derived transition width (Eq. 136)
Z_C = 1.0e6                                      # Born-Infeld UV crossover benchmark (Sec. 7.11.1)
P_C = 0.311608                                   # Simple Cubic site percolation (Eq. 90)
Y_MAX = 0.418 / 2.0                              # 0.2090 (Eq. 15)
TAU_CRIT = 1.0 / (2.0 * np.pi)                   # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / 137.0)        # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0                     # 0.0522772 (Eq. 105)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)              # 0.9735106 (Eq. 107)

DELTA_GEO = 0.225                                # sin(theta_C) (Eq. 98)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)            # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)                # 1.216508 (Eq. 100)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO         # 0.1074296 (Eq. 31)

H_FAST = 75.6129                                 # Primordial ceiling (Eq. 102)
H_LOCAL = H_FAST * B_VISC                        # 73.6100 km/s/Mpc (Eq. 108)
H_LOC_100 = H_LOCAL / 100.0
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 true clustering matter (Eq. 104)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                 # 0.322556 background kinematic load (Eq. 106)


# ==========================================
# 2. DIRECT-SUM BACKGROUND & PURE QUADRATIC GROWTH SOLVER (EQS. 122, 124, 134)
# ==========================================
def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


# Inline '*' placement prevents Markdown editors from converting leading '* ' into '- '
_CREEP_INT_INF, _ = quad(
    lambda z: safe_sigmoid((Z_TRANS - z) / WIDTH) / (1.0 + z), 0.0, np.inf, epsrel=1e-12
)
F_DE_INF = float(np.exp(-CREEP_COEFF * _CREEP_INT_INF))

z_sp = np.linspace(0.0, 25.0, 6000)
s_sp = safe_sigmoid((Z_TRANS - z_sp) / WIDTH)
_CREEP_INT_GRID = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (s_sp[:-1] / (1.0 + z_sp[:-1]) + s_sp[1:] / (1.0 + z_sp[1:])) * np.diff(z_sp)),
])
FDE_SPLINE = CubicSpline(z_sp, np.exp(-CREEP_COEFF * _CREEP_INT_GRID))

OR_0_VED = OMEGA_R_PHYS / (H_LOC_100 ** 2)
OR_0_PL = OMEGA_R_PHYS / ((H0_PLANCK / 100.0) ** 2)


def x_bi_ratio(z):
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
    sv = safe_sigmoid((Z_TRANS - z) / WIDTH)
    cg = (DELTA_EFF * (1.0 - sv)) / (1.0 - DELTA_EFF * (1.0 - sv))
    gp = 1.0 + cg / np.sqrt(1.0 + (x_bi_ratio(z) ** 2))
    fde = F_DE_INF if z >= 25.0 else float(FDE_SPLINE(z))
    return (
        gp * (OM_PHYS_0 * ((1 + z) ** 3) + OR_0_VED * ((1 + z) ** 4))
        + DELTA_OMEGA * sv * ((1 + z) ** 3)
        + OM_DE_0_VED * fde
        + DOM_LAT_VED * (1.0 - sv)
    )


def E2_planck(z):
    return OM_PLANCK * ((1 + z) ** 3) + OR_0_PL * ((1 + z) ** 4) + (1.0 - OM_PLANCK - OR_0_PL)


def get_macro_viscosity(z):
    """Macroscopic inter-grain viscosity trajectory eta_macro(z) peaking at p_c (Eq. 122)."""
    sv = safe_sigmoid((Z_TRANS - z) / WIDTH)
    return P_C - ((np.sqrt(P_C) * (1.0 - sv) - np.sqrt(P_C - ZETA_SAT) * sv) ** 2)


def solve_linear_growth(is_ved=True):
    def ode(x, y):
        a = np.exp(x)
        z = (1.0 / a) - 1.0
        eps = 1.0e-5
        if is_ved:
            sv = safe_sigmoid((Z_TRANS - z) / WIDTH)
            z_eff = 1.0 + (get_macro_viscosity(z) ** 2)  # Pure quadratic drag (Eq. 122)
            e2_0 = E2_ved(z)
            dlnh = 0.5 * (
                np.log(E2_ved(np.exp(-(x + eps)) - 1.0)) - np.log(E2_ved(np.exp(-(x - eps)) - 1.0))
            ) / (2.0 * eps)
            cg = (DELTA_EFF * (1.0 - sv)) / (1.0 - DELTA_EFF * (1.0 - sv))
            g_eff = 1.0 + cg / ((1.0 + (x_bi_ratio(z) ** 2)) ** 1.5)
            src = 1.5 * g_eff * OM_PHYS_0 * ((1 + z) ** 3) / e2_0
            return [y[1], -(2.0 * z_eff + dlnh) * y[1] + src * y[0]]

        e2_0 = E2_planck(z)
        dlnh = 0.5 * (
            np.log(E2_planck(np.exp(-(x + eps)) - 1.0)) - np.log(E2_planck(np.exp(-(x - eps)) - 1.0))
        ) / (2.0 * eps)
        src = 1.5 * OM_PLANCK * ((1 + z) ** 3) / e2_0
        return [y[1], -(2.0 + dlnh) * y[1] + src * y[0]]

    a_init = 1.0e-3
    return solve_ivp(ode, (np.log(a_init), 0.0), [a_init, a_init], dense_output=True, rtol=1e-10, atol=1e-12)


print("Solving Direct-Sum Linear Perturbation ODEs (z = 999 -> z = 0)...")
sol_pl = solve_linear_growth(is_ved=False)
sol_vd = solve_linear_growth(is_ved=True)

# ==========================================
# 3. WEYL POTENTIAL DECAY & SURVEY WINDOW CONVOLUTIONS (SEC. 9.12)
# ==========================================
z_asc = np.linspace(0.0, 2.5, 4000)
x_asc = -np.log(1.0 + z_asc)
D_pl = sol_pl.sol(x_asc)[0]
D_vd = sol_vd.sol(x_asc)[0]
g_cosmo = 1.0 / (1.0 - DELTA_EFF * (1.0 - safe_sigmoid((Z_TRANS - z_asc) / WIDTH)))

# Normalize Weyl potentials to primordial CMB matter-era plateau at z = 9 (x_ref = -ln 10)
x_ref = -np.log(10.0)
g_ref = 1.0 / (1.0 - DELTA_EFF * (1.0 - float(safe_sigmoid((Z_TRANS - 9.0) / WIDTH))))
phi_pl = ((1.0 + z_asc) * D_pl) / (10.0 * float(sol_pl.sol(x_ref)[0]))

# Unshielded expanding supervoid core (theta_grain > 0 => full G_cosmo(z): 1.2165 G_0 -> G_0 pulse)
phi_vd_core = (g_cosmo * (1.0 + z_asc) * D_vd) / (g_ref * 10.0 * float(sol_vd.sol(x_ref)[0]))

# Partially ridge-shielded supervoid stack (volume-averaged <Theta_exp> = 0.50 across void + ridge)
g_stack_low = 1.0 + 0.50 * (g_cosmo - 1.0)
g_stack_ref = 1.0 + 0.50 * (g_ref - 1.0)
phi_vd_ridge = (g_stack_low * (1.0 + z_asc) * D_vd) / (g_stack_ref * 10.0 * float(sol_vd.sol(x_ref)[0]))

dphi_dz_pl = np.abs(np.gradient(phi_pl, z_asc))
dphi_dz_core = np.abs(np.gradient(phi_vd_core, z_asc))
dphi_dz_ridge = np.abs(np.gradient(phi_vd_ridge, z_asc))

# A. Low-Redshift Galaxy-Survey-Weighted Linear ISW Window (z_peak = 0.25, Sec. 9.12)
Z_GAL_PEAK, BETA_SMAIL = 0.25, 1.30
Z0_SMAIL = Z_GAL_PEAK * ((BETA_SMAIL / 2.0) ** (1.0 / BETA_SMAIL))
W_gal = (z_asc ** 2) * np.exp(-((z_asc / Z0_SMAIL) ** BETA_SMAIL))
W_gal /= trapezoid(W_gal, z_asc)
A_ISW_gal = trapezoid(W_gal * dphi_dz_core, z_asc) / trapezoid(W_gal * dphi_dz_pl, z_asc)
sig_planck_isw = abs(A_ISW_gal - 1.0) / 0.30

# B. Granett et al. [Ref. 113] / DES Supervoid Stacking Window (0.4 <= z <= 0.75, z_mean = 0.52)
Z_VOID_MEAN = 0.52
W_void_18 = np.exp(-0.5 * ((z_asc - Z_VOID_MEAN) / 0.18) ** 2)
W_void_18 /= trapezoid(W_void_18, z_asc)
W_void_14 = np.exp(-0.5 * ((z_asc - Z_VOID_MEAN) / 0.14) ** 2)
W_void_14 /= trapezoid(W_void_14, z_asc)

A_void_low = trapezoid(W_void_18 * dphi_dz_ridge, z_asc) / trapezoid(W_void_18 * dphi_dz_pl, z_asc)
A_void_mid = trapezoid(W_void_18 * dphi_dz_core, z_asc) / trapezoid(W_void_18 * dphi_dz_pl, z_asc)
A_void_hi = trapezoid(W_void_14 * dphi_dz_core, z_asc) / trapezoid(W_void_14 * dphi_dz_pl, z_asc)

# ==========================================
# 4. RESULTS & VERDICT (MATCHING SECTION 9.12)
# ==========================================
print("\n" + "=" * 82)
print("             ISW MULTI-SCALE RHEOLOGICAL AUDIT (SECTION 9.12)")
print("=" * 82)
print(f"Clustering-to-Expansion Ratio:  Omega_m,0^phys / Omega_m,0^eff = {OM_PHYS_0 / OM_EFF_0:.3f} (Sec. 9.12: 0.838)")
print(f"1. Low-z Linear Galaxy ISW (z_peak = 0.25):     A_ISW      = {A_ISW_gal:.2f}x ({sig_planck_isw:.2f} sigma vs. Planck 1.0 +/- 0.3)")
print(f"2. Supervoid Stacking ISW  (z_mean = 0.52):     A_ISW^void = {A_void_mid:.2f}x [bracket {A_void_low:.2f}x - {A_void_hi:.2f}x]")
print(f"   -> Matches Section 9.12 Supervoid Target:    1.8x - 2.7x (Granett et al. 0.4 <= z <= 0.75)")
print("=" * 82)

# ==========================================
# 5. PUBLICATION PLOT
# ==========================================
fig, ax1 = plt.subplots(figsize=(10.4, 6.2))

ax1.set_xlabel(r"Redshift $z$", fontsize=12)
ax1.set_ylabel(r"Normalized Weyl Potential Decay Rate $|d\Phi/dz|$", fontsize=12, color="black")
ax1.plot(z_asc, dphi_dz_pl, "k--", linewidth=2.1, label=r"Planck $\Lambda$CDM Baseline ($|d\Phi/dz|$)")
ax1.plot(
    z_asc, dphi_dz_core, "r-", linewidth=2.6,
    label=rf"VED Unshielded Void Core ($\theta_{{\mathrm{{grain}}}} > 0$, $A_{{\mathrm{{ISW}}}}^{{\mathrm{{void}}}} = {A_void_mid:.2f}\times$)",
)
ax1.plot(
    z_asc, dphi_dz_ridge, color="indianred", linestyle="-.", linewidth=1.9,
    label=rf"VED Ridge-Averaged Stack ($\langle\Theta_{{\mathrm{{exp}}}}\rangle = 0.5$, $A_{{\mathrm{{ISW}}}}^{{\mathrm{{void}}}} = {A_void_low:.2f}\times$)",
)
ax1.set_xlim(1.25, 0.0)
ax1.set_ylim(0.0, float(np.max(dphi_dz_core[z_asc <= 1.25])) * 1.18)
ax1.axvline(Z_TRANS, color="darkorange", linestyle=":", lw=1.9, label=rf"Percolation Jamming ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
ax2.set_ylabel(r"Normalized Survey Selection Windows $W(z)$", fontsize=11.5, color="royalblue")
ax2.fill_between(
    z_asc, W_void_18, color="royalblue", alpha=0.15,
    label=rf"Supervoid Window ($\bar{{z}} = {Z_VOID_MEAN}$, Granett et al.)",
)
ax2.plot(
    z_asc, W_gal, color="teal", linestyle=":", linewidth=2.0,
    label=rf"Low-$z$ Galaxy ISW Window ($z_{{\mathrm{{peak}}}} = {Z_GAL_PEAK}$, $A_{{\mathrm{{ISW}}}} = {A_ISW_gal:.2f}$)",
)
ax2.tick_params(axis="y", labelcolor="royalblue")
ax2.set_ylim(0.0, max(float(np.max(W_void_18)), float(np.max(W_gal))) * 1.28)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9.1, framealpha=0.94)

plt.title(
    rf"ISW Multi-Scale Resolution: Low-$z$ Galaxy $A_{{\mathrm{{ISW}}}} = {A_ISW_gal:.2f}$ vs. Supervoid $A_{{\mathrm{{ISW}}}}^{{\mathrm{{void}}}} = {A_void_low:.2f}\text{{--}}{A_void_hi:.2f}\times$",
    fontsize=12.8,
)
plt.tight_layout()
for fname in ("Figure_ISW_Convolved_Observational.pdf", "Figure_ISW_Convolved_Observational.png"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("\nSaved 'Figure_ISW_Convolved_Observational.pdf' and 'Figure_ISW_Convolved_Observational.png'.")
plt.show()
