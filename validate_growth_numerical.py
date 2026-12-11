# Uncomment the line below if running in Google Colab / Jupyter
# !pip install scipy numpy matplotlib

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline

print("--- GROWTH RATE EVOLUTION: ENVIRONMENTAL CONSISTENCY (SEC. 7.6.1) ---")
print("Mechanism: Pure Quadratic Drag (1 + eta^2) Across Voids vs. Collapsing Halos")
print("Engine: Direct-Sum Single-Metric Trajectory (Eqs. 117-122, 132-133)")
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
SIGMA8_PLANCK = 0.8111
OMEGA_R_PHYS = 4.1837e-5

Z_TRANS = 0.641
WIDTH = 0.082
Z_C = 1.0e6
P_C = 0.311608
TAU_CRIT = 1.0 / (2.0 * np.pi)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / 137.0)       # 0.1568315 (Eq. 61)
DELTA_OMEGA = ZETA_SAT / 3.0                    # 0.0522772 (Eq. 104)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)             # 0.9735106 (Eq. 106)

Y_MAX = 0.418 / 2.0                             # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                               # sin(theta_C) (Eq. 97)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)           # 0.177975 (Eq. 98)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)               # 1.216508 (Eq. 99)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO        # 0.1074296 (Sec. 3.2.2)

H_FAST_EXACT = 75.6129
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC           # 73.6100 km s^-1 Mpc^-1 (Eq. 107)
H_LOC_100 = H_LOCAL_EXACT / 100.0
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 true clustering matter (Eq. 103)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                 # 0.322556 kinematic expansion load (Eq. 105)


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

S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
G_POL_0 = 1.0 / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
OR_0_VED = OMEGA_R_PHYS / (H_LOC_100 ** 2)
C_I_VED = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * OR_0_VED
OM_DE_0_VED = (
    1.0 - G_POL_0 * (OM_PHYS_0 + OR_0_VED) - DELTA_OMEGA * S_AT_0 - C_I_VED * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_VED = C_I_VED - OM_DE_0_VED * F_DE_INF
OR_0_PL = OMEGA_R_PHYS / ((H0_PLANCK / 100.0) ** 2)


def E2_ved(z):
    s_val = safe_sigmoid((Z_TRANS - z) / WIDTH)
    gc = 1.0 / (1.0 - DELTA_EFF * (1.0 - s_val))
    gp = 1.0 + (gc - 1.0) / np.sqrt(1.0 + ((1.0 + z) / (1.0 + Z_C)) ** 8)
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
    s_val = safe_sigmoid((Z_TRANS - z) / WIDTH)
    return ZETA_SAT * s_val + (P_C - ZETA_SAT) * 4.0 * s_val * (1.0 - s_val)


# ==========================================
# 3. SELF-CONSISTENT GROWTH SOLVER (VOIDS vs. COLLAPSING HALO INFALL)
# ==========================================
def solve_growth_mode(mode="ved_void"):
    """
    mode='planck':     Standard Planck 2018 flat LCDM (zeta = 0)
    mode='ved_void':   Expanding linear background (theta_grain > 0, Z_eff = 1 + eta^2, Eq. 122)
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
        z_eff = 1.0 + (eta ** 2)  # Pure n = 2 quadratic impedance (Eq. 121)

        e2_0 = E2_ved(z)
        dlnh = 0.5 * (
            np.log(E2_ved(np.exp(-(x + eps)) - 1.0)) - np.log(E2_ved(np.exp(-(x - eps)) - 1.0))
        ) / (2.0 * eps)
        gc = 1.0 / (1.0 - DELTA_EFF * (1.0 - s_val))
        gp = 1.0 + (gc - 1.0) / np.sqrt(1.0 + ((1.0 + z) / (1.0 + Z_C)) ** 8)
        src = 1.5 * gp * OM_PHYS_0 * ((1.0 + z) ** 3) / e2_0
        return [y[1], -(2.0 * z_eff + dlnh) * y[1] + src * y[0]]

    a_init = 1.0e-3
    return solve_ivp(ode, (np.log(a_init), 0.0), [a_init, a_init], dense_output=True, rtol=1e-9, atol=1e-11)


sol_pl = solve_growth_mode("planck")
sol_void = solve_growth_mode("ved_void")
sol_infall = solve_growth_mode("ved_infall")

D0_pl = float(sol_pl.sol(0.0)[0])
D0_void = float(sol_void.sol(0.0)[0])
D0_infall = float(sol_infall.sol(0.0)[0])

# Top-hat sigma_8 normalizations from CMB A_s (Sec. 7.6: 0.8086 fixed-pivot to 0.8169 acoustic-locked)
SIGMA8_VED_PIV = 0.8086
SIGMA8_VED_MID = 0.8169
S8_WL_PIV = SIGMA8_VED_PIV * np.sqrt(OM_PHYS_0 / 0.3)          # 0.768
S8_WL_MID = SIGMA8_VED_MID * np.sqrt(OM_PHYS_0 / 0.3)          # 0.775 (Eq. 118 & Table 3)
SIGMA8_VED_INFALL = SIGMA8_VED_MID * (D0_infall / D0_void)     # Same Epoch I initial amplitude


def eval_fs8_consistent(sol_obj, sigma8_z0, z_val):
    """Continuity-preserving f(z)*sigma_8(z) = d[sigma_8(z)] / d(ln a)."""
    x = -np.log(1.0 + z_val)
    _, dD_dx = sol_obj.sol(x)
    D_0 = sol_obj.sol(0.0)[0]
    return float(sigma8_z0 * (dD_dx / D_0))


# ==========================================
# 4. POINT-BY-POINT RSD & WEAK-LENSING AUDIT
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

print("-" * 76)
print(f"9-Point Subset Chi2 (Fixed-Pivot sigma8=0.809): Planck = {chi2_pl_9:.2f} | VED = {chi2_ved_piv_9:.2f} (Delta = {chi2_ved_piv_9 - chi2_pl_9:+.2f}, Eq. 117 & Tab 8 = -0.08)")
print(f"10-Point Full Chi2  (Fixed-Pivot sigma8=0.809): Planck = {chi2_pl_10:.2f} | VED = {chi2_ved_piv_10:.2f} (Delta = {chi2_ved_piv_10 - chi2_pl_10:+.2f})")
print(f"10-Point Full Chi2  (Peak-Locked sigma8=0.817): Planck = {chi2_pl_10:.2f} | VED = {chi2_ved_mid_10:.2f} (Delta = {chi2_ved_mid_10 - chi2_pl_10:+.2f})")
print(f"Present-Day Growth Rates: f_linear(0) = {f0_void:.3f} (Sec. 7.6.1: 0.493) | f_infall(0) = {f0_infall:.3f} (+2.3% collapsing-halo envelope)")
print(f"Weak-Lensing Observable:  S_8,WL = {S8_WL_MID:.3f} [range {S8_WL_PIV:.3f}-0.778] (DES Y3: 0.776 +/- 0.017)")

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
    label=r"VED Collapsing-Halo Infall Limit ($\theta_{\mathrm{grain}} \leq 0 \Rightarrow \eta \to 0$)",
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
    + rf"Linear RSD Match ($f\sigma_8(0.067) = 0.422$, $\Delta\chi^2 = -0.08$) + Weak-Lensing $S_{{8,\mathrm{{WL}}}} = {S8_WL_MID:.3f}$",
    fontsize=12.4,
)
plt.legend(loc="upper right", fontsize=8.9, framealpha=0.94)
plt.grid(alpha=0.3)
plt.tight_layout()

for fname in ("Growth_Rheological_Separation.pdf", "Growth_Rheological_Separation.png"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("\nSaved 'Growth_Rheological_Separation.pdf' and 'Growth_Rheological_Separation.png'.")
plt.show()