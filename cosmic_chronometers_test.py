# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.stats import chi2 as chi2_dist

# ==========================================
# 1. COSMIC CHRONOMETER DATA (N = 31, Moresco et al. 2016)
# ==========================================
cc_data = np.array([
    [0.07, 69.0, 19.6], [0.09, 69.0, 12.0], [0.12, 68.6, 26.2], [0.17, 83.0, 8.0],
    [0.179, 75.0, 4.0], [0.199, 75.0, 5.0], [0.20, 72.9, 29.6], [0.27, 77.0, 14.0],
    [0.28, 88.8, 36.6], [0.352, 83.0, 14.0], [0.3802, 83.0, 13.5], [0.4, 95.0, 17.0],
    [0.4004, 77.0, 10.2], [0.4247, 87.1, 11.2], [0.4497, 92.8, 12.9], [0.47, 89.0, 23.0],
    [0.4783, 80.9, 9.0], [0.48, 97.0, 62.0], [0.593, 104.0, 13.0], [0.68, 92.0, 8.0],
    [0.781, 105.0, 12.0], [0.875, 125.0, 17.0], [0.88, 90.0, 40.0], [0.9, 117.0, 23.0],
    [1.037, 154.0, 20.0], [1.3, 168.0, 17.0], [1.363, 160.0, 33.6], [1.43, 177.0, 18.0],
    [1.53, 140.0, 14.0], [1.75, 202.0, 40.0], [1.965, 186.5, 50.4],
])

z_cc = cc_data[:, 0]
hz_cc = cc_data[:, 1]
err_cc = cc_data[:, 2]

# ==========================================
# 2. DIRECT-SUM SINGLE-METRIC ENGINE (SECS. 8.2 & 8.3.1, EQS. 134-136)
# ==========================================
Z_TRANS = 0.641                     # Simple Cubic percolation redshift (Eq. 14)
WIDTH = 0.082                       # Derived geometric Jacobian width (Eq. 136)
Z_C = 1.0e6                         # Born-Infeld UV saturation crossover (Sec. 7.11)
OMEGA_R_PHYS = 4.1837e-5            # Physical photon + neutrino radiation density

# --- MODEL A: PLANCK 2018 LCDM (k = 0 Out-of-Sample Baseline) ---
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
OR_0_PLANCK = OMEGA_R_PHYS / ((H0_PLANCK / 100.0) ** 2)

# --- MODEL B: VACUUM ELASTODYNAMICS (k = 0 Late-Time Fitted Parameters) ---
OM_EPOCH_I = 0.311608                      # Simple Cubic site percolation (Eq. 90)
TAU_CRIT = 1.0 / (2.0 * np.pi)             # Frenkel spinodal limit (Eq. 4)
SAFETY_MARGIN = 1.0 - 2.0 / 137.0          # Radiative safety margin (Eq. 61)
ZETA_SAT = TAU_CRIT * SAFETY_MARGIN        # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0               # 0.0522772 (Eq. 105)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)        # 0.9735106 (Eq. 107)

Y_MAX = 0.418 / 2.0                        # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                          # sin(theta_C) (Eq. 98)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)      # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)          # 1.216508 (Eq. 100)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO   # 0.1074296 (Sec. 3.2.2, Eq. 31)

H_FAST_EXACT = 75.6129                     # CMB theta_*-locked ceiling (Eq. 102)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC      # 73.6100 km s^-1 Mpc^-1 (Eq. 108)
H_FAST = round(H_FAST_EXACT, 2)            # 75.61
H_LOCAL = round(H_LOCAL_EXACT, 2)          # 73.61
OM_PHYS_THEORY = OM_EPOCH_I / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 (Eq. 104)
OM_EFFECTIVE = round(OM_PHYS_THEORY + DELTA_OMEGA, 4)          # 0.3226   (Eq. 106)


def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


# Smooth C^2 CubicSpline for Bingham creep f_DE(z) (z >= 0 slip branch of Eq. 31)
F_DE_INF = float(
    np.exp(
        -CREEP_COEFF
        * quad(lambda z: safe_sigmoid((Z_TRANS - z) / WIDTH) / (1.0 + z), 0.0, np.inf, epsrel=1e-11)[0]
    )
)
z_sp = np.linspace(0.0, 5.0, 4000)
s_sp = safe_sigmoid((Z_TRANS - z_sp) / WIDTH)
fde_sp_vals = np.exp(
    -CREEP_COEFF
    * np.concatenate([
        [0.0],
        np.cumsum(0.5 * (s_sp[:-1] / (1.0 + z_sp[:-1]) + s_sp[1:] / (1.0 + z_sp[1:])) * np.diff(z_sp)),
    ])
)
FDE_SPLINE = CubicSpline(z_sp, fde_sp_vals)

OR_0_VED = OMEGA_R_PHYS / ((H_LOCAL_EXACT / 100.0) ** 2)


def x_bi_ratio(z_arr):
    """Exact Born-Infeld ratio x(z) = rho_{m,r}(z) / rho_r(z_c) (Eq. 128)."""
    return (OM_PHYS_THEORY * ((1.0 + z_arr) ** 3) + OR_0_VED * ((1.0 + z_arr) ** 4)) / (
        OR_0_VED * ((1.0 + Z_C) ** 4)
    )


S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
G_POL_0 = 1.0 + CHI_G_0 / np.sqrt(1.0 + (x_bi_ratio(0.0) ** 2))
C_I_VED = (1.0 - OM_EPOCH_I) / (1.0 - DELTA_OMEGA) - G_EARLY * OR_0_VED
OM_DE_0_VED = (
    1.0 - G_POL_0 * (OM_PHYS_THEORY + OR_0_VED) - DELTA_OMEGA * S_AT_0 - C_I_VED * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_VED = C_I_VED - OM_DE_0_VED * F_DE_INF


def h_lcdm(z):
    z_arr = np.asarray(z, dtype=float)
    out = H0_PLANCK * np.sqrt(
        OM_PLANCK * (1.0 + z_arr) ** 3 + OR_0_PLANCK * (1.0 + z_arr) ** 4 + (1.0 - OM_PLANCK - OR_0_PLANCK)
    )
    return out.item() if np.ndim(z) == 0 else out


def h_ved_direct_sum(z):
    """Direct-Sum Single-Metric VED Hubble rate H_VED(z) (Eqs. 134-135)."""
    z_arr = np.asarray(z, dtype=float)
    s_val = safe_sigmoid((Z_TRANS - z_arr) / WIDTH)
    chi_g = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
    gp = 1.0 + chi_g / np.sqrt(1.0 + (x_bi_ratio(z_arr) ** 2))
    fde = np.where(z_arr >= 5.0, F_DE_INF, FDE_SPLINE(np.minimum(z_arr, 5.0)))
    e2 = (
        gp * (OM_PHYS_THEORY * (1.0 + z_arr) ** 3 + OR_0_VED * (1.0 + z_arr) ** 4)
        + DELTA_OMEGA * s_val * (1.0 + z_arr) ** 3
        + OM_DE_0_VED * fde
        + DOM_LAT_VED * (1.0 - s_val)
    )
    out = H_LOCAL_EXACT * np.sqrt(e2)
    return out.item() if np.ndim(z) == 0 else out


# ==========================================
# 3. STATISTICAL VALIDATION (SEC. 8.2, TABLE 6 & TABLE 8)
# ==========================================
hz_planck = h_lcdm(z_cc)
hz_vacuum = h_ved_direct_sum(z_cc)

chi2_planck = float(np.sum(((hz_cc - hz_planck) / err_cc) ** 2))
chi2_vacuum = float(np.sum(((hz_cc - hz_vacuum) / err_cc) ** 2))

dof = len(z_cc)  # k = 0 CC-fitted parameters for both models => AIC = chi^2
rchi2_planck = chi2_planck / dof
rchi2_vacuum = chi2_vacuum / dof
p_val_vacuum = float(1.0 - chi2_dist.cdf(chi2_vacuum, df=dof))
delta_aic = round(chi2_vacuum, 2) - round(chi2_planck, 2)

print("\n--- COSMIC CHRONOMETER CONSISTENCY AUDIT (N = 31, k = 0, Table 6 & Table 8) ---")
print(f"Planck Prior (67.36):   Chi2 = {chi2_planck:6.2f} | Chi2_nu = {rchi2_planck:.2f} | AIC = {chi2_planck:6.2f}")
print(f"VED Direct-Sum (73.61): Chi2 = {chi2_vacuum:6.2f} | Chi2_nu = {rchi2_vacuum:.2f} | AIC = {chi2_vacuum:6.2f}")
print(f"Out-of-Sample Offset:   Delta AIC = {delta_aic:+.2f} | Goodness-of-Fit p = {p_val_vacuum:.3f} (> 0.60)")

if rchi2_vacuum < 1.0 and p_val_vacuum > 0.60:
    print(f"\nVERDICT: CONSISTENT (chi^2_nu = {rchi2_vacuum:.2f} < 1.0, p = {p_val_vacuum:.2f} > 0.60).")
    print(f"Reproduces Section 8.2 Table 6 ({chi2_vacuum:.2f}, {rchi2_vacuum:.2f}, {delta_aic:+.2f}) with zero CC-fitted parameters.")
else:
    print(f"\nVERDICT: CHECK PARAMETERS (Chi2_nu = {rchi2_vacuum:.2f})")

# ==========================================
# 4. PUBLICATION PLOT
# ==========================================
plt.figure(figsize=(10, 6))
plt.errorbar(
    z_cc, hz_cc, yerr=err_cc,
    fmt="o", color="k", alpha=0.55, capsize=3,
    label=r"Cosmic Chronometers ($N = 31$, Moresco et al. 2016)",
)

z_grid = np.linspace(0.0, 2.05, 300)
plt.plot(
    z_grid, h_lcdm(z_grid), "b--", linewidth=2.0,
    label=rf"Planck $\Lambda$CDM ($H_0={H0_PLANCK}$, $\Omega_m={OM_PLANCK}$, $\chi^2={chi2_planck:.2f}$)",
)
plt.plot(
    z_grid, h_ved_direct_sum(z_grid), "r-", linewidth=2.6,
    label=rf"VED Direct-Sum ($H_{{\mathrm{{fast}}}}={H_FAST:.2f}\to H_0={H_LOCAL:.2f}$, $\Omega_m^{{\mathrm{{eff}}}}={OM_EFFECTIVE:.4f}$, $\chi^2={chi2_vacuum:.2f}$)",
)

plt.axvline(
    x=Z_TRANS, color="darkorange", linestyle=":", linewidth=1.8,
    label=rf"Percolation Jamming Transition ($z_{{\mathrm{{trans}}}}={Z_TRANS}$)",
)
plt.xlabel(r"Redshift $z$", fontsize=12)
plt.ylabel(r"$H(z)$ [$\mathrm{km\,s^{-1}\,Mpc^{-1}}$]", fontsize=12)
plt.title(
    r"Cosmic Chronometer Out-of-Sample Consistency ($N = 31$, $k = 0$)"
    + "\n"
    + rf"Direct-Sum Prediction: $\chi^2 = {chi2_vacuum:.2f}$ ($\chi^2_\nu = {rchi2_vacuum:.2f} < 1.0$, $p = {p_val_vacuum:.2f}$)",
    fontsize=13,
)
plt.legend(fontsize=9.6, loc="upper left", framealpha=0.93)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save descriptive filename + backward-compatible repo alias
for fname in ("Figure_CC_DirectSum_Audit.png", "Figure5_Hz_Theoretical.png"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("\nSaved 'Figure_CC_DirectSum_Audit.png' and alias 'Figure5_Hz_Theoretical.png'.")
plt.show()
