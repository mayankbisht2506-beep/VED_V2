# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

print("--- VACUUM ELASTODYNAMICS: PHASE TRANSITION EVOLUTION ---")
print("Engine: Continuous Direct-Sum Single-Metric Trajectory (Secs. 7.2 & 8.3.1, Eqs. 134-135)")
print("-" * 76)

# ==========================================
# 1. PARAMETERS (Planck 2018 vs. Zero-Parameter VED Direct-Sum)
# ==========================================
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
H0_SHOES = 73.04
OMEGA_R_PHYS = 4.1837e-5

# VED Topological & Rheological Invariants (Secs. 2.4-2.5, 5.1, 7.1-7.2 & 8.3.1)
P_C = 0.311608                              # Simple Cubic site percolation (Eq. 90)
Y_MAX = 0.418 / 2.0                         # 0.2090 (Eq. 15)
Z_TRANS = 0.641                             # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                               # Derived geometric Jacobian width (Eq. 136)
Z_C = 1.0e6                                 # Born-Infeld UV crossover benchmark (Sec. 7.11.1)

TAU_CRIT = 1.0 / (2.0 * np.pi)              # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / 137.0)   # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0                # 0.0522772 pinned counter-load (Eq. 105)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)         # 0.9735106 viscous braking factor (Eq. 107)

DELTA_GEO = 0.225                           # sin(theta_C) (Eq. 98)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)       # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)           # 1.216508 (Eq. 100)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO    # 0.1074296 (Sec. 3.2.2, Eq. 31)

H_FAST_EXACT = 75.6129                      # Primordial superfluid ceiling (Eq. 102)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC       # 73.6100 km s^-1 Mpc^-1 (Eq. 108)
H_FAST = round(H_FAST_EXACT, 2)             # 75.61
H_OBS = round(H_LOCAL_EXACT, 2)             # 73.61
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.2703 true clustering matter (Eq. 104)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                 # 0.3226 effective late-time load (Eq. 106)


# ==========================================
# 2. DIRECT-SUM SINGLE-METRIC ENGINE (EQS. 134-135)
# ==========================================
def get_sigmoid(z):
    """Smooth C^inf percolation profile S(z) used across the Direct-Sum & MCMC pipeline."""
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

OR_0_VED = OMEGA_R_PHYS / ((H_LOCAL_EXACT / 100.0) ** 2)
OR_0_PL = OMEGA_R_PHYS / ((H0_PLANCK / 100.0) ** 2)


def x_bi_ratio(z_arr):
    return (OM_PHYS_0 * ((1.0 + z_arr) ** 3) + OR_0_VED * ((1.0 + z_arr) ** 4)) / (
        OR_0_VED * ((1.0 + Z_C) ** 4)
    )


S_AT_0 = float(get_sigmoid(0.0))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
G_POL_0 = 1.0 + CHI_G_0 / np.sqrt(1.0 + (x_bi_ratio(0.0) ** 2))
C_I_VED = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * OR_0_VED
OM_DE_0_VED = (
    1.0 - G_POL_0 * (OM_PHYS_0 + OR_0_VED) - DELTA_OMEGA * S_AT_0 - C_I_VED * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_VED = C_I_VED - OM_DE_0_VED * F_DE_INF


def get_hubble_evolution(z_array):
    z_arr = np.asarray(z_array, dtype=float)

    # 1. Planck 2018 Baseline (Standard LCDM with radiation omega_r)
    H_lcdm = H0_PLANCK * np.sqrt(
        OM_PLANCK * ((1.0 + z_arr) ** 3) + OR_0_PL * ((1.0 + z_arr) ** 4) + (1.0 - OM_PLANCK - OR_0_PL)
    )

    # 2. SH0ES Local Distance-Ladder Reference (Riess et al. 2022)
    H_shoes = H0_SHOES * np.sqrt(0.30 * ((1.0 + z_arr) ** 3) + 0.70)

    # 3. Unbraked Epoch I Superfluid Trajectory (H_fast = 75.61, Omega_m^(I) = p_c = 0.3116)
    or_fast = G_EARLY * OMEGA_R_PHYS / ((H_FAST_EXACT / 100.0) ** 2)
    H_superfluid = H_FAST_EXACT * np.sqrt(
        P_C * ((1.0 + z_arr) ** 3) + or_fast * ((1.0 + z_arr) ** 4) + (1.0 - P_C - or_fast)
    )

    # 4. Exact Direct-Sum VED Trajectory (Eqs. 134-135)
    s_val = get_sigmoid(z_arr)
    chi_g = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
    gp = 1.0 + chi_g / np.sqrt(1.0 + (x_bi_ratio(z_arr) ** 2))
    fde = np.where(z_arr >= 25.0, F_DE_INF, FDE_SPLINE(np.minimum(z_arr, 25.0)))
    e2_ved = (
        gp * (OM_PHYS_0 * ((1.0 + z_arr) ** 3) + OR_0_VED * ((1.0 + z_arr) ** 4))
        + DELTA_OMEGA * s_val * ((1.0 + z_arr) ** 3)
        + OM_DE_0_VED * fde
        + DOM_LAT_VED * (1.0 - s_val)
    )
    H_vacuum = H_LOCAL_EXACT * np.sqrt(e2_ved)

    return H_vacuum, H_lcdm, H_shoes, H_superfluid


# ==========================================
# 3. GENERATE & PLOT
# ==========================================
z_eval = np.linspace(0.0, 2.5, 500)
H_vac, H_lcdm, H_shoes, H_sf = get_hubble_evolution(z_eval)

print("\n--- DIRECT-SUM TRANSITION DIAGNOSTICS (Secs. 7.2 & 8.3.1) ---")
print(f"H0 (Planck 2018 Base):      {H_lcdm[0]:.2f} km/s/Mpc")
print(f"H_fast (Epoch I Ceiling):   {H_FAST:.2f} km/s/Mpc ({H_FAST_EXACT:.4f}, Eq. 102)")
print(f"H0 (VED Viscous Terminal):  {H_vac[0]:.2f} km/s/Mpc (Target: {H_OBS:.2f}, Eq. 108)")
print(f"Percolation Transition:     z_trans = {Z_TRANS} +/- {WIDTH} (Eqs. 14, 136)")
print(f"Late-Time Density Split:    Omega_m^phys = {OM_PHYS_0:.4f} + Delta_Omega = {DELTA_OMEGA:.4f} -> Omega_m^eff = {OM_EFF_0:.4f}")
print(f"Boundary-Matched Latent:    Omega_DE,0 = {OM_DE_0_VED:.4f} | Delta_Omega_lat = {DOM_LAT_VED:+.4f} (Eq. 135)")
print("-" * 76)

plt.figure(figsize=(10, 6))

plt.plot(z_eval, H_lcdm, "k--", lw=2.0, label=rf"Planck 2018 $\Lambda$CDM ($H_0 = {H0_PLANCK}$, $\Omega_m = {OM_PLANCK}$)")
plt.plot(z_eval, H_shoes, "g:", lw=2.0, label=rf"SH0ES Distance Ladder ($H_0 = {H0_SHOES} \pm 1.04$)")
plt.plot(
    z_eval, H_sf, color="darkorange", ls="-.", lw=1.7, alpha=0.85,
    label=rf"Unbraked Epoch I Superfluid ($H_{{\mathrm{{fast}}}} = {H_FAST:.2f}$, $\Omega_m^{{(I)}} = {P_C:.4f}$)",
)
plt.plot(
    z_eval, H_vac, "r-", lw=2.8,
    label=rf"VED Direct-Sum Trajectory ($H_0 = {H_vac[0]:.2f}$, $\Omega_m^{{\mathrm{{eff}}}} = {OM_EFF_0:.4f}$)",
)

plt.axvspan(Z_TRANS - WIDTH, Z_TRANS + WIDTH, color="red", alpha=0.10,
            label=rf"Percolation Jamming Window ($z_{{\mathrm{{trans}}}} = {Z_TRANS} \pm {WIDTH}$)")
plt.axvline(Z_TRANS, color="red", linestyle=":", alpha=0.55)

plt.xlabel(r"Redshift $z$", fontsize=12)
plt.ylabel(r"$H(z)$ [$\mathrm{km\,s^{-1}\,Mpc^{-1}}$]", fontsize=12)
plt.title(rf"Vacuum Elastodynamics: Direct-Sum Percolation Braking Across $z_{{\mathrm{{trans}}}} = {Z_TRANS}$", fontsize=13.5)
plt.legend(loc="upper left", fontsize=9.8, framealpha=0.94)
plt.xlim(0.0, 2.0)
plt.ylim(60.0, 235.0)
plt.grid(alpha=0.3)

plt.tight_layout()
for fname in ("Hubble_Transition_Updated.pdf", "Hubble_Transition_Updated.png"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("\nPlot saved as 'Hubble_Transition_Updated.pdf' and 'Hubble_Transition_Updated.png'.")
plt.show()
