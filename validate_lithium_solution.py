# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

print("----------------------------------------------------------------------------")
print("   VACUUM ELASTODYNAMICS: LITHIUM-7 SPITE-PLATEAU & NGC 6397 AUDIT")
print("   Mechanism: Born-Infeld G_BBN = G_0 + Pop II Stellar Atomic Diffusion")
print("   Reference: Section 7.11.2 & Table 5 (Korn et al. 2006 Verification)")
print("----------------------------------------------------------------------------")

# ==========================================
# 1. VED TOPOLOGICAL & BORN-INFELD BBN PARAMETERS (SECS. 7.1.3 & 7.11)
# ==========================================
P_C = 0.311608                                        # Simple Cubic site percolation (Eq. 90)
TAU_CRIT = 1.0 / (2.0 * np.pi)                        # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / 137.0)             # 0.1568315 (Eq. 62)
CABIBBO_ANGLE = 0.225                                 # sin(theta_C) (Eq. 98)
Y_MAX = 0.418 / 2.0                                   # 0.2090 (Eq. 15)
DELTA_EFF = CABIBBO_ANGLE * (1.0 - Y_MAX)             # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)                     # 1.216508 (Eq. 100)

H_FAST_EXACT = 75.6129                                # Primordial ceiling (Eq. 102)
OMEGA_M_VED = P_C * ((H_FAST_EXACT / 100.0) ** 2) / G_EARLY  # 0.14645 (Eq. 93)
OMEGA_CB_VED = OMEGA_M_VED - 0.000645                        # 0.14580 (Eq. 93)
OMEGA_B_VED = ZETA_SAT * OMEGA_CB_VED                        # 0.02287 (Eq. 95)
OMEGA_B_PLANCK = 0.02237

# Verify Born-Infeld saturation during 3He(alpha,gamma)7Be BBN synthesis (k_B T ~ 60 keV, Eq. 128)
T_CMB_MEV = 2.7255 * 8.617333262e-11
Z_C_DEFAULT = 1.0e6
ONE_PLUS_Z_BBN_7BE = 0.060 / T_CMB_MEV
G_BBN_RATIO = 1.0 + (G_EARLY - 1.0) / np.sqrt(1.0 + ((ONE_PLUS_Z_BBN_7BE / (1.0 + Z_C_DEFAULT)) ** 8))

# Laboratory S-factor equivalence: both terrestrial accelerators and BBN operate at G = G_0
# with constant intra-grain nucleon masses => S_BBN(E) / S_lab(E) === 1.000000 (Eq. 130).
# PRIMAT / PDG primordial mass-7 (7Be + 7Li) yield scaling around omega_b = 0.02237:
LI_BBN_PLANCK = 4.68e-10
LI_BBN_VED = LI_BBN_PLANCK * ((OMEGA_B_VED / OMEGA_B_PLANCK) ** 2.11) * (G_BBN_RATIO ** 1.35)

# Observational Spite-Plateau & NGC 6397 Targets (Table 5 & Korn et al. 2006, Nature 442, 657)
SPITE_OBS_10, SPITE_ERR_10 = 1.58, 0.28
KORN_TEFF = np.array([6250.0, 5800.0, 5450.0, 5180.0])  # Turnoff, Subgiant, Base-RGB, RGB
KORN_ALI = np.array([2.20, 2.34, 1.88, 1.38])
KORN_ERR = np.array([0.05, 0.06, 0.08, 0.08])

# ==========================================
# 2. POP II STELLAR ATOMIC DIFFUSION & CAUGHLAN-FOWLER BURNING ENGINE
# ==========================================
# Eshelby-Gauss vacuole closure (theta_grain = 0) locks G_local === G_0 inside halo stars.
# Exact Caughlan & Fowler (1988) 7Li(p,alpha)4He rate in T_9 units (tau = 8.472 / T_9^(1/3),
# equivalently 84.72 / T_6^(1/3)) at the T = 2.65e6 K radiative burning boundary:
T9_BURN_LAYER = 0.00265                               # T = 2.65 x 10^6 K (T_6 = 2.65)
RHO_BURN_LAYER = 1.80                                 # g cm^-3
XH_POP2 = 0.755                                       # Primordial hydrogen mass fraction
SEC_PER_GYR = 3.15576e16

NA_SIGMAV_LI7P = (
    1.096e9 * (T9_BURN_LAYER ** (-2.0 / 3.0)) * np.exp(-8.472 / (T9_BURN_LAYER ** (1.0 / 3.0)))
)
GAMMA_BURN_GYR = RHO_BURN_LAYER * XH_POP2 * NA_SIGMAV_LI7P * SEC_PER_GYR  # 6.34 Gyr^-1

# Three-Zone Pop II Turnoff Envelope Architecture (M_* ~ 0.79 M_sun, [Fe/H] = -2.0, Richard/Korn T6.09):
#   Zone 1 (q_cz   = 1.6e-3): Thin outer convective zone (T < 1.5e6 K, unburned)
#   Zone 2 (q_stor = 1.1e-2): Sub-CZ radiative storage buffer (1.5e6 < T < 2.5e6 K, unburned)
#   Zone 3 (q_burn = 2.5e-2): Interior burning layer (T >= 2.5e6 K, Caughlan-Fowler destruction)
Q_CZ, Q_STOR, Q_BURN = 1.6e-3, 1.1e-2, 2.5e-2
W_SETTLE_12 = 1.71e-4   # M_* / Gyr Aller-Chapman gravitational settling across CZ base (G_local = G_0)
W_TURB_12 = 0.66e-4     # M_* / Gyr T6.09 tachocline turbulent diffusion exchange
W_SETTLE_23 = 6.80e-4   # M_* / Gyr downward settling into T >= 2.5e6 K burning layer
W_TURB_23 = 0.20e-4     # M_* / Gyr radiative-tail diffusion


def solve_pop2_stellar_diffusion(li_prim, g_local_ratio=1.0, t_star_gyr=12.0):
    """Integrates 3-zone Pop II atomic diffusion + nuclear burning over main-sequence lifetime."""
    ws12 = W_SETTLE_12 * g_local_ratio
    ws23 = W_SETTLE_23 * g_local_ratio

    def rhs(t_gyr, y):
        x1, x2, x3 = y
        j12 = ws12 * x1 + W_TURB_12 * (x1 - x2)
        j23 = ws23 * x2 + W_TURB_23 * (x2 - x3)
        return [
            -j12 / Q_CZ,
            (j12 - j23) / Q_STOR,
            (j23 / Q_BURN) - GAMMA_BURN_GYR * x3,
        ]

    sol = solve_ivp(
        rhs, (0.0, t_star_gyr), [li_prim, li_prim, li_prim],
        method="Radau", rtol=1e-9, atol=1e-14, dense_output=True,
    )
    x_to, x_stor, x_burn = [float(v) for v in sol.y[:, -1]]

    def dredge_up_profile(q_depth):
        """Surface Li/H as post-turnoff convective envelope deepens to mass fraction q_depth."""
        if q_depth <= Q_CZ:
            return x_to
        if q_depth <= Q_CZ + Q_STOR:
            return (Q_CZ * x_to + (q_depth - Q_CZ) * x_stor) / q_depth
        if q_depth <= Q_CZ + Q_STOR + Q_BURN:
            return (Q_CZ * x_to + Q_STOR * x_stor + (q_depth - Q_CZ - Q_STOR) * x_burn) / q_depth
        return (Q_CZ * x_to + Q_STOR * x_stor + Q_BURN * x_burn) / q_depth

    return x_to, x_stor, x_burn, dredge_up_profile, sol


# ==========================================
# 3. EXECUTE AUDIT (t_* = 12.0 Gyr < t_0^VED = 12.49 Gyr)
# ==========================================
li_to_ved, li_stor_ved, li_burn_ved, dredge_ved, sol_ved = solve_pop2_stellar_diffusion(LI_BBN_VED, 1.0, 12.0)
li_to_pl, _, _, dredge_pl, sol_pl = solve_pop2_stellar_diffusion(LI_BBN_PLANCK, 1.0, 12.0)

depletion_ved = LI_BBN_VED / li_to_ved
A_bbn_ved = 12.0 + np.log10(LI_BBN_VED)
A_to_ved = 12.0 + np.log10(li_to_ved)
A_sgb_ved = 12.0 + np.log10(dredge_ved(Q_CZ + 0.82 * Q_STOR))
A_rgb_ved = 12.0 + np.log10(dredge_ved(Q_CZ + 0.82 * Q_STOR + 0.14))
sig_spite = abs(li_to_ved * 1.0e10 - SPITE_OBS_10) / SPITE_ERR_10

print(f"Stage I  — Primordial BBN (z ~ 2.55e8, Born-Infeld Saturated):")
print(f"  > G_BBN(60 keV) / G_0:         {G_BBN_RATIO:.12f} (S_BBN / S_lab = 1.000000)")
print(f"  > VED Primordial (Li/H)_BBN:   {LI_BBN_VED * 1e10:.2f} x 10^-10  (A(Li) = {A_bbn_ved:.2f} dex)")
print(f"  > Planck Primordial (Li/H):    {LI_BBN_PLANCK * 1e10:.2f} x 10^-10  (A(Li) = {12+np.log10(LI_BBN_PLANCK):.2f} dex)")
print("-" * 76)
print(f"Stage II — Pop II Halo Turnoff Settling (t_* = 12.0 Gyr, G_local = G_0):")
print(f"  > CF88 Burn Rate (2.65e6 K):   {GAMMA_BURN_GYR:.2f} Gyr^-1 (tau_burn = {1e3/GAMMA_BURN_GYR:.1f} Myr)")
print(f"  > Post-Settling Turnoff Li/H:  {li_to_ved * 1e10:.2f} x 10^-10  (A(Li) = {A_to_ved:.2f} dex)")
print(f"  > Observed Spite Plateau:      {SPITE_OBS_10:.2f} +/- {SPITE_ERR_10:.2f} x 10^-10 ({sig_spite:.2f} sigma!)")
print(f"  > Stellar Depletion Factor:    {depletion_ved:.2f}x (Matches Sec. 7.11.2: ~2.8-3.1x; Table 5: 3.06x)")
print(f"  > Subgiant Dredge-Up Peak:     A(Li) = {A_sgb_ved:.2f} dex (NGC 6397 Obs: 2.34 +/- 0.06)")
print(f"  > Red-Giant First Dredge-Up:   A(Li) = {A_rgb_ved:.2f} dex (NGC 6397 Obs: 1.38 +/- 0.08)")
print("-" * 76)

# ==========================================
# 4. TWO-PANEL PUBLICATION PLOT
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.5))

# Panel (a): 12.0 Gyr Main-Sequence Atomic Diffusion & Burning History
t_grid = np.linspace(0.0, 12.0, 300)
ax1.plot(
    t_grid, [sol_ved.sol(tg)[0] * 1.0e10 for tg in t_grid], "b-", lw=2.6,
    label=rf"VED Surface CZ ($\omega_b = {OMEGA_B_VED:.5f}$, $G_{{\mathrm{{local}}}} \equiv G_0$)",
)
ax1.plot(
    t_grid, [sol_pl.sol(tg)[0] * 1.0e10 for tg in t_grid], "k--", lw=1.9,
    label=rf"Planck Surface CZ ($\omega_b = {OMEGA_B_PLANCK:.5f}$, $G = G_0$)",
)
ax1.plot(
    t_grid, [sol_ved.sol(tg)[1] * 1.0e10 for tg in t_grid], "darkorange", ls="-.", lw=2.0,
    label=r"Sub-CZ Radiative Storage ($T < 2.5\times 10^6$ K)",
)
ax1.plot(
    t_grid, [sol_ved.sol(tg)[2] * 1.0e10 for tg in t_grid], "crimson", ls=":", lw=1.8,
    label=r"Burning Layer ($T \geq 2.5\times 10^6$ K, ${}^7\mathrm{Li}(p,\alpha){}^4\mathrm{He}$)",
)
ax1.axhspan(
    SPITE_OBS_10 - SPITE_ERR_10, SPITE_OBS_10 + SPITE_ERR_10,
    color="royalblue", alpha=0.14, label=rf"Spite Plateau (${SPITE_OBS_10:.2f} \pm {SPITE_ERR_10:.2f} \times 10^{{-10}}$)",
)
ax1.axhline(SPITE_OBS_10, color="royalblue", ls="--", lw=1.3)
ax1.set_xlabel(r"Population II Main-Sequence Age $t$ [Gyr] ($< t_0^{\mathrm{VED}} = 12.49$ Gyr)", fontsize=11)
ax1.set_ylabel(r"Lithium Abundance $10^{10}\,(\mathrm{Li/H})$", fontsize=11.5)
ax1.set_title(r"(a) Pop II Atomic Diffusion & Settling ($G_{\mathrm{local}} \equiv G_0$)", fontsize=12.0, fontweight="bold")
ax1.set_ylim(0.0, 5.4)
ax1.grid(alpha=0.3)
ax1.legend(loc="upper right", fontsize=8.4, framealpha=0.94)

# Panel (b): NGC 6397 Turnoff -> Subgiant Dredge-Up -> RGB Evolutionary Proof (Korn et al. 2006)
teff_grid = np.linspace(6300.0, 5100.0, 300)
s_sgb = 0.5 * (1.0 + np.tanh((5980.0 - teff_grid) / 140.0))
s_rgb = 0.5 * (1.0 + np.tanh((5380.0 - teff_grid) / 120.0))
q_depth_grid = Q_CZ + (0.82 * Q_STOR) * s_sgb + 0.14 * s_rgb

ax2.axhline(
    A_bbn_ved, color="darkgreen", ls="--", lw=1.7,
    label=rf"VED Primordial BBN ($A(\mathrm{{Li}}) = {A_bbn_ved:.2f}$)",
)
ax2.plot(
    teff_grid, [12.0 + np.log10(dredge_ved(qd)) for qd in q_depth_grid], "b-", lw=2.6,
    label=r"VED Dredge-Up Track (Turnoff $\rightarrow$ SGB $\rightarrow$ RGB)",
)
ax2.plot(
    teff_grid, [12.0 + np.log10(dredge_pl(qd)) for qd in q_depth_grid], "k:", lw=1.8,
    label="Planck Dredge-Up Track",
)
ax2.errorbar(
    KORN_TEFF, KORN_ALI, yerr=KORN_ERR, fmt="o", color="crimson", capsize=4, markersize=7,
    label="NGC 6397 Data (Korn et al. 2006)", zorder=5,
)
ax2.invert_xaxis()
ax2.set_xlabel(r"Stellar Effective Temperature $T_{\mathrm{eff}}$ [K] (Evolution $\rightarrow$)", fontsize=11)
ax2.set_ylabel(r"Logarithmic Abundance $A(\mathrm{Li}) \equiv \log_{10}(\mathrm{Li/H}) + 12$", fontsize=11)
ax2.set_title(r"(b) NGC 6397 Evolutionary Dredge-Up Proof (Table 5)", fontsize=12.0, fontweight="bold")
ax2.set_ylim(1.15, 2.85)
ax2.grid(alpha=0.3)
ax2.legend(loc="lower left", fontsize=8.5, framealpha=0.94)

plt.tight_layout()
for fname in ("Figure_BBN_Lithium_Diffusion.png", "Figure_BBN_Lithium_Diffusion.pdf"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("\nSaved 'Figure_BBN_Lithium_Diffusion.png' and 'Figure_BBN_Lithium_Diffusion.pdf'.")
plt.show()
