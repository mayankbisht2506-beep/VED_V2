#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy matplotlib

import sys
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v11): SECTION 7.4 (FIGURE 2) RHEOLOGICAL TIMELINE
# Synchronized with main_updated_v6_8-v11.tex:
#   - Sec. 2.4-2.5 (Eqs. 13-15): Equal-time SC percolation p_c = 0.311608
#     (z_trans = 0.641) & Macroscopic Yield Coefficient Y_max = beta_p / 2 = 0.2090
#   - Sec. 3.2.2-3.2.3 (Eqs. 26-29): Bingham pinned-enthalpy NEC cap
#     (a_NEC,pin ~ 1.28, Omega_DE,inf ~ 0.720) & Monkman-Grant Big Flip (~291 Gyr),
#     contrasted with C^inf Two-Branch Zener thawing (w_DE(0) in [-0.931, -0.922],
#     eternal de Sitter equilibration Omega_DE,inf ~ 0.344-0.384) and frictionless
#     Thin-Seam Pure Elastic tension (w === -1, eta_macro === 0)
#   - Sec. 4.1 (Eq. 38) & Sec. 5.1 (Eqs. 45-46): Top-down Thomson RG endpoint
#     alpha_IR^-1 = 137.035999, Frenkel limit tau_crit = 1/(2*pi) = 0.159155,
#     and Vacuum Saturation Load zeta_sat = tau_crit * (1 - 2*alpha_IR) = 0.156832
#   - Sec. 7.4 (Eqs. 86-87), Sec. 7.6 (Eq. 90), Sec. 7.7 (Eq. 93) & Sec. 7.10.4:
#     C^inf quadratic-drag viscosity trajectory eta_macro(S) -> S_8,WL ~ 0.773
#     (Static Thick-Seam Bingham) / 0.791-0.793 (k=0 Thin-Seam Two-Branch Zener)
# =============================================================================

ALPHA_IR_INV = 137.035999                      # Frozen Thomson RG endpoint (Sec. 4.1, Eq. 38)
P_C = 0.311608                                 # Simple Cubic percolation peak (zeta_peak, Eq. 86)
Y_MAX = 0.418 / 2.0                            # 0.2090 Macroscopic Geometric Yield Limit (Eq. 15)
TAU_CRIT = 1.0 / (2.0 * np.pi)                 # 0.159155 Frenkel Spinodal Stress Limit (Eqs. 4, 45)
PAIR_POL_MARGIN = 1.0 - 2.0 / ALPHA_IR_INV     # 0.985405 (98.54% Pair-Polarization Margin, Sec. 5.1)
ZETA_SAT = TAU_CRIT * PAIR_POL_MARGIN          # 0.156832 Vacuum Saturation Load (Eqs. 46, 87)
DELTA_OMEGA_PIN = ZETA_SAT / 3.0               # 0.052277 3D Pinned Dislocation Load (Sec. 7.2.3, Eq. 76)

T_PEAK = 40.5
T_RUPTURE = 88.5
T_END = 102.5
S_PEAK = np.sqrt(P_C) / (np.sqrt(P_C) + np.sqrt(P_C - ZETA_SAT))

# Real-analytic C^inf rate interpolation (1/1.30 rise -> 1/2.55 relaxation, exact T_PEAK node)
t_active = np.sort(np.unique(np.append(np.linspace(0.0, T_RUPTURE, 1400), T_PEAK)))
c_plus = 0.5 * (1.0 / 1.30 + 1.0 / 2.55)
c_minus = 0.5 * (1.0 / 1.30 - 1.0 / 2.55)
w_smooth = 1.50
u_shift = (
    np.log(S_PEAK / (1.0 - S_PEAK))
    + c_plus * (t_active - T_PEAK)
    - c_minus * (np.hypot(t_active - T_PEAK, w_smooth) - w_smooth)
)
S_profile = 1.0 / (1.0 + np.exp(-u_shift))
y_active = P_C - (np.sqrt(P_C) * (1.0 - S_profile) - np.sqrt(P_C - ZETA_SAT) * S_profile) ** 2
t_ztrans = float(np.interp(0.5, S_profile, t_active))  # Exact S = 0.5 (z_trans = 0.641) midpoint

assert abs(float(np.max(y_active)) - P_C) < 1.0e-15
assert abs(float(y_active[-1]) - ZETA_SAT) < 1.0e-8

print("--- VACUUM ELASTODYNAMICS (v6.8-v11): RHEOLOGICAL HISTORY SUITE (SEC. 7.4, FIG. 2) ---")
print(f"    SC Percolation Peak (zeta_peak = p_c): {P_C:.6f} (attained at S_peak = {S_PEAK:.4f}, max = {np.max(y_active):.6f})")
print(f"    Macroscopic Yield Limit (Y_max):       {Y_MAX:.4f} (G_early/G_0 = 1.2165 ceiling | 1.0000 thin-seam)")
print(f"    Frenkel Spinodal Limit (tau_crit):     {TAU_CRIT:.6f}")
print(f"    Pair-Polarization Margin (1-2*alpha):  {PAIR_POL_MARGIN:.6f} ({PAIR_POL_MARGIN*100:.2f}%)")
print(f"    Vacuum Saturation Load (zeta_sat):     {ZETA_SAT:.6f} (3D pinned load Delta_Omega = {DELTA_OMEGA_PIN:.4f})")
print("    Bingham Cap & Big Flip (Eqs. 26, 29):  a_NEC,pin ~ 1.28 (Omega_DE,inf ~ 0.720) | Delta_t_rupture ~ 291 Gyr")
print("    Two-Branch Zener Solid (Sec. 7.10.4):  w_DE(0) in [-0.931, -0.922] -> Omega_DE,inf ~ 0.344-0.384 | S_8,WL ~ 0.791-0.793")
print("    Thin-Seam Pure Elastic (Sec. 7.10.4):  w === -1, eta_macro === 0 -> H_0 = 67.47 | S_8,WL ~ 0.824")

fig, ax = plt.subplots(figsize=(12.8, 6.7))

ax.axvspan(0.0, t_ztrans, color="#f4f7fb", alpha=0.72, zorder=0)
ax.axvspan(t_ztrans, T_RUPTURE, color="#fdfaf4", alpha=0.62, zorder=0)

# Frictionless Thin-Seam Pure Elastic w === -1 sub-branch (eta_macro === 0, Eq. 86 & Fig. 2 caption)
ax.plot([0.0, T_END], [0.0, 0.0], color="teal", ls="-.", lw=1.8, alpha=0.85, zorder=3)
ax.text(
    64.2, 0.008,
    r"Thin-Seam Pure Elastic ($w \equiv -1$): $\eta_{\mathrm{macro}} \equiv 0$ ($H_0 \approx 67.5$, $S_{8,\mathrm{WL}} \approx 0.824$)",
    ha="center", va="bottom", color="teal", fontsize=8.2, fontweight="bold",
)

# Main C^inf dissipative viscosity trajectory (Eq. 93) + eternal 2B Zener de Sitter continuation
ax.plot(t_active, y_active, color="black", linewidth=3.0, zorder=4)
t_zener_ext = np.linspace(T_RUPTURE, T_END, 120)
ax.plot(t_zener_ext, np.full_like(t_zener_ext, ZETA_SAT), color="darkgreen", ls="--", lw=2.2, zorder=4)

ax.hlines(Y_MAX, 0.0, T_RUPTURE, colors="firebrick", linestyles="--", linewidth=1.7, zorder=2)
ax.text(
    1.1, Y_MAX + 0.006,
    rf"Macroscopic Yield Limit ($Y_{{\max}} = \beta_p/2 \approx {Y_MAX:.4f}$)"
    + "\n"
    + r"[Ceiling: $G_{\mathrm{early}} \approx 1.2165\,G_0$ $|$ Thin-Seam: $G_{\mathrm{cosmo}} \equiv G_0$]",
    color="firebrick", fontsize=9.0, va="bottom", fontweight="bold",
)

ax.hlines(TAU_CRIT, 0.0, T_RUPTURE, colors="steelblue", linestyles=":", linewidth=1.8, zorder=2)
ax.text(
    1.1, TAU_CRIT + 0.006,
    rf"Frenkel Spinodal Stress Limit ($\tilde{{\tau}}_{{\mathrm{{crit}}}} = 1/2\pi \approx {TAU_CRIT:.4f}$)",
    color="steelblue", fontsize=9.3, va="bottom", fontweight="bold",
)

t_now = 69.5
y_now = float(np.interp(t_now, t_active, y_active))
ax.plot(t_now, y_now, marker="o", color="#1f77b4", markeredgecolor="black", markersize=8.5, zorder=5)

ax.axvline(T_RUPTURE, color="silver", linestyle="-", linewidth=2.0, zorder=2)
ax.plot(T_RUPTURE, y_active[-1], marker="X", color="crimson", markeredgecolor="darkred", markersize=12.5, zorder=6)
ax.text(
    89.6, 0.255,
    "FUTURE (Bingham)\nBig Flip Rupture\n"
    + r"($\varepsilon_{\mathrm{slip}} = 2$, $\Delta t \approx 291$ Gyr)",
    color="crimson", fontsize=8.8, fontweight="bold", va="center",
)
ax.text(
    89.6, 0.112,
    "2B Zener Solid:\nEternal de Sitter\n"
    + r"($\Omega_{\mathrm{DE},\infty} \approx 0.34$--$0.38$)",
    color="darkgreen", fontsize=8.8, fontweight="bold", va="center",
)

ax.text(
    17.5, 0.074,
    "EPOCH I ($z > 0.641$)\n"
    + r"Metric Superfluid ($\eta_{\mathrm{macro}} \approx 0$)"
    + "\n"
    + r"[$H_{\mathrm{fast}} \approx 75.61$ Ceiling / $G_0$ Thin-Seam]",
    ha="center", color="dimgray", fontsize=9.5, fontweight="bold",
)

ax.annotate(
    "EPOCH II: Jamming Transition\n"
    + rf"($z_{{\mathrm{{trans}}}} \approx 0.641$, $\zeta_{{\mathrm{{peak}}}} \equiv p_c \approx {P_C:.4f}$)"
    + "\n"
    + r"Locks $G_{\mathrm{cosmo}} \to G_0$ ($\Delta\Omega \approx 0.0523$ Ceiling / $0$ Thin-Seam)",
    xy=(T_PEAK, P_C), xytext=(54.0, 0.336),
    arrowprops=dict(arrowstyle="->", lw=1.4, color="black", connectionstyle="arc3,rad=-0.15"),
    ha="center", fontweight="bold", fontsize=9.4,
)

ax.annotate(
    "Today: 98.54% Interfacial Saturation\n"
    + rf"($\zeta_{{\mathrm{{sat}}}} \approx {ZETA_SAT:.4f} < \tilde{{\tau}}_{{\mathrm{{crit}}}}$; "
    + r"$H_0 \approx 72.3$--$73.6$ Ceiling / $66.3$--$66.5$ Thin 2BZ)",
    xy=(t_now, y_now), xytext=(66.5, 0.238),
    arrowprops=dict(arrowstyle="->", lw=1.4, color="black", connectionstyle="arc3,rad=-0.15"),
    fontsize=9.0, ha="center", fontweight="bold",
)

ax.text(
    64.2, 0.054,
    "EPOCH III ($z < 0.641$): Bingham--Zener Viscoelastic Solid\n"
    + r"Quadratic Drag ($Z_{\mathrm{eff}} = 1 + \eta_{\mathrm{macro}}^2 \Rightarrow S_{8,\mathrm{WL}} \approx 0.773$ Bingham / $0.791$--$0.793$ Thin 2BZ)"
    + "\n"
    + r"Bingham ($w_{\mathrm{eff}}(0) \approx -1.0358$, $a_{\mathrm{NEC,pin}} \approx 1.28$) $|$ 2B Zener ($w_{\mathrm{DE}}(0) \in [-0.931, -0.922]$)",
    ha="center", color="#444444", fontsize=8.8,
)

ax.set_ylim(-0.014, 0.405)
ax.set_xlim(0.0, 103.8)
ax.set_xticks([])
ax.set_xlabel(r"Cosmic History (Schematic Time / Scale-Factor Unfolding $\rightarrow$)", fontsize=13, labelpad=10)
ax.set_ylabel(r"Dimensionless Rheological Impedance ($\eta_{\mathrm{macro}},\, \tilde{\tau},\, Y$)", fontsize=12.5, labelpad=10)
ax.set_title("The Rheological History of the Vacuum", fontsize=15.5, fontweight="bold", pad=14)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
for fname in ("Vacuum_History.png", "Vacuum_History.pdf"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("Saved 'Vacuum_History.png' (matches Sec. 7.4 / Fig. 2 LaTeX) and 'Vacuum_History.pdf'.")
if "agg" not in matplotlib.get_backend().lower():
    plt.show()
plt.close(fig)
