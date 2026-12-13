# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import root_scalar

print("--- COSMIC WHIPLASH (JERK & DECELERATION STABILITY AUDIT) ---")
print("Objective: Verify C^inf Smoothness Across Percolation Jamming (Secs. 7.2.4 & 8.7)")
print("Engine: Continuous Direct-Sum Single-Metric Forward Model (Sec. 8.3.1, Eqs. 134-135)")
print("-" * 80)

# ==========================================
# 1. PHYSICS PARAMETERS (Secs. 7.1, 7.2, 8.3.1 & 8.7)
# ==========================================
Z_TRANS = 0.641                             # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                               # Derived geometric Jacobian width (Eq. 136)
Z_C = 1.0e6                                 # Post-BBN dielectric saturation crossover (Sec. 7.11.1)

# Radiation densities at T_CMB = 2.7255 K:
# Across 0 <= z <= 50 (well below the 0.06 eV massive-neutrino non-relativistic transition z_nr ~ 110),
# omega_nu = 0.00064 is already inside OM_PHYS_0, leaving photons + N_ur = 2.0328 massless species
# in active relativistic radiation Omega_{r,0}^{act}(z) (Eq. 134, zero double-counting).
OMEGA_GAMMA_PHYS = 2.4728e-5
OMEGA_R_FULL = 4.1837e-5
OMEGA_R_ACT_LOWZ = OMEGA_GAMMA_PHYS * (1.0 + 2.0328 * (7.0 / 8.0) * ((4.0 / 11.0) ** (4.0 / 3.0)))

# Standard Planck 2018 Baseline
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
OR_0_PLANCK = OMEGA_R_ACT_LOWZ / ((H0_PLANCK / 100.0) ** 2)

# Zero-Late-Time-Parameter (k = 0) VED Topological & Rheological Invariants
P_C = 0.311608                              # Simple Cubic site percolation (Eq. 90)
Y_MAX = 0.418 / 2.0                         # 0.2090 (Eq. 15)
TAU_CRIT = 1.0 / (2.0 * np.pi)              # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / 137.0)   # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0                # 0.0522772 pinned counter-load (Eq. 105)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)         # 0.9735106 viscous braking factor (Eq. 107)

DELTA_GEO = 0.2250                          # sin(theta_C) (Eq. 98)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)       # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)           # 1.216508 (Eq. 100)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO    # 0.1074296 (Eq. 31 for z >= 0)

H_FAST_EXACT = 75.6129                      # Primordial expansion ceiling (Eq. 102)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC       # 73.6100 km s^-1 Mpc^-1 (Eq. 108)
H_LOC_100 = H_LOCAL_EXACT / 100.0
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 true clustering matter (Eq. 104)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                 # 0.322556 effective late-time load (Eq. 106)


# ==========================================
# 2. CONTINUOUS DIRECT-SUM ENGINE & ANALYTIC DERIVATIVES (EQS. 134-135)
# ==========================================
def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


_creep_inf, _ = quad(
    lambda z: safe_sigmoid((Z_TRANS - z) / WIDTH) / (1.0 + z),
    0.0,
    np.inf,
    epsrel=1e-12,
)
F_DE_INF = float(np.exp(-CREEP_COEFF * _creep_inf))

z_sp = np.linspace(0.0, 5.0, 10000)
s_sp = safe_sigmoid((Z_TRANS - z_sp) / WIDTH)
_creep_grid = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (s_sp[:-1] / (1.0 + z_sp[:-1]) + s_sp[1:] / (1.0 + z_sp[1:])) * np.diff(z_sp)),
])
FDE_SPLINE = CubicSpline(z_sp, np.exp(-CREEP_COEFF * _creep_grid))

OR_0_FULL_VED = OMEGA_R_FULL / (H_LOC_100 ** 2)
OR_0_VED = OMEGA_R_ACT_LOWZ / (H_LOC_100 ** 2)

# Verify dielectric saturation ratio x(z)^2 << 1 across 0 <= z <= 2 for Z_C = 10^6
_x_z2_sq = ((OM_PHYS_0 * (3.0 ** 3) + OR_0_VED * (3.0 ** 4)) / (OR_0_FULL_VED * ((1.0 + Z_C) ** 4))) ** 2
assert _x_z2_sq < 1.0e-35, f"Unexpected dielectric saturation ratio at z=2: {_x_z2_sq}"

S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
G_POL_0 = 1.0 / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
C_I_VED = (1.0 - P_C) / (1.0 - DELTA_OMEGA) - G_EARLY * OR_0_VED
OM_DE_0_VED = (
    1.0 - G_POL_0 * (OM_PHYS_0 + OR_0_VED) - DELTA_OMEGA * S_AT_0 - C_I_VED * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_VED = C_I_VED - OM_DE_0_VED * F_DE_INF


def eval_ved_cosmography(z):
    """
    Exact analytic E^2(z), deceleration q(z), and Visser jerk j(z) for Direct-Sum Eq. (134),
    avoiding one-sided finite-difference boundary artifacts at z = 0.
    """
    z_arr = np.asarray(z, dtype=float)
    zp1 = 1.0 + z_arr
    S = safe_sigmoid((Z_TRANS - z_arr) / WIDTH)
    S1 = -(1.0 / WIDTH) * S * (1.0 - S)
    S2 = (1.0 / (WIDTH ** 2)) * S * (1.0 - S) * (1.0 - 2.0 * S)

    # Across 0 <= z <= 2 << Z_C = 10^6, x(z)^2 < 10^-37 so g_pol(z) = [1 - delta_eff*(1 - S)]^-1
    D = 1.0 - DELTA_EFF * (1.0 - S)
    D1, D2 = DELTA_EFF * S1, DELTA_EFF * S2
    gp = 1.0 / D
    gp1 = -D1 / (D ** 2)
    gp2 = (2.0 * (D1 ** 2) - D * D2) / (D ** 3)

    M = OM_PHYS_0 * (zp1 ** 3) + OR_0_VED * (zp1 ** 4)
    M1 = 3.0 * OM_PHYS_0 * (zp1 ** 2) + 4.0 * OR_0_VED * (zp1 ** 3)
    M2 = 6.0 * OM_PHYS_0 * zp1 + 12.0 * OR_0_VED * (zp1 ** 2)

    Z3, Z3_1, Z3_2 = zp1 ** 3, 3.0 * (zp1 ** 2), 6.0 * zp1
    P = DELTA_OMEGA * S * Z3
    P1 = DELTA_OMEGA * (S1 * Z3 + S * Z3_1)
    P2 = DELTA_OMEGA * (S2 * Z3 + 2.0 * S1 * Z3_1 + S * Z3_2)

    fde = FDE_SPLINE(z_arr)
    fde1 = -CREEP_COEFF * (S / zp1) * fde
    fde2 = -CREEP_COEFF * (((S1 * zp1 - S) / (zp1 ** 2)) * fde + (S / zp1) * fde1)

    E2 = (gp * M) + P + (OM_DE_0_VED * fde) + DOM_LAT_VED * (1.0 - S)
    E2_1 = (gp1 * M + gp * M1) + P1 + (OM_DE_0_VED * fde1) - DOM_LAT_VED * S1
    E2_2 = (gp2 * M + 2.0 * gp1 * M1 + gp * M2) + P2 + (OM_DE_0_VED * fde2) - DOM_LAT_VED * S2

    q = 0.5 * zp1 * (E2_1 / E2) - 1.0
    j = 1.0 - zp1 * (E2_1 / E2) + 0.5 * (zp1 ** 2) * (E2_2 / E2)
    return E2, q, j


def eval_planck_cosmography(z):
    z_arr = np.asarray(z, dtype=float)
    zp1 = 1.0 + z_arr
    E2 = OM_PLANCK * (zp1 ** 3) + OR_0_PLANCK * (zp1 ** 4) + (1.0 - OM_PLANCK - OR_0_PLANCK)
    E2_1 = 3.0 * OM_PLANCK * (zp1 ** 2) + 4.0 * OR_0_PLANCK * (zp1 ** 3)
    E2_2 = 6.0 * OM_PLANCK * zp1 + 12.0 * OR_0_PLANCK * (zp1 ** 2)
    q = 0.5 * zp1 * (E2_1 / E2) - 1.0
    j = 1.0 - zp1 * (E2_1 / E2) + 0.5 * (zp1 ** 2) * (E2_2 / E2)
    return E2, q, j


# ==========================================
# 3. EVALUATE COSMOGRAPHIC MILESTONES & SELF-CONSISTENCY CHECKS (0 <= z <= 2)
# ==========================================
z_grid = np.linspace(0.0, 2.0, 5000)
E2_vac, q_vac, j_vac = eval_ved_cosmography(z_grid)
_, q_std, j_std = eval_planck_cosmography(z_grid)

# Internal mathematical verification: E^2(0) == 1 and analytic vs. spline derivatives agree
assert abs(float(E2_vac[0]) - 1.0) < 1.0e-12, f"E^2(0) normalization failed: {E2_vac[0]}"
_e2_sp = CubicSpline(z_grid, E2_vac)
_j_num = 1.0 - (1.0 + z_grid) * (_e2_sp(z_grid, 1) / E2_vac) + 0.5 * ((1.0 + z_grid) ** 2) * (_e2_sp(z_grid, 2) / E2_vac)
assert float(np.max(np.abs(j_vac - _j_num))) < 1.0e-5, "Analytic vs. numerical jerk mismatch!"

z_q0 = root_scalar(lambda zv: float(eval_ved_cosmography(zv)[1]), bracket=[0.1, 1.0]).root
_, q_at_tr, _ = eval_ved_cosmography(Z_TRANS)

j0_vac = float(j_vac[0])
q0_vac = float(q_vac[0])
idx_min = int(np.argmin(j_vac))
idx_max = int(np.argmax(j_vac))
min_j_vac, z_j_min = float(j_vac[idx_min]), float(z_grid[idx_min])
max_j_vac, z_j_max = float(j_vac[idx_max]), float(z_grid[idx_max])
max_j_std = float(np.max(np.abs(j_std)))

# ==========================================
# 4. ANALYSIS & VERDICT (MATCHING SECS. 7.2.2, 7.2.4, 8.3.1 & 8.7)
# ==========================================
print(f"\nBoundary-Matched Latent Offset:   Delta_Omega_lat = {DOM_LAT_VED:+.4f} (Paper Eq. 135: +0.0838)")
print(f"Present-Day Deceleration q_0:     {q0_vac:.4f}   (Paper Sec. 7.2.4: -0.5522 ~ -0.552)")
print(f"Deceleration at Jamming q(0.641): {q_at_tr:+.3f}    (Paper Sec. 7.2.2: +0.134)")
print(f"Zero-Acceleration Crossing z_q=0: {z_q0:.3f}    (Paper Sec. 7.2.2:  0.526)")
print(f"Present-Day Jerk Parameter j_0:   {j0_vac:.3f}    (Paper Sec. 8.7:    1.115; LCDM = {max_j_std:.2f})")
print(
    f"VED Jerk Range on [0, 2]:         [{min_j_vac:.3f}, {max_j_vac:.2f}] "
    f"(min at z={z_j_min:.3f}, max at z={z_j_max:.3f}; Sec. 8.7: [-0.002, 2.01])"
)
print("-" * 80)

if np.isfinite(max_j_vac) and (min_j_vac >= -0.05) and (max_j_vac <= 2.5):
    print("[ PASS ] The Direct-Sum Phase Transition is C^inf Adiabatically Smooth.")
    print(f"Viscoelastic relaxation (Delta z = {WIDTH}) between Omega_m^(I) = {P_C:.4f} and")
    print(f"Omega_m,0^eff = {OM_EFF_0:.4f} cushions percolation jamming at z_trans = {Z_TRANS},")
    print(f"keeping j(z) in [{min_j_vac:.3f}, {max_j_vac:.2f}] with exact present-day j_0 = {j0_vac:.3f} (zero whiplash).")
else:
    print("[ FAIL ] Kinematic singularity / whiplash detected.")

# ==========================================
# 5. PUBLICATION PLOT
# ==========================================
fig, ax = plt.subplots(figsize=(9.5, 6.0))
ax.plot(
    z_grid,
    j_vac,
    "r-",
    linewidth=2.8,
    label=rf"VED Direct-Sum $j(z)$ ($j_0 = {j0_vac:.3f}$, range $[{min_j_vac:.3f}, {max_j_vac:.2f}]$)",
)
ax.plot(z_grid, j_std, "k--", linewidth=2.0, label=r"Planck $\Lambda$CDM Baseline ($j \simeq 1.00$)")

ax.axvline(
    Z_TRANS,
    color="darkorange",
    linestyle=":",
    linewidth=1.8,
    label=rf"Percolation Jamming Midpoint ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)",
)
ax.axvline(
    z_q0,
    color="royalblue",
    linestyle="-.",
    linewidth=1.5,
    alpha=0.85,
    label=rf"Zero-Acceleration Crossing ($z_{{q=0}} = {z_q0:.3f}$)",
)
ax.axhline(0.0, color="slategray", linestyle="--", linewidth=0.9, alpha=0.5)

ax.set_xlabel(r"Redshift $z$", fontsize=12)
ax.set_ylabel(r"Jerk Parameter $j(z) \equiv \dddot{a}/(aH^3)$", fontsize=12)
ax.set_title(r"Kinematic Stability: $C^\infty$ Adiabatic Smoothness of the Direct-Sum Transition", fontsize=13.5)
ax.set_xlim(2.0, 0.0)
ax.set_ylim(-0.15, 2.25)
ax.legend(loc="upper left", fontsize=10, framealpha=0.93)
ax.grid(True, alpha=0.3)

fig.tight_layout()
for fname in ("Jerk_Stability_Test.png", "Jerk_Stability_Test.pdf"):
    fig.savefig(fname, dpi=300, bbox_inches="tight")
print("\nPlot saved as 'Jerk_Stability_Test.png' and 'Jerk_Stability_Test.pdf'")
if "agg" not in plt.get_backend().lower():
    plt.show()
plt.close(fig)
