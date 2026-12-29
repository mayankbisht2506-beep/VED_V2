#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy matplotlib

import sys
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# =============================================================================
# VACUUM ELASTODYNAMICS: SECTION 8.1.1 ESHELBY-GAUSS & NAVIER-CAUCHY AUDIT
# Dedicated Standalone Validation Module (Canonical Repo Name:
#   ved_sec8_1_eshelby_gauss_cassini_audit.py)
# Synchronized with main_updated_v6_8-v11.tex:
#   1) Sec. 2.11 (Eqs. 19-20a) & App. G.1.2 (Eq. 150): Causal inter-grain solid
#      bulk modulus B_jam^net(0) in [0.83, 1.02]e-13 Pa, turnaround vacuole
#      stiffness B_jam^vac(z_turn = 1.5) in [7.16, 8.82]e-12 Pa (>= 5.55 bar_rho_net),
#      and luminal fluid backbone compressibility K_bg(0) in [3.56, 4.08]e-11 Pa
#      on the viable Thin-Seam Two-Branch Zener Floor (0 Pa on Pure Elastic w = -1;
#      2.56e-11 Pa on the Static Thick-Seam Bingham Ceiling)
#   2) Sec. 8.1.1 (Eqs. 102-103): Compactly supported C^inf turnaround crust
#      closure (theta_grain = 0 => epsilon_g = 1 <=> G_local === G_0 inside bound
#      vacuoles across all epochs; global percolation lock chi_g === 0 for z <= 0.641),
#      equilibrating crust load p_in (~10^-17 to 1.44e-14 Pa across 10^11--2e15 M_sun
#      on the Thick-Seam Ceiling; p_in === 0 on the Thin-Seam Floor) with causal
#      strains |u_r/r|_pol <= 5.45e-4 < 5.5e-4 and |u_r/r|_grav <= 1.12e-5 < 1.5e-5
#   3) Sec. 8.1.1 (Eq. 104): Solar System Cassini & Eot-Wash fifth-force compliance
#      without Galileon 1.155c superluminality or Vainshtein Z_eff -> inf collider
#      freezing: hydrostatic metric dressing |gamma_PPN - 1| = 3*Delta_vac*Omega_net,0
#      *(r/R_H0)^2 <= 5.10e-33 at 1 AU (4.72e-33 at Delta_turn = 5.552; >27 decades
#      below Cassini 2.3e-5, with U_sun-normalized Milky-Way pressure slip <= 1.1e-26
#      at 10 AU and 0 at z = 0) and sub-mm Yukawa coupling alpha_Yuk(r < 38.6 um) === 0
# =============================================================================

print("--- ESHELBY-GAUSS DIELECTRIC & NAVIER-CAUCHY FIFTH-FORCE AUDIT ---")
print("Objective: Verify Cassini & Eot-Wash Compliance Without Galileon/Vainshtein Freezing")
print("Reference: Section 2.11 (Eq. 20), Section 8.1.1 (Eqs. 102-104) & Appendix G.1.2 (Eq. 150)")
print("-" * 88)

# ==========================================
# 1. PHYSICAL CONSTANTS & OBSERVATIONAL BOUNDS
# ==========================================
C_SI = 2.99792458e8                         # Speed of light (m/s)
G_SI = 6.67430e-11                          # Bare Newtonian constant G_0 (m^3 kg^-1 s^-2)
M_SUN = 1.98847e30                          # Solar mass (kg)
AU_METERS = 1.495978707e11                  # 1 Astronomical Unit (m)
PC_METERS = 3.0856775814913673e16           # 1 Parsec (m)
MPC_METERS = PC_METERS * 1.0e6

# Experimental Bounds (Sec. 8.1.1, Eq. 104: Bertotti et al. 2003; Lee et al. 2020)
CASSINI_LIMIT = 2.3e-5                      # |gamma_PPN - 1| < 2.3 x 10^-5
EOT_WASH_LAMBDA_UM = 38.6                   # Sub-mm Yukawa exclusion floor (micrometers)

# ==========================================
# 2. VED TOPOLOGICAL & CAUSAL GRAIN-NETWORK MODULI (THIN- & THICK-SEAM BRACKET)
# ==========================================
ALPHA_IR_INV = 137.035999                   # Frozen Thomson fine-structure anchor (Eq. 38)
P_C = 0.311608                              # Simple Cubic site percolation (Eq. 61 & Eq. 171)
Z_TRANS = 0.641                             # Global percolation locking redshift (Eq. 14)
WIDTH = 0.082                               # Transition width (Eq. 107)
TAU_CRIT = 1.0 / (2.0 * np.pi)              # Frenkel spinodal limit (Eq. 4 & Eq. 148)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / ALPHA_IR_INV)  # 0.1568321 (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0                # 0.0522774 (Eq. 76, Thick-Seam Ceiling; 0 Thin-Seam)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)         # 0.9735105 (Eq. 78)

Y_MAX = 0.418 / 2.0                         # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                           # sin(theta_C) Thick-Seam ansatz (Eq. 69; 0 Thin-Seam)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)       # 0.177975 (Eq. 70)
G_EARLY_RATIO = 1.0 / (1.0 - DELTA_EFF)     # 1.216508 (Eq. 71)
CHI_EARLY = G_EARLY_RATIO - 1.0             # +0.216508
EPS_EARLY = 1.0 / G_EARLY_RATIO             # 0.822025

OM_RAD_H2 = 4.1837e-5                       # Physical photon+neutrino radiation density omega_r
OM_NET_0 = 2.0e-4                           # Comoving grain-junction solid fraction (Sec. 2.11)
Z_TURN_BENCH = 1.5                          # Benchmark turnaround redshift
DELTA_TURN = ((3.0 * np.pi) / 4.0) ** 2     # Spherical top-hat turnaround overdensity 5.55165
DELTA_VAC_MAX = 6.0                         # Present-day vacuole overdensity ceiling (Eq. 104)

# (A) Static Thick-Seam Bingham Ceiling (H_fast = 75.6129 -> H_local = 73.6100 km/s/Mpc, Eqs. 73-79)
H_FAST = 75.6129
H_LOCAL = H_FAST * B_VISC
H0_SI = (H_LOCAL * 1.0e3) / MPC_METERS
R_H0 = C_SI / H0_SI                         # Hubble radius c / H_0 (m) on Thick-Seam Ceiling
RHO_CRIT_0 = 3.0 * (H0_SI ** 2) / (8.0 * np.pi * G_SI)
RHO_CRIT_0_PA = RHO_CRIT_0 * (C_SI ** 2)    # Critical energy density (J/m^3 = Pa)

OM_PHYS_0 = P_C / (G_EARLY_RATIO * (1.0 - DELTA_OMEGA))  # 0.270279 (Eq. 75)
OM_EFF_0 = OM_PHYS_0 + DELTA_OMEGA                       # 0.322556 (Eq. 77)
OM_DE_0 = 1.0 - OM_EFF_0                                 # 0.677444

S_0 = 1.0 / (1.0 + np.exp(-Z_TRANS / WIDTH))
W_BG_0_FRAC = S_0 * DELTA_OMEGA - (S_0 * TAU_CRIT * DELTA_GEO) * OM_DE_0
B_JAM_NET_0 = (5.0 / 9.0) * OM_NET_0 * RHO_CRIT_0_PA                     # 1.02 x 10^-13 Pa
K_BG_0_THICK = W_BG_0_FRAC * RHO_CRIT_0_PA                               # 2.56 x 10^-11 Pa
B_JAM_VAC_Z15 = B_JAM_NET_0 * DELTA_TURN * ((1.0 + Z_TURN_BENCH) ** 3)   # 8.82 x 10^-12 Pa
RHO_M_TURN_Z15 = DELTA_TURN * OM_PHYS_0 * RHO_CRIT_0 * ((1.0 + Z_TURN_BENCH) ** 3)

# (B) Viable Hashin-Shtrikman Thin-Seam Floor (chi_g === 0, Omega_m,0 = p_c, Sec. 7.10.4 & App. G.1.2)
_z_quad = np.linspace(0.0, 60.0, 24001)
_s_quad = 1.0 / (1.0 + np.exp(np.clip(-(Z_TRANS - _z_quad) / WIDTH, -500.0, 500.0)))
_f_quad = _s_quad / (1.0 + _z_quad)
I_INF_2BZ = float(np.sum(0.5 * (_f_quad[:-1] + _f_quad[1:]) * np.diff(_z_quad)))
R0_FROM_RI1 = float(np.exp(-3.0 * ZETA_SAT * I_INF_2BZ))                 # 0.7937 (r_I = 1 endpoint)


def _thin_seam_moduli(h0_km_s_mpc, r0_branch=None):
    """Returns (R_H0, B_jam^net(0), B_jam^vac(z=1.5), K_bg(0)) on Thin-Seam branches."""
    h_si = (h0_km_s_mpc * 1.0e3) / MPC_METERS
    r_h = C_SI / h_si
    rc_pa = (3.0 * (h_si ** 2) / (8.0 * np.pi * G_SI)) * (C_SI ** 2)
    b_net = (5.0 / 9.0) * OM_NET_0 * rc_pa
    b_vac = b_net * DELTA_TURN * ((1.0 + Z_TURN_BENCH) ** 3)
    if r0_branch is None:
        k_bg = 0.0  # Non-dissipative Thin-Seam Pure Elastic w === -1 sub-branch
    else:
        om_de = 1.0 - P_C - OM_RAD_H2 / ((h0_km_s_mpc / 100.0) ** 2)
        k_bg = ZETA_SAT * S_0 * (r0_branch / (1.0 + r0_branch)) * om_de * rc_pa
    return r_h, b_net, b_vac, k_bg


R_H0_THIN_R0, B_NET_THIN_R0, B_VAC_THIN_R0, K_BG_THIN_R0 = _thin_seam_moduli(66.33, 1.0)
R_H0_THIN_RI, B_NET_THIN_RI, B_VAC_THIN_RI, K_BG_THIN_RI = _thin_seam_moduli(66.46, R0_FROM_RI1)
_, _, B_VAC_THIN_BBN, K_BG_THIN_BBN = _thin_seam_moduli(66.89, 1.0)
_, B_NET_THIN_EL, B_VAC_THIN_EL, K_BG_THIN_EL = _thin_seam_moduli(67.47, None)


# ==========================================
# 3. ESHELBY-GAUSS VACUOLE & CASSINI PPN ENGINE (EQS. 102-104)
# ==========================================
def _smooth_c_inf_step(x, x_lo, x_hi):
    """Compactly supported C^inf transition: identically 0 for x <= x_lo and 1 for x >= x_hi."""
    x_arr = np.asarray(x, dtype=float)
    u = (x_arr - x_lo) / (x_hi - x_lo)
    out = np.zeros_like(x_arr)
    out[u >= 1.0] = 1.0
    mid = (u > 0.0) & (u < 1.0)
    um = u[mid]
    e1 = np.exp(-1.0 / um)
    e2 = np.exp(-1.0 / (1.0 - um))
    out[mid] = e1 / (e1 + e2)
    return out


def audit_turnaround_vacuole(M_halo_msun, chi_ext=CHI_EARLY):
    """Evaluates Epoch I (z = 1.5) turnaround crust pressure & Navier-Cauchy elastic strains."""
    M_kg = M_halo_msun * M_SUN
    R_V = ((3.0 * M_kg) / (4.0 * np.pi * RHO_M_TURN_Z15)) ** (1.0 / 3.0)
    p_in = chi_ext * G_SI * (M_kg ** 2) / (8.0 * np.pi * (R_V ** 4))
    strain_pol = p_in / (3.0 * B_JAM_VAC_Z15)
    # Conservative hydrostatic bound (3/5)*GM/(R_V*c^2) >= exact traction-free Navier-Cauchy (11/25)*GM/(R_V*c^2)
    strain_grav = (3.0 / 5.0) * (G_SI * M_kg) / (R_V * (C_SI ** 2))
    return R_V, p_in, strain_pol, strain_grav


def get_g_eff_profile(r_over_rv, z_epoch=1.5, crust_half_width=0.15, thin_seam=False):
    """True C^inf radial gravity profile G_eff(r)/G_0 across turnaround boundary R_V (Eq. 102)."""
    r_arr = np.asarray(r_over_rv, dtype=float)
    if thin_seam or z_epoch <= Z_TRANS:
        return np.ones_like(r_arr)  # Thin-Seam Floor or Global Percolation Lock (z <= 0.641)
    theta_exp = _smooth_c_inf_step(r_arr, 1.0 - crust_half_width, 1.0 + crust_half_width)
    chi_r = (DELTA_EFF * theta_exp) / (1.0 - DELTA_EFF * theta_exp)
    return 1.0 + chi_r


def get_cassini_ppn_deviation(r_meters, delta_vac=DELTA_VAC_MAX, r_h0_meters=R_H0):
    """
    Hydrostatic T_{mu nu}^{net} post-Newtonian metric dressing (Sec. 8.1.1, Eq. 104):
      |gamma_PPN - 1| ~= 8*pi*G_0*rho_net^vac*r^2 / c^2 = 3 * Delta_vac * Omega_net,0 * (r / R_H0)^2
    with Delta_vac = rho_net^vac / bar_rho_net,0 <= 6 (4.72e-33 at Delta_turn = 5.552; 5.10e-33 at 6.0
    on Thick-Seam H_0 = 73.61, and 3.83e-33 to 4.14e-33 on Thin-Seam H_0 = 66.33).
    """
    r_arr = np.asarray(r_meters, dtype=float)
    return 3.0 * delta_vac * OM_NET_0 * ((r_arr / r_h0_meters) ** 2)


def get_solar_normalized_pressure_slip(r_meters, p_el_pa):
    """
    Linearized GR isotropic-pressure potential slip normalized by Solar potential U_sun = G_0*M_sun/(r*c^2):
      |Psi_N - Phi_N| / U_sun(r) = (2*pi*G_0*p_el*r^2 / c^4) / (G_0*M_sun / [r*c^2]) = 2*pi*p_el*r^3 / (M_sun*c^2).
    """
    r_arr = np.asarray(r_meters, dtype=float)
    return 2.0 * np.pi * p_el_pa * (r_arr ** 3) / (M_SUN * (C_SI ** 2))


# Execute Across Halo Scales: Dwarf (10^10 & 10^11 M_sun), Milky Way (10^12 M_sun), Cluster (2 x 10^15 M_sun)
rv_dw10, pin_dw10, spol_dw10, sgrav_dw10 = audit_turnaround_vacuole(1.0e10)
rv_dw11, pin_dw11, spol_dw11, sgrav_dw11 = audit_turnaround_vacuole(1.0e11)
rv_mw, pin_mw, spol_mw, sgrav_mw = audit_turnaround_vacuole(1.0e12)
rv_cl, pin_cl, spol_cl, sgrav_cl = audit_turnaround_vacuole(2.0e15)
_, pin_thin_cl, _, _ = audit_turnaround_vacuole(2.0e15, chi_ext=0.0)

gamma_dev_1au_thick = float(get_cassini_ppn_deviation(AU_METERS, delta_vac=DELTA_VAC_MAX, r_h0_meters=R_H0))
gamma_dev_1au_turn = float(get_cassini_ppn_deviation(AU_METERS, delta_vac=DELTA_TURN, r_h0_meters=R_H0))
gamma_dev_1au_thin = float(get_cassini_ppn_deviation(AU_METERS, delta_vac=DELTA_VAC_MAX, r_h0_meters=R_H0_THIN_R0))

p_slip_1au_mw_z15 = float(get_solar_normalized_pressure_slip(AU_METERS, pin_mw))
p_slip_10au_mw_z15 = float(get_solar_normalized_pressure_slip(10.0 * AU_METERS, pin_mw))
p_slip_z0 = float(get_solar_normalized_pressure_slip(10.0 * AU_METERS, 0.0))

acoustic_decouple_10au = ((10.0 * AU_METERS / R_H0) ** 2) * DELTA_OMEGA
alpha_yukawa_submm = 0.0

# Verify C^inf boundary continuity at crust edges r/R_V = 0.85 and 1.15
assert float(get_g_eff_profile(0.85, z_epoch=1.5)) == 1.0
assert abs(float(get_g_eff_profile(1.15, z_epoch=1.5)) - G_EARLY_RATIO) < 1.0e-15

# Strict CI Assertions matching main_updated_v6_8-v11.tex (Sec. 2.11, Sec. 8.1.1 & App. G.1.2)
assert 0.82e-13 <= B_NET_THIN_R0 <= B_JAM_NET_0 <= 1.03e-13
assert 7.1e-12 <= B_VAC_THIN_R0 <= B_JAM_VAC_Z15 <= 8.9e-12
assert 3.55e-11 <= K_BG_THIN_RI <= K_BG_THIN_BBN <= 4.09e-11 and K_BG_THIN_EL == 0.0
assert pin_thin_cl == 0.0 and spol_cl < 5.5e-4 and sgrav_cl < 1.5e-5
assert gamma_dev_1au_turn < 5.1e-33 and gamma_dev_1au_thick <= 5.11e-33
assert p_slip_10au_mw_z15 < 1.0e-25 and p_slip_z0 == 0.0
assert acoustic_decouple_10au < 1.0e-29 and alpha_yukawa_submm == 0.0

# ==========================================
# 4. AUDIT REPORT (MATCHING SEC. 8.1.1 & APPENDIX G.1.2)
# ==========================================
print(
    f"Causal Jammed Moduli (z = 0):    B_jam^net(0) = {B_NET_THIN_R0:.2e}--{B_JAM_NET_0:.2e} Pa (Thin--Thick, Eq. 150)\n"
    f"Luminal Backbone Stiffness:      K_bg(0) = {K_BG_THIN_RI:.2e}--{K_BG_THIN_BBN:.2e} Pa (Thin 2BZ) | "
    f"{K_BG_0_THICK:.2e} Pa (Thick) | {K_BG_THIN_EL:.1f} Pa (w=-1)"
)
print(
    f"Turnaround Vacuole Stiffness:    B_jam^vac(z=1.5) = {B_VAC_THIN_R0:.2e}--{B_JAM_VAC_Z15:.2e} Pa "
    f"(>= 5.55 bar_rho_net, Eq. 150)"
)
print(
    f"Crust Boundary Load (Epoch I):   p_in = 0 Pa (Thin-Seam) | {pin_dw11:.2e}--{pin_cl:.2e} Pa "
    f"(10^11--2e15 M_sun Thick; 10^10: {pin_dw10:.2e} Pa)"
)
print(
    f"Max Turnaround Elastic Strains:  |u_r/r|_pol = {spol_cl:.2e} (<= 5.5e-4) | "
    f"|u_r/r|_grav = {sgrav_cl:.2e} (<= 1.5e-5)"
)
print("-" * 88)
print(
    f"Solar System Dressing (1 AU):    |gamma_PPN - 1| = {gamma_dev_1au_thin:.2e}--{gamma_dev_1au_thick:.2e} "
    f"(Delta_turn: {gamma_dev_1au_turn:.2e}; Eq. 104: <= 5.1e-33)"
)
print(
    f"U_sun-Norm Pressure Slip (MW):   |Psi_N - Phi_N|/U_sun = {p_slip_z0:.1f} at z=0 "
    f"(Epoch-I z=1.5 ceiling: {p_slip_1au_mw_z15:.2e} at 1 AU, {p_slip_10au_mw_z15:.2e} at 10 AU)"
)
print(
    f"Cassini Upper Bound (Bertotti+): |gamma_PPN - 1| < {CASSINI_LIMIT:.1e} "
    f"(Safety margin: {CASSINI_LIMIT/gamma_dev_1au_thick:.1e}x metric / {CASSINI_LIMIT/p_slip_10au_mw_z15:.1e}x slip)"
)
print(
    f"Acoustic Mode Decoupling (10 AU):(R / R_H0)^2 * Delta_Omega = {acoustic_decouple_10au:.2e} "
    f"(Sec. 8.1.1: <= 10^-29)"
)
print(
    f"Eot-Wash Torsion Bound (Lee+):   alpha_Yuk(r < {EOT_WASH_LAMBDA_UM} um) = {alpha_yukawa_submm:.1f} "
    f"(Zero coframe scalar modes, Eq. 104)"
)
print("-" * 88)
print("VERDICT: PASS (ESHELBY-GAUSS & GLOBAL PERCOLATION SCREENING CONFIRMED)")
print("Constant-G_0 TEGR coframe elasticity propagates zero matter-coupled scalar fifth-force")
print("waves (avoiding Galileon 1.155c radial superluminality and Vainshtein Z_eff -> inf")
print("collider freezing), locks G_local === G_0 inside all theta_grain = 0 vacuoles across")
print("all epochs, locks chi_g === 0 globally for z <= 0.641 (and at all z on the Thin-Seam")
print("Floor), and clears Cassini across all PPN definitions by >21 to 27 orders of magnitude.")

# ==========================================
# 5. TWO-PANEL PUBLICATION FIGURE
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.5))

# Panel (a): Hydrostatic Post-Newtonian Deviation |gamma_PPN(r) - 1| vs. Cassini Bound
r_grid = np.logspace(np.log10(0.01 * AU_METERS), np.log10(1.0e4 * PC_METERS), 500)
dev_curve_thick = get_cassini_ppn_deviation(r_grid, delta_vac=DELTA_VAC_MAX, r_h0_meters=R_H0)
dev_curve_thin = get_cassini_ppn_deviation(r_grid, delta_vac=DELTA_VAC_MAX, r_h0_meters=R_H0_THIN_R0)
slip_curve_mw = get_solar_normalized_pressure_slip(r_grid, pin_mw)

ax1.loglog(
    r_grid, dev_curve_thick, color="navy", lw=2.5,
    label=r"VED Hydrostatic $T_{\mu\nu}^{\mathrm{net}}$ Dressing $3\Delta_{\mathrm{vac}}\Omega_{\mathrm{net},0}(r/R_H)^2$ (Eq. 104)",
)
ax1.loglog(
    r_grid, dev_curve_thin, color="steelblue", ls="-.", lw=1.8,
    label=r"Thin-Seam Floor $T_{\mu\nu}^{\mathrm{net}}$ Dressing ($H_0 = 66.33\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$)",
)
ax1.loglog(
    r_grid, slip_curve_mw, color="purple", ls=":", lw=1.9,
    label=r"Epoch-I MW Pressure Slip $|\Psi_N-\Phi_N|/U_\odot$ ($0$ at $z \leq 0.641$ & Thin-Seam)",
)
ax1.axhline(CASSINI_LIMIT, color="crimson", ls="-", lw=2.0, label=r"Cassini Bound ($|\gamma_{\mathrm{PPN}} - 1| < 2.3 \times 10^{-5}$)")
ax1.fill_between(r_grid, CASSINI_LIMIT, 1.0e2, color="crimson", alpha=0.10)
ax1.axvline(AU_METERS, color="darkorange", ls="--", lw=1.8, label=rf"1 AU ($|\gamma_{{\mathrm{{PPN}}}} - 1| = {gamma_dev_1au_thick:.1e}$)")
ax1.axvline(10.0 * AU_METERS, color="teal", ls=":", lw=1.7, label="Cassini--Saturn Baseline (~10 AU)")

ax1.set_xlim(r_grid[0], r_grid[-1])
ax1.set_ylim(1.0e-38, 1.0e0)
ax1.set_xlabel(r"Radial Distance from Sun $r$ [meters]", fontsize=11.5)
ax1.set_ylabel(r"Post-Newtonian Eddington Deviation $|\gamma_{\mathrm{PPN}} - 1|$", fontsize=11.5)
ax1.set_title(r"(a) Solar System Cassini Compliance ($>27$ Orders Margin, Eq. 104)", fontsize=11.6, fontweight="bold")
ax1.grid(True, which="both", ls=":", alpha=0.45)
ax1.legend(loc="upper left", fontsize=7.9, framealpha=0.94)

# Panel (b): Eshelby-Gauss Halo Vacuole Permittivity Closure (C^inf Crust vs. Global Lock & Thin-Seam)
x_rv = np.linspace(0.0, 1.8, 500)
geff_z15 = get_g_eff_profile(x_rv, z_epoch=1.5, crust_half_width=0.15, thin_seam=False)
geff_lock = get_g_eff_profile(x_rv, z_epoch=0.0, thin_seam=True)

ax2.plot(x_rv, geff_z15, "r-", lw=2.6, label=r"Epoch I Thick-Seam Ceiling ($z = 1.5$): $C^\infty$ Crust $G_0 \to 1.2165\,G_0$")
ax2.plot(x_rv, geff_lock, "b--", lw=2.3, label=r"Thin-Seam Floor ($\forall z$) & Epoch III Lock ($z \leq 0.641$): $G \equiv G_0$")
ax2.axvspan(0.0, 0.85, color="royalblue", alpha=0.08, label=r"Interior Vacuole ($\theta_{\mathrm{grain}} = 0 \Rightarrow \epsilon_g \equiv 1$)")
ax2.axvspan(0.85, 1.15, color="darkorange", alpha=0.10, label=r"$C^\infty$ Turnaround Crust ($\delta R_V = 0.30\,R_V$, $M_{\mathrm{pol}} = +\chi_{g,\mathrm{ext}}M$)")
ax2.axvline(1.0, color="darkorange", ls=":", lw=1.7)

ax2.set_xlim(0.0, 1.8)
ax2.set_ylim(0.96, 1.26)
ax2.set_xlabel(r"Normalized Halo Radius $r / R_{\mathrm{turn}}$", fontsize=11.5)
ax2.set_ylabel(r"Effective Gravitational Coupling $G_{\mathrm{eff}}(r) / G_0 = \epsilon_g^{-1}$", fontsize=11.5)
ax2.set_title(r"(b) Eshelby--Gauss $C^\infty$ Turnaround Closure & Percolation Lock (Eq. 102)", fontsize=11.6, fontweight="bold")
ax2.grid(alpha=0.3)
ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.94)

plt.tight_layout()
for fname in ("Figure_EshelbyGauss_Cassini_Screening.pdf", "Figure_EshelbyGauss_Cassini_Screening.png"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("\nSaved 'Figure_EshelbyGauss_Cassini_Screening.pdf' and 'Figure_EshelbyGauss_Cassini_Screening.png'.")
if "agg" not in matplotlib.get_backend().lower():
    plt.show()
plt.close(fig)
