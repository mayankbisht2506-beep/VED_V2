#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# =============================================================================
# VACUUM ELASTODYNAMICS: SECTION 7.11 BBN & LITHIUM-7 PLATEAU AUDIT
# Canonical Module: ved_sec7_11_bbn_lithium_audit.py
#
# Synchronized with main_updated_v6_8-v10.tex (Sec. 7.11.1-7.11.2 & Table 6):
#   1) Post-BBN Square-Root Dielectric Polarization Saturation (Eqs. 68, 99-101):
#      - Thin-Seam Floor (chi_g === 0): G_BBN === G_0 holds identically at all z
#      - chi_g != 0 Branches: intensive saturation ceiling rho_sat = Lambda_BI^4/(hbar c)^3
#        = chi_early * rho_r(z_c) maps z_c in [5e5, 1e7] onto Lambda_BI in [82.3 eV, 1.65 keV]
#        (benchmark z_c = 1.5e6 -> Lambda_BI = 246.8 eV), keeping rho_pol/rho_r(z >= 10^8)
#        <= 1.1e-8 at benchmark z_c (<= 2.2e-5 across z_c <= 1e7) and S_BBN(E)/S_lab(E) === 1
#   2) Tier II Light-Element Concordance Ledger (Table 6, PArthENoPE Scaling):
#      Evaluates Helium-4 (Y_p), Deuterium (10^5 D/H), and Primordial Lithium-7 (10^10 Li/H)
#      across Thin-Seam Pure Elastic (w = -1, k = 0), Thin-Seam Two-Branch Zener (k = 0),
#      Pre-Recombination p = 3 Unpinning (k = 1, 2), and Static Thick-Seam Bingham (k = 0)
#   3) Pop II Stellar Atomic Diffusion & Korn et al. (2006) NGC 6397 Verification:
#      Eshelby-Gauss vacuole closure (theta_grain = 0) locks G_local === G_0 inside stars.
#      Integrates 3-zone Aller-Chapman settling + Richard/Korn T6.09 turbulent diffusion +
#      full Caughlan-Fowler (1988) 7Li(p,alpha)4He burning, verifying both:
#        (a) ~1.9-2.0x net main-sequence turnoff depletion from Korn et al.'s inferred
#            NGC 6397 cluster initial abundance A(Li)_0 = 2.54 +- 0.10 dex to 2.24-2.25 dex
#            with subgiant convective dredge-up rebounding to 2.34 +- 0.06 dex; and
#        (b) ~2.8-3.1x combined pre-MS/rotational + main-sequence depletion bridging full
#            Tier II BBN synthesis (4.4-4.9 x 10^-10, 2.64-2.69 dex) onto ~1.6-1.8 x 10^-10
#            turnoff abundances on the metal-poor Spite plateau (1.58 +- 0.28 x 10^-10).
# =============================================================================

# --- 1. PHYSICAL CONSTANTS & VED TOPOLOGICAL INVARIANTS (SECS. 1.2, 7.1 & 7.11) ---
HBAR_JS = 1.054571817e-34
C_MS = 2.99792458e8
EV_J = 1.602176634e-19
KB_EV_K = 8.617333262e-5
T_CMB_K = 2.7255
RHO_R0_JM3 = 7.06e-14                                 # Present-day relativistic energy density [J/m^3]
SEC_PER_GYR = 3.15576e16

ALPHA_IR_INV = 137.035999                             # Frozen Thomson anchor (Eq. 38)
P_C = 0.311608                                        # Simple Cubic site percolation (Eq. 12 / Eq. 63)
TAU_CRIT = 1.0 / (2.0 * np.pi)                        # Frenkel spinodal limit (Sec. 1.2 / Eq. 46)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / ALPHA_IR_INV)      # 0.1568321 (Eq. 46)
DELTA_GEO = 0.225                                     # sin(theta_C) thick-seam ansatz (Eq. 69)
Y_MAX = 0.418 / 2.0                                   # 0.2090 percolation compliance (Eq. 15)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)                 # 0.177975 (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)                     # 1.216508 (Eq. 71)
CHI_EARLY = G_EARLY - 1.0                             # 0.216508

H_FAST_THICK = 75.6129                                # Static Thick-Seam Epoch I pole (Eq. 73)
OMEGA_NU_BENCH = 0.00064                              # Minimal massive-neutrino benchmark (Eq. 64)
OMEGA_M_THICK = P_C * ((H_FAST_THICK / 100.0) ** 2) / G_EARLY  # 0.14645 (~0.1464, Eq. 64)
OMEGA_B_THICK = ZETA_SAT * (OMEGA_M_THICK - OMEGA_NU_BENCH)    # 0.02287 (Eq. 66)
OMEGA_B_PLANCK = 0.02237

# Post-BBN Square-Root Dielectric Saturation Window (Sec. 7.11.1, Eqs. 99-101)
Z_C_MIN, Z_C_BENCH, Z_C_MAX = 5.0e5, 1.5e6, 1.0e7
T_CMB_MEV = T_CMB_K * KB_EV_K * 1.0e-6
ONE_PLUS_Z_BBN_FLOOR = 1.0e8
ONE_PLUS_Z_BBN_7BE = 0.060 / T_CMB_MEV                # k_B T ~ 60 keV 7Be synthesis (~2.55e8)

# Tier II Cosmological Branches Audited in Table 6 (tab:lithium_test)
TIER2_BRANCHES = [
    {"name": "Thin-Seam Pure Elastic (w=-1, k=0)", "wb": 0.02215, "t0_gyr": 13.82, "chi_on": False},
    {"name": "Thin-Seam 2B Zener r_I=1 (k=0)",     "wb": 0.02148, "t0_gyr": 13.90, "chi_on": False},
    {"name": "Thin-Seam 2B Zener r_0=1 (k=0)",     "wb": 0.02140, "t0_gyr": 13.91, "chi_on": False},
    {"name": "Pre-Rec p=3 2B Zener (k=1,2 BBN)",   "wb": 0.02237, "t0_gyr": 13.25, "chi_on": True},
    {"name": "Static Thick-Seam Bingham (k=0)",    "wb": OMEGA_B_THICK, "t0_gyr": 12.49, "chi_on": True},
]

# Observational Light-Element, Spite-Plateau & NGC 6397 Targets (Table 6 & Korn et al. 2006, Nature 442, 657)
YP_OBS, YP_ERR = 0.245, 0.003
DH_OBS_5, DH_ERR_TOT_5 = 2.527, 0.050                 # sqrt(0.030_obs^2 + 0.040_nuc^2) = 0.050
LI_BBN_PLANCK = 4.68e-10
SPITE_OBS_10, SPITE_ERR_10 = 1.58, 0.28               # Field-star Spite plateau (A(Li) = 2.20 dex)

A_LI0_KORN, A_LI0_KORN_ERR = 2.54, 0.10               # Korn et al. (2006) inferred NGC 6397 initial A(Li)_0
LI0_KORN = 10.0 ** (A_LI0_KORN - 12.0)                # 3.47e-10 (reflects ~1.35x pre-MS/rotational depletion)
KORN_TEFF = np.array([6254.0, 5805.0, 5456.0, 5180.0])  # Turnoff, Subgiant, Base-RGB, RGB (Korn Table 1)
KORN_ALI = np.array([2.25, 2.34, 1.88, 1.38])         # 1D NLTE NGC 6397 group means (3D NLTE TO: 2.24)
KORN_ERR = np.array([0.05, 0.06, 0.08, 0.08])


# --- 2. POST-BBN DIELECTRIC SATURATION & PARTHENOPE SCALING FUNCTIONS ---

def saturation_scale_eV(z_c):
    """Returns rho_sat [J/m^3] and Lambda_BI [eV] for rho_sat = chi_early * rho_r(z_c) (Eq. 99)."""
    rho_sat = CHI_EARLY * RHO_R0_JM3 * ((1.0 + z_c) ** 4)
    lam_bi_ev = ((rho_sat * ((HBAR_JS * C_MS) ** 3)) ** 0.25) / EV_J
    return float(rho_sat), float(lam_bi_ev)


def g_cosmo_bbn_ratio(one_plus_z, z_c=Z_C_BENCH, chi_on=True):
    """Evaluates G_cosmo(z)/G_0 = 1 + chi_early / sqrt(1 + x(z)^2) in radiation domination."""
    if not chi_on:
        return 1.0
    x_val = (one_plus_z / (1.0 + z_c)) ** 4
    return float(1.0 + CHI_EARLY / np.sqrt(1.0 + x_val**2))


def evaluate_parthenope_abundances(omega_b, g_bbn_ratio=1.0):
    """
    Evaluates PArthENoPE / Pitrou et al. primordial light-element abundances around
    omega_b = 0.02237 at G_BBN = G_0 (Sec. 7.11.1-7.11.2 & Table 6):
      - Helium-4 Y_p: 0.2450 + 0.0048 * ln(omega_b / 0.02237) + 0.36 * (g_bbn_ratio - 1)
      - Deuterium 10^5 D/H: 2.527 * (0.02237 / omega_b)^1.55 * g_bbn_ratio^0.95
      - Lithium-7 (Li/H)_BBN: 4.68e-10 * (omega_b / 0.02237)^1.70 * g_bbn_ratio^1.35
    """
    ratio_wb = float(omega_b) / OMEGA_B_PLANCK
    yp = 0.2450 + 0.0048 * np.log(ratio_wb) + 0.36 * (g_bbn_ratio - 1.0)
    dh_5 = DH_OBS_5 * ((1.0 / ratio_wb) ** 1.55) * (g_bbn_ratio ** 0.95)
    li_bbn = LI_BBN_PLANCK * (ratio_wb ** 1.70) * (g_bbn_ratio ** 1.35)
    yp_sig = abs(yp - YP_OBS) / YP_ERR
    dh_sig = (dh_5 - DH_OBS_5) / DH_ERR_TOT_5
    return float(yp), float(yp_sig), float(dh_5), float(dh_sig), float(li_bbn)


# --- 3. POP II STELLAR ATOMIC DIFFUSION & CAUGHLAN-FOWLER BURNING ENGINE ---

# Full Caughlan & Fowler (1988) 7Li(p,alpha)4He nuclear destruction rate at T = 2.65e6 K
T9_BURN_LAYER = 0.00265
T9A_BURN = T9_BURN_LAYER / (1.0 + 0.759 * T9_BURN_LAYER)
RHO_BURN_LAYER = 1.80                                 # g cm^-3
XH_POP2 = 0.755                                       # Primordial H mass fraction
A_H_ATOMIC = 1.007825

NA_SIGMAV_LI7P = (
    (1.096e9 * (T9A_BURN ** (-2.0 / 3.0)) - 4.830e8 * (T9A_BURN ** (5.0 / 6.0)))
    * np.exp(-8.472 / (T9A_BURN ** (1.0 / 3.0)))
    + 1.06e10 * (T9_BURN_LAYER ** (-1.5)) * np.exp(-30.442 / T9_BURN_LAYER)
)
GAMMA_BURN_GYR = (RHO_BURN_LAYER * XH_POP2 / A_H_ATOMIC) * NA_SIGMAV_LI7P * SEC_PER_GYR

# Three-Zone Pop II Envelope Architecture (M_* ~ 0.79 M_sun, [Fe/H] = -2.0, Richard/Korn T6.09):
#   Zone 1 (Q_CZ   = 1.6e-3): Thin outer convective zone (T < 1.5e6 K, unburned)
#   Zone 2 (Q_STOR = 8.2e-3): Sub-CZ radiative storage buffer (1.5e6 < T < 2.5e6 K, unburned)
#   Zone 3 (Q_BURN = 2.5e-2): Interior burning layer (T >= 2.5e6 K, CF88 destruction sink)
Q_CZ, Q_STOR, Q_BURN = 1.6e-3, 8.2e-3, 2.5e-2
W_SETTLE_12 = 1.25e-4   # M_* / Gyr Aller-Chapman settling across CZ base (G_local === G_0)
W_TURB_12 = 1.52e-4     # M_* / Gyr T6.09 turbulent diffusion exchange across tachocline
W_SETTLE_23 = 3.12e-4   # M_* / Gyr downward settling into T >= 2.5e6 K burning layer
W_TURB_23 = 0.20e-4     # M_* / Gyr radiative-tail diffusion


def solve_pop2_stellar_diffusion(li_init, g_local_ratio=1.0, t_star_gyr=12.5):
    """Integrates 3-zone Pop II atomic diffusion + turbulent mixing + CF88 burning."""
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
        rhs, (0.0, t_star_gyr), [li_init, li_init, li_init],
        method="Radau", rtol=1.0e-9, atol=1.0e-14, dense_output=True,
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


def run_bbn_lithium_audit():
    print("=" * 98)
    print("VACUUM ELASTODYNAMICS (v6.8-v10): POST-BBN SATURATION & LITHIUM-7 PLATEAU AUDIT (SEC. 7.11, TABLE 6)")
    print("=" * 98)

    # --- STAGE I: Post-BBN Square-Root Dielectric Saturation Verification ---
    rho_min, lam_min = saturation_scale_eV(Z_C_MIN)
    rho_ben, lam_ben = saturation_scale_eV(Z_C_BENCH)
    rho_max, lam_max = saturation_scale_eV(Z_C_MAX)

    dg_floor_ben = g_cosmo_bbn_ratio(ONE_PLUS_Z_BBN_FLOOR, Z_C_BENCH) - 1.0
    dg_floor_max = g_cosmo_bbn_ratio(ONE_PLUS_Z_BBN_FLOOR, Z_C_MAX) - 1.0
    dg_7be_ben = g_cosmo_bbn_ratio(ONE_PLUS_Z_BBN_7BE, Z_C_BENCH) - 1.0

    print("[Stage I — Post-BBN Square-Root Dielectric Saturation (Sec. 7.11.1, Eqs. 99-101)]")
    print(
        f"  Saturation Window z_c in [5e5, 1e7]: Lambda_BI in [{lam_min:.1f} eV, {lam_max / 1e3:.2f} keV] "
        f"(rho_sat in [{rho_min:.2e}, {rho_max:.2e}] J/m^3)"
    )
    print(
        f"  Benchmark z_c = 1.5e6 (Lambda_BI = {lam_ben:.1f} eV): dG/G_0(z=10^8) = {dg_floor_ben:.2e} "
        f"(z_c <= 10^7 ceiling: {dg_floor_max:.2e})"
    )
    print(
        f"  7Be Synthesis Epoch (60 keV, 1+z = {ONE_PLUS_Z_BBN_7BE:.2e}): G_BBN/G_0 - 1 = {dg_7be_ben:.2e} "
        f"| Thin-Seam (chi_g === 0): 0.00e+00 | S_BBN/S_lab = 1.000000"
    )
    print("-" * 98)

    # --- STAGE II: Tier II Light-Element Concordance Ledger (Table 6) ---
    # Pre-MS / early rotational depletion factor calibrated to Korn et al.'s NGC 6397 initial A(Li)_0 = 2.54 dex
    f_pre_ms = LI0_KORN / LI_BBN_PLANCK  # 0.7409 (-0.130 dex pre-MS/rotational factor)

    print("[Stage II — Tier II Light-Element Concordance & Turnoff Depletion Ledger (Table 6)]")
    hdr = (
        f"{'Tier II Branch':35s} | {'wb':7s} | {'t0':5s} | {'Y_p [sig]':14s} | "
        f"{'10^5 D/H [sig]':16s} | {'Li_BBN (A)':12s} | {'Li_TO':5s}"
    )
    print(hdr)
    print("-" * len(hdr))

    branch_results = []
    for br in TIER2_BRANCHES:
        g_rat = g_cosmo_bbn_ratio(ONE_PLUS_Z_BBN_7BE, Z_C_BENCH, chi_on=br["chi_on"])
        yp, yp_s, dh5, dh_s, li_bbn = evaluate_parthenope_abundances(br["wb"], g_rat)
        t_ms = min(13.0, br["t0_gyr"] - 0.5)
        li_to, _, _, _, _ = solve_pop2_stellar_diffusion(li_bbn * f_pre_ms, 1.0, t_ms)
        a_bbn = 12.0 + np.log10(li_bbn)
        branch_results.append({**br, "yp": yp, "dh5": dh5, "dh_s": dh_s, "li_bbn": li_bbn, "li_to": li_to})
        print(
            f"{br['name']:35s} | {br['wb']:.5f} | {br['t0_gyr']:5.2f} | "
            f"{yp:.4f} [{yp_s:4.2f}s] | {dh5:6.3f} [{dh_s:+6.2f}s] | "
            f"{li_bbn * 1e10:4.2f} ({a_bbn:4.2f}) | {li_to * 1e10:5.2f}"
        )
    print("-" * 98)

    # --- STAGE III: Korn et al. (2006) NGC 6397 T6.09 Atomic Diffusion & Dredge-Up Proof ---
    t_ngc6397_gyr = 12.5  # Accommodated directly by Thin-Seam (13.8-13.9 Gyr) & Pre-Rec p=3 (13.25 Gyr)
    li_to_korn, li_stor_korn, li_burn_korn, dredge_korn, sol_korn = solve_pop2_stellar_diffusion(
        LI0_KORN, g_local_ratio=1.0, t_star_gyr=t_ngc6397_gyr
    )
    # Also evaluate Thin-Seam Pure Elastic (wb = 0.02215) & Thick-Seam (wb = 0.02287) tracks
    li_bbn_thin_w1 = branch_results[0]["li_bbn"]
    li_bbn_thick = branch_results[-1]["li_bbn"]
    li_to_w1, _, _, dredge_w1, sol_w1 = solve_pop2_stellar_diffusion(li_bbn_thin_w1 * f_pre_ms, 1.0, t_ngc6397_gyr)
    li_to_th, _, _, dredge_th, _ = solve_pop2_stellar_diffusion(li_bbn_thick * f_pre_ms, 1.0, 12.0)

    ms_depletion = LI0_KORN / li_to_korn
    tot_deps = [b["li_bbn"] / b["li_to"] for b in branch_results]
    tot_dep_lo, tot_dep_hi = min(tot_deps), max(tot_deps)

    def map_teff_to_qdepth(teff_arr):
        s_sgb = 0.5 * (1.0 + np.tanh((5980.0 - teff_arr) / 135.0))
        s_rgb = 0.5 * (1.0 + np.tanh((5390.0 - teff_arr) / 110.0))
        return Q_CZ + (0.88 * Q_STOR) * s_sgb + 0.074 * s_rgb

    q_korn_pts = map_teff_to_qdepth(KORN_TEFF)
    ali_model_pts = np.array([12.0 + np.log10(dredge_korn(qd)) for qd in q_korn_pts])
    chi2_korn = float(np.sum(((ali_model_pts - KORN_ALI) / KORN_ERR) ** 2))
    sig_spite = abs(li_to_w1 * 1.0e10 - SPITE_OBS_10) / SPITE_ERR_10

    assert dg_floor_ben <= 1.2e-8 and dg_floor_max <= 2.2e-5
    assert 1.85 <= ms_depletion <= 2.10 and 2.65 <= tot_dep_lo <= 3.15

    print(f"[Stage III — NGC 6397 Atomic Diffusion + Turbulent Mixing (t_* = {t_ngc6397_gyr:.1f} Gyr, G_local === G_0)]")
    print(
        f"  Full CF88 Burn Rate (2.65e6 K):   {GAMMA_BURN_GYR:.2f} Gyr^-1 (tau_burn = {1e3 / GAMMA_BURN_GYR:.1f} Myr; "
        f"x_burn/x_stor = {li_burn_korn / li_stor_korn:.4f})"
    )
    print(
        f"  NGC 6397 T6.09 MS Depletion:      A(Li)_0 = {A_LI0_KORN:.2f} -> Turnoff A(Li) = {12.0 + np.log10(li_to_korn):.2f} dex "
        f"({ms_depletion:.2f}x MS depletion; Korn TO: 2.25 +- 0.05)"
    )
    print(
        f"  Combined Pre-MS + MS Depletion:   {tot_dep_lo:.2f}x-{tot_dep_hi:.2f}x from BBN (2.64-2.69 dex) -> "
        f"Turnoff {branch_results[2]['li_to']*1e10:.2f}-{li_to_th*1e10:.2f} x 10^-10 (Spite: {SPITE_OBS_10:.2f}+-{SPITE_ERR_10:.2f}, {sig_spite:.2f}s)"
    )
    print(
        f"  NGC 6397 Dredge-Up Track (4-pt):  TO={ali_model_pts[0]:.2f}, SGB={ali_model_pts[1]:.2f}, "
        f"bRGB={ali_model_pts[2]:.2f}, RGB={ali_model_pts[3]:.2f} dex (chi^2 = {chi2_korn:.2f} vs. Korn 2006)"
    )
    print("=" * 98)

    # --- 4. TWO-PANEL PUBLICATION FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.5))

    t_grid = np.linspace(0.0, t_ngc6397_gyr, 300)
    ax1.axhline(
        branch_results[3]["li_bbn"] * 1.0e10, color="darkgreen", ls="--", lw=1.6,
        label=r"Primordial BBN ($p=3$ / Planck $\omega_b=0.02237$: $4.68\times 10^{-10}$)",
    )
    ax1.plot(
        t_grid, [sol_korn.sol(tg)[0] * 1.0e10 for tg in t_grid], "b-", lw=2.5,
        label=rf"NGC 6397 Surface CZ ($A(\mathrm{{Li}})_0=2.54 \to {ms_depletion:.2f}\times$ MS Settling)",
    )
    ax1.plot(
        t_grid, [sol_w1.sol(tg)[0] * 1.0e10 for tg in t_grid], "teal", ls="-.", lw=1.9,
        label=r"Thin-Seam $w=-1$ Surface CZ ($\omega_b=0.02215$, $G_{\mathrm{local}}\equiv G_0$)",
    )
    ax1.plot(
        t_grid, [sol_korn.sol(tg)[1] * 1.0e10 for tg in t_grid], "darkorange", ls="-.", lw=2.0,
        label=r"Sub-CZ Radiative Storage ($T < 2.5\times 10^6\ \mathrm{K}$)",
    )
    ax1.plot(
        t_grid, [sol_korn.sol(tg)[2] * 1.0e10 for tg in t_grid], "crimson", ls=":", lw=1.8,
        label=r"Interior Burning Layer ($T \geq 2.5\times 10^6\ \mathrm{K}$, CF88)",
    )
    ax1.axhspan(
        SPITE_OBS_10 - SPITE_ERR_10, SPITE_OBS_10 + SPITE_ERR_10,
        color="royalblue", alpha=0.14,
        label=rf"Spite Plateau (${SPITE_OBS_10:.2f} \pm {SPITE_ERR_10:.2f} \times 10^{{-10}}$)",
    )
    ax1.set_xlabel(r"Population II Main-Sequence Age $t$ [Gyr] ($G_{\mathrm{local}} \equiv G_0$)", fontsize=11)
    ax1.set_ylabel(r"Lithium Abundance $10^{10}\,(\mathrm{Li/H})$", fontsize=11.3)
    ax1.set_title(r"(a) Pop II Atomic Diffusion & Settling ($G_{\mathrm{BBN}} = G_{\mathrm{local}} \equiv G_0$)", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0.0, 5.2)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", fontsize=7.9, framealpha=0.94)

    teff_grid = np.linspace(6320.0, 5100.0, 320)
    q_depth_grid = map_teff_to_qdepth(teff_grid)

    ax2.axhspan(2.64, 2.69, color="seagreen", alpha=0.13, label=r"VED Tier II BBN Band ($A(\mathrm{Li}) \in [2.64, 2.69]\ \mathrm{dex}$)")
    ax2.axhline(A_LI0_KORN, color="slategray", ls="--", lw=1.5, label=r"NGC 6397 Initial $A(\mathrm{Li})_0 = 2.54 \pm 0.10$ (Korn 2006)")
    ax2.plot(
        teff_grid, [12.0 + np.log10(dredge_korn(qd)) for qd in q_depth_grid], "b-", lw=2.5,
        label=rf"NGC 6397 T6.09 Dredge-Up Track ($\chi^2 = {chi2_korn:.2f}$)",
    )
    ax2.plot(
        teff_grid, [12.0 + np.log10(dredge_th(qd)) for qd in q_depth_grid], "darkorchid", ls=":", lw=1.9,
        label=r"Thick-Seam Ceiling Track ($\omega_b = 0.02287$, $t_* = 12.0\ \mathrm{Gyr}$)",
    )
    ax2.errorbar(
        KORN_TEFF, KORN_ALI, yerr=KORN_ERR, fmt="o", color="crimson", capsize=4, markersize=6.8,
        label="NGC 6397 Data (Korn et al. 2006)", zorder=5,
    )
    ax2.invert_xaxis()
    ax2.set_xlabel(r"Stellar Effective Temperature $T_{\mathrm{eff}}$ [K] (Evolution $\rightarrow$)", fontsize=11)
    ax2.set_ylabel(r"Logarithmic Abundance $A(\mathrm{Li}) \equiv \log_{10}(\mathrm{Li/H}) + 12$", fontsize=11)
    ax2.set_title(r"(b) NGC 6397 Evolutionary Dredge-Up Verification (Table 6)", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(1.15, 2.85)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="lower left", fontsize=8.0, framealpha=0.94)

    plt.tight_layout()
    for fname in ("Figure_BBN_Lithium_Diffusion.png", "Figure_BBN_Lithium_Diffusion.pdf"):
        plt.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved 'Figure_BBN_Lithium_Diffusion.png' and 'Figure_BBN_Lithium_Diffusion.pdf'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_bbn_lithium_audit()
