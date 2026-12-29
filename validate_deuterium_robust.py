#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v11): PRIMORDIAL DEUTERIUM BBN KINETIC AUDIT
# Canonical Module: ved_sec7_11_deuterium_bbn_kinetic_audit.py
#
# Synchronized with main_updated_v6_8-v11.tex:
#   - Sec. 6.3, Sec. 7.1.3 (Eqs. 64-66) & Sec. 7.5 (Eq. 88): Intra-Grain Mass &
#     Nuclear Binding Invariance (m_p, m_d, B_D = 2.224 MeV, alpha_IR^-1 =
#     137.035999 = const) and Tier II Frenkel Baryon Partition (f_b <= zeta_sat).
#   - Sec. 7.11.1 (Eqs. 68, 99-101): Post-BBN Square-Root Dielectric Saturation
#     on chi_g != 0 Branches (z_c in [5e5, 1e7], benchmark z_c = 1.5e6,
#     Lambda_BI in [82.3 eV, 1.65 keV]) vs. Exact Identical G_BBN === G_0 on
#     the Hashin-Shtrikman Thin-Seam Floor (chi_g === 0).
#   - Table 5 (tab:zener_branch) & Table 6 (tab:lithium_test): Multi-Branch
#     Post-Bottleneck Gamow Nuclear Burn Kinetics (k_B T_bn ~ 66.1 keV -> 8 keV,
#     LUNA 2020 d(p,gamma)3He + Leonard/PArthENoPE d(d,n)3He + d(d,p)3H) vs.
#     PArthENoPE Power-Law Scaling Across All Tier II Cosmological Branches.
# =============================================================================

# --- 1. INVARIANT INTRA-GRAIN NUCLEAR CONSTANTS & OBSERVATIONAL TARGETS ---
HBAR_JS = 1.054571817e-34
C_MS = 2.99792458e8
C_CM_S = 2.99792458e10
EV_J = 1.602176634e-19
BARN_CM2 = 1.0e-24
ZETA_3 = 1.202056903159594
HBAR_C_MEV_CM = 1.973269804e-11
HBAR_MEV_S = 6.582119569e-22
M_PL_MEV = 1.220890e22
T_CMB_K = 2.7255
T_CMB_MEV = T_CMB_K * 8.617333262e-11
RHO_R0_JM3 = 7.06e-14

# Strict Intra-Grain Constants (Sec. 6.3 & Sec. 7.5, Eq. 88)
ALPHA_IR_INV = 137.035999                               # Frozen Thomson limit (Eq. 38)
ALPHA_EM = 1.0 / ALPHA_IR_INV
M_P_MEV = 938.272088
M_D_MEV = 1875.612942
B_D_MEV = 2.22457
MU_DP_MEV = (M_P_MEV * M_D_MEV) / (M_P_MEV + M_D_MEV)
MU_DD_MEV = 0.5 * M_D_MEV
EG_DP = 2.0 * MU_DP_MEV * ((np.pi * ALPHA_EM) ** 2)     # 0.6580 MeV Gamow energy
EG_DD = 2.0 * MU_DD_MEV * ((np.pi * ALPHA_EM) ** 2)     # 0.9869 MeV Gamow energy

# Observational Targets (Table 5 & Table 6: Cooke et al. / PDG; Planck 2018 baseline)
OBS_DH_105 = 2.527
OBS_DH_ERR = 0.030
NUC_DH_SYS = 0.040
TOT_DH_ERR = float(np.hypot(OBS_DH_ERR, NUC_DH_SYS))    # 0.050 combined 1-sigma
OMEGA_B_PLANCK = 0.02237

# --- 2. VED TOPOLOGICAL INVARIANTS & TIER II BRANCH PARAMETERS ---
P_C = 0.311608                                          # Simple Cubic site percolation (Eq. 12 / Eq. 61)
TAU_CRIT = 1.0 / (2.0 * np.pi)                          # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 * ALPHA_EM)            # 0.1568321 interfacial capacity (Eq. 46)
B_VISC = np.sqrt(1.0 - ZETA_SAT / 3.0)                  # 0.9735105 viscous braking factor (Eq. 78)
DELTA_GEO = 0.225                                       # sin(theta_C) thick-seam ansatz (Eq. 69)
Y_MAX = 0.418 / 2.0                                     # 0.2090 percolation compliance (Eq. 15)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)                   # 0.177975 compliance shift (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)                       # 1.216508 Epoch I thick-seam ceiling (Eq. 71)
CHI_EARLY = G_EARLY - 1.0                               # 0.216508

H_FAST_EXACT = 75.6129                                  # Thick-seam Epoch I ceiling (Eq. 73)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC                   # 73.6100 km s^-1 Mpc^-1 (Eq. 79)
OMEGA_NU_PHYS = 0.00064                                 # Minimal 0.06 eV massive-nu density (Eq. 64)
OMEGA_M_VED = P_C * ((H_FAST_EXACT / 100.0) ** 2) / G_EARLY  # 0.14645 (Eq. 64)
OMEGA_CB_VED = OMEGA_M_VED - OMEGA_NU_PHYS                   # 0.14581 (Eq. 64)
OMEGA_B_VED = round(float(ZETA_SAT * OMEGA_CB_VED), 5)       # 0.02287 (Eq. 66, unrounded 0.022868)

# Post-BBN Square-Root Dielectric Saturation Window (Sec. 7.11.1, Eqs. 99-101)
Z_C_MIN, Z_C_BENCH, Z_C_MAX = 5.0e5, 1.5e6, 1.0e7


def saturation_scale_eV(z_c):
    """Returns rho_sat [J/m^3] and Lambda_BI [eV] for rho_sat = chi_early * rho_r(z_c) (Eq. 99)."""
    rho_sat = CHI_EARLY * RHO_R0_JM3 * ((1.0 + z_c) ** 4)
    lam_bi_ev = ((rho_sat * ((HBAR_JS * C_MS) ** 3)) ** 0.25) / EV_J
    return float(rho_sat), float(lam_bi_ev)


# --- 3. GAMOW THERMALLY-AVERAGED NUCLEAR RATES (LUNA 2020 + LEONARD/PARTHENOPE) ---
def S_dp_luna(E_mev):
    """LUNA 2020 (Mossa et al., Nature 587, 210) astrophysical S-factor for d(p,gamma)3He [MeV cm^2]."""
    return (0.212e-6 + 5.97e-6 * E_mev + 5.40e-6 * (E_mev ** 2)) * BARN_CM2


def S_dd_total(E_mev):
    """Leonard et al. / PArthENoPE total S-factor for d(d,n)3He + d(d,p)3H [MeV cm^2]."""
    return (0.1063 + 0.260 * E_mev) * BARN_CM2


T_TAB_MEV = np.geomspace(0.008, 0.120, 320)
_E_GRID = np.geomspace(1.0e-4, 1.5, 2600)
_DE_GRID = np.diff(_E_GRID)
SV_DP_TAB = np.empty_like(T_TAB_MEV)
SV_DD_TAB = np.empty_like(T_TAB_MEV)

for _i, _Tm in enumerate(T_TAB_MEV):
    _pref_dp = C_CM_S * np.sqrt(8.0 / (np.pi * MU_DP_MEV)) * (_Tm ** (-1.5))
    _ig_dp = S_dp_luna(_E_GRID) * np.exp(-_E_GRID / _Tm - np.sqrt(EG_DP / _E_GRID))
    SV_DP_TAB[_i] = _pref_dp * float(np.sum(0.5 * (_ig_dp[:-1] + _ig_dp[1:]) * _DE_GRID))

    _pref_dd = C_CM_S * np.sqrt(8.0 / (np.pi * MU_DD_MEV)) * (_Tm ** (-1.5))
    _ig_dd = S_dd_total(_E_GRID) * np.exp(-_E_GRID / _Tm - np.sqrt(EG_DD / _E_GRID))
    SV_DD_TAB[_i] = _pref_dd * float(np.sum(0.5 * (_ig_dd[:-1] + _ig_dd[1:]) * _DE_GRID))


def solve_deuterium_burn(wb_val, mode="post_bbn_sat", z_c=Z_C_BENCH, t_bn_ref=0.06607):
    """
    Integrates post-bottleneck Deuterium nuclear burning (4He-chain stoichiometry):
      dY_d / dt = -n_b(T) * [ 2 <sigma v>_dp(T) X_p Y_d + <sigma v>_dd(T) Y_d^2 ]
    from Saha photo-dissociation bottleneck opening T_bn(eta_b) down to T = 8 keV.
      - mode="std" or "thin_seam": G_cosmo(T) === G_0 identically across all T
      - mode="post_bbn_sat":       G_cosmo(T)/G_0 = 1 + chi_early / sqrt(1 + x(T)^2) (Eqs. 68, 99-101)
      - mode="unscreened":         hypothetical G_cosmo(T) = G_early = 1.2165 G_0 (no saturation)
    """
    eta_b = 273.9e-10 * float(wb_val)
    g_rho_post_ee = 3.3626

    def g_pol_of_T(T_mev):
        if mode in ("std", "thin_seam"):
            return 1.0
        if mode == "unscreened":
            return G_EARLY
        one_plus_z = T_mev / T_CMB_MEV
        x_sat = (one_plus_z / (1.0 + z_c)) ** 4
        return float(1.0 + CHI_EARLY / np.sqrt(1.0 + (x_sat ** 2)))

    saha_const = B_D_MEV / t_bn_ref + np.log(273.9e-10 * OMEGA_B_PLANCK)
    T_bn = B_D_MEV / (saha_const - np.log(eta_b))
    T_end = 0.008

    # Initial bottleneck neutron mass fraction from Table 6 Y_p(omega_b, G_BBN)
    g_bn = g_pol_of_T(T_bn)
    if mode == "unscreened":
        yp_val = 0.2639
    else:
        yp_val = 0.2450 + 0.0048 * np.log(float(wb_val) / OMEGA_B_PLANCK) + 0.36 * (g_bn - 1.0)
    Xn_bn = 0.5 * yp_val
    Xp_free = 1.0 - 2.0 * Xn_bn
    Yd_init = Xn_bn

    def rhs(x, y):
        T_m = np.exp(-x)
        Yd = max(float(y[0]), 0.0)
        n_b_cm3 = eta_b * (2.0 * ZETA_3 / (np.pi ** 2)) * ((T_m / HBAR_C_MEV_CM) ** 3)
        Hz = (np.sqrt(8.0 * (np.pi ** 3) * g_pol_of_T(T_m) * g_rho_post_ee / 90.0) * (T_m ** 2) / M_PL_MEV) / HBAR_MEV_S
        sv_dp = float(np.interp(T_m, T_TAB_MEV, SV_DP_TAB))
        sv_dd = float(np.interp(T_m, T_TAB_MEV, SV_DD_TAB))
        rate_burn = n_b_cm3 * (2.0 * sv_dp * Xp_free * Yd + 1.0 * sv_dd * (Yd ** 2))
        return [-rate_burn / Hz]

    sol = solve_ivp(
        rhs, (-np.log(T_bn), -np.log(T_end)), [Yd_init],
        method="Radau", rtol=1.0e-9, atol=1.0e-12, dense_output=True,
    )
    dh_105 = (float(sol.y[0, -1]) / Xp_free) * 1.0e5
    return float(dh_105), float(T_bn), float(Xp_free), float(yp_val), float(g_bn), sol


def run_deuterium_bbn_audit():
    print("=" * 108)
    print("VACUUM ELASTODYNAMICS (v6.8-v11): PRIMORDIAL DEUTERIUM BBN KINETIC AUDIT (SECS. 7.1.3, 7.11.1, TABLES 5-6)")
    print("=" * 108)

    # Calibrate effective Saha bottleneck opening T_bn_ref (~66.1 keV) to standard G_0 Planck BBN
    t_bn_cal = brentq(
        lambda tb: solve_deuterium_burn(OMEGA_B_PLANCK, "std", t_bn_ref=tb)[0] - OBS_DH_105,
        0.055, 0.095, xtol=1.0e-10,
    )

    # --- STAGE I: Post-BBN Square-Root Dielectric Saturation & Gravity-Only Drift ---
    rho_min, lam_min = saturation_scale_eV(Z_C_MIN)
    rho_ben, lam_ben = saturation_scale_eV(Z_C_BENCH)
    rho_max, lam_max = saturation_scale_eV(Z_C_MAX)

    dh_pl, tbn_pl, xp_pl, yp_pl, _, sol_pl = solve_deuterium_burn(OMEGA_B_PLANCK, "std", t_bn_ref=t_bn_cal)
    dh_sat_ben, _, _, _, g_bn_ben, _ = solve_deuterium_burn(OMEGA_B_PLANCK, "post_bbn_sat", z_c=Z_C_BENCH, t_bn_ref=t_bn_cal)
    dh_sat_max, _, _, _, g_bn_max, _ = solve_deuterium_burn(OMEGA_B_PLANCK, "post_bbn_sat", z_c=Z_C_MAX, t_bn_ref=t_bn_cal)

    drift_ben_pct = (dh_sat_ben / dh_pl - 1.0) * 100.0
    drift_max_pct = (dh_sat_max / dh_pl - 1.0) * 100.0

    print("[Stage I - Post-BBN Square-Root Dielectric Saturation Gate (Sec. 7.11.1, Eqs. 68, 99-101)]")
    print(
        f"  Effective Bottleneck Opening:      k_B T_bn = {t_bn_cal * 1e3:.2f} keV (Sec. 7.11.1: ~66.1 keV; "
        f"{t_bn_cal * 11.6045:.2f} GK, 1+z_bn = {t_bn_cal / T_CMB_MEV:.2e})"
    )
    print(
        f"  Saturation Window z_c in [5e5,1e7]: Lambda_BI in [{lam_min:.1f} eV, {lam_max / 1e3:.2f} keV] "
        f"(benchmark z_c = 1.5e6 -> {lam_ben:.1f} eV, rho_sat = {rho_ben:.2e} J/m^3)"
    )
    print(
        f"  Gravity-Only Drift (wb = 0.02237): Thin-Seam (chi_g === 0) = 0.000000% | "
        f"z_c = 1.5e6: dG/G_0(T_bn) = {g_bn_ben - 1.0:.2e} ({drift_ben_pct:+.6f}%) | "
        f"z_c = 1e7 ceiling: {g_bn_max - 1.0:.2e} ({drift_max_pct:+.4f}%)"
    )
    print("-" * 108)

    # --- STAGE II: Multi-Branch Tier II Deuterium Kinetic Ledger (Table 5 & Table 6) ---
    branch_specs = [
        ("Planck 2018 LCDM Baseline",          OMEGA_B_PLANCK, "std"),
        ("Thin-Seam Pure Elastic (w=-1, k=0)", 0.02215,        "thin_seam"),
        ("Thin-Seam 2B Zener r_I=1 (k=0)",     0.02148,        "thin_seam"),
        ("Thin-Seam 2B Zener r_0=1 (k=0)",     0.02140,        "thin_seam"),
        ("Pre-Rec p=3 2B Zener (k=1,2 BBN)",   0.02237,        "post_bbn_sat"),
        ("Pre-Rec p=2.60 Unpinning Diag.",     0.02250,        "post_bbn_sat"),
        ("Thick-Seam Zener +zeta/2 (k=0)",     0.02239,        "post_bbn_sat"),
        ("Thick-Seam Zener +zeta (k=0)",       0.02206,        "post_bbn_sat"),
        ("Static Thick-Seam Bingham (k=0)",    OMEGA_B_VED,    "post_bbn_sat"),
        ("Unscreened G_early=1.2165 Control",  OMEGA_B_VED,    "unscreened"),
    ]

    print("[Stage II - Multi-Branch Post-Bottleneck Deuterium Burn Kinetics (Tables 5 & 6, sigma_tot = 0.050)]")
    hdr = (
        f"{'Tier II Branch / Control':35s} | {'omega_b':7s} | {'Y_p':6s} | {'T_bn [keV]':10s} | "
        f"{'ODE 10^5 D/H':15s} | {'PArth 10^5 D/H':15s}"
    )
    print(hdr)
    print("-" * len(hdr))

    results = {}
    for bname, wb_v, bmode in branch_specs:
        dh_ode, tbn_v, xp_v, yp_v, gbn_v, sol_v = solve_deuterium_burn(wb_v, bmode, z_c=Z_C_BENCH, t_bn_ref=t_bn_cal)
        sig_ode = (dh_ode - OBS_DH_105) / TOT_DH_ERR
        g_parth = G_EARLY if bmode == "unscreened" else gbn_v
        dh_parth = OBS_DH_105 * ((OMEGA_B_PLANCK / float(wb_v)) ** 1.55) * (g_parth ** 0.95)
        sig_parth = (dh_parth - OBS_DH_105) / TOT_DH_ERR
        results[bname] = {
            "wb": float(wb_v), "dh_ode": dh_ode, "sig_ode": sig_ode,
            "dh_parth": dh_parth, "sig_parth": sig_parth,
            "tbn": tbn_v, "xp": xp_v, "yp": yp_v, "sol": sol_v,
        }
        print(
            f"{bname:35s} | {wb_v:7.5f} | {yp_v:6.4f} | {tbn_v * 1e3:10.3f} | "
            f"{dh_ode:6.3f} [{sig_ode:+5.2f}s] | {dh_parth:6.3f} [{sig_parth:+5.2f}s]"
        )

    r_thick = results["Static Thick-Seam Bingham (k=0)"]
    r_w1 = results["Thin-Seam Pure Elastic (w=-1, k=0)"]
    r_rI = results["Thin-Seam 2B Zener r_I=1 (k=0)"]
    r_r0 = results["Thin-Seam 2B Zener r_0=1 (k=0)"]
    r_un = results["Unscreened G_early=1.2165 Control"]

    kin_slope = np.log(r_thick["dh_ode"] / dh_pl) / np.log(OMEGA_B_VED / OMEGA_B_PLANCK)

    # Assertions matching manuscript Section 7.11.1, Table 5, and Table 6
    assert abs(t_bn_cal * 1e3 - 66.07) < 0.05
    assert abs(kin_slope - (-1.55)) < 0.02
    assert abs(drift_ben_pct) < 1.0e-4 and abs(drift_max_pct) < 0.02
    assert abs(r_thick["dh_ode"] - 2.442) < 0.002 and abs(r_thick["sig_ode"] - (-1.70)) < 0.03
    assert abs(r_w1["dh_ode"] - 2.566) < 0.003
    assert 2.68 < r_rI["dh_ode"] < 2.70 and 2.70 < r_r0["dh_ode"] < 2.72
    assert r_un["sig_ode"] > 7.5

    print("-" * 108)
    print(
        f"  Kinetic Baryon Slope d ln(D/H)/d ln(omega_b) = {kin_slope:.2f} (matches PArthENoPE -1.55 scaling in Table 6) | "
        f"Unscreened G_early = +{r_un['sig_ode']:.2f}s (excluded)."
    )
    print("=" * 108)

    # --- 4. TWO-PANEL PUBLICATION FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.7), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Panel (a): Post-Bottleneck Kinetic Burn-Out Trajectories Across Tier II Regimes
    def burn_curve(res_item):
        t_kev = np.geomspace(res_item["tbn"] * 1.0e3, 12.0, 300)
        y_vals = [float(res_item["sol"].sol(-np.log(tk * 1.0e-3))[0]) / res_item["xp"] * 1.0e5 for tk in t_kev]
        return t_kev, np.array(y_vals)

    tk_pl, yc_pl = burn_curve(results["Planck 2018 LCDM Baseline"])
    tk_w1, yc_w1 = burn_curve(r_w1)
    tk_rI, yc_rI = burn_curve(r_rI)
    tk_r0, yc_r0 = burn_curve(r_r0)
    tk_th, yc_th = burn_curve(r_thick)
    tk_un, yc_un = burn_curve(r_un)

    ax1.loglog(tk_pl, yc_pl, "k--", lw=2.0, label=rf"Planck $\Lambda$CDM & Pre-Rec $p=3$ ($\omega_b = 0.02237 \to 2.527$)")
    ax1.loglog(tk_w1, yc_w1, color="teal", ls="-.", lw=2.1, label=rf"Thin-Seam Pure Elastic $w=-1$ ($\omega_b = 0.02215 \to {r_w1['dh_ode']:.3f}$)")
    ax1.fill_between(tk_r0, np.interp(tk_r0, tk_rI[::-1], yc_rI[::-1]), yc_r0, color="seagreen", alpha=0.22)
    ax1.loglog(tk_r0, yc_r0, color="darkgreen", lw=2.2, label=rf"Thin-Seam 2B Zener $[r_{{\mathrm{{I}}}},r_0]=1$ ($2.69\mathrm{{-}}2.70$, $\chi_g \equiv 0$)")
    ax1.loglog(tk_th, yc_th, color="#1f77b4", lw=2.5, label=rf"Thick-Seam Bingham ($\omega_b = 0.02287$, $z_c = 1.5\times 10^6 \to {r_thick['dh_ode']:.3f}$)")
    ax1.loglog(tk_un, yc_un, color="crimson", ls="-.", lw=2.0, label=rf"Unscreened $G_{{\mathrm{{early}}}} = 1.2165\,G_0$ Control (${r_un['dh_ode']:.3f}$, $+7.7\sigma$)")
    ax1.axhline(OBS_DH_105, color="royalblue", ls=":", lw=1.5, label=rf"Observed Plateau (${OBS_DH_105:.3f} \times 10^{{-5}}$)")

    ax1.invert_xaxis()
    ax1.set_xlabel(r"Plasma Temperature $k_B T$ [keV] (Cooling $\rightarrow$)", fontsize=11.2)
    ax1.set_ylabel(r"Deuterium-to-Hydrogen Ratio $10^5\,(\mathrm{D/H})$", fontsize=11.2)
    ax1.set_title(r"(a) Post-Bottleneck Nuclear Burn Kinetics ($k_B T_{\mathrm{bn}} \approx 66.1\ \mathrm{keV}$)", fontsize=11.6, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.28)
    ax1.legend(loc="upper right", fontsize=7.7, framealpha=0.94)

    # Panel (b): Final Freeze-Out Abundance Comparison Across Tier II Branches (Tables 5 & 6)
    bar_items = [
        ("Thin 2BZ\n($r_0=1$)",        r_r0["dh_ode"],    "darkgreen"),
        ("Thin $w=-1$\n($k=0$)",       r_w1["dh_ode"],    "teal"),
        ("Planck /\nPre-Rec $p=3$",    dh_pl,             "dimgray"),
        ("Thick Zener\n($+\zeta/2$)",  results["Thick-Seam Zener +zeta/2 (k=0)"]["dh_ode"], "slateblue"),
        ("Thick Bingham\n($k=0$)",     r_thick["dh_ode"], "#1f77b4"),
        ("Unscreened\n$G_{\\mathrm{early}}$", r_un["dh_ode"], "crimson"),
    ]
    x_idx = np.arange(len(bar_items))
    bars = ax2.bar(x_idx, [b[1] for b in bar_items], color=[b[2] for b in bar_items], width=0.56, alpha=0.88)

    ax2.axhline(OBS_DH_105, color="royalblue", ls="--", lw=1.6, label=rf"Observed $10^5\,\mathrm{{D/H}} = {OBS_DH_105:.3f} \pm {OBS_DH_ERR:.3f}$")
    ax2.axhspan(
        OBS_DH_105 - OBS_DH_ERR, OBS_DH_105 + OBS_DH_ERR, color="royalblue", alpha=0.18,
        label=rf"$1\sigma$ Obs. ($\pm {OBS_DH_ERR:.3f}$) / Obs.+Nuc. ($\pm {TOT_DH_ERR:.3f}$)",
    )
    ax2.axhspan(OBS_DH_105 - TOT_DH_ERR, OBS_DH_105 + TOT_DH_ERR, color="royalblue", alpha=0.08)

    for bar in bars:
        hb = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0, hb + 0.022,
            f"{hb:.3f}", ha="center", va="bottom", fontsize=9.3, fontweight="bold",
        )

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([b[0] for b in bar_items], fontsize=8.6)
    ax2.set_ylim(2.15, 3.08)
    ax2.set_ylabel(r"Final Primordial Deuterium $10^5\,(\mathrm{D/H})$", fontsize=11.2)
    ax2.set_title(r"(b) Tier II Primordial Deuterium Concordance (Tables 5 & 6)", fontsize=11.6, fontweight="bold")
    ax2.grid(axis="y", alpha=0.30)
    ax2.legend(loc="upper left", fontsize=8.3, framealpha=0.94)

    fig.tight_layout()
    for fname in ("Figure_BBN_Deuterium_Strict.pdf", "Figure_BBN_Deuterium_Strict.png"):
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved 'Figure_BBN_Deuterium_Strict.pdf' and 'Figure_BBN_Deuterium_Strict.png'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_deuterium_bbn_audit()
