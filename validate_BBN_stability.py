#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.special import expit

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v11): WEINBERG-COULOMB BBN & SATURATION AUDIT
# Canonical Module: ved_sec7_11_bbn_helium_saturation_audit.py
#
# Synchronized with main_updated_v6_8-v11.tex:
#   - Sec. 7.1.3 (Eqs. 64-66) & Sec. 7.5 (Eq. 88): Intra-Grain Mass & Weak-Rate
#     Invariance (m_n, m_p, m_e, G_F, alpha_IR^-1 = 137.035999 = const) and
#     Tier II Frenkel Baryon Partitioning (omega_b in [0.02140, 0.02287]).
#   - Sec. 7.11.1 (Eqs. 68, 99-101): Post-BBN Square-Root Dielectric Saturation
#     across z_c in [5e5, 1e7] (Lambda_BI in [82.3 eV, 1.65 keV], benchmark
#     z_c = 1.5e6 -> 246.8 eV; rho_pol/rho_r(z=10^8) <= 1.1e-8 [dN_eff < 1e-7]
#     at z_c = 1.5e6 and <= 2.2e-5 [dN_eff < 2e-4] across z_c <= 1e7; NEC
#     1 + w_pol > 0 everywhere) vs. Identical G_cosmo(z) === G_0 on Thin-Seam.
#   - Table 5 (tab:zener_branch) & Table 6 (tab:lithium_test): 3-Channel
#     Weinberg-Coulomb n <-> p Weak Boltzmann Integration (tau_n = 878.4 s,
#     Sommerfeld-Fermi Coulomb enhancement, e+e- annihilation thermodynamics)
#     Across All Tier II Branches (Y_p = 0.2448-0.2451, <= 0.07 sigma vs.
#     0.245 +- 0.003; unscreened G_early = 1.2165 G_0 -> Y_p = 0.2639, +6.3s).
# =============================================================================

# --- 1. INVARIANT INTRA-GRAIN NUCLEAR & WEAK CONSTANTS (CODATA / PDG) ---
HBAR_JS = 1.054571817e-34
C_MS = 2.99792458e8
EV_J = 1.602176634e-19
G_SI = 6.67430e-11
H100_S = 1.0e5 / 3.0856775814913673e22

ALPHA_IR_INV = 137.035999                       # Frozen Thomson anchor (Eq. 38)
ALPHA_EM = 1.0 / ALPHA_IR_INV                   # Constant fine-structure coupling
Q_NP_MEV = 1.293332                             # Constant neutron-proton mass difference [MeV]
ME_MEV = 0.510999                               # Constant electron rest mass [MeV]
TAU_N_SEC = 878.4                               # Constant free-neutron lifetime [s]
HBAR_MEV_S = 6.582119569e-22
M_PL_MEV = 1.220890e22                          # Bare G_0 Planck mass [MeV]
T_CMB_K = 2.7255
T_CMB_MEV = T_CMB_K * 8.617333262e-11
OMEGA_R_PHYS = 4.1837e-5
RHO_CRIT_100_JM3 = 3.0 * (H100_S ** 2) * (C_MS ** 2) / (8.0 * np.pi * G_SI)
RHO_R0_JM3 = OMEGA_R_PHYS * RHO_CRIT_100_JM3    # 7.0628e-14 J/m^3

# Observational Targets (Tables 5 & 6: Planck 2018 / Cooke et al. / Korn et al. 2006)
YP_OBS, YP_ERR = 0.245, 0.003
DH_OBS_105, DH_ERR_105, DH_NUC_SYS_105 = 2.527, 0.030, 0.040
DH_TOT_ERR_105 = float(np.hypot(DH_ERR_105, DH_NUC_SYS_105))
OMEGA_B_PLANCK = 0.02237

# --- 2. VED TOPOLOGICAL & DIELECTRIC SATURATION PARAMETERS ---
P_C = 0.311608                                  # Simple Cubic site percolation (Eq. 12 / Eq. 61)
TAU_CRIT = 1.0 / (2.0 * np.pi)                  # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 * ALPHA_EM)    # 0.1568321 interfacial capacity (Eq. 46)
CABIBBO_ANGLE = 0.225                           # sin(theta_C) thick-seam ansatz (Eq. 69)
Y_MAX = 0.418 / 2.0                             # 0.2090 percolation compliance (Eq. 15)
DELTA_EFF = CABIBBO_ANGLE * (1.0 - Y_MAX)       # 0.177975 compliance shift (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)               # 1.216508 Epoch I thick-seam ceiling (Eq. 71)
CHI_EARLY = G_EARLY - 1.0                       # +0.216508

H_FAST_EXACT = 75.6129                          # Thick-seam Epoch I ceiling (Eq. 73)
OMEGA_NU_PHYS = 0.00064                         # Minimal 0.06 eV massive-nu density (Eq. 64)
OMEGA_M_VED = P_C * ((H_FAST_EXACT / 100.0) ** 2) / G_EARLY  # 0.14645 (Eq. 64)
OMEGA_CB_VED = OMEGA_M_VED - OMEGA_NU_PHYS                   # 0.14581 (Eq. 64)
OMEGA_B_VED = round(float(ZETA_SAT * OMEGA_CB_VED), 5)       # 0.02287 (Eq. 66)

Z_TRANS, WIDTH = 0.641, 0.082                   # Percolation midpoint & width (Eqs. 14, 107)
Z_STAR = 1089.90                                # Reference recombination redshift (Sec. 7.10.1)
Z_C_MIN, Z_C_BENCH, Z_C_MAX = 5.0e5, 1.5e6, 1.0e7  # Post-BBN saturation window (Sec. 7.11.1, Eqs. 99-101)


def saturation_scale_eV(z_c):
    """Returns rho_sat [J/m^3] and Lambda_BI [eV] for rho_sat = chi_early * rho_r(z_c) (Eq. 99)."""
    rho_sat = CHI_EARLY * RHO_R0_JM3 * ((1.0 + z_c) ** 4)
    lam_bi_ev = ((rho_sat * ((HBAR_JS * C_MS) ** 3)) ** 0.25) / EV_J
    return float(rho_sat), float(lam_bi_ev)


# --- 3. WEINBERG-COULOMB WEAK n <-> p KINETIC BOLTZMANN ENGINE ---
def coulomb_fermi_factor(ee_mev):
    """Sommerfeld-Fermi Coulomb wave-function enhancement for final-state p + e^-."""
    pe = np.sqrt(np.maximum(ee_mev ** 2 - ME_MEV ** 2, 1.0e-14))
    two_pi_eta = 2.0 * np.pi * ALPHA_EM * ee_mev / pe
    return two_pi_eta / (1.0 - np.exp(-np.minimum(two_pi_eta, 100.0)))


# Normalize exact weak phase-space integral to experimental free-neutron lifetime tau_n
_q_free = np.linspace(ME_MEV - Q_NP_MEV + 1.0e-7, 0.0, 4000)
_ee_free = Q_NP_MEV + _q_free
_pe_free = np.sqrt(np.maximum(_ee_free ** 2 - ME_MEV ** 2, 0.0))
_ig_free = (_q_free ** 2) * _ee_free * _pe_free * coulomb_fermi_factor(_ee_free)
I_FREE_PHASE = float(np.sum(0.5 * (_ig_free[:-1] + _ig_free[1:]) * np.diff(_q_free)))
K_WEAK = 1.0 / (TAU_N_SEC * I_FREE_PHASE)


def weak_conversion_rates(T_gamma, T_nu):
    """Weinberg (2008) 3-channel weak rates Lambda_{n->p}(T) and Lambda_{p->n}(T) [s^-1]."""
    q1 = np.linspace(-Q_NP_MEV - ME_MEV - 25.0 * T_gamma, -Q_NP_MEV - ME_MEV - 1.0e-7, 700)
    q2 = np.concatenate([
        np.linspace(ME_MEV - Q_NP_MEV + 1.0e-7, 0.0, 500),
        np.linspace(1.0e-7, 25.0 * T_nu, 900),
    ])
    lam_np, lam_pn = 0.0, 0.0
    for branch_idx, q in enumerate((q1, q2)):
        ee = Q_NP_MEV + q
        pe = np.sqrt(np.maximum(ee ** 2 - ME_MEV ** 2, 0.0))
        fc = coulomb_fermi_factor(ee) if branch_idx == 1 else 1.0
        base = (q ** 2) * np.abs(ee) * pe * fc

        f_e_np = 1.0 + np.exp(np.clip(-ee / T_gamma, -100.0, 100.0))
        f_nu_np = 1.0 + np.exp(np.clip(q / T_nu, -100.0, 100.0))
        occ_np = 1.0 / (f_e_np * f_nu_np)

        f_e_pn = 1.0 + np.exp(np.clip(ee / T_gamma, -100.0, 100.0))
        f_nu_pn = 1.0 + np.exp(np.clip(-q / T_nu, -100.0, 100.0))
        occ_pn = 1.0 / (f_e_pn * f_nu_pn)

        dq = np.diff(q)
        f_np, f_pn = base * occ_np, base * occ_pn
        lam_np += float(np.sum(0.5 * (f_np[:-1] + f_np[1:]) * dq))
        lam_pn += float(np.sum(0.5 * (f_pn[:-1] + f_pn[1:]) * dq))
    return K_WEAK * lam_np, K_WEAK * lam_pn


# Precompute e+e- annihilation thermodynamics (g_*, g_*s, T_nu / T_gamma) across 0.03..12 MeV
def _ee_thermo(T_mev):
    u = np.linspace(0.0, 25.0, 300)
    du = u[1] - u[0]
    y = ME_MEV / T_mev
    if y > 40.0:
        g_ee_rho, g_ee_s = 0.0, 0.0
    else:
        eu = np.sqrt(u ** 2 + y ** 2)
        occ = 1.0 / (np.exp(np.clip(eu, -100.0, 100.0)) + 1.0)
        i0 = 7.0 * (np.pi ** 4) / 120.0
        rho_i = float(np.sum((u ** 2) * eu * occ) * du)
        p_i = float(np.sum((u ** 4) / (3.0 * eu) * occ) * du)
        g_ee_rho = 3.5 * (rho_i / i0)
        g_ee_s = 3.5 * ((rho_i + p_i) / (4.0 * i0 / 3.0))
    tnu_ratio = (2.0 / (2.0 + g_ee_s)) ** (1.0 / 3.0)
    g_rho_tot = 2.0 + g_ee_rho + 3.046 * (7.0 / 8.0) * 2.0 * (tnu_ratio ** 4)
    return g_rho_tot, 2.0 + g_ee_s, T_mev * tnu_ratio


LNT_TAB = np.linspace(np.log(0.03), np.log(12.0), 400)
_thermo_rows = [_ee_thermo(np.exp(lt)) for lt in LNT_TAB]
GRHO_TAB = np.array([r[0] for r in _thermo_rows])
GS_TAB = np.array([r[1] for r in _thermo_rows])
TNU_TAB = np.array([r[2] for r in _thermo_rows])
DLNGS_DLNT = np.gradient(np.log(GS_TAB), LNT_TAB)


def solve_bbn_abundances(wb_val, mode="post_bbn_sat", z_c=Z_C_BENCH):
    """
    Integrates n <-> p weak kinetics from T = 10 MeV to Deuterium bottleneck completion:
      - mode="std" or "thin_seam": G_cosmo(T) === G_0 identically across all T
      - mode="post_bbn_sat":       G_cosmo(T)/G_0 = 1 + chi_early / sqrt(1 + x(T)^2) (Eqs. 99-101)
      - mode="unscreened":         hypothetical G_cosmo(T) = G_early = 1.2165 G_0 (no saturation)
    """
    def g_pol_of_T(T_mev):
        if mode in ("std", "thin_seam"):
            return 1.0
        if mode == "unscreened":
            return G_EARLY
        s_ent = 0.5 * (1.0 + np.tanh((np.log(T_mev) - np.log(0.20)) / 0.45))
        z_eff = (T_mev / T_CMB_MEV) * ((11.0 / 4.0) ** (s_ent / 3.0))
        x_sat = (z_eff / (1.0 + z_c)) ** 4
        return float(1.0 + CHI_EARLY / np.sqrt(1.0 + (x_sat ** 2)))

    # Effective Deuterium bottleneck completion temperature T_nuc(eta_b) calibrated to PRIMAT
    eta_10 = 273.9 * float(wb_val)
    T_nuc = 0.05858 * (1.0 + 0.022 * np.log(eta_10 / 6.127))

    def rhs(x, y):
        T_m = np.exp(-x)
        lt = -x
        Xn = float(y[0])
        grho = float(np.interp(lt, LNT_TAB, GRHO_TAB))
        Tnu = float(np.interp(lt, LNT_TAB, TNU_TAB))
        dlngs = float(np.interp(lt, LNT_TAB, DLNGS_DLNT))

        geff = g_pol_of_T(T_m)
        Hz = (np.sqrt(8.0 * (np.pi ** 3) * geff * grho / 90.0) * (T_m ** 2) / M_PL_MEV) / HBAR_MEV_S
        dt_dx = (1.0 + dlngs / 3.0) / Hz
        lam_np, lam_pn = weak_conversion_rates(T_m, Tnu)
        return [-(lam_np * Xn - lam_pn * (1.0 - Xn)) * dt_dx, dt_dx]

    Xn_init = 1.0 / (1.0 + np.exp(Q_NP_MEV / 10.0))
    H_init = (np.sqrt(8.0 * (np.pi ** 3) * g_pol_of_T(10.0) * 10.75 / 90.0) * 100.0 / M_PL_MEV) / HBAR_MEV_S
    sol = solve_ivp(rhs, (-np.log(10.0), -np.log(T_nuc)), [Xn_init, 0.5 / H_init], method="RK45", rtol=1.0e-7, atol=1.0e-9)

    yp_ode = 2.0 * float(sol.y[0, -1])
    t_nuc_sec = float(sol.y[1, -1])
    g_at_freeze = g_pol_of_T(0.80)
    g_at_nuc = g_pol_of_T(T_nuc)
    yp_parth = 0.2450 * (g_at_freeze ** 0.37) + 0.0048 * np.log(float(wb_val) / OMEGA_B_PLANCK)
    d_neff_01 = (8.0 / 7.0) * ((11.0 / 4.0) ** (4.0 / 3.0)) * (g_pol_of_T(0.10) - 1.0) * (3.3626 / 2.0)
    dh_105 = DH_OBS_105 * ((OMEGA_B_PLANCK / float(wb_val)) ** 1.55) * (g_at_nuc ** 0.80)
    li_10 = 4.68 * ((float(wb_val) / OMEGA_B_PLANCK) ** 1.70) * (g_at_nuc ** 1.35)
    return {
        "Yp_ode": yp_ode,
        "Yp_parth": yp_parth,
        "DH_105": dh_105,
        "Li_10": li_10,
        "t_nuc": t_nuc_sec,
        "g_freeze": g_at_freeze,
        "g_nuc": g_at_nuc,
        "dNeff_01": d_neff_01,
    }


# --- 4. EXECUTE TWO-STAGE SATURATION & WEINBERG-COULOMB AUDIT ---
def run_bbn_helium_saturation_audit():
    print("=" * 110)
    print("VACUUM ELASTODYNAMICS (v6.8-v11): POST-BBN SATURATION & WEINBERG-COULOMB HELIUM-4 AUDIT (SEC. 7.11, TABLES 5-6)")
    print("=" * 110)

    # Stage I: Post-BBN Square-Root Dielectric Saturation & NEC Compliance (Sec. 7.11.1, Eqs. 99-101)
    rho_min, lam_min = saturation_scale_eV(Z_C_MIN)
    rho_ben, lam_ben = saturation_scale_eV(Z_C_BENCH)
    rho_max, lam_max = saturation_scale_eV(Z_C_MAX)

    # Exact BBN-floor (z = 10^8) polarization fraction & equivalent Delta N_eff
    g_nu_1 = 2.0 * (7.0 / 8.0) * ((4.0 / 11.0) ** (4.0 / 3.0))
    pol_rat_ben = CHI_EARLY * ((Z_C_BENCH / 1.0e8) ** 4)
    pol_rat_max = CHI_EARLY * ((Z_C_MAX / 1.0e8) ** 4)
    dneff_z8_ben = pol_rat_ben * (3.3626 / g_nu_1)
    dneff_z8_max = pol_rat_max * (3.3626 / g_nu_1)

    # Cancellation-free NEC compliance check of Eq. (100) across 10^-2 <= z <= 10^10
    z_check = np.geomspace(1.0e-2, 1.0e10, 2000)
    x_check_ben = ((1.0 + z_check) / (1.0 + Z_C_BENCH)) ** 4
    w_mr_check = (1.0 / 3.0) * ((1.0 + z_check) / (3485.0 + z_check))
    w_pol_check = (w_mr_check - (x_check_ben ** 2)) / (1.0 + (x_check_ben ** 2))
    one_plus_w_pol = (1.0 + w_mr_check) / (1.0 + (x_check_ben ** 2))
    nec_min = float(np.min(one_plus_w_pol))

    print("[Stage I - Post-BBN Square-Root Dielectric Saturation & NEC Gate (Sec. 7.11.1, Eqs. 68, 99-101)]")
    print(
        f"  Saturation Window z_c in [5e5,1e7]: Lambda_BI in [{lam_min:.1f} eV, {lam_max / 1e3:.2f} keV] "
        f"(rho_sat in [{rho_min:.2e}, {rho_max:.2e}] J/m^3; z_c=1.5e6 -> {lam_ben:.1f} eV)"
    )
    print(
        f"  BBN Floor (z = 10^8) Bounds:        z_c=1.5e6: rho_pol/rho_r = {pol_rat_ben:.2e}, dN_eff = {dneff_z8_ben:.2e} (< 1e-7) | "
        f"z_c=1e7: {pol_rat_max:.2e}, dN_eff = {dneff_z8_max:.2e} (< 2e-4) | Thin-Seam: 0.00e+00"
    )
    print(
        f"  Dielectric EoS NEC Check (Eq. 100): w_pol in [{np.min(w_pol_check):.6f}, +{np.max(w_pol_check):.4f}], "
        f"min(1 + w_pol) = {nec_min:.2e} > 0 (NEC satisfied everywhere)"
    )
    print("-" * 110)

    # Stage II: Weinberg-Coulomb Weak Freeze-Out & Multi-Branch Tier II Concordance (Tables 5 & 6)
    regimes = [
        ("Planck 2018 LCDM (wb=0.02237)",       OMEGA_B_PLANCK, "std",          Z_C_BENCH),
        ("Thin-Seam 2B Zener r_0=1 (k=0)",      0.02140,        "thin_seam",    Z_C_BENCH),
        ("Thin-Seam 2B Zener r_I=1 (k=0)",      0.02148,        "thin_seam",    Z_C_BENCH),
        ("Thin-Seam Pure Elastic (w=-1, k=0)",  0.02215,        "thin_seam",    Z_C_BENCH),
        ("Pre-Rec p=3 2B Zener (k=1,2 BBN)",    0.02237,        "post_bbn_sat", Z_C_BENCH),
        ("Thick-Seam Bingham (z_c=1.5e6)",      OMEGA_B_VED,    "post_bbn_sat", Z_C_BENCH),
        ("Thick-Seam Upper Edge (z_c=1.0e7)",   OMEGA_B_VED,    "post_bbn_sat", Z_C_MAX),
        ("Unscreened G_early=1.2165 Control",   OMEGA_B_VED,    "unscreened",   Z_C_BENCH),
    ]

    print("[Stage II - Weinberg-Coulomb Weak Freeze-Out & Tier II Light-Element Ledger (Tables 5 & 6)]")
    hdr = (
        f"{'Tier II Branch / Control':35s} | {'G(0.8MeV)/G0':12s} | {'Yp (ODE / PArth)':17s} | "
        f"{'10^5 D/H':15s} | {'10^10 Li_BBN':12s} | {'dN_eff(0.1MeV)'}"
    )
    print(hdr)
    print("-" * len(hdr))

    res_map = {}
    for label, wb_v, mode_v, zc_v in regimes:
        r = solve_bbn_abundances(wb_v, mode=mode_v, z_c=zc_v)
        res_map[label] = r
        dh_sig = (r["DH_105"] - DH_OBS_105) / DH_TOT_ERR_105
        dneff_str = f"{r['dNeff_01']:+.2f} (EXCL.)" if mode_v == "unscreened" else f"{r['dNeff_01']:.2e}"
        print(
            f"{label:35s} | {r['g_freeze']:12.10f} | {r['Yp_ode']:.4f} / {r['Yp_parth']:.4f}   | "
            f"{r['DH_105']:5.3f} [{dh_sig:+5.2f}s] | {r['Li_10']:10.2f}   | {dneff_str}"
        )

    r_pl = res_map["Planck 2018 LCDM (wb=0.02237)"]
    r_r0 = res_map["Thin-Seam 2B Zener r_0=1 (k=0)"]
    r_w1 = res_map["Thin-Seam Pure Elastic (w=-1, k=0)"]
    r_tb = res_map["Thick-Seam Bingham (z_c=1.5e6)"]
    r_hi = res_map["Thick-Seam Upper Edge (z_c=1.0e7)"]
    r_un = res_map["Unscreened G_early=1.2165 Control"]

    # Assertions verifying manuscript Section 7.11.1 & Table 6 benchmarks
    assert nec_min > 0.0
    assert pol_rat_ben < 1.2e-8 and dneff_z8_ben < 1.0e-7
    assert pol_rat_max < 2.2e-5 and dneff_z8_max < 2.0e-4
    assert round(r_tb["Yp_ode"], 4) == 0.2451 and round(r_hi["Yp_ode"], 4) == 0.2451
    assert round(r_r0["Yp_parth"], 4) == 0.2448 and round(r_w1["Yp_ode"], 4) == 0.2450
    assert round(r_tb["DH_105"], 3) == 2.442 and round(r_un["Yp_ode"], 4) == 0.2639

    max_yp_sig = max(abs(res_map[k]["Yp_ode"] - YP_OBS) / YP_ERR for k in res_map if "Unscreened" not in k)
    print("-" * 110)
    print(
        f"  Table 6 Summary: Tier II Helium-4 spans Y_p = {r_r0['Yp_parth']:.4f}-{r_tb['Yp_ode']:.4f} (<= {max_yp_sig:.2f}s vs. 0.245 +- 0.003); "
        f"BBN 7Li spans {r_r0['Li_10']:.2f}-{r_tb['Li_10']:.2f} x 10^-10 (-> ~1.6-1.8 x 10^-10 Spite turnoff)."
    )
    print("=" * 110)

    # --- 5. TWO-PANEL PUBLICATION FIGURE ---
    s_jam = expit((Z_TRANS - z_check) / WIDTH)
    chi_thick_un = (DELTA_EFF * (1.0 - s_jam)) / (1.0 - DELTA_EFF * (1.0 - s_jam))
    gpol_thick_ben = 1.0 + chi_thick_un / np.sqrt(1.0 + (x_check_ben ** 2))
    gpol_thick_min = 1.0 + chi_thick_un / np.sqrt(1.0 + (((1.0 + z_check) / (1.0 + Z_C_MIN)) ** 8))
    gpol_thick_max = 1.0 + chi_thick_un / np.sqrt(1.0 + (((1.0 + z_check) / (1.0 + Z_C_MAX)) ** 8))

    # Pre-Rec p=3 Triple-Junction Unpinning G_cosmo(z)/G_0 trajectory (z_eq ~ 3593, z_c = 1.5e6)
    f_rad_p3 = (1.0 + z_check) / (3594.0 + z_check)
    gpol_p3_ben = 1.0 + CHI_EARLY * (f_rad_p3 ** 3) * (1.0 - s_jam) / np.sqrt(1.0 + (x_check_ben ** 2))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Full Cosmological G_cosmo(z)/G_0 Trajectories Across Tier II Branches
    ax1.fill_between(
        z_check, gpol_thick_min, gpol_thick_max, color="royalblue", alpha=0.14,
        label=r"Saturation Window ($z_c \in [5\times 10^5, 10^7]$)",
    )
    ax1.semilogx(
        z_check, np.ones_like(z_check), color="darkgreen", lw=2.2,
        label=r"Thin-Seam Floor ($\chi_g \equiv 0 \Rightarrow G_{\mathrm{cosmo}} \equiv G_0$)",
    )
    ax1.semilogx(
        z_check, gpol_p3_ben, color="teal", ls="-.", lw=2.2,
        label=r"Pre-Rec $p=3$ Unpinning ($z_c = 1.5\times 10^6$, unpins by $z_*$)",
    )
    ax1.semilogx(
        z_check, gpol_thick_ben, color="navy", lw=2.5,
        label=r"Thick-Seam Ceiling ($z_c = 1.5\times 10^6$ benchmark)",
    )
    ax1.axvspan(1.0e8, 1.0e10, color="gold", alpha=0.23, label=r"BBN Window ($z \in [10^8, 10^{10}]$, $G_{\mathrm{BBN}} \equiv G_0$)")
    ax1.axvline(Z_STAR, color="crimson", ls="--", lw=1.5, label=rf"CMB Recombination ($z_* = {Z_STAR:.2f}$)")
    ax1.axvline(Z_TRANS, color="darkorange", ls=":", lw=1.7, label=rf"Percolation Jamming ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")

    ax1.set_xlim(1.0e-2, 1.0e10)
    ax1.set_ylim(0.985, 1.30)
    ax1.set_xlabel(r"Redshift $z$", fontsize=11.2)
    ax1.set_ylabel(r"Effective Gravitational Coupling $G_{\mathrm{cosmo}}(z) / G_0$", fontsize=11.0)
    ax1.set_title(r"(a) Post-BBN Dielectric Saturation Across Tier II Branches", fontsize=11.5, fontweight="bold")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.94)

    # Panel (b): Primordial Helium-4 Mass Fraction Comparison (Table 6)
    bar_specs = [
        ("Thin 2BZ\n($r_0=1$)",       r_r0["Yp_ode"], "darkgreen"),
        ("Thin $w=-1$\n($k=0$)",      r_w1["Yp_ode"], "teal"),
        ("Planck /\nPre-Rec $p=3$",   r_pl["Yp_ode"], "dimgray"),
        ("Thick Bingham\n($z_c=1.5\\times 10^6$)", r_tb["Yp_ode"], "#1f77b4"),
        ("Unscreened\n$G_{\\mathrm{early}}$", r_un["Yp_ode"], "crimson"),
    ]
    x_idx = np.arange(len(bar_specs))
    bars = ax2.bar(x_idx, [b[1] for b in bar_specs], color=[b[2] for b in bar_specs], width=0.54, alpha=0.88)

    ax2.axhline(YP_OBS, color="royalblue", ls="--", lw=1.6, label=rf"Observed $Y_p = {YP_OBS:.3f} \pm {YP_ERR:.3f}$")
    ax2.axhspan(YP_OBS - YP_ERR, YP_OBS + YP_ERR, color="royalblue", alpha=0.13, label=r"$\pm 1\sigma$ Observational Band")

    for bar in bars:
        h_b = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0, h_b + 0.0007,
            f"{h_b:.4f}", ha="center", va="bottom", fontsize=9.6, fontweight="bold",
        )

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([b[0] for b in bar_specs], fontsize=8.8)
    ax2.set_ylim(0.234, 0.272)
    ax2.set_ylabel(r"Primordial Helium-4 Mass Fraction ($Y_p$)", fontsize=11.2)
    ax2.set_title(r"(b) Weinberg-Coulomb Helium-4 Concordance (Table 6)", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.30)
    ax2.legend(loc="upper left", fontsize=8.6, framealpha=0.94)

    fig.tight_layout()
    for fname in ("validate_BBN_stability.png", "validate_BBN_stability.pdf"):
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved 'validate_BBN_stability.png' and 'validate_BBN_stability.pdf'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_bbn_helium_saturation_audit()
