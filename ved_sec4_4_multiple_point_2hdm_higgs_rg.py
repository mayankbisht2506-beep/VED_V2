#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

# =============================================================================
# VACUUM ELASTODYNAMICS: SECTION 4.4 MULTIPLE-POINT 2HDM+a+DM HIGGS RG
# Dedicated Standalone Validation Module (Canonical Repo Name:
#   ved_sec4_4_multiple_point_2hdm_higgs_rg.py)
# Synchronized with main_updated_v6_8-v10.tex (with exact -12*lambda*y_t^3 2-loop SM RGE):
#   1) Sec. 4.2 (Eqs. 42-43) & Sec. 4.4 (Eqs. 45-46): Two-Doublet Multiple-Point
#      Vacuum Tangency (min_{|H1|^2+|H2|^2=1} V_4(mu_crit) = 0,
#      d(min V_4)/d ln mu|_{mu_crit} = 0, V_4(H1, H2; mu <= M_P) >= 0) at Observed
#      Higgs Pole Mass M_{H,pole} = 125.25 +- 0.17 GeV, plus High-Scale Co-Genesis
#      (S_nu, Phi_{reh,1,2}) Threshold Stability (|Delta lambda_H| < 3e-4; S_nu < 1e-7)
#   2) Pure 2-Loop SM Baseline (Buttazzo et al. 2013 App. B.4 + 4-Loop QCD Delta y_t):
#      Instability above ~3.72e10 GeV (min lambda_SM = -0.0110) vs. SM Tangency
#      M_{H,pole}^SM = 128.73 GeV, lowered by eta_{A,B} + H_2 EW running to 126.45 GeV
#      (eta_{A,B} alone: 126.69 GeV)
#   3) Exact Z_2-Symmetric Cross-Quartic Benchmark (Z_6 = Z_7 === 0 across [M_Phi, M_P],
#      custodial (Z_3, Z_4, Z_5) = (0.0877, -0.035, -0.035)):
#      Single-ray & continuous 3D (theta, rho in [0, 1], phi) all-ray BFB positivity
#      right at lambda_H(mu_crit) = 0 (mu_crit = 2.16e14 GeV, RMS <lam_eff> = 0.160,
#      lambda_H(M_P) = +0.0045 > 0, Z_3(mu_crit) = +0.124, Z_3+Z_4-|Z_5| = +0.088)
#   4) Coupled 12-Parameter Soft-Z_2 Aligned-2HDM+DM Window zeta_u in [0.50, 0.75]:
#      a) Exact SO(2)_H basis-covariance (< 10^-14), all-step 36-channel Ginzburg-Ivanov
#         2->2 S-matrix unitarity (max|Lambda_36ch| <= 2.12-2.17 << 8*pi), and strictly
#         positive Barroso-Ferreira-Ivanov-Santos global-minimum discriminant D > 0
#      b) Continuous 3D-cone interior UV tangency across BOTH paired hybrid (2-loop SM +
#         1-loop 2HDM) and full Type-I 2-loop y_u schemes (Z_6 in [+0.090, +0.139],
#         |cos(beta-alpha)| in [1.18, 1.83]e-3, |M_{H^0} - M_{H^+}| <= 0.64-0.72 GeV,
#         mu_crit in [2.4e15, 7.5e18] GeV: strictly sub-Delta_PV on zeta_u in [0.50, 0.72]
#         in both schemes, transitioning above Delta_PV = 0.5 M_P ~ 6.10e18 GeV onto
#         Planck-slab lattice threshold matching)
#      c) Twisted-custodial a_0-A^0 portal mixing (m_{A^0,int} = m_{H^+} in [2.14, 2.26] TeV,
#         physical m_a = 2.07 TeV, bare m_{a_0} in [2.08, 2.11] TeV, m_A in [2.15, 2.30] TeV,
#         full 4-corner |Delta T_oblique| <= 2.0e-5 << 4e-4) and zeta_u -> 1.0 (-12 y_{t,2}^4)
#         coupled-quartic breakdown
#   5) Decoupled 1-Loop 2HDM+a Singlet Twist-Pseudoscalar RG Audit (lambda_{P1,2} = 0,
#      N_D = 4 Dirac DM states): all-scale perturbativity and unitarity-bounded positivity
#      tilde_lambda_a(mu) in [0, 8*pi/3] up to M_P across y_5(2 TeV) in [0.38, 0.44]
#      for tilde_lambda_a(2 TeV) in [0.133, 0.179] ([0.112, 0.181] and y_5(M_P) ~ 0.43 at
#      y_5 = 0.42; Gamma(a -> DM DMbar) = 10.8-13.2 GeV), vs. y_5 = 1.15 Landau pole at ~7.1e5 GeV
# =============================================================================

# --- 1. PHYSICAL SCALE, CUTOFF & PORTAL ANCHORS (SECS. 1.2, 4.4, 6.7 & 9.14) ---
M_PL_GEV = 1.220890e19           # Unreduced Planck cutoff M_P [GeV]
DELTA_PV_GEV = 0.5 * M_PL_GEV    # Sub-Planckian Pauli-Villars EFT cutoff Delta_PV = 0.5 M_P [GeV]

M_PHI_LOWER_GEV = 2140.0         # Lower twisted-custodial 2HDM doublet mass M_Phi [GeV]
M_PHI_BENCH_GEV = 2150.0         # Benchmark custodial 2HDM doublet mass M_Phi [GeV]
M_PHI_UPPER_TC_GEV = 2260.0      # Upper unmixed custodial doublet mass M_Phi [GeV]
M_A_PHYS_UPPER_GEV = 2300.0      # Upper physical a_0-A^0 mixed heavy pseudoscalar m_A [GeV]

M_0_MIN_GEV = 850.0              # Lower symmetric-phase Dirac DM mass bracket [GeV]
M_0_BENCH_GEV = 1002.4           # Benchmark 8-bridge Dirac DM doublet mass M_0 [GeV]
M_0_MAX_GEV = 1300.0             # Upper symmetric-phase Dirac DM mass bracket [GeV]

M_A_PHYS_GEV = 2070.0            # Physical light 2HDM+a twist pseudoscalar mass m_a [GeV]
MU_PORTAL_REF_GEV = 2000.0       # Reference matching scale for (y_5, tilde_lambda_a) [GeV]
M_SNU_MIN_GEV = 1.0e6            # Singlet Dirac-neutrinogenesis scalar S_nu threshold [GeV]
LAM_HS_EFF = -1.2e-3             # Seesaw-induced S_nu-Higgs effective quartic -2 sum y_alpha^2
M_PHIREH_MIN_GEV = 1.0e12        # Lower orthogonal family-plane Phi_{reh,1,2} threshold [GeV]
M_PHIREH_BENCH_GEV = 1.0e13      # Benchmark orthogonal family-plane Phi_{reh,1,2} threshold [GeV]

M_T_POLE_GEV = 172.7             # Top-quark pole mass m_t [GeV]
M_H_POLE_OBS = 125.25            # Observed Higgs pole mass [GeV]
M_H_POLE_ERR = 0.17              # PDG Higgs pole uncertainty [GeV]
M_W_POLE_GEV = 80.360            # W-boson pole mass [GeV] (Buttazzo Eq. 57 uses 80.384 ref)
M_Z_POLE_GEV = 91.1876           # Z-boson pole mass [GeV]
ALPHA_EM_MZ_INV = 127.90         # MS-bar electromagnetic inverse coupling at M_Z
V_EW_GEV = 246.22                # Electroweak VEV v [GeV]
ALPHA_S_MZ = 0.1180              # Strong coupling alpha_s(M_Z)

# Precomputed fine 1D theta mesh (0.125 deg) for analytical unit-disk (rho, phi) + continuous-theta 3D BFB
_TH_FINE = np.linspace(0.0, 0.5 * np.pi, 721)
_C_TH = np.cos(_TH_FINE)
_S_TH = np.sin(_TH_FINE)
_C4_TH = _C_TH**4
_S4_TH = _S_TH**4
_C2S2_TH = (_C_TH**2) * (_S_TH**2)
_C3S_TH = (_C_TH**3) * _S_TH
_CS3_TH = _C_TH * (_S_TH**3)


def _fmt_sci_tex(val):
    r"""Formats a positive float in LaTeX scientific notation m.n \times 10^{p}."""
    exp = int(np.floor(np.log10(abs(float(val)))))
    mant = float(val) / (10.0 ** exp)
    return rf"{mant:.1f}\times 10^{{{exp}}}"


# --- 2. MS-BAR MATCHING AT mu = m_t, 2-LOOP SM+DM+H2 RGEs & HIGH-SCALE THRESHOLDS ---

def sm_initial_couplings_at_mt(
    M_H_pole=M_H_POLE_OBS,
    m_t_pole=M_T_POLE_GEV,
    alpha_s_mZ=ALPHA_S_MZ,
    yt_scheme="qcd4_v68",
):
    """
    MS-bar couplings (g3, g2, g1, y_t, lambda_H) at mu = m_t = 172.7 GeV in convention
    M_{H,tree}^2 = 2 lambda_H v^2 = Z_1 v^2 (evaluated at Buttazzo Eq. 57's EW reference).
      1) yt_scheme="qcd4_v68" (default; aliases "qcd4_v62", "qcd3_v62"): incorporates the
         4-loop O(alpha_s^4) QCD pole-to-MSbar shift (Delta y_t ~ -0.00080, Marquard et al. 2015)
         relative to Buttazzo et al. (2013), giving y_t(172.7) = 0.93274 at alpha_s(M_Z) = 0.1180
         (reproducing M_H^SM = 128.73 GeV and M_H^{DM+H2} = 126.45 GeV).
      2) yt_scheme="buttazzo_eq58": 3-loop QCD + 1-loop EW polynomial of Buttazzo et al.
         (JHEP 12 (2013) 089) Eq. (58), giving y_t(172.7) = 0.93358.
    """
    dt = m_t_pole - 173.34
    dh = M_H_pole - 125.15
    das = (alpha_s_mZ - 0.1184) / 0.0007
    g3 = 1.1666 + 0.00314 * das - 0.00046 * dt
    g2 = 0.64779 + 0.00004 * dt
    g1 = np.sqrt(5.0 / 3.0) * (0.35830 + 0.00011 * dt)
    if yt_scheme == "buttazzo_eq58":
        yt = 0.93690 + 0.00556 * dt - 0.00042 * das - 0.00004 * dh
    elif yt_scheme in ("qcd4_v68", "qcd4_v62", "qcd3_v62"):
        yt = 0.93274 + 0.00550 * (m_t_pole - 172.7) - 0.00042 * ((alpha_s_mZ - 0.1180) / 0.0007)
    else:
        raise ValueError(f"Unknown yt_scheme: {yt_scheme}")
    lam = 0.12604 + 0.00206 * dh - 0.00004 * dt
    return g3, g2, g1, yt, lam


def sm_2loop_betas(g3, g2, g1, yt, lam, act_dm=False, act_h2=False, delta_b2=0.0, delta_b1=0.0):
    """
    2-loop Standard Model beta functions (Buttazzo et al. 2013 App. B.4 / Machacek & Vaughn 1984-1985)
    supplemented above M_0 by vector-like Dirac DM doublets eta_{A,B} (Delta b_2 = +4/3,
    Delta b_1^GUT = +4/5), above M_Phi by H_2 (Delta b_2 = +1/6, Delta b_1^GUT = +1/10),
    and optional UV thresholds (delta_b2, delta_b1).
    """
    k1 = 1.0 / (16.0 * (np.pi**2))
    k2 = k1**2
    B3 = -7.0
    B2 = (-19.0) / 6.0 + (4.0 / 3.0 if act_dm else 0.0) + (1.0 / 6.0 if act_h2 else 0.0) + delta_b2
    B1 = 41.0 / 10.0 + (4.0 / 5.0 if act_dm else 0.0) + (1.0 / 10.0 if act_h2 else 0.0) + delta_b1

    bg3 = k1 * B3 * (g3**3) + k2 * (g3**3) * ((-26.0) * g3**2 + 4.5 * g2**2 + 1.1 * g1**2 - 2.0 * yt**2)
    bg2 = k1 * B2 * (g2**3) + k2 * (g2**3) * (12.0 * g3**2 + (35.0 / 6.0) * g2**2 + 0.9 * g1**2 - 1.5 * yt**2)
    bg1 = k1 * B1 * (g1**3) + k2 * (g1**3) * ((44.0 / 5.0) * g3**2 + 2.7 * g2**2 + (199.0 / 50.0) * g1**2 - 1.7 * yt**2)

    byt_2l = (
        (-12.0) * yt**4 +
        (yt**2) * ((-12.0) * lam + 36.0 * g3**2 + (225.0 / 16.0) * g2**2 + (393.0 / 80.0) * g1**2) +
        6.0 * lam**2 - 108.0 * g3**4 - 5.75 * g2**4 + (1187.0 / 600.0) * g1**4 +
        9.0 * (g3**2) * (g2**2) + (19.0 / 15.0) * (g3**2) * (g1**2) - 0.45 * (g2**2) * (g1**2)
    )
    byt = k1 * yt * (4.5 * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - 0.85 * g1**2) + k2 * yt * byt_2l

    gY2 = 0.6 * g1**2
    blam_1l = (
        24.0 * lam**2 - 6.0 * yt**4 + 0.375 * (2.0 * g2**4 + (g2**2 + gY2) ** 2) +
        lam * (12.0 * yt**2 - 9.0 * g2**2 - 3.0 * gY2)
    )
    blam_2l = (
        (-312.0) * lam**3 - 3.0 * lam * yt**4 + 30.0 * yt**6 +
        (lam**2) * (108.0 * g2**2 + 21.6 * g1**2 - 144.0 * yt**2) +
        lam * (yt**2) * (80.0 * g3**2 + 22.5 * g2**2 + 8.5 * g1**2) -
        (yt**4) * (32.0 * g3**2 + 1.6 * g1**2) +
        lam * ((629.0 / 200.0) * g1**4 + (39.0 / 20.0) * (g2**2) * (g1**2) - (73.0 / 8.0) * g2**4) +
        (305.0 / 16.0) * g2**6 - (289.0 / 80.0) * (g2**4) * (g1**2) -
        (559.0 / 240.0) * (g2**2) * (g1**4) - (379.0 / 400.0) * g1**6 -
        (yt**2) * (2.25 * g2**4 - 6.3 * (g2**2) * (g1**2) + 1.71 * g1**4)
    )
    blam = k1 * blam_1l + k2 * blam_2l
    return bg3, bg2, bg1, byt, blam


def evolve_effective_quartic(
    M_H_pole,
    with_dm=False,
    with_h2=False,
    lam_eff=0.0,
    M_0_gev=M_0_BENCH_GEV,
    M_Phi_gev=M_PHI_BENCH_GEV,
    yt_scheme="qcd4_v68",
    act_snu=False,
    M_snu_gev=M_SNU_MIN_GEV,
    act_phireh=False,
    M_phireh_gev=M_PHIREH_BENCH_GEV,
    mu_max_gev=M_PL_GEV,
):
    """Integrates Eq. (46) in the Z_6 -> 0 effective cross-quartic approximation from m_t to mu_max."""
    y0 = list(sm_initial_couplings_at_mt(M_H_pole, yt_scheme=yt_scheme))
    t0, t_end = np.log(M_T_POLE_GEV), np.log(mu_max_gev)

    def rhs(t, y):
        mu = np.exp(t)
        act_d = with_dm and (mu >= M_0_gev)
        act_h = with_h2 and (mu >= M_Phi_gev)
        db2 = (1.0 / 3.0) if (act_phireh and mu >= M_phireh_gev) else 0.0
        db1 = (1.0 / 5.0) if (act_phireh and mu >= M_phireh_gev) else 0.0
        bg3, bg2, bg1, byt, blam = sm_2loop_betas(*y, act_dm=act_d, act_h2=act_h, delta_b2=db2, delta_b1=db1)
        if act_h and lam_eff > 0.0:
            blam += (lam_eff**2) / (16.0 * (np.pi**2))
        if act_snu and mu >= M_snu_gev:
            blam += 0.5 * (LAM_HS_EFF**2) / (16.0 * (np.pi**2))
        return [bg3, bg2, bg1, byt, blam]

    t_eval = np.linspace(t0, t_end, 2400)
    sol = solve_ivp(rhs, (t0, t_end), y0, t_eval=t_eval, rtol=1.0e-9, atol=1.0e-11)
    idx_min = int(np.argmin(sol.y[4]))
    return float(sol.y[4, idx_min]), float(np.exp(sol.t[idx_min])), float(sol.y[4, -1]), sol


# --- 3. SO(2)_H BASIS-COVARIANT 2HDM RGEs, WEAK-BASIS MAP & BFIS DISCRIMINANT ---

def general_2hdm_1loop_quartic_betas(g2, g1, y1, y2, Z1, Z2, Z3, Z4, Z5, Z6, Z7, wf_convention="so2_exact"):
    """
    1-loop general CP-conserving 2HDM scalar quartic beta functions (16*pi^2 * dZ_i/d ln mu)
    for V = (Z1/2)|H1|^4 + (Z2/2)|H2|^4 + Z3|H1|^2|H2|^2 + Z4|H1+H2|^2
            + [(Z5/2)(H1+H2)^2 + (Z6|H1|^2 + Z7|H2|^2)(H1+H2) + h.c.]
    with Z1 = 2*lambda_H, Z2 = 2*lambda_2, and Z3..Z7 = lambda_3..lambda_7.
      1) wf_convention="so2_exact": exact SO(2)_H basis-covariant anomalous-dimension factor (+12 Z6 y1 y2),
         matching Eq. (46)'s +6 Re(Z6 zeta_u) y_t^2 / (16 pi^2) in d(lambda_H)/d ln mu = (1/2) dZ1/d ln mu.
      2) wf_convention="branco_d8": Branco et al. (2012) Eq. D.8 literature convention (+24 Z6 y1 y2).
    """
    gY2 = 0.6 * g1**2
    G = 3.0 * g2**2 + gY2
    Ag = 0.75 * (2.0 * g2**4 + (g2**2 + gY2) ** 2)
    Ag3 = 0.75 * (2.0 * g2**4 + (g2**2 - gY2) ** 2)
    c_mix = 12.0 if wf_convention == "so2_exact" else 24.0

    bZ1 = (
        12.0 * Z1**2 + 4.0 * Z3**2 + 4.0 * Z3 * Z4 + 2.0 * Z4**2 + 2.0 * Z5**2 + 24.0 * Z6**2 -
        3.0 * G * Z1 + Ag + 12.0 * Z1 * y1**2 + c_mix * Z6 * y1 * y2 - 12.0 * y1**4
    )
    bZ2 = (
        12.0 * Z2**2 + 4.0 * Z3**2 + 4.0 * Z3 * Z4 + 2.0 * Z4**2 + 2.0 * Z5**2 + 24.0 * Z7**2 -
        3.0 * G * Z2 + Ag + 12.0 * Z2 * y2**2 + c_mix * Z7 * y1 * y2 - 12.0 * y2**4
    )
    bZ3 = (
        (Z1 + Z2) * (6.0 * Z3 + 2.0 * Z4) + 4.0 * Z3**2 + 2.0 * Z4**2 + 2.0 * Z5**2 +
        4.0 * Z6**2 + 16.0 * Z6 * Z7 + 4.0 * Z7**2 - 3.0 * G * Z3 + Ag3 +
        6.0 * Z3 * (y1**2 + y2**2) + 0.5 * c_mix * (Z6 + Z7) * y1 * y2 - 12.0 * (y1**2) * (y2**2)
    )
    bZ4 = (
        2.0 * (Z1 + Z2) * Z4 + 8.0 * Z3 * Z4 + 4.0 * Z4**2 + 8.0 * Z5**2 +
        10.0 * Z6**2 + 4.0 * Z6 * Z7 + 10.0 * Z7**2 - 3.0 * G * Z4 + 3.0 * (g2**2) * gY2 +
        6.0 * Z4 * (y1**2 + y2**2) + 0.5 * c_mix * (Z6 + Z7) * y1 * y2 - 12.0 * (y1**2) * (y2**2)
    )
    bZ5 = (
        (2.0 * (Z1 + Z2) + 8.0 * Z3 + 12.0 * Z4) * Z5 + 10.0 * Z6**2 + 4.0 * Z6 * Z7 + 10.0 * Z7**2 -
        3.0 * G * Z5 + 6.0 * Z5 * (y1**2 + y2**2) + 0.5 * c_mix * (Z6 + Z7) * y1 * y2 - 12.0 * (y1**2) * (y2**2)
    )
    bZ6 = (
        (12.0 * Z1 + 6.0 * Z3 + 8.0 * Z4 + 10.0 * Z5) * Z6 + (6.0 * Z3 + 4.0 * Z4 + 2.0 * Z5) * Z7 -
        3.0 * G * Z6 + (9.0 * y1**2 + 3.0 * y2**2) * Z6 +
        0.25 * c_mix * (Z1 + Z3 + Z4 + Z5) * y1 * y2 - 12.0 * (y1**3) * y2
    )
    bZ7 = (
        (12.0 * Z2 + 6.0 * Z3 + 8.0 * Z4 + 10.0 * Z5) * Z7 + (6.0 * Z3 + 4.0 * Z4 + 2.0 * Z5) * Z6 -
        3.0 * G * Z7 + (9.0 * y2**2 + 3.0 * y1**2) * Z7 +
        0.25 * c_mix * (Z2 + Z3 + Z4 + Z5) * y1 * y2 - 12.0 * y1 * (y2**3)
    )
    return np.array([bZ1, bZ2, bZ3, bZ4, bZ5, bZ6, bZ7])


def weak_z2_to_higgs_basis(zeta_u, Z1_target, L2, L3, L4, L5):
    """
    Maps a softly broken Z_2-graded weak-basis potential (Lambda_1..Lambda_5, Lambda_6=Lambda_7=0)
    rotated by tan(beta) = 1/zeta_u (Sec. 4.2, Eq. 42) into Higgs-basis quartics (Z1..Z7) matching Z1(M_Phi).
    """
    s = 1.0 / np.sqrt(1.0 + zeta_u**2)
    c = zeta_u * s
    L345 = L3 + L4 + L5
    L1 = (Z1_target - L2 * (s**4) - 2.0 * L345 * (c**2) * (s**2)) / (c**4)
    Z1 = Z1_target
    Z2 = L1 * (s**4) + L2 * (c**4) + 2.0 * L345 * (c**2) * (s**2)
    shift = (c**2) * (s**2) * (L1 + L2 - 2.0 * L345)
    Z3 = shift + L3
    Z4 = shift + L4
    Z5 = shift + L5
    Z6 = (-c) * s * (L1 * (c**2) - L2 * (s**2) - L345 * (c**2 - s**2))
    Z7 = (-c) * s * (L1 * (s**2) - L2 * (c**2) + L345 * (c**2 - s**2))
    return float(L1), np.array([Z1, Z2, Z3, Z4, Z5, Z6, Z7])


def barroso_global_minimum_discriminant(zeta_u, L1, L2, L3, L4, L5, M_Phi_gev=M_PHI_BENCH_GEV, v_ew=V_EW_GEV):
    """
    Barroso-Ferreira-Ivanov-Santos (JHEP 06 (2013) 045, Eq. 17) tree-level global-minimum
    discriminant D = m_12^2 (m_11^2 - k^2 m_22^2) (tan(beta) - k) [GeV^4], k = (L1/L2)^{1/4},
    in the softly broken Z_2 weak basis (tan(beta) = 1/zeta_u). Strictly D > 0 guarantees
    that the electroweak vacuum is the unique global minimum without deeper panic vacua.
    """
    s = 1.0 / np.sqrt(1.0 + zeta_u**2)
    c = zeta_u * s
    tb = s / c
    L345 = L3 + L4 + L5
    m12_sq = s * c * (M_Phi_gev**2 + 0.5 * (L4 + L5) * (v_ew**2))
    m11_sq = m12_sq * tb - 0.5 * (v_ew**2) * (L1 * (c**2) + L345 * (s**2))
    m22_sq = (m12_sq / tb) - 0.5 * (v_ew**2) * (L2 * (s**2) + L345 * (c**2))
    k = (L1 / L2) ** 0.25
    return float(m12_sq * (m11_sq - (k**2) * m22_sq) * (tb - k))


# --- 4. ALGEBRAIC SELF-TESTS, EXACT DISK+CONTINUOUS 3D BFB, 12-PARAM & 2HDM+a SOLVERS ---

def verify_so2_higgs_basis_covariance(theta_rot=0.613):
    """Verifies exact SO(2)_H doublet-basis rotation covariance of general_2hdm_1loop_quartic_betas."""
    rng = np.random.default_rng(42)
    pts = [(rng.normal(size=2) + 1j * rng.normal(size=2), rng.normal(size=2) + 1j * rng.normal(size=2)) for _ in range(16)]

    def basis_mat(p_list):
        rows = []
        for p1, p2 in p_list:
            n1 = np.real(np.vdot(p1, p1))
            n2 = np.real(np.vdot(p2, p2))
            m12 = np.vdot(p1, p2)
            rows.append([0.5 * n1**2, 0.5 * n2**2, n1 * n2, np.abs(m12) ** 2, np.real(m12**2), 2.0 * n1 * np.real(m12), 2.0 * n2 * np.real(m12)])
        return np.array(rows)

    B_orig = basis_mat(pts)
    ct, st = np.cos(theta_rot), np.sin(theta_rot)
    pts_rot = [(ct * p1 + st * p2, (-st) * p1 + ct * p2) for p1, p2 in pts]
    B_rot = basis_mat(pts_rot)

    Z0 = np.array([0.24, 0.31, 0.15, -0.05, 0.03, -0.15, 0.02])
    y0 = np.array([0.90, 0.63])
    Z_rot = np.linalg.lstsq(B_rot, B_orig @ Z0, rcond=None)[0]
    y_rot = np.array([ct * y0[0] + st * y0[1], (-st) * y0[0] + ct * y0[1]])

    b_orig = general_2hdm_1loop_quartic_betas(0.65, 0.46, y0[0], y0[1], *Z0, wf_convention="so2_exact")
    b_rot_direct = general_2hdm_1loop_quartic_betas(0.65, 0.46, y_rot[0], y_rot[1], *Z_rot, wf_convention="so2_exact")
    b_rot_mapped = np.linalg.lstsq(B_rot, B_orig @ b_orig, rcond=None)[0]
    return float(np.max(np.abs(b_rot_direct - b_rot_mapped)))


def ginzburg_ivanov_36channel_eigs(Z):
    """
    Returns all 36 Bose-normalized 2->2 tree-level scalar S-matrix scattering eigenvalues
    (with exact multiplicities 3 + 9 + 18 + 1 + 3 + 2 = 36) for general CP-conserving Z1..Z7.
    """
    z1, z2, z3, z4, z5, z6, z7 = Z
    m_t0 = np.array([
        [3.0 * z1, 2.0 * z3 + z4, 3.0 * np.sqrt(2.0) * z6],
        [2.0 * z3 + z4, 3.0 * z2, 3.0 * np.sqrt(2.0) * z7],
        [3.0 * np.sqrt(2.0) * z6, 3.0 * np.sqrt(2.0) * z7, z3 + 2.0 * z4 + 3.0 * z5],
    ])
    m_t1 = np.array([
        [z1, z4, np.sqrt(2.0) * z6],
        [z4, z2, np.sqrt(2.0) * z7],
        [np.sqrt(2.0) * z6, np.sqrt(2.0) * z7, z3 + z5],
    ])
    m_y1t1 = np.array([
        [z1, z5, np.sqrt(2.0) * z6],
        [z5, z2, np.sqrt(2.0) * z7],
        [np.sqrt(2.0) * z6, np.sqrt(2.0) * z7, z3 + z4],
    ])
    return np.concatenate([
        np.linalg.eigvalsh(m_t0),
        np.repeat(np.linalg.eigvalsh(m_t1), 3),
        np.repeat(np.linalg.eigvalsh(m_y1t1), 6),
        np.array([z3 + 2.0 * z4 - 3.0 * z5]),
        np.repeat([z3 - z5], 3),
        np.repeat([z3 - z4], 2),
    ])


def verify_smatrix_36channel_completeness():
    """Cross-checks ginzburg_ivanov_36channel_eigs against the exact 36x36 fourth-derivative tensor."""
    Z_test = np.array([0.27, 0.39, 0.18, -0.09, 0.06, -0.11, 0.04])

    def v_real(x):
        rt2 = np.sqrt(2.0)
        h1 = np.array([x[0] + 1j * x[1], x[2] + 1j * x[3]]) / rt2
        h2 = np.array([x[4] + 1j * x[5], x[6] + 1j * x[7]]) / rt2
        n1 = np.real(np.vdot(h1, h1))
        n2 = np.real(np.vdot(h2, h2))
        m12 = np.vdot(h1, h2)
        return (
            0.5 * Z_test[0] * n1**2 + 0.5 * Z_test[1] * n2**2 + Z_test[2] * n1 * n2 +
            Z_test[3] * abs(m12) ** 2 + Z_test[4] * np.real(m12**2) +
            2.0 * (Z_test[5] * n1 + Z_test[6] * n2) * np.real(m12)
        )

    pairs = [(i, j) for i in range(8) for j in range(i, 8)]
    s36 = np.zeros((36, 36))
    for a, (i, j) in enumerate(pairs):
        ni = np.sqrt(2.0) if i == j else 1.0
        for b in range(a, 36):
            k, l = pairs[b]
            nk = np.sqrt(2.0) if k == l else 1.0
            tot = 0.0
            for mask in range(16):
                x = np.zeros(8)
                sgn = 1.0
                for bit, idx_var in enumerate((i, j, k, l)):
                    sb = 1.0 if ((mask >> bit) & 1) else (-1.0)
                    sgn = sgn * sb
                    x[idx_var] += sb
                tot += sgn * v_real(x)
            val = (tot / 16.0) / (ni * nk)
            s36[a, b] = val
            s36[b, a] = val

    eigs_num = np.sort(np.linalg.eigvalsh(s36))
    eigs_ana = np.sort(ginzburg_ivanov_36channel_eigs(Z_test))
    return float(np.max(np.abs(eigs_num - eigs_ana)))


def _quad_min_unit_interval(a0, b1, c2):
    """Exact minimum of a0 + b1*x + c2*x^2 over x in [-1, 1] (array-safe)."""
    v_end = a0 - np.abs(b1) + c2
    mask = c2 > 1.0e-16
    c_safe = np.where(mask, c2, 1.0)
    x_star = (-b1) / (2.0 * c_safe)
    in_int = mask & (np.abs(x_star) < 1.0)
    v_int = np.where(in_int, a0 - (b1**2) / (4.0 * c_safe), np.inf)
    return np.minimum(v_end, v_int)


def _min_v4_at_theta(theta, Z_col):
    """Exact closed-form minimum over (rho, phi) in [0, 1] x [0, 2*pi) at a single theta."""
    z1, z2, z3, z4, z5, z6, z7 = Z_col
    c, s = np.cos(theta), np.sin(theta)
    c2s2 = (c**2) * (s**2)
    A = 0.5 * z1 * (c**4) + 0.5 * z2 * (s**4) + z3 * c2s2
    b0 = 2.0 * (z6 * (c**3) * s + z7 * c * (s**3))
    v_y0 = _quad_min_unit_interval(A, b0, c2s2 * (z4 + z5))
    v_r1 = _quad_min_unit_interval(A + c2s2 * (z4 - z5), b0, 2.0 * c2s2 * z5)
    return float(min(v_y0, v_r1))


def check_bfb_and_unitarity(Z_traj, compute_unitarity=True):
    """
    Evaluates across ALL RG steps:
      1) Deshpande-Ma BFB margins (Z3 + sqrt(Z1*Z2) and Z3 + Z4 - |Z5| + sqrt(Z1*Z2))
      2) Continuous 3D (theta in [0, pi/2], rho in [0, 1], phi in [0, 2*pi)) minimum of V_4:
         setting x = rho cos(phi), y = rho sin(phi) (x^2 + y^2 <= 1) reduces V_4 to an affine
         function of y^2 in [0, 1 - x^2], yielding exact closed-form minimization over (rho, phi)
         on the 721-node theta grid followed by continuous 1D Brent polish in theta at mu_crit
      3) Complete all-step 36-channel Ginzburg-Ivanov 2->2 S-matrix unitarity ceiling (< 8*pi)
    """
    Z1, Z2, Z3, Z4, Z5, Z6, Z7 = Z_traj
    sqrt_z1z2 = np.sqrt(np.maximum(Z1, 0.0) * np.maximum(Z2, 0.0))
    dm_charged = Z3 + sqrt_z1z2
    dm_neutral = Z3 + Z4 - np.abs(Z5) + sqrt_z1z2
    bfb_deshpande_ma = float(np.min(np.minimum(dm_charged, dm_neutral)))

    A = 0.5 * _C4_TH[:, None] * Z1 + 0.5 * _S4_TH[:, None] * Z2 + _C2S2_TH[:, None] * Z3
    b0 = 2.0 * (_C3S_TH[:, None] * Z6 + _CS3_TH[:, None] * Z7)
    v_y0 = _quad_min_unit_interval(A, b0, _C2S2_TH[:, None] * (Z4 + Z5))
    v_r1 = _quad_min_unit_interval(A + _C2S2_TH[:, None] * (Z4 - Z5), b0, 2.0 * _C2S2_TH[:, None] * Z5)
    v_theta = np.minimum(v_y0, v_r1)

    idx_th_per_step = np.argmin(v_theta, axis=0)
    ray_profile = v_theta[idx_th_per_step, np.arange(Z_traj.shape[1])].astype(float)

    # Continuous 1D polish in theta on the critical RG slice (eliminating O(10^-6) grid slack)
    idx_min_step = int(np.argmin(ray_profile))
    for j_pol in {idx_min_step, max(0, idx_min_step - 1), min(Z_traj.shape[1] - 1, idx_min_step + 1)}:
        ith = int(idx_th_per_step[j_pol])
        th_lo = float(_TH_FINE[max(0, ith - 1)])
        th_hi = float(_TH_FINE[min(len(_TH_FINE) - 1, ith + 1)])
        opt = minimize_scalar(_min_v4_at_theta, bounds=(th_lo, th_hi), args=(Z_traj[:, j_pol],), method="bounded")
        ray_profile[j_pol] = min(ray_profile[j_pol], float(opt.fun))

    max_smat = 0.0
    if compute_unitarity:
        for j in range(Z_traj.shape[1]):
            eigs = ginzburg_ivanov_36channel_eigs(Z_traj[:, j])
            max_smat = max(max_smat, float(np.max(np.abs(eigs))))

    return bfb_deshpande_ma, float(np.min(ray_profile)), ray_profile, dm_charged, dm_neutral, max_smat


def evolve_coupled_12param_2hdm(
    zeta_u,
    lam6_in,
    lam2_in=0.13,
    lam3_in=0.14,
    lam4_in=0.0,
    lam5_in=0.0,
    lam7_in=0.0,
    M_H_pole=M_H_POLE_OBS,
    M_0_gev=M_0_BENCH_GEV,
    M_Phi_gev=M_PHI_BENCH_GEV,
    wf_convention="so2_exact",
    yukawa_scheme="hybrid_2l",
    two_loop_z1=True,
    compute_unitarity=True,
    yukawa_loop_order=None,
):
    """
    Integrates the coupled 12-parameter aligned-2HDM+DM RGEs from M_Phi to M_P,
    matched in unbroken d=4 MS-bar (Z1(M_Phi) = 2*lambda_SM(M_Phi); broken-phase tree-level
    doublet seesaw shift Delta lambda_H^tree ~ +(0.6-1.3)e-4 corresponds to Delta m_h ~ 0.03-0.06 GeV)
    onto 2-loop SM+DM running across [m_t, M_Phi].
      - yukawa_scheme="1loop" (or yukawa_loop_order=1): 1-loop aligned Yukawa running
      - yukawa_scheme="hybrid_2l" (or yukawa_loop_order=2): 2-loop SM y_1 + 1-loop 2HDM threshold
      - yukawa_scheme="type1_2l": full Type-I 2-loop y_u = sqrt(y_1^2 + y_2^2) running in weak-basis L2(mu)
    """
    if yukawa_loop_order is not None:
        yukawa_scheme = "1loop" if yukawa_loop_order == 1 else "hybrid_2l"

    sol_low = solve_ivp(
        lambda t, y: sm_2loop_betas(*y, act_dm=(np.exp(t) >= M_0_gev), act_h2=False),
        (np.log(M_T_POLE_GEV), np.log(M_Phi_gev)),
        list(sm_initial_couplings_at_mt(M_H_pole)),
        t_eval=np.linspace(np.log(M_T_POLE_GEV), np.log(M_Phi_gev), 400),
        rtol=1.0e-10, atol=1.0e-12,
    )
    g3_p, g2_p, g1_p, yt_p, lam_p = sol_low.y[:, -1]
    st0 = [g3_p, g2_p, g1_p, yt_p, zeta_u * yt_p, 2.0 * lam_p, 2.0 * lam2_in, lam3_in, lam4_in, lam5_in, lam6_in, lam7_in]
    s_b = 1.0 / np.sqrt(1.0 + zeta_u**2)
    c_b = zeta_u * s_b

    def rhs12(t, st):
        g3, g2, g1, y1, y2, Z1, Z2, Z3, Z4, Z5, Z6, Z7 = st
        k1 = 1.0 / (16.0 * (np.pi**2))
        if yukawa_scheme in (1, "1loop"):
            bg3, bg2, bg1, _, blam_sm = sm_2loop_betas(g3, g2, g1, y1, 0.5 * Z1, act_dm=True, act_h2=True)
            by1 = k1 * y1 * (4.5 * (y1**2 + y2**2) - 8.0 * g3**2 - 2.25 * g2**2 - 0.85 * g1**2)
            by2 = zeta_u * by1
        elif yukawa_scheme == "type1_2l":
            yu = np.sqrt(y1**2 + y2**2)
            L2_run = (
                Z1 * (s_b**4) + Z2 * (c_b**4) + 2.0 * (Z3 + Z4 + Z5) * (s_b**2) * (c_b**2) +
                4.0 * s_b * c_b * (Z6 * (s_b**2) + Z7 * (c_b**2))
            )
            bg3, bg2, bg1, byu_2l, _ = sm_2loop_betas(g3, g2, g1, yu, 0.5 * L2_run, act_dm=True, act_h2=True)
            _, _, _, _, blam_sm = sm_2loop_betas(g3, g2, g1, y1, 0.5 * Z1, act_dm=True, act_h2=True)
            by1 = s_b * byu_2l
            by2 = c_b * byu_2l
        else:
            bg3, bg2, bg1, byt_sm, blam_sm = sm_2loop_betas(g3, g2, g1, y1, 0.5 * Z1, act_dm=True, act_h2=True)
            by1 = byt_sm + k1 * 4.5 * y1 * (y2**2)
            by2 = zeta_u * by1

        bZ_1l = general_2hdm_1loop_quartic_betas(g2, g1, y1, y2, Z1, Z2, Z3, Z4, Z5, Z6, Z7, wf_convention=wf_convention)
        if two_loop_z1:
            c_mix = 12.0 if wf_convention == "so2_exact" else 24.0
            bZ1 = 2.0 * blam_sm + k1 * (4.0 * Z3**2 + 4.0 * Z3 * Z4 + 2.0 * Z4**2 + 2.0 * Z5**2 + 24.0 * Z6**2 + c_mix * Z6 * y1 * y2)
        else:
            bZ1 = k1 * bZ_1l[0]
        return [bg3, bg2, bg1, by1, by2, bZ1] + list(k1 * bZ_1l[1:])

    t_high = np.linspace(np.log(M_Phi_gev), np.log(M_PL_GEV), 2000)
    sol_high = solve_ivp(rhs12, (np.log(M_Phi_gev), np.log(M_PL_GEV)), st0, t_eval=t_high, rtol=1.0e-10, atol=1.0e-12)
    if sol_high.status != 0:
        return {"ok": False, "min_lam1": -99.0, "min_lam2": -99.0, "bfb_ray_min": -99.0}

    Z_traj = sol_high.y[5:12]
    lams_paper = np.vstack([0.5 * Z_traj[0], 0.5 * Z_traj[1], Z_traj[2:]])
    bfb_dm, ray_min, ray_prof, dm_ch, dm_neu, max_smat = check_bfb_and_unitarity(Z_traj, compute_unitarity=compute_unitarity)
    t_full = np.concatenate([sol_low.t[:-1], sol_high.t])
    lam1_full = np.concatenate([sol_low.y[4, :-1], 0.5 * Z_traj[0]])
    yu_full_high = np.sqrt(sol_high.y[3] ** 2 + sol_high.y[4] ** 2)

    leff_traj = np.sqrt(
        2.0 * Z_traj[2] ** 2 + 2.0 * Z_traj[2] * Z_traj[3] + Z_traj[3] ** 2 + Z_traj[4] ** 2 + 12.0 * Z_traj[5] ** 2
    )
    idx_crit_high = int(np.argmin(0.5 * Z_traj[0]))
    mu_crit_high = float(np.exp(sol_high.t[idx_crit_high]))
    idx_cone_crit = int(np.argmin(ray_prof))
    mu_cone_crit = float(np.exp(sol_high.t[idx_cone_crit]))

    return {
        "ok": True,
        "Z1_mphi": float(2.0 * lam_p),
        "Z_traj": Z_traj,
        "idx_crit_high": idx_crit_high,
        "mu_crit_high": mu_crit_high,
        "idx_cone_crit": idx_cone_crit,
        "mu_cone_crit": mu_cone_crit,
        "sub_delta_pv": bool(mu_cone_crit <= DELTA_PV_GEV),
        "min_lam1": float(0.5 * Z_traj[0, idx_crit_high]),
        "min_lam2": float(np.min(0.5 * Z_traj[1])),
        "lam1_MP": float(0.5 * Z_traj[0, -1]),
        "yu_MP": float(yu_full_high[-1]),
        "max_lam_i": float(np.max(np.abs(lams_paper))),
        "max_Z_i": float(np.max(np.abs(Z_traj))),
        "max_Z67": float(np.max(np.abs(Z_traj[5:7]))),
        "bfb_deshpande_ma": bfb_dm,
        "bfb_ray_min": ray_min,
        "ray_mphi": float(ray_prof[0]),
        "ray_MP": float(ray_prof[-1]),
        "ray_min_at_crit": float(ray_prof[idx_crit_high]),
        "dm_charged_at_crit": float(dm_ch[idx_crit_high]),
        "dm_neutral_at_crit": float(dm_neu[idx_crit_high]),
        "ray_profile": ray_prof,
        "max_smat": max_smat,
        "lam_eff": float(leff_traj[0]),
        "lam_eff_crit": float(leff_traj[idx_crit_high]),
        "lam_eff_rms": float(np.sqrt(np.mean(leff_traj**2))),
        "t_full": t_full,
        "lam1_full": lam1_full,
        "t_high": sol_high.t,
        "lam2_high": 0.5 * Z_traj[1],
        "yu_high": yu_full_high,
    }


def solve_z2_symmetric_cross_quartic_benchmark(lam2_in=0.080, lam4_in=-0.035, lam5_in=-0.035, M_H_pole=M_H_POLE_OBS):
    """Solves exact Z_2-symmetric (Z_6 = Z_7 === 0) Multiple-Point tangency lambda_H(mu_crit) = 0."""
    lam3_tang = brentq(
        lambda l3: evolve_coupled_12param_2hdm(
            0.0, 0.0, lam2_in=lam2_in, lam3_in=l3, lam4_in=lam4_in, lam5_in=lam5_in, lam7_in=0.0,
            M_H_pole=M_H_pole, wf_convention="so2_exact", yukawa_scheme="hybrid_2l", compute_unitarity=False,
        )["min_lam1"],
        0.03, 0.35,
    )
    res = evolve_coupled_12param_2hdm(
        0.0, 0.0, lam2_in=lam2_in, lam3_in=lam3_tang, lam4_in=lam4_in, lam5_in=lam5_in, lam7_in=0.0,
        M_H_pole=M_H_pole, wf_convention="so2_exact", yukawa_scheme="hybrid_2l", compute_unitarity=True,
    )
    res["lam3_in"] = float(lam3_tang)
    res["lam4_in"] = float(lam4_in)
    res["lam5_in"] = float(lam5_in)
    return res


def exact_custodial_spectrum_and_oblique_T(Z_mphi, M_Phi_gev=M_PHI_BENCH_GEV, m_a_gev=M_A_PHYS_GEV, sin_theta_a=0.42):
    """
    Computes exact 2x2 CP-even Higgs-basis eigenvalues (M_{H^0}, |cos(beta-alpha)|),
    2x2 a_0-A^0 pseudoscalar mixing (bare m_{a_0}, physical m_A), and 1-loop custodial Delta T_oblique.
    """
    z4, z5, z6 = float(Z_mphi[3]), float(Z_mphi[4]), float(Z_mphi[5])
    m_hp = float(M_Phi_gev)
    m_a0_int = float(np.sqrt(m_hp**2 + 0.5 * (z4 - z5) * (V_EW_GEV**2)))
    M22_sq = m_hp**2 + 0.5 * (z4 + z5) * (V_EW_GEV**2)
    mh_sq = M_H_POLE_OBS**2
    M11_sq = mh_sq + ((z6 * (V_EW_GEV**2)) ** 2) / (M22_sq - mh_sq)
    eigs_even = np.linalg.eigvalsh(np.array([[M11_sq, z6 * (V_EW_GEV**2)], [z6 * (V_EW_GEV**2), M22_sq]]))
    m_h0 = float(np.sqrt(eigs_even[1]))
    cos_ba = float(np.abs(np.sin(0.5 * np.arctan2(2.0 * abs(z6) * (V_EW_GEV**2), M22_sq - M11_sq))))

    s2 = sin_theta_a**2
    c2 = 1.0 - s2
    m_A_phys = float(np.sqrt((m_a0_int**2 - s2 * (m_a_gev**2)) / c2))
    m_a0_bare = float(np.sqrt(c2 * (m_a_gev**2) + s2 * (m_A_phys**2)))

    def _f_ob(x, y):
        return 0.0 if abs(x - y) < 1.0e-8 else 0.5 * (x + y) - (x * y) / (x - y) * np.log(x / y)

    pref_T = ALPHA_EM_MZ_INV / (16.0 * (np.pi**2) * (V_EW_GEV**2))
    delta_T = float(pref_T * (
        c2 * _f_ob(m_hp**2, m_A_phys**2) + s2 * _f_ob(m_hp**2, m_a_gev**2) +
        _f_ob(m_hp**2, m_h0**2) - c2 * _f_ob(m_A_phys**2, m_h0**2) - s2 * _f_ob(m_a_gev**2, m_h0**2)
    ))
    return {
        "m_H0": m_h0, "split_H0_Hp": abs(m_h0 - m_hp), "cos_ba": cos_ba,
        "m_a0_int": m_a0_int, "m_a0_bare": m_a0_bare, "m_A_phys": m_A_phys, "delta_T": delta_T,
    }


def audit_2hdm_plus_a_singlet_rg(y5_window=(0.38, 0.386, 0.40, 0.42, 0.44), mu_ref_gev=MU_PORTAL_REF_GEV):
    """
    Audits the decoupled (lambda_{P1,2} = 0) 1-loop 2HDM+a singlet pseudoscalar RGEs (Sec. 4.4):
      16*pi^2 beta_{y_5} = y_5 [11 y_5^2 - (9/2) g_2^2 - (3/2) g_Y^2]
      16*pi^2 beta_{tilde_lambda_a} = 18 tilde_lambda_a^2 + 32 y_5^2 tilde_lambda_a - 32 y_5^4
    """
    sol_ref = solve_ivp(
        lambda t, y: sm_2loop_betas(*y, act_dm=(np.exp(t) >= M_0_BENCH_GEV), act_h2=False),
        (np.log(M_T_POLE_GEV), np.log(mu_ref_gev)),
        list(sm_initial_couplings_at_mt()),
        rtol=1.0e-10, atol=1.0e-12,
    )
    y_ref = list(sol_ref.y[:, -1])
    unitarity_cap = 8.0 * np.pi / 3.0

    def _run_a(y5_0, la_0):
        def rhs_a(t, st):
            g3, g2, g1, yt, lam, y5, la = st
            bg3, bg2, bg1, byt, blam = sm_2loop_betas(g3, g2, g1, yt, lam, act_dm=True, act_h2=(np.exp(t) >= M_PHI_BENCH_GEV))
            k1 = 1.0 / (16.0 * (np.pi**2))
            gY2 = 0.6 * g1**2
            by5 = k1 * y5 * (11.0 * y5**2 - 4.5 * g2**2 - 1.5 * gY2)
            bla = k1 * (18.0 * la**2 + 32.0 * (y5**2) * la - 32.0 * (y5**4))
            return [bg3, bg2, bg1, byt, blam, by5, bla]

        ev_blow = lambda t, st: 60.0 - max(abs(st[5]), abs(st[6]))
        ev_blow.terminal = True
        ev_blow.direction = -1
        return solve_ivp(
            rhs_a, (np.log(mu_ref_gev), np.log(M_PL_GEV)), y_ref + [y5_0, la_0],
            t_eval=np.linspace(np.log(mu_ref_gev), np.log(M_PL_GEV), 1600),
            events=ev_blow, rtol=1.0e-10, atol=1.0e-12,
        )

    brackets = {}
    for y5_0 in y5_window:
        la_min = brentq(lambda la: float(np.min(_run_a(y5_0, la).y[6])), 0.04, 0.17)
        la_max = brentq(
            lambda la: -10.0 if len(_run_a(y5_0, la).t_events[0]) > 0 else unitarity_cap - float(np.max(_run_a(y5_0, la).y[6])),
            la_min, 0.30,
        )
        sol_mid = _run_a(y5_0, 0.5 * (la_min + la_max))
        brackets[y5_0] = {"la_min": float(la_min), "la_max": float(la_max), "y5_MP": float(sol_mid.y[5, -1]), "sol": sol_mid}

    # Exact 1-loop Landau pole (u = 1/y_5^2 -> 0) for O(1) coupling y_5(m_a = 2.07 TeV) = 1.15
    sol_ma = solve_ivp(
        lambda t, y: sm_2loop_betas(*y, act_dm=(np.exp(t) >= M_0_BENCH_GEV), act_h2=False),
        (np.log(M_T_POLE_GEV), np.log(M_A_PHYS_GEV)),
        list(sm_initial_couplings_at_mt()),
        rtol=1.0e-10, atol=1.0e-12,
    )
    ev_pole = lambda t, st: st[5]
    ev_pole.terminal = True
    sol_pole = solve_ivp(
        lambda t, st: list(sm_2loop_betas(*st[:5], act_dm=True, act_h2=(np.exp(t) >= M_PHI_BENCH_GEV))) + [
            (-2.0 / (16.0 * (np.pi**2))) * (11.0 - (4.5 * st[1]**2 + 0.9 * st[2]**2) * st[5])
        ],
        (np.log(M_A_PHYS_GEV), np.log(M_PL_GEV)),
        list(sol_ma.y[:, -1]) + [1.0 / (1.15**2)],
        events=ev_pole, rtol=1.0e-11, atol=1.0e-13,
    )
    mu_landau_115 = float(np.exp(sol_pole.t_events[0][0]))

    # N_D = 4 Dirac DM partial width Gamma(a -> DM DMbar) for a = cos(theta_a) a_0 - sin(theta_a) A^0
    # across y_5 in [0.40, 0.42] and sin(theta_a) in [0.30, 0.42] at physical m_a = 2.07 TeV:
    beta_dm = float(np.sqrt(1.0 - 4.0 * (M_0_BENCH_GEV**2) / (M_A_PHYS_GEV**2)))
    gam_lo = float(4.0 * ((0.40 * np.sqrt(1.0 - 0.42**2)) ** 2) * M_A_PHYS_GEV / (8.0 * np.pi) * beta_dm)
    gam_hi = float(4.0 * ((0.42 * np.sqrt(1.0 - 0.30**2)) ** 2) * M_A_PHYS_GEV / (8.0 * np.pi) * beta_dm)
    gam_unmixed_lo = float(4.0 * (0.40**2) * M_A_PHYS_GEV / (8.0 * np.pi) * beta_dm)
    gam_unmixed_hi = float(4.0 * (0.42**2) * M_A_PHYS_GEV / (8.0 * np.pi) * beta_dm)

    return {
        "brackets": brackets,
        "inter_la_min": max(v["la_min"] for v in brackets.values()),
        "inter_la_max": min(v["la_max"] for v in brackets.values()),
        "mu_landau_115": mu_landau_115,
        "gamma_dm_mixed": (gam_lo, gam_hi),
        "gamma_dm_unmixed": (gam_unmixed_lo, gam_unmixed_hi),
    }


# --- 5. MAIN 5-STAGE AUDIT EXECUTION & TWO-PANEL PUBLICATION FIGURE ---

def run_multiple_point_higgs_audit():
    print("=" * 100)
    print("VACUUM ELASTODYNAMICS (v6.8-v10): MULTIPLE-POINT 2HDM+a+DM HIGGS RG SUITE (SEC. 4.4)")
    print("=" * 100)

    # Stage 1. Pure 2-Loop SM vs. Effective Cross-Quartic & High-Scale Co-Genesis Thresholds (Eq. 46)
    min_sm, _, _, sol_sm_125 = evolve_effective_quartic(M_H_POLE_OBS, False, False, 0.0)
    i_neg = int(np.where(sol_sm_125.y[4] < 0.0)[0][0])
    l_prev, l_curr = float(sol_sm_125.y[4, i_neg - 1]), float(sol_sm_125.y[4, i_neg])
    t_zero = float(sol_sm_125.t[i_neg - 1] + (0.0 - l_prev) / (l_curr - l_prev) * (sol_sm_125.t[i_neg] - sol_sm_125.t[i_neg - 1]))
    mu_zero_sm = float(np.exp(t_zero))
    mh_sm_tang = brentq(lambda mh: evolve_effective_quartic(mh, False, False, 0.0)[0], 127.0, 130.0)
    mh_sm_b58 = brentq(lambda mh: evolve_effective_quartic(mh, False, False, 0.0, yt_scheme="buttazzo_eq58")[0], 127.5, 130.5)

    mh_dm_only = brentq(lambda mh: evolve_effective_quartic(mh, True, False, 0.0)[0], 125.0, 128.0)
    mh_dm_h2 = brentq(lambda mh: evolve_effective_quartic(mh, True, True, 0.0)[0], 125.0, 128.0)

    le_12525 = brentq(lambda le: evolve_effective_quartic(125.25, True, True, le)[0], 0.02, 0.30)
    le_12525_b58 = brentq(lambda le: evolve_effective_quartic(125.25, True, True, le, yt_scheme="buttazzo_eq58")[0], 0.02, 0.30)
    le_12508 = brentq(lambda le: evolve_effective_quartic(125.25 - M_H_POLE_ERR, True, True, le)[0], 0.02, 0.30)
    le_12542 = brentq(lambda le: evolve_effective_quartic(125.25 + M_H_POLE_ERR, True, True, le)[0], 0.02, 0.30)
    min_base, mu_crit_smz, lam_mp_smz, _ = evolve_effective_quartic(125.25, True, True, le_12525)
    min_base_pv = evolve_effective_quartic(125.25, True, True, le_12525, mu_max_gev=DELTA_PV_GEV)[0]

    le_m0_min = brentq(lambda le: evolve_effective_quartic(125.25, True, True, le, M_0_gev=M_0_MIN_GEV)[0], 0.02, 0.30)
    le_m0_max = brentq(lambda le: evolve_effective_quartic(125.25, True, True, le, M_0_gev=M_0_MAX_GEV)[0], 0.02, 0.30)

    min_snu = evolve_effective_quartic(125.25, True, True, le_12525, act_snu=True, mu_max_gev=DELTA_PV_GEV)[0]
    min_reh_1e13 = evolve_effective_quartic(125.25, True, True, le_12525, act_snu=True, act_phireh=True, M_phireh_gev=M_PHIREH_BENCH_GEV, mu_max_gev=DELTA_PV_GEV)[0]
    min_reh_1e12 = evolve_effective_quartic(125.25, True, True, le_12525, act_snu=True, act_phireh=True, M_phireh_gev=M_PHIREH_MIN_GEV, mu_max_gev=DELTA_PV_GEV)[0]
    dlam_snu = abs(min_snu - min_base_pv)
    dlam_reh_max = max(abs(min_reh_1e13 - min_base_pv), abs(min_reh_1e12 - min_base_pv))
    assert dlam_snu < 1.0e-7 and dlam_reh_max < 3.0e-4

    print("[1. Pure 2-Loop SM vs. Effective Cross-Quartic Tangency & High-Scale Thresholds (Sec. 4.4, Eq. 46)]")
    print(
        f"    Pure 2-Loop SM (M_H = 125.25 GeV): crosses 0 at {mu_zero_sm:.2e} GeV | min(lambda_SM) = {min_sm:.4f} "
        f"| SM tangency M_H = {mh_sm_tang:.2f} GeV (Buttazzo Eq.58: {mh_sm_b58:.2f} GeV)"
    )
    print(
        f"    VED Electroweak Gauge Running:     eta_A,B + H_2 lowers tangency M_H to {mh_dm_h2:.2f} GeV "
        f"(eta_A,B alone: {mh_dm_only:.2f} GeV)"
    )
    print(
        f"    Effective Cross-Quartic Match:     lambda_eff,2HDM = {le_12525:.3f} at 125.25 GeV "
        f"(Buttazzo Eq.58: {le_12525_b58:.3f}; {le_12542:.3f}-{le_12508:.3f} across +-0.17; M_0 in [0.85, 1.30] TeV -> [{le_m0_min:.3f}, {le_m0_max:.3f}])"
    )
    print(
        f"    Co-Genesis Threshold Stability:    S_nu (10^6 GeV) |Delta lam_H| = {dlam_snu:.2e} < 1e-7 | "
        f"S_nu + Phi_reh (10^12-10^13 GeV) |Delta lam_H| <= {dlam_reh_max:.2e} < 3e-4 [PASS]"
    )
    print("-" * 100)

    # Stage 2. Exact Z_2-Symmetric Cross-Quartic Benchmark (Z_6 = Z_7 === 0)
    r_z2_cust = solve_z2_symmetric_cross_quartic_benchmark(lam2_in=0.080, lam4_in=-0.035, lam5_in=-0.035)
    r_z2_gen = solve_z2_symmetric_cross_quartic_benchmark(lam2_in=0.080, lam4_in=-0.045, lam5_in=-0.025)
    assert r_z2_cust["bfb_ray_min"] >= -1.0e-12 and r_z2_cust["dm_neutral_at_crit"] > 0.0

    print("[2. Z_2-Symmetric Cross-Quartic Benchmark (Z_6 = Z_7 === 0; (Z_3, Z_4, Z_5) Carry lam_eff)]")
    print(
        f"    Custodial Triple at M_Phi:         (Z_3, Z_4, Z_5) = ({r_z2_cust['lam3_in']:.4f}, {r_z2_cust['lam4_in']:+.3f}, {r_z2_cust['lam5_in']:+.3f}), "
        f"Z_6 = Z_7 = 0 (max|Z_6,7(mu)| = {r_z2_cust['max_Z67']:.1e}; |cos(beta-alpha)| === 0)"
    )
    print(
        f"    Tangency, RMS & Planck Recovery:   mu_crit = {r_z2_cust['mu_crit_high']:.2e} GeV | RMS <lam_eff> = {r_z2_cust['lam_eff_rms']:.3f} | "
        f"lambda_H(M_P) = {r_z2_cust['lam1_MP']:+.4f} > 0"
    )
    print(
        f"    Continuous 3D BFB & Unitarity:     min_3D V_4(mu_crit) = {r_z2_cust['ray_min_at_crit']:+.2e} | "
        f"Z_3(mu_crit) = {r_z2_cust['dm_charged_at_crit']:+.3f} | Z_3+Z_4-|Z_5| = {r_z2_cust['dm_neutral_at_crit']:+.3f} | max|Lambda_36ch| = {r_z2_cust['max_smat']:.2f}"
    )
    print(
        f"    Non-Custodial Triple Cross-Check:  (Z_3, Z_4, Z_5) = ({r_z2_gen['lam3_in']:.4f}, {r_z2_gen['lam4_in']:+.3f}, {r_z2_gen['lam5_in']:+.3f}) -> "
        f"RMS <lam_eff> = {r_z2_gen['lam_eff_rms']:.3f}, min_3D V_4(mu_crit) = {r_z2_gen['ray_min_at_crit']:+.2e} >= 0"
    )
    print("-" * 100)

    # Stage 3. Coupled 12-Parameter Soft-Z_2 Window zeta_u in [0.50, 0.75] (Paired Hybrid & Full Type-I 2-Loop y_u)
    so2_res = verify_so2_higgs_basis_covariance()
    smat36_res = verify_smatrix_36channel_completeness()
    assert so2_res < 1.0e-13 and smat36_res < 1.0e-13

    res_1l_75 = evolve_coupled_12param_2hdm(0.75, -0.150, lam2_in=0.15, lam3_in=0.14, yukawa_scheme="1loop")

    Z1_mphi = r_z2_cust["Z1_mphi"]

    def solve_soft_z2_point(zu, L3_v, L4_v, L5_v, b_lo, b_hi, scheme="hybrid_2l", two_loop_z1=True):
        def _obj(l2):
            _, Zv = weak_z2_to_higgs_basis(zu, Z1_mphi, l2, L3_v, L4_v, L5_v)
            return evolve_coupled_12param_2hdm(
                zu, lam6_in=Zv[5], lam2_in=0.5 * Zv[1], lam3_in=Zv[2], lam4_in=Zv[3], lam5_in=Zv[4], lam7_in=Zv[6],
                yukawa_scheme=scheme, two_loop_z1=two_loop_z1, compute_unitarity=False,
            )["bfb_ray_min"]

        l2_star = brentq(_obj, b_lo, b_hi)
        L1_v, Zv = weak_z2_to_higgs_basis(zu, Z1_mphi, l2_star, L3_v, L4_v, L5_v)
        out = evolve_coupled_12param_2hdm(
            zu, lam6_in=Zv[5], lam2_in=0.5 * Zv[1], lam3_in=Zv[2], lam4_in=Zv[3], lam5_in=Zv[4], lam7_in=Zv[6],
            yukawa_scheme=scheme, two_loop_z1=two_loop_z1, compute_unitarity=True,
        )
        out["L1_weak"] = L1_v
        out["L2_weak"] = float(l2_star)
        out["Z6_higgs"] = float(Zv[5])
        out["D_BFIS"] = barroso_global_minimum_discriminant(zu, L1_v, l2_star, L3_v, L4_v, L5_v)
        out["spec"] = exact_custodial_spectrum_and_oblique_T(Zv)
        return out

    # Paired Hybrid (2-loop SM + 1-loop 2HDM threshold) across zeta_u = 0.50, 0.70, 0.72, 0.75 (plus 0.75 Planck-slab slice)
    rc_50 = solve_soft_z2_point(0.50, 0.230, -0.146, -0.146, 0.280, 0.296, "hybrid_2l")
    rc_70 = solve_soft_z2_point(0.70, 0.240, -0.172, -0.172, 0.435, 0.468, "hybrid_2l")
    rc_72 = solve_soft_z2_point(0.72, 0.240, -0.175, -0.175, 0.445, 0.488, "hybrid_2l")
    rc_75 = solve_soft_z2_point(0.75, 0.240, -0.180, -0.180, 0.480, 0.515, "hybrid_2l")
    rc_75_slab = solve_soft_z2_point(0.75, 0.240, -0.176, -0.176, 0.480, 0.515, "hybrid_2l")

    # Paired Full Type-I 2-loop y_u cross-check across zeta_u = 0.50, 0.70, 0.72, 0.75
    rt1_50 = solve_soft_z2_point(0.50, 0.230, -0.146, -0.146, 0.280, 0.300, "type1_2l")
    rt1_70 = solve_soft_z2_point(0.70, 0.240, -0.172, -0.172, 0.435, 0.468, "type1_2l")
    rt1_72 = solve_soft_z2_point(0.72, 0.240, -0.175, -0.175, 0.445, 0.488, "type1_2l")
    rt1_75 = solve_soft_z2_point(0.75, 0.240, -0.180, -0.180, 0.480, 0.520, "type1_2l")

    Zv_70 = rc_70["Z_traj"][:, 0]
    rc_70_pure1l = evolve_coupled_12param_2hdm(
        0.70, lam6_in=Zv_70[5], lam2_in=0.5 * Zv_70[1], lam3_in=Zv_70[2], lam4_in=Zv_70[3], lam5_in=Zv_70[4], lam7_in=Zv_70[6],
        yukawa_scheme="hybrid_2l", two_loop_z1=False, compute_unitarity=False,
    )
    max_hyb_drift = float(np.max(np.abs(rc_70["Z_traj"] - rc_70_pure1l["Z_traj"])))

    all_soft = (rc_50, rc_70, rc_72, rc_75, rt1_50, rt1_70, rt1_72, rt1_75)
    all_with_slab = all_soft + (rc_75_slab,)
    for item in all_with_slab:
        assert 0 < item["idx_cone_crit"] < 1999 and item["D_BFIS"] > 0.0 and item["bfb_ray_min"] >= -1.0e-10
    assert all(x["sub_delta_pv"] for x in (rc_50, rc_70, rc_72, rt1_50, rt1_70, rt1_72)) and (not rc_75_slab["sub_delta_pv"])

    z6_all = [x["Z6_higgs"] for x in all_with_slab]
    cba_all = [x["spec"]["cos_ba"] for x in all_with_slab]
    dM_hyb = max(x["spec"]["split_H0_Hp"] for x in (rc_50, rc_70, rc_72, rc_75, rc_75_slab))
    dM_t1 = max(x["spec"]["split_H0_Hp"] for x in (rt1_50, rt1_70, rt1_72, rt1_75))
    smat_hyb = max(x["max_smat"] for x in (rc_50, rc_70, rc_72, rc_75, rc_75_slab))
    smat_t1 = max(x["max_smat"] for x in (rt1_50, rt1_70, rt1_72, rt1_75))
    lam_lo = min(x["max_lam_i"] for x in (rc_50, rt1_50))
    lam_hi = max(x["max_lam_i"] for x in all_with_slab)

    print("[3. Coupled 12-Parameter Soft-Z_2 Window zeta_u in [0.50, 0.75] (Secs. 4.2 & 4.4)]")
    print(
        f"    Algebraic & BFIS Vacuum Tests:     SO(2)_H = {so2_res:.2e} | 36-ch = {smat36_res:.2e} | "
        f"2L/1L max|dZ| = {max_hyb_drift:.4f} | min(D_BFIS) = {min(x['D_BFIS'] for x in all_with_slab):+.2e} GeV^4 > 0"
    )
    print(
        f"    Hybrid 3D-Cone Tangency (2L/1L):   zeta_u=(0.50,0.70,0.72,0.75) -> Z6=({rc_50['Z6_higgs']:+.3f},{rc_70['Z6_higgs']:+.3f},{rc_72['Z6_higgs']:+.3f},{rc_75['Z6_higgs']:+.3f}..{rc_75_slab['Z6_higgs']:+.3f}), "
        f"mu_crit=({rc_50['mu_cone_crit']:.2e},{rc_70['mu_cone_crit']:.2e},{rc_72['mu_cone_crit']:.2e},{rc_75['mu_cone_crit']:.2e}..{rc_75_slab['mu_cone_crit']:.2e}) GeV"
    )
    print(
        f"    Full Type-I 2-Loop y_u Tangency:   zeta_u=(0.50,0.70,0.72,0.75) -> Z6=({rt1_50['Z6_higgs']:+.3f},{rt1_70['Z6_higgs']:+.3f},{rt1_72['Z6_higgs']:+.3f},{rt1_75['Z6_higgs']:+.3f}), "
        f"mu_crit=({rt1_50['mu_cone_crit']:.2e},{rt1_70['mu_cone_crit']:.2e},{rt1_72['mu_cone_crit']:.2e},{rt1_75['mu_cone_crit']:.2e}) GeV (Delta_PV = {DELTA_PV_GEV:.2e} GeV)"
    )
    print(
        f"    Perturbativity & 36-Ch Unitarity:  y_u(M_P) = {rc_50['yu_MP']:.2f}-{res_1l_75['yu_MP']:.2f} (2L: {rc_50['yu_MP']:.2f}-{rt1_75['yu_MP']:.2f}) | "
        f"max|lam_i| = {lam_lo:.2f}-{lam_hi:.2f} | max|Lambda_36ch| = {smat_t1:.2f} (Type-I) / {smat_hyb:.2f} (Hybrid) << 8*pi"
    )
    print("-" * 100)

    # Stage 4. zeta_u -> 1.0 Instability Ceiling, Exact 2x2 Alignment & Full 4-Corner Twisted-Custodial Oblique T
    r_z1_low = evolve_coupled_12param_2hdm(1.00, 0.20, lam2_in=0.10, lam3_in=0.14, yukawa_scheme="1loop")
    r_z1_high = evolve_coupled_12param_2hdm(1.00, 0.20, lam2_in=0.22, lam3_in=0.14, yukawa_scheme="1loop")

    sp_lo = exact_custodial_spectrum_and_oblique_T(rc_50["Z_traj"][:, 0], M_Phi_gev=M_PHI_LOWER_GEV, sin_theta_a=0.30)
    sp_hi = exact_custodial_spectrum_and_oblique_T(rc_50["Z_traj"][:, 0], M_Phi_gev=M_PHI_UPPER_TC_GEV, sin_theta_a=0.42)
    max_dT = max(
        abs(exact_custodial_spectrum_and_oblique_T(x["Z_traj"][:, 0], M_Phi_gev=mp, sin_theta_a=sa)["delta_T"])
        for x in all_with_slab
        for mp in (M_PHI_LOWER_GEV, M_PHI_BENCH_GEV, M_PHI_UPPER_TC_GEV)
        for sa in (0.30, 0.42)
    )
    assert max_dT < 4.0e-4 and sp_hi["m_A_phys"] <= M_A_PHYS_UPPER_GEV

    print("[4. zeta_u -> 1.0 Breakdown, Exact 2x2 Alignment & Twisted-Custodial a_0-A^0 Oblique Gate]")
    print(
        f"    zeta_u = 1.00 (-12 y_t2^4 Gate):   lam2(M_Phi)=0.10 -> min(lam1)={r_z1_low['min_lam1']:+.3f}, min(lam2)={r_z1_low['min_lam2']:+.3f} < 0; "
        f"lam2(M_Phi)=0.22 -> sub-Planckian Landau pole (ok={r_z1_high['ok']})"
    )
    print(
        f"    Exact 2x2 Alignment & Splitting:   Z_6 in [{min(z6_all):+.3f}, {max(z6_all):+.3f}] | "
        f"|cos(beta-alpha)| in [{min(cba_all):.2e}, {max(cba_all):.2e}] | max|M_H0 - M_H+| = {dM_hyb:.2f} (Hybrid) / {dM_t1:.2f} GeV (Type-I)"
    )
    print(
        f"    Twisted-Custodial a_0-A^0 Mixing:  M_Phi in [{M_PHI_LOWER_GEV/1e3:.2f}, {M_PHI_UPPER_TC_GEV/1e3:.2f}] TeV -> "
        f"bare m_a0 in [{sp_lo['m_a0_bare']/1e3:.2f}, {sp_hi['m_a0_bare']/1e3:.2f}] TeV, m_A in [{sp_lo['m_A_phys']/1e3:.2f}, {sp_hi['m_A_phys']/1e3:.2f}] TeV, max|Delta T| = {max_dT:.2e} << 4e-4"
    )
    print("-" * 100)

    # Stage 5. Decoupled 1-Loop 2HDM+a Singlet Twist-Pseudoscalar RG Audit (Sec. 4.4 & Sec. 6.7)
    ra = audit_2hdm_plus_a_singlet_rg()
    b042 = ra["brackets"][0.42]
    _inw = lambda lo, hi: (
        round(float(np.ceil(lo * 1000.0 - 1.0e-12) / 1000.0), 3),
        round(float(np.floor(hi * 1000.0 + 1.0e-12) / 1000.0), 3),
    )
    la_all_lo, la_all_hi = _inw(ra["inter_la_min"], ra["inter_la_max"])
    la_042_lo, la_042_hi = _inw(b042["la_min"], b042["la_max"])
    assert (la_all_lo, la_all_hi) == (0.133, 0.179) and (la_042_lo, la_042_hi) == (0.112, 0.181)

    print("[5. Planck-Perturbative 2HDM+a Singlet Pseudoscalar RG Audit (lambda_{P1,2} = 0, N_D = 4 Dirac DM)]")
    print(
        f"    All-Window Positivity/Unitarity:   y_5(2 TeV) in [0.38, 0.44] -> tilde_lambda_a(2 TeV) in [{la_all_lo:.3f}, {la_all_hi:.3f}] "
        f"(raw [{ra['inter_la_min']:.4f}, {ra['inter_la_max']:.4f}]; Paper: [0.133, 0.179])"
    )
    print(
        f"    Benchmark y_5(2 TeV) = 0.42:       tilde_lambda_a(2 TeV) in [{la_042_lo:.3f}, {la_042_hi:.3f}] "
        f"(raw [{b042['la_min']:.4f}, {b042['la_max']:.4f}]) | y_5(M_P) = {b042['y5_MP']:.3f} < sqrt(4*pi) (Paper: [0.112, 0.181], ~0.43)"
    )
    print(
        f"    Resonance Width & O(1) Pole Gate:  Gamma(a -> DM DMbar; m_a=2.07 TeV) = {ra['gamma_dm_mixed'][0]:.1f}-{ra['gamma_dm_mixed'][1]:.1f} GeV "
        f"(unmixed: {ra['gamma_dm_unmixed'][0]:.1f}-{ra['gamma_dm_unmixed'][1]:.1f} GeV) | y_5=1.15 Landau pole at {ra['mu_landau_115']:.2e} GeV"
    )
    print("=" * 100)

    # --- 6. TWO-PANEL PUBLICATION FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.7))
    mu50_tex = _fmt_sci_tex(rc_50["mu_cone_crit"])
    mu70_tex = _fmt_sci_tex(rc_70["mu_cone_crit"])

    # Panel (a): Higgs Quartic & Continuous 3D (theta, rho, phi) Cone Minimum Trajectories
    ax1.axhline(0.0, color="black", lw=1.2, alpha=0.75)
    ax1.axhspan(-0.04, 0.0, color="#fdeaea", alpha=0.55, label=r"Vacuum Instability Region ($\lambda_H, V_4 < 0$)")

    ax1.plot(sol_sm_125.t / np.log(10.0), sol_sm_125.y[4], color="crimson", ls="--", lw=2.1,
             label=rf"Pure 2-Loop SM ($M_H = 125.25\ \mathrm{{GeV}}$, $\min\lambda = {min_sm:.4f}$)")
    ax1.plot(r_z2_cust["t_full"] / np.log(10.0), r_z2_cust["lam1_full"], color="darkgreen", lw=2.4,
             label=rf"$\mathbb{{Z}}_2$-Sym $(Z_3,Z_4,Z_5)$ $\lambda_H(\mu)$ ($Z_6=Z_7=0$, $\langle\lambda_{{\mathrm{{eff}}}}\rangle = {r_z2_cust['lam_eff_rms']:.3f}$)")
    ax1.plot(r_z2_cust["t_high"] / np.log(10.0), r_z2_cust["ray_profile"], color="limegreen", ls=":", lw=2.4,
             label=r"$\mathbb{Z}_2$-Sym Continuous 3D $\min_{\theta,\rho,\phi} V_4(\mu) \geq 0$ (Exact at $\lambda_H = 0$)")
    ax1.plot(rc_50["t_high"] / np.log(10.0), rc_50["ray_profile"], color="steelblue", ls="-.", lw=1.9,
             label=rf"Soft-$\mathbb{{Z}}_2$ 3D Cone $\min V_4(\mu) \geq 0$ ($\zeta_u = 0.50$, $\mu_{{\mathrm{{crit}}}} \approx {mu50_tex}\ \mathrm{{GeV}}$)")
    ax1.plot(rc_70["t_high"] / np.log(10.0), rc_70["ray_profile"], color="darkorchid", ls="-", lw=2.1,
             label=rf"Soft-$\mathbb{{Z}}_2$ 3D Cone $\min V_4(\mu) \geq 0$ ($\zeta_u = 0.70$, $\mu_{{\mathrm{{crit}}}} \approx {mu70_tex}\ \mathrm{{GeV}}$)")

    ax1.axvline(np.log10(M_0_BENCH_GEV), color="slategray", ls=":", lw=1.2, alpha=0.75)
    ax1.axvline(np.log10(M_PHI_BENCH_GEV), color="teal", ls=":", lw=1.2, alpha=0.75)
    ax1.axvline(np.log10(DELTA_PV_GEV), color="dimgray", ls="--", lw=1.1, alpha=0.70, label=r"Pauli--Villars Cutoff $\Delta_{\mathrm{PV}} = 0.5\,M_P$")

    ax1.set_title(r"(a) $\mathbb{Z}_2$-Symmetric & Soft-$\mathbb{Z}_2$ 3D-Cone Tangency ($M_H = 125.25\ \mathrm{GeV}$)", fontsize=11.0, fontweight="bold")
    ax1.set_xlabel(r"Renormalization Scale $\log_{10}(\mu / \mathrm{GeV})$", fontsize=11)
    ax1.set_ylabel(r"Quartic Coupling / 3D Cone Minimum ($\lambda_H,\, \min V_4$)", fontsize=11)
    ax1.set_xlim(np.log10(M_T_POLE_GEV), np.log10(M_PL_GEV))
    ax1.set_ylim(-0.018, 0.135)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper right", fontsize=7.1, framealpha=0.94)

    # Panel (b): Deshpande-Ma Margins, Soft-Z_2 Coupled Portal & 2HDM+a Singlet y_5(mu) vs. zeta_u = 1.0
    dm_min_z2 = np.minimum(
        r_z2_cust["Z_traj"][2] + np.sqrt(np.maximum(r_z2_cust["Z_traj"][0], 0.0) * np.maximum(r_z2_cust["Z_traj"][1], 0.0)),
        r_z2_cust["Z_traj"][2] + r_z2_cust["Z_traj"][3] - np.abs(r_z2_cust["Z_traj"][4]) +
        np.sqrt(np.maximum(r_z2_cust["Z_traj"][0], 0.0) * np.maximum(r_z2_cust["Z_traj"][1], 0.0)),
    )
    ax2.axhline(0.0, color="black", lw=1.2, alpha=0.75)
    ax2.axhspan(-0.22, 0.0, color="#fdeaea", alpha=0.55, label=r"Coupled-Quartic Instability ($\lambda_2, \mathrm{BFB} < 0$)")

    ax2.plot(r_z2_cust["t_high"] / np.log(10.0), dm_min_z2, color="darkgreen", lw=2.2,
             label=rf"$\mathbb{{Z}}_2$-Sym Deshpande--Ma Margin ($Z_3+Z_4-|Z_5| = +{r_z2_cust['dm_neutral_at_crit']:.3f}$ at $\mu_{{\mathrm{{crit}}}}$)")
    ax2.plot(rc_50["t_high"] / np.log(10.0), rc_50["lam2_high"], color="steelblue", ls="-.", lw=1.9,
             label=rf"Soft-$\mathbb{{Z}}_2$ $\lambda_2(\mu) > 0$ at $\zeta_u = 0.50$ (2L $y_u(M_P) = {rc_50['yu_MP']:.2f}$)")
    ax2.plot(rc_70["t_high"] / np.log(10.0), rc_70["lam2_high"], color="navy", lw=2.2,
             label=rf"Soft-$\mathbb{{Z}}_2$ $\lambda_2(\mu) > 0$ at $\zeta_u = 0.70$ (2L $y_u(M_P) = {rc_70['yu_MP']:.2f}$)")
    ax2.plot(b042["sol"].t / np.log(10.0), b042["sol"].y[5], color="teal", ls="-", lw=1.8,
             label=rf"2HDM+$a$ Portal Yukawa $y_5(\mu)$ ($y_5(2\ \mathrm{{TeV}})=0.42 \to {b042['y5_MP']:.2f}$)")
    ax2.plot(r_z1_low["t_high"] / np.log(10.0), r_z1_low["lam2_high"], color="crimson", ls="--", lw=2.2,
             label=r"$\lambda_2(\mu)$ at $\zeta_u = 1.00$ ($-12y_{t,2}^4$ Drives $\lambda_2 < 0$ Below $M_P$)")
    ax2.plot(rc_70["t_high"] / np.log(10.0), rc_70["yu_high"], color="darkorange", ls=":", lw=2.1,
             label=r"Aligned Top-Yukawa Norm $y_u(\mu) = y_t\sqrt{1+\zeta_u^2}$ ($\zeta_u = 0.70$)")
    ax2.axvline(np.log10(DELTA_PV_GEV), color="dimgray", ls="--", lw=1.1, alpha=0.70)

    ax2.set_title(r"(b) BFB Margins, Coupled 2HDM+$a$ Window & $\zeta_u = 1$ Ceiling", fontsize=11.0, fontweight="bold")
    ax2.set_xlabel(r"Renormalization Scale $\log_{10}(\mu / \mathrm{GeV})$", fontsize=11)
    ax2.set_ylabel(r"Coupling / BFB Margin ($\lambda_2,\, \mathrm{BFB},\, y_u,\, y_5$)", fontsize=11)
    ax2.set_xlim(np.log10(M_PHI_BENCH_GEV), np.log10(M_PL_GEV))
    ax2.set_ylim(-0.20, 1.22)
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", fontsize=7.0, framealpha=0.94)

    plt.tight_layout()
    for fname in (
        "Figure_Sec4_4_MultiplePoint_2HDM_Stability.png",
        "Figure_Sec4_4_MultiplePoint_2HDM_Stability.pdf",
    ):
        plt.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved publication plot to 'Figure_Sec4_4_MultiplePoint_2HDM_Stability.png' and 'Figure_Sec4_4_MultiplePoint_2HDM_Stability.pdf'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_multiple_point_higgs_audit()
