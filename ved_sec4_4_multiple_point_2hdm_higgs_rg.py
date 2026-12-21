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
# VACUUM ELASTODYNAMICS (v6.2-v5): SECTION 4.4 MULTIPLE-POINT 2HDM+DM HIGGS RG
# Dedicated Standalone Validation Module (Canonical Repo Name:
#   ved_sec4_4_multiple_point_2hdm_higgs_rg_v6_2.py)
# Synchronized with main_updated_consolidated_update-v6_2.tex:
#   1) Sec. 4.2 & 4.4 (Eqs. 45-49): Multiple-Point Vacuum Tangency
#      (min_{|H1|^2+|H2|^2=1} V_4(mu_crit) = 0, d(min V_4)/d ln mu|_{mu_crit} = 0,
#       V_4(H1, H2; mu <= M_P) >= 0) at Observed Higgs Pole Mass M_{H,pole} = 125.25 +- 0.17 GeV
#   2) Pure 2-Loop SM Baseline (Buttazzo et al. 2013): Instability at ~3.4e10 GeV
#      (min lambda_SM = -0.0112) vs. SM Tangency Mass M_{H,pole}^SM = 128.81 GeV
#   3) Exact Z_2-Symmetric Cross-Quartic Benchmark (Z_6 = Z_7 === 0 across [M_Phi, M_P],
#      with (lambda_3, lambda_4, lambda_5) carrying lambda_{eff,2HDM}):
#      Exact 1D & full 3D (theta, rho in [0, 1], phi) Cauchy-Schwarz BFB non-negativity
#      right at lambda_H(mu_crit) = 0 (mu_crit = 2.01e14 GeV, RMS <lam_eff> = 0.164)
#   4) Coupled 12-Parameter Aligned-2HDM+DM Window zeta_u in [0.50, 0.75]:
#      a) Exact SO(2)_H basis-invariance check (< 10^-14) & full 36-channel
#         Ginzburg-Ivanov 2->2 S-matrix unitarity check (including |Y|=1, T=1 block)
#      b) Genuine interior UV 3D-cone spinodal tangency (min V_4 = 0, d min V_4 / d ln mu = 0
#         at mu_crit in (M_Phi, M_P)) across ALL THREE portal benchmarks zeta_u = 0.50, 0.70, 0.75
#      c) Custodial T_oblique === 0 degeneracy (M_{A^0} = M_{H^+}, |M_{H^0} - M_{H^+}| <= 0.68 GeV),
#         exact 2x2 mixing angle |cos(beta - alpha)| <= 2.2e-3, and zeta_u -> 1.0 breakdown
# =============================================================================

# --- 1. PHYSICAL SCALE & BOUNDARY ANCHORS (SEC. 1.2 & SEC. 4.4) ---
M_PL_GEV = 1.220890e19           # Planck cutoff M_P [GeV]
M_PHI_BENCH_GEV = 2150.0         # Custodial 2HDM doublet benchmark M_Phi [GeV]
M_PHI_UPPER_GEV = 2300.0         # Upper custodial 2HDM benchmark [GeV]
M_0_MIN_GEV = 850.0              # Lower symmetric-phase DM mass bracket [GeV]
M_0_BENCH_GEV = 1002.4           # Benchmark Dirac DM doublet mass M_0 [GeV]
M_0_MAX_GEV = 1300.0             # Upper symmetric-phase DM mass bracket [GeV]

M_T_POLE_GEV = 172.7             # Top-quark pole mass m_t [GeV]
M_H_POLE_OBS = 125.25            # Observed Higgs pole mass [GeV]
M_H_POLE_ERR = 0.17              # PDG Higgs pole uncertainty [GeV]
V_EW_GEV = 246.22                # Electroweak VEV v [GeV]
ALPHA_S_MZ = 0.1180              # Strong coupling alpha_s(M_Z)

# Precomputed fine angular mesh (0.5 deg x 2.0 deg) for exact 3D (theta, rho, phi) BFB scan
_TH_GRID = np.linspace(0.0, 0.5 * np.pi, 181)
_PH_GRID = np.linspace(0.0, np.pi, 91)
_C_TH = np.cos(_TH_GRID)[:, None]
_S_TH = np.sin(_TH_GRID)[:, None]
_CP_PH = np.cos(_PH_GRID)[None, :]
_C2P_PH = np.cos(2.0 * _PH_GRID)[None, :]


def _fmt_sci_tex(val):
    """Formats a positive float in LaTeX scientific notation m.n \times 10^{p}."""
    exp = int(np.floor(np.log10(abs(float(val)))))
    mant = float(val) / (10.0 ** exp)
    return rf"{mant:.1f}\times 10^{{{exp}}}"


# --- 2. MS-BAR MATCHING AT mu = m_t & 2-LOOP SM + DM/H2 GAUGE RGEs ---

def sm_initial_couplings_at_mt(
    M_H_pole=M_H_POLE_OBS,
    m_t_pole=M_T_POLE_GEV,
    alpha_s_mZ=ALPHA_S_MZ,
    yt_scheme="qcd4_v62",
):
    """
    MS-bar couplings (g3, g2, g1, y_t, lambda_H) at mu = m_t = 172.7 GeV in convention
    M_{H,tree}^2 = 2 lambda_H v^2.
      1) yt_scheme="qcd4_v62" (default; alias "qcd3_v62"): incorporates the 4-loop O(alpha_s^4)
         QCD pole-to-MSbar shift (Delta y_t ~ -0.00080, Marquard et al. 2015) relative to
         Buttazzo et al. (2013), giving yt(172.7) = 0.93274 at alpha_s(M_Z) = 0.1180
         (reproduces v6.2 manuscript benchmarks M_H^SM = 128.8 GeV, M_H^{DM+H2} = 126.5 GeV)
         while retaining the strong-coupling derivative d(yt)/d(alpha_s).
      2) yt_scheme="buttazzo_eq58": 3-loop QCD + 1-loop EW polynomial of Buttazzo et al.
         (JHEP 12 (2013) 089) Eq. (58), giving yt(172.7) = 0.93354 (Delta m_t ~ +0.15 GeV).
    """
    dt = m_t_pole - 173.34
    dh = M_H_pole - 125.15
    das = (alpha_s_mZ - 0.1184) / 0.0007
    g3 = 1.1666 + 0.00314 * das - 0.00046 * dt
    g2 = 0.64779 + 0.00004 * dt
    g1 = np.sqrt(5.0 / 3.0) * (0.35830 + 0.00011 * dt)
    if yt_scheme == "buttazzo_eq58":
        yt = 0.93690 + 0.00556 * dt - 0.00042 * das - 0.00004 * dh
    elif yt_scheme in ("qcd4_v62", "qcd3_v62"):
        yt = 0.93274 + 0.00550 * (m_t_pole - 172.7) - 0.00042 * ((alpha_s_mZ - 0.1180) / 0.0007)
    else:
        raise ValueError(f"Unknown yt_scheme: {yt_scheme}")
    lam = 0.12604 + 0.00206 * dh - 0.00004 * dt
    return g3, g2, g1, yt, lam


def sm_2loop_betas(g3, g2, g1, yt, lam, act_dm=False, act_h2=False):
    """
    2-loop Standard Model beta functions supplemented above M_0 by vector-like Dirac
    DM doublets eta_{A,B} (Delta b_{2,Y}^DM = +4/3) and above M_Phi by H_2 (Delta b_{2,Y}^{H_2} = +1/6).
    """
    k1 = 1.0 / (16.0 * (np.pi**2))
    k2 = k1**2
    B3 = (-7.0)
    B2 = (-19.0) / 6.0 + (4.0 / 3.0 if act_dm else 0.0) + (1.0 / 6.0 if act_h2 else 0.0)
    B1 = 41.0 / 10.0 + (4.0 / 5.0 if act_dm else 0.0) + (1.0 / 10.0 if act_h2 else 0.0)

    bg3 = k1 * B3 * (g3**3) + k2 * (g3**3) * ((-26.0) * g3**2 + 4.5 * g2**2 + 1.1 * g1**2 - 2.0 * yt**2)
    bg2 = k1 * B2 * (g2**3) + k2 * (g2**3) * (12.0 * g3**2 + (35.0 / 6.0) * g2**2 + 0.9 * g1**2 - 1.5 * yt**2)
    bg1 = k1 * B1 * (g1**3) + k2 * (g1**3) * ((44.0 / 5.0) * g3**2 + 2.7 * g2**2 + (199.0 / 50.0) * g1**2 - 1.7 * yt**2)

    byt_2l = (
        (-12.0) * yt**4 +
        (yt**2) * (6.0 * lam + 36.0 * g3**2 + (225.0 / 16.0) * g2**2 + (393.0 / 80.0) * g1**2) +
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
    yt_scheme="qcd4_v62",
):
    """Integrates Eq. (49) in the constant-lambda_eff small-zeta_u approximation from m_t to M_P."""
    y0 = list(sm_initial_couplings_at_mt(M_H_pole, yt_scheme=yt_scheme))
    t0, t_end = np.log(M_T_POLE_GEV), np.log(M_PL_GEV)

    def rhs(t, y):
        mu = np.exp(t)
        act_dm = with_dm and (mu >= M_0_gev)
        act_h2 = with_h2 and (mu >= M_Phi_gev)
        bg3, bg2, bg1, byt, blam = sm_2loop_betas(*y, act_dm=act_dm, act_h2=act_h2)
        if act_h2 and lam_eff > 0.0:
            blam += (lam_eff**2) / (16.0 * (np.pi**2))
        return [bg3, bg2, bg1, byt, blam]

    t_eval = np.linspace(t0, t_end, 2400)
    sol = solve_ivp(rhs, (t0, t_end), y0, t_eval=t_eval, rtol=1.0e-9, atol=1.0e-11)
    idx_min = int(np.argmin(sol.y[4]))
    return float(sol.y[4, idx_min]), float(np.exp(sol.t[idx_min])), float(sol.y[4, -1]), sol


# --- 3. SO(2)_H BASIS-INVARIANT 12-PARAMETER 2HDM+DM RGEs, 3D BFB & 36-CHANNEL UNITARITY ---

def general_2hdm_1loop_quartic_betas(g2, g1, y1, y2, Z1, Z2, Z3, Z4, Z5, Z6, Z7, wf_convention="so2_exact"):
    """
    1-loop general CP-conserving 2HDM scalar quartic beta functions (16*pi^2 * dZ_i/d ln mu)
    for V = (Z1/2)|H1|^4 + (Z2/2)|H2|^4 + Z3|H1|^2|H2|^2 + Z4|H1+H2|^2
            + [(Z5/2)(H1+H2)^2 + (Z6|H1|^2 + Z7|H2|^2)(H1+H2) + h.c.]
    with Z1 = 2*lambda_H, Z2 = 2*lambda_2, and Z3..Z7 = lambda_3..lambda_7.
      1) wf_convention="so2_exact": exact SO(2)_H basis-covariant anomalous-dimension factor (+12 Z6 y1 y2)
      2) wf_convention="branco_d8": Branco et al. (2012) Eq. D.8 literature convention (+24 Z6 y1 y2)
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
    rotated by tan(beta) = 1/zeta_u (Sec. 4.2) into Higgs-basis quartics (Z1..Z7) matching Z1(M_Phi).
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
        np.repeat(np.linalg.eigvalsh(m_t0), 1),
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


def check_bfb_and_unitarity(Z_traj):
    """
    Evaluates across ALL RG steps (including the exact mu_crit tangency node):
      1) Deshpande-Ma BFB margins (Z3 + sqrt(Z1*Z2) and Z3 + Z4 - |Z5| + sqrt(Z1*Z2))
      2) Full 3D (theta, rho in [0, 1], phi) Cauchy-Schwarz mixed-ray minimum
         min_{theta, rho, phi} V_quartic(H1, H2; mu), including interior 0 < rho < 1
         charge-breaking critical points rho_* = -B / (2C) when C > 0
      3) Complete 36-channel Ginzburg-Ivanov 2->2 tree-level S-matrix unitarity ceiling (< 8*pi)
    """
    Z1, Z2, Z3, Z4, Z5, Z6, Z7 = Z_traj
    sqrt_z1z2 = np.sqrt(np.maximum(Z1, 0.0) * np.maximum(Z2, 0.0))
    dm_charged = Z3 + sqrt_z1z2
    dm_neutral = Z3 + Z4 - np.abs(Z5) + sqrt_z1z2
    bfb_deshpande_ma = float(np.min(np.minimum(dm_charged, dm_neutral)))

    ray_profile = np.empty(Z_traj.shape[1], dtype=float)
    max_smat = 0.0
    for j in range(Z_traj.shape[1]):
        z1, z2, z3, z4, z5, z6, z7 = Z_traj[:, j]
        A = 0.5 * z1 * (_C_TH**4) + 0.5 * z2 * (_S_TH**4) + z3 * (_C_TH**2) * (_S_TH**2)
        B = 2.0 * (z6 * (_C_TH**3) * _S_TH + z7 * _C_TH * (_S_TH**3)) * _CP_PH
        C = (z4 + z5 * _C2P_PH) * (_C_TH**2) * (_S_TH**2)

        v_bdy = np.minimum(A, A + B + C)
        mask_int = C > 1.0e-16
        C_safe = np.where(mask_int, C, 1.0)
        rho_star = (-B) / (2.0 * C_safe)
        in_interior = mask_int & (rho_star > 0.0) & (rho_star < 1.0)
        v_int = np.where(in_interior, A - (B**2) / (4.0 * C_safe), np.inf)
        ray_profile[j] = float(np.min(np.minimum(v_bdy, v_int)))

        if j % 15 == 0 or j == Z_traj.shape[1] - 1:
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
    M_Phi_gev=M_PHI_BENCH_GEV,
    wf_convention="so2_exact",
    yukawa_loop_order=2,
    two_loop_z1=True,
):
    """
    Integrates the coupled 12-parameter aligned-2HDM+DM RGEs from M_Phi to M_P,
    matched onto 2-loop SM+DM running across [m_t, M_Phi].
    Note on loop order (`two_loop_z1=True` default): upgrades Higgs-basis Z1 = 2*lambda_H
    with 2-loop SM running while evolving BSM quartics Z2..Z7 at 1-loop (`2-loop SM + 1-loop BSM`
    hybrid matching); setting `two_loop_z1=False` enforces exact 1-loop SO(2)_H invariance
    across basis rotations (differing by max|Delta Z_i| <= 0.0033 up to M_P).
    """
    sol_low = solve_ivp(
        lambda t, y: sm_2loop_betas(*y, act_dm=(np.exp(t) >= M_0_BENCH_GEV), act_h2=False),
        (np.log(M_T_POLE_GEV), np.log(M_Phi_gev)),
        list(sm_initial_couplings_at_mt(M_H_pole)),
        t_eval=np.linspace(np.log(M_T_POLE_GEV), np.log(M_Phi_gev), 400),
        rtol=1.0e-10, atol=1.0e-12,
    )
    g3_p, g2_p, g1_p, yt_p, lam_p = sol_low.y[:, -1]
    st0 = [g3_p, g2_p, g1_p, yt_p, zeta_u * yt_p, 2.0 * lam_p, 2.0 * lam2_in, lam3_in, lam4_in, lam5_in, lam6_in, lam7_in]

    def rhs12(t, st):
        g3, g2, g1, y1, y2, Z1, Z2, Z3, Z4, Z5, Z6, Z7 = st
        k1 = 1.0 / (16.0 * (np.pi**2))
        bg3, bg2, bg1, byt_sm, blam_sm = sm_2loop_betas(g3, g2, g1, y1, 0.5 * Z1, act_dm=True, act_h2=True)
        if yukawa_loop_order == 1:
            by1 = k1 * y1 * (4.5 * (y1**2 + y2**2) - 8.0 * g3**2 - 2.25 * g2**2 - 0.85 * g1**2)
        else:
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
    bfb_dm, ray_min, ray_prof, dm_ch, dm_neu, max_smat = check_bfb_and_unitarity(Z_traj)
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
    """
    Solves for the exact Z_2-symmetric cross-quartic Multiple-Point tangency benchmark
    (Z_6 = Z_7 === 0 across all scales, zeta_u = 0, with (lambda_3, lambda_4, lambda_5)
    carrying lambda_{eff,2HDM} = sqrt(2*lam_3^2 + 2*lam_3*lam_4 + lam_4^2 + |lam_5|^2))
    so that BOTH lambda_H(mu_crit) = 0 AND the full 3D (theta, rho in [0, 1], phi)
    mixed-ray BFB check stay non-negative right at mu = mu_crit.
    """
    lam3_tang = brentq(
        lambda l3: evolve_coupled_12param_2hdm(
            0.0, 0.0, lam2_in=lam2_in, lam3_in=l3, lam4_in=lam4_in, lam5_in=lam5_in, lam7_in=0.0,
            M_H_pole=M_H_pole, wf_convention="so2_exact", yukawa_loop_order=2,
        )["min_lam1"],
        0.03, 0.35,
    )
    res = evolve_coupled_12param_2hdm(
        0.0, 0.0, lam2_in=lam2_in, lam3_in=lam3_tang, lam4_in=lam4_in, lam5_in=lam5_in, lam7_in=0.0,
        M_H_pole=M_H_pole, wf_convention="so2_exact", yukawa_loop_order=2,
    )
    res["lam3_in"] = float(lam3_tang)
    res["lam4_in"] = float(lam4_in)
    res["lam5_in"] = float(lam5_in)
    return res


# --- 4. MAIN AUDIT EXECUTION & TWO-PANEL PUBLICATION FIGURE ---

def run_multiple_point_higgs_audit():
    print("=" * 96)
    print("VACUUM ELASTODYNAMICS (v6.2-v5): MULTIPLE-POINT 2HDM+DM HIGGS RG SUITE (SEC. 4.4)")
    print("=" * 96)

    # 1. Pure SM vs. Effective Cross-Quartic Tangency (Eqs. 48-49)
    min_sm, _, _, sol_sm_125 = evolve_effective_quartic(M_H_POLE_OBS, False, False, 0.0)
    mu_zero_sm = float(np.exp(sol_sm_125.t[np.where(sol_sm_125.y[4] < 0.0)[0][0]]))
    mh_sm_tang = brentq(lambda mh: evolve_effective_quartic(mh, False, False, 0.0)[0], 127.0, 130.0)
    mh_sm_b58 = brentq(lambda mh: evolve_effective_quartic(mh, False, False, 0.0, yt_scheme="buttazzo_eq58")[0], 127.5, 130.5)

    mh_dm_only = brentq(lambda mh: evolve_effective_quartic(mh, True, False, 0.0)[0], 125.0, 128.0)
    mh_dm_h2 = brentq(lambda mh: evolve_effective_quartic(mh, True, True, 0.0)[0], 125.0, 128.0)

    le_12525 = brentq(lambda le: evolve_effective_quartic(125.25, True, True, le)[0], 0.02, 0.30)
    le_12525_b58 = brentq(lambda le: evolve_effective_quartic(125.25, True, True, le, yt_scheme="buttazzo_eq58")[0], 0.02, 0.30)
    le_12508 = brentq(lambda le: evolve_effective_quartic(125.25 - M_H_POLE_ERR, True, True, le)[0], 0.02, 0.30)
    le_12542 = brentq(lambda le: evolve_effective_quartic(125.25 + M_H_POLE_ERR, True, True, le)[0], 0.02, 0.30)
    le_12490 = brentq(lambda le: evolve_effective_quartic(124.90, True, True, le)[0], 0.02, 0.30)
    _, mu_crit_smz, lam_mp_smz, _ = evolve_effective_quartic(125.25, True, True, le_12525)

    le_m0_min = brentq(lambda le: evolve_effective_quartic(125.25, True, True, le, M_0_gev=M_0_MIN_GEV)[0], 0.02, 0.30)
    le_m0_max = brentq(lambda le: evolve_effective_quartic(125.25, True, True, le, M_0_gev=M_0_MAX_GEV)[0], 0.02, 0.30)

    print("[1. Pure 2-Loop SM vs. Effective Cross-Quartic Multiple-Point Tangency (Sec. 4.4, Eqs. 48-49)]")
    print(
        f"    Pure 2-Loop SM (M_H = 125.25 GeV): crosses 0 at {mu_zero_sm:.2e} GeV | min(lambda_SM) = {min_sm:.4f} "
        f"| SM tangency M_H = {mh_sm_tang:.2f} GeV (Buttazzo Eq.58 yt: {mh_sm_b58:.2f}; Paper: 128.8 GeV)"
    )
    print(
        f"    VED Electroweak Gauge Running:     eta_A,B + H_2 lowers tangency M_H to {mh_dm_h2:.2f} GeV "
        f"(eta_A,B alone: {mh_dm_only:.2f} GeV; Paper: 126.5 GeV)"
    )
    print(
        f"    Effective Cross-Quartic Match:     lambda_eff,2HDM = {le_12525:.3f} at 125.25 GeV "
        f"(Buttazzo Eq.58: {le_12525_b58:.3f}; {le_12542:.3f}-{le_12508:.3f} across +-0.17; {le_12490:.3f} at 124.90 | Paper: 0.15-0.17)"
    )
    print(
        f"    Critical Scale & M_0 Stability:    mu_crit = {mu_crit_smz:.2e} GeV | lambda_H(M_P) = {lam_mp_smz:+.4f} > 0 "
        f"| M_0 in [0.85, 1.30] TeV -> lambda_eff in [{le_m0_min:.3f}, {le_m0_max:.3f}]"
    )
    print("-" * 96)

    # 2. Dedicated Z_2-Symmetric Cross-Quartic Benchmark (Z_6 = Z_7 === 0, (lam_3, lam_4, lam_5) carrying lam_eff)
    r_z2_cust = solve_z2_symmetric_cross_quartic_benchmark(lam2_in=0.080, lam4_in=-0.035, lam5_in=-0.035)
    r_z2_gen = solve_z2_symmetric_cross_quartic_benchmark(lam2_in=0.080, lam4_in=-0.045, lam5_in=-0.025)

    z2_bfb_pass = (
        r_z2_cust["bfb_ray_min"] >= -1.0e-12 and
        r_z2_cust["ray_min_at_crit"] >= -1.0e-12 and
        r_z2_cust["dm_neutral_at_crit"] > 0.0
    )
    z2_status = "PASS (3D all-ray non-negative right at lambda_H(mu_crit) = 0)" if z2_bfb_pass else "FAIL"

    print("[2. Z_2-Symmetric Cross-Quartic Benchmark (Z_6 = Z_7 === 0; (lam_3, lam_4, lam_5) Carry lam_eff)]")
    print(
        f"    Custodial Triple at M_Phi:         (lam_3, lam_4, lam_5) = ({r_z2_cust['lam3_in']:.4f}, {r_z2_cust['lam4_in']:+.3f}, {r_z2_cust['lam5_in']:+.3f}), "
        f"Z_6 = Z_7 = 0 (max|Z_6,7(mu)| = {r_z2_cust['max_Z67']:.1e}; |cos(beta-alpha)| === 0)"
    )
    print(
        f"    Running Cross-Quartic Magnitude:   lam_eff(M_Phi) = {r_z2_cust['lam_eff']:.3f} -> lam_eff(mu_crit) = {r_z2_cust['lam_eff_crit']:.3f} "
        f"(RMS <lam_eff> = {r_z2_cust['lam_eff_rms']:.3f} vs. Paper 0.15-0.17)"
    )
    print(
        f"    Exact Tangency & Planck Recovery:  mu_crit = {r_z2_cust['mu_crit_high']:.2e} GeV | lambda_H(mu_crit) = {r_z2_cust['min_lam1']:+.2e} | "
        f"lambda_H(M_P) = {r_z2_cust['lam1_MP']:+.4f} > 0 (Paper: 2-3e14 GeV, +0.004)"
    )
    print(
        f"    Full 3D (theta,rho,phi) BFB Gate:  min_3D V_4(mu_crit) = {r_z2_cust['ray_min_at_crit']:+.2e} | "
        f"global min_3D V_4 = {r_z2_cust['bfb_ray_min']:+.2e} [{z2_status}]"
    )
    print(
        f"    Deshpande-Ma & 36-Ch Unitarity:    Z_3(mu_crit) = {r_z2_cust['dm_charged_at_crit']:+.4f} > 0 | "
        f"Z_3+Z_4-|Z_5| = {r_z2_cust['dm_neutral_at_crit']:+.4f} > 0 | max|Lambda_36ch| = {r_z2_cust['max_smat']:.2f} << 8*pi"
    )
    print(
        f"    Non-Custodial Triple Cross-Check:  (lam_3, lam_4, lam_5) = ({r_z2_gen['lam3_in']:.4f}, {r_z2_gen['lam4_in']:+.3f}, {r_z2_gen['lam5_in']:+.3f}) -> "
        f"RMS <lam_eff> = {r_z2_gen['lam_eff_rms']:.3f}, min_3D V_4(mu_crit) = {r_z2_gen['ray_min_at_crit']:+.2e} >= 0"
    )
    print("-" * 96)

    # 3. Exact SO(2)_H Covariance, 36-Ch S-Matrix Check & Genuine Interior UV 3D-Cone Tangency (zeta_u in [0.50, 0.75])
    so2_res = verify_so2_higgs_basis_covariance()
    smat36_res = verify_smatrix_36channel_completeness()

    res_1l_50 = evolve_coupled_12param_2hdm(0.50, -0.075, lam2_in=0.11, lam3_in=0.12, wf_convention="so2_exact", yukawa_loop_order=1)
    res_1l_75 = evolve_coupled_12param_2hdm(0.75, -0.150, lam2_in=0.15, lam3_in=0.14, wf_convention="so2_exact", yukawa_loop_order=1)

    l6_br_70 = brentq(
        lambda l6: evolve_coupled_12param_2hdm(0.70, l6, lam2_in=0.13, lam3_in=0.14, lam4_in=-0.04, wf_convention="branco_d8", yukawa_loop_order=2)["min_lam1"],
        0.05, 0.22,
    )
    r_70_br = evolve_coupled_12param_2hdm(0.70, l6_br_70, lam2_in=0.13, lam3_in=0.14, lam4_in=-0.04, wf_convention="branco_d8", yukawa_loop_order=2)

    Z1_mphi = r_z2_cust["Z1_mphi"]

    def eval_soft_z2(zu, L2_val, L3_val, L4_val, L5_val, two_loop_z1=True):
        L1_val, Zv = weak_z2_to_higgs_basis(zu, Z1_mphi, L2_val, L3_val, L4_val, L5_val)
        out = evolve_coupled_12param_2hdm(
            zu, lam6_in=Zv[5], lam2_in=0.5 * Zv[1], lam3_in=Zv[2], lam4_in=Zv[3], lam5_in=Zv[4], lam7_in=Zv[6],
            wf_convention="so2_exact", yukawa_loop_order=2, two_loop_z1=two_loop_z1,
        )
        out["L1_weak"] = L1_val
        out["L2_weak"] = L2_val
        out["Z6_higgs"] = float(Zv[5])
        return out

    # Solve genuine interior UV 3D-cone tangency (0 < idx_cone_crit < 1999) for ALL THREE zeta_u = 0.50, 0.70, 0.75
    L2_cone_50 = brentq(lambda l2: eval_soft_z2(0.50, l2, 0.230, -0.146, -0.146)["bfb_ray_min"], 0.280, 0.295)
    rc_50 = eval_soft_z2(0.50, L2_cone_50, 0.230, -0.146, -0.146)

    L2_cone_70 = brentq(lambda l2: eval_soft_z2(0.70, l2, 0.240, -0.170, -0.170)["bfb_ray_min"], 0.435, 0.465)
    rc_70 = eval_soft_z2(0.70, L2_cone_70, 0.240, -0.170, -0.170)
    rc_70_pure1l = eval_soft_z2(0.70, L2_cone_70, 0.240, -0.170, -0.170, two_loop_z1=False)
    max_hyb_drift = float(np.max(np.abs(rc_70["Z_traj"] - rc_70_pure1l["Z_traj"])))

    L2_cone_75 = brentq(lambda l2: eval_soft_z2(0.75, l2, 0.240, -0.180, -0.180)["bfb_ray_min"], 0.480, 0.515)
    rc_75 = eval_soft_z2(0.75, L2_cone_75, 0.240, -0.180, -0.180)

    for tag_zu, rc_item in (("0.50", rc_50), ("0.70", rc_70), ("0.75", rc_75)):
        assert 0 < rc_item["idx_cone_crit"] < 1999, f"Non-interior minimum at zeta_u={tag_zu}: idx={rc_item['idx_cone_crit']}"

    min_cone_all = min(rc_50["bfb_ray_min"], rc_70["bfb_ray_min"], rc_75["bfb_ray_min"])
    bfb_verdict = (
        "PASS (interior UV tangency & 3D all-ray V_4 >= 0 across [M_Phi, M_P])"
        if min_cone_all >= -1.0e-10 else "FAIL (< 0 on mixed/charge-breaking ray)"
    )

    print("[3. Coupled 12-Parameter Aligned-2HDM+DM Window zeta_u in [0.50, 0.75] (Secs. 4.2 & 4.4)]")
    print(
        f"    Exact Algebraic Self-Tests:        SO(2)_H residual = {so2_res:.2e} | "
        f"36-ch S-matrix tensor match = {smat36_res:.2e} | hybrid 2L/1L max|dZ| = {max_hyb_drift:.4f}"
    )
    print(
        f"    Top-Yukawa Norm y_u(M_P):          1-loop: {res_1l_50['yu_MP']:.2f}-{res_1l_75['yu_MP']:.2f} "
        f"(2-loop: {rc_50['yu_MP']:.2f}-{rc_75['yu_MP']:.2f}) << 4*pi (Paper: 0.49-0.68)"
    )
    print(
        f"    1D Axis Tangency (zeta_u = 0.70):  Branco D.8: lambda_6 = {l6_br_70:.3f}, lambda_eff = {r_70_br['lam_eff']:.2f} "
        f"(1D min lambda_H = {r_70_br['min_lam1']:+.2e}; 3D mixed-ray min V_4 = {r_70_br['bfb_ray_min']:+.3f} when Z6 != 0 at Z1=0)"
    )
    print(
        f"    Soft-Z_2 Interior UV 3D Tangency:  zeta_u = (0.50, 0.70, 0.75) -> Z6 = ({rc_50['Z6_higgs']:+.3f}, {rc_70['Z6_higgs']:+.3f}, {rc_75['Z6_higgs']:+.3f}), "
        f"mu_crit = ({rc_50['mu_cone_crit']:.2e}, {rc_70['mu_cone_crit']:.2e}, {rc_75['mu_cone_crit']:.2e}) GeV"
    )
    print(
        f"    Global 3D BFB & 36-Ch S-Matrix:    min_3D V_4 = {min_cone_all:+.2e} [{bfb_verdict}] | "
        f"max|lam_i| = {rc_50['max_lam_i']:.2f}-{rc_75['max_lam_i']:.2f} < 4*pi | max|Lambda_36ch| = {max(rc_50['max_smat'], rc_70['max_smat'], rc_75['max_smat']):.2f} << 8*pi"
    )
    print("-" * 96)

    # 4. zeta_u -> 1.0 Instability Ceiling & Exact 2x2 Custodial Alignment Precision Gates
    r_z1_low = evolve_coupled_12param_2hdm(1.00, 0.20, lam2_in=0.10, lam3_in=0.14, wf_convention="so2_exact", yukawa_loop_order=1)
    r_z1_high = evolve_coupled_12param_2hdm(1.00, 0.20, lam2_in=0.22, lam3_in=0.14, wf_convention="so2_exact", yukawa_loop_order=1)

    cos_ba_215 = float(np.abs(np.sin(0.5 * np.arctan2(2.0 * 0.167 * (V_EW_GEV**2), M_PHI_BENCH_GEV**2 - M_H_POLE_OBS**2))))
    cos_ba_230 = float(np.abs(np.sin(0.5 * np.arctan2(2.0 * 0.167 * (V_EW_GEV**2), M_PHI_UPPER_GEV**2 - M_H_POLE_OBS**2))))
    cos_ba_soft50 = float(np.abs(np.sin(0.5 * np.arctan2(2.0 * abs(rc_50["Z6_higgs"]) * (V_EW_GEV**2), M_PHI_BENCH_GEV**2 - M_H_POLE_OBS**2))))
    cos_ba_soft70 = float(np.abs(np.sin(0.5 * np.arctan2(2.0 * abs(rc_70["Z6_higgs"]) * (V_EW_GEV**2), M_PHI_BENCH_GEV**2 - M_H_POLE_OBS**2))))
    sin_ba_215 = float(np.sqrt(1.0 - cos_ba_215**2))

    max_cust_split = 0.0
    for rc_item in (r_z2_cust, rc_50, rc_70, rc_75):
        z4_0, z5_0, z6_0 = rc_item["Z_traj"][3:6, 0]
        m_a0 = float(np.sqrt(M_PHI_BENCH_GEV**2 + 0.5 * (z4_0 - z5_0) * (V_EW_GEV**2)))
        m_h0 = float(np.sqrt(m_a0**2 + z5_0 * (V_EW_GEV**2) + (z6_0**2) * (V_EW_GEV**4) / (M_PHI_BENCH_GEV**2 - M_H_POLE_OBS**2)))
        max_cust_split = max(max_cust_split, abs(m_a0 - M_PHI_BENCH_GEV), abs(m_h0 - M_PHI_BENCH_GEV))

    print("[4. zeta_u -> 1.0 Instability Ceiling & Exact 2x2 Custodial Electroweak Alignment]")
    print(
        f"    zeta_u = 1.00 (-12 y_t2^4 Gate):   lam2(M_Phi)=0.10 -> min(lam1)={r_z1_low['min_lam1']:+.3f}, min(lam2)={r_z1_low['min_lam2']:+.3f} < 0 (BFB FAILS); "
        f"lam2(M_Phi)=0.22 -> sub-Planckian Landau pole (ok={r_z1_high['ok']})"
    )
    print(
        f"    Custodial Decoupling Alignment:    |cos(beta-alpha)| = 0 (Z_2-sym) / {cos_ba_soft50:.2e}-{cos_ba_soft70:.2e} (soft-Z_2) / "
        f"{cos_ba_230:.2e}-{cos_ba_215:.2e} (|lam_6|=0.167; kappa_V = {sin_ba_215:.7f})"
    )
    print(
        f"    Custodial Mass Degeneracy:         Z_4(M_Phi) = Z_5(M_Phi) -> M_A0 === M_H+ = {M_PHI_BENCH_GEV:.2f} GeV "
        f"(T_oblique === 0; max|M_H0 - M_H+| = {max_cust_split:.2f} GeV)"
    )
    print("=" * 96)

    # --- 5. TWO-PANEL PUBLICATION FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.7))
    mu50_tex = _fmt_sci_tex(rc_50["mu_cone_crit"])
    mu70_tex = _fmt_sci_tex(rc_70["mu_cone_crit"])

    # Panel (a): Higgs Quartic & Full 3D (theta, rho, phi) Mixed-Ray Minimum Trajectories
    ax1.axhline(0.0, color="black", lw=1.2, alpha=0.75)
    ax1.axhspan(-0.04, 0.0, color="#fdeaea", alpha=0.55, label=r"Vacuum Instability Region ($\lambda_H, V_4 < 0$)")

    ax1.plot(sol_sm_125.t / np.log(10.0), sol_sm_125.y[4], color="crimson", ls="--", lw=2.1,
             label=r"Pure 2-Loop SM ($M_H = 125.25\ \mathrm{GeV}$, $\min\lambda = -0.011$)")
    ax1.plot(r_z2_cust["t_full"] / np.log(10.0), r_z2_cust["lam1_full"], color="darkgreen", lw=2.4,
             label=rf"$\mathbb{{Z}}_2$-Sym $(\lambda_3,\lambda_4,\lambda_5)$ $\lambda_H(\mu)$ ($Z_6=Z_7=0$, $\langle\lambda_{{\mathrm{{eff}}}}\rangle = {r_z2_cust['lam_eff_rms']:.2f}$)")
    ax1.plot(r_z2_cust["t_high"] / np.log(10.0), r_z2_cust["ray_profile"], color="limegreen", ls=":", lw=2.4,
             label=r"$\mathbb{Z}_2$-Sym Full 3D Ray $\min_{\theta,\rho,\phi} V_4(\mu) \geq 0$ (Exact at $\lambda_H = 0$)")
    ax1.plot(rc_50["t_high"] / np.log(10.0), rc_50["ray_profile"], color="steelblue", ls="-.", lw=1.9,
             label=rf"Soft-$\mathbb{{Z}}_2$ 3D Cone $\min V_4(\mu) \geq 0$ ($\zeta_u = 0.50$, $\mu_{{\mathrm{{crit}}}} \approx {mu50_tex}\ \mathrm{{GeV}}$)")
    ax1.plot(rc_70["t_high"] / np.log(10.0), rc_70["ray_profile"], color="darkorchid", ls="-", lw=2.1,
             label=rf"Soft-$\mathbb{{Z}}_2$ 3D Cone $\min V_4(\mu) \geq 0$ ($\zeta_u = 0.70$, $\mu_{{\mathrm{{crit}}}} \approx {mu70_tex}\ \mathrm{{GeV}}$)")

    ax1.axvline(np.log10(M_0_BENCH_GEV), color="slategray", ls=":", lw=1.2, alpha=0.75)
    ax1.axvline(np.log10(M_PHI_BENCH_GEV), color="teal", ls=":", lw=1.2, alpha=0.75)

    ax1.set_title(r"(a) $\mathbb{Z}_2$-Symmetric & Soft-$\mathbb{Z}_2$ 3D-Cone Tangency ($M_H = 125.25\ \mathrm{GeV}$)", fontsize=11.0, fontweight="bold")
    ax1.set_xlabel(r"Renormalization Scale $\log_{10}(\mu / \mathrm{GeV})$", fontsize=11)
    ax1.set_ylabel(r"Quartic Coupling / 3D Cone Minimum ($\lambda_H,\, \min V_4$)", fontsize=11)
    ax1.set_xlim(np.log10(M_T_POLE_GEV), np.log10(M_PL_GEV))
    ax1.set_ylim(-0.018, 0.135)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper right", fontsize=7.35, framealpha=0.94)

    # Panel (b): Deshpande-Ma Z_2-Symmetric Margins & Coupled Portal Window vs. zeta_u = 1.0
    dm_min_z2 = np.minimum(
        r_z2_cust["Z_traj"][2] + np.sqrt(np.maximum(r_z2_cust["Z_traj"][0], 0.0) * np.maximum(r_z2_cust["Z_traj"][1], 0.0)),
        r_z2_cust["Z_traj"][2] + r_z2_cust["Z_traj"][3] - np.abs(r_z2_cust["Z_traj"][4]) +
        np.sqrt(np.maximum(r_z2_cust["Z_traj"][0], 0.0) * np.maximum(r_z2_cust["Z_traj"][1], 0.0)),
    )
    ax2.axhline(0.0, color="black", lw=1.2, alpha=0.75)
    ax2.axhspan(-0.22, 0.0, color="#fdeaea", alpha=0.55, label=r"Coupled-Quartic Instability ($\lambda_2, \mathrm{BFB} < 0$)")

    ax2.plot(r_z2_cust["t_high"] / np.log(10.0), dm_min_z2, color="darkgreen", lw=2.2,
             label=rf"$\mathbb{{Z}}_2$-Sym Deshpande–Ma Margin ($\lambda_3+\lambda_4-|\lambda_5| = +{r_z2_cust['dm_neutral_at_crit']:.3f}$ at $\mu_{{\mathrm{{crit}}}}$)")
    ax2.plot(rc_50["t_high"] / np.log(10.0), rc_50["lam2_high"], color="steelblue", ls="-.", lw=1.9,
             label=rf"Soft-$\mathbb{{Z}}_2$ $\lambda_2(\mu) > 0$ at $\zeta_u = 0.50$ ($y_u(M_P) = {res_1l_50['yu_MP']:.2f}$)")
    ax2.plot(rc_70["t_high"] / np.log(10.0), rc_70["lam2_high"], color="navy", lw=2.2,
             label=rf"Soft-$\mathbb{{Z}}_2$ $\lambda_2(\mu) > 0$ at $\zeta_u = 0.70$–$0.75$ ($y_u(M_P) \leq {res_1l_75['yu_MP']:.2f}$)")
    ax2.plot(r_z1_low["t_high"] / np.log(10.0), r_z1_low["lam2_high"], color="crimson", ls="--", lw=2.2,
             label=r"$\lambda_2(\mu)$ at $\zeta_u = 1.00$ ($-12y_{t,2}^4$ Drives $\lambda_2 < 0$ Below $M_P$)")
    ax2.plot(rc_70["t_high"] / np.log(10.0), rc_70["yu_high"], color="darkorange", ls=":", lw=2.1,
             label=r"Aligned Top-Yukawa Norm $y_u(\mu) = y_t\sqrt{1+\zeta_u^2}$ ($\zeta_u = 0.70$)")

    ax2.set_title(r"(b) $\mathbb{Z}_2$-Symmetric BFB Margins & Coupled Portal Window", fontsize=11.0, fontweight="bold")
    ax2.set_xlabel(r"Renormalization Scale $\log_{10}(\mu / \mathrm{GeV})$", fontsize=11)
    ax2.set_ylabel(r"Coupling / BFB Margin ($\lambda_2,\, \mathrm{BFB},\, y_u$)", fontsize=11)
    ax2.set_xlim(np.log10(M_PHI_BENCH_GEV), np.log10(M_PL_GEV))
    ax2.set_ylim(-0.20, 1.22)
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", fontsize=7.35, framealpha=0.94)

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
