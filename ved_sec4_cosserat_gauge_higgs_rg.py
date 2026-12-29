#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

from math import factorial
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v11): SECTION 4 COSSERAT GAUGE & HIGGS RG SUITE
# Canonical Consolidated Module: ved_sec4_cosserat_gauge_higgs_rg.py
# Top-Down Spin(16) Cosserat Gauge Splitting, Smooth Sub-M_Z QED Vacuum
# Polarization, Pinch-Technique 5-Flavor EW Matching, Reheating Doublet UV
# Threshold, and Multiple-Point 2HDM+a+DM 3D-Cone Higgs Vacuum Tangency
#
# Synchronized with main_updated_v6_8-v11.tex:
#   - Sec. 2.8-2.9 (Eq. 16) & App. J (Eqs. 156-157): Compact 4D Hurwitz-D_4
#     24-Cell Brillouin-Zone Torus Finiteness (|k_{E,mu} +- k_{E,nu}| <= 2*pi M_P)
#     within Pauli-Villars Sub-Planckian EFT Domain (sqrt(s) << Delta_PV = 0.5 M_P),
#     Smooth 1-Loop + 2-Loop QED & Dispersive Hadronic Running (Delta_alpha_had^(5)
#     ~ 0.0277 -> alpha_OS^-1(M_Z) ~ 128.9, alpha_MSbar^-1(M_Z) ~ 127.9),
#     Pinch-Technique 5-Flavor EW Projection (-23/6, +103/18; Zero m_t Jump),
#     and N_f = 4 -> 5 -> 6 QCD Running
#   - Sec. 4.1 (Eqs. 35-39, Table 1), App. B.4.2 (Eqs. 132-135) & App. I
#     (Eqs. 152-155): Simultaneous Centralizer 107/13 -> 111/9 Spin(16) Cosserat
#     Breaking, Full-Rank 3x3 Condensate-Plaquette Projection (det = 2),
#     2HDM+DM Baseline (52.48, 40.70, 28.02 -> beta_0 = 58.37, c_S/beta_0 = -0.1009,
#     c_Omega/beta_0 = -0.2980; alpha_EM^-1(M_P) ~ 87.42) + Reheating Doublet
#     Phi_{reh,1,2} Threshold above 10^13 GeV (Delta b_{2,Y} = +1/3 -> (52.48, 39.96,
#     27.57), alpha_EM^-1(M_P) ~ 85.93 [85.91 2-dec], beta_0 = 58.74,
#     c_S/beta_0 = -0.1066, c_Omega/beta_0 = -0.2961), U(1)_Y-Z'_chi Kinetic-Mixing
#     Zeros (b/a = 3/2 twist; 0.777-0.778 total), and Frozen Thomson Anchor (137.035999)
#   - Sec. 4.2-4.4 (Eqs. 40-44), Sec. 6.7 & Sec. 9.15: Z_2-Symmetric Cross-Quartic
#     Tangency (Z_6 = Z_7 = 0), Co-Genesis (S_nu, Phi_{reh,1,2}) Threshold Stability
#     (< 1e-7 / < 3e-4), Soft-Z_2 Weak-Basis Rotation (tan(beta) = 1/zeta_u) Solved
#     for Continuous 3D-Cone Tangency across Both Hybrid & Full Type-I 2-Loop y_u
#     Schemes (mu_crit vs. Delta_PV = 0.5 M_P, All-Step 36-Channel S-Matrix Unitarity,
#     BFIS Global-Minimum D > 0, Twisted-Custodial a_0-A^0 Oblique |Delta T| << 4e-4),
#     and Decoupled 1-Loop 2HDM+a Singlet Pseudoscalar (y_5, tilde_lambda_a) RG Audit
# =============================================================================

# --- 1. FUNDAMENTAL SCALE, CUTOFF & PORTAL ANCHORS (SEC. 1.2, TABLE 1 & SEC. 4) ---
M_PL_GEV = 1.220890e19                  # Unreduced Planck cutoff M_P [GeV]
M_BAR_PL_GEV = M_PL_GEV / np.sqrt(8.0 * np.pi)  # Rationalized reduced Planck scale M_bar_P [GeV]
DELTA_PV_GEV = 0.5 * M_PL_GEV           # Sub-Planckian Pauli-Villars EFT cutoff Delta_PV = 0.5 M_P [GeV]
LAMBDA_COMP_GEV = 4.0 * np.pi * 246.22  # Hypothetical DM-decoupling comparison diagnostic 4*pi*v ~ 3.094 TeV

M_PHI_LOWER_GEV = 2140.0                # Lower twisted-custodial 2HDM doublet mass M_Phi [GeV]
M_PHI_GEV = 2150.0                      # Benchmark custodial 2HDM doublet threshold M_Phi [GeV]
M_PHI_UPPER_TC_GEV = 2260.0             # Upper unmixed custodial 2HDM doublet mass M_Phi [GeV]
M_0_DM_GEV = 1002.4                     # Symmetric-phase 8-bridge Dirac DM doublet threshold M_0 [GeV]
M_A_PHYS_GEV = 2070.0                   # Physical light 2HDM+a twist pseudoscalar mass m_a [GeV]
MU_PORTAL_REF_GEV = 2000.0              # Reference matching scale for (y_5, tilde_lambda_a) [GeV]

M_SNU_MIN_GEV = 1.0e6                   # Singlet Dirac-neutrinogenesis scalar S_nu threshold [GeV]
LAM_HS_EFF = -1.2e-3                    # Seesaw-induced S_nu-Higgs effective quartic -2 sum y_alpha^2
M_PHIREH_MIN_GEV = 1.0e12               # Lower orthogonal family-plane Phi_{reh,1,2} threshold [GeV]
M_PHIREH_BENCH_GEV = 1.0e13             # Benchmark orthogonal family-plane Phi_{reh,1,2} threshold [GeV]

M_T_POLE_GEV = 172.7                    # Top-quark pole mass m_t [GeV]
M_H_POLE_OBS = 125.25                   # Observed physical Higgs pole mass M_H [GeV]
M_H_POLE_ERR = 0.17                     # PDG Higgs pole mass uncertainty [GeV]
M_Z_GEV = 91.1876                       # Z^0 pole mass M_Z [GeV]
M_W_GEV = 80.360                        # W^+- pole mass M_W [GeV]
V_EW_GEV = 246.22                       # Electroweak Higgs VEV v [GeV]

M_B_GEV = 4.18                          # Bottom-quark MS-bar threshold m_b [GeV]
M_C_GEV = 1.27                          # Charm-quark MS-bar threshold m_c [GeV]
M_TAU_GEV = 1.77686                     # Tau mass [GeV]
M_MU_GEV = 0.1056583755                 # Muon mass [GeV]
M_E_GEV = 0.00051099895                 # Electron mass [GeV]

# Empirical low-energy gauge anchors (Sec. 1.2, Sec. 4.1, Table 1, App. J)
ALPHA_IR_INV = 137.035999               # Frozen Thomson limit alpha_EM^-1(0) (Eq. 38)
ALPHA_S_MZ = 0.1180                     # Strong coupling alpha_s(M_Z)
SIN2_TW_MZ = 0.23122                    # MS-bar weak mixing angle sin^2(theta_W)(M_Z)
DELTA_ALPHA_HAD_5 = 0.02766             # 5-flavor dispersive hadronic VP at M_Z^2 (~0.0277 in Table 1 / App. J)
ALPHA_EM_MZ_TABLE1_INV = 127.900        # Table 1 MS-bar benchmark (~127.9 -> 87.42 baseline / 85.93 w/ Phi_reh)
ALPHA_EM_MZ_PDG_INV = 127.955           # PDG 5-flavor MS-bar \hat{\alpha}^-1(M_Z) cross-check (-> 87.48 at M_P)

# Effective dispersive 5-flavor quark/vector-meson thresholds anchored to DELTA_ALPHA_HAD_5 at M_Z
_HAD_EFF_MASSES = np.array([0.280, 0.280, 0.500, M_C_GEV, M_B_GEV])
_HAD_NC_Q2 = np.array([3.0 * (4.0 / 9.0), 3.0 * (1.0 / 9.0), 3.0 * (1.0 / 9.0), 3.0 * (4.0 / 9.0), 3.0 * (1.0 / 9.0)])

# Precomputed 0.25-deg theta grid for fast vectorized 3D-cone bracketing prior to continuous Brent refinement
_TH_COARSE = np.linspace(0.0, 0.5 * np.pi, 361)
_C_TH = np.cos(_TH_COARSE)
_S_TH = np.sin(_TH_COARSE)
_C4 = _C_TH**4
_S4 = _S_TH**4
_CS2 = (_C_TH**2) * (_S_TH**2)
_C3S = (_C_TH**3) * _S_TH
_CS3 = _C_TH * (_S_TH**3)


def _fmt_sci_tex(val):
    r"""Formats a positive float in LaTeX scientific notation m.n \times 10^{p}."""
    exp = int(np.floor(np.log10(abs(float(val)))))
    mant = float(val) / (10.0**exp)
    return rf"{mant:.1f}\times 10^{{{exp}}}"


# --- 2. SPIN(16) COSSERAT ALGEBRA & SIMULTANEOUS CENTRALIZER (APP. B.4.2 & SEC. 4.1) ---

def audit_spin16_cosserat_breaking(delta_0=0.225):
    """
    Constructs explicit 16x16 matrices on R^16 = R^4_EW (+) R^4_{A,fam} (+) R^6_Color (+) R^2_{B,fam}
    and verifies:
      1) Simultaneous Centralizer 107 gapped / 13 unbroken split on so(16)
      2) Trace-orthonormal G_SM + U(1)_chi generators and sin^2(theta_W^0) = 3/8
      3) Cosserat kinetic projection matrix M_Coss (kappa_S = (1, 3, 11/5), kappa_Om = (0, 0, 1), det = 2)
      4) U(1)_Y--Z'_chi twist mixing zero at b/a = 3/2 and total mixing zero at b/a ~ 0.777-0.778
    """
    J2 = np.array([[0.0, 1.0], [-1.0, 0.0]])

    # Leading 3-plane U(3)_fam-symmetric traceless strain S^(0) = S_A^(0) (+) S_B^(0)
    S_A0 = np.diag([3.0, 3.0, 3.0, 3.0, -3.0, -3.0, -3.0, -3.0])
    S_B0 = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -3.0, -3.0])
    S0 = np.block([[S_A0, np.zeros((8, 8))], [np.zeros((8, 8)), S_B0]])

    # Sub-leading traceless family spurion delta_S_A (+) delta_S_B (App. B.4.2 Eq. 133)
    dS_A = delta_0 * np.diag([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, -1.0, -2.0])
    dS_B = delta_0 * np.diag([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, -3.0])
    S_full = S0 + np.block([[dS_A, np.zeros((8, 8))], [np.zeros((8, 8)), dS_B]])

    def build_omega0(a_val=1.0, b_val=1.5, c_val=1.0):
        om = np.zeros((16, 16))
        om[0:2, 0:2] = b_val * J2
        om[2:4, 2:4] = -b_val * J2
        om[4:6, 4:6] = c_val * J2
        om[6:8, 6:8] = c_val * J2
        for k in range(3):
            om[8 + 2 * k : 10 + 2 * k, 8 + 2 * k : 10 + 2 * k] = a_val * J2
        om[14:16, 14:16] = c_val * J2
        return om

    Om0 = build_omega0(1.0, 1.5, 1.0)

    # G_SM-singlet inter-block family twist spurion <delta_Omega_AB> on {4..7}_A x {14..15}_B
    dOm_AB = np.zeros((16, 16))
    spur_blk = np.array([[0.11, -0.07], [0.05, 0.13], [-0.09, 0.04], [0.08, -0.12]])
    dOm_AB[4:8, 14:16] = spur_blk
    dOm_AB[14:16, 4:8] = -spur_blk.T

    F_tot = S_full + Om0 + dOm_AB

    # Orthonormal basis of so(16) (dim = 120)
    basis_120 = []
    for p in range(16):
        for q in range(p + 1, 16):
            mat = np.zeros((16, 16))
            mat[p, q] = 1.0 / np.sqrt(2.0)
            mat[q, p] = -1.0 / np.sqrt(2.0)
            basis_120.append(mat)

    comm_mat = np.column_stack([(X @ F_tot - F_tot @ X).ravel() for X in basis_120])
    svals = np.linalg.svd(comm_mat, compute_uv=False)
    n_gapped_coss = int(np.sum(svals > 1.0e-8))
    n_unbroken_coss = 120 - n_gapped_coss

    # Representative Cartan generators on 16_v = 4_EW (+) 6_Color [Lambda^2(4_PS), B-L = +-2/3] (+) 6_fam
    # normalized identically to Tr_16(T_i^2) = 1
    T3C = np.zeros((16, 16), dtype=complex)
    T3C[8:10, 8:10] = 0.5j * J2
    T3C[10:12, 10:12] = -0.5j * J2

    T3L = np.zeros((16, 16), dtype=complex)
    T3L[0:2, 0:2] = 0.5j * J2
    T3L[2:4, 2:4] = 0.5j * J2

    T3R = np.zeros((16, 16), dtype=complex)
    T3R[0:2, 0:2] = 0.5j * J2
    T3R[2:4, 2:4] = -0.5j * J2

    BmL = np.zeros((16, 16), dtype=complex)
    for k in range(3):
        BmL[8 + 2 * k : 10 + 2 * k, 8 + 2 * k : 10 + 2 * k] = (2.0 / 3.0) * 1j * J2

    Y_mat = T3R + 0.5 * BmL
    Q_EM_mat = T3L + Y_mat
    sin2_tw_gut = float(np.real(np.trace(T3L @ T3L)) / np.real(np.trace(Q_EM_mat @ Q_EM_mat)))

    T1_mat = np.sqrt(3.0 / 5.0) * Y_mat
    Q_chi_raw = 4.0 * T3R - 3.0 * BmL
    T_chi = Q_chi_raw / np.sqrt(np.real(np.trace(Q_chi_raw @ Q_chi_raw)))
    orth_Y_chi = float(np.abs(np.trace(T1_mat @ T_chi)))

    # Cosserat strain & twist kinetic weights kappa_i^(S) and kappa_i^(Omega) (Eq. 37)
    kappa_S = np.array([
        float(np.real(np.trace(T3C @ T3C @ S0))),
        float(np.real(np.trace(T3L @ T3L @ S0))),
        float(np.real(np.trace(T1_mat @ T1_mat @ S0))),
    ])
    tr_om_raw = np.array([
        float(np.real(np.trace((-1j * T3C) @ Om0))),
        float(np.real(np.trace((-1j * T3L) @ Om0))),
        float(np.real(np.trace((-1j * T1_mat) @ Om0))),
    ])
    kappa_Om = (tr_om_raw / np.abs(tr_om_raw[2])) ** 2
    M_Coss = np.column_stack([np.ones(3), kappa_S, kappa_Om])
    det_M_Coss = float(np.linalg.det(M_Coss))

    return {
        "n_gapped_coss": n_gapped_coss,
        "n_unbroken_coss": n_unbroken_coss,
        "sin2_tw_gut": sin2_tw_gut,
        "orth_Y_chi": orth_Y_chi,
        "kappa_S": kappa_S,
        "kappa_Om": kappa_Om,
        "M_Coss": M_Coss,
        "det_M_Coss": det_M_Coss,
        "S0": S0,
        "T1_mat": T1_mat,
        "T_chi": T_chi,
        "build_omega0": build_omega0,
    }


# --- 3. SMOOTH SUB-M_Z VACUUM POLARIZATION & TOP-DOWN GAUGE RG (SEC. 2.8, SEC. 4.1, APP. J) ---

def qed_1loop_vac_pol_I(tau):
    """
    Exact smooth 1-loop Euclidean fermion vacuum-polarization integral:
      I(tau) = 6 * int_0^1 dx x(1-x) ln(1 + x(1-x) * tau),   tau = Q^2 / m_f^2 >= 0.
    Vanishes smoothly as tau/5 = Q^2 / (5 m_f^2) for Q << m_f (Appelquist-Carazzone decoupling,
    Eq. 39, zero threshold spikes) and approaches ln(Q^2/m_f^2) - 5/3 for Q >> m_f.
    """
    tau_arr = np.asarray(tau, dtype=float)
    scalar_in = tau_arr.ndim == 0
    tau_1d = np.atleast_1d(np.maximum(tau_arr, 0.0))
    out = np.zeros_like(tau_1d)

    small = tau_1d < 2.0e-2
    ts = tau_1d[small]
    acc = np.zeros_like(ts)
    for k in range(1, 8):
        coeff = ((-1) ** (k - 1)) * (6.0 / k) * (factorial(k + 1) ** 2) / factorial(2 * k + 3)
        acc = acc + coeff * (ts**k)
    out[small] = acc

    reg = ~small
    tr = tau_1d[reg]
    v = np.sqrt(1.0 + 4.0 / tr)
    out[reg] = (v**2 - 8.0 / 3.0) + 0.5 * v * (3.0 - v**2) * np.log((v + 1.0) / (v - 1.0))
    return float(out[0]) if scalar_in else out.reshape(tau_arr.shape)


def evaluate_sub_mz_qed_profiles(mu_grid, alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV):
    """
    Evaluates across [0, M_Z]:
      1) Smooth physical On-Shell effective QED running alpha_EM,OS^-1(Q) using exact
         1-loop + 2-loop QED lepton integrals I(Q^2/m_l^2) plus 5-flavor dispersive hadronic
         vacuum polarization anchored to DELTA_ALPHA_HAD_5 = 0.02766 (~0.0277) at M_Z^2
         (reproducing alpha_EM,OS^-1(M_Z) = 128.932 ~ 128.9 with zero threshold spikes).
      2) Smooth Callan-Symanzik MS-bar QED+W^+- running alpha_EM,MSbar^-1(mu) using smooth
         ln(1 + mu^2/m_f^2) fermion kernels + pure logarithmic W^+- anti-screening (+7/(2*pi) ln(mu/M_W))
         above M_W = 80.36 GeV anchored continuously to alpha_em_mz_msbar_inv at mu = M_Z.
    """
    mu_arr = np.asarray(mu_grid, dtype=float)
    k_lep_2l = 1.0 + 0.75 / (np.pi * ALPHA_IR_INV)

    # 1. On-shell running alpha_EM,OS^-1(Q)
    raw_had_os_mz = sum(
        w * qed_1loop_vac_pol_I((M_Z_GEV / mq) ** 2) for w, mq in zip(_HAD_NC_Q2, _HAD_EFF_MASSES)
    ) / (3.0 * np.pi * ALPHA_IR_INV)
    k_had_os = DELTA_ALPHA_HAD_5 / raw_had_os_mz

    lep_os = np.zeros_like(mu_arr)
    for ml in (M_E_GEV, M_MU_GEV, M_TAU_GEV):
        lep_os = lep_os + qed_1loop_vac_pol_I((mu_arr / ml) ** 2)
    d_alpha_lep_os = k_lep_2l * lep_os / (3.0 * np.pi * ALPHA_IR_INV)

    had_os = np.zeros_like(mu_arr)
    for w, mq in zip(_HAD_NC_Q2, _HAD_EFF_MASSES):
        had_os = had_os + w * qed_1loop_vac_pol_I((mu_arr / mq) ** 2)
    d_alpha_had_os = k_had_os * had_os / (3.0 * np.pi * ALPHA_IR_INV)
    aEM_os = ALPHA_IR_INV * (1.0 - d_alpha_lep_os - d_alpha_had_os)

    # 2. Smooth MS-bar running alpha_EM,MSbar^-1(mu) across [0, M_Z] (pure log W^+- above M_W, no linear kink)
    lep_ms_mz = k_lep_2l * sum(np.log(1.0 + (M_Z_GEV / ml) ** 2) for ml in (M_E_GEV, M_MU_GEV, M_TAU_GEV)) / (3.0 * np.pi)
    w_log_mz = (7.0 / (2.0 * np.pi)) * np.log(M_Z_GEV / M_W_GEV)
    target_had_ms_mz = ALPHA_IR_INV - alpha_em_mz_msbar_inv - lep_ms_mz + w_log_mz
    raw_had_ms_mz = sum(w * np.log(1.0 + (M_Z_GEV / mq) ** 2) for w, mq in zip(_HAD_NC_Q2, _HAD_EFF_MASSES)) / (3.0 * np.pi)
    k_had_ms = target_had_ms_mz / raw_had_ms_mz

    lep_ms = np.zeros_like(mu_arr)
    for ml in (M_E_GEV, M_MU_GEV, M_TAU_GEV):
        lep_ms = lep_ms + np.log(1.0 + (mu_arr / ml) ** 2)
    d_inv_lep_ms = k_lep_2l * lep_ms / (3.0 * np.pi)

    had_ms = np.zeros_like(mu_arr)
    for w, mq in zip(_HAD_NC_Q2, _HAD_EFF_MASSES):
        had_ms = had_ms + w * np.log(1.0 + (mu_arr / mq) ** 2)
    d_inv_had_ms = k_had_ms * had_ms / (3.0 * np.pi)

    w_ms = np.where(
        mu_arr > M_W_GEV,
        (7.0 / (2.0 * np.pi)) * np.log(np.maximum(mu_arr, M_W_GEV) / M_W_GEV),
        0.0,
    )
    aEM_ms = ALPHA_IR_INV - d_inv_lep_ms - d_inv_had_ms + w_ms
    return aEM_os, aEM_ms


def evaluate_gauge_rg_profile(
    mu_grid,
    damped_dm=False,
    with_phireh=False,
    M_phireh_gev=M_PHIREH_BENCH_GEV,
    alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV,
):
    """
    Evaluates piecewise 1-loop inverse couplings (alpha_3^-1, alpha_2^-1, alpha_1^-1,
    alpha_Y^-1, alpha_EM,MSbar^-1, alpha_EM,OS^-1) across [0, M_P] (Table 1 & App. J):
      - Sub-M_Z QED: smooth 1-loop+2-loop lepton & dispersive hadronic VP (zero spikes)
      - QCD (mu >= 2 GeV): N_f = 4 (-25/3) -> N_f = 5 (-23/3) -> N_f = 6 (-7)
      - 5-Flavor EW (M_Z <= mu < m_t): Pinch-Technique (-23/6, +103/18; sum +17/9, zero m_t jump)
      - Above m_t: 1HDM (-7, -19/6, +41/6) -> +Dirac DM (-7, -11/6, +49/6) -> +2HDM (-7, -5/3, +25/3)
      - Optional Phi_{reh,1,2} threshold above M_phireh_gev: Delta b_{2,Y} = +1/3 -> (-7, -4/3, +26/3)
      - Optional hypothetical comparison diagnostic decoupling eta_{A,B} above ~3.1 TeV: (-7, -3, +7)
    """
    a3_mZ = 1.0 / ALPHA_S_MZ
    a2_mZ = alpha_em_mz_msbar_inv * SIN2_TW_MZ
    aY_mZ = alpha_em_mz_msbar_inv * (1.0 - SIN2_TW_MZ)

    b3_4f = -25.0 / 3.0
    b3_5f, b2_5f_pt, bY_5f_pt = -23.0 / 3.0, -23.0 / 6.0, 103.0 / 18.0
    b3_1h, b2_1h, bY_1h = -7.0, -19.0 / 6.0, 41.0 / 6.0
    b3_dm, b2_dm, bY_dm = -7.0, -11.0 / 6.0, 49.0 / 6.0
    b3_uv, b2_uv, bY_uv = -7.0, -5.0 / 3.0, 25.0 / 3.0
    b3_reh, b2_reh, bY_reh = -7.0, -4.0 / 3.0, 26.0 / 3.0
    b3_dmp, b2_dmp, bY_dmp = -7.0, -3.0, 7.0

    def step_inv(a0, mu_a, mu_b, b_val):
        return a0 - (b_val / (2.0 * np.pi)) * np.log(mu_b / mu_a)

    a3_mb = step_inv(a3_mZ, M_Z_GEV, M_B_GEV, b3_5f)
    a3_mt = step_inv(a3_mZ, M_Z_GEV, M_T_POLE_GEV, b3_5f)
    a2_mt = step_inv(a2_mZ, M_Z_GEV, M_T_POLE_GEV, b2_5f_pt)
    aY_mt = step_inv(aY_mZ, M_Z_GEV, M_T_POLE_GEV, bY_5f_pt)

    a3_m0 = step_inv(a3_mt, M_T_POLE_GEV, M_0_DM_GEV, b3_1h)
    a2_m0 = step_inv(a2_mt, M_T_POLE_GEV, M_0_DM_GEV, b2_1h)
    aY_m0 = step_inv(aY_mt, M_T_POLE_GEV, M_0_DM_GEV, bY_1h)

    a3_mp2 = step_inv(a3_m0, M_0_DM_GEV, M_PHI_GEV, b3_dm)
    a2_mp2 = step_inv(a2_m0, M_0_DM_GEV, M_PHI_GEV, b2_dm)
    aY_mp2 = step_inv(aY_m0, M_0_DM_GEV, M_PHI_GEV, bY_dm)

    a3_reh0 = step_inv(a3_mp2, M_PHI_GEV, M_phireh_gev, b3_uv)
    a2_reh0 = step_inv(a2_mp2, M_PHI_GEV, M_phireh_gev, b2_uv)
    aY_reh0 = step_inv(aY_mp2, M_PHI_GEV, M_phireh_gev, bY_uv)

    a3_lc = step_inv(a3_mp2, M_PHI_GEV, LAMBDA_COMP_GEV, b3_uv)
    a2_lc = step_inv(a2_mp2, M_PHI_GEV, LAMBDA_COMP_GEV, b2_uv)
    aY_lc = step_inv(aY_mp2, M_PHI_GEV, LAMBDA_COMP_GEV, bY_uv)

    mu_arr = np.asarray(mu_grid, dtype=float)
    a3_out = np.full_like(mu_arr, np.nan)
    a2_out = np.full_like(mu_arr, np.nan)
    aY_out = np.full_like(mu_arr, np.nan)
    aEM_os_sub, aEM_ms_sub = evaluate_sub_mz_qed_profiles(
        np.minimum(mu_arr, M_Z_GEV), alpha_em_mz_msbar_inv=alpha_em_mz_msbar_inv
    )
    aEM_os_out = np.where(mu_arr <= M_Z_GEV, aEM_os_sub, np.nan)
    aEM_out = np.zeros_like(mu_arr)

    for idx, mu in enumerate(mu_arr):
        if mu < M_Z_GEV:
            aEM_out[idx] = aEM_ms_sub[idx]
            if 2.0 <= mu < M_B_GEV:
                a3_out[idx] = step_inv(a3_mb, M_B_GEV, mu, b3_4f)
            elif mu >= M_B_GEV:
                a3_out[idx] = step_inv(a3_mZ, M_Z_GEV, mu, b3_5f)
        elif mu < M_T_POLE_GEV:
            a3_out[idx] = step_inv(a3_mZ, M_Z_GEV, mu, b3_5f)
            a2_out[idx] = step_inv(a2_mZ, M_Z_GEV, mu, b2_5f_pt)
            aY_out[idx] = step_inv(aY_mZ, M_Z_GEV, mu, bY_5f_pt)
            aEM_out[idx] = a2_out[idx] + aY_out[idx]
        elif mu < M_0_DM_GEV:
            a3_out[idx] = step_inv(a3_mt, M_T_POLE_GEV, mu, b3_1h)
            a2_out[idx] = step_inv(a2_mt, M_T_POLE_GEV, mu, b2_1h)
            aY_out[idx] = step_inv(aY_mt, M_T_POLE_GEV, mu, bY_1h)
            aEM_out[idx] = a2_out[idx] + aY_out[idx]
        elif mu < M_PHI_GEV:
            a3_out[idx] = step_inv(a3_m0, M_0_DM_GEV, mu, b3_dm)
            a2_out[idx] = step_inv(a2_m0, M_0_DM_GEV, mu, b2_dm)
            aY_out[idx] = step_inv(aY_m0, M_0_DM_GEV, mu, bY_dm)
            aEM_out[idx] = a2_out[idx] + aY_out[idx]
        elif damped_dm and (mu >= LAMBDA_COMP_GEV):
            a3_out[idx] = step_inv(a3_lc, LAMBDA_COMP_GEV, mu, b3_dmp)
            a2_out[idx] = step_inv(a2_lc, LAMBDA_COMP_GEV, mu, b2_dmp)
            aY_out[idx] = step_inv(aY_lc, LAMBDA_COMP_GEV, mu, bY_dmp)
            aEM_out[idx] = a2_out[idx] + aY_out[idx]
        elif with_phireh and (mu >= M_phireh_gev):
            a3_out[idx] = step_inv(a3_reh0, M_phireh_gev, mu, b3_reh)
            a2_out[idx] = step_inv(a2_reh0, M_phireh_gev, mu, b2_reh)
            aY_out[idx] = step_inv(aY_reh0, M_phireh_gev, mu, bY_reh)
            aEM_out[idx] = a2_out[idx] + aY_out[idx]
        else:
            a3_out[idx] = step_inv(a3_mp2, M_PHI_GEV, mu, b3_uv)
            a2_out[idx] = step_inv(a2_mp2, M_PHI_GEV, mu, b2_uv)
            aY_out[idx] = step_inv(aY_mp2, M_PHI_GEV, mu, bY_uv)
            aEM_out[idx] = a2_out[idx] + aY_out[idx]

    a1_out = 0.6 * aY_out
    return a3_out, a2_out, a1_out, aY_out, aEM_out, aEM_os_out



# --- 4. MULTIPLE-POINT 3D-CONE HIGGS TANGENCY, 12-PARAM 2HDM & 2HDM+a RGEs (SECS. 4.2-4.4) ---

def sm_initial_couplings_at_mt(
    M_H_pole=M_H_POLE_OBS,
    m_t_pole=M_T_POLE_GEV,
    alpha_s_mZ=ALPHA_S_MZ,
    yt_scheme="qcd4_v68",
):
    """
    MS-bar boundary couplings at mu = m_t = 172.7 GeV (Buttazzo et al. 2013 + 4-loop QCD Delta y_t)
    in convention M_{H,tree}^2 = 2 lambda_H v^2 = Z_1 v^2.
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
    """2-loop Standard Model RGEs supplemented by Dirac DM (eta_{A,B}), H_2, and optional UV thresholds."""
    k1 = 1.0 / (16.0 * (np.pi**2))
    k2 = k1**2
    B3 = -7.0
    B2 = -19.0 / 6.0 + (4.0 / 3.0 if act_dm else 0.0) + (1.0 / 6.0 if act_h2 else 0.0) + delta_b2
    B1 = +41.0 / 10.0 + (4.0 / 5.0 if act_dm else 0.0) + (1.0 / 10.0 if act_h2 else 0.0) + delta_b1

    bg3 = k1 * B3 * (g3**3) + k2 * (g3**3) * (-26.0 * g3**2 + 4.5 * g2**2 + 1.1 * g1**2 - 2.0 * yt**2)
    bg2 = k1 * B2 * (g2**3) + k2 * (g2**3) * (12.0 * g3**2 + (35.0 / 6.0) * g2**2 + 0.9 * g1**2 - 1.5 * yt**2)
    bg1 = k1 * B1 * (g1**3) + k2 * (g1**3) * ((44.0 / 5.0) * g3**2 + 2.7 * g2**2 + (199.0 / 50.0) * g1**2 - 1.7 * yt**2)

    byt_2l = (
        -12.0 * yt**4
        + (yt**2) * ((-12.0) * lam + 36.0 * g3**2 + (225.0 / 16.0) * g2**2 + (393.0 / 80.0) * g1**2)
        + 6.0 * lam**2 - 108.0 * g3**4 - 5.75 * g2**4 + (1187.0 / 600.0) * g1**4
        + 9.0 * (g3**2) * (g2**2) + (19.0 / 15.0) * (g3**2) * (g1**2) - 0.45 * (g2**2) * (g1**2)
    )
    byt = k1 * yt * (4.5 * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - 0.85 * g1**2) + k2 * yt * byt_2l

    gY2 = 0.6 * g1**2
    blam_1l = (
        24.0 * lam**2 - 6.0 * yt**4 + 0.375 * (2.0 * g2**4 + (g2**2 + gY2) ** 2)
        + lam * (12.0 * yt**2 - 9.0 * g2**2 - 3.0 * gY2)
    )
    blam_2l = (
        -312.0 * lam**3 - 3.0 * lam * yt**4 + 30.0 * yt**6
        + (lam**2) * (108.0 * g2**2 + 21.6 * g1**2 - 144.0 * yt**2)
        + lam * (yt**2) * (80.0 * g3**2 + 22.5 * g2**2 + 8.5 * g1**2)
        - (yt**4) * (32.0 * g3**2 + 1.6 * g1**2)
        + lam * ((629.0 / 200.0) * g1**4 + (39.0 / 20.0) * (g2**2) * (g1**2) - (73.0 / 8.0) * g2**4)
        + (305.0 / 16.0) * g2**6 - (289.0 / 80.0) * (g2**4) * (g1**2)
        - (559.0 / 240.0) * (g2**2) * (g1**4) - (379.0 / 400.0) * g1**6
        - (yt**2) * (2.25 * g2**4 - 6.3 * (g2**2) * (g1**2) + 1.71 * g1**4)
    )
    blam = k1 * blam_1l + k2 * blam_2l
    return bg3, bg2, bg1, byt, blam


def evolve_effective_quartic(
    M_H_pole,
    with_dm=False,
    with_h2=False,
    lam_eff=0.0,
    yt_scheme="qcd4_v68",
    act_snu=False,
    M_snu_gev=M_SNU_MIN_GEV,
    act_phireh=False,
    M_phireh_gev=M_PHIREH_BENCH_GEV,
    mu_max_gev=M_PL_GEV,
):
    """Integrates Eq. (44) in the Z_6 -> 0 effective cross-quartic approximation from m_t to mu_max."""
    y0 = list(sm_initial_couplings_at_mt(M_H_pole, yt_scheme=yt_scheme))
    t0, t_end = np.log(M_T_POLE_GEV), np.log(mu_max_gev)

    def rhs(t, y):
        mu = np.exp(t)
        act_d = with_dm and (mu >= M_0_DM_GEV)
        act_h = with_h2 and (mu >= M_PHI_GEV)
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


def general_2hdm_1loop_quartic_betas(g2, g1, y1, y2, Z1, Z2, Z3, Z4, Z5, Z6, Z7):
    """Exact SO(2)_H basis-covariant 1-loop CP-conserving 2HDM quartic beta functions (16*pi^2 * dZ_i/d ln mu)."""
    gY2 = 0.6 * g1**2
    G = 3.0 * g2**2 + gY2
    Ag = 0.75 * (2.0 * g2**4 + (g2**2 + gY2) ** 2)
    Ag3 = 0.75 * (2.0 * g2**4 + (g2**2 - gY2) ** 2)

    bZ1 = (
        12.0 * Z1**2 + 4.0 * Z3**2 + 4.0 * Z3 * Z4 + 2.0 * Z4**2 + 2.0 * Z5**2 + 24.0 * Z6**2
        - 3.0 * G * Z1 + Ag + 12.0 * Z1 * y1**2 + 12.0 * Z6 * y1 * y2 - 12.0 * y1**4
    )
    bZ2 = (
        12.0 * Z2**2 + 4.0 * Z3**2 + 4.0 * Z3 * Z4 + 2.0 * Z4**2 + 2.0 * Z5**2 + 24.0 * Z7**2
        - 3.0 * G * Z2 + Ag + 12.0 * Z2 * y2**2 + 12.0 * Z7 * y1 * y2 - 12.0 * y2**4
    )
    bZ3 = (
        (Z1 + Z2) * (6.0 * Z3 + 2.0 * Z4) + 4.0 * Z3**2 + 2.0 * Z4**2 + 2.0 * Z5**2
        + 4.0 * Z6**2 + 16.0 * Z6 * Z7 + 4.0 * Z7**2 - 3.0 * G * Z3 + Ag3
        + 6.0 * Z3 * (y1**2 + y2**2) + 6.0 * (Z6 + Z7) * y1 * y2 - 12.0 * (y1**2) * (y2**2)
    )
    bZ4 = (
        2.0 * (Z1 + Z2) * Z4 + 8.0 * Z3 * Z4 + 4.0 * Z4**2 + 8.0 * Z5**2
        + 10.0 * Z6**2 + 4.0 * Z6 * Z7 + 10.0 * Z7**2 - 3.0 * G * Z4 + 3.0 * (g2**2) * gY2
        + 6.0 * Z4 * (y1**2 + y2**2) + 6.0 * (Z6 + Z7) * y1 * y2 - 12.0 * (y1**2) * (y2**2)
    )
    bZ5 = (
        (2.0 * (Z1 + Z2) + 8.0 * Z3 + 12.0 * Z4) * Z5 + 10.0 * Z6**2 + 4.0 * Z6 * Z7 + 10.0 * Z7**2
        - 3.0 * G * Z5 + 6.0 * Z5 * (y1**2 + y2**2) + 6.0 * (Z6 + Z7) * y1 * y2 - 12.0 * (y1**2) * (y2**2)
    )
    bZ6 = (
        (12.0 * Z1 + 6.0 * Z3 + 8.0 * Z4 + 10.0 * Z5) * Z6 + (6.0 * Z3 + 4.0 * Z4 + 2.0 * Z5) * Z7
        - 3.0 * G * Z6 + (9.0 * y1**2 + 3.0 * y2**2) * Z6
        + 3.0 * (Z1 + Z3 + Z4 + Z5) * y1 * y2 - 12.0 * (y1**3) * y2
    )
    bZ7 = (
        (12.0 * Z2 + 6.0 * Z3 + 8.0 * Z4 + 10.0 * Z5) * Z7 + (6.0 * Z3 + 4.0 * Z4 + 2.0 * Z5) * Z6
        - 3.0 * G * Z7 + (9.0 * y2**2 + 3.0 * y1**2) * Z7
        + 3.0 * (Z2 + Z3 + Z4 + Z5) * y1 * y2 - 12.0 * y1 * (y2**3)
    )
    return np.array([bZ1, bZ2, bZ3, bZ4, bZ5, bZ6, bZ7])


def weak_z2_to_higgs_basis(zeta_u, Z1_target, L2, L3, L4, L5):
    """
    Maps a softly broken Type-I Z_2-graded weak-basis potential (Lambda_1..Lambda_5, Lambda_6=Lambda_7=0)
    rotated by tan(beta) = 1/zeta_u (Sec. 4.2, Eq. 40) into Higgs-basis quartics (Z1..Z7) matching Z1(M_Phi),
    and evaluates the Barroso-Ferreira-Ivanov-Santos (2013) global EW minimum discriminant D > 0.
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

    panic_D = np.nan
    if L1 > 0.0 and L2 > 0.0 and zeta_u > 0.0:
        tb = 1.0 / zeta_u
        m12_sq = s * c * (M_PHI_GEV**2 + 0.5 * (L4 + L5) * (V_EW_GEV**2))
        m11_sq = m12_sq * tb - 0.5 * (V_EW_GEV**2) * (L1 * (c**2) + L345 * (s**2))
        m22_sq = m12_sq / tb - 0.5 * (V_EW_GEV**2) * (L2 * (s**2) + L345 * (c**2))
        k_quart = (L1 / L2) ** 0.25
        panic_D = float(m12_sq * (m11_sq - (k_quart**2) * m22_sq) * (tb - k_quart))

    return float(L1), np.array([Z1, Z2, Z3, Z4, Z5, Z6, Z7]), panic_D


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

    b_orig = general_2hdm_1loop_quartic_betas(0.65, 0.46, y0[0], y0[1], *Z0)
    b_rot_direct = general_2hdm_1loop_quartic_betas(0.65, 0.46, y_rot[0], y_rot[1], *Z_rot)
    b_rot_mapped = np.linalg.lstsq(B_rot, B_orig @ b_orig, rcond=None)[0]
    return float(np.max(np.abs(b_rot_direct - b_rot_mapped)))


def ginzburg_ivanov_36channel_eigs(Z):
    """Returns all 36 Bose-normalized 2->2 tree-level scalar S-matrix scattering eigenvalues."""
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
            0.5 * Z_test[0] * n1**2 + 0.5 * Z_test[1] * n2**2 + Z_test[2] * n1 * n2
            + Z_test[3] * abs(m12) ** 2 + Z_test[4] * np.real(m12**2)
            + 2.0 * (Z_test[5] * n1 + Z_test[6] * n2) * np.real(m12)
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

    return float(np.max(np.abs(np.sort(np.linalg.eigvalsh(s36)) - np.sort(ginzburg_ivanov_36channel_eigs(Z_test)))))


def check_exact_3d_cone_bfb_and_unitarity(Z_traj, compute_unitarity=True):
    """
    Evaluates across ALL RG steps:
      1) Necessary Deshpande-Ma orthogonal-phase margins (Z3 + sqrt(Z1*Z2), Z3 + Z4 - |Z5| + sqrt(Z1*Z2))
      2) Exact continuous 3D unit-sphere minimum min_{|H1|^2+|H2|^2=1} V_4(theta, rho in [0,1], u=cos(phi) in [-1,1])
         using exact quadratic box minimization over (rho, u) + continuous 1D Brent optimization over theta
         (eliminating discrete angular mesh interpolation dips down to < 1e-13)
      3) Complete all-step 36-channel Ginzburg-Ivanov 2->2 tree-level S-matrix unitarity ceiling (< 8*pi)
    """
    z1, z2, z3, z4, z5, z6, z7 = Z_traj
    sqrt_z1z2 = np.sqrt(np.maximum(z1, 0.0) * np.maximum(z2, 0.0))
    dm_charged = z3 + sqrt_z1z2
    dm_neutral = z3 + z4 - np.abs(z5) + sqrt_z1z2
    bfb_deshpande_ma = float(np.min(np.minimum(dm_charged, dm_neutral)))

    A = 0.5 * z1[:, None] * _C4[None, :] + 0.5 * z2[:, None] * _S4[None, :] + z3[:, None] * _CS2[None, :]
    B0 = 2.0 * (z6[:, None] * _C3S[None, :] + z7[:, None] * _CS3[None, :])

    v_best = A.copy()
    C_pm = (z4 + z5)[:, None] * _CS2[None, :]
    mask_c = C_pm > 1.0e-16
    C_safe = np.where(mask_c, C_pm, 1.0)
    for u_sgn in (-1.0, 1.0):
        B_u = u_sgn * B0
        v_best = np.minimum(v_best, A + B_u + C_pm)
        rs = (-B_u) / (2.0 * C_safe)
        in_r = mask_c & (rs > 0.0) & (rs < 1.0)
        v_best = np.minimum(v_best, np.where(in_r, A - (B_u**2) / (4.0 * C_safe), np.inf))

    Cu = 2.0 * z5[:, None] * _CS2[None, :]
    mask_u = Cu > 1.0e-16
    Cu_safe = np.where(mask_u, Cu, 1.0)
    us = (-B0) / (2.0 * Cu_safe)
    in_u = mask_u & (us > -1.0) & (us < 1.0)
    A_1 = A + (z4 - z5)[:, None] * _CS2[None, :]
    v_best = np.minimum(v_best, np.where(in_u, A_1 - (B0**2) / (4.0 * Cu_safe), np.inf))

    ray_profile = np.min(v_best, axis=1)

    idx_min = int(np.argmin(ray_profile))
    for j in range(max(0, idx_min - 10), min(Z_traj.shape[1], idx_min + 11)):
        zj1, zj2, zj3, zj4, zj5, zj6, zj7 = Z_traj[:, j]
        k_th = int(np.argmin(v_best[j]))
        th_lo = float(_TH_COARSE[max(0, k_th - 2)])
        th_hi = float(_TH_COARSE[min(len(_TH_COARSE) - 1, k_th + 2)])

        def v_of_theta(th):
            c, s = np.cos(th), np.sin(th)
            cs2 = (c**2) * (s**2)
            a_v = 0.5 * zj1 * (c**4) + 0.5 * zj2 * (s**4) + zj3 * cs2
            b0_v = 2.0 * (zj6 * (c**3) * s + zj7 * c * (s**3))
            b_min = a_v
            c_pm = (zj4 + zj5) * cs2
            for usg in (-1.0, 1.0):
                bu = usg * b0_v
                b_min = min(b_min, a_v + bu + c_pm)
                if c_pm > 1.0e-16:
                    r_s = (-bu) / (2.0 * c_pm)
                    if 0.0 < r_s < 1.0:
                        b_min = min(b_min, a_v - (bu**2) / (4.0 * c_pm))
            cu_v = 2.0 * zj5 * cs2
            if cu_v > 1.0e-16:
                u_s = (-b0_v) / (2.0 * cu_v)
                if -1.0 < u_s < 1.0:
                    b_min = min(b_min, a_v + (zj4 - zj5) * cs2 - (b0_v**2) / (4.0 * cu_v))
            return b_min

        res_th = minimize_scalar(v_of_theta, bounds=(th_lo, th_hi), method="bounded", options={"xatol": 1.0e-13})
        ray_profile[j] = min(ray_profile[j], float(res_th.fun))

    max_smat = 0.0
    if compute_unitarity:
        for j in range(Z_traj.shape[1]):
            max_smat = max(max_smat, float(np.max(np.abs(ginzburg_ivanov_36channel_eigs(Z_traj[:, j])))))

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
    M_0_gev=M_0_DM_GEV,
    M_Phi_gev=M_PHI_GEV,
    yukawa_mode="type1_2loop",
    two_loop_z1=True,
    compute_unitarity=True,
):
    """
    Integrates the coupled 12-parameter aligned-2HDM+DM RGEs from M_Phi = 2.15 TeV to M_P,
    matched onto 2-loop SM+DM running across [m_t, M_Phi].
      - yukawa_mode="type1_2loop": full Type-I 2-loop y_u = sqrt(y1^2 + y2^2) running in weak-basis L2(mu)
      - yukawa_mode="hybrid_2loop": 2-loop SM y_1 + 1-loop 2HDM threshold (+9/(32*pi^2) y_1 y_2^2)
      - yukawa_mode="1loop": pure 1-loop Yukawa running above M_Phi
    """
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
        yu = np.sqrt(y1**2 + y2**2)

        if yukawa_mode == "type1_2loop":
            L2_run = (
                Z1 * (s_b**4) + Z2 * (c_b**4) + 2.0 * (Z3 + Z4 + Z5) * (s_b**2) * (c_b**2)
                + 4.0 * s_b * c_b * (Z6 * (s_b**2) + Z7 * (c_b**2))
            )
            bg3, bg2, bg1, byu_2l, _ = sm_2loop_betas(g3, g2, g1, yu, 0.5 * L2_run, act_dm=True, act_h2=True)
            _, _, _, _, blam_sm = sm_2loop_betas(g3, g2, g1, y1, 0.5 * Z1, act_dm=True, act_h2=True)
            by1 = s_b * byu_2l
        elif yukawa_mode == "hybrid_2loop":
            bg3, bg2, bg1, byt_sm, blam_sm = sm_2loop_betas(g3, g2, g1, y1, 0.5 * Z1, act_dm=True, act_h2=True)
            by1 = byt_sm + k1 * 4.5 * y1 * (y2**2)
        elif yukawa_mode == "1loop":
            bg3, bg2, bg1, _, blam_sm = sm_2loop_betas(g3, g2, g1, y1, 0.5 * Z1, act_dm=True, act_h2=True)
            by1 = k1 * y1 * (4.5 * (y1**2 + y2**2) - 8.0 * g3**2 - 2.25 * g2**2 - 0.85 * g1**2)
        else:
            raise ValueError(f"Unknown yukawa_mode: {yukawa_mode}")
        by2 = zeta_u * by1

        bZ_1l = general_2hdm_1loop_quartic_betas(g2, g1, y1, y2, Z1, Z2, Z3, Z4, Z5, Z6, Z7)
        if two_loop_z1:
            bZ1 = 2.0 * blam_sm + k1 * (4.0 * Z3**2 + 4.0 * Z3 * Z4 + 2.0 * Z4**2 + 2.0 * Z5**2 + 24.0 * Z6**2 + 12.0 * Z6 * y1 * y2)
        else:
            bZ1 = k1 * bZ_1l[0]
        return [bg3, bg2, bg1, by1, by2, bZ1] + list(k1 * bZ_1l[1:])

    t_high = np.linspace(np.log(M_Phi_gev), np.log(M_PL_GEV), 2000)
    sol_high = solve_ivp(rhs12, (np.log(M_Phi_gev), np.log(M_PL_GEV)), st0, t_eval=t_high, rtol=1.0e-10, atol=1.0e-12)
    if sol_high.status != 0:
        return {"ok": False, "min_lam1": -99.0, "min_lam2": -99.0, "bfb_ray_min": -99.0}

    Z_traj = sol_high.y[5:12]
    lams_paper = np.vstack([0.5 * Z_traj[0], 0.5 * Z_traj[1], Z_traj[2:]])
    bfb_dm, ray_min, ray_prof, dm_ch, dm_neu, max_smat = check_exact_3d_cone_bfb_and_unitarity(
        Z_traj, compute_unitarity=compute_unitarity
    )

    t_full = np.concatenate([sol_low.t[:-1], sol_high.t])
    lam1_full = np.concatenate([sol_low.y[4, :-1], 0.5 * Z_traj[0]])
    yu_high = np.sqrt(sol_high.y[3] ** 2 + sol_high.y[4] ** 2)
    leff_traj = np.sqrt(
        2.0 * Z_traj[2] ** 2 + 2.0 * Z_traj[2] * Z_traj[3] + Z_traj[3] ** 2 + Z_traj[4] ** 2 + 12.0 * Z_traj[5] ** 2
    )

    idx_crit_1d = int(np.argmin(0.5 * Z_traj[0]))
    idx_cone_crit = int(np.argmin(ray_prof))
    mu_cone_crit = float(np.exp(sol_high.t[idx_cone_crit]))
    return {
        "ok": True,
        "Z1_mphi": float(2.0 * lam_p),
        "Z_traj": Z_traj,
        "idx_crit_1d": idx_crit_1d,
        "mu_crit_1d": float(np.exp(sol_high.t[idx_crit_1d])),
        "idx_cone_crit": idx_cone_crit,
        "mu_cone_crit": mu_cone_crit,
        "sub_delta_pv": bool(mu_cone_crit <= DELTA_PV_GEV),
        "min_lam1": float(0.5 * Z_traj[0, idx_crit_1d]),
        "min_lam2": float(np.min(0.5 * Z_traj[1])),
        "lam1_MP": float(0.5 * Z_traj[0, -1]),
        "yu_MP": float(yu_high[-1]),
        "max_lam_i": float(np.max(np.abs(lams_paper))),
        "max_Z67": float(np.max(np.abs(Z_traj[5:7]))),
        "bfb_deshpande_ma": bfb_dm,
        "bfb_ray_min": ray_min,
        "ray_min_at_1d_crit": float(ray_prof[idx_crit_1d]),
        "dm_charged_at_1d_crit": float(dm_ch[idx_crit_1d]),
        "dm_neutral_at_1d_crit": float(dm_neu[idx_crit_1d]),
        "ray_profile": ray_prof,
        "max_smat": max_smat,
        "lam_eff_rms": float(np.sqrt(np.mean(leff_traj**2))),
        "t_full": t_full,
        "lam1_full": lam1_full,
        "t_high": sol_high.t,
    }


def solve_z2_symmetric_cross_quartic_benchmark(lam2_in=0.080, lam4_in=-0.035, lam5_in=-0.035):
    """Solves exact Z_2-symmetric cross-quartic Multiple-Point tangency (Z_6 = Z_7 === 0, zeta_u = 0)."""
    lam3_tang = brentq(
        lambda l3: evolve_coupled_12param_2hdm(
            0.0, 0.0, lam2_in=lam2_in, lam3_in=l3, lam4_in=lam4_in, lam5_in=lam5_in, lam7_in=0.0,
            compute_unitarity=False,
        )["min_lam1"],
        0.03, 0.35,
    )
    res = evolve_coupled_12param_2hdm(
        0.0, 0.0, lam2_in=lam2_in, lam3_in=lam3_tang, lam4_in=lam4_in, lam5_in=lam5_in, lam7_in=0.0,
        compute_unitarity=True,
    )
    res["lam3_in"] = float(lam3_tang)
    res["lam4_in"] = float(lam4_in)
    res["lam5_in"] = float(lam5_in)
    return res


def exact_custodial_spectrum_and_oblique_T(Z_mphi, M_Phi_gev=M_PHI_GEV, m_a_gev=M_A_PHYS_GEV, sin_theta_a=0.42):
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

    pref_T = ALPHA_EM_MZ_TABLE1_INV / (16.0 * (np.pi**2) * (V_EW_GEV**2))
    delta_T = float(pref_T * (
        c2 * _f_ob(m_hp**2, m_A_phys**2) + s2 * _f_ob(m_hp**2, m_a_gev**2)
        + _f_ob(m_hp**2, m_h0**2) - c2 * _f_ob(m_A_phys**2, m_h0**2) - s2 * _f_ob(m_a_gev**2, m_h0**2)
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
        lambda t, y: sm_2loop_betas(*y, act_dm=(np.exp(t) >= M_0_DM_GEV), act_h2=False),
        (np.log(M_T_POLE_GEV), np.log(mu_ref_gev)),
        list(sm_initial_couplings_at_mt()),
        rtol=1.0e-10, atol=1.0e-12,
    )
    y_ref = list(sol_ref.y[:, -1])
    unitarity_cap = 8.0 * np.pi / 3.0

    def _run_a(y5_0, la_0):
        def rhs_a(t, st):
            g3, g2, g1, yt, lam, y5, la = st
            bg3, bg2, bg1, byt, blam = sm_2loop_betas(g3, g2, g1, yt, lam, act_dm=True, act_h2=(np.exp(t) >= M_PHI_GEV))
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

    sol_ma = solve_ivp(
        lambda t, y: sm_2loop_betas(*y, act_dm=(np.exp(t) >= M_0_DM_GEV), act_h2=False),
        (np.log(M_T_POLE_GEV), np.log(M_A_PHYS_GEV)),
        list(sm_initial_couplings_at_mt()),
        rtol=1.0e-10, atol=1.0e-12,
    )
    ev_pole = lambda t, st: st[5]
    ev_pole.terminal = True
    sol_pole = solve_ivp(
        lambda t, st: list(sm_2loop_betas(*st[:5], act_dm=True, act_h2=(np.exp(t) >= M_PHI_GEV))) + [
            (-2.0 / (16.0 * (np.pi**2))) * (11.0 - (4.5 * st[1]**2 + 0.9 * st[2]**2) * st[5])
        ],
        (np.log(M_A_PHYS_GEV), np.log(M_PL_GEV)),
        list(sol_ma.y[:, -1]) + [1.0 / (1.15**2)],
        events=ev_pole, rtol=1.0e-11, atol=1.0e-13,
    )
    mu_landau_115 = float(np.exp(sol_pole.t_events[0][0]))

    beta_dm = float(np.sqrt(1.0 - 4.0 * (M_0_DM_GEV**2) / (M_A_PHYS_GEV**2)))
    gam_lo = float(4.0 * ((0.40 * np.sqrt(1.0 - 0.42**2)) ** 2) * M_A_PHYS_GEV / (8.0 * np.pi) * beta_dm)
    gam_hi = float(4.0 * ((0.42 * np.sqrt(1.0 - 0.30**2)) ** 2) * M_A_PHYS_GEV / (8.0 * np.pi) * beta_dm)

    return {
        "brackets": brackets,
        "inter_la_min": max(v["la_min"] for v in brackets.values()),
        "inter_la_max": min(v["la_max"] for v in brackets.values()),
        "mu_landau_115": mu_landau_115,
        "gamma_dm_mixed": (gam_lo, gam_hi),
    }



# --- 5. MAIN CONSOLIDATED AUDIT EXECUTION & TWO-PANEL PUBLICATION PLOT ---

def run_sec4_cosserat_gauge_higgs_audit():
    print("=" * 100)
    print("VACUUM ELASTODYNAMICS (v6.8-v11): CONSOLIDATED SPIN(16) COSSERAT GAUGE & HIGGS RG SUITE (SEC. 4)")
    print("=" * 100)

    # --- BLOCK 1: Spin(16) Cosserat Breaking, Baseline & Phi_{reh,1,2} UV Matching ---
    coss = audit_spin16_cosserat_breaking()
    mu_endpoints = np.array([M_B_GEV, M_Z_GEV, M_T_POLE_GEV, M_0_DM_GEV, M_PHI_GEV, M_PL_GEV])
    a3_t1, a2_t1, a1_t1, aY_t1, aEM_t1, aEM_os_t1 = evaluate_gauge_rg_profile(
        mu_endpoints, damped_dm=False, with_phireh=False, alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV
    )
    _, a2_pdg, a1_pdg, aY_pdg, aEM_pdg, _ = evaluate_gauge_rg_profile(
        [M_PL_GEV], damped_dm=False, with_phireh=False, alpha_em_mz_msbar_inv=ALPHA_EM_MZ_PDG_INV
    )
    _, _, _, _, aEM_dmp, _ = evaluate_gauge_rg_profile(
        [M_PL_GEV], damped_dm=True, with_phireh=False, alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV
    )
    a3_reh_pt, a2_reh_pt, a1_reh_pt, aY_reh_pt, aEM_reh_pt, _ = evaluate_gauge_rg_profile(
        [M_PL_GEV], damped_dm=False, with_phireh=True, M_phireh_gev=M_PHIREH_BENCH_GEV,
        alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV,
    )

    a3_MP, a2_MP, a1_MP, aY_MP, aEM_MP = a3_t1[-1], a2_t1[-1], a1_t1[-1], aY_t1[-1], aEM_t1[-1]
    beta_0, c_S, c_Om = np.linalg.solve(coss["M_Coss"], np.array([a3_MP, a2_MP, a1_MP]))
    b0_rnd, cS_rnd, cOm_rnd = np.linalg.solve(coss["M_Coss"], np.array([52.48, 40.70, 28.02]))

    # Reheating doublet Phi_{reh,1,2} shift above M_{Phi_reh} = 10^13 GeV (Delta b_2 = +1/3, Delta b_Y = +1/3)
    dln_reh = np.log(M_PL_GEV / M_PHIREH_BENCH_GEV) / (2.0 * np.pi)
    vec_reh_ref = np.array([52.48, 40.70 - (1.0 / 3.0) * dln_reh, 28.02 - (1.0 / 5.0) * dln_reh])
    vec_reh_2dec = np.round(vec_reh_ref, 2)
    aEM_reh_2dec = float(vec_reh_2dec[1] + (5.0 / 3.0) * vec_reh_2dec[2])
    b0_reh, cS_reh, cOm_reh = np.linalg.solve(coss["M_Coss"], vec_reh_ref)
    assert tuple(vec_reh_2dec) == (52.48, 39.96, 27.57)

    strain_mix = float(np.real(np.trace(coss["T1_mat"] @ coss["T_chi"] @ coss["S0"])))

    def twist_mix_weight(r_ba):
        om = coss["build_omega0"](1.0, r_ba, 1.0)
        tr1 = float(np.real(np.trace((-1j * coss["T1_mat"]) @ om)))
        tr_chi = float(np.real(np.trace((-1j * coss["T_chi"]) @ om)))
        return tr_chi / tr1

    r_zero_t1 = brentq(lambda r: c_S * strain_mix + c_Om * twist_mix_weight(r), 0.1, 1.5)
    r_zero_rnd = brentq(lambda r: cS_rnd * strain_mix + cOm_rnd * twist_mix_weight(r), 0.1, 1.5)

    print("[1. Spin(16) Simultaneous Centralizer & UV Cosserat Plaquette Projection (Sec. 4.1, Table 1, App. B.4.2)]")
    print(
        f"    Simultaneous Centralizer [X, F]=0: {coss['n_gapped_coss']} gapped / {coss['n_unbroken_coss']} unbroken "
        f"(+1 Z'_chi + 3 EW = 111 massive / 9 massless)"
    )
    print(
        f"    GUT Embedding & Killing Orthog.:   sin^2(theta_W^0) = {coss['sin2_tw_gut']:.5f} (3/8) | "
        f"|Tr_16(T_1 T_chi)| = {coss['orth_Y_chi']:.2e}"
    )
    print(
        f"    Cosserat Weights (Eq. 37):         kappa^(S) = ({coss['kappa_S'][0]:.1f}, {coss['kappa_S'][1]:.1f}, "
        f"{coss['kappa_S'][2]:.2f} [11/5]) | kappa^(Om) = (0, 0, 1) | det(M_Coss) = {coss['det_M_Coss']:.6f}"
    )
    print(
        f"    2HDM+DM Baseline M_P (PT 127.90):  (alpha_3^-1, alpha_2^-1, alpha_1^-1) = ({a3_MP:.2f}, {a2_MP:.2f}, {a1_MP:.2f}) "
        f"[2-dec ref: (52.48, 40.70, 28.02)] | alpha_Y^-1 = {aY_MP:.2f} | alpha_EM^-1(M_P) = {aEM_MP:.2f}"
    )
    print(
        f"    PDG 5f Cross-Check (127.955):      (alpha_3^-1, alpha_2^-1, alpha_1^-1) = ({a3_MP:.2f}, {a2_pdg[0]:.2f}, {a1_pdg[0]:.2f}) | "
        f"alpha_EM^-1(M_P) = {aEM_pdg[0]:.2f} (hypothetical >3.1 TeV DM-decoupled diagnostic: {aEM_dmp[0]:.1f})"
    )
    print(
        f"    Baseline UV Cosserat Parameters:   beta_0 = {b0_rnd:.2f}, c_S/beta_0 = {cS_rnd / b0_rnd:.4f}, "
        f"c_Omega/beta_0 = {cOm_rnd / b0_rnd:.4f} (cont. PT: {beta_0:.2f}, {c_S / beta_0:.4f}, {c_Om / beta_0:.4f})"
    )
    aEM_reh_from_8742 = float(87.42 - (2.0 / 3.0) * dln_reh)
    print(
        f"    Phi_reh (10^13 GeV) UV Shift:      ({vec_reh_2dec[0]:.2f}, {vec_reh_2dec[1]:.2f}, {vec_reh_2dec[2]:.2f}), "
        f"alpha_EM^-1(M_P) = {aEM_reh_from_8742:.2f} [cont. PT {aEM_reh_pt[0]:.2f}; {aEM_reh_2dec:.2f} 2-dec] -> "
        f"beta_0 = {b0_reh:.2f}, c_S/beta_0 = {cS_reh / b0_reh:.4f}, c_Omega/beta_0 = {cOm_reh / b0_reh:.4f}"
    )
    print(
        f"    U(1)_Y--Z'_chi Kinetic Mixing:     twist mix at b/a = 3/2 is {twist_mix_weight(1.5):.2e} | "
        f"total strain+twist vanishes at b/a = {r_zero_t1:.3f}-{r_zero_rnd:.3f} (Paper: 0.777-0.778)"
    )
    print("-" * 100)

    # --- BLOCK 2: Smooth Sub-M_Z VP, Pinch-Technique Threshold Continuity & BZ/PV EFT Domain ---
    _, _, _, _, aEM_mt_chk, _ = evaluate_gauge_rg_profile(
        [M_T_POLE_GEV - 1.0e-9, M_T_POLE_GEV + 1.0e-9], alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV
    )
    mt_jump = float(abs(aEM_mt_chk[1] - aEM_mt_chk[0]))
    assert mt_jump < 1.0e-11, f"Discontinuity at m_t: {mt_jump}"

    a3_2gev = evaluate_gauge_rg_profile([2.0], alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV)[0][0]
    dec_mu = (M_E_GEV / M_MU_GEV) ** 2
    dec_tau = (M_E_GEV / M_TAU_GEV) ** 2

    print("[2. Smooth Sub-M_Z QED VP, Pinch-Technique EW Matching & Sub-Planckian BZ/PV EFT Domain (Sec. 2.8, App. I-J)]")
    print(
        f"    Smooth On-Shell & MS-bar Recovery: alpha_EM^-1(0) = {ALPHA_IR_INV:.6f} -> alpha_OS^-1(M_Z) = {aEM_os_t1[1]:.3f} "
        f"(Paper: ~128.9 at Delta_alpha_had^(5) = {DELTA_ALPHA_HAD_5:.4f}) | alpha_MSbar^-1(M_Z) = {aEM_t1[1]:.2f}"
    )
    print(
        f"    Pinch-Technique 5f Continuity:     b2^(5f,PT) = -23/6, bY^(5f,PT) = +103/18 (sum = +17/9) -> "
        f"|Delta alpha_EM^-1(m_t)| = {mt_jump:.2e} | N_f=4 alpha_s(2 GeV) = {1.0 / a3_2gev:.4f}"
    )
    print(
        f"    Heavy-Lepton IR Decoupling:        (m_e/m_mu)^2 = {dec_mu:.2e} | (m_e/m_tau)^2 = {dec_tau:.2e} (Eq. 39)"
    )
    print(
        f"    Compact 24-Cell BZ & PV EFT Cutoff: Delta_PV = 0.5 M_P = {DELTA_PV_GEV:.2e} GeV | "
        f"M_bar_P = {M_BAR_PL_GEV:.3e} GeV | b_3 = -7 < 0, b_2 = -5/3 (-4/3 w/ Phi_reh) < 0, zero Landau poles <= M_P"
    )
    print("-" * 100)

    # --- BLOCK 3: Multiple-Point 2HDM+DM 3D-Cone Vacuum Tangency & Co-Genesis Stability (Secs. 4.2-4.4) ---
    so2_res = verify_so2_higgs_basis_covariance()
    smat36_res = verify_smatrix_36channel_completeness()
    assert so2_res < 1.0e-13 and smat36_res < 1.0e-13

    min_lam_sm, _, _, sol_sm_125 = evolve_effective_quartic(M_H_POLE_OBS, False, False, 0.0)
    _iz = int(np.where(sol_sm_125.y[4] < 0.0)[0][0])
    _tz = sol_sm_125.t[_iz - 1] - sol_sm_125.y[4, _iz - 1] * (sol_sm_125.t[_iz] - sol_sm_125.t[_iz - 1]) / (sol_sm_125.y[4, _iz] - sol_sm_125.y[4, _iz - 1])
    mu_instab_sm = float(np.exp(_tz))
    mh_sm_tang = brentq(lambda mh: evolve_effective_quartic(mh, False, False, 0.0)[0], 127.0, 130.0)

    mh_dm_only_tang = brentq(lambda mh: evolve_effective_quartic(mh, True, False, 0.0)[0], 125.0, 128.0)
    mh_ved_gauge_tang = brentq(lambda mh: evolve_effective_quartic(mh, True, True, 0.0)[0], 125.0, 128.0)
    _, _, _, sol_ved_gauge = evolve_effective_quartic(mh_ved_gauge_tang, True, True, 0.0)

    le_12525 = brentq(lambda le: evolve_effective_quartic(125.25, True, True, le)[0], 0.02, 0.30)
    le_12508 = brentq(lambda le: evolve_effective_quartic(125.25 - M_H_POLE_ERR, True, True, le)[0], 0.02, 0.30)
    le_12542 = brentq(lambda le: evolve_effective_quartic(125.25 + M_H_POLE_ERR, True, True, le)[0], 0.02, 0.30)
    min_base_pv = evolve_effective_quartic(125.25, True, True, le_12525, mu_max_gev=DELTA_PV_GEV)[0]
    dlam_snu = abs(evolve_effective_quartic(125.25, True, True, le_12525, act_snu=True, mu_max_gev=DELTA_PV_GEV)[0] - min_base_pv)
    dlam_reh = max(
        abs(evolve_effective_quartic(125.25, True, True, le_12525, act_snu=True, act_phireh=True, M_phireh_gev=M_PHIREH_BENCH_GEV, mu_max_gev=DELTA_PV_GEV)[0] - min_base_pv),
        abs(evolve_effective_quartic(125.25, True, True, le_12525, act_snu=True, act_phireh=True, M_phireh_gev=M_PHIREH_MIN_GEV, mu_max_gev=DELTA_PV_GEV)[0] - min_base_pv),
    )
    assert dlam_snu < 1.0e-7 and dlam_reh < 3.0e-4

    # Regime 1: Z_2-Symmetric Custodial Cross-Quartic Benchmark (Z_6 = Z_7 === 0)
    r_z2 = solve_z2_symmetric_cross_quartic_benchmark(lam2_in=0.080, lam4_in=-0.035, lam5_in=-0.035)
    Z1_mphi = r_z2["Z1_mphi"]

    # Regime 2: Soft-Z_2 Portal-Window 3D-Cone Tangency across Paired Hybrid & Type-I 2-Loop Schemes
    def solve_soft_z2(zu, L3_v, L4_v, L5_v, b_lo, b_hi, yukawa_mode="hybrid_2loop", two_loop_z1=True):
        def _obj(l2):
            _, Zv, _ = weak_z2_to_higgs_basis(zu, Z1_mphi, l2, L3_v, L4_v, L5_v)
            return evolve_coupled_12param_2hdm(
                zu, lam6_in=Zv[5], lam2_in=0.5 * Zv[1], lam3_in=Zv[2], lam4_in=Zv[3], lam5_in=Zv[4], lam7_in=Zv[6],
                yukawa_mode=yukawa_mode, two_loop_z1=two_loop_z1, compute_unitarity=False,
            )["bfb_ray_min"]

        l2_star = brentq(_obj, b_lo, b_hi)
        L1_v, Zv, panic_D = weak_z2_to_higgs_basis(zu, Z1_mphi, l2_star, L3_v, L4_v, L5_v)
        out = evolve_coupled_12param_2hdm(
            zu, lam6_in=Zv[5], lam2_in=0.5 * Zv[1], lam3_in=Zv[2], lam4_in=Zv[3], lam5_in=Zv[4], lam7_in=Zv[6],
            yukawa_mode=yukawa_mode, two_loop_z1=two_loop_z1, compute_unitarity=True,
        )
        out["L1_weak"] = L1_v
        out["L2_weak"] = float(l2_star)
        out["Z6_higgs"] = float(Zv[5])
        out["panic_D"] = panic_D
        out["spec"] = exact_custodial_spectrum_and_oblique_T(Zv)
        return out

    rh_50 = solve_soft_z2(0.50, 0.230, -0.146, -0.146, 0.280, 0.296, "hybrid_2loop")
    rh_70 = solve_soft_z2(0.70, 0.240, -0.172, -0.172, 0.435, 0.468, "hybrid_2loop")
    rh_72 = solve_soft_z2(0.72, 0.240, -0.175, -0.175, 0.445, 0.488, "hybrid_2loop")
    rh_75 = solve_soft_z2(0.75, 0.240, -0.180, -0.180, 0.480, 0.515, "hybrid_2loop")
    rh_75_slab = solve_soft_z2(0.75, 0.240, -0.176, -0.176, 0.480, 0.515, "hybrid_2loop")

    rt_50 = solve_soft_z2(0.50, 0.230, -0.146, -0.146, 0.280, 0.300, "type1_2loop")
    rt_70 = solve_soft_z2(0.70, 0.240, -0.172, -0.172, 0.435, 0.468, "type1_2loop")
    rt_72 = solve_soft_z2(0.72, 0.240, -0.175, -0.175, 0.445, 0.488, "type1_2loop")
    rt_75 = solve_soft_z2(0.75, 0.240, -0.180, -0.180, 0.480, 0.520, "type1_2loop")

    rt_75_1ly = evolve_coupled_12param_2hdm(0.75, -0.150, lam2_in=0.15, lam3_in=0.14, yukawa_mode="1loop", compute_unitarity=False)
    Zv_h70 = rh_70["Z_traj"][:, 0]
    rh_70_p1l = evolve_coupled_12param_2hdm(
        0.70, lam6_in=Zv_h70[5], lam2_in=0.5 * Zv_h70[1], lam3_in=Zv_h70[2], lam4_in=Zv_h70[3],
        lam5_in=Zv_h70[4], lam7_in=Zv_h70[6], yukawa_mode="hybrid_2loop", two_loop_z1=False, compute_unitarity=False,
    )
    max_hyb_z_drift = float(np.max(np.abs(rh_70["Z_traj"] - rh_70_p1l["Z_traj"])))

    all_soft = (rh_50, rh_70, rh_72, rh_75, rh_75_slab, rt_50, rt_70, rt_72, rt_75)
    for rc_item in all_soft:
        assert 0 < rc_item["idx_cone_crit"] < 1999
        assert rc_item["bfb_ray_min"] >= -1.0e-10
        assert rc_item["panic_D"] > 0.0
    assert all(x["sub_delta_pv"] for x in (rh_50, rh_70, rh_72, rt_50, rt_70, rt_72)) and (not rh_75_slab["sub_delta_pv"])

    r_z1_low = evolve_coupled_12param_2hdm(1.00, 0.20, lam2_in=0.10, lam3_in=0.14, yukawa_mode="1loop", compute_unitarity=False)
    r_z1_high = evolve_coupled_12param_2hdm(1.00, 0.20, lam2_in=0.22, lam3_in=0.14, yukawa_mode="1loop", compute_unitarity=False)

    sp_lo = exact_custodial_spectrum_and_oblique_T(rh_50["Z_traj"][:, 0], M_Phi_gev=M_PHI_LOWER_GEV, sin_theta_a=0.30)
    sp_hi = exact_custodial_spectrum_and_oblique_T(rt_70["Z_traj"][:, 0], M_Phi_gev=M_PHI_UPPER_TC_GEV, sin_theta_a=0.42)
    max_dT = max(
        abs(exact_custodial_spectrum_and_oblique_T(x["Z_traj"][:, 0], M_Phi_gev=mp, sin_theta_a=sa)["delta_T"])
        for x in all_soft
        for mp in (M_PHI_LOWER_GEV, M_PHI_GEV, M_PHI_UPPER_TC_GEV)
        for sa in (0.30, 0.42)
    )
    assert max_dT < 4.0e-4

    z6_vals = [x["Z6_higgs"] for x in all_soft]
    cba_vals = [x["spec"]["cos_ba"] for x in all_soft]
    dM_hyb = max(x["spec"]["split_H0_Hp"] for x in (rh_50, rh_70, rh_72, rh_75, rh_75_slab))
    dM_t1 = max(x["spec"]["split_H0_Hp"] for x in (rt_50, rt_70, rt_72, rt_75))
    smat_hyb = max(x["max_smat"] for x in (rh_50, rh_70, rh_72, rh_75, rh_75_slab))
    smat_t1 = max(x["max_smat"] for x in (rt_50, rt_70, rt_72, rt_75))

    print("[3. Multiple-Point 2HDM+DM 3D-Cone Vacuum Tangency & Custodial Gates (Secs. 4.2, 4.4 & 9.15)]")
    print(
        f"    Algebraic Self-Tests:              SO(2)_H residual = {so2_res:.2e} | 36-ch S-matrix = {smat36_res:.2e} | "
        f"2L/1L max|dZ| = {max_hyb_z_drift:.4f}"
    )
    print(
        f"    Pure 2-Loop SM & Gauge-Only:       SM crosses 0 at {mu_instab_sm:.2e} GeV (min = {min_lam_sm:.4f}; tangency = {mh_sm_tang:.2f} GeV) | "
        f"eta_A,B+H_2 = {mh_ved_gauge_tang:.2f} GeV (eta_A,B alone = {mh_dm_only_tang:.2f} GeV)"
    )
    print(
        f"    Co-Genesis Threshold Stability:    S_nu (10^6 GeV) |Delta lam_H| = {dlam_snu:.2e} < 1e-7 | "
        f"S_nu + Phi_reh (10^12-10^13 GeV) |Delta lam_H| <= {dlam_reh:.2e} < 3e-4"
    )
    print(
        f"    Z_2-Sym Custodial Benchmark:       (Z_3,Z_4,Z_5) = ({r_z2['lam3_in']:.4f}, {r_z2['lam4_in']:+.3f}, {r_z2['lam5_in']:+.3f}), "
        f"Z_6=Z_7=0 | <lam_eff> = {r_z2['lam_eff_rms']:.3f} (const: {le_12542:.3f}-{le_12508:.3f}, central {le_12525:.3f}) | "
        f"mu_crit = {r_z2['mu_crit_1d']:.2e} GeV | lam_H(M_P) = {r_z2['lam1_MP']:+.4f} | DM = ({r_z2['dm_charged_at_1d_crit']:+.3f}, {r_z2['dm_neutral_at_1d_crit']:+.3f})"
    )
    print(
        f"    Soft-Z_2 Hybrid 3D Tangency:       zeta_u=(0.50,0.70,0.72,0.75) -> Z_6=({rh_50['Z6_higgs']:+.3f},{rh_70['Z6_higgs']:+.3f},{rh_72['Z6_higgs']:+.3f},{rh_75['Z6_higgs']:+.3f}..{rh_75_slab['Z6_higgs']:+.3f}) | "
        f"mu_crit=({rh_50['mu_cone_crit']:.2e},{rh_70['mu_cone_crit']:.2e},{rh_72['mu_cone_crit']:.2e},{rh_75['mu_cone_crit']:.2e}..{rh_75_slab['mu_cone_crit']:.2e}) GeV"
    )
    print(
        f"    Soft-Z_2 Type-I 2L 3D Tangency:    zeta_u=(0.50,0.70,0.72,0.75) -> Z_6=({rt_50['Z6_higgs']:+.3f},{rt_70['Z6_higgs']:+.3f},{rt_72['Z6_higgs']:+.3f},{rt_75['Z6_higgs']:+.3f}) | "
        f"mu_crit=({rt_50['mu_cone_crit']:.2e},{rt_70['mu_cone_crit']:.2e},{rt_72['mu_cone_crit']:.2e},{rt_75['mu_cone_crit']:.2e}) GeV | min(D_BFIS) = {min(x['panic_D'] for x in all_soft):+.2e} > 0"
    )
    print(
        f"    Perturbativity & 36-Ch Unitarity:  y_u(M_P) = {rh_50['yu_MP']:.2f}-{rt_75_1ly['yu_MP']:.2f} (2L: {rh_50['yu_MP']:.2f}-{rt_75['yu_MP']:.2f}) | "
        f"max|lam_i| = {min(x['max_lam_i'] for x in all_soft):.2f}-{max(x['max_lam_i'] for x in all_soft):.2f} | max|Lambda_36ch| = {smat_t1:.2f} (Type-I) / {smat_hyb:.2f} (Hybrid) << 8*pi"
    )
    print(
        f"    Twisted-Custodial & a_0-A^0 Gate:  Z_6 in [{min(z6_vals):+.3f},{max(z6_vals):+.3f}] | |cos(b-a)| in [{min(cba_vals):.2e},{max(cba_vals):.2e}] | "
        f"max|M_H0-M_H+| = {dM_hyb:.2f}/{dM_t1:.2f} GeV | m_a0 in [{sp_lo['m_a0_bare']/1e3:.2f},{sp_hi['m_a0_bare']/1e3:.2f}] TeV, "
        f"m_A in [{sp_lo['m_A_phys']/1e3:.2f},{sp_hi['m_A_phys']/1e3:.2f}] TeV, max|Delta T| = {max_dT:.2e} << 4e-4 | zeta_u=1 fails ({r_z1_low['min_lam2']:+.3f} / ok={r_z1_high['ok']})"
    )
    print("-" * 100)

    # --- BLOCK 4: Decoupled 1-Loop 2HDM+a Singlet Twist-Pseudoscalar RG Audit (Sec. 4.4 & Sec. 6.7) ---
    ra = audit_2hdm_plus_a_singlet_rg()
    b042 = ra["brackets"][0.42]
    _inw = lambda lo, hi: (
        round(float(np.ceil(lo * 1000.0 - 1.0e-12) / 1000.0), 3),
        round(float(np.floor(hi * 1000.0 + 1.0e-12) / 1000.0), 3),
    )
    la_all_lo, la_all_hi = _inw(ra["inter_la_min"], ra["inter_la_max"])
    la_042_lo, la_042_hi = _inw(b042["la_min"], b042["la_max"])
    assert (la_all_lo, la_all_hi) == (0.133, 0.179) and (la_042_lo, la_042_hi) == (0.112, 0.181)

    print("[4. Planck-Perturbative 2HDM+a Singlet Pseudoscalar RG Audit (lambda_{P1,2} = 0, N_D = 4 Dirac DM)]")
    print(
        f"    All-Window Positivity/Unitarity:   y_5(2 TeV) in [0.38, 0.44] -> tilde_lambda_a(2 TeV) in [{la_all_lo:.3f}, {la_all_hi:.3f}] "
        f"(raw [{ra['inter_la_min']:.4f}, {ra['inter_la_max']:.4f}]; Paper: [0.133, 0.179])"
    )
    print(
        f"    Benchmark y_5(2 TeV) = 0.42:       tilde_lambda_a(2 TeV) in [{la_042_lo:.3f}, {la_042_hi:.3f}] "
        f"(raw [{b042['la_min']:.4f}, {b042['la_max']:.4f}]) | y_5(M_P) = {b042['y5_MP']:.3f} < sqrt(4*pi) (Paper: [0.112, 0.181], ~0.43)"
    )
    print(
        f"    Resonance Width & O(1) Pole Gate:  Gamma(a -> DM DMbar; m_a = 2.07 TeV) = {ra['gamma_dm_mixed'][0]:.1f}-{ra['gamma_dm_mixed'][1]:.1f} GeV | "
        f"y_5 = 1.15 Landau pole at {ra['mu_landau_115']:.2e} GeV"
    )
    print("=" * 100)

    # --- 6. TWO-PANEL PUBLICATION FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.7))

    # Panel (a): Top-Down Spin(16) Cosserat Gauge RG Evolution (Baseline + Phi_{reh,1,2} UV Shift)
    mu_plot = np.logspace(-4.0, np.log10(M_PL_GEV), 1800)
    a3_p, a2_p, a1_p, _, aEM_p, aEM_os_p = evaluate_gauge_rg_profile(
        mu_plot, damped_dm=False, with_phireh=False, alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV
    )
    _, _, _, _, aEM_reh_p, _ = evaluate_gauge_rg_profile(
        mu_plot, damped_dm=False, with_phireh=True, M_phireh_gev=M_PHIREH_BENCH_GEV,
        alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV,
    )

    mask_os = ~np.isnan(aEM_os_p)
    ax1.plot(np.log10(mu_plot[mask_os]), aEM_os_p[mask_os], color="slateblue", ls=":", lw=1.9,
             label=r"On-Shell $\alpha_{\mathrm{EM,OS}}^{-1}(Q)$ ($137.036 \to 128.93$ at $M_Z$)")
    ax1.plot(np.log10(mu_plot), aEM_p, color="navy", lw=2.3,
             label=rf"PT/$\overline{{\mathrm{{MS}}}}$ $\alpha_{{\mathrm{{EM}}}}^{{-1}}(\mu)$ ($137.036 \to M_P\ {aEM_MP:.2f}$)")
    ax1.plot(np.log10(mu_plot[mu_plot >= M_PHIREH_BENCH_GEV]), aEM_reh_p[mu_plot >= M_PHIREH_BENCH_GEV],
             color="royalblue", ls="--", lw=1.9,
             label=rf"With $\Phi_{{\mathrm{{reh}},1,2}}$ ($\mu \geq 10^{{13}}\ \mathrm{{GeV}} \to {aEM_reh_from_8742:.2f}$)")
    ax1.plot(np.log10(mu_plot[~np.isnan(a3_p)]), a3_p[~np.isnan(a3_p)], color="crimson", lw=2.1,
             label=rf"$\alpha_3^{{-1}}(\mu)$ ($SU(3)_C$: $8.47 \to {a3_MP:.2f}$)")
    ax1.plot(np.log10(mu_plot[~np.isnan(a2_p)]), a2_p[~np.isnan(a2_p)], color="darkgreen", lw=2.1,
             label=rf"$\alpha_2^{{-1}}(\mu)$ ($SU(2)_L$: $29.57 \to {a2_MP:.2f}$)")
    ax1.plot(np.log10(mu_plot[~np.isnan(a1_p)]), a1_p[~np.isnan(a1_p)], color="darkorange", lw=2.1,
             label=rf"$\alpha_1^{{-1}}(\mu) = \frac{{3}}{{5}}\alpha_Y^{{-1}}$ ($U(1)_1$: $59.00 \to {a1_MP:.2f}$)")

    for m_th, col_th in [
        (M_B_GEV, "indianred"),
        (M_Z_GEV, "slategray"),
        (M_0_DM_GEV, "purple"),
        (M_PHI_GEV, "teal"),
        (M_PHIREH_BENCH_GEV, "royalblue"),
    ]:
        ax1.axvline(np.log10(m_th), color=col_th, ls=":", lw=1.1, alpha=0.70)
    ax1.axvline(np.log10(DELTA_PV_GEV), color="dimgray", ls="--", lw=1.1, alpha=0.72,
                label=r"Pauli-Villars Cutoff $\Delta_{\mathrm{PV}} = 0.5\,M_P$")

    ax1.set_title(r"(a) Top-Down $\mathrm{Spin}(16)$ Cosserat Gauge RG Flow", fontsize=11.3, fontweight="bold")
    ax1.set_xlabel(r"Renormalization / Momentum Scale $\log_{10}(\mu / \mathrm{GeV})$", fontsize=10.8)
    ax1.set_ylabel(r"Inverse Gauge Coupling $\alpha_i^{-1}(\mu)$", fontsize=10.8)
    ax1.set_xlim(-4.0, np.log10(M_PL_GEV) + 0.3)
    ax1.set_ylim(0.0, 146.0)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper right", fontsize=7.3, framealpha=0.94)

    # Panel (b): Multiple-Point 2HDM+a+DM 3D-Cone Higgs Vacuum Tangency (Sec. 4.4)
    mu50_tex = _fmt_sci_tex(rh_50["mu_cone_crit"])
    mu70_tex = _fmt_sci_tex(rh_70["mu_cone_crit"])

    ax2.axhline(0.0, color="black", lw=1.2, ls="-", alpha=0.75)
    ax2.axhspan(-0.02, 0.0, color="#fdeaea", alpha=0.55, label=r"Instability Region ($\lambda_H, \min V_4 < 0$)")

    ax2.plot(sol_sm_125.t / np.log(10.0), sol_sm_125.y[4], color="crimson", ls="--", lw=2.1,
             label=rf"Pure 2-Loop SM ($M_H = 125.25\ \mathrm{{GeV}}$, $\min\lambda = {min_lam_sm:.4f}$)")
    ax2.plot(sol_ved_gauge.t / np.log(10.0), sol_ved_gauge.y[4], color="darkorange", ls="-.", lw=1.75,
             label=rf"VED Gauge-Only $\eta_{{A,B}}+H_2$ ($M_H = {mh_ved_gauge_tang:.2f}\ \mathrm{{GeV}}$)")
    ax2.plot(r_z2["t_full"] / np.log(10.0), r_z2["lam1_full"], color="darkgreen", lw=2.3,
             label=rf"$\mathbb{{Z}}_2$-Sym $\lambda_H(\mu)$ ($Z_{{6,7}}=0$, $\langle\lambda_{{\mathrm{{eff}}}}\rangle = {r_z2['lam_eff_rms']:.3f}$)")
    ax2.plot(r_z2["t_high"] / np.log(10.0), r_z2["ray_profile"], color="limegreen", ls=":", lw=2.3,
             label=r"$\mathbb{Z}_2$-Sym Exact 3D Cone $\min_{\theta,\rho,\phi} V_4(\mu) \geq 0$")
    ax2.plot(rh_50["t_high"] / np.log(10.0), rh_50["ray_profile"], color="steelblue", ls="-.", lw=1.95,
             label=rf"Soft-$\mathbb{{Z}}_2$ 3D Cone $\min V_4 \geq 0$ ($\zeta_u = 0.50$, $\mu_{{\mathrm{{crit}}}} \approx {mu50_tex}\ \mathrm{{GeV}}$)")
    ax2.plot(rh_70["t_high"] / np.log(10.0), rh_70["ray_profile"], color="navy", lw=2.2,
             label=rf"Soft-$\mathbb{{Z}}_2$ 3D Cone $\min V_4 \geq 0$ ($\zeta_u = 0.70$, $\mu_{{\mathrm{{crit}}}} \approx {mu70_tex}\ \mathrm{{GeV}}$)")

    ax2.axvline(np.log10(M_0_DM_GEV), color="purple", ls=":", lw=1.15, alpha=0.72)
    ax2.axvline(np.log10(M_PHI_GEV), color="teal", ls=":", lw=1.15, alpha=0.72)
    ax2.axvline(np.log10(DELTA_PV_GEV), color="dimgray", ls="--", lw=1.1, alpha=0.72,
                label=r"Pauli-Villars Cutoff $\Delta_{\mathrm{PV}} = 0.5\,M_P$")

    ax2.set_title(r"(b) Multiple-Point 2HDM+$a$+DM 3D-Cone Tangency ($M_H = 125.25\ \mathrm{GeV}$)", fontsize=11.3, fontweight="bold")
    ax2.set_xlabel(r"Renormalization Scale $\log_{10}(\mu / \mathrm{GeV})$", fontsize=10.8)
    ax2.set_ylabel(r"Quartic Coupling / 3D Cone Minimum ($\lambda_H,\, \min V_4$)", fontsize=10.8)
    ax2.set_xlim(np.log10(M_T_POLE_GEV), np.log10(M_PL_GEV))
    ax2.set_ylim(-0.018, 0.135)
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", fontsize=7.2, framealpha=0.94)

    plt.tight_layout()
    for fname in (
        "Figure_Sec4_Cosserat_Gauge_Higgs_RG.png",
        "Figure_Sec4_Cosserat_Gauge_Higgs_RG.pdf",
    ):
        plt.savefig(fname, dpi=300, bbox_inches="tight")
    print(
        "Saved publication figures to 'Figure_Sec4_Cosserat_Gauge_Higgs_RG.png' "
        "and 'Figure_Sec4_Cosserat_Gauge_Higgs_RG.pdf'."
    )
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_sec4_cosserat_gauge_higgs_audit()
