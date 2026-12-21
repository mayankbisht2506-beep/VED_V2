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
from scipy.optimize import brentq, minimize_scalar, root

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.3): SECTION 4 COSSERAT GAUGE & HIGGS RG SUITE
# Canonical Consolidated Module: ved_sec4_cosserat_gauge_higgs_rg_v6_3.py
# Top-Down Spin(16) Cosserat Gauge Splitting, Smooth Sub-M_Z QED Vacuum
# Polarization, Pinch-Technique 5-Flavor EW Matching, Abelian UV Turnaround,
# and Multiple-Point 2HDM+DM 3D-Cone Higgs Vacuum Tangency
#
# Synchronized with main_updated_consolidated_update-v6_3.tex:
#   - Sec. 2.5 (Eqs. 16-17) & App. J (Eqs. 164-169): Smooth 1-Loop + 2-Loop QED
#     & Dispersive Hadronic Running (Zero Threshold Spikes), Pinch-Technique
#     5-Flavor EW Projection (-23/6, +103/18; Zero m_t Step Discontinuity),
#     N_f = 4 -> 5 -> 6 QCD Running, Self-Consistent Q_turn, and Nyquist Domain
#   - Sec. 4.1 (Eqs. 40-44, Table 1), App. B.4.2 & App. I (Eqs. 160-163):
#     Simultaneous Centralizer 107/13 -> 111/9 Spin(16) Cosserat Breaking,
#     Full-Rank 3x3 Condensate-Plaquette Projection (det = 2), U(1)_Y-Z'_chi
#     Kinetic-Mixing Cancellation, and Frozen Thomson Skeleton (137.035999)
#   - Sec. 4.2-4.4 (Eqs. 45-49): Z_2-Symmetric Cross-Quartic Tangency (Z_6=Z_7=0)
#     & Soft-Z_2 Weak-Basis Rotation (tan(beta) = 1/zeta_u) Solved for Exact
#     Continuous 3D-Cone Tangency (min_{|H1|^2+|H2|^2=1} V_4(mu_crit) = 0,
#     V_4(mu <= M_P) >= 0) with Full Type-I 2-Loop y_u Running, 36-Channel
#     Ginzburg-Ivanov S-Matrix Unitarity, and Global EW Minimum (D > 0) Verification
# =============================================================================

# --- 1. FUNDAMENTAL SCALE & BOUNDARY ANCHORS (SEC. 1.2, TABLE 1 & SEC. 4) ---
M_PL_GEV = 1.220890e19                  # Full Planck cutoff M_P [GeV]
M_BAR_PL_GEV = M_PL_GEV / np.sqrt(8.0 * np.pi)  # Reduced Planck scale M_bar_P [GeV]
LAMBDA_COMP_GEV = 4.0 * np.pi * 246.22  # Form-factor damping benchmark 4*pi*v ~ 3.094 TeV
M_PHI_GEV = 2150.0                      # Heavy custodial 2HDM doublet threshold M_Phi [GeV]
M_PHI_UPPER_GEV = 2300.0                # Upper custodial 2HDM benchmark [GeV]
M_0_DM_GEV = 1002.4                     # Symmetric-phase Dirac DM doublet threshold M_0 [GeV]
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
ALPHA_IR_INV = 137.035999               # Frozen Thomson limit alpha_EM^-1(0) (Eq. 43)
ALPHA_S_MZ = 0.1180                     # Strong coupling alpha_s(M_Z)
SIN2_TW_MZ = 0.23122                    # MS-bar weak mixing angle sin^2(theta_W)(M_Z)
DELTA_ALPHA_HAD_5 = 0.02766             # 5-flavor dispersive hadronic VP at M_Z^2
ALPHA_EM_MZ_ONSHELL_INV = 128.946       # On-shell alpha_EM^-1(M_Z)
ALPHA_EM_MZ_TABLE1_INV = 127.900        # Table 1 rounded MS-bar benchmark (~127.9 -> 87.42 at M_P)
ALPHA_EM_MZ_PDG_INV = 127.955           # PDG 5-flavor MS-bar \hat{\alpha}^-1(M_Z) (W included, top decoupled)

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
    """Formats a positive float in LaTeX scientific notation m.n \\times 10^{p}."""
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

    # Sub-leading traceless family spurion delta_S_A (+) delta_S_B (App. B.4.2 Eq. 138)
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

    # Representative Cartan generators normalized to Tr_16(T_i^2) = 1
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

    # Cosserat strain & twist kinetic weights kappa_i^(S) and kappa_i^(Omega) (Eq. 42)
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


# --- 3. SMOOTH SUB-M_Z VACUUM POLARIZATION & TOP-DOWN GAUGE RG (SEC. 2.5, SEC. 4.1, APP. J) ---

def qed_1loop_vac_pol_I(tau):
    """
    Exact smooth 1-loop Euclidean fermion vacuum-polarization integral:
      I(tau) = 6 * int_0^1 dx x(1-x) ln(1 + x(1-x) * tau),   tau = Q^2 / m_f^2 >= 0.
    Vanishes smoothly as tau/5 = Q^2 / (5 m_f^2) for Q << m_f (Appelquist-Carazzone decoupling,
    Eq. 44, zero threshold spikes) and approaches ln(Q^2/m_f^2) - 5/3 for Q >> m_f.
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
    Evaluates both:
      1) Smooth physical On-Shell effective QED running alpha_EM,OS^-1(Q) across [0, M_Z]
         using exact 1-loop + 2-loop QED lepton integrals I(Q^2/m_l^2) plus 5-flavor
         dispersive hadronic vacuum polarization anchored to DELTA_ALPHA_HAD_5 = 0.02766 at M_Z^2
         (reproducing alpha_EM,OS^-1(M_Z) = 128.946 with zero threshold spikes).
      2) Smooth Callan-Symanzik MS-bar QED+W^+- running alpha_EM,MSbar^-1(mu) across [0, M_Z]
         using smooth ln(1 + mu^2/m_f^2) fermion kernels + Erler (1999) 5-flavor hadronic
         OS->MS-bar conversion + W^+- threshold activation above M_W = 80.36 GeV, matching
         continuously onto alpha_em_mz_msbar_inv at mu = M_Z.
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

    # 2. Smooth MS-bar running alpha_EM,MSbar^-1(mu) across [0, M_Z]
    lep_ms_mz = k_lep_2l * sum(np.log(1.0 + (M_Z_GEV / ml) ** 2) for ml in (M_E_GEV, M_MU_GEV, M_TAU_GEV)) / (3.0 * np.pi)
    w_shift_mz = (7.0 / (2.0 * np.pi)) * np.log(M_Z_GEV / M_W_GEV) + 1.0 / (6.0 * np.pi)
    target_had_ms_mz = ALPHA_IR_INV - alpha_em_mz_msbar_inv - lep_ms_mz + w_shift_mz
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

    # W^+- MS-bar anti-screening & finite decoupling shift across [M_W, M_Z]
    w_ms = np.where(
        mu_arr > M_W_GEV,
        (7.0 / (2.0 * np.pi)) * np.log(np.maximum(mu_arr, M_W_GEV) / M_W_GEV)
        + (1.0 / (6.0 * np.pi)) * ((mu_arr - M_W_GEV) / (M_Z_GEV - M_W_GEV)),
        0.0,
    )
    aEM_ms = ALPHA_IR_INV - d_inv_lep_ms - d_inv_had_ms + w_ms
    return aEM_os, aEM_ms


def evaluate_gauge_rg_profile(mu_grid, damped_dm=False, alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV):
    """
    Evaluates piecewise 1-loop inverse couplings (alpha_3^-1, alpha_2^-1, alpha_1^-1,
    alpha_Y^-1, alpha_EM,MSbar^-1, alpha_EM,OS^-1) across [0, M_P]:
      - Sub-M_Z QED: smooth 1-loop+2-loop lepton & dispersive hadronic vacuum polarization (zero spikes)
      - QCD (mu >= 2 GeV): N_f = 4 (b3 = -25/3, 2 GeV <= mu < m_b = 4.18 GeV)
        -> N_f = 5 (b3 = -23/3, m_b <= mu < m_t) -> N_f = 6 (b3 = -7, mu >= m_t)
      - 5-Flavor EW (M_Z <= mu < m_t): Pinch-Technique / gamma-Z top-decoupled projection
        b2^(5f,PT) = -19/6 - 2/3 = -23/6, bY^(5f,PT) = +41/6 - 10/9 = +103/18
        so b2^(5f,PT) + bY^(5f,PT) === +17/9 = b_EM^(5f) (zero discontinuity at mu = m_t!)
      - Above m_t: 1HDM (-7, -19/6, +41/6) -> +Dirac DM (-7, -11/6, +49/6) -> +2HDM (-7, -5/3, +25/3)
    """
    a3_mZ = 1.0 / ALPHA_S_MZ
    a2_mZ = alpha_em_mz_msbar_inv * SIN2_TW_MZ
    aY_mZ = alpha_em_mz_msbar_inv * (1.0 - SIN2_TW_MZ)

    b3_4f = -25.0 / 3.0
    b3_5f, b2_5f_pt, bY_5f_pt = -23.0 / 3.0, -23.0 / 6.0, 103.0 / 18.0
    b3_1h, b2_1h, bY_1h = -7.0, -19.0 / 6.0, 41.0 / 6.0
    b3_dm, b2_dm, bY_dm = -7.0, -11.0 / 6.0, 49.0 / 6.0
    b3_uv, b2_uv, bY_uv = -7.0, -5.0 / 3.0, 25.0 / 3.0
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
        elif (not damped_dm) or (mu < LAMBDA_COMP_GEV):
            a3_out[idx] = step_inv(a3_mp2, M_PHI_GEV, mu, b3_uv)
            a2_out[idx] = step_inv(a2_mp2, M_PHI_GEV, mu, b2_uv)
            aY_out[idx] = step_inv(aY_mp2, M_PHI_GEV, mu, bY_uv)
            aEM_out[idx] = a2_out[idx] + aY_out[idx]
        else:
            a3_out[idx] = step_inv(a3_lc, LAMBDA_COMP_GEV, mu, b3_dmp)
            a2_out[idx] = step_inv(a2_lc, LAMBDA_COMP_GEV, mu, b2_dmp)
            aY_out[idx] = step_inv(aY_lc, LAMBDA_COMP_GEV, mu, bY_dmp)
            aEM_out[idx] = a2_out[idx] + aY_out[idx]

    a1_out = 0.6 * aY_out
    return a3_out, a2_out, a1_out, aY_out, aEM_out, aEM_os_out


# --- 4. MULTIPLE-POINT 3D-CONE HIGGS TANGENCY & 12-PARAM 2HDM+DM RGEs (SECS. 4.2-4.4) ---

def sm_initial_couplings_at_mt(
    M_H_pole=M_H_POLE_OBS,
    m_t_pole=M_T_POLE_GEV,
    alpha_s_mZ=ALPHA_S_MZ,
    yt_scheme="qcd4_v62",
):
    """
    2-loop/3-loop QCD+EW MS-bar boundary couplings at mu = m_t = 172.7 GeV (Buttazzo et al. 2013)
    in convention M_{H,tree}^2 = 2 lambda_H v^2, including the d(yt)/d(alpha_s) derivative.
    Note: Buttazzo's non-decoupled 2-loop SM electroweak couplings give alpha_2^-1(m_t) + alpha_Y^-1(m_t)
    = 127.8720 (+0.1090 above 1-loop top-decoupled 127.7630 due to finite W-threshold & 2-loop EW shifts).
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
    """2-loop Standard Model RGEs supplemented by vector-like Dirac DM (eta_{A,B}) and H_2 gauge shifts."""
    k1 = 1.0 / (16.0 * (np.pi**2))
    k2 = k1**2
    B3 = -7.0
    B2 = -19.0 / 6.0 + (4.0 / 3.0 if act_dm else 0.0) + (1.0 / 6.0 if act_h2 else 0.0)
    B1 = +41.0 / 10.0 + (4.0 / 5.0 if act_dm else 0.0) + (1.0 / 10.0 if act_h2 else 0.0)

    bg3 = k1 * B3 * (g3**3) + k2 * (g3**3) * (-26.0 * g3**2 + 4.5 * g2**2 + 1.1 * g1**2 - 2.0 * yt**2)
    bg2 = k1 * B2 * (g2**3) + k2 * (g2**3) * (12.0 * g3**2 + (35.0 / 6.0) * g2**2 + 0.9 * g1**2 - 1.5 * yt**2)
    bg1 = k1 * B1 * (g1**3) + k2 * (g1**3) * ((44.0 / 5.0) * g3**2 + 2.7 * g2**2 + (199.0 / 50.0) * g1**2 - 1.7 * yt**2)

    byt_2l = (
        -12.0 * yt**4
        + (yt**2) * (6.0 * lam + 36.0 * g3**2 + (225.0 / 16.0) * g2**2 + (393.0 / 80.0) * g1**2)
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


def evolve_effective_quartic(M_H_pole, with_dm=False, with_h2=False, lam_eff=0.0, yt_scheme="qcd4_v62"):
    """Integrates Eq. (49) in the constant-lambda_eff small-zeta_u approximation from m_t to M_P."""
    y0 = list(sm_initial_couplings_at_mt(M_H_pole, yt_scheme=yt_scheme))
    t0, t_end = np.log(M_T_POLE_GEV), np.log(M_PL_GEV)

    def rhs(t, y):
        mu = np.exp(t)
        act_dm = with_dm and (mu >= M_0_DM_GEV)
        act_h2 = with_h2 and (mu >= M_PHI_GEV)
        bg3, bg2, bg1, byt, blam = sm_2loop_betas(*y, act_dm=act_dm, act_h2=act_h2)
        if act_h2 and lam_eff > 0.0:
            blam += (lam_eff**2) / (16.0 * (np.pi**2))
        return [bg3, bg2, bg1, byt, blam]

    t_eval = np.linspace(t0, t_end, 2400)
    sol = solve_ivp(rhs, (t0, t_end), y0, t_eval=t_eval, rtol=1.0e-9, atol=1.0e-11)
    idx_min = int(np.argmin(sol.y[4]))
    return float(sol.y[4, idx_min]), float(np.exp(sol.t[idx_min])), float(sol.y[4, -1]), sol


def general_2hdm_1loop_quartic_betas(g2, g1, y1, y2, Z1, Z2, Z3, Z4, Z5, Z6, Z7):
    """Exact SO(2)_H basis-covariant 1-loop general CP-conserving 2HDM quartic beta functions (16*pi^2 * dZ_i/d ln mu)."""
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
    rotated by tan(beta) = 1/zeta_u (Sec. 4.2) into Higgs-basis quartics (Z1..Z7) matching Z1(M_Phi),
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

    # Barroso-Ferreira-Ivanov-Santos (JHEP 06 (2013) 045) panic-vacuum discriminant D > 0
    panic_D = np.nan
    if L1 > 0.0 and L2 > 0.0 and zeta_u > 0.0:
        tb = 1.0 / zeta_u
        m_a_sq = M_PHI_GEV**2 + 0.5 * (Z4 - Z5) * (V_EW_GEV**2)
        m12_sq = s * c * (m_a_sq + L5 * (V_EW_GEV**2))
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


def check_exact_3d_cone_bfb_and_unitarity(Z_traj):
    """
    Evaluates across all RG steps:
      1) Necessary Deshpande-Ma orthogonal-phase margins (Z3 + sqrt(Z1*Z2), Z3 + Z4 - |Z5| + sqrt(Z1*Z2))
      2) Exact continuous 3D unit-sphere minimum min_{|H1|^2+|H2|^2=1} V_4(theta, rho in [0,1], u=cos(phi) in [-1,1])
         using exact quadratic box minimization over (rho, u) + continuous 1D Brent optimization over theta
         (eliminating discrete angular mesh interpolation dips down to < 1e-13)
      3) Complete 36-channel Ginzburg-Ivanov 2->2 tree-level S-matrix unitarity ceiling (< 8*pi)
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

    # Continuous 1D Brent refinement in theta around the trajectory minimum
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
    for j in range(0, Z_traj.shape[1], 15):
        max_smat = max(max_smat, float(np.max(np.abs(ginzburg_ivanov_36channel_eigs(Z_traj[:, j])))))
    max_smat = max(max_smat, float(np.max(np.abs(ginzburg_ivanov_36channel_eigs(Z_traj[:, -1])))))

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
    yukawa_mode="type1_2loop",
    two_loop_z1=True,
):
    """
    Integrates the coupled 12-parameter aligned-2HDM+DM RGEs from M_Phi = 2.15 TeV to M_P,
    matched onto 2-loop SM+DM running across [m_t, M_Phi].
      - yukawa_mode="type1_2loop" (default): passes full weak-basis y_u = sqrt(y1^2 + y2^2) into
        both 2-loop gauge and 2-loop Type-I Yukawa running while preserving y2/y1 = zeta_u.
      - yukawa_mode="hybrid_2loop": evaluates 2-loop terms at y1 alone (for legacy comparison).
      - yukawa_mode="1loop": pure 1-loop Yukawa running above M_Phi.
      - two_loop_z1=True (default): 2-loop SM + 1-loop BSM hybrid matching on Z1 = 2*lambda_H;
        two_loop_z1=False enforces exact 1-loop SO(2)_H basis covariance across weak/Higgs rotations.
    """
    sol_low = solve_ivp(
        lambda t, y: sm_2loop_betas(*y, act_dm=(np.exp(t) >= M_0_DM_GEV), act_h2=False),
        (np.log(M_T_POLE_GEV), np.log(M_PHI_GEV)),
        list(sm_initial_couplings_at_mt(M_H_pole)),
        t_eval=np.linspace(np.log(M_T_POLE_GEV), np.log(M_PHI_GEV), 400),
        rtol=1.0e-10, atol=1.0e-12,
    )
    g3_p, g2_p, g1_p, yt_p, lam_p = sol_low.y[:, -1]
    st0 = [g3_p, g2_p, g1_p, yt_p, zeta_u * yt_p, 2.0 * lam_p, 2.0 * lam2_in, lam3_in, lam4_in, lam5_in, lam6_in, lam7_in]

    def rhs12(t, st):
        g3, g2, g1, y1, y2, Z1, Z2, Z3, Z4, Z5, Z6, Z7 = st
        k1 = 1.0 / (16.0 * (np.pi**2))
        yu = np.sqrt(y1**2 + y2**2)

        if yukawa_mode == "type1_2loop":
            bg3, bg2, bg1, byu_2l, _ = sm_2loop_betas(g3, g2, g1, yu, 0.5 * Z1, act_dm=True, act_h2=True)
            _, _, _, _, blam_sm = sm_2loop_betas(g3, g2, g1, y1, 0.5 * Z1, act_dm=True, act_h2=True)
            by1 = byu_2l / np.sqrt(1.0 + zeta_u**2)
        elif yukawa_mode == "hybrid_2loop":
            bg3, bg2, bg1, byt_sm, blam_sm = sm_2loop_betas(g3, g2, g1, y1, 0.5 * Z1, act_dm=True, act_h2=True)
            by1 = byt_sm + k1 * 4.5 * y1 * (y2**2)
        elif yukawa_mode == "1loop":
            bg3, bg2, bg1, _, blam_sm = sm_2loop_betas(g3, g2, g1, yu, 0.5 * Z1, act_dm=True, act_h2=True)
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

    t_high = np.linspace(np.log(M_PHI_GEV), np.log(M_PL_GEV), 2000)
    sol_high = solve_ivp(rhs12, (np.log(M_PHI_GEV), np.log(M_PL_GEV)), st0, t_eval=t_high, rtol=1.0e-10, atol=1.0e-12)
    if sol_high.status != 0:
        return {"ok": False, "min_lam1": -99.0, "min_lam2": -99.0, "bfb_ray_min": -99.0}

    Z_traj = sol_high.y[5:12]
    lams_paper = np.vstack([0.5 * Z_traj[0], 0.5 * Z_traj[1], Z_traj[2:]])
    bfb_dm, ray_min, ray_prof, dm_ch, dm_neu, max_smat = check_exact_3d_cone_bfb_and_unitarity(Z_traj)

    t_full = np.concatenate([sol_low.t[:-1], sol_high.t])
    lam1_full = np.concatenate([sol_low.y[4, :-1], 0.5 * Z_traj[0]])
    yu_high = np.sqrt(sol_high.y[3] ** 2 + sol_high.y[4] ** 2)
    leff_traj = np.sqrt(
        2.0 * Z_traj[2] ** 2 + 2.0 * Z_traj[2] * Z_traj[3] + Z_traj[3] ** 2 + Z_traj[4] ** 2 + 12.0 * Z_traj[5] ** 2
    )

    idx_crit_1d = int(np.argmin(0.5 * Z_traj[0]))
    idx_cone_crit = int(np.argmin(ray_prof))
    return {
        "ok": True,
        "Z1_mphi": float(2.0 * lam_p),
        "Z_traj": Z_traj,
        "idx_crit_1d": idx_crit_1d,
        "mu_crit_1d": float(np.exp(sol_high.t[idx_crit_1d])),
        "idx_cone_crit": idx_cone_crit,
        "mu_cone_crit": float(np.exp(sol_high.t[idx_cone_crit])),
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
            0.0, 0.0, lam2_in=lam2_in, lam3_in=l3, lam4_in=lam4_in, lam5_in=lam5_in, lam7_in=0.0
        )["min_lam1"],
        0.03, 0.35,
    )
    res = evolve_coupled_12param_2hdm(
        0.0, 0.0, lam2_in=lam2_in, lam3_in=lam3_tang, lam4_in=lam4_in, lam5_in=lam5_in, lam7_in=0.0
    )
    res["lam3_in"] = float(lam3_tang)
    res["lam4_in"] = float(lam4_in)
    res["lam5_in"] = float(lam5_in)
    return res


# --- 5. MAIN CONSOLIDATED AUDIT EXECUTION & TWO-PANEL PUBLICATION PLOT ---

def run_sec4_cosserat_gauge_higgs_audit():
    print("=" * 96)
    print("VACUUM ELASTODYNAMICS (v6.3): CONSOLIDATED SPIN(16) COSSERAT GAUGE & HIGGS RG SUITE (SEC. 4)")
    print("=" * 96)

    # --- BLOCK 1: Spin(16) Cosserat Breaking & UV Condensate-Plaquette Projection ---
    coss = audit_spin16_cosserat_breaking()
    mu_endpoints = np.array([M_B_GEV, M_Z_GEV, M_T_POLE_GEV, M_0_DM_GEV, M_PHI_GEV, M_PL_GEV])
    a3_t1, a2_t1, a1_t1, aY_t1, aEM_t1, aEM_os_t1 = evaluate_gauge_rg_profile(
        mu_endpoints, damped_dm=False, alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV
    )
    _, a2_pdg, a1_pdg, aY_pdg, aEM_pdg, _ = evaluate_gauge_rg_profile(
        [M_PL_GEV], damped_dm=False, alpha_em_mz_msbar_inv=ALPHA_EM_MZ_PDG_INV
    )
    _, _, _, aY_dmp, aEM_dmp, _ = evaluate_gauge_rg_profile(
        [M_PL_GEV], damped_dm=True, alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV
    )

    a3_MP, a2_MP, a1_MP, aY_MP, aEM_MP = a3_t1[-1], a2_t1[-1], a1_t1[-1], aY_t1[-1], aEM_t1[-1]
    beta_0, c_S, c_Om = np.linalg.solve(coss["M_Coss"], np.array([a3_MP, a2_MP, a1_MP]))
    b0_rnd, cS_rnd, cOm_rnd = np.linalg.solve(coss["M_Coss"], np.array([52.48, 40.70, 28.02]))

    strain_mix = float(np.real(np.trace(coss["T1_mat"] @ coss["T_chi"] @ coss["S0"])))

    def twist_mix_weight(r_ba):
        om = coss["build_omega0"](1.0, r_ba, 1.0)
        tr1 = float(np.real(np.trace((-1j * coss["T1_mat"]) @ om)))
        tr_chi = float(np.real(np.trace((-1j * coss["T_chi"]) @ om)))
        return tr_chi / tr1

    r_zero_t1 = brentq(lambda r: c_S * strain_mix + c_Om * twist_mix_weight(r), 0.1, 1.5)
    r_zero_rnd = brentq(lambda r: cS_rnd * strain_mix + cOm_rnd * twist_mix_weight(r), 0.1, 1.5)

    print("[1. Spin(16) Simultaneous Centralizer & UV Cosserat Plaquette Projection (Sec. 4.1, App. B.4.2)]")
    print(
        f"    Simultaneous Centralizer [X, F]=0: {coss['n_gapped_coss']} gapped / {coss['n_unbroken_coss']} unbroken "
        f"(+1 Z'_chi + 3 EW = 111 massive / 9 massless)"
    )
    print(
        f"    GUT Embedding & Killing Orthog.:   sin^2(theta_W^0) = {coss['sin2_tw_gut']:.5f} (3/8) | "
        f"|Tr_16(T_1 T_chi)| = {coss['orth_Y_chi']:.2e}"
    )
    print(
        f"    Cosserat Weights (Eq. 42):         kappa^(S) = ({coss['kappa_S'][0]:.1f}, {coss['kappa_S'][1]:.1f}, "
        f"{coss['kappa_S'][2]:.2f} [11/5]) | kappa^(Om) = (0, 0, 1) | det(M_Coss) = {coss['det_M_Coss']:.6f}"
    )
    print(
        f"    Planck Couplings (Table 1 127.90): (alpha_3^-1, alpha_2^-1, alpha_1^-1) = ({a3_MP:.2f}, {a2_MP:.2f}, {a1_MP:.2f}) | "
        f"alpha_Y^-1 = {aY_MP:.2f} | alpha_EM^-1(M_P) = {aEM_MP:.2f}"
    )
    print(
        f"    PDG 5f Anchor Cross-Check (127.955): (alpha_3^-1, alpha_2^-1, alpha_1^-1) = ({a3_MP:.2f}, {a2_pdg[0]:.2f}, {a1_pdg[0]:.2f}) | "
        f"alpha_EM^-1(M_P) = {aEM_pdg[0]:.2f} (damped DM > 3.1 TeV: {aEM_dmp[0]:.1f})"
    )
    print(
        f"    Solved UV Cosserat Parameters:     beta_0 = {beta_0:.2f}, c_S/beta_0 = {c_S / beta_0:.4f}, "
        f"c_Omega/beta_0 = {c_Om / beta_0:.4f} (2-dec rounded [52.48,40.70,28.02]: {b0_rnd:.2f}, {cS_rnd / b0_rnd:.4f}, {cOm_rnd / b0_rnd:.4f})"
    )
    print(
        f"    U(1)_Y--Z'_chi Kinetic Mixing:     twist mix at b/a = 3/2 is {twist_mix_weight(1.5):.2e} | "
        f"total strain+twist vanishes at b/a = {r_zero_t1:.4f} (2-dec rounded: {r_zero_rnd:.4f}; Paper: 0.778)"
    )
    print("-" * 96)

    # --- BLOCK 2: Smooth Sub-M_Z VP, Pinch-Technique Threshold Continuity & Self-Consistent UV Turnaround ---
    _, _, _, _, aEM_mt_chk, _ = evaluate_gauge_rg_profile(
        [M_T_POLE_GEV - 1.0e-9, M_T_POLE_GEV + 1.0e-9], alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV
    )
    mt_jump = float(abs(aEM_mt_chk[1] - aEM_mt_chk[0]))
    assert mt_jump < 1.0e-11, f"Discontinuity at m_t: {mt_jump}"

    a3_2gev = evaluate_gauge_rg_profile([2.0], alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV)[0][0]
    dec_mu = (M_E_GEV / M_MU_GEV) ** 2
    dec_tau = (M_E_GEV / M_TAU_GEV) ** 2

    # Self-consistent running Q_turn vs manuscript analytic alpha^-1(M_P) estimate
    bY_uv, bEM_uv = 25.0 / 3.0, 20.0 / 3.0
    cos2_tw = 1.0 - SIN2_TW_MZ
    q_turn_Y_ana = (bY_uv / (8.0 * np.pi * aY_MP)) ** 0.25
    q_turn_Y_ex = brentq(lambda x: -bY_uv / (2.0 * np.pi) + 4.0 * (aY_MP - (bY_uv / (2.0 * np.pi)) * np.log(x)) * (x**4), 0.05, 0.9)
    q_turn_Y_dmp_ex = brentq(lambda x: -7.0 / (2.0 * np.pi) + 4.0 * (aY_dmp[0] - (7.0 / (2.0 * np.pi)) * np.log(x)) * (x**4), 0.05, 0.9)
    q_turn_Y_xiIR1_ex = brentq(
        lambda x: -bY_uv / (2.0 * np.pi) + 4.0 * (aY_MP - (bY_uv / (2.0 * np.pi)) * np.log(x)) * (1.0 / cos2_tw) * (x**4), 0.05, 0.9
    )

    q_turn_EM_ana = (bEM_uv / (8.0 * np.pi * aEM_MP)) ** 0.25
    q_turn_EM_ex = brentq(lambda x: -bEM_uv / (2.0 * np.pi) + 4.0 * (aEM_MP - (bEM_uv / (2.0 * np.pi)) * np.log(x)) * (x**4), 0.05, 0.9)
    q_turn_EM_dmp_ex = brentq(lambda x: -4.0 / (2.0 * np.pi) + 4.0 * (aEM_dmp[0] - (4.0 / (2.0 * np.pi)) * np.log(x)) * (x**4), 0.05, 0.9)

    def solve_nyquist_pair(m_scale):
        eps = (M_Z_GEV**2 - M_W_GEV**2) / (m_scale**2)
        out = []
        for xi_y_val in (1.0, 1.0 / np.sqrt(cos2_tw)):
            s_nyq = root(
                lambda rp: [
                    np.log(rp[0]) + (xi_y_val**2) * (rp[0] ** 2) * np.cos(2.0 * rp[1]) - np.log(eps),
                    rp[1] + (xi_y_val**2) * (rp[0] ** 2) * np.sin(2.0 * rp[1]),
                ],
                [9.0, 1.58],
            )
            out.append(float(np.sqrt(s_nyq.x[0])))
        return out

    nyq_full = solve_nyquist_pair(M_PL_GEV)
    nyq_bar = solve_nyquist_pair(M_BAR_PL_GEV)

    print("[2. Smooth Sub-M_Z QED VP, Pinch-Technique EW Matching & Abelian UV Turnaround (Sec. 2.5, App. I-J)]")
    print(
        f"    Smooth On-Shell & MS-bar Recovery: alpha_EM^-1(0) = {ALPHA_IR_INV:.6f} -> alpha_OS^-1(M_Z) = {aEM_os_t1[1]:.3f} "
        f"(PDG: {ALPHA_EM_MZ_ONSHELL_INV:.3f}; Delta_alpha_had^(5) = {DELTA_ALPHA_HAD_5:.5f})"
    )
    print(
        f"    Pinch-Technique 5f Continuity:     b2^(5f,PT) = -23/6, bY^(5f,PT) = +103/18 (sum = +17/9) -> "
        f"|Delta alpha_EM^-1(m_t)| = {mt_jump:.2e} | N_f=4 alpha_s(2 GeV) = {1.0 / a3_2gev:.4f}"
    )
    print(
        f"    Heavy-Lepton IR Decoupling:        (m_e/m_mu)^2 = {dec_mu:.2e} | (m_e/m_tau)^2 = {dec_tau:.2e} (Eq. 44)"
    )
    print(
        f"    Hypercharge UV Turnaround Q_turn:  exact = {q_turn_Y_ex:.3f} M_P (analytic M_P: {q_turn_Y_ana:.3f}; "
        f"damped: {q_turn_Y_dmp_ex:.3f}; xi_IR=1: {q_turn_Y_xiIR1_ex:.3f} | Paper: 0.290, 0.268, 0.272)"
    )
    print(
        f"    Diagnostic EM Turnaround Q_turn:   exact = {q_turn_EM_ex:.3f} M_P (analytic M_P: {q_turn_EM_ana:.3f}; "
        f"damped: {q_turn_EM_dmp_ex:.3f} | Paper: 0.235, 0.198)"
    )
    print(
        f"    Ghost-Free (W^3, B) Nyquist Zone:  |sqrt(q^2)| < {nyq_full[0]:.2f}, {nyq_full[1]:.2f} M_P "
        f"(conservative M_bar_P: {nyq_bar[0]:.2f}, {nyq_bar[1]:.2f} M_P | Paper: 2.99, 2.80 M_P)"
    )
    print("-" * 96)

    # --- BLOCK 3: Multiple-Point 2HDM+DM 3D-Cone Vacuum Tangency (Secs. 4.2-4.4) ---
    so2_res = verify_so2_higgs_basis_covariance()
    smat36_res = verify_smatrix_36channel_completeness()

    min_lam_sm, _, _, sol_sm_125 = evolve_effective_quartic(M_H_POLE_OBS, False, False, 0.0)
    mu_instab_sm = float(np.exp(sol_sm_125.t[np.where(sol_sm_125.y[4] < 0.0)[0][0]]))
    mh_sm_tang = brentq(lambda mh: evolve_effective_quartic(mh, False, False, 0.0)[0], 127.0, 130.0)

    mh_ved_gauge_tang = brentq(lambda mh: evolve_effective_quartic(mh, True, True, 0.0)[0], 125.0, 128.0)
    _, _, _, sol_ved_gauge = evolve_effective_quartic(mh_ved_gauge_tang, True, True, 0.0)

    le_12525 = brentq(lambda le: evolve_effective_quartic(125.25, True, True, le)[0], 0.02, 0.30)
    le_12508 = brentq(lambda le: evolve_effective_quartic(125.25 - M_H_POLE_ERR, True, True, le)[0], 0.02, 0.30)
    le_12542 = brentq(lambda le: evolve_effective_quartic(125.25 + M_H_POLE_ERR, True, True, le)[0], 0.02, 0.30)

    # Regime 1: Z_2-Symmetric Custodial Cross-Quartic Benchmark (Z_6 = Z_7 === 0)
    r_z2 = solve_z2_symmetric_cross_quartic_benchmark(lam2_in=0.080, lam4_in=-0.035, lam5_in=-0.035)
    Z1_mphi = r_z2["Z1_mphi"]

    # Regime 2: Soft-Z_2 Portal-Window Interior UV 3D-Cone Tangency (zeta_u = 0.50, 0.70, 0.75)
    def eval_soft_z2(zu, L2_val, L3_val, L4_val, L5_val, yukawa_mode="type1_2loop", two_loop_z1=True):
        L1_val, Zv, panic_D = weak_z2_to_higgs_basis(zu, Z1_mphi, L2_val, L3_val, L4_val, L5_val)
        out = evolve_coupled_12param_2hdm(
            zu, lam6_in=Zv[5], lam2_in=0.5 * Zv[1], lam3_in=Zv[2], lam4_in=Zv[3], lam5_in=Zv[4], lam7_in=Zv[6],
            yukawa_mode=yukawa_mode, two_loop_z1=two_loop_z1,
        )
        out["L1_weak"] = L1_val
        out["L2_weak"] = L2_val
        out["Z6_higgs"] = float(Zv[5])
        out["panic_D"] = panic_D
        return out

    L2_50 = brentq(lambda l2: eval_soft_z2(0.50, l2, 0.230, -0.146, -0.146)["bfb_ray_min"], 0.280, 0.298)
    rc_50 = eval_soft_z2(0.50, L2_50, 0.230, -0.146, -0.146)

    L2_70 = brentq(lambda l2: eval_soft_z2(0.70, l2, 0.240, -0.170, -0.170)["bfb_ray_min"], 0.435, 0.468)
    rc_70 = eval_soft_z2(0.70, L2_70, 0.240, -0.170, -0.170)
    rc_70_hyb = eval_soft_z2(0.70, L2_70, 0.240, -0.170, -0.170, yukawa_mode="hybrid_2loop")
    rc_70_1l = eval_soft_z2(0.70, L2_70, 0.240, -0.170, -0.170, two_loop_z1=False)
    max_hyb_z_drift = float(np.max(np.abs(rc_70["Z_traj"] - rc_70_1l["Z_traj"])))

    L2_75 = brentq(lambda l2: eval_soft_z2(0.75, l2, 0.240, -0.180, -0.180)["bfb_ray_min"], 0.480, 0.520)
    rc_75 = eval_soft_z2(0.75, L2_75, 0.240, -0.180, -0.180)
    rc_75_1ly = eval_soft_z2(0.75, L2_75, 0.240, -0.180, -0.180, yukawa_mode="1loop")

    for tag_zu, rc_item in (("0.50", rc_50), ("0.70", rc_70), ("0.75", rc_75)):
        assert 0 < rc_item["idx_cone_crit"] < 1999, f"Non-interior cone minimum at zeta_u={tag_zu}"
        assert rc_item["bfb_ray_min"] >= -1.0e-11, f"Negative 3D cone minimum at zeta_u={tag_zu}: {rc_item['bfb_ray_min']}"
        assert rc_item["panic_D"] > 0.0, f"Panic vacuum D <= 0 at zeta_u={tag_zu}"

    # zeta_u -> 1.00 breakdown & exact half-angle custodial alignment check
    r_z1_low = evolve_coupled_12param_2hdm(1.00, 0.20, lam2_in=0.10, lam3_in=0.14, yukawa_mode="1loop")
    r_z1_high = evolve_coupled_12param_2hdm(1.00, 0.20, lam2_in=0.22, lam3_in=0.14, yukawa_mode="1loop")

    cos_ba_50 = float(np.abs(np.sin(0.5 * np.arctan2(2.0 * abs(rc_50["Z6_higgs"]) * (V_EW_GEV**2), M_PHI_GEV**2 - M_H_POLE_OBS**2))))
    cos_ba_75 = float(np.abs(np.sin(0.5 * np.arctan2(2.0 * abs(rc_75["Z6_higgs"]) * (V_EW_GEV**2), M_PHI_GEV**2 - M_H_POLE_OBS**2))))

    max_cust_split = 0.0
    for rc_item in (r_z2, rc_50, rc_70, rc_75):
        z4_0, z5_0, z6_0 = rc_item["Z_traj"][3:6, 0]
        m_a0 = float(np.sqrt(M_PHI_GEV**2 + 0.5 * (z4_0 - z5_0) * (V_EW_GEV**2)))
        m_h0 = float(np.sqrt(m_a0**2 + z5_0 * (V_EW_GEV**2) + (z6_0**2) * (V_EW_GEV**4) / (M_PHI_GEV**2 - M_H_POLE_OBS**2)))
        max_cust_split = max(max_cust_split, abs(m_a0 - M_PHI_GEV), abs(m_h0 - M_PHI_GEV))
    uv_z4_z5_split = float(rc_70["Z_traj"][3, -1] - rc_70["Z_traj"][4, -1])

    print("[3. Multiple-Point 2HDM+DM 3D-Cone Vacuum Tangency & Stability Gates (Secs. 4.2 & 4.4)]")
    print(
        f"    Algebraic Self-Tests:              SO(2)_H residual = {so2_res:.2e} | 36-ch S-matrix tensor = {smat36_res:.2e} | "
        f"hybrid 2L/1L max|dZ| = {max_hyb_z_drift:.4f}"
    )
    print(
        f"    Pure 2-Loop SM & Gauge-Only:       SM crosses 0 at {mu_instab_sm:.2e} GeV (min = {min_lam_sm:.4f}; tangency = {mh_sm_tang:.2f} GeV) | "
        f"VED eta_A,B+H_2 tangency = {mh_ved_gauge_tang:.2f} GeV"
    )
    print(
        f"    Z_2-Sym Custodial Benchmark:       (lam_3,lam_4,lam_5) = ({r_z2['lam3_in']:.4f}, {r_z2['lam4_in']:+.3f}, {r_z2['lam5_in']:+.3f}), "
        f"Z_6=Z_7=0 | <lam_eff> = {r_z2['lam_eff_rms']:.3f} (const match: {le_12542:.3f}-{le_12508:.3f}, central {le_12525:.3f})"
    )
    print(
        f"      -> Exact Tangency & 3D BFB:      mu_crit = {r_z2['mu_crit_1d']:.2e} GeV | lam_H(M_P) = {r_z2['lam1_MP']:+.4f} > 0 | "
        f"continuous 3D min V_4 = {r_z2['bfb_ray_min']:+.2e} | DM margins = ({r_z2['dm_charged_at_1d_crit']:+.3f}, {r_z2['dm_neutral_at_1d_crit']:+.3f})"
    )
    print(
        f"    Soft-Z_2 3D-Cone Tangency:         zeta_u = (0.50, 0.70, 0.75) -> Z_6 = ({rc_50['Z6_higgs']:+.3f}, {rc_70['Z6_higgs']:+.3f}, {rc_75['Z6_higgs']:+.3f}) | "
        f"mu_crit = ({rc_50['mu_cone_crit']:.2e}, {rc_70['mu_cone_crit']:.2e}, {rc_75['mu_cone_crit']:.2e}) GeV"
    )
    print(
        f"      -> Continuous Cone & Panic Gate: min_3D V_4 = ({rc_50['bfb_ray_min']:+.2e}, {rc_70['bfb_ray_min']:+.2e}, {rc_75['bfb_ray_min']:+.2e}) [ALL >= 0] | "
        f"BFIS global-min D = ({rc_50['panic_D']:.2e}, {rc_70['panic_D']:.2e}, {rc_75['panic_D']:.2e}) > 0"
    )
    print(
        f"      -> Yukawa, Quartics & Unitarity: Type-I 2L y_u(M_P) = {rc_50['yu_MP']:.2f}-{rc_75['yu_MP']:.2f} "
        f"(hybrid 2L z=0.70: {rc_70_hyb['yu_MP']:.3f} vs {rc_70['yu_MP']:.3f}; 1L max: {rc_75_1ly['yu_MP']:.2f}) | "
        f"max|lam_i| = {rc_50['max_lam_i']:.2f}-{rc_75['max_lam_i']:.2f} | max|Lambda_36ch| = {max(rc_50['max_smat'], rc_70['max_smat'], rc_75['max_smat']):.2f} << 8*pi"
    )
    print(
        f"    Custodial & Alignment Gates:       |cos(beta-alpha)| = 0 (Z_2) / {cos_ba_50:.2e}-{cos_ba_75:.2e} (soft-Z_2) <= 2.2e-3 | "
        f"tree M_A0=M_H+={M_PHI_GEV:.1f} GeV, max|M_H0-M_H+|={max_cust_split:.2f} GeV (UV Z4-Z5={uv_z4_z5_split:+.3f}) | "
        f"zeta_u=1.0 fails (min lam2={r_z1_low['min_lam2']:+.3f} / ok={r_z1_high['ok']})"
    )
    print("=" * 96)

    # --- 6. TWO-PANEL PUBLICATION FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.7))

    # Panel (a): Top-Down Spin(16) Cosserat Gauge RG Evolution & Form-Factor Turnaround
    mu_plot = np.logspace(-4.0, np.log10(M_PL_GEV), 1800)
    a3_p, a2_p, a1_p, aY_p, aEM_p, aEM_os_p = evaluate_gauge_rg_profile(
        mu_plot, damped_dm=False, alpha_em_mz_msbar_inv=ALPHA_EM_MZ_TABLE1_INV
    )
    aEM_eff_p = aEM_p * np.exp((mu_plot / M_PL_GEV) ** 4)

    mask_os = ~np.isnan(aEM_os_p)
    ax1.plot(np.log10(mu_plot[mask_os]), aEM_os_p[mask_os], color="slateblue", ls=":", lw=1.9,
             label=r"On-Shell $\alpha_{\mathrm{EM,OS}}^{-1}(Q)$ ($137.036 \to 128.95$ at $M_Z$)")
    ax1.plot(np.log10(mu_plot), aEM_p, color="navy", lw=2.3,
             label=rf"PT/$\overline{{\mathrm{{MS}}}}$ $\alpha_{{\mathrm{{EM}}}}^{{-1}}(\mu)$ ($137.036 \to M_P\ {aEM_MP:.2f}$)")
    ax1.plot(np.log10(mu_plot[mu_plot >= M_Z_GEV]), aEM_eff_p[mu_plot >= M_Z_GEV],
             color="royalblue", ls="--", lw=1.8,
             label=rf"Form-Factor $\alpha_{{\mathrm{{eff}}}}^{{-1}}(Q^2)$ ($Q_{{\mathrm{{turn}}}} = {q_turn_EM_ex:.3f}\,M_P$)")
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
    ]:
        ax1.axvline(np.log10(m_th), color=col_th, ls=":", lw=1.15, alpha=0.72)

    ax1.set_title(r"(a) Top-Down $\mathrm{Spin}(16)$ Cosserat Gauge RG Flow", fontsize=11.4, fontweight="bold")
    ax1.set_xlabel(r"Renormalization / Momentum Scale $\log_{10}(\mu / \mathrm{GeV})$", fontsize=10.8)
    ax1.set_ylabel(r"Inverse Gauge Coupling $\alpha_i^{-1}(\mu)$", fontsize=10.8)
    ax1.set_xlim(-4.0, np.log10(M_PL_GEV) + 0.3)
    ax1.set_ylim(0.0, 146.0)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

    # Panel (b): Multiple-Point 2HDM+DM 3D-Cone Higgs Vacuum Tangency (Sec. 4.4)
    mu50_tex = _fmt_sci_tex(rc_50["mu_cone_crit"])
    mu70_tex = _fmt_sci_tex(rc_70["mu_cone_crit"])

    ax2.axhline(0.0, color="black", lw=1.2, ls="-", alpha=0.75)
    ax2.axhspan(-0.02, 0.0, color="#fdeaea", alpha=0.55, label=r"Instability Region ($\lambda_H, \min V_4 < 0$)")

    ax2.plot(sol_sm_125.t / np.log(10.0), sol_sm_125.y[4], color="crimson", ls="--", lw=2.1,
             label=r"Pure 2-Loop SM ($M_H = 125.25\ \mathrm{GeV}$, $\min\lambda = -0.0112$)")
    ax2.plot(sol_ved_gauge.t / np.log(10.0), sol_ved_gauge.y[4], color="darkorange", ls="-.", lw=1.75,
             label=rf"VED Gauge-Only $\eta_{{A,B}}+H_2$ ($M_H = {mh_ved_gauge_tang:.2f}\ \mathrm{{GeV}}$)")
    ax2.plot(r_z2["t_full"] / np.log(10.0), r_z2["lam1_full"], color="darkgreen", lw=2.3,
             label=rf"$\mathbb{{Z}}_2$-Sym $\lambda_H(\mu)$ ($Z_{{6,7}}=0$, $\langle\lambda_{{\mathrm{{eff}}}}\rangle = {r_z2['lam_eff_rms']:.2f}$)")
    ax2.plot(r_z2["t_high"] / np.log(10.0), r_z2["ray_profile"], color="limegreen", ls=":", lw=2.3,
             label=r"$\mathbb{Z}_2$-Sym Exact 3D Cone $\min_{\theta,\rho,\phi} V_4(\mu) \geq 0$")
    ax2.plot(rc_50["t_high"] / np.log(10.0), rc_50["ray_profile"], color="steelblue", ls="-.", lw=1.95,
             label=rf"Soft-$\mathbb{{Z}}_2$ 3D Cone $\min V_4 \geq 0$ ($\zeta_u = 0.50$, $\mu_{{\mathrm{{crit}}}} \approx {mu50_tex}\ \mathrm{{GeV}}$)")
    ax2.plot(rc_70["t_high"] / np.log(10.0), rc_70["ray_profile"], color="navy", lw=2.2,
             label=rf"Soft-$\mathbb{{Z}}_2$ 3D Cone $\min V_4 \geq 0$ ($\zeta_u = 0.70$, $\mu_{{\mathrm{{crit}}}} \approx {mu70_tex}\ \mathrm{{GeV}}$)")

    ax2.axvline(np.log10(M_0_DM_GEV), color="purple", ls=":", lw=1.15, alpha=0.72)
    ax2.axvline(np.log10(M_PHI_GEV), color="teal", ls=":", lw=1.15, alpha=0.72)

    ax2.set_title(r"(b) Multiple-Point 2HDM+DM 3D-Cone Tangency ($M_H = 125.25\ \mathrm{GeV}$)", fontsize=11.4, fontweight="bold")
    ax2.set_xlabel(r"Renormalization Scale $\log_{10}(\mu / \mathrm{GeV})$", fontsize=10.8)
    ax2.set_ylabel(r"Quartic Coupling / 3D Cone Minimum ($\lambda_H,\, \min V_4$)", fontsize=10.8)
    ax2.set_xlim(np.log10(M_T_POLE_GEV), np.log10(M_PL_GEV))
    ax2.set_ylim(-0.018, 0.135)
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", fontsize=7.55, framealpha=0.94)

    plt.tight_layout()
    for fname in (
        "Figure_Sec4_Cosserat_Gauge_Higgs_RG_v6_3.png",
        "Figure_Sec4_Cosserat_Gauge_Higgs_RG_v6_3.pdf",
    ):
        plt.savefig(fname, dpi=300, bbox_inches="tight")
    print(
        "Saved publication figures to 'Figure_Sec4_Cosserat_Gauge_Higgs_RG_v6_3.png' "
        "and 'Figure_Sec4_Cosserat_Gauge_Higgs_RG_v6_3.pdf'."
    )
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_sec4_cosserat_gauge_higgs_audit()
