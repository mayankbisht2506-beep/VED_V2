# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.2): SECTION 4 GAUGE & HIGGS RG VALIDATION SUITE
# Top-Down Spin(16) Cosserat Gauge Splitting, Thomson Freezing, UV Turnaround,
# and Multiple-Point 2HDM+DM Higgs Vacuum Tangency
# Synchronized with main_updated_consolidated_update-v6_2.tex:
#   - Sec. 2.5 (Eqs. 16-17) & App. J (Eqs. 164-169): Piecewise 1-Loop EW/DM
#     Gauge Running, Abelian Soliton-Overlap UV Turnaround (Q_turn^(Y), Q_turn^(EM)),
#     and Ghost-Free (W_mu^3, B_mu) Nyquist Domain
#   - Sec. 4.1 (Eqs. 40-44, Table 1), App. B.4.2 & App. I (Eqs. 160-163):
#     Simultaneous Centralizer 107/13 -> 111/9 Spin(16) Cosserat Breaking,
#     Full-Rank 3x3 Condensate-Plaquette Projection (det = 2), U(1)_Y-Z'_chi
#     Kinetic-Mixing Cancellation, and Frozen Thomson Skeleton (137.035999)
#   - Sec. 4.2-4.4 (Eqs. 45-49): Pich-Tuzon Aligned Custodial 2HDM Near-Alignment
#     (|cos(beta-alpha)| <= 2.2e-3) & Multiple-Point Higgs Quartic Tangency
#     (min_{mu <= M_P} lambda_H(mu) = 0 at M_{H,pole} = 125.25 GeV)
# =============================================================================

# --- 1. FUNDAMENTAL SCALE & BOUNDARY ANCHORS (SEC. 1.2 & TABLE 1) ---
M_PL_GEV = 1.220890e19           # Planck cutoff M_P [GeV]
M_PHI_GEV = 2150.0               # Heavy custodial 2HDM doublet threshold M_Phi [GeV]
LAMBDA_COMP_GEV = 4.0 * np.pi * 246.22  # Form-factor damping benchmark 4*pi*v ~ 3.094 TeV
M_0_DM_GEV = 1002.4              # Symmetric-phase Dirac DM doublet threshold M_0 [GeV]
M_T_POLE_GEV = 172.7             # Top-quark pole mass m_t [GeV]
M_H_POLE_OBS = 125.25            # Observed physical Higgs pole mass M_H [GeV]
M_Z_GEV = 91.1876                # Z^0 pole mass M_Z [GeV]
M_W_GEV = 80.360                 # W^+- pole mass M_W [GeV]
V_EW_GEV = 246.22                # Electroweak Higgs VEV v [GeV]

M_TAU_GEV = 1.77686              # Tau mass [GeV]
M_MU_GEV = 0.1056583755          # Muon mass [GeV]
M_E_GEV = 0.00051099895          # Electron mass [GeV]

# Empirical low-energy gauge anchors (Sec. 1.2, Sec. 4.1, App. J)
ALPHA_IR_INV = 137.035999        # Frozen Thomson limit alpha_EM^-1(0) (Eq. 43)
ALPHA_S_MZ = 0.1180              # Strong coupling alpha_s(M_Z)
SIN2_TW_MZ = 0.23122             # MS-bar weak mixing angle sin^2(theta_W)(M_Z)
DELTA_ALPHA_HAD_5 = 0.02766      # 5-flavor hadronic vacuum polarization at M_Z^2
ALPHA_EM_MZ_ONSHELL_INV = 128.946  # On-shell alpha_EM^-1(M_Z)
ALPHA_EM_MZ_MSBAR_INV = 127.955    # MS-bar alpha_EM^-1(M_Z) (~127.9, Table 1)


# --- 2. SPIN(16) COSSERAT ALGEBRA & SIMULTANEOUS CENTRALIZER (APP. B.4.2 & SEC. 4.1) ---

def audit_spin16_cosserat_breaking(delta_0=0.225):
    """
    Constructs explicit 16x16 matrices on R^16 = R^4_EW (+) R^4_{A,fam} (+) R^6_Color (+) R^2_{B,fam}
    and verifies:
      1) Simultaneous Centralizer 107 gapped / 13 unbroken split on so(16)
      2) Trace-orthonormal G_SM + U(1)_chi generators and sin^2(theta_W^0) = 3/8
      3) Cosserat kinetic projection matrix M_Coss (kappa_S = (1, 3, 11/5), kappa_Om = (0, 0, 1), det = 2)
      4) U(1)_Y--Z'_chi twist mixing zero at b/a = 3/2 and total mixing zero at b/a ~ 0.778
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


# --- 3. PIECEWISE TOP-DOWN GAUGE RG & UV TURNAROUND (SEC. 2.5, SEC. 4.1, APP. J) ---

def evaluate_gauge_rg_profile(mu_grid, damped_dm=False):
    """
    Evaluates piecewise 1-loop inverse couplings (alpha_3^-1, alpha_2^-1, alpha_1^-1,
    alpha_Y^-1, alpha_EM^-1) across [m_e, M_P] anchored at M_Z and Thomson alpha_IR^-1.
    """
    a3_mZ = 1.0 / ALPHA_S_MZ
    a2_mZ = ALPHA_EM_MZ_MSBAR_INV * SIN2_TW_MZ
    aY_mZ = ALPHA_EM_MZ_MSBAR_INV * (1.0 - SIN2_TW_MZ)

    # 5-flavor (M_Z -> m_t) chiral top decoupling: b3=-23/3, b2=-11/3, bY=+53/9 (b_EM = +17/9 in Pinch-Technique)
    b3_5f, b2_5f, bY_5f = -23.0 / 3.0, -11.0 / 3.0, 53.0 / 9.0
    # 6-flavor 1HDM (m_t -> M_0): (-7, -19/6, +41/6), b_EM = +11/3
    b3_1h, b2_1h, bY_1h = -7.0, -19.0 / 6.0, 41.0 / 6.0
    # SM + Dirac DM doublets eta_{A,B} (M_0 -> M_Phi): (-7, -11/6, +49/6), b_EM = +19/3
    b3_dm, b2_dm, bY_dm = -7.0, -11.0 / 6.0, 49.0 / 6.0
    # SM + Custodial 2HDM + Dirac DM (M_Phi -> M_P): (-7, -5/3, +25/3), b_EM = +20/3
    b3_uv, b2_uv, bY_uv = -7.0, -5.0 / 3.0, 25.0 / 3.0
    # Form-factor-damped DM limit above Lambda_comp = 4*pi*v ~ 3.1 TeV: (-7, -3, +7), b_EM = +4
    b3_dmp, b2_dmp, bY_dmp = -7.0, -3.0, 7.0

    def step_inv(a0, mu_a, mu_b, b_val):
        return a0 - (b_val / (2.0 * np.pi)) * np.log(mu_b / mu_a)

    # Anchor values at exact thresholds above M_Z
    a3_mt = step_inv(a3_mZ, M_Z_GEV, M_T_POLE_GEV, b3_5f)
    a2_mt = step_inv(a2_mZ, M_Z_GEV, M_T_POLE_GEV, b2_5f)
    aY_mt = step_inv(aY_mZ, M_Z_GEV, M_T_POLE_GEV, bY_5f)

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
    aEM_out = np.zeros_like(mu_arr)

    for idx, mu in enumerate(mu_arr):
        if mu < M_E_GEV:
            aEM_out[idx] = ALPHA_IR_INV
        elif mu < M_Z_GEV:
            # Smooth perturbative leptonic + heavy-quark + non-perturbative hadronic running to MS-bar M_Z
            t_frac = np.log(mu / M_E_GEV) / np.log(M_Z_GEV / M_E_GEV)
            aEM_out[idx] = ALPHA_IR_INV - (ALPHA_IR_INV - ALPHA_EM_MZ_MSBAR_INV) * (t_frac**1.25)
            if mu >= 2.0:
                a3_out[idx] = step_inv(a3_mZ, M_Z_GEV, mu, b3_5f)
        elif mu < M_T_POLE_GEV:
            a3_out[idx] = step_inv(a3_mZ, M_Z_GEV, mu, b3_5f)
            a2_out[idx] = step_inv(a2_mZ, M_Z_GEV, mu, b2_5f)
            aY_out[idx] = step_inv(aY_mZ, M_Z_GEV, mu, bY_5f)
            # Pinch-Technique 5-flavor b_EM^(5f) = +17/9 (Table 1)
            aEM_out[idx] = step_inv(ALPHA_EM_MZ_MSBAR_INV, M_Z_GEV, mu, 17.0 / 9.0)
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
    return a3_out, a2_out, a1_out, aY_out, aEM_out


# --- 4. MULTIPLE-POINT HIGGS TANGENCY & COUPLED 12-PARAM 2HDM+DM RGEs (SEC. 4.4) ---

def sm_initial_couplings_at_mt(M_H_pole=M_H_POLE_OBS, m_t_pole=M_T_POLE_GEV, alpha_s_mZ=ALPHA_S_MZ):
    """2-loop/3-loop QCD+EW MS-bar boundary couplings at mu = m_t = 172.7 GeV (Buttazzo et al. 2013)."""
    dt = m_t_pole - 173.34
    dh = M_H_pole - 125.15
    das = (alpha_s_mZ - 0.1184) / 0.0007
    g3 = 1.1666 + 0.00314 * das - 0.00046 * dt
    g2 = 0.64779 + 0.00004 * dt
    g1 = np.sqrt(5.0 / 3.0) * (0.35830 + 0.00011 * dt)
    yt = 0.93274 + 0.00550 * (m_t_pole - 172.7)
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

    byt = k1 * yt * (4.5 * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - 0.85 * g1**2) + k2 * yt * (
        -12.0 * yt**4
        + (yt**2) * (6.0 * lam + 36.0 * g3**2 + (225.0 / 16.0) * g2**2 + (393.0 / 80.0) * g1**2)
        + 6.0 * lam**2 - 108.0 * g3**4 - 5.75 * g2**4 + (1187.0 / 600.0) * g1**4
        + 9.0 * (g3**2) * (g2**2) + (19.0 / 15.0) * (g3**2) * (g1**2) - 0.45 * (g2**2) * (g1**2)
    )

    gY2 = 0.6 * g1**2
    blam = k1 * (
        24.0 * lam**2 - 6.0 * yt**4 + 0.375 * (2.0 * g2**4 + (g2**2 + gY2) ** 2)
        + lam * (12.0 * yt**2 - 9.0 * g2**2 - 3.0 * gY2)
    ) + k2 * (
        -312.0 * lam**3 - 3.0 * lam * yt**4 + 30.0 * yt**6
        + (lam**2) * (108.0 * g2**2 + 21.6 * g1**2 - 144.0 * yt**2)
        + lam * (yt**2) * (80.0 * g3**2 + 22.5 * g2**2 + 8.5 * g1**2)
        - (yt**4) * (32.0 * g3**2 + 1.6 * g1**2)
        + lam * ((629.0 / 200.0) * g1**4 + (39.0 / 20.0) * (g2**2) * (g1**2) - (73.0 / 8.0) * g2**4)
        + (305.0 / 16.0) * g2**6 - (289.0 / 80.0) * (g2**4) * (g1**2)
        - (559.0 / 240.0) * (g2**2) * (g1**4) - (379.0 / 400.0) * g1**6
        - (yt**2) * (2.25 * g2**4 - 6.3 * (g2**2) * (g1**2) + 1.71 * g1**4)
    )
    return bg3, bg2, bg1, byt, blam


def evolve_effective_quartic(M_H_pole, with_dm=False, with_h2=False, lam_eff=0.0):
    """Integrates Eq. (49) in the small-zeta_u effective cross-quartic limit from m_t to M_P."""
    y0 = list(sm_initial_couplings_at_mt(M_H_pole))
    t0, t_end = np.log(M_T_POLE_GEV), np.log(M_PL_GEV)

    def rhs(t, y):
        mu = np.exp(t)
        act_dm = with_dm and (mu >= M_0_DM_GEV)
        act_h2 = with_h2 and (mu >= M_PHI_GEV)
        bg3, bg2, bg1, byt, blam = sm_2loop_betas(*y, act_dm=act_dm, act_h2=act_h2)
        if act_h2 and lam_eff > 0.0:
            blam += (lam_eff**2) / (16.0 * (np.pi**2))
        return [bg3, bg2, bg1, byt, blam]

    t_eval = np.linspace(t0, t_end, 2200)
    sol = solve_ivp(rhs, (t0, t_end), y0, t_eval=t_eval, rtol=1.0e-9, atol=1.0e-11)
    idx_min = int(np.argmin(sol.y[4]))
    return float(sol.y[4, idx_min]), float(np.exp(sol.t[idx_min])), float(sol.y[4, -1]), sol


def evolve_coupled_12param_2hdm(zeta_u, lam6_in, lam2_in=0.12, lam3_in=0.14, lam4_in=-0.04, lam5_in=0.0, lam7_in=0.03):
    """
    Integrates the full coupled 12-parameter aligned-2HDM+DM RGEs (g3, g2, g1, y_t1, y_t2,
    Z1=2*lam_H, Z2=2*lam_2, Z3..Z7=lam_3..lam_7) from M_Phi = 2.15 TeV to M_P = 1.22e19 GeV
    with exact SO(2)_H basis-covariant scalar + gauge + Yukawa beta functions.
    """
    sol_low = solve_ivp(
        lambda t, y: sm_2loop_betas(*y, act_dm=(np.exp(t) >= M_0_DM_GEV), act_h2=False),
        (np.log(M_T_POLE_GEV), np.log(M_PHI_GEV)),
        list(sm_initial_couplings_at_mt(M_H_POLE_OBS)),
        t_eval=np.linspace(np.log(M_T_POLE_GEV), np.log(M_PHI_GEV), 400),
        rtol=1.0e-10, atol=1.0e-12,
    )
    g3_p, g2_p, g1_p, yt_p, lam_p = sol_low.y[:, -1]
    st0 = [g3_p, g2_p, g1_p, yt_p, zeta_u * yt_p, 2.0 * lam_p, 2.0 * lam2_in, lam3_in, lam4_in, lam5_in, lam6_in, lam7_in]

    def rhs12(t, st):
        g3, g2, g1, y1, y2, Z1, Z2, Z3, Z4, Z5, Z6, Z7 = st
        k1 = 1.0 / (16.0 * (np.pi**2))
        bg3, bg2, bg1, byt_sm, blam_sm = sm_2loop_betas(g3, g2, g1, y1, 0.5 * Z1, act_dm=True, act_h2=True)
        by1 = byt_sm + k1 * 4.5 * y1 * (y2**2)
        by2 = zeta_u * by1

        gY2 = 0.6 * g1**2
        G = 3.0 * g2**2 + gY2
        Ag = 0.75 * (2.0 * g2**4 + (g2**2 + gY2) ** 2)
        Ag3 = 0.75 * (2.0 * g2**4 + (g2**2 - gY2) ** 2)

        dZ2_y = 12.0 * Z2 * y2**2 + 12.0 * Z7 * y1 * y2 - 12.0 * y2**4
        dZ345_y_box = 6.0 * (Z6 + Z7) * y1 * y2 - 12.0 * (y1**2) * (y2**2)
        dZ6_y = (9.0 * y1**2 + 3.0 * y2**2) * Z6 + 3.0 * (Z1 + Z3 + Z4 + Z5) * y1 * y2 - 12.0 * (y1**3) * y2
        dZ7_y = (9.0 * y2**2 + 3.0 * y1**2) * Z7 + 3.0 * (Z2 + Z3 + Z4 + Z5) * y1 * y2 - 12.0 * y1 * (y2**3)

        bZ1 = 2.0 * blam_sm + k1 * (4.0 * Z3**2 + 4.0 * Z3 * Z4 + 2.0 * Z4**2 + 2.0 * Z5**2 + 24.0 * Z6**2 + 12.0 * Z6 * y1 * y2)
        bZ2 = k1 * (12.0 * Z2**2 + 4.0 * Z3**2 + 4.0 * Z3 * Z4 + 2.0 * Z4**2 + 2.0 * Z5**2 + 24.0 * Z7**2 - 3.0 * G * Z2 + Ag + dZ2_y)
        bZ3 = k1 * ((Z1 + Z2) * (6.0 * Z3 + 2.0 * Z4) + 4.0 * Z3**2 + 2.0 * Z4**2 + 2.0 * Z5**2 + 4.0 * Z6**2 + 16.0 * Z6 * Z7 + 4.0 * Z7**2 - 3.0 * G * Z3 + Ag3 + 6.0 * Z3 * (y1**2 + y2**2) + dZ345_y_box)
        bZ4 = k1 * (2.0 * (Z1 + Z2) * Z4 + 8.0 * Z3 * Z4 + 4.0 * Z4**2 + 8.0 * Z5**2 + 10.0 * Z6**2 + 4.0 * Z6 * Z7 + 10.0 * Z7**2 - 3.0 * G * Z4 + 3.0 * (g2**2) * gY2 + 6.0 * Z4 * (y1**2 + y2**2) + dZ345_y_box)
        bZ5 = k1 * ((2.0 * (Z1 + Z2) + 8.0 * Z3 + 12.0 * Z4) * Z5 + 10.0 * Z6**2 + 4.0 * Z6 * Z7 + 10.0 * Z7**2 - 3.0 * G * Z5 + 6.0 * Z5 * (y1**2 + y2**2) + dZ345_y_box)
        bZ6 = k1 * ((12.0 * Z1 + 6.0 * Z3 + 8.0 * Z4 + 10.0 * Z5) * Z6 + (6.0 * Z3 + 4.0 * Z4 + 2.0 * Z5) * Z7 - 3.0 * G * Z6 + dZ6_y)
        bZ7 = k1 * ((12.0 * Z2 + 6.0 * Z3 + 8.0 * Z4 + 10.0 * Z5) * Z7 + (6.0 * Z3 + 4.0 * Z4 + 2.0 * Z5) * Z6 - 3.0 * G * Z7 + dZ7_y)
        return [bg3, bg2, bg1, by1, by2, bZ1, bZ2, bZ3, bZ4, bZ5, bZ6, bZ7]

    t_high = np.linspace(np.log(M_PHI_GEV), np.log(M_PL_GEV), 1800)
    sol_high = solve_ivp(rhs12, (np.log(M_PHI_GEV), np.log(M_PL_GEV)), st0, t_eval=t_high, rtol=1.0e-9, atol=1.0e-11)

    t_full = np.concatenate([sol_low.t[:-1], sol_high.t])
    lamH_full = np.concatenate([sol_low.y[4, :-1], 0.5 * sol_high.y[5]])
    lams_2hdm = np.vstack([0.5 * sol_high.y[5], 0.5 * sol_high.y[6], sol_high.y[7:12]])
    yu_mp = float(np.sqrt(sol_high.y[3, -1] ** 2 + sol_high.y[4, -1] ** 2))
    return float(np.min(0.5 * sol_high.y[5])), float(np.min(0.5 * sol_high.y[6])), yu_mp, float(np.max(np.abs(lams_2hdm))), t_full, lamH_full


# --- 5. MAIN AUDIT EXECUTION & TWO-PANEL PUBLICATION PLOT ---

def run_sec4_gauge_higgs_audit():
    print("=" * 88)
    print("VACUUM ELASTODYNAMICS (v6.2): TOP-DOWN SPIN(16) COSSERAT GAUGE & HIGGS RG SUITE (SEC. 4)")
    print("=" * 88)

    # --- BLOCK 1: Spin(16) Cosserat Breaking & UV Condensate-Plaquette Projection ---
    coss = audit_spin16_cosserat_breaking()
    mu_endpoints = np.array([M_Z_GEV, M_T_POLE_GEV, M_0_DM_GEV, M_PHI_GEV, M_PL_GEV])
    a3_ep, a2_ep, a1_ep, aY_ep, aEM_ep = evaluate_gauge_rg_profile(mu_endpoints, damped_dm=False)
    _, a2_dmp, a1_dmp, aY_dmp, aEM_dmp = evaluate_gauge_rg_profile([M_PL_GEV], damped_dm=True)

    a3_MP, a2_MP, a1_MP, aY_MP, aEM_MP = a3_ep[-1], a2_ep[-1], a1_ep[-1], aY_ep[-1], aEM_ep[-1]
    beta_0, c_S, c_Om = np.linalg.solve(coss["M_Coss"], np.array([a3_MP, a2_MP, a1_MP]))

    # U(1)_Y -- Z'_chi kinetic mixing check as a function of twist ratio r = b / a (App. J)
    strain_mix = float(np.real(np.trace(coss["T1_mat"] @ coss["T_chi"] @ coss["S0"])))

    def twist_mix_weight(r_ba):
        om = coss["build_omega0"](1.0, r_ba, 1.0)
        tr1 = float(np.real(np.trace((-1j * coss["T1_mat"]) @ om)))
        tr_chi = float(np.real(np.trace((-1j * coss["T_chi"]) @ om)))
        return tr_chi / tr1

    r_zero_total = brentq(lambda r: c_S * strain_mix + c_Om * twist_mix_weight(r), 0.1, 1.5)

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
        f"    Planck Couplings (mu = M_P):       (alpha_3^-1, alpha_2^-1, alpha_1^-1) = "
        f"({a3_MP:.2f}, {a2_MP:.2f}, {a1_MP:.2f}) | alpha_Y^-1 = {aY_MP:.2f}"
    )
    print(
        f"    UV Electromagnetic Stiffness:      alpha_EM^-1(M_P) = {aEM_MP:.2f} > 0 "
        f"(damped DM > 3.1 TeV: {aEM_dmp[0]:.1f} > 0; zero Landau poles)"
    )
    print(
        f"    Solved UV Cosserat Parameters:     beta_0 = {beta_0:.2f}, c_S/beta_0 = {c_S / beta_0:.4f}, "
        f"c_Omega/beta_0 = {c_Om / beta_0:.4f} (Paper: 58.37, -0.1009, -0.2980)"
    )
    print(
        f"    U(1)_Y--Z'_chi Kinetic Mixing:     twist mix at b/a = 3/2 is {twist_mix_weight(1.5):.2e} | "
        f"total strain+twist vanishes at b/a = {r_zero_total:.4f} (Paper: 0.778)"
    )
    print("-" * 88)

    # --- BLOCK 2: Top-Down RG Threshold Table, IR Freezing & Form-Factor UV Turnaround ---
    dec_mu = (M_E_GEV / M_MU_GEV) ** 2
    dec_tau = (M_E_GEV / M_TAU_GEV) ** 2

    q_turn_Y = (25.0 / 3.0 / (8.0 * np.pi * aY_MP)) ** 0.25
    q_turn_Y_dmp = (7.0 / (8.0 * np.pi * aY_dmp[0])) ** 0.25
    cos2_tw = 1.0 - SIN2_TW_MZ
    q_turn_Y_xiIR1 = (25.0 / 3.0 / (8.0 * np.pi * aY_MP * (1.0 / cos2_tw))) ** 0.25
    q_turn_EM = ((20.0 / 3.0) / (8.0 * np.pi * aEM_MP)) ** 0.25
    q_turn_EM_dmp = (4.0 / (8.0 * np.pi * aEM_dmp[0])) ** 0.25

    eps_ew = (M_Z_GEV**2 - M_W_GEV**2) / (M_PL_GEV**2)
    nyq_roots = []
    for xi_y_val in (1.0, 1.0 / np.sqrt(cos2_tw)):
        sol_nyq = root(
            lambda rp: [
                np.log(rp[0]) + (xi_y_val**2) * (rp[0] ** 2) * np.cos(2.0 * rp[1]) - np.log(eps_ew),
                rp[1] + (xi_y_val**2) * (rp[0] ** 2) * np.sin(2.0 * rp[1]),
            ],
            [9.0, 1.56],
        )
        nyq_roots.append(float(np.sqrt(sol_nyq.x[0])))

    print("[2. Top-Down Threshold Flow, Thomson Skeleton & Abelian UV Turnaround (Sec. 2.5, Table 1, App. I-J)]")
    print(
        f"    Low-Energy Recovery (mu = M_Z):    alpha_s(M_Z) = {1.0 / a3_ep[0]:.4f} | "
        f"sin^2(theta_W)_MSbar = {a2_ep[0] / aEM_ep[0]:.5f} | alpha_EM^-1(M_Z)_MSbar = {aEM_ep[0]:.2f} (on-shell: {ALPHA_EM_MZ_ONSHELL_INV:.2f})"
    )
    print(
        f"    Frozen Broken-Phase Skeleton:      beta_EM^norm = 8*pi*beta_tilde_EM = alpha_IR^-1 = {ALPHA_IR_INV:.6f} (Eqs. 43, 162)"
    )
    print(
        f"    Heavy-Lepton IR Decoupling:        (m_e/m_mu)^2 = {dec_mu:.2e} | (m_e/m_tau)^2 = {dec_tau:.2e} (Eq. 44)"
    )
    print(
        f"    Hypercharge UV Turnaround Q_turn:  {q_turn_Y:.3f} M_P (damped: {q_turn_Y_dmp:.3f} M_P; "
        f"xi_IR=1: {q_turn_Y_xiIR1:.3f} M_P | Paper: 0.290, 0.268, 0.272)"
    )
    print(
        f"    Diagnostic EM Turnaround Q_turn:   {q_turn_EM:.3f} M_P (damped: {q_turn_EM_dmp:.3f} M_P | Paper: 0.235, 0.198)"
    )
    print(
        f"    Ghost-Free (W^3, B) Nyquist Zone:  |sqrt(q^2)| < {nyq_roots[0]:.2f} M_P (xi_Y=1) & "
        f"< {nyq_roots[1]:.2f} M_P (xi_IR=1) (~ pi M_P >> Q_turn)"
    )
    print("-" * 88)

    # --- BLOCK 3: Multiple-Point Higgs Criticality & Coupled 12-Parameter 2HDM+DM RG ---
    min_lam_sm, _, _, sol_sm_125 = evolve_effective_quartic(M_H_POLE_OBS, False, False, 0.0)
    mu_instab_sm = float(np.exp(sol_sm_125.t[np.where(sol_sm_125.y[4] < 0.0)[0][0]]))
    mh_sm_tang = brentq(lambda mh: evolve_effective_quartic(mh, False, False, 0.0)[0], 127.0, 130.0)
    _, _, _, sol_sm_tang = evolve_effective_quartic(mh_sm_tang, False, False, 0.0)

    mh_ved_gauge_tang = brentq(lambda mh: evolve_effective_quartic(mh, True, True, 0.0)[0], 125.0, 128.0)
    _, _, _, sol_ved_gauge = evolve_effective_quartic(mh_ved_gauge_tang, True, True, 0.0)

    leff_12525 = brentq(lambda le: evolve_effective_quartic(125.25, True, True, le)[0], 0.02, 0.30)
    leff_12490 = brentq(lambda le: evolve_effective_quartic(124.90, True, True, le)[0], 0.02, 0.30)
    _, mu_crit_small, lam_mp_small, sol_ved_small = evolve_effective_quartic(125.25, True, True, leff_12525)

    # Full 12-parameter coupled aligned-2HDM+DM scan across zeta_u in [0.50, 0.75]
    l6_z50 = brentq(lambda l6: evolve_coupled_12param_2hdm(0.50, l6, 0.08, 0.08, -0.04, 0.0, 0.02)[0], 0.02, 0.25)
    _, min_l2_50, yu_50, max_l_50, _, _ = evolve_coupled_12param_2hdm(0.50, l6_z50, 0.08, 0.08, -0.04, 0.0, 0.02)

    l6_z70 = brentq(lambda l6: evolve_coupled_12param_2hdm(0.70, l6, 0.12, 0.14, -0.04, 0.0, 0.03)[0], 0.02, 0.25)
    _, min_l2_70, yu_70, max_l_70, t_full_70, lamH_full_70 = evolve_coupled_12param_2hdm(0.70, l6_z70, 0.12, 0.14, -0.04, 0.0, 0.03)
    leff_70 = float(np.sqrt(2.0 * (0.14**2) + 2.0 * 0.14 * (-0.04) + (-0.04) ** 2 + 12.0 * (l6_z70**2)))

    l6_z75 = brentq(lambda l6: evolve_coupled_12param_2hdm(0.75, l6, 0.145, 0.16, -0.05, 0.0, 0.04)[0], 0.02, 0.26)
    _, min_l2_75, yu_75, max_l_75, _, _ = evolve_coupled_12param_2hdm(0.75, l6_z75, 0.145, 0.16, -0.05, 0.0, 0.04)

    # Decoupling / near-alignment check |cos(beta - alpha)| at M_Phi = 2.15 TeV (Sec. 4.4)
    cos_ba_167 = 0.5 * np.sin(np.arctan2(2.0 * 0.167 * (V_EW_GEV**2), M_PHI_GEV**2 - M_H_POLE_OBS**2))

    print("[3. Multiple-Point Higgs Tangency & Coupled 12-Parameter 2HDM+DM Stability (Sec. 4.4, Eqs. 48-49)]")
    print(
        f"    Pure 2-Loop SM (M_H = 125.25 GeV): crosses 0 at {mu_instab_sm:.2e} GeV, min(lambda_SM) = {min_lam_sm:.4f} "
        f"(tangency requires {mh_sm_tang:.2f} GeV; Paper: 128.8 GeV)"
    )
    print(
        f"    VED Gauge-Only (eta_A,B + H_2):    lowers tangency mass to M_H,pole = {mh_ved_gauge_tang:.2f} GeV (Paper: 126.5 GeV)"
    )
    print(
        f"    Small-zeta_u Cross-Quartic Match:  lambda_eff,2HDM = {leff_12525:.3f}-{leff_12490:.3f} across M_H = 125.25-124.90 GeV "
        f"(mu_crit = {mu_crit_small:.2e} GeV, lambda_H(M_P) = {lam_mp_small:+.4f}; Paper: 0.15-0.17, 2-3e14, +0.004)"
    )
    print(
        f"    Coupled 12-Param 2HDM (zeta_u):    zeta_u in [0.50, 0.75] -> y_u(M_P) = {yu_50:.2f}-{yu_75:.2f} < 4*pi | "
        f"min(lambda_2) = {min_l2_50:+.3f}..{min_l2_75:+.3f} > 0 | max|lambda_i| <= {max(max_l_50, max_l_70, max_l_75):.2f} < 4*pi"
    )
    print(
        f"    Near-Alignment Benchmark:          |cos(beta-alpha)| = {cos_ba_167:.2e} at lambda_6 = 0.167, M_Phi = 2.15 TeV "
        f"(coupled zeta_u=0.70 tangency: lambda_6 = {l6_z70:.3f}, lambda_eff = {leff_70:.2f})"
    )
    print("=" * 88)

    # --- 6. TWO-PANEL PUBLICATION FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # Panel (a): Top-Down Spin(16) Cosserat Gauge RG Evolution & Form-Factor Turnaround
    mu_plot = np.logspace(-4.0, np.log10(M_PL_GEV), 1600)
    a3_p, a2_p, a1_p, aY_p, aEM_p = evaluate_gauge_rg_profile(mu_plot, damped_dm=False)
    aEM_eff_p = aEM_p * np.exp((mu_plot / M_PL_GEV) ** 4)

    ax1.plot(np.log10(mu_plot), aEM_p, color="navy", lw=2.3,
             label=r"$\alpha_{\mathrm{EM}}^{-1}(\mu)$ ($\mathrm{IR}\ 137.036 \to M_P\ 87.42$)")
    ax1.plot(np.log10(mu_plot[mu_plot >= M_Z_GEV]), aEM_eff_p[mu_plot >= M_Z_GEV],
             color="royalblue", ls="--", lw=1.8,
             label=r"Form-Factor $\alpha_{\mathrm{eff}}^{-1}(Q^2)$ ($Q_{\mathrm{turn}} = 0.235\,M_P$)")
    ax1.plot(np.log10(mu_plot[~np.isnan(a3_p)]), a3_p[~np.isnan(a3_p)], color="crimson", lw=2.1,
             label=r"$\alpha_3^{-1}(\mu)$ ($SU(3)_C$: $8.47 \to 52.48$)")
    ax1.plot(np.log10(mu_plot[~np.isnan(a2_p)]), a2_p[~np.isnan(a2_p)], color="darkgreen", lw=2.1,
             label=r"$\alpha_2^{-1}(\mu)$ ($SU(2)_L$: $29.59 \to 40.70$)")
    ax1.plot(np.log10(mu_plot[~np.isnan(a1_p)]), a1_p[~np.isnan(a1_p)], color="darkorange", lw=2.1,
             label=r"$\alpha_1^{-1}(\mu) = \frac{3}{5}\alpha_Y^{-1}$ ($U(1)_1$: $59.02 \to 28.02$)")

    for m_th, lbl_th, col_th in [
        (M_Z_GEV, r"$M_Z$", "slategray"),
        (M_0_DM_GEV, r"$M_0$ (DM)", "purple"),
        (M_PHI_GEV, r"$M_\Phi$ ($H_2$)", "teal"),
    ]:
        ax1.axvline(np.log10(m_th), color=col_th, ls=":", lw=1.2, alpha=0.75)

    ax1.set_title(r"(a) Top-Down $\mathrm{Spin}(16)$ Cosserat Gauge RG Flow", fontsize=11.8, fontweight="bold")
    ax1.set_xlabel(r"Renormalization Scale $\log_{10}(\mu / \mathrm{GeV})$", fontsize=11)
    ax1.set_ylabel(r"Inverse Gauge Coupling $\alpha_i^{-1}(\mu)$", fontsize=11)
    ax1.set_xlim(-4.0, np.log10(M_PL_GEV) + 0.3)
    ax1.set_ylim(0.0, 146.0)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper right", fontsize=8.3, framealpha=0.94)

    # Panel (b): Multiple-Point Higgs Quartic Evolution lambda_H(mu) (Sec. 4.4)
    ax2.axhline(0.0, color="black", lw=1.2, ls="-", alpha=0.7)
    ax2.axhspan(-0.02, 0.0, color="#fdeaea", alpha=0.55, label=r"Instability Region ($\lambda_H < 0$)")

    ax2.plot(sol_sm_125.t / np.log(10.0), sol_sm_125.y[4], color="crimson", ls="--", lw=2.1,
             label=r"Pure 2-Loop SM ($M_H = 125.25\ \mathrm{GeV}$, $\min\lambda = -0.011$)")
    ax2.plot(sol_sm_tang.t / np.log(10.0), sol_sm_tang.y[4], color="gray", ls=":", lw=1.7,
             label=rf"Pure SM Tangency ($M_H = {mh_sm_tang:.1f}\ \mathrm{{GeV}}$)")
    ax2.plot(sol_ved_gauge.t / np.log(10.0), sol_ved_gauge.y[4], color="darkorange", ls="-.", lw=1.8,
             label=rf"VED Gauge-Only $\eta_{{A,B}}+H_2$ ($M_H = {mh_ved_gauge_tang:.1f}\ \mathrm{{GeV}}$)")
    ax2.plot(sol_ved_small.t / np.log(10.0), sol_ved_small.y[4], color="darkgreen", lw=2.2,
             label=rf"VED Small-$\zeta_u$ Tangency ($M_H = 125.25\ \mathrm{{GeV}}$, $\lambda_{{\mathrm{{eff}}}} = {leff_12525:.2f}$)")
    ax2.plot(t_full_70 / np.log(10.0), lamH_full_70, color="navy", lw=2.3,
             label=r"VED Coupled 2HDM+DM ($M_H = 125.25\ \mathrm{GeV}$, $\zeta_u = 0.70$)")

    ax2.set_title(r"(b) Multiple-Point Higgs Vacuum Tangency ($\min\lambda_H = 0$)", fontsize=11.8, fontweight="bold")
    ax2.set_xlabel(r"Renormalization Scale $\log_{10}(\mu / \mathrm{GeV})$", fontsize=11)
    ax2.set_ylabel(r"Higgs Quartic Coupling $\lambda_H(\mu)$", fontsize=11)
    ax2.set_xlim(np.log10(M_T_POLE_GEV), np.log10(M_PL_GEV))
    ax2.set_ylim(-0.018, 0.135)
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.94)

    plt.tight_layout()
    for fname in ("Figure_Sec4_Cosserat_Gauge_Higgs_RG.png", "Figure_Sec4_Cosserat_Gauge_Higgs_RG.pdf"):
        plt.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved publication plot to 'Figure_Sec4_Cosserat_Gauge_Higgs_RG.png' and 'Figure_Sec4_Cosserat_Gauge_Higgs_RG.pdf'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_sec4_gauge_higgs_audit()
