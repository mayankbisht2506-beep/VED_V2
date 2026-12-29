#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

import itertools
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
import matplotlib
import matplotlib.pyplot as plt

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v12): SECTION 5, 6.4 & 9.2 VALIDATION SUITE
# Dedicated Standalone Validation Module (Canonical Repo Name:
#   ved_sec5_6_9_domain_wall_qcd_spinodal_audit.py)
# Synchronized with main_updated_v6_8-v12.tex:
#   - Sec. 2.6, Sec. 3.4, Sec. 5.1 & App. B.4/H.1: Deductive N = 3 Inner-U(3)_fam
#     Domain-Wall Truncation, Computed Lee-Wick Branch-Point Ceiling (M_0,crit =
#     0.5885), Bulk Continuum Gap (M_bulk = 0.7557 M_P at M_0 = 0.5), & 4D
#     Hurwitz-D4 71-Doubler Bulk Gapping (W/r_W in {4, 9/2, 14/3, 16/3} >= 4)
#   - Sec. 5.1 (Eqs. 45-46) & App. G.1/H.2: Equal-Time Simple Cubic {100}<010>
#     Frenkel Spinodal Capacity (tau_crit = 1/(2*pi) = 0.159155, zeta_sat =
#     tau_crit*(1 - 2*alpha_IR) = 0.156832) & Thick-Seam Cabibbo Ansatz Scope
#   - Sec. 5.2-5.3 (Eq. 47): 1-Loop 2HDM + QCD Georgi-Jarlskog Running (3*m_tau/m_mu
#     = 50.45 -> Type-II ~ 41.8-42.1, Pure-QCD ~ 43.2-44.6, Type-I ~ 51.8-56.0) &
#     Aligned-2HDM 1-Loop Leveille + 2-Loop Barr-Zee Lepton (g - 2) Bounds across
#     BOTH Type-I (<= 0.75) and Type-II (tan(beta) <= 2.0: |Delta a_mu| <= 2.40e-12,
#     |Delta a_e| <= 5.61e-17) plus Generalized Lepton Alignment (|zeta_l| <= 15)
#   - Sec. 6.4 (Eq. 49, Table 2), Sec. 8.8.3, Sec. 9.2 (Eq. 115) & Sec. 9.5:
#     Planck-vs.-QCD Scale Separation, EMC Bag Swelling, Neutron-Star Quark-Bag
#     Deconfinement (Regime 1: 5.36-6.74 n_0, S_QCD -> 0; Regime 2 Brown-Rho Fold:
#     5.28-6.00 n_0, S_QCD = 1/sqrt(5)), & Figure 1 (Figure1_Stress.png/.pdf)
# =============================================================================

# --- 1. FUNDAMENTAL TOPOLOGICAL, GAUGE & NUCLEAR INVARIANTS (v6.8-v12) ---

ALPHA_IR_INV = 137.035999                            # Frozen Thomson RG endpoint (Sec. 4.1, Eq. 38)
ALPHA_IR = 1.0 / ALPHA_IR_INV
TAU_CRIT = 1.0 / (2.0 * np.pi)                       # SC {100}<010> Frenkel spinodal limit ~ 0.159155 (Eqs. 4, 45)
PAIR_POL_MARGIN = 1.0 - 2.0 * ALPHA_IR               # Pair-polarization margin 1 - 2*alpha_IR ~ 0.985405 (Sec. 5.1)
ZETA_SAT = TAU_CRIT * PAIR_POL_MARGIN                # Vacuum interfacial saturation capacity ~ 0.156832 (Eq. 46)
DELTA_OMEGA_PIN = ZETA_SAT / 3.0                     # 3D pinned dislocation counter-load ~ 0.052277 (Sec. 7.2.3, Eq. 76)
SIN_THETA_C = 0.225                                  # Static SU(4)_fam -> U(3)_fam Cabibbo anchor (Eq. 69, App. H.2)
Z_TRANS, DELTA_Z = 0.641, 0.082                      # Percolation jamming crossover & width (Eqs. 14, 107)

# Physical Planck, Electroweak & Lepton/Quark Reference Anchors (Sec. 1.2)
M_P_GEV = 1.2209e19                                  # Unreduced Planck mass anchor (GeV, Sec. 1.2)
MU_0_PA = 4.63e113                                   # Intra-grain Planck shear modulus (Pa, Eq. 5)
V_EW_GEV = 246.22                                    # Electroweak Higgs VEV (GeV, Sec. 4.2)
M_T_GEV = 172.7                                      # Top-quark pole mass (GeV)
M_B_GEV = 4.18                                       # Bottom-quark MS-bar mass m_b(m_b) (GeV)
M_0_DM_GEV = 1002.4                                  # Symmetric-phase Dirac DM doublet threshold (GeV, Sec. 6.6)
M_PHI_2HDM_GEV = 2150.0                              # Heavy custodial 2HDM mass benchmark (GeV, Sec. 4.4 & 5.3)
M_E_MEV, M_MU_MEV, M_TAU_MEV = 0.51099895, 105.6583755, 1776.86

# Nuclear Saturation & Confining QCD Valence-Bag Benchmarks (Sec. 6.4, 9.2, 9.5)
N_0_FM3 = 0.16                                       # Nuclear saturation number density (fm^-3)
RHO_0_GCM3 = 2.7e14                                  # Nuclear saturation mass density (g cm^-3)
D_0_FM = N_0_FM3 ** (-1.0 / 3.0)                     # Equilibrium internucleon spacing ~ 1.8420 fm
R_WS_0_FM = (3.0 / (4.0 * np.pi * N_0_FM3)) ** (1.0 / 3.0)  # Saturation Wigner-Seitz radius ~ 1.1427 fm
B_QCD_MEV_FM3 = 80.0                                 # Representative chiral-bag pressure (60-100 MeV fm^-3)
MEV_FM3_TO_PA = 1.602176634e32                       # 1 MeV fm^-3 in Pascals

# Regime 1 (Vector/Pauli-quenched saturation-matched valence bag) & Regime 2 (Brown-Rho little-bag)
R_BAG_N0_MIN_FM, R_BAG_N0_BENCH_FM, R_BAG_N0_MAX_FM = 0.605, 0.641, 0.653
R_CORE0_BR_MIN_FM, R_CORE0_BR_BENCH_FM, R_CORE0_BR_MAX_FM = 0.460, 0.470, 0.480


# --- 2. FRENKEL-KONTOROVA SPINODAL & QCD BAG EQUILIBRIUM FUNCTIONS ---

def restoring_stress(gamma_true):
    """Periodic sinusoidal Frenkel restoring shear stress: tau / mu = sin(2*pi*gamma_true) / (2*pi)."""
    return np.sin(2.0 * np.pi * np.asarray(gamma_true, dtype=float)) / (2.0 * np.pi)


def equilibrium_true_strain(tau_tilde):
    """True displacement strain gamma_true(tau_tilde) = arcsin(2*pi*tau_tilde) / (2*pi)."""
    arg = 2.0 * np.pi * np.asarray(tau_tilde, dtype=float)
    out = np.full_like(arg, np.nan, dtype=float)
    valid = np.abs(arg) <= 1.0
    out[valid] = np.arcsin(arg[valid]) / (2.0 * np.pi)
    return out.item() if np.ndim(tau_tilde) == 0 else out


def tangent_stiffness(tau_tilde):
    """Normalized spinodal tangent stiffness: S(tau_tilde) = sqrt(1 - (2*pi*tau_tilde)^2) (Eq. 45)."""
    arg = 2.0 * np.pi * np.asarray(tau_tilde, dtype=float)
    out = np.full_like(arg, np.nan, dtype=float)
    valid = np.abs(arg) <= 1.0
    out[valid] = np.sqrt(1.0 - arg[valid] ** 2)
    return out.item() if np.ndim(tau_tilde) == 0 else out


def wigner_seitz_radius(n_b_fm3):
    """Wigner-Seitz cell radius R_WS(n_B) = (3 / (4*pi*n_B))^(1/3)."""
    return (3.0 / (4.0 * np.pi * np.asarray(n_b_fm3, dtype=float))) ** (1.0 / 3.0)


def solve_in_medium_bag_ratio(x_vac, x_upper=2.0 / np.sqrt(5.0)):
    """
    Solves self-consistent mean-field confining-bag swelling x * (1 - x^2)^(1/8) = x_vac
    for x = R_bag(n_B) / R_WS(n_B), where R_bag = R_bag,0 * S_QCD^(-1/4) and S_QCD = sqrt(1 - x^2).
    """
    f_max = (2.0 / np.sqrt(5.0)) * (0.2 ** 0.125)
    if x_vac > f_max:
        return np.nan
    if np.isclose(x_vac, f_max):
        return x_upper
    return brentq(lambda x: x * ((1.0 - x ** 2) ** 0.125) - x_vac, 0.0, x_upper)


# --- 3. AUDIT A: DEDUCTIVE N = 3 INNER-U(3)_FAM DOMAIN-WALL & HURWITZ-D4 DOUBLERS ---

def run_domain_wall_triality_audit(r_wilson=1.0, m0_triplet=0.5, m0_singlet=-0.5, l_slab=221):
    print("\n=== AUDIT A: DEDUCTIVE N = 3 INNER-U(3)_FAM DOMAIN-WALL & 71-DOUBLER SPECTRUM (Sec. 5.1 & App. B.4) ===")

    # 1. Verify inner symplectic SU(4)_fam -> U(3)_fam spinor branching 4 -> 3_(-1/2) (+) 1_(+3/2)
    # under 3-plane twist Omega_fam^(0) = c*(J_2 (+) J_2 (+) J_2) (distinct from outer Out(so(8)) triality)
    spinor_weights = [s for s in itertools.product([-0.5, 0.5], repeat=3) if s[0] * s[1] * s[2] > 0]
    q_fam_eigs = sorted([sum(w) for w in spinor_weights])
    n_triplet = sum(1 for q in q_fam_eigs if np.isclose(q, -0.5))
    n_singlet = sum(1 for q in q_fam_eigs if np.isclose(q, +1.5))

    # 2. Construct the 24 minimal vectors Phi_24 of Hurwitz-D4 (|delta| = 1 in l_P units)
    phi_24 = []
    for mu in range(4):
        for sgn in (-1.0, 1.0):
            v = np.zeros(4)
            v[mu] = sgn
            phi_24.append(v)
    for signs in itertools.product((-0.5, 0.5), repeat=4):
        phi_24.append(np.array(signs))
    phi_24 = np.array(phi_24)  # shape (24, 4)

    # Verify Venkov 4D spherical 5-design 2nd- and 4th-moment identities (Eq. 9)
    m2 = phi_24.T @ phi_24
    m2_err = float(np.max(np.abs(m2 - 6.0 * np.eye(4))))
    m4_err = 0.0
    for a, b, c, d in itertools.product(range(4), repeat=4):
        lhs = np.sum(phi_24[:, a] * phi_24[:, b] * phi_24[:, c] * phi_24[:, d])
        rhs = (int(a == b) * int(c == d)
               + int(a == c) * int(b == d)
               + int(a == d) * int(b == c))
        m4_err = max(m4_err, float(abs(lhs - rhs)))

    # 3. Vectorized enumeration of all 72 naive Dirac zeroes in the unfolded 24-cell Brillouin zone
    # Reciprocal lattice of Lambda_D4^Hur = Z^4 U (Z + 1/2)^4 is even-sum 2*pi * D4 (det = 2 * (2*pi)^4).
    # Analytically, S_mu(k) = (1/3)*sin(k_mu/2)*[2*cos(k_mu/2) + 4*prod_{nu!=mu} cos(k_nu/2)] = 0
    # restricts all continuum roots on R^4 to k_mu in {0, pi, +-pi/2, +-2*pi/3} mod 2*pi (exact multiples of pi/6).
    b_rec = 2.0 * np.pi * np.array([
        [2, 1, 1, 1],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=float)
    b_rec_inv = np.linalg.inv(b_rec)

    g0, g1, g2, g3 = np.meshgrid(np.arange(24), np.arange(12), np.arange(12), np.arange(12), indexing="ij")
    k_mesh = (np.pi / 6.0) * np.stack([g0.ravel(), g1.ravel(), g2.ravel(), g3.ravel()], axis=1)
    phases = k_mesh @ phi_24.T
    s_vecs = (np.sin(phases) @ phi_24) / 6.0
    zero_mask = np.linalg.norm(s_vecs, axis=1) < 1.0e-10
    k_zeros = k_mesh[zero_mask]

    seen_keys = set()
    zero_wilson_shifts = []
    for k in k_zeros:
        u = b_rec_inv @ k
        u = u - np.floor(u + 1.0e-9)
        u[np.isclose(u, 1.0, atol=1.0e-7)] = 0.0
        key = tuple(np.round(u, 5))
        if key not in seen_keys:
            seen_keys.add(key)
            w_shift = (r_wilson / 6.0) * np.sum(1.0 - np.cos(phi_24 @ k))
            zero_wilson_shifts.append(w_shift)

    zero_wilson_shifts = np.sort(np.array(zero_wilson_shifts))
    n_phys_zeros = int(np.sum(zero_wilson_shifts < 1.0e-9))
    doubler_shifts = zero_wilson_shifts[zero_wilson_shifts >= 1.0e-9]
    unique_shifts, counts = np.unique(np.round(doubler_shifts / r_wilson, 4), return_counts=True)

    # 4. Direct calculation of Lee-Wick branch-point ceiling M_{0,crit} and bulk continuum gap M_bulk
    # from the k_vec = 0, k_4 = i*E Hurwitz-D4 Shamir domain-wall dispersion (Sec. 2.6, Sec. 3.4 & App. B.4.1):
    es_dense = np.linspace(0.0, 2.5, 20000)
    s4_d = (np.sinh(es_dense) + 4.0 * np.sinh(0.5 * es_dense)) / 3.0
    w_d = -(r_wilson / 3.0) * ((np.cosh(es_dense) - 1.0) + 8.0 * (np.cosh(0.5 * es_dense) - 1.0))
    m0_crit = float(np.max(s4_d + w_d))                      # 0.58853 (~0.589)

    def _b_at_energy(e_val):
        return (1.0 - m0_triplet) - (r_wilson / 3.0) * ((np.cosh(e_val) - 1.0) + 8.0 * (np.cosh(0.5 * e_val) - 1.0))

    def _cosh_alpha_minus_1(e_val):
        b_v = _b_at_energy(e_val)
        s4_v = (np.sinh(e_val) + 4.0 * np.sinh(0.5 * e_val)) / 3.0
        return (1.0 + b_v ** 2 - s4_v ** 2) / (2.0 * b_v) - 1.0

    e_b0 = float(brentq(_b_at_energy, 0.01, 2.0))
    m_bulk_mp = float(brentq(_cosh_alpha_minus_1, 0.01, e_b0 - 1.0e-4))  # 0.7557 M_P (~0.756 M_P)

    b_min_triplet = 1.0 - m0_triplet
    b_min_singlet = 1.0 - m0_singlet
    mu_dw = -np.log(1.0 - m0_triplet)                        # ln(2) ~ 0.693147 at M_0 = 1/2
    dirac_leak_ev = float((M_P_GEV * 1.0e9) * np.exp(-mu_dw * l_slab))

    assert n_triplet == 3 and n_singlet == 1
    assert m2_err < 1.0e-14 and m4_err < 1.0e-14
    assert n_phys_zeros == 1 and len(doubler_shifts) == 71 and np.min(doubler_shifts) >= 4.0 * r_wilson - 1.0e-12
    assert 0.588 < m0_crit < 0.590 and 0.755 < m_bulk_mp < 0.757
    assert 0.0 < m0_triplet <= 0.585 < m0_crit and m0_singlet < 0.0 and dirac_leak_ev < 1.0e-30

    print(f"[-] SU(4)_fam -> U(3)_fam Q_fam:    {q_fam_eigs} -> {n_triplet}x(-1/2) [3_(-1/2)] (+) {n_singlet}x(+3/2) [1_(+3/2)]")
    print(f"[-] Venkov 4D 5-Design Max Error:   2nd-moment = {m2_err:.1e} | 4th-moment = {m4_err:.1e}")
    print(f"[-] Unfolded 24-Cell BZ Zeros:      {len(zero_wilson_shifts)} total ({n_phys_zeros} physical k=0 + {len(doubler_shifts)} doublers)")
    shift_summary = ", ".join(f"{val:.4f} (x{cnt})" for val, cnt in zip(unique_shifts, counts))
    print(f"[-] 71-Doubler Wilson Shifts W/r_W: {shift_summary} [min = {np.min(doubler_shifts):.4f} >= 4]")
    print(
        f"[-] Slab Window, Lee-Wick & Gap:    M_0(-1/2) = {m0_triplet:.2f} < M_0,crit = {m0_crit:.4f} (< 2/3), "
        f"M_bulk = {m_bulk_mp:.4f} M_P, min B_3 = {b_min_triplet:.2f} > 0, min B_1 = {b_min_singlet:.2f} > 0"
    )
    print(f"[-] Mirror Overlap (L_s = {l_slab}):     M_P * exp(-mu_DW * L_s) = {dirac_leak_ev:.2e} eV << 1e-30 eV (N = {n_triplet} Chiral Families)")


# --- 4. AUDIT B: INTERFACIAL SPINODAL CAPACITY, GEORGI-JARLSKOG RG & 2HDM (g - 2) ---

def _barr_zee_f(z):
    val, _ = quad(
        lambda x: (0.5 * z) * (1.0 - 2.0 * x * (1.0 - x)) / (x * (1.0 - x) - z) * np.log(x * (1.0 - x) / z),
        0.0, 1.0,
    )
    return float(val)


def _barr_zee_g(z):
    val, _ = quad(
        lambda x: (0.5 * z) / (x * (1.0 - x) - z) * np.log(x * (1.0 - x) / z),
        0.0, 1.0,
    )
    return float(val)


def _leveille_1loop_2hdm(m_lep_gev, m_phi_gev, zeta_l_val):
    """Exact 1-loop Leveille (1978) Yukawa contribution from degenerate custodial H^0 + A^0 + H^pm."""
    eps = (m_lep_gev / m_phi_gev) ** 2
    i_h, _ = quad(lambda x: (x ** 2) * (2.0 - x) * eps / (eps * (x ** 2) + (1.0 - x)), 0.0, 1.0)
    i_a, _ = quad(lambda x: -(x ** 3) * eps / (eps * (x ** 2) + (1.0 - x)), 0.0, 1.0)
    i_c, _ = quad(lambda x: -x * (1.0 - x) * eps / (1.0 - eps * (1.0 - x)), 0.0, 1.0)
    return float(((m_lep_gev / V_EW_GEV) ** 2) * ((zeta_l_val ** 2) / (8.0 * np.pi ** 2)) * (i_h + i_a + i_c))


def _georgi_jarlskog_rg_ratio(zeta_u, zeta_d, r_low_qcd):
    """
    Integrates Sec. 5.2's 1-loop 2HDM top-Yukawa running of ln(y_b / y_s):
      16*pi^2 * d ln(y_b / y_s) / d ln(mu) = [0.5*(1 + zeta_u^2) - 2*(1 + zeta_u*zeta_d)] * y_t^2
    from M_P down to m_t = 172.7 GeV, multiplied by low-energy 4-loop QCD m_b(m_b)/m_b(2 GeV).
    """
    g3_0, g2_0, g1_0, yt_0 = 1.1651, 0.6478, 0.4625, 0.9327
    k1 = 1.0 / (16.0 * (np.pi ** 2))

    def rhs(t, y):
        g3, g2, g1, yt, ln_r = y
        mu = np.exp(t)
        dm = mu >= M_0_DM_GEV
        h2 = mu >= M_PHI_2HDM_GEV
        b3 = -7.0
        b2 = -19.0 / 6.0 + (4.0 / 3.0 if dm else 0.0) + (1.0 / 6.0 if h2 else 0.0)
        b1 = 41.0 / 10.0 + (4.0 / 5.0 if dm else 0.0) + (1.0 / 10.0 if h2 else 0.0)
        zu_eff = zeta_u if h2 else 0.0
        zd_eff = zeta_d if h2 else 0.0
        byt = k1 * yt * (4.5 * (1.0 + zu_eff ** 2) * (yt ** 2) - 8.0 * (g3 ** 2) - 2.25 * (g2 ** 2) - 0.85 * (g1 ** 2))
        blnr = k1 * (0.5 * (1.0 + zu_eff ** 2) - 2.0 * (1.0 + zu_eff * zd_eff)) * (yt ** 2)
        return [k1 * b3 * (g3 ** 3), k1 * b2 * (g2 ** 3), k1 * b1 * (g1 ** 3), byt, blnr]

    sol = solve_ivp(rhs, (np.log(M_T_GEV), np.log(M_P_GEV)), [g3_0, g2_0, g1_0, yt_0, 0.0], rtol=1.0e-9, atol=1.0e-11)
    gj_uv = 3.0 * (M_TAU_MEV / M_MU_MEV)
    return float(gj_uv * np.exp(-sol.y[4, -1]) * r_low_qcd)


def run_electroweak_flavor_audit():
    print("\n=== AUDIT B: INTERFACIAL CAPACITY, GEORGI-JARLSKOG RG & 2HDM (g - 2) (Sec. 5.1-5.3 & App. G.1/H.2) ===")

    # 1. Equal-time SC {100}<010> Frenkel capacity & Thick-Seam Cabibbo ansatz scope (Sec. 5.1 & App. H.2)
    s_at_zeta_sat = tangent_stiffness(ZETA_SAT)
    s_jam_0 = 1.0 / (1.0 + np.exp(-Z_TRANS / DELTA_Z))   # S(z = 0) ~ 0.999597 (Sec. 3.2.2)
    delta_eff_thick = SIN_THETA_C * (1.0 - 0.418 / 2.0)  # 0.177975 (Eq. 70; 0 on Thin-Seam Floor)

    # 2. Computed Georgi-Jarlskog UV ratio & 1-loop 2HDM + 4-loop low-energy QCD brackets (Sec. 5.2)
    gj_mb_ms_uv = 3.0 * (M_TAU_MEV / M_MU_MEV)
    gj_pure_qcd_lo, gj_pure_qcd_hi = gj_mb_ms_uv * 0.856, gj_mb_ms_uv * 0.884
    gj_t2_lo = _georgi_jarlskog_rg_ratio(0.50, -2.00, 0.856)
    gj_t2_hi = _georgi_jarlskog_rg_ratio(0.75, -1.0 / 0.75, 0.884)
    gj_t1_lo = _georgi_jarlskog_rg_ratio(0.50, 0.50, 0.865)
    gj_t1_hi = _georgi_jarlskog_rg_ratio(0.75, 0.75, 0.865)

    # 3. Aligned-2HDM 1-loop Yukawa + 2-loop Barr-Zee dipole shifts at M_Phi = 2.15 TeV (Sec. 5.3, Eq. 47)
    # Up-type \tilde{H}_2 = i*sigma_2*H_2^* flips y_t^A = -zeta_u relative to y_{l,d}^A = +zeta_{l,d} (Eq. 40),
    # so H^0 and A^0 add constructively as [f_BZ(z_t) + g_BZ(z_t)] in the top loop, whereas down/lepton H_2
    # loops enter with opposite signs as [f_BZ(z_f) - g_BZ(z_f)].
    m_tau_gev = M_TAU_MEV * 1.0e-3
    z_top = (M_T_GEV / M_PHI_2HDM_GEV) ** 2
    z_bot = (M_B_GEV / M_PHI_2HDM_GEV) ** 2
    z_tau = (m_tau_gev / M_PHI_2HDM_GEV) ** 2
    f_t, g_t = _barr_zee_f(z_top), _barr_zee_g(z_top)
    f_b, g_b = _barr_zee_f(z_bot), _barr_zee_g(z_bot)
    f_tau, g_tau = _barr_zee_f(z_tau), _barr_zee_g(z_tau)

    def eval_2hdm_g2(m_lep_gev, zeta_u_val, zeta_d_val, zeta_l_val):
        pref_bz = (ALPHA_IR / (4.0 * (np.pi ** 3))) * ((m_lep_gev / V_EW_GEV) ** 2)
        bz_t = 3.0 * (4.0 / 9.0) * zeta_l_val * zeta_u_val * (f_t + g_t)
        bz_b = 3.0 * (1.0 / 9.0) * zeta_l_val * zeta_d_val * (f_b - g_b)
        bz_tau = 1.0 * (zeta_l_val ** 2) * (f_tau - g_tau)
        da_1loop = _leveille_1loop_2hdm(m_lep_gev, M_PHI_2HDM_GEV, zeta_l_val)
        return float(abs(-pref_bz * (bz_t + bz_b + bz_tau) + da_1loop))

    # Type-I (zeta_u in [0.70, 0.75]), Type-II (tan(beta) in [1.33, 2.00]), & Generalized Lepton Alignment (|zeta_l| = 15)
    da_e_t1_70 = eval_2hdm_g2(M_E_MEV * 1.0e-3, 0.70, 0.70, 0.70)
    da_e_t1_75 = eval_2hdm_g2(M_E_MEV * 1.0e-3, 0.75, 0.75, 0.75)
    da_mu_t1_70 = eval_2hdm_g2(M_MU_MEV * 1.0e-3, 0.70, 0.70, 0.70)
    da_mu_t1_75 = eval_2hdm_g2(M_MU_MEV * 1.0e-3, 0.75, 0.75, 0.75)

    da_e_t2_20 = eval_2hdm_g2(M_E_MEV * 1.0e-3, 0.50, -2.00, -2.00)
    da_mu_t2_20 = eval_2hdm_g2(M_MU_MEV * 1.0e-3, 0.50, -2.00, -2.00)

    da_e_gen = eval_2hdm_g2(M_E_MEV * 1.0e-3, 0.70, -1.0 / 0.70, 15.0)
    da_mu_gen = eval_2hdm_g2(M_MU_MEV * 1.0e-3, 0.70, -1.0 / 0.70, 15.0)

    assert 41.0 <= gj_t2_lo <= gj_t2_hi <= 43.0 and 43.1 <= gj_pure_qcd_lo <= gj_pure_qcd_hi <= 44.7
    assert max(da_e_t1_75, da_e_t2_20) < 6.0e-17 and da_e_gen < 7.0e-16
    assert max(da_mu_t1_75, da_mu_t2_20) < 2.5e-12 and da_mu_gen < 3.0e-11

    print(f"[-] Frenkel Spinodal Crest:         tau_crit = 1/(2*pi) = {TAU_CRIT:.6f} (gamma_true = 0.25, S = 0)")
    print(f"[-] Interfacial Saturation Load:    zeta_sat = {ZETA_SAT:.6f} ({PAIR_POL_MARGIN*100:.3f}% of tau_crit, S = {s_at_zeta_sat:.3f})")
    print(f"[-] Cosmological Pinned Load:       Delta_Omega = zeta_sat / 3 = {DELTA_OMEGA_PIN:.5f} | 2B-Zener w_DE(0) = {-1.0 + 0.5*ZETA_SAT*s_jam_0:.4f}")
    print(f"[-] Cabibbo Thick-Seam Scope:       sin(theta_C) = {SIN_THETA_C:.4f} -> delta_eff = {delta_eff_thick:.6f} (0 on Thin-Seam Floor, App. H.2)")
    print(
        f"[-] Georgi-Jarlskog 1L RG + QCD:    UV 3*m_tau/m_mu = {gj_mb_ms_uv:.2f} -> Type-II: {gj_t2_lo:.1f}-{gj_t2_hi:.1f} | "
        f"Pure-QCD: {gj_pure_qcd_lo:.1f}-{gj_pure_qcd_hi:.1f} | Type-I: {gj_t1_lo:.1f}-{gj_t1_hi:.1f}"
    )
    print(
        f"[-] 2HDM (g-2)_e  (M_Phi=2.15 TeV): Type-I (0.70-0.75): {da_e_t1_70:.2e}-{da_e_t1_75:.2e} | "
        f"Type-II (tb<=2.0): {da_e_t2_20:.2e} | Gen (|zl|=15): {da_e_gen:.2e} < 7e-16"
    )
    print(
        f"[-] 2HDM (g-2)_mu (M_Phi=2.15 TeV): Type-I (0.70-0.75): {da_mu_t1_70:.2e}-{da_mu_t1_75:.2e} | "
        f"Type-II (tb<=2.0): {da_mu_t2_20:.2e} | Gen (|zl|=15): {da_mu_gen:.2e} < 3e-11"
    )


# --- 5. AUDIT C: DUAL-SCALE LEDGER (TABLE 2), NUCLEAR EMC, NS PERCOLATION & FIG. 1 ---

def run_nuclear_qcd_spinodal_audit():
    print("\n=== AUDIT C: PLANCK-VS.-QCD SCALE SEPARATION, EMC SWELLING & NS PERCOLATION (Sec. 6.4, 9.2, Fig. 1) ===")

    b_qcd_pa = B_QCD_MEV_FM3 * MEV_FM3_TO_PA
    scale_ratio = MU_0_PA / b_qcd_pa

    # Regime 1: Vector/Pauli-quenched saturation-matched valence-bag percolation (Sec. 6.4 Eq. 49 & Sec. 9.2 Eq. 115)
    reg1_rows = []
    for r_n0 in (R_BAG_N0_MIN_FM, R_BAG_N0_BENCH_FM, R_BAG_N0_MAX_FM):
        x_n0 = r_n0 / R_WS_0_FM
        tau_n0 = x_n0 * TAU_CRIT
        s_n0 = np.sqrt(1.0 - x_n0 ** 2)
        r_vac = r_n0 * (s_n0 ** 0.25)
        swell_pct = (r_n0 / r_vac - 1.0) * 100.0
        n_deconf_ratio = (R_WS_0_FM / r_n0) ** 3
        reg1_rows.append((r_vac, r_n0, tau_n0, s_n0, swell_pct, n_deconf_ratio))

    r0_b, rn0_b, tau_n0_b, s_n0_b, swell_b, ndeconf_b = reg1_rows[1]
    rho_rest_deconf = ndeconf_b * RHO_0_GCM3

    # Regime 2: Unquenched coupled-swelling Brown-Rho little-bag saddle-node bifurcation (Sec. 9.2)
    x_crit_br = 2.0 / np.sqrt(5.0)                       # ~ 0.894427
    f_max_br = x_crit_br * (0.2 ** 0.125)                # ~ 0.731432
    tau_crit_br = x_crit_br * TAU_CRIT                   # ~ 0.142352
    s_crit_br = np.sqrt(1.0 - x_crit_br ** 2)            # 1/sqrt(5) ~ 0.447214

    reg2_ratios = []
    reg2_swells = []
    for rc0 in (R_CORE0_BR_MIN_FM, R_CORE0_BR_BENCH_FM, R_CORE0_BR_MAX_FM):
        x0 = rc0 / R_WS_0_FM
        x_at_n0 = solve_in_medium_bag_ratio(x0, x_crit_br)
        reg2_swells.append(((x_at_n0 * R_WS_0_FM) / rc0 - 1.0) * 100.0)
        reg2_ratios.append((f_max_br / x0) ** 3)

    s_at_zeta_sat = tangent_stiffness(ZETA_SAT)

    assert 0.81 < reg1_rows[2][3] < reg1_rows[0][3] < 0.86
    assert 5.35 < reg1_rows[2][5] < reg1_rows[0][5] < 6.75
    assert 5.27 < reg2_ratios[2] < reg2_ratios[0] < 6.01

    print("[1. Planck-vs.-QCD Stiffness Scale Separation (Sec. 6.4.1)]")
    print(f"    Planck Shear Modulus mu_0:     {MU_0_PA:.2e} Pa | Confining B_QCD: {b_qcd_pa:.2e} Pa (Ratio: {scale_ratio:.1e})")
    print(f"    Nuclear Saturation Cell (n_0): n_0 = {N_0_FM3:.2f} fm^-3 | d_0 = {D_0_FM:.4f} fm | R_WS(n_0) = {R_WS_0_FM:.4f} fm")
    print("-" * 96)
    print("[2. Regime 1: Vector/Pauli-Quenched Saturation-Matched Percolation (Eq. 49 & Eq. 115)]")
    print(f"    In-Medium R_bag(n_0) Window:   [{R_BAG_N0_MIN_FM:.3f}, {R_BAG_N0_MAX_FM:.3f}] fm (Vacuum Core R_bag,0 in [{reg1_rows[0][0]:.3f}, {reg1_rows[2][0]:.3f}] fm)")
    print(f"    Benchmark (R_bag(n_0)=0.641):  tau_QCD(n_0) = {tau_n0_b:.5f} | S_QCD(n_0) = {s_n0_b:.4f} | EMC Swelling = +{swell_b:.2f}%")
    print(f"    Deconfinement Density Window:  n_deconf / n_0 in [{reg1_rows[2][5]:.2f}, {reg1_rows[0][5]:.2f}] (Benchmark: {ndeconf_b:.2f} n_0, rho_rest ~ {rho_rest_deconf:.2e} g/cm^3)")
    print("-" * 96)
    print("[3. Regime 2: Unquenched Brown-Rho Little-Bag Saddle-Node Bifurcation (Sec. 9.2)]")
    print(f"    Analytic Fold Maximum:         x_crit = 2/sqrt(5) = {x_crit_br:.4f} | f_max = {f_max_br:.4f} | tau_fold = {tau_crit_br:.4f} | S_fold = {s_crit_br:.3f}")
    print(f"    Little-Bag R_core,0 Window:    [{R_CORE0_BR_MIN_FM:.2f}, {R_CORE0_BR_MAX_FM:.2f}] fm -> EMC Swelling +{reg2_swells[0]:.2f}% to +{reg2_swells[2]:.2f}%")
    print(f"    Deconfinement Density Window:  n_fold / n_0 in [{reg2_ratios[2]:.2f}, {reg2_ratios[0]:.2f}] (Benchmark at 0.47 fm: {reg2_ratios[1]:.2f} n_0)")
    print("-" * 96)
    print("[4. Table 2 (v6.8-v12): Dual-Scale Mechanical Ledger]")
    ledger_rows = [
        ("Free Lepton / EW & DM Modes", "0--2.3 TeV", "1.00 (Unmelted)", "N/A (Color Singlet)", "Pointlike 4D s=0 / 1-Form Link & 2HDM/DM Rotor Modes"),
        ("Free Proton / Neutron", "938.3 / 939.6 MeV", "1.00 (Unmelted)", "1.00 (n_B -> 0, Yukawa-Screened)", f"Confined Valence Core (R_bag,0 ~ {r0_b:.2f} fm)"),
        ("Ground-State Nuclei (A>=12)", "n_0 = 0.16 fm^-3", "1.00 (Unmelted)", f"{reg1_rows[2][3]:.2f}-{reg1_rows[0][3]:.2f} (Softened)", f"Sub-Critical EMC Bag Swelling (+{reg1_rows[0][4]:.1f}% to +{reg1_rows[2][4]:.1f}%)"),
        ("NS Core Deconfinement", f"{reg1_rows[2][5]:.2f}-{reg1_rows[0][5]:.2f} n_0 [{reg2_ratios[2]:.2f}-{reg2_ratios[0]:.2f} BR]", "1.00 (Unmelted)", "S_QCD -> 0 [1/sqrt(5) BR]", "Bag Fusion / Saddle-Node TOV"),
        ("Interior BH Core (r<=r_core)", "tau_tidal >= 1/(2*pi)", "S_Planck -> 0", "Deconfined", "Planck Spinodal Core (Sec. 9.13)"),
    ]
    for sys_name, scale_str, s_pl, s_qcd, status_str in ledger_rows:
        print(f"    {sys_name:<27} | {scale_str:<28} | S_Pl={s_pl:<15} | S_QCD={s_qcd:<32} | {status_str}")

    # --- 6. TWO-PANEL PUBLICATION FIGURE 1 (Saved to Figure1_Stress.png & .pdf) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.5))

    # Panel (a): Periodic Sinusoidal Frenkel-Kontorova Restoring Shear Stress vs. True Displacement Strain
    gamma_grid = np.linspace(0.0, 0.50, 600)
    ax1.plot(gamma_grid, restoring_stress(gamma_grid), color="#1b4f72", lw=2.4,
             label=r"Frenkel Stress $\tilde{\tau}(\gamma_{\mathrm{true}}) = \frac{1}{2\pi}\sin(2\pi\gamma_{\mathrm{true}})$")
    ax1.axvspan(0.25, 0.50, color="mistyrose", alpha=0.55,
                label=r"Post-Spinodal Yield Zone ($\gamma_{\mathrm{true}} > 0.25,\ S < 0$)")
    ax1.axhline(TAU_CRIT, color="crimson", ls="--", lw=1.7,
                label=rf"Spinodal Crest $\tilde{{\tau}}_{{\mathrm{{crit}}}} = 1/(2\pi) \approx {TAU_CRIT:.4f}$")

    g_n0 = equilibrium_true_strain(tau_n0_b)
    g_br = equilibrium_true_strain(tau_crit_br)
    g_sat = equilibrium_true_strain(ZETA_SAT)

    panel_a_pts = [
        (r"Ground-State Nuclei ($n_0$: $\tilde{\tau}_{\mathrm{QCD}} \approx 0.0893$)", g_n0, tau_n0_b, "o", "#1e8449"),
        (r"Coupled-Swelling Fold ($x_{\mathrm{crit}} = 2/\sqrt{5}$)", g_br, tau_crit_br, "s", "#7d3c98"),
        (r"Interfacial Capacity $\zeta_{\mathrm{sat}} \approx 0.1568$ ($98.54\%$)", g_sat, ZETA_SAT, "D", "#d35400"),
        (r"Spinodal Crest / Bag Percolation ($\gamma_{\mathrm{true}} = 0.25$)", 0.25, TAU_CRIT, "X", "crimson"),
    ]
    for lbl, gx, ty, mk, col in panel_a_pts:
        ax1.plot(gx, ty, marker=mk, color=col, markeredgecolor="k",
                 markersize=8.8, linestyle="None", label=lbl, zorder=5)

    ax1.annotate(
        r"$\zeta_{\mathrm{sat}} = \tilde{\tau}_{\mathrm{crit}}(1 - 2\alpha_{\mathrm{IR}}) = 0.15683$",
        xy=(g_sat, ZETA_SAT), xytext=(0.025, 0.180),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d35400", alpha=0.94),
        arrowprops=dict(arrowstyle="->", lw=1.3, color="#d35400"),
    )

    ax1.set_title("(a) Frenkel--Kontorova Spinodal Equilibrium", fontsize=12, fontweight="bold")
    ax1.set_xlabel(r"True Lattice / Bag Displacement Strain ($\gamma_{\mathrm{true}}$)", fontsize=11)
    ax1.set_ylabel(r"Dimensionless Shear Stress Load ($\tilde{\tau} \equiv \tau/\mu$)", fontsize=11)
    ax1.set_xlim(0.0, 0.50)
    ax1.set_ylim(0.0, 0.205)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.52, 0.02),
               fontsize=7.8, framealpha=0.94)

    # Panel (b): Normalized Tangent Shear Stiffness S(tau_tilde)
    tau_grid = np.linspace(0.0, TAU_CRIT, 600)
    ax2.plot(tau_grid, tangent_stiffness(tau_grid), color="#0b3c5d", lw=2.4,
             label=r"Tangent Stiffness $S(\tilde{\tau}) = \sqrt{1 - (2\pi\tilde{\tau})^2}$")
    ax2.axvspan(TAU_CRIT, 0.195, color="mistyrose", alpha=0.58,
                label=r"Spinodal Fold / Deconfined Zone ($\tilde{\tau} > \tilde{\tau}_{\mathrm{crit}}$)")
    ax2.axvline(TAU_CRIT, color="crimson", ls="--", lw=1.7)

    tau_n0_low = (R_BAG_N0_MIN_FM / R_WS_0_FM) * TAU_CRIT
    tau_n0_high = (R_BAG_N0_MAX_FM / R_WS_0_FM) * TAU_CRIT
    ax2.axvspan(tau_n0_low, tau_n0_high, color="#abebc6", alpha=0.45,
                label=r"Nuclear Saturation Window ($n_0$: $S_{\mathrm{QCD}} \approx 0.82\mathrm{-}0.85$)")

    panel_b_pts = [
        (r"Isolated Nucleon ($n_B \to 0$: $S_{\mathrm{QCD}} = 1.00$)", 0.0, 1.0, "^", "#2874a6"),
        (r"Nuclei EMC Benchmark ($n_0$: $S_{\mathrm{QCD}} = 0.828$)", tau_n0_b, s_n0_b, "o", "#1e8449"),
        (r"Coupled-Swelling Fold ($5.62\,n_0$: $S_{\mathrm{QCD}} = 0.447$)", tau_crit_br, s_crit_br, "s", "#7d3c98"),
        (r"Inter-Grain Capacity $\zeta_{\mathrm{sat}}$ ($S = 0.170$)", ZETA_SAT, s_at_zeta_sat, "D", "#d35400"),
        (r"NS Bag Percolation ($5.67\,n_0$: $S_{\mathrm{QCD}} \to 0$)", TAU_CRIT, 0.0, "X", "crimson"),
    ]
    for lbl, tx, sy, mk, col in panel_b_pts:
        ax2.plot(tx, sy, marker=mk, color=col, markeredgecolor="k",
                 markersize=8.8, linestyle="None", label=lbl, zorder=6)

    ax2.set_title("(b) Tangent Stiffness Collapse (Inter-Grain & QCD Bag)", fontsize=12, fontweight="bold")
    ax2.set_xlabel(r"Dimensionless Shear Stress Load ($\tilde{\tau} \equiv \tau/\mu$)", fontsize=11)
    ax2.set_ylabel(r"Normalized Tangent Stiffness ($S$)", fontsize=11)
    ax2.set_xlim(-0.004, 0.195)
    ax2.set_ylim(-0.05, 1.06)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left", fontsize=7.8, framealpha=0.94)

    plt.tight_layout()
    for fname in ("Figure1_Stress.png", "Figure1_Stress.pdf"):
        plt.savefig(fname, dpi=300, bbox_inches="tight")
    print("-" * 96)
    print("Saved v6.8-v12-synced publication plots to 'Figure1_Stress.png' and 'Figure1_Stress.pdf' (Sec. 5.1 LaTeX).")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_domain_wall_triality_audit()
    run_electroweak_flavor_audit()
    run_nuclear_qcd_spinodal_audit()
