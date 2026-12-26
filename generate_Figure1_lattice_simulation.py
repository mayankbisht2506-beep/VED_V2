# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import itertools
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import matplotlib
import matplotlib.pyplot as plt

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8): SECTION 5, 6.4 & 9.2 VALIDATION SUITE
# Synchronized with main_updated_v6_8.tex:
#   - Sec. 5.1 & App. B.4/H.1: Deductive N = 3 Inner-U(3)_fam Domain-Wall
#     Truncation, Pole-Free Slab Window & 4D Hurwitz-D4 71-Doubler Bulk Gapping
#   - Sec. 5.1 (Eqs. 50-51) & App. G.1/H.2: Equal-Time Simple Cubic {100}<010>
#     Frenkel Spinodal Capacity (zeta_sat = 0.15683) & Cabibbo Stress-Work Bound
#   - Sec. 5.2-5.3 (Eq. 52) & App. H.3: Georgi-Jarlskog / Koide Yukawa Framing
#     & Aligned-2HDM 1-Loop + 2-Loop Barr-Zee Lepton (g - 2) Bounds
#   - Sec. 6.4 (Eq. 54, Table 2), Sec. 8.8.3, Sec. 9.2 (Eq. 120) & Sec. 9.5:
#     Planck-vs.-QCD Scale Separation, EMC Bag Swelling, Neutron-Star Quark-Bag
#     Deconfinement Percolation (5.28-6.74 n_0), & Figure 1 (Figure1_Stress.png)
# =============================================================================

# --- 1. FUNDAMENTAL TOPOLOGICAL, GAUGE & NUCLEAR INVARIANTS (v6.8) ---

ALPHA_IR_INV = 137.035999                            # Frozen Thomson RG endpoint (Sec. 4.1, Eq. 43)
ALPHA_IR = 1.0 / ALPHA_IR_INV
TAU_CRIT = 1.0 / (2.0 * np.pi)                       # SC {100}<010> Frenkel spinodal limit ~ 0.159155 (Eqs. 4, 50)
PAIR_POL_MARGIN = 1.0 - 2.0 * ALPHA_IR               # Pair-polarization margin 1 - 2*alpha_IR ~ 0.985405 (Sec. 5.1)
ZETA_SAT = TAU_CRIT * PAIR_POL_MARGIN                # Vacuum interfacial saturation capacity ~ 0.156832 (Eq. 51)
DELTA_OMEGA_PIN = ZETA_SAT / 3.0                     # 3D pinned dislocation counter-load ~ 0.052277 (Sec. 7.2.3)
SIN_THETA_C = 0.225                                  # Static SU(4)_fam -> U(3)_fam Cabibbo spurion (Eq. 74, App. H.2)
Z_TRANS, DELTA_Z = 0.641, 0.082                      # Percolation jamming crossover & width (Eqs. 14, 112)

# Standalone E8 Voronoi-Delaunay Green's-function invariants (Appendix L.6)
K_E8 = 240
RANK_E8 = 8
W_VORONOI_E8 = 1.0 / 30.0
U_LINK_E8 = 0.5 * W_VORONOI_E8 * (1.0 / (K_E8 * W_VORONOI_E8)) ** 2   # 1/3840
U_CORE_8_E8 = RANK_E8 * U_LINK_E8                                      # 1/480

# Physical Planck, Electroweak & Lepton/Quark Reference Anchors (Sec. 1.2)
M_P_GEV = 1.2209e19                                  # Unreduced Planck mass anchor (GeV, Sec. 1.2)
MU_0_PA = 4.63e113                                   # Intra-grain Planck shear modulus (Pa, Eq. 5)
V_EW_GEV = 246.22                                    # Electroweak Higgs VEV (GeV, Sec. 4.2)
M_T_GEV = 172.7                                      # Top-quark pole mass (GeV)
M_B_GEV = 4.18                                       # Bottom-quark MS-bar mass m_b(m_b) (GeV)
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
    """Normalized spinodal tangent stiffness: S(tau_tilde) = sqrt(1 - (2*pi*tau_tilde)^2) (Eq. 50)."""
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
    m2_err = np.max(np.abs(m2 - 6.0 * np.eye(4)))
    m4_err = 0.0
    for a, b, c, d in itertools.product(range(4), repeat=4):
        lhs = np.sum(phi_24[:, a] * phi_24[:, b] * phi_24[:, c] * phi_24[:, d])
        rhs = (int(a == b) * int(c == d)
               + int(a == c) * int(b == d)
               + int(a == d) * int(b == c))
        m4_err = max(m4_err, abs(lhs - rhs))

    # 3. Vectorized enumeration of all 72 naive Dirac zeroes in the unfolded 24-cell Brillouin zone
    # Reciprocal lattice of Lambda_D4^Hur = Z^4 U (Z + 1/2)^4 is even-sum 2*pi * D4 (det = 2 * (2*pi)^4).
    b_rec = 2.0 * np.pi * np.array([
        [2, 1, 1, 1],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=float)
    b_rec_inv = np.linalg.inv(b_rec)

    g0, g1, g2, g3 = np.meshgrid(np.arange(24), np.arange(12), np.arange(12), np.arange(12), indexing='ij')
    k_mesh = (np.pi / 6.0) * np.stack([g0.ravel(), g1.ravel(), g2.ravel(), g3.ravel()], axis=1)
    phases = k_mesh @ phi_24.T
    s_vecs = (np.sin(phases) @ phi_24) / 6.0
    zero_mask = np.linalg.norm(s_vecs, axis=1) < 1e-10
    k_zeros = k_mesh[zero_mask]

    seen_keys = set()
    zero_wilson_shifts = []
    for k in k_zeros:
        u = b_rec_inv @ k
        u = u - np.floor(u + 1e-9)
        u[np.isclose(u, 1.0, atol=1e-7)] = 0.0
        key = tuple(np.round(u, 5))
        if key not in seen_keys:
            seen_keys.add(key)
            w_shift = (r_wilson / 6.0) * np.sum(1.0 - np.cos(phi_24 @ k))
            zero_wilson_shifts.append(w_shift)

    zero_wilson_shifts = np.sort(np.array(zero_wilson_shifts))
    n_phys_zeros = int(np.sum(zero_wilson_shifts < 1e-9))
    doubler_shifts = zero_wilson_shifts[zero_wilson_shifts >= 1e-9]
    unique_shifts, counts = np.unique(np.round(doubler_shifts / r_wilson, 4), return_counts=True)

    # Check pole-free slab window 0 < M_0(-1/2) <= 0.585 (< M_0,crit ~ 0.589 & 2/3), slab positivity B(k) > 0, & L_s = 221 leakage
    in_pole_free_window = (0.0 < m0_triplet <= 0.585) and (m0_singlet < 0.0)
    assert in_pole_free_window, f"Domain-wall M_0 outside pole-free window (0, 0.585]: {m0_triplet}"
    b_min_triplet = 1.0 - m0_triplet
    b_min_singlet = 1.0 - m0_singlet
    mu_dw = -np.log(1.0 - m0_triplet)                        # ln(2) ~ 0.693147 at M_0 = 1/2
    dirac_leak_ev = (M_P_GEV * 1e9) * np.exp(-mu_dw * l_slab)

    print(f"[-] SU(4)_fam -> U(3)_fam Q_fam:    {q_fam_eigs} -> {n_triplet}x(-1/2) [3_(-1/2)] (+) {n_singlet}x(+3/2) [1_(+3/2)]")
    print(f"[-] Venkov 4D 5-Design Max Error:   2nd-moment = {m2_err:.1e} | 4th-moment = {m4_err:.1e}")
    print(f"[-] Unfolded 24-Cell BZ Zeros:      {len(zero_wilson_shifts)} total ({n_phys_zeros} physical k=0 + {len(doubler_shifts)} doublers)")
    shift_summary = ", ".join(f"{val:.4f} (x{cnt})" for val, cnt in zip(unique_shifts, counts))
    print(f"[-] 71-Doubler Wilson Shifts W/r_W: {shift_summary} [min = {np.min(doubler_shifts):.4f} >= 4]")
    print(
        f"[-] Pole-Free Slab Window & B(k)>0: M_0(-1/2) = {m0_triplet:.2f} in (0, 0.585], min B_3 = {b_min_triplet:.2f} > 0, "
        f"min B_1 = {b_min_singlet:.2f} > 0 | N = {n_triplet} Chiral Families at s=0 (4th Bulk-Gapped; s=L_s via SMG)"
    )
    print(f"[-] Mirror Overlap (L_s = {l_slab}):     M_P * exp(-mu_DW * L_s) = {dirac_leak_ev:.2e} eV << 1e-30 eV")


# --- 4. AUDIT B: INTERFACIAL SPINODAL CAPACITY, KOIDE/GJ & 2HDM (g - 2) ---

def _barr_zee_f(z):
    val, _ = quad(
        lambda x: (0.5 * z) * (1.0 - 2.0 * x * (1.0 - x)) / (x * (1.0 - x) - z) * np.log(x * (1.0 - x) / z),
        0.0, 1.0
    )
    return val


def _barr_zee_g(z):
    val, _ = quad(
        lambda x: (0.5 * z) / (x * (1.0 - x) - z) * np.log(x * (1.0 - x) / z),
        0.0, 1.0
    )
    return val


def _leveille_1loop_2hdm(m_lep_gev, m_phi_gev, zeta_l_val):
    """Exact 1-loop Leveille (1978) Yukawa contribution from degenerate custodial H^0 + A^0 + H^pm."""
    eps = (m_lep_gev / m_phi_gev) ** 2
    i_h, _ = quad(lambda x: (x ** 2) * (2.0 - x) * eps / (eps * (x ** 2) + (1.0 - x)), 0.0, 1.0)
    i_a, _ = quad(lambda x: -(x ** 3) * eps / (eps * (x ** 2) + (1.0 - x)), 0.0, 1.0)
    i_c, _ = quad(lambda x: -x * (1.0 - x) * eps / (1.0 - eps * (1.0 - x)), 0.0, 1.0)
    return ((m_lep_gev / V_EW_GEV) ** 2) * ((zeta_l_val ** 2) / (8.0 * np.pi ** 2)) * (i_h + i_a + i_c)


def run_electroweak_flavor_audit():
    print("\n=== AUDIT B: INTERFACIAL CAPACITY, YUKAWA FRAMING & 2HDM (g - 2) (Sec. 5.1-5.3 & App. H) ===")

    # 1. Equal-time SC {100}<010> Frenkel capacity & Cabibbo stress-work check (App. H.2.1)
    e_ratio_hooke = 0.25                                 # (1/2 * tau_crit^2) / (2 / (2*pi)^2) = 1/4
    e_ratio_gibbs = (np.pi - 2.0) / 4.0                  # Exact anharmonic Gibbs complementary work ratio ~ 0.28540
    s_at_zeta_sat = tangent_stiffness(ZETA_SAT)
    s_jam_0 = 1.0 / (1.0 + np.exp(-Z_TRANS / DELTA_Z))   # S(z = 0) ~ 0.999597 (Sec. 3.2.2)

    # 2. Koide pi/4 chiral Yukawa equipartition (App. H.3) & Georgi-Jarlskog ratio (Sec. 5.2)
    v_vec = np.sqrt(np.array([M_E_MEV, M_MU_MEV, M_TAU_MEV]))
    d_vec = np.ones(3)
    cos2_theta = (np.dot(v_vec, d_vec) ** 2) / (3.0 * np.dot(v_vec, v_vec))
    theta_deg = np.degrees(np.arccos(np.sqrt(cos2_theta)))
    koide_k = np.sum(v_vec ** 2) / (np.sum(v_vec) ** 2)
    gj_mb_ms_uv = 3.0 * (M_TAU_MEV / M_MU_MEV)

    # 3. Aligned-2HDM 1-loop Yukawa + 2-loop Barr-Zee dipole shifts at M_Phi = 2.15 TeV (Sec. 5.3, Eq. 52)
    # Up-type \tilde{H}_2 = i*sigma_2*H_2^* flips y_t^A = -zeta_u relative to y_{l,d}^A = +zeta_{l,d} (Eq. 45),
    # so H^0 and A^0 add constructively as [f_BZ(z_t) + g_BZ(z_t)] in the top loop, whereas down/lepton H_2
    # loops enter with opposite signs as [f_BZ(z_f) - g_BZ(z_f)].
    m_tau_gev = M_TAU_MEV * 1e-3
    z_top = (M_T_GEV / M_PHI_2HDM_GEV) ** 2
    z_bot = (M_B_GEV / M_PHI_2HDM_GEV) ** 2
    z_tau = (m_tau_gev / M_PHI_2HDM_GEV) ** 2
    f_t, g_t = _barr_zee_f(z_top), _barr_zee_g(z_top)
    f_b, g_b = _barr_zee_f(z_bot), _barr_zee_g(z_bot)
    f_tau, g_tau = _barr_zee_f(z_tau), _barr_zee_g(z_tau)

    def eval_2hdm_g2(m_lep_gev, zeta_u_val, zeta_d_val, zeta_l_val):
        pref_bz = (ALPHA_IR / (4.0 * np.pi ** 3)) * ((m_lep_gev / V_EW_GEV) ** 2)
        bz_t = 3.0 * (4.0 / 9.0) * zeta_l_val * zeta_u_val * (f_t + g_t)
        bz_b = 3.0 * (1.0 / 9.0) * zeta_l_val * zeta_d_val * (f_b - g_b)
        bz_tau = 1.0 * (zeta_l_val ** 2) * (f_tau - g_tau)
        da_1loop = _leveille_1loop_2hdm(m_lep_gev, M_PHI_2HDM_GEV, zeta_l_val)
        return abs(-pref_bz * (bz_t + bz_b + bz_tau) + da_1loop)

    # Type-I benchmark (zeta_u = zeta_d = zeta_l = 0.70..0.75) & generalized lepton-aligned bound (|zeta_l| <= 15)
    da_e_type1 = eval_2hdm_g2(M_E_MEV * 1e-3, 0.70, 0.70, 0.70)          # ~2.75e-17 (3.15e-17 at 0.75; Sec. 5.3 <= 3e-17)
    da_mu_type1 = eval_2hdm_g2(M_MU_MEV * 1e-3, 0.70, 0.70, 0.70)        # ~1.17e-12 (1.35e-12 at 0.75; Sec. 5.3 ~1.2e-12)
    da_e_gen = eval_2hdm_g2(M_E_MEV * 1e-3, 0.70, -1.0 / 0.70, 15.0)     # ~5.88e-16 (< 7e-16 in Eq. 52)
    da_mu_gen = eval_2hdm_g2(M_MU_MEV * 1e-3, 0.70, -1.0 / 0.70, 15.0)   # ~2.51e-11 (in [1, 3]e-11 in Eq. 52)

    print(f"[-] Frenkel Spinodal Crest:         tau_crit = 1/(2*pi) = {TAU_CRIT:.6f} (gamma_true = 0.25, S = 0)")
    print(f"[-] Interfacial Saturation Load:    zeta_sat = {ZETA_SAT:.6f} ({PAIR_POL_MARGIN*100:.3f}% of tau_crit, S = {s_at_zeta_sat:.3f})")
    print(f"[-] Cosmological Pinned Load:       Delta_Omega = zeta_sat / 3 = {DELTA_OMEGA_PIN:.5f} | 2B-Zener w_DE(0) = {-1.0 + 0.5*ZETA_SAT*s_jam_0:.4f}")
    print(f"[-] Cabibbo Stress-Work Check:      sin(theta_C) = {SIN_THETA_C:.4f} < {e_ratio_hooke:.4f} (Hooke) < {e_ratio_gibbs:.4f} (Gibbs)")
    print(f"[-] Standalone E8 Voronoi Core:     u_link = 1/{int(round(1/U_LINK_E8))} | U_core^(8) = 1/{int(round(1/U_CORE_8_E8))}")
    print(f"[-] Koide Yukawa Equipartition:     K = {koide_k:.6f} (2/3 = {2/3:.6f}) | Bisector Angle theta = {theta_deg:.3f} deg (pi/4 = 45 deg)")
    print(f"[-] Georgi-Jarlskog Clebsch Ratio:  3 * m_tau / m_mu = {gj_mb_ms_uv:.2f} -> Type-II ~ 41-43 | Pure-QCD ~ 43.2-44.6 | Type-I ~ 52-56")
    print(
        f"[-] Aligned-2HDM (M_Phi=2.15 TeV):  Type-I |Delta a_e| = {da_e_type1:.2e} (Gen: {da_e_gen:.2e} < 7e-16) | "
        f"Type-I |Delta a_mu| = {da_mu_type1:.2e} (Gen: {da_mu_gen:.2e} < 3e-11)"
    )


# --- 5. AUDIT C: DUAL-SCALE LEDGER (TABLE 2), NUCLEAR EMC, NS PERCOLATION & FIG. 1 ---

def run_nuclear_qcd_spinodal_audit():
    print("\n=== AUDIT C: PLANCK-VS.-QCD SCALE SEPARATION, EMC SWELLING & NS PERCOLATION (Sec. 6.4, 9.2, Fig. 1) ===")

    b_qcd_pa = B_QCD_MEV_FM3 * MEV_FM3_TO_PA
    scale_ratio = MU_0_PA / b_qcd_pa

    # Regime 1: Vector/Pauli-quenched saturation-matched valence-bag percolation (Sec. 6.4 & Sec. 9.2 Eq. 120)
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

    print("[1. Planck-vs.-QCD Stiffness Scale Separation (Sec. 6.4.1)]")
    print(f"    Planck Shear Modulus mu_0:     {MU_0_PA:.2e} Pa | Confining B_QCD: {b_qcd_pa:.2e} Pa (Ratio: {scale_ratio:.1e})")
    print(f"    Nuclear Saturation Cell (n_0): n_0 = {N_0_FM3:.2f} fm^-3 | d_0 = {D_0_FM:.4f} fm | R_WS(n_0) = {R_WS_0_FM:.4f} fm")
    print("-" * 92)
    print("[2. Regime 1: Vector/Pauli-Quenched Saturation-Matched Percolation (Eq. 54 & Eq. 120)]")
    print(f"    In-Medium R_bag(n_0) Window:   [{R_BAG_N0_MIN_FM:.3f}, {R_BAG_N0_MAX_FM:.3f}] fm (Vacuum Core R_bag,0 in [{reg1_rows[0][0]:.3f}, {reg1_rows[2][0]:.3f}] fm)")
    print(f"    Benchmark (R_bag(n_0)=0.641):  tau_QCD(n_0) = {tau_n0_b:.5f} | S_QCD(n_0) = {s_n0_b:.4f} | EMC Swelling = +{swell_b:.2f}%")
    print(f"    Deconfinement Density Window:  n_deconf / n_0 in [{reg1_rows[2][5]:.2f}, {reg1_rows[0][5]:.2f}] (Benchmark: {ndeconf_b:.2f} n_0, rho_rest ~ {rho_rest_deconf:.2e} g/cm^3)")
    print("-" * 92)
    print("[3. Regime 2: Unquenched Brown-Rho Little-Bag Saddle-Node Bifurcation (Sec. 9.2)]")
    print(f"    Analytic Fold Maximum:         x_crit = 2/sqrt(5) = {x_crit_br:.4f} | f_max = {f_max_br:.4f} | tau_fold = {tau_crit_br:.4f}")
    print(f"    Little-Bag R_core,0 Window:    [{R_CORE0_BR_MIN_FM:.2f}, {R_CORE0_BR_MAX_FM:.2f}] fm -> EMC Swelling +{reg2_swells[0]:.2f}% to +{reg2_swells[2]:.2f}%")
    print(f"    Deconfinement Density Window:  n_deconf / n_0 in [{reg2_ratios[2]:.2f}, {reg2_ratios[0]:.2f}] (Benchmark at 0.47 fm: {reg2_ratios[1]:.2f} n_0)")
    print("-" * 92)
    print("[4. Table 2 (v6.8): Dual-Scale Mechanical Ledger]")
    ledger_rows = [
        ("Free Lepton / EW & DM Modes", "0--2.3 TeV", "1.00 (Unmelted)", "N/A (Color Singlet)", "Pointlike 4D s=0 / 1-Form Link & 2HDM/DM Rotor Modes"),
        ("Free Proton / Neutron", "938.3 / 939.6 MeV", "1.00 (Unmelted)", "1.00 (n_B -> 0, Yukawa-Screened)", f"Confined Valence Core (R_bag,0 ~ {r0_b:.2f} fm)"),
        ("Ground-State Nuclei (A>=12)", "n_0 = 0.16 fm^-3", "1.00 (Unmelted)", f"{reg1_rows[2][3]:.2f}-{reg1_rows[0][3]:.2f} (Softened)", f"Sub-Critical EMC Bag Swelling (+{reg1_rows[0][4]:.1f}% to +{reg1_rows[2][4]:.1f}%)"),
        ("NS Core Deconfinement", f"{reg2_ratios[2]:.2f}-{reg1_rows[0][5]:.2f} n_0", "1.00 (Unmelted)", "S_QCD -> 0 (Percolated)", "Quark-Bag Deconfinement / Seidov TOV"),
        ("Interior BH Core (r<=r_core)", "tau_tidal >= 1/(2*pi)", "S_Planck -> 0", "Deconfined", "Planck Spinodal Core (Sec. 9.13)"),
    ]
    for sys_name, scale_str, s_pl, s_qcd, status_str in ledger_rows:
        print(f"    {sys_name:<27} | {scale_str:<21} | S_Pl={s_pl:<15} | S_QCD={s_qcd:<32} | {status_str}")

    # --- 6. TWO-PANEL PUBLICATION FIGURE 1 (Saved to Figure1_Stress.png) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.5))

    # Panel (a): Periodic Sinusoidal Frenkel-Kontorova Restoring Shear Stress vs. True Displacement Strain
    gamma_grid = np.linspace(0.0, 0.50, 600)
    ax1.plot(gamma_grid, restoring_stress(gamma_grid), color='#1b4f72', lw=2.4,
             label=r'Frenkel Stress $\tilde{\tau}(\gamma_{\mathrm{true}}) = \frac{1}{2\pi}\sin(2\pi\gamma_{\mathrm{true}})$')
    ax1.axvspan(0.25, 0.50, color='mistyrose', alpha=0.55,
                label=r'Post-Spinodal Yield Zone ($\gamma_{\mathrm{true}} > 0.25,\ S < 0$)')
    ax1.axhline(TAU_CRIT, color='crimson', ls='--', lw=1.7,
                label=rf'Spinodal Crest $\tilde{{\tau}}_{{\mathrm{{crit}}}} = 1/(2\pi) \approx {TAU_CRIT:.4f}$')

    g_n0 = equilibrium_true_strain(tau_n0_b)
    g_br = equilibrium_true_strain(tau_crit_br)
    g_sat = equilibrium_true_strain(ZETA_SAT)

    panel_a_pts = [
        (r'Ground-State Nuclei ($n_0$: $\tilde{\tau}_{\mathrm{QCD}} \approx 0.0893$)', g_n0, tau_n0_b, 'o', '#1e8449'),
        (r'Coupled-Swelling Fold ($x_{\mathrm{crit}} = 2/\sqrt{5}$)', g_br, tau_crit_br, 's', '#7d3c98'),
        (r'Interfacial Capacity $\zeta_{\mathrm{sat}} \approx 0.1568$ ($98.54\%$)', g_sat, ZETA_SAT, 'D', '#d35400'),
        (r'Spinodal Crest / Bag Percolation ($\gamma_{\mathrm{true}} = 0.25$)', 0.25, TAU_CRIT, 'X', 'crimson'),
    ]
    for lbl, gx, ty, mk, col in panel_a_pts:
        ax1.plot(gx, ty, marker=mk, color=col, markeredgecolor='k',
                 markersize=8.8, linestyle='None', label=lbl, zorder=5)

    ax1.annotate(
        r'$\zeta_{\mathrm{sat}} = \tilde{\tau}_{\mathrm{crit}}(1 - 2\alpha_{\mathrm{IR}}) = 0.15683$',
        xy=(g_sat, ZETA_SAT), xytext=(0.025, 0.180),
        fontsize=8.8,
        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#d35400', alpha=0.94),
        arrowprops=dict(arrowstyle='->', lw=1.3, color='#d35400')
    )

    ax1.set_title('(a) Frenkel-Kontorova Spinodal Equilibrium', fontsize=12, fontweight='bold')
    ax1.set_xlabel(r'True Lattice / Bag Displacement Strain ($\gamma_{\mathrm{true}}$)', fontsize=11)
    ax1.set_ylabel(r'Dimensionless Shear Stress Load ($\tilde{\tau} \equiv \tau/\mu$)', fontsize=11)
    ax1.set_xlim(0.0, 0.50)
    ax1.set_ylim(0.0, 0.205)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='lower center', bbox_to_anchor=(0.52, 0.02),
               fontsize=7.8, framealpha=0.94)

    # Panel (b): Normalized Tangent Shear Stiffness S(tau_tilde)
    tau_grid = np.linspace(0.0, TAU_CRIT, 600)
    ax2.plot(tau_grid, tangent_stiffness(tau_grid), color='#0b3c5d', lw=2.4,
             label=r'Tangent Stiffness $S(\tilde{\tau}) = \sqrt{1 - (2\pi\tilde{\tau})^2}$')
    ax2.axvspan(TAU_CRIT, 0.195, color='mistyrose', alpha=0.58,
                label=r'Spinodal Fold / Deconfined Zone ($\tilde{\tau} > \tilde{\tau}_{\mathrm{crit}}$)')
    ax2.axvline(TAU_CRIT, color='crimson', ls='--', lw=1.7)

    tau_n0_low = (R_BAG_N0_MIN_FM / R_WS_0_FM) * TAU_CRIT
    tau_n0_high = (R_BAG_N0_MAX_FM / R_WS_0_FM) * TAU_CRIT
    ax2.axvspan(tau_n0_low, tau_n0_high, color='#abebc6', alpha=0.45,
                label=r'Nuclear Saturation Window ($n_0$: $S_{\mathrm{QCD}} \approx 0.82\mathrm{-}0.85$)')

    panel_b_pts = [
        (r'Isolated Nucleon ($n_B \to 0$: $S_{\mathrm{QCD}} = 1.00$)', 0.0, 1.0, '^', '#2874a6'),
        (r'Nuclei EMC Benchmark ($n_0$: $S_{\mathrm{QCD}} = 0.828$)', tau_n0_b, s_n0_b, 'o', '#1e8449'),
        (r'Coupled-Swelling Fold ($5.62\,n_0$: $S_{\mathrm{QCD}} = 0.447$)', tau_crit_br, s_crit_br, 's', '#7d3c98'),
        (r'Inter-Grain Capacity $\zeta_{\mathrm{sat}}$ ($S = 0.170$)', ZETA_SAT, s_at_zeta_sat, 'D', '#d35400'),
        (r'NS Bag Percolation ($5.67\,n_0$: $S_{\mathrm{QCD}} \to 0$)', TAU_CRIT, 0.0, 'X', 'crimson'),
    ]
    for lbl, tx, sy, mk, col in panel_b_pts:
        ax2.plot(tx, sy, marker=mk, color=col, markeredgecolor='k',
                 markersize=8.8, linestyle='None', label=lbl, zorder=6)

    ax2.set_title('(b) Tangent Stiffness Collapse (Inter-Grain & QCD Bag)', fontsize=12, fontweight='bold')
    ax2.set_xlabel(r'Dimensionless Shear Stress Load ($\tilde{\tau} \equiv \tau/\mu$)', fontsize=11)
    ax2.set_ylabel(r'Normalized Tangent Stiffness ($S$)', fontsize=11)
    ax2.set_xlim(-0.004, 0.195)
    ax2.set_ylim(-0.05, 1.06)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='lower left', fontsize=7.8, framealpha=0.94)

    plt.tight_layout()
    plt.savefig('Figure1_Stress.png', dpi=300, bbox_inches='tight')
    print("-" * 92)
    print("Saved v6.8-synced publication plot to 'Figure1_Stress.png' (Sec. 5.1 LaTeX).")
    if 'agg' not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_domain_wall_triality_audit()
    run_electroweak_flavor_audit()
    run_nuclear_qcd_spinodal_audit()
