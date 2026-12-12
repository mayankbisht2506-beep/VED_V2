# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy matplotlib

import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# VACUUM ELASTODYNAMICS: SECTION 5.1-5.2 VALIDATION SUITE (PAPER-SYNCED)
# =============================================================================

# Preserve exact RNG seed and draw sequence for Section 5.1.1 reproducibility
np.random.seed(42)

# --- 1. FUNDAMENTAL TOPOLOGICAL & PHYSICAL INVARIANTS ---

ALPHA_0_INV = 137.0                                  # Bare container stiffness (Sec. 4.1, Eq. 41)
TAU_CRIT = 1.0 / (2.0 * np.pi)                       # Frenkel spinodal stress limit ~ 0.159155 (Eq. 4)
SAFETY_MARGIN = 1.0 - (2.0 / ALPHA_0_INV)            # Radiative safety margin = 135/137 ~ 0.985401 (Eq. 61)
SIGMA_TAU_MAX = SAFETY_MARGIN * TAU_CRIT             # Zeta_sat ~ 0.156832 (Eq. 62)
TAU_BARE = 1.0 / 480.0                               # Bare bi-lattice load (K=240, 1/2 split, Eq. 44)


def barut_mass_ratio(n, alpha_inv=ALPHA_0_INV):
    """Derived Barut Euclidean breather mass ratio M_n / m_e (Appendix H.4)."""
    return 1.0 + 1.5 * alpha_inv * sum(k**4 for k in range(1, n + 1))


RATIO_MU = barut_mass_ratio(1)    # 206.5
RATIO_TAU = barut_mass_ratio(2)   # 3494.5
RATIO_4TH = barut_mass_ratio(3)   # 20140.0
BARUT_SUM = 1.0 + np.sqrt(RATIO_MU) + np.sqrt(RATIO_TAU)  # 74.484404

# Topological Saturation Ceiling load for ground-state electron (Sec. 5.1, Eq. 64)
TAU_CEILING = SIGMA_TAU_MAX / BARUT_SUM  # ~ 0.00210556

# BPS Saturation Mass Ceilings (Sec. 4.2 & Sec. 5.1.1)
M_P_RED_MEV = 2.435e21
M_e_BPS_EXACT = M_P_RED_MEV * np.exp(-16.0 * np.pi * np.sqrt(SAFETY_MARGIN))
M_e_CEILING = 0.520  # Rounded Sec. 4.2 anchor (exact: 0.5205 MeV)
M_mu_CEILING = M_e_CEILING * RATIO_MU
M_tau_CEILING = M_e_CEILING * RATIO_TAU
M_4th_CEILING = M_e_CEILING * RATIO_4TH

# Empirical CODATA lepton masses (MeV) for Sec. 5.1.2 & Sec. 5.2 checks
M_e_OBS, M_mu_OBS, M_tau_OBS = 0.51099895, 105.6583755, 1776.86


# --- 2. STRESS-CONTROLLED FRENKEL EQUILIBRIUM FUNCTIONS ---

def calculate_virial_load(mass, base_load=TAU_CEILING, ref_mass=M_e_CEILING):
    """Far-field Virial load scaling: M ~ tau_tilde^2 => tau_tilde = base_load * sqrt(M / M_e)."""
    return base_load * np.sqrt(mass / ref_mass)


def restoring_stress(gamma_true):
    """Periodic sinusoidal Frenkel restoring stress: tau / mu = sin(2*pi*gamma_true) / (2*pi)."""
    return np.sin(2.0 * np.pi * gamma_true) / (2.0 * np.pi)


def equilibrium_true_strain(tau_tilde):
    """True displacement strain gamma_true(tau_tilde) = arcsin(2*pi*tau_tilde) / (2*pi)."""
    arg = 2.0 * np.pi * np.asarray(tau_tilde, dtype=float)
    out = np.full_like(arg, np.nan, dtype=float)
    valid = np.abs(arg) <= 1.0
    out[valid] = np.arcsin(arg[valid]) / (2.0 * np.pi)
    return out.item() if np.ndim(tau_tilde) == 0 else out


def tangent_stiffness(tau_tilde):
    """Stress-controlled spinodal tangent stiffness: S(tau_tilde) = sqrt(1 - (2*pi*tau_tilde)^2)."""
    arg = 2.0 * np.pi * np.asarray(tau_tilde, dtype=float)
    out = np.full_like(arg, np.nan, dtype=float)
    valid = np.abs(arg) <= 1.0
    out[valid] = np.sqrt(1.0 - arg[valid] ** 2)
    return out.item() if np.ndim(tau_tilde) == 0 else out


# --- 3. SIMULATION A: MULTIPLICATIVE HIERARCHY SEARCH (Sec. 5.1.1) ---

def run_hierarchy_search_ratios(n_samples=10_000_000):
    print("\n=== SIMULATION A: MULTIPLICATIVE MASS HIERARCHY SEARCH (Sec. 5.1.1) ===")
    print(f"Generating {n_samples:,} random multiplicative hierarchies...")

    # Keep exact 4 RNG draws to preserve bit-for-bit reproducibility with seed(42)
    t1 = np.abs(np.random.normal(TAU_CEILING, 0.0005, n_samples))
    low_bound, high_bound = 1.0, np.sqrt(200_000.0)
    scale_2 = np.random.uniform(low_bound, high_bound, n_samples)
    scale_3 = np.random.uniform(low_bound, high_bound, n_samples)
    scale_4 = np.random.uniform(low_bound, high_bound, n_samples)

    t2 = t1 * scale_2
    del scale_2
    t3 = t2 * scale_3
    del scale_3
    total_3_load = t1 + t2 + t3
    del t1, t2

    success_mask = (total_3_load > 0.98 * TAU_CRIT) & (total_3_load < TAU_CRIT)
    count_3_gen = int(np.sum(success_mask))
    percent_3_gen = (count_3_gen / n_samples) * 100.0

    t4_surv = t3[success_mask] * scale_4[success_mask]
    del t3, scale_4
    total_4_surv = total_3_load[success_mask] + t4_surv
    del total_3_load

    fractured_4th_count = int(np.sum(total_4_surv > TAU_CRIT))
    fracture_rate = (fractured_4th_count / count_3_gen) * 100.0 if count_3_gen > 0 else 100.0
    single_4th_rate = (int(np.sum(t4_surv > TAU_CRIT)) / count_3_gen) * 100.0 if count_3_gen > 0 else 100.0

    print(f"[-] Universes Generated:        {n_samples:,}")
    print(f"[-] Stable 3-Gen Hierarchies:   {count_3_gen}")
    print(f"[-] 3-Gen Success Prob:         {percent_3_gen:.4f}% (Paper: ~0.0033%)")
    print(f"[-] Overall Rejection Rate:     {100.0 - percent_3_gen:.4f}% (Paper: >99.99%)")
    print(f"[-] 4th-Gen Cumulative Frac:    {fracture_rate:.2f}% (Paper: 100.00%)")
    print(f"[-] 4th-Gen Single-Defect Frac: {single_4th_rate:.2f}% (Barut n=3: 2*pi*tau_4 = 1.88 > 1)")


# --- 4. SIMULATION B: INDEPENDENT LOG-UNIFORM CHECK (Sec. 5.1.1) ---

def run_independent_uniqueness_check(n_trials=10_000_000):
    print("\n=== SIMULATION B: LOG-UNIFORM UNCONSTRAINED CHECK (Sec. 5.1.1) ===")
    print(f"Testing {n_trials:,} independent log-uniform load spectra...")

    t1 = np.exp(np.random.uniform(np.log(1e-4), np.log(1.0), n_trials))
    t2 = np.exp(np.random.uniform(np.log(1e-4), np.log(1.0), n_trials))
    t3 = np.exp(np.random.uniform(np.log(1e-4), np.log(1.0), n_trials))

    total_load = t1 + t2 + t3
    successes = int(np.sum((total_load > 0.98 * TAU_CRIT) & (total_load < TAU_CRIT)))
    p_value = successes / n_trials

    print(f"[-] Random Successes: {successes}")
    print(f"[-] P-Value:          {p_value:.6f} (Paper: ~0.0041 < 0.01)")


# --- 5. SIMULATION C: SPINODAL TABLE 1, MASS CEILINGS & FIGURE 1 ---

def run_lepton_stability_analysis():
    print("\n=== SIMULATION C: STRESS-CONTROLLED SPINODAL AUDIT (Table 1, Sec. 5.2 & Fig. 1) ===")

    # 1. Non-circular Ab Initio Bare Floor Check (tau_bare = 1/480, Eq. 44)
    bare_e = TAU_BARE
    bare_mu = bare_e * np.sqrt(RATIO_MU)
    bare_tau = bare_e * np.sqrt(RATIO_TAU)
    bare_4th = bare_e * np.sqrt(RATIO_4TH)
    bare_sum = bare_e + bare_mu + bare_tau
    bare_pct = (bare_sum / TAU_CRIT) * 100.0

    # 2. Non-circular Empirical CODATA Dressed Check & Hadronic Gap (Sec. 5.1.2)
    obs_e = TAU_BARE
    obs_mu = calculate_virial_load(M_mu_OBS, obs_e, M_e_OBS)
    obs_tau = calculate_virial_load(M_tau_OBS, obs_e, M_e_OBS)
    obs_sum = obs_e + obs_mu + obs_tau
    hadronic_gap = SIGMA_TAU_MAX - obs_sum

    # 3. Section 5.2 Far-Field Hookean vs. Core-Crest Anharmonic Mass Ceilings
    m_hooke_max_gev = M_e_OBS * ((TAU_CRIT / TAU_BARE) ** 2) / 1000.0
    m_anharm_max_gev = (M_e_OBS / (1.0 - np.sqrt(1.0 - (np.pi / 240.0) ** 2))) / 1000.0

    # 4. Table 1 Saturation Ceiling Loads & Stress-Controlled Tangent Stiffnesses
    tau_e = TAU_CEILING
    tau_mu = calculate_virial_load(M_mu_CEILING, tau_e, M_e_CEILING)
    tau_tau = calculate_virial_load(M_tau_CEILING, tau_e, M_e_CEILING)
    tau_4th = calculate_virial_load(M_4th_CEILING, tau_e, M_e_CEILING)
    ceiling_sum = tau_e + tau_mu + tau_tau

    print(f"[1. Non-Circular Ab Initio Bare Floor (tau_bare = 1/480, Eq. 44)]")
    print(f"    Bare Loads (e, mu, tau):   {bare_e:.6f}, {bare_mu:.6f}, {bare_tau:.6f}")
    print(f"    Bare 3-Gen Sum:            {bare_sum:.5f} ({bare_pct:.2f}% of tau_crit = 0.15915)")
    print(f"    Isolated Bare 4th-Gen:     tau_4 = {bare_4th:.5f} (2*pi*tau_4 = {2*np.pi*bare_4th:.3f} > 1)")
    print(f"    BPS Electron Ceiling:      {M_e_BPS_EXACT:.4f} MeV (Mu: {M_mu_CEILING:.1f}, Tau: {M_tau_CEILING:.1f}, 4th: {M_4th_CEILING/1e3:.2f} GeV)")
    print("-" * 78)
    print(f"[2. Physical CODATA Dressed Load, Hadronic Gap & Sec. 5.2 Ceilings]")
    print(f"    Dressed 3-Gen Sum:         {obs_sum:.5f} ({(obs_sum / TAU_CRIT) * 100:.2f}% of tau_crit)")
    print(f"    Hadronic Phase-Space Gap:  {hadronic_gap:.5f} (Matches 0.00194 in Sec. 5.1 & 5.1.2)")
    print(f"    Sec. 5.2 Mass Ceilings:    Hookean = {m_hooke_max_gev:.2f} GeV | Core Anharmonic = {m_anharm_max_gev:.2f} GeV (Eq. 73)")
    print("-" * 78)
    print(f"[3. Table 1: Stress-Controlled Spinodal Equilibrium Strain & Tangent Stiffness]")
    for label, val in [("Electron (n=0)", tau_e), ("Muon (n=1)", tau_mu),
                       ("Tau (n=2)", tau_tau), ("3-Gen Ceiling Sum", ceiling_sum),
                       ("4th Gen (n=3)", tau_4th)]:
        ratio = val / TAU_CRIT
        g_true = equilibrium_true_strain(val)
        stiff = tangent_stiffness(val)
        status = (
            f"gamma_true = {g_true:.4f} | Stable (S = {stiff:.2f})"
            if not np.isnan(stiff)
            else "gamma_true =   ---  | Fold Catastrophe (No Equilibrium)"
        )
        print(f"    {label:<18} | tau = {val:.5f} | tau/tau_crit = {ratio:.3f} | {status}")

    # --- 5. Two-Panel Publication Plot Saved to Both Fig1.png & Archive Name ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.3))

    # Panel (a): Restoring Shear Stress vs. True Displacement Strain
    gamma_grid = np.linspace(0.0, 0.50, 500)
    ax1.plot(gamma_grid, restoring_stress(gamma_grid), 'b-', lw=2.2,
             label=r'Frenkel Stress $\tilde{\tau}(\gamma_{\mathrm{true}})$')
    ax1.axvspan(0.25, 0.50, color='mistyrose', alpha=0.5, label=r'Post-Spinodal ($S < 0$)')
    ax1.axhline(TAU_CRIT, color='crimson', ls='--', lw=1.6,
                label=rf'Spinodal Crest $\tilde{{\tau}}_{{\mathrm{{crit}}}} \approx {TAU_CRIT:.4f}$')

    markers = [
        ('Electron ($n=0$)', tau_e, 'o', 'forestgreen'),
        ('Muon ($n=1$)', tau_mu, 'o', 'royalblue'),
        ('Tau ($n=2$)', tau_tau, 'o', 'gold'),
        ('3-Gen Sum (98.54%)', ceiling_sum, 'D', 'darkorange'),
    ]
    for name, t_val, mk, col in markers:
        g_true = equilibrium_true_strain(t_val)
        ax1.plot(g_true, t_val, marker=mk, color=col, markeredgecolor='k',
                 markersize=8.5, linestyle='None', label=name, zorder=5)

    ax1.axhline(tau_4th, color='darkred', ls='-.', lw=1.8,
                label=rf'4th Gen ($\tilde{{\tau}}_4 \approx {tau_4th:.3f} > \tilde{{\tau}}_{{\mathrm{{crit}}}}$)')
    ax1.annotate('98.54% Saturation\n($\\Sigma\\tilde{\\tau}_{\\max} = 0.1568$)',
                 xy=(equilibrium_true_strain(ceiling_sum), ceiling_sum),
                 xytext=(0.025, 0.215),
                 fontsize=9.2,
                 arrowprops=dict(arrowstyle='->', lw=1.3, color='black'))

    ax1.set_title('(a) Stress-Controlled Frenkel Equilibrium', fontsize=12, fontweight='bold')
    ax1.set_xlabel(r'True Lattice Displacement Strain ($\gamma_{\mathrm{true}}$)', fontsize=11)
    ax1.set_ylabel(r'Dimensionless Virial Shear Load ($\tilde{\tau} \equiv \tau/\mu$)', fontsize=11)
    ax1.set_xlim(0.0, 0.50)
    ax1.set_ylim(0.0, 0.36)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right', bbox_to_anchor=(0.99, 0.81), ncol=2,
               fontsize=7.6, columnspacing=0.9, handletextpad=0.4, framealpha=0.94)

    # Panel (b): Tangent Shear Stiffness S(tau_tilde) vs. Virial Shear Load
    tau_grid = np.linspace(0.0, TAU_CRIT, 500)
    ax2.plot(tau_grid, tangent_stiffness(tau_grid), 'navy', lw=2.2,
             label=r'$S(\tilde{\tau}) = \sqrt{1 - (2\pi\tilde{\tau})^2}$')
    ax2.axvspan(TAU_CRIT, 0.33, color='mistyrose', alpha=0.55,
                label='Fold Catastrophe Zone (No Static Equilibrium)')
    ax2.axvline(TAU_CRIT, color='crimson', ls='--', lw=1.6)

    for name, t_val, mk, col in markers:
        ax2.plot(t_val, tangent_stiffness(t_val), marker=mk, color=col,
                 markeredgecolor='k', markersize=8.5, linestyle='None', zorder=5)

    ax2.plot(tau_4th, 0.0, marker='X', color='red', markeredgecolor='darkred',
             markersize=11, linestyle='None', label='4th Gen Failure ($2\\pi\\tilde{\\tau}_4 = 1.88 > 1$)', zorder=6)

    ax2.set_title('(b) Spinodal Tangent Stiffness Collapse', fontsize=12, fontweight='bold')
    ax2.set_xlabel(r'Dimensionless Virial Shear Load ($\tilde{\tau} \equiv \tau/\mu$)', fontsize=11)
    ax2.set_ylabel(r'Normalized Tangent Stiffness ($S$)', fontsize=11)
    ax2.set_xlim(0.0, 0.33)
    ax2.set_ylim(-0.05, 1.06)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right', fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    for fname in ('Fig1.png', 'Figure1_Stress_Strain.png'):
        plt.savefig(fname, dpi=300, bbox_inches='tight')
    print("-" * 78)
    print("Saved publication plot to 'Fig1.png' (Section 5.1 LaTeX) and 'Figure1_Stress_Strain.png'.")
    plt.show()


if __name__ == "__main__":
    run_hierarchy_search_ratios()
    run_independent_uniqueness_check()
    run_lepton_stability_analysis()
