#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.8-v11): JWST HALO ASSEMBLY & GC CHRONOMETRY AUDIT
# Canonical Module: ved_sec9_10_jwst_halo_chronometry_audit.py
#
# Synchronized with main_updated_v6_8-v11.tex:
#   - Sec. 8.1.1 (Eq. 102) & Sec. 9.10: Eshelby-Gauss Vacuole Lock (G_local === G_0
#     inside bound stellar halos -> invariant stellar M/L and evolution rates)
#     and Globular-Cluster Chronometry Audit (Valcin et al. 2020 vs. 2025-2026
#     Gaia recalibrations across Thin-Seam Floor [13.80-13.91 Gyr], Pre-Rec
#     Unpinning [13.13-13.26 Gyr], and Static Thick-Seam [12.49 Gyr]).
#   - Sec. 9.10.1: Early-Susceptibility Branch Comparison of Eisenstein-Hu
#     Linear Fluctuation Amplitude sigma(10^11 M_sun, z = 10) at n_s = 0.9649
#     (Thin-Seam Pure Elastic w = -1: -0.50%; Thin-Seam 2B Zener: -2.4% to -2.7%;
#     Pre-Rec p = 3 Unpinning: +3.5% to +6.1%).
#   - Sec. 7.1.3 (Eqs. 64-67), Sec. 7.6.3 (Eq. 92), Sec. 9.10.1 (Eq. 122) &
#     Sec. 10.3: Pre-Jamming Spectral-Tilt Rare-Peak Boost (n_s = 0.9649 -> 0.9888,
#     Delta n_s = +0.0239 ~ +0.024 -> +5.3% RMS boost at k ~ 3.7 Mpc^-1;
#     2.2-2.7x Gaussian tail vs. 1.7-1.9x ellipsoidal Sheth-Tormen boost across
#     nu in [4.0, 4.5], and 2.34-2.88x cumulative n(>10^11 M_sun) at z = 10-11.3).
# =============================================================================

# --- 1. PLANCK 2018 & VED INVARIANTS (SECS. 1.2, 5.1, 7.1, 7.2, 8.1.1 & 9.10) ---
ALPHA_IR_INV = 137.035999                                # Frozen Thomson limit (Eq. 38)
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
WB_PLANCK = 0.02237
OMEGA_NU_PHYS = 0.00064                                  # Minimal 0.06 eV massive-nu benchmark (Eq. 64)
WM_PLANCK = OM_PLANCK * ((H0_PLANCK / 100.0) ** 2)       # 0.143065 (~0.1431)
FB_PLANCK = WB_PLANCK / (WM_PLANCK - OMEGA_NU_PHYS)      # 0.15707 (~0.1571)
NS_PLANCK = 0.9649
K_PIV = 0.05                                             # CMB scalar pivot [Mpc^-1]

P_C = 0.311608                                           # Simple Cubic site percolation (Eq. 12 / Eq. 61)
TAU_CRIT = 1.0 / (2.0 * np.pi)                           # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / ALPHA_IR_INV)         # 0.1568321 interfacial capacity (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0                             # 0.0522774 thick-seam pinned load (Eq. 76)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)                      # 0.9735105 viscous braking factor (Eq. 78)
Y_MAX = 0.418 / 2.0                                      # 0.2090 percolation compliance (Eq. 15)
DELTA_GEO = 0.225                                        # sin(theta_C) thick-seam ansatz (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)                    # 0.177975 compliance shift (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)                        # 1.216508 Epoch I thick-seam ceiling (Eq. 71)
G_LOCAL_RATIO = 1.0                                      # Eshelby-Gauss vacuole lock (Eq. 102)

H_FAST = 75.6129                                         # Thick-seam Epoch I ceiling (Eq. 73)
H_LOCAL = H_FAST * B_VISC                                # 73.6100 km/s/Mpc (Eq. 79)
H_LOC_100 = H_LOCAL / 100.0
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))        # 0.270278 clustering matter (Eq. 75)
WM_VED = P_C * ((H_FAST / 100.0) ** 2) / G_EARLY         # 0.14645 (Eq. 64)
WCB_VED = WM_VED - OMEGA_NU_PHYS                         # 0.14581 (Eq. 64)
FB_VED = ZETA_SAT                                        # 0.15683 conserved baryon ceiling (Eq. 65)
WB_VED = FB_VED * WCB_VED                                # 0.02287 (Eq. 66)
OB_PHYS_0 = WB_VED / (H_LOC_100 ** 2)                    # 0.0422 (Eq. 67)

# Auxiliary Thick-Seam Silk-Damping-Compensated Spectral Tilt (Sec. 7.6.3 Eq. 92 & Sec. 9.10.1 Eq. 122)
DELTA_NS = -0.5 * ((G_EARLY ** (-0.25)) - 1.0)           # +0.02391 (~+0.024)
NS_VED = NS_PLANCK + DELTA_NS                            # 0.98881 (~0.989)

RHO_CRIT_H2 = 2.775366e11                                # M_sun / Mpc^3
RHO_M0_PL = RHO_CRIT_H2 * WM_PLANCK
RHO_M0_VED = RHO_CRIT_H2 * WM_VED


# --- 2. EISENSTEIN-HU MULTI-BRANCH z = 10 VARIANCE & SHETH-TORMEN HMF ENGINE ---
def eisenstein_hu_transfer(k_mpc, wm_val, wb_val, g_early_val=1.0):
    """Eisenstein & Hu (1998) baryon-informed matter transfer function T(k)."""
    theta_27 = 2.7255 / 2.7
    fb = wb_val / wm_val
    s_mpc = (44.5 * np.log(9.83 / wm_val) / np.sqrt(1.0 + 10.0 * (wb_val ** 0.75))) / np.sqrt(g_early_val)
    alpha_g = 1.0 - 0.328 * np.log(431.0 * wm_val) * fb + 0.38 * np.log(22.3 * wm_val) * (fb ** 2)
    gamma_eff = np.sqrt(g_early_val) * wm_val * (alpha_g + (1.0 - alpha_g) / (1.0 + (0.43 * k_mpc * s_mpc) ** 4))
    q = k_mpc * (theta_27 ** 2) / gamma_eff
    L0 = np.log(2.0 * np.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return L0 / (L0 + C0 * (q ** 2))


def top_hat_window(x):
    return np.where(x < 1.0e-4, 1.0 - (x ** 2) / 10.0, 3.0 * (np.sin(x) - x * np.cos(x)) / (x ** 3))


_K_GRID = np.geomspace(1.0e-4, 200.0, 6000)
_DLNK = np.log(_K_GRID[1] / _K_GRID[0])


def rel_sigma_1e11_z10(wm_val, wb_val, ns_val=NS_PLANCK, g_early_val=1.0):
    """
    Evaluates high-z (z = 10, pre-jamming matter domination) top-hat RMS fluctuation
    sigma(10^11 M_sun, z = 10) relative to Planck 2018 at fixed CMB A_s, including
    k >> k_fs massive-neutrino free-streaming weight (w_cb / w_m).
    """
    def _raw_var(wm_v, wb_v, ns_v, ge_v):
        rho_m0 = RHO_CRIT_H2 * wm_v
        r_lag = ((3.0 * 1.0e11) / (4.0 * np.pi * rho_m0)) ** (1.0 / 3.0)
        wcb_fac = (wm_v - OMEGA_NU_PHYS) / wm_v
        tk = eisenstein_hu_transfer(_K_GRID, wm_v, wb_v, ge_v)
        return float(
            np.sum(
                (_K_GRID ** 4) * ((_K_GRID / K_PIV) ** (ns_v - 1.0)) *
                ((wcb_fac * tk / (ge_v * wm_v)) ** 2) * (top_hat_window(_K_GRID * r_lag) ** 2)
            ) * _DLNK
        )

    v_pl = _raw_var(WM_PLANCK, WB_PLANCK, NS_PLANCK, 1.0)
    v_br = _raw_var(wm_val, wb_val, ns_val, g_early_val)
    return float(np.sqrt(v_br / v_pl) - 1.0) * 100.0


def sheth_tormen_multiplicity(nu_val):
    """Ellipsoidal Sheth & Tormen (1999) multiplicity function f_ST(nu) (q_ST = a = 0.707, p = 0.3)."""
    a_st, p_st, q_st = 0.3222, 0.3, 0.707
    # Note: binary '*' operators kept at line ends to prevent paste corruption
    return (
        a_st * np.sqrt(2.0 * q_st / np.pi) *
        (1.0 + ((q_st * (nu_val ** 2)) ** (-p_st))) *
        nu_val * np.exp(-0.5 * q_st * (nu_val ** 2))
    )


def sheth_tormen_hmf(M_h, z_val, is_ved=False):
    """
    Sheth & Tormen (1999) differential halo mass function dn/dlnM_h at z >= 10,
    calibrated to Planck 2018 linear top-hat variance sigma(10^11 M_sun, z=10) = 0.3465
    with Eq. (122)'s pre-jamming spectral-tilt boost (k_eff / k_piv)^(Delta n_s / 2).
    """
    M_arr = np.atleast_1d(M_h).astype(float)
    rho_m0 = RHO_M0_VED if is_ved else RHO_M0_PL
    alpha_slope = 0.120  # Local top-hat slope -d(ln sigma)/d(ln M) across 10^10.5-10^11.5 M_sun
    sigma_lcdm = 0.3465 * ((M_arr / 1.0e11) ** (-alpha_slope)) * (11.0 / (1.0 + z_val))

    R_lag = ((3.0 * M_arr) / (4.0 * np.pi * rho_m0)) ** (1.0 / 3.0)
    k_eff = np.pi / R_lag
    tilt_boost = (k_eff / K_PIV) ** (DELTA_NS / 2.0)    # Eq. (122)
    sigma_M = sigma_lcdm * tilt_boost if is_ved else sigma_lcdm

    q_st = 0.707
    delta_c = 1.686
    nu = delta_c / sigma_M
    nu_eff = np.sqrt(q_st) * nu
    f_nu = sheth_tormen_multiplicity(nu)
    dn_dlnM = (rho_m0 / M_arr) * f_nu * alpha_slope
    return dn_dlnM, sigma_M, nu, nu_eff, k_eff, tilt_boost


def cumulative_halo_density(mh_grid, z_val, is_ved=False):
    n_cum = np.empty_like(mh_grid, dtype=float)
    for idx, mh_min in enumerate(mh_grid):
        m_int = np.geomspace(mh_min, 1.0e14, 160)
        dn = sheth_tormen_hmf(m_int, z_val, is_ved=is_ved)[0]
        n_cum[idx] = trapezoid(dn, np.log(m_int))
    return n_cum


def cumulative_stellar_density(m_star_grid, z_val, eps_star, is_ved=False):
    fb_val = FB_VED if is_ved else FB_PLANCK
    mh_req = np.asarray(m_star_grid, dtype=float) / (fb_val * eps_star)
    return cumulative_halo_density(mh_req, z_val, is_ved=is_ved)


# --- 3. EXECUTE 3-STAGE CHRONOMETRY & JWST HALO AUDIT ---
def run_jwst_chronometry_audit():
    print("=" * 108)
    print("VACUUM ELASTODYNAMICS (v6.8-v11): GLOBULAR-CLUSTER CHRONOMETRY & JWST HALO ASSEMBLY AUDIT (SECS. 9.10 & 10.3)")
    print("=" * 108)

    # Stage I: Globular-Cluster Chronometry Across Tier II Branches (Sec. 9.10)
    sig_v20_gc = float(np.hypot(0.10, 0.50))   # Valcin et al. (2020) t_GC = 13.32 +- 0.10 +- 0.50 Gyr
    sig_v20_tu = float(np.hypot(0.14, 0.50))   # Valcin et al. (2020) t_U  = 13.50 (+0.16/-0.14) +- 0.50 Gyr
    sig_v25_lo = float(np.hypot(0.14, 0.23))   # Valcin et al. (2025) t_U  = 13.57 (+0.16/-0.14) +- 0.23 Gyr
    sig_v26_tu = float(np.hypot(0.25, 0.23))   # Valcin et al. (2026) t_U  = 13.81 +- 0.25 +- 0.23 Gyr

    t_thick = 12.49
    s_th_v20_gc = (13.32 - t_thick) / sig_v20_gc
    s_th_v20_tu = (13.50 - t_thick) / sig_v20_tu
    s_th_v25 = (13.57 - t_thick) / sig_v25_lo
    s_th_v26 = (13.81 - t_thick) / sig_v26_tu

    s_p3_lo = (13.57 - 13.26) / sig_v25_lo
    s_p3_hi = (13.81 - 13.24) / sig_v26_tu
    s_p26_hi = (13.81 - 13.13) / sig_v26_tu
    s_thin_max = max(abs(13.80 - 13.81), abs(13.91 - 13.81)) / sig_v26_tu

    print("[Stage I - Bound Stellar Gravity Lock (Eq. 102) & Globular-Cluster Chronometry (Sec. 9.10)]")
    print(
        f"  Eshelby-Gauss Vacuole Lock:        G_local / G_0 = {G_LOCAL_RATIO:.3f} => Stellar M/L Boost = "
        f"{G_LOCAL_RATIO ** 4:.3f}x (zero Kramers over-aging)"
    )
    print(
        f"  Static Thick-Seam (t_0=12.49 Gyr): {s_th_v20_gc:.2f}s vs. Valcin20 GC (13.32) | {s_th_v20_tu:.2f}s vs. Valcin20 t_U (13.50) | "
        f"{s_th_v26:.2f}s-{s_th_v25:.2f}s vs. Gaia Valcin25/26 (13.57/13.81)"
    )
    print(
        f"  Pre-Rec Unpinning (13.13-13.26):   p=3 (13.24-13.26 Gyr) = {s_p3_lo:.2f}s-{s_p3_hi:.2f}s | "
        f"p=2.60 (13.13 Gyr) <= {s_p26_hi:.2f}s vs. Valcin25/26"
    )
    print(
        f"  Thin-Seam Floor (13.80-13.91 Gyr): <= {s_thin_max:.2f}s (< 0.4s full concordance with Valcin26 13.81 +- 0.34 Gyr)"
    )
    print("-" * 108)

    # Stage II: Early-Susceptibility Branch Comparison of sigma(10^11 M_sun, z = 10) at n_s = 0.9649 (Sec. 9.10.1)
    ds_w1 = rel_sigma_1e11_z10(0.14186, 0.02215, NS_PLANCK, 1.0)
    ds_2bz_lo = rel_sigma_1e11_z10(0.13710, 0.02140, NS_PLANCK, 1.0)
    ds_2bz_hi = rel_sigma_1e11_z10(0.13977, 0.02237, NS_PLANCK, 1.0)
    ds_p3_lo = rel_sigma_1e11_z10(0.14780, 0.02237, NS_PLANCK, 1.0)
    ds_p3_hi = rel_sigma_1e11_z10(0.15139, 0.02237, NS_PLANCK, 1.0)

    print("[Stage II - Early-Susceptibility Branch Shifts in sigma(10^11 M_sun, z = 10) at n_s = 0.9649 (Sec. 9.10.1)]")
    print(
        f"  Thin-Seam Pure Elastic (w=-1, wm=0.1419):      {ds_w1:+.2f}% vs. Planck (Sec. 9.10.1: within ~0.5%-0.7%)"
    )
    print(
        f"  Thin-Seam 2B Zener (wm=0.1371-0.1398):         {ds_2bz_lo:+.2f}% to {ds_2bz_hi:+.2f}% (Sec. 9.10.1: lowers by ~2.4%-3%)"
    )
    print(
        f"  Pre-Rec p=3 Unpinning (wm=0.1478-0.1514):      {ds_p3_lo:+.2f}% to {ds_p3_hi:+.2f}% (Sec. 9.10.1: enhances by +3.5%-6.2%)"
    )
    print("-" * 108)

    # Stage III: Pre-Jamming Spectral-Tilt Rare-Peak Boost (Eq. 122, Sec. 9.10.1 & Sec. 10.3)
    mh_bench = 1.0e11
    _, sig_pl_10, nu_pl_10, nueff_10, k_11, tilt_11 = sheth_tormen_hmf(mh_bench, 10.0, is_ved=False)
    _, _, nu_pl_11, nueff_11, _, _ = sheth_tormen_hmf(mh_bench, 11.0, is_ved=False)

    b_ref = float(tilt_11[0])  # 1.0529 (~1.053, +5.3%)
    gauss_40 = float(np.exp(0.5 * (4.0 ** 2) * (1.0 - (b_ref ** (-2)))))
    gauss_45 = float(np.exp(0.5 * (4.5 ** 2) * (1.0 - (b_ref ** (-2)))))
    st_40 = float(sheth_tormen_multiplicity(4.0 / b_ref) / sheth_tormen_multiplicity(4.0))
    st_45 = float(sheth_tormen_multiplicity(4.5 / b_ref) / sheth_tormen_multiplicity(4.5))

    nh_pl_z10 = float(cumulative_halo_density(np.array([mh_bench]), 10.0, is_ved=False)[0])
    nh_vd_z10 = float(cumulative_halo_density(np.array([mh_bench]), 10.0, is_ved=True)[0])
    nh_pl_z113 = float(cumulative_halo_density(np.array([mh_bench]), 11.3, is_ved=False)[0])
    nh_vd_z113 = float(cumulative_halo_density(np.array([mh_bench]), 11.3, is_ved=True)[0])

    boost_z10 = nh_vd_z10 / nh_pl_z10
    boost_z113 = nh_vd_z113 / nh_pl_z113

    assert nh_pl_z10 > 0.0 and nh_vd_z10 > 0.0
    assert round(b_ref, 3) == 1.053
    assert 2.15 <= gauss_40 <= 2.25 and 2.65 <= gauss_45 <= 2.75
    assert 1.65 <= st_40 <= 1.75 and 1.88 <= st_45 <= 1.98
    assert round(s_th_v20_gc, 2) == 1.63 and round(s_th_v20_tu, 2) == 1.95

    print("[Stage III - Pre-Jamming Spectral-Tilt Rare-Peak Boost (n_s = 0.989, Eq. 122, Secs. 9.10.1 & 10.3)]")
    print(
        f"  Conserved Baryon Partition:        f_b = {FB_VED:.5f} (omega_b = {WB_VED:.5f}, Omega_b,0^phys = {OB_PHYS_0:.4f}; Eqs. 65-67)"
    )
    print(
        f"  10^11 M_sun Halo Scale & RMS Tilt: k_eff = {k_11[0]:.2f} Mpc^-1 (k/k_piv = {k_11[0] / K_PIV:.1f}; Eq. 122: ~72) -> "
        f"sigma boost = {b_ref:.3f} ({(b_ref - 1.0) * 100.0:+.1f}%)"
    )
    print(
        f"  Analytic Tail Boost (nu=4.0-4.5):  Gaussian Press-Schechter = {gauss_40:.2f}x-{gauss_45:.2f}x (Paper: 2.2-2.7x) | "
        f"Ellipsoidal Sheth-Tormen = {st_40:.2f}x-{st_45:.2f}x (Paper: ~1.7-1.9x)"
    )
    print(
        f"  Cumulative n(>10^11 M_sun) Integral: {boost_z10:.2f}x (z=10, nu_eff={nueff_10[0]:.2f}) to {boost_z113:.2f}x (z=11.3) "
        f"[relieves starburst efficiency eps_* from ~80-100% to ~30-40%]"
    )
    print("=" * 108)

    # --- 4. TWO-PANEL PUBLICATION FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.6))

    # Panel (a): Cumulative Sheth-Tormen Halo Mass Function Boost at z = 10 and z = 11.3
    mh_grid = np.geomspace(1.0e10, 5.0e11, 100)
    ax1.loglog(
        mh_grid, cumulative_halo_density(mh_grid, 10.0, False), "k--", lw=2.0,
        label=r"Planck $\Lambda$CDM ($z = 10$, $n_s = 0.965$)",
    )
    ax1.loglog(
        mh_grid, cumulative_halo_density(mh_grid, 10.0, True), "r-", lw=2.6,
        label=rf"VED Pre-Jamming Tilt ($z = 10$, $n_s = {NS_VED:.3f}$, ${boost_z10:.2f}\times$ at $10^{{11}}\,M_\odot$)",
    )
    ax1.loglog(
        mh_grid, cumulative_halo_density(mh_grid, 11.3, False), "gray", ls=":", lw=1.9,
        label=r"Planck $\Lambda$CDM ($z = 11.3$, $n_s = 0.965$)",
    )
    ax1.loglog(
        mh_grid, cumulative_halo_density(mh_grid, 11.3, True), "b-.", lw=2.3,
        label=rf"VED Pre-Jamming Tilt ($z = 11.3$, $n_s = {NS_VED:.3f}$, ${boost_z113:.2f}\times$ at $10^{{11}}\,M_\odot$)",
    )
    ax1.axvline(1.0e11, color="darkorange", ls=":", lw=1.5, alpha=0.85)
    ax1.set_xlim(1.0e10, 5.0e11)
    ax1.set_ylim(1.0e-8, 1.0e-1)
    ax1.set_xlabel(r"Host Halo Mass $M_h \; [M_\odot]$", fontsize=11.3)
    ax1.set_ylabel(r"Cumulative Halo Density $n(> M_h) \; [\mathrm{Mpc}^{-3}]$", fontsize=11.3)
    ax1.set_title(r"(a) Rare-Peak Halo Enhancement ($\Delta n_s = +0.024$, Eq. 122)", fontsize=11.6, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.3, framealpha=0.94)

    # Panel (b): Galaxy Stellar Mass Density & Starburst Conversion Efficiency (z = 10)
    mstar_grid = np.geomspace(1.0e9, 1.0e11, 100)
    n_pl_100 = cumulative_stellar_density(mstar_grid, 10.0, 1.00, False)
    n_pl_035 = cumulative_stellar_density(mstar_grid, 10.0, 0.35, False)
    n_vd_035 = cumulative_stellar_density(mstar_grid, 10.0, 0.35, True)
    n_vd_100 = cumulative_stellar_density(mstar_grid, 10.0, 1.00, True)

    ax2.loglog(mstar_grid, n_pl_100, "k--", lw=2.0, label=r"Planck $\Lambda$CDM Ceiling ($\epsilon_* = 100\%$)")
    ax2.loglog(
        mstar_grid, n_vd_100, "r--", lw=1.8, alpha=0.75,
        label=r"VED Rare-Peak Ceiling ($\epsilon_* = 100\%$, $G_{\mathrm{local}} \equiv G_0$)",
    )
    ax2.loglog(mstar_grid, n_pl_035, "gray", ls=":", lw=2.0, label=r"Planck Standard Starburst ($\epsilon_* = 35\%$)")
    ax2.loglog(
        mstar_grid, n_vd_035, "r-", lw=2.6,
        label=r"VED Starburst ($\epsilon_* = 35\%$, $+5.3\%$ $\sigma$ Tilt Boost)",
    )
    ax2.fill_between(mstar_grid, n_pl_035, n_vd_035, color="crimson", alpha=0.12)

    ax2.set_xlim(1.0e9, 1.0e11)
    ax2.set_ylim(1.0e-8, 1.0e-2)
    ax2.set_xlabel(r"Galaxy Stellar Mass $M_* \; [M_\odot]$ ($G_{\mathrm{local}} \equiv G_0$, Standard $M/L$)", fontsize=11.3)
    ax2.set_ylabel(r"Cumulative Galaxy Density $n(> M_*) \; [\mathrm{Mpc}^{-3}]$", fontsize=11.3)
    ax2.set_title(r"(b) Starburst Efficiency Relief at $z = 10$ (Sec. 9.10.1)", fontsize=11.6, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.4, framealpha=0.94)

    fig.tight_layout()
    for fname in ("Figure_JWST_RarePeak_Tilt_Resolution.pdf", "Figure_JWST_RarePeak_Tilt_Resolution.png"):
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved 'Figure_JWST_RarePeak_Tilt_Resolution.pdf' and 'Figure_JWST_RarePeak_Tilt_Resolution.png'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_jwst_chronometry_audit()
