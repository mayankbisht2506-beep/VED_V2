# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid

print("--- JWST HIGH-REDSHIFT HALO ASSEMBLY: PRE-JAMMING SPECTRAL TILT AUDIT ---")
print("Mechanism: G_local = G_0 Stellar Invariance + Pre-Jamming Tilt n_s = 0.989 (Eq. 152)")
print("Reference: Sections 7.1.3, 7.6.3, 8.1.1, 9.10.1 & 10.3 (Sheth-Tormen Rare-Peak Boost)")
print("-" * 82)

# ==========================================
# 1. PLANCK 2018 & ZERO-PARAMETER VED DIRECT-SUM PARAMETERS
# ==========================================
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
WB_PLANCK = 0.02237
WM_PLANCK = OM_PLANCK * ((H0_PLANCK / 100.0) ** 2)       # 0.1431
FB_PLANCK = WB_PLANCK / (WM_PLANCK - 0.000645)           # 0.1571
NS_PLANCK = 0.9649
K_PIV = 0.05                                             # Mpc^-1

# VED Topological & Direct-Sum Invariants (Secs. 7.1, 7.2, 7.6.3, 8.1.1 & 9.10.1)
P_C = 0.311608                                           # Simple Cubic site percolation (Eq. 90)
TAU_CRIT = 1.0 / (2.0 * np.pi)                           # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / 137.0)                # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0                             # 0.0522772 (Eq. 105)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)                      # 0.9735106 (Eq. 107)
Y_MAX = 0.418 / 2.0                                      # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                                        # sin(theta_C) (Eq. 98)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)                    # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)                        # 1.216508 (Eq. 100)
G_LOCAL_RATIO = 1.0                                      # Eshelby-Gauss vacuole lock (Eq. 131)

H_FAST = 75.6129                                         # Primordial ceiling (Eq. 102)
H_LOCAL = H_FAST * B_VISC                                # 73.6100 km/s/Mpc (Eq. 108)
H_LOC_100 = H_LOCAL / 100.0
OM_PHYS_0 = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))        # 0.2703 true clustering matter (Eq. 104)
WM_VED = P_C * ((H_FAST / 100.0) ** 2) / G_EARLY         # 0.14645 (Eq. 93)
WCB_VED = WM_VED - 0.000645                              # 0.14580 (Eq. 93)
FB_VED = ZETA_SAT                                        # 0.15683 conserved baryon fraction (Eq. 94)
WB_VED = FB_VED * WCB_VED                                # 0.02287 (Eq. 95)
OB_PHYS_0 = WB_VED / (H_LOC_100 ** 2)                    # 0.0422  (Eq. 96)

# Silk-Damping-Compensated Primordial Spectral Tilt (Sec. 7.6.3 & Eq. 152)
DELTA_NS = -0.5 * ((G_EARLY ** (-0.25)) - 1.0)           # +0.0239 (~+0.024)
NS_VED = NS_PLANCK + DELTA_NS                            # 0.9888  (~0.989)

RHO_CRIT_H2 = 2.775366e11                                # M_sun / Mpc^3
RHO_M0_PL = RHO_CRIT_H2 * WM_PLANCK
RHO_M0_VED = RHO_CRIT_H2 * WM_VED


# ==========================================
# 2. SHETH-TORMEN HALO MASS FUNCTION & EQ. (152) TILT ENGINE
# ==========================================
def sheth_tormen_hmf(M_h, z_val, is_ved=False):
    """
    Sheth & Tormen (1999) [Ref. 112] differential halo mass function dn/dlnM_h at z >= 10,
    calibrated to Planck 2018 linear top-hat variance sigma(10^11 M_sun, z=10) = 0.3465
    with VED pre-jamming spectral-tilt amplification (k_eff / k_piv)^(Delta n_s / 2) (Eq. 152).
    """
    M_arr = np.atleast_1d(M_h).astype(float)
    rho_m0 = RHO_M0_VED if is_ved else RHO_M0_PL
    alpha_slope = 0.120  # Exact local top-hat slope -d(ln sigma)/d(ln M) across 10^10.5-10^11.5 M_sun
    sigma_lcdm = 0.3465 * ((M_arr / 1.0e11) ** (-alpha_slope)) * (11.0 / (1.0 + z_val))

    R_lag = ((3.0 * M_arr) / (4.0 * np.pi * rho_m0)) ** (1.0 / 3.0)
    k_eff = np.pi / R_lag
    tilt_boost = (k_eff / K_PIV) ** (DELTA_NS / 2.0)    # Eq. (152)
    sigma_M = sigma_lcdm * tilt_boost if is_ved else sigma_lcdm

    A_st, p_st, q_st = 0.3222, 0.3, 0.707
    delta_c = 1.686
    nu = delta_c / sigma_M
    nu_eff = np.sqrt(q_st) * nu                          # Effective Gaussian tail height
    f_nu = (
        A_st * np.sqrt(2.0 * q_st / np.pi)
        * (1.0 + ((q_st * (nu ** 2)) ** (-p_st)))
        * nu * np.exp(-0.5 * (nu_eff ** 2))
    )
    dn_dlnM = (rho_m0 / M_arr) * f_nu * alpha_slope
    return dn_dlnM, sigma_M, nu_eff, k_eff, tilt_boost


def cumulative_halo_density(mh_grid, z_val, is_ved=False):
    n_cum = np.empty_like(mh_grid, dtype=float)
    for idx, mh_min in enumerate(mh_grid):
        m_int = np.geomspace(mh_min, 1.0e14, 160)
        dn, _, _, _, _ = sheth_tormen_hmf(m_int, z_val, is_ved=is_ved)
        n_cum[idx] = trapezoid(dn, np.log(m_int))
    return n_cum


def cumulative_stellar_density(m_star_grid, z_val, eps_star, is_ved=False):
    fb_val = FB_VED if is_ved else FB_PLANCK
    mh_req = np.asarray(m_star_grid, dtype=float) / (fb_val * eps_star)
    return cumulative_halo_density(mh_req, z_val, is_ved=is_ved)


# ==========================================
# 3. QUANTITATIVE AUDIT AGAINST SECTION 9.10.1 (EQ. 152)
# ==========================================
MH_BENCH = 1.0e11
_, sig_pl_10, nu_pl_10, k_11, tilt_11 = sheth_tormen_hmf(MH_BENCH, 10.0, is_ved=False)
_, sig_vd_10, _, _, _ = sheth_tormen_hmf(MH_BENCH, 10.0, is_ved=True)
_, _, nu_pl_11, _, _ = sheth_tormen_hmf(MH_BENCH, 11.0, is_ved=False)

nh_pl_z10 = cumulative_halo_density(np.array([MH_BENCH]), 10.0, is_ved=False)[0]
nh_vd_z10 = cumulative_halo_density(np.array([MH_BENCH]), 10.0, is_ved=True)[0]
nh_pl_z113 = cumulative_halo_density(np.array([MH_BENCH]), 11.3, is_ved=False)[0]
nh_vd_z113 = cumulative_halo_density(np.array([MH_BENCH]), 11.3, is_ved=True)[0]

boost_z10 = nh_vd_z10 / nh_pl_z10
boost_z113 = nh_vd_z113 / nh_pl_z113

print(f"Bound Stellar Gravity Lock:     G_local / G_0 = {G_LOCAL_RATIO:.3f} => Stellar M/L Boost = {G_LOCAL_RATIO**4:.3f}x (Sec. 9.10)")
print(f"Conserved Baryon Fraction:      f_b^VED = {FB_VED:.5f} (omega_b = {WB_VED:.5f}, Omega_b,0^phys = {OB_PHYS_0:.4f}; Eqs. 94-96)")
print(f"Primordial Spectral Tilt:       n_s = {NS_PLANCK:.4f} -> {NS_VED:.4f} (Delta n_s = {DELTA_NS:+.4f}; Sec. 7.6.3)")
print("-" * 82)
print(f"10^11 M_sun Halo Wavenumber:    k_eff = {k_11[0]:.2f} Mpc^-1 (k_eff / k_piv = {k_11[0]/K_PIV:.1f}; Eq. 152: ~72)")
print(f"Linear RMS Fluctuation Boost:   sigma_VED / sigma_LCDM = {tilt_11[0]:.3f} ({(tilt_11[0]-1)*100:+.1f}%; Eq. 152: 1.053, +5.3%)")
print(f"Sheth-Tormen Tail Peak Height:  nu_eff = {nu_pl_10[0]:.2f} sigma (z=10) to {nu_pl_11[0]:.2f} sigma (z=11) [Sec. 9.10.1: 4.0-4.5 sigma]")
print(f"Comoving Halo Abundance Boost:  {boost_z10:.2f}x (z=10) to {boost_z113:.2f}x (z=11.3) [Sec. 9.10.1 & Sec. 10.3: 2.3-2.9x]")
print("-" * 82)

# ==========================================
# 4. TWO-PANEL PUBLICATION FIGURE
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6))

# Panel (a): Cumulative Halo Mass Function Boost at z = 10 and z = 11.3
mh_grid = np.geomspace(1.0e10, 5.0e11, 100)
ax1.loglog(mh_grid, cumulative_halo_density(mh_grid, 10.0, False), "k--", lw=2.0, label=r"Planck $\Lambda$CDM ($z = 10$, $n_s = 0.965$)")
ax1.loglog(mh_grid, cumulative_halo_density(mh_grid, 10.0, True), "r-", lw=2.6, label=rf"VED Pre-Jamming Tilt ($z = 10$, $n_s = {NS_VED:.3f}$, ${boost_z10:.2f}\times$ at $10^{{11}} M_\odot$)")
ax1.loglog(mh_grid, cumulative_halo_density(mh_grid, 11.3, False), "gray", ls=":", lw=1.9, label=r"Planck $\Lambda$CDM ($z = 11.3$, $n_s = 0.965$)")
ax1.loglog(mh_grid, cumulative_halo_density(mh_grid, 11.3, True), "b-.", lw=2.3, label=rf"VED Pre-Jamming Tilt ($z = 11.3$, $n_s = {NS_VED:.3f}$, ${boost_z113:.2f}\times$ at $10^{{11}} M_\odot$)")
ax1.axvline(1.0e11, color="darkorange", ls=":", lw=1.5, alpha=0.85)
ax1.set_xlim(1.0e10, 5.0e11)
ax1.set_ylim(1.0e-8, 1.0e-1)
ax1.set_xlabel(r"Host Halo Mass $M_h \; [M_\odot]$", fontsize=11.5)
ax1.set_ylabel(r"Cumulative Halo Density $n(> M_h) \; [\mathrm{Mpc}^{-3}]$", fontsize=11.5)
ax1.set_title(r"(a) Rare-Peak Halo Enhancement ($\Delta n_s = +0.024$, Eq. 152)", fontsize=12.0, fontweight="bold")
ax1.grid(True, which="both", alpha=0.25)
ax1.legend(loc="lower left", fontsize=8.5, framealpha=0.94)

# Panel (b): Galaxy Stellar Mass Density & Starburst Conversion Efficiency (z = 10)
mstar_grid = np.geomspace(1.0e9, 1.0e11, 100)
n_pl_100 = cumulative_stellar_density(mstar_grid, 10.0, 1.00, False)
n_pl_035 = cumulative_stellar_density(mstar_grid, 10.0, 0.35, False)
n_vd_035 = cumulative_stellar_density(mstar_grid, 10.0, 0.35, True)
n_vd_100 = cumulative_stellar_density(mstar_grid, 10.0, 1.00, True)

ax2.loglog(mstar_grid, n_pl_100, "k--", lw=2.0, label=r"Planck $\Lambda$CDM Ceiling ($\epsilon_* = 100\%$)")
ax2.loglog(mstar_grid, n_vd_100, "r--", lw=1.8, alpha=0.75, label=r"VED Rare-Peak Ceiling ($\epsilon_* = 100\%$, $G_{\mathrm{local}} \equiv G_0$)")
ax2.loglog(mstar_grid, n_pl_035, "gray", ls=":", lw=2.0, label=r"Planck Standard Starburst ($\epsilon_* = 35\%$)")
ax2.loglog(mstar_grid, n_vd_035, "r-", lw=2.6, label=r"VED Starburst ($\epsilon_* = 35\%$, $+5.3\%$ $\sigma$ Tilt Boost)")
ax2.fill_between(mstar_grid, n_pl_035, n_vd_035, color="crimson", alpha=0.12)

ax2.set_xlim(1.0e9, 1.0e11)
ax2.set_ylim(1.0e-8, 1.0e-2)
ax2.set_xlabel(r"Galaxy Stellar Mass $M_* \; [M_\odot]$ ($G_{\mathrm{local}} \equiv G_0$, Standard $M/L$)", fontsize=11.5)
ax2.set_ylabel(r"Cumulative Galaxy Density $n(> M_*) \; [\mathrm{Mpc}^{-3}]$", fontsize=11.5)
ax2.set_title(r"(b) Starburst Efficiency Relief at $z = 10$ (Sec. 9.10.1)", fontsize=12.0, fontweight="bold")
ax2.grid(True, which="both", alpha=0.25)
ax2.legend(loc="lower left", fontsize=8.6, framealpha=0.94)

plt.tight_layout()
for fname in ("Figure_JWST_RarePeak_Tilt_Resolution.pdf", "Figure_JWST_RarePeak_Tilt_Resolution.png"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("Saved 'Figure_JWST_RarePeak_Tilt_Resolution.pdf' and 'Figure_JWST_RarePeak_Tilt_Resolution.png'.")
plt.show()
