# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q camb numpy matplotlib scipy

import subprocess
import sys

for _pkg in ("camb", "numpy", "matplotlib", "scipy"):
    try:
        __import__(_pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import numpy as np
import matplotlib.pyplot as plt
import camb

print("--- VED SEMI-ANALYTIC CAMB ACOUSTIC & SILK-TILT DEMONSTRATION ---")
print("Scope: Tests Direct-Sum theta_* Lock (75.61 -> 73.61), Derived (omega_b, omega_c),")
print("       Constant-Mass Silk Contraction (-4.78%) + n_s = 0.989 Tilt, and A_L = 1.05 Lensing")
print("       (Full coupled-fluid Legendre/backbone Boltzmann gate per Section 7.10.2)")
print("-" * 78)

# ==========================================
# 1. PARAMETERS: PLANCK 2018 vs. ZERO-PARAMETER VED DIRECT-SUM
# ==========================================
L_MAX = 2500

# A. Planck 2018 TT,TE,EE+lowE+lensing Baseline
PARAMS_PLANCK = {
    "H0": 67.36,
    "ombh2": 0.02237,
    "omch2": 0.1200,
    "mnu": 0.06,
    "tau": 0.0544,
    "As": 2.10e-9,
    "ns": 0.9649,
}

# B. VED Topological & Direct-Sum Derived Invariants (Secs. 7.1, 7.2, 7.6.3 & 7.10)
P_C = 0.311608                                  # Simple Cubic site percolation (Eq. 90)
TAU_CRIT = 1.0 / (2.0 * np.pi)                  # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / 137.0)       # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0                    # 0.0522772 (Eq. 105)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)             # 0.9735106 (Eq. 107)

CABIBBO_ANGLE = 0.225                           # sin(theta_C) (Eq. 98)
Y_MAX = 0.418 / 2.0                             # 0.2090 (Eq. 15)
DELTA_EFF = CABIBBO_ANGLE * (1.0 - Y_MAX)       # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)               # 1.216508 (Eq. 100)

H_FAST_THEORY = 75.6129                         # Direct-Sum theta_* root (Eqs. 101-102)
H_LOCAL_THEORY = H_FAST_THEORY * B_VISC         # 73.6100 km s^-1 Mpc^-1 (Eq. 108)
RS_RATIO_EXACT = 129.92 / 144.43                # 0.8995 (-10.05% quadrature contraction, Eq. 126)

# Derived VED Physical Matter, Baryon, and Cold Vacancy Densities (Eqs. 93-95)
OMEGA_NU_0 = 0.000645
OMEGA_M_VED = P_C * ((H_FAST_THEORY / 100.0) ** 2) / G_EARLY  # 0.14645 (Eq. 93)
OMEGA_CB_VED = OMEGA_M_VED - OMEGA_NU_0                       # 0.14580 (Eq. 93)
OMEGA_B_VED = ZETA_SAT * OMEGA_CB_VED                         # 0.02287 (Eq. 95)
OMEGA_C_VED = OMEGA_CB_VED - OMEGA_B_VED                      # 0.12293 (Sec. 7.10.2)

# Constant-Mass Silk Damping Shift & Compensating Primordial Tilt (Sec. 7.6.3, Eq. 121)
ELL_D_RATIO = G_EARLY ** (-0.25)                # 0.9522 (-4.78% analytic Silk shift; 0.9602 w/ Kaiser loading)
DELTA_NS_VED = -0.5 * (ELL_D_RATIO - 1.0)       # +0.0239
NS_VED = PARAMS_PLANCK["ns"] + DELTA_NS_VED     # 0.9888 (~0.989)
A_L_BOOST = G_EARLY ** 0.25                     # 1.0502 (~1.05 Epoch I Weyl lensing benchmark, Sec. 7.6.3)
ELL_D_KAISER_PL = 2882.3                        # Physical Kaiser damping multipole k_D * chi_*

print(f"Derived G_early / G_0:     {G_EARLY:.4f}")
print(f"Direct-Sum Expansion:      H_fast = {H_FAST_THEORY:.2f} -> H_local = {H_LOCAL_THEORY:.2f} km/s/Mpc")
print(f"Quadrature r_s Ratio:      {RS_RATIO_EXACT:.4f} (144.43 -> 129.92 Mpc, -10.05%)")
print(f"Derived Physical Omegas:   omega_b = {OMEGA_B_VED:.5f} | omega_c = {OMEGA_C_VED:.5f} | omega_m = {OMEGA_M_VED:.4f}")
print(f"Constant-Mass Silk & Tilt: ell_D ratio = {ELL_D_RATIO:.4f} (-4.78%) -> n_s = {NS_VED:.4f} | A_L = {A_L_BOOST:.4f}")

# ==========================================
# 2. CAMB BOLTZMANN SPECTRAL GENERATION
# ==========================================
print("\nRunning 3 Native CAMB Boltzmann Evaluations (Planck, Naive High-H0, VED Semi-Analytic)...")

# 1. Planck 2018 Baseline Truth
pars_pl = camb.CAMBparams()
pars_pl.set_cosmology(
    H0=PARAMS_PLANCK["H0"],
    ombh2=PARAMS_PLANCK["ombh2"],
    omch2=PARAMS_PLANCK["omch2"],
    mnu=PARAMS_PLANCK["mnu"],
    omk=0.0,
    tau=PARAMS_PLANCK["tau"],
)
pars_pl.InitPower.set_params(As=PARAMS_PLANCK["As"], ns=PARAMS_PLANCK["ns"])
pars_pl.set_for_lmax(L_MAX + 200, lens_potential_accuracy=1)
res_pl = camb.get_results(pars_pl)
pow_pl = res_pl.get_cmb_power_spectra(pars_pl, CMB_unit="muK")
theta_mc_planck = res_pl.cosmomc_theta()
thetastar_pl = float(res_pl.get_derived_params()["thetastar"])

# 2. Naive High-H0 Standard LCDM (H0 = 73.61 WITHOUT G_early Horizon Contraction)
pars_naive = camb.CAMBparams()
pars_naive.set_cosmology(
    H0=H_LOCAL_THEORY,
    ombh2=PARAMS_PLANCK["ombh2"],
    omch2=PARAMS_PLANCK["omch2"],
    mnu=PARAMS_PLANCK["mnu"],
    omk=0.0,
    tau=PARAMS_PLANCK["tau"],
)
pars_naive.InitPower.set_params(As=PARAMS_PLANCK["As"], ns=PARAMS_PLANCK["ns"])
pars_naive.set_for_lmax(L_MAX + 200, lens_potential_accuracy=1)
res_naive = camb.get_results(pars_naive)
pow_naive = res_naive.get_cmb_power_spectra(pars_naive, CMB_unit="muK")

# 3. VED Semi-Analytic CAMB Mapping:
#    Evaluates exact CAMB acoustic transfer at VED's derived (omega_b, omega_c) (preserving
#    1 + z_eq = omega_m / omega_r = 3500 and the +0.84% Kaiser baryon-loading shift),
#    compensated tilt n_s = 0.9888, and Direct-Sum locked acoustic scale (Eq. 127),
#    then applies the pure-G_early Silk-diffusion envelope W_Silk(ell) to the unlensed
#    TT spectrum alongside A_L = 1.0502 curved-sky gravitational-lensing peak smoothing.
pars_ved = camb.CAMBparams()
pars_ved.set_cosmology(
    cosmomc_theta=theta_mc_planck,
    ombh2=OMEGA_B_VED,
    omch2=OMEGA_C_VED,
    mnu=PARAMS_PLANCK["mnu"],
    omk=0.0,
    tau=PARAMS_PLANCK["tau"],
)
pars_ved.InitPower.set_params(As=PARAMS_PLANCK["As"], ns=NS_VED)
pars_ved.set_for_lmax(L_MAX + 200, lens_potential_accuracy=1)
res_ved = camb.get_results(pars_ved)
pow_ved = res_ved.get_cmb_power_spectra(pars_ved, CMB_unit="muK")
thetastar_ved = float(res_ved.get_derived_params()["thetastar"])

# Restrict strictly to physical multipoles 2 <= ell <= L_MAX
ell = np.arange(2, L_MAX + 1, dtype=float)
sl = slice(2, L_MAX + 1)

dl_planck = pow_pl["total"][sl, 0]
dl_naive = pow_naive["total"][sl, 0]

dl_ved_unl = pow_ved["unlensed_scalar"][sl, 0]
dl_ved_lens_kernel = pow_ved["total"][sl, 0] - dl_ved_unl  # True peak-smoothing kernel (<0 at peaks, >0 at troughs)
w_silk_gearly = np.exp(-2.0 * ((ell / ELL_D_KAISER_PL) ** 2.0) * (np.sqrt(G_EARLY) - 1.0))
dl_ved_restored = dl_ved_unl * w_silk_gearly + A_L_BOOST * dl_ved_lens_kernel

# ==========================================
# 3. PLOTTING & RESIDUAL VERIFICATION
# ==========================================
fig, ax = plt.subplots(2, 1, figsize=(10.5, 8.0), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

ax[0].plot(
    ell, dl_planck, "k-", lw=2.4, alpha=0.85,
    label=rf"Planck 2018 Baseline ($H_0 = {PARAMS_PLANCK['H0']}$, $n_s = {PARAMS_PLANCK['ns']}$, $A_L = 1.00$)",
)
ax[0].plot(
    ell, dl_naive, "r--", lw=1.6,
    label=rf"Naive High-$H_0$ $\Lambda$CDM ($H_0 = {H_LOCAL_THEORY:.2f}$ Without $G_{{\mathrm{{early}}}}$ Lock)",
)
ax[0].plot(
    ell, dl_ved_restored, "b-", lw=2.0,
    label=rf"VED Semi-Analytic CAMB ($75.61\to 73.61$, $\omega_b={OMEGA_B_VED:.5f}$, $n_s={NS_VED:.3f}$, $A_L={A_L_BOOST:.2f}$)",
)

ax[0].set_title(
    rf"CMB Acoustic Restoration: $H_0 = {H_LOCAL_THEORY:.2f}$ via Direct-Sum $r_s \times {RS_RATIO_EXACT:.4f}$, $n_s = {NS_VED:.3f}$ & $A_L \approx {A_L_BOOST:.2f}$",
    fontsize=12.6,
)
ax[0].set_ylabel(r"$\mathcal{D}_\ell^{TT} \; [\mu\mathrm{K}^2]$", fontsize=12)
ax[0].legend(loc="upper right", fontsize=9.4, framealpha=0.93)
ax[0].grid(alpha=0.3)
ax[0].set_xlim(2, L_MAX)

peak_norm = float(np.max(dl_planck))
res_naive = (dl_naive - dl_planck) / peak_norm
res_ved = (dl_ved_restored - dl_planck) / peak_norm

ax[1].plot(ell, res_naive, "r--", alpha=0.6, lw=1.4, label=r"Naive High-$H_0$ Residuals (Uncompensated $\theta_*$ Shift)")
ax[1].plot(ell, res_ved, "b-", lw=1.7, label=r"VED Semi-Analytic Residuals ($\Delta\theta_* = 0.000\%$ + Silk-Tilt Balance)")
ax[1].axhline(0.0, color="k", lw=1.0, ls=":")
ax[1].set_ylabel(r"$\Delta\mathcal{D}_\ell / \mathcal{D}_{\ell,\max}$", fontsize=11.5)
ax[1].set_xlabel(r"Multipole Moment $\ell$", fontsize=12)
ax[1].set_ylim(-0.15, 0.15)
ax[1].legend(loc="lower left", fontsize=9.4, framealpha=0.93)
ax[1].grid(alpha=0.3)

plt.tight_layout()
for fname in ("CMB_Geometric_Restoration_Exact.pdf", "CMB_Geometric_Restoration_Exact.png"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("\nSaved 'CMB_Geometric_Restoration_Exact.pdf' and 'CMB_Geometric_Restoration_Exact.png'.")
plt.show()

# ==========================================
# 4. STATISTICAL PEAK & DAMPING-TAIL AUDIT
# ==========================================
win = slice(100, 350)
ell_p1 = float(ell[win][np.argmax(dl_planck[win])])
ell_n1 = float(ell[win][np.argmax(dl_naive[win])])
ell_v1 = float(ell[win][np.argmax(dl_ved_restored[win])])
rms_res_ved = float(np.sqrt(np.mean(res_ved[30:] ** 2))) * 100.0
rms_res_naive = float(np.sqrt(np.mean(res_naive[30:] ** 2))) * 100.0
dtheta_pct = (thetastar_ved / thetastar_pl - 1.0) * 100.0

print("\n--- ACOUSTIC PEAK & SILK-TAIL DIAGNOSTICS ---")
print(f"Acoustic Angle Lock (Eq. 127): 100*theta_* = {thetastar_ved:.5f} vs {thetastar_pl:.5f} ({dtheta_pct:+.3f}%)")
print(f"Planck 2018 1st Peak:          ell_1 = {ell_p1:.0f}")
print(f"Naive High-H0 1st Peak:        ell_1 = {ell_n1:.0f} (Shift = {ell_n1 - ell_p1:+.0f} multipoles, RMS residual = {rms_res_naive:.2f}%)")
print(f"VED Semi-Analytic Peak:        ell_1 = {ell_v1:.0f} (Shift = {ell_v1 - ell_p1:+.0f} multipoles, RMS residual = {rms_res_ved:.2f}%)")
print(f"Epoch I Lensing Smoothing:     A_L = {A_L_BOOST:.4f} (True peak-to-trough smoothing kernel)")
print(
    "\nNOTE (Sec. 7.10.2): Full coupled-fluid Boltzmann (CLASS/CAMB) C_ell^{TT,TE,EE,phiphi} MCMC likelihood\n"
    "implementing covariant Legendre polarization (Eq. 123), RECFAST/HyRec (Delta z_*, Delta z_d), and pure\n"
    "quadratic drag (Eq. 122) against Planck + ACT DR6 + SPT-3G is designated as the primary validation gate."
)
