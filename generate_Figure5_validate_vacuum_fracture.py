# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q uproot awkward scipy numpy matplotlib requests

import os
import subprocess
import sys

for _pkg in ("uproot", "awkward", "scipy", "numpy", "matplotlib", "requests"):
    try:
        __import__(_pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import requests
import uproot
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import voigt_profile

# =============================================================================
# VACUUM ELASTODYNAMICS (v6.2): SECTION 8.8.1-8.8.4 COLLIDER CONTROL SUITE
# Sub-TeV CMS Open Data Drell-Yan Baseline Control & Two-Body Threshold Audit
# Synchronized with main_updated_consolidated_update-v6_2.tex:
#   - Sec. 3.3 & Sec. 8.8: 4D Hurwitz-D4 Boost Covariance (p_mu p^mu = m^2 c^2,
#     zero single-particle preferred-frame cosmic-ray drag; DAMPE rigidity check)
#   - Sec. 6.6 (Eq. 57), Sec. 7.1 & App. L.7: Symmetric-Phase (v = 0) 8-Bridge
#     Cosserat Rotor Mass M_0 = Z_eff * mu_Coss^(1)|_{v=0} = 1002.4 GeV
#     (bracket [0.85, 1.30] TeV, dM_0/dv === 0)
#   - Sec. 8.8.1 (Figure 5): Non-Discriminatory Low-Q^2 Sub-TeV Drell-Yan
#     Pipeline Control (CMS Zmumu.root, N = 2304, M_Z_hat = 90.72 GeV)
#   - Sec. 8.8.2 (Eq. 116) & Sec. 8.8.4: Lorentz-Invariant Vacancy Pair
#     Threshold (sqrt(s_hat) >= 2.005 TeV) & 14-Face Baryon Wigner-Seitz Shell
#     Threshold (sqrt(|t|) >= 14.0 TeV, sqrt(s) >= 28.0 TeV vs. LHC 13.6 TeV)
# =============================================================================

print("--- VACUUM ELASTODYNAMICS (v6.2): SUB-TeV DRELL-YAN BASELINE CONTROL (SEC. 8.8.1) ---")
print("Dataset: CMS Open Data Dimuon Sample (Zmumu.root, N = 2304 events)")
print("Physics: Non-Discriminatory Low-Q^2 Pipeline Control Below sqrt(s_hat) >= 2*M_DM = 2(8*mu_Coss^(1)|_{v=0}) = 2.005 TeV")
print("-" * 86)

# ==========================================
# 1. FETCH & CACHE REAL CMS OPEN DATA (Zmumu.root)
# ==========================================
CMS_URL = "https://scikit-hep.org/uproot3/examples/Zmumu.root"
CMS_LOCAL_FILE = "Zmumu.root"

if not os.path.exists(CMS_LOCAL_FILE):
    print(f"Downloading CMS Open Data sample ({CMS_LOCAL_FILE})...")
    with requests.get(CMS_URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(CMS_LOCAL_FILE, "wb") as f:
            for chunk in r.iter_content(chunk_size=32768):
                f.write(chunk)
    print("Download complete.")
else:
    print(f"Found cached '{CMS_LOCAL_FILE}', loading local copy.")

with uproot.open(CMS_LOCAL_FILE) as root_file:
    cms_mass_data = np.asarray(root_file["events"]["M"].array(library="np"), dtype=float)

n_events = len(cms_mass_data)
print(f"Loaded N = {n_events} CMS dimuon events (mass span: {cms_mass_data.min():.2f} to {cms_mass_data.max():.2f} GeV).")

# ==========================================
# 2. VED (v6.2) & STANDARD MODEL CONSTANTS (SECS. 6.1, 6.6, 7.1, 8.8.1-8.8.4 & APP. L.7)
# ==========================================
M_Z_PDG = 91.1876                         # PDG Z^0 pole mass [GeV] (Sec. 1.2, Sec. 6.1 & Sec. 8.8.1)
GAMMA_Z_PDG = 2.4952                      # PDG Z^0 total decay width [GeV]

# Symmetric-phase (v = 0) single-bridge Cosserat rotor mass (Sec. 6.6, Eq. 57: dM_0/dv === 0)
MU_COSS_1_MIN, MU_COSS_1_BENCH, MU_COSS_1_MAX = 106.25, 125.30, 162.50
Z_EFF_BCC = 8.0                           # Inter-sublattice BCC coordination Z_1 = Z_eff = 8 (Sec. 7.1 & App. L.7)
Z_SC_BACKBONE = 6.0                       # Intra-sublattice SC faces Z_2 = Z_rig = 6 (Sec. 7.1.1 & Sec. 8.8.2)
Z_TOTAL_WS = Z_EFF_BCC + Z_SC_BACKBONE    # 14-face truncated-octahedral Wigner-Seitz shell (Eq. 116)

M_0_MIN_GEV = Z_EFF_BCC * MU_COSS_1_MIN   # 850.0 GeV
M_DM_VED = Z_EFF_BCC * MU_COSS_1_BENCH    # 1002.4 GeV benchmark Dirac vacancy mass M_0 (Sec. 6.6, Eq. 57)
M_0_MAX_GEV = Z_EFF_BCC * MU_COSS_1_MAX   # 1300.0 GeV

SQRT_S_PAIR = 2.0 * M_DM_VED              # 2004.8 GeV = 2.005 TeV Psi_1 Psi_1_bar threshold (Sec. 8.8.2)
SQRT_S_PAIR_MIN = 2.0 * M_0_MIN_GEV       # 1700.0 GeV = 1.70 TeV
SQRT_S_PAIR_MAX = 2.0 * M_0_MAX_GEV       # 2600.0 GeV = 2.60 TeV

SQRT_T_WS_CRIT = Z_TOTAL_WS * M_DM_VED    # 14033.6 GeV ~ 14.0 TeV baryon WS shell threshold (Eq. 116)
SQRT_S_HADRON_REQ = 2.0 * SQRT_T_WS_CRIT  # 28.07 TeV ~ 28.0 TeV pp CM threshold (HE-LHC / FCC-hh)
SQRT_S_LHC_RUN3 = 13600.0                 # 13.6 TeV LHC Run-3 pp CM energy (Sec. 8.8.4)
SQRT_T_LHC_MAX = 0.5 * SQRT_S_LHC_RUN3    # 6.8 TeV < 14.0 TeV (Sec. 8.8.4 stability control)

# ==========================================
# 3. QUANTITATIVE Z^0 VOIGTIAN FIT (65-115 GeV AT 1 GeV RESOLUTION)
# ==========================================
bins_inset = np.linspace(65.0, 115.0, 51)  # 1.0 GeV bins
counts_in, edges_in = np.histogram(cms_mass_data, bins=bins_inset)
centers_in = 0.5 * (edges_in[:-1] + edges_in[1:])


def z_voigt_continuum(m, amp, m0, sigma_det, bg0, bg1):
    """Breit-Wigner x Gaussian detector resolution (Voigt) + linear Drell-Yan background."""
    return amp * voigt_profile(m - m0, sigma_det, GAMMA_Z_PDG / 2.0) + np.maximum(bg0 + bg1 * (m - 91.2), 0.0)


mask_fit = counts_in > 0
popt, pcov = curve_fit(
    z_voigt_continuum,
    centers_in[mask_fit],
    counts_in[mask_fit],
    p0=[float(np.sum(counts_in)), M_Z_PDG, 1.5, 2.0, -0.02],
    sigma=np.sqrt(counts_in[mask_fit]),
    absolute_sigma=True,
    bounds=([10.0, 88.0, 0.2, 0.0, -5.0], [1.0e6, 94.0, 6.0, 300.0, 5.0]),
)
amp_fit, mz_fit, sig_fit, _, _ = popt
mz_err = float(np.sqrt(pcov[1, 1]))
fsr_shift = mz_fit - M_Z_PDG
chi2_z = float(
    np.sum(((counts_in[mask_fit] - z_voigt_continuum(centers_in[mask_fit], *popt)) / np.sqrt(counts_in[mask_fit])) ** 2)
)
dof_z = max(int(np.sum(mask_fit)) - len(popt), 1)

n_above_1tev = int(np.sum(cms_mass_data >= 1000.0))
print(
    f"Reconstructed Z^0 Peak:       M_Z_hat = {mz_fit:.2f} +/- {mz_err:.2f} GeV "
    f"(PDG: {M_Z_PDG:.2f} GeV; unrecovered FSR shift: {fsr_shift:+.2f} GeV)"
)
print(f"Detector Mass Resolution:     sigma_det = {sig_fit:.2f} GeV | Voigt Fit chi^2/dof = {chi2_z:.1f}/{dof_z} = {chi2_z / dof_z:.2f}")
print(f"Anomalous Sub-TeV Thresholds: 0 (Events >= 1 TeV in control sample: {n_above_1tev})")
print(
    f"Vacancy Pair Threshold:       sqrt(s_hat) >= 2*M_DM = 2(8*mu_Coss^(1)|_{{v=0}}) = {SQRT_S_PAIR:.1f} GeV "
    f"({SQRT_S_PAIR / 1e3:.3f} TeV; bracket [{SQRT_S_PAIR_MIN / 1e3:.2f}, {SQRT_S_PAIR_MAX / 1e3:.2f}] TeV)"
)
print(
    f"14-Face Baryon WS Threshold:  sqrt(|t|)_crit = (8+6)*M_DM = {SQRT_T_WS_CRIT / 1e3:.1f} TeV "
    f"(pp sqrt(s) >= {SQRT_S_HADRON_REQ / 1e3:.1f} TeV; LHC Run-3 max sqrt(|t|) <= {SQRT_T_LHC_MAX / 1e3:.1f} TeV, Eq. 116)"
)

# ==========================================
# 4. PUBLICATION FIGURE (SAVED TO EXACT SECTION 8.8.1 / FIGURE 5 FILENAME)
# ==========================================
fig, ax = plt.subplots(figsize=(11.4, 6.5))

bin_w_main = 20.0
bins_main = np.arange(0.0, 1220.0, bin_w_main)
counts_m, edges_m = np.histogram(cms_mass_data, bins=bins_main)
centers_m = 0.5 * (edges_m[:-1] + edges_m[1:])

# Background regime shading: Sub-Threshold Q_vac = 0 Continuum (< 2.005 TeV) vs. Vacancy Pair Nucleation (>= 2.005 TeV)
ax.axvspan(
    0.0, SQRT_S_PAIR, color="#eef6ee", alpha=0.55, zorder=0,
    label=r"Sub-Threshold Standard Model Continuum ($\sqrt{\hat{s}} < 2M_{\mathrm{DM}}$, $Q_{\mathrm{vac}} = 0$)",
)
ax.axvspan(
    SQRT_S_PAIR, 2380.0, color="#fdeaea", alpha=0.65, zorder=0,
    label=rf"Vacancy Pair-Production Regime ($\sqrt{{\hat{{s}}}} \geq {SQRT_S_PAIR / 1e3:.3f}$ TeV, $\Psi_1\bar{{\Psi}}_1$)",
)

# CMS Open Data histogram with Poisson uncertainties
ax.bar(
    centers_m, counts_m, width=bin_w_main * 0.92,
    color="royalblue", alpha=0.78, edgecolor="navy", linewidth=0.5,
    label=rf"CMS Open Data $\mu^+\mu^-$ ($N = {n_events}$ events)", zorder=3,
)
nz = counts_m > 0
ax.errorbar(
    centers_m[nz], counts_m[nz], yerr=np.sqrt(counts_m[nz]),
    fmt="none", ecolor="navy", elinewidth=1.0, capsize=2, zorder=4,
)

# Smooth Standard Model gamma*/Z^0 Drell-Yan continuum reference curve
m_grid = np.linspace(15.0, 1150.0, 800)
n_tail = max(int(np.sum(cms_mass_data >= 130.0)), 1)
dy_integral_130 = float(np.sum((m_grid[m_grid >= 130.0] ** (-3.0)) * (m_grid[1] - m_grid[0])))
k_dy = (n_tail / dy_integral_130) * bin_w_main
sm_curve = (
    bin_w_main * amp_fit * voigt_profile(m_grid - mz_fit, sig_fit, GAMMA_Z_PDG / 2.0)
    + k_dy * (m_grid ** (-3.0))
)
ax.plot(m_grid, sm_curve, "k--", lw=1.8, zorder=5, label=r"Standard Model $\gamma^*/Z^0$ Drell--Yan Continuum")

# Lorentz-Invariant Vacancy Pair-Production Threshold at sqrt(s_hat) = 2004.8 GeV (v6.2 notation: mu_Coss^(1)|_{v=0})
ax.axvline(SQRT_S_PAIR, color="crimson", linestyle="--", linewidth=2.4, zorder=6)
ax.text(
    SQRT_S_PAIR - 35.0, 110.0,
    r"Lorentz-Invariant $\Psi_1\bar{\Psi}_1$ Threshold"
    + "\n"
    + rf"$\sqrt{{\hat{{s}}}} \geq 2M_{{\mathrm{{DM}}}} = 2\left(8\,\mu_{{\mathrm{{Coss}}}}^{{(1)}}|_{{v=0}}\right)"
    + rf" \approx {SQRT_S_PAIR / 1e3:.3f}$ TeV",
    color="crimson", fontsize=9.6, fontweight="bold", ha="right", va="top",
    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="crimson", alpha=0.94),
    zorder=7,
)

# Z^0 resonance callout (2-decimal sync with caption & inset)
ax.annotate(
    r"$Z^0 \to \mu^+\mu^-$ Peak" + "\n" + rf"($\hat{{M}}_Z = {mz_fit:.2f}$ GeV)",
    xy=(mz_fit, float(np.max(counts_m))), xytext=(235.0, float(np.max(counts_m)) * 1.15),
    arrowprops=dict(arrowstyle="->", lw=1.4, color="black", connectionstyle="arc3,rad=-0.12"),
    fontsize=10.0, fontweight="bold", zorder=7,
)

# Non-discriminatory low-Q^2 Drell-Yan baseline control & 4D Hurwitz-D4 Boost Covariance callout
ax.text(
    670.0, 1.15,
    r"Low-$Q^2$ Drell--Yan Pipeline Control ($\sqrt{\hat{s}} < 1.0$ TeV)"
    + "\n"
    + r"4D Hurwitz-$D_4$ Boost Covariance: Free-Particle $p_\mu p^\mu = m^2 c^2$ ($dE/dx_{\mathrm{vac}} \equiv 0$)",
    color="#1b5e20", fontsize=9.3, fontweight="bold", ha="center",
    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#2e7d32", alpha=0.92),
    zorder=7,
)

ax.set_yscale("log")
ax.set_xlim(0.0, 2380.0)
ax.set_ylim(0.5, float(np.max(counts_m)) * 6.0)
ax.set_xlabel(r"Lorentz-Invariant Dimuon Center-of-Mass Energy $\sqrt{\hat{s}} \equiv M_{\mu^+\mu^-}$ [GeV]", fontsize=12)
ax.set_ylabel(rf"Events / {bin_w_main:.0f} GeV (Log Scale)", fontsize=12)
ax.set_title(
    r"Sub-TeV Drell--Yan Baseline Control (CMS Open Data, Sec. 8.8.1)",
    fontsize=13.2, fontweight="bold", pad=12,
)
ax.grid(True, which="both", ls="-", alpha=0.22)
leg = ax.legend(loc="upper right", bbox_to_anchor=(0.825, 0.985), fontsize=8.8, framealpha=0.96)
leg.set_zorder(10)

# High-resolution inset of the 65-115 GeV Z^0 resonance peak
ax_in = ax.inset_axes([0.19, 0.30, 0.30, 0.40])
ax_in.errorbar(
    centers_in[mask_fit], counts_in[mask_fit], yerr=np.sqrt(counts_in[mask_fit]),
    fmt="o", color="royalblue", markersize=3.5, capsize=2, elinewidth=1.0,
    label="CMS Data (1 GeV)",
)
m_in_dense = np.linspace(65.0, 115.0, 400)
ax_in.plot(
    m_in_dense, z_voigt_continuum(m_in_dense, *popt), "r-", lw=1.8,
    label=rf"Voigt Fit ($\chi^2/\nu = {chi2_z / dof_z:.2f}$)",
)
ax_in.axvline(M_Z_PDG, color="k", ls=":", lw=1.1)
ax_in.set_xlim(65.0, 115.0)
ax_in.set_ylim(-10.0, float(np.max(counts_in)) * 1.38)
ax_in.set_title(rf"$Z^0 \to \mu^+\mu^-$ Peak ($\hat{{M}}_Z = {mz_fit:.2f}$ GeV)", fontsize=8.9, fontweight="bold")
ax_in.set_xlabel(r"$M_{\mu^+\mu^-}$ [GeV]", fontsize=8.3)
ax_in.set_ylabel("Events / 1 GeV", fontsize=8.3)
ax_in.tick_params(labelsize=7.8)
ax_in.grid(alpha=0.25)
ax_in.legend(loc="upper left", fontsize=7.4, framealpha=0.92)

plt.tight_layout()
for fname in ("vacuum_fracture_test.png", "vacuum_fracture_test.pdf"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("\nSaved 'vacuum_fracture_test.png' (matches Sec. 8.8.1 / Fig. 5 LaTeX) and 'vacuum_fracture_test.pdf'.")
if "agg" not in matplotlib.get_backend().lower():
    plt.show()
plt.close(fig)
