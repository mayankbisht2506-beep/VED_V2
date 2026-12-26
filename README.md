```python
import re

readme_prev = r"""# Vacuum Elastodynamics: Verification & Validation Suite

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17666785.svg)](https://doi.org/10.5281/zenodo.17666785)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/mayankbisht2506-beep/VED_V2.git)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Repository for the paper:** *"Vacuum Elastodynamics: Geometric Unification and Confronting the Hubble and $S_8$ Tensions via Lattice Viscosity"*

## 📂 Overview

This repository contains the complete **29-Script Verification & Validation Suite** for the Vacuum Elastodynamics (VED) framework (orchestrated headlessly via `run_all_audits.py`, with automatic upstream covariance fetching via `ved_auto_download_and_verify.py`). The suite stress-tests VED's **deductive Tier I $M_4 \times E_{8,\text{int}}$ lattice-gauge-coframe core** alongside its **falsifiable Tier II constitutive and rheological closures** across lattice field theory, top-down renormalization-group flow, nuclear quark-bag percolation, direct dark-matter detection, linear Boltzmann perturbations, and multi-probe observational cosmology.

### Resources

- 📄 **Scientific Paper (Zenodo):** [https://doi.org/10.5281/zenodo.17666785](https://doi.org/10.5281/zenodo.17666785)
- 💻 **Source Code:** [https://github.com/mayankbisht2506-beep/VED_V2](https://github.com/mayankbisht2506-beep/VED_V2)

Subject to the empirical scale anchors and disclosed auxiliary UV, post-BBN, and portal inputs cataloged in Section 1.2 of the manuscript, the suite verifies:

- **Tier I Lattice-Algebraic, Gauge-RG & Electroweak Core:**
  - *4D Hurwitz-$D_4$ 5-Design Boost Protection & $N = 3$ Chiral Families:* Venkov spherical 5-design isotropy under proper $W(F_4)^+ \subset SO(4)$ ($\xi_1 = \xi_2 \equiv 0$, $Z_0 \equiv Z_s$), inner symplectic $SU(4)_{\text{fam}} \to U(3)_{\text{fam}}$ domain-wall truncation ($\mathbf{4} \to \mathbf{3}_{-1/2} \oplus \mathbf{1}_{+3/2}$, bulk-gapping the 4th singlet and all $71$ Brillouin-zone doublers at $W/r_W \ge 4$ with $3.62 \times 10^{-39}\ \text{eV}$ mirror leakage at $L_s = 221$), and $Ss(16) \subset E_8$ $107/13 \to 111/9$ Cosserat gauge breaking.
  - *Top-Down $\operatorname{Spin}(16)$ Gauge Splitting & Multiple-Point 2HDM+DM Criticality:* Three $\operatorname{Spin}(16)$-invariant condensate-plaquette couplings $(\beta_0, c_S, c_\Omega)$ match $(\alpha_3^{-1}, \alpha_2^{-1}, \alpha_1^{-1})(M_P) = (52.48, 40.70, 28.02)$ ($\alpha_{\text{EM}}^{-1}(M_P) \approx 87.42$) causally down to $\alpha_{\text{IR}}^{-1} = 137.035999$ without sub-Planckian Landau poles, while TeV Dirac Dark Matter doublets ($\eta_{A,B}$) and Yukawa-aligned custodial 2HDM states ($M_\Phi \approx 2.15\ \text{TeV}$) maintain 3D all-ray quartic positivity ($V_{\text{2HDM}}^{(4)}(\mu \le M_P) \ge 0$) and 36-channel $S$-matrix unitarity ($\max\vert\Lambda_{36\text{ch}}\vert \le 2.08\text{--}2.15 \ll 8\pi$) at $M_{H,\text{pole}} = 125.25\ \text{GeV}$.
- **Asymmetric Dirac Dark Matter (Xenon vs. Argon Binary Gate & Planck-Perturbative 2HDM+$a$ Portal):**
  - Worldline-framed 8-bridge BCC Dirac vacancy doublet ($\Psi_1, \Psi_2$; $Q_{\text{vac}} = +1$, $P_M = -1$) with symmetric-phase Cosserat mass $M_0 = Z_{\text{eff}}\,\mu_{\text{Coss}}^{(1)}\vert_{v=0} \in [0.85, 1.30]\ \text{TeV}$ (benchmark $1002.4\ \text{GeV}$, $\partial M_0/\partial v \equiv 0$), UV-analytic $t$-channel singlet-rotor ($\chi_S$) splitting $\delta = v^2/\Lambda_{\text{eff}} \in [360.2, 378.0]\ \text{keV}$ (benchmark $360.2\ \text{keV}$), and off-diagonal Dirac $Z^0$ neutron cross section $\sigma_n^0 = G_F^2\mu_n^2/(2\pi) \approx 7.43 \times 10^{-39}\ \text{cm}^2$ ($g_V = g_A \equiv 0$ elastic null).
  - Predicts **$1.31\text{--}3.19$ annual-averaged convolved events** ($1.23\text{--}3.04$ on LUX-ZEPLIN's 280-live-day schedule; $3.6\text{--}4.5\text{-month}$ mean-$^{131.3}\text{Xe}$ winter ROI shutoff) across LUX-ZEPLIN's $E_R \in [175, 270]\ \text{keV}$ ROI ($2.84\ \text{t}\cdot\text{yr}$, Gaia DR3 $v_{\text{esc}} \in [526.8, 530]\ \text{km/s}$), a testable **$3.22\times\text{--}4.12\times$ ($\ge 3\times$) raw third-Helm-lobe sideband** across $[270, 450]\ \text{keV}$, **`0.000000` events** in Liquid Argon (`DarkSide-20k`, $200\ \text{t}\cdot\text{yr}$), and Planck-perturbative 2HDM+$a$ symmetric pair depletion ($y_5(2\ \text{TeV}) \in [0.38, 0.44]$, $\Gamma(a \to \text{DM}\,\overline{\text{DM}}) \approx 10.8\text{--}13.2\ \text{GeV}$, $\langle\sigma_{\text{eff}} v\rangle \approx 0.61\text{--}1.04 \times 10^{-24}\ \text{cm}^3\ \text{s}^{-1}$, `IceCube` solar-capture safe).
- **Tier II Dual-Seam Cosmological Homogenization Bracket ($k = 0$ Late-Time Parameters):**
  - *Hashin–Shtrikman Thin-Seam Floor ($\chi_g \equiv 0$, $G_{\text{cosmo}} \equiv G_0$, $\Omega_{m,0} = p_c = 0.3116$):* Satisfies Planck PR4 recombination ($\lambda_G \equiv 1$), $0.4 < z < 0.8$ linear ISW ($A_{\text{ISW}} \approx 1.10\text{--}1.14\times$ on Two-Branch Zener; $1.01\times$ on pure elastic $w \equiv -1$), Gaia globular-cluster chronometry ($t_0 \approx 13.80\text{--}13.91\ \text{Gyr}$), 13-bin DESI DR2 `ALL_GCcomb` BAO ($\chi^2 = 9.18\text{--}9.82$, $\Delta\chi^2_{\text{DR2}} = -20.3\text{ to }{-21.0}$ vs. Planck's $30.14$; Table IV $\chi^2 = 9.47\text{--}10.13$ vs. $32.02$), and Stage-III weak lensing ($S_{8,\text{WL}} \approx 0.790\text{--}0.793$ on Two-Branch Zener, within $0.1\sigma\text{--}0.3\sigma$ of DES Year 6 and $0.5\sigma\text{--}1.2\sigma$ of KiDS-Legacy; $0.824$ on pure elastic $w \equiv -1$ with $+0.79\sigma$ BBN $\text{D/H}$), at $H_0 \approx 66.3\text{--}67.6\ \text{km s}^{-1}\ \text{Mpc}^{-1}$.
  - *Static Thick-Seam Upper-Bound Ceiling ($G_{\text{early}} \approx 1.2165\,G_0$ below $z_c$, $\Delta\Omega = 0.0523$):* Matches the 42-SN (37-host) SH0ES Cepheid calibration ($H_{\text{fast}} \approx 75.61 \to H_0 \approx 73.61\ \text{km s}^{-1}\ \text{Mpc}^{-1}$, $\Delta\chi^2_{\text{cal}} = -27.33$, $0.50\sigma$ in $\mu$, $0.55\sigma$ vs. SH0ES $H_0$; CMB-blind Joint MCMC $H_0^{\text{local}} = 72.19^{+0.89}_{-0.88}$), low-$z$ RSD ($\Delta\chi^2 = -0.75$), DES Y3/Y6 weak lensing ($S_{8,\text{WL}} \approx 0.773$, range `0.765–0.776`), and high-$z$ DESI DR2 QSO+Ly$\alpha$ ($\chi^2 = 0.66$), with passive Zener relaxation ($w_{\text{eff}}(0) = -0.8432$, $H_0 \approx 72.31$) reversing low-$z$ DESI DR2 tension from $\Delta\chi^2_{\text{DR2}} = +56.41$ (`+60.59` Table IV) to $-10.31$ ($\chi^2 = 19.83$, net $-20.15$) against $S_{8,\text{WL}} \approx 0.740\text{--}0.751$. Confronting both static thick-seam branches against Planck PR4 ($\lambda_G = 1.103$, net $\delta[\dot{\kappa}(z_*)/H(z_*)] \approx -4.0\%$ to $-5.0\%$), unscreened $0.4 < z < 0.8$ linear ISW ($A_{\text{ISW}} \approx 3.3\text{--}4.2\times$), and 2025–2026 Gaia globular-cluster ages ($12.49\ \text{Gyr}$ vs. $13.57\text{--}13.81\ \text{Gyr}$) rules out holding $\chi_g$ static through recombination and down to $z_{\text{trans}} = 0.641$.
  - *Pre-Recombination Radiation-Seam Unpinning ($\hat{c}_{s,\text{pol}}^2 = 1/3$, Sec. 7.10.5):* Reconciles Planck PR4, DESI DR2 ($\chi^2_{\text{Table IV}} = 9.37\text{--}16.85$), tomographic ISW ($1.14\text{--}1.16\times$), and weak lensing ($S_{8,\text{WL}} \approx 0.799\text{--}0.819$) at $H_0 \approx 69.6\text{--}71.7\ \text{km s}^{-1}\ \text{Mpc}^{-1}$ (including the integer 3-grain Plateau triple-junction $p = 3$ Two-Branch Zener benchmarks at $H_0 = 69.62$ [$k = 1$] and $70.21\text{--}70.76\ \text{km s}^{-1}\ \text{Mpc}^{-1}$ [$k = 2$]).

---

## 🛠️ Requirements

Install core numerical/plotting libraries plus MCMC and dataset readers using:

```bash
pip install numpy scipy matplotlib requests emcee corner uproot awkward

```

---

## 🧪 29-Script Validation Catalog

### 1. Core Resolution ($H_0$ & $S_8$ Benchmarks) — 4 Scripts

*Verifying the $k = 0$ Direct-Sum expansion kinematics, Stage-III weak-lensing clustering, and Pantheon+SH0ES calibration.*

| # | Script Name | Objective | Key Result (Manuscript v6.8) |
| --- | --- | --- | --- |
| 01 | `Gravity_Boost.py` | Direct-Sum $H_0$ shift via Epoch I gravitational permittivity (Secs. 7.2 & 8.3.1) | Static Thick-Seam ceiling $H_{\text{fast}} \approx 75.61 \to H_0 \approx 73.61\ \text{km/s/Mpc}$ ($G_{\text{early}} \approx 1.2165\,G_0$) |
| 02 | `S8_KiDS_DES.py` | Weak-lensing $S_8$ & RSD audit via pure quadratic drag $1 + \eta_{\text{macro}}^2$ (Secs. 7.6–7.7, Table 3) | Thick-Seam $S_{8,\text{WL}} \approx 0.773$ (`0.765–0.776`, $\sigma_8 \approx 0.815$; $1.33\sigma$ DES Y6, $1.43\sigma\text{--}2.00\sigma$ KiDS-Legacy; 9-pt RSD $\Delta\chi^2 = -0.75$); Thin-Seam 2B Zener $0.790\text{--}0.793$ |
| 03 | `generate_Figure3a_tension.py` | Pantheon+ Test II: $k = 0$ 42-SN (37-host) Cepheid calibration audit (Sec. 8.3.4, Fig. 3 Top, Table 8) | $\Delta\chi^2_{\text{cal}} = -27.33$ ($5.25\sigma \to 0.50\sigma$ in $\mu$, $0.55\sigma$ vs. SH0ES $H_0$; full $N = 1701$ $\Delta\chi^2 = -2562.75$) |
| 04 | `validate_vacuum_tension_resolution.py` | Pantheon+ Test I: Raw $N = 1701$ Cholesky covariance stress test (Sec. 8.3.3, Table 8) | $\Delta\chi^2_{\text{stress}} = -2565.05$ ($\chi^2 = 4327.48 \to 1762.44$, optimizer $H_0 = 73.42\ \text{km/s/Mpc}$) |

### 2. Microphysics, Dark Sector & Fundamental Constants — 6 Scripts

*Verifying $N = 3$ domain-wall truncation, 71-doubler lifting, aligned-2HDM $(g - 2)$, nuclear quark-bag percolation, Asymmetric Dirac Dark Matter, BBN light elements, and collider controls.*

| # | Script Name | Objective | Key Result (Manuscript v6.8) |
| --- | --- | --- | --- |
| 05 | `generate_Figure1_lattice_simulation.py` | Inner-$U(3)_{\text{fam}}$ $N = 3$ domain-wall truncation, 71 Hurwitz-$D_4$ doublers, Frenkel capacity, 2HDM $(g - 2)$ & NS quark-bag percolation (Secs. 5.1–5.3, 6.4, 9.2, Table 2, Fig. 1) | $N = 3$ chiral families ($W_{\text{doub}}/r_W \ge 4$, $L_s = 221$ leak $3.62 \times 10^{-39}\ \text{eV}$); $\zeta_{\text{sat}} = 0.15683$ ($98.54\%$); Type-I $\vert\Delta a_\mu\vert \approx 1.17 \times 10^{-12}$ (gen. $< 3 \times 10^{-11}$); EMC swelling $+4.2\%\text{--}5.1\%$; NS bag percolation $5.28\text{--}6.74\,n_0$ ($5.67\,n_0$ / $5.62\,n_0$) |
| 06 | `audit_dm_xenon_vs_argon.py` | Asymmetric Dirac vacancy ($M_0 = 1002.4\ \text{GeV}$, $\delta = v^2/\Lambda_{\text{eff}} = 360.2\ \text{keV}$, $\sigma_n^0 = 7.43 \times 10^{-39}\ \text{cm}^2$): LZ ROI, annual modulation, sideband, Argon null & 2HDM+$a$ depletion (Secs. 6.6, 6.7.4, 10.3) | Xe ROI $[175, 270]\ \text{keV}$: $1.31\text{--}3.19$ annual-avg events ($1.23\text{--}3.04$ LZ-280d, $3.6\text{--}4.5\ \text{mo}$ winter shutoff, $3.22\times\text{--}4.12\times$ raw $[270, 450]\ \text{keV}$ sideband); $^{40}\text{Ar}$: $0.000000$ events ($200\ \text{t}\cdot\text{yr}$); Planck-perturbative 2HDM+$a$ ($y_5 = 0.42 \to y_5(M_P) = 0.429$, $\Gamma_{\text{DM}} = 10.8\text{--}13.2\ \text{GeV}$, $14\text{--}24\times$ thermal) & Solar $\langle\sigma v\rangle \equiv 0$ |
| 07 | `validate_lithium_solution.py` | Post-BBN dielectric saturation ($G_{\text{BBN}} \equiv G_0$) + $G_{\text{local}} \equiv G_0$ Pop II diffusion/mixing compatibility (Sec. 7.11.2, Table 6) | BBN $\text{Li/H} \approx 4.4\text{--}4.9 \times 10^{-10}$ compatible w/ Pop II turnoff depletion ($(1.58 \pm 0.28) \times 10^{-10}$ Spite plateau; Korn et al. NGC 6397 $A(\text{Li})_0 = 2.54 \pm 0.10\ \text{dex}$) |
| 08 | `validate_deuterium_robust.py` | Post-bottleneck LUNA/PArthENoPE Gamow Deuterium burn kinetics (Sec. 7.11.1, Table 6) | Thick-Seam $10^5\ \text{D/H} = 2.442$ ($-1.70\sigma$ at $\omega_b = 0.02287$; $+0.79\sigma$ [$2.565$] on Thin-Seam Pure Elastic $w \equiv -1$) |
| 09 | `validate_BBN_stability.py` | Weinberg–Coulomb $n \leftrightarrow p$ freeze-out & post-BBN dielectric saturation NEC check (Sec. 7.11.1, Eqs. 104–106) | $Y_p = 0.2451$ ($\le 0.07\sigma$ vs. $0.245 \pm 0.003$; $G_{\text{BBN}}(z \ge 10^8)/G_0 = 1.0000$, $w_{\text{pol}} \in (-1, +1/3]$) |
| 10 | `generate_Figure5_validate_vacuum_fracture.py` | CMS Open Data ($N = 2304$) sub-TeV Drell–Yan baseline control (Secs. 8.8.1–8.8.2, Eq. 116, Fig. 5) | Smooth $\gamma^*/Z^0$ continuum across $\sqrt{\hat{s}} < 1.0\ \text{TeV}$ below $\sqrt{\hat{s}} \ge 2 M_0 \approx 2.005\ \text{TeV}$ ($\sqrt{\vert t\vert}_{\text{crit}} \approx 14.0\ \text{TeV}$) |

### 3. Consistency & Safety Mechanisms — 8 Scripts

*Testing CMB damping/acoustic locks, Solar System and sub-millimeter fifth-force screening, cosmographic jerk, chronometry, and ISW bounds.*

| # | Script Name | Objective | Key Result (Manuscript v6.8) |
| --- | --- | --- | --- |
| 11 | `verify_CMB_geometric_scaling.py` | Constant-mass ($m_e = \text{const}$) Kaiser Silk damping, tilt $n_s$, & PR4 $\dot{\kappa}/H$ gate (Sec. 7.6.3, Eq. 97) | $\ell_D^{\text{VED}}/\ell_D^{\text{Pl}} = 0.9522$ ($0.9602$ Kaiser), $A_{\text{lens}}^{\phi\phi} \approx 1.00$ ($1.05$ at $L = 800$); isolates net $-4.0\%$ $\dot{\kappa}(z_*)/H(z_*)$ PR4 gate on static thick-seam |
| 12 | `hyperuniform_screening_check.py` | Eshelby–Gauss turnaround vacuole closure & Cassini / Eöt-Wash bounds (Sec. 8.1.1, Eqs. 107–109) | $\vert\gamma_{\text{PPN}} - 1\vert \lesssim 5.1 \times 10^{-33} \ll 2.3 \times 10^{-5}$ ($B_{\text{jam}}^{\text{vac}} \ge 7.3\text{--}8.82 \times 10^{-12}\ \text{Pa}$); $\alpha_{\text{Yuk}}(< 38.6\ \mu\text{m}) \equiv 0$ |
| 13 | `validate_CMB_invariance.py` | Simultaneous massive-$\nu$ Direct-Sum CMB acoustic angle quadrature (Secs. 7.2.2 & 7.10, Eqs. 77–78, 102–103) | $\Delta\theta_*/\theta_{\text{Planck}} = 0.000\%$ ($r_s = 129.92\ \text{Mpc}$, $r_d = 132.30\ \text{Mpc}$, $\chi_* = 12,479.4\ \text{Mpc}$ on static thick-seam) |
| 14 | `validate_jerk_stability.py` | $C^\infty$-smooth third-derivative cosmographic jerk & deceleration stability (Secs. 7.2.4 & 8.7, Eqs. 86–87) | Bounded $j(z) \in [-0.002, 2.01]$ across $0 \le z \le 2$; $j_0 \approx 1.115$, $q_0 = -0.5522$, $z_{q=0} = 0.526$ ($j_0 \in [0.795, 0.818]$ Thin-Seam 2B Zener) |
| 15 | `Universe_age.py` | Direct-Sum cosmic expansion age vs. $G_{\text{local}} \equiv G_0$ globular-cluster clocks (Secs. 7.2.2 & 9.10) | Thick-Seam $t_0 = 12.49\ \text{Gyr}$ ($t_{\text{jam}} = 6.85\ \text{Gyr}$; $1.63\sigma\text{--}1.95\sigma$ vs. Valcin 2020, $3.9\sigma\text{--}4.0\sigma$ vs. Gaia 2025/2026); Thin-Seam $t_0 = 13.80\text{--}13.91\ \text{Gyr}$ ($< 0.4\sigma$) |
| 16 | `validate_ISW_stability.py` | Multi-scale Weyl potential decay: Low-$z$ galaxies, $0.4 < z < 0.8$ tomographic linear ISW & supervoids (Sec. 9.12) | Low-$z$ $A_{\text{ISW}} \approx 0.96$ ($1.30$ single-mode) & void stack $1.8\text{--}2.7\times$, while $0.4 < z < 0.8$ linear ISW ($3.3\text{--}4.2\times$) disfavors static thick-seam in favor of Thin-Seam ($1.01\text{--}1.14\times$) |
| 17 | `generate_Figure3b_validate_shape.py` | Pantheon+ Test III: $M_B$-marginalized non-calibrator Hubble flow ($N = 1580$, Sec. 8.3.5, Eq. 113, Fig. 3 Bot) | $\Delta\chi^2_{\text{Planck}} = +1.34$ ($\vert\Delta\mu\vert \le 0.027\ \text{mag}$); $\Delta\chi^2_{\text{opt}} = +2.25$ ($\Delta\text{AIC} = +0.25$) |
| 18 | `hubble_transition_model.py` | Continuous Direct-Sum percolation braking across $z_{\text{trans}} = 0.641 \pm 0.082$ (Secs. 7.2 & 8.3.1, Eqs. 110–112) | Smooth $C^\infty$ transition ($E_{\text{VED}}^2(0) \equiv 1.000000$, $\Omega_{m,0}^{\text{eff}} = 0.3226$, $\Delta\Omega_{\text{lat}} = +0.0838$) |

### 4. Observational Probes (BAO, Growth, High-$z$ Halos, Chronometers) — 5 Scripts

*Cross-validating against spectroscopic BAO, RSD growth rates, high-redshift JWST halo counts, and passive galaxy chronometers.*

| # | Script Name | Objective | Key Result (Manuscript v6.8) |
| --- | --- | --- | --- |
| 19 | `validate_Pk_screening.py` | Constant-mass equality angular multipole ($\ell_{\text{eq}}$) & 3D $P(k)$ turnover (Sec. 7.6.2, Eq. 96) | $1 + z_{\text{eq}} \approx 3485$ ($z_{\text{eq}} \approx 3484$); $\ell_{\text{eq}}^{\text{VED}} \simeq \ell_{\text{eq}}^{\text{Pl}}$; $k_{\text{eq}}^{\text{VED}}/h_{\text{local}} \approx 1.034\times$ Planck |
| 20 | `validate_BAO_ladder.py` | Cross-epoch BAO ($r_d = 132.30\ \text{Mpc}$): 16-pt Gold+DR1 & 13-bin DESI DR2 Table IV (Sec. 7.10.3, Tables 4 & 9) | Gold+DR1 $\chi^2_{\text{diag}} = 37.31$, $\Delta\chi^2_{\text{corr}} = +27.69$; DESI DR2 Table IV $\Delta\chi^2 = +60.59$ (`+56.41` `ALL_GCcomb`; QSO $\chi^2 = 0.00$, Ly$\alpha$ $\chi^2 = 0.66$) |
| 21 | `validate_growth_numerical.py` | Environmental linear vs. collapsing-halo infall growth ($f\sigma_8$, Secs. 7.6.1 & 7.7, Eqs. 94, 100) | 9-pt RSD $\Delta\chi^2 = -0.75$ ($-4.01$ on 18-pt Gold-2017); $f_{\text{lin}}(0) = 0.490$, $f_{\text{infall}}(0) = 0.505$, $f\sigma_8(0.067) = 0.419$ |
| 22 | `validate_JWST_growth.py` | JWST $z \ge 10$ halo assembly on $\Delta n_s = +0.024$ branches (Sec. 9.10.1, Eq. 127) | $+5.3\%$ $\sigma(10^{11}\ M_\odot)$ boost $\implies 2.2\text{--}2.7\times$ Gaussian tail ($1.7\text{--}1.9\times$ ellipsoidal Sheth–Tormen, $G_{\text{local}} \equiv G_0$) |
| 23 | `cosmic_chronometers_test.py` | Out-of-sample Cosmic Chronometers consistency ($N = 31$, $k = 0$, $G_{\text{local}} \equiv G_0$, Sec. 8.2, Table 7) | Static Thick-Seam $\chi^2 = 27.67$ ($\chi^2_\nu = 0.89 < 1.0$, $p = 0.64$, $\Delta\chi^2 = +12.78$; Thin-Seam Floor $\chi^2 = 14.94\text{--}15.38$) |

### 5. Global Statistical Verdict — 3 Scripts

*Non-overlapping multi-probe frequentist budget, CMB-blind Bayesian MCMC recovery, and full-covariance Thick/Thin-Seam rheological branch audit.*

| # | Script Name | Objective | Key Result (Manuscript v6.8) |
| --- | --- | --- | --- |
| 24 | `validate_global_stats.py` | Live non-overlapping multi-probe $\Delta\chi^2$ budget ($k = 0$, Sec. 9.11, Table 9) | Static Thick-Seam $\Delta\chi^2_{\text{net}} = +13.73$ ($N = 1678$ Gold+DR1 near-parity) [`+46.63` Table IV / `+42.45` `ALL_GCcomb` on $N = 1675$ DESI DR2] |
| 25 | `generate_Figure4_MCMC_validation.py` | CMB-blind Joint MCMC (`emcee`, $N = 1657$ SN + $31$ CC, $M_B$ marginalized, $252\tau$, Sec. 8.5, Fig. 4) | $H_0^{\text{local}} = 72.19^{+0.89}_{-0.88}\ \text{km/s/Mpc}$ ($1.61\sigma$ vs. $73.61$; $+0.13\sigma$ vs. Zener $72.31$); $\Omega_m^{\text{eff}} = 0.316^{+0.015}_{-0.014}$ ($0.45\sigma$ vs. $0.3226$; $0.31\sigma$ vs. Thin-Seam $0.3116$) |
| 26 | `ved_auto_download_and_verify.py` | Auto-downloading full-covariance DESI DR2 (`GCcomb_cov.txt`, $13\times 13$) & Pantheon+SH0ES (`STAT+SYS.cov`, $1701\times 1701$) Thick/Thin-Seam audit (Sec. 7.10.4, Table 5) | **Thin-Seam 2B Zener:** $H_0 = 66.33\text{--}66.46$, DR2 $\chi^2 = 9.18\text{--}9.82$ ($-20.3\text{ to }{-21.0}$), $S_{8,\text{WL}} = 0.790\text{--}0.793$; **Thin-Seam Pure Elastic ($w \equiv -1$):** $H_0 = 67.47$, DR2 $\chi^2 = 23.23$ ($-6.91$), $S_{8,\text{WL}} = 0.824$; **Thick-Seam Zener ($+\zeta_{\text{sat}}$):** $H_0 = 72.31$, DR2 $\chi^2 = 19.83$ ($-10.31$; $\approx 18.7$ convex-gated), $\chi^2_{1701} = 1751.63$ (`1751.55` unified grid), net $-20.15$ (`-18.65`) |

### 6. Coupled Boltzmann & Top-Down Cosserat Gauge / Higgs RG — 3 Scripts

*Linear Boltzmann CMB/ISW/perturbation hierarchy and 2-loop Multiple-Point 2HDM+DM renormalization-group verification.*

| # | Script Name | Objective | Key Result (Manuscript v6.8) |
| --- | --- | --- | --- |
| 27 | `audit_cmb_polarization_lensing_isw.py` | 4-stage conformal-Newtonian linear Boltzmann CMB $TT/EE$ ($\ell_{\max} = 10$, Peebles recombination), LSS/WL, tomographic ISW & $\mathcal{S}$-rescaled perturbation gate (Secs. 7.6.3, 7.7, 7.10.4–7.10.5, 9.12) | Verifies Routh–Hurwitz stability across $z = 58.84$ `float64` $\mathcal{S}(z)$ underflow; selects $\hat{c}_{s,\text{pol}}^2 = 1/3$ over supersonic $\hat{c}_{s,\text{pol}}^2 = 1$; benchmarks Thin-Seam 2B Zener ($S_{8,\text{WL}} = 0.7903$) and Pre-Recombination Unpinning ($H_0 = 69.62\text{--}71.70$, unlensed $D_{\ell_6}^{TT}/D_{\ell_6}^{TT,\text{Pl}} = 0.985\text{--}0.994$) against static thick-seam ($0.884$, $7.65\times$ $C_{20}^{\text{ISW}}$) |
| 28 | `ved_sec4_4_multiple_point_2hdm_higgs_rg.py` | Standalone Multiple-Point 2HDM+DM 3D-cone Higgs quartic tangency & 36-channel $S$-matrix unitarity (Secs. 4.2 & 4.4, Eqs. 45–49) | Pure-SM tangency $128.81\ \text{GeV} \to \eta_{A,B}+H_2$ gauge-only $126.51\ \text{GeV} \to$ cross-quartic $M_{H,\text{pole}} = 125.25\ \text{GeV}$ ($\mu_{\text{crit}} = 2.01 \times 10^{14}\ \text{GeV}$ at $Z_{6,7} = 0$; interior 3D-cone tangency across $\zeta_u \in [0.50, 0.75]$, $\max\vert\Lambda_{36\text{ch}}\vert \le 2.08\text{--}2.15 \ll 8\pi$) |
| 29 | `ved_sec4_cosserat_gauge_higgs_rg.py` | Consolidated $\operatorname{Spin}(16)$ Cosserat gauge splitting, 5-flavor Pinch-Technique EW matching, $Q_{\text{turn}}$ & 3D-cone Higgs/portal RG (Secs. 2.8 & 4.1–4.4, Table 1, Apps. B.4.2, I & J) | $107 + 1 + 3 = 111$ massive / $9$ massless vectors; $(\alpha_3^{-1}, \alpha_2^{-1}, \alpha_1^{-1})(M_P) = (52.48, 40.69, 28.04)$ [$(52.48, 40.70, 28.02)$ 2-dec.] $\implies \alpha_{\text{EM}}^{-1}(M_P) = 87.42 \to \alpha_{\text{IR}}^{-1} = 137.035999$; $Q_{\text{turn}}^{(Y)} \approx 0.288\,M_P$; $\vert\cos(\beta-\alpha)\vert \in [1.21, 1.81]\times 10^{-3} \le 2.2\times 10^{-3}$, BFIS $D > 0$ |

---

## 📊 Key Findings

Running `run_all_audits.py`, `ved_auto_download_and_verify.py`, `audit_cmb_polarization_lensing_isw.py`, and `src/audit_dm_xenon_vs_argon.py` reproduces the manuscript's core empirical conclusions:

> **Separating VED's deductive Tier I $M_4 \times E_{8,\text{int}}$ lattice-gauge-coframe architecture from its $k = 0$ Tier II constitutive closures insulates microphysical unification and TeV Dark Matter predictions while subjecting macroscopic vacuum rheology to sharp linear-regime falsification gates. While the $k = 0$ Static Thick-Seam Ceiling ($G_{\text{early}} = 1.2165\,G_0$) matches the 42-SN (37-host) SH0ES Cepheid calibration ($\Delta\chi^2_{\text{cal}} = -27.33$, $0.55\sigma$), low-$z$ RSD ($\Delta\chi^2 = -0.75$), and DES Y3/Y6 weak lensing ($S_{8,\text{WL}} \approx 0.773$ Bingham)—and reverses low-$z$ DESI DR2 tension under passive Zener relaxation ($\chi^2_{\text{DR2}} = 19.83$, $\Delta\chi^2_{\text{DR2}} = -10.31$, $H_0 = 72.31\ \text{km/s/Mpc}$)—the $\lambda_G = 1.103$ Planck PR4 $\dot{\kappa}(z_*)/H(z_*)$ recombination/damping shift, $0.4 < z < 0.8$ linear ISW bounds, and 2025–2026 Gaia globular-cluster ages rule out holding $\chi_g$ as a static plateau down to $z_{\text{trans}} = 0.641$. Multi-probe concordance directs Tier II rheology either to the $k = 0$ Hashin–Shtrikman Thin-Seam Floor ($\chi_g \equiv 0$, $H_0 \approx 66.3\text{--}67.6\ \text{km/s/Mpc}$, cutting DESI DR2 $\chi^2$ to $9.18\text{--}9.82$ at $S_{8,\text{WL}} \approx 0.790\text{--}0.793$ on Two-Branch Zener thawing, or $23.23$ and $S_{8,\text{WL}} \approx 0.824$ on pure elastic $w \equiv -1$) or to Pre-Recombination Radiation-Seam Unpinning ($H_0 \approx 69.6\text{--}71.7\ \text{km/s/Mpc}$).**

### Summary Scorecard

* **Tier II Cosmological Seam Bracket (Table 5 & Sec. 7.10.5):**
* *Hashin–Shtrikman Thin-Seam Floor ($k = 0$, $\chi_g \equiv 0$):* Two-Branch Zener thawing ($w_{\text{DE}}(0) \in [-0.931, -0.922]$) gives $H_0 = 66.33\text{--}66.46\ \text{km/s/Mpc}$ ($66.89\text{--}66.97$ BBN-anchored), DESI DR2 `ALL_GCcomb` $\chi^2 = 9.18\text{--}9.82$ ($\Delta\chi^2 = -20.3\text{ to }{-21.0}$), CC31 $\chi^2 = 15.32\text{--}15.38$, $t_0 = 13.80\text{--}13.91\ \text{Gyr}$, and $S_{8,\text{WL}} \approx 0.790\text{--}0.793$ ($0.1\sigma\text{--}0.3\sigma$ vs. DES Y6; $0.5\sigma\text{--}1.2\sigma$ vs. KiDS-Legacy) with zero PR4 or ISW penalty; Pure Elastic $w \equiv -1$ gives $H_0 = 67.47\ \text{km/s/Mpc}$, $+0.79\sigma$ BBN $\text{D/H}$, CC31 $\chi^2 = 14.94$, DR2 $\chi^2 = 23.23$ ($\Delta\chi^2 = -6.91$), and $S_{8,\text{WL}} \approx 0.824$.
* *Pre-Recombination Radiation-Seam Unpinning ($\hat{c}_{s,\text{pol}}^2 = 1/3$):* Integer $p = 3$ Plateau triple-junction exponent ($w_{\text{pol}}^{\text{eff}}(z) = 1 - \frac{2}{3}f_{\text{rad}}(z) < 1$) with Two-Branch Zener yields $H_0 = 69.62\ \text{km/s/Mpc}$ and $\chi^2_{\text{DR2,Table IV}} = 9.37$ at $\Omega_{m,0} = p_c$ ($k = 1$), or $H_0 = 70.21\text{--}70.76\ \text{km/s/Mpc}$ and $S_{8,\text{WL}} = 0.799\text{--}0.815$ across $\Omega_{m,0} \in [0.295, 0.303]$ ($k = 2$; $H_0 = 71.70$ at fractional $p \approx 2.61$).
* *Static Thick-Seam Upper-Bound Ceiling ($k = 0$, $G_{\text{early}} = 1.2165\,G_0$):* Bingham creep ($w_{\text{eff}}(0) = -1.0358$, $H_0 = 73.61\ \text{km/s/Mpc}$, $S_{8,\text{WL}} \approx 0.773$) matches 42-SN (37-host) SH0ES calibration ($\Delta\chi^2_{\text{cal}} = -27.33$), Pantheon+ shape ($\Delta\chi^2_{1580} = +1.34$, $\vert\Delta\mu\vert \le 0.027\ \text{mag}$), 9-pt RSD ($\Delta\chi^2 = -0.75$; Gold-2017 $-4.01$), and high-$z$ DR2 QSO+Ly$\alpha$ ($\chi^2 = 0.66$), while thick-seam Zener ($w_{\text{eff}}(0) = -0.8432$, $H_0 = 72.31\ \text{km/s/Mpc}$) lowers DR2 $\chi^2$ from $86.55$ to $19.83$ ($\approx 18.7$ convex-gated; net late-time $\Delta\chi^2 = -20.15$); both static plateau branches are excluded at $4\sigma\text{--}7\sigma$ by Planck PR4 and $0.4 < z < 0.8$ linear ISW.


* **Dark Matter Direct Detection & Portal Perturbativity:** $M_0 = 1002.4\ \text{GeV}$ ($[0.85, 1.30]\ \text{TeV}$, $\partial M_0/\partial v \equiv 0$) Dirac vacancy ($\delta = v^2/\Lambda_{\text{eff}} = 360.2\ \text{keV}$, $\sigma_n^0 = 7.43 \times 10^{-39}\ \text{cm}^2$) predicts $1.31\text{--}3.19$ annual-averaged convolved events ($1.23\text{--}3.04$ LZ-280d; $3.6\text{--}4.5\text{-month}$ winter ROI shutoff) in LUX-ZEPLIN's $[175, 270]\ \text{keV}$ ROI ($2.84\ \text{t}\cdot\text{yr}$), a $3.22\times\text{--}4.12\times$ raw $[270, 450]\ \text{keV}$ third-Helm-lobe sideband, outside-TPC decay ($\tau_\gamma \approx 0.28\ \text{s}$, $v\tau_\gamma \approx 138\ \text{km}$), `0.000000` events in Liquid Argon (`DarkSide-20k`), and Planck-perturbative 2HDM+$a$ anti-vacancy depletion ($y_5(2\ \text{TeV}) \in [0.38, 0.44]$, $\Gamma_{\text{DM}} \approx 10.8\text{--}13.2\ \text{GeV}$, $n_{\bar{\Psi}_1}/n_{\Psi_1} \ll 10^{-11}$, `IceCube` safe).
* **Gauge Unification, Multiple-Point Higgs & Nuclear Bag Percolation:** $\operatorname{Spin}(16)$ Cosserat UV couplings run causally to $\alpha_{\text{IR}}^{-1} = 137.035999$; 2-loop 2HDM+DM RGEs achieve interior 3D-cone tangency at $M_{H,\text{pole}} = 125.25\ \text{GeV}$; unmelted intra-grain Planck stiffness ($\mu_0 \approx 4.63 \times 10^{113}\ \text{Pa}$) separates cleanly from confining QCD valence-bag softening ($S_{\text{QCD}}(n_0) \approx 0.82\text{--}0.85$ EMC swelling; neutron-star bag percolation at $n_{\text{deconf}} \approx 5.28\text{--}6.74\,n_0$).
* **BBN, Local Gravity & Boost Invariance:** Post-BBN dielectric saturation ($G_{\text{BBN}} \equiv G_0$) preserves $Y_p = 0.2448\text{--}0.2451$ ($\le 0.07\sigma$), Deuterium, and standard-$G_0$ Pop II Spite-plateau diffusion; Eshelby–Gauss vacuole closure gives $\vert\gamma_{\text{PPN}} - 1\vert \lesssim 5.1 \times 10^{-33}$ (Cassini) and $\alpha_{\text{Yuk}}(< 38.6\ \mu\text{m}) \equiv 0$ (Eöt-Wash); 4D Hurwitz-$D_4$ 5-design covariance preserves lossless free cosmic-ray boosts ($dE/dx_{\text{vac}} \equiv 0$, consistent with April 2026 DAMPE rigidity scaling) below two-body Mandelstam thresholds ($\sqrt{\hat{s}} \ge 2.005\ \text{TeV}$, $\sqrt{\vert t\vert} \ge 14.0\ \text{TeV}$).

---

## 📁 Repository Structure

```text
run_all_audits.py                           # Master 29-script headless test-suite runner & MD/JSON report generator
ved_auto_download_and_verify.py             # Script #26: Auto-downloading full-covariance DESI DR2 & Pantheon+ audit
audit_cmb_polarization_lensing_isw.py       # Script #27: 4-stage linear Boltzmann CMB TT/EE, WL, ISW & perturbation gate
ved_sec4_4_multiple_point_2hdm_higgs_rg.py  # Script #28: Multiple-Point 2HDM+DM 3D-cone Higgs tangency & unitarity
ved_sec4_cosserat_gauge_higgs_rg.py         # Script #29: Spin(16) Cosserat gauge splitting, PT 5f EW & Higgs/portal RG
/src/                                       # Core validation scripts (#1–#29 resolved in /src/ or repository root)
/data/                                      # Cached datasets (Pantheon+SH0ES, DESI DR2 GCcomb, CMS Open Data; *.cov gitignored)

```

---

## 📝 Usage

To run the **fast 27-script automated verification sweep** (skipping the long 10,000-step `emcee` MCMC chain and 4-stage Boltzmann integrator; missing upstream `.cov` matrices are fetched automatically):

```bash
python run_all_audits.py --skip-mcmc --skip-boltzmann

```

To run the **complete 29-script strict audit** (treating any warning or missing figure asset as a non-zero exit failure) or a targeted subset by script ID:

```bash
python run_all_audits.py --strict
python run_all_audits.py --ids 5,6,26-29 --strict

```

To run **Script #26 — Auto-Downloading Full-Covariance DESI DR2 & Pantheon+SH0ES Thick/Thin-Seam Audit (Table 5)**:

```bash
python ved_auto_download_and_verify.py
python ved_auto_download_and_verify.py --mode convex

```

To run **Script #27 — 4-Stage Conformal-Newtonian Linear Boltzmann CMB, Lensing, ISW & $\mathcal{S}$-Rescaled Perturbation Audit**:

```bash
python src/audit_cmb_polarization_lensing_isw.py

```

To run **Scripts #28 & #29 — Top-Down $\operatorname{Spin}(16)$ Cosserat Gauge Splitting & Multiple-Point 2HDM+DM Higgs RG Audits**:

```bash
python src/ved_sec4_4_multiple_point_2hdm_higgs_rg.py
python src/ved_sec4_cosserat_gauge_higgs_rg.py

```

To run **Script #6 — Xenon vs. Liquid Argon Direct-Detection, Annual-Modulation, Sideband & 2HDM+$a$ Depletion Audit**:

```bash
python src/audit_dm_xenon_vs_argon.py

```

To run **Script #25 — CMB-Blind Joint MCMC** (Pantheon+SH0ES + 31 Cosmic Chronometers, $252\tau$):

```bash
python src/generate_Figure4_MCMC_validation.py

```

---

## 📜 Citation

If you use this repository, please cite:

```bibtex
@article{Bisht2026,
  title={Vacuum Elastodynamics: Geometric Unification and Confronting the Hubble and S8 Tensions via Lattice Viscosity},
  author={Bisht, Mayank},
  journal={Zenodo},
  year={2026},
  doi={10.5281/zenodo.17666785}
}
```"""

# Strip fenced code blocks before scanning inline math
no_code = re.sub(r"```[\s\S]*?```", "", readme_prev)
no_inline_code = re.sub(r"`[^`]*`", "", no_code)

math_spans = re.findall(r"\$([^$]+)\$", no_inline_code)
print("Total inline $...$ math spans:", len(math_spans))

macros = set()
bad_delims = []
pipes_in_math = []
backslash_spaces = []

for s in math_spans:
    if s.startswith(" ") or s.endswith(" "):
        bad_delims.append(s)
    if "|" in s:
        pipes_in_math.append(s)
    if r"\ " in s:
        backslash_spaces.append(s)
    for m in re.findall(r"\\[A-Za-z]+", s):
        macros.add(m)

print("All LaTeX macros used in README.md:", sorted(macros))
print("Math spans starting/ending with space:", bad_delims)
print("Math spans containing literal '|':", pipes_in_math)
print("Count of math spans containing '\\ ' (backslash-space):", len(backslash_spaces))

# Also check if any `$math$` is immediately preceded/followed by alphanumeric or another `$`, or inside `*...*` italics where `_` or `*` might interact!
adj_issues = re.findall(r"[A-Za-z0-9]\$[^$]+\$|\$[^$]+\$[A-Za-z0-9]", no_inline_code)
print("Adjacent alphanumeric to $...$:", adj_issues)

# Check italic `*...$` or `$...*` spans!
for line_no, line in enumerate(no_inline_code.splitlines(), 1):
    # Find single-asterisk italic spans `*...*` (excluding `**...**` bold)
    tmp = re.sub(r"\*\*[^*]+\*\*", "", line)
    italics = re.findall(r"\*([^*]+)\*", tmp)
    for it in italics:
        if "$" in it:
            print(f"L{line_no} italic with math: *{it[:80]}*")


```

```text
Total inline $...$ math spans: 482
All LaTeX macros used in README.md: ['\\Delta', '\\Gamma', '\\Lambda', '\\Omega', '\\Phi', '\\Psi', '\\alpha', '\\approx', '\\bar', '\\beta', '\\cdot', '\\chi', '\\cos', '\\delta', '\\dot', '\\ell', '\\equiv', '\\eta', '\\frac', '\\gamma', '\\ge', '\\hat', '\\implies', '\\in', '\\infty', '\\kappa', '\\lambda', '\\langle', '\\le', '\\leftrightarrow', '\\lesssim', '\\ll', '\\mathbf', '\\mathcal', '\\max', '\\mu', '\\nu', '\\odot', '\\omega', '\\operatorname', '\\oplus', '\\overline', '\\partial', '\\phi', '\\pi', '\\pm', '\\rangle', '\\sigma', '\\simeq', '\\sqrt', '\\subset', '\\tau', '\\text', '\\theta', '\\times', '\\to', '\\vert', '\\xi', '\\zeta']
Math spans starting/ending with space: []
Math spans containing literal '|': []
Count of math spans containing '\ ' (backslash-space): 82
Adjacent alphanumeric to $...$: ['8$ Tensions via Lattice Viscosity"*\n\n## 📂 Overview\n\nThis repository contains the complete **29-Script Verification & Validation Suite** for the Vacuum Elastodynamics (VED) framework (orchestrated headlessly via , with automatic upstream covariance fetching via ). The suite stress-tests VED\'s **deductive Tier I $', '$ lattice-gauge-coframe core** alongside its **falsifiable Tier II constitutive and rheological closures** across lattice field theory, top-down renormalization-group flow, nuclear quark-bag percolation, direct dark-matter detection, linear Boltzmann perturbations, and multi-probe observational cosmology.\n\n### Resources\n\n- 📄 **Scientific Paper (Zenodo):** [https://doi.org/10.5281/zenodo.17666785](https://doi.org/10.5281/zenodo.17666785)\n- 💻 **Source Code:** [https://github.com/mayankbisht2506-beep/VED_V2](https://github.com/mayankbisht2506-beep/VED_V2)\n\nSubject to the empirical scale anchors and disclosed auxiliary UV, post-BBN, and portal inputs cataloged in Section 1.2 of the manuscript, the suite verifies:\n\n- **Tier I Lattice-Algebraic, Gauge-RG & Electroweak Core:**\n  - *4D Hurwitz-$D', '4$ 5-Design Boost Protection & $', '3$ Chiral Families:* Venkov spherical 5-design isotropy under proper $', '0$, $', 's$), inner symplectic $', '$, bulk-gapping the 4th singlet and all $7', '1$ Brillouin-zone doublers at $', '4$ with $', '$ mirror leakage at $L', '1$), and $', '8$ $', '9$ Cosserat gauge breaking.\n  - *Top-Down $', '2$) causally down to $', '9$ without sub-Planckian Landau poles, while TeV Dirac Dark Matter doublets ($', '$) and Yukawa-aligned custodial 2HDM states ($M', '$) maintain 3D all-ray quartic positivity ($V', '0$) and 36-channel $', 'S$-matrix unitarity ($', 'i$) at $', '$.\n- **Asymmetric Dirac Dark Matter (Xenon vs. Argon Binary Gate & Planck-Perturbative 2HDM+$a', '2$; $', '1$, $', '1$) with symmetric-phase Cosserat mass $', '$ (benchmark $1', '0$), UV-analytic $', 't$-channel singlet-rotor ($', 'S$) splitting $', '$ (benchmark $3', '$), and off-diagonal Dirac $Z', '0$ neutron cross section $', '2$ ($', '0$ elastic null).\n  - Predicts **$', '9$ annual-averaged convolved events** ($', "4$ on LUX-ZEPLIN's 280-live-day schedule; $", "$ winter ROI shutoff) across LUX-ZEPLIN's $E", '$ ROI ($2', '$, Gaia DR3 $v', '$), a testable **$3', 's$ ($', 's$) raw third-Helm-lobe sideband** across $', '$, ** events** in Liquid Argon (, $2', '$), and Planck-perturbative 2HDM+$a', '$ symmetric pair depletion ($y', '$,  solar-capture safe).\n- **Tier II Dual-Seam Cosmological Homogenization Bracket ($k', '0$ Late-Time Parameters):**\n  - *Hashin–Shtrikman Thin-Seam Floor ($', '0$, $', '0$, $', '6$):* Satisfies Planck PR4 recombination ($', '1$), $', '8$ linear ISW ($', 's$ on Two-Branch Zener; $', 's$ on pure elastic $', '1$), Gaia globular-cluster chronometry ($', '2$, $', "$ vs. Planck's $3", '4$; Table IV $', '3$ vs. $', '2$), and Stage-III weak lensing ($', '3$ on Two-Branch Zener, within $', 'a$ of DES Year 6 and $', 'a$ of KiDS-Legacy; $', '4$ on pure elastic $', '1$ with $', 'a$ BBN $', '$), at $H', '$.\n  - *Static Thick-Seam Upper-Bound Ceiling ($G', '0$ below $', 'c$, $', '3$):* Matches the 42-SN (37-host) SH0ES Cepheid calibration ($', '3$, $', 'a$ in $', 'u$, $', 'a$ vs. SH0ES $', '0$; CMB-blind Joint MCMC $', '$), low-$z', '5$), DES Y3/Y6 weak lensing ($', '3$, range ), and high-$', 'z$ DESI DR2 QSO+Ly$', 'a$ ($', '6$), with passive Zener relaxation ($', '2$, $', '1$) reversing low-$', 'z$ DESI DR2 tension from $', '1$ ( Table IV) to $', '1$ ($', '3$, net $', '5$) against $', '1$. Confronting both static thick-seam branches against Planck PR4 ($', '3$, net $', '$), unscreened $0', '8$ linear ISW ($', 's$), and 2025–2026 Gaia globular-cluster ages ($', '$ vs. $1', 'g$ static through recombination and down to $', '1$.\n  - *Pre-Recombination Radiation-Seam Unpinning ($', '3$, Sec. 7.10.5):* Reconciles Planck PR4, DESI DR2 ($', '5$), tomographic ISW ($', 's$), and weak lensing ($', '9$) at $', '$ (including the integer 3-grain Plateau triple-junction $p', '3$ Two-Branch Zener benchmarks at $', '2$ [$', '1$] and $', '$ [$k', '2$]).\n\n---\n\n## 🛠️ Requirements\n\nInstall core numerical/plotting libraries plus MCMC and dataset readers using:\n\n\n\n---\n\n## 🧪 29-Script Validation Catalog\n\n### 1. Core Resolution ($', '0$ & $', '8$ Benchmarks) — 4 Scripts\n*Verifying the $', '0$ Direct-Sum expansion kinematics, Stage-III weak-lensing clustering, and Pantheon+SH0ES calibration.*\n\n| # | Script Name | Objective | Key Result (Manuscript v6.8) |\n|---:|:---|:---|:---|\n| 01 |  | Direct-Sum $', '0$ shift via Epoch I gravitational permittivity (Secs. 7.2 & 8.3.1) | Static Thick-Seam ceiling $', '$ ($G', '0$) |\n| 02 |  | Weak-lensing $', '8$ & RSD audit via pure quadratic drag $', '2$ (Secs. 7.6–7.7, Table 3) | Thick-Seam $', '3$ (, $', '5$; $', 'a$ DES Y6, $', 'a$ KiDS-Legacy; 9-pt RSD $', '5$); Thin-Seam 2B Zener $', '3$ |\n| 03 |  | Pantheon+ Test II: $', '0$ 42-SN (37-host) Cepheid calibration audit (Sec. 8.3.4, Fig. 3 Top, Table 8) | $', '3$ ($', 'a$ in $', 'u$, $', 'a$ vs. SH0ES $', '0$; full $', '1$ $', '5$) |\n| 04 |  | Pantheon+ Test I: Raw $', '1$ Cholesky covariance stress test (Sec. 8.3.3, Table 8) | $', '5$ ($', '4$, optimizer $', '$) |\n\n### 2. Microphysics, Dark Sector & Fundamental Constants — 6 Scripts\n*Verifying $N', '3$ domain-wall truncation, 71-doubler lifting, aligned-2HDM $', '$, nuclear quark-bag percolation, Asymmetric Dirac Dark Matter, BBN light elements, and collider controls.*\n\n| # | Script Name | Objective | Key Result (Manuscript v6.8) |\n|---:|:---|:---|:---|\n| 05 |  | Inner-$U', '$ $N', '3$ domain-wall truncation, 71 Hurwitz-$', '4$ doublers, Frenkel capacity, 2HDM $', '$ & NS quark-bag percolation (Secs. 5.1–5.3, 6.4, 9.2, Table 2, Fig. 1) | $N', '3$ chiral families ($', '4$, $', '1$ leak $', '3$ ($', '$; NS bag percolation $5', '0$ ($', '0$ / $', '0$) |\n| 06 |  | Asymmetric Dirac vacancy ($', '2$): LZ ROI, annual modulation, sideband, Argon null & 2HDM+$', 'a$ depletion (Secs. 6.6, 6.7.4, 10.3) | Xe ROI $', '$: $1', '9$ annual-avg events ($', '4$ LZ-280d, $', '$ winter shutoff, $3', 's$ raw $', '$: $0', '0$ events ($', '$); Planck-perturbative 2HDM+$a', '$ ($y', '9$, $', '$, $1', 's$ thermal) & Solar $', '0$ |\n| 07 |  | Post-BBN dielectric saturation ($', '0$) + $', '0$ Pop II diffusion/mixing compatibility (Sec. 7.11.2, Table 6) | BBN $', '$ Spite plateau; Korn et al. NGC 6397 $A', '$) |\n| 08 |  | Post-bottleneck LUNA/PArthENoPE Gamow Deuterium burn kinetics (Sec. 7.11.1, Table 6) | Thick-Seam $1', '2$ ($', 'a$ at $', '7$; $', 'a$ [$', '5$] on Thin-Seam Pure Elastic $', '1$) |\n| 09 |  | Weinberg–Coulomb $', 'p$ freeze-out & post-BBN dielectric saturation NEC check (Sec. 7.11.1, Eqs. 104–106) | $', '1$ ($', 'a$ vs. $', '3$; $', '0$, $', '$) |\n| 10 |  | CMS Open Data ($N', '4$) sub-TeV Drell–Yan baseline control (Secs. 8.8.1–8.8.2, Eq. 116, Fig. 5) | Smooth $', '0$ continuum across $', '$) |\n\n### 3. Consistency & Safety Mechanisms — 8 Scripts\n*Testing CMB damping/acoustic locks, Solar System and sub-millimeter fifth-force screening, cosmographic jerk, chronometry, and ISW bounds.*\n\n| # | Script Name | Objective | Key Result (Manuscript v6.8) |\n|---:|:---|:---|:---|\n| 11 |  | Constant-mass ($m', '$) Kaiser Silk damping, tilt $n', 's$, & PR4 $', 'H$ gate (Sec. 7.6.3, Eq. 97) | $', '2$ ($', '2$ Kaiser), $', '0$ ($', '5$ at $', '0$); isolates net $', '$ ($B', '0$ |\n| 13 |  | Simultaneous massive-$', 'u$ Direct-Sum CMB acoustic angle quadrature (Secs. 7.2.2 & 7.10, Eqs. 77–78, 102–103) | $', '$ ($r', '$, $r', '$ on static thick-seam) |\n| 14 |  | $C', 'y$-smooth third-derivative cosmographic jerk & deceleration stability (Secs. 7.2.4 & 8.7, Eqs. 86–87) | Bounded $', '$ across $0', '2$; $', '5$, $', '2$, $', '6$ ($', '$ Thin-Seam 2B Zener) |\n| 15 |  | Direct-Sum cosmic expansion age vs. $G', '0$ globular-cluster clocks (Secs. 7.2.2 & 9.10) | Thick-Seam $', '$ ($t', '$; $1', 'a$ vs. Valcin 2020, $', 'a$ vs. Gaia 2025/2026); Thin-Seam $', 'a$) |\n| 16 |  | Multi-scale Weyl potential decay: Low-$', 'z$ galaxies, $', '8$ tomographic linear ISW & supervoids (Sec. 9.12) | Low-$', 'z$ $', '6$ ($', '0$ single-mode) & void stack $', 's$, while $', '8$ linear ISW ($', 's$) disfavors static thick-seam in favor of Thin-Seam ($', 's$) |\n| 17 |  | Pantheon+ Test III: $', 'B$-marginalized non-calibrator Hubble flow ($', '0$, Sec. 8.3.5, Eq. 113, Fig. 3 Bot) | $', '4$ ($', '5$ ($', '5$) |\n| 18 |  | Continuous Direct-Sum percolation braking across $', '2$ (Secs. 7.2 & 8.3.1, Eqs. 110–112) | Smooth $', 'y$ transition ($', '0$, $', '6$, $', '8$) |\n\n### 4. Observational Probes (BAO, Growth, High-$', 'z$ Halos, Chronometers) — 5 Scripts\n*Cross-validating against spectroscopic BAO, RSD growth rates, high-redshift JWST halo counts, and passive galaxy chronometers.*\n\n| # | Script Name | Objective | Key Result (Manuscript v6.8) |\n|---:|:---|:---|:---|\n| 19 |  | Constant-mass equality angular multipole ($', '$) & 3D $P', '$ turnover (Sec. 7.6.2, Eq. 96) | $1', '5$ ($', '4$); $', '$; $k', 's$ Planck |\n| 20 |  | Cross-epoch BAO ($', '1$, $', '9$; DESI DR2 Table IV $', '9$ ( ; QSO $', '0$, Ly$', 'a$ $', '6$) |\n| 21 |  | Environmental linear vs. collapsing-halo infall growth ($', '8$, Secs. 7.6.1 & 7.7, Eqs. 94, 100) | 9-pt RSD $', '5$ ($', '1$ on 18-pt Gold-2017); $', '0$, $', '5$, $', '9$ |\n| 22 |  | JWST $', '0$ halo assembly on $', '4$ branches (Sec. 9.10.1, Eq. 127) | $', 's$ Gaussian tail ($', 's$ ellipsoidal Sheth–Tormen, $', '0$) |\n| 23 |  | Out-of-sample Cosmic Chronometers consistency ($', '1$, $', '0$, $', '0$, Sec. 8.2, Table 7) | Static Thick-Seam $', '7$ ($', '0$, $', '4$, $', '8$; Thin-Seam Floor $', '8$) |\n\n### 5. Global Statistical Verdict — 3 Scripts\n*Non-overlapping multi-probe frequentist budget, CMB-blind Bayesian MCMC recovery, and full-covariance Thick/Thin-Seam rheological branch audit.*\n\n| # | Script Name | Objective | Key Result (Manuscript v6.8) |\n|---:|:---|:---|:---|\n| 24 |  | Live non-overlapping multi-probe $', '2$ budget ($', '0$, Sec. 9.11, Table 9) | Static Thick-Seam $', '3$ ($', '8$ Gold+DR1 near-parity) [ Table IV /   on $', '5$ DESI DR2] |\n| 25 |  | CMB-blind Joint MCMC (, $', '7$ SN + $', '1$ CC, $', 'B$ marginalized, $', 'u$, Sec. 8.5, Fig. 4) | $', '$ ($1', 'a$ vs. $', '1$; $', 'a$ vs. Zener $', '1$); $', '$ ($0', 'a$ vs. $', '6$; $', 'a$ vs. Thin-Seam $', '6$) |\n| 26 |  | Auto-downloading full-covariance DESI DR2 (, $', '3$) & Pantheon+SH0ES (, $', '1$) Thick/Thin-Seam audit (Sec. 7.10.4, Table 5) | **Thin-Seam 2B Zener:** $', '6$, DR2 $', '2$ ($', '$), $S', '3$; **Thin-Seam Pure Elastic ($', '1$):** $', '7$, DR2 $', '3$ ($', '1$), $', '4$; **Thick-Seam Zener ($', '$):** $H', '1$, DR2 $', '3$ ($', '1$; $', '7$ convex-gated), $', '3$ ( unified grid), net $', '5$ () |\n\n### 6. Coupled Boltzmann & Top-Down Cosserat Gauge / Higgs RG — 3 Scripts\n*Linear Boltzmann CMB/ISW/perturbation hierarchy and 2-loop Multiple-Point 2HDM+DM renormalization-group verification.*\n\n| # | Script Name | Objective | Key Result (Manuscript v6.8) |\n|---:|:---|:---|:---|\n| 27 |  | 4-stage conformal-Newtonian linear Boltzmann CMB $', 'E$ ($', '0$, Peebles recombination), LSS/WL, tomographic ISW & $', '$-rescaled perturbation gate (Secs. 7.6.3, 7.7, 7.10.4–7.10.5, 9.12) | Verifies Routh–Hurwitz stability across $z', '4$  $', '3$ over supersonic $', '1$; benchmarks Thin-Seam 2B Zener ($', '3$) and Pre-Recombination Unpinning ($', '0$, unlensed $', '4$) against static thick-seam ($', '4$, $', 's$ $', '$) |\n| 28 |  | Standalone Multiple-Point 2HDM+DM 3D-cone Higgs quartic tangency & 36-channel $S', '$-matrix unitarity (Secs. 4.2 & 4.4, Eqs. 45–49) | Pure-SM tangency $1', '2$ gauge-only $', 'o$ cross-quartic $', '$ at $Z', '0$; interior 3D-cone tangency across $', 'i$) |\n| 29 |  | Consolidated $', '$ Cosserat gauge splitting, 5-flavor Pinch-Technique EW matching, $Q', '$ & 3D-cone Higgs/portal RG (Secs. 2.8 & 4.1–4.4, Table 1, Apps. B.4.2, I & J) | $1', '1$ massive / $', '9$ massless vectors; $', '9$; $', 'P$; $', '$, BFIS $D', "0$ |\n\n---\n\n## 📊 Key Findings\n\nRunning , , , and  reproduces the manuscript's core empirical conclusions:\n\n> **Separating VED's deductive Tier I $", '$ lattice-gauge-coframe architecture from its $k', '0$ Tier II constitutive closures insulates microphysical unification and TeV Dark Matter predictions while subjecting macroscopic vacuum rheology to sharp linear-regime falsification gates. While the $', '0$ Static Thick-Seam Ceiling ($', '0$) matches the 42-SN (37-host) SH0ES Cepheid calibration ($', '3$, $', 'a$), low-$', 'z$ RSD ($', '5$), and DES Y3/Y6 weak lensing ($', '3$ Bingham)—and reverses low-$', 'z$ DESI DR2 tension under passive Zener relaxation ($', '3$, $', '1$, $', '3$ Planck PR4 $', '$ recombination/damping shift, $0', '8$ linear ISW bounds, and 2025–2026 Gaia globular-cluster ages rule out holding $', 'g$ as a static plateau down to $', '1$. Multi-probe concordance directs Tier II rheology either to the $', '0$ Hashin–Shtrikman Thin-Seam Floor ($', '0$, $', '2$ to $', '2$ at $', '3$ on Two-Branch Zener thawing, or $', '3$ and $', '4$ on pure elastic $', '1$) or to Pre-Recombination Radiation-Seam Unpinning ($', '$).**\n\n### Summary Scorecard\n- **Tier II Cosmological Seam Bracket (Table 5 & Sec. 7.10.5):**\n  - *Hashin–Shtrikman Thin-Seam Floor ($k', '0$, $', '0$):* Two-Branch Zener thawing ($', '$) gives $H', '$ ($6', '7$ BBN-anchored), DESI DR2  $', '2$ ($', '8$, $', '$, and $S', '3$ ($', 'a$ vs. DES Y6; $', 'a$ vs. KiDS-Legacy) with zero PR4 or ISW penalty; Pure Elastic $', '1$ gives $', 'a$ BBN $', '4$, DR2 $', '3$ ($', '1$), and $', '4$.\n  - *Pre-Recombination Radiation-Seam Unpinning ($', '3$):* Integer $', '3$ Plateau triple-junction exponent ($', '1$) with Two-Branch Zener yields $', '7$ at $', 'c$ ($', '1$), or $', '$ and $S', '5$ across $', '$ ($k', '2$; $', '0$ at fractional $', '1$).\n  - *Static Thick-Seam Upper-Bound Ceiling ($', '0$, $', '0$):* Bingham creep ($', '8$, $', '$, $S', '3$) matches 42-SN (37-host) SH0ES calibration ($', '3$), Pantheon+ shape ($', '4$, $', '5$; Gold-2017 $', '1$), and high-$', 'z$ DR2 QSO+Ly$', 'a$ ($', '6$), while thick-seam Zener ($', '2$, $', '2$ from $', '5$ to $', '3$ ($', '7$ convex-gated; net late-time $', '5$); both static plateau branches are excluded at $', 'a$ by Planck PR4 and $', '8$ linear ISW.\n- **Dark Matter Direct Detection & Portal Perturbativity:** $', '0$) Dirac vacancy ($', '2$) predicts $', '9$ annual-averaged convolved events ($', '4$ LZ-280d; $', '$ ROI ($2', '$), a $3', 's$ raw $', '$, $v', '$),  events in Liquid Argon (), and Planck-perturbative 2HDM+$a', '$ anti-vacancy depletion ($y', '$, $n', '9$; 2-loop 2HDM+DM RGEs achieve interior 3D-cone tangency at $', '$) separates cleanly from confining QCD valence-bag softening ($S', '5$ EMC swelling; neutron-star bag percolation at $', '0$).\n- **BBN, Local Gravity & Boost Invariance:** Post-BBN dielectric saturation ($', '0$) preserves $', '1$ ($', 'a$), Deuterium, and standard-$', '0$ Pop II Spite-plateau diffusion; Eshelby–Gauss vacuole closure gives $', '0$ (Eöt-Wash); 4D Hurwitz-$', '4$ 5-design covariance preserves lossless free cosmic-ray boosts ($', '0$, consistent with April 2026 DAMPE rigidity scaling) below two-body Mandelstam thresholds ($', '$ Cosserat Gauge Splitting & Multiple-Point 2HDM+DM Higgs RG Audits**:\n\n\n\nTo run **Script #6 — Xenon vs. Liquid Argon Direct-Detection, Annual-Modulation, Sideband & 2HDM+$a', '$ Depletion Audit**:\n\n\n\nTo run **Script #25 — CMB-Blind Joint MCMC** (Pantheon+SH0ES + 31 Cosmic Chronometers, $2']
L7 italic with math: *"Vacuum Elastodynamics: Geometric Unification and Confronting the Hubble and $S_*
L21 italic with math: *4D Hurwitz-$D_4$ 5-Design Boost Protection & $N = 3$ Chiral Families:*
L22 italic with math: *Top-Down $\operatorname{Spin}(16)$ Gauge Splitting & Multiple-Point 2HDM+DM Crit*
L27 italic with math: *Hashin–Shtrikman Thin-Seam Floor ($\chi_g \equiv 0$, $G_{\text{cosmo}} \equiv G_*
L28 italic with math: *Static Thick-Seam Upper-Bound Ceiling ($G_{\text{early}} \approx 1.2165\,G_0$ be*
L29 italic with math: *Pre-Recombination Radiation-Seam Unpinning ($\hat{c}_{s,\text{pol}}^2 = 1/3$, Se*
L44 italic with math: *Verifying the $k = 0$ Direct-Sum expansion kinematics, Stage-III weak-lensing cl*
L54 italic with math: *Verifying $N = 3$ domain-wall truncation, 71-doubler lifting, aligned-2HDM $(g -*
L72 italic with math: */\theta_{\text{Planck}} = 0.000\%$ ($r_s = 129.92\ \text{Mpc}$, $r_d = 132.30\ \*
L114 italic with math: *Separating VED's deductive Tier I $M_4 \times E_{8,\text{int}}$ lattice-gauge-co*
L114 italic with math: *)$ recombination/damping shift, $0.4 < z < 0.8$ linear ISW bounds, and 2025–2026*
L118 italic with math: *Hashin–Shtrikman Thin-Seam Floor ($k = 0$, $\chi_g \equiv 0$):*
L119 italic with math: *Pre-Recombination Radiation-Seam Unpinning ($\hat{c}_{s,\text{pol}}^2 = 1/3$):*
L120 italic with math: *Static Thick-Seam Upper-Bound Ceiling ($k = 0$, $G_{\text{early}} = 1.2165\,G_0$*


```

```python
import re

no_code = re.sub(r"```[\s\S]*?```", "", readme_prev)
no_inline_code = re.sub(r"`[^`]*`", "", no_code)

# Properly iterate over paired $...$ spans line by line!
for line_no, line in enumerate(no_inline_code.splitlines(), 1):
    # Find all paired $...$ on this line
    for m in re.finditer(r"\$([^$]+)\$", line):
        s_idx, e_idx = m.start(), m.end()
        prev_ch = line[s_idx - 1] if s_idx > 0 else ""
        next_ch = line[e_idx] if e_idx < len(line) else ""
        body = m.group(1)
        if (prev_ch and prev_ch not in " \t([{-–—/*>\"'") or (next_ch and next_ch not in " \t.,;:!?)]}-–—/*'\""):
            print(f"L{line_no:3d} boundary check: prev={prev_ch!r} | ${body}$ | next={next_ch!r}")
        if "operatorname" in body:
            print(f"L{line_no:3d} DISALLOWED MACRO: ${body}$")


```

```text
L 22 DISALLOWED MACRO: $\operatorname{Spin}(16)$
L 22 DISALLOWED MACRO: $\operatorname{Spin}(16)$
L 23 boundary check: prev='+' | $a$ | next=' '
L 25 boundary check: prev='+' | $a$ | next=' '
L 28 boundary check: prev='y' | $\alpha$ | next=' '
L 59 boundary check: prev='+' | $a$ | next=' '
L 59 boundary check: prev='+' | $a$ | next=' '
L 85 boundary check: prev='y' | $\alpha$ | next=' '
L106 DISALLOWED MACRO: $\operatorname{Spin}(16)$
L120 boundary check: prev='y' | $\alpha$ | next=' '
L121 boundary check: prev='+' | $a$ | next=' '
L122 DISALLOWED MACRO: $\operatorname{Spin}(16)$
L151 DISALLOWED MACRO: $\operatorname{Spin}(16)$
L155 boundary check: prev='+' | $a$ | next=' '


```

```python
import re

readme_fixed = readme_prev

# 1. Replace disallowed \operatorname{Spin}(16) with GitHub-safe \mathrm{Spin}(16)
readme_fixed = readme_fixed.replace(r"\operatorname{Spin}(16)", r"\mathrm{Spin}(16)")

# 2. Fix delimiter-adjacent 'QSO+Ly$\alpha$' and 'Ly$\alpha$' -> 'QSO + $\mathrm{Ly}\alpha$' / '$\mathrm{Ly}\alpha$'
readme_fixed = readme_fixed.replace(r"QSO+Ly$\alpha$", r"QSO + $\mathrm{Ly}\alpha$")
readme_fixed = readme_fixed.replace(r"Ly$\alpha$", r"$\mathrm{Ly}\alpha$")

# 3. Fix delimiter-adjacent '2HDM+$a$' -> '$\mathrm{2HDM}+a$'
readme_fixed = readme_fixed.replace(r"2HDM+$a$", r"$\mathrm{2HDM}+a$")

# 4. Fix 'mean-$^{131.3}\text{Xe}$' -> 'mean $^{131.3}\mathrm{Xe}$' (hyphen before $ is fine, space is even cleaner)
readme_fixed = readme_fixed.replace(r"mean-$^{131.3}\text{Xe}$", r"mean $^{131.3}\text{Xe}$")

# 5. Brace bare subscript/superscript asterisks inside math (_* -> _{*}, ^* -> ^{*}) so no two '*' across a line can ever pair in any Markdown parser
readme_fixed = readme_fixed.replace(r"\theta_*", r"\theta_{*}")
readme_fixed = readme_fixed.replace(r"\chi_*", r"\chi_{*}")
readme_fixed = readme_fixed.replace(r"z_*", r"z_{*}")
readme_fixed = readme_fixed.replace(r"\ell_*", r"\ell_{*}")
readme_fixed = readme_fixed.replace(r"\gamma^*", r"\gamma^{*}")

# Audit the fixed README completely!
assert "operatorname" not in readme_fixed, "operatorname still present!"

no_code = re.sub(r"```[\s\S]*?```", "", readme_fixed)
no_inline_code = re.sub(r"`[^`]*`", "", no_code)

# Verify even count of '$' on every single line!
for ln_no, ln in enumerate(no_inline_code.splitlines(), 1):
    cnt = ln.count("$")
    assert cnt % 2 == 0, f"Odd number of '$' on line {ln_no}: {ln}"

# Check boundary characters of every $...$ span
boundary_warnings = []
macros = set()
bare_stars_in_math = []
for ln_no, ln in enumerate(no_inline_code.splitlines(), 1):
    for m in re.finditer(r"\$([^$]+)\$", ln):
        s_idx, e_idx = m.start(), m.end()
        prev_ch = ln[s_idx - 1] if s_idx > 0 else ""
        next_ch = ln[e_idx] if e_idx < len(ln) else ""
        body = m.group(1)
        if body.startswith(" ") or body.endswith(" "):
            boundary_warnings.append((ln_no, "space inside $", body))
        if (prev_ch and prev_ch not in " \t([{-–—/*>\"'") or (next_ch and next_ch not in " \t.,;:!?)]}-–—/*'\""):
            boundary_warnings.append((ln_no, f"prev={prev_ch!r}, next={next_ch!r}", body))
        if "|" in body:
            boundary_warnings.append((ln_no, "literal pipe |", body))
        if "*" in body and "{*}" not in body:
            bare_stars_in_math.append((ln_no, body))
        for mac in re.findall(r"\\[A-Za-z]+", body):
            macros.add(mac)

print("Boundary warnings:", boundary_warnings)
print("Unbraced '*' in math:", bare_stars_in_math)
print("Macros used:", sorted(macros))


```

```text
Boundary warnings: []
Unbraced '*' in math: []
Macros used: ['\\Delta', '\\Gamma', '\\Lambda', '\\Omega', '\\Phi', '\\Psi', '\\alpha', '\\approx', '\\bar', '\\beta', '\\cdot', '\\chi', '\\cos', '\\delta', '\\dot', '\\ell', '\\equiv', '\\eta', '\\frac', '\\gamma', '\\ge', '\\hat', '\\implies', '\\in', '\\infty', '\\kappa', '\\lambda', '\\langle', '\\le', '\\leftrightarrow', '\\lesssim', '\\ll', '\\mathbf', '\\mathcal', '\\mathrm', '\\max', '\\mu', '\\nu', '\\odot', '\\omega', '\\oplus', '\\overline', '\\partial', '\\phi', '\\pi', '\\pm', '\\rangle', '\\sigma', '\\simeq', '\\sqrt', '\\subset', '\\tau', '\\text', '\\theta', '\\times', '\\to', '\\vert', '\\xi', '\\zeta']


```

GitHub's Markdown MathJax sanitizer blocks `\operatorname{...}` inside `$...$` expressions (throwing `The following macros are not allowed: operatorname`), whereas standard LaTeX (`pdflatex` with `amsmath`) permits it. Replacing `\operatorname{Spin}(16)` with `\mathrm{Spin}(16)` renders upright $\mathrm{Spin}(16)$ natively on GitHub without triggering the macro block.

In auditing all 482 inline math spans in `README.md` for GitHub Flavored Markdown (`cmark-gfm`) compatibility, three additional delimiter edge cases were cleaned up at the same time:

* **Macro allowlist fix (5 instances):** Replaced `$\operatorname{Spin}(16)$` with `$\mathrm{Spin}(16)$`.
* **Alphanumeric/operator-adjacent `$` delimiters:** Replaced `Ly$\alpha$` and `2HDM+$a$` (where an alphanumeric `y` or `+` touching the opening `$` can prevent `cmark-gfm` from entering math mode) with `$\mathrm{Ly}\alpha$` and `$\mathrm{2HDM}+a$`.
* **Subscript/superscript `*` bracing:** Braced `\theta_{*}`, `\chi_{*}`, `z_{*}`, `\ell_{*}`, and `\gamma^{*}` so pairs of asterisks across a table row or blockquote do not collide with Markdown `*...*` emphasis.

### Updated GitHub-Safe `README.md`

```markdown
# Vacuum Elastodynamics: Verification & Validation Suite

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17666785.svg)](https://doi.org/10.5281/zenodo.17666785)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/mayankbisht2506-beep/VED_V2.git)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Repository for the paper:** *"Vacuum Elastodynamics: Geometric Unification and Confronting the Hubble and $S_8$ Tensions via Lattice Viscosity"*

## 📂 Overview

This repository contains the complete **29-Script Verification & Validation Suite** for the Vacuum Elastodynamics (VED) framework (orchestrated headlessly via `run_all_audits.py`, with automatic upstream covariance fetching via `ved_auto_download_and_verify.py`). The suite stress-tests VED's **deductive Tier I $M_4 \times E_{8,\text{int}}$ lattice-gauge-coframe core** alongside its **falsifiable Tier II constitutive and rheological closures** across lattice field theory, top-down renormalization-group flow, nuclear quark-bag percolation, direct dark-matter detection, linear Boltzmann perturbations, and multi-probe observational cosmology.

### Resources

- 📄 **Scientific Paper (Zenodo):** [https://doi.org/10.5281/zenodo.17666785](https://doi.org/10.5281/zenodo.17666785)
- 💻 **Source Code:** [https://github.com/mayankbisht2506-beep/VED_V2](https://github.com/mayankbisht2506-beep/VED_V2)

Subject to the empirical scale anchors and disclosed auxiliary UV, post-BBN, and portal inputs cataloged in Section 1.2 of the manuscript, the suite verifies:

- **Tier I Lattice-Algebraic, Gauge-RG & Electroweak Core:**
  - *4D Hurwitz-$D_4$ 5-Design Boost Protection & $N = 3$ Chiral Families:* Venkov spherical 5-design isotropy under proper $W(F_4)^+ \subset SO(4)$ ($\xi_1 = \xi_2 \equiv 0$, $Z_0 \equiv Z_s$), inner symplectic $SU(4)_{\text{fam}} \to U(3)_{\text{fam}}$ domain-wall truncation ($\mathbf{4} \to \mathbf{3}_{-1/2} \oplus \mathbf{1}_{+3/2}$, bulk-gapping the 4th singlet and all $71$ Brillouin-zone doublers at $W/r_W \ge 4$ with $3.62 \times 10^{-39}\ \text{eV}$ mirror leakage at $L_s = 221$), and $Ss(16) \subset E_8$ $107/13 \to 111/9$ Cosserat gauge breaking.
  - *Top-Down $\mathrm{Spin}(16)$ Gauge Splitting & Multiple-Point 2HDM+DM Criticality:* Three $\mathrm{Spin}(16)$-invariant condensate-plaquette couplings $(\beta_0, c_S, c_\Omega)$ match $(\alpha_3^{-1}, \alpha_2^{-1}, \alpha_1^{-1})(M_P) = (52.48, 40.70, 28.02)$ ($\alpha_{\text{EM}}^{-1}(M_P) \approx 87.42$) causally down to $\alpha_{\text{IR}}^{-1} = 137.035999$ without sub-Planckian Landau poles, while TeV Dirac Dark Matter doublets ($\eta_{A,B}$) and Yukawa-aligned custodial 2HDM states ($M_\Phi \approx 2.15\ \text{TeV}$) maintain 3D all-ray quartic positivity ($V_{\text{2HDM}}^{(4)}(\mu \le M_P) \ge 0$) and 36-channel $S$-matrix unitarity ($\max\vert\Lambda_{36\text{ch}}\vert \le 2.08\text{--}2.15 \ll 8\pi$) at $M_{H,\text{pole}} = 125.25\ \text{GeV}$.
- **Asymmetric Dirac Dark Matter (Xenon vs. Argon Binary Gate & Planck-Perturbative $\mathrm{2HDM}+a$ Portal):**
  - Worldline-framed 8-bridge BCC Dirac vacancy doublet ($\Psi_1, \Psi_2$; $Q_{\text{vac}} = +1$, $P_M = -1$) with symmetric-phase Cosserat mass $M_0 = Z_{\text{eff}}\,\mu_{\text{Coss}}^{(1)}\vert_{v=0} \in [0.85, 1.30]\ \text{TeV}$ (benchmark $1002.4\ \text{GeV}$, $\partial M_0/\partial v \equiv 0$), UV-analytic $t$-channel singlet-rotor ($\chi_S$) splitting $\delta = v^2/\Lambda_{\text{eff}} \in [360.2, 378.0]\ \text{keV}$ (benchmark $360.2\ \text{keV}$), and off-diagonal Dirac $Z^0$ neutron cross section $\sigma_n^0 = G_F^2\mu_n^2/(2\pi) \approx 7.43 \times 10^{-39}\ \text{cm}^2$ ($g_V = g_A \equiv 0$ elastic null).
  - Predicts **$1.31\text{--}3.19$ annual-averaged convolved events** ($1.23\text{--}3.04$ on LUX-ZEPLIN's 280-live-day schedule; $3.6\text{--}4.5\text{-month}$ mean $^{131.3}\text{Xe}$ winter ROI shutoff) across LUX-ZEPLIN's $E_R \in [175, 270]\ \text{keV}$ ROI ($2.84\ \text{t}\cdot\text{yr}$, Gaia DR3 $v_{\text{esc}} \in [526.8, 530]\ \text{km/s}$), a testable **$3.22\times\text{--}4.12\times$ ($\ge 3\times$) raw third-Helm-lobe sideband** across $[270, 450]\ \text{keV}$, **`0.000000` events** in Liquid Argon (`DarkSide-20k`, $200\ \text{t}\cdot\text{yr}$), and Planck-perturbative $\mathrm{2HDM}+a$ symmetric pair depletion ($y_5(2\ \text{TeV}) \in [0.38, 0.44]$, $\Gamma(a \to \text{DM}\,\overline{\text{DM}}) \approx 10.8\text{--}13.2\ \text{GeV}$, $\langle\sigma_{\text{eff}} v\rangle \approx 0.61\text{--}1.04 \times 10^{-24}\ \text{cm}^3\ \text{s}^{-1}$, `IceCube` solar-capture safe).
- **Tier II Dual-Seam Cosmological Homogenization Bracket ($k = 0$ Late-Time Parameters):**
  - *Hashin–Shtrikman Thin-Seam Floor ($\chi_g \equiv 0$, $G_{\text{cosmo}} \equiv G_0$, $\Omega_{m,0} = p_c = 0.3116$):* Satisfies Planck PR4 recombination ($\lambda_G \equiv 1$), $0.4 < z < 0.8$ linear ISW ($A_{\text{ISW}} \approx 1.10\text{--}1.14\times$ on Two-Branch Zener; $1.01\times$ on pure elastic $w \equiv -1$), Gaia globular-cluster chronometry ($t_0 \approx 13.80\text{--}13.91\ \text{Gyr}$), 13-bin DESI DR2 `ALL_GCcomb` BAO ($\chi^2 = 9.18\text{--}9.82$, $\Delta\chi^2_{\text{DR2}} = -20.3\text{ to }{-21.0}$ vs. Planck's $30.14$; Table IV $\chi^2 = 9.47\text{--}10.13$ vs. $32.02$), and Stage-III weak lensing ($S_{8,\text{WL}} \approx 0.790\text{--}0.793$ on Two-Branch Zener, within $0.1\sigma\text{--}0.3\sigma$ of DES Year 6 and $0.5\sigma\text{--}1.2\sigma$ of KiDS-Legacy; $0.824$ on pure elastic $w \equiv -1$ with $+0.79\sigma$ BBN $\text{D/H}$), at $H_0 \approx 66.3\text{--}67.6\ \text{km s}^{-1}\ \text{Mpc}^{-1}$.
  - *Static Thick-Seam Upper-Bound Ceiling ($G_{\text{early}} \approx 1.2165\,G_0$ below $z_c$, $\Delta\Omega = 0.0523$):* Matches the 42-SN (37-host) SH0ES Cepheid calibration ($H_{\text{fast}} \approx 75.61 \to H_0 \approx 73.61\ \text{km s}^{-1}\ \text{Mpc}^{-1}$, $\Delta\chi^2_{\text{cal}} = -27.33$, $0.50\sigma$ in $\mu$, $0.55\sigma$ vs. SH0ES $H_0$; CMB-blind Joint MCMC $H_0^{\text{local}} = 72.19^{+0.89}_{-0.88}$), low-$z$ RSD ($\Delta\chi^2 = -0.75$), DES Y3/Y6 weak lensing ($S_{8,\text{WL}} \approx 0.773$, range `0.765–0.776`), and high-$z$ DESI DR2 QSO + $\mathrm{Ly}\alpha$ ($\chi^2 = 0.66$), with passive Zener relaxation ($w_{\text{eff}}(0) = -0.8432$, $H_0 \approx 72.31$) reversing low-$z$ DESI DR2 tension from $\Delta\chi^2_{\text{DR2}} = +56.41$ (`+60.59` Table IV) to $-10.31$ ($\chi^2 = 19.83$, net $-20.15$) against $S_{8,\text{WL}} \approx 0.740\text{--}0.751$. Confronting both static thick-seam branches against Planck PR4 ($\lambda_G = 1.103$, net $\delta[\dot{\kappa}(z_{*})/H(z_{*})] \approx -4.0\%$ to $-5.0\%$), unscreened $0.4 < z < 0.8$ linear ISW ($A_{\text{ISW}} \approx 3.3\text{--}4.2\times$), and 2025–2026 Gaia globular-cluster ages ($12.49\ \text{Gyr}$ vs. $13.57\text{--}13.81\ \text{Gyr}$) rules out holding $\chi_g$ static through recombination and down to $z_{\text{trans}} = 0.641$.
  - *Pre-Recombination Radiation-Seam Unpinning ($\hat{c}_{s,\text{pol}}^2 = 1/3$, Sec. 7.10.5):* Reconciles Planck PR4, DESI DR2 ($\chi^2_{\text{Table IV}} = 9.37\text{--}16.85$), tomographic ISW ($1.14\text{--}1.16\times$), and weak lensing ($S_{8,\text{WL}} \approx 0.799\text{--}0.819$) at $H_0 \approx 69.6\text{--}71.7\ \text{km s}^{-1}\ \text{Mpc}^{-1}$ (including the integer 3-grain Plateau triple-junction $p = 3$ Two-Branch Zener benchmarks at $H_0 = 69.62$ [$k = 1$] and $70.21\text{--}70.76\ \text{km s}^{-1}\ \text{Mpc}^{-1}$ [$k = 2$]).

---

## 🛠️ Requirements

Install core numerical/plotting libraries plus MCMC and dataset readers using:

```bash
pip install numpy scipy matplotlib requests emcee corner uproot awkward
```

---

## 🧪 29-Script Validation Catalog

### 1. Core Resolution ($H_0$ & $S_8$ Benchmarks) — 4 Scripts
*Verifying the $k = 0$ Direct-Sum expansion kinematics, Stage-III weak-lensing clustering, and Pantheon+SH0ES calibration.*

| # | Script Name | Objective | Key Result (Manuscript v6.8) |
|---:|:---|:---|:---|
| 01 | `Gravity_Boost.py` | Direct-Sum $H_0$ shift via Epoch I gravitational permittivity (Secs. 7.2 & 8.3.1) | Static Thick-Seam ceiling $H_{\text{fast}} \approx 75.61 \to H_0 \approx 73.61\ \text{km/s/Mpc}$ ($G_{\text{early}} \approx 1.2165\,G_0$) |
| 02 | `S8_KiDS_DES.py` | Weak-lensing $S_8$ & RSD audit via pure quadratic drag $1 + \eta_{\text{macro}}^2$ (Secs. 7.6–7.7, Table 3) | Thick-Seam $S_{8,\text{WL}} \approx 0.773$ (`0.765–0.776`, $\sigma_8 \approx 0.815$; $1.33\sigma$ DES Y6, $1.43\sigma\text{--}2.00\sigma$ KiDS-Legacy; 9-pt RSD $\Delta\chi^2 = -0.75$); Thin-Seam 2B Zener $0.790\text{--}0.793$ |
| 03 | `generate_Figure3a_tension.py` | Pantheon+ Test II: $k = 0$ 42-SN (37-host) Cepheid calibration audit (Sec. 8.3.4, Fig. 3 Top, Table 8) | $\Delta\chi^2_{\text{cal}} = -27.33$ ($5.25\sigma \to 0.50\sigma$ in $\mu$, $0.55\sigma$ vs. SH0ES $H_0$; full $N = 1701$ $\Delta\chi^2 = -2562.75$) |
| 04 | `validate_vacuum_tension_resolution.py` | Pantheon+ Test I: Raw $N = 1701$ Cholesky covariance stress test (Sec. 8.3.3, Table 8) | $\Delta\chi^2_{\text{stress}} = -2565.05$ ($\chi^2 = 4327.48 \to 1762.44$, optimizer $H_0 = 73.42\ \text{km/s/Mpc}$) |

### 2. Microphysics, Dark Sector & Fundamental Constants — 6 Scripts
*Verifying $N = 3$ domain-wall truncation, 71-doubler lifting, aligned-2HDM $(g - 2)$, nuclear quark-bag percolation, Asymmetric Dirac Dark Matter, BBN light elements, and collider controls.*

| # | Script Name | Objective | Key Result (Manuscript v6.8) |
|---:|:---|:---|:---|
| 05 | `generate_Figure1_lattice_simulation.py` | Inner-$U(3)_{\text{fam}}$ $N = 3$ domain-wall truncation, 71 Hurwitz-$D_4$ doublers, Frenkel capacity, 2HDM $(g - 2)$ & NS quark-bag percolation (Secs. 5.1–5.3, 6.4, 9.2, Table 2, Fig. 1) | $N = 3$ chiral families ($W_{\text{doub}}/r_W \ge 4$, $L_s = 221$ leak $3.62 \times 10^{-39}\ \text{eV}$); $\zeta_{\text{sat}} = 0.15683$ ($98.54\%$); Type-I $\vert\Delta a_\mu\vert \approx 1.17 \times 10^{-12}$ (gen. $< 3 \times 10^{-11}$); EMC swelling $+4.2\%\text{--}5.1\%$; NS bag percolation $5.28\text{--}6.74\,n_0$ ($5.67\,n_0$ / $5.62\,n_0$) |
| 06 | `audit_dm_xenon_vs_argon.py` | Asymmetric Dirac vacancy ($M_0 = 1002.4\ \text{GeV}$, $\delta = v^2/\Lambda_{\text{eff}} = 360.2\ \text{keV}$, $\sigma_n^0 = 7.43 \times 10^{-39}\ \text{cm}^2$): LZ ROI, annual modulation, sideband, Argon null & $\mathrm{2HDM}+a$ depletion (Secs. 6.6, 6.7.4, 10.3) | Xe ROI $[175, 270]\ \text{keV}$: $1.31\text{--}3.19$ annual-avg events ($1.23\text{--}3.04$ LZ-280d, $3.6\text{--}4.5\ \text{mo}$ winter shutoff, $3.22\times\text{--}4.12\times$ raw $[270, 450]\ \text{keV}$ sideband); $^{40}\text{Ar}$: $0.000000$ events ($200\ \text{t}\cdot\text{yr}$); Planck-perturbative $\mathrm{2HDM}+a$ ($y_5 = 0.42 \to y_5(M_P) = 0.429$, $\Gamma_{\text{DM}} = 10.8\text{--}13.2\ \text{GeV}$, $14\text{--}24\times$ thermal) & Solar $\langle\sigma v\rangle \equiv 0$ |
| 07 | `validate_lithium_solution.py` | Post-BBN dielectric saturation ($G_{\text{BBN}} \equiv G_0$) + $G_{\text{local}} \equiv G_0$ Pop II diffusion/mixing compatibility (Sec. 7.11.2, Table 6) | BBN $\text{Li/H} \approx 4.4\text{--}4.9 \times 10^{-10}$ compatible w/ Pop II turnoff depletion ($(1.58 \pm 0.28) \times 10^{-10}$ Spite plateau; Korn et al. NGC 6397 $A(\text{Li})_0 = 2.54 \pm 0.10\ \text{dex}$) |
| 08 | `validate_deuterium_robust.py` | Post-bottleneck LUNA/PArthENoPE Gamow Deuterium burn kinetics (Sec. 7.11.1, Table 6) | Thick-Seam $10^5\ \text{D/H} = 2.442$ ($-1.70\sigma$ at $\omega_b = 0.02287$; $+0.79\sigma$ [$2.565$] on Thin-Seam Pure Elastic $w \equiv -1$) |
| 09 | `validate_BBN_stability.py` | Weinberg–Coulomb $n \leftrightarrow p$ freeze-out & post-BBN dielectric saturation NEC check (Sec. 7.11.1, Eqs. 104–106) | $Y_p = 0.2451$ ($\le 0.07\sigma$ vs. $0.245 \pm 0.003$; $G_{\text{BBN}}(z \ge 10^8)/G_0 = 1.0000$, $w_{\text{pol}} \in (-1, +1/3]$) |
| 10 | `generate_Figure5_validate_vacuum_fracture.py` | CMS Open Data ($N = 2304$) sub-TeV Drell–Yan baseline control (Secs. 8.8.1–8.8.2, Eq. 116, Fig. 5) | Smooth $\gamma^{*}/Z^0$ continuum across $\sqrt{\hat{s}} < 1.0\ \text{TeV}$ below $\sqrt{\hat{s}} \ge 2 M_0 \approx 2.005\ \text{TeV}$ ($\sqrt{\vert t\vert}_{\text{crit}} \approx 14.0\ \text{TeV}$) |

### 3. Consistency & Safety Mechanisms — 8 Scripts
*Testing CMB damping/acoustic locks, Solar System and sub-millimeter fifth-force screening, cosmographic jerk, chronometry, and ISW bounds.*

| # | Script Name | Objective | Key Result (Manuscript v6.8) |
|---:|:---|:---|:---|
| 11 | `verify_CMB_geometric_scaling.py` | Constant-mass ($m_e = \text{const}$) Kaiser Silk damping, tilt $n_s$, & PR4 $\dot{\kappa}/H$ gate (Sec. 7.6.3, Eq. 97) | $\ell_D^{\text{VED}}/\ell_D^{\text{Pl}} = 0.9522$ ($0.9602$ Kaiser), $A_{\text{lens}}^{\phi\phi} \approx 1.00$ ($1.05$ at $L = 800$); isolates net $-4.0\%$ $\dot{\kappa}(z_{*})/H(z_{*})$ PR4 gate on static thick-seam |
| 12 | `hyperuniform_screening_check.py` | Eshelby–Gauss turnaround vacuole closure & Cassini / Eöt-Wash bounds (Sec. 8.1.1, Eqs. 107–109) | $\vert\gamma_{\text{PPN}} - 1\vert \lesssim 5.1 \times 10^{-33} \ll 2.3 \times 10^{-5}$ ($B_{\text{jam}}^{\text{vac}} \ge 7.3\text{--}8.82 \times 10^{-12}\ \text{Pa}$); $\alpha_{\text{Yuk}}(< 38.6\ \mu\text{m}) \equiv 0$ |
| 13 | `validate_CMB_invariance.py` | Simultaneous massive-$\nu$ Direct-Sum CMB acoustic angle quadrature (Secs. 7.2.2 & 7.10, Eqs. 77–78, 102–103) | $\Delta\theta_{*}/\theta_{\text{Planck}} = 0.000\%$ ($r_s = 129.92\ \text{Mpc}$, $r_d = 132.30\ \text{Mpc}$, $\chi_{*} = 12,479.4\ \text{Mpc}$ on static thick-seam) |
| 14 | `validate_jerk_stability.py` | $C^\infty$-smooth third-derivative cosmographic jerk & deceleration stability (Secs. 7.2.4 & 8.7, Eqs. 86–87) | Bounded $j(z) \in [-0.002, 2.01]$ across $0 \le z \le 2$; $j_0 \approx 1.115$, $q_0 = -0.5522$, $z_{q=0} = 0.526$ ($j_0 \in [0.795, 0.818]$ Thin-Seam 2B Zener) |
| 15 | `Universe_age.py` | Direct-Sum cosmic expansion age vs. $G_{\text{local}} \equiv G_0$ globular-cluster clocks (Secs. 7.2.2 & 9.10) | Thick-Seam $t_0 = 12.49\ \text{Gyr}$ ($t_{\text{jam}} = 6.85\ \text{Gyr}$; $1.63\sigma\text{--}1.95\sigma$ vs. Valcin 2020, $3.9\sigma\text{--}4.0\sigma$ vs. Gaia 2025/2026); Thin-Seam $t_0 = 13.80\text{--}13.91\ \text{Gyr}$ ($< 0.4\sigma$) |
| 16 | `validate_ISW_stability.py` | Multi-scale Weyl potential decay: Low-$z$ galaxies, $0.4 < z < 0.8$ tomographic linear ISW & supervoids (Sec. 9.12) | Low-$z$ $A_{\text{ISW}} \approx 0.96$ ($1.30$ single-mode) & void stack $1.8\text{--}2.7\times$, while $0.4 < z < 0.8$ linear ISW ($3.3\text{--}4.2\times$) disfavors static thick-seam in favor of Thin-Seam ($1.01\text{--}1.14\times$) |
| 17 | `generate_Figure3b_validate_shape.py` | Pantheon+ Test III: $M_B$-marginalized non-calibrator Hubble flow ($N = 1580$, Sec. 8.3.5, Eq. 113, Fig. 3 Bot) | $\Delta\chi^2_{\text{Planck}} = +1.34$ ($\vert\Delta\mu\vert \le 0.027\ \text{mag}$); $\Delta\chi^2_{\text{opt}} = +2.25$ ($\Delta\text{AIC} = +0.25$) |
| 18 | `hubble_transition_model.py` | Continuous Direct-Sum percolation braking across $z_{\text{trans}} = 0.641 \pm 0.082$ (Secs. 7.2 & 8.3.1, Eqs. 110–112) | Smooth $C^\infty$ transition ($E_{\text{VED}}^2(0) \equiv 1.000000$, $\Omega_{m,0}^{\text{eff}} = 0.3226$, $\Delta\Omega_{\text{lat}} = +0.0838$) |

### 4. Observational Probes (BAO, Growth, High-$z$ Halos, Chronometers) — 5 Scripts
*Cross-validating against spectroscopic BAO, RSD growth rates, high-redshift JWST halo counts, and passive galaxy chronometers.*

| # | Script Name | Objective | Key Result (Manuscript v6.8) |
|---:|:---|:---|:---|
| 19 | `validate_Pk_screening.py` | Constant-mass equality angular multipole ($\ell_{\text{eq}}$) & 3D $P(k)$ turnover (Sec. 7.6.2, Eq. 96) | $1 + z_{\text{eq}} \approx 3485$ ($z_{\text{eq}} \approx 3484$); $\ell_{\text{eq}}^{\text{VED}} \simeq \ell_{\text{eq}}^{\text{Pl}}$; $k_{\text{eq}}^{\text{VED}}/h_{\text{local}} \approx 1.034\times$ Planck |
| 20 | `validate_BAO_ladder.py` | Cross-epoch BAO ($r_d = 132.30\ \text{Mpc}$): 16-pt Gold+DR1 & 13-bin DESI DR2 Table IV (Sec. 7.10.3, Tables 4 & 9) | Gold+DR1 $\chi^2_{\text{diag}} = 37.31$, $\Delta\chi^2_{\text{corr}} = +27.69$; DESI DR2 Table IV $\Delta\chi^2 = +60.59$ (`+56.41` `ALL_GCcomb`; QSO $\chi^2 = 0.00$, $\mathrm{Ly}\alpha$ $\chi^2 = 0.66$) |
| 21 | `validate_growth_numerical.py` | Environmental linear vs. collapsing-halo infall growth ($f\sigma_8$, Secs. 7.6.1 & 7.7, Eqs. 94, 100) | 9-pt RSD $\Delta\chi^2 = -0.75$ ($-4.01$ on 18-pt Gold-2017); $f_{\text{lin}}(0) = 0.490$, $f_{\text{infall}}(0) = 0.505$, $f\sigma_8(0.067) = 0.419$ |
| 22 | `validate_JWST_growth.py` | JWST $z \ge 10$ halo assembly on $\Delta n_s = +0.024$ branches (Sec. 9.10.1, Eq. 127) | $+5.3\%$ $\sigma(10^{11}\ M_\odot)$ boost $\implies 2.2\text{--}2.7\times$ Gaussian tail ($1.7\text{--}1.9\times$ ellipsoidal Sheth–Tormen, $G_{\text{local}} \equiv G_0$) |
| 23 | `cosmic_chronometers_test.py` | Out-of-sample Cosmic Chronometers consistency ($N = 31$, $k = 0$, $G_{\text{local}} \equiv G_0$, Sec. 8.2, Table 7) | Static Thick-Seam $\chi^2 = 27.67$ ($\chi^2_\nu = 0.89 < 1.0$, $p = 0.64$, $\Delta\chi^2 = +12.78$; Thin-Seam Floor $\chi^2 = 14.94\text{--}15.38$) |

### 5. Global Statistical Verdict — 3 Scripts
*Non-overlapping multi-probe frequentist budget, CMB-blind Bayesian MCMC recovery, and full-covariance Thick/Thin-Seam rheological branch audit.*

| # | Script Name | Objective | Key Result (Manuscript v6.8) |
|---:|:---|:---|:---|
| 24 | `validate_global_stats.py` | Live non-overlapping multi-probe $\Delta\chi^2$ budget ($k = 0$, Sec. 9.11, Table 9) | Static Thick-Seam $\Delta\chi^2_{\text{net}} = +13.73$ ($N = 1678$ Gold+DR1 near-parity) [`+46.63` Table IV / `+42.45` `ALL_GCcomb` on $N = 1675$ DESI DR2] |
| 25 | `generate_Figure4_MCMC_validation.py` | CMB-blind Joint MCMC (`emcee`, $N = 1657$ SN + $31$ CC, $M_B$ marginalized, $252\tau$, Sec. 8.5, Fig. 4) | $H_0^{\text{local}} = 72.19^{+0.89}_{-0.88}\ \text{km/s/Mpc}$ ($1.61\sigma$ vs. $73.61$; $+0.13\sigma$ vs. Zener $72.31$); $\Omega_m^{\text{eff}} = 0.316^{+0.015}_{-0.014}$ ($0.45\sigma$ vs. $0.3226$; $0.31\sigma$ vs. Thin-Seam $0.3116$) |
| 26 | `ved_auto_download_and_verify.py` | Auto-downloading full-covariance DESI DR2 (`GCcomb_cov.txt`, $13\times 13$) & Pantheon+SH0ES (`STAT+SYS.cov`, $1701\times 1701$) Thick/Thin-Seam audit (Sec. 7.10.4, Table 5) | **Thin-Seam 2B Zener:** $H_0 = 66.33\text{--}66.46$, DR2 $\chi^2 = 9.18\text{--}9.82$ ($-20.3\text{ to }{-21.0}$), $S_{8,\text{WL}} = 0.790\text{--}0.793$; **Thin-Seam Pure Elastic ($w \equiv -1$):** $H_0 = 67.47$, DR2 $\chi^2 = 23.23$ ($-6.91$), $S_{8,\text{WL}} = 0.824$; **Thick-Seam Zener ($+\zeta_{\text{sat}}$):** $H_0 = 72.31$, DR2 $\chi^2 = 19.83$ ($-10.31$; $\approx 18.7$ convex-gated), $\chi^2_{1701} = 1751.63$ (`1751.55` unified grid), net $-20.15$ (`-18.65`) |

### 6. Coupled Boltzmann & Top-Down Cosserat Gauge / Higgs RG — 3 Scripts
*Linear Boltzmann CMB/ISW/perturbation hierarchy and 2-loop Multiple-Point 2HDM+DM renormalization-group verification.*

| # | Script Name | Objective | Key Result (Manuscript v6.8) |
|---:|:---|:---|:---|
| 27 | `audit_cmb_polarization_lensing_isw.py` | 4-stage conformal-Newtonian linear Boltzmann CMB $TT/EE$ ($\ell_{\max} = 10$, Peebles recombination), LSS/WL, tomographic ISW & $\mathcal{S}$-rescaled perturbation gate (Secs. 7.6.3, 7.7, 7.10.4–7.10.5, 9.12) | Verifies Routh–Hurwitz stability across $z = 58.84$ `float64` $\mathcal{S}(z)$ underflow; selects $\hat{c}_{s,\text{pol}}^2 = 1/3$ over supersonic $\hat{c}_{s,\text{pol}}^2 = 1$; benchmarks Thin-Seam 2B Zener ($S_{8,\text{WL}} = 0.7903$) and Pre-Recombination Unpinning ($H_0 = 69.62\text{--}71.70$, unlensed $D_{\ell_6}^{TT}/D_{\ell_6}^{TT,\text{Pl}} = 0.985\text{--}0.994$) against static thick-seam ($0.884$, $7.65\times$ $C_{20}^{\text{ISW}}$) |
| 28 | `ved_sec4_4_multiple_point_2hdm_higgs_rg.py` | Standalone Multiple-Point 2HDM+DM 3D-cone Higgs quartic tangency & 36-channel $S$-matrix unitarity (Secs. 4.2 & 4.4, Eqs. 45–49) | Pure-SM tangency $128.81\ \text{GeV} \to \eta_{A,B}+H_2$ gauge-only $126.51\ \text{GeV} \to$ cross-quartic $M_{H,\text{pole}} = 125.25\ \text{GeV}$ ($\mu_{\text{crit}} = 2.01 \times 10^{14}\ \text{GeV}$ at $Z_{6,7} = 0$; interior 3D-cone tangency across $\zeta_u \in [0.50, 0.75]$, $\max\vert\Lambda_{36\text{ch}}\vert \le 2.08\text{--}2.15 \ll 8\pi$) |
| 29 | `ved_sec4_cosserat_gauge_higgs_rg.py` | Consolidated $\mathrm{Spin}(16)$ Cosserat gauge splitting, 5-flavor Pinch-Technique EW matching, $Q_{\text{turn}}$ & 3D-cone Higgs/portal RG (Secs. 2.8 & 4.1–4.4, Table 1, Apps. B.4.2, I & J) | $107 + 1 + 3 = 111$ massive / $9$ massless vectors; $(\alpha_3^{-1}, \alpha_2^{-1}, \alpha_1^{-1})(M_P) = (52.48, 40.69, 28.04)$ [$(52.48, 40.70, 28.02)$ 2-dec.] $\implies \alpha_{\text{EM}}^{-1}(M_P) = 87.42 \to \alpha_{\text{IR}}^{-1} = 137.035999$; $Q_{\text{turn}}^{(Y)} \approx 0.288\,M_P$; $\vert\cos(\beta-\alpha)\vert \in [1.21, 1.81]\times 10^{-3} \le 2.2\times 10^{-3}$, BFIS $D > 0$ |

---

## 📊 Key Findings

Running `run_all_audits.py`, `ved_auto_download_and_verify.py`, `audit_cmb_polarization_lensing_isw.py`, and `src/audit_dm_xenon_vs_argon.py` reproduces the manuscript's core empirical conclusions:

> **Separating VED's deductive Tier I $M_4 \times E_{8,\text{int}}$ lattice-gauge-coframe architecture from its $k = 0$ Tier II constitutive closures insulates microphysical unification and TeV Dark Matter predictions while subjecting macroscopic vacuum rheology to sharp linear-regime falsification gates. While the $k = 0$ Static Thick-Seam Ceiling ($G_{\text{early}} = 1.2165\,G_0$) matches the 42-SN (37-host) SH0ES Cepheid calibration ($\Delta\chi^2_{\text{cal}} = -27.33$, $0.55\sigma$), low-$z$ RSD ($\Delta\chi^2 = -0.75$), and DES Y3/Y6 weak lensing ($S_{8,\text{WL}} \approx 0.773$ Bingham)—and reverses low-$z$ DESI DR2 tension under passive Zener relaxation ($\chi^2_{\text{DR2}} = 19.83$, $\Delta\chi^2_{\text{DR2}} = -10.31$, $H_0 = 72.31\ \text{km/s/Mpc}$)—the $\lambda_G = 1.103$ Planck PR4 $\dot{\kappa}(z_{*})/H(z_{*})$ recombination/damping shift, $0.4 < z < 0.8$ linear ISW bounds, and 2025–2026 Gaia globular-cluster ages rule out holding $\chi_g$ as a static plateau down to $z_{\text{trans}} = 0.641$. Multi-probe concordance directs Tier II rheology either to the $k = 0$ Hashin–Shtrikman Thin-Seam Floor ($\chi_g \equiv 0$, $H_0 \approx 66.3\text{--}67.6\ \text{km/s/Mpc}$, cutting DESI DR2 $\chi^2$ to $9.18\text{--}9.82$ at $S_{8,\text{WL}} \approx 0.790\text{--}0.793$ on Two-Branch Zener thawing, or $23.23$ and $S_{8,\text{WL}} \approx 0.824$ on pure elastic $w \equiv -1$) or to Pre-Recombination Radiation-Seam Unpinning ($H_0 \approx 69.6\text{--}71.7\ \text{km/s/Mpc}$).**

### Summary Scorecard
- **Tier II Cosmological Seam Bracket (Table 5 & Sec. 7.10.5):**
  - *Hashin–Shtrikman Thin-Seam Floor ($k = 0$, $\chi_g \equiv 0$):* Two-Branch Zener thawing ($w_{\text{DE}}(0) \in [-0.931, -0.922]$) gives $H_0 = 66.33\text{--}66.46\ \text{km/s/Mpc}$ ($66.89\text{--}66.97$ BBN-anchored), DESI DR2 `ALL_GCcomb` $\chi^2 = 9.18\text{--}9.82$ ($\Delta\chi^2 = -20.3\text{ to }{-21.0}$), CC31 $\chi^2 = 15.32\text{--}15.38$, $t_0 = 13.80\text{--}13.91\ \text{Gyr}$, and $S_{8,\text{WL}} \approx 0.790\text{--}0.793$ ($0.1\sigma\text{--}0.3\sigma$ vs. DES Y6; $0.5\sigma\text{--}1.2\sigma$ vs. KiDS-Legacy) with zero PR4 or ISW penalty; Pure Elastic $w \equiv -1$ gives $H_0 = 67.47\ \text{km/s/Mpc}$, $+0.79\sigma$ BBN $\text{D/H}$, CC31 $\chi^2 = 14.94$, DR2 $\chi^2 = 23.23$ ($\Delta\chi^2 = -6.91$), and $S_{8,\text{WL}} \approx 0.824$.
  - *Pre-Recombination Radiation-Seam Unpinning ($\hat{c}_{s,\text{pol}}^2 = 1/3$):* Integer $p = 3$ Plateau triple-junction exponent ($w_{\text{pol}}^{\text{eff}}(z) = 1 - \frac{2}{3}f_{\text{rad}}(z) < 1$) with Two-Branch Zener yields $H_0 = 69.62\ \text{km/s/Mpc}$ and $\chi^2_{\text{DR2,Table IV}} = 9.37$ at $\Omega_{m,0} = p_c$ ($k = 1$), or $H_0 = 70.21\text{--}70.76\ \text{km/s/Mpc}$ and $S_{8,\text{WL}} = 0.799\text{--}0.815$ across $\Omega_{m,0} \in [0.295, 0.303]$ ($k = 2$; $H_0 = 71.70$ at fractional $p \approx 2.61$).
  - *Static Thick-Seam Upper-Bound Ceiling ($k = 0$, $G_{\text{early}} = 1.2165\,G_0$):* Bingham creep ($w_{\text{eff}}(0) = -1.0358$, $H_0 = 73.61\ \text{km/s/Mpc}$, $S_{8,\text{WL}} \approx 0.773$) matches 42-SN (37-host) SH0ES calibration ($\Delta\chi^2_{\text{cal}} = -27.33$), Pantheon+ shape ($\Delta\chi^2_{1580} = +1.34$, $\vert\Delta\mu\vert \le 0.027\ \text{mag}$), 9-pt RSD ($\Delta\chi^2 = -0.75$; Gold-2017 $-4.01$), and high-$z$ DR2 QSO + $\mathrm{Ly}\alpha$ ($\chi^2 = 0.66$), while thick-seam Zener ($w_{\text{eff}}(0) = -0.8432$, $H_0 = 72.31\ \text{km/s/Mpc}$) lowers DR2 $\chi^2$ from $86.55$ to $19.83$ ($\approx 18.7$ convex-gated; net late-time $\Delta\chi^2 = -20.15$); both static plateau branches are excluded at $4\sigma\text{--}7\sigma$ by Planck PR4 and $0.4 < z < 0.8$ linear ISW.
- **Dark Matter Direct Detection & Portal Perturbativity:** $M_0 = 1002.4\ \text{GeV}$ ($[0.85, 1.30]\ \text{TeV}$, $\partial M_0/\partial v \equiv 0$) Dirac vacancy ($\delta = v^2/\Lambda_{\text{eff}} = 360.2\ \text{keV}$, $\sigma_n^0 = 7.43 \times 10^{-39}\ \text{cm}^2$) predicts $1.31\text{--}3.19$ annual-averaged convolved events ($1.23\text{--}3.04$ LZ-280d; $3.6\text{--}4.5\text{-month}$ winter ROI shutoff) in LUX-ZEPLIN's $[175, 270]\ \text{keV}$ ROI ($2.84\ \text{t}\cdot\text{yr}$), a $3.22\times\text{--}4.12\times$ raw $[270, 450]\ \text{keV}$ third-Helm-lobe sideband, outside-TPC decay ($\tau_\gamma \approx 0.28\ \text{s}$, $v\tau_\gamma \approx 138\ \text{km}$), `0.000000` events in Liquid Argon (`DarkSide-20k`), and Planck-perturbative $\mathrm{2HDM}+a$ anti-vacancy depletion ($y_5(2\ \text{TeV}) \in [0.38, 0.44]$, $\Gamma_{\text{DM}} \approx 10.8\text{--}13.2\ \text{GeV}$, $n_{\bar{\Psi}_1}/n_{\Psi_1} \ll 10^{-11}$, `IceCube` safe).
- **Gauge Unification, Multiple-Point Higgs & Nuclear Bag Percolation:** $\mathrm{Spin}(16)$ Cosserat UV couplings run causally to $\alpha_{\text{IR}}^{-1} = 137.035999$; 2-loop 2HDM+DM RGEs achieve interior 3D-cone tangency at $M_{H,\text{pole}} = 125.25\ \text{GeV}$; unmelted intra-grain Planck stiffness ($\mu_0 \approx 4.63 \times 10^{113}\ \text{Pa}$) separates cleanly from confining QCD valence-bag softening ($S_{\text{QCD}}(n_0) \approx 0.82\text{--}0.85$ EMC swelling; neutron-star bag percolation at $n_{\text{deconf}} \approx 5.28\text{--}6.74\,n_0$).
- **BBN, Local Gravity & Boost Invariance:** Post-BBN dielectric saturation ($G_{\text{BBN}} \equiv G_0$) preserves $Y_p = 0.2448\text{--}0.2451$ ($\le 0.07\sigma$), Deuterium, and standard-$G_0$ Pop II Spite-plateau diffusion; Eshelby–Gauss vacuole closure gives $\vert\gamma_{\text{PPN}} - 1\vert \lesssim 5.1 \times 10^{-33}$ (Cassini) and $\alpha_{\text{Yuk}}(< 38.6\ \mu\text{m}) \equiv 0$ (Eöt-Wash); 4D Hurwitz-$D_4$ 5-design covariance preserves lossless free cosmic-ray boosts ($dE/dx_{\text{vac}} \equiv 0$, consistent with April 2026 DAMPE rigidity scaling) below two-body Mandelstam thresholds ($\sqrt{\hat{s}} \ge 2.005\ \text{TeV}$, $\sqrt{\vert t\vert} \ge 14.0\ \text{TeV}$).

---

## 📁 Repository Structure

```text
run_all_audits.py                           # Master 29-script headless test-suite runner & MD/JSON report generator
ved_auto_download_and_verify.py             # Script #26: Auto-downloading full-covariance DESI DR2 & Pantheon+ audit
audit_cmb_polarization_lensing_isw.py       # Script #27: 4-stage linear Boltzmann CMB TT/EE, WL, ISW & perturbation gate
ved_sec4_4_multiple_point_2hdm_higgs_rg.py  # Script #28: Multiple-Point 2HDM+DM 3D-cone Higgs tangency & unitarity
ved_sec4_cosserat_gauge_higgs_rg.py         # Script #29: Spin(16) Cosserat gauge splitting, PT 5f EW & Higgs/portal RG
/src/                                       # Core validation scripts (#1–#29 resolved in /src/ or repository root)
/data/                                      # Cached datasets (Pantheon+SH0ES, DESI DR2 GCcomb, CMS Open Data; *.cov gitignored)
```

---

## 📝 Usage

To run the **fast 27-script automated verification sweep** (skipping the long 10,000-step `emcee` MCMC chain and 4-stage Boltzmann integrator; missing upstream `.cov` matrices are fetched automatically):

```bash
python run_all_audits.py --skip-mcmc --skip-boltzmann
```

To run the **complete 29-script strict audit** (treating any warning or missing figure asset as a non-zero exit failure) or a targeted subset by script ID:

```bash
python run_all_audits.py --strict
python run_all_audits.py --ids 5,6,26-29 --strict
```

To run **Script #26 — Auto-Downloading Full-Covariance DESI DR2 & Pantheon+SH0ES Thick/Thin-Seam Audit (Table 5)**:

```bash
python ved_auto_download_and_verify.py
python ved_auto_download_and_verify.py --mode convex
```

To run **Script #27 — 4-Stage Conformal-Newtonian Linear Boltzmann CMB, Lensing, ISW & $\mathcal{S}$-Rescaled Perturbation Audit**:

```bash
python src/audit_cmb_polarization_lensing_isw.py
```

To run **Scripts #28 & #29 — Top-Down $\mathrm{Spin}(16)$ Cosserat Gauge Splitting & Multiple-Point 2HDM+DM Higgs RG Audits**:

```bash
python src/ved_sec4_4_multiple_point_2hdm_higgs_rg.py
python src/ved_sec4_cosserat_gauge_higgs_rg.py
```

To run **Script #6 — Xenon vs. Liquid Argon Direct-Detection, Annual-Modulation, Sideband & $\mathrm{2HDM}+a$ Depletion Audit**:

```bash
python src/audit_dm_xenon_vs_argon.py
```

To run **Script #25 — CMB-Blind Joint MCMC** (Pantheon+SH0ES + 31 Cosmic Chronometers, $252\tau$):

```bash
python src/generate_Figure4_MCMC_validation.py
```

---

## 📜 Citation

If you use this repository, please cite:

```bibtex
@article{Bisht2026,
  title={Vacuum Elastodynamics: Geometric Unification and Confronting the Hubble and S8 Tensions via Lattice Viscosity},
  author={Bisht, Mayank},
  journal={Zenodo},
  year={2026},
  doi={10.5281/zenodo.17666785}
}
```

```
