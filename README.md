# Vacuum Elastodynamics: Verification & Validation Suite

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17666785.svg)](https://doi.org/10.5281/zenodo.17666785)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/mayankbisht2506-beep/VED_V2.git)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Repository for the paper:** *"Vacuum Elastodynamics: Geometric Unification and Confronting the Hubble and $S_8$ Tensions via Lattice Viscosity"* (`main_updated_v6_8-v13.tex`, **v6.8-v13**)

## 📂 Overview

This repository contains the complete **29-Script Verification & Validation Suite** for the Vacuum Elastodynamics (VED) framework (orchestrated headlessly via `run_all_audits.py`, with automatic upstream covariance fetching and 5-section rheological branch verification via `ved_auto_download_and_verify.py`). The suite stress-tests VED's **deductive Tier I $M_4 \times E_{8,\text{int}}$ lattice-gauge-coframe core** alongside its **falsifiable Tier II constitutive and rheological closures** across lattice field theory, top-down renormalization-group flow, nuclear quark-bag percolation, direct dark-matter detection, linear Boltzmann perturbations, and multi-probe observational cosmology.

### Resources

- 📄 **Scientific Paper (Zenodo):** [https://doi.org/10.5281/zenodo.17666785](https://doi.org/10.5281/zenodo.17666785)
- 💻 **Source Code:** [https://github.com/mayankbisht2506-beep/VED_V2](https://github.com/mayankbisht2506-beep/VED_V2)

Subject to the empirical scale anchors and disclosed auxiliary UV, post-BBN, and portal inputs cataloged in Section 1.2 of the manuscript, the suite verifies:

- **Tier I Lattice-Algebraic, Gauge-RG & Electroweak Core:**
  - *4D Hurwitz-$D_4$ 5-Design Boost Protection & $N = 3$ Chiral Families:* Venkov spherical 5-design isotropy under proper $W(F_4)^+ \subset SO(4)$ ($\xi_1 = \xi_2 \equiv 0$, $Z_0 \equiv Z_s$), inner symplectic $SU(4)_{\text{fam}} \to U(3)_{\text{fam}}$ domain-wall truncation ($\mathbf{4} \to \mathbf{3}_{-1/2} \oplus \mathbf{1}_{+3/2}$, bulk-gapping the 4th singlet and all $71$ Brillouin-zone doublers at $W/r_W \ge 4$ with $3.62 \times 10^{-39}\ \text{eV}$ mirror leakage at $L_s = 221$, paired with conjectured cobordism-motivated mirror-wall SMG), and $Ss(16) \subset E_8$ $107/13 \to 111/9$ Cosserat gauge breaking (preserving gauged $\mathbb{Z}_4^{B-L}$ pure-Dirac neutrinos, $0\nu\beta\beta \equiv 0$).
  - *Top-Down $\mathrm{Spin}(16)$ Gauge Splitting & Multiple-Point 2HDM+DM Criticality:* Three $\mathrm{Spin}(16)$-invariant condensate-plaquette couplings $(\beta_0, c_S, c_\Omega)$ match $(\alpha_3^{-1}, \alpha_2^{-1}, \alpha_1^{-1})(M_P) = (52.48, 40.70, 28.02)$ ($\alpha_{\text{EM}}^{-1}(M_P) \approx 87.42$; $(52.48, 39.96, 27.57)$ and $\alpha_{\text{EM}}^{-1}(M_P) \approx 85.93$ above benchmark $M_{\Phi_{\text{reh}}} \sim 10^{13}\ \text{GeV}$) causally down to $\alpha_{\text{IR}}^{-1} = 137.035999$ without sub-Planckian Landau poles, while TeV Dirac Dark Matter doublets ($\eta_{A,B}$) and Yukawa-aligned custodial 2HDM states ($M_\Phi \approx 2.14\text{--}2.26\ \text{TeV}$, benchmark $2.15\ \text{TeV}$) maintain 3D all-ray quartic positivity ($V_{\text{2HDM}}^{(4)}(\mu \le M_P) \ge 0$), BFIS global-minimum stability ($D > 0$), and 36-channel $S$-matrix unitarity ($\max\vert\Lambda_{36\text{ch}}\vert \le 2.12\text{--}2.17 \ll 8\pi$) at $M_{H,\text{pole}} = 125.25 \pm 0.17\ \text{GeV}$.
- **Asymmetric Dirac Dark Matter (Xenon vs. Inelastic Argon Binary Gate & Planck-Perturbative $\mathrm{2HDM}+a$ Portal):**
  - Worldline-framed 8-bridge BCC Dirac vacancy doublet ($\Psi_1, \Psi_2$; $Q_{\text{vac}} = +1$, $P_M = -1$) with symmetric-phase Cosserat mass $M_0 = Z_{\text{eff}}\,\mu_{\text{Coss}}^{(1)}\vert_{v=0} \in [0.85, 1.30]\ \text{TeV}$ (benchmark $1002.4\ \text{GeV}$, $\partial M_0/\partial v \equiv 0$), UV-analytic $t$-channel singlet-rotor ($\chi_S$) splitting $\delta = v^2/\Lambda_{\text{eff}} \in [360.2, 378.0]\ \text{keV}$ (benchmark $360.2\ \text{keV}$), and off-diagonal Dirac $Z^0$ neutron cross section $\sigma_n^0 = G_F^2\mu_n^2/(2\pi) \approx 7.43 \times 10^{-39}\ \text{cm}^2$ ($g_V = g_A \equiv 0$ tree-level elastic null).
  - Predicts **$1.31\text{--}3.19$ annual-averaged convolved events** ($1.30\text{--}3.19$, $< 0.3\%$ duty drift across LUX-ZEPLIN's 371-calendar-day, 220-live-day WS2024 run; $5.14\text{--}11.84$ at the static June peak; $3.6\text{--}4.5\text{-month}$ mean $^{131.3}\text{Xe}$ winter ROI shutoff) across LUX-ZEPLIN's $E_R \in [175, 270]\ \text{keV}$ ROI ($2.84\ \text{t}\cdot\text{yr}$, Gaia DR3 $v_{\text{esc}} \in [526.8, 530]\ \text{km/s}$; $1.15\text{--}2.97$ events up to $\delta = 378.0\ \text{keV}$ at $v_{\text{esc}} = 550\text{--}555\ \text{km/s}$), a testable **$3.22\times\text{--}4.12\times$ ($\ge 3\times$) raw third-Helm-lobe sideband** across $[270, 450]\ \text{keV}$, **`0.000000` tree-level inelastic events** in Liquid Argon (`DarkSide-20k`, $200\ \text{t}\cdot\text{yr}$, with the $\sigma_{\text{SI}}^{1\text{-loop}} \approx 2 \times 10^{-49}\ \text{cm}^2$ electroweak box floor contributing $\lesssim 0.2$ raw elastic events in $[30, 200]\ \text{keV}_{\text{nr}}$ [$\lesssim 0.4$ all-energy], well below the coherent neutrino fog), and Planck-perturbative $\mathrm{2HDM}+a$ symmetric pair depletion ($y_5(2\ \text{TeV}) \in [0.38, 0.44]$, $\tilde{\lambda}_a(2\ \text{TeV}) \in [0.133, 0.179]$, $\Gamma(a \to \text{DM}\,\overline{\text{DM}}) \approx 10.8\text{--}13.2\ \text{GeV}$, $\langle\sigma_{\text{eff}} v\rangle \approx 0.50\text{--}0.85 \times 10^{-24}\ \text{cm}^3\ \text{s}^{-1}$ [$11.5\text{--}19.5\times$ thermal] under full two-pole $a\text{--}A$ interference at running $y_t(2\ \text{TeV})$ [$0.61\text{--}0.96 \times 10^{-24}$ single-pole; up to $1.04 \times 10^{-24}$ at pole $y_t$], `IceCube` solar-capture safe).
- **Tier II Cosmological Homogenization Bracket ($k = 0$ Static Endpoints & $k = 1, 2$ Pre-Recombination Unpinning Diagnostic):**
  - *Hashin--Shtrikman Thin-Seam Floor ($k = 0$, $\chi_g \equiv 0$, $G_{\text{cosmo}} \equiv G_0$, $\Omega_{m,0} = p_c = 0.3116$):* Avoids the $\lambda_G = 1.103$ Planck PR4 recombination-damping ($\lambda_G \equiv 1$, preserving $1\sigma$ Planck $\Lambda\text{CDM}$ acoustics on Pure Elastic $w \equiv -1$ while gating Two-Branch Zener's lower $\omega_m = 0.1371\text{--}0.1376$ on a dedicated `CLASS`/`CAMB` PR4 likelihood), $0.4 < z < 0.8$ linear ISW ($A_{\text{ISW}} \approx 1.10\text{--}1.14\times$ on Two-Branch Zener; $1.01\times$ on pure elastic $w \equiv -1$), and Gaia globular-cluster chronometry ($t_0 \approx 13.80\text{--}13.91\ \text{Gyr}$, $< 0.4\sigma$) exclusions, while matching 13-bin DESI DR2 `ALL_GCcomb` BAO ($\chi^2 = 9.18\text{--}9.82$, $\Delta\chi^2_{\text{DR2}} = -20.32\text{ to }{-20.96}$ vs. Planck's $30.14$; Table IV $\chi^2 = 9.49\text{--}10.17$ vs. $32.02$), $M_B$-marginalized Pantheon+ Hubble-flow shape ($\Delta\chi^2_{1580} = -1.30\text{ to }{-1.16}$ FD [$-1.29\text{ to }{-1.15}$ $(1+z)^4$ grid], outperforming floated-$\Omega_m$ $\Lambda\text{CDM}$ by $\Delta\text{AIC}_{\text{opt}} = -2.39\text{ to }{-2.25}$; 5-probe $\Delta\chi^2_{\text{net}} = \Delta\text{AIC}_{\text{Planck}} = -12.11\text{ to }{-10.87}$; $-7.83$ on pure elastic $w \equiv -1$), and Stage-III weak lensing ($S_{8,\text{WL}} \approx 0.791\text{--}0.793$ on Two-Branch Zener, within $0.2\sigma\text{--}0.3\sigma$ of DES Year 6 and $0.6\sigma\text{--}1.1\sigma$ of KiDS-Legacy; $0.824$ on pure elastic $w \equiv -1$ with $+0.79\sigma$ BBN $\text{D/H}$), at $H_0 \approx 66.3\text{--}67.6\ \text{km s}^{-1}\ \text{Mpc}^{-1}$ ($5.36\sigma\text{--}6.45\sigma$ SH0ES).
  - *Static Thick-Seam Upper-Bound Ceiling ($k = 0$, $G_{\text{early}} \approx 1.2165\,G_0$ below $z_c$, $\Delta\Omega = 0.0523$):* Matches the 42-SN (37-host) SH0ES Cepheid calibration ($H_{\text{fast}} \approx 75.61 \to H_0 \approx 73.61\ \text{km s}^{-1}\ \text{Mpc}^{-1}$, $\Delta\chi^2_{\text{cal}} = -27.33$, $0.50\sigma$ in $\mu$, $0.55\sigma$ vs. SH0ES $H_0$; CMB-blind Joint MCMC $H_0^{\text{local}} = 72.19^{+0.89}_{-0.88}$), low-$z$ RSD ($\Delta\chi^2 = -0.75$), DES Y3/Y6 weak lensing ($S_{8,\text{WL}} \approx 0.773$, range `0.765–0.776`), and high-$z$ DESI DR2 QSO + $\mathrm{Ly}\alpha$ ($\chi^2 = 0.66$), with passive Zener relaxation ($w_{\text{eff}}(0) = -0.8432$, $H_0 \approx 72.31$) reversing low-$z$ DESI DR2 tension from $\Delta\chi^2_{\text{DR2}} = +56.41$ (`+60.59` Table IV) to $-10.31$ ($\chi^2 = 19.83$, net $-20.15$; $18.42$ convex-gated, $19.62$ Table IV) against $S_{8,\text{WL}} \approx 0.742\text{--}0.751$. Confronting both static thick-seam branches against Planck PR4 ($\lambda_G = 1.103$, net $\delta[\dot{\kappa}(z_{*})/H(z_{*})] \approx -4.0\%$ to $-5.0\%$), unscreened $0.4 < z < 0.8$ linear ISW ($A_{\text{ISW}} \approx 3.3\text{--}4.2\times$), and 2025--2026 Gaia globular-cluster ages ($12.49\ \text{Gyr}$ vs. $13.57\text{--}13.81\ \text{Gyr}$, $3.9\sigma\text{--}4.0\sigma$) rules out holding $\chi_g$ static through recombination and down to $z_{\text{trans}} = 0.641$.
  - *Pre-Recombination Radiation-Seam Unpinning Diagnostic ($\hat{c}_{s,\text{pol}}^2 = 1/3$, $k = 1, 2$, Sec. 7.10.5 & Table 5 Part II):* Reconciles Planck PR4 (net $\delta[\dot{\kappa}/H]_{z_*} = -0.64\%$ to $-1.92\%$), 13-bin DESI DR2 `ALL_GCcomb` BAO ($\chi^2_{\text{DR2}} = 9.08\text{--}19.75$; Table IV $9.37\text{--}21.38$), Pantheon+ Hubble-flow shape ($\Delta\chi^2_{1580} = -1.44\text{ to }{-1.14}$), tomographic ISW ($1.14\text{--}1.16\times$), Gaia globular-cluster ages ($t_0 = 13.13\text{--}13.26\ \text{Gyr}$, $1.2\sigma\text{--}2.0\sigma$; $1.15\sigma\text{--}1.68\sigma$ at $13.24\text{--}13.26\ \text{Gyr}$ on integer $p = 3$), BBN Deuterium ($10^5\ \text{D/H} = 2.50\text{--}2.53$, $-0.4\sigma\text{ to }0.0\sigma$), and weak lensing ($S_{8,\text{WL}} \approx 0.799\text{--}0.835$) across $H_0 \approx 69.6\text{--}71.7\ \text{km s}^{-1}\ \text{Mpc}^{-1}$ ($1.1\sigma\text{--}3.1\sigma$ vs. Rung-3 thawing SH0ES [$1.3\sigma\text{--}3.3\sigma$ linear]; reaching 5-probe $\Delta\chi^2_{\text{net}} = -39.27\text{ to }{-39.22}$ [$\Delta\text{AIC} = -37.27\text{ to }{-37.22}$] at $k = 1$, $\Omega_{m,0} = p_c$, $H_0 = 69.62\text{--}69.70$ and $\Delta\chi^2_{\text{net}} = -42.00\text{ to }{-33.50}$ [$\Delta\text{AIC} = -38.00\text{ to }{-29.50}$] at $k = 2$, $\Omega_{m,0} \in [0.295, 0.303]$, $H_0 = 70.21\text{--}70.86\ \text{km s}^{-1}\ \text{Mpc}^{-1}$ on the integer 3-grain Plateau triple-junction $p = 3$ Two-Branch Zener closure $[r_{\text{I}} = 1, r_0 = 1]$ with $r_d = 142.22\text{--}143.05\ \text{Mpc}$ and $f_b = 0.1484\text{--}0.1520 \le \zeta_{\text{sat}}$).

---

## 🛠️ Requirements

All 29 validation scripts use pure-NumPy dataset parsers (no `pandas` dependency). Install core numerical/plotting libraries plus optional MCMC (`emcee`, `corner`) and CERN ROOT (`uproot`, `awkward`) readers using:

```bash
pip install numpy scipy matplotlib requests emcee corner tqdm uproot awkward
```

*(Note: Script #25 includes a built-in vectorized Goodman--Weare affine-invariant ensemble fallback and pure-Matplotlib corner renderer when `emcee`/`corner` are absent, and Script #10 falls back cleanly when `Zmumu.root` or `uproot` is absent.)*

---

## 🧪 29-Script Validation Catalog

*`run_all_audits.py` automatically resolves both the primary repository script names listed below and their canonical `ved_sec...` module aliases in `/src/` or the repository root.*

### 1. Core Resolution ($H_0$ & $S_8$ Benchmarks) — 4 Scripts
*Verifying the $k = 0$ Direct-Sum expansion kinematics, Stage-III weak-lensing clustering, and Pantheon+SH0ES calibration.*

| # | Script Name | Objective | Key Result (Manuscript v6.8-v13) |
|---:|:---|:---|:---|
| 01 | `Gravity_Boost.py` | Direct-Sum $H_0$ shift via Epoch I gravitational permittivity (Secs. 7.2 & 8.3.1, Eqs. 68--79, 105) | Static Thick-Seam ceiling $H_{\text{fast}} \approx 75.61 \to H_0 \approx 73.61\ \text{km/s/Mpc}$ ($G_{\text{early}} \approx 1.2165\,G_0$) |
| 02 | `S8_KiDS_DES.py` | Weak-lensing $S_8$ & RSD audit via pure quadratic drag $1 + \eta_{\text{macro}}^2$ (Secs. 7.6--7.7, Tabs. 3, 5, 9 & 10, Eqs. 89--90, 93--95) | Thick-Seam $S_{8,\text{WL}} \approx 0.773$ (`0.765–0.776`, $\sigma_8 \approx 0.815$; $1.33\sigma$ DES Y6, $1.43\sigma\text{--}2.00\sigma$ KiDS-Legacy; 9-pt RSD $\Delta\chi^2 = -0.75$); Thin-Seam 2B Zener $0.791\text{--}0.793$; Pre-Rec $0.799\text{--}0.835$ |
| 03 | `generate_Figure3a_tension.py` | Pantheon+ Test II: $k = 0$ 42-SN (37-host) Cepheid calibration audit (Sec. 8.3.4, Fig. 3 Top, Tabs. 5, 8--9) | $\Delta\chi^2_{\text{cal}} = -27.33$ ($5.25\sigma \to 0.50\sigma$ in $\mu$, $0.55\sigma$ vs. SH0ES $H_0$; full $N = 1701$ $\Delta\chi^2 = -2562.75$) |
| 04 | `validate_vacuum_tension_resolution.py` | Pantheon+ Test I: Raw $N = 1701$ Cholesky covariance stress test (Sec. 8.3.3, Table 8) | $\Delta\chi^2_{\text{stress}} = -2565.05$ ($\chi^2 = 4327.48 \to 1762.44$, optimizer $H_0 = 73.42\ \text{km/s/Mpc}$) |

### 2. Microphysics, Dark Sector & Fundamental Constants — 6 Scripts
*Verifying $N = 3$ domain-wall truncation, 71-doubler lifting, aligned-2HDM $(g - 2)$, nuclear quark-bag percolation, Asymmetric Dirac Dark Matter, BBN light elements, and collider controls.*

| # | Script Name | Objective | Key Result (Manuscript v6.8-v13) |
|---:|:---|:---|:---|
| 05 | `generate_Figure1_lattice_simulation.py` | Inner-$U(3)_{\text{fam}}$ $N = 3$ domain-wall truncation, 71 Hurwitz-$D_4$ doublers, Frenkel capacity, 2HDM $(g - 2)$ & NS quark-bag percolation (Secs. 5.1--5.3, 6.4, 8.8.3, 9.2 & 9.5, Table 2, Fig. 1, Eqs. 45--47, 49, 112, 115) | $N = 3$ chiral families ($W_{\text{doub}}/r_W \ge 4$, $L_s = 221$ leak $3.62 \times 10^{-39}\ \text{eV}$); $\zeta_{\text{sat}} = 0.15683$ ($98.54\%$); Type-I $\vert\Delta a_\mu\vert \lesssim 1.35 \times 10^{-12}$ (Type-II $\lesssim 2.4 \times 10^{-12}$; gen. $\lesssim (1\text{--}3) \times 10^{-11}$); EMC swelling $+4.2\%\text{--}5.1\%$; NS bag percolation $5.28\text{--}6.74\,n_0$ ($5.67\,n_0$ / $5.62\,n_0$) |
| 06 | `audit_dm_xenon_vs_argon.py` | Asymmetric Dirac vacancy ($M_0 = 1002.4\ \text{GeV}$, $\delta = v^2/\Lambda_{\text{eff}} = 360.2\ \text{keV}$, $\sigma_n^0 = 7.43 \times 10^{-39}\ \text{cm}^2$): LZ ROI, annual modulation, sideband, inelastic Argon null & $\mathrm{2HDM}+a$ depletion (Secs. 2.3.3, 4.4, 6.6, 6.7.4 & 10.3, Eqs. 11, 43--44, 52--53, 55--59) | Xe ROI $[175, 270]\ \text{keV}$: $1.31\text{--}3.19$ annual-avg events ($1.30\text{--}3.19$ WS2024-220d [$< 0.3\%$ drift], $5.14\text{--}11.84$ June peak, $3.6\text{--}4.5\ \text{mo}$ winter shutoff, $3.22\times\text{--}4.12\times$ raw $[270, 450]\ \text{keV}$ sideband); $^{40}\text{Ar}$: $0.000000$ inelastic events ($200\ \text{t}\cdot\text{yr}$; 1-loop SI elastic floor $\lesssim 0.2$ in $[30, 200]\ \text{keV}_{\text{nr}}$, $\lesssim 0.4$ all-$E_R$); Planck-perturbative $\mathrm{2HDM}+a$ ($y_5 = 0.42 \to y_5(M_P) = 0.429$, $\Gamma_{\text{DM}} = 10.8\text{--}13.2\ \text{GeV}$, $11.5\text{--}19.5\times$ thermal under full $a\text{--}A$ interference [$14\text{--}24\times$ single-pole / pole $y_t$]) & Solar $\langle\sigma v\rangle = 0$ |
| 07 | `validate_lithium_solution.py` | Post-BBN dielectric saturation ($G_{\text{BBN}} \equiv G_0$) + $G_{\text{local}} \equiv G_0$ Pop II diffusion/mixing compatibility (Sec. 7.11.2, Table 6) | BBN $\text{Li/H} \approx 4.4\text{--}4.9 \times 10^{-10}$ compatible w/ Pop II turnoff depletion ($(1.58 \pm 0.28) \times 10^{-10}$ Spite plateau; Korn et al. NGC 6397 $A(\text{Li})_0 = 2.54 \pm 0.10\ \text{dex}$) |
| 08 | `validate_deuterium_robust.py` | Post-bottleneck LUNA/PArthENoPE Gamow Deuterium burn kinetics (Sec. 7.11.1, Table 6) | Thick-Seam $10^5\ \text{D/H} = 2.442$ ($-1.70\sigma$ at $\omega_b = 0.02287$; $+0.79\sigma$ [$2.565$] on Thin-Seam Pure Elastic $w \equiv -1$; $2.50\text{--}2.53$ [$-0.4\sigma\text{ to }0.0\sigma$] on Pre-Rec) |
| 09 | `validate_BBN_stability.py` | Weinberg--Coulomb $n \leftrightarrow p$ freeze-out & post-BBN dielectric saturation NEC check (Sec. 7.11.1, Eqs. 99--101, Table 6) | $Y_p = 0.2451$ ($\le 0.07\sigma$ vs. $0.245 \pm 0.003$; $G_{\text{BBN}}(z \ge 10^8)/G_0 = 1.0000$, $w_{\text{pol}} \in (-1, +1/3]$) |
| 10 | `generate_Figure5_validate_vacuum_fracture.py` | Sub-TeV CMS Open Data ($N = 2304$) & Run-2 ATLAS Drell--Yan continuum controls (Secs. 6.6 & 8.8.1--8.8.4, Eqs. 52, 111--112) | Smooth $\gamma^{*}/Z^0$ continuum across CMS sub-TeV & Run-2 ATLAS ($\sqrt{\hat{s}} \lesssim 4\text{--}5\ \text{TeV}$); neutral vacancy pair thresholds ($\Psi_1\bar{\Psi}_2 + \text{h.c.}$ & $W^+W^-$-fused $\Psi_1\bar{\Psi}_1$) at $\sqrt{\hat{s}} \ge 2 M_0 \approx 2.005\ \text{TeV}$ (`[1.70, 2.60] TeV`) and 14-defect Wigner--Seitz shell at $\sqrt{\hat{s}}_{\text{crit}} = 14 M_0 \approx 14.0\ \text{TeV}$ (`[11.9, 18.2] TeV`; $90^\circ$ $p_T \ge 14.0\ \text{TeV}$ at $\sqrt{s} > \sqrt{\hat{s}} \ge 28.0\ \text{TeV}$) |

### 3. Consistency & Safety Mechanisms — 8 Scripts
*Testing CMB damping/acoustic locks, Solar System and sub-millimeter fifth-force screening, cosmographic jerk, chronometry, and ISW bounds.*

| # | Script Name | Objective | Key Result (Manuscript v6.8-v13) |
|---:|:---|:---|:---|
| 11 | `verify_CMB_geometric_scaling.py` | Constant-mass ($m_e = \text{const}$) Kaiser Silk damping, tilt $n_s$, & PR4 $\dot{\kappa}/H$ gate (Sec. 7.6.3, Eq. 92) | $\ell_D^{\text{VED}}/\ell_D^{\text{Pl}} = 0.9522$ ($0.9602$ Kaiser), $A_{\text{lens}}^{\phi\phi} \approx 1.00$ ($1.05$ at $L = 800$); isolates net $-4.0\%$ $\dot{\kappa}(z_{*})/H(z_{*})$ PR4 gate on static thick-seam |
| 12 | `hyperuniform_screening_check.py` | Eshelby--Gauss turnaround vacuole closure & Cassini / Eöt-Wash bounds (Sec. 8.1.1, Eqs. 102--104, App. G) | $\vert\gamma_{\text{PPN}} - 1\vert \lesssim 5.1 \times 10^{-33} \ll 2.3 \times 10^{-5}$ ($B_{\text{jam}}^{\text{vac}} \ge 7.2\text{--}8.82 \times 10^{-12}\ \text{Pa}$; $7.3\text{--}8.82 \times 10^{-12}$ BBN-anchored); $\alpha_{\text{Yuk}}(< 38.6\ \mu\text{m}) \equiv 0$ |
| 13 | `validate_CMB_invariance.py` | Simultaneous massive-$\nu$ Direct-Sum CMB acoustic angle quadrature (Secs. 7.2.2 & 7.10, Eqs. 72--73, 97--98) | $\Delta\theta_{*}/\theta_{\text{Planck}} = 0.000\%$ ($r_s = 129.92\ \text{Mpc}$, $r_d = 132.30\ \text{Mpc}$, $\chi_{*} = 12,479.4\ \text{Mpc}$ on static thick-seam; $r_d = 141.6\text{--}143.1\ \text{Mpc}$ Pre-Rec; $147.6\text{--}149.3\ \text{Mpc}$ Thin-Seam) |
| 14 | `validate_jerk_stability.py` | $C^\infty$-smooth third-derivative cosmographic jerk & deceleration stability (Secs. 7.2.2, 7.2.4 & 8.7, Eqs. 81--82, 105) | Bounded $j(z) \in [-0.002, 2.01]$ across $0 \le z \le 2$; $j_0 \approx 1.115$, $q_0 = -0.5522$, $z_{q=0} = 0.526$ ($j_0 \in [0.795, 0.818]$ Thin-Seam 2B Zener) |
| 15 | `Universe_age.py` | Direct-Sum Tier II cosmic ages, $G_{\text{local}} \equiv G_0$ globular-cluster clocks & Big Flip quadrature (Secs. 3.2.3, 7.2.2, 9.8 & 9.10, Eqs. 25--29, 50, 105) | Thick-Seam $t_0 = 12.49\ \text{Gyr}$ ($t_{\text{jam}} = 6.85\ \text{Gyr}$, $\Delta t = 5.64\ \text{Gyr}$; $1.63\sigma\text{--}1.95\sigma$ vs. Valcin 2020, $3.9\sigma\text{--}4.0\sigma$ vs. Gaia 2025/2026); Pre-Rec $t_0 = 13.13\text{--}13.26\ \text{Gyr}$ ($1.2\sigma\text{--}2.0\sigma$; $1.15\sigma\text{--}1.68\sigma$ on $p = 3$); Thin-Seam $t_0 = 13.80\text{--}13.91\ \text{Gyr}$ ($< 0.4\sigma$, eternal de Sitter) |
| 16 | `validate_ISW_stability.py` | Multi-scale Weyl potential decay: Low-$z$ galaxies, $0.4 < z < 0.8$ tomographic linear ISW & supervoids (Sec. 9.12, Eqs. 93, 95, 105) | Low-$z$ $A_{\text{ISW}} \approx 0.96$ ($1.30$ single-mode) & void stack $1.8\text{--}2.7\times$, while $0.4 < z < 0.8$ linear ISW ($3.3\text{--}4.2\times$) disfavors static thick-seam in favor of Thin-Seam ($1.01\text{--}1.14\times$) & Pre-Rec ($1.14\text{--}1.16\times$) |
| 17 | `generate_Figure3b_validate_shape.py` | Pantheon+ Test III: $M_B$-marginalized non-calibrator Hubble-flow shape ($N = 1580$, $k = 0$ Dual-Seam bracket; Secs. 7.10.4 & 8.3.5, Eq. 108, Fig. 3 Bot, Tables 5, 8 & 9) | **Thin-Seam 2B Zener:** $\Delta\chi^2_{\text{Planck}} = -1.29\text{ to }{-1.15}$ ($\Delta\chi^2_{\text{opt}} = -0.39\text{ to }{-0.25}$, $\Delta\text{AIC}_{\text{opt}} = -2.39\text{ to }{-2.25}$, $\vert\Delta\mu\vert \le 0.016\ \text{mag}$; $-1.30\text{ to }{-1.16}$ FD); **Static Thick-Seam:** $+1.34$ vs. Planck ($+2.25$ vs. Best-Fit $\Lambda$CDM, $\Delta\text{AIC}_{\text{opt}} = +0.25$, $\vert\Delta\mu\vert \le 0.027\ \text{mag}$) |
| 18 | `hubble_transition_model.py` | Continuous Direct-Sum percolation braking across $z_{\text{trans}} = 0.641 \pm 0.082$ (Secs. 7.2 & 8.3.1, Eqs. 105--107) | Smooth $C^\infty$ transition ($E_{\text{VED}}^2(0) \equiv 1.000000$, $\Omega_{m,0}^{\text{eff}} = 0.3226$, $\Delta\Omega_{\text{lat}} = +0.0838$) |

### 4. Observational Probes (BAO, Growth, High-$z$ Halos, Chronometers) — 5 Scripts
*Cross-validating against spectroscopic BAO, RSD growth rates, high-redshift JWST halo counts, and passive galaxy chronometers.*

| # | Script Name | Objective | Key Result (Manuscript v6.8-v13) |
|---:|:---|:---|:---|
| 19 | `validate_Pk_screening.py` | Constant-mass equality angular multipole ($\ell_{\text{eq}}$) & 3D $P(k)$ turnover (Sec. 7.6.2, Eq. 91) | $1 + z_{\text{eq}} \approx 3485$ ($z_{\text{eq}} \approx 3484$); $\ell_{\text{eq}}^{\text{VED}} \simeq \ell_{\text{eq}}^{\text{Pl}}$; $k_{\text{eq}}^{\text{VED}}/h_{\text{local}} \approx 1.034\times$ Planck |
| 20 | `validate_BAO_ladder.py` | Cross-epoch BAO ($r_d = 132.30\ \text{Mpc}$): 16-pt Gold+DR1 & 13-bin DESI DR2 Table IV (Sec. 7.10.3, Tables 4 & 9) | Gold+DR1 $\chi^2_{\text{diag}} = 37.31$, $\Delta\chi^2_{\text{corr}} = +27.69$; DESI DR2 Table IV $\Delta\chi^2 = +60.59$ (`+56.41` `ALL_GCcomb`; QSO $\chi^2 = 0.00$, $\mathrm{Ly}\alpha$ $\chi^2 = 0.66$) |
| 21 | `validate_growth_numerical.py` | Environmental linear vs. collapsing-halo infall growth ($f\sigma_8$, Secs. 7.6.1 & 7.7, Eqs. 89, 93, 95) | 9-pt RSD $\Delta\chi^2 = -0.75$ ($-4.01$ on 18-pt Gold-2017); $f_{\text{lin}}(0) = 0.490$, $f_{\text{infall}}(0) = 0.505$, $f\sigma_8(0.067) = 0.419$ |
| 22 | `validate_JWST_growth.py` | JWST $z \ge 10$ halo assembly on $\Delta n_s = +0.024$ branches (Sec. 9.10.1, Eq. 122) | $+5.3\%$ $\sigma(10^{11}\ M_\odot)$ boost $\implies 2.2\text{--}2.7\times$ Gaussian tail ($1.7\text{--}1.9\times$ ellipsoidal Sheth--Tormen, $G_{\text{local}} \equiv G_0$) |
| 23 | `cosmic_chronometers_test.py` | Out-of-sample Cosmic Chronometers consistency ($N = 31$, $k = 0$, $G_{\text{local}} \equiv G_0$, Sec. 8.2, Table 7) | Static Thick-Seam $\chi^2 = 27.67$ ($\chi^2_\nu = 0.89 < 1.0$, $p = 0.64$, $\Delta\chi^2 = +12.78$; Thin-Seam Floor $\chi^2 = 14.94\text{--}15.38$) |

### 5. Global Statistical Verdict — 3 Scripts
*Non-overlapping multi-probe frequentist budget, CMB-blind Bayesian MCMC recovery, and full-covariance Thick/Thin-Seam & Pre-Recombination ($p = 3$) rheological branch audit.*

| # | Script Name | Objective | Key Result (Manuscript v6.8-v13) |
|---:|:---|:---|:---|
| 24 | `validate_global_stats.py` | Live non-overlapping Dual-Seam multi-probe $\Delta\chi^2$ budget ($k = 0$, Sec. 9.11, Table 9) | **Thin-Seam 2B Zener ($N = 1675$ DR2):** $-22.38\text{ to }{-22.09}$ non-SH0ES, **$-12.11\text{ to }{-10.87}$** 5-probe global net ($\Delta\text{AIC}_{\text{Planck}} \equiv \Delta\chi^2_{\text{net}}$; $-7.83$ Pure Elastic); **Static Thick-Seam:** $+13.73$ (`+13.78` live) Gold+DR1 ($N = 1678$), $+46.63$ DR2 Table IV (`+42.45` `ALL_GCcomb`) |
| 25 | `generate_Figure4_MCMC_validation.py` | CMB-blind Joint MCMC (`emcee`, $N = 1657$ SN + $31$ CC, $M_B$ marginalized, $\sim 252\tau$, Sec. 8.5, Fig. 4) | $H_0^{\text{local}} = 72.19^{+0.89}_{-0.88}\ \text{km/s/Mpc}$ ($1.61\sigma$ vs. $73.61$; $+0.13\sigma$ vs. Zener $72.31$); $\Omega_m^{\text{eff}} = 0.316^{+0.015}_{-0.014}$ ($0.45\sigma$ vs. $0.3226$; $0.31\sigma$ vs. Thin-Seam $0.3116$) |
| 26 | `ved_auto_download_and_verify.py` | Auto-downloading full-covariance DESI DR2 (`GCcomb_cov.txt`, $13\times 13$) & Pantheon+SH0ES (`STAT+SYS.cov`, $1701\times 1701$) Thick/Thin-Seam ($k = 0$) & Pre-Rec $p = 3$ ($k = 1, 2$) audit (Secs. 3.2.2, 7.10.4--7.10.5, 9.11 & 10.1--10.3, Tabs. 5, 9 & 10) | **Thin-Seam 2B Zener ($k = 0$):** $H_0 = 66.33\text{--}66.46$, DR2 $\chi^2 = 9.18\text{--}9.82$ ($-20.32\text{ to }{-20.96}$; Table IV $9.49\text{--}10.17$), Pan+ $\Delta\chi^2_{1580} = -1.30\text{ to }{-1.16}$ (`4883–4965`), $S_{8,\text{WL}} = 0.791\text{--}0.793$, net $-12.11\text{ to }{-10.87}$ (`-11.87 to -10.63` unified; `-17.62` at $k = 1$ BBN); **Thin-Seam Pure Elastic ($w \equiv -1$, $k = 0$):** $H_0 = 67.47$, DR2 $\chi^2 = 23.23$ ($-6.91$; Table IV $24.92$), Pan+ $+0.44$ (`4263.39`), $S_{8,\text{WL}} = 0.824$, net $-7.83$ (`-7.60` unified); **Pre-Rec $p = 3$ 2B Zener ($k = 1, 2$):** $H_0 = 69.62\text{--}70.86$, $r_d = 142.22\text{--}143.05\ \text{Mpc}$, DR2 $\chi^2 = 9.08\text{--}9.62$ ($k = 1$) & $9.83\text{--}19.75$ ($k = 2$), Pan+ $-1.44\text{ to }{-1.14}$ (`2119–2528`), $S_{8,\text{WL}} = 0.799\text{--}0.835$, net $-39.27\text{ to }{-39.22}$ ($\Delta\text{AIC} = -37.3\text{ to }{-37.2}$) at $k = 1$ & $-42.00\text{ to }{-33.50}$ ($\Delta\text{AIC} = -38.0\text{ to }{-29.5}$) at $k = 2$; **Thick-Seam Zener ($+\zeta_{\text{sat}}$, $k = 0$):** $H_0 = 72.31$, DR2 $\chi^2 = 19.83$ ($-10.31$; $18.42$ convex-gated), $\chi^2_{1701} = 1751.63$, net $-20.15$ (`-19.24` convex) |

### 6. Coupled Boltzmann & Top-Down Cosserat Gauge / Higgs RG — 3 Scripts
*Linear Boltzmann CMB/ISW/perturbation hierarchy and 2-loop Multiple-Point 2HDM+DM renormalization-group verification.*

| # | Script Name | Objective | Key Result (Manuscript v6.8-v13) |
|---:|:---|:---|:---|
| 27 | `audit_cmb_polarization_lensing_isw.py` | 4-stage conformal-Newtonian linear Boltzmann CMB $TT/EE$ ($\ell_{\max} = 10$, Peebles recombination), LSS/WL, tomographic ISW & $\mathcal{S}$-rescaled perturbation gate (Secs. 7.6.3, 7.7, 7.10.4--7.10.5, 9.12) | Verifies Routh--Hurwitz stability across $z = 58.84$ `float64` $\mathcal{S}(z)$ underflow; selects $\hat{c}_{s,\text{pol}}^2 = 1/3$ over supersonic $\hat{c}_{s,\text{pol}}^2 = 1$; benchmarks Thin-Seam 2B Zener ($S_{8,\text{WL}} = 0.7903$) and Pre-Recombination Unpinning ($H_0 = 69.62\text{--}71.70$, unlensed $D_{\ell_6}^{TT}/D_{\ell_6}^{TT,\text{Pl}} = 0.985\text{--}0.994$) against static thick-seam ($0.884$, $7.65\times$ $C_{20}^{\text{ISW}}$) |
| 28 | `ved_sec4_4_multiple_point_2hdm_higgs_rg.py` | Standalone Multiple-Point 2HDM+DM 3D-cone Higgs quartic tangency & 36-channel $S$-matrix unitarity (Secs. 4.2 & 4.4, Eqs. 40--44) | Pure-SM tangency $128.73\ \text{GeV}$ ($\approx 128.7\ \text{GeV}$) $\to \eta_{A,B}+H_2$ gauge-only $126.45\ \text{GeV}$ ($\eta_{A,B}$ alone: $126.69\ \text{GeV}$) $\to$ cross-quartic $M_{H,\text{pole}} = 125.25\ \text{GeV}$ ($\mu_{\text{crit}} = 2.16 \times 10^{14}\ \text{GeV}$, $\lambda_H(M_P) = +0.0045 > 0$ at custodial $(0.0877, -0.035, -0.035)$, $Z_{6,7} = 0$; interior 3D-cone tangency across $\zeta_u \in [0.50, 0.75]$ with $\mu_{\text{crit}} \in [2.4 \times 10^{15}, 7.5 \times 10^{18}]\ \text{GeV}$ [sub-$\Delta_{\text{PV}}$ on $[0.50, 0.72]$], BFIS $D > 0$, $\max\vert\Lambda_{36\text{ch}}\vert \le 2.12\text{--}2.17 \ll 8\pi$, and $\mathrm{2HDM}+a$ $\tilde{\lambda}_a(2\ \text{TeV}) \in [0.133, 0.179]$) |
| 29 | `ved_sec4_cosserat_gauge_higgs_rg.py` | Consolidated $\mathrm{Spin}(16)$ Cosserat gauge splitting, 5-flavor Pinch-Technique EW matching, $\Delta_{\text{PV}}$ cutoff & 3D-cone Higgs/portal RG (Secs. 2.8 & 4.1--4.4, Table 1, Apps. B.4.2, I & J) | $107 + 1 + 3 = 111$ massive / $9$ massless vectors; $(\alpha_3^{-1}, \alpha_2^{-1}, \alpha_1^{-1})(M_P) = (52.48, 40.69, 28.04)$ [$(52.48, 40.70, 28.02)$ 2-dec.] $\implies \alpha_{\text{EM}}^{-1}(M_P) = 87.42 \to \alpha_{\text{IR}}^{-1} = 137.035999$ ($(52.48, 39.96, 27.57)$ & $85.93$ w/ $\Phi_{\text{reh},1,2}$ above $10^{13}\ \text{GeV}$); $\Delta_{\text{PV}} = 0.5\,M_P \approx 6.10 \times 10^{18}\ \text{GeV}$; $\vert\cos(\beta-\alpha)\vert \in [1.18, 1.83]\times 10^{-3} \le 2.2\times 10^{-3}$, BFIS $D > 0$ |

---

## 📊 Key Findings

Running `run_all_audits.py`, `ved_auto_download_and_verify.py`, `audit_cmb_polarization_lensing_isw.py`, and `src/audit_dm_xenon_vs_argon.py` (or `ved_sec6_6_7_dark_matter_recoil_audit.py`) reproduces the manuscript's core empirical conclusions:

> **Separating VED's deductive Tier I $M_4 \times E_{8,\text{int}}$ lattice-gauge-coframe architecture from its $k = 0$ Tier II constitutive closures (and $k = 1, 2$ pre-recombination unpinning diagnostics) insulates microphysical unification and TeV Dark Matter predictions while subjecting macroscopic vacuum rheology to sharp linear-regime falsification gates. While the $k = 0$ Static Thick-Seam Ceiling ($G_{\text{early}} = 1.2165\,G_0$) matches the 42-SN (37-host) SH0ES Cepheid calibration ($\Delta\chi^2_{\text{cal}} = -27.33$, $0.55\sigma$), low-$z$ RSD ($\Delta\chi^2 = -0.75$), and DES Y3/Y6 weak lensing ($S_{8,\text{WL}} \approx 0.773$ Bingham)—and reverses low-$z$ DESI DR2 tension under passive Zener relaxation ($\chi^2_{\text{DR2}} = 19.83$, $\Delta\chi^2_{\text{DR2}} = -10.31$, $H_0 = 72.31\ \text{km/s/Mpc}$; $18.42$ convex-gated)—the $\lambda_G = 1.103$ Planck PR4 $\dot{\kappa}(z_{*})/H(z_{*})$ recombination/damping shift, $0.4 < z < 0.8$ linear ISW bounds, and 2025--2026 Gaia globular-cluster ages rule out holding $\chi_g$ as a static plateau down to $z_{\text{trans}} = 0.641$. Multi-probe concordance directs Tier II rheology either to the $k = 0$ Hashin--Shtrikman Thin-Seam Floor ($\chi_g \equiv 0$, $H_0 \approx 66.3\text{--}67.6\ \text{km/s/Mpc}$, cutting DESI DR2 $\chi^2$ to $9.18\text{--}9.82$ with Pantheon+ shape $\Delta\chi^2_{1580} = -1.30\text{ to }{-1.16}$, 5-probe $\Delta\chi^2_{\text{net}} = -12.11\text{ to }{-10.87}$, and $S_{8,\text{WL}} \approx 0.791\text{--}0.793$ on Two-Branch Zener thawing, or $23.23$, $\Delta\chi^2_{\text{net}} = -7.83$, and $S_{8,\text{WL}} \approx 0.824$ on pure elastic $w \equiv -1$) or to Pre-Recombination Radiation-Seam Unpinning ($H_0 \approx 69.6\text{--}71.7\ \text{km/s/Mpc}$, reaching DESI DR2 `ALL_GCcomb` $\chi^2 = 9.08\text{--}19.75$, $S_{8,\text{WL}} \approx 0.799\text{--}0.835$, and 5-probe $\Delta\chi^2_{\text{net}} = -42.0\text{ to }{-33.5}$ [$\Delta\text{AIC} = -38.0\text{ to }{-29.5}$] on the $k = 1, 2$ integer $p = 3$ triple-junction closure).**

### Summary Scorecard
- **Tier II Cosmological Seam Bracket (Tables 5, 9 & 10; Secs. 7.10.4--7.10.5):**
  - *Hashin--Shtrikman Thin-Seam Floor ($k = 0$, $\chi_g \equiv 0$):* Two-Branch Zener thawing ($w_{\text{DE}}(0) \in [-0.931, -0.922]$) gives $H_0 = 66.33\text{--}66.46\ \text{km/s/Mpc}$ ($66.89\text{--}66.97$ BBN-anchored), DESI DR2 `ALL_GCcomb` $\chi^2 = 9.18\text{--}9.82$ ($\Delta\chi^2 = -20.32\text{ to }{-20.96}$; Table IV $9.49\text{--}10.17$), Pantheon+ shape $\Delta\chi^2_{1580} = -1.30\text{ to }{-1.16}$ ($\chi^2_{1701} = 4883\text{--}4965$, $\Delta\text{AIC}_{\text{opt}} = -2.39\text{ to }{-2.25}$ vs. floated-$\Omega_m$ $\Lambda\text{CDM}$), CC31 $\chi^2 = 15.32\text{--}15.38$, $t_0 = 13.80\text{--}13.91\ \text{Gyr}$, 5-probe $\Delta\chi^2_{\text{net}} = \Delta\text{AIC}_{\text{Planck}} = -12.11\text{ to }{-10.87}$ (`-11.87 to -10.63` unified; `-17.62 to -17.85` at $k = 1$ BBN $\omega_b = 0.02237$), and $S_{8,\text{WL}} \approx 0.791\text{--}0.793$ ($0.2\sigma\text{--}0.3\sigma$ vs. DES Y6; $0.6\sigma\text{--}1.1\sigma$ vs. KiDS-Legacy), avoiding the $\lambda_G = 1.103$ PR4 recombination-damping and ISW exclusions while gating its lower $\omega_m = 0.1371\text{--}0.1376$ on a dedicated `CLASS`/`CAMB` PR4 likelihood; Pure Elastic $w \equiv -1$ ($\omega_m = 0.1419$, within $1.0\sigma$ of Planck acoustics) gives $H_0 = 67.47\ \text{km/s/Mpc}$, $+0.79\sigma$ BBN $\text{D/H}$, CC31 $\chi^2 = 14.94$, DR2 $\chi^2 = 23.23$ ($\Delta\chi^2 = -6.91$; Table IV $24.92$), Pantheon+ $\Delta\chi^2_{1580} = +0.44$ ($\chi^2_{1701} = 4263.39$), 5-probe $\Delta\chi^2_{\text{net}} = -7.83$ (`-7.60` unified), and $S_{8,\text{WL}} \approx 0.824$.
  - *Pre-Recombination Radiation-Seam Unpinning Diagnostic ($\hat{c}_{s,\text{pol}}^2 = 1/3$, $k = 1, 2$, Table 5 Part II):* Integer $p = 3$ Plateau triple-junction exponent ($w_{\text{pol}}^{\text{eff}}(z) = 1 - \frac{2}{3}f_{\text{rad}}(z) < 1$, BBN-anchored $\omega_b = 0.02237$ [$0.0\sigma$], $f_b = 0.1484\text{--}0.1520 \le \zeta_{\text{sat}}$) paired with covariantly conserved Two-Branch Zener relaxation $[r_{\text{I}} = 1, r_0 = 1]$ yields: (i) at $\Omega_{m,0} = p_c$ ($k = 1$, $t_0 = 13.26\ \text{Gyr}$, $r_d = 142.22\text{--}142.30\ \text{Mpc}$), $H_0 = 69.62\text{--}69.70\ \text{km/s/Mpc}$, DESI DR2 `ALL_GCcomb` $\chi^2 = 9.08\text{--}9.62$ (Table IV $9.37\text{--}9.93$), Pantheon+ $\Delta\chi^2_{1580} = -1.30\text{ to }{-1.16}$ ($\chi^2_{1701} = 2512\text{--}2528$), $S_{8,\text{WL}} = 0.832\text{--}0.835$, and 5-probe $\Delta\chi^2_{\text{net}} = -39.27\text{ to }{-39.22}$ ($\Delta\text{AIC} = -37.27\text{ to }{-37.22}$); and (ii) across $\Omega_{m,0} \in [0.295, 0.303] \le p_c$ ($k = 2$, $t_0 = 13.24\text{--}13.25\ \text{Gyr}$, $r_d = 142.60\text{--}143.05\ \text{Mpc}$), $H_0 = 70.21\text{--}70.86\ \text{km/s/Mpc}$ ($70.21\text{--}70.78$ at $r_0 = 1$), `ALL_GCcomb` $\chi^2 = 9.83\text{--}19.75$ ($9.83\text{--}10.60$ at $\Omega_{m,0} = 0.303$; Table IV $10.32\text{--}21.38$), Pantheon+ $\Delta\chi^2_{1580} = -1.44\text{ to }{-1.14}$ ($\chi^2_{1701} = 2119\text{--}2306$), $S_{8,\text{WL}} = 0.799\text{--}0.818$ ($0.799\text{--}0.815$ at $r_0 = 1$), unlensed $D_{\ell_6}^{TT}/D_{\ell_6}^{TT,\text{Pl}} = 0.992\text{--}0.994$, $A_{\text{ISW}}[0.4 < z < 0.8] = 1.15\text{--}1.16$, and 5-probe $\Delta\chi^2_{\text{net}} = -42.00\text{ to }{-33.50}$ ($\Delta\text{AIC} = -38.00\text{ to }{-29.50}$; $H_0 = 71.70$, $r_d = 141.60\text{--}141.62\ \text{Mpc}$, $t_0 = 13.13\ \text{Gyr}$ at non-integer $p \approx 2.60\text{--}2.61$).
  - *Static Thick-Seam Upper-Bound Ceiling ($k = 0$, $G_{\text{early}} = 1.2165\,G_0$):* Bingham creep ($w_{\text{eff}}(0) = -1.0358$, $H_0 = 73.61\ \text{km/s/Mpc}$, $S_{8,\text{WL}} \approx 0.773$) matches 42-SN (37-host) SH0ES calibration ($\Delta\chi^2_{\text{cal}} = -27.33$), Pantheon+ shape ($\Delta\chi^2_{1580} = +1.34$, $\vert\Delta\mu\vert \le 0.027\ \text{mag}$), 9-pt RSD ($\Delta\chi^2 = -0.75$; Gold-2017 $-4.01$), and high-$z$ DR2 QSO + $\mathrm{Ly}\alpha$ ($\chi^2 = 0.66$), while thick-seam Zener ($w_{\text{eff}}(0) = -0.8432$, $H_0 = 72.31\ \text{km/s/Mpc}$, $S_{8,\text{WL}} \approx 0.742\text{--}0.751$) lowers DR2 $\chi^2$ from $86.55$ to $19.83$ ($18.42$ convex-gated, $19.62$ Table IV; net late-time $\Delta\chi^2 = -20.15$, or $-19.24$ convex-gated); both static plateau branches are excluded at $4\sigma\text{--}7\sigma$ by Planck PR4 and $0.4 < z < 0.8$ linear ISW.
- **Dark Matter Direct Detection & Portal Perturbativity:** $M_0 = 1002.4\ \text{GeV}$ ($[0.85, 1.30]\ \text{TeV}$, $\partial M_0/\partial v \equiv 0$) Dirac vacancy ($\delta = v^2/\Lambda_{\text{eff}} = 360.2\ \text{keV}$ [`[360.2, 378.0] keV`], $\sigma_n^0 = 7.43 \times 10^{-39}\ \text{cm}^2$) predicts $1.31\text{--}3.19$ annual-averaged convolved events ($1.30\text{--}3.19$ WS2024-220d; $5.14\text{--}11.84$ June peak; $3.6\text{--}4.5\text{-month}$ winter ROI shutoff) in LUX-ZEPLIN's $[175, 270]\ \text{keV}$ ROI ($2.84\ \text{t}\cdot\text{yr}$), a $3.22\times\text{--}4.12\times$ raw $[270, 450]\ \text{keV}$ third-Helm-lobe sideband, outside-TPC decay ($\tau_\gamma \approx 0.28\ \text{s}$, $v\tau_\gamma \approx 138\ \text{km}$, collider $c\tau_\gamma \approx 8.3 \times 10^4\ \text{km}$), `0.000000` tree-level inelastic events in Liquid Argon (`DarkSide-20k`, $200\ \text{t}\cdot\text{yr}$; 1-loop SI elastic floor $\lesssim 0.2$ raw events in $[30, 200]\ \text{keV}_{\text{nr}}$, $\lesssim 0.4$ all-energy), and Planck-perturbative $\mathrm{2HDM}+a$ anti-vacancy depletion ($y_5(2\ \text{TeV}) \in [0.38, 0.44]$, $\tilde{\lambda}_a(2\ \text{TeV}) \in [0.133, 0.179]$, $\Gamma_{\text{DM}} \approx 10.8\text{--}13.2\ \text{GeV}$, $\langle\sigma_{\text{eff}} v\rangle \approx 0.50\text{--}0.85 \times 10^{-24}\ \text{cm}^3\ \text{s}^{-1}$ [$11.5\text{--}19.5\times$ thermal] under full $a\text{--}A$ interference, $n_{\bar{\Psi}_1}/n_{\Psi_1} \ll 10^{-11}$, `IceCube` safe).
- **Gauge Unification, Multiple-Point Higgs & Nuclear Bag Percolation:** $\mathrm{Spin}(16)$ Cosserat UV couplings run causally to $\alpha_{\text{IR}}^{-1} = 137.035999$; 2-loop 2HDM+DM RGEs achieve interior 3D-cone tangency at $M_{H,\text{pole}} = 125.25\ \text{GeV}$ ($\max\vert\Lambda_{36\text{ch}}\vert \le 2.12\text{--}2.17 \ll 8\pi$, BFIS $D > 0$); unmelted intra-grain Planck stiffness ($\mu_0 \approx 4.63 \times 10^{113}\ \text{Pa}$) separates cleanly from confining QCD valence-bag softening ($S_{\text{QCD}}(n_0) \approx 0.82\text{--}0.85$ EMC swelling; neutron-star bag percolation at $n_{\text{deconf}} \approx 5.28\text{--}6.74\,n_0$).
- **BBN, Local Gravity & Boost Invariance:** Post-BBN dielectric saturation ($G_{\text{BBN}} \equiv G_0$) preserves $Y_p = 0.2448\text{--}0.2451$ ($\le 0.07\sigma$), Deuterium ($10^5\ \text{D/H} = 2.565$ [$+0.79\sigma$] Thin $w \equiv -1$; $2.50\text{--}2.53$ [$-0.4\sigma\text{ to }0.0\sigma$] Pre-Rec; $2.442$ [$-1.70\sigma$] Thick), and standard-$G_0$ Pop II Spite-plateau diffusion; Eshelby--Gauss vacuole closure gives $\vert\gamma_{\text{PPN}} - 1\vert \lesssim 5.1 \times 10^{-33}$ (Cassini) and $\alpha_{\text{Yuk}}(< 38.6\ \mu\text{m}) \equiv 0$ (Eöt-Wash); 4D Hurwitz-$D_4$ 5-design covariance preserves lossless free cosmic-ray boosts ($dE/dx_{\text{vac}} \equiv 0$, consistent with April 2026 DAMPE rigidity scaling) below two-body Mandelstam thresholds ($\sqrt{\hat{s}} \ge 2 M_0 \approx 2.005\ \text{TeV}$ for $\Psi_1\bar{\Psi}_2 + \text{h.c.}$ and $W^+W^-$-fused $\Psi_1\bar{\Psi}_1$; $\sqrt{\hat{s}}_{\text{crit}} = 14 M_0 \approx 14.0\ \text{TeV}$ for the 14-defect Wigner--Seitz coordination shell, with symmetric $90^\circ$ $p_T \ge 14.0\ \text{TeV}$ at $\sqrt{s} > \sqrt{\hat{s}} \ge 28.0\ \text{TeV}$).

---

## 📁 Repository Structure

```text
run_all_audits.py                           # Master 29-script headless test-suite runner & MD/JSON report generator
ved_auto_download_and_verify.py             # Script #26: Auto-downloading full-cov DESI DR2 & Pantheon+ (Thick/Thin/Pre-Rec p=3) audit
audit_cmb_polarization_lensing_isw.py       # Script #27: 4-stage linear Boltzmann CMB TT/EE, WL, ISW & perturbation gate
ved_sec4_4_multiple_point_2hdm_higgs_rg.py  # Script #28: Multiple-Point 2HDM+a+DM 3D-cone Higgs tangency & unitarity
ved_sec4_cosserat_gauge_higgs_rg.py         # Script #29: Spin(16) Cosserat gauge splitting, PT 5f EW & Higgs/portal RG
/src/                                       # Core validation scripts (#1–#29 resolved in /src/ or repository root, including canonical ved_sec* aliases)
/data/                                      # Cached datasets (Pantheon+SH0ES, DESI DR2 GCcomb, CMS Open Data; *.cov & *.cov.npy gitignored)
```

---

## 📝 Usage

To run the **fast 27-script automated verification sweep** (skipping the long 10,000-step `emcee` MCMC chain and 4-stage Boltzmann integrator; missing upstream `.cov` matrices are fetched automatically):

```bash
python run_all_audits.py --skip-mcmc --skip-boltzmann
```

To run the **complete 29-script strict audit** (treating any warning or missing figure asset as a non-zero exit failure), run offline against pre-cached `/data/` matrices (`--no-auto-download`), or target specific script IDs and Script #26 sub-modes (`--s26-mode {all,eq105,eq134,convex,table5,prerec}`):

```bash
python run_all_audits.py --strict
python run_all_audits.py --ids 5,6,26-29 --strict
python run_all_audits.py --ids 26 --s26-mode eq105 --no-auto-download --strict
python run_all_audits.py --ids 26 --s26-mode prerec --no-auto-download --strict
```

To run **Script #26 — Auto-Downloading Full-Covariance DESI DR2 & Pantheon+SH0ES Thick/Thin-Seam & Pre-Recombination ($p = 3$) Audit (Table 5 Part I & II)** directly:

```bash
python ved_auto_download_and_verify.py
python ved_auto_download_and_verify.py --mode eq105
python ved_auto_download_and_verify.py --mode prerec
python ved_auto_download_and_verify.py --mode convex
python ved_auto_download_and_verify.py --mode table5
python ved_auto_download_and_verify.py --no-download --data-dir data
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

To run **Script #25 — CMB-Blind Joint MCMC** (Pantheon+SH0ES + 31 Cosmic Chronometers, $\sim 252\tau$; supports `--self-test` for fast offline CI):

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
