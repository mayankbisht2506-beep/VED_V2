# Vacuum Elastodynamics: Verification & Validation Suite

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17666785.svg)](https://doi.org/10.5281/zenodo.17666785)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/mayankbisht2506-beep/VED_V2.git)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Repository for the paper:** *"Vacuum Elastodynamics: Geometric Unification and the Resolution of Hubble and S8 Tensions via Lattice Viscosity"*

## 📂 Overview

This repository contains the complete **"Steel Man" Validation Suite** for the Vacuum Elastodynamics (VED) framework. It consists of **26 independent Python scripts** (orchestrated via `run_all_audits.py`, with automatic upstream covariance fetching via `ved_auto_download_and_verify.py`) designed to rigorously stress-test the theoretical derivations, single-metric cosmological trajectories, particle thresholds, and multi-probe observational fits presented in the manuscript.

### Resources

- 📄 **Scientific Paper (Zenodo):** [https://doi.org/10.5281/zenodo.17666785](https://doi.org/10.5281/zenodo.17666785)
- 💻 **Source Code:** [https://github.com/mayankbisht2506-beep/VED_V2](https://github.com/mayankbisht2506-beep/VED_V2)

With **zero late-time dataset-fitted parameters ($k = 0$)** (subject to the empirical scale anchors and disclosed auxiliary UV, post-BBN, and portal inputs in Section 1.2), these scripts verify that the continuous Direct-Sum Single-Metric trajectory simultaneously addresses:
- **Hubble Tension:** $H_{\text{fast}} \approx 75.61 \to H_0 \approx 73.61\ \text{km s}^{-1}\ \text{Mpc}^{-1}$ ($0.55\sigma$ vs. SH0ES, $\Delta\chi^2_{\text{cal}} = -27.33$; CMB-blind Joint MCMC $H_0^{\text{local}} = 72.20^{+0.91}_{-0.87}$)
- **Weak-Lensing Structure Growth ($S_8$):** $S_{8,\text{WL}} \approx 0.773$ (`[0.766, 0.777]` via pure quadratic drag $1 + \eta_{\text{macro}}^2$ and $\Omega_{m,0}^{\text{phys}} = 0.2703$, $\sigma_8 \approx 0.815$—sitting at $0.18\sigma$ from DES Y3, $0.58\sigma$ from KiDS-1000, $1.33\sigma$ from DES Year 6 $3\times 2\text{pt}$, and $1.43\sigma\text{--}2.00\sigma$ below KiDS-Legacy while matching low-$z$ RSD growth at $\Delta\chi^2 = -0.75$)
- **Cosmological Lithium-7 Problem:** $3.06\times$ Pop II stellar diffusive depletion at $G_{\text{local}} \equiv G_0$ to $(^7\text{Li/H})_{\text{TO}} = 1.60 \times 10^{-10}$ ($0.07\sigma$ vs. Spite plateau; NGC 6397 dredge-up peak $A(\text{Li}) \approx 2.39\ \text{dex}$)
- **Asymmetric Dirac Dark Matter (Xenon vs. Argon Binary Gate):** $M_{\text{DM}} = 8M_H^{\text{phys}} = 1002.4\ \text{GeV}$ worldline-framed BCC Dirac vacancy doublet ($Q_{\text{vac}} = +1$, $P_M = -1$) with endothermic BPS splitting $\delta = \bar{M}_P e^{-16\pi} \approx 360.2\ \text{keV}$ and vector-like $Z^0$ reference cross section $\sigma_n^0 = G_F^2\mu_n^2/(2\pi) \approx 7.43 \times 10^{-39}\ \text{cm}^2$, predicting $1.31\text{--}3.20$ convolved events ($1.3\text{--}3.2$) across LUX-ZEPLIN's $E_R \in [175, 270]\ \text{keV}$ WIMP ROI ($2.84\ \text{t}\cdot\text{yr}$, Gaia DR3 central slice $v_{\text{esc}} \in [526.8, 530]\ \text{km/s}$ at $v_0 = 238\ \text{km/s}$, pinching unsmeared $^{131.3}\text{Xe}$ support into $[195, 270]\ \text{keV}$) plus a testable $3.22\times\text{--}4.12\times$ ($\sim 3\times$) raw third-Helm-lobe sideband across $[270, 450]\ \text{keV}$, while enforcing an **exact `0.000000`-event null** in Liquid Argon (`DarkSide-20k`, $200\ \text{t}\cdot\text{yr}$)

...while preserving BBN ($G_{\text{BBN}} \equiv G_0$ via post-BBN dielectric saturation), the CMB acoustic peak angle ($\Delta\theta_*/\theta_{\text{Planck}} = 0.000\%$), high-redshift ($z \ge 1.48$) DESI BAO ($\chi^2 = 0.66$), and Solar System post-Newtonian gravity ($\vert{}\gamma_{\text{PPN}} - 1\vert{} \le 5.1 \times 10^{-33}$), and isolating low-redshift ($0.295 \le z \le 0.934$) DESI DR2 BAO—where the pre-registered Bingham phantom-creep baseline exhibits tension ($\Delta\chi^2_{\text{DR2}} = +56.41$ full `ALL_GCcomb` covariance; $+60.59$ block-diagonal), whereas the conjugate $k = 0$ passive Zener viscoelastic stress-relaxation branch ($w_{\text{eff}}(0) = -1 + \zeta_{\text{sat}} = -0.8432$, $H_0 \approx 72.31\ \text{km s}^{-1}\ \text{Mpc}^{-1}$, $r_d \approx 133.96\ \text{Mpc}$) resolves DESI DR2 ($\chi^2 = 19.83$, $\Delta\chi^2_{\text{DR2}} = -10.31$, net $\Delta\chi^2_{\text{net,DR2}} = -20.15$) against stronger weak-lensing suppression ($S_{8,\text{WL}} \approx 0.740\text{--}0.751$)—alongside coupled `CLASS`/`CAMB` CMB polarization and lensing likelihoods as decisive falsification tests.

---

## 🛠️ Requirements

Install dependencies using:

```bash
pip install numpy scipy pandas matplotlib requests emcee corner uproot awkward camb
```

---

## 🧪 Validation Catalog

### 1. Core Resolution (H₀ & S₈ Tensions)
*Verifying the zero-late-time-parameter ($k = 0$) Direct-Sum predictions for cosmic expansion and weak-lensing structure growth.*

| Script Name | Objective | Key Result (Paper) |
| :--- | :--- | :--- |
| `Gravity_Boost.py` | Direct-Sum $H_0$ shift via Epoch I gravitational permittivity | $H_{\text{fast}} \approx 75.61 \to H_0 \approx 73.61\ \text{km/s/Mpc}$ |
| `S8_KiDS_DES.py` | Weak-lensing $S_8$ & RSD audit via pure quadratic drag ($1 + \eta_{\text{macro}}^2$) | $S_{8,\text{WL}} \approx 0.773$ ($0.18\sigma$ DES Y3, $1.33\sigma$ DES Y6, $1.43\sigma\text{--}2.00\sigma$ KiDS-Legacy; $\sigma_8 \approx 0.815$) |
| `generate_Figure3a_tension.py` | Pantheon+ Test II: $k = 0$ 42-host Cepheid calibration audit | $\Delta\chi^2_{\text{cal}} = -27.33$ ($5.25\sigma \to 0.55\sigma$; full $\Delta\chi^2 = -2562.75$) |
| `validate_vacuum_tension_resolution.py` | Pantheon+ Test I: Raw $N = 1701$ Cholesky covariance stress test | $\Delta\chi^2_{\text{stress}} = -2565.05$ (optimum $H_0 = 73.42\ \text{km/s/Mpc}$) |

### 2. Microphysics, Dark Sector & Fundamental Constants
*Verifying Frenkel spinodal saturation, Asymmetric Dirac Dark Matter kinematics, BBN light elements, and Lorentz-invariant collider thresholds.*

| Script Name | Objective | Key Result (Paper) |
| :--- | :--- | :--- |
| `generate_Figure1_lattice_simulation.py` | Stress-controlled Frenkel lepton sum rule & 4th-gen spinodal fold | $98.54\%$ saturation ($\Sigma\tilde{\tau}_{\max} = 0.15683$; $100\%$ 4th-gen fracture) |
| `audit_dm_xenon_vs_argon.py` | Asymmetric Dirac vacancy ($M_{\text{DM}} = 1002.4\ \text{GeV}$, $\delta = 360.2\ \text{keV}$, $\sigma_n^0 = 7.43 \times 10^{-39}\ \text{cm}^2$): LUX-ZEPLIN ROI, $[270, 450]\ \text{keV}$ sideband & Argon null | Xe ROI $[175, 270]\ \text{keV}$: $1.31\text{--}3.20$ events ($2.84\ \text{t}\cdot\text{yr}$, $3.22\times\text{--}4.12\times$ raw sideband); $^{40}\text{Ar}$: $0.000000$ events ($200\ \text{t}\cdot\text{yr}$); 2HDM+$a$ ($\Gamma_{\text{DM}} \approx 98.4\ \text{GeV}$) & $\mathbb{Z}_4^{\text{vac}}$ Solar $\langle\sigma v\rangle \equiv 0$ |
| `validate_lithium_solution.py` | Post-BBN dielectric saturation ($G_{\text{BBN}} = G_0$) + Pop II atomic diffusion & NGC 6397 dredge-up (Table 6) | $3.06\times$ depletion to $1.60 \times 10^{-10}$ ($0.07\sigma$); SGB $A(\text{Li}) = 2.39\ \text{dex}$ |
| `validate_deuterium_robust.py` | Post-bottleneck LUNA/PArthENoPE Gamow Deuterium burn kinetics (Table 6) | $10^5\ \text{D/H} = 2.442$ ($-1.70\sigma$ w/ nuclear sys., $\omega_b^{\text{VED}} = 0.02287$) |
| `validate_BBN_stability.py` | Weinberg–Coulomb $n \leftrightarrow p$ Boltzmann freeze-out & dielectric saturation NEC check (Table 6) | $Y_p = 0.2451$ ($0.05\sigma$ vs. $0.245 \pm 0.003$; $G_{\text{BBN}}/G_0 = 1.0000000000$) |
| `generate_Figure5_validate_vacuum_fracture.py` | CMS Open Data ($N = 2304$) sub-TeV elastic control below $\Psi_1\bar{\Psi}_1$ threshold | Smooth $\gamma^*/Z^0$ continuum across $\sqrt{\hat{s}} < 1.0\ \text{TeV}$ (threshold $\sqrt{\hat{s}} \ge 2.005\ \text{TeV}$) |

### 3. Consistency Checks (Safety Mechanisms)
*Ensuring the single-metric rheology satisfies CMB, Solar System, sub-millimeter torsion, and cosmographic bounds.*

| Script Name | Objective | Key Result (Paper) |
| :--- | :--- | :--- |
| `verify_CMB_geometric_scaling.py` | Constant-mass ($m_e = \text{const}$) Kaiser Silk damping & temperature spectral tilt | $\ell_D^{\text{VED}}/\ell_D^{\text{Pl}} = 0.9522$ ($0.9602$ Kaiser) $\implies n_s \approx 0.989$, $A_L \approx 1.05$ (`CLASS`/`CAMB` $EE/TT$ gate) |
| `hyperuniform_screening_check.py` | Eshelby–Gauss turnaround vacuole closure & Cassini / Eöt-Wash compliance | $\vert{}\gamma_{\text{PPN}} - 1\vert{} \le 5.1 \times 10^{-33} \ll 2.3 \times 10^{-5}$; $\alpha_{\text{Yuk}}(< 38.6\ \mu\text{m}) \equiv 0$ |
| `validate_CMB_invariance.py` | Simultaneous massive-$\nu$ Direct-Sum CMB acoustic angle quadrature | $\Delta\theta_*/\theta_* = 0.000\%$ ($r_s = 129.92\ \text{Mpc}$, $r_d = 132.30\ \text{Mpc}$, $\chi_* = 12,479.4\ \text{Mpc}$) |
| `validate_jerk_stability.py` | $C^\infty$-smooth third-derivative cosmographic jerk & deceleration stability | Bounded $j(z) \in [-0.002, 2.01]$ across $0 \le z \le 2$; $j_0 \approx 1.115$, $q_0 = -0.5522$, $z_{q=0} = 0.526$ |
| `Universe_age.py` | Direct-Sum cosmic expansion age vs. $G_{\text{local}} \equiv G_0$ globular-cluster clocks | $t_0^{\text{VED}} = 12.49\ \text{Gyr}$ ($t_{\text{jam}} = 6.85\ \text{Gyr}$; $1.63\sigma$ vs. Valcin $t_{\text{GC}} = 13.32 \pm 0.51\ \text{Gyr}$, $1.95\sigma$ vs. $t_U = 13.50 \pm 0.52\ \text{Gyr}$) |
| `validate_ISW_stability.py` | Multi-scale Weyl potential decay: Low-$z$ linear galaxies vs. supervoids | Low-$z$ galaxy $A_{\text{ISW}} = 1.31\times$ ($1.02\sigma$); Supervoid stack $A_{\text{ISW}}^{\text{void}} = 1.86\text{--}2.68\times$ |
| `generate_Figure3b_validate_shape.py` | Pantheon+ Test III: $M_B$-marginalized non-calibrator Hubble flow ($N = 1580$, Table 8) | $\Delta\chi^2_{\text{Planck}} = +1.34$ ($\vert{}\Delta\mu\vert{} \le 0.027\ \text{mag}$); $\Delta\chi^2_{\text{opt}} = +2.25$ ($\Delta\text{AIC} = +0.25$) |
| `hubble_transition_model.py` | Continuous Direct-Sum percolation braking across $z_{\text{trans}} = 0.641 \pm 0.082$ | Smooth $C^\infty$ transition ($E_{\text{VED}}^2(0) \equiv 1.000000$, $\Omega_m^{\text{eff}} = 0.3226$) |

### 4. Observational Probes (BAO, Growth, High-z Halos, Chronometers)
*Cross-validating against independent spectroscopic, growth, high-redshift, and passive-galaxy datasets.*

| Script Name | Objective | Key Result (Paper) |
| :--- | :--- | :--- |
| `validate_Pk_screening.py` | Constant-mass equality angular multipole ($\ell_{\text{eq}}$) & 3D $P(k)$ turnover | $1 + z_{\text{eq}} \approx 3500$; $\ell_{\text{eq}}$ preserved ($+1.58\%$); $(k_{\text{eq}}/h) = 1.033\times$ Planck |
| `validate_BAO_ladder.py` | Cross-epoch BAO ($r_d = 132.30\ \text{Mpc}$): 16-pt Gold+DR1 & 13-bin DESI DR2 block-cov (Tables 4 & 9) | Gold+DR1 $\Delta\chi^2 = +27.69$; DESI DR2 block-cov $\Delta\chi^2 = +60.59$ (QSO $\chi^2 = 0.00$, Ly$\alpha$ $\chi^2 = 0.66$) |
| `validate_growth_numerical.py` | Environmental linear vs. collapsing-halo infall growth ($f\sigma_8$, $N = 9$ + 6dFGS) | 9-pt RSD $\Delta\chi^2 = -0.75$; $f_{\text{lin}}(0) = 0.490$, $f_{\text{infall}}(0) = 0.505$, $f\sigma_8(0.067) = 0.419$ |
| `validate_JWST_growth.py` | JWST $z \ge 10$ halo assembly via pre-jamming spectral tilt ($\Delta n_s = +0.024$) | $+5.3\%$ $\sigma(10^{11}\ M_\odot)$ boost $\implies 2.33\text{--}2.87\times$ Sheth–Tormen halo abundance ($G_{\text{local}} \equiv G_0$) |
| `cosmic_chronometers_test.py` | Out-of-sample Cosmic Chronometers consistency ($N = 31$, $k = 0$, $G_{\text{local}} \equiv G_0$, Table 7) | $\chi^2 = 27.67$ ($\chi^2_\nu = 0.89 < 1.0$, $p = 0.64$, $\Delta\chi^2 = +12.78$) |

### 5. Global Statistical Verdict
*Non-overlapping multi-probe frequentist budget, CMB-blind Bayesian parameter recovery, and full-covariance Bingham-vs.-Zener rheological branch audit.*

| Script Name | Objective | Result |
| :--- | :--- | :--- |
| `validate_global_stats.py` | Live non-overlapping multi-probe $\Delta\chi^2$ budget ($k = 0$, Table 9) | $\Delta\chi^2_{\text{net}} = +13.73$ ($N = 1678$ Gold+DR1 near-parity) [`+46.63` block-cov / `+42.45` full-cov on $N = 1675$ DESI DR2] |
| `generate_Figure4_MCMC_validation.py` | CMB-blind Joint MCMC (`emcee`, $N = 1657$ SN + $31$ CC, $M_B$ marginalized) | $H_0^{\text{local}} = 72.20^{+0.91}_{-0.87}\ \text{km/s/Mpc}$ ($1.58\sigma$ vs. $73.61$; $+0.12\sigma$ vs. Zener $72.31$); $\Omega_m^{\text{eff}} = 0.316^{+0.015}_{-0.014}$ ($0.46\sigma$) |
| `ved_auto_download_and_verify.py` | Auto-downloading full-covariance DESI DR2 (`GCcomb_cov.txt`, $13\times 13$) & Pantheon+SH0ES (`STAT+SYS.cov`, $1701\times 1701$) Bingham-vs.-Zener audit (Table 5, Sec. 7.10.4) | Bingham DR2 $\chi^2 = 86.55$ ($+56.41$); Zener $+\zeta_{\text{sat}}/2$ $\chi^2 = 40.34$ ($+10.20$, net $-6.09$ [$-4.35$]); **Zener Full Frenkel ($+\zeta_{\text{sat}}$)** $\chi^2 = 19.83$ ($-10.31$, $H_0 = 72.31$, $r_d = 133.96\ \text{Mpc}$, $\chi^2_{1701} = 1751.59$, $S_{8,\text{WL}} \approx 0.740\text{--}0.751$, net $-20.15$ [$-18.72$]); convex $\mathcal{S}(z)$-gated DR2 $\chi^2 \approx 18.7$ ($\Delta\Omega_{\text{lat}} = +0.0489$) |

---

## 📊 Key Findings

Running `src/validate_global_stats.py`, `ved_auto_download_and_verify.py`, and `src/audit_dm_xenon_vs_argon.py` reproduces the manuscript's core empirical conclusions:

> **With $k = 0$ late-time fitted parameters, the Direct-Sum Single-Metric VED trajectory resolves the $5.25\sigma$ SH0ES Cepheid calibration crisis ($\Delta\chi^2_{\text{cal}} = -27.33$, $0.55\sigma$) and reconciles low-$z$ RSD growth ($\Delta\chi^2_{\text{RSD}} = -0.75$) with DES Y3/Y6 weak lensing ($S_{8,\text{WL}} \approx 0.773$, $0.18\sigma\text{--}1.33\sigma$; $1.43\sigma\text{--}2.00\sigma$ below KiDS-Legacy) while preserving $\Delta\theta_*/\theta_{\text{Planck}} = 0.000\%$, achieving near-parity ($\Delta\chi^2_{\text{net}} = +13.73$ across $N_{\text{tot}} = 1678$) under correlated Gold+DR1 BAO. Across the full $13\times 13$ official DESI DR2 `ALL_GCcomb` covariance, the pre-registered Bingham phantom-creep branch exhibits low-$z$ tension ($\Delta\chi^2_{\text{DR2}} = +56.41$ full covariance; $+60.59$ block-diagonal), whereas the conjugate $k = 0$ passive Zener stress-relaxation branch ($w_{\text{eff}}(0) = -0.8432$, $H_0 = 72.31\ \text{km/s/Mpc}$) resolves DESI DR2 ($\chi^2 = 19.83$, $\Delta\chi^2_{\text{DR2}} = -10.31$, global net $\Delta\chi^2_{\text{net,DR2}} = -20.15$) against stronger weak-lensing damping ($S_{8,\text{WL}} \approx 0.740\text{--}0.751$)—isolating the $(w(z), S_8)$ rheological branch split alongside coupled `CLASS`/`CAMB` CMB polarization/lensing likelihoods, Xenon-vs.-Argon direct detection, and the $[270, 450]\ \text{keV}$ Xenon sideband as decisive falsification tests.**

### Summary Scorecard
- **Supernovae & Distance Ladder:** $H_0 \approx 73.61\ \text{km/s/Mpc}$ ($0.55\sigma$ vs. SH0ES; Hubble-flow shape preserved to $\vert{}\Delta\mu\vert{} \le 0.027\ \text{mag}$, $\Delta\chi^2 = +1.34$)
- **BAO & Post-Jamming Rheological Branch Split (Table 5):** High-$z$ ($z \ge 1.484$) DESI DR2 QSO+Ly$\alpha$ matched at $\chi^2 = 0.66$; across full $13\times 13$ `GCcomb_cov.txt` covariance, Bingham creep ($w_{\text{eff}}(0) = -1.0358$) gives $\chi^2 = 86.55$ ($\Delta\chi^2 = +56.41$; $+60.59$ block-diagonal), whereas conjugate $k = 0$ passive Zener relaxation ($\alpha_w = +\zeta_{\text{sat}}$, $w_{\text{eff}}(0) = -0.8432$, $H_0 = 72.31\ \text{km/s/Mpc}$, $r_d = 133.96\ \text{Mpc}$, $\text{D/H}$ $+1.2\sigma$) achieves $\chi^2 = 19.83$ ($p = 0.100$, $\Delta\chi^2 = -10.31$; Gold+DR1 $\chi^2_{\text{corr}} = 13.7$; unmarginalized Pantheon+ $\chi^2_{1701}$ improved by $-13.10$; global net $\Delta\chi^2_{\text{net,DR2}} = -20.15$ Table-9-anchored / $-18.72$ standalone ODE grid; convex $\mathcal{S}(z)$-gated DR2 $\chi^2 \approx 18.7$ with $\Delta\Omega_{\text{lat}} = +0.0489$)
- **Structure Growth & Weak Lensing:** Bingham baseline $S_{8,\text{WL}} \approx 0.773$ ($0.18\sigma$ vs. DES Y3, $0.58\sigma$ vs. KiDS-1000, $1.33\sigma$ vs. DES Y6 $3\times 2\text{pt}$, and $1.43\sigma\text{--}2.00\sigma$ below KiDS-Legacy; 9-point RSD $\Delta\chi^2 = -0.75$, Gold-2017 $\Delta\chi^2 = -3.96$ diag / $-4.02$ WiggleZ-cov); passive Zener branch predicts $S_{8,\text{WL}} \approx 0.740\text{--}0.751$ ($0.4\sigma\text{--}0.9\sigma$ vs. KiDS-1000, $1.5\sigma\text{--}2.1\sigma$ vs. DES Y3), establishing a clean $(w(z), S_8)$ discriminator for DESI DR3, Euclid, and Rubin LSST
- **Dark Matter Direct Detection:** $M_{\text{DM}} = 1002.4\ \text{GeV}$ Dirac vacancy ($\delta = 360.2\ \text{keV}$, $\sigma_n^0 = 7.43 \times 10^{-39}\ \text{cm}^2$, elastic $g_V = g_A \equiv 0$) predicts $1.31\text{--}3.20$ convolved events ($1.3\text{--}3.2$) across LUX-ZEPLIN's $E_R \in [175, 270]\ \text{keV}$ WIMP ROI ($2.84\ \text{t}\cdot\text{yr}$), a testable $3.22\times\text{--}4.12\times$ ($\sim 3\times$) raw third-Helm-lobe sideband across $[270, 450]\ \text{keV}$, outside-TPC radiative decay ($\tau_\gamma \approx 0.28\ \text{s}$, $v\tau_\gamma \approx 138\ \text{km}$), and **exact `0.000` events** in Liquid Argon (`DarkSide-20k`, $200\ \text{t}\cdot\text{yr}$), with 2HDM+$a$ anti-vacancy depletion ($n_{\bar{\Psi}_1}/n_{\Psi_1} \ll 10^{-11}$) and $\mathbb{Z}_4^{\text{vac}}$ / $P_M = -1$ enforcing $\langle\sigma v\rangle \equiv 0$ in the Sun (`IceCube` safe)
- **BBN Light Elements:** Post-BBN dielectric saturation ($G_{\text{BBN}} \equiv G_0$) yields $Y_p = 0.2451$ ($0.05\sigma$), $10^5\ \text{D/H} = 2.442$ ($-1.70\sigma$), and Spite-plateau $^7\text{Li/H} = 1.60 \times 10^{-10}$ ($0.07\sigma$, $3.06\times$ Pop II diffusive depletion)
- **CMB, Chronometry & High-$z$ Halos:** Acoustic scale locked ($\Delta\theta_*/\theta_* = 0.000\%$); $t_0^{\text{VED}} = 12.49\ \text{Gyr}$ ($< 2\sigma$ vs. Valcin et al. 2020 $G_0$ globular-cluster chronometry); temperature Silk-compensated $n_s \approx 0.989$ boosts $z \ge 10$ rare-peak $10^{11}\ M_\odot$ halo abundances by $2.33\text{--}2.87\times$ (with coupled `CLASS`/`CAMB` Peebles $\ell_* \simeq 800$ $EE/TT$ visibility and ACT DR6 / SPT-3G $C_\ell^{\phi\phi}$ lensing designated as the primary CMB falsification gate)
- **Solar System & Sub-mm Gravity:** Constant-$G_0$ coframe + Eshelby–Gauss vacuole closure yields $\vert{}\gamma_{\text{PPN}} - 1\vert{} \le 5.1 \times 10^{-33}$ (Cassini) and $\alpha_{\text{Yuk}}(r < 38.6\ \mu\text{m}) \equiv 0$ (Eöt-Wash)
- **Collider & Cosmic-Ray Lorentz Invariance:** 4D Hurwitz-$D_4$ covariance enforces zero single-particle vacuum drag ($dE/dx_{\text{vac}} \equiv 0$, consistent with April 2026 DAMPE rigidity scaling), with CMS sub-TeV elastic control verified below the two-body $\sqrt{\hat{s}} \ge 2.005\ \text{TeV}$ $\Psi_1\bar{\Psi}_1$ threshold

---

## 📁 Repository Structure

```text
run_all_audits.py                # Master 26-script automated test-suite runner & report generator
ved_auto_download_and_verify.py  # Script #26: Auto-downloading full-covariance DESI DR2 & Pantheon+ audit (root or /src/)
/src/                            # Core validation scripts (#1–#25; #26 resolved in /src/ or root)
/data/                           # Cached datasets (Pantheon+SH0ES, DESI DR2 GCcomb, CMS Open Data; *.cov / *.cov.npy gitignored)
```

---

## 📝 Usage

To run the **automated 25-script fast verification sweep** (or omit `--skip-mcmc` / add `--strict` for all 26 scripts including MCMC; missing upstream `.cov` matrices are fetched automatically):

```bash
python run_all_audits.py --skip-mcmc
```

To run **Script #26 — Standalone Auto-Downloading Full-Covariance DESI DR2 & Pantheon+SH0ES Bingham-vs.-Zener Audit (Table 5)**:

```bash
python ved_auto_download_and_verify.py
python ved_auto_download_and_verify.py --mode convex
```

To run the **CMB-Blind Joint MCMC** (Pantheon+SH0ES + 31 Cosmic Chronometers):

```bash
python src/generate_Figure4_MCMC_validation.py
```

To run the **Xenon vs. Liquid Argon Direct-Detection & Sideband Audit** (`LZ230616` vs. `DarkSide-20k`):

```bash
python src/audit_dm_xenon_vs_argon.py
```

To verify the **Live Global Multi-Probe Statistical Budget (Table 9)**:

```bash
python src/validate_global_stats.py
```

To verify the **Lithium-7 Spite-Plateau & NGC 6397 Dredge-Up Solution (Table 6)**:

```bash
python src/validate_lithium_solution.py
```

---

## 📜 Citation

If you use this repository, please cite:

```bibtex
@article{Bisht2026,
  title={Vacuum Elastodynamics: Geometric Unification and the Resolution of Hubble and S8 Tensions via Lattice Viscosity},
  author={Bisht, Mayank},
  journal={Zenodo},
  year={2026},
  doi={10.5281/zenodo.17666785}
}
```
