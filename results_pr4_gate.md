# Planck PR4 (NPIPE) Full Boltzmann Profile-Likelihood & 5-Probe Combined Gate (`VED_V2`)

## 1. Setup & Methodology

- **Likelihood suite (Cobaya native PR4 NPIPE):** `planck_2018_lowl.TT` (Commander $\ell = 2\text{--}29$) + `planck_2020_lollipop.lowlE` (PR4 low-$\ell$ $EE$, $\ell = 2\text{--}30$) + `planck_2020_hillipop.TTTEEE` (PR4 high-$\ell$ $TT/TE/EE$, $\ell = 30\text{--}2500$) + `planckpr4lensing.PlanckPR4Lensing` (Carron et al. PR4 GMV CMB lensing). Every model minimizes $\chi^2_{\mathrm{PR4}} = -2\ln\mathcal{L}_{\mathrm{PR4}} + \chi^2_{\mathrm{prior,Gauss}}$ over the exact same **20 parameters** (`logA`, `n_s`, `tau_reio` + 17 Planck PR4 calibration & HiLLiPoP foreground nuisances) using derivative-free `Py-BOBYQA`.
- **Part A — CAMB (`camb 2.1.0`, `scripts/run_camb_pr4_gate.py`):** Flat FLRW ($\Omega_k = 0$), $T_{\mathrm{CMB}} = 2.7255\,\mathrm{K}$, $N_{\mathrm{eff}} = 3.046$, one massive neutrino ($\sum m_\nu = 0.06\,\mathrm{eV}$, $\omega_\nu = 0.000645$), standard BBN $Y_{\mathrm{He}}$, Halofit `mead2020`, `lens_potential_accuracy = 1`. Tabulated `DarkEnergyPPF` with $c_s^2 = 1.0$ and exact Two-Branch Zener equation of state $w(a) = -1 + \zeta_{\mathrm{sat}} S(z)\,\frac{r_0 e^{3\zeta_{\mathrm{sat}} I(z)}}{1 + r_0 e^{3\zeta_{\mathrm{sat}} I(z)}}$ ($\zeta_{\mathrm{sat}} = 0.15683212$, $z_{\mathrm{trans}} = 0.641$, $\Delta z = 0.082$, $I_\infty = 0.491160$, $r_0(r_I=1) = 0.793669$, matching the analytic closure to $<2\times 10^{-10}$). Every primary model locks CAMB's optical-depth acoustic angle $\theta_* = 0.010411\,\mathrm{rad}$ via $H_0$ root-finding.
- **Part B — Patched Conformal-Newtonian CLASS (`~/class_ved_p3`, `classy 3.4.5.0`, `scripts/run_class_p3_pr4_gate.py`):** Strictly conformal Newtonian gauge (`gauge = 'newtonian'`, $B = 0$), matched neutrino setup (`N_ur = 2.0328, N_ncdm = 1, m_ncdm = 0.06, T_ncdm = 0.71611`), `non_linear = 'hmcode'`, implementing:
  - Self-conserved $p=3$ radiation-seam polarization fluid ($\chi_{\mathrm{early}} = 0.2165109$, $z_c = 1.5\times 10^6$, $\hat{c}_{s,\mathrm{pol}}^2 = 1/3$, $\sigma_{\mathrm{pol}} = 0$) via singularity-free Bean–Doré $(\Delta_{\mathrm{pol}}, q_{\mathrm{pol}})$ ODEs with pure-RD adiabatic ICs enforced at $z_{\mathrm{ini}} \ge 30 z_c$.
  - $S$-rescaled Two-Branch Zener luminal backbone ($\hat{c}_{s,\mathrm{vac}}^2 = 1$, variables $\tilde{\Delta}, \tilde{q}$) coupled to CDM and baryons via cancellation-free quadratic drag $\eta_{\mathrm{macro}}^2 = S^2 \bigl[A_\eta(2\sqrt{p_c} - A_\eta S)\bigr]^2$ ($p_c = 0.311608$).
  - Acoustic angle locked to CLASS optical-depth `100*theta_star = 1.044174` (matching Model `1_CLASS` at $H_0 = 67.3510$). Solver-matched baselines ($\Delta\chi^2_{\mathrm{PR4,CLASS}} = \chi^2_{\mathrm{VED,CLASS}} - \chi^2_{\mathrm{1\_CLASS}}$) cancel the small $+0.795$ CLASS-vs-CAMB baseline offset. Every active VED optimum is cross-verified at $10\times$ tighter `tol_perturbations_integration = 1e-6` ($|\Delta\chi^2_{\mathrm{tol}}| \le 0.012$).
- **5-Probe Late-Time Suite (`ved_auto_download_and_verify.py`):** DESI DR2 `ALL_GCcomb` (13 BAO measurements, full covariance) + Pantheon+ 1580 shape (full STAT+SYS covariance) + SH0ES 42-SN Cepheid anchor + CC31 cosmic chronometers + full-Boltzmann RSD9 ($f\sigma_8(z)$ directly from CLASS/CAMB).

---

## 2. Part A — CAMB Thin-Seam & BBN-Anchored ($k=0, 1$) PR4 + 5-Probe Gate

### Primary CAMB Models (Locked $\theta_* = 0.010411$)

| Model | $w(0)$ | $\Omega_{m,0}$ | $H_0$ [km/s/Mpc] | $\omega_b$ | $\omega_c$ | $r_d$ [Mpc] | `lowl.TT` | `lowlE` | `TTTEEE` | `lensing` | $\chi^2_{\mathrm{prior}}$ | $\chi^2_{\mathrm{PR4}}$ | $\Delta\chi^2_{\mathrm{PR4}}$ | $\Delta\chi^2_{\mathrm{late}}$ | **$\Delta\chi^2_{\mathrm{PR4+late}}$** | **$\Delta\mathrm{AIC}(k)$** |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (1) Planck 2018 flat $\Lambda$CDM baseline | $-1.0000$ | $0.315278$ | $67.351$ | $0.02237$ | $0.12000$ | $147.09$ | $23.21$ | $32.49$ | $30506.11$ | $8.62$ | $7.97$ | **$30578.40$** | **$+0.00$** | $+0.00$ | **$+0.00$** | **$+0.00$** |
| (2) VED $k=0$ Thin-Seam Pure Elastic | $-1.0000$ | $0.311608$ | $67.481$ | $0.02215$ | $0.11910$ | $147.57$ | $22.86$ | $32.70$ | $30504.10$ | $8.42$ | $7.65$ | **$30575.73$** | **$-2.67$** | $-8.94$ | **$-11.61$** | **$-11.61$** |
| (3a) VED $k=0$ Thin-Seam 2B Zener ($r_I=1$) | $-0.9306$ | $0.311608$ | $66.533$ | $0.02153$ | $0.11576$ | $149.18$ | $21.21$ | $33.10$ | $30588.57$ | $14.89$ | $7.00$ | **$30664.77$** | **$+86.37$** | $-14.63$ | **$+71.74$** | **$+71.74$** |
| (3b) VED $k=0$ Thin-Seam 2B Zener ($r_0=1$) | $-0.9216$ | $0.311608$ | $66.415$ | $0.02146$ | $0.11535$ | $149.38$ | $21.08$ | $33.16$ | $30608.54$ | $16.44$ | $7.16$ | **$30686.37$** | **$+107.97$** | $-13.23$ | **$+94.74$** | **$+94.74$** |
| (3c) VED $k=1$ BBN Thin-Seam 2B Zener ($r_I=1$) | $-0.9306$ | $0.311608$ | $66.934$ | $0.02237$ | $0.11659$ | $148.00$ | $22.18$ | $32.67$ | $30507.87$ | $10.93$ | $8.10$ | **$30581.74$** | **$+3.34$** | $-18.91$ | **$-15.57$** | **$-13.57$** |
| (3d) VED $k=1$ BBN Thin-Seam 2B Zener ($r_0=1$) | $-0.9216$ | $0.311608$ | $66.852$ | $0.02237$ | $0.11625$ | $148.09$ | $21.98$ | $32.76$ | $30509.40$ | $11.61$ | $7.78$ | **$30583.53$** | **$+5.12$** | $-18.52$ | **$-13.40$** | **$-11.40$** |

### CAMB Profiled Cosmological, LSS, and Diagnostic Summary

| Model | $\ln(10^{10} A_s)$ | $n_s$ | $\tau_{\mathrm{reio}}$ | $A_{\mathrm{Planck}}$ | $A_{\mathrm{kSZ}}$ | $\sigma_8$ | $S_8$ | $\Delta\chi^2_{\mathrm{DR2}}$ | $\Delta\chi^2_{\mathrm{Pan}}$ | $\Delta\chi^2_{\mathrm{SH0ES}}$ | $\Delta\chi^2_{\mathrm{CC31}}$ | $\Delta\chi^2_{\mathrm{RSD9}}$ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (1) Planck 2018 flat $\Lambda$CDM baseline | $3.0467$ | $0.9659$ | $0.0569$ | $0.99947$ | $2.86$ | $0.8120$ | $0.8325$ | $+0.00$ | $+0.00$ | $+0.00$ | $+0.00$ | $+0.00$ |
| (2) VED $k=0$ Thin-Seam Pure Elastic | $3.0459$ | $0.9666$ | $0.0571$ | $1.00080$ | $5.32$ | $0.8098$ | $0.8253$ | $-7.80$ | $+0.44$ | $-1.30$ | $+0.04$ | $-0.32$ |
| (3a) VED $k=0$ Thin-Seam 2B Zener ($r_I=1$) | $3.0342$ | $0.9741$ | $0.0584$ | $0.99984$ | $9.48$ | $0.7844$ | $0.7994$ | $-20.94$ | $-1.30$ | $+8.97$ | $+0.36$ | $-1.72$ |
| (3b) VED $k=0$ Thin-Seam 2B Zener ($r_0=1$) | $3.0333$ | $0.9748$ | $0.0588$ | $0.99977$ | $9.69$ | $0.7814$ | $0.7964$ | $-21.15$ | $-1.16$ | $+10.38$ | $+0.40$ | $-1.70$ |
| (3c) VED $k=1$ BBN Thin-Seam 2B Zener ($r_I=1$) | $3.0389$ | $0.9715$ | $0.0579$ | $0.99853$ | $5.21$ | $0.7848$ | $0.7998$ | $-20.34$ | $-1.30$ | $+4.40$ | $+0.05$ | $-1.72$ |
| (3d) VED $k=1$ BBN Thin-Seam 2B Zener ($r_0=1$) | $3.0390$ | $0.9726$ | $0.0582$ | $0.99881$ | $5.13$ | $0.7822$ | $0.7972$ | $-21.03$ | $-1.16$ | $+5.31$ | $+0.07$ | $-1.71$ |

*CAMB diagnostic cross-checks (previously verified):* **(Diag A)** Literal Pure Elastic ($H_0=67.47, \omega_b=0.02215$, $\theta_*=0.0104103$): $\chi^2_{\mathrm{PR4}} = 30575.57$ ($\Delta\chi^2_{\mathrm{PR4}} = -2.83$). **(Diag B)** Unconstrained 23-parameter PR4 flat $\Lambda$CDM ($H_0=67.496, \Omega_{m,0}=0.311714, \omega_b=0.02222, \omega_c=0.11915$): $\chi^2_{\mathrm{PR4}} = 30574.58$ ($\Delta\chi^2_{\mathrm{PR4}} = -3.82$).

---

## 3. Part B — Patched Conformal-Newtonian CLASS Pre-Rec $p=3$ Verification & PR4 Gate

### Pre-Flight Verification Gates (`scripts/verify_class_ved_gates.py`)

| Gate | Check Description | Measured Result | Requirement | Status |
|:---|:---|:---|:---|:---|
| **Gate 1a** | Exact C-patch zero-limit (`ved_enable=1, all=0` vs `ved_enable=0`) | `TT=0.000e+00`, `EE=0.000e+00`, `TE=0.000e+00`, `pp=0.000e+00` ($\ell \in [2,2500]$) | $< 10^{-6}$ | **PASS** |
| **Gate 1b** | Patched Newtonian CLASS vs CAMB on Model (1) | `TT[30..2000]=1.66e-3`, `EE[30..2000]=2.89e-3`, `pp[8..400]=1.04e-3`, $r_d=147.097$ vs $147.093$ | $<3\times 10^{-3}$ TT/EE, $<2\times 10^{-2}$ $\phi\phi$ | **PASS** |
| **Gate 2a** | Exact flat closure & `pol` covariant conservation | $|H(a{=}1)/H_0 - 1| \le 2.22\times 10^{-16}$; $\max|-\frac{1}{3}\frac{d\rho_{\mathrm{pol}}}{d\ln a} - W_{\mathrm{pol}}|/W_{\mathrm{pol}} = 6.03\times 10^{-6}$ | Machine precision / $<10^{-4}$ | **PASS** |
| **Gate 2b** | Pure-RD ICs & Table 3 Part II physics cross-check | $\phi_{\mathrm{ini}}=0.69944, \psi_{\mathrm{ini}}=0.60112$ across $k=0.01\text{--}0.1\,\mathrm{Mpc}^{-1}$; $H_0=69.66\text{--}70.61$, $r_d=142.11\text{--}142.80$, $D_{\ell_6}^{TT}/D_{\ell_6}^{TT,\mathrm{Pl}}=1.0039$ | Exact pure-RD ICs & Table 3 match | **PASS** |
| **Gate 2c** | Tight-tolerance solver stability on converged VED optima | $|\chi^2(\mathrm{tol}=10^{-6}) - \chi^2(\mathrm{default})| \in [0.002, 0.012]$ across all 11 active CLASS VED models | $< 0.1$ | **PASS** |

### CLASS Planck PR4 + 5-Probe Combined Summary Table (Locked `100*theta_star = 1.044174`)

| Model | $\Omega_{m,0}$ | $H_0$ [km/s/Mpc] | $\omega_c$ | $r_d$ [Mpc] | `lowl.TT` | `lowlE` | `TTTEEE` | `lensing` | $\chi^2_{\mathrm{prior}}$ | $\chi^2_{\mathrm{PR4}}$ | **$\Delta\chi^2_{\mathrm{PR4}}$** | **$\Delta\chi^2_{\mathrm{late}}$** | **$\Delta\chi^2_{\mathrm{PR4+late}}$** | **$\Delta\mathrm{AIC}(k)$** | **$\Delta\mathrm{AIC}(k{+}2)$** |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (1\_CLASS) Planck 2018 flat $\Lambda$CDM | $0.315276$ | $67.351$ | $0.12000$ | $147.10$ | $23.28$ | $32.47$ | $30506.84$ | $8.59$ | $8.01$ | **$30579.20$** | **$+0.00$** | **$+0.00$** | **$+0.00$** | **$+0.00$** | **$+0.00$** |
| (2\_CLASS) VED $k=0$ Thin-Seam Pure Elastic | $0.311608$ | $67.480$ | $0.11910$ | $147.58$ | $22.82$ | $32.70$ | $30503.30$ | $8.41$ | $8.25$ | **$30575.48$** | **$-3.72$** | **$-8.85$** | **$-12.56$** | **$-12.56$** | **$-12.56$** |
| (2b\_CLASS) BBN Pure Elastic ($w=-1$, $(1{-}2\alpha)$-free) | $0.311608$ | $67.586$ | $0.11933$ | $147.28$ | $23.19$ | $32.52$ | $30504.61$ | $8.37$ | $8.07$ | **$30576.75$** | **$-2.45$** | **$-8.87$** | **$-11.32$** | **$-9.32$** | **$-9.32$** |
| (3c\_CLASS) Drag-Incl BBN 2B Zener ($\zeta_{\mathrm{sat}}, r_I=1$) | $0.311608$ | $66.932$ | $0.11658$ | $148.01$ | $22.22$ | $32.66$ | $30507.61$ | $11.22$ | $7.85$ | **$30581.57$** | **$+2.37$** | **$-17.93$** | **$-15.56$** | **$-13.56$** | **$-13.56$** |
| (3d\_CLASS) Drag-Incl BBN 2B Zener ($\zeta_{\mathrm{sat}}, r_0=1$) | $0.311608$ | $66.849$ | $0.11624$ | $148.10$ | $22.13$ | $32.69$ | $30509.08$ | $11.91$ | $7.80$ | **$30583.61$** | **$+4.41$** | **$-17.37$** | **$-12.96$** | **$-10.96$** | **$-10.96$** |
| (3e\_CLASS) Drag-Incl Bare-Frenkel BBN 2B Zener ($r_I=1$) | $0.311608$ | $66.923$ | $0.11654$ | $148.02$ | $22.19$ | $32.67$ | $30507.67$ | $11.24$ | $7.83$ | **$30581.60$** | **$+2.40$** | **$-17.88$** | **$-15.48$** | **$-13.48$** | **$-13.48$** |
| (3f\_CLASS) Drag-Incl Bare-Frenkel BBN 2B Zener ($r_0=1$) | $0.311608$ | $66.838$ | $0.11619$ | $148.12$ | $22.03$ | $32.73$ | $30509.12$ | $12.00$ | $7.92$ | **$30583.80$** | **$+4.61$** | **$-17.26$** | **$-12.65$** | **$-10.65$** | **$-10.65$** |
| (4a) Pre-Rec $p=3$ 2B Zener ($k=1, \Omega_m=0.3116, r_I=1$) | $0.311608$ | $69.749$ | $0.12858$ | $142.11$ | $24.58$ | $32.64$ | $30602.93$ | $9.10$ | $9.16$ | **$30678.41$** | **$+99.22$** | **$-39.90$** | **$+59.31$** | **$+61.31$** | **$+65.31$** |
| (4a) Pre-Rec $p=3$ 2B Zener ($k=1, \Omega_m=0.3116, r_0=1$) | $0.311608$ | $69.665$ | $0.12822$ | $142.20$ | $24.64$ | $32.61$ | $30604.44$ | $9.01$ | $9.21$ | **$30679.90$** | **$+100.71$** | **$-39.88$** | **$+60.83$** | **$+62.83$** | **$+66.83$** |
| (4b) Pre-Rec $p=3$ 2B Zener ($k=2, \Omega_m=0.303, r_I=1$) | $0.303000$ | $70.330$ | $0.12686$ | $142.52$ | $23.83$ | $32.99$ | $30613.87$ | $9.52$ | $8.89$ | **$30689.10$** | **$+109.91$** | **$-42.47$** | **$+67.44$** | **$+71.44$** | **$+75.44$** |
| (4b) Pre-Rec $p=3$ 2B Zener ($k=2, \Omega_m=0.303, r_0=1$) | $0.303000$ | $70.243$ | $0.12649$ | $142.60$ | $23.84$ | $32.90$ | $30617.43$ | $9.94$ | $8.87$ | **$30692.99$** | **$+113.79$** | **$-41.29$** | **$+72.50$** | **$+76.50$** | **$+80.50$** |
| (4b) Pre-Rec $p=3$ 2B Zener ($k=2, \Omega_m=0.299, r_I=1$) | $0.299000$ | $70.607$ | $0.12605$ | $142.71$ | $23.10$ | $33.28$ | $30622.13$ | $10.29$ | $9.07$ | **$30697.88$** | **$+118.69$** | **$-40.39$** | **$+78.30$** | **$+82.30$** | **$+86.30$** |
| (4b) Pre-Rec $p=3$ 2B Zener ($k=2, \Omega_m=0.299, r_0=1$) | $0.299000$ | $70.519$ | $0.12568$ | $142.80$ | $23.59$ | $33.21$ | $30626.18$ | $10.61$ | $9.81$ | **$30703.39$** | **$+124.19$** | **$-38.65$** | **$+85.54$** | **$+89.54$** | **$+93.54$** |

### CLASS Profiled Parameters & 5-Probe Late-Time Breakdown

| Model | $\ln(10^{10}A_s)$ | $n_s$ | $\tau_{\mathrm{reio}}$ | $A_{\mathrm{Planck}}$ | $A_{\mathrm{kSZ}}$ | $\sigma_8$ | $S_8$ | $\Delta\chi^2_{\mathrm{DR2}}$ | $\Delta\chi^2_{\mathrm{Pan}}$ | $\Delta\chi^2_{\mathrm{SH0ES}}$ | $\Delta\chi^2_{\mathrm{CC31}}$ | $\Delta\chi^2_{\mathrm{RSD9}}$ | $\Delta\chi^2_{\mathrm{tol=1e-6}}$ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (1\_CLASS) Planck 2018 flat $\Lambda$CDM | $3.0466$ | $0.9658$ | $0.0570$ | $0.99946$ | $1.96$ | $0.8123$ | $0.8328$ | $+0.00$ | $+0.00$ | $+0.00$ | $+0.00$ | $+0.00$ | $+0.0000$ |
| (2\_CLASS) VED $k=0$ Pure Elastic | $3.0462$ | $0.9672$ | $0.0572$ | $1.00078$ | $2.63$ | $0.8105$ | $0.8260$ | $-7.77$ | $+0.44$ | $-1.29$ | $+0.04$ | $-0.26$ | $+0.0000$ |
| (2b\_CLASS) BBN Pure Elastic ($w=-1$, $(1{-}2\alpha)$-free) | $3.0463$ | $0.9662$ | $0.0575$ | $0.99960$ | $2.06$ | $0.8101$ | $0.8256$ | $-6.65$ | $+0.44$ | $-2.33$ | $-0.04$ | $-0.29$ | $+0.0040$ |
| (3c\_CLASS) Drag-Incl BBN 2B Zener ($\zeta_{\mathrm{sat}}, r_I=1$) | $3.0385$ | $0.9716$ | $0.0580$ | $0.99845$ | $4.75$ | $0.7787$ | $0.7936$ | $-20.27$ | $-1.30$ | $+4.42$ | $+0.05$ | $-0.84$ | $+0.0099$ |
| (3d\_CLASS) Drag-Incl BBN 2B Zener ($\zeta_{\mathrm{sat}}, r_0=1$) | $3.0382$ | $0.9722$ | $0.0582$ | $0.99852$ | $4.53$ | $0.7758$ | $0.7906$ | $-20.95$ | $-1.16$ | $+5.34$ | $+0.07$ | $-0.67$ | $-0.0021$ |
| (3e\_CLASS) Drag-Incl Bare-Frenkel BBN 2B Zener ($r_I=1$) | $3.0388$ | $0.9718$ | $0.0581$ | $0.99850$ | $4.49$ | $0.7784$ | $0.7934$ | $-20.35$ | $-1.29$ | $+4.52$ | $+0.05$ | $-0.82$ | $+0.0099$ |
| (3f\_CLASS) Drag-Incl Bare-Frenkel BBN 2B Zener ($r_0=1$) | $3.0381$ | $0.9727$ | $0.0580$ | $0.99868$ | $4.52$ | $0.7754$ | $0.7903$ | $-21.03$ | $-1.13$ | $+5.47$ | $+0.07$ | $-0.64$ | $+0.0079$ |
| (4a) Pre-Rec $p=3$ ($k=1, r_I=1$) | $3.0118$ | $0.9670$ | $0.0571$ | $1.00363$ | $15.82$ | $0.8104$ | $0.8259$ | $-20.54$ | $-1.30$ | $-18.73$ | $+1.63$ | $-0.96$ | $+0.0100$ |
| (4a) Pre-Rec $p=3$ ($k=1, r_0=1$) | $3.0108$ | $0.9668$ | $0.0571$ | $1.00355$ | $16.32$ | $0.8070$ | $0.8224$ | $-21.10$ | $-1.16$ | $-18.26$ | $+1.70$ | $-1.07$ | $+0.0080$ |
| (4b) Pre-Rec $p=3$ ($k=2, \Omega_m=0.303, r_I=1$) | $3.0106$ | $0.9700$ | $0.0594$ | $1.00326$ | $16.67$ | $0.8053$ | $0.8093$ | $-20.43$ | $-1.41$ | $-21.66$ | $+2.06$ | $-1.03$ | $-0.0020$ |
| (4b) Pre-Rec $p=3$ ($k=2, \Omega_m=0.303, r_0=1$) | $3.0090$ | $0.9700$ | $0.0589$ | $1.00333$ | $16.88$ | $0.8017$ | $0.8057$ | $-19.68$ | $-1.45$ | $-21.26$ | $+2.14$ | $-1.04$ | $+0.0080$ |
| (4b) Pre-Rec $p=3$ ($k=2, \Omega_m=0.299, r_I=1$) | $3.0106$ | $0.9733$ | $0.0605$ | $1.00338$ | $16.26$ | $0.8037$ | $0.8023$ | $-17.53$ | $-1.32$ | $-22.85$ | $+2.30$ | $-0.99$ | $+0.0080$ |
| (4b) Pre-Rec $p=3$ ($k=2, \Omega_m=0.299, r_0=1$) | $3.0112$ | $0.9712$ | $0.0600$ | $1.00441$ | $17.61$ | $0.8002$ | $0.7989$ | $-16.15$ | $-1.44$ | $-22.49$ | $+2.38$ | $-0.96$ | $+0.0120$ |

---

## 4. Key Physical Conclusions

1. **Part A & Drag-Inclusive CLASS Cross-Check — BBN-Anchored Thin-Seam 2B Zener Wins Both Solvers and Is Independent of $(1-2\alpha)$:**
   Releasing $f_b = \zeta_{\mathrm{sat}}$ to the BBN anchor $\omega_b = 0.02237$ ($k=1$) collapses the Thin-Seam 2B Zener Planck PR4 penalty from $+86.37 / +107.97$ down to **$+3.34 / +5.12$** in drag-free CAMB PPF (Models 3c & 3d) and even lower to **$+2.37 / +4.41$** in drag-inclusive conformal-Newtonian CLASS (`3c_CLASS` & `3d_CLASS`, where HiLLiPoP TTTEEE is only $+0.77 / +2.24$ above `1_CLASS`!). Enabling the exact quadratic drag lowers $S_8$ further by $-0.006$ ($0.7998 \to 0.7936$ for $r_I=1$, $0.7972 \to 0.7906$ for $r_0=1$) while preserving the exact combined win: **$\Delta\chi^2_{\mathrm{PR4+late}} = -15.56$ ($\Delta\mathrm{AIC} = -13.56$)** for `3c_CLASS` (vs $-15.57$ in CAMB!) and **$-12.96$ ($\Delta\mathrm{AIC} = -10.96$)** for `3d_CLASS`. Removing the QED $(1-2\alpha)$ factor entirely via the bare-Frenkel threshold $\tau_{\mathrm{crit}} = 1/(2\pi) = 0.1591549431$ (`3e_CLASS` & `3f_CLASS`) produces virtually identical results: $\Delta\chi^2_{\mathrm{PR4}} = +2.40 / +4.61$, $\Delta\chi^2_{\mathrm{PR4+late}} = \mathbf{-15.48 / -12.65}$, $\Delta\mathrm{AIC} = \mathbf{-13.48 / -10.65}$, $S_8 = 0.7934 / 0.7903$.
2. **Pure Elastic Branch ($w \equiv -1$) Passes Both Solvers Cleanly (With or Without BBN Anchor):**
   Zero-parameter Model (2) ($f_b = \zeta_{\mathrm{sat}}$) beats Planck 2018 flat $\Lambda$CDM in both CAMB ($\Delta\chi^2_{\mathrm{PR4}} = -2.67$, $\Delta\chi^2_{\mathrm{PR4+late}} = -11.61$, $\Delta\mathrm{AIC} = -11.61$) and patched Newtonian CLASS ($\Delta\chi^2_{\mathrm{PR4,CLASS}} = -3.72$, $\Delta\chi^2_{\mathrm{PR4+late}} = -12.56$, $\Delta\mathrm{AIC} = -12.56$). Its $(1-2\alpha)$-free BBN-anchored counterpart `2b_CLASS` ($\omega_b = 0.02237$) similarly improves on Planck 2018 $\Lambda$CDM across both PR4 ($\Delta\chi^2_{\mathrm{PR4}} = -2.45$) and 5-probe late-time data ($\Delta\chi^2_{\mathrm{late}} = -8.87$, $\Delta\chi^2_{\mathrm{PR4+late}} = -11.32$, $\Delta\mathrm{AIC}(k=1) = -9.32$).
3. **Part B — Pre-Rec $p=3$ Triple-Junction Unpinning Wins Late-Time Probes ($-38.7$ to $-42.5$) but Fails the Full HiLLiPoP TTTEEE Gate ($+99.2$ to $+124.2$):**
   While the $p=3$ early radiation-seam fluid shrinks $r_d$ to $142.1\text{--}142.8\,\mathrm{Mpc}$, raises $H_0$ to $69.66\text{--}70.61\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$, lowers $S_8$ to $0.7989\text{--}0.8259$, and achieves massive 5-probe late-time improvements ($\Delta\chi^2_{\mathrm{late}} = -38.65$ to $-42.47$), its zero-shear ($\sigma_{\mathrm{pol}} = 0, \hat{c}_{s,\mathrm{pol}}^2 = 1/3$) pre-recombination energy injection ($\sim 6.5\%$ of $\rho_{\mathrm{tot}}$ near $z_{\mathrm{eq}}$) boosts intermediate-multipole radiation driving at peaks 2–4 ($\ell \sim 500\text{--}1200$) relative to peaks 1 and 6. Even after 20-parameter profile minimization (shifting $\ln(10^{10}A_s) \to 3.009\text{--}3.012$, $A_{\mathrm{Planck}} \to 1.0033\text{--}1.0044$, and $A_{\mathrm{kSZ}} \to 15.8\text{--}17.6$), HiLLiPoP TTTEEE imposes $+96.1$ to $+119.3$ (with low-$\ell$ TT/EE and PR4 lensing remaining within $+0.1$ to $+2.0$), yielding net combined $\Delta\chi^2_{\mathrm{PR4+late}} = +59.31$ to $+85.54$ ($\Delta\mathrm{AIC}(k) = +61.31$ to $+89.54$).
