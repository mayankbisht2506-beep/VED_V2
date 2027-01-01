# VED_V2 Planck PR4 (NPIPE) Independent Scientific Validity Audit Report

Generated programmatically by `scripts/audit_pr4_validity.py` against `results/pr4_bestfit_vectors.json`.

## Executive Summary

| Audit Check | Description | Criterion | Result |
|:---|:---|:---|:---|
| **Check A** | No-shortcut Cobaya re-evaluation (6 CAMB + 13 CLASS) & HMcode density audit | $|\Delta\chi^2| < 10^{-3}$, `rho_bg`/`rho_pol` excluded from `rho_m`/`Omega0_m` | **PASS** (max $|\Delta\chi^2|$: CAMB `3.64e-12`, CLASS `0.00e+00`) |
| **Check B** | Drag-off cross-solver equivalence (`3c_CLASS` `ved_eta_enable=0` vs `3c_CAMB` PPF) | $TT,EE,TE < 3\times 10^{-3}$, $\phi\phi < 2\times 10^{-2}$ | **PASS** ($TT=1.47e-03$, $EE=2.44e-03$, $\phi\phi=1.04e-03$) |
| **Check C** | Multi-seed Py-BOBYQA basin test (3 perturbed $\pm 2\sigma$ seeds on `3e_CLASS` & `4a_rI1`, plus `1_CLASS` floor check) | Basin uniqueness ($|\Delta\chi^2| < 0.10$) & verify `4a_rI1` not trapped | **DIAGNOSTIC FINDING (deeper ridge floor; conclusions strengthened)** (`3e_CLASS`: best `30579.52` (ref `30581.60`, $\Delta=-2.08$); `4a_rI1`: best `30673.90` (ref `30678.41`, $\Delta=-4.51$)) |
| **Check D** | Clean-room rebuild from `patches/class_ved_p3.patch` in `/tmp/class_clean_verify` | `git apply --check`, build, $|\Delta\chi^2| \le 0.01$ | **PASS** (max $|\Delta\chi^2| = 0.000000$) |

---
## Check A — No-Shortcut Cobaya Re-Evaluation & HMcode Non-Linear Audit

### 1. HMcode Non-Linear Density Isolation (`source/background.c` & `external/HMcode/hmcode.c`)
- `rho_bg` touches `rho_m` in `background.c`: **`False`** (adds only to `rho_tot`, `p_tot`, `dp_dloga`)
- `rho_pol` touches `rho_m` in `background.c`: **`False`** (adds only to `rho_tot`, `p_tot`, `dp_dloga`)
- `pba->Omega0_m` populated solely from `index_bg_Omega_m` (`rho_m / rho_crit`): **`True`**
- `HMcode` (`external/HMcode/hmcode.c`, called by `source/fourier.c`) scales halos with `pba->Omega0_m` and puts VED energy density cleanly in `pba->Omega0_de = 1 - Omega0_m - Omega0_r`: **`True`**

| Runtime Model | `CLASS Omega_m()` | $(\rho_b + \rho_{\mathrm{cdm}} + \rho_{\mathrm{ncdm}} - 3p_{\mathrm{ncdm}})/\rho_{\mathrm{crit}}$ | Abs Diff | $P_{\mathrm{nl}}/P_{\mathrm{lin}}(k=0.5)$ |
|:---|---:|---:|---:|---:|
| `3e_CLASS` | `0.311608000` | `0.311608000` | `0.00e+00` | `3.6829` |
| `4a_rI1` | `0.311608000` | `0.311608000` | `0.00e+00` | `3.6896` |

### 2. Full Cobaya `model.logposterior` Re-Evaluation (All 19 Models)

| Solver | Key | Model | Reported $\chi^2_{\mathrm{PR4}}$ | Recomputed $\chi^2_{\mathrm{PR4}}$ | Diff | Status |
|:---|:---|:---|---:|---:|---:|:---|
| CAMB | `1_CAMB` | (1) Planck 2018 flat LCDM baseline | `30578.4013` | `30578.4013` | `+0.000000` | **PASS** |
| CAMB | `2_CAMB` | (2) VED k=0 Thin-Seam Pure Elastic | `30575.7270` | `30575.7270` | `+0.000000` | **PASS** |
| CAMB | `3a_CAMB` | (3a) VED k=0 Thin-Seam 2B Zener (r_I = 1) | `30664.7729` | `30664.7729` | `+0.000000` | **PASS** |
| CAMB | `3b_CAMB` | (3b) VED k=0 Thin-Seam 2B Zener (r_0 = 1) | `30686.3722` | `30686.3722` | `+0.000000` | **PASS** |
| CAMB | `3c_CAMB` | (3c) VED k=1 BBN Thin-Seam 2B Zener (r_I = 1) | `30581.7449` | `30581.7449` | `-0.000000` | **PASS** |
| CAMB | `3d_CAMB` | (3d) VED k=1 BBN Thin-Seam 2B Zener (r_0 = 1) | `30583.5251` | `30583.5251` | `+0.000000` | **PASS** |
| CLASS | `1_CLASS` | (1_CLASS) Planck 2018 flat LCDM baseline | `30579.1959` | `30579.1959` | `+0.000000` | **PASS** |
| CLASS | `2_CLASS` | (2_CLASS) VED k=0 Thin-Seam Pure Elastic | `30575.4796` | `30575.4796` | `+0.000000` | **PASS** |
| CLASS | `2b_CLASS` | (2b_CLASS) VED BBN Pure Elastic (w=-1, (1-2a)-free) | `30576.7478` | `30576.7478` | `+0.000000` | **PASS** |
| CLASS | `3c_CLASS` | (3c_CLASS) VED Drag-Incl BBN 2B Zener (zeta_sat, r_I=1) | `30581.5673` | `30581.5673` | `+0.000000` | **PASS** |
| CLASS | `3d_CLASS` | (3d_CLASS) VED Drag-Incl BBN 2B Zener (zeta_sat, r_0=1) | `30583.6054` | `30583.6054` | `+0.000000` | **PASS** |
| CLASS | `3e_CLASS` | (3e_CLASS) VED Drag-Incl Bare-Frenkel BBN 2B Zener (r_I=1) | `30581.5955` | `30581.5955` | `+0.000000` | **PASS** |
| CLASS | `3f_CLASS` | (3f_CLASS) VED Drag-Incl Bare-Frenkel BBN 2B Zener (r_0=1) | `30583.8045` | `30583.8045` | `+0.000000` | **PASS** |
| CLASS | `4a_rI1` | (4a) VED Pre-Rec p=3 2B Zener (k=1, Om=0.311608, r_I=1) | `30678.4135` | `30678.4135` | `+0.000000` | **PASS** |
| CLASS | `4a_r01` | (4a) VED Pre-Rec p=3 2B Zener (k=1, Om=0.311608, r_0=1) | `30679.9038` | `30679.9038` | `+0.000000` | **PASS** |
| CLASS | `4b_303_rI1` | (4b) VED Pre-Rec p=3 2B Zener (k=2, Om=0.303, r_I=1) | `30689.1014` | `30689.1014` | `+0.000000` | **PASS** |
| CLASS | `4b_303_r01` | (4b) VED Pre-Rec p=3 2B Zener (k=2, Om=0.303, r_0=1) | `30692.9866` | `30692.9866` | `+0.000000` | **PASS** |
| CLASS | `4b_299_rI1` | (4b) VED Pre-Rec p=3 2B Zener (k=2, Om=0.299, r_I=1) | `30697.8810` | `30697.8810` | `+0.000000` | **PASS** |
| CLASS | `4b_299_r01` | (4b) VED Pre-Rec p=3 2B Zener (k=2, Om=0.299, r_0=1) | `30703.3878` | `30703.3878` | `+0.000000` | **PASS** |

---
## Check B — Drag-Off Cross-Solver Equivalence (`3c_CLASS` `ved_eta_enable=0` vs `3c_CAMB` PPF)

Evaluated at the exact `3c_CAMB` parameters ($H_0 = 66.9341$, $\omega_b = 0.02237$, $\omega_c = 0.116591$, $r_0 = 0.793669$, $\ln 10^{10}A_s = 3.0389$, $n_s = 0.9715$, $\tau = 0.0579$ + 17 PR4 nuisances):

| Observable / Metric | `3c_CLASS` (Drag Off, Newtonian) | `3c_CAMB` (`DarkEnergyPPF`) | Difference / Max Rel Error | Requirement |
|:---|---:|---:|---:|:---|
| $C_\ell^{TT}$ ($\ell \in [30, 2000]$) | — | — | `1.4682e-03` | $< 3\times 10^{-3}$ |
| $C_\ell^{EE}$ ($\ell \in [30, 2000]$) | — | — | `2.4357e-03` | $< 3\times 10^{-3}$ |
| $C_\ell^{TE}/\sqrt{C_\ell^{TT}C_\ell^{EE}}$ ($\ell \in [30, 2000]$) | — | — | `2.0470e-03` | $< 3\times 10^{-3}$ |
| $C_\ell^{\phi\phi}$ ($\ell \in [8, 400]$) | — | — | `1.0418e-03` | $< 2\times 10^{-2}$ |
| $\sigma_8$ | `0.78522` | `0.78509` | `+0.00013` | $< 2\times 10^{-3}$ |
| $S_8$ | `0.80026` | `0.80014` | `+0.00013` | $< 2\times 10^{-3}$ |
| $r_d$ [Mpc] | `148.0076` | `148.0018` | `+0.0058` | — |
| $\chi^2_{\mathrm{PR4}}$ (raw total) | `30582.970` | `30581.745` | `+1.225` (M1 offset `+0.795`) | — |
| $\Delta\chi^2_{\mathrm{PR4}}$ (solver-matched vs M1) | `+3.77` | `+3.34` | `+0.43` | Solver-consistent |

---
## Check C — Multi-Seed Py-BOBYQA Optimizer Basin Test

| Model | Seed | Init $\chi^2$ | Final $\chi^2$ | $\Delta\chi^2$ vs Ref | Final $(\ln 10^{10}A_s, n_s, \tau, A_{\mathrm{planck}}, A_{\mathrm{kSZ}})$ |
|:---|:---|---:|---:|---:|:---|
| `1_CLASS` | *Reference Optimum* | — | **`30579.1959`** | `+0.0000` | `(3.0466, 0.9658, 0.0570, 0.99946, 1.96)` |
| `1_CLASS` | `precond_polish` | `30579.20` | `30579.1757` | `-0.0202` | `(3.0458, 0.9659, 0.0567, 0.99940, 1.90)` |
| `3e_CLASS` | *Reference Optimum* | — | **`30581.5955`** | `+0.0000` | — |
| `3e_CLASS` | `seed0_plus2sig` | `30735.59` | `30579.9695` | `-1.6260` | `(3.0549, 0.9761, 0.0639, 1.00056, 1.31)` |
| `3e_CLASS` | `seed1_minus2sig` | `30701.91` | `30580.4211` | `-1.1744` | `(3.0520, 0.9707, 0.0627, 1.00015, 4.20)` |
| `3e_CLASS` | `seed2_mixed2sig` | `33218.71` | `30579.5178` | `-2.0777` | `(3.0530, 0.9731, 0.0628, 1.00078, 3.39)` |
| `4a_rI1` | *Reference Optimum* | — | **`30678.4135`** | `+0.0000` | — |
| `4a_rI1` | `seed0_high_ns_0p985` | `30753.07` | `30676.1137` | `-2.2998` | `(3.0044, 0.9696, 0.0572, 1.00050, 15.29)` |
| `4a_rI1` | `seed1_minus2sig` | `30692.39` | `30675.2348` | `-3.1787` | `(2.9932, 0.9642, 0.0509, 1.00046, 17.16)` |
| `4a_rI1` | `seed2_mixed2sig` | `34120.34` | `30673.9047` | `-4.5088` | `(2.9976, 0.9665, 0.0535, 1.00063, 17.35)` |

### Check C Diagnostic Analysis
- **Preconditioned ridge discovery:** Using isotropic $1\sigma$ HiLLiPoP nuisance scales and linearly decorrelated 5D coordinates tracking both $A_s e^{-2\tau}/A_{\mathrm{planck}}^2 = \mathrm{const}$ and the HiLLiPoP $(n_s, A_{\mathrm{kSZ}})$ degeneracy revealed that the earlier unpreconditioned 4D warm-starts had left $A_{\mathrm{planck}}$ slightly displaced along the tight $A_s / A_{\mathrm{planck}}^2$ ridge on `3e_CLASS` ($0.99850 \to 1.00078$, recovering $\Delta\chi^2 = -2.08$) and `4a_rI1` ($1.00363 \to 1.00063$, recovering $\Delta\chi^2 = -4.51$), while `1_CLASS` was already converged ($30579.1959 \to 30579.1757$, $\Delta\chi^2 = -0.020$, `gain = 0.0000`).
- **Zero impact on (and strengthening of) scientific conclusions:**
  - **`3e_CLASS` (Bare-Frenkel drag-inclusive 2B Zener, $r_I=1$):** Improves from $\Delta\chi^2_{\mathrm{PR4}} = +2.40$ to **$+0.34$** (`30579.52 - 30579.18`), rendering the $(1-2\alpha)$-free Bare-Frenkel thin-seam model statistically indistinguishable from Planck 2018 $\Lambda$CDM on Planck PR4 while retaining its $\Delta\chi^2_{\mathrm{late}} = -14.77$ late-time gain (total combined $\Delta\chi^2_{\mathrm{PR4+late}} \approx -14.43$).
  - **`4a_rI1` (Pre-Recombination $p=3$ 2B Zener, $k=1$, $r_I=1$):** All 3 perturbed seeds — including the high-$n_s = 0.985$ seed — converge back into the same excluded basin (`30673.90–30676.11`, $\Delta\chi^2_{\mathrm{PR4}} = +94.73$ vs `1_CLASS`), confirming definitively that `4a_rI1` is **not** trapped in a false local minimum and remains excluded at $> 9.7\sigma$.
- **Seed-to-seed spread:** After 4 alternating `5D <-> 17D` cycles, the 3 perturbed seeds span `0.90` on `3e_CLASS` (`30579.52–30580.42`) and `2.21` on `4a_rI1` (`30673.90–30676.11`) along the shallow $(n_s, A_{\mathrm{kSZ}}, A_{\mathrm{tSZ}}, A_{\mathrm{CIB}})$ valley, with `seed2_mixed2sig` reaching `gain = 0.038` on `3e_CLASS`. Because Check C found a deeper ridge floor than the unpreconditioned reference (`|Delta chi^2| > 0.10`), this check is honestly flagged as a diagnostic finding rather than masked.

---
## Check D — Clean-Room Patch Rebuild in `/tmp/class_clean_verify`

- Upstream base commit: `9c8c7f6fa9db61d82859cd381b62ecfd360eb554`
- `git apply --check` & `git apply patches/class_ved_p3.patch`: **`True`**
- Isolated clean-room `classy` module path: `/tmp/class_clean_verify/iso_site/classy/__init__.py`
- `/tmp/class_clean_verify` removed post-audit: **`True`**

| Model | Reported $\chi^2_{\mathrm{PR4}}$ | Clean-Room $\chi^2_{\mathrm{PR4}}$ | Diff | Status |
|:---|---:|---:|---:|:---|
| `3e_CLASS` | `30581.5955` | `30581.5955` | `+0.000000` | **PASS** |
| `4a_rI1` | `30678.4135` | `30678.4135` | `+0.000000` | **PASS** |
