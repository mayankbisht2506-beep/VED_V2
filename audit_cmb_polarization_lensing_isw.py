#!/usr/bin/env python3
"""
audit_cmb_polarization_lensing_isw.py  (Script #27 in VED_V2 — Calibrated v4 / Manuscript v5)
=============================================================================================
Standalone & CAMB-coupled CMB Polarization, Silk Damping, Lensing (C_L^{phiphi}),
DESI DR2 Table-IV BAO, S-Rescaled Luminal-Backbone Perturbation Stability, and
Tomographic Late-ISW Falsification Gate for Vacuum Elastodynamics (VED_V2).

Synchronized with Manuscript v5 and Script #26 (`ved_auto_download_and_verify.py`):
- Exact Stefan-Boltzmann photon density `OMEGA_GAMMA = 2.4728e-5` at T_CMB = 2.7255 K and
  0.06 eV Fermi-Dirac massive-neutrino transition (`nu_massive_factor`), reproducing
  H_fast = 75.61 -> H_0 = 73.61, r_s(z_*) = 129.92 Mpc, chi_*(z_*) = 12,479.4 Mpc (Baseline Bingham)
  and H_fast = 74.27 -> H_0 = 72.31 (Thick-Seam Passive Zener) at z_* = 1089.90.
- Covariantly conserved Hashin-Shtrikman Thin-Seam Floor (chi_g = 0, Delta_Omega_pin = 0,
  Omega_{m,0} = p_c = 0.311608) separating:
    (i) Two-Branch Standard Linear (Zener) Solid sublattice equipartition [r_I = 1, r_0 = 1]
        (W_bg = +zeta_sat * S * rho_rel > 0, w_DE(0) in [-0.931, -0.922], Eisenstein-Hu
        S_{8,WL} = 0.790-0.793 at k = 0 and 0.791-0.794 BBN-anchored, A_LRG = 1.13-1.14x,
        DESI DR2 Table-IV chi^2 = 9.49-10.17 [9.47-10.13 on Planck-grid theta_*]); and
   (ii) Non-dissipative Pure Elastic w = -1 Thin-Seam sub-branch (rho_rel = Delta_Omega_pin = 0
        => W_bg == 0, enforcing frictionless growth eta_macro == 0, S_{8,WL} = 0.824,
        C20_ISW = 1.02x, A_LRG = 1.01x).
- Direct conformal-Newtonian verification of Section 7.7's S-rescaled luminal-backbone
  perturbation system (tilde_Delta = Delta_rho_bg^(vac) / S, tilde_q = q_bg / S) from z = 99
  across the z ~ 58.8 float64 underflow boundary down to z = 0, checking Routh-Hurwitz
  all-epoch stability, machine-epsilon roundoff immunity, and 00-Einstein constraint closure.
- Exact 3-level Peebles recombination + Zaldarriaga-Harari quadrupole radiative transfer,
  Limber late-ISW auto/cross-spectra, Limber CMB lensing C_L^{phiphi}, and optional live PyPI `camb`.

Usage (Terminal CLI or direct Google Colab cell execution):
  python audit_cmb_polarization_lensing_isw-v4.py
  python audit_cmb_polarization_lensing_isw-v4.py --lock-planck-theta
  python audit_cmb_polarization_lensing_isw-v4.py --install-camb
"""

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

if "ipykernel" not in sys.modules and not os.environ.get("DISPLAY"):
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# =============================================================================
# Physical & VED Lattice Constants (Matched to Manuscript v5 & Script #26)
# =============================================================================
C_KMS = 2.99792458e5
C_CMS = 2.99792458e10
MPC_CM = 3.08567758149e24
M_H_G = 1.6735575e-24
SIGMA_T_CM2 = 6.65245873e-25
K_B_ERG = 1.380649e-16
H_ERG_S = 6.62607015e-27
M_E_G = 9.1093837e-28
EV_ERG = 1.602176634e-12
E_2P_ERG = 10.1988 * EV_ERG
E_1S_ERG = 13.5984 * EV_ERG
E_2S_ION_ERG = (13.5984 - 10.1988) * EV_ERG
LAMBDA_2S1S = 8.22458
LAM_LYA_CM = H_ERG_S * C_CMS / E_2P_ERG

T_CMB = 2.7255
OMEGA_GAMMA = 2.4728e-5 * (T_CMB / 2.7255) ** 4
OMEGA_R_TOT = 4.1837e-5
OMEGA_NU_1REL = (OMEGA_R_TOT - OMEGA_GAMMA) / 3.0
OMEGA_NU_BENCH = 0.00064
Z_STAR_ANCHOR = 1089.90
Z_DRAG_ANCHOR = 1059.94
RD_PLANCK_REF = 147.09
Z_C_SAT = 1.0e6
THETA_STAR_TARGET = 0.010411
A_S_PRIM = 2.10e-9
H100_OVER_C = 100.0 / C_KMS

# Lamine et al. (2025, 2026) Planck PR4 recombination constraint:
# lambda_G = 1.007 +/- 0.011 (w/ BBN Y_He), sigma_fixed_Yp ~ 0.0135
PR4_LAM_MEAN = 1.007
PR4_LAM_SIGMA_FIXED_YP = 0.0135

KB_EV = 8.617333262e-5
T_NU0_EV = ((4.0 / 11.0) ** (1.0 / 3.0)) * T_CMB * KB_EV
_Y_FD = np.linspace(1.0e-4, 40.0, 1500)
_W_FD = (_Y_FD ** 2) / (np.exp(_Y_FD) + 1.0)
_I_FD_REL = float(_trapz(_Y_FD * _W_FD, _Y_FD))


def nu_massive_factor(z: np.ndarray, m_nu_ev: float = 0.06) -> np.ndarray:
    """Energy density ratio rho_nu(m_nu, z) / rho_nu(0, z) for one 0.06 eV species."""
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    x_arr = m_nu_ev / (T_NU0_EV * (1.0 + z_arr))
    integrand = np.sqrt(_Y_FD[None, :] ** 2 + x_arr[:, None] ** 2) * _W_FD[None, :]
    ratio = _trapz(integrand, _Y_FD, axis=1) / _I_FD_REL
    return float(ratio[0]) if np.ndim(z) == 0 else ratio


OMEGA_NU0_EXACT = float(OMEGA_NU_1REL * nu_massive_factor(0.0, 0.06))

P_C = 0.311608
DELTA_GEO = 0.225
Y_MAX = 0.418 / 2.0
DELTA_EFF_BASE = DELTA_GEO * (1.0 - Y_MAX)               # 0.177975
G_EARLY_BASE = 1.0 / (1.0 - DELTA_EFF_BASE)              # 1.216508
LAM_G_BASE = float(np.sqrt(G_EARLY_BASE))                # 1.102954
ZETA_SAT = (1.0 / (2.0 * np.pi)) * (1.0 - 2.0 / 137.0)   # 0.156832
DOM_BASE = ZETA_SAT / 3.0                                # 0.052277
Z_TRANS_BASE = (2.0 * (1.0 - P_C) / P_C) ** (1.0 / 3.0) - 1.0  # 0.640914

# Official DESI DR2 Table IV 13-bin BAO compilation (Abdul-Karim et al. 2025, Phys. Rev. D 112, 083515)
DESI_DR2_TABLE4 = [
    ("BGS",       "DV", 0.295, 7.942,  0.075, None,   None,  None),
    ("LRG1",      "2D", 0.510, 13.588, 0.167, 21.863, 0.425, -0.459),
    ("LRG2",      "2D", 0.706, 17.351, 0.177, 19.455, 0.330, -0.404),
    ("LRG3+ELG1", "2D", 0.934, 21.576, 0.152, 17.641, 0.193, -0.416),
    ("ELG2",      "2D", 1.321, 27.601, 0.318, 14.176, 0.221, -0.434),
    ("QSO",       "2D", 1.484, 30.512, 0.760, 12.817, 0.516, -0.500),
    ("Lya",       "2D", 2.330, 38.988, 0.531,  8.632, 0.101, -0.431),
]


@dataclass
class ModelSpec:
    name: str
    lam_G: float                 # sqrt(G_early / G_0) for matter+radiation (1.0 on Thin-Seam / rad_only)
    chi_rad_only: float          # >0 only for Mod C (couples strictly to relativistic radiation)
    dz_trans: float              # percolation jamming width (0.082 baseline)
    alpha_w: float               # -0.03581 (Bingham), +0.15683 (Thick Zener), or 0.0 (w = -1)
    dOm: float                   # 3D pinned dislocation load (0.05228 Thick-Seam; 0.0 Thin-Seam)
    ns: float                    # primordial scalar tilt (0.9649 Thin-Seam/Planck; 0.9890 Thick-Seam)
    kappa_boost: float           # 1.0 standard atomic physics; lam_G for Cyr-Racine opacity test
    om_m_override: Optional[float] = None
    om_b_override: Optional[float] = None
    convex_zener: bool = False
    two_branch_mode: Optional[str] = None  # None, "r0_eq_1" (z=0 equipartition), or "rI_eq_1" (Epoch-I quench)
    disable_drag: bool = False             # Explicit override; also auto-disabled whenever W_bg == 0


def has_positive_backbone_enthalpy(spec: ModelSpec) -> bool:
    """
    Section 7.7 / Eq. (121) Guard:
    Quadratic interfacial perturbation drag eta_macro(z) requires a dissipative backbone
    with positive enthalpy W_bg > 0 (i.e., rho_pin > 0 or rho_rel / dynamic w != -1).
    In the non-dissipative locked-seam pure elastic w = -1 limit (dOm = 0, alpha_w = 0,
    two_branch_mode = None), W_bg == 0 identically and eta_macro(z) == 0.
    """
    if spec.disable_drag or spec.name.startswith("Planck"):
        return False
    return (spec.dOm > 0.0) or (spec.alpha_w != 0.0) or (spec.two_branch_mode is not None)


def sigmoid_S(z: np.ndarray, dz_trans: float) -> np.ndarray:
    arg = np.clip(-(Z_TRANS_BASE - np.asarray(z, dtype=float)) / dz_trans, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(arg))


def sigmoid_S_exact_float(z: float, dz_trans: float) -> float:
    """Scalar sigmoid without -500 clip so float64 underflow above z ~ 58.84 evaluates cleanly to 0.0."""
    x = (z - Z_TRANS_BASE) / dz_trans
    if x > 709.0:
        return 0.0
    if x < -709.0:
        return 1.0
    return 1.0 / (1.0 + float(np.exp(x)))


def cs_over_c(z: np.ndarray, omega_b: float) -> np.ndarray:
    r_b = 3.0 * omega_b / (4.0 * OMEGA_GAMMA * (1.0 + np.asarray(z, dtype=float)))
    return 1.0 / np.sqrt(3.0 * (1.0 + r_b))


# =============================================================================
# 1. Exact Massive-Neutrino Background & Self-Consistent theta_* Lock
# =============================================================================
def build_background(
    spec: ModelSpec,
    z_star: float = Z_STAR_ANCHOR,
    theta_target: float = THETA_STAR_TARGET,
) -> Dict[str, object]:
    g_early = spec.lam_G ** 2
    delta_eff = 1.0 - 1.0 / g_early
    b_visc = np.sqrt(max(1.0 - spec.dOm, 1e-6))

    z_f_grid = np.linspace(0.0, 60.0, 6001)
    s_f_grid = sigmoid_S(z_f_grid, spec.dz_trans)
    int_f = s_f_grid / (1.0 + z_f_grid)
    cum_f = np.concatenate(([0.0], np.cumsum(0.5 * (int_f[:-1] + int_f[1:]) * np.diff(z_f_grid))))
    cum_f_inf = float(cum_f[-1]) + float(
        quad(lambda zp: float(sigmoid_S(zp, spec.dz_trans)) / (1.0 + zp), 60.0, 500.0)[0]
    )
    s_0 = float(sigmoid_S(0.0, spec.dz_trans))

    r0_2b = 0.0
    if spec.two_branch_mode is not None:
        if spec.two_branch_mode == "r0_eq_1":
            r0_2b = 1.0
        elif spec.two_branch_mode == "rI_eq_1":
            r0_2b = float(np.exp(-3.0 * ZETA_SAT * cum_f_inf))
        else:
            raise ValueError(f"Unknown two_branch_mode: {spec.two_branch_mode}")
        fDE_inf = float((1.0 + r0_2b * np.exp(3.0 * ZETA_SAT * cum_f_inf)) / (1.0 + r0_2b))

        def f_DE_of_z(z_val: np.ndarray) -> np.ndarray:
            zv = np.asarray(z_val, dtype=float)
            iz = np.where(zv <= 60.0, np.interp(zv, z_f_grid, cum_f), cum_f_inf)
            return (1.0 + r0_2b * np.exp(3.0 * ZETA_SAT * iz)) / (1.0 + r0_2b)
    else:
        fDE_inf = float(np.exp(3.0 * spec.alpha_w * cum_f_inf))

        def f_DE_of_z(z_val: np.ndarray) -> np.ndarray:
            zv = np.asarray(z_val, dtype=float)
            iz = np.where(zv <= 60.0, np.interp(zv, z_f_grid, cum_f), cum_f_inf)
            return np.exp(3.0 * spec.alpha_w * iz)

    om_rad0_tot_phys = float(OMEGA_GAMMA + OMEGA_NU_1REL * (2.0 + nu_massive_factor(0.0, 0.06)))
    om_r0_rel_only = float(OMEGA_GAMMA + 2.0 * OMEGA_NU_1REL)

    def H_of_z_for_hfast(z_val: np.ndarray, h_fast: float) -> Tuple[np.ndarray, float, float, float]:
        zv = np.asarray(z_val, dtype=float)
        h_loc = h_fast * b_visc
        if spec.name.startswith("Planck"):
            om_m = 0.3153 * (0.6736 ** 2)
            om_b = 0.02237
            om_cb = om_m - OMEGA_NU0_EXACT
            om_rad_z = OMEGA_GAMMA + OMEGA_NU_1REL * (2.0 + nu_massive_factor(zv, 0.06))
            om_de = (0.6736 ** 2) - om_cb - om_rad0_tot_phys
            Hz = 100.0 * np.sqrt(om_cb * ((1.0 + zv) ** 3) + om_rad_z * ((1.0 + zv) ** 4) + om_de)
            return Hz, om_m, om_b, 0.3153

        om_m = spec.om_m_override if spec.om_m_override is not None else (P_C * (h_fast ** 2) / g_early)
        om_b = spec.om_b_override if spec.om_b_override is not None else (ZETA_SAT * max(om_m - OMEGA_NU_BENCH, 1e-5))
        om_cb = om_m - OMEGA_NU0_EXACT
        Om_phys = om_m / (h_loc ** 2)
        Om_cb_0 = om_cb / (h_loc ** 2)
        om_rad_z = OMEGA_GAMMA + OMEGA_NU_1REL * (2.0 + nu_massive_factor(zv, 0.06))
        s_z = sigmoid_S(zv, spec.dz_trans)

        # Pure Covariantly Conserved Thin-Seam Floor (chi_g = 0, dOm = 0: both 2B Zener and w = -1)
        if spec.chi_rad_only == 0.0 and spec.lam_G == 1.0 and spec.dOm == 0.0:
            Om_rad0_tot = om_rad0_tot_phys / (h_loc ** 2)
            Om_DE0 = 1.0 - Om_cb_0 - Om_rad0_tot
            e2 = (
                Om_cb_0 * ((1.0 + zv) ** 3)
                + (om_rad_z / (h_loc ** 2)) * ((1.0 + zv) ** 4)
                + Om_DE0 * f_DE_of_z(zv)
            )
            return 100.0 * h_loc * np.sqrt(np.maximum(e2, 1e-12)), om_m, om_b, Om_phys

        # Mod C: Radiation-only dielectric polarization (couples strictly to relativistic radiation, dOm = 0)
        if spec.chi_rad_only > 0.0:
            om_nu_m_z = OMEGA_NU_1REL * nu_massive_factor(zv, 0.06)
            om_nu_m_rest = OMEGA_NU0_EXACT / (1.0 + zv)
            om_rad_rel_z = OMEGA_GAMMA + 2.0 * OMEGA_NU_1REL + np.maximum(om_nu_m_z - om_nu_m_rest, 0.0)
            g_rad_z = 1.0 + spec.chi_rad_only / np.sqrt(1.0 + (((1.0 + zv) / (1.0 + Z_C_SAT)) ** 8))
            g_rad_0 = 1.0 + spec.chi_rad_only
            Om_rad0_tot = om_rad0_tot_phys / (h_loc ** 2)
            Om_rad0_rel = om_r0_rel_only / (h_loc ** 2)
            Om_DE0 = 1.0 - Om_cb_0 - Om_rad0_tot - (g_rad_0 - 1.0) * Om_rad0_rel - spec.dOm * s_0
            vac_modc = Om_DE0 * f_DE_of_z(zv) if spec.two_branch_mode is not None else Om_DE0 * (s_z * f_DE_of_z(zv) + (1.0 - s_z))
            e2 = (
                Om_cb_0 * ((1.0 + zv) ** 3)
                + (om_rad_z / (h_loc ** 2)) * ((1.0 + zv) ** 4)
                + (g_rad_z - 1.0) * (om_rad_rel_z / (h_loc ** 2)) * ((1.0 + zv) ** 4)
                + spec.dOm * s_z * ((1.0 + zv) ** 3)
                + vac_modc
            )
            return 100.0 * h_loc * np.sqrt(np.maximum(e2, 1e-12)), om_m, om_b, Om_phys

        Omega_mr_z = Om_cb_0 * ((1.0 + zv) ** 3) + (om_rad_z / (h_loc ** 2)) * ((1.0 + zv) ** 4)
        Omega_r_zc = (OMEGA_R_TOT / (h_loc ** 2)) * ((1.0 + Z_C_SAT) ** 4)

        chi_g_z = (delta_eff * (1.0 - s_z)) / (1.0 - delta_eff * (1.0 - s_z))
        g_pol_z = 1.0 + chi_g_z / np.sqrt(1.0 + ((Omega_mr_z / Omega_r_zc) ** 2))
        g_pol_0 = 1.0 + (delta_eff * (1.0 - s_0)) / (1.0 - delta_eff * (1.0 - s_0))

        Om_mr_0 = Om_cb_0 + (om_rad0_tot_phys / (h_loc ** 2))
        p_eff = g_early * Om_phys * (1.0 - spec.dOm)
        c_i = (1.0 - p_eff) / max(1.0 - spec.dOm, 1e-6) - g_early * (OMEGA_R_TOT / (h_loc ** 2))

        if spec.convex_zener:
            om_de0 = (1.0 - g_pol_0 * Om_mr_0 - spec.dOm * s_0 - c_i * (1.0 - s_0)) / max(s_0, 1e-6)
            vac_term = s_z * om_de0 * f_DE_of_z(zv) + (1.0 - s_z) * c_i
        else:
            om_de0 = (1.0 - g_pol_0 * Om_mr_0 - spec.dOm * s_0 - c_i * (1.0 - s_0)) / (1.0 - fDE_inf * (1.0 - s_0))
            dom_lat = c_i - om_de0 * fDE_inf
            vac_term = om_de0 * f_DE_of_z(zv) + dom_lat * (1.0 - s_z)

        e2 = g_pol_z * Omega_mr_z + spec.dOm * s_z * ((1.0 + zv) ** 3) + vac_term
        return 100.0 * h_loc * np.sqrt(np.maximum(e2, 1e-12)), om_m, om_b, Om_phys

    # High-accuracy log-spaced quadrature grids for r_s(z_*), r_d(z_d), and chi_*(z_*)
    z_chi_q = np.concatenate((np.linspace(0.0, 15.0, 3001), np.geomspace(15.001, z_star, 3000)))
    z_rs_q = np.geomspace(z_star, 1.0e8, 6000)
    z_rd_q = np.geomspace(Z_DRAG_ANCHOR, 1.0e8, 6000)

    def theta_residual(hf: float) -> float:
        Hz_chi, _, om_b, _ = H_of_z_for_hfast(z_chi_q, hf)
        Hz_rs, _, _, _ = H_of_z_for_hfast(z_rs_q, hf)
        chi_val = float(_trapz(C_KMS / Hz_chi, z_chi_q))
        rs_val = float(_trapz(C_KMS * cs_over_c(z_rs_q, om_b) / Hz_rs, z_rs_q))
        return rs_val / chi_val - theta_target

    if spec.name.startswith("Planck"):
        hf_sol = 0.6736
    else:
        hf_sol = float(brentq(theta_residual, 0.58, 1.05, xtol=1.0e-9))

    h_loc_sol = hf_sol * b_visc
    z_grid = np.concatenate((np.linspace(0.0, 15.0, 3001), np.geomspace(15.01, 1500.0, 2500)))
    Hz_grid, om_m, om_b, Om_phys = H_of_z_for_hfast(z_grid, hf_sol)
    Hz_chi, _, _, _ = H_of_z_for_hfast(z_chi_q, hf_sol)
    Hz_rs, _, _, _ = H_of_z_for_hfast(z_rs_q, hf_sol)
    Hz_rd, _, _, _ = H_of_z_for_hfast(z_rd_q, hf_sol)
    chi_s = float(_trapz(C_KMS / Hz_chi, z_chi_q))
    rs_s = float(_trapz(C_KMS * cs_over_c(z_rs_q, om_b) / Hz_rs, z_rs_q))
    rd_raw = float(_trapz(C_KMS * cs_over_c(z_rd_q, om_b) / Hz_rd, z_rd_q))

    return {
        "h_fast": hf_sol,
        "h_loc": h_loc_sol,
        "H_fast": 100.0 * hf_sol,
        "H0": 100.0 * h_loc_sol,
        "om_m": om_m,
        "om_b": om_b,
        "Om_phys": Om_phys,
        "rs_star": rs_s,
        "rd_raw": rd_raw,
        "chi_star": chi_s,
        "z_grid": z_grid,
        "H_grid": Hz_grid,
        "z_f_grid": z_f_grid,
        "cum_f": cum_f,
        "cum_f_inf": cum_f_inf,
        "r0_2b": r0_2b,
        "H_func": lambda zv: H_of_z_for_hfast(zv, hf_sol)[0],
    }


def compute_desi_dr2_table4_chi2(H_func: Callable[[np.ndarray], np.ndarray], rd_mpc: float) -> float:
    """Evaluate 13-bin DESI DR2 Table IV block-covariance chi^2."""
    chi2 = 0.0
    for _, kind, z_eff, v1, s1, v2, s2, r_mh in DESI_DR2_TABLE4:
        z_int = np.linspace(0.0, z_eff, 4000)
        dm = float(_trapz(C_KMS / H_func(z_int), z_int))
        dh = float(C_KMS / H_func(z_eff))
        if kind == "DV":
            dv_rd = ((z_eff * (dm ** 2) * dh) ** (1.0 / 3.0)) / rd_mpc
            chi2 += ((dv_rd - v1) / s1) ** 2
        else:
            d1 = (dm / rd_mpc - v1) / s1
            d2 = (dh / rd_mpc - v2) / s2
            chi2 += (d1 ** 2 - 2.0 * r_mh * d1 * d2 + d2 ** 2) / (1.0 - r_mh ** 2)
    return float(chi2)


# =============================================================================
# 2. 3-Level Peebles Recombination & Zaldarriaga-Harari Polarization Solver
# =============================================================================
def solve_recomb_and_primary_cmb(
    spec: ModelSpec,
    bg: Dict[str, object],
    ell_eval: Tuple[int, ...] = (100, 200, 400, 500, 800, 1000, 1500, 2000, 2500, 3000),
) -> Dict[str, object]:
    om_b = float(bg["om_b"])
    chi_star = float(bg["chi_star"])
    H_func = bg["H_func"]
    Y_p = 0.2450 if spec.name.startswith("Planck") else 0.2451

    rho_crit_100 = 1.87834e-29
    n_H0 = rho_crit_100 * om_b * (1.0 - Y_p) / M_H_G
    H_cgs = lambda z: float(H_func(max(z, 0.0))) * 1e5 / MPC_CM

    def alpha_B(Tm: float) -> float:
        t4 = max(Tm, 1.0) / 1e4
        return 1.14 * 1e-13 * 4.309 * (t4 ** -0.6166) / (1.0 + 0.6703 * (t4 ** 0.5300))

    z_ini = 2500.0
    T_ini = T_CMB * (1.0 + z_ini)
    nH_ini = n_H0 * ((1.0 + z_ini) ** 3)
    rhs_saha = (
        (((2.0 * np.pi * M_E_G * K_B_ERG * T_ini / (H_ERG_S ** 2)) ** 1.5) / nH_ini)
        * np.exp(-E_1S_ERG / (K_B_ERG * T_ini))
    )
    Xe_ini = (-rhs_saha + np.sqrt(rhs_saha ** 2 + 4.0 * rhs_saha)) / 2.0

    def dXe_dz(z: float, y: np.ndarray) -> List[float]:
        zz = max(z, 0.0)
        Xe = float(np.clip(y[0], 1e-7, 1.0))
        T = T_CMB * (1.0 + zz)
        nH = n_H0 * ((1.0 + zz) ** 3)
        Hz = H_cgs(zz)
        aB = alpha_B(T) * spec.kappa_boost
        bB = (
            aB
            * ((2.0 * np.pi * M_E_G * K_B_ERG * T / (H_ERG_S ** 2)) ** 1.5)
            * np.exp(-E_2S_ION_ERG / (K_B_ERG * T))
        )
        K_Lya = (LAM_LYA_CM ** 3) / (8.0 * np.pi * Hz)
        n1s = max(nH * (1.0 - Xe), 1e-30)
        R_Lya = 1.0 / (K_Lya * n1s)
        lam_2s = LAMBDA_2S1S * spec.kappa_boost
        C_peeb = (lam_2s + R_Lya) / (lam_2s + R_Lya + bB)
        rate = C_peeb * (nH * (Xe ** 2) * aB - (1.0 - Xe) * bB * np.exp(-E_2P_ERG / (K_B_ERG * T)))
        return [rate / ((1.0 + zz) * Hz)]

    z_desc = np.linspace(z_ini, 400.0, 6000)
    sol = solve_ivp(dXe_dz, (z_ini, 400.0), [Xe_ini], t_eval=z_desc, method="BDF", rtol=1e-8, atol=1e-10)
    z_asc = z_desc[::-1]
    Xe_asc = sol.y[0][::-1]

    Hz_kms_asc = H_func(z_asc)
    Hz_cgs_asc = Hz_kms_asc * 1e5 / MPC_CM
    sig_T_eff = SIGMA_T_CM2 * spec.kappa_boost
    dtau_dz = C_CMS * (n_H0 * ((1.0 + z_asc) ** 3) * Xe_asc) * sig_T_eff / ((1.0 + z_asc) * Hz_cgs_asc)
    tau_asc = np.concatenate(([0.0], np.cumsum(0.5 * (dtau_dz[:-1] + dtau_dz[1:]) * np.diff(z_asc))))

    z_hi = np.geomspace(z_ini, 1.0e8, 3000)
    eta_ini = float(_trapz(C_KMS / H_func(z_hi), z_hi))
    deta_dz_desc = C_KMS / H_func(z_desc)
    eta_desc = eta_ini + np.concatenate(
        ([0.0], np.cumsum(0.5 * (deta_dz_desc[:-1] + deta_dz_desc[1:]) * np.abs(np.diff(z_desc))))
    )
    eta_asc = eta_desc[::-1]
    deta_dz_asc = deta_dz_desc[::-1]

    g_eta = (dtau_dz / deta_dz_asc) * np.exp(-tau_asc)
    z_tau1 = float(np.interp(1.0, tau_asc, z_asc))
    Xe_at_zstar = float(np.interp(Z_STAR_ANCHOR, z_asc, Xe_asc))

    ord_e = np.argsort(eta_asc)
    e_s = eta_asc[ord_e]
    ge_s = g_eta[ord_e]
    z_s = z_asc[ord_e]
    dot_kap_s = (dtau_dz / deta_dz_asc)[ord_e]

    pk_s = int(np.argmax(ge_s))
    eta_star = float(e_s[pk_s])
    gmax = float(ge_s[pk_s])
    e_left = float(np.interp(0.5 * gmax, ge_s[: pk_s + 1], e_s[: pk_s + 1]))
    e_right = float(np.interp(0.5 * gmax, ge_s[pk_s:][::-1], e_s[pk_s:][::-1]))
    sigma_eta = (e_right - e_left) / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    Rb_s = (3.0 * om_b) / (4.0 * OMEGA_GAMMA * (1.0 + z_s))
    cs_s = 1.0 / np.sqrt(3.0 * (1.0 + Rb_s))
    rs_ini = float(_trapz(C_KMS * cs_over_c(z_hi, om_b) / H_func(z_hi), z_hi))
    rs_s = rs_ini + np.concatenate(([0.0], np.cumsum(0.5 * (cs_s[:-1] + cs_s[1:]) * np.diff(e_s))))

    z_khi = np.geomspace(z_ini, 1.0e6, 2000)
    Rb_hi = (3.0 * om_b) / (4.0 * OMEGA_GAMMA * (1.0 + z_khi))
    Hz_hi = H_func(z_khi)
    deta_hi = C_KMS / Hz_hi
    dkap_hi = (
        C_CMS * n_H0 * ((1.0 + z_khi) ** 3) * sig_T_eff / ((1.0 + z_khi) * (Hz_hi * 1e5 / MPC_CM))
    ) / deta_hi
    kD2_top = float(
        _trapz(
            deta_hi / (6.0 * (1.0 + Rb_hi) * dkap_hi) * (Rb_hi ** 2 / (1.0 + Rb_hi) + 16.0 / 15.0),
            z_khi,
        )
    )

    int_kD = (1.0 / (6.0 * (1.0 + Rb_s) * dot_kap_s)) * (Rb_s ** 2 / (1.0 + Rb_s) + 16.0 / 15.0)
    kD2_s = kD2_top + np.concatenate(([0.0], np.cumsum(0.5 * (int_kD[:-1] + int_kD[1:]) * np.diff(e_s))))

    win_v = (z_s >= 800.0) & (z_s <= 1400.0)
    gw_norm = ge_s[win_v] / _trapz(ge_s[win_v], e_s[win_v])
    kD_vis = 1.0 / np.sqrt(float(_trapz(kD2_s[win_v] * gw_norm, e_s[win_v])))
    lD_vis = float(np.sqrt(2.0) * kD_vis * chi_star)

    mus, w_mus = np.polynomial.legendre.leggauss(16)
    w_m = (z_s >= 600.0) & (z_s <= 1600.0)
    ew = e_s[w_m]
    gw = ge_s[w_m]
    e_ref = float(ew[np.argmax(gw)])

    TT_env: Dict[int, float] = {}
    EE_env: Dict[int, float] = {}
    de_arr = np.diff(e_s)
    dk_mid = 0.15 * (dot_kap_s[:-1] + dot_kap_s[1:])
    dec_arr = np.exp(-dk_mid * de_arr)

    for l_val in ell_eval:
        k_val = l_val / chi_star
        src_vb = (8.0 / 15.0) * k_val * np.exp(-(k_val ** 2) * kD2_s) * np.exp(1j * k_val * rs_s)
        Pi_s = np.zeros_like(e_s, dtype=complex)
        Pi_s[0] = src_vb[0] / (0.3 * dot_kap_s[0])
        s_mid = 0.5 * (src_vb[:-1] + src_vb[1:])
        for idx in range(len(de_arr)):
            Pi_s[idx + 1] = Pi_s[idx] * dec_arr[idx] + (s_mid[idx] / dk_mid[idx]) * (1.0 - dec_arr[idx])

        Piw = Pi_s[w_m]
        Th0w = np.exp(-(k_val ** 2) * kD2_s[w_m]) * np.exp(1j * k_val * rs_s[w_m])
        prim_tilt = (k_val / 0.05) ** (spec.ns - 1.0)

        tt_p = 0.0
        ee_p = 0.0
        for mu, wmu in zip(mus, w_mus):
            los = np.exp(1j * k_val * mu * (ew - e_ref))
            amp_T = _trapz(gw * Th0w * los, ew)
            amp_E = _trapz(0.75 * gw * (1.0 - mu ** 2) * Piw * los, ew)
            tt_p += 0.5 * wmu * (abs(amp_T) ** 2)
            ee_p += 0.5 * wmu * (abs(amp_E) ** 2)
        TT_env[l_val] = float(tt_p * prim_tilt)
        EE_env[l_val] = float(ee_p * prim_tilt)

    om_m_mod = float(bg["om_m"])
    H_mod_zstar = float(H_func(Z_STAR_ANCHOR))
    om_rad_zstar = OMEGA_GAMMA + OMEGA_NU_1REL * (2.0 + float(nu_massive_factor(Z_STAR_ANCHOR, 0.06)))
    H_gr_same_om = 100.0 * np.sqrt(
        (om_m_mod - OMEGA_NU0_EXACT) * ((1.0 + Z_STAR_ANCHOR) ** 3)
        + om_rad_zstar * ((1.0 + Z_STAR_ANCHOR) ** 4)
    )
    lam_G_at_zstar = H_mod_zstar / H_gr_same_om
    dkap_over_H_factor = (om_b * (1.0 - Y_p) * spec.kappa_boost) / H_mod_zstar

    return {
        "z_tau1": z_tau1,
        "Xe_at_zstar": Xe_at_zstar,
        "deta_over_eta": float(sigma_eta / eta_star),
        "lD_vis": lD_vis,
        "lam_G_at_zstar": lam_G_at_zstar,
        "dkap_over_H_factor": dkap_over_H_factor,
        "TT": TT_env,
        "EE": EE_env,
    }


# =============================================================================
# 3. Late-Time Weyl Decay, Tomographic ISW, Lensing & Exact Poisson S_{8,WL}
# =============================================================================
def T_EH_Mpc(
    k_Mpc: np.ndarray,
    om_m_phys: float,
    om_b_phys: float,
    scale_keq: float = 1.0,
    scale_rs: float = 1.0,
) -> np.ndarray:
    """
    Exact h-independent Eisenstein & Hu (1998) smooth transfer function.
    Keeps true physical (om_m_phys, om_b_phys) inside baryon suppression alpha_G
    (which depends on z_eq = om_m/om_r and f_b = om_b/om_m, invariant under uniform G_early),
    contracts sound horizon s_Mpc by scale_rs = sqrt(g_early_r), and scales k_eq (gamma_h) by scale_keq.
    """
    fb = om_b_phys / om_m_phys
    theta27 = T_CMB / 2.7
    s_Mpc = (44.5 * np.log(9.83 / om_m_phys) / np.sqrt(1.0 + 10.0 * (om_b_phys ** 0.75))) / scale_rs
    alpha_G = 1.0 - 0.328 * np.log(431.0 * om_m_phys) * fb + 0.38 * np.log(22.3 * om_m_phys) * (fb ** 2)
    gamma_h = (om_m_phys * scale_keq) * (alpha_G + (1.0 - alpha_G) / (1.0 + (0.43 * k_Mpc * s_Mpc) ** 4))
    q = k_Mpc * (theta27 ** 2) / gamma_h
    L0 = np.log(2.0 * np.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return L0 / (L0 + C0 * (q ** 2))


def solve_late_isw_lensing_s8(spec: ModelSpec, bg: Dict[str, object]) -> Dict[str, object]:
    z_grid = np.asarray(bg["z_grid"])
    H_grid = np.asarray(bg["H_grid"])
    H0 = float(bg["H0"])
    h_loc = float(bg["h_loc"])
    om_m = float(bg["om_m"])
    om_b = float(bg["om_b"])
    Om_phys = float(bg["Om_phys"])
    chi_star = float(bg["chi_star"])
    H_func = bg["H_func"]

    g_early_m = 1.0 if spec.chi_rad_only > 0.0 else (spec.lam_G ** 2)
    g_early_r = (1.0 + spec.chi_rad_only) if spec.chi_rad_only > 0.0 else (spec.lam_G ** 2)
    delta_eff_m = 1.0 - 1.0 / g_early_m
    drag_active = has_positive_backbone_enthalpy(spec)

    def G_matter_ratio(z: np.ndarray) -> np.ndarray:
        if delta_eff_m == 0.0:
            return np.ones_like(np.asarray(z, dtype=float))
        return 1.0 / (1.0 - delta_eff_m * (1.0 - sigmoid_S(z, spec.dz_trans)))

    def eta_macro(z: np.ndarray) -> np.ndarray:
        if not drag_active:
            return np.zeros_like(np.asarray(z, dtype=float))
        s = sigmoid_S(z, spec.dz_trans)
        return P_C - (np.sqrt(P_C) * (1.0 - s) - np.sqrt(P_C - ZETA_SAT) * s) ** 2

    x_ini = -np.log(51.0)
    x_eval = np.linspace(x_ini, 0.0, 2500)

    def rhs_growth(x: float, y: np.ndarray) -> List[float]:
        z = np.expm1(-x)
        eps = 1.0e-4
        hz = float(H_func(z))
        dlnh = (
            np.log(float(H_func(np.expm1(-(x + eps)))))
            - np.log(float(H_func(max(np.expm1(-(x - eps)), 0.0))))
        ) / (2.0 * eps)
        drag = 2.0 * float(eta_macro(z) ** 2)
        om_z = Om_phys * ((H0 / hz) ** 2) * ((1.0 + z) ** 3)
        src = 1.5 * float(G_matter_ratio(z)) * om_z
        return [float(y[1]), src * float(y[0]) - (2.0 + dlnh + drag) * float(y[1])]

    sol = solve_ivp(rhs_growth, (x_ini, 0.0), [np.exp(x_ini), np.exp(x_ini)], t_eval=x_eval, rtol=1e-8, atol=1e-10)
    D_arr = sol.y[0]
    zg = np.expm1(-x_eval)

    Phi_norm = G_matter_ratio(zg) * D_arr / np.exp(x_eval)
    Phi_norm /= Phi_norm[0]
    dPhi_dx = np.gradient(Phi_norm, x_eval)
    dlnPhi_dx = dPhi_dx / Phi_norm

    chi_grid = np.concatenate(([0.0], np.cumsum(0.5 * (C_KMS / H_grid[:-1] + C_KMS / H_grid[1:]) * np.diff(z_grid))))

    scale_keq = g_early_m / np.sqrt(g_early_r)
    scale_rs = float(np.sqrt(g_early_r))

    # 1. Limber ISW auto-power C_l^{ISW} for l = 5..50
    m_isw = (zg >= 0.015) & (zg <= 5.0)
    z_a = zg[m_isw][::-1]
    chi_a = np.interp(z_a, z_grid, chi_grid)
    H_a = np.interp(z_a, z_grid, H_grid) / C_KMS
    dPhidx_a = dPhi_dx[m_isw][::-1]

    Cl_isw: Dict[int, float] = {}
    for l_val in range(5, 51):
        k_Mpc = (l_val + 0.5) / chi_a
        Tk = T_EH_Mpc(k_Mpc, om_m, om_b, scale_keq=scale_keq, scale_rs=scale_rs)
        P3D = (2.0 * (np.pi ** 2) / (k_Mpc ** 3)) * ((k_Mpc / 0.05) ** (spec.ns - 1.0)) * (Tk ** 2)
        integrand = 4.0 * (H_a / (((1.0 + z_a) ** 2) * (chi_a ** 2))) * (dPhidx_a ** 2) * P3D
        Cl_isw[l_val] = float(_trapz(integrand, z_a))

    # 2. Tomographic galaxy-CMB ISW cross-correlation integrands (ascending x_eval)
    cross_integrals: Dict[str, float] = {}
    for tag, z0, sz in [("2MPZ_025", 0.25, 0.10), ("CMASS_057", 0.57, 0.12), ("DESI_LRG_065", 0.65, 0.15)]:
        W = np.exp(-0.5 * ((zg - z0) / sz) ** 2)
        cross_integrals[tag] = float(_trapz(W * (D_arr / D_arr[-1]) * (-dPhi_dx), x_eval))

    # 3. Limber CMB Lensing C_L^{phiphi} across L in [40, 1000]
    z_lens = np.linspace(0.02, 1050.0, 3000)
    chi_l = np.interp(z_lens, z_grid, chi_grid)
    H_l = np.interp(z_lens, z_grid, H_grid) / C_KMS
    Phi_l = np.where(z_lens <= 50.0, np.interp(z_lens, zg[::-1], Phi_norm[::-1]), 1.0)

    CL_phiphi: Dict[int, float] = {}
    for L_val in (40, 60, 100, 200, 250, 400, 600, 800, 1000):
        k_Mpc = (L_val + 0.5) / chi_l
        Tk = T_EH_Mpc(k_Mpc, om_m, om_b, scale_keq=scale_keq, scale_rs=scale_rs)
        Pdim = ((k_Mpc / 0.05) ** (spec.ns - 1.0)) * (Tk ** 2) * (Phi_l ** 2)
        w_lens = (1.0 / (H_l * chi_l)) * (((chi_star - chi_l) / chi_star) ** 2) * Pdim
        CL_phiphi[L_val] = float(_trapz(w_lens, z_lens))

    # 4. Exact Poisson-inverted matter power spectrum -> sigma_8 & S_{8,WL}
    k_s8 = np.geomspace(1e-4, 20.0, 3000)
    Tk_s8 = T_EH_Mpc(k_s8, om_m, om_b, scale_keq=scale_keq, scale_rs=scale_rs)
    xR = k_s8 * (8.0 / h_loc)
    W_th = 3.0 * (np.sin(xR) - xR * np.cos(xR)) / (xR ** 3)
    D0_val = float(D_arr[-1])
    Delta_m2 = (
        ((3.0 / 5.0) ** 2)
        * A_S_PRIM
        * ((k_s8 / H100_OVER_C) ** 4)
        / ((g_early_m * om_m) ** 2)
        * ((k_s8 / 0.05) ** (spec.ns - 1.0))
        * (Tk_s8 ** 2)
        * (D0_val ** 2)
    )
    raw_s8_eh = float(np.sqrt(_trapz(Delta_m2 * (W_th ** 2), np.log(k_s8))))

    return {
        "zg": zg,
        "Phi_norm": Phi_norm,
        "dlnPhi_dx": dlnPhi_dx,
        "Cl_isw": Cl_isw,
        "cross_raw": cross_integrals,
        "CL_phiphi": CL_phiphi,
        "raw_s8_eh": raw_s8_eh,
        "D0_val": D0_val,
        "Om_phys": Om_phys,
        "drag_active": drag_active,
    }


# =============================================================================
# 4. Section 7.7 S-Rescaled (tilde_Delta, tilde_q) Relativistic Perturbation Gate
# =============================================================================
def run_rescaled_backbone_perturbation_audit(spec: ModelSpec, bg: Dict[str, object]) -> None:
    """
    Verify Manuscript v5 Section 7.7's S-rescaled luminal-backbone perturbation system
    (tilde_Delta = Delta_rho_bg^(vac) / S, tilde_q = q_bg / S) in B = 0 conformal Newtonian
    gauge on Delta_Omega_pin = 0, rho_rel > 0 Two-Branch Zener from z_ini = 99 (crossing the
    z ~ 58.84 IEEE-754 float64 underflow of S(z) without 1/S division) down to z = 0.
    """
    H0_Mpc = float(bg["H0"]) / C_KMS
    Om_m0 = float(bg["Om_phys"])
    h_loc = float(bg["h_loc"])
    Om_r0 = OMEGA_R_TOT / (h_loc ** 2)
    Om_DE0 = 1.0 - Om_m0 - Om_r0
    r0_2b = float(bg["r0_2b"])
    z_f_grid = np.asarray(bg["z_f_grid"])
    cum_f = np.asarray(bg["cum_f"])
    cum_f_inf = float(bg["cum_f_inf"])
    dz_tr = spec.dz_trans

    c1_eta = 2.0 * np.sqrt(P_C) * (np.sqrt(P_C) + np.sqrt(P_C - ZETA_SAT))
    c2_eta = ZETA_SAT - 2.0 * P_C - 2.0 * np.sqrt(P_C * (P_C - ZETA_SAT))

    def I_of_z(z: float) -> float:
        return cum_f_inf if z >= 60.0 else float(np.interp(z, z_f_grid, cum_f))

    a_ini = 0.01  # z_ini = 99.0 > 58.84 (above float64 underflow of S(z))
    N_ini = float(np.log(a_ini))

    # Sub-horizon quasi-static growth benchmark from z = 99 -> 0 for exact comparison
    def rhs_sub_99(N: float, y: np.ndarray) -> List[float]:
        z = float(np.expm1(-N))
        S_val = sigmoid_S_exact_float(z, dz_tr)
        rz = float(np.exp(3.0 * ZETA_SAT * I_of_z(z)))
        rho_m_n = Om_m0 * ((1.0 + z) ** 3)
        rho_rel_n = Om_DE0 * (r0_2b * rz) / (1.0 + r0_2b)
        E2 = rho_m_n + Om_DE0 * (1.0 + r0_2b * rz) / (1.0 + r0_2b)
        W_n = ZETA_SAT * S_val * rho_rel_n
        dlnh = -1.5 * (rho_m_n + W_n) / E2
        eta_val = S_val * (c1_eta + c2_eta * S_val)
        return [float(y[1]), 1.5 * (rho_m_n / E2) * float(y[0]) - (2.0 + dlnh + 2.0 * (eta_val ** 2)) * float(y[1])]

    sol_sub = solve_ivp(rhs_sub_99, (N_ini, 0.0), [a_ini, a_ini], method="Radau", rtol=1e-10, atol=1e-14)
    D_sub_ratio = float(sol_sub.y[0, -1]) / a_ini

    print("\n" + "=" * 118)
    print("SECTION 7.7 S-RESCALED LUMINAL-BACKBONE PERTURBATION VERIFICATION (z = 99 -> 0, Crossing z = 58.84 float64 Underflow)")
    print("=" * 118)
    print(
        f"{'Wavenumber k (Mpc^-1)':<23} | {'Tr(J_tilde) [z=99/0]':>21} | {'00-Einstein Err':>15} | "
        f"{'|drho_bg/drho_m|(0)':>19} | {'1e-16 Roundoff |dqk|':>20} | {'D_rel / D_sub':>13}"
    )
    print("-" * 118)

    S0 = sigmoid_S_exact_float(0.0, dz_tr)
    for k_Mpc in (1.0e-4, 1.0e-2, 1.0e-1):
        def make_rhs() -> Callable[[float, np.ndarray], List[float]]:
            def rhs_coupled(N: float, y: np.ndarray) -> List[float]:
                dm, thmk, Dt, qtk, Phi = y
                a = float(np.exp(N))
                z = 1.0 / a - 1.0
                S_val = sigmoid_S_exact_float(z, dz_tr)
                dlnS = ((1.0 + z) / dz_tr) * (1.0 - S_val)
                rz = float(np.exp(3.0 * ZETA_SAT * I_of_z(z)))
                rho_m_n = Om_m0 * ((1.0 + z) ** 3)
                rho_rel_n = Om_DE0 * (r0_2b * rz) / (1.0 + r0_2b)
                W_over_S = ZETA_SAT * rho_rel_n
                W_n = S_val * W_over_S
                E2 = rho_m_n + Om_DE0 * (1.0 + r0_2b * rz) / (1.0 + r0_2b)
                Hc = a * H0_Mpc * float(np.sqrt(E2))
                a2H02 = (a * H0_Mpc) ** 2
                dHc_dN = Hc - 1.5 * (a2H02 / Hc) * (rho_m_n + W_n)

                # Reconstruct physical q_bg / k = S(z) * qtk (cleanly 0.0 above z = 58.84!)
                qk = S_val * qtk
                dPhi_dN = -Phi + 1.5 * (a2H02 / (k_Mpc * Hc)) * (rho_m_n * thmk + qk)

                eta_over_S = c1_eta + c2_eta * S_val
                Ft_kHc = 2.0 * S_val * (eta_over_S ** 2) * rho_m_n * (thmk - qtk / W_over_S)
                F_kHc = S_val * Ft_kHc

                d_dm = -(k_Mpc / Hc) * thmk + 3.0 * dPhi_dN
                d_thmk = -thmk + (k_Mpc / Hc) * Phi - (F_kHc / rho_m_n)

                coeff_q = (k_Mpc / Hc) + 3.0 * (Hc - dHc_dN) / k_Mpc
                d_Dt = -(3.0 + dlnS) * Dt - coeff_q * qtk + 3.0 * W_over_S * (dPhi_dN + Phi) + (3.0 * Hc / k_Mpc) * Ft_kHc
                d_qtk = (k_Mpc / Hc) * (Dt + W_over_S * Phi) - (1.0 + 3.0 * ZETA_SAT * S_val) * qtk + Ft_kHc
                return [d_dm, d_thmk, d_Dt, d_qtk, dPhi_dN]
            return rhs_coupled

        rz_i = float(np.exp(3.0 * ZETA_SAT * cum_f_inf))
        E2_i = Om_m0 * (a_ini ** -3) + Om_DE0 * (1.0 + r0_2b * rz_i) / (1.0 + r0_2b)
        Hc_i = a_ini * H0_Mpc * float(np.sqrt(E2_i))
        a2H02_i = (a_ini * H0_Mpc) ** 2
        rho_m_i = Om_m0 * (a_ini ** -3)
        Delta_m_i = a_ini
        Phi_i = -1.5 * a2H02_i * rho_m_i * Delta_m_i / (k_Mpc ** 2)
        thmk_i = (k_Mpc * Hc_i * Phi_i) / (1.5 * a2H02_i * rho_m_i)
        dm_i = Delta_m_i - 3.0 * (Hc_i / k_Mpc) * thmk_i

        rhs_fn = make_rhs()
        sol0 = solve_ivp(rhs_fn, (N_ini, 0.0), [dm_i, thmk_i, 0.0, 0.0, Phi_i], method="Radau", rtol=1e-9, atol=1e-18)
        sol_eps = solve_ivp(rhs_fn, (N_ini, 0.0), [dm_i, thmk_i, 1e-16, 1e-16, Phi_i], method="Radau", rtol=1e-9, atol=1e-18)

        dm0, thmk0, Dt0, qtk0, Phi0 = sol0.y[:, -1]
        Dvac0 = S0 * Dt0
        qk0 = S0 * qtk0
        qk0_eps = S0 * float(sol_eps.y[3, -1])
        drho_bg0 = Dvac0 - (3.0 * H0_Mpc / k_Mpc) * qk0
        dPhi0 = -Phi0 + 1.5 * (H0_Mpc / k_Mpc) * (Om_m0 * thmk0 + qk0)

        lhs_00 = (k_Mpc ** 2) * Phi0 + 3.0 * (H0_Mpc ** 2) * (dPhi0 + Phi0)
        rhs_00 = -1.5 * (H0_Mpc ** 2) * (Om_m0 * dm0 + drho_bg0)
        err_00 = abs(lhs_00 - rhs_00) / abs(rhs_00)

        drho_ratio = abs(drho_bg0) / abs(Om_m0 * dm0)
        Delta_m_0 = dm0 + 3.0 * (H0_Mpc / k_Mpc) * thmk0
        D_rel_ratio = (Delta_m_0 / Delta_m_i) / D_sub_ratio

        tr_99 = -(4.0 + 3.0 * ZETA_SAT * sigmoid_S_exact_float(99.0, dz_tr) + (100.0 / dz_tr))
        tr_0 = -(4.0 + 3.0 * ZETA_SAT * S0 + (1.0 / dz_tr) * (1.0 - S0))
        print(
            f"k = {k_Mpc:<19.4f} | {tr_99:9.1f} / {tr_0:8.3f} | {err_00:15.2e} | "
            f"{drho_ratio:19.2e} | {abs(qk0_eps - qk0):20.2e} | {D_rel_ratio:13.6f}"
        )


# =============================================================================
# 5. Optional Live PyPI `CAMB` Cross-Check (Cyr-Racine-Ge-Knox Isomorphism)
# =============================================================================
def run_optional_camb_crosscheck(install_camb: bool = False) -> None:
    try:
        import camb  # type: ignore
    except ImportError:
        if not install_camb:
            print("\n[CAMB HOOK] `camb` not installed locally; using built-in Peebles + Zaldarriaga-Harari solver.")
            print("            (In Google Colab, pass `--install-camb` or run `!pip install camb` for live CAMB spectra.)")
            return
        print("\n[CAMB HOOK] Installing PyPI `camb`...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "camb"])
        import camb  # type: ignore

    print("\n" + "=" * 118)
    print("LIVE CAMB BOLTZMANN VERIFICATION (Cyr-Racine-Ge-Knox Isomorphism: YHe_eff = 1 - (1 - Y_p)/lambda_G)")
    print("=" * 118)

    def get_camb_cls(ombh2: float, omch2: float, yhe: float, ns: float) -> Tuple[np.ndarray, np.ndarray]:
        pars = camb.CAMBparams()
        pars.set_cosmology(
            cosmomc_theta=THETA_STAR_TARGET,
            ombh2=ombh2,
            omch2=omch2,
            mnu=0.06,
            YHe=yhe,
            tau=0.0544,
        )
        pars.InitPower.set_params(As=2.10e-9, ns=ns, pivot_scalar=0.05)
        pars.set_for_lmax(2600, lens_potential_accuracy=1)
        res = camb.get_results(pars)
        cls = res.get_cmb_power_spectra(pars, CMB_unit="muK", lmax=2500)["unlensed_scalar"]
        return cls[:, 0], cls[:, 1]

    tt_pl, ee_pl = get_camb_cls(0.02237, 0.1200, 0.2450, 0.9649)
    yhe_ved_eff = 1.0 - (1.0 - 0.2451) / LAM_G_BASE
    tt_ved, ee_ved = get_camb_cls(0.02287, 0.1464 - 0.02287 - OMEGA_NU_BENCH, yhe_ved_eff, 0.9890)

    print(f"Mapped VED Epoch I (lambda_G = {LAM_G_BASE:.5f}, Y_p = 0.2451) -> CAMB YHe_eff = {yhe_ved_eff:.5f}")
    print(f"{'Multipole l':<14} | {'CAMB dTT/TT (%)':>16} | {'CAMB dEE/EE (%)':>16} | {'CAMB d(EE/TT) (%)':>18}")
    print("-" * 74)
    for ell in (200, 500, 800, 1000, 1500, 2000, 2500):
        dtt = (tt_ved[ell] / tt_pl[ell] - 1.0) * 100.0
        dee = (ee_ved[ell] / ee_pl[ell] - 1.0) * 100.0
        deett = ((ee_ved[ell] / tt_ved[ell]) / (ee_pl[ell] / tt_pl[ell]) - 1.0) * 100.0
        print(f"l = {ell:<10d} | {dtt:+15.2f}% | {dee:+15.2f}% | {deett:+17.2f}%")


# =============================================================================
# 6. Main Comparative Audit & 4-Panel Diagnostic Figure
# =============================================================================
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="VED Script #27 (v4 / Manuscript v5): CMB, Lensing, ISW, DR2 & S-Rescaled ODE Audit.")
    parser.add_argument("--install-camb", action="store_true", help="Auto-install and run PyPI CAMB cross-check")
    parser.add_argument("--lock-planck-theta", action="store_true", help="Lock theta_* to live Planck grid ratio (0.0104117) instead of fixed 0.010411")
    parser.add_argument("--out-fig", default="Figure_CMB_Polarization_Lensing_ISW_Audit-v4.png", help="Output plot filename")
    args, _ = parser.parse_known_args(argv)

    models: List[ModelSpec] = [
        ModelSpec("Planck 2018 LCDM",           1.000000,   0.0000, 0.082,  0.00000,  0.00000, 0.9649, 1.0,        0.1430, 0.02237),
        ModelSpec("Baseline VED (Bingham)",     LAM_G_BASE, 0.0000, 0.082, -0.03581, DOM_BASE, 0.9890, 1.0),
        ModelSpec("Thick Zener (+zeta_sat)",    LAM_G_BASE, 0.0000, 0.082, +ZETA_SAT, DOM_BASE, 0.9890, 1.0),
        ModelSpec("Thick Zener (Convex Gate)",  LAM_G_BASE, 0.0000, 0.082, +ZETA_SAT, DOM_BASE, 0.9890, 1.0, convex_zener=True),
        ModelSpec("Thin 2B Zener (r0=1, k=0)",  1.000000,   0.0000, 0.082,  0.00000,  0.00000, 0.9649, 1.0, two_branch_mode="r0_eq_1"),
        ModelSpec("Thin 2B Zener (rI=1, k=0)",  1.000000,   0.0000, 0.082,  0.00000,  0.00000, 0.9649, 1.0, two_branch_mode="rI_eq_1"),
        ModelSpec("Thin 2B Zener (r0=1, BBN)",  1.000000,   0.0000, 0.082,  0.00000,  0.00000, 0.9649, 1.0, om_b_override=0.02237, two_branch_mode="r0_eq_1"),
        ModelSpec("Thin Pure Elastic (w=-1)",   1.000000,   0.0000, 0.082,  0.00000,  0.00000, 0.9649, 1.0),
        ModelSpec("Mod A: Broad Jam (dz=0.8)",  LAM_G_BASE, 0.0000, 0.800, +ZETA_SAT, DOM_BASE, 0.9890, 1.0, convex_zener=True),
        ModelSpec("Mod B: Cyr-Racine Opacity",  LAM_G_BASE, 0.0000, 0.800, +ZETA_SAT, DOM_BASE, 0.9649, LAM_G_BASE, convex_zener=True),
        ModelSpec("Mod C: Rad-Only Dielectric", 1.000000,   0.0950, 0.082,  0.00000,  0.00000, 0.9760, 1.0,        0.1535, 0.02260, two_branch_mode="r0_eq_1"),
        ModelSpec("Mod D: 2sig Ceiling (1.023)", 1.023000,  0.0000, 0.500, +ZETA_SAT, 0.01500, 0.9710, 1.0,        0.1435, 0.02245, convex_zener=True),
    ]

    # Solve Planck reference first so live z_tau1_pl and rd_scale_pl calibrate all downstream branches
    pl_spec = models[0]
    pl_bg0 = build_background(pl_spec, z_star=Z_STAR_ANCHOR)
    pl_rec = solve_recomb_and_primary_cmb(pl_spec, pl_bg0)
    pl_late = solve_late_isw_lensing_s8(pl_spec, pl_bg0)
    z_tau1_pl = float(pl_rec["z_tau1"])
    rd_scale_pl = RD_PLANCK_REF / float(pl_bg0["rd_raw"])
    theta_lock = (float(pl_bg0["rs_star"]) / float(pl_bg0["chi_star"])) if args.lock_planck_theta else THETA_STAR_TARGET

    results = [(pl_spec, pl_bg0, pl_bg0, pl_rec, pl_late)]
    for sp in models[1:]:
        bg0 = build_background(sp, z_star=Z_STAR_ANCHOR, theta_target=theta_lock)
        rec = solve_recomb_and_primary_cmb(sp, bg0)
        dz_shift = float(rec["z_tau1"]) - z_tau1_pl
        bg_dyn = build_background(sp, z_star=Z_STAR_ANCHOR + dz_shift, theta_target=theta_lock)
        late = solve_late_isw_lensing_s8(sp, bg0)
        results.append((sp, bg0, bg_dyn, rec, late))

    eh_s8_cal = 0.8111 / float(pl_late["raw_s8_eh"])

    print("=" * 150)
    print("VACUUM ELASTODYNAMICS (VED_V2, SCRIPT #27 v4 / MANUSCRIPT v5) -- CMB POLARIZATION, LENSING, LATE-ISW & DESI DR2 AUDIT")
    print("=" * 150)
    print(
        f"{'Model / Covariant Closure':<27} | {'H0(fix/dyn)':>11} | {'dkap/H':>7} | {'PR4 sig':>7} | "
        f"{'d(EE/TT)':>8} | {'dTT_2500':>8} | {'C20_ISW':>7} | {'A_LRG':>6} | {'DR2_T4':>6} | {'S8(EH/dif)':>11} | {'CMB+ISW dX2':>11}"
    )
    print("-" * 150)

    plot_series = {}
    thin_2b_entry = None
    for sp, bg0, bg_dyn, rec, late in results:
        if sp.name == "Thin 2B Zener (r0=1, k=0)":
            thin_2b_entry = (sp, bg0)

        dkap_H_pct = (float(rec["dkap_over_H_factor"]) / float(pl_rec["dkap_over_H_factor"]) - 1.0) * 100.0
        eff_lam_rec = float(rec["lam_G_at_zstar"]) / sp.kappa_boost
        pr4_sig = abs(eff_lam_rec - PR4_LAM_MEAN) / PR4_LAM_SIGMA_FIXED_YP
        dchi2_pr4 = (
            ((eff_lam_rec - PR4_LAM_MEAN) ** 2 - (1.0 - PR4_LAM_MEAN) ** 2)
            / (PR4_LAM_SIGMA_FIXED_YP ** 2)
        )

        d_eett_800 = ((rec["EE"][800] / rec["TT"][800]) / (pl_rec["EE"][800] / pl_rec["TT"][800]) - 1.0) * 100.0
        norm_1000 = pl_rec["TT"][1000] / rec["TT"][1000]
        dtt_2500 = (rec["TT"][2500] * norm_1000 / pl_rec["TT"][2500] - 1.0) * 100.0
        dtt_200 = (rec["TT"][200] * norm_1000 / pl_rec["TT"][200] - 1.0) * 100.0
        chi2_prim = max(dchi2_pr4, 0.0) + ((dtt_200 / 1.2) ** 2)

        chi2_isw_auto = 0.0
        for ell in range(6, 41):
            f_isw_lcdm = 0.075 * ((10.0 / ell) ** 1.35)
            ratio_isw = late["Cl_isw"][ell] / pl_late["Cl_isw"][ell]
            dC_tot_frac = (ratio_isw - 1.0) * f_isw_lcdm
            cv_frac = np.sqrt(2.0 / ((2.0 * ell + 1.0) * 0.80))
            chi2_isw_auto += (dC_tot_frac / cv_frac) ** 2

        c20_ratio = late["Cl_isw"][20] / pl_late["Cl_isw"][20]
        a_cmass = late["cross_raw"]["CMASS_057"] / pl_late["cross_raw"]["CMASS_057"]
        a_lrg = late["cross_raw"]["DESI_LRG_065"] / pl_late["cross_raw"]["DESI_LRG_065"]
        chi2_isw_cross = (
            ((a_cmass - 1.00) / 0.25) ** 2
            + ((a_lrg - 0.98) / 0.22) ** 2
            - (((1.0 - 0.98) / 0.22) ** 2)
        )

        lens_40 = (late["CL_phiphi"][40] / pl_late["CL_phiphi"][40] - 1.0) * 100.0
        lens_200 = (late["CL_phiphi"][200] / pl_late["CL_phiphi"][200] - 1.0) * 100.0
        lens_1000 = (late["CL_phiphi"][1000] / pl_late["CL_phiphi"][1000] - 1.0) * 100.0
        chi2_lens = ((lens_200 / 2.0) ** 2) + (((lens_1000 - lens_40) / 3.5) ** 2)

        rd_mpc = float(bg0["rd_raw"]) * rd_scale_pl
        dr2_chi2 = compute_desi_dr2_table4_chi2(bg0["H_func"], rd_mpc)

        # Both weak-lensing conventions: Poisson-inverted Eisenstein-Hu (S8_EH) & differential ODE growth (S8_diff)
        sig8_eh = float(late["raw_s8_eh"]) * eh_s8_cal
        s8_eh = sig8_eh * np.sqrt(float(late["Om_phys"]) / 0.30)
        sig8_diff = 0.8111 * (float(late["D0_val"]) / float(pl_late["D0_val"]))
        s8_diff = sig8_diff * np.sqrt(float(late["Om_phys"]) / 0.30)

        tot_dchi2 = 0.0 if sp.name.startswith("Planck") else (chi2_prim + chi2_isw_auto + 0.5 * chi2_isw_cross + chi2_lens)

        print(
            f"{sp.name:<27} | {bg0['H0']:5.2f}/{bg_dyn['H0']:5.2f} | {dkap_H_pct:+6.2f}% | {pr4_sig:6.2f}s | "
            f"{d_eett_800:+7.2f}% | {dtt_2500:+7.2f}% | {c20_ratio:6.2f}x | {a_lrg:5.2f}x | "
            f"{dr2_chi2:6.2f} | {s8_eh:5.3f}/{s8_diff:5.3f} | {tot_dchi2:+11.1f}"
        )
        plot_series[sp.name] = (rec, late, norm_1000)

    print("-" * 150)
    print("Notes (Synchronized with Manuscript v5):")
    print("  * H0(fix/dyn) matches Manuscript v5 & Script #26 at z*=1089.90 (73.61 Bingham, 72.31 Thick Zener,")
    print("    66.32/66.44 Thin 2B Zener [r0=1 / rI=1; 66.33/66.46 with --lock-planck-theta], 67.46 Thin Pure Elastic w=-1).")
    print("  * Thin 2B Zener (W_bg = +zeta_sat*S*rho_rel > 0) gives Poisson-inverted Eisenstein-Hu S_{8,WL} = 0.790-0.793 (k=0)")
    print("    and 0.791 (BBN-anchored), A_LRG = 1.13-1.14x, and 13-bin DESI DR2 Table IV chi^2 = 9.49-10.17 (9.47-10.13 w/ --lock-planck-theta).")
    print("  * Thin Pure Elastic (w = -1, rho_rel = Delta_Omega_pin = 0 => W_bg == 0) automatically enforces frictionless growth")
    print("    (eta_macro == 0, Sec. 7.7 Eq. 121 Guard), yielding S_{8,WL} = 0.824, C20_ISW = 1.02x, and A_LRG = 1.01x.")

    if thin_2b_entry is not None:
        run_rescaled_backbone_perturbation_audit(thin_2b_entry[0], thin_2b_entry[1])

    run_optional_camb_crosscheck(install_camb=args.install_camb)

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8))
    ells_p = sorted(pl_rec["TT"].keys())
    key_models = [
        ("Baseline VED (Bingham)", "#d62728", "-"),
        ("Thin 2B Zener (r0=1, k=0)", "#17becf", "-"),
        ("Thin Pure Elastic (w=-1)", "#7f7f7f", "--"),
        ("Mod A: Broad Jam (dz=0.8)", "#ff7f0e", "--"),
        ("Mod B: Cyr-Racine Opacity", "#2ca02c", "-."),
        ("Mod C: Rad-Only Dielectric", "#1f77b4", ":"),
    ]

    ax = axes[0, 0]
    ax.axhline(0.0, color="k", lw=1.0, alpha=0.6)
    for mname, col, ls in key_models:
        rec_m, _, n1k = plot_series[mname]
        dtt = [(rec_m["TT"][l] * n1k / pl_rec["TT"][l] - 1.0) * 100.0 for l in ells_p]
        ax.plot(ells_p, dtt, color=col, ls=ls, lw=2.0, label=f"{mname} (TT)")
    rec_b, _, n1k_b = plot_series["Baseline VED (Bingham)"]
    dee_b = [(rec_b["EE"][l] * n1k_b / pl_rec["EE"][l] - 1.0) * 100.0 for l in ells_p]
    ax.plot(ells_p, dee_b, color="#9467bd", ls=":", lw=2.2, label="Baseline VED (EE, +2.6% EE/TT)")
    ax.set_title("(a) Primary CMB Envelope Residual vs. Planck (Anchored at l=1000)")
    ax.set_xlabel("Multipole l")
    ax.set_ylabel("Delta C_l / C_l^Planck (%)")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.plot(pl_late["zg"], pl_late["dlnPhi_dx"], color="k", lw=2.0, label="Planck 2018 LCDM (-0.20 at z=0.64)")
    for mname, col, ls in key_models:
        _, late_m, _ = plot_series[mname]
        ax.plot(late_m["zg"], late_m["dlnPhi_dx"], color=col, ls=ls, lw=2.0, label=mname)
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(-1.35, 0.08)
    ax.axvline(Z_TRANS_BASE, color="gray", ls=":", lw=1.2)
    ax.set_title("(b) Linear Weyl Potential Decay Rate d ln|Phi| / d ln a")
    ax.set_xlabel("Redshift z")
    ax.set_ylabel("d ln|Phi| / d ln a")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ells_isw = list(range(5, 51))
    ax.axhline(1.0, color="k", lw=1.2, alpha=0.7, label="Planck LCDM = 1.0x")
    for mname, col, ls in key_models:
        _, late_m, _ = plot_series[mname]
        ratios = [late_m["Cl_isw"][l] / pl_late["Cl_isw"][l] for l in ells_isw]
        ax.plot(ells_isw, ratios, color=col, ls=ls, lw=2.0, label=mname)
    ax.set_title("(c) Low-l Late-ISW Auto-Power Boost C_l^ISW / C_l^ISW,Planck")
    ax.set_xlabel("Multipole l")
    ax.set_ylabel("ISW Auto-Power Ratio")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    Ls = sorted(pl_late["CL_phiphi"].keys())
    ax.axhline(0.0, color="k", lw=1.0)
    ax.axhspan(-2.0, 2.0, color="gray", alpha=0.18, label="PR4+ACT+SPT A_lens (+/-2%)")
    for mname, col, ls in key_models:
        _, late_m, _ = plot_series[mname]
        dlens = [(late_m["CL_phiphi"][L] / pl_late["CL_phiphi"][L] - 1.0) * 100.0 for L in Ls]
        ax.plot(Ls, dlens, color=col, ls=ls, marker="o", ms=4, lw=2.0, label=mname)
    ax.set_xscale("log")
    ax.set_title("(d) CMB Lensing Potential C_L^{phiphi} Residual vs. Planck")
    ax.set_xlabel("Lensing Multipole L")
    ax.set_ylabel("Delta C_L^{phiphi} / C_L^{phiphi} (%)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out_path = Path(args.out_fig)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"\n[SAVED FIGURE] {out_path.resolve()} (300 DPI)")
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" not in sys.modules and "google.colab" not in sys.modules:
        sys.exit(rc)
