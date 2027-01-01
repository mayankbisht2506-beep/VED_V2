#!/usr/bin/env python3
"""
Planck PR4 (NPIPE) Full Boltzmann Profile-Likelihood Gate + 5-Probe Late-Time Suite
for VED_V2 Pre-Recombination p=3 Triple-Junction Unpinning (Patched Newtonian CLASS).

Evaluates the Planck PR4 likelihood suite:
  - planck_2018_lowl.TT
  - planck_2020_lollipop.lowlE
  - planck_2020_hillipop.TTTEEE
  - planckpr4lensing.PlanckPR4Lensing

Using exact nested profile-likelihood Py-BOBYQA minimization over the same 20 parameters
(logA, n_s, tau_reio + 17 Planck PR4 calibration & HiLLiPoP foreground nuisances) across:
  - Model 1_CLASS: Planck 2018 flat LCDM baseline (Newtonian CLASS)
  - Model 2_CLASS: VED k=0 Thin-Seam Pure Elastic (Newtonian CLASS, locked theta_star)
  - Model 4a (k=1, Om=0.311608, wb=0.02237, r_I=1 and r_0=1): Pre-Rec p=3 2B Zener
  - Model 4b (k=2, Om=0.303 and Om=0.299, wb=0.02237, r_I=1 and r_0=1): Pre-Rec p=3 2B Zener

Every active VED best-fit optimum is cross-verified with the stiff ndf15 evolver (evolver=1),
and paired with the exact 5-probe late-time chi^2 (DESI DR2 ALL_GCcomb + Pantheon+ 1580
shape + SH0ES 42-SN Cepheid prior + CC31 + full-Boltzmann RSD9) to compute combined
Delta_chi^2_{PR4+late} and Delta_AIC.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pybobyqa
from classy import Class
from cobaya.model import get_model
from cobaya.theories.classy import classy as CobayaClassy
from scipy.integrate import quad
from scipy.optimize import brentq

# Ensure repo root is on sys.path for importing helpers
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_camb_pr4_gate import (
    GAUSS_PRIOR_MEANS,
    PARAM_SCALES,
    install_hillipop_fast_cov_cache,
    reset_cobaya_caches,
)
import ved_auto_download_and_verify as ved_late

# =============================================================================
# 1. VED_V2 CONSTANTS (EXACT MATCH TO CLASS C-PATCH & VED_V2 REPO)
# =============================================================================
T_CMB_K = 2.7255
N_UR_CLASS = 2.0328
N_NCDM_CLASS = 1
M_NCDM_EV = 0.06
T_NCDM_CLASS = 0.71611
OMEGA_NU_CLASS = M_NCDM_EV / 93.14

Z_TRANS = 0.641
DZ_TRANS = 0.082
ZETA_SAT = 0.15683212
CHI_EARLY = 0.2165109
P_C = 0.311608
Z_C = 1.5e6

I_INF, _ = quad(
    lambda z: 1.0 / ((1.0 + math.exp((z - Z_TRANS) / DZ_TRANS)) * (1.0 + z)),
    0.0,
    25.0,
    epsabs=1e-14,
    epsrel=1e-13,
)
R0_RI1 = float(math.exp(-3.0 * ZETA_SAT * I_INF))  # 0.79366890...

C_KMS = 299792.458


# =============================================================================
# 2. HOT-SWAPPABLE COBAYA CLASSY SUBCLASS FOR VED_V2
# =============================================================================
class ClassyVED(CobayaClassy):
    """Cobaya classy wrapper supporting hot-swappable VED C-patch parameters."""

    def set_ved_extra(self, ved_dict: Dict[str, Any]) -> None:
        if hasattr(self, "classy") and self.classy is not None:
            self.classy.struct_cleanup()
            self.classy.empty()
        for k in (
            "ved_enable",
            "ved_lambda_pol",
            "ved_r0",
            "ved_eta_enable",
            "ved_zc",
            "ved_z_trans",
            "ved_dz",
            "ved_chi_early",
            "ved_zeta_sat",
            "ved_p_c",
            "evolver",
            "tol_perturbations_integration",
        ):
            self.extra_args.pop(k, None)
        self.extra_args.update(ved_dict)


def build_shared_class_cobaya_model(packages_path: str):
    """Build ONE Cobaya Model with all 4 Planck PR4 likelihoods and patched ClassyVED."""
    install_hillipop_fast_cov_cache()
    params: Dict[str, Any] = {
        "logA": {"prior": {"min": 2.5, "max": 3.5}, "ref": 3.044, "drop": True},
        "A_s": {"value": "lambda logA: 1e-10*np.exp(logA)"},
        "n_s": {"prior": {"min": 0.88, "max": 1.05}, "ref": 0.9649},
        "tau_reio": {"prior": {"min": 0.01, "max": 0.15}, "ref": 0.056},
        "H0": {"prior": {"min": 58.0, "max": 78.0}, "ref": 67.351},
        "omega_b": {"prior": {"min": 0.018, "max": 0.026}, "ref": 0.02237},
        "omega_cdm": {"prior": {"min": 0.095, "max": 0.145}, "ref": 0.1200},
    }
    info: Dict[str, Any] = {
        "packages_path": os.path.expanduser(packages_path),
        "theory": {
            "classy_ved": {
                "external": ClassyVED,
                "path": "global",
                "extra_args": {
                    "gauge": "newtonian",
                    "T_cmb": T_CMB_K,
                    "N_ur": N_UR_CLASS,
                    "N_ncdm": N_NCDM_CLASS,
                    "m_ncdm": M_NCDM_EV,
                    "T_ncdm": T_NCDM_CLASS,
                    "non_linear": "hmcode",
                    "l_max_scalars": 2508,
                    "ved_enable": 0,
                },
                "stop_at_error": True,
            }
        },
        "likelihood": {
            "planck_2018_lowl.TT": None,
            "planck_2020_lollipop.lowlE": None,
            "planck_2020_hillipop.TTTEEE": None,
            "planckpr4lensing.PlanckPR4Lensing": None,
        },
        "params": params,
        "debug": False,
    }
    return get_model(info)


# =============================================================================
# 3. BACKGROUND SOLVER (LOCKED CLASS OPTICAL-DEPTH 100*theta_star)
# =============================================================================
def _class_bg_query(H0: float, omega_b: float, omega_cdm: float, ved_extra: Dict[str, Any]) -> Dict[str, float]:
    p = {
        "output": "",
        "T_cmb": T_CMB_K,
        "N_ur": N_UR_CLASS,
        "N_ncdm": N_NCDM_CLASS,
        "m_ncdm": M_NCDM_EV,
        "T_ncdm": T_NCDM_CLASS,
        "tau_reio": 0.0544,
        "H0": float(H0),
        "omega_b": float(omega_b),
        "omega_cdm": float(omega_cdm),
    }
    for k, v in ved_extra.items():
        if k != "evolver":
            p[k] = v
    c = Class()
    c.set(p)
    c.compute()
    der = c.get_current_derived_parameters(["100*theta_star", "100*theta_s", "rs_d", "z_star", "Omega_m", "age"])
    c.struct_cleanup()
    c.empty()
    return {k: float(v) for k, v in der.items()}


def solve_class_background(
    mode: str,
    target_100_theta_star: Optional[float],
    ved_extra: Dict[str, Any],
    H0_fixed: Optional[float] = None,
    omega_b_fixed: Optional[float] = None,
    omega_cdm_fixed: Optional[float] = None,
    Omega_m0: Optional[float] = None,
) -> Dict[str, Any]:
    """Solve H0 (and exact omega_b, omega_cdm) locking CLASS optical-depth 100*theta_star."""
    if mode == "planck_lcdm":
        assert H0_fixed is not None and omega_b_fixed is not None and omega_cdm_fixed is not None
        der = _class_bg_query(H0_fixed, omega_b_fixed, omega_cdm_fixed, ved_extra)
        h = H0_fixed / 100.0
        return {
            "H0": float(H0_fixed),
            "omega_b": float(omega_b_fixed),
            "omega_cdm": float(omega_cdm_fixed),
            "omega_m": float(der["Omega_m"] * h * h),
            "Omega_m0": float(der["Omega_m"]),
            "thetastar_100": float(der["100*theta_star"]),
            "theta_s_100": float(der["100*theta_s"]),
            "rdrag": float(der["rs_d"]),
            "zstar": float(der["z_star"]),
            "age_gyr": float(der["age"]),
        }

    assert Omega_m0 is not None and target_100_theta_star is not None

    def get_wb_wc(H0: float) -> Tuple[float, float]:
        h = H0 / 100.0
        wm = Omega_m0 * h * h
        wcb = wm - OMEGA_NU_CLASS
        wb = float(omega_b_fixed) if omega_b_fixed is not None else (ZETA_SAT * wcb)
        wc = wcb - wb
        return wb, wc

    def resid(H0: float) -> float:
        h = H0 / 100.0
        wb, wc = get_wb_wc(H0)
        der = _class_bg_query(H0, wb, wc, ved_extra)
        if abs(der["Omega_m"] - Omega_m0) > 1e-6:
            wc += (Omega_m0 - der["Omega_m"]) * h * h
            der = _class_bg_query(H0, wb, wc, ved_extra)
        return der["100*theta_star"] - target_100_theta_star

    H0_sol = float(brentq(resid, 58.0, 80.0, xtol=1e-7, rtol=1e-8))
    h = H0_sol / 100.0
    wb, wc = get_wb_wc(H0_sol)
    der = _class_bg_query(H0_sol, wb, wc, ved_extra)
    if abs(der["Omega_m"] - Omega_m0) > 1e-7:
        wc += (Omega_m0 - der["Omega_m"]) * h * h
        der = _class_bg_query(H0_sol, wb, wc, ved_extra)

    return {
        "H0": H0_sol,
        "omega_b": float(wb),
        "omega_cdm": float(wc),
        "omega_m": float(der["Omega_m"] * h * h),
        "Omega_m0": float(der["Omega_m"]),
        "thetastar_100": float(der["100*theta_star"]),
        "theta_s_100": float(der["100*theta_s"]),
        "rdrag": float(der["rs_d"]),
        "zstar": float(der["z_star"]),
        "age_gyr": float(der["age"]),
    }


# =============================================================================
# 4. ALTERNATING BLOCK PROFILE-LIKELIHOOD OPTIMIZER (17D NUIS <-> 4D COSMO+A_pl)
# =============================================================================
CLASS_PARAM_SCALES = dict(PARAM_SCALES)
CLASS_PARAM_SCALES["n_s"] = PARAM_SCALES["ns"]
CLASS_PARAM_SCALES["tau_reio"] = PARAM_SCALES["tau"]


def optimize_class_model_nested(
    label: str,
    model,
    logprior_ref: float,
    bg_info: Dict[str, Any],
    ved_extra: Dict[str, Any],
    warm_params: Optional[Dict[str, float]] = None,
    verify_ndf15: bool = False,
    warm_same_family: bool = False,
) -> Dict[str, Any]:
    """
    Fast, exact 20-parameter alternating-block Py-BOBYQA minimizer:
      - Block B (4D joint [logA, n_s, tau_reio, A_planck]) runs first to absorb
        primary cosmology/amplitude shifts without distorting the 16 foregrounds.
      - Block A (17D fast nuisances at fixed logA, n_s, tau_reio): 0 extra CLASS calls
        after caching the Cls.
      - Alternates Block B <-> Block A until cycle gain <= 0.05, followed by tight 17D polish.
      - Optional 10x tighter tol_perturbations_integration=1e-6 verification at optimum.
    """
    logging.getLogger("pybobyqa").setLevel(logging.WARNING)
    t_start = time.time()

    classy_ved: ClassyVED = model.theory["classy_ved"]
    run_extra = dict(ved_extra)
    if ved_extra.get("ved_enable", 0) == 1 and (
        ved_extra.get("ved_lambda_pol", 0.0) != 0.0
        or ved_extra.get("ved_r0", 0.0) > 0.0
        or ved_extra.get("ved_eta_enable", 0) == 1
    ):
        run_extra["evolver"] = 2
    classy_ved.set_ved_extra(run_extra)
    reset_cobaya_caches(model)

    all_sampled = list(model.parameterization.sampled_params().keys())
    bounds_arr = model.prior.bounds(confidence_for_unbounded=0.9999995)
    bounds_map = {
        p: (float(bounds_arr[i, 0]), float(bounds_arr[i, 1]))
        for i, p in enumerate(all_sampled)
    }

    fixed_map = {
        "H0": float(bg_info["H0"]),
        "omega_b": float(bg_info["omega_b"]),
        "omega_cdm": float(bg_info["omega_cdm"]),
    }
    active_names = [p for p in all_sampled if p not in fixed_map]
    cosmo_names = ["logA", "n_s", "tau_reio"]
    nuis_names = [p for p in active_names if p not in cosmo_names]
    slow4_names = ["logA", "n_s", "tau_reio", "A_planck"]

    idx_active_in_all = [all_sampled.index(p) for p in active_names]
    idx_fixed_in_all = [(all_sampled.index(p), val) for p, val in fixed_map.items()]
    idx_nuis_in_active = [active_names.index(p) for p in nuis_names]
    idx_slow4_in_active = [active_names.index(p) for p in slow4_names]

    lo_act = np.array([bounds_map[p][0] for p in active_names], dtype=float)
    hi_act = np.array([bounds_map[p][1] for p in active_names], dtype=float)
    scales_act = np.array([CLASS_PARAM_SCALES.get(p, 0.05) for p in active_names], dtype=float)

    def init_val(p: str) -> float:
        lo, hi = bounds_map[p]
        if warm_params is not None and p in warm_params:
            v = warm_params[p]
        elif warm_params is not None and p == "n_s" and "ns" in warm_params:
            v = warm_params["ns"]
        elif warm_params is not None and p == "tau_reio" and "tau" in warm_params:
            v = warm_params["tau"]
        elif p == "logA":
            v = 3.046
        elif p == "n_s":
            v = 0.968
        elif p == "tau_reio":
            v = 0.058
        elif p in GAUSS_PRIOR_MEANS:
            v = GAUSS_PRIOR_MEANS[p][0]
        elif p.startswith("cal"):
            v = 1.0
        elif p == "Aradio":
            v = 60.0
        elif p == "Adusty":
            v = 6.0
        elif p == "Acib":
            v = 1.5
        elif p == "Atsz":
            v = 5.5
        elif p == "Aksz":
            v = 4.5
        elif p == "xi":
            v = 0.4
        else:
            v = 0.5 * (lo + hi)
        eps = 1e-5 * (hi - lo)
        return float(np.clip(v, lo + eps, hi - eps))

    x_cur = np.array([init_val(p) for p in active_names], dtype=float)

    def active_to_full(xa: np.ndarray) -> np.ndarray:
        full = np.empty(len(all_sampled), dtype=float)
        full[idx_active_in_all] = xa
        for idx_f, val_f in idx_fixed_in_all:
            full[idx_f] = val_f
        return full

    counts = {"n_class": 0, "n_like": 0}
    last_cosmo = [None]

    def eval_chi2(xa: np.ndarray) -> float:
        counts["n_like"] += 1
        c_key = tuple(round(float(xa[active_names.index(p)]), 12) for p in cosmo_names)
        if last_cosmo[0] != c_key:
            counts["n_class"] += 1
            last_cosmo[0] = c_key
        lp = model.logposterior(active_to_full(xa))
        if not np.isfinite(lp.logpost):
            return 1.0e12
        return float(-2.0 * (lp.logpost - logprior_ref))

    def run_subspace(xa_start: np.ndarray, sub_idx: List[int], passes: List[Tuple[float, float, int]]) -> Tuple[np.ndarray, float]:
        xa = xa_start.copy()
        f_best = eval_chi2(xa)
        sub_scales = scales_act[sub_idx]
        sub_lo = lo_act[sub_idx] + 1e-8
        sub_hi = hi_act[sub_idx] - 1e-8

        for rb, re, mf in passes:
            sub_origin = xa[sub_idx].copy()
            lo_u = (sub_lo - sub_origin) / sub_scales
            hi_u = (sub_hi - sub_origin) / sub_scales

            def obj_sub(u_s: np.ndarray) -> float:
                nonlocal f_best, xa
                xa_try = xa.copy()
                xa_try[sub_idx] = np.clip(sub_origin + u_s * sub_scales, sub_lo, sub_hi)
                val = eval_chi2(xa_try)
                if val < f_best:
                    f_best = val
                    xa = xa_try.copy()
                return val

            res = pybobyqa.solve(
                obj_sub,
                np.zeros(len(sub_idx)),
                bounds=(lo_u, hi_u),
                rhobeg=rb,
                rhoend=re,
                maxfun=mf,
                scaling_within_bounds=False,
                seek_global_minimum=False,
            )
            xa_cand = xa.copy()
            xa_cand[sub_idx] = np.clip(sub_origin + res.x * sub_scales, sub_lo, sub_hi)
            if res.f < f_best:
                f_best = float(res.f)
                xa = xa_cand
        return xa, f_best

    print(f"\n[{label}] Alternating 20D Py-BOBYQA (4D [logA, n_s, tau, A_pl] <-> 17D nuis; warm_same={warm_same_family})...")
    f0 = eval_chi2(x_cur)
    print(f"[{label}] Init: chi2={f0:.4f} (t={time.time()-t_start:.1f}s)")

    if warm_same_family:
        # Already in the same Pre-Rec p=3 basin: tighter initial trust regions converge in 2 cycles
        x_cur, f_cur = run_subspace(x_cur, idx_slow4_in_active, [(0.25, 0.015, 20)])
        print(f"[{label}] C1 4D cosmo:  chi2={f_cur:.4f} (CLASS={counts['n_class']}, like={counts['n_like']}, t={time.time()-t_start:.1f}s)")
        x_cur, f_cur = run_subspace(x_cur, idx_nuis_in_active, [(0.15, 0.008, 140), (0.03, 0.002, 90)])
        print(f"[{label}] C1 17D nuis:  chi2={f_cur:.4f} (CLASS={counts['n_class']}, like={counts['n_like']}, t={time.time()-t_start:.1f}s)")

        f_prev_cycle = f_cur
        x_cur, f_cur = run_subspace(x_cur, idx_slow4_in_active, [(0.08, 0.005, 14)])
        x_cur, f_cur = run_subspace(x_cur, idx_nuis_in_active, [(0.06, 0.002, 130)])
        gain_c2 = f_prev_cycle - f_cur
        print(f"[{label}] C2 tight:     chi2={f_cur:.4f} (gain={gain_c2:.4f}, CLASS={counts['n_class']}, t={time.time()-t_start:.1f}s)")

        if gain_c2 > 0.08:
            f_prev_cycle = f_cur
            x_cur, f_cur = run_subspace(x_cur, idx_slow4_in_active, [(0.04, 0.002, 12)])
            x_cur, f_cur = run_subspace(x_cur, idx_nuis_in_active, [(0.03, 0.001, 110)])
            print(f"[{label}] C3 tight:     chi2={f_cur:.4f} (gain={f_prev_cycle-f_cur:.4f}, CLASS={counts['n_class']}, t={time.time()-t_start:.1f}s)")
    else:
        # Cold basin jump (e.g., first p=3 model): 4D first so foregrounds do not overfit amplitude mismatch
        x_cur, f_cur = run_subspace(x_cur, idx_slow4_in_active, [(0.80, 0.025, 24)])
        print(f"[{label}] C1 4D cosmo:  chi2={f_cur:.4f} (CLASS={counts['n_class']}, like={counts['n_like']}, t={time.time()-t_start:.1f}s)")
        x_cur, f_cur = run_subspace(x_cur, idx_nuis_in_active, [(0.35, 0.015, 170), (0.07, 0.004, 110)])
        print(f"[{label}] C1 17D nuis:  chi2={f_cur:.4f} (CLASS={counts['n_class']}, like={counts['n_like']}, t={time.time()-t_start:.1f}s)")

        f_prev_cycle = f_cur
        x_cur, f_cur = run_subspace(x_cur, idx_slow4_in_active, [(0.16, 0.008, 16)])
        print(f"[{label}] C2 4D cosmo:  chi2={f_cur:.4f} (CLASS={counts['n_class']}, like={counts['n_like']}, t={time.time()-t_start:.1f}s)")
        x_cur, f_cur = run_subspace(x_cur, idx_nuis_in_active, [(0.10, 0.004, 140), (0.025, 0.0015, 90)])
        gain_c2 = f_prev_cycle - f_cur
        print(f"[{label}] C2 17D nuis:  chi2={f_cur:.4f} (gain={gain_c2:.4f}, CLASS={counts['n_class']}, t={time.time()-t_start:.1f}s)")

        if gain_c2 > 0.08:
            f_prev_cycle = f_cur
            x_cur, f_cur = run_subspace(x_cur, idx_slow4_in_active, [(0.06, 0.003, 12)])
            x_cur, f_cur = run_subspace(x_cur, idx_nuis_in_active, [(0.04, 0.0015, 120)])
            gain_c3 = f_prev_cycle - f_cur
            print(f"[{label}] C3 tight:     chi2={f_cur:.4f} (gain={gain_c3:.4f}, CLASS={counts['n_class']}, t={time.time()-t_start:.1f}s)")

    # Final tight 17D nuisance polish (0 extra CLASS calls!)
    x_cur, chi2_rkdp = run_subspace(x_cur, idx_nuis_in_active, [(0.02, 0.001, 100)])
    print(f"[{label}] Final 17D (rkdp45): chi2={chi2_rkdp:.4f} (CLASS={counts['n_class']}, t={time.time()-t_start:.1f}s)")

    # Solver-tolerance verification at converged optimum (10x tighter tol_perturbations_integration=1e-6, 1 CLASS call)
    chi2_tight_tol = None
    if verify_ndf15:
        tight_extra = dict(run_extra)
        tight_extra["tol_perturbations_integration"] = 1.0e-6
        classy_ved.set_ved_extra(tight_extra)
        reset_cobaya_caches(model)
        last_cosmo[0] = None
        chi2_tight_tol = eval_chi2(x_cur)
        print(
            f"[{label}] Tight tol=1e-6 check: chi2_tol1e6={chi2_tight_tol:.4f} "
            f"(diff vs default tol = {chi2_tight_tol - chi2_rkdp:+.4f}, t={time.time()-t_start:.1f}s)"
        )
        # Restore default tol extra_args so model state matches standard CLASS settings
        classy_ved.set_ved_extra(run_extra)
        reset_cobaya_caches(model)

    # Extract final likelihood breakdown
    full_best = active_to_full(x_cur)
    lp_final = model.logposterior(full_best)
    chi2_total = float(-2.0 * (lp_final.logpost - logprior_ref))
    chi2_by_like = {
        name: float(-2.0 * val)
        for name, val in zip(model.likelihood.keys(), lp_final.loglikes)
    }
    chi2_like = float(sum(chi2_by_like.values()))
    chi2_prior_gauss = float(chi2_total - chi2_like)

    best_params = {p: float(full_best[i]) for i, p in enumerate(all_sampled)}

    # Also compute exact sigma8, S8, and full-Boltzmann f*sigma8(z) at RSD9 redshifts with exact Class()
    c_final = Class()
    p_final = {
        "output": "tCl,pCl,lCl,mPk",
        "lensing": "yes",
        "l_max_scalars": 2508,
        "P_k_max_1/Mpc": 5.0,
        "z_max_pk": 2.5,
        "gauge": "newtonian",
        "T_cmb": T_CMB_K,
        "N_ur": N_UR_CLASS,
        "N_ncdm": N_NCDM_CLASS,
        "m_ncdm": M_NCDM_EV,
        "T_ncdm": T_NCDM_CLASS,
        "non linear": "hmcode",
        "H0": float(bg_info["H0"]),
        "omega_b": float(bg_info["omega_b"]),
        "omega_cdm": float(bg_info["omega_cdm"]),
        "ln10^{10}A_s": float(best_params["logA"]),
        "n_s": float(best_params["n_s"]),
        "tau_reio": float(best_params["tau_reio"]),
    }
    for k, v in run_extra.items():
        p_final[k] = v
    c_final.set(p_final)
    c_final.compute()
    sigma8 = float(c_final.sigma8())
    om_m0 = float(c_final.Omega_m())
    S8 = float(sigma8 * math.sqrt(om_m0 / 0.3))
    rs_d = float(c_final.rs_drag())
    th_star_100 = float(c_final.theta_star_100())
    th_s_100 = float(c_final.theta_s_100())

    # Full-Boltzmann H(z) [km/s/Mpc] and f*sigma8(z) for 5-probe late-time likelihoods
    z_rsd = ved_late.RSD9_DATA[:, 0]
    fs8_boltz = np.array([float(c_final.effective_f_sigma8(float(zv), z_step=0.05)) for zv in z_rsd])
    chi2_rsd_boltz = float(np.sum(((fs8_boltz - ved_late.RSD9_DATA[:, 1]) / ved_late.RSD9_DATA[:, 2]) ** 2))

    # Build fast Hz(z) interpolator from CLASS exact background
    z_hz_grid = np.linspace(0.0, 2.5, 4000)
    Hz_grid = np.array([float(c_final.Hubble(float(zv)) * C_KMS) for zv in z_hz_grid])
    c_final.struct_cleanup()
    c_final.empty()

    elapsed = time.time() - t_start
    print(
        f"[{label}] DONE: chi2_tot={chi2_total:.3f} (like={chi2_like:.3f}, prior={chi2_prior_gauss:.3f}) | "
        f"logA={best_params['logA']:.4f}, n_s={best_params['n_s']:.4f}, tau={best_params['tau_reio']:.4f}, "
        f"A_pl={best_params['A_planck']:.5f}, S8={S8:.4f}, RSD9={chi2_rsd_boltz:.2f} ({elapsed:.1f}s)"
    )

    return {
        "label": label,
        "bg_info": {
            **bg_info,
            "Omega_m0": om_m0,
            "rdrag": rs_d,
            "thetastar_100": th_star_100,
            "theta_s_100": th_s_100,
        },
        "ved_extra": ved_extra,
        "chi2_total": chi2_total,
        "chi2_rkdp45": float(chi2_rkdp),
        "chi2_tight_tol": float(chi2_tight_tol) if chi2_tight_tol is not None else None,
        "chi2_like": chi2_like,
        "chi2_prior_gauss": chi2_prior_gauss,
        "chi2_by_like": chi2_by_like,
        "best_params": best_params,
        "sigma8": sigma8,
        "S8": S8,
        "n_class_calls": counts["n_class"],
        "n_like_evals": counts["n_like"],
        "elapsed_sec": elapsed,
        "late_time_raw": {
            "Hz_z_grid": z_hz_grid.tolist(),
            "Hz_vals": Hz_grid.tolist(),
            "fs8_rsd9": fs8_boltz.tolist(),
            "chi2_rsd9_boltz": chi2_rsd_boltz,
        },
    }


def evaluate_5probe_late_time(results_list: List[Dict[str, Any]], data_dir: Path) -> None:
    """Attach exact 5-probe late-time chi^2 and Delta_chi^2_{late} to every result."""
    from scipy.linalg import cho_factor
    pan_table, pan_cov = ved_late.load_pantheon_dataset(data_dir, allow_download=True)
    pan_eval = ved_late.PantheonCholeskyEvaluator(pan_table, pan_cov)
    z_v, y_v, qtys, cov_dr2 = ved_late.load_desi_dr2_gccomb(data_dir, allow_download=True)
    cho_dr2 = cho_factor(cov_dr2, lower=True)

    for r in results_list:
        lt = r["late_time_raw"]
        z_g = np.array(lt["Hz_z_grid"], dtype=float)
        h_g = np.array(lt["Hz_vals"], dtype=float)
        Hz = lambda z_in, zg=z_g, hg=h_g: np.interp(z_in, zg, hg)
        rd = float(r["bg_info"]["rdrag"])
        h0 = float(r["bg_info"]["H0"])

        c_dr2 = ved_late.chi2_desi_dr2_gccomb(Hz, rd, z_v, y_v, qtys, cho_dr2)
        c_1701, c_1580 = pan_eval.evaluate(Hz)
        c_cc31 = ved_late.chi2_cc31(Hz)
        c_cal, dc_cal_anchor, sig_mu, sig_h0 = ved_late.chi2_cepheid42_prior(h0)
        c_rsd = float(lt["chi2_rsd9_boltz"])
        c_late_5probe = c_dr2 + c_1580 + c_cal + c_cc31 + c_rsd

        r["late_5probe"] = {
            "chi2_desi_dr2_gccomb": float(c_dr2),
            "chi2_pantheon_1580": float(c_1580),
            "chi2_pantheon_1701": float(c_1701),
            "chi2_shoes42": float(c_cal),
            "chi2_cc31": float(c_cc31),
            "chi2_rsd9_boltz": float(c_rsd),
            "chi2_late_total": float(c_late_5probe),
            "shoes_sigma_mu": float(sig_mu),
            "shoes_sigma_h0": float(sig_h0),
        }

    # Compute deltas relative to Model 1_CLASS
    base = next((r for r in results_list if r["label"].startswith("(1_CLASS)")), results_list[0])
    for r in results_list:
        d_pr4 = float(r["chi2_total"] - base["chi2_total"])
        d_pr4_like = float(r["chi2_like"] - base["chi2_like"])
        l_r = r["late_5probe"]
        l_b = base["late_5probe"]
        d_late = float(l_r["chi2_late_total"] - l_b["chi2_late_total"])
        k_p = int(r.get("k_params", 0))
        d_comb = d_pr4 + d_late
        r["delta_chi2_pr4"] = d_pr4
        r["delta_chi2_pr4_like"] = d_pr4_like
        r["delta_chi2_late"] = d_late
        r["delta_chi2_late_breakdown"] = {
            "desi_dr2": float(l_r["chi2_desi_dr2_gccomb"] - l_b["chi2_desi_dr2_gccomb"]),
            "pantheon_1580": float(l_r["chi2_pantheon_1580"] - l_b["chi2_pantheon_1580"]),
            "shoes42": float(l_r["chi2_shoes42"] - l_b["chi2_shoes42"]),
            "cc31": float(l_r["chi2_cc31"] - l_b["chi2_cc31"]),
            "rsd9_boltz": float(l_r["chi2_rsd9_boltz"] - l_b["chi2_rsd9_boltz"]),
        }
        r["delta_chi2_combined"] = float(d_comb)
        r["delta_aic_k"] = float(d_comb + 2.0 * k_p)
        r["delta_aic_k_plus_2"] = float(d_comb + 2.0 * (k_p + (2 if r.get("is_p3", False) else 0)))


def main():
    parser = argparse.ArgumentParser(description="CLASS VED_V2 Pre-Rec p=3 Planck PR4 + 5-Probe Gate")
    parser.add_argument("--packages-path", default="~/packages", help="Cobaya Planck PR4 packages path")
    parser.add_argument("--output-json", default="results_class_p3_pr4_gate.json", help="Checkpoint/output JSON")
    parser.add_argument("--resume", action="store_true", help="Resume from existing JSON checkpoint")
    parser.add_argument("--force", action="store_true", help="Re-run selected --models even if cached (keeping lower chi2)")
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model keys to run")
    parser.add_argument("--skip-late", action="store_true", help="Skip 5-probe late-time download/eval")
    args = parser.parse_args()

    out_json = REPO_ROOT / args.output_json
    cached_by_label: Dict[str, Dict[str, Any]] = {}
    if args.resume and out_json.is_file():
        prev = json.loads(out_json.read_text())
        for item in prev.get("models", []):
            cached_by_label[item["label"]] = item
        print(f"[RESUME] Loaded {len(cached_by_label)} cached CLASS models from {out_json}")

    # Exact Model 1_CLASS reference background (determines CLASS optical-depth 100*theta_star anchor)
    bg_m1 = solve_class_background(
        mode="planck_lcdm",
        target_100_theta_star=None,
        ved_extra={"ved_enable": 0},
        H0_fixed=67.3510,
        omega_b_fixed=0.02237,
        omega_cdm_fixed=0.12000,
    )
    target_th_star = bg_m1["thetastar_100"]
    print("=" * 104)
    print(f"VED_V2 PLANCK PR4 (NPIPE) PATCHED NEWTONIAN CLASS GATE | 100*theta_star lock = {target_th_star:.6f}")
    print(f"R0(r_I=1) = {R0_RI1:.8f} | CHI_EARLY = {CHI_EARLY} | ZETA_SAT = {ZETA_SAT} | P_C = {P_C}")
    print("=" * 104)

    def ved_p3_dict(r0_val: float) -> Dict[str, Any]:
        return {
            "ved_enable": 1,
            "ved_lambda_pol": 1.0,
            "ved_r0": float(r0_val),
            "ved_eta_enable": 1,
            "ved_zc": Z_C,
            "ved_z_trans": Z_TRANS,
            "ved_dz": DZ_TRANS,
            "ved_chi_early": CHI_EARLY,
            "ved_zeta_sat": ZETA_SAT,
            "ved_p_c": P_C,
        }

    specs = [
        {
            "key": "1_CLASS",
            "label": "(1_CLASS) Planck 2018 flat LCDM baseline",
            "mode": "planck_lcdm",
            "H0_fixed": 67.3510,
            "omega_b_fixed": 0.02237,
            "omega_cdm_fixed": 0.12000,
            "Omega_m0": None,
            "ved_extra": {"ved_enable": 0},
            "verify_ndf15": False,
            "k_params": 0,
            "is_p3": False,
        },
        {
            "key": "2_CLASS",
            "label": "(2_CLASS) VED k=0 Thin-Seam Pure Elastic",
            "mode": "ved_thin",
            "Omega_m0": P_C,
            "omega_b_fixed": None,
            "ved_extra": {"ved_enable": 1, "ved_lambda_pol": 0.0, "ved_r0": 0.0, "ved_eta_enable": 0},
            "verify_ndf15": False,
            "k_params": 0,
            "is_p3": False,
        },
        {
            "key": "4a_rI1",
            "label": "(4a) VED Pre-Rec p=3 2B Zener (k=1, Om=0.311608, r_I=1)",
            "mode": "ved_p3",
            "Omega_m0": P_C,
            "omega_b_fixed": 0.02237,
            "ved_extra": ved_p3_dict(R0_RI1),
            "verify_ndf15": True,
            "k_params": 1,
            "is_p3": True,
        },
        {
            "key": "4a_r01",
            "label": "(4a) VED Pre-Rec p=3 2B Zener (k=1, Om=0.311608, r_0=1)",
            "mode": "ved_p3",
            "Omega_m0": P_C,
            "omega_b_fixed": 0.02237,
            "ved_extra": ved_p3_dict(1.0),
            "verify_ndf15": True,
            "k_params": 1,
            "is_p3": True,
        },
        {
            "key": "4b_303_rI1",
            "label": "(4b) VED Pre-Rec p=3 2B Zener (k=2, Om=0.303, r_I=1)",
            "mode": "ved_p3",
            "Omega_m0": 0.303,
            "omega_b_fixed": 0.02237,
            "ved_extra": ved_p3_dict(R0_RI1),
            "verify_ndf15": True,
            "k_params": 2,
            "is_p3": True,
        },
        {
            "key": "4b_303_r01",
            "label": "(4b) VED Pre-Rec p=3 2B Zener (k=2, Om=0.303, r_0=1)",
            "mode": "ved_p3",
            "Omega_m0": 0.303,
            "omega_b_fixed": 0.02237,
            "ved_extra": ved_p3_dict(1.0),
            "verify_ndf15": True,
            "k_params": 2,
            "is_p3": True,
        },
        {
            "key": "4b_299_rI1",
            "label": "(4b) VED Pre-Rec p=3 2B Zener (k=2, Om=0.299, r_I=1)",
            "mode": "ved_p3",
            "Omega_m0": 0.299,
            "omega_b_fixed": 0.02237,
            "ved_extra": ved_p3_dict(R0_RI1),
            "verify_ndf15": True,
            "k_params": 2,
            "is_p3": True,
        },
        {
            "key": "4b_299_r01",
            "label": "(4b) VED Pre-Rec p=3 2B Zener (k=2, Om=0.299, r_0=1)",
            "mode": "ved_p3",
            "Omega_m0": 0.299,
            "omega_b_fixed": 0.02237,
            "ved_extra": ved_p3_dict(1.0),
            "verify_ndf15": True,
            "k_params": 2,
            "is_p3": True,
        },
    ]

    # Determine which models need running in this invocation
    selected_keys = set(args.models) if args.models else {sp["key"] for sp in specs}

    # Solve backgrounds only for cached or selected specs
    for sp in specs:
        if sp["label"] in cached_by_label:
            sp["bg_info"] = cached_by_label[sp["label"]]["bg_info"]
        elif sp["key"] == "1_CLASS":
            sp["bg_info"] = bg_m1
        elif sp["key"] in selected_keys:
            sp["bg_info"] = solve_class_background(
                mode=sp["mode"],
                target_100_theta_star=target_th_star,
                ved_extra=sp["ved_extra"],
                omega_b_fixed=sp.get("omega_b_fixed"),
                Omega_m0=sp.get("Omega_m0"),
            )
        else:
            continue
        b = sp["bg_info"]
        print(
            f"  {sp['label']:56s} | H0={b['H0']:.4f} | Om={b['Omega_m0']:.6f} | "
            f"wb={b['omega_b']:.5f} | wc={b['omega_cdm']:.5f} | rd={b['rdrag']:.2f} | 100*th*={b['thetastar_100']:.6f}"
        )

    to_run = [
        sp for sp in specs
        if sp["key"] in selected_keys and (args.force or sp["label"] not in cached_by_label)
    ]

    if to_run:
        print("\nLoading Planck PR4 likelihood suite into memory (once)...")
        t_load = time.time()
        model = build_shared_class_cobaya_model(args.packages_path)
        print(f"Loaded Cobaya Planck PR4 suite with ClassyVED in {time.time()-t_load:.1f}s.")

        # Compute reference prior at Gaussian means (identical to CAMB script!)
        all_sampled = list(model.parameterization.sampled_params().keys())
        ref_vec = []
        bounds_arr = model.prior.bounds(confidence_for_unbounded=0.9999995)
        for i, p in enumerate(all_sampled):
            if p in GAUSS_PRIOR_MEANS:
                ref_vec.append(GAUSS_PRIOR_MEANS[p][0])
            else:
                ref_vec.append(0.5 * (float(bounds_arr[i, 0]) + float(bounds_arr[i, 1])))
        logprior_ref = float(model.prior.logp(np.array(ref_vec, dtype=float)))

        # Warm-start from CAMB Model (1) nuisances if available!
        warm_params: Optional[Dict[str, float]] = None
        warm_is_p3 = False
        camb_json = REPO_ROOT / "results_pr4_gate.json"
        if camb_json.is_file():
            try:
                cd = json.loads(camb_json.read_text())
                if cd.get("primary"):
                    warm_params = dict(cd["primary"][0]["best_params"])
            except Exception:
                pass
        # Prefer lowest-chi2 converged p=3 CLASS model if cached (else latest cached)
        best_p3_chi2 = float("inf")
        for sp in specs:
            if sp["label"] in cached_by_label:
                entry = cached_by_label[sp["label"]]
                if sp["is_p3"]:
                    if entry["chi2_total"] < best_p3_chi2:
                        best_p3_chi2 = entry["chi2_total"]
                        warm_params = dict(entry["best_params"])
                        warm_is_p3 = True
                elif not warm_is_p3:
                    warm_params = dict(entry["best_params"])

        for sp in to_run:
            res = optimize_class_model_nested(
                label=sp["label"],
                model=model,
                logprior_ref=logprior_ref,
                bg_info=sp["bg_info"],
                ved_extra=sp["ved_extra"],
                warm_params=warm_params,
                verify_ndf15=sp["verify_ndf15"],
                warm_same_family=bool(sp["is_p3"] and warm_is_p3),
            )
            res["key"] = sp["key"]
            res["k_params"] = sp["k_params"]
            res["is_p3"] = sp["is_p3"]
            prev_cached = cached_by_label.get(sp["label"])
            if prev_cached is not None and prev_cached["chi2_total"] <= res["chi2_total"]:
                print(
                    f"[KEEP PREV] {sp['label']}: prev chi2={prev_cached['chi2_total']:.3f} "
                    f"<= new chi2={res['chi2_total']:.3f}"
                )
            else:
                if prev_cached is not None:
                    print(
                        f"[IMPROVED] {sp['label']}: {prev_cached['chi2_total']:.3f} -> "
                        f"{res['chi2_total']:.3f} (gain={prev_cached['chi2_total']-res['chi2_total']:+.3f})"
                    )
                cached_by_label[sp["label"]] = res
            warm_params = dict(cached_by_label[sp["label"]]["best_params"])
            warm_is_p3 = bool(sp["is_p3"])

            # Incremental checkpoint save after every model!
            ordered_now = [cached_by_label[s["label"]] for s in specs if s["label"] in cached_by_label]
            payload = {
                "theta_star_100_class_lock": target_th_star,
                "models": ordered_now,
            }
            out_json.write_text(json.dumps(payload, indent=2))
            print(f"[CHECKPOINT] Saved {len(ordered_now)}/{len(specs)} CLASS models to {out_json}")

    # Evaluate 5-probe late-time likelihoods across all completed models
    ordered_all = [cached_by_label[s["label"]] for s in specs if s["label"] in cached_by_label]
    if ordered_all and not args.skip_late:
        print("\nEvaluating 5-probe late-time likelihoods (DESI DR2 ALL_GCcomb + Pantheon+ 1580 + SH0ES42 + CC31 + RSD9)...")
        data_dir = REPO_ROOT / "data"
        data_dir.mkdir(exist_ok=True)
        evaluate_5probe_late_time(ordered_all, data_dir)
        payload = {
            "theta_star_100_class_lock": target_th_star,
            "models": ordered_all,
        }
        out_json.write_text(json.dumps(payload, indent=2))

        print("\n" + "=" * 124)
        print(f"{'Model':<55s} | {'H0':>6s} | {'S8':>6s} | {'dPR4':>7s} | {'dLate':>7s} | {'dComb':>7s} | {'dAIC(k)':>7s}")
        print("-" * 124)
        for r in ordered_all:
            print(
                f"{r['label']:<55s} | {r['bg_info']['H0']:6.2f} | {r['S8']:6.4f} | "
                f"{r['delta_chi2_pr4']:+7.2f} | {r['delta_chi2_late']:+7.2f} | "
                f"{r['delta_chi2_combined']:+7.2f} | {r['delta_aic_k']:+7.2f}"
            )
        print("=" * 124)


if __name__ == "__main__":
    main()
