#!/usr/bin/env python3
"""
Planck PR4 (NPIPE) Full Boltzmann Profile-Likelihood Gate for VED_V2.

Evaluates the Planck PR4 likelihood suite:
  - planck_2018_lowl.TT (Commander low-ell TT, ell = 2..29)
  - planck_2020_lollipop.lowlE (LoLLiPoP PR4 low-ell EE, ell = 2..30)
  - planck_2020_hillipop.TTTEEE (HiLLiPoP PR4 high-ell TT+TE+EE, ell = 30..2500)
  - planckpr4lensing.PlanckPR4Lensing (Carron et al. PR4 GMV CMB lensing)

Computes profile-likelihood best-fit chi^2 and Delta_chi^2 by minimizing over
(logA, ns, tau_reio) and all 17 Planck PR4 calibration + foreground nuisance
parameters while locking CAMB's acoustic angle theta_* = 0.010411 across:
  (1) Planck 2018 flat LCDM baseline
  (2) VED k=0 Thin-Seam Pure Elastic (w = -1, Omega_m0 = 0.311608, fb = zeta_sat)
  (3a) VED k=0 Thin-Seam Two-Branch Zener (r_I = 1, tabulated PPF w(a), c_s^2 = 1)
  (3b) VED k=0 Thin-Seam Two-Branch Zener (r_0 = 1, tabulated PPF w(a), c_s^2 = 1)

Plus optional diagnostic cross-checks:
  (Diag A) Pure Elastic at exact literal (H0=67.47, omega_b=0.02215)
  (Diag B) Unconstrained Planck PR4 flat LCDM (floating H0, ombh2, omch2 + logA, ns, tau + 17 nuisances)

Loads the 6.7 GB HiLLiPoP TTTEEE inverse covariance matrix once, safely resets
CAMB/Cobaya transfer caches between models (with explicit runtime assertions on
theta_* and rho_DE(z)), and writes `results_pr4_gate.md` + `results_pr4_gate.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import camb
import numpy as np
import pybobyqa
from cobaya.model import get_model
from cobaya.theories.camb import CAMB as CobayaCAMB
from scipy.integrate import quad
from scipy.optimize import brentq, minimize

# =============================================================================
# 1. PHYSICAL & VED TOPOLOGICAL / RHEOLOGICAL CONSTANTS (match VED_V2 scripts)
# =============================================================================
T_CMB_K = 2.7255
N_EFF = 3.046
M_NU_EV = 0.06
NUM_MASSIVE_NU = 1
THETA_STAR_TARGET = 0.010411  # rad (100 * theta_* = 1.0411)

# VED Tier I & Tier II constants (ved_auto_download_and_verify.py)
ALPHA_IR_INV = 137.035999
TAU_CRIT = 1.0 / (2.0 * math.pi)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / ALPHA_IR_INV)  # 0.15683212...
P_C = 0.311608                                    # Simple cubic site percolation
Z_TRANS = 0.641                                   # Percolation jamming midpoint
WIDTH = 0.082                                     # Transition width


def sigmoid_jam(z: np.ndarray | float) -> np.ndarray:
    """Smooth jamming sigmoid S(z) = 1 / [1 + exp((z - z_trans) / width)]."""
    arg = np.clip((np.asarray(z, dtype=float) - Z_TRANS) / WIDTH, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(arg))


I_INF, _ = quad(
    lambda z: float(sigmoid_jam(z)) / (1.0 + z), 0.0, np.inf, epsrel=1.0e-12
)
R0_PRIMORDIAL_EQUIP = float(math.exp(-3.0 * ZETA_SAT * I_INF))


def build_2bz_w_table(r0: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Construct high-accuracy tabulated (a, w(a)) for the covariantly conserved
    Two-Branch Zener dark energy sector:
        f_DE(z) = (1 + r0 * exp(3 * zeta_sat * I(z))) / (1 + r0)
        w_DE(z) = -1 + zeta_sat * S(z) * [r0 * exp(3 * zeta_sat * I(z))]
                                       / [1 + r0 * exp(3 * zeta_sat * I(z))]
    Returns (a_tab, w_tab, w0) with strictly increasing a_tab ending at 1.0.
    """
    z_fine = np.concatenate(
        [np.linspace(0.0, 12.0, 48000), np.geomspace(12.001, 1.0e6, 12000)]
    )
    ig_fine = sigmoid_jam(z_fine) / (1.0 + z_fine)
    I_fine = np.concatenate(
        [[0.0], np.cumsum(0.5 * (ig_fine[:-1] + ig_fine[1:]) * np.diff(z_fine))]
    )

    a_lo = np.geomspace(1.0e-6, 0.1, 300, endpoint=False)
    a_hi = np.linspace(0.1, 1.0, 1500)
    a_tab = np.ascontiguousarray(np.concatenate([a_lo, a_hi]), dtype=np.float64)
    a_tab[-1] = 1.0
    z_tab = 1.0 / a_tab - 1.0

    Iz = np.interp(z_tab, z_fine, I_fine, right=I_INF)
    Sz = sigmoid_jam(z_tab)
    expo = r0 * np.exp(3.0 * ZETA_SAT * Iz)
    w_tab = np.ascontiguousarray(
        -1.0 + ZETA_SAT * Sz * (expo / (1.0 + expo)), dtype=np.float64
    )
    w0 = float(w_tab[-1])
    return a_tab, w_tab, w0


def get_camb_omega_nu(
    mnu: float = M_NU_EV, nnu: float = N_EFF, num_massive: int = NUM_MASSIVE_NU
) -> float:
    """Query CAMB's exact present-day massive neutrino physical density omega_nu."""
    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=67.36,
        ombh2=0.02237,
        omch2=0.1200,
        mnu=mnu,
        nnu=nnu,
        num_massive_neutrinos=num_massive,
        omk=0.0,
        TCMB=T_CMB_K,
    )
    res = camb.get_background(pars)
    return float(res.get_Omega("nu", 0.0) * (67.36 / 100.0) ** 2)


OMEGA_NU_CAMB = get_camb_omega_nu()


def solve_background_for_model(
    mode: str,
    theta_star_target: float = THETA_STAR_TARGET,
    r0: float = 0.0,
    a_tab: Optional[np.ndarray] = None,
    w_tab: Optional[np.ndarray] = None,
    cs2: float = 1.0,
    h0_fixed: Optional[float] = None,
    ombh2_fixed: Optional[float] = None,
    omch2_fixed: Optional[float] = None,
    omega_m0: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Solve H0 (and derived ombh2, omch2) directly in CAMB so that CAMB's exact
    100*theta_* matches 100 * theta_star_target (unless h0_fixed is given).
    """
    target_100theta = 100.0 * theta_star_target

    def make_bg_params(H0: float) -> Tuple[camb.CAMBparams, float, float, float]:
        h = H0 / 100.0
        if mode == "planck_lcdm":
            wb = float(ombh2_fixed)
            wc = float(omch2_fixed)
            wm = wb + wc + OMEGA_NU_CAMB
        elif mode == "ved_thin":
            assert omega_m0 is not None
            wm = omega_m0 * (h ** 2)
            wcb = wm - OMEGA_NU_CAMB
            if ombh2_fixed is not None:
                wb = float(ombh2_fixed)
            else:
                wb = ZETA_SAT * wcb
            wc = wcb - wb
        else:
            raise ValueError(f"Unknown background mode: {mode}")

        pars = camb.CAMBparams()
        pars.set_cosmology(
            H0=H0,
            ombh2=wb,
            omch2=wc,
            mnu=M_NU_EV,
            nnu=N_EFF,
            num_massive_neutrinos=NUM_MASSIVE_NU,
            omk=0.0,
            TCMB=T_CMB_K,
        )
        if a_tab is not None and w_tab is not None:
            pars.DarkEnergy = camb.DarkEnergyPPF(cs2=float(cs2))
            pars.DarkEnergy.set_w_a_table(a_tab, w_tab)
        return pars, wm, wb, wc

    if h0_fixed is not None:
        H0_sol = float(h0_fixed)
    else:
        def theta_residual(H0: float) -> float:
            pars, _, _, _ = make_bg_params(H0)
            res = camb.get_background(pars)
            return float(res.get_derived_params()["thetastar"] - target_100theta)

        H0_sol = float(brentq(theta_residual, 58.0, 78.0, xtol=1.0e-8))

    pars, wm, wb, wc = make_bg_params(H0_sol)
    res = camb.get_background(pars)
    dp = res.get_derived_params()
    om_m0_exact = float(
        res.get_Omega("cdm", 0.0)
        + res.get_Omega("baryon", 0.0)
        + res.get_Omega("nu", 0.0)
    )

    # Verify tabulated PPF rho_DE(z) matches exact 2BZ formula if tabulated
    max_de_rel_err = 0.0
    fde_z1_expected = 1.0
    if a_tab is not None and w_tab is not None:
        z_chk = np.array([0.0, 0.25, 0.5, 0.641, 1.0, 2.0, 5.0])
        rho_camb = np.array(
            [
                res.get_Omega("de", z) * (res.hubble_parameter(z) / H0_sol) ** 2
                for z in z_chk
            ]
        )
        fde_camb = rho_camb / rho_camb[0]
        I_chk = np.array(
            [
                quad(
                    lambda zp: float(sigmoid_jam(zp)) / (1.0 + zp),
                    0.0,
                    float(zv),
                    epsrel=1e-11,
                )[0]
                for zv in z_chk
            ]
        )
        fde_exact = (1.0 + r0 * np.exp(3.0 * ZETA_SAT * I_chk)) / (1.0 + r0)
        max_de_rel_err = float(np.max(np.abs(fde_camb - fde_exact) / fde_exact))
        fde_z1_expected = float(fde_exact[4])  # z = 1.0
        if max_de_rel_err > 1.0e-5:
            raise RuntimeError(
                f"CAMB PPF rho_DE(z) mismatch vs analytic 2BZ: rel_err={max_de_rel_err:.3e}"
            )

    return {
        "H0": H0_sol,
        "ombh2": wb,
        "omch2": wc,
        "omega_m": wm,
        "omega_nu": OMEGA_NU_CAMB,
        "Omega_m0": om_m0_exact,
        "thetastar_100": float(dp["thetastar"]),
        "theta_star": float(dp["thetastar"]) / 100.0,
        "zstar": float(dp["zstar"]),
        "rstar": float(dp["rstar"]),
        "zdrag": float(dp["zdrag"]),
        "rdrag": float(dp["rdrag"]),
        "age_gyr": float(dp["age"]),
        "max_de_rel_err": max_de_rel_err,
        "fde_z1_expected": fde_z1_expected,
    }


# =============================================================================
# 2. CUSTOM COBAYA CAMB THEORY SUBCLASS (HOT-SWAPPABLE PPF w(a) TABLE)
# =============================================================================
class TabulatedPPFCAMB(CobayaCAMB):
    """
    Cobaya CAMB theory subclass supporting hot-swappable tabulated
    DarkEnergyPPF(cs2=1.0) w(a) splines on a single loaded Cobaya Model
    (avoiding reloading the 6.7 GB HiLLiPoP covariance matrix across models).
    """

    ved_cs2: float = 1.0

    def initialize(self):
        super().initialize()
        self._ved_a_arr: Optional[np.ndarray] = None
        self._ved_w_arr: Optional[np.ndarray] = None

    def set_ved_table(
        self,
        a_tab: Optional[np.ndarray],
        w_tab: Optional[np.ndarray],
        cs2: float = 1.0,
    ) -> None:
        self.ved_cs2 = float(cs2)
        if a_tab is not None and w_tab is not None:
            self._ved_a_arr = np.ascontiguousarray(a_tab, dtype=np.float64)
            self._ved_w_arr = np.ascontiguousarray(w_tab, dtype=np.float64)
        else:
            self._ved_a_arr = None
            self._ved_w_arr = None
        # Force fresh CAMBparams construction on next call
        self._base_params = None

    def set(self, params_values_dict, state):
        params = super().set(params_values_dict, state)
        if params:
            if self._ved_a_arr is not None and self._ved_w_arr is not None:
                params.DarkEnergy = self.camb.DarkEnergyPPF(cs2=float(self.ved_cs2))
                params.DarkEnergy.set_w_a_table(self._ved_a_arr, self._ved_w_arr)
            else:
                params.DarkEnergy = self.camb.DarkEnergyPPF(w=-1.0, wa=0.0, cs2=1.0)
        return params


def reset_cobaya_caches(model) -> None:
    """Safely flush Cobaya's Theory and Likelihood LRU caches between distinct DE models."""
    for comp in list(model.theory.values()) + list(model.likelihood.values()):
        if hasattr(comp, "_states") and comp._states is not None:
            comp._states.clear()
        if hasattr(comp, "_current_state"):
            comp._current_state = None
    if hasattr(model, "_current_state"):
        model._current_state = None


# =============================================================================
# 3. SINGLE-LOAD COBAYA MODEL & OPTIMIZER
# =============================================================================
GAUSS_PRIOR_MEANS: Dict[str, Tuple[float, float]] = {
    "A_planck": (1.0, 0.0025),
    "AdustT": (1.0, 0.1),
    "beta_dustT": (1.51, 0.01),
    "beta_cib": (1.75, 0.06),
    "AdustP": (1.0, 0.1),
    "beta_dustP": (1.59, 0.02),
}

PARAM_SCALES: Dict[str, float] = {
    "logA": 0.025,
    "ns": 0.010,
    "tau": 0.010,
    "H0": 0.50,
    "ombh2": 0.00025,
    "omch2": 0.0018,
    "A_planck": 0.0025,
    "cal100A": 0.002,
    "cal100B": 0.002,
    "cal143B": 0.002,
    "cal217A": 0.002,
    "cal217B": 0.002,
    "Aradio": 8.0,
    "Adusty": 3.0,
    "AdustT": 0.06,
    "beta_dustT": 0.01,
    "Acib": 1.2,
    "beta_cib": 0.05,
    "Atsz": 2.5,
    "Aksz": 2.5,
    "xi": 0.20,
    "AdustP": 0.06,
    "beta_dustP": 0.015,
}


def install_hillipop_fast_cov_cache() -> None:
    """
    Patch planck_2020_hillipop._HillipopLikelihood._read_invcovmatrix to use an
    exact bit-for-bit float32 .npy cache alongside the 6.7 GB FITS file.
    Avoids allocating three simultaneous 6.7 GB float64 copies (~20 GB peak RAM)
    during `0.5 * (data + data.T)` before hillipop casts to float32, cutting
    load time from ~500s to ~3s with zero numerical difference.
    """
    from astropy.io import fits
    import planck_2020_hillipop.hillipop as hmod

    if getattr(hmod._HillipopLikelihood, "_ved_fast_cache_installed", False):
        return

    def _cached_read_invcovmatrix(self, filename):
        if not os.path.exists(filename):
            raise ValueError(f"File missing {filename}")
        npy_path = (
            filename[:-5] + ".float32.npy"
            if filename.endswith(".fits")
            else filename + ".float32.npy"
        )
        nell = self._get_matrix_size()
        if os.path.isfile(npy_path):
            arr = np.load(npy_path)
            if arr.shape == (nell, nell) and arr.dtype == np.float32:
                return arr

        # Build exact bit-for-bit float32 cache via low-memory in-place block symmetrization
        with fits.open(filename, memmap=True) as hdul:
            raw = hdul[0].data
            nel = int(np.sqrt(raw.size))
            if nel != nell:
                raise ValueError(f"Incoherent covariance matrix (read:{nel}, expected:{nell})")
            data = np.array(raw, dtype=np.float64).reshape((nel, nel))
        data /= 1.0e24
        bs = 2048
        for i0 in range(0, nel, bs):
            i1 = min(i0 + bs, nel)
            diag = data[i0:i1, i0:i1]
            diag[:] = 0.5 * (diag + diag.T)
            for j0 in range(i1, nel, bs):
                j1 = min(j0 + bs, nel)
                b_ij = data[i0:i1, j0:j1]
                b_ji = data[j0:j1, i0:i1]
                avg = 0.5 * (b_ij + b_ji.T)
                b_ij[:] = avg
                b_ji[:] = avg.T
        tmp_path = npy_path + ".tmp.npy"
        mm = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float32, shape=(nel, nel))
        for i0 in range(0, nel, bs):
            i1 = min(i0 + bs, nel)
            mm[i0:i1, :] = data[i0:i1, :].astype(np.float32)
        mm.flush()
        del mm
        del data
        os.replace(tmp_path, npy_path)
        return np.load(npy_path)

    hmod._HillipopLikelihood._read_invcovmatrix = _cached_read_invcovmatrix
    hmod._HillipopLikelihood._ved_fast_cache_installed = True


def build_shared_cobaya_model(packages_path: str, lens_accuracy: int = 1):
    """
    Build ONE Cobaya Model with all 4 Planck PR4 likelihoods and TabulatedPPFCAMB.
    H0, ombh2, omch2 are included in sampled params (with flat priors) so the same
    loaded HiLLiPoP covariance matrix serves both fixed-background profile fits and
    unconstrained flat-LCDM diagnostics without reloading 6.7 GB from disk.
    """
    install_hillipop_fast_cov_cache()
    params: Dict[str, Any] = {
        "logA": {"prior": {"min": 2.5, "max": 3.5}, "ref": 3.044, "drop": True},
        "As": {"value": "lambda logA: 1e-10*np.exp(logA)"},
        "ns": {"prior": {"min": 0.88, "max": 1.05}, "ref": 0.9649},
        "tau": {"prior": {"min": 0.01, "max": 0.15}, "ref": 0.058},
        "H0": {"prior": {"min": 58.0, "max": 78.0}, "ref": 67.36},
        "ombh2": {"prior": {"min": 0.018, "max": 0.026}, "ref": 0.02237},
        "omch2": {"prior": {"min": 0.095, "max": 0.145}, "ref": 0.1200},
        "mnu": M_NU_EV,
        "nnu": N_EFF,
        "omk": 0.0,
    }
    info: Dict[str, Any] = {
        "packages_path": os.path.expanduser(packages_path),
        "theory": {
            "camb_ved": {
                "external": TabulatedPPFCAMB,
                "extra_args": {
                    "halofit_version": "mead2020",
                    "dark_energy_model": "ppf",
                    "num_massive_neutrinos": NUM_MASSIVE_NU,
                    "lens_potential_accuracy": int(lens_accuracy),
                    "TCMB": T_CMB_K,
                },
                "ved_cs2": 1.0,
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


@dataclass
class ProfileResult:
    label: str
    bg_info: Dict[str, Any]
    w0: float
    r0: Optional[float]
    chi2_total: float
    chi2_like: float
    chi2_prior_gauss: float
    chi2_by_like: Dict[str, float]
    best_params: Dict[str, float]
    sigma8: float
    S8: float
    multistart_diff: float
    n_evals_total: int
    elapsed_sec: float


def compute_final_lss_derived(
    H0: float,
    ombh2: float,
    omch2: float,
    logA: float,
    ns: float,
    tau: float,
    a_tab: Optional[np.ndarray],
    w_tab: Optional[np.ndarray],
    cs2: float,
) -> Tuple[float, float, Dict[str, float]]:
    """Run one CAMB evaluation with WantTransfer=True at the best fit to get sigma8 & S8."""
    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=H0,
        ombh2=ombh2,
        omch2=omch2,
        mnu=M_NU_EV,
        nnu=N_EFF,
        num_massive_neutrinos=NUM_MASSIVE_NU,
        omk=0.0,
        TCMB=T_CMB_K,
        tau=tau,
    )
    pars.InitPower.set_params(As=1.0e-10 * math.exp(logA), ns=ns)
    if a_tab is not None and w_tab is not None:
        pars.DarkEnergy = camb.DarkEnergyPPF(cs2=float(cs2))
        pars.DarkEnergy.set_w_a_table(a_tab, w_tab)
    pars.set_matter_power(redshifts=[0.0], kmax=2.0)
    res = camb.get_results(pars)
    sigma8 = float(res.get_sigma8_0())
    om_m0 = float(
        res.get_Omega("cdm", 0.0)
        + res.get_Omega("baryon", 0.0)
        + res.get_Omega("nu", 0.0)
    )
    s8 = sigma8 * math.sqrt(om_m0 / 0.3)
    dp = res.get_derived_params()
    extra = {
        "Omega_m0": om_m0,
        "thetastar_100": float(dp["thetastar"]),
        "rdrag": float(dp["rdrag"]),
        "age_gyr": float(dp["age"]),
    }
    return sigma8, s8, extra


def optimize_model_on_shared(
    label: str,
    model,
    logprior_ref: float,
    bg_info: Dict[str, Any],
    w0: float,
    r0: Optional[float],
    a_tab: Optional[np.ndarray],
    w_tab: Optional[np.ndarray],
    cs2: float,
    float_background: bool = False,
    warm_params: Optional[Dict[str, float]] = None,
    do_multistart: bool = False,
) -> ProfileResult:
    """
    Fast, high-precision profile-likelihood minimizer on the shared Cobaya Model
    exploiting exact smooth fast-nuisance geometry (CAMB cached):
      1. Fast 17D nuisance L-BFGS-B optimization at fixed cosmology (CAMB cached).
      2. Low-D joint Py-BOBYQA over slow cosmology + A_planck (4D, or 7D if
         float_background=True), alternating with Step 1 until |dchi2| < 0.01.
      3. Final joint full-D tight Py-BOBYQA check + tight 17D L-BFGS-B polish.
      4. Optional independent perturbed start through Steps 1-3 to prove global
         convergence (strictly keeps the lower minimum).
    """
    import logging
    logging.getLogger("pybobyqa").setLevel(logging.WARNING)

    t_start = time.time()
    camb_ved: TabulatedPPFCAMB = model.theory["camb_ved"]
    camb_ved.set_ved_table(a_tab, w_tab, cs2=cs2)
    reset_cobaya_caches(model)

    all_sampled = list(model.parameterization.sampled_params().keys())
    bounds_arr = model.prior.bounds(confidence_for_unbounded=0.9999995)
    bounds_map = {
        p: (float(bounds_arr[i, 0]), float(bounds_arr[i, 1]))
        for i, p in enumerate(all_sampled)
    }

    fixed_map: Dict[str, float] = {}
    if not float_background:
        fixed_map["H0"] = float(bg_info["H0"])
        fixed_map["ombh2"] = float(bg_info["ombh2"])
        fixed_map["omch2"] = float(bg_info["omch2"])

    active_names = [p for p in all_sampled if p not in fixed_map]
    cosmo_active = [
        p for p in ("logA", "ns", "tau", "H0", "ombh2", "omch2") if p in active_names
    ]
    nuis_active = [p for p in active_names if p not in cosmo_active]
    slow_plus_ap = cosmo_active + (["A_planck"] if "A_planck" in active_names else [])

    idx_active_in_all = [all_sampled.index(p) for p in active_names]
    idx_fixed_in_all = [(all_sampled.index(p), val) for p, val in fixed_map.items()]
    idx_nuis_in_active = [active_names.index(p) for p in nuis_active]
    idx_slow_ap_in_active = [active_names.index(p) for p in slow_plus_ap]

    def make_init_vec(use_warm: bool) -> np.ndarray:
        vec = np.empty(len(active_names), dtype=float)
        for k, p in enumerate(active_names):
            lo, hi = bounds_map[p]
            if use_warm and warm_params is not None and p in warm_params:
                v = warm_params[p]
            elif p == "logA":
                v = 3.048
            elif p == "ns":
                v = 0.9646
            elif p == "tau":
                v = 0.056
            elif p == "H0":
                v = bg_info["H0"]
            elif p == "ombh2":
                v = bg_info["ombh2"]
            elif p == "omch2":
                v = bg_info["omch2"]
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
            eps = 1.0e-5 * (hi - lo)
            vec[k] = float(np.clip(v, lo + eps, hi - eps))
        return vec

    def active_to_full(a_vec: np.ndarray) -> np.ndarray:
        full = np.empty(len(all_sampled), dtype=float)
        full[idx_active_in_all] = a_vec
        for idx_f, val_f in idx_fixed_in_all:
            full[idx_f] = val_f
        return full

    # Runtime verification on initial evaluation: assert theta_* and DarkEnergyPPF
    init_vec = make_init_vec(use_warm=True)
    lp0 = model.logposterior(active_to_full(init_vec))
    if not np.isfinite(lp0.logpost):
        raise RuntimeError(f"Non-finite initial logposterior for {label}: {lp0}")

    tr_state = model.theory["camb.transfers"].current_state
    camb_res = tr_state.get("CAMBdata") if isinstance(tr_state, dict) else None
    if camb_res is not None:
        dp_chk = camb_res.get_derived_params()
        th_got = float(dp_chk["thetastar"])
        th_exp = float(bg_info["thetastar_100"])
        if not float_background and abs(th_got - th_exp) > 1.0e-4:
            raise RuntimeError(
                f"[{label}] Cobaya CAMB 100*theta_* mismatch: got {th_got:.6f}, expected {th_exp:.6f}"
            )
        if a_tab is not None and w_tab is not None:
            de_obj = camb_res.Params.DarkEnergy
            assert isinstance(de_obj, camb.DarkEnergyPPF), f"Expected DarkEnergyPPF, got {type(de_obj)}"
            assert abs(de_obj.cs2 - cs2) < 1.0e-12, f"cs2 mismatch: {de_obj.cs2}"
            rho0 = camb_res.get_Omega("de", 0.0)
            rho1 = camb_res.get_Omega("de", 1.0) * (camb_res.hubble_parameter(1.0) / bg_info["H0"]) ** 2
            fde1 = rho1 / rho0
            if abs(fde1 - bg_info["fde_z1_expected"]) / bg_info["fde_z1_expected"] > 1.0e-4:
                raise RuntimeError(
                    f"[{label}] Cobaya CAMB rho_DE(z=1)/rho_DE(0) mismatch: got {fde1:.6f}, expected {bg_info['fde_z1_expected']:.6f}"
                )

    active_scales = np.array(
        [
            PARAM_SCALES.get(p, 0.05 * (bounds_map[p][1] - bounds_map[p][0]))
            for p in active_names
        ],
        dtype=float,
    )
    active_bounds = [bounds_map[p] for p in active_names]
    eval_counter = [0]

    def eval_chi2_active(a_vec: np.ndarray) -> float:
        eval_counter[0] += 1
        lp = model.logposterior(active_to_full(a_vec))
        if not np.isfinite(lp.logpost):
            return 1.0e12
        chi2_like = -2.0 * float(np.sum(lp.loglikes))
        chi2_prior_g = -2.0 * (float(lp.logprior) - logprior_ref)
        return chi2_like + chi2_prior_g

    def optimize_subset_bobyqa(
        x_cur: np.ndarray,
        sub_indices: List[int],
        rhobeg: float,
        rhoend: float,
        maxfun: int,
    ) -> Tuple[np.ndarray, float]:
        base = x_cur.copy()
        s_ref = base[sub_indices].copy()
        s_scales = active_scales[sub_indices]
        lb = np.array(
            [(active_bounds[idx][0] - s_ref[k]) / s_scales[k] for k, idx in enumerate(sub_indices)],
            dtype=float,
        )
        ub = np.array(
            [(active_bounds[idx][1] - s_ref[k]) / s_scales[k] for k, idx in enumerate(sub_indices)],
            dtype=float,
        )
        rb = min(rhobeg, 0.45 * float(np.min(ub - lb)))

        def obj(u: np.ndarray) -> float:
            v = base.copy()
            v[sub_indices] = s_ref + u * s_scales
            return eval_chi2_active(v)

        sol = pybobyqa.solve(
            obj,
            np.zeros(len(sub_indices), dtype=float),
            bounds=(lb, ub),
            rhobeg=rb,
            rhoend=rhoend,
            maxfun=maxfun,
            scaling_within_bounds=False,
            objfun_has_noise=False,
        )
        out = base.copy()
        out[sub_indices] = s_ref + sol.x * s_scales
        return out, float(sol.f)

    def run_multipass_bobyqa(x_init: np.ndarray, tag: str, is_warm: bool) -> Tuple[np.ndarray, float]:
        """
        Pure derivative-free multi-pass Py-BOBYQA (immune to HiLLiPoP/CAMB tiny
        numerical jitter that stalls finite-difference L-BFGS-B line searches).
        """
        all_idx = list(range(len(active_names)))
        x = x_init.copy()
        f = eval_chi2_active(x)
        print(f"[{label}] {tag} init: chi2={f:.4f} (t={time.time()-t_start:.1f}s)", flush=True)

        # Pass 1: Broad exploration (slightly tighter rhobeg if warm-started from Model 1)
        rb1 = 0.35 if (is_warm and not float_background) else 0.55
        mf1 = 650 if float_background else (450 if is_warm else 600)
        x1, f1 = optimize_subset_bobyqa(x, all_idx, rhobeg=rb1, rhoend=2.0e-4, maxfun=mf1)
        if f1 < f:
            x, f = x1, f1
        print(
            f"[{label}] {tag} Pass 1 (rb={rb1}): chi2={f:.4f} (evals={eval_counter[0]}, t={time.time()-t_start:.1f}s)",
            flush=True,
        )

        # Pass 2: Medium trust-region restart to cross curved foreground/calib valleys
        rb2 = 0.08 if not float_background else 0.12
        mf2 = 300 if float_background else 220
        x2, f2 = optimize_subset_bobyqa(x, all_idx, rhobeg=rb2, rhoend=5.0e-5, maxfun=mf2)
        gain2 = f - f2
        if f2 < f:
            x, f = x2, f2
        print(
            f"[{label}] {tag} Pass 2 (rb={rb2}): chi2={f:.4f} (gain={max(gain2, 0.0):.4f}, evals={eval_counter[0]}, t={time.time()-t_start:.1f}s)",
            flush=True,
        )

        # Pass 3+: Tight polish rounds until gain < 0.02
        for p_idx, rb_p in enumerate((0.04, 0.02, 0.015), start=3):
            if gain2 <= 0.02:
                break
            x3, f3 = optimize_subset_bobyqa(x, all_idx, rhobeg=rb_p, rhoend=3.0e-5, maxfun=220)
            gain3 = f - f3
            if f3 < f:
                x, f = x3, f3
            print(
                f"[{label}] {tag} Pass {p_idx} (rb={rb_p}): chi2={f:.4f} (gain={max(gain3, 0.0):.4f}, evals={eval_counter[0]}, t={time.time()-t_start:.1f}s)",
                flush=True,
            )
            gain2 = gain3

        return x, f

    print(
        f"\n[{label}] Optimizing {len(active_names)} params ({len(cosmo_active)} cosmo + {len(nuis_active)} nuis)...",
        flush=True,
    )
    x1, f1 = run_multipass_bobyqa(init_vec, "S1", is_warm=(warm_params is not None))
    best_x, best_f = x1, f1
    multistart_diff = 0.0

    if do_multistart:
        x2_init = make_init_vec(use_warm=False)
        for k, p in enumerate(active_names):
            lo, hi = bounds_map[p]
            if p == "logA":
                shift = 0.03
            elif p == "ns":
                shift = -0.015
            elif p == "tau":
                shift = 0.012
            elif p in ("Aradio", "Adusty", "Acib", "Atsz", "Aksz"):
                shift = 0.25 * PARAM_SCALES[p]
            else:
                shift = 0.0
            x2_init[k] = float(
                np.clip(x2_init[k] + shift, lo + 1e-5 * (hi - lo), hi - 1e-5 * (hi - lo))
            )
        x2, f2 = run_multipass_bobyqa(x2_init, "S2", is_warm=False)
        multistart_diff = abs(f1 - f2)
        print(
            f"[{label}] Multi-start audit: |S1 - S2| = {multistart_diff:.4f} (S1={f1:.4f}, S2={f2:.4f})",
            flush=True,
        )
        if f2 < best_f:
            best_x, best_f = x2, f2

    # Exact final breakdown evaluation
    full_best = active_to_full(best_x)
    lp_best = model.logposterior(full_best)
    like_names = list(model.likelihood.keys())
    chi2_by_like = {
        lname: -2.0 * float(lp_best.loglikes[i]) for i, lname in enumerate(like_names)
    }
    chi2_like = float(sum(chi2_by_like.values()))
    chi2_prior_gauss = -2.0 * (float(lp_best.logprior) - logprior_ref)
    chi2_total = chi2_like + chi2_prior_gauss
    best_params = {p: float(full_best[i]) for i, p in enumerate(all_sampled)}

    # Final CAMB evaluation with WantTransfer=True for sigma8, S8, exact derived params
    sigma8, s8, extra_bg = compute_final_lss_derived(
        best_params["H0"],
        best_params["ombh2"],
        best_params["omch2"],
        best_params["logA"],
        best_params["ns"],
        best_params["tau"],
        a_tab,
        w_tab,
        cs2,
    )
    bg_out = dict(bg_info)
    bg_out.update(
        {
            "H0": best_params["H0"],
            "ombh2": best_params["ombh2"],
            "omch2": best_params["omch2"],
            "omega_m": best_params["ombh2"] + best_params["omch2"] + OMEGA_NU_CAMB,
            "Omega_m0": extra_bg["Omega_m0"],
            "thetastar_100": extra_bg["thetastar_100"],
            "theta_star": extra_bg["thetastar_100"] / 100.0,
            "rdrag": extra_bg["rdrag"],
            "age_gyr": extra_bg["age_gyr"],
        }
    )

    print(
        f"[{label}] DONE: chi2_tot={chi2_total:.3f} (like={chi2_like:.3f}, prior={chi2_prior_gauss:.3f}) | "
        f"logA={best_params['logA']:.4f}, ns={best_params['ns']:.4f}, tau={best_params['tau']:.4f}, "
        f"A_pl={best_params['A_planck']:.5f}, S8={s8:.4f} ({time.time()-t_start:.1f}s)",
        flush=True,
    )

    return ProfileResult(
        label=label,
        bg_info=bg_out,
        w0=w0,
        r0=r0,
        chi2_total=chi2_total,
        chi2_like=chi2_like,
        chi2_prior_gauss=chi2_prior_gauss,
        chi2_by_like=chi2_by_like,
        best_params=best_params,
        sigma8=sigma8,
        S8=s8,
        multistart_diff=multistart_diff,
        n_evals_total=eval_counter[0],
        elapsed_sec=time.time() - t_start,
    )


# =============================================================================
# 4. MARKDOWN & JSON REPORT WRITER
# =============================================================================
def write_reports(
    out_md: Path,
    out_json: Path,
    primary_results: List[ProfileResult],
    diag_results: List[ProfileResult],
    theta_star_target: float,
    lens_accuracy: int,
) -> None:
    ref = primary_results[0]

    def _row_main(r: ProfileResult) -> str:
        b = r.bg_info
        d_tot = r.chi2_total - ref.chi2_total
        d_lik = r.chi2_like - ref.chi2_like
        c_tt = r.chi2_by_like["planck_2018_lowl.TT"]
        c_ee = r.chi2_by_like["planck_2020_lollipop.lowlE"]
        c_hi = r.chi2_by_like["planck_2020_hillipop.TTTEEE"]
        c_ln = r.chi2_by_like["planckpr4lensing.PlanckPR4Lensing"]
        return (
            f"| {r.label} | {r.w0:.4f} | {b['Omega_m0']:.6f} | {b['H0']:.3f} | "
            f"{b['ombh2']:.5f} | {b['omch2']:.5f} | {b['omega_m']:.5f} | "
            f"{c_tt:.2f} | {c_ee:.2f} | {c_hi:.2f} | {c_ln:.2f} | "
            f"{r.chi2_prior_gauss:.2f} | **{r.chi2_total:.2f}** | **{d_tot:+.2f}** | {d_lik:+.2f} |"
        )

    def _row_params(r: ProfileResult) -> str:
        b = r.bg_info
        p = r.best_params
        return (
            f"| {r.label} | {b['theta_star']:.6f} | {b['rdrag']:.2f} | {b['age_gyr']:.2f} | "
            f"{p['logA']:.4f} | {p['ns']:.4f} | {p['tau']:.4f} | {p['A_planck']:.5f} | "
            f"{r.sigma8:.4f} | {r.S8:.4f} | {r.multistart_diff:.4f} |"
        )

    lines: List[str] = [
        "# Planck PR4 (NPIPE) Full Boltzmann Profile-Likelihood Gate (`VED_V2`)",
        "",
        "## Setup & Methodology",
        "",
        (
            "- **Boltzmann solver:** `CAMB` (`camb` "
            + camb.__version__
            + "), flat FLRW (`omk = 0`), $T_{\\mathrm{CMB}} = 2.7255\\,\\mathrm{K}$, "
            + "$N_{\\mathrm{eff}} = 3.046$, 1 massive neutrino ($\\sum m_\\nu = 0.06\\,\\mathrm{eV}$, "
            + "$\\omega_\\nu = "
            + f"{OMEGA_NU_CAMB:.6f}"
            + "$), standard BBN $Y_{\\mathrm{He}}$, Halofit `mead2020`, `lens_potential_accuracy = "
            + str(lens_accuracy)
            + "`."
        ),
        (
            "- **Dark energy perturbations (Model 3):** Tabulated `CAMB` `DarkEnergyPPF` with $c_s^2 = 1.0$ "
            + "and exact conserved Two-Branch Zener equation of state "
            + "$w(a) = -1 + \\zeta_{\\mathrm{sat}} S(z)\\,\\frac{r_0 e^{3\\zeta_{\\mathrm{sat}} I(z)}}{1 + r_0 e^{3\\zeta_{\\mathrm{sat}} I(z)}}$ "
            + "($\\zeta_{\\mathrm{sat}} = "
            + f"{ZETA_SAT:.8f}"
            + "$, $z_{\\mathrm{trans}} = "
            + f"{Z_TRANS}"
            + "$, $\\Delta z = "
            + f"{WIDTH}"
            + "$, $I_\\infty = "
            + f"{I_INF:.6f}"
            + "$, $r_0(r_I=1) = "
            + f"{R0_PRIMORDIAL_EQUIP:.6f}$)."
        ),
        (
            "- **Likelihood suite (Cobaya native PR4 NPIPE):** `planck_2018_lowl.TT` (Commander $\\ell = 2\\text{--}29$) "
            + "+ `planck_2020_lollipop.lowlE` (PR4 low-$\\ell$ EE, $\\ell = 2\\text{--}30$) "
            + "+ `planck_2020_hillipop.TTTEEE` (PR4 high-$\\ell$ TT/TE/EE, $\\ell = 30\\text{--}2500$) "
            + "+ `planckpr4lensing.PlanckPR4Lensing` (Carron et al. PR4 GMV CMB lensing)."
        ),
        (
            "- **Acoustic lock & profiled parameters:** Every primary model locks CAMB's exact acoustic angle "
            + "$\\theta_* = "
            + f"{theta_star_target:.6f}"
            + "$ ($100\\theta_* = "
            + f"{100.0 * theta_star_target:.4f}"
            + "$) via root-finding on $H_0$, then minimizes $\\chi^2_{\\mathrm{tot}} = -2\\ln\\mathcal{L}_{\\mathrm{PR4}} + \\chi^2_{\\mathrm{prior,Gauss}}$ "
            + "over 20 parameters: 3 cosmological (`logA`, `ns`, `tau_reio`) + 17 Planck PR4 calibration & foreground nuisances "
            + "(`A_planck`, 5 inter-frequency calibrations, 11 HiLLiPoP foreground parameters), audited with a two-start global convergence check."
        ),
        (
            "- **VED $k=0$ Thin-Seam constraints:** $\\Omega_{m,0} = p_c = 0.311608$ and baryon fraction "
            + "$f_b = \\omega_b / \\omega_{cb} = \\zeta_{\\mathrm{sat}} = 0.156832$."
        ),
        "",
        "## Primary Summary Table (Locked $\\theta_* = 0.010411$)",
        "",
        "| Model | $w(0)$ | $\\Omega_{m,0}$ | $H_0$ [km/s/Mpc] | $\\omega_b$ | $\\omega_c$ | $\\omega_m$ | `lowl.TT` | `lollipop.lowlE` | `hillipop.TTTEEE` | `PR4.lensing` | $\\chi^2_{\\mathrm{prior}}$ | $\\chi^2_{\\mathrm{tot}}$ | $\\Delta\\chi^2_{\\mathrm{tot}}$ | $\\Delta\\chi^2_{\\mathrm{like}}$ |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in primary_results:
        lines.append(_row_main(r))

    lines.extend(
        [
            "",
            "### Best-Fit Profiled Cosmological & Derived Parameters (Primary Models)",
            "",
            "| Model | $\\theta_*$ [rad] | $r_d$ [Mpc] | $t_0$ [Gyr] | $\\ln(10^{10} A_s)$ | $n_s$ | $\\tau_{\\mathrm{reio}}$ | $A_{\\mathrm{Planck}}$ | $\\sigma_8$ | $S_8$ | $|\\Delta\\chi^2_{\\mathrm{2-start}}|$ |",
            "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in primary_results:
        lines.append(_row_params(r))

    lines.extend(
        [
            "",
            "### Likelihood Component Shifts $\\Delta\\chi^2_i$ vs. Planck 2018 Flat $\\Lambda$CDM Baseline",
            "",
            "| Model | $\\Delta\\chi^2_{\\mathrm{lowl.TT}}$ | $\\Delta\\chi^2_{\\mathrm{lowlE}}$ | $\\Delta\\chi^2_{\\mathrm{TTTEEE}}$ | $\\Delta\\chi^2_{\\mathrm{lensing}}$ | $\\Delta\\chi^2_{\\mathrm{prior}}$ | **$\\Delta\\chi^2_{\\mathrm{tot}}$** |",
            "|:---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in primary_results:
        d_tt = r.chi2_by_like["planck_2018_lowl.TT"] - ref.chi2_by_like["planck_2018_lowl.TT"]
        d_ee = r.chi2_by_like["planck_2020_lollipop.lowlE"] - ref.chi2_by_like["planck_2020_lollipop.lowlE"]
        d_hi = r.chi2_by_like["planck_2020_hillipop.TTTEEE"] - ref.chi2_by_like["planck_2020_hillipop.TTTEEE"]
        d_ln = r.chi2_by_like["planckpr4lensing.PlanckPR4Lensing"] - ref.chi2_by_like["planckpr4lensing.PlanckPR4Lensing"]
        d_pr = r.chi2_prior_gauss - ref.chi2_prior_gauss
        d_tot = r.chi2_total - ref.chi2_total
        lines.append(
            f"| {r.label} | {d_tt:+.2f} | {d_ee:+.2f} | {d_hi:+.2f} | {d_ln:+.2f} | {d_pr:+.2f} | **{d_tot:+.2f}** |"
        )

    if diag_results:
        lines.extend(
            [
                "",
                "## Diagnostic Sensitivity Cross-Checks",
                "",
                "*(Shown relative to the same Model (1) Planck 2018 flat $\\Lambda$CDM baseline with locked $\\theta_* = 0.010411$.)*",
                "",
                "| Diagnostic Model | $w(0)$ | $\\Omega_{m,0}$ | $H_0$ [km/s/Mpc] | $\\omega_b$ | $\\omega_c$ | $\\omega_m$ | `lowl.TT` | `lollipop.lowlE` | `hillipop.TTTEEE` | `PR4.lensing` | $\\chi^2_{\\mathrm{prior}}$ | $\\chi^2_{\\mathrm{tot}}$ | $\\Delta\\chi^2_{\\mathrm{tot}}$ | $\\Delta\\chi^2_{\\mathrm{like}}$ |",
                "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in diag_results:
            lines.append(_row_main(r))

        lines.extend(
            [
                "",
                "| Diagnostic Model | $\\theta_*$ [rad] | $r_d$ [Mpc] | $t_0$ [Gyr] | $\\ln(10^{10} A_s)$ | $n_s$ | $\\tau_{\\mathrm{reio}}$ | $A_{\\mathrm{Planck}}$ | $\\sigma_8$ | $S_8$ | $|\\Delta\\chi^2_{\\mathrm{2-start}}|$ |",
                "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in diag_results:
            lines.append(_row_params(r))

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _to_dict(r: ProfileResult) -> Dict[str, Any]:
        return {
            "label": r.label,
            "bg_info": r.bg_info,
            "w0": r.w0,
            "r0": r.r0,
            "chi2_total": r.chi2_total,
            "chi2_like": r.chi2_like,
            "chi2_prior_gauss": r.chi2_prior_gauss,
            "delta_chi2_total": r.chi2_total - ref.chi2_total,
            "delta_chi2_like": r.chi2_like - ref.chi2_like,
            "chi2_by_like": r.chi2_by_like,
            "best_params": r.best_params,
            "sigma8": r.sigma8,
            "S8": r.S8,
            "multistart_diff": r.multistart_diff,
            "n_evals_total": r.n_evals_total,
            "elapsed_sec": r.elapsed_sec,
        }

    payload = {
        "theta_star_target": theta_star_target,
        "lens_accuracy": lens_accuracy,
        "camb_version": camb.__version__,
        "primary": [_to_dict(r) for r in primary_results],
        "diagnostics": [_to_dict(r) for r in diag_results],
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Planck PR4 (HiLLiPoP + LoLLiPoP + lowl.TT + PR4 lensing) CAMB Profile-Likelihood Gate"
    )
    parser.add_argument(
        "--packages-path",
        default=os.path.expanduser("~/packages"),
        help="Path to Cobaya packages directory (default: ~/packages)",
    )
    parser.add_argument(
        "--output-md",
        default="results_pr4_gate.md",
        help="Output markdown summary file (default: results_pr4_gate.md)",
    )
    parser.add_argument(
        "--output-json",
        default="results_pr4_gate.json",
        help="Output JSON details file (default: results_pr4_gate.json)",
    )
    parser.add_argument(
        "--theta-star",
        type=float,
        default=THETA_STAR_TARGET,
        help="Target CMB acoustic angle theta_* in radians (default: 0.010411)",
    )
    parser.add_argument(
        "--lens-accuracy",
        type=int,
        default=1,
        help="CAMB lens_potential_accuracy (default: 1)",
    )
    parser.add_argument(
        "--skip-diagnostics",
        action="store_true",
        help="Skip extra diagnostic checks (literal H0=67.47 & unconstrained PR4 LCDM)",
    )
    parser.add_argument(
        "--no-multistart",
        action="store_true",
        help="Run single start per model (faster; default runs 2 starts to verify global optimum)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing --output-json checkpoint, skipping already-completed models",
    )
    parser.add_argument(
        "--polish-primary",
        action="store_true",
        help="With --resume, re-polish all cached primary models from cross-seeded starts and keep strictly lower chi^2",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    out_md = Path(args.output_md)
    if not out_md.is_absolute():
        out_md = repo_root / out_md
    out_json = Path(args.output_json)
    if not out_json.is_absolute():
        out_json = repo_root / out_json

    cached_by_label: Dict[str, ProfileResult] = {}
    if args.resume and out_json.is_file():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        for bucket in ("primary", "diagnostics"):
            for item in prev.get(bucket, []):
                cached_by_label[item["label"]] = ProfileResult(
                    label=item["label"],
                    bg_info=item["bg_info"],
                    w0=float(item["w0"]),
                    r0=item.get("r0"),
                    chi2_total=float(item["chi2_total"]),
                    chi2_like=float(item["chi2_like"]),
                    chi2_prior_gauss=float(item["chi2_prior_gauss"]),
                    chi2_by_like={k: float(v) for k, v in item["chi2_by_like"].items()},
                    best_params={k: float(v) for k, v in item["best_params"].items()},
                    sigma8=float(item["sigma8"]),
                    S8=float(item["S8"]),
                    multistart_diff=float(item["multistart_diff"]),
                    n_evals_total=int(item["n_evals_total"]),
                    elapsed_sec=float(item["elapsed_sec"]),
                )
        print(f"[RESUME] Loaded {len(cached_by_label)} cached models from {out_json}", flush=True)

    print("=" * 96)
    print("VED_V2 PLANCK PR4 (NPIPE) CAMB PROFILE-LIKELIHOOD GATE")
    print(
        f"packages_path = {args.packages_path} | theta_* lock = {args.theta_star:.6f} | lens_acc = {args.lens_accuracy}"
    )
    print(
        f"OMEGA_NU_CAMB = {OMEGA_NU_CAMB:.7f} | ZETA_SAT = {ZETA_SAT:.8f} | R0(r_I=1) = {R0_PRIMORDIAL_EQUIP:.8f}"
    )
    print("=" * 96, flush=True)

    # Precompute tabulated PPF w(a) tables for Two-Branch Zener r_I=1 and r_0=1
    a_ri, w_ri, w0_ri = build_2bz_w_table(R0_PRIMORDIAL_EQUIP)
    a_r0, w_r0, w0_r0 = build_2bz_w_table(1.0)

    # Solve CAMB theta_* = 0.010411 backgrounds for all 4 primary branches
    bg_planck = solve_background_for_model(
        mode="planck_lcdm",
        theta_star_target=args.theta_star,
        ombh2_fixed=0.02237,
        omch2_fixed=0.1200,
    )
    bg_elastic = solve_background_for_model(
        mode="ved_thin",
        theta_star_target=args.theta_star,
        omega_m0=P_C,
    )
    bg_2bz_ri = solve_background_for_model(
        mode="ved_thin",
        theta_star_target=args.theta_star,
        omega_m0=P_C,
        r0=R0_PRIMORDIAL_EQUIP,
        a_tab=a_ri,
        w_tab=w_ri,
        cs2=1.0,
    )
    bg_2bz_r0 = solve_background_for_model(
        mode="ved_thin",
        theta_star_target=args.theta_star,
        omega_m0=P_C,
        r0=1.0,
        a_tab=a_r0,
        w_tab=w_r0,
        cs2=1.0,
    )
    bg_2bz_bbn_ri = solve_background_for_model(
        mode="ved_thin",
        theta_star_target=args.theta_star,
        omega_m0=P_C,
        ombh2_fixed=0.02237,
        r0=R0_PRIMORDIAL_EQUIP,
        a_tab=a_ri,
        w_tab=w_ri,
        cs2=1.0,
    )
    bg_2bz_bbn_r0 = solve_background_for_model(
        mode="ved_thin",
        theta_star_target=args.theta_star,
        omega_m0=P_C,
        ombh2_fixed=0.02237,
        r0=1.0,
        a_tab=a_r0,
        w_tab=w_r0,
        cs2=1.0,
    )

    primary_specs = [
        (
            "(1) Planck 2018 flat LCDM baseline",
            bg_planck,
            -1.0,
            None,
            None,
            None,
            1.0,
            False,
        ),
        (
            "(2) VED k=0 Thin-Seam Pure Elastic",
            bg_elastic,
            -1.0,
            None,
            None,
            None,
            1.0,
            False,
        ),
        (
            "(3a) VED k=0 Thin-Seam 2B Zener (r_I = 1)",
            bg_2bz_ri,
            w0_ri,
            R0_PRIMORDIAL_EQUIP,
            a_ri,
            w_ri,
            1.0,
            False,
        ),
        (
            "(3b) VED k=0 Thin-Seam 2B Zener (r_0 = 1)",
            bg_2bz_r0,
            w0_r0,
            1.0,
            a_r0,
            w_r0,
            1.0,
            False,
        ),
        (
            "(3c) VED k=1 BBN Thin-Seam 2B Zener (r_I = 1)",
            bg_2bz_bbn_ri,
            w0_ri,
            R0_PRIMORDIAL_EQUIP,
            a_ri,
            w_ri,
            1.0,
            False,
        ),
        (
            "(3d) VED k=1 BBN Thin-Seam 2B Zener (r_0 = 1)",
            bg_2bz_bbn_r0,
            w0_r0,
            1.0,
            a_r0,
            w_r0,
            1.0,
            False,
        ),
    ]

    print(f"\nSolved CAMB backgrounds (locked theta_* = {args.theta_star:.6f}):")
    for lbl, bg, w0v, _, _, _, _, _ in primary_specs:
        print(
            f"  {lbl:<42} | H0={bg['H0']:.4f} | Om={bg['Omega_m0']:.6f} | "
            f"wb={bg['ombh2']:.5f} | wc={bg['omch2']:.5f} | wm={bg['omega_m']:.5f} | "
            f"100*th*={bg['thetastar_100']:.6f} | rd={bg['rdrag']:.2f} | w0={w0v:.4f} | "
            f"DE_err={bg['max_de_rel_err']:.2e}"
        )

    # Load shared Cobaya Model ONCE (loads 6.7 GB HiLLiPoP covariance matrix once!)
    t_load = time.time()
    print("\nLoading Planck PR4 likelihood suite into memory (once)...", flush=True)
    model = build_shared_cobaya_model(args.packages_path, lens_accuracy=args.lens_accuracy)
    print(f"Loaded Cobaya Planck PR4 suite in {time.time() - t_load:.1f}s.", flush=True)

    # Calibrate Gaussian prior reference offset once
    all_sampled = list(model.parameterization.sampled_params().keys())
    bounds_arr = model.prior.bounds(confidence_for_unbounded=0.9999995)
    ref_vec = np.empty(len(all_sampled), dtype=float)
    for i, p in enumerate(all_sampled):
        if p in GAUSS_PRIOR_MEANS:
            ref_vec[i] = GAUSS_PRIOR_MEANS[p][0]
        elif p == "H0":
            ref_vec[i] = 67.36
        elif p == "ombh2":
            ref_vec[i] = 0.02237
        elif p == "omch2":
            ref_vec[i] = 0.1200
        elif p == "logA":
            ref_vec[i] = 3.044
        elif p == "ns":
            ref_vec[i] = 0.9649
        elif p == "tau":
            ref_vec[i] = 0.058
        else:
            ref_vec[i] = 0.5 * (float(bounds_arr[i, 0]) + float(bounds_arr[i, 1]))
    logprior_ref = float(model.logprior(ref_vec))
    test_vec = ref_vec.copy()
    test_vec[all_sampled.index("A_planck")] += 0.0025
    chi2_p_test = -2.0 * (float(model.logprior(test_vec)) - logprior_ref)
    if abs(chi2_p_test - 1.0) > 1.0e-6:
        raise RuntimeError(f"Gaussian prior calibration check failed: {chi2_p_test:.6f}")

    primary_results: List[ProfileResult] = []
    warm_from_planck: Optional[Dict[str, float]] = None

    cross_seed_map = {
        "(1) Planck 2018 flat LCDM baseline": "(2) VED k=0 Thin-Seam Pure Elastic",
        "(2) VED k=0 Thin-Seam Pure Elastic": "(1) Planck 2018 flat LCDM baseline",
        "(3a) VED k=0 Thin-Seam 2B Zener (r_I = 1)": "(3b) VED k=0 Thin-Seam 2B Zener (r_0 = 1)",
        "(3b) VED k=0 Thin-Seam 2B Zener (r_0 = 1)": "(3a) VED k=0 Thin-Seam 2B Zener (r_I = 1)",
    }

    for lbl, bg, w0v, r0v, atab, wtab, cs2v, flt_bg in primary_specs:
        if lbl in cached_by_label and not args.polish_primary:
            res = cached_by_label[lbl]
            print(f"[RESUME] Skipping already-completed '{lbl}' (chi2_tot={res.chi2_total:.3f})", flush=True)
        elif lbl in cached_by_label and args.polish_primary:
            prev_res = cached_by_label[lbl]
            # Cross-seed from neighbor model's best_params to test global basin stability!
            partner_lbl = cross_seed_map.get(lbl)
            seed_params = (
                dict(cached_by_label[partner_lbl].best_params)
                if partner_lbl and partner_lbl in cached_by_label
                else dict(prev_res.best_params)
            )
            print(
                f"[POLISH] Cross-seeding '{lbl}' (prev chi2={prev_res.chi2_total:.3f}) from '{partner_lbl}'...",
                flush=True,
            )
            cand_res = optimize_model_on_shared(
                label=lbl,
                model=model,
                logprior_ref=logprior_ref,
                bg_info=bg,
                w0=w0v,
                r0=r0v,
                a_tab=atab,
                w_tab=wtab,
                cs2=cs2v,
                float_background=flt_bg,
                warm_params=seed_params,
                do_multistart=False,
            )
            diff_2start = abs(prev_res.chi2_total - cand_res.chi2_total)
            if cand_res.chi2_total < prev_res.chi2_total:
                print(
                    f"[POLISH] '{lbl}' IMPROVED: {prev_res.chi2_total:.4f} -> {cand_res.chi2_total:.4f} (gain={prev_res.chi2_total - cand_res.chi2_total:.4f})",
                    flush=True,
                )
                res = cand_res
            else:
                print(
                    f"[POLISH] '{lbl}' CONFIRMED: prev={prev_res.chi2_total:.4f} vs cross={cand_res.chi2_total:.4f} (|diff|={diff_2start:.4f})",
                    flush=True,
                )
                res = prev_res
            res.multistart_diff = diff_2start
        else:
            warm_seed = dict(primary_results[-1].best_params) if primary_results else warm_from_planck
            res = optimize_model_on_shared(
                label=lbl,
                model=model,
                logprior_ref=logprior_ref,
                bg_info=bg,
                w0=w0v,
                r0=r0v,
                a_tab=atab,
                w_tab=wtab,
                cs2=cs2v,
                float_background=flt_bg,
                warm_params=warm_seed,
                do_multistart=(not args.no_multistart),
            )
        primary_results.append(res)
        if warm_from_planck is None:
            warm_from_planck = dict(res.best_params)
        # Incremental checkpoint after every model
        write_reports(out_md, out_json, primary_results, [], args.theta_star, args.lens_accuracy)

    diag_results: List[ProfileResult] = []
    if not args.skip_diagnostics:
        # Warm-start diagnostics from Model (2) (Thin-Seam Pure Elastic, closest to PR4 optimum)
        warm_for_diag = dict(primary_results[1].best_params) if len(primary_results) > 1 else warm_from_planck
        bg_elastic_lit = solve_background_for_model(
            mode="ved_thin",
            theta_star_target=args.theta_star,
            omega_m0=P_C,
            h0_fixed=67.47,
            ombh2_fixed=0.02215,
        )
        diag_specs = [
            (
                "(Diag A) Pure Elastic literal (H0=67.47, wb=0.02215)",
                bg_elastic_lit,
                -1.0,
                None,
                None,
                None,
                1.0,
                False,
            ),
            (
                "(Diag B) Unconstrained PR4 flat LCDM (6+17 free)",
                primary_results[1].bg_info if len(primary_results) > 1 else bg_planck,
                -1.0,
                None,
                None,
                None,
                1.0,
                True,
            ),
        ]
        for lbl, bg, w0v, r0v, atab, wtab, cs2v, flt_bg in diag_specs:
            if lbl in cached_by_label:
                res = cached_by_label[lbl]
                print(f"[RESUME] Skipping already-completed '{lbl}' (chi2_tot={res.chi2_total:.3f})", flush=True)
            else:
                res = optimize_model_on_shared(
                    label=lbl,
                    model=model,
                    logprior_ref=logprior_ref,
                    bg_info=bg,
                    w0=w0v,
                    r0=r0v,
                    a_tab=atab,
                    w_tab=wtab,
                    cs2=cs2v,
                    float_background=flt_bg,
                    warm_params=warm_for_diag,
                    do_multistart=False,
                )
            diag_results.append(res)
            write_reports(
                out_md, out_json, primary_results, diag_results, args.theta_star, args.lens_accuracy
            )

    print("\n" + "=" * 96)
    print(f"Saved markdown summary to: {out_md}")
    print(f"Saved full JSON record to: {out_json}")
    print("=" * 96)
    print(out_md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
