#!/usr/bin/env python3
"""
Planck PR4 (NPIPE) Full Boltzmann Profile-Likelihood + 5-Probe Late-Time Cross-Check
for VED_V2 Thin-Seam Drag-Inclusive & Bare-Frenkel Models (ved_lambda_pol = 0)
in Patched Conformal-Newtonian CLASS.

Evaluates 5 models (Omega_m0 = p_c = 0.311608, fixed BBN omega_b = 0.02237,
locked CLASS optical-depth 100*theta_star = 1.044174, gauge = 'newtonian',
non_linear = 'hmcode', N_ur = 2.0328, N_ncdm = 1, m_ncdm = 0.06, T_ncdm = 0.71611):
  - (2b_CLASS) BBN Pure Elastic (w = -1, (1 - 2*alpha)-free): ved_r0 = 0, ved_eta_enable = 0
  - (3c_CLASS) Drag-Inclusive BBN 2B Zener (zeta_sat, r_I = 1)
  - (3d_CLASS) Drag-Inclusive BBN 2B Zener (zeta_sat, r_0 = 1)
  - (3e_CLASS) Drag-Inclusive Bare-Frenkel BBN 2B Zener (tau_crit = 1/(2*pi), r_I = 1)
  - (3f_CLASS) Drag-Inclusive Bare-Frenkel BBN 2B Zener (tau_crit = 1/(2*pi), r_0 = 1)

All Delta_chi^2_PR4, Delta_chi^2_late, Delta_chi^2_combined, and Delta_AIC(k)
are referenced against the already-computed solver-matched (1_CLASS) Planck 2018
flat LCDM baseline stored in results_class_p3_pr4_gate.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_camb_pr4_gate import GAUSS_PRIOR_MEANS
from run_class_p3_pr4_gate import (
    DZ_TRANS,
    I_INF,
    P_C,
    R0_RI1,
    Z_TRANS,
    ZETA_SAT,
    build_shared_class_cobaya_model,
    evaluate_5probe_late_time,
    optimize_class_model_nested,
    solve_class_background,
)

# Bare-Frenkel critical stress: tau_crit = 1 / (2*pi) (exact (1 - 2*alpha)-free)
ZETA_BARE = 0.1591549431  # matches 1/(2*pi) = 0.15915494309189535 to 10 digits
R0_RI1_BARE = float(math.exp(-3.0 * ZETA_BARE * I_INF))  # ~0.79095679
OMEGA_B_BBN = 0.02237


def main():
    parser = argparse.ArgumentParser(
        description="CLASS VED_V2 Thin-Seam Drag-Inclusive & Bare-Frenkel PR4 + 5-Probe Gate"
    )
    parser.add_argument("--packages-path", default="~/packages", help="Cobaya Planck PR4 packages path")
    parser.add_argument(
        "--baseline-json",
        default="results_class_p3_pr4_gate.json",
        help="Existing CLASS checkpoint JSON containing (1_CLASS) baseline",
    )
    parser.add_argument(
        "--output-json",
        default="results_class_thin_drag_bare_gate.json",
        help="Checkpoint/output JSON for the 5 Thin-Seam models",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing output JSON")
    parser.add_argument("--force", action="store_true", help="Re-run selected --models even if cached")
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model keys to run")
    parser.add_argument("--skip-late", action="store_true", help="Skip 5-probe late-time evaluation")
    args = parser.parse_args()

    base_path = REPO_ROOT / args.baseline_json
    base_data = json.loads(base_path.read_text())
    m1_class = next(m for m in base_data["models"] if m["label"].startswith("(1_CLASS)"))
    m2_class = next(m for m in base_data["models"] if m["label"].startswith("(2_CLASS)"))
    target_th_star = float(base_data["theta_star_100_class_lock"])

    out_json = REPO_ROOT / args.output_json
    cached_by_label: Dict[str, Dict[str, Any]] = {}
    if args.resume and out_json.is_file():
        prev = json.loads(out_json.read_text())
        for item in prev.get("models", []):
            cached_by_label[item["label"]] = item
        print(f"[RESUME] Loaded {len(cached_by_label)} cached models from {out_json}")

    print("=" * 112)
    print(f"VED_V2 THIN-SEAM DRAG-INCLUSIVE & BARE-FRENKEL CLASS GATE | 100*theta_star lock = {target_th_star:.6f}")
    print(
        f"I_inf = {I_INF:.8f} | zeta_sat = {ZETA_SAT:.8f} (r0_rI1={R0_RI1:.8f}) | "
        f"zeta_bare = {ZETA_BARE:.10f} (r0_rI1_bare={R0_RI1_BARE:.8f})"
    )
    print(f"Baseline (1_CLASS): chi2_PR4 = {m1_class['chi2_total']:.3f} | chi2_late = {m1_class['late_5probe']['chi2_late_total']:.2f}")
    print("=" * 112)

    def thin_dict(r0_val: float, eta_enable: int, zeta_val: float) -> Dict[str, Any]:
        return {
            "ved_enable": 1,
            "ved_lambda_pol": 0.0,
            "ved_r0": float(r0_val),
            "ved_eta_enable": int(eta_enable),
            "ved_z_trans": Z_TRANS,
            "ved_dz": DZ_TRANS,
            "ved_zeta_sat": float(zeta_val),
            "ved_p_c": P_C,
        }

    specs = [
        {
            "key": "2b_CLASS",
            "label": "(2b_CLASS) VED BBN Pure Elastic (w=-1, (1-2a)-free)",
            "ved_extra": thin_dict(0.0, 0, ZETA_SAT),
            "k_params": 1,
            "warm_source": "2_CLASS",
            "warm_same": True,
        },
        {
            "key": "3c_CLASS",
            "label": "(3c_CLASS) VED Drag-Incl BBN 2B Zener (zeta_sat, r_I=1)",
            "ved_extra": thin_dict(R0_RI1, 1, ZETA_SAT),
            "k_params": 1,
            "warm_source": "camb_3c",
            "warm_same": False,
        },
        {
            "key": "3d_CLASS",
            "label": "(3d_CLASS) VED Drag-Incl BBN 2B Zener (zeta_sat, r_0=1)",
            "ved_extra": thin_dict(1.0, 1, ZETA_SAT),
            "k_params": 1,
            "warm_source": "prev_zener",
            "warm_same": True,
        },
        {
            "key": "3e_CLASS",
            "label": "(3e_CLASS) VED Drag-Incl Bare-Frenkel BBN 2B Zener (r_I=1)",
            "ved_extra": thin_dict(R0_RI1_BARE, 1, ZETA_BARE),
            "k_params": 1,
            "warm_source": "prev_zener",
            "warm_same": True,
        },
        {
            "key": "3f_CLASS",
            "label": "(3f_CLASS) VED Drag-Incl Bare-Frenkel BBN 2B Zener (r_0=1)",
            "ved_extra": thin_dict(1.0, 1, ZETA_BARE),
            "k_params": 1,
            "warm_source": "prev_zener",
            "warm_same": True,
        },
    ]

    selected_keys = set(args.models) if args.models else {sp["key"] for sp in specs}

    # Solve locked-100*theta_star backgrounds for selected/cached specs
    for sp in specs:
        if sp["label"] in cached_by_label:
            sp["bg_info"] = cached_by_label[sp["label"]]["bg_info"]
        elif sp["key"] in selected_keys:
            sp["bg_info"] = solve_class_background(
                mode="ved_thin_bbn",
                target_100_theta_star=target_th_star,
                ved_extra=sp["ved_extra"],
                omega_b_fixed=OMEGA_B_BBN,
                Omega_m0=P_C,
            )
        else:
            continue
        b = sp["bg_info"]
        print(
            f"  {sp['label']:58s} | H0={b['H0']:.4f} | Om={b['Omega_m0']:.6f} | "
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

        all_sampled = list(model.parameterization.sampled_params().keys())
        bounds_arr = model.prior.bounds(confidence_for_unbounded=0.9999995)
        ref_vec = [
            GAUSS_PRIOR_MEANS[p][0] if p in GAUSS_PRIOR_MEANS else 0.5 * (float(bounds_arr[i, 0]) + float(bounds_arr[i, 1]))
            for i, p in enumerate(all_sampled)
        ]
        logprior_ref = float(model.prior.logp(np.array(ref_vec, dtype=float)))

        # Load CAMB 3c warm-start if available
        camb_3c_params: Optional[Dict[str, float]] = None
        camb_json = REPO_ROOT / "results_pr4_gate.json"
        if camb_json.is_file():
            cd = json.loads(camb_json.read_text())
            for item in cd.get("primary", []):
                if item["label"].startswith("(3c)"):
                    camb_3c_params = dict(item["best_params"])

        def pick_warm(sp: Dict[str, Any]) -> Tuple[Optional[Dict[str, float]], bool]:
            src = sp["warm_source"]
            if src == "2_CLASS":
                return dict(m2_class["best_params"]), True
            if src == "camb_3c":
                if camb_3c_params is not None:
                    return dict(camb_3c_params), False
                return dict(m2_class["best_params"]), False
            # prev_zener: prefer lowest-chi2 cached Zener (3c/3d/3e/3f)
            best_c = float("inf")
            best_p = None
            for s in specs:
                if s["key"] != "2b_CLASS" and s["label"] in cached_by_label:
                    ent = cached_by_label[s["label"]]
                    if ent["chi2_total"] < best_c:
                        best_c = ent["chi2_total"]
                        best_p = dict(ent["best_params"])
            if best_p is not None:
                return best_p, True
            if camb_3c_params is not None:
                return dict(camb_3c_params), False
            return dict(m2_class["best_params"]), False

        for sp in to_run:
            w_params, w_same = pick_warm(sp)
            res = optimize_class_model_nested(
                label=sp["label"],
                model=model,
                logprior_ref=logprior_ref,
                bg_info=sp["bg_info"],
                ved_extra=sp["ved_extra"],
                warm_params=w_params,
                verify_ndf15=True,  # always run tol_perturbations_integration=1e-6 cross-check
                warm_same_family=w_same,
            )
            res["key"] = sp["key"]
            res["k_params"] = sp["k_params"]
            res["is_p3"] = False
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

            ordered_now = [cached_by_label[s["label"]] for s in specs if s["label"] in cached_by_label]
            payload = {
                "theta_star_100_class_lock": target_th_star,
                "baseline_label": m1_class["label"],
                "models": ordered_now,
            }
            out_json.write_text(json.dumps(payload, indent=2))
            print(f"[CHECKPOINT] Saved {len(ordered_now)}/{len(specs)} Thin-Seam models to {out_json}")

    # Evaluate 5-probe late-time likelihoods relative to (1_CLASS)
    ordered_all = [cached_by_label[s["label"]] for s in specs if s["label"] in cached_by_label]
    if ordered_all and not args.skip_late:
        print("\nEvaluating 5-probe late-time likelihoods relative to (1_CLASS)...")
        data_dir = REPO_ROOT / "data"
        data_dir.mkdir(exist_ok=True)
        # Prepend a shallow copy of m1_class so evaluate_5probe_late_time uses (1_CLASS) as exact baseline
        eval_list = [dict(m1_class)] + ordered_all
        evaluate_5probe_late_time(eval_list, data_dir)
        ordered_eval = eval_list[1:]
        payload = {
            "theta_star_100_class_lock": target_th_star,
            "baseline_label": m1_class["label"],
            "baseline_chi2_pr4": m1_class["chi2_total"],
            "baseline_chi2_late": eval_list[0]["late_5probe"]["chi2_late_total"],
            "models": ordered_eval,
        }
        out_json.write_text(json.dumps(payload, indent=2))

        print("\n" + "=" * 136)
        print(
            f"{'Model':<58s} | {'H0':>6s} | {'rd':>6s} | {'S8':>6s} | {'dPR4':>7s} | "
            f"{'dLate':>7s} | {'dComb':>7s} | {'dAIC':>7s} | {'tol1e6':>7s}"
        )
        print("-" * 136)
        for r in eval_list:
            tol_d = (r["chi2_tight_tol"] - r["chi2_rkdp45"]) if r.get("chi2_tight_tol") is not None else 0.0
            print(
                f"{r['label']:<58s} | {r['bg_info']['H0']:6.2f} | {r['bg_info']['rdrag']:6.2f} | {r['S8']:6.4f} | "
                f"{r['delta_chi2_pr4']:+7.2f} | {r['delta_chi2_late']:+7.2f} | "
                f"{r['delta_chi2_combined']:+7.2f} | {r['delta_aic_k']:+7.2f} | {tol_d:+7.4f}"
            )
        print("=" * 136)


if __name__ == "__main__":
    main()
