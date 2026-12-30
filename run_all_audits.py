#!/usr/bin/env python3
"""
Vacuum Elastodynamics (VED_V2) — Master 28-Script Verification & Audit Driver
Reference: main_updated_v6_8-v13.tex (v6.8-v13: Tier I Lattice-Gauge-RG & Tier II Dual-Seam / Pre-Rec p=3 Edition)

Executes all 28 validation scripts in /src/ (or repository root) headlessly (MPLBACKEND=Agg), performing:
1. Selective pre-suite upstream dataset bootstrap via Script #25 (`ved_auto_download_and_verify.py --download-only`)
   only when selected scripts require external Pantheon+SH0ES or DESI DR2 covariance matrices not yet cached locally.
2. Static pre-flight checks (warning-clean AST syntax, uncommented '!pip' magics, Markdown '-' corruptions,
   and docstring/comment-stripped checks for obsolete pre-Direct-Sum / Landau-pole constants such as
   72.67, 74.65, 0.3639, 1.86e-39, -0.38, y5_portal = 1.15, and raw-CID '43 Cepheid SNe Ia').
3. Subprocess execution (`python -B`, PYTHONDONTWRITEBYTECODE=1) with configurable per-script timeouts,
   optional `--s25-mode` (alias `--s26-mode`) sub-mode routing for `ved_auto_download_and_verify.py`,
   optional `--offline-self-test` forwarding for sandboxed CI verification, and dangling-symlink-safe
   bidirectional /data/ cache + DESI DR2 alias linking.
4. Output numerical hygiene checks (exit code, array/table-aware NaN/Inf overflow & RuntimeWarning detection,
   and [ FAIL ] verdicts).
5. Value-anchored v6.8-v13 manuscript benchmark regex matching (treating unmatched physics benchmarks as FAIL,
   including Table 5 Part I k=0 Thick/Thin-Seam and Part II k=1,2 Pre-Recombination Triple-Junction p=3 rows &
   AIC penalties) and coarse-filesystem-safe (mtime + SHA-256) fresh figure asset verification.
6. Consolidated terminal scorecard + 'audit_verification_report.md' & '.json' export.
"""

import argparse
import ast
import datetime as dt
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tokenize
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

sys.dont_write_bytecode = True

MANUSCRIPT_VERSION = "v6.8-v13"
MANUSCRIPT_TEX_REF = "main_updated_v6_8-v13.tex"


@dataclass(frozen=True)
class AuditSpec:
    index: int
    category: str
    filename: str
    manuscript_ref: str
    objective: str
    benchmark_regex: str
    expected_assets: Tuple[str, ...] = ()
    default_timeout_s: int = 240
    is_heavy_mcmc: bool = False
    is_heavy_boltzmann: bool = False
    uses_upstream_datasets: bool = False
    supports_offline_self_test: bool = False
    is_auto_download_verifier: bool = False
    required_patterns: Tuple[str, ...] = ()
    fallback_filenames: Tuple[str, ...] = ()


# =============================================================================
# AUTO-DOWNLOAD VERIFIER (SCRIPT #25) MODE-SPECIFIC BENCHMARK & PATTERN GROUPS
# =============================================================================
S25_BENCHMARK_DEFAULT = r"-0\.8432\s*\|\s*0\.0523\s*\|\s*74\.27\s*\|\s*72\.3[01]"

S25_PATTERNS_EQ105: Tuple[str, ...] = (
    r"-0\.8432\s*\|\s*0\.0523\s*\|\s*74\.27\s*\|\s*72\.3[01]",
    r"-0\.9216\s*\|\s*0\.0523\s*\|\s*74\.82\s*\|\s*72\.84",
    r"133\.9[678]\s*\|\s*0\.1413\s*\|\s*0\.02206",
    r"86\.(?:07|55|58|68)\s*\|\s*\+56\.(?:16|41|54|67)",
    r"40\.(?:04|34|43|45)\s*\|\s*\+10\.(?:13|20|28|54)",
    r"19\.(?:65|83|87|89)\s*\|\s*-10\.(?:04|26|31)",
    r"\+4\.6[34]\s*\|\s*-(?:18\.(?:20|43|65|72)|19\.87|20\.15)",
    r"1751\.(?:5[569]|6[013])",
)

S25_PATTERNS_CONVEX: Tuple[str, ...] = (
    r"dOm_lat=\+0\.0489.*DR2_GCcomb=39\.01.*Net_dChi2=-5\.51",
    r"dOm_lat=\+0\.0489.*(?:18\.42|18\.7).*Net_dChi2=-19\.24",
)

S25_PATTERNS_THIN_T5: Tuple[str, ...] = (
    r"66\.33\s*\|\s*149\.29.*9\.4[79]\s*\|\s*9\.18\s*\|\s*0\.79[01]/0\.806.*-1\.16\s*\|\s*4964\.82\s*\|\s*\+11\.25\s*\|\s*-10\.63",
    r"66\.46\s*\|\s*149\.10.*10\.1[37]\s*\|\s*9\.82\s*\|\s*0\.793/0\.80[78].*-1\.30\s*\|\s*4882\.64\s*\|\s*\+9\.51\s*\|\s*-11\.87",
    r"67\.47\s*\|\s*147\.55.*24\.(?:73|92)\s*\|\s*23\.23\s*\|\s*0\.824/0\.824.*\+0\.44\s*\|\s*4263\.39\s*\|\s*-1\.36\s*\|\s*-7\.60",
    r"66\.89\s*\|\s*148\.04.*9\.50\s*\|\s*9\.19\s*\|\s*0\.791/0\.806.*-1\.16\s*\|\s*4422\.31\s*\|\s*\+4\.26\s*\|\s*-17\.62",
    r"-12\.1[01]\\text\{\s*to\s*\}\{-10\.8[67]\}",
)

S25_PATTERNS_PREREC: Tuple[str, ...] = (
    r"Pre-Rec p=3 \(k=1, Om=p_c, r0=1\)\s*\|\s*1\s*\|\s*69\.62\s*\|\s*142\.30\s*\|\s*13\.26\s*\|\s*0\.1510\s*\|\s*0\.1488\s*\|\s*9\.37\s*\|\s*9\.08\s*\|\s*0\.832\s*\|\s*16\.51\s*\|\s*-1\.16\s*\|\s*2527\.90\s*\|\s*-39\.27\s*\|\s*-37\.27",
    r"Pre-Rec p=3 \(k=1, Om=p_c, rI=1\)\s*\|\s*1\s*\|\s*69\.70\s*\|\s*142\.22\s*\|\s*13\.26\s*\|\s*0\.1514\s*\|\s*0\.1484\s*\|\s*9\.93\s*\|\s*9\.62\s*\|\s*0\.835\s*\|\s*16\.43\s*\|\s*-1\.30\s*\|\s*2512\.15\s*\|\s*-39\.22\s*\|\s*-37\.22",
    r"Pre-Rec p=3 \(k=2, Om=0\.303, r0=1\)\s*\|\s*2\s*\|\s*70\.21\s*\|\s*142\.69\s*\|\s*13\.25\s*\|\s*0\.1494\s*\|\s*0\.1504\s*\|\s*11\.22\s*\|\s*10\.60\s*\|\s*0\.815\s*\|\s*16\.97\s*\|\s*-1\.44\s*\|\s*2306\.27\s*\|\s*-40\.89\s*\|\s*-36\.89",
    r"Pre-Rec p=3 \(k=2, Om=0\.303, rI=1\)\s*\|\s*2\s*\|\s*70\.29\s*\|\s*142\.60\s*\|\s*13\.25\s*\|\s*0\.1497\s*\|\s*0\.1501\s*\|\s*10\.32\s*\|\s*9\.83\s*\|\s*0\.818\s*\|\s*16\.88\s*\|\s*-1\.41\s*\|\s*2293\.00\s*\|\s*-42\.00\s*\|\s*-38\.00",
    r"Pre-Rec p=3 \(k=2, Om=0\.295, r0=1\)\s*\|\s*2\s*\|\s*70\.78\s*\|\s*143\.05\s*\|\s*13\.24\s*\|\s*0\.1478\s*\|\s*0\.1520\s*\|\s*21\.38\s*\|\s*19\.75\s*\|\s*0\.799\s*\|\s*17\.49\s*\|\s*-1\.34\s*\|\s*2129\.64\s*\|\s*-33\.50\s*\|\s*-29\.50",
    r"Pre-Rec p=3 \(k=2, Om=0\.295, rI=1\)\s*\|\s*2\s*\|\s*70\.86\s*\|\s*142\.97\s*\|\s*13\.24\s*\|\s*0\.1481\s*\|\s*0\.1517\s*\|\s*19\.04\s*\|\s*17\.69\s*\|\s*0\.802\s*\|\s*17\.40\s*\|\s*-1\.14\s*\|\s*2118\.85\s*\|\s*-35\.76\s*\|\s*-31\.76",
    r"-39\.27\\text\{\s*to\s*\}\{-39\.22\}.*-37\.(?:27|3)\\text\{\s*to\s*\}\{-37\.(?:22|2)\}\$?\s*AIC",
    r"-42\.00\\text\{\s*to\s*\}\{-33\.50\}.*-38\.(?:00|0)\\text\{\s*to\s*\}\{-29\.(?:50|5)\}\$?\s*AIC",
    r"Footnote '\\ddagger'(?:\s*sub-totals)?:.*-17\.41\\text\{\s*to\s*\}\{-17\.05\}.*-22\.17\\text\{\s*to\s*\}\{-19\.91\}",
)


def s25_patterns_for_mode(mode: str) -> Tuple[str, Tuple[str, ...]]:
    """Returns (benchmark_regex, required_patterns) matching `ved_auto_download_and_verify.py --mode`."""
    if mode in ("eq105", "eq134"):
        all_p = S25_PATTERNS_EQ105 + S25_PATTERNS_THIN_T5
        return all_p[0], all_p[1:]
    if mode == "convex":
        return S25_PATTERNS_CONVEX[0], S25_PATTERNS_CONVEX[1:]
    if mode == "table5":
        all_p = S25_PATTERNS_EQ105 + S25_PATTERNS_THIN_T5 + S25_PATTERNS_PREREC
        return all_p[0], all_p[1:]
    if mode == "prerec":
        return S25_PATTERNS_PREREC[0], S25_PATTERNS_PREREC[1:]
    all_p = S25_PATTERNS_EQ105 + S25_PATTERNS_CONVEX + S25_PATTERNS_THIN_T5 + S25_PATTERNS_PREREC
    return S25_BENCHMARK_DEFAULT, all_p[1:]


# Backward-compatible helper alias
s26_patterns_for_mode = s25_patterns_for_mode


# =============================================================================
# CANONICAL 28-SCRIPT VALIDATION CATALOG (SYNCHRONIZED WITH VED_V2 GITHUB & v6.8-v13)
# Note: Legacy Silk-damping prototype `verify_CMB_geometric_scaling.py` is retired
# (superseded by `validate_CMB_invariance.py` [#12] and `audit_cmb_polarization_lensing_isw.py` [#26]).
# Equation, Figure & Table numbers match compiled main_updated_v6_8-v13.tex:
#   Table 1 (Gauge RG), Table 2 (Dual-Scale Baryon/QCD Ledger), Table 3 (WL S8),
#   Table 4 (16-pt BAO), Table 5 (Full-Cov Rheological Branch Audit: Part I k=0 & Part II k=1,2 Pre-Rec p=3),
#   Table 6 (BBN), Table 7 (CC31), Table 8 (Pantheon+), Table 9 (Global Budget),
#   Table 10 (Cross-Scale Scorecard), Table 11 (E8 248 Spectrum);
#   Fig. 1 (Frenkel Spinodal), Fig. 2 (Rheological History), Fig. 3 (Pantheon+ Top/Bot), Fig. 4 (Joint MCMC).
# =============================================================================
AUDIT_CATALOG: Tuple[AuditSpec, ...] = (
    # 1. Core Resolution (H0 & S8 Tensions) — 4 Scripts
    AuditSpec(
        1, "1. Core Resolution (H0 & S8)",
        "Gravity_Boost.py", "Secs. 7.2 & 8.3.1 (Eqs. 68-79, 105)",
        "Direct-Sum H0 shift via Epoch I gravitational permittivity",
        r"(75\.61|73\.61|1\.2165)", (),
        fallback_filenames=(
            "ved_sec7_2_gravity_boost_audit.py",
            "ved_sec7_2_direct_sum_topological_root_audit.py",
        ),
    ),
    AuditSpec(
        2, "1. Core Resolution (H0 & S8)",
        "S8_KiDS_DES.py", "Secs. 7.6-7.7, Tabs. 3, 5, 9 & 10 (Eqs. 89-90, 93-95)",
        "Weak-lensing S8 & Stage-III survey audit via pure quadratic drag",
        r"sigma_8,VED\s*=\s*0\.815",
        ("S8_Resolution_Proof_Updated.png|S8_Resolution_Proof_Updated.pdf",),
        required_patterns=(
            r"S_8,WL\s*=\s*0\.773(?:\s*\(exact\s*0\.773\d|\b)",
            r"DES Y6(?: 3x2pt)?.*?1\.33\s*(?:sigma|s\b)",
            r"KiDS-Legacy 2(?:pt)?\+3pt.*?1\.43\s*(?:sigma|s\b)",
            r"KiDS-Legacy 2pt(?:\s|\s*=).*?2\.00\s*(?:sigma|s\b)",
            r"(?:Delta Chi2|dChi2)\s*=\s*-0\.75",
        ),
        fallback_filenames=("ved_sec7_6_s8_weak_lensing_rsd_audit.py",),
    ),
    AuditSpec(
        3, "1. Core Resolution (H0 & S8)",
        "generate_Figure3a_tension.py", "Sec. 8.3.4, Fig. 3 Top, Tabs. 8-9",
        "Pantheon+ Test II: k=0 42-SN (37-host) Cepheid calibration audit",
        r"Delta Chi2 \((?:Cal Prior|Thick-Seam)\):\s*-27\.33",
        ("Figure3a_Metric.png|Figure3a_Metric.pdf",),
        uses_upstream_datasets=True,
        supports_offline_self_test=True,
        required_patterns=(
            r"Delta Chi2 \(Full Vec\):\s*-2562\.75",
            r"42\s+(?:CEPHEID\s+SNe\s+Ia\s+IN\s+37\s+HOSTS|Cepheid)",
        ),
        fallback_filenames=(
            "ved_sec8_3_pantheon_test2_calibration_audit.py",
            "ved_sec8_3_pantheon_cepheid_calibration_audit.py",
        ),
    ),
    AuditSpec(
        4, "1. Core Resolution (H0 & S8)",
        "validate_vacuum_tension_resolution.py", "Sec. 8.3.3, Table 8",
        "Pantheon+ Test I: Raw N=1701 Cholesky covariance stress test",
        r"(-2565\.0|-2565\.1|73\.42|1762\.4)",
        (),
        uses_upstream_datasets=True,
        supports_offline_self_test=True,
        required_patterns=(
            r"73\.42",
            r"1762\.4\d*",
            r"-2565\.(?:05|1)",
        ),
        fallback_filenames=(
            "ved_sec8_3_pantheon_test1_stress_audit.py",
            "ved_sec8_3_pantheon_raw_stress_audit.py",
        ),
    ),

    # 2. Microphysics, Dark Sector & Fundamental Constants — 6 Scripts
    AuditSpec(
        5, "2. Microphysics & Dark Sector",
        "generate_Figure1_lattice_simulation.py",
        "Secs. 5.1-5.3, 6.4, 8.8.3, 9.2 & 9.5, Tab. 2, Fig. 1 (Eqs. 45-47, 49, 112, 115)",
        "Deductive N=3 inner-U(3)_fam DW truncation, 71 doublers, 2HDM (g-2) & NS quark-bag percolation",
        r"zeta_sat\s*=\s*0\.15683\d*",
        ("Figure1_Stress.png|Figure1_Stress.pdf|Fig1.png",),
        required_patterns=(
            r"71\s*doublers",
            r"N\s*=\s*3\s*Chiral\s*Families",
            r"5\.67\s*n_0",
            r"5\.62\s*n_0",
        ),
        fallback_filenames=("ved_sec5_6_9_domain_wall_qcd_spinodal_audit.py",),
    ),
    AuditSpec(
        6, "2. Microphysics & Dark Sector",
        "audit_dm_xenon_vs_argon.py",
        "Secs. 2.3.3, 4.4, 6.6, 6.7.4 & 10.3 (Eqs. 11, 43-44, 52-53, 55-59)",
        "Asymmetric Dirac vacancy (1002.4 GeV): LZ annual-avg/June ROI, sideband, inelastic Argon null & 2HDM+a depletion",
        r"7\.4(?:29|3)e-39\s*cm\^2",
        ("Figure_DM_Xenon_vs_Argon.png|Figure_DM_Xenon_vs_Argon.pdf",),
        required_patterns=(
            r"1002\.4\d*\s*GeV",
            r"360\.(?:19|20)\s*keV",
            r"1\.31\s*-\s*3\.(?:19|20)\s*(?:convolved|events|annual)",
            r"3\.22x\s*-\s*4\.12x",
            r"0\.000000\s*(?:(?:tree-level\s+)?inelastic\s+)?events",
            r"10\.(?:78|8)\s*-\s*13\.(?:1\d*|2)\s*GeV",
        ),
        fallback_filenames=(
            "ved_sec6_6_7_dark_matter_recoil_audit.py",
            "ved_sec6_6_dm_xenon_argon_portal_audit.py",
        ),
    ),
    AuditSpec(
        7, "2. Microphysics & Dark Sector",
        "validate_lithium_solution.py", "Sec. 7.11.2, Table 6",
        "Post-BBN dielectric saturation (G_BBN=G_0) + Pop II diffusion & NGC 6397",
        r"(1\.58|1\.60|2\.54|3\.06|2\.39|0\.07)", (),
        fallback_filenames=("ved_sec7_11_lithium_spite_diffusion_audit.py",),
    ),
    AuditSpec(
        8, "2. Microphysics & Dark Sector",
        "validate_deuterium_robust.py", "Sec. 7.11.1, Table 6",
        "Post-bottleneck LUNA/PArthENoPE Gamow Deuterium burn kinetics",
        r"(2\.442|1\.70|0\.02287)", (),
        fallback_filenames=("ved_sec7_11_deuterium_bbn_kinetic_audit.py",),
    ),
    AuditSpec(
        9, "2. Microphysics & Dark Sector",
        "validate_BBN_stability.py", "Sec. 7.11.1 (Eqs. 99-101), Tab. 6",
        "Weinberg-Coulomb n<->p freeze-out & post-BBN dielectric saturation NEC check",
        r"0\.2451",
        ("validate_BBN_stability.png|validate_BBN_stability.pdf",),
        fallback_filenames=("ved_sec7_11_bbn_helium_saturation_audit.py",),
    ),
    AuditSpec(
        10, "2. Microphysics & Dark Sector",
        "generate_Figure5_validate_vacuum_fracture.py",
        "Secs. 6.6 & 8.8.1-8.8.4 (Eqs. 52, 111-112)",
        "Sub-TeV CMS Open Data (N=2304) & Run-2 ATLAS Drell-Yan controls (< 2.005 TeV & 14.0 TeV WS shell)",
        r"(2304|2004\.8|2\.005)",
        ("vacuum_fracture_test.png|vacuum_fracture_test.pdf",),
        fallback_filenames=("ved_sec8_8_collider_drell_yan_thresholds_audit.py",),
    ),

    # 3. Consistency Checks (Safety Mechanisms) — 7 Scripts
    AuditSpec(
        11, "3. Consistency & Safety Checks",
        "hyperuniform_screening_check.py", "Sec. 8.1.1 (Eqs. 102-104), App. G",
        "Eshelby-Gauss vacuole closure & Cassini / Eot-Wash bounds",
        r"(5\.1\d*e-33|8\.82e-12|38\.6)",
        ("Figure_EshelbyGauss_Cassini_Screening.pdf|Figure_EshelbyGauss_Cassini_Screening.png",),
        fallback_filenames=("ved_sec8_1_eshelby_gauss_cassini_audit.py",),
    ),
    AuditSpec(
        12, "3. Consistency & Safety Checks",
        "validate_CMB_invariance.py", "Secs. 7.2.2 & 7.10 (Eqs. 72-73, 97-98)",
        "Simultaneous massive-neutrino Direct-Sum CMB theta_* lock",
        r"(129\.92|132\.30|12479\.4)", (),
        fallback_filenames=("ved_sec7_10_cmb_consistency_audit.py",),
    ),
    AuditSpec(
        13, "3. Consistency & Safety Checks",
        "validate_jerk_stability.py", "Secs. 7.2.2, 7.2.4 & 8.7 (Eqs. 81-82, 105)",
        "C^inf-smooth third-derivative cosmographic jerk & deceleration stability",
        r"\b1\.115\d*\b",
        ("Jerk_Stability_Test.png|Jerk_Stability_Test.pdf",),
        required_patterns=(
            r"-0\.552\d*",
            r"\b0\.526\d*\b",
            r"\[-0\.00[12]\d*,\s*2\.01\d*\]",
        ),
        fallback_filenames=(
            "ved_sec8_7_jerk_kinematic_stability_audit.py",
            "ved_sec8_7_jerk_cosmography_audit.py",
        ),
    ),
    AuditSpec(
        14, "3. Consistency & Safety Checks",
        "Universe_age.py", "Secs. 3.2.3, 7.2.2, 9.8 & 9.10 (Eqs. 25-29, 50, 105)",
        "Direct-Sum Tier II cosmic ages, Gaia globular-cluster chronometry & Big Flip quadrature",
        r"\|\s*12\.49\s*\(12\.48[89]\)\s*\|",
        (),
        required_patterns=(
            r"\|\s*6\.85(?:\s*Gyr|\s*\(6\.84[67]\))\s*\|",
            r"\|\s*5\.64(?:\s*\(5\.64[123]\))?\s*\|",
            r"1\.63\s*(?:sigma|s\b)",
            r"1\.95\s*(?:sigma|s\b)",
        ),
        fallback_filenames=("ved_sec9_8_cosmic_age_chronometry_audit.py",),
    ),
    AuditSpec(
        15, "3. Consistency & Safety Checks",
        "validate_ISW_stability.py", "Sec. 9.12 (Eqs. 93, 95, 105)",
        "Multi-scale Weyl decay: Low-z galaxy, tomographic linear & supervoid ISW",
        r"(0\.96|1\.3[01]|3\.30|3\.71|2\.52|1\.86|2\.68)",
        ("Figure_ISW_Convolved_Observational.pdf|Figure_ISW_Convolved_Observational.png",),
        fallback_filenames=("ved_sec9_12_isw_tomographic_supervoid_audit.py",),
    ),
    AuditSpec(
        16, "3. Consistency & Safety Checks",
        "generate_Figure3b_validate_shape.py",
        "Secs. 7.10.4 & 8.3.5 (Eq. 108), Fig. 3 Bot, Tabs. 5, 8-9",
        "Pantheon+ Test III: M_B-marginalized Hubble flow (N=1580, k=0 Dual-Seam bracket)",
        r"1388\.66",
        ("Figure3b_Pantheon_Shape.png|Figure3b_Pantheon_Shape.pdf",),
        uses_upstream_datasets=True,
        supports_offline_self_test=True,
        required_patterns=(
            r"\+2\.25",
            r"\+1\.34",
            r"1386\.0[123].*-1\.29",
            r"1386\.1[567].*-1\.15",
        ),
        fallback_filenames=(
            "ved_sec8_3_pantheon_test3_shape_audit.py",
            "ved_sec8_3_pantheon_hubble_flow_shape_audit.py",
        ),
    ),
    AuditSpec(
        17, "3. Consistency & Safety Checks",
        "hubble_transition_model.py", "Secs. 7.2 & 8.3.1 (Eqs. 105-107)",
        "Continuous Direct-Sum percolation braking across z=0.641",
        r"(75\.61|73\.61|0\.3226)",
        ("Hubble_Transition_Updated.pdf|Hubble_Transition_Updated.png",),
        fallback_filenames=("ved_sec8_3_hubble_transition_cc31_audit.py",),
    ),

    # 4. Observational Probes (BAO, Growth, High-z Halos, Chronometers) — 5 Scripts
    AuditSpec(
        18, "4. Observational Probes",
        "validate_Pk_screening.py", "Sec. 7.6.2 (Eq. 91)",
        "Matter-radiation equality multipole l_eq & 3D P(k) turnover",
        r"(3485|3484|1\.034|3500|3499|1\.033)", (),
        fallback_filenames=("ved_sec7_6_equality_turnover_horizon_audit.py",),
    ),
    AuditSpec(
        19, "4. Observational Probes",
        "validate_BAO_ladder.py", "Sec. 7.10.3, Table 4 & Table 9",
        "Cross-epoch BAO (r_d=132.30): 16-pt DR1 & 13-bin DESI DR2",
        r"(37\.31|37\.4[012]|\+60\.59|\+56\.41|\+27\.[678])",
        ("Figure_BAO_Unified_Audit_Exact.pdf|Figure_BAO_Unified_Audit_Exact.png",),
        uses_upstream_datasets=True,
        fallback_filenames=("ved_sec7_10_bao_cross_epoch_dr2_audit.py",),
    ),
    AuditSpec(
        20, "4. Observational Probes",
        "validate_growth_numerical.py", "Secs. 7.6.1 & 7.7 (Eqs. 89, 93, 95)",
        "Environmental linear vs. collapsing-halo infall growth f*sigma8",
        r"(-0\.75|-4\.01|0\.490|0\.505|0\.419)", (),
        fallback_filenames=("ved_sec7_6_environmental_growth_audit.py",),
    ),
    AuditSpec(
        21, "4. Observational Probes",
        "validate_JWST_growth.py", "Sec. 9.10.1 (Eq. 122)",
        "JWST z>=10 halo assembly via pre-jamming tilt (Delta n_s=+0.024)",
        r"(1\.053|2\.[2-7]|1\.[7-9]|2\.87|0\.9888|0\.989)",
        ("Figure_JWST_RarePeak_Tilt_Resolution.pdf|Figure_JWST_RarePeak_Tilt_Resolution.png",),
        fallback_filenames=("ved_sec9_10_jwst_halo_chronometry_audit.py",),
    ),
    AuditSpec(
        22, "4. Observational Probes",
        "cosmic_chronometers_test.py", "Sec. 8.2, Table 7",
        "Out-of-sample Cosmic Chronometers (N=31, k=0, G_local=G_0)",
        r"(27\.67|0\.89|0\.64|\+12\.78)", (),
        fallback_filenames=("ved_sec8_2_cosmic_chronometers_audit.py",),
    ),

    # 5. Global Statistical Verdict — 3 Scripts
    AuditSpec(
        23, "5. Global Statistical Verdict",
        "validate_global_stats.py", "Sec. 9.11, Table 9",
        "Live non-overlapping Dual-Seam multi-probe Delta chi^2 budget (k=0)",
        r"THICK-SEAM CEILING NET.*?\+13\.7[38]",
        (),
        uses_upstream_datasets=True,
        required_patterns=(
            r"-27\.33",
            r"-0\.75",
            r"\+(?:56\.41|60\.59)",
            r"\+12\.78",
            r"THIN-SEAM 2B ZENER NET.*?-12\.(?:0[789]|1\d)\s+to\s+-10\.8\d",
        ),
        fallback_filenames=("ved_sec9_11_global_statistical_budget_audit.py",),
    ),
    AuditSpec(
        24, "5. Global Statistical Verdict",
        "generate_Figure4_MCMC_validation.py", "Sec. 8.5, Fig. 4",
        "CMB-blind Joint MCMC (N=1657 SN + 31 CC, M_B marginalized, 252*tau)",
        r"(72\.19|72\.20|0\.316)",
        ("MCMC_Plot.png|MCMC_Plot.pdf|Joint_MCMC_Exact_Covariant.pdf",),
        default_timeout_s=1200,
        is_heavy_mcmc=True,
        uses_upstream_datasets=True,
        supports_offline_self_test=True,
        fallback_filenames=(
            "ved_sec8_5_joint_mcmc_audit.py",
            "ved_sec8_5_joint_mcmc_validation.py",
        ),
    ),
    AuditSpec(
        25, "5. Global Statistical Verdict",
        "ved_auto_download_and_verify.py",
        "Secs. 3.2.2, 7.10.4-7.10.5, 9.11 & 10.1-10.3, Tabs. 5, 9 & 10",
        "Auto-downloading full-covariance DESI DR2 (GCcomb) & Pantheon+SH0ES Thick/Thin/Pre-Rec (p=3) audit",
        S25_BENCHMARK_DEFAULT,
        (),
        default_timeout_s=360,
        uses_upstream_datasets=True,
        is_auto_download_verifier=True,
        required_patterns=s25_patterns_for_mode("all")[1],
    ),

    # 6. Coupled Boltzmann & Top-Down Cosserat Gauge / Higgs RG — 3 Scripts
    AuditSpec(
        26, "6. Boltzmann & Cosserat Gauge/Higgs RG",
        "audit_cmb_polarization_lensing_isw.py", "Secs. 7.6.3, 7.7, 7.10.4-7.10.5 & 9.12",
        "4-stage linear Boltzmann CMB TT/EE, LSS/WL, tomographic ISW & S-rescaled perturbation gate",
        r"STAGE 4:.*Crossing z = 58\.84? float64 Underflow",
        (),
        default_timeout_s=600,
        is_heavy_boltzmann=True,
        uses_upstream_datasets=True,
        required_patterns=(
            r"Thin_2B_Zener_r0_k0\s*\|\s*66\.33.*9\.4[79]",
            r"RadDipole_PureCDM_p2\.6[01]\s*\|\s*71\.70.*16\.85",
            r"ThickSeam_Bingham_ns989\s*\|\s*0\.2703\s*\|\s*0\.806[67]\s*\|\s*0\.765[67].*7\.(?:65|8[012])x.*4\.2[01]",
            r"Thin_2BZener_r0_k0\s*\|\s*0\.3116\s*\|\s*0\.7755\s*\|\s*0\.790[34]",
            r"RadDip_Pure_p2\.6[01]_cs1/3\s*\|\s*0\.2953\s*\|\s*0\.8252\s*\|\s*0\.8187",
            r"-1223\.5\s*/\s*-4\.475",
        ),
    ),
    AuditSpec(
        27, "6. Boltzmann & Cosserat Gauge/Higgs RG",
        "ved_sec4_4_multiple_point_2hdm_higgs_rg.py", "Secs. 4.2 & 4.4 (Eqs. 40-44)",
        "Standalone Multiple-Point 2HDM+DM 3D-cone Higgs tangency & 36-channel S-matrix unitarity",
        r"SM tangency M_H\s*=?\s*128\.(?:7\d*|81)\s*GeV",
        (
            "Figure_Sec4_4_MultiplePoint_2HDM_Stability.png",
            "Figure_Sec4_4_MultiplePoint_2HDM_Stability.pdf",
        ),
        required_patterns=(
            r"eta_A,B\s*\+\s*H_2.*126\.(?:45|51)\s*GeV",
            r"\(0\.0(?:877|905),\s*-0\.035,\s*-0\.035\),\s*Z_6\s*=\s*Z_7\s*=\s*0",
            r"mu_crit\s*=\s*2\.(?:01|16)e\+14\s*GeV.*lambda_H\(M_P\s*\)\s*=\s*\+0\.004[56]|mu_crit\s*=\s*2\.(?:01|16)e\+14\s*GeV.*lambda_H\(M_P\)\s*=\s*\+0\.004[56]",
            r"SO\(2\)_H(?:\s+residual)?\s*=\s*\d+\.\d+e-1[456]",
            r"(?:PASS\s*\(interior UV tangency & 3D all-ray V_4 >= 0|Hybrid 3D-Cone Tangency \(2L/1L\):)",
        ),
        fallback_filenames=(
            "ved_sec4_4_multiple_point_2hdm_higgs_rg_v6_8.py",
            "ved_sec4_4_multiple_point_2hdm_higgs_rg_v6_2.py",
        ),
    ),
    AuditSpec(
        28, "6. Boltzmann & Cosserat Gauge/Higgs RG",
        "ved_sec4_cosserat_gauge_higgs_rg.py", "Secs. 2.8 & 4.1-4.4, Tab. 1, Apps. B.4.2, I & J",
        "Consolidated Spin(16) Cosserat gauge splitting, PT 5f EW matching, Q_turn & 3D-cone Higgs RG",
        r"107 gapped / 13 unbroken \(\+1 Z'_chi \+ 3 EW = 111 massive / 9 massless\)",
        (
            "Figure_Sec4_Cosserat_Gauge_Higgs_RG.png|Figure_Sec4_Cosserat_Gauge_Higgs_RG_v6_8.png|Figure_Sec4_Cosserat_Gauge_Higgs_RG_v6_3.png",
            "Figure_Sec4_Cosserat_Gauge_Higgs_RG.pdf|Figure_Sec4_Cosserat_Gauge_Higgs_RG_v6_8.pdf|Figure_Sec4_Cosserat_Gauge_Higgs_RG_v6_3.pdf",
        ),
        required_patterns=(
            r"\(52\.48,\s*40\.(?:69|70),\s*28\.0[24]\).*alpha_EM\^-1\(M_P\)\s*=\s*87\.42",
            r"b2\^\(5f,PT\)\s*=\s*-23/6,\s*bY\^\(5f,PT\)\s*=\s*\+103/18",
            r"\(0\.0(?:877|905),\s*-0\.035,\s*-0\.035\),\s*Z_6\s*=\s*Z_7\s*=\s*0",
            r"(?:\[ALL >= 0\]\s*\|\s*BFIS global-min D\s*=|min\(D_BFIS\)\s*=\s*\+\d+\.\d+e\+12\s*>\s*0)",
            r"(?:1\.(?:18|2[16])e-03-1\.8[13]e-03\s*\(soft-Z_2\)\s*<=\s*2\.2e-3|\|cos\(b-a\)\|\s*in\s*\[1\.18e-03,\s*1\.83e-03\])",
        ),
        fallback_filenames=(
            "ved_sec4_cosserat_gauge_higgs_rg_v6_8.py",
            "ved_sec4_cosserat_gauge_higgs_rg_v6_3.py",
        ),
    ),
)

SUITE_SCRIPT_COUNT = len(AUDIT_CATALOG)


# =============================================================================
# PRE-FLIGHT SOURCE & RUNTIME OUTPUT HYGIENE ANALYZERS
# =============================================================================
LEGACY_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\b72\.67\b", "obsolete H_local = 72.67 (finalized Direct-Sum Eq. 79: 73.61)"),
    (r"\b74\.65\b", "obsolete H_fast = 74.65 (finalized Direct-Sum Eq. 73: 75.61)"),
    (r"\b0\.3639\b", "obsolete Om_eff = 0.3639 (finalized Direct-Sum Eq. 77: 0.3226)"),
    (r"\b0\.04959\b", "rejected naive Ob0 = 0.04959 (finalized Eq. 67: 0.0422)"),
    (r"\b133\.4\b", "obsolete r_s = 133.4 Mpc (finalized Eq. 97: r_d = 132.30 Mpc)"),
    (r"\b1\.857e-39\b|\b1\.86e-39\b", "obsolete chiral/Majorana sigma_n^0 = 1.86e-39 cm^2 (finalized Dirac Eq. 57: 7.43e-39)"),
    (
        r"y5_portal\s*=\s*1\.15\b|DM\s+DM_bar\)\s*=\s*98\.4\s*GeV",
        "obsolete Landau-pole y_5 = 1.15 / Gamma_DM = 98.4 GeV (finalized Secs. 4.4 & 6.7.4: y_5 in [0.38, 0.44], Gamma_DM = 10.8-13.2 GeV)",
    ),
    (
        r"\b43\s+CEPHEID\s+SNe\s+Ia\b|\b43\s+Cepheid\s+SNe\s+Ia\b",
        "unmerged raw-CID '43 Cepheid SNe Ia' label (finalized Sec. 8.3.4: 42 physical SNe Ia in 37 hosts)",
    ),
    (r"\[-0\.38,\s*2\.01\]", "obsolete jerk floor [-0.38, 2.01] (finalized boundary-matched Sec. 8.7: [-0.002, 2.01])"),
    (r"\b9\.4e-63\b", "obsolete GRB 221009A orientation average 9.4e-63 (finalized Sec. 8.6: 1.9e-62)"),
    (r"\b4\.34e-13\b", "obsolete asymmetric DM yield Y_DM = 4.34e-13 (finalized Sec. 9.14: 4.2-4.47e-13)"),
    (
        r"VALCIN_AGE_MEAN\s*,\s*VALCIN_AGE_ERR\s*=\s*13\.0",
        "obsolete rounded Valcin 13.0 +/- 0.5 Gyr (finalized Sec. 9.10: t_GC=13.32, t_U=13.50; Gaia 2025/2026: 13.57/13.81)",
    ),
    (r"Python-codes", "obsolete repository URL 'Python-codes' (finalized: 'VED_V2')"),
    (r"get_vainshtein_radius", "excluded Galileon/Vainshtein prototype (finalized: Eshelby-Gauss)"),
    (r"G_RATIO\s*\*\*\s*ALPHA_THOMSON", "excluded G^4 stellar brightening (finalized: G_local === G_0)"),
)

# Catches Markdown '* ' -> '- ' continuation corruptions, including '- quad(', '- np.concatenate', '- ((...', and '- (t0 ** 2)'
CORRUPTED_CONTINUATION_RE = re.compile(
    r"^\s*-\s*(?:np\.(?:concatenate|diff|sqrt|sum|exp)|quad\(|coulomb_fermi_factor\(|\(1\.0\s*\+\s*np\.exp|\(\(|\((?:t0|w_th)\s*\*\*)",
    re.MULTILINE,
)

# Mathematical interval notations stripped prior to numerical NaN/Inf detection
MATH_INTERVAL_INF_RE = re.compile(
    r"(?:[\[(]\s*(?:[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?|[+-]?inf)\s*,\s*\+?inf\s*\)"
    r"|\(\s*-inf\s*,\s*(?:[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?\s*\]|\+?inf\s*[\])]))",
    re.IGNORECASE,
)

# Matches numerical NaN/Inf in value, array, and whitespace-column positions without
# flagging mathematical/subscript notation ("Omega_DE,inf", "f_DE(inf)", "I(inf)", "r(inf)", "C^inf", "| inf-norm", "[inf-slab]")
NAN_INF_OUT_RE = re.compile(
    r"(?:"
    r"(?:^|(?<=[\s=:|(\[,]))[+-]?nan\b"
    r"|(?:[=:|\[])\s*[+-]?inf\b(?!\s*[-A-Za-z_])"
    r"|(?<![A-Za-z0-9_])\(\s*[+-]?inf\b(?!\s*[-A-Za-z_])"
    r"|(?<=[0-9.])\s*,\s*[+-]?inf\b(?!\s*[-A-Za-z_])"
    r"|(?:(?<=\s)\s)[+-]?inf\b(?!\s*[-A-Za-z_])"
    r")",
    re.IGNORECASE | re.MULTILINE,
)

# Catches silent NumPy/SciPy floating-point domain errors in stderr
RUNTIME_NUMERIC_WARN_RE = re.compile(
    r"RuntimeWarning:\s*(?:invalid value|divide by zero|overflow)\s+encountered",
    re.IGNORECASE,
)

# Matches both '[FAIL]' and space-padded '[ FAIL ]' banners, explicit FAIL verdicts, and Python tracebacks
EXPLICIT_FAIL_OUT_RE = re.compile(
    r"(\[\s*FAIL(?:ED)?\s*\]|VERDICT:\s*FAIL|Model fails global audit|Traceback \(most recent call last\))",
    re.IGNORECASE,
)

CACHED_DATASET_FILES: Tuple[str, ...] = (
    "Pantheon+SH0ES.dat",
    "Pantheon+SH0ES_STAT+SYS.cov",
    "Pantheon+SH0ES_STAT+SYS.cov.npy",
    "GCcomb_mean.txt",
    "GCcomb_cov.txt",
    "desi_gaussian_bao_ALL_GCcomb_mean.txt",
    "desi_gaussian_bao_ALL_GCcomb_cov.txt",
    "Zmumu.root",
)

DATASET_ALIAS_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("GCcomb_mean.txt", "desi_gaussian_bao_ALL_GCcomb_mean.txt"),
    ("GCcomb_cov.txt", "desi_gaussian_bao_ALL_GCcomb_cov.txt"),
)


def _decode_stream(stream_obj) -> str:
    if stream_obj is None:
        return ""
    if isinstance(stream_obj, bytes):
        return stream_obj.decode("utf-8", errors="replace")
    return str(stream_obj)


def _has_numerical_nan_or_inf(stdout_text: str) -> bool:
    """Detects numerical NaN/Inf tokens after masking mathematical open-interval notations like [0, inf)."""
    sanitized = MATH_INTERVAL_INF_RE.sub(" ", stdout_text)
    return bool(NAN_INF_OUT_RE.search(sanitized))


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_ast_quietly(source: str, filename: str = "<unknown>") -> ast.AST:
    """Parses Python AST while suppressing Python 3.12+ LaTeX escape SyntaxWarnings on runner stderr."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        return ast.parse(source, filename=filename)


def _strip_comments_for_legacy_scan(source: str, filename: str = "<unknown>") -> str:
    """
    Strips module/class/function docstrings and '#' Python comments so historical
    changelog notes do not trigger false-positive legacy warnings, while preserving
    active executable string literals and assignments.
    """
    lines = source.splitlines(keepends=True)
    try:
        tree = _parse_ast_quietly(source, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
                first = node.body[0]
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(getattr(first, "value", None), ast.Constant)
                    and isinstance(first.value.value, str)
                    and hasattr(first, "lineno")
                    and hasattr(first, "end_lineno")
                ):
                    for ln_i in range(first.lineno - 1, first.end_lineno):
                        lines[ln_i] = "\n"
    except SyntaxError:
        pass

    masked_source = "".join(lines)
    cleaned_chunks: List[str] = []
    try:
        for tok_type, tok_str, _, _, _ in tokenize.generate_tokens(io.StringIO(masked_source).readline):
            if tok_type != tokenize.COMMENT:
                cleaned_chunks.append(tok_str)
        return " ".join(cleaned_chunks)
    except tokenize.TokenError:
        return "\n".join(line.split("#", 1)[0] for line in masked_source.splitlines())


def preflight_inspect(script_path: Path) -> Tuple[Optional[str], List[str]]:
    """
    Returns (fatal_syntax_error, list_of_warnings) before spawning subprocess.
    Catches uncommented '!pip' lines, AST syntax errors, Markdown '-' corruptions,
    and docstring/comment-stripped legacy pre-Direct-Sum / Landau-pole constants.
    """
    source = script_path.read_text(encoding="utf-8", errors="replace")
    warnings_found: List[str] = []

    for lineno, line in enumerate(source.splitlines(), start=1):
        if re.match(r"^\s*!pip\b", line):
            return (f"Line {lineno}: uncommented notebook shell magic '!pip' (SyntaxError in Python)", warnings_found)

    try:
        _parse_ast_quietly(source, filename=str(script_path))
    except SyntaxError as exc:
        return (f"SyntaxError at line {exc.lineno}: {exc.msg}", warnings_found)

    if CORRUPTED_CONTINUATION_RE.search(source):
        warnings_found.append("Suspected Markdown '* ' -> '- ' continuation-line subtraction corruption")

    code_no_comments = _strip_comments_for_legacy_scan(source, filename=str(script_path))
    for pat, msg in LEGACY_PATTERNS:
        if re.search(pat, code_no_comments):
            warnings_found.append(f"Legacy constant detected: {msg}")

    return (None, warnings_found)


@dataclass
class AuditResult:
    index: int
    category: str
    filename: str
    manuscript_ref: str
    status: str           # PASS | WARN | FAIL | SKIP | MISSING
    elapsed_s: float
    return_code: Optional[int]
    benchmark_matched: bool
    assets_verified: str
    notes: str
    log_file: str


def resolve_script_path(
    src_dir: Path,
    fallback_dir: Path,
    filename: str,
    fallback_filenames: Tuple[str, ...] = (),
) -> Optional[Path]:
    """Locate `filename` (or canonical/versioned `fallback_filenames`) in /src/, working dir, or driver dir."""
    driver_dir = Path(__file__).resolve().parent if "__file__" in globals() else fallback_dir
    for candidate_name in (filename, *fallback_filenames):
        for base in (src_dir, fallback_dir, driver_dir):
            candidate = base / candidate_name
            if candidate.is_file():
                return candidate
    return None


def _safe_link_or_copy(src_file: Path, dst_file: Path) -> None:
    """Safely exposes `src_file` at `dst_file`, cleaning up any dangling symlink at `dst_file` first."""
    if not src_file.is_file():
        return
    if dst_file.is_symlink() and not dst_file.exists():
        dst_file.unlink(missing_ok=True)
    if not dst_file.exists():
        try:
            dst_file.symlink_to(src_file.resolve())
        except OSError:
            shutil.copy2(src_file, dst_file)


def link_cached_datasets(work_dir: Path, data_dir: Path) -> None:
    """Bidirectionally exposes cached datasets between /data/ and work_dir and links DESI DR2 filename aliases."""
    if data_dir.is_dir() and data_dir.resolve() != work_dir.resolve():
        for cache_name in CACHED_DATASET_FILES:
            _safe_link_or_copy(data_dir / cache_name, work_dir / cache_name)
            _safe_link_or_copy(work_dir / cache_name, data_dir / cache_name)

    for short_name, full_name in DATASET_ALIAS_PAIRS:
        for base_dir in (work_dir, data_dir):
            if base_dir.is_dir():
                _safe_link_or_copy(base_dir / full_name, base_dir / short_name)
                _safe_link_or_copy(base_dir / short_name, base_dir / full_name)
        if data_dir.is_dir() and data_dir.resolve() != work_dir.resolve():
            _safe_link_or_copy(data_dir / full_name, work_dir / short_name)
            _safe_link_or_copy(data_dir / short_name, work_dir / full_name)
            _safe_link_or_copy(work_dir / full_name, data_dir / short_name)
            _safe_link_or_copy(work_dir / short_name, data_dir / full_name)


def bootstrap_upstream_datasets(
    src_dir: Path,
    work_dir: Path,
    data_dir: Path,
    timeout_s: int = 300,
) -> None:
    """
    If Pantheon+SH0ES_STAT+SYS.cov (or .cov.npy) or DESI DR2 GCcomb_cov.txt is missing locally,
    run `ved_auto_download_and_verify.py --download-only` once upfront so all Pantheon+ and DESI
    modules share the validated covariance matrices.
    """
    equiv_groups: Tuple[Tuple[str, ...], ...] = (
        ("Pantheon+SH0ES.dat",),
        ("Pantheon+SH0ES_STAT+SYS.cov", "Pantheon+SH0ES_STAT+SYS.cov.npy"),
        ("GCcomb_mean.txt", "desi_gaussian_bao_ALL_GCcomb_mean.txt"),
        ("GCcomb_cov.txt", "desi_gaussian_bao_ALL_GCcomb_cov.txt"),
    )
    missing = [
        grp[0] for grp in equiv_groups
        if not any((work_dir / fn).is_file() or (data_dir / fn).is_file() for fn in grp)
    ]
    if not missing:
        return

    s25_path = resolve_script_path(src_dir, work_dir, "ved_auto_download_and_verify.py")
    if s25_path is None:
        return

    target_dir = data_dir if data_dir.is_dir() else work_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[BOOTSTRAP] Fetching missing upstream covariance files ({', '.join(missing)}) via {s25_path.name}...")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        subprocess.run(
            [sys.executable, "-B", str(s25_path.resolve()), "--download-only", "--data-dir", str(target_dir)],
            cwd=str(work_dir),
            env=env,
            timeout=timeout_s,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f"[BOOTSTRAP WARN] Auto-download bootstrap did not complete ({exc}); continuing with local files.")


def parse_id_selection(ids_spec: str) -> Set[int]:
    """Parses '--ids 1,5-8,25' into a set of integer script indices."""
    selected: Set[int] = set()
    if not ids_spec.strip():
        return selected
    for token in ids_spec.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            if "-" in token:
                lo_s, hi_s = token.split("-", 1)
                lo, hi = sorted((int(lo_s), int(hi_s)))
                selected.update(range(lo, hi + 1))
            else:
                selected.add(int(token))
        except ValueError as exc:
            raise SystemExit(f"Invalid --ids token '{token}': expected integers or ranges like '1,5-8,25'.") from exc
    return selected


def run_single_audit(
    spec: AuditSpec,
    script_path: Optional[Path],
    work_dir: Path,
    log_dir: Path,
    skip_mcmc: bool,
    skip_boltzmann: bool,
    timeout_override: Optional[int],
    strict_mode: bool,
    extra_args: Tuple[str, ...] = (),
    pattern_override: Optional[Tuple[str, Tuple[str, ...]]] = None,
    skip_benchmark_patterns: bool = False,
) -> AuditResult:
    log_path = log_dir / f"{spec.index:02d}_{Path(spec.filename).stem}.log"

    if script_path is None:
        return AuditResult(
            spec.index, spec.category, spec.filename, spec.manuscript_ref,
            "MISSING", 0.0, None, False, "-",
            "Script file not found in /src/ or working directory", "",
        )

    display_name = script_path.name

    if skip_mcmc and spec.is_heavy_mcmc:
        return AuditResult(
            spec.index, spec.category, display_name, spec.manuscript_ref,
            "SKIP", 0.0, None, False, "-",
            "Skipped via --skip-mcmc (10,000-step emcee chain)", "",
        )

    if skip_boltzmann and spec.is_heavy_boltzmann:
        return AuditResult(
            spec.index, spec.category, display_name, spec.manuscript_ref,
            "SKIP", 0.0, None, False, "-",
            "Skipped via --skip-boltzmann (4-stage linear Boltzmann hierarchy)", "",
        )

    fatal_err, pre_warnings = preflight_inspect(script_path)
    if fatal_err is not None:
        log_path.write_text(f"PRE-FLIGHT SYNTAX FAILURE:\n{fatal_err}\n", encoding="utf-8")
        return AuditResult(
            spec.index, spec.category, display_name, spec.manuscript_ref,
            "FAIL", 0.0, -1, False, "-", fatal_err, str(log_path),
        )

    # Snapshot pre-run (mtime_ns, sha256) of candidate output assets (backdating existing files by 3s
    # so fresh deterministic overwrites advance st_mtime_ns even on 1s/2s-granularity filesystems).
    pre_asset_state: Dict[Path, Tuple[int, str]] = {}
    for asset_spec in spec.expected_assets:
        for alt_name in asset_spec.split("|"):
            for candidate in (work_dir / alt_name, script_path.parent / alt_name):
                if candidate.is_file() and candidate not in pre_asset_state:
                    st_pre = candidate.stat()
                    back_ns = st_pre.st_mtime_ns - 3_000_000_000
                    try:
                        os.utime(candidate, ns=(st_pre.st_atime_ns, back_ns))
                        recorded_ns = candidate.stat().st_mtime_ns
                    except OSError:
                        recorded_ns = st_pre.st_mtime_ns
                    pre_asset_state[candidate] = (recorded_ns, _file_sha256(candidate))

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    timeout_s = timeout_override if timeout_override is not None else spec.default_timeout_s
    t_start = time.perf_counter()

    try:
        proc = subprocess.run(
            [sys.executable, "-B", str(script_path.resolve()), *extra_args],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        elapsed = time.perf_counter() - t_start
        stdout_text = _decode_stream(proc.stdout)
        stderr_text = _decode_stream(proc.stderr)
        combined_out = stdout_text + ("\n--- STDERR ---\n" + stderr_text if stderr_text else "")
        log_path.write_text(combined_out, encoding="utf-8")
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - t_start
        partial_out = _decode_stream(exc.stdout)
        partial_err = _decode_stream(exc.stderr)
        log_path.write_text(
            f"TIMEOUT AFTER {timeout_s}s\n{partial_out}"
            + (f"\n--- STDERR ---\n{partial_err}" if partial_err else ""),
            encoding="utf-8",
        )
        return AuditResult(
            spec.index, spec.category, display_name, spec.manuscript_ref,
            "FAIL", elapsed, None, False, "-",
            f"Timed out after {timeout_s}s", str(log_path),
        )

    notes_list: List[str] = list(pre_warnings)

    # 1. Check exit status, numerical overflows/RuntimeWarnings, runtime legacy outputs & explicit FAIL banners
    has_nan_inf = _has_numerical_nan_or_inf(stdout_text)
    has_runtime_num_warn = bool(RUNTIME_NUMERIC_WARN_RE.search(stderr_text))
    has_explicit_fail = bool(EXPLICIT_FAIL_OUT_RE.search(combined_out))
    if has_nan_inf:
        notes_list.append("NaN/Inf numerical overflow detected in stdout")
    if has_runtime_num_warn:
        notes_list.append("NumPy/SciPy numerical RuntimeWarning (NaN/div-zero/overflow) in stderr")
    if has_explicit_fail and proc.returncode == 0:
        notes_list.append("Explicit [ FAIL ] verdict detected in output")

    for pat, msg in LEGACY_PATTERNS:
        if re.search(pat, stdout_text):
            warn_msg = f"Legacy runtime output detected: {msg}"
            if warn_msg not in notes_list:
                notes_list.append(warn_msg)

    # 2. Check primary benchmark_regex AND all required_patterns
    if skip_benchmark_patterns:
        bench_ok = True
    else:
        if pattern_override is not None:
            bench_re, req_pats = pattern_override
        else:
            bench_re, req_pats = spec.benchmark_regex, spec.required_patterns
        all_patterns = (bench_re,) + tuple(req_pats)
        missing_patterns = [p for p in all_patterns if not re.search(p, stdout_text)]
        bench_ok = len(missing_patterns) == 0
        if not bench_ok and proc.returncode == 0:
            notes_list.append(f"Unmatched benchmark pattern(s): {', '.join(missing_patterns)}")

    # 3. Check freshly written expected figure assets (supports '|' alternative asset names)
    if not spec.expected_assets:
        assets_str = "n/a"
    else:
        fresh_count = 0
        missing_assets: List[str] = []
        for asset_spec in spec.expected_assets:
            found_asset = False
            for alt_name in asset_spec.split("|"):
                for candidate in (work_dir / alt_name, script_path.parent / alt_name):
                    if candidate.is_file() and candidate.stat().st_size > 0:
                        prev_state = pre_asset_state.get(candidate)
                        if prev_state is None:
                            found_asset = True
                            break
                        prev_ns, prev_hash = prev_state
                        cur_ns = candidate.stat().st_mtime_ns
                        if cur_ns > prev_ns or _file_sha256(candidate) != prev_hash:
                            found_asset = True
                            break
                if found_asset:
                    break
            if found_asset:
                fresh_count += 1
            else:
                missing_assets.append(asset_spec.split("|")[0])
        assets_str = f"{fresh_count}/{len(spec.expected_assets)}"
        if fresh_count < len(spec.expected_assets):
            notes_list.append(f"Missing or stale figure asset(s): {', '.join(missing_assets)}")

    # 4. Classify final verdict (unmatched physics benchmarks & numerical RuntimeWarnings fail by default)
    if proc.returncode != 0 or has_nan_inf or has_runtime_num_warn or has_explicit_fail or (not bench_ok):
        if proc.returncode != 0:
            err_tail = (stderr_text or stdout_text).strip().splitlines()
            last_line = err_tail[-1][:90] if err_tail else f"Exit code {proc.returncode}"
            notes_list.insert(0, f"Exit {proc.returncode}: {last_line}")
        status = "FAIL"
    elif notes_list:
        status = "FAIL" if strict_mode else "WARN"
    else:
        status = "PASS"

    if notes_list:
        summary_note = "; ".join(notes_list)
    elif skip_benchmark_patterns:
        summary_note = f"Offline --self-test passed internal assertions ({MANUSCRIPT_VERSION})"
    else:
        summary_note = f"Verified against consolidated VED {MANUSCRIPT_VERSION} ({MANUSCRIPT_TEX_REF})"

    return AuditResult(
        spec.index, spec.category, display_name, spec.manuscript_ref,
        status, elapsed, proc.returncode, bench_ok, assets_str,
        summary_note, str(log_path),
    )


# =============================================================================
# CONSOLIDATED REPORTING (TERMINAL, MARKDOWN & JSON)
# =============================================================================
def write_markdown_report(results: List[AuditResult], report_path: Path, total_s: float) -> None:
    counts = {k: sum(1 for r in results if r.status == k) for k in ("PASS", "WARN", "FAIL", "SKIP", "MISSING")}
    lines = [
        f"# Vacuum Elastodynamics ({MANUSCRIPT_VERSION}) — Automated {SUITE_SCRIPT_COUNT}-Script Verification Report",
        "",
        f"* **Reference Manuscript:** `{MANUSCRIPT_TEX_REF}`",
        f"* **Generated:** {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"* **Total Wall Time:** `{total_s:.2f} s`",
        f"* **Summary:** `PASS = {counts['PASS']}` | `WARN = {counts['WARN']}` | "
        f"`FAIL = {counts['FAIL']}` | `SKIP = {counts['SKIP']}` | `MISSING = {counts['MISSING']}`",
        "",
        "| # | Category | Script | Manuscript Ref | Status | Time (s) | Assets | Audit Notes |",
        "|---:|:---|:---|:---|:---:|---:|:---:|:---|",
    ]
    for r in results:
        safe_notes = re.sub(r"[\r\n]+", " ", r.notes).replace("|", "/")
        lines.append(
            f"| {r.index:02d} | {r.category} | `{r.filename}` | {r.manuscript_ref} | "
            f"**{r.status}** | {r.elapsed_s:.2f} | {r.assets_verified} | {safe_notes} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Run all {SUITE_SCRIPT_COUNT} Vacuum Elastodynamics validation scripts and emit a pass/fail audit report."
    )
    parser.add_argument("--src-dir", default="src", help=f"Directory containing the {SUITE_SCRIPT_COUNT} Python scripts (default: src)")
    parser.add_argument("--data-dir", default="data", help="Cached datasets directory (default: data)")
    parser.add_argument("--work-dir", default=".", help="Working directory for execution & figure outputs (default: .)")
    parser.add_argument("--log-dir", default="audit_logs", help="Directory for per-script stdout/stderr logs")
    parser.add_argument("--skip-mcmc", action="store_true", help="Skip long 10,000-step emcee MCMC run (#24)")
    parser.add_argument("--skip-boltzmann", action="store_true", help="Skip 4-stage linear Boltzmann run (#26)")
    parser.add_argument("--no-auto-download", action="store_true", help="Disable pre-suite auto-download of missing .cov matrices")
    parser.add_argument(
        "--offline-self-test",
        action="store_true",
        help="Forward '--self-test' to Pantheon+/MCMC modules (#3, #4, #16, #24) and disable network auto-download",
    )
    parser.add_argument(
        "--s25-mode", "--s26-mode",
        dest="s25_mode",
        choices=("all", "eq105", "eq134", "convex", "table5", "prerec"),
        default="all",
        help="Sub-mode passed to Script #25 ved_auto_download_and_verify.py (default: all; --s26-mode accepted as alias)",
    )
    parser.add_argument("--filter", default="", help="Run only scripts whose filename matches substring/regex")
    parser.add_argument("--ids", default="", help="Run only selected script numbers/ranges (e.g., '5,6,24-28')")
    parser.add_argument("--timeout", type=int, default=None, help="Override per-script timeout in seconds")
    parser.add_argument("--strict", action="store_true", help="Treat WARN or MISSING scripts as hard failures")
    parser.add_argument("--md-report", default="audit_verification_report.md", help="Output Markdown report path")
    parser.add_argument("--json-report", default="audit_verification_report.json", help="Output JSON report path")
    # parse_known_args safely ignores Jupyter / Google Colab '-f kernel-xxxx.json' arguments
    args, _ = parser.parse_known_args(argv)

    work_dir = Path(args.work_dir).resolve()
    src_dir = Path(args.src_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    log_dir = Path(args.log_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    selected_ids = parse_id_selection(args.ids)
    selected_specs = [
        s for s in AUDIT_CATALOG
        if (not selected_ids or s.index in selected_ids)
        and (
            not args.filter
            or re.search(args.filter, s.filename, re.IGNORECASE)
            or any(re.search(args.filter, fb, re.IGNORECASE) for fb in s.fallback_filenames)
        )
    ]

    needs_upstream_data = any(
        s.uses_upstream_datasets
        and not (args.skip_mcmc and s.is_heavy_mcmc)
        and not (args.skip_boltzmann and s.is_heavy_boltzmann)
        for s in selected_specs
    )
    if needs_upstream_data and (not args.no_auto_download) and (not args.offline_self_test):
        bootstrap_upstream_datasets(src_dir, work_dir, data_dir)
    link_cached_datasets(work_dir, data_dir)

    print("=" * 135)
    print(
        f"   VACUUM ELASTODYNAMICS (VED_V2 {MANUSCRIPT_VERSION}): "
        f"MASTER {SUITE_SCRIPT_COUNT}-SCRIPT VERIFICATION & VALIDATION RUNNER"
    )
    print(f"   Reference: {MANUSCRIPT_TEX_REF}  |  Source Dir: {src_dir}  |  Work Dir: {work_dir}  |  MPLBACKEND=Agg")
    print("=" * 135)

    suite_t0 = time.perf_counter()
    results: List[AuditResult] = []
    current_cat = ""

    for spec in selected_specs:
        if spec.category != current_cat:
            current_cat = spec.category
            print(f"\n[{current_cat.upper()}]")
            print("-" * 135)
            print(f"{'#':>2} | {'Script Filename':<48} | {'Status':<7} | {'Time':>7} | {'Asset':<5} | {'Verification Notes'}")
            print("-" * 135)

        script_path = resolve_script_path(src_dir, work_dir, spec.filename, spec.fallback_filenames)
        extra_list: List[str] = []
        pat_override: Optional[Tuple[str, Tuple[str, ...]]] = None
        skip_bench = False

        if spec.is_auto_download_verifier:
            extra_list.extend(["--mode", args.s25_mode])
            pat_override = s25_patterns_for_mode(args.s25_mode)
            if args.no_auto_download or args.offline_self_test:
                extra_list.append("--no-download")
            if data_dir.is_dir():
                extra_list.extend(["--data-dir", str(data_dir)])
        elif args.offline_self_test and spec.supports_offline_self_test:
            extra_list.append("--self-test")
            skip_bench = True

        res = run_single_audit(
            spec=spec,
            script_path=script_path,
            work_dir=work_dir,
            log_dir=log_dir,
            skip_mcmc=args.skip_mcmc,
            skip_boltzmann=args.skip_boltzmann,
            timeout_override=args.timeout,
            strict_mode=args.strict,
            extra_args=tuple(extra_list),
            pattern_override=pat_override,
            skip_benchmark_patterns=skip_bench,
        )
        if spec.is_auto_download_verifier:
            link_cached_datasets(work_dir, data_dir)
        results.append(res)
        note_short = res.notes if len(res.notes) <= 55 else res.notes[:52] + "..."
        print(
            f"{res.index:02d} | {res.filename:<48} | {res.status:<7} | "
            f"{res.elapsed_s:6.2f}s | {res.assets_verified:<5} | {note_short}"
        )

    total_elapsed = time.perf_counter() - suite_t0
    counts = {k: sum(1 for r in results if r.status == k) for k in ("PASS", "WARN", "FAIL", "SKIP", "MISSING")}

    md_path = Path(args.md_report)
    if not md_path.is_absolute():
        md_path = work_dir / md_path
    json_path = Path(args.json_report)
    if not json_path.is_absolute():
        json_path = work_dir / json_path

    write_markdown_report(results, md_path, total_elapsed)
    json_path.write_text(
        json.dumps(
            {
                "manuscript_version": MANUSCRIPT_VERSION,
                "manuscript_tex": MANUSCRIPT_TEX_REF,
                "suite_script_count": SUITE_SCRIPT_COUNT,
                "generated_at": dt.datetime.now().isoformat(),
                "total_elapsed_s": round(total_elapsed, 3),
                "counts": counts,
                "results": [asdict(r) for r in results],
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 135)
    print(
        f"CONSOLIDATED VERDICT ({len(results)} Scripts in {total_elapsed:.2f}s):  "
        f"PASS = {counts['PASS']}  |  WARN = {counts['WARN']}  |  FAIL = {counts['FAIL']}  |  "
        f"SKIP = {counts['SKIP']}  |  MISSING = {counts['MISSING']}"
    )
    print(f"Reports Exported: '{md_path.name}', '{json_path.name}', and logs in '{log_dir.name}/'")
    print("=" * 135)

    if counts["FAIL"] > 0:
        return 1
    if args.strict and (counts["WARN"] > 0 or counts["MISSING"] > 0):
        return 1
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" not in sys.modules:
        sys.exit(rc)
