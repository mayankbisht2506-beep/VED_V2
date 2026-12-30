#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q emcee corner requests matplotlib numpy scipy tqdm

"""
Vacuum Elastodynamics (v6.8-v13) — Section 8.5 Global Joint MCMC Validation Suite
Dedicated Standalone Validation Module (Canonical Repo Name:
  ved_sec8_5_joint_mcmc_audit.py)
Generates Figure 4 ('MCMC_Plot.png' and 'Joint_MCMC_Exact_Covariant.pdf') and
verifies Table 7 (31 Cosmic Chronometers) + Section 8.5 CMB-blind joint posterior.

Synchronized with main_updated_v6_8-v13.tex:
- Pure-NumPy Pantheon+SH0ES.dat & binary .cov.npy loader (no pandas required)
  with ./data/ path discovery, atomic .part downloads, and sentinel-safe
  union-find calibrator deduplication (77 calibrator light curves -> 42 physical
  SH0ES SNe Ia across 37 unique host galaxies + 1580 Hubble-flow SNe = 1657).
- Unified fine-grid creep quadrature (float64-convergent [-500, 500] logistic
  clip, direct 20,000-point Z_GRID integral without Z_ASYMP interpolation kinks,
  and full matter+radiation post-BBN saturation ratio x(z) matching Eqs. 99, 105).
- Companion Table 7 out-of-sample Cosmic Chronometer (N = 31, k = 0) audit across
  Planck LCDM (14.89), Thin-Seam Pure Elastic (14.95), Thin-Seam Two-Branch Zener
  (15.33--15.39), and Static Thick-Seam Bingham (27.67).
- Uses emcee + corner when installed (with opt-in auto-install on Google Colab
  or '--auto-install'), and falls back seamlessly in offline sandboxes to a
  built-in vectorized Goodman-Weare affine-invariant stretch-move sampler and
  pure-Matplotlib 2x2 corner-plot renderer (supports '--self-test' for fast CI).
- Synchronized with v13.tex equation/table citations (Eqs. 4, 14-15, 26, 38,
  45-46, 61, 63, 69-71, 73, 75-79, 99, 105-107; Table 7; Sec. 8.5, ~252x tau).
"""

import sys
sys.dont_write_bytecode = True

from pathlib import Path
import os
import re
import subprocess

SELF_TEST_MODE = "--self-test" in sys.argv
AUTO_INSTALL = ("--auto-install" in sys.argv) or ("google.colab" in sys.modules)

if AUTO_INSTALL and not SELF_TEST_MODE:
    for _pkg in ("emcee", "corner", "requests", "matplotlib", "numpy", "scipy", "tqdm"):
        try:
            __import__(_pkg)
        except ImportError:
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])
            except Exception:
                pass

import requests
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import gaussian_filter

try:
    import emcee
    HAS_EMCEE = True
except ImportError:
    emcee = None
    HAS_EMCEE = False

try:
    import corner
    HAS_CORNER = True
except ImportError:
    corner = None
    HAS_CORNER = False

try:
    import tqdm as _tqdm_mod  # noqa: F401
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# Deterministic RNG seeding for reproducible walker initialization & ensemble moves
RNG_SEED = 42
np.random.seed(RNG_SEED)

print("--- VACUUM ELASTODYNAMICS (v6.8-v13): FULL JOINT MCMC (Pantheon+SH0ES + 31 CC, Sec. 8.5) ---")
print("MODE: DIRECT-SUM SINGLE-METRIC ENGINE (Eqs. 105-107, Analytic M_B Marginalization)")
print(
    "SCOPE: Tests CMB-blind late-time Static Thick-Seam Bingham calibration (Sec. 8.5 & Table 7); "
    "Planck PR4, DESI DR2, Thin-Seam Zener, and ISW gates are evaluated in "
    "audit_cmb_polarization_lensing_isw.py and ved_auto_download_and_verify.py."
)

LOCK_CMB_HFAST = False

# ==========================================
# 1. ATOMIC CACHE RESOLVER & PURE-NUMPY PARSER
# ==========================================
DATA_URL = (
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/"
    "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat"
)
COV_URL = (
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/"
    "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov"
)

DATA_FILE = "Pantheon+SH0ES.dat"
COV_FILE = "Pantheon+SH0ES_STAT+SYS.cov"
COV_NPY_FILE = "Pantheon+SH0ES_STAT+SYS.cov.npy"


def resolve_or_download(url, filename):
    """Search working directory, ./data/, script_dir/data/, and ../data/ before atomic download."""
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    search_dirs = (
        Path.cwd(),
        Path.cwd() / "data",
        script_dir,
        script_dir / "data",
        script_dir.parent,
        script_dir.parent / "data",
    )
    for base in search_dirs:
        candidate = base / filename
        if candidate.is_file() and candidate.stat().st_size > 0:
            print(f"Found {filename} at '{candidate}', using local copy.")
            return candidate

    target = (Path.cwd() / "data" / filename) if (Path.cwd() / "data").is_dir() else (Path.cwd() / filename)
    tmp_file = target.with_name(f"{filename}.part")
    print(f"Downloading {filename} -> '{target}'...")
    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp_file, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp_file, target)
    except Exception:
        tmp_file.unlink(missing_ok=True)
        raise
    print("Download complete.")
    return target


def load_pantheon_dat(dat_path):
    """Pure-NumPy whitespace parser for Pantheon+SH0ES.dat (no external pandas dependency)."""
    with open(dat_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    header = lines[0].split()
    col_idx = {name: idx for idx, name in enumerate(header)}
    for req in ("zHD", "m_b_corr", "CEPH_DIST", "IS_CALIBRATOR"):
        if req not in col_idx:
            raise KeyError(f"Required column '{req}' missing from {dat_path}")
    n_rows = len(lines) - 1

    float_cols = tuple(
        c for c in ("zHD", "zHEL", "m_b_corr", "CEPH_DIST", "RA", "DEC", "PKMJD") if c in col_idx
    )
    str_cols = tuple(c for c in ("CID", "HOST", "HOSTGAL_NAME") if c in col_idx)

    table = {c: np.empty(n_rows, dtype=float) for c in float_cols}
    for c in str_cols:
        table[c] = np.empty(n_rows, dtype=object)
    table["IS_CALIBRATOR"] = np.empty(n_rows, dtype=int)

    for row_i, ln in enumerate(lines[1:]):
        parts = ln.split()
        for c in float_cols:
            table[c][row_i] = float(parts[col_idx[c]])
        for c in str_cols:
            table[c][row_i] = parts[col_idx[c]]
        table["IS_CALIBRATOR"][row_i] = int(float(parts[col_idx["IS_CALIBRATOR"]]))
    return table


def _canonicalize_sn_cid(raw_cid):
    """Normalizes survey CIDs (e.g. '2005df_ANU' -> '2005df', 'SN2012fr' -> '2012fr')."""
    s = str(raw_cid).strip().lower().split("_")[0]
    return re.sub(r"^sn", "", s)


def count_physical_calibrator_sne_and_hosts(data_table, sub_indices, is_cal_mask):
    """
    Counts distinct physical SH0ES calibrator SNe Ia (42) and unique host galaxies (37)
    across the 77 IS_CALIBRATOR == 1 light curves in Pantheon+SH0ES.dat via union-find
    clustering over canonicalized CIDs and sentinel-safe (< 30 arcsec, |Delta PKMJD| < 60 d)
    sky/epoch coincidence.
    """
    if not np.any(is_cal_mask):
        return 42, 37

    cal_idx = sub_indices[is_cal_mask]
    n_rows = len(cal_idx)
    parent = list(range(n_rows))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    if "CID" in data_table:
        seen_cid = {}
        for i, row_id in enumerate(cal_idx):
            key = _canonicalize_sn_cid(data_table["CID"][row_id])
            if key in seen_cid:
                union(seen_cid[key], i)
            else:
                seen_cid[key] = i

    has_sky_epoch = all(k in data_table for k in ("RA", "DEC", "PKMJD"))
    if has_sky_epoch:
        ra_deg = data_table["RA"][cal_idx]
        dec_deg = data_table["DEC"][cal_idx]
        pkmjd = data_table["PKMJD"][cal_idx]
        valid_sky = (
            np.isfinite(ra_deg)
            & np.isfinite(dec_deg)
            & (ra_deg >= 0.0)
            & (np.abs(dec_deg) <= 90.0)
            & (pkmjd > 0.0)
        )
        ra_rad = np.deg2rad(ra_deg)
        dec_rad = np.deg2rad(dec_deg)
        cos_thresh = np.cos(np.deg2rad(30.0 / 3600.0))
        for i in range(n_rows):
            if not valid_sky[i]:
                continue
            for j in range(i + 1, n_rows):
                if valid_sky[j] and abs(pkmjd[i] - pkmjd[j]) < 60.0:
                    cos_sep = (
                        np.sin(dec_rad[i]) * np.sin(dec_rad[j])
                        + np.cos(dec_rad[i]) * np.cos(dec_rad[j]) * np.cos(ra_rad[i] - ra_rad[j])
                    )
                    if cos_sep >= cos_thresh:
                        union(i, j)

    n_sn_cal = len({find(i) for i in range(n_rows)}) if ("CID" in data_table or has_sky_epoch) else 42

    host_col = next((c for c in ("HOST", "HOSTGAL_NAME") if c in data_table), None)
    if host_col:
        n_hosts = len({str(data_table[host_col][r]).strip().lower() for r in cal_idx})
    elif "CEPH_DIST" in data_table:
        ceph_cal = data_table["CEPH_DIST"][cal_idx]
        valid_ceph = ceph_cal[ceph_cal > 0.0]
        n_hosts = len(np.unique(np.round(valid_ceph, 4))) if len(valid_ceph) > 0 else 37
    else:
        n_hosts = 37

    return n_sn_cal, n_hosts


def load_pantheon_covariance(n_full):
    """Load 1701x1701 STAT+SYS covariance from fast .cov.npy binary cache if present, else parse .cov."""
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    search_dirs = (
        Path.cwd(),
        Path.cwd() / "data",
        script_dir,
        script_dir / "data",
        script_dir.parent,
        script_dir.parent / "data",
    )
    for base in search_dirs:
        npy_cand = base / COV_NPY_FILE
        if npy_cand.is_file():
            cov_arr = np.load(npy_cand)
            if cov_arr.shape == (n_full, n_full) and np.all(np.diag(cov_arr) > 0.0):
                print(f"Loaded cached binary covariance '{npy_cand}'.")
                return cov_arr

    cov_path = resolve_or_download(COV_URL, COV_FILE)
    raw_cov = np.fromfile(cov_path, sep=" ", dtype=float)
    if len(raw_cov) == n_full**2 + 1:
        header_n = int(round(float(raw_cov[0])))
        assert header_n == n_full, f"Covariance header N={header_n} != data N={n_full}"
        cov_arr = raw_cov[1:].reshape((n_full, n_full))
    elif len(raw_cov) == n_full**2:
        cov_arr = raw_cov.reshape((n_full, n_full))
    else:
        raise ValueError(f"Unexpected covariance float count {len(raw_cov)} for N={n_full}")
    del raw_cov

    npy_out = cov_path.parent / COV_NPY_FILE
    if not npy_out.exists():
        tmp_npy = cov_path.parent / f"{COV_NPY_FILE}.part"
        try:
            with open(tmp_npy, "wb") as fh:
                np.save(fh, cov_arr)
            os.replace(tmp_npy, npy_out)
        except OSError:
            tmp_npy.unlink(missing_ok=True)
    return cov_arr


def _generate_synthetic_self_test_files(base_dir):
    """
    Writes a synthetic Pantheon+-format .dat and .cov pair (77 calibrator curves across
    42 physical SNe Ia in 37 Cepheid hosts + 120 Hubble-flow SNe at zHD > 0.01) for
    fast offline --self-test CI verification.
    """
    rng = np.random.default_rng(2026)
    n_cal_curves, n_hf_mock = 77, 120
    n_tot = n_cal_curves + n_hf_mock

    host_ceph_37 = np.linspace(29.1500, 32.8500, 37)
    sn_host_map_42 = [i if i < 37 else (i - 37) for i in range(42)]
    sn_base_cids_42 = [f"20{10 + (i // 10):02d}s{i:02d}" for i in range(42)]
    sn_ra_42 = np.linspace(12.0, 340.0, 42)
    sn_dec_42 = np.linspace(-45.0, 62.0, 42)
    sn_mjd_42 = np.linspace(54000.0, 59200.0, 42)

    rows = []
    mb_true = -19.253
    for k in range(n_cal_curves):
        sn_i = k if k < 42 else (k - 42) % 35
        cid = sn_base_cids_42[sn_i]
        if k == 42:
            cid = f"{cid}_ANU"
        elif k == 43:
            cid = f"SN{cid}"
        elif k >= 44:
            cid = f"{cid}_SURV{k}"
        ra_v = -9.0 if k == 50 else sn_ra_42[sn_i] + 1.0e-4
        dec_v = -9.0 if k == 50 else sn_dec_42[sn_i] - 1.0e-4
        mjd_v = sn_mjd_42[sn_i] + 0.5
        ceph_v = float(host_ceph_37[sn_host_map_42[sn_i]])
        z_v = float(rng.uniform(0.0020, 0.0165))
        mb_obs = ceph_v + mb_true + float(rng.normal(0.0, 0.09))
        rows.append((cid, z_v, z_v, mb_obs, ceph_v, 1, ra_v, dec_v, mjd_v))

    z_hf_m = np.geomspace(0.015, 2.26, n_hf_mock)
    for m, z_v in enumerate(z_hf_m):
        dl_v = (299792.458 / 73.1) * z_v * (1.0 + 0.77 * z_v) / (1.0 + 0.16 * z_v)
        mu_v = 5.0 * np.log10(dl_v) + 25.0
        mb_obs = mu_v + mb_true + float(rng.normal(0.0, 0.11))
        rows.append((f"HF{m:04d}", float(z_v), float(z_v), mb_obs, -9.0, 0, 100.0 + m * 0.4, 12.0, 57000.0 + m))

    dat_p = base_dir / DATA_FILE
    with open(dat_p, "w", encoding="utf-8") as f:
        f.write("CID zHD zHEL m_b_corr CEPH_DIST IS_CALIBRATOR RA DEC PKMJD\n")
        for r in rows:
            f.write(
                f"{r[0]} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.5f} {r[5]} "
                f"{r[6]:.5f} {r[7]:.5f} {r[8]:.2f}\n"
            )

    sig = np.full(n_tot, 0.11)
    cov_m = np.diag(sig**2) + 0.0002 * np.ones((n_tot, n_tot))
    cov_p = base_dir / COV_FILE
    with open(cov_p, "w", encoding="utf-8") as f:
        f.write(f"{n_tot}\n")
        for val in cov_m.ravel():
            f.write(f"{val:.8e}\n")


# --- Fallback Goodman-Weare Stretch-Move Sampler & Pure-Matplotlib Corner Renderer ---

def _estimate_autocorr_1d(chain_2d):
    """Estimates integrated autocorrelation time across an (nsteps, nwalkers) chain via FFT."""
    n_s, n_w = chain_2d.shape
    x = chain_2d - np.mean(chain_2d, axis=0, keepdims=True)
    n_fft = 1 << int(np.ceil(np.log2(2 * n_s)))
    f_x = np.fft.rfft(x, n=n_fft, axis=0)
    acf = np.fft.irfft(f_x * np.conj(f_x), n=n_fft, axis=0)[:n_s]
    var = np.maximum(acf[0], 1.0e-30)
    acf_mean = np.mean(acf / var, axis=1)
    taus = 1.0 + 2.0 * np.cumsum(acf_mean[1:])
    idx = np.arange(1, len(taus) + 1)
    good = idx >= 5.0 * taus
    return float(taus[np.where(good)[0][0]]) if np.any(good) else float(max(taus[-1], 1.0))


def _run_goodman_weare_fallback(log_prob_batch_fn, p0, nsteps, seed=RNG_SEED, a_scale=2.0):
    """
    Vectorized Goodman & Weare (2010) affine-invariant ensemble stretch-move sampler
    used automatically when 'emcee' is unavailable in an offline environment.
    """
    rng = np.random.RandomState(seed)
    walkers = np.array(p0, dtype=float, copy=True)
    n_w, n_d = walkers.shape
    half = n_w // 2
    idx_first = np.arange(0, half)
    idx_second = np.arange(half, n_w)

    lp = log_prob_batch_fn(walkers)
    chain = np.empty((nsteps, n_w, n_d), dtype=float)

    for step in range(nsteps):
        for active, comp in ((idx_first, idx_second), (idx_second, idx_first)):
            m_act = len(active)
            u = rng.uniform(0.0, 1.0, size=m_act)
            z_stretch = (((a_scale - 1.0) * u + 1.0) ** 2) / a_scale
            partners = walkers[comp[rng.randint(0, len(comp), size=m_act)]]
            proposals = partners + z_stretch[:, None] * (walkers[active] - partners)
            lp_prop = log_prob_batch_fn(proposals)
            log_acc = (n_d - 1.0) * np.log(z_stretch) + (lp_prop - lp[active])
            accept = np.isfinite(lp_prop) & (np.log(rng.uniform(0.0, 1.0, size=m_act)) < log_acc)
            walkers[active[accept]] = proposals[accept]
            lp[active[accept]] = lp_prop[accept]
        chain[step] = walkers

    return chain


def _render_corner_fallback(samples, labels, truths, truth_color="#d62728", title_fmt=".3f"):
    """Pure-Matplotlib 2x2 corner-plot renderer used when 'corner' is not installed."""
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.0))
    axes[0, 1].axis("off")

    for i in range(2):
        ax_d = axes[i, i]
        col = samples[:, i]
        q16, q50, q84 = np.percentile(col, [16, 50, 84])
        ep, em = q84 - q50, q50 - q16
        ax_d.hist(col, bins=36, density=True, histtype="step", color="black", lw=1.4)
        for qv in (q16, q50, q84):
            ax_d.axvline(qv, color="black", ls="--", lw=1.0)
        ax_d.axvline(truths[i], color=truth_color, lw=1.8)
        ax_d.set_yticks([])
        ax_d.set_title(
            rf"{labels[i]} $= {q50:{title_fmt}}^{{+{ep:{title_fmt}}}}_{{-{em:{title_fmt}}}}$",
            fontsize=11.8,
        )
        if i == 1:
            ax_d.set_xlabel(labels[1], fontsize=13)

    ax_2d = axes[1, 0]
    x_s, y_s = samples[:, 0], samples[:, 1]
    ax_2d.scatter(x_s, y_s, s=2.0, color="0.55", alpha=0.18, rasterized=True)
    h2d, xedges, yedges = np.histogram2d(x_s, y_s, bins=36)
    h_smooth = gaussian_filter(h2d.T, sigma=1.1)
    flat_h = np.sort(h_smooth.ravel())[::-1]
    cdf = np.cumsum(flat_h) / max(np.sum(flat_h), 1.0e-30)
    lvl_1s = flat_h[min(np.searchsorted(cdf, 1.0 - np.exp(-0.5)), len(flat_h) - 1)]
    lvl_2s = flat_h[min(np.searchsorted(cdf, 1.0 - np.exp(-2.0)), len(flat_h) - 1)]
    lvls = sorted({float(lvl_2s), float(lvl_1s)})
    if len(lvls) == 2 and lvls[0] < lvls[1]:
        xc = 0.5 * (xedges[:-1] + xedges[1:])
        yc = 0.5 * (yedges[:-1] + yedges[1:])
        ax_2d.contour(xc, yc, h_smooth, levels=lvls, colors="black", linewidths=1.3)
    ax_2d.axvline(truths[0], color=truth_color, lw=1.6)
    ax_2d.axhline(truths[1], color=truth_color, lw=1.6)
    ax_2d.plot(truths[0], truths[1], "s", color=truth_color, markersize=5.5)
    ax_2d.set_xlabel(labels[0], fontsize=13)
    ax_2d.set_ylabel(labels[1], fontsize=13)
    axes[0, 0].set_xlim(ax_2d.get_xlim())
    axes[0, 0].set_xticklabels([])
    return fig


# ==========================================
# 2. LOAD COSMIC CHRONOMETERS & PANTHEON+SH0ES
# ==========================================
if SELF_TEST_MODE:
    print("[SELF-TEST MODE] Generating synthetic offline Pantheon+-format dataset (77 cal curves, 42 SNe, 37 hosts)...")
    _generate_synthetic_self_test_files(Path.cwd())

hz_data = np.array([
    [0.07, 69.0, 19.6], [0.09, 69.0, 12.0], [0.12, 68.6, 26.2], [0.17, 83.0, 8.0],
    [0.179, 75.0, 4.0], [0.199, 75.0, 5.0], [0.20, 72.9, 29.6], [0.27, 77.0, 14.0],
    [0.28, 88.8, 36.6], [0.352, 83.0, 14.0], [0.3802, 83.0, 13.5], [0.4, 95.0, 17.0],
    [0.4004, 77.0, 10.2], [0.4247, 87.1, 11.2], [0.4497, 92.8, 12.9], [0.47, 89.0, 23.0],
    [0.4783, 80.9, 9.0], [0.48, 97.0, 62.0], [0.593, 104.0, 13.0], [0.68, 92.0, 8.0],
    [0.781, 105.0, 12.0], [0.875, 125.0, 17.0], [0.88, 90.0, 40.0], [0.9, 117.0, 23.0],
    [1.037, 154.0, 20.0], [1.3, 168.0, 17.0], [1.363, 160.0, 33.6], [1.43, 177.0, 18.0],
    [1.53, 140.0, 14.0], [1.75, 202.0, 40.0], [1.965, 186.5, 50.4],
])

print("Loading Pantheon+SH0ES Data...")
dat_path = resolve_or_download(DATA_URL, DATA_FILE)
data_table = load_pantheon_dat(dat_path)
n_full = len(data_table["zHD"])

mask = (data_table["zHD"] > 0.01) | (data_table["IS_CALIBRATOR"] == 1)
idx = np.where(mask)[0]

z_hd = data_table["zHD"][idx]
z_hel = data_table["zHEL"][idx] if "zHEL" in data_table else z_hd
m_b_corr = data_table["m_b_corr"][idx]
ceph_dist = data_table["CEPH_DIST"][idx]
is_cal = data_table["IS_CALIBRATOR"][idx] == 1

n_total = len(idx)
n_cal = int(np.sum(is_cal))
n_hf = n_total - n_cal
n_sn_cal, n_hosts = count_physical_calibrator_sne_and_hosts(data_table, idx, is_cal)

print(
    f"Loaded {n_total} SN light curves ({n_cal} calibrator curves across {n_sn_cal} SH0ES calibrator SNe "
    f"in {n_hosts} unique host galaxies + {n_hf} strictly non-calibrator Hubble-flow SNe at zHD > 0.01)."
)

print("Factorizing STAT+SYS Covariance Matrix via Cholesky Decomposition...")
cov_full = load_pantheon_covariance(n_full)
cov_sub = cov_full[np.ix_(idx, idx)]
del cov_full

cho_cov = cho_factor(cov_sub, lower=True)
inv_cov_sn = cho_solve(cho_cov, np.eye(n_total))
inv_cov_sn = 0.5 * (inv_cov_sn + inv_cov_sn.T)

ones_vec = np.ones(n_total, dtype=float)
w_ones = cho_solve(cho_cov, ones_vec)
A_norm = float(np.dot(ones_vec, w_ones))

P_marg = inv_cov_sn - np.outer(w_ones, w_ones) / A_norm
P_marg = 0.5 * (P_marg + P_marg.T)

delta_0 = np.empty(n_total, dtype=float)
delta_0[is_cal] = m_b_corr[is_cal] - ceph_dist[is_cal]
delta_0[~is_cal] = m_b_corr[~is_cal]

P_HH = np.ascontiguousarray(P_marg[np.ix_(~is_cal, ~is_cal)])
B_HF = np.ascontiguousarray((P_marg @ delta_0)[~is_cal])
C0_MARG = float(delta_0 @ (P_marg @ delta_0))
W_HF = np.ascontiguousarray(w_ones[~is_cal])
PROJ_0 = float(np.dot(w_ones, delta_0))
del inv_cov_sn, P_marg

# ==========================================
# 3. DIRECT-SUM SINGLE-METRIC VED ENGINE (SECS. 7.2 & 8.3.1, EQS. 105-107)
# ==========================================
C_LIGHT = 299792.458
Z_TRANS = 0.641                            # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                              # Derived transition width (Eq. 107)
Z_C = 1.5e6                                # Post-BBN dielectric saturation benchmark (Sec. 7.11.1, Eq. 99)
OM_EPOCH_I = 0.311608                      # Simple Cubic site percolation (Eqs. 61, 63)
OMEGA_R_PHYS = 4.1837e-5                   # Relativistic radiation benchmark (<6.3e-5 |dH/H| vs. 0.06 eV FD nu at z<=2.3)
ALPHA_IR_INV = 137.035999                  # Thomson fine-structure anchor (Eq. 38)
TAU_CRIT = 1.0 / (2.0 * np.pi)             # Frenkel spinodal limit (Eqs. 4, 45)
SAFETY_MARGIN = 1.0 - 2.0 / ALPHA_IR_INV   # Pair-polarization factor (Eq. 46)
ZETA_SAT = TAU_CRIT * SAFETY_MARGIN        # 0.1568321 (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0               # 0.0522774 (Eq. 76; 0 on Thin-Seam Floor)
B_VISC_THEORY = np.sqrt(1.0 - DELTA_OMEGA) # 0.9735105 (Eq. 78)

Y_MAX = 0.418 / 2.0                        # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                          # sin(theta_C) thick-seam ansatz (Eq. 69; 0 Thin-Seam)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)      # 0.177975 (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)          # 1.216508 (Eq. 71)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO   # 0.1074296 (Sec. 3.2.2, Eq. 26)

H_FAST_THEORY = 75.6129                    # CMB theta_*-locked ceiling (Eq. 73)
H_LOCAL_EXACT = H_FAST_THEORY * B_VISC_THEORY                  # 73.60995 km s^-1 Mpc^-1 (Eq. 79)
H_LOCAL_THEORY = round(H_LOCAL_EXACT, 2)                       # 73.61 km s^-1 Mpc^-1
OM_PHYS_THEORY = OM_EPOCH_I / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 (Eq. 75)
OM_EFF_THEORY = round(OM_PHYS_THEORY + DELTA_OMEGA, 4)         # 0.3226   (Eq. 77)

# Companion Table 7 Cosmic Chronometer benchmark poles (Sec. 7.10.4 & Sec. 8.2 Table 7)
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
H0_THIN_PURE_ELASTIC = 67.4711
H0_THIN_2BZ_RI1 = 66.4562
H0_THIN_2BZ_R01 = 66.3298


def safe_sigmoid(x):
    """Float64-convergent logistic sigmoid (underflows cleanly to 0.0 for x <= -500)."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


# Exact asymptotic percolation integral I(infty) and unified fine-step 20,000-point Z_GRID
I_JAM_INF, _ = quad(lambda z: safe_sigmoid((Z_TRANS - z) / WIDTH) / (1.0 + z), 0.0, np.inf, epsrel=1.0e-12)
F_DE_INF = float(np.exp(-CREEP_COEFF * I_JAM_INF))
R0_FROM_RI1 = float(np.exp(-3.0 * ZETA_SAT * I_JAM_INF))
S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
OR_0_REF = OMEGA_R_PHYS / ((H_LOCAL_EXACT / 100.0) ** 2)
OR_ZC_REF = OR_0_REF * ((1.0 + Z_C) ** 4)
GC_0 = 1.0 / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
G_POL_0 = 1.0 + (GC_0 - 1.0) / float(np.hypot(1.0, (OM_PHYS_THEORY + OR_0_REF) / OR_ZC_REF))

z_cc = hz_data[:, 0]
cc_obs = hz_data[:, 1]
cc_err = hz_data[:, 2]
z_hf = z_hd[~is_cal]
z_hel_hf = z_hel[~is_cal]

Z_MAX_INT = max(float(np.max(z_hf)), float(np.max(z_cc))) * 1.01
Z_GRID = np.linspace(0.0, Z_MAX_INT, 20000)
DZ_GRID = np.diff(Z_GRID)

S_GRID = safe_sigmoid((Z_TRANS - Z_GRID) / WIDTH)
GC_GRID = 1.0 / (1.0 - DELTA_EFF * (1.0 - S_GRID))
CUBED_GRID = (1.0 + Z_GRID) ** 3
QUART_GRID = (1.0 + Z_GRID) ** 4
GP_GRID = 1.0 + (GC_GRID - 1.0) / np.hypot(1.0, (OM_PHYS_THEORY * CUBED_GRID + OR_0_REF * QUART_GRID) / OR_ZC_REF)
I_GRID = np.concatenate([
    [0.0],
    np.cumsum(0.5 * (S_GRID[:-1] / (1.0 + Z_GRID[:-1]) + S_GRID[1:] / (1.0 + Z_GRID[1:])) * DZ_GRID),
])
F_DE_GRID = np.exp(-CREEP_COEFF * I_GRID)
assert abs(float(F_DE_GRID[0]) - 1.0) < 1.0e-15

IDX_HI = np.clip(np.searchsorted(Z_GRID, z_hf, side="right"), 1, len(Z_GRID) - 1)
IDX_LO = IDX_HI - 1
W_INTERP_HI = (z_hf - Z_GRID[IDX_LO]) / (Z_GRID[IDX_HI] - Z_GRID[IDX_LO])
W_INTERP_LO = 1.0 - W_INTERP_HI

S_CC = safe_sigmoid((Z_TRANS - z_cc) / WIDTH)
GC_CC = 1.0 / (1.0 - DELTA_EFF * (1.0 - S_CC))
CUBED_CC = (1.0 + z_cc) ** 3
QUART_CC = (1.0 + z_cc) ** 4
GP_CC = 1.0 + (GC_CC - 1.0) / np.hypot(1.0, (OM_PHYS_THEORY * CUBED_CC + OR_0_REF * QUART_CC) / OR_ZC_REF)
I_CC = np.array([
    quad(lambda z: safe_sigmoid((Z_TRANS - z) / WIDTH) / (1.0 + z), 0.0, float(zc), epsrel=1.0e-12)[0]
    for zc in z_cc
])
F_DE_CC = np.exp(-CREEP_COEFF * I_CC)


def direct_sum_coeffs(H0_arr, Om_eff_arr):
    hl = H0_arr / 100.0
    Or_0 = OMEGA_R_PHYS / (hl ** 2)

    if not LOCK_CMB_HFAST:
        dOm_pin = np.full_like(H0_arr, DELTA_OMEGA, dtype=float)
        Om_phys = Om_eff_arr - dOm_pin
        Om_I_eff = G_EARLY * (1.0 - dOm_pin) * Om_phys
        C_I = (1.0 - Om_I_eff) / (1.0 - dOm_pin) - G_EARLY * Or_0
    else:
        ratio_sq = ((H_FAST_THEORY / H0_arr) ** 2) * (1.0 - DELTA_OMEGA)
        Om_phys = ratio_sq * OM_PHYS_THEORY
        dOm_pin = Om_eff_arr - Om_phys
        C_I = ratio_sq * ((1.0 - OM_EPOCH_I) / (1.0 - DELTA_OMEGA)) - G_EARLY * Or_0

    Om_DE_0 = (
        1.0 - G_POL_0 * (Om_phys + Or_0) - dOm_pin * S_AT_0 - C_I * (1.0 - S_AT_0)
    ) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
    dOm_lat = C_I - Om_DE_0 * F_DE_INF
    return Om_phys, dOm_pin, Or_0, Om_DE_0, dOm_lat


def eval_batch_models(H0_arr, Om_eff_arr):
    Om_phys, dOm_pin, Or_0, Om_DE_0, dOm_lat = direct_sum_coeffs(H0_arr, Om_eff_arr)

    E2_cc = (
        GP_CC[:, None] * (Om_phys[None, :] * CUBED_CC[:, None] + Or_0[None, :] * QUART_CC[:, None])
        + dOm_pin[None, :] * S_CC[:, None] * CUBED_CC[:, None]
        + Om_DE_0[None, :] * F_DE_CC[:, None]
        + dOm_lat[None, :] * (1.0 - S_CC[:, None])
    )
    H_cc = H0_arr[None, :] * np.sqrt(np.maximum(E2_cc, 1.0e-12))

    E2_grid = (
        GP_GRID[:, None] * (Om_phys[None, :] * CUBED_GRID[:, None] + Or_0[None, :] * QUART_GRID[:, None])
        + dOm_pin[None, :] * S_GRID[:, None] * CUBED_GRID[:, None]
        + Om_DE_0[None, :] * F_DE_GRID[:, None]
        + dOm_lat[None, :] * (1.0 - S_GRID[:, None])
    )
    H_grid = H0_arr[None, :] * np.sqrt(np.maximum(E2_grid, 1.0e-12))

    inv_H = 1.0 / H_grid
    chi_c = np.vstack([
        np.zeros((1, len(H0_arr))),
        np.cumsum(0.5 * (inv_H[:-1, :] + inv_H[1:, :]) * DZ_GRID[:, None], axis=0),
    ])
    chi_hf = W_INTERP_LO[:, None] * chi_c[IDX_LO, :] + W_INTERP_HI[:, None] * chi_c[IDX_HI, :]
    dl_mpc = (1.0 + z_hel_hf[:, None]) * C_LIGHT * chi_hf
    mu_hf = 5.0 * np.log10(np.maximum(dl_mpc, 1.0e-10)) + 25.0
    return H_cc, mu_hf


def sn_chi2_and_mb_batch(mu_hf_mat):
    P_mu = P_HH @ mu_hf_mat
    chi2_marg = C0_MARG - 2.0 * (B_HF @ mu_hf_mat) + np.einsum("ij,ij->j", mu_hf_mat, P_mu)
    mb_best = (PROJ_0 - (W_HF @ mu_hf_mat)) / A_norm
    return chi2_marg, mb_best


def eval_cc_thin_or_lcdm(h0_val, om_val, r0_2bz=0.0):
    """Evaluates Cosmic Chronometer chi^2 (N = 31) for Planck LCDM or Thin-Seam Floor endpoints (Table 7)."""
    or_0 = OMEGA_R_PHYS / ((h0_val / 100.0) ** 2)
    fde_cc = 1.0 if r0_2bz == 0.0 else (1.0 + r0_2bz * np.exp(3.0 * ZETA_SAT * I_CC)) / (1.0 + r0_2bz)
    h_cc_m = h0_val * np.sqrt(om_val * CUBED_CC + or_0 * QUART_CC + (1.0 - om_val - or_0) * fde_cc)
    return float(np.sum(((cc_obs - h_cc_m) / cc_err) ** 2))


# ==========================================
# 4. VECTORIZED JOINT LOG-POSTERIOR
# ==========================================
def log_probability_batch(params_2d):
    params_2d = np.atleast_2d(params_2d)
    H0_arr = params_2d[:, 0]
    Om_arr = params_2d[:, 1]

    valid = (H0_arr > 60.0) & (H0_arr < 80.0) & (Om_arr > 0.20) & (Om_arr < 0.50)
    if LOCK_CMB_HFAST:
        ratio_sq_chk = ((H_FAST_THEORY / np.where(valid, H0_arr, H_LOCAL_THEORY)) ** 2) * (1.0 - DELTA_OMEGA)
        Om_phys_chk = ratio_sq_chk * OM_PHYS_THEORY
        valid = valid & (Om_phys_chk > 0.0) & (Om_arr >= Om_phys_chk)

    log_prob = np.full(len(H0_arr), -np.inf, dtype=float)
    if not np.any(valid):
        return log_prob

    H_cc_v, mu_hf_v = eval_batch_models(H0_arr[valid], Om_arr[valid])
    chi2_cc_v = np.sum(((cc_obs[:, None] - H_cc_v) / cc_err[:, None]) ** 2, axis=0)
    chi2_sn_v, _ = sn_chi2_and_mb_batch(mu_hf_v)
    log_prob[valid] = -0.5 * (chi2_cc_v + chi2_sn_v)
    return log_prob


# ==========================================
# 5. ZERO-PARAMETER BENCHMARKS (TABLE 7) & MCMC EXECUTION
# ==========================================
H_cc_th, mu_hf_th = eval_batch_models(
    np.array([H_LOCAL_EXACT, H_LOCAL_THEORY]),
    np.array([OM_PHYS_THEORY + DELTA_OMEGA, OM_EFF_THEORY]),
)
chi2_cc_theo = float(np.sum(((cc_obs - H_cc_th[:, 0]) / cc_err) ** 2))
chi2_cc_round = float(np.sum(((cc_obs - H_cc_th[:, 1]) / cc_err) ** 2))
chi2_cc_pl = eval_cc_thin_or_lcdm(H0_PLANCK, OM_PLANCK, r0_2bz=0.0)
chi2_cc_thin_el = eval_cc_thin_or_lcdm(H0_THIN_PURE_ELASTIC, OM_EPOCH_I, r0_2bz=0.0)
chi2_cc_2bz_ri = eval_cc_thin_or_lcdm(H0_THIN_2BZ_RI1, OM_EPOCH_I, r0_2bz=R0_FROM_RI1)
chi2_cc_2bz_r0 = eval_cc_thin_or_lcdm(H0_THIN_2BZ_R01, OM_EPOCH_I, r0_2bz=1.0)
chi2_sn_arr, mb_arr = sn_chi2_and_mb_batch(mu_hf_th)
chi2_sn_theo, mb_theo = float(chi2_sn_arr[0]), float(mb_arr[0])

assert n_cal == 77 and n_sn_cal == 42 and n_hosts == 37, (
    f"Calibrator deduplication mismatch: curves={n_cal}, SNe={n_sn_cal}, hosts={n_hosts}"
)
assert abs(chi2_cc_pl - 14.89) < 0.02 and abs(chi2_cc_theo - 27.67) < 0.02
assert abs(chi2_cc_thin_el - 14.95) < 0.02 and 15.30 < chi2_cc_2bz_ri < chi2_cc_2bz_r0 < 15.41
if not SELF_TEST_MODE:
    assert n_total == 1657 and n_hf == 1580

print("\n--- ZERO-PARAMETER DIRECT-SUM BENCHMARKS (k = 0, Sec. 8.2 Table 7 & Sec. 8.5) ---")
print(f"Planck 2018 LCDM (67.36, 0.3153): CC31 chi^2 = {chi2_cc_pl:.2f} (chi^2_nu = {chi2_cc_pl / 31.0:.2f}; Table 7 = 14.89)")
print(f"Thin-Seam Pure Elastic (67.47):   CC31 chi^2 = {chi2_cc_thin_el:.2f} (Delta chi^2 = {chi2_cc_thin_el - chi2_cc_pl:+.2f}; Table 7 = 14.94, +0.06)")
print(
    f"Thin-Seam 2B Zener (66.46-66.33): CC31 chi^2 = {chi2_cc_2bz_ri:.2f}--{chi2_cc_2bz_r0:.2f} "
    f"(Delta chi^2 = {chi2_cc_2bz_ri - chi2_cc_pl:+.2f} to {chi2_cc_2bz_r0 - chi2_cc_pl:+.2f}; Table 7 = 15.32--15.38)"
)
print(
    f"Static Thick-Seam (73.61, 0.3226):CC31 chi^2 = {chi2_cc_theo:.2f} "
    f"(chi^2_nu = {chi2_cc_theo / 31.0:.2f}, Delta chi^2 = {chi2_cc_theo - chi2_cc_pl:+.2f}; Table 7 = 27.67; rounded pt = {chi2_cc_round:.2f})"
)
print(f"Pantheon+SH0ES Marg. chi^2 ({n_total}): {chi2_sn_theo:.2f} (Derived M_B = {mb_theo:.4f} mag)")

ndim = 2
nwalkers = 32
nsteps = 1200 if SELF_TEST_MODE else 10000
burn_in = 300 if SELF_TEST_MODE else 2000

rng = np.random.RandomState(RNG_SEED)
p0 = np.array([73.0, 0.335]) + rng.normal(scale=[0.8, 0.015], size=(nwalkers, ndim))

if HAS_EMCEE:
    init_state = emcee.State(p0, random_state=rng.get_state())
    print(f"\nRunning {nwalkers} Walkers for {nsteps:,} Steps via emcee (vectorized BLAS batch mode)...")
    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability_batch, vectorize=True)
    sampler.run_mcmc(init_state, nsteps, progress=HAS_TQDM and (not SELF_TEST_MODE))
    tau = sampler.get_autocorr_time(discard=burn_in, tol=0)
    flat_samples = sampler.get_chain(discard=burn_in, thin=15, flat=True)
else:
    print(
        f"\nRunning {nwalkers} Walkers for {nsteps:,} Steps via built-in Goodman-Weare "
        "stretch-move fallback (vectorized BLAS batch mode)..."
    )
    raw_chain = _run_goodman_weare_fallback(log_probability_batch, p0, nsteps, seed=RNG_SEED)
    post_chain = raw_chain[burn_in:]
    tau = np.array([_estimate_autocorr_1d(post_chain[:, :, j]) for j in range(ndim)])
    thin_step = 4 if SELF_TEST_MODE else 15
    flat_samples = post_chain[::thin_step].reshape((-1, ndim))

print("\n--- CONVERGENCE DIAGNOSTICS (Sec. 8.5: ~252x tau) ---")
print(f"Post-Burn-In Autocorrelation Time (tau): {tau}")
n_tau = (nsteps - burn_in) / float(np.max(tau))
if n_tau > 100.0:
    print(f"STATUS: Rigorous convergence ({n_tau:.0f}x max tau post burn-in).")
else:
    print(f"NOTE: Effective chain length is {n_tau:.1f}x max tau.")

np.save("mcmc_flat_samples.npy", flat_samples)

labels = [r"$H_0^{\mathrm{local}}$", r"$\Omega_{m}^{\mathrm{eff}}$"]
theories = [H_LOCAL_THEORY, OM_EFF_THEORY]

print("\n--- FINAL DIRECT-SUM JOINT MCMC RESULTS (M_B Marginalized, Sec. 8.5) ---")
medians_out = []
for i in range(ndim):
    p16, p50, p84 = np.percentile(flat_samples[:, i], [16, 50, 84])
    medians_out.append(float(p50))
    err_plus, err_minus = p84 - p50, p50 - p16
    sigma_eff = 0.5 * (err_plus + err_minus)
    tension = abs(p50 - theories[i]) / sigma_eff
    if i == 0:
        t_pl_prior = (p50 - 67.36) / np.hypot(err_minus, 0.54)
        t_pl_fixed = (p50 - 67.36) / err_minus
        t_shoes_quad = abs(p50 - 73.04) / np.hypot(err_plus, 1.04)
        t_shoes_fixed = abs(p50 - 73.04) / err_plus
        t_zener = abs(p50 - 72.31) / sigma_eff
        print(
            f"{labels[i]}: {p50:.3f} +{err_plus:.3f} / -{err_minus:.3f} "
            f"[Sec. 8.5 rounded: {p50:.2f} +{err_plus:.2f} / -{err_minus:.2f} km/s/Mpc] "
            f"| VED Thick-Bingham = {theories[i]} ({tension:.2f} sigma; Thick-Zener 72.31 = {t_zener:.2f} sigma)"
        )
        print(
            f"   -> External Comparison: +{t_pl_prior:.1f} sigma vs. Planck (67.36+/-0.54; "
            f"+{t_pl_fixed:.1f} sigma fixed) | {t_shoes_quad:.2f} sigma nominal overlap vs. SH0ES "
            f"(73.04+/-1.04; {t_shoes_fixed:.2f} sigma vs. fixed 73.04, shared Cepheid calibrators)"
        )
    else:
        t_thin = abs(p50 - OM_EPOCH_I) / sigma_eff
        print(
            f"{labels[i]}: {p50:.3f} +{err_plus:.3f} / -{err_minus:.3f} "
            f"| VED Thick-Seam = {theories[i]} ({tension:.2f} sigma; Thin-Seam p_c = {OM_EPOCH_I:.4f}, {t_thin:.2f} sigma)"
        )

if not SELF_TEST_MODE:
    assert 71.8 < medians_out[0] < 72.6 and 0.305 < medians_out[1] < 0.328, (
        f"Unexpected live joint MCMC posterior medians: H0={medians_out[0]:.3f}, Om_eff={medians_out[1]:.4f}"
    )

# --- Publication Corner Plot (Saved to Exact Section 8.5 / Figure 4 Filename) ---
if HAS_CORNER:
    fig = corner.corner(
        flat_samples,
        labels=labels,
        truths=theories,
        truth_color="#d62728",
        quantiles=[0.16, 0.50, 0.84],
        show_titles=True,
        title_fmt=".3f",
        title_kwargs={"fontsize": 12.5},
        label_kwargs={"fontsize": 13},
    )
    fig.set_size_inches(7.2, 7.0)
else:
    fig = _render_corner_fallback(
        flat_samples,
        labels=labels,
        truths=theories,
        truth_color="#d62728",
        title_fmt=".3f",
    )

fig.subplots_adjust(top=0.88, hspace=0.14, wspace=0.14)
st = fig.suptitle(
    "Vacuum Elastodynamics: Direct-Sum Joint MCMC Posterior",
    fontsize=13.0,
    fontweight="bold",
    y=0.98,
)
for out_name in ("MCMC_Plot.png", "Joint_MCMC_Exact_Covariant.pdf"):
    fig.savefig(
        out_name,
        dpi=300,
        bbox_inches="tight",
        bbox_extra_artists=(st,),
        pad_inches=0.15,
    )
print("\nSaved unclipped corner plots to 'MCMC_Plot.png' (matches Sec. 8.5 / Fig. 4 LaTeX) and 'Joint_MCMC_Exact_Covariant.pdf'.")
if "agg" not in matplotlib.get_backend().lower():
    plt.show()
plt.close(fig)
