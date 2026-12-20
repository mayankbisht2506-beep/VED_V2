#!/usr/bin/env python3
"""
ved_auto_download_and_verify.py  (Script #26 in VED_V2 — Calibrated for Manuscript v5)
======================================================================================
Standalone auto-downloading verification suite for Vacuum Elastodynamics (VED_V2),
reproducing the full-covariance DESI DR2 and Pantheon+SH0ES rheological branch audit
in Section 7.10.4 (Table 5: tab:zener_branch & Hashin-Shtrikman Thin-Seam Floor) and
Section 9.11 (Table 9: tab:global_stats) of Manuscript v5.
Compatible with Python 3.9--3.13+, NumPy 1.x & 2.x, terminal CLI, and Jupyter / Google Colab.

Automatically downloads and validates from official public repositories if missing:
1. Pantheon+SH0ES_STAT+SYS.cov (~36 MB, 1701x1701 full stat+sys covariance)
2. Pantheon+SH0ES.dat          (~566 KB, 1701 Type Ia supernova catalogue)
3. GCcomb_cov.txt              (13x13 DESI DR2 ALL_GCcomb BAO 25-entry block-diagonal
                                covariance; also saved as desi_gaussian_bao_ALL_GCcomb_cov.txt)
4. GCcomb_mean.txt             (13-point DESI DR2 ALL_GCcomb BAO mean vector;
                                also saved as desi_gaussian_bao_ALL_GCcomb_mean.txt)

Synchronized with Manuscript v5 and Script #27 v4 (`audit_cmb_polarization_lensing_isw.py`):
- Unified on the r_d^{Planck} = 147.09 Mpc reference quadrature grid (with `--raw-rd` flag
  and dual net-dChi2 reporting preserving Table 5's standalone Script #26 footnote).
- Smooth C^inf interpolation of I(z) across z = 0 (z in [-0.20, 1e9]), removing the z = 0
  central-difference clamping kink in d ln H / d ln a.
- Exact Poisson-inverted Eisenstein-Hu matter transfer variance (S8_EH, calibrated to Planck
  sigma_8 = 0.8111) reported alongside differential/ODE growth (S8_ODE) from z_init = 50,
  enforcing Section 7.7's Eq. (121) zero-enthalpy frictionless guard (eta_macro == 0 when W_bg == 0).
- Dedicated Section 7.10.4 Hashin-Shtrikman Thin-Seam Floor & Two-Branch Zener audit table
  (chi_g = 0, Delta_Omega_pin = 0, Omega_{m,0} = p_c = 0.311608) across [r_I = 1, r_0 = 1]
  (k = 0 deductive and k = 1 BBN-anchored) and frictionless Pure Elastic w = -1.

Repository hygiene note:
  Add `*.cov`, `*.cov.npy`, and `*.part` to `.gitignore` so large upstream data
  binaries and local NumPy caches are fetched at runtime rather than committed to git.

Usage (Terminal CLI or paste directly into a Jupyter / Colab notebook cell):
  python ved_auto_download_and_verify.py
  python ved_auto_download_and_verify.py --mode convex
  python ved_auto_download_and_verify.py --raw-rd
  python ved_auto_download_and_verify.py --download-only
  python ved_auto_download_and_verify.py --data-dir ./data --force-download
"""

import argparse
import gzip
import os
import shutil
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, minimize_scalar

# Safe lazy NumPy 2.x / 1.x compatibility (avoids eager evaluation of np.trapz on NumPy 2.0+)
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

ArrayOrFloat = Union[np.ndarray, float]

# =============================================================================
# 1. Official Public Dataset URLs (Primary Raw + Failover Mirrors)
# =============================================================================
PANTHEON_DAT_URLS: List[str] = [
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat",
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat",
    "https://github.com/PantheonPlusSH0ES/DataRelease/raw/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat",
    "https://media.githubusercontent.com/media/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat",
]

PANTHEON_COV_URLS: List[str] = [
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov",
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES_STAT+SYS.cov",
    "https://github.com/PantheonPlusSH0ES/DataRelease/raw/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov",
    "https://media.githubusercontent.com/media/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov",
]

DESI_DR2_MEAN_URLS: List[str] = [
    "https://raw.githubusercontent.com/CobayaSampler/bao_data/master/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt",
    "https://github.com/CobayaSampler/bao_data/raw/master/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt",
]

DESI_DR2_COV_URLS: List[str] = [
    "https://raw.githubusercontent.com/CobayaSampler/bao_data/master/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt",
    "https://github.com/CobayaSampler/bao_data/raw/master/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt",
]


# =============================================================================
# 2. Streaming Auto-Downloader with LFS-Pointer Detection & Atomic Writes
# =============================================================================
def _is_invalid_payload(header_bytes: bytes, min_bytes: int, actual_size: int) -> Optional[str]:
    """Check whether downloaded file is truncated, an HTML error page, or a Git LFS stub."""
    if actual_size < min_bytes:
        return f"file too small ({actual_size} B < expected >= {min_bytes} B)"
    head_str = header_bytes.decode("utf-8", errors="ignore").lstrip().lower()
    if head_str.startswith("version https://git-lfs.github.com"):
        return "received Git LFS pointer stub instead of raw data payload"
    if head_str.startswith("<!doctype html") or head_str.startswith("<html"):
        return "received HTML page instead of raw numeric data"
    return None


def download_with_mirrors(
    urls: Sequence[str],
    dest_path: Path,
    min_bytes: int = 100,
    timeout: int = 90,
    force: bool = False,
) -> Path:
    """
    Stream-download `dest_path` from the first working URL in `urls`, validating
    against Git LFS stubs and HTML error responses and writing atomically via `.part`.
    """
    dest_path = dest_path.resolve()
    if dest_path.exists() and not force:
        with open(dest_path, "rb") as f:
            head = f.read(256)
        reason = _is_invalid_payload(head, min_bytes, dest_path.stat().st_size)
        if reason is None:
            print(f"[CACHE OK] Found valid local file: {dest_path.name} ({dest_path.stat().st_size / 1e6:.2f} MB)")
            return dest_path
        print(f"[RE-FETCH] Local {dest_path.name} invalid ({reason}); re-downloading...")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    ssl_ctx = ssl.create_default_context()
    errors: List[str] = []

    for idx, url in enumerate(urls, start=1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "VED_V2-Cosmology-Verification/2.5 (Python-urllib)"},
            )
            with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp:
                total_hdr = resp.headers.get("Content-Length")
                total_bytes = int(total_hdr) if total_hdr and total_hdr.isdigit() else None
                downloaded = 0
                last_reported = 0
                first_chunk = b""

                with open(part_path, "wb") as out_f:
                    while True:
                        chunk = resp.read(262144)  # 256 KB chunks
                        if not chunk:
                            break
                        if not first_chunk:
                            first_chunk = chunk[:256]
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        if (downloaded - last_reported >= 2_097_152) or (total_bytes and downloaded == total_bytes):
                            last_reported = downloaded
                            if total_bytes:
                                pct = 100.0 * downloaded / total_bytes
                                sys.stdout.write(
                                    f"\r[DOWNLOAD] {dest_path.name}: {downloaded / 1e6:6.2f} / "
                                    f"{total_bytes / 1e6:6.2f} MB ({pct:5.1f}%)"
                                )
                            else:
                                sys.stdout.write(
                                    f"\r[DOWNLOAD] {dest_path.name}: {downloaded / 1e6:6.2f} MB"
                                )
                            sys.stdout.flush()

                if last_reported > 0:
                    sys.stdout.write("\n")
                    sys.stdout.flush()

            reason = _is_invalid_payload(first_chunk, min_bytes, downloaded)
            if reason is not None:
                part_path.unlink(missing_ok=True)
                errors.append(f"Mirror {idx} ({url}): {reason}")
                continue

            os.replace(part_path, dest_path)
            print(f"[SAVED]    {dest_path} ({downloaded:,} bytes)")
            return dest_path

        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            part_path.unlink(missing_ok=True)
            errors.append(f"Mirror {idx} ({url}): {exc}")

    err_msg = "\n  - ".join(errors)
    raise RuntimeError(f"Failed to download {dest_path.name} from all configured mirrors:\n  - {err_msg}")


def _is_valid_local_file(path: Path, min_bytes: int) -> bool:
    if not path.is_file():
        return False
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(256)
        return _is_invalid_payload(head, min_bytes, size) is None
    except OSError:
        return False


def find_existing_file(patterns: Sequence[str], search_dir: Path, min_bytes: int = 100) -> Optional[Path]:
    """Search `search_dir`, current directory, and subdirectories for a valid non-LFS-stub file."""
    roots = [search_dir.resolve(), Path(".").resolve()]
    seen = set()
    for base in roots:
        if base in seen or not base.exists():
            continue
        seen.add(base)
        for pat in patterns:
            direct = base / pat
            if _is_valid_local_file(direct, min_bytes):
                return direct
        for pat in patterns:
            matches = sorted(p for p in base.rglob(pat) if _is_valid_local_file(p, min_bytes))
            if matches:
                return matches[0]
    return None


def ensure_datasets(
    data_dir: Path,
    force_download: bool = False,
    no_download: bool = False,
    url_overrides: Optional[Dict[str, Sequence[str]]] = None,
) -> Dict[str, Optional[Path]]:
    """
    Locate or automatically download:
      * Pantheon+SH0ES.dat
      * Pantheon+SH0ES_STAT+SYS.cov
      * GCcomb_mean.txt (and alias desi_gaussian_bao_ALL_GCcomb_mean.txt)
      * GCcomb_cov.txt  (and alias desi_gaussian_bao_ALL_GCcomb_cov.txt)
    """
    data_dir = data_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    urls = {
        "pan_dat": PANTHEON_DAT_URLS,
        "pan_cov": PANTHEON_COV_URLS,
        "dr2_mean": DESI_DR2_MEAN_URLS,
        "dr2_cov": DESI_DR2_COV_URLS,
    }
    if url_overrides:
        urls.update(url_overrides)

    paths: Dict[str, Optional[Path]] = {
        "pan_dat": None if force_download else find_existing_file(["Pantheon+SH0ES.dat"], data_dir, min_bytes=100_000),
        "pan_cov": None if force_download else find_existing_file(
            ["Pantheon+SH0ES_STAT+SYS.cov", "Pantheon+SH0ES_STAT+SYS.cov.gz"], data_dir, min_bytes=1_000_000
        ),
        "dr2_mean": None if force_download else find_existing_file(
            ["GCcomb_mean.txt", "desi_gaussian_bao_ALL_GCcomb_mean.txt", "*ALL_GCcomb_mean.txt"], data_dir, min_bytes=200
        ),
        "dr2_cov": None if force_download else find_existing_file(
            ["GCcomb_cov.txt", "desi_gaussian_bao_ALL_GCcomb_cov.txt", "*ALL_GCcomb_cov.txt"], data_dir, min_bytes=800
        ),
    }

    if no_download:
        return paths

    # 1. DESI DR2 Mean & GCcomb_cov.txt (refreshes both primary and Cobaya aliases on --force-download)
    try:
        if paths["dr2_mean"] is None or force_download:
            p_mean = download_with_mirrors(
                urls["dr2_mean"], data_dir / "GCcomb_mean.txt", min_bytes=200, force=force_download
            )
            paths["dr2_mean"] = p_mean
        cobaya_mean = (data_dir / "desi_gaussian_bao_ALL_GCcomb_mean.txt").resolve()
        short_mean = (data_dir / "GCcomb_mean.txt").resolve()
        if paths["dr2_mean"] is not None:
            src_m = paths["dr2_mean"].resolve()
            if src_m != cobaya_mean and (force_download or not cobaya_mean.exists()):
                shutil.copy2(src_m, cobaya_mean)
            if src_m != short_mean and (force_download or not short_mean.exists()):
                shutil.copy2(src_m, short_mean)

        if paths["dr2_cov"] is None or force_download:
            p_cov = download_with_mirrors(
                urls["dr2_cov"], data_dir / "GCcomb_cov.txt", min_bytes=800, force=force_download
            )
            paths["dr2_cov"] = p_cov
        cobaya_cov = (data_dir / "desi_gaussian_bao_ALL_GCcomb_cov.txt").resolve()
        short_cov = (data_dir / "GCcomb_cov.txt").resolve()
        if paths["dr2_cov"] is not None:
            src_c = paths["dr2_cov"].resolve()
            if src_c != cobaya_cov and (force_download or not cobaya_cov.exists()):
                shutil.copy2(src_c, cobaya_cov)
            if src_c != short_cov and (force_download or not short_cov.exists()):
                shutil.copy2(src_c, short_cov)
    except RuntimeError as exc:
        print(f"[WARN] DESI DR2 auto-download unavailable ({exc}); using built-in 13-bin Table IV covariance.")

    # 2. Pantheon+SH0ES.dat & Pantheon+SH0ES_STAT+SYS.cov
    try:
        if paths["pan_dat"] is None or force_download:
            paths["pan_dat"] = download_with_mirrors(
                urls["pan_dat"], data_dir / "Pantheon+SH0ES.dat", min_bytes=100_000, force=force_download
            )
        if paths["pan_cov"] is None or force_download:
            paths["pan_cov"] = download_with_mirrors(
                urls["pan_cov"], data_dir / "Pantheon+SH0ES_STAT+SYS.cov",
                min_bytes=1_000_000, timeout=180, force=force_download
            )
    except RuntimeError as exc:
        print(f"[WARN] Pantheon+ auto-download unavailable ({exc}).")

    return paths


# =============================================================================
# 3. Fixed Lattice & Cosmological Constants (Manuscript v5 Sec. 1.2 & Sec. 7)
# =============================================================================
C_KMS = 299792.458
MPC_IN_KM = 3.0856775814913673e19
SEC_PER_GYR = 3.15576e16

T_CMB = 2.7255
P_C = 0.311608                              # 3D Simple Cubic site percolation
BETA_P = 0.418                              # 3D percolation order-parameter exponent
Y_MAX = BETA_P / 2.0                        # 0.2090 Macroscopic Yield Coefficient
DELTA_GEO = 0.225                           # Static D4 Triality Cabibbo projection
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)       # 0.177975
G_EARLY_RATIO = 1.0 / (1.0 - DELTA_EFF)     # 1.2165080
TAU_CRIT = 1.0 / (2.0 * np.pi)              # 0.15915494 Frenkel spinodal shear limit
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / 137.0)   # 0.15683151 Radiative saturation load

Z_TRANS = (2.0 * (1.0 - P_C) / P_C) ** (1.0 / 3.0) - 1.0  # 0.640914 (Eq. 11)
DZ_WIDTH = 0.082                            # Percolation transition width
Z_C_SAT = 1.0e6                             # Post-BBN dielectric saturation crossover

OMEGA_GAMMA = 2.4728e-5 * (T_CMB / 2.7255) ** 4  # Exact Stefan-Boltzmann at 2.7255 K
OMEGA_R_TOT = 4.1837e-5                     # Massless 3.046-species radiation benchmark
OMEGA_NU_1REL = (OMEGA_R_TOT - OMEGA_GAMMA) / 3.0
OMEGA_NU_BENCH = 0.00064                    # Minimal massive neutrino sum m_nu = 0.06 eV

Z_STAR = 1089.90                            # Recombination redshift anchor
Z_DRAG = 1059.94                            # Compton baryon-drag redshift anchor
RD_PLANCK_REF = 147.09                      # Planck 2018 reference BAO drag horizon (Mpc)
THETA_STAR_TARGET = 0.010411                # Planck 2018 CMB angular acoustic scale
A_S_PRIM = 2.10e-9
H100_OVER_C = 100.0 / C_KMS
TABLE9_NON_BAO_DCHI2 = -13.96               # Table 9 non-BAO baseline (-27.33 + 1.34 - 0.75 + 12.78)

H0_SHOES = 73.04
SIGMA_H0_SHOES = 1.04

KB_EV = 8.617333262e-5
T_NU0_EV = (4.0 / 11.0) ** (1.0 / 3.0) * T_CMB * KB_EV
_Y_FD = np.linspace(1.0e-4, 40.0, 2000)
_W_FD = _Y_FD**2 / (np.exp(_Y_FD) + 1.0)
_I_FD_REL = float(_trapz(_Y_FD * _W_FD, _Y_FD))


def nu_massive_factor(z: ArrayOrFloat, m_nu_ev: float = 0.06) -> ArrayOrFloat:
    """Energy density ratio rho_nu(m_nu, z) / rho_nu(0, z) for one massive species."""
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    x_arr = m_nu_ev / (T_NU0_EV * (1.0 + z_arr))
    integrand = np.sqrt(_Y_FD[None, :] ** 2 + x_arr[:, None] ** 2) * _W_FD[None, :]
    ratio = _trapz(integrand, _Y_FD, axis=1) / _I_FD_REL
    return float(ratio[0]) if np.ndim(z) == 0 else ratio


OMEGA_NU0_EXACT = float(OMEGA_NU_1REL * nu_massive_factor(0.0, 0.06))


def cs_over_c(z: ArrayOrFloat, omega_b: float) -> ArrayOrFloat:
    """Dimensionless baryon-photon plasma sound speed c_s(z) / c."""
    r_b = 3.0 * omega_b / (4.0 * OMEGA_GAMMA * (1.0 + z))
    return 1.0 / np.sqrt(3.0 * (1.0 + r_b))


# =============================================================================
# 4. Planck / Flat-LCDM Reference & Direct-Sum / Thin-Seam VED Forward Engine
# =============================================================================
class FlatLCDMModel:
    """Flat LCDM model (defaults to Planck 2018: H_0 = 67.36, Omega_m = 0.3153)."""

    def __init__(
        self,
        h: float = 0.6736,
        omega_m_frac: float = 0.3153,
        omega_b: float = 0.02237,
        ns: float = 0.9649,
        name: str = "Planck 2018 LCDM",
        compute_cmb: bool = True,
    ):
        self.name = name
        self.h = float(h)
        self.h_local = self.h
        self.h_fast = self.h
        self.H0 = 100.0 * self.h
        self.Omega_m = float(omega_m_frac)
        self.Omega_m_phys = self.Omega_m
        self.omega_m = self.Omega_m * self.h**2
        self.omega_b = float(omega_b)
        self.ns = float(ns)
        self.g_early = 1.0
        self.delta_omega = 0.0
        self.alpha_w = 0.0
        self.two_branch_mode: Optional[str] = None
        self.rd_raw = self._compute_horizon(Z_DRAG) if compute_cmb else 0.0
        self.rd = self.rd_raw
        self.rs = self._compute_horizon(Z_STAR) if compute_cmb else 0.0
        self.chi_star = (
            float(quad(lambda zp: C_KMS / self.H(zp), 0.0, Z_STAR, limit=250)[0])
            if compute_cmb
            else 0.0
        )
        self.theta_star = (self.rs / self.chi_star) if (compute_cmb and self.chi_star > 0.0) else 0.0
        self.t0_gyr = (
            float(quad(lambda u: MPC_IN_KM / self.H(np.expm1(u)), 0.0, np.log1p(1.0e8), limit=250)[0] / SEC_PER_GYR)
            if compute_cmb
            else 0.0
        )

    def has_positive_backbone_enthalpy(self) -> bool:
        return False

    def H(self, z: ArrayOrFloat) -> ArrayOrFloat:
        om_cb = self.omega_m - OMEGA_NU0_EXACT
        om_rad = OMEGA_GAMMA + OMEGA_NU_1REL * (2.0 + nu_massive_factor(z, 0.06))
        om_de = self.h**2 - self.omega_m - (OMEGA_GAMMA + 2.0 * OMEGA_NU_1REL)
        e2_h2 = om_cb * (1.0 + z) ** 3 + om_rad * (1.0 + z) ** 4 + om_de
        return 100.0 * np.sqrt(e2_h2)

    def _compute_horizon(self, z_low: float) -> float:
        val, _ = quad(lambda zp: C_KMS * cs_over_c(zp, self.omega_b) / self.H(zp), z_low, 1.0e8, limit=250)
        return float(val)

    def comoving_distance_grid(self, z_max: float = 2.5, n_pts: int = 20001) -> Tuple[np.ndarray, np.ndarray]:
        z_grid = np.linspace(0.0, z_max, n_pts)
        inv_h = C_KMS / self.H(z_grid)
        chi_grid = np.zeros_like(z_grid)
        chi_grid[1:] = np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * np.diff(z_grid))
        return z_grid, chi_grid


class VEDDirectSumModel:
    """
    Continuous Direct-Sum & Hashin-Shtrikman Thin-Seam single-metric forward model [Eqs. (134)-(135) & Sec. 7.10.4].
    Supports both:
      * Static Thick-Seam Upper-Bound Benchmark (`g_early_ratio = G_EARLY_RATIO = 1.216508`, `ns = 0.989`):
          - Baseline Bingham creep : alpha_w = -tau_crit * delta_geo = -0.03581
          - Passive Zener thawing  : alpha_w > 0 (+zeta_sat/2 or +zeta_sat; `mode="eq134"` or `"convex"`)
      * Hashin-Shtrikman Thin-Seam Floor (`g_early_ratio = 1.0`, `delta_omega = 0.0`, `ns = 0.9649`):
          - Conserved Two-Branch Zener Solid: `two_branch_mode in {"r0_eq_1", "rI_eq_1"}` (W_bg > 0, drag active)
          - Non-dissipative Pure Elastic w = -1: `alpha_w = 0.0, two_branch_mode = None` (W_bg == 0 => eta_macro == 0)
    """

    def __init__(
        self,
        name: str,
        delta_omega: float,
        alpha_w: float = 0.0,
        mode: str = "eq134",
        g_early_ratio: float = G_EARLY_RATIO,
        ns: Optional[float] = None,
        two_branch_mode: Optional[str] = None,
        omega_b_override: Optional[float] = None,
    ):
        self.name = name
        self.delta_omega = float(delta_omega)
        self.alpha_w = float(alpha_w)
        self.mode = mode
        self.g_early = float(g_early_ratio)
        self.delta_eff = float(1.0 - 1.0 / self.g_early)
        self.ns = float(ns) if ns is not None else (0.9890 if self.g_early > 1.0 else 0.9649)
        self.two_branch_mode = two_branch_mode
        self.omega_b_override = omega_b_override

        self.B_visc = float(np.sqrt(1.0 - self.delta_omega))
        self.Omega_m_phys = float(P_C / (self.g_early * (1.0 - self.delta_omega)))
        self.Omega_m_eff = float(self.Omega_m_phys + self.delta_omega)

        # Extend _z_tab across [-0.20, 1e9] anchored at I(0) == 0 so central finite differences at z = 0 are C^inf
        z_neg = np.linspace(-0.20, 0.0, 801, endpoint=False)
        z_pos = np.linspace(0.0, 5.0, 20001)
        z_hi = np.geomspace(5.0005, 1.0e9, 6000)
        self._z_tab = np.concatenate([z_neg, z_pos, z_hi])
        idx_zero = len(z_neg)

        s_tab = self.S_of_z(self._z_tab)
        integrand = s_tab / (1.0 + self._z_tab)
        raw_cum = np.zeros_like(self._z_tab)
        raw_cum[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * np.diff(self._z_tab))
        self._I_tab = raw_cum - raw_cum[idx_zero]
        self.I_inf = float(self._I_tab[-1])

        if self.two_branch_mode is not None:
            if self.two_branch_mode == "r0_eq_1":
                self.r0_2b = 1.0
            elif self.two_branch_mode == "rI_eq_1":
                self.r0_2b = float(np.exp(-3.0 * ZETA_SAT * self.I_inf))
            else:
                raise ValueError(f"Unknown two_branch_mode: {self.two_branch_mode}")
            self.f_DE_inf = float((1.0 + self.r0_2b * np.exp(3.0 * ZETA_SAT * self.I_inf)) / (1.0 + self.r0_2b))
        else:
            self.r0_2b = 0.0
            self.f_DE_inf = float(np.exp(3.0 * self.alpha_w * self.I_inf))

        self.h_fast: float = 0.7561 if self.g_early > 1.0 else 0.6700
        self.h_local: float = self.h_fast * self.B_visc
        self.H_fast: float = 100.0 * self.h_fast
        self.H0: float = 100.0 * self.h_local
        self.omega_m: float = 0.0
        self.omega_cb: float = 0.0
        self.omega_b: float = 0.0
        self.Omega_DE_0: float = 0.0
        self.Delta_Omega_lat: float = 0.0
        self.rs: float = 0.0
        self.rd_raw: float = 0.0
        self.rd: float = 0.0
        self.chi_star: float = 0.0
        self.t0_gyr: float = 0.0

    def has_positive_backbone_enthalpy(self) -> bool:
        """Section 7.7 Eq. (121) Guard: quadratic drag requires W_bg > 0 (rho_pin > 0 or rho_rel > 0)."""
        return (self.delta_omega > 0.0) or (self.alpha_w != 0.0) or (self.two_branch_mode is not None)

    @staticmethod
    def S_of_z(z: ArrayOrFloat) -> ArrayOrFloat:
        arg = np.clip((np.asarray(z, dtype=float) - Z_TRANS) / DZ_WIDTH, -100.0, 100.0)
        val = 1.0 / (1.0 + np.exp(arg))
        return float(val) if np.ndim(z) == 0 else val

    def eta_macro(self, z: ArrayOrFloat) -> ArrayOrFloat:
        if not self.has_positive_backbone_enthalpy():
            return 0.0 if np.ndim(z) == 0 else np.zeros_like(np.asarray(z, dtype=float))
        s_z = self.S_of_z(z)
        term = np.sqrt(P_C) * (1.0 - s_z) - np.sqrt(P_C - ZETA_SAT) * s_z
        return P_C - term**2

    def f_DE(self, z: ArrayOrFloat) -> ArrayOrFloat:
        i_z = np.interp(z, self._z_tab, self._I_tab)
        if self.two_branch_mode is not None:
            return (1.0 + self.r0_2b * np.exp(3.0 * ZETA_SAT * i_z)) / (1.0 + self.r0_2b)
        return np.exp(3.0 * self.alpha_w * i_z)

    def w_eff_0(self) -> float:
        s0 = float(self.S_of_z(0.0))
        if self.two_branch_mode is not None:
            return -1.0 + ZETA_SAT * s0 * (self.r0_2b / (1.0 + self.r0_2b))
        return -1.0 + self.alpha_w * s0

    def _evaluate_E2(self, z: ArrayOrFloat, h_fast: float) -> Tuple[ArrayOrFloat, float, float]:
        h_local = h_fast * self.B_visc
        om_m = P_C * h_fast**2 / self.g_early
        om_cb = om_m - OMEGA_NU0_EXACT
        Omega_cb_0 = om_cb / h_local**2

        om_rad_z = OMEGA_GAMMA + OMEGA_NU_1REL * (2.0 + nu_massive_factor(z, 0.06))
        Omega_r0_rel = (OMEGA_GAMMA + 2.0 * OMEGA_NU_1REL) / h_local**2

        # Covariantly conserved Hashin-Shtrikman Thin-Seam Floor (chi_g == 0, delta_omega == 0)
        if self.g_early == 1.0 and self.delta_omega == 0.0:
            Om_rad0_tot = (OMEGA_GAMMA + 2.0 * OMEGA_NU_1REL + OMEGA_NU0_EXACT) / h_local**2
            om_de0 = 1.0 - Omega_cb_0 - Om_rad0_tot
            e2 = Omega_cb_0 * (1.0 + z) ** 3 + (om_rad_z / h_local**2) * (1.0 + z) ** 4 + om_de0 * self.f_DE(z)
            return e2, float(om_de0), 0.0

        Omega_mr_z = Omega_cb_0 * (1.0 + z) ** 3 + (om_rad_z / h_local**2) * (1.0 + z) ** 4
        Omega_r_zc = (OMEGA_R_TOT / h_local**2) * (1.0 + Z_C_SAT) ** 4

        s_z = self.S_of_z(z)
        chi_g_z = (self.delta_eff * (1.0 - s_z)) / (1.0 - self.delta_eff * (1.0 - s_z))
        x_z = Omega_mr_z / Omega_r_zc
        g_pol_z = 1.0 + chi_g_z / np.sqrt(1.0 + x_z**2)

        s_0 = self.S_of_z(0.0)
        chi_g_0 = (self.delta_eff * (1.0 - s_0)) / (1.0 - self.delta_eff * (1.0 - s_0))
        g_pol_0 = 1.0 + chi_g_0
        c_i = (1.0 - P_C) / (1.0 - self.delta_omega) - self.g_early * (OMEGA_R_TOT / h_local**2)

        num_de0 = 1.0 - g_pol_0 * (self.Omega_m_phys + Omega_r0_rel) - self.delta_omega * s_0 - c_i * (1.0 - s_0)
        if self.mode == "eq134":
            om_de0 = num_de0 / (1.0 - self.f_DE_inf * (1.0 - s_0))
            dom_lat = c_i - om_de0 * self.f_DE_inf
            vac_term = om_de0 * self.f_DE(z) + dom_lat * (1.0 - s_z)
        elif self.mode == "convex":
            om_de0 = num_de0 / s_0
            dom_lat = c_i - om_de0
            vac_term = s_z * om_de0 * self.f_DE(z) + (1.0 - s_z) * c_i
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        e2 = g_pol_z * Omega_mr_z + self.delta_omega * s_z * (1.0 + z) ** 3 + vac_term
        return e2, float(om_de0), float(dom_lat)

    def H_for_hfast(self, z: ArrayOrFloat, h_fast: float) -> ArrayOrFloat:
        e2, _, _ = self._evaluate_E2(z, h_fast)
        return 100.0 * (h_fast * self.B_visc) * np.sqrt(e2)

    def H(self, z: ArrayOrFloat) -> ArrayOrFloat:
        return self.H_for_hfast(z, self.h_fast)

    def lock_to_theta_star(
        self,
        theta_target: float = THETA_STAR_TARGET,
        rd_scale: float = 1.0,
    ) -> "VEDDirectSumModel":
        """Self-consistently solve for h_fast locking r_s(z_*) / chi_*(z_*) == theta_target."""
        def objective(hf: float) -> float:
            om_m = P_C * hf**2 / self.g_early
            om_b = self.omega_b_override if self.omega_b_override is not None else (ZETA_SAT * (om_m - OMEGA_NU_BENCH))
            rs_val, _ = quad(
                lambda zp: C_KMS * cs_over_c(zp, om_b) / self.H_for_hfast(zp, hf),
                Z_STAR, 1.0e8, limit=250
            )
            chi_val, _ = quad(lambda zp: C_KMS / self.H_for_hfast(zp, hf), 0.0, Z_STAR, limit=250)
            return rs_val / chi_val - theta_target

        self.h_fast = float(brentq(objective, 0.58, 0.90, xtol=1.0e-9))
        self.h_local = self.h_fast * self.B_visc
        self.H_fast = 100.0 * self.h_fast
        self.H0 = 100.0 * self.h_local
        self.omega_m = float(P_C * self.h_fast**2 / self.g_early)
        self.omega_cb = float(self.omega_m - OMEGA_NU_BENCH)
        self.omega_b = float(self.omega_b_override) if self.omega_b_override is not None else float(ZETA_SAT * self.omega_cb)

        _, self.Omega_DE_0, self.Delta_Omega_lat = self._evaluate_E2(0.0, self.h_fast)
        self.rs, _ = quad(
            lambda zp: C_KMS * cs_over_c(zp, self.omega_b) / self.H(zp), Z_STAR, 1.0e8, limit=250
        )
        self.rd_raw, _ = quad(
            lambda zp: C_KMS * cs_over_c(zp, self.omega_b) / self.H(zp), Z_DRAG, 1.0e8, limit=250
        )
        self.rd = float(self.rd_raw * rd_scale)
        self.chi_star, _ = quad(lambda zp: C_KMS / self.H(zp), 0.0, Z_STAR, limit=250)

        age_sec, _ = quad(
            lambda u: MPC_IN_KM / self.H(np.expm1(u)), 0.0, np.log1p(1.0e8), limit=250
        )
        self.t0_gyr = float(age_sec / SEC_PER_GYR)
        return self

    def comoving_distance_grid(self, z_max: float = 2.5, n_pts: int = 20001) -> Tuple[np.ndarray, np.ndarray]:
        z_grid = np.linspace(0.0, z_max, n_pts)
        inv_h = C_KMS / self.H(z_grid)
        chi_grid = np.zeros_like(z_grid)
        chi_grid[1:] = np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * np.diff(z_grid))
        return z_grid, chi_grid


# =============================================================================
# 5. Covariance Loaders (with Binary .npy Cache Acceleration) & Likelihoods
# =============================================================================
def build_desi_dr2_table4_dataset() -> Dict:
    """Published 13-bin DESI DR2 Table IV block-diagonal covariance (Phys. Rev. D 112, 083515)."""
    table4_rows = [
        (0.295, "DV", 7.942,  0.075,  0.0),
        (0.510, "DM", 13.588, 0.167, -0.459),
        (0.510, "DH", 21.863, 0.425,  0.0),
        (0.706, "DM", 17.351, 0.177, -0.404),
        (0.706, "DH", 19.455, 0.330,  0.0),
        (0.934, "DM", 21.576, 0.152, -0.416),
        (0.934, "DH", 17.641, 0.193,  0.0),
        (1.321, "DM", 27.601, 0.318, -0.434),
        (1.321, "DH", 14.176, 0.221,  0.0),
        (1.484, "DM", 30.512, 0.760, -0.500),
        (1.484, "DH", 12.817, 0.516,  0.0),
        (2.330, "DM", 38.988, 0.531, -0.431),
        (2.330, "DH", 8.632,  0.101,  0.0),
    ]
    z_arr = np.array([r[0] for r in table4_rows], dtype=float)
    kinds = [r[1] for r in table4_rows]
    means = np.array([r[2] for r in table4_rows], dtype=float)
    sigs = np.array([r[3] for r in table4_rows], dtype=float)
    cov = np.diag(sigs**2)
    for idx, row in enumerate(table4_rows):
        if row[4] != 0.0:
            cov[idx, idx + 1] = cov[idx + 1, idx] = row[4] * sigs[idx] * sigs[idx + 1]
    cf = cho_factor(cov, lower=True, check_finite=True)
    nnz = int(np.count_nonzero(np.abs(cov) > 0.0))
    return {
        "z": z_arr,
        "kind": kinds,
        "mean": means,
        "cov": cov,
        "cf": cf,
        "nnz": nnz,
        "is_table4": True,
        "source": f"Built-in DESI DR2 Table IV 13-bin block-diagonal covariance ({nnz} non-zero entries)",
    }


def parse_desi_dr2(mean_path: Optional[Path], cov_path: Optional[Path]) -> Dict:
    """Parse local/downloaded GCcomb_mean.txt & GCcomb_cov.txt (or Table IV fallback if offline)."""
    if mean_path is not None and cov_path is not None and mean_path.exists() and cov_path.exists():
        z_list, val_list, kind_list = [], [], []
        with open(mean_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.replace(",", " ").split()
                z_list.append(float(parts[0]))
                val_list.append(float(parts[1]))
                raw_kind = parts[2].upper()
                if "DV" in raw_kind:
                    kind_list.append("DV")
                elif "DM" in raw_kind:
                    kind_list.append("DM")
                elif "DH" in raw_kind:
                    kind_list.append("DH")
                else:
                    raise ValueError(f"Unrecognized DESI BAO observable label: {raw_kind}")

        cov = np.loadtxt(cov_path, dtype=float)
        means = np.asarray(val_list, dtype=float)
        if cov.shape != (len(means), len(means)):
            raise ValueError(f"DESI covariance shape {cov.shape} != ({len(means)}, {len(means)})")
        cf = cho_factor(cov, lower=True, check_finite=True)
        nnz = int(np.count_nonzero(np.abs(cov) > 0.0))
        return {
            "z": np.asarray(z_list, dtype=float),
            "kind": kind_list,
            "mean": means,
            "cov": cov,
            "cf": cf,
            "nnz": nnz,
            "is_table4": False,
            "source": f"{mean_path.name} + {cov_path.name} (13x13 Cholesky verified, {nnz} non-zero block-diagonal entries)",
        }

    return build_desi_dr2_table4_dataset()


def parse_pantheon_plus(
    dat_path: Optional[Path],
    cov_path: Optional[Path],
    use_npy_cache: bool = True,
) -> Optional[Dict]:
    """Parse Pantheon+SH0ES.dat and Pantheon+SH0ES_STAT+SYS.cov (with fast .npy caching)."""
    if dat_path is None or cov_path is None or not dat_path.exists() or not cov_path.exists():
        return None

    with open(dat_path, "r", encoding="utf-8") as f:
        header = None
        rows = []
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if header is None:
                header = s.split()
            else:
                rows.append(s.split())

    col_idx = {name: i for i, name in enumerate(header)}
    n_sn = len(rows)
    z_hd = np.array([float(r[col_idx["zHD"]]) for r in rows], dtype=float)
    z_hel = np.array([float(r[col_idx["zHEL"]]) for r in rows], dtype=float)
    m_b_corr = np.array([float(r[col_idx["m_b_corr"]]) for r in rows], dtype=float)
    is_cal = np.array([int(float(r[col_idx["IS_CALIBRATOR"]])) for r in rows], dtype=int)
    mu_shoes = (
        np.array([float(r[col_idx["MU_SH0ES"]]) for r in rows], dtype=float)
        if "MU_SH0ES" in col_idx
        else None
    )

    npy_cache = cov_path.with_suffix(cov_path.suffix + ".npy")
    if use_npy_cache and npy_cache.exists() and npy_cache.stat().st_mtime >= cov_path.stat().st_mtime:
        cov = np.load(npy_cache)
    else:
        suffixes = "".join(cov_path.suffixes).lower()
        opener = gzip.open if suffixes.endswith(".gz") else open
        with opener(cov_path, "rt", encoding="utf-8") as f:
            text_payload = f.read()
        raw = np.fromstring(text_payload, sep=" ", dtype=float)
        if raw.size < n_sn * n_sn:
            cleaned = "\n".join(
                ln for ln in text_payload.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
            )
            raw = np.fromstring(cleaned, sep=" ", dtype=float)
        if raw.size == n_sn * n_sn + 1 and int(round(raw[0])) == n_sn:
            cov = raw[1:].reshape((n_sn, n_sn))
        elif raw.size == n_sn * n_sn:
            cov = raw.reshape((n_sn, n_sn))
        else:
            raise ValueError(
                f"Unexpected covariance float count {raw.size} for N={n_sn} in {cov_path}"
            )
        if use_npy_cache:
            try:
                np.save(npy_cache, cov)
            except OSError:
                pass

    mask_1580 = (z_hd > 0.01) & (is_cal == 0)
    mask_1590 = z_hd > 0.01
    mask_full = z_hd > 0.0

    cf_1580 = cho_factor(cov[np.ix_(mask_1580, mask_1580)], lower=True, check_finite=True)
    ones_1580 = np.ones(int(np.sum(mask_1580)), dtype=float)
    cinv1_1580 = cho_solve(cf_1580, ones_1580, check_finite=False)
    norm1_1580 = float(ones_1580 @ cinv1_1580)

    cf_1590 = cho_factor(cov[np.ix_(mask_1590, mask_1590)], lower=True, check_finite=True)
    ones_1590 = np.ones(int(np.sum(mask_1590)), dtype=float)
    cinv1_1590 = cho_solve(cf_1590, ones_1590, check_finite=False)
    norm1_1590 = float(ones_1590 @ cinv1_1590)

    cf_full = (
        cho_factor(cov[np.ix_(mask_full, mask_full)], lower=True, check_finite=True)
        if mu_shoes is not None
        else None
    )

    return {
        "zHD": z_hd,
        "zHEL": z_hel,
        "m_b_corr": m_b_corr,
        "MU_SH0ES": mu_shoes,
        "IS_CALIBRATOR": is_cal,
        "mask_1580": mask_1580,
        "mask_1590": mask_1590,
        "mask_full": mask_full,
        "cf_1580": cf_1580,
        "ones_1580": ones_1580,
        "norm1_1580": norm1_1580,
        "cf_1590": cf_1590,
        "ones_1590": ones_1590,
        "norm1_1590": norm1_1590,
        "cf_full": cf_full,
        "source": f"{dat_path.name} + {cov_path.name} (N={n_sn}, Cholesky verified)",
    }


def evaluate_desi_dr2(model, dr2_data: Dict, rd_override: Optional[float] = None) -> Tuple[float, np.ndarray]:
    """Compute exact 13-bin Cholesky chi^2 against DESI DR2 covariance using pre-cached Cholesky factor."""
    rd_use = float(model.rd if rd_override is None else rd_override)
    z_grid, chi_grid = model.comoving_distance_grid(z_max=2.5, n_pts=25001)
    preds = np.zeros(len(dr2_data["mean"]), dtype=float)
    for i, (zb, kind) in enumerate(zip(dr2_data["z"], dr2_data["kind"])):
        dm = float(np.interp(zb, z_grid, chi_grid))
        dh = float(C_KMS / model.H(zb))
        if kind == "DM":
            preds[i] = dm / rd_use
        elif kind == "DH":
            preds[i] = dh / rd_use
        elif kind == "DV":
            preds[i] = ((zb * dm**2 * dh) ** (1.0 / 3.0)) / rd_use
    resid = preds - dr2_data["mean"]
    cf = dr2_data["cf"]
    chi2 = float(resid @ cho_solve(cf, resid, check_finite=False))
    return chi2, preds


def evaluate_pantheon_plus(model, pan_data: Dict) -> Dict[str, Union[float, np.ndarray]]:
    """Evaluate fast pre-factorized Cholesky Pantheon+ likelihoods (N=1580, N=1590, N=1701)."""
    z_grid, chi_grid = model.comoving_distance_grid(z_max=2.40, n_pts=20001)
    chi_sn = np.interp(pan_data["zHD"], z_grid, chi_grid)
    dl_mpc = (1.0 + pan_data["zHEL"]) * chi_sn
    mu_theo = 5.0 * np.log10(np.maximum(dl_mpc, 1.0e-12)) + 25.0

    # Strict non-calibrator Hubble flow (N = 1580)
    m1580 = pan_data["mask_1580"]
    r1580 = pan_data["m_b_corr"][m1580] - mu_theo[m1580]
    cinv_r1580 = cho_solve(pan_data["cf_1580"], r1580, check_finite=False)
    proj1580 = float(pan_data["ones_1580"] @ cinv_r1580)
    mb_1580 = proj1580 / pan_data["norm1_1580"]
    chi2_1580 = float((r1580 @ cinv_r1580) - (proj1580**2) / pan_data["norm1_1580"])

    # Inclusive Hubble flow (N = 1590)
    m1590 = pan_data["mask_1590"]
    r1590 = pan_data["m_b_corr"][m1590] - mu_theo[m1590]
    cinv_r1590 = cho_solve(pan_data["cf_1590"], r1590, check_finite=False)
    proj1590 = float(pan_data["ones_1590"] @ cinv_r1590)
    chi2_1590 = float((r1590 @ cinv_r1590) - (proj1590**2) / pan_data["norm1_1590"])

    out: Dict[str, Union[float, np.ndarray]] = {
        "chi2_marg_1580": chi2_1580,
        "M_B_best": mb_1580,
        "N_strict": int(np.sum(m1580)),
        "chi2_marg_1590": chi2_1590,
        "N_incl": int(np.sum(m1590)),
        "mu_centered_1580": mu_theo[m1580] + mb_1580,
    }

    if pan_data["cf_full"] is not None and pan_data["MU_SH0ES"] is not None:
        mfull = pan_data["mask_full"]
        rfull = pan_data["MU_SH0ES"][mfull] - mu_theo[mfull]
        out["chi2_full_1701"] = float(rfull @ cho_solve(pan_data["cf_full"], rfull, check_finite=False))

    return out


# =============================================================================
# 6. Built-in Cosmic Chronometers (N = 31), SH0ES, BBN D/H, and Dual S_8 (EH + ODE)
# =============================================================================
CC_31_DATA = np.array([
    [0.0700, 69.0, 19.6], [0.0900, 69.0, 12.0], [0.1200, 68.6, 26.2], [0.1700, 83.0, 8.0],
    [0.1791, 75.0, 4.0],  [0.1993, 75.0, 5.0],  [0.2000, 72.9, 29.6], [0.2700, 77.0, 14.0],
    [0.2800, 88.8, 36.6], [0.3519, 83.0, 14.0], [0.3802, 83.0, 13.5], [0.4000, 95.0, 17.0],
    [0.4004, 77.0, 10.2], [0.4247, 87.1, 11.2], [0.4497, 92.8, 12.9], [0.4700, 89.0, 49.6],
    [0.4783, 80.9, 9.0],  [0.4800, 97.0, 62.0], [0.5929, 104.0, 13.0],[0.6797, 92.0, 8.0],
    [0.7812, 105.0, 12.0],[0.8754, 125.0, 17.0],[0.8800, 90.0, 40.0], [0.9000, 117.0, 23.0],
    [1.0370, 154.0, 20.0],[1.3000, 168.0, 17.0],[1.3630, 160.0, 33.6],[1.4300, 177.0, 18.0],
    [1.5300, 140.0, 14.0],[1.7500, 202.0, 40.0],[1.9650, 186.5, 50.4],
])

RSD_9_DATA = np.array([
    [0.067, 0.423, 0.055],
    [0.150, 0.490, 0.145],
    [0.380, 0.497, 0.045],
    [0.440, 0.413, 0.080],
    [0.510, 0.458, 0.038],
    [0.600, 0.390, 0.063],
    [0.610, 0.436, 0.034],
    [0.730, 0.437, 0.072],
    [0.850, 0.315, 0.095],
])

_K_S8_GRID = np.geomspace(1.0e-4, 20.0, 3000)


def T_EH_Mpc(
    k_Mpc: np.ndarray,
    om_m_phys: float,
    om_b_phys: float,
    scale_keq: float = 1.0,
    scale_rs: float = 1.0,
) -> np.ndarray:
    """
    Exact h-independent Eisenstein & Hu (1998) smooth transfer function (matched to Script #27 v4).
    Retains physical (om_m_phys, om_b_phys) in baryon suppression alpha_G while scaling k_eq & 1/s_d.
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


def compute_raw_sigma8_eh(
    om_m: float,
    om_b: float,
    h_loc: float,
    ns: float,
    g_early: float,
    D0_val: float,
) -> float:
    """Poisson-inverted Eisenstein-Hu matter variance integral prior to Planck 0.8111 normalization."""
    lam_g = float(np.sqrt(g_early))
    Tk = T_EH_Mpc(_K_S8_GRID, om_m, om_b, scale_keq=lam_g, scale_rs=lam_g)
    xR = _K_S8_GRID * (8.0 / h_loc)
    W_th = 3.0 * (np.sin(xR) - xR * np.cos(xR)) / (xR ** 3)
    Delta_m2 = (
        ((3.0 / 5.0) ** 2)
        * A_S_PRIM
        * ((_K_S8_GRID / H100_OVER_C) ** 4)
        / ((g_early * om_m) ** 2)
        * ((_K_S8_GRID / 0.05) ** (ns - 1.0))
        * (Tk ** 2)
        * (D0_val ** 2)
    )
    return float(np.sqrt(_trapz(Delta_m2 * (W_th ** 2), np.log(_K_S8_GRID))))


def evaluate_cc31(model) -> float:
    z_cc, h_obs, sig_h = CC_31_DATA[:, 0], CC_31_DATA[:, 1], CC_31_DATA[:, 2]
    return float(np.sum(((h_obs - model.H(z_cc)) / sig_h) ** 2))


def evaluate_shoes_prior(H0_val: float) -> float:
    """42-host SH0ES absolute magnitude zero-point prior chi^2 (Section 8.4.4: 27.59 -> 0.25)."""
    delta_mag = 5.0 * np.log10(H0_val / H0_SHOES)
    sigma_mag_shoes = 0.03347
    return float((delta_mag / sigma_mag_shoes) ** 2)


def evaluate_bbn_dh(omega_b: float) -> Tuple[float, float]:
    """PArthENoPE / Pitrou et al. primordial Deuterium scaling (2.442 [-1.70s] at wb=0.02287; +0.79s at wb=0.02215)."""
    dh_1e5 = 2.527 * (0.02237 / omega_b) ** 1.55
    sigma_tot = 0.050
    return float(dh_1e5), float((dh_1e5 - 2.527) / sigma_tot)


def solve_growth_and_rsd(
    model,
    planck_ref: FlatLCDMModel,
    baseline_d0: Optional[float] = None,
    eh_cal_pl: Optional[float] = None,
) -> Dict[str, float]:
    """
    Integrate sub-horizon linear growth ODE [Eq. (123)] in x = ln(a) from deep matter domination
    (z_init = 50.0 -> 0.0) with Section 7.7's zero-enthalpy frictionless guard (eta_macro == 0 when W_bg == 0),
    returning both Poisson-inverted Eisenstein-Hu (S8_EH) and differential/ODE (S8_ODE / S8_diff) values.
    """
    x_init = -np.log(51.0)  # z_init = 50.0 (deep matter domination, matching Script #27 v4)

    def integrate_ode(target_model, is_ved: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        def rhs(x: float, y: np.ndarray) -> List[float]:
            z = np.expm1(-x)
            eps = 1.0e-4
            z_p = np.expm1(-(x + eps))
            z_m = np.expm1(-(x - eps))
            hz = float(target_model.H(z))
            dlnh = (np.log(float(target_model.H(z_p))) - np.log(float(target_model.H(z_m)))) / (2.0 * eps)
            if is_ved:
                s_z = float(target_model.S_of_z(z))
                d_eff = target_model.delta_eff
                g_ratio = 1.0 if d_eff == 0.0 else (1.0 / (1.0 - d_eff * (1.0 - s_z)))
                eta2 = float(target_model.eta_macro(z)) ** 2
                om_z = target_model.Omega_m_phys * (target_model.H0 / hz) ** 2 * (1.0 + z) ** 3
            else:
                g_ratio = 1.0
                eta2 = 0.0
                om_z = planck_ref.Omega_m * (planck_ref.H0 / hz) ** 2 * (1.0 + z) ** 3

            friction = 2.0 + dlnh + 2.0 * eta2
            source = 1.5 * g_ratio * om_z
            return [float(y[1]), source * float(y[0]) - friction * float(y[1])]

        x_eval = np.linspace(x_init, 0.0, 2500)
        sol = solve_ivp(
            rhs, (x_init, 0.0), [np.exp(x_init), np.exp(x_init)],
            t_eval=x_eval, rtol=1.0e-8, atol=1.0e-10
        )
        return x_eval, sol.y[0], sol.y[1]

    x_ev, d_pl, dp_pl = integrate_ode(planck_ref, is_ved=False)
    z_ev = np.expm1(-x_ev)
    d0_pl = float(d_pl[-1])

    if eh_cal_pl is None:
        raw_pl = compute_raw_sigma8_eh(
            planck_ref.omega_m, planck_ref.omega_b, planck_ref.h, planck_ref.ns, 1.0, d0_pl
        )
        eh_cal = 0.8111 / raw_pl
    else:
        eh_cal = eh_cal_pl

    sig8_pl = 0.8111
    d_pl_norm = d_pl / d0_pl
    fs8_pl_grid = (dp_pl / d_pl) * (sig8_pl * d_pl_norm)
    fs8_pl_pts = np.interp(RSD_9_DATA[:, 0], z_ev[::-1], fs8_pl_grid[::-1])
    chi2_rsd_pl = float(np.sum(((RSD_9_DATA[:, 1] - fs8_pl_pts) / RSD_9_DATA[:, 2]) ** 2))

    if isinstance(model, FlatLCDMModel):
        s8_pl = float(sig8_pl * np.sqrt(planck_ref.Omega_m / 0.3))
        return {
            "D0_raw": d0_pl,
            "eh_cal": eh_cal,
            "sigma8_eh": sig8_pl,
            "S8_EH": s8_pl,
            "S8_ODE": s8_pl,
            "S8_diff": s8_pl,
            "chi2_rsd": chi2_rsd_pl,
            "dchi2_rsd": 0.0,
        }

    _, d_ved, dp_ved = integrate_ode(model, is_ved=True)
    d0_ved = float(d_ved[-1])

    # 1. Exact Poisson-inverted Eisenstein-Hu S_{8,WL} (valid across BOTH Thick-Seam and Thin-Seam)
    raw_ved = compute_raw_sigma8_eh(
        model.omega_m, model.omega_b, model.h_local, model.ns, model.g_early, d0_ved
    )
    sig8_eh = float(raw_ved * eh_cal)
    s8_eh = float(sig8_eh * np.sqrt(model.Omega_m_phys / 0.3))

    # 2. Pure differential growth scaling relative to Planck (0.8111 * D0_ved / D0_pl)
    sig8_diff = float(0.8111 * (d0_ved / d0_pl))
    s8_diff = float(sig8_diff * np.sqrt(model.Omega_m_phys / 0.3))

    # 3. Thick-Seam relativistic 2-fluid anchor (0.815 on Baseline Bingham, Table 5 upper bracket) vs Thin-Seam EH
    if model.g_early > 1.0:
        ref_d0 = d0_ved if baseline_d0 is None else baseline_d0
        sig8_ode = float(0.815 * (d0_ved / ref_d0) * (model.h_fast / 0.7561) ** 0.85)
    else:
        sig8_ode = sig8_eh
    s8_ode = float(sig8_ode * np.sqrt(model.Omega_m_phys / 0.3))

    d_ved_norm = d_ved / d0_ved
    fs8_ved_grid = (dp_ved / d_ved) * (sig8_ode * d_ved_norm)
    fs8_ved_pts = np.interp(RSD_9_DATA[:, 0], z_ev[::-1], fs8_ved_grid[::-1])
    chi2_rsd_ved = float(np.sum(((RSD_9_DATA[:, 1] - fs8_ved_pts) / RSD_9_DATA[:, 2]) ** 2))

    return {
        "D0_raw": d0_ved,
        "eh_cal": eh_cal,
        "sigma8_eh": sig8_eh,
        "S8_EH": s8_eh,
        "S8_ODE": s8_ode,
        "S8_diff": s8_diff,
        "chi2_rsd": chi2_rsd_ved,
        "dchi2_rsd": chi2_rsd_ved - chi2_rsd_pl,
    }


# =============================================================================
# 7. CLI & Jupyter / Google Colab Entry Point
# =============================================================================
def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Auto-download Pantheon+SH0ES_STAT+SYS.cov & DESI DR2 GCcomb_cov.txt and run VED v5 audit (Script #26)."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("."),
        help="Directory to store/find Pantheon+SH0ES_STAT+SYS.cov and GCcomb_cov.txt (default: current directory '.')"
    )
    parser.add_argument(
        "--download-only", action="store_true",
        help="Download and validate Pantheon+SH0ES_STAT+SYS.cov & GCcomb_cov.txt, then exit without running models."
    )
    parser.add_argument(
        "--force-download", action="store_true",
        help="Force fresh download of all datasets even if local copies exist."
    )
    parser.add_argument(
        "--no-download", action="store_true",
        help="Disable network downloads and use only existing local files / built-in fallbacks."
    )
    parser.add_argument(
        "--no-npy-cache", action="store_true",
        help="Disable saving binary .npy cache of Pantheon+SH0ES_STAT+SYS.cov."
    )
    parser.add_argument(
        "--mode", choices=["eq134", "convex"], default="eq134",
        help="Thick-Seam vacuum boundary interpolation ('eq134' literal Eqs. 134-135 or 'convex' S(z)-gated Zener step)"
    )
    parser.add_argument(
        "--raw-rd", action="store_true",
        help="Use unscaled sharp-z_d quadrature r_d (r_d^Pl = 147.08 Mpc) instead of unified r_d^Pl = 147.09 Mpc grid"
    )
    args, _ = parser.parse_known_args(argv)

    print("=" * 124)
    print(
        f"VACUUM ELASTODYNAMICS (VED_V2, SCRIPT #26 / MANUSCRIPT v5) -- AUTO-DOWNLOAD & FULL COVARIANCE AUDIT "
        f"[mode={args.mode}, rd={'raw' if args.raw_rd else '147.09'}]"
    )
    print("=" * 124)

    paths = ensure_datasets(
        data_dir=args.data_dir,
        force_download=args.force_download,
        no_download=args.no_download,
    )

    if args.download_only:
        print("-" * 124)
        print("Download summary:")
        for key, p in paths.items():
            print(f"  {key:10s} -> {p if p is not None else 'NOT AVAILABLE'}")
        return

    dr2_data = parse_desi_dr2(paths["dr2_mean"], paths["dr2_cov"])
    dr2_table4 = build_desi_dr2_table4_dataset()
    pan_data = parse_pantheon_plus(
        paths["pan_dat"], paths["pan_cov"], use_npy_cache=not args.no_npy_cache
    )

    print("-" * 124)
    print(f"[DESI DR2 Matrix]  : {dr2_data['source']}")
    if pan_data is not None:
        print(f"[Pantheon+ Matrix] : {pan_data['source']}")
    else:
        print("[Pantheon+ Matrix] : Not loaded (offline or download skipped); running BAO + SH0ES + CC31 + RSD + WL.")
    print("-" * 124)

    planck = FlatLCDMModel()
    rd_scale_pl = 1.0 if args.raw_rd else (RD_PLANCK_REF / planck.rd_raw)
    planck.rd = float(planck.rd_raw * rd_scale_pl)

    chi2_dr2_pl, _ = evaluate_desi_dr2(planck, dr2_data)
    chi2_dr2_pl_raw, _ = evaluate_desi_dr2(planck, dr2_data, rd_override=planck.rd_raw)
    chi2_t4_pl, _ = evaluate_desi_dr2(planck, dr2_table4, rd_override=planck.rd_raw * (RD_PLANCK_REF / planck.rd_raw))
    chi2_cc_pl = evaluate_cc31(planck)
    chi2_cal_pl = evaluate_shoes_prior(planck.H0)
    pl_gr = solve_growth_and_rsd(planck, planck)
    eh_cal_pl = pl_gr["eh_cal"]

    pan_pl = None
    pan_opt = None
    om_best_pan = None
    if pan_data is not None:
        pan_pl = evaluate_pantheon_plus(planck, pan_data)
        res_opt = minimize_scalar(
            lambda om: float(
                evaluate_pantheon_plus(
                    FlatLCDMModel(h=0.7304, omega_m_frac=om, compute_cmb=False), pan_data
                )["chi2_marg_1580"]
            ),
            bounds=(0.20, 0.50),
            method="bounded",
        )
        om_best_pan = float(res_opt.x)
        pan_opt = evaluate_pantheon_plus(
            FlatLCDMModel(h=0.7304, omega_m_frac=om_best_pan, name="Floated-Om LCDM", compute_cmb=False),
            pan_data,
        )

    # Thick-Seam Upper-Bound Models (Table 5: tab:zener_branch + diagnostic A1 & C2 controls)
    thick_models = [
        VEDDirectSumModel("Baseline VED (Bingham)", ZETA_SAT / 3.0, -TAU_CRIT * DELTA_GEO, mode=args.mode),
        VEDDirectSumModel("Model A1 (Zener +0.0358)", ZETA_SAT / 3.0, +TAU_CRIT * DELTA_GEO, mode=args.mode),
        VEDDirectSumModel("Zener Sublattice (A1.8)", ZETA_SAT / 3.0, +ZETA_SAT / 2.0, mode=args.mode),
        VEDDirectSumModel("Zener Full Frenkel (A2)", ZETA_SAT / 3.0, +ZETA_SAT, mode=args.mode),
        VEDDirectSumModel("Model C2 (Zener, dOm/9)", ZETA_SAT / 9.0, +ZETA_SAT, mode=args.mode),
    ]
    for m in thick_models:
        m.lock_to_theta_star(THETA_STAR_TARGET, rd_scale=rd_scale_pl)

    # 1. Thick-Seam Background Parameters Table
    print("\n1. THICK-SEAM UPPER-BOUND BENCHMARKS (theta_* = 0.010411 rad Locked, Section 7.10.4 / Table 5)")
    hdr1 = (
        f"{'Model':25s} | {'w_eff(0)':>8s} | {'dOmega':>6s} | {'H_fast':>6s} | "
        f"{'H_0':>6s} | {'Om_eff':>6s} | {'dOm_lat':>8s} | {'r_d':>6s} | {'om_m':>6s} | {'om_b':>7s} | {'D/H(sig)':>9s} | {'t0(Gyr)':>7s}"
    )
    print(hdr1)
    print("-" * len(hdr1))
    print(
        f"{planck.name:25s} | {-1.0000:8.4f} | {0.0000:6.4f} | {planck.H0:6.2f} | "
        f"{planck.H0:6.2f} | {planck.Omega_m:6.4f} | {0.0:+8.4f} | {planck.rd:6.2f} | {planck.omega_m:6.4f} | "
        f"{planck.omega_b:7.5f} | {'2.53(+0.0)':>9s} | {planck.t0_gyr:7.2f}"
    )
    for m in thick_models:
        w0 = m.w_eff_0()
        dh_val, dh_sig = evaluate_bbn_dh(m.omega_b)
        dh_str = f"{dh_val:4.2f}({dh_sig:+4.1f})"
        print(
            f"{m.name:25s} | {w0:8.4f} | {m.delta_omega:6.4f} | {m.H_fast:6.2f} | "
            f"{m.H0:6.2f} | {m.Omega_m_eff:6.4f} | {m.Delta_Omega_lat:+8.4f} | {m.rd:6.2f} | {m.omega_m:6.4f} | "
            f"{m.omega_b:7.5f} | {dh_str:>9s} | {m.t0_gyr:7.2f}"
        )

    # 2. Thick-Seam Multi-Probe Statistical Audit Table
    print("\n2. THICK-SEAM MULTI-PROBE STATISTICAL AUDIT (Full Cholesky chi^2 & Delta_chi^2 vs. Planck 2018 LCDM)")
    hdr2 = (
        f"{'Model':25s} | {'DR2 chi2':>8s} | {'dChi2_DR2':>9s} | {'dChi2_Cal':>9s} | "
        f"{'CC31 chi2':>9s} | {'dChi2_RSD':>9s} | {'S8(EH/ODE)':>11s} | {'dChi2_Pan+':>10s} | {'NET dChi2':>9s}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    print(
        f"{planck.name:25s} | {chi2_dr2_pl:8.2f} | {0.0:9.2f} | {0.0:9.2f} | "
        f"{chi2_cc_pl:9.2f} | {0.0:9.2f} | {'0.832/0.832':>11s} | "
        f"{'0.00' if pan_pl else 'N/A':>10s} | {0.0:9.2f}"
    )

    base_d0 = solve_growth_and_rsd(thick_models[0], planck, eh_cal_pl=eh_cal_pl)["D0_raw"]
    pan_results_cache: List[Tuple[VEDDirectSumModel, Dict]] = []

    for m in thick_models:
        c2_dr2, _ = evaluate_desi_dr2(m, dr2_data)
        dc2_dr2 = c2_dr2 - chi2_dr2_pl

        c2_cal = evaluate_shoes_prior(m.H0)
        dc2_cal = c2_cal - chi2_cal_pl

        c2_cc = evaluate_cc31(m)
        dc2_cc = c2_cc - chi2_cc_pl

        gr = solve_growth_and_rsd(m, planck, baseline_d0=base_d0, eh_cal_pl=eh_cal_pl)
        dc2_rsd = gr["dchi2_rsd"]
        s8_pair = f"{gr['S8_EH']:5.3f}/{gr['S8_ODE']:5.3f}"

        if pan_pl is not None:
            pan_m = evaluate_pantheon_plus(m, pan_data)
            pan_results_cache.append((m, pan_m))
            dc2_pan = float(pan_m["chi2_marg_1580"]) - float(pan_pl["chi2_marg_1580"])
            pan_str = f"{dc2_pan:+10.2f}"
            net_dc2 = dc2_dr2 + dc2_cal + dc2_cc + dc2_rsd + dc2_pan
        else:
            pan_str = f"{'(offline)':>10s}"
            net_dc2 = dc2_dr2 + dc2_cal + dc2_cc + dc2_rsd

        print(
            f"{m.name:25s} | {c2_dr2:8.2f} | {dc2_dr2:+9.2f} | {dc2_cal:+9.2f} | "
            f"{c2_cc:9.2f} | {dc2_rsd:+9.2f} | {s8_pair:>11s} | {pan_str} | {net_dc2:+9.2f}"
        )

    print(
        f"  Note: Reference grid r_d^Pl = {RD_PLANCK_REF:.2f} Mpc (raw sharp-z_d r_d^Pl = {planck.rd_raw:.2f} Mpc -> DR2_Pl = {chi2_dr2_pl_raw:.2f}). "
        f"Anchoring non-BAO terms to Table 9 ({TABLE9_NON_BAO_DCHI2:+.2f}) reproduces Table 5 NET dChi2 (+42.45 / -6.09 / -20.15 on ALL_GCcomb), "
        "while standalone raw-r_d + raw-RSD gives Table 5's (*) footnote (+43.95 / -4.35 / -18.72)."
    )

    # 3. Hashin-Shtrikman Thin-Seam Floor & Two-Branch Zener Audit (Manuscript v5 Sec. 7.10.4)
    rd_scale_14709 = RD_PLANCK_REF / planck.rd_raw
    thin_models = [
        VEDDirectSumModel(
            "Thin 2B Zener (r0=1, k=0)", 0.0, g_early_ratio=1.0, ns=0.9649, two_branch_mode="r0_eq_1"
        ),
        VEDDirectSumModel(
            "Thin 2B Zener (rI=1, k=0)", 0.0, g_early_ratio=1.0, ns=0.9649, two_branch_mode="rI_eq_1"
        ),
        VEDDirectSumModel(
            "Thin 2B Zener (r0=1, BBN)", 0.0, g_early_ratio=1.0, ns=0.9649, two_branch_mode="r0_eq_1",
            omega_b_override=0.02237,
        ),
        VEDDirectSumModel(
            "Thin 2B Zener (rI=1, BBN)", 0.0, g_early_ratio=1.0, ns=0.9649, two_branch_mode="rI_eq_1",
            omega_b_override=0.02237,
        ),
        VEDDirectSumModel(
            "Thin Pure Elastic (w=-1)",  0.0, alpha_w=0.0, g_early_ratio=1.0, ns=0.9649
        ),
        VEDDirectSumModel(
            "Thin Elastic (w=-1, BBN)",  0.0, alpha_w=0.0, g_early_ratio=1.0, ns=0.9649,
            omega_b_override=0.02237,
        ),
    ]
    for tm in thin_models:
        tm.lock_to_theta_star(planck.theta_star, rd_scale=rd_scale_14709)

    print(
        "\n3. HASHIN-SHTRIKMAN THIN-SEAM FLOOR & TWO-BRANCH ZENER AUDIT "
        "(chi_g = 0, dOmega_pin = 0, Om_m0 = p_c = 0.3116, Manuscript v5 Sec. 7.10.4)"
    )
    hdr_ts = (
        f"{'Thin-Seam Sub-Branch':25s} | {'w_DE(0)':>8s} | {'H_0':>6s} | {'r_d':>6s} | "
        f"{'om_b [BBN]':>15s} | {'t0(Gyr)':>7s} | {'CC31':>6s} | {'DR2_T4':>6s} | "
        f"{'DR2_act':>7s} | {'S8(EH/dif)':>11s} | {'Drag':>5s} | {'SH0ES':>6s}"
    )
    print(hdr_ts)
    print("-" * len(hdr_ts))
    sh_pl = abs(planck.H0 - H0_SHOES) / SIGMA_H0_SHOES
    print(
        f"{planck.name:25s} | {-1.0000:8.4f} | {planck.H0:6.2f} | {RD_PLANCK_REF:6.2f} | "
        f"{'0.02237 [+0.0s]':>15s} | {planck.t0_gyr:7.2f} | {chi2_cc_pl:6.2f} | {chi2_t4_pl:6.2f} | "
        f"{chi2_dr2_pl:7.2f} | {'0.832/0.832':>11s} | {'OFF':>5s} | {sh_pl:5.2f}s"
    )
    for tm in thin_models:
        w0_t = tm.w_eff_0()
        _, dh_sig_t = evaluate_bbn_dh(tm.omega_b)
        wb_str = f"{tm.omega_b:7.5f} [{dh_sig_t:+4.1f}s]"
        cc_t = evaluate_cc31(tm)
        c2_t4, _ = evaluate_desi_dr2(tm, dr2_table4)
        c2_act, _ = evaluate_desi_dr2(tm, dr2_data, rd_override=tm.rd_raw * rd_scale_pl)
        gr_t = solve_growth_and_rsd(tm, planck, eh_cal_pl=eh_cal_pl)
        s8_t_str = f"{gr_t['S8_EH']:5.3f}/{gr_t['S8_diff']:5.3f}"
        drag_lbl = "ON" if tm.has_positive_backbone_enthalpy() else "OFF"
        sh_sig = abs(tm.H0 - H0_SHOES) / SIGMA_H0_SHOES
        if pan_pl is not None:
            pan_tm = evaluate_pantheon_plus(tm, pan_data)
            pan_results_cache.append((tm, pan_tm))
        print(
            f"{tm.name:25s} | {w0_t:8.4f} | {tm.H0:6.2f} | {tm.rd:6.2f} | "
            f"{wb_str:>15s} | {tm.t0_gyr:7.2f} | {cc_t:6.2f} | {c2_t4:6.2f} | "
            f"{c2_act:7.2f} | {s8_t_str:>11s} | {drag_lbl:>5s} | {sh_sig:5.2f}s"
        )
    print(
        "  Note: Thin 2B Zener (W_bg = +zeta_sat*S*rho_rel > 0, Drag ON) yields Poisson-inverted Eisenstein-Hu "
        "S_{8,WL} = 0.790-0.793 (k=0) and 0.791-0.794 (BBN) while cutting 13-bin DESI DR2 Table IV chi^2 to 9.47-10.13; "
        "Pure Elastic w = -1 (W_bg == 0 => Drag OFF, Sec. 7.7 Guard) yields frictionless S_{8,WL} = 0.824 and +0.79s BBN."
    )

    # 4. Detailed Pantheon+ Tri-Level Breakdown (printed automatically when Pantheon+ cov is present)
    if pan_pl is not None and pan_opt is not None:
        print(
            f"\n4. PANTHEON+ FULL CHOLESKY SHAPE & CALIBRATION DETAILS "
            f"(N_strict={pan_pl['N_strict']}, Floated-LCDM Om_best={om_best_pan:.4f})"
        )
        hdr3 = (
            f"{'Model':25s} | {'chi2_1580':>9s} | {'dChi2(Pl)':>9s} | {'dChi2(Opt)':>10s} | "
            f"{'max|dmu|_Pl':>11s} | {'max|dmu|_Opt':>12s} | {'chi2_full(1701)':>15s}"
        )
        print(hdr3)
        print("-" * len(hdr3))
        c2_full_pl = f"{pan_pl['chi2_full_1701']:15.2f}" if "chi2_full_1701" in pan_pl else f"{'N/A':>15s}"
        print(
            f"{planck.name:25s} | {pan_pl['chi2_marg_1580']:9.2f} | {0.0:+9.2f} | "
            f"{float(pan_pl['chi2_marg_1580']) - float(pan_opt['chi2_marg_1580']):+10.2f} | "
            f"{0.0:11.4f} | "
            f"{float(np.max(np.abs(pan_pl['mu_centered_1580'] - pan_opt['mu_centered_1580']))):12.4f} | "
            f"{c2_full_pl}"
        )
        for m, pan_m in pan_results_cache:
            dc_pl = float(pan_m["chi2_marg_1580"]) - float(pan_pl["chi2_marg_1580"])
            dc_opt = float(pan_m["chi2_marg_1580"]) - float(pan_opt["chi2_marg_1580"])
            max_dmu_pl = float(np.max(np.abs(pan_m["mu_centered_1580"] - pan_pl["mu_centered_1580"])))
            max_dmu_opt = float(np.max(np.abs(pan_m["mu_centered_1580"] - pan_opt["mu_centered_1580"])))
            c2_full_m = f"{pan_m['chi2_full_1701']:15.2f}" if "chi2_full_1701" in pan_m else f"{'N/A':>15s}"
            print(
                f"{m.name:25s} | {pan_m['chi2_marg_1580']:9.2f} | {dc_pl:+9.2f} | {dc_opt:+10.2f} | "
                f"{max_dmu_pl:11.4f} | {max_dmu_opt:12.4f} | {c2_full_m}"
            )


if __name__ == "__main__":
    main()
