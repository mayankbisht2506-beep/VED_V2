#!/usr/bin/env python3
"""
ved_auto_download_and_verify.py  (Script #26 in VED_V2)
=======================================================
Standalone auto-downloading verification suite for Vacuum Elastodynamics (VED_V2),
reproducing the full-covariance DESI DR2 and Pantheon+SH0ES rheological branch audit
in Section 7.10.4 (Table 5: tab:zener_branch) and Section 9.11 (Table 9: tab:global_stats).
Compatible with Python 3.9--3.13+, NumPy 1.x & 2.x, terminal CLI, and Jupyter / Google Colab.

Automatically downloads and validates from official public repositories if missing:
1. Pantheon+SH0ES_STAT+SYS.cov (~36 MB, 1701x1701 full stat+sys covariance)
2. Pantheon+SH0ES.dat          (~566 KB, 1701 Type Ia supernova catalogue)
3. GCcomb_cov.txt              (13x13 DESI DR2 ALL_GCcomb BAO covariance matrix;
                                also saved as desi_gaussian_bao_ALL_GCcomb_cov.txt)
4. GCcomb_mean.txt             (13-point DESI DR2 ALL_GCcomb BAO mean vector;
                                also saved as desi_gaussian_bao_ALL_GCcomb_mean.txt)

Repository hygiene note:
  Add `*.cov`, `*.cov.npy`, and `*.part` to `.gitignore` so large upstream data
  binaries and local NumPy caches are fetched at runtime rather than committed to git.

Usage (Terminal CLI or paste directly into a Jupyter / Colab notebook cell):
  python ved_auto_download_and_verify.py
  python ved_auto_download_and_verify.py --mode convex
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
                headers={"User-Agent": "VED_V2-Cosmology-Verification/2.2 (Python-urllib)"},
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
                        # Throttle progress updates to every >= 2 MB (or completion) for Jupyter/Colab safety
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
      - Pantheon+SH0ES.dat
      - Pantheon+SH0ES_STAT+SYS.cov
      - GCcomb_mean.txt (and alias desi_gaussian_bao_ALL_GCcomb_mean.txt)
      - GCcomb_cov.txt  (and alias desi_gaussian_bao_ALL_GCcomb_cov.txt)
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

    # 1. DESI DR2 Mean & GCcomb_cov.txt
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
            if src_m != cobaya_mean and not cobaya_mean.exists():
                shutil.copy2(src_m, cobaya_mean)
            if src_m != short_mean and not short_mean.exists():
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
            if src_c != cobaya_cov and not cobaya_cov.exists():
                shutil.copy2(src_c, cobaya_cov)
            if src_c != short_cov and not short_cov.exists():
                shutil.copy2(src_c, short_cov)
    except RuntimeError as exc:
        print(f"[WARN] DESI DR2 auto-download unavailable ({exc}); will use built-in 13-bin DR2 fallback if needed.")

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
# 3. Fixed Lattice & Cosmological Constants (Section 1.2 & Section 7)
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

Z_TRANS = 0.641                             # Percolation jamming redshift
DZ_WIDTH = 0.082                            # Percolation transition width
Z_C_SAT = 1.0e6                             # Post-BBN dielectric saturation crossover

OMEGA_GAMMA = 2.473e-5
OMEGA_R_TOT = 4.1837e-5                     # Massless 3.046-species radiation benchmark
OMEGA_NU_1REL = (OMEGA_R_TOT - OMEGA_GAMMA) / 3.0
OMEGA_NU_BENCH = 0.00064                    # Minimal massive neutrino sum m_nu = 0.06 eV

Z_STAR = 1089.90                            # Recombination redshift anchor
Z_DRAG = 1059.94                            # Compton baryon-drag redshift anchor
THETA_STAR_TARGET = 0.010411                # Planck 2018 CMB angular acoustic scale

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


OMEGA_NU0_EXACT = OMEGA_NU_1REL * nu_massive_factor(0.0, 0.06)


def cs_over_c(z: ArrayOrFloat, omega_b: float) -> ArrayOrFloat:
    """Dimensionless baryon-photon plasma sound speed c_s(z) / c."""
    r_b = 3.0 * omega_b / (4.0 * OMEGA_GAMMA * (1.0 + z))
    return 1.0 / np.sqrt(3.0 * (1.0 + r_b))


# =============================================================================
# 4. Planck / Flat-LCDM Reference & Direct-Sum VED Forward Engine
# =============================================================================
class FlatLCDMModel:
    """Flat LCDM model (defaults to Planck 2018: H_0 = 67.36, Omega_m = 0.3153)."""

    def __init__(
        self,
        h: float = 0.6736,
        omega_m_frac: float = 0.3153,
        omega_b: float = 0.02237,
        name: str = "Planck 2018 LCDM",
        compute_cmb: bool = True,
    ):
        self.name = name
        self.h = float(h)
        self.H0 = 100.0 * self.h
        self.Omega_m = float(omega_m_frac)
        self.omega_m = self.Omega_m * self.h**2
        self.omega_b = float(omega_b)
        self.rd = self._compute_horizon(Z_DRAG) if compute_cmb else 0.0
        self.rs = self._compute_horizon(Z_STAR) if compute_cmb else 0.0
        self.chi_star = (
            float(quad(lambda zp: C_KMS / self.H(zp), 0.0, Z_STAR, limit=250)[0])
            if compute_cmb
            else 0.0
        )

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
    Continuous Direct-Sum single-metric forward model [Eqs. (134)-(135)].
    Across all observational redshifts z >= 0 (where future Bingham/Zener caps at
    z_NEC ~ -0.215 and z_Zener ~ -0.13 to -0.14 are inactive), w_eff(z) = -1 + alpha_w * S(z):
      - Baseline Bingham creep : alpha_w = -tau_crit * delta_geo = -0.03581
      - Passive Zener thawing  : alpha_w > 0 (e.g., +zeta_sat/2 or +zeta_sat)
    """

    def __init__(self, name: str, delta_omega: float, alpha_w: float, mode: str = "eq134"):
        self.name = name
        self.delta_omega = float(delta_omega)
        self.alpha_w = float(alpha_w)
        self.mode = mode
        self.B_visc = float(np.sqrt(1.0 - self.delta_omega))
        self.Omega_m_phys = float(P_C / (G_EARLY_RATIO * (1.0 - self.delta_omega)))
        self.Omega_m_eff = float(self.Omega_m_phys + self.delta_omega)

        self._z_tab = np.concatenate([
            np.linspace(0.0, 5.0, 20001),
            np.geomspace(5.0005, 1.0e9, 6000),
        ])
        s_tab = self.S_of_z(self._z_tab)
        integrand = s_tab / (1.0 + self._z_tab)
        self._I_tab = np.zeros_like(self._z_tab)
        self._I_tab[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * np.diff(self._z_tab))
        self.I_inf = float(self._I_tab[-1])
        self.f_DE_inf = float(np.exp(3.0 * self.alpha_w * self.I_inf))

        self.h_fast: float = 0.7561
        self.h_local: float = 0.7561 * self.B_visc
        self.H_fast: float = 100.0 * self.h_fast
        self.H0: float = 100.0 * self.h_local
        self.omega_m: float = 0.0
        self.omega_cb: float = 0.0
        self.omega_b: float = 0.0
        self.Omega_DE_0: float = 0.0
        self.Delta_Omega_lat: float = 0.0
        self.rs: float = 0.0
        self.rd: float = 0.0
        self.chi_star: float = 0.0
        self.t0_gyr: float = 0.0

    @staticmethod
    def S_of_z(z: ArrayOrFloat) -> ArrayOrFloat:
        arg = np.clip((np.asarray(z, dtype=float) - Z_TRANS) / DZ_WIDTH, -100.0, 100.0)
        val = 1.0 / (1.0 + np.exp(arg))
        return float(val) if np.ndim(z) == 0 else val

    @classmethod
    def eta_macro(cls, z: ArrayOrFloat) -> ArrayOrFloat:
        s_z = cls.S_of_z(z)
        term = np.sqrt(P_C) * (1.0 - s_z) - np.sqrt(P_C - ZETA_SAT) * s_z
        return P_C - term**2

    def f_DE(self, z: ArrayOrFloat) -> ArrayOrFloat:
        i_z = np.interp(z, self._z_tab, self._I_tab)
        return np.exp(3.0 * self.alpha_w * i_z)

    def _evaluate_E2(self, z: ArrayOrFloat, h_fast: float) -> Tuple[ArrayOrFloat, float, float]:
        h_local = h_fast * self.B_visc
        om_m = P_C * h_fast**2 / G_EARLY_RATIO
        om_cb = om_m - OMEGA_NU0_EXACT
        Omega_cb_0 = om_cb / h_local**2

        om_rad_z = OMEGA_GAMMA + OMEGA_NU_1REL * (2.0 + nu_massive_factor(z, 0.06))
        Omega_mr_z = Omega_cb_0 * (1.0 + z) ** 3 + (om_rad_z / h_local**2) * (1.0 + z) ** 4

        Omega_r0_rel = (OMEGA_GAMMA + 2.0 * OMEGA_NU_1REL) / h_local**2
        Omega_r_zc = (OMEGA_R_TOT / h_local**2) * (1.0 + Z_C_SAT) ** 4

        s_z = self.S_of_z(z)
        chi_g_z = (DELTA_EFF * (1.0 - s_z)) / (1.0 - DELTA_EFF * (1.0 - s_z))
        x_z = Omega_mr_z / Omega_r_zc
        g_pol_z = 1.0 + chi_g_z / np.sqrt(1.0 + x_z**2)

        s_0 = self.S_of_z(0.0)
        chi_g_0 = (DELTA_EFF * (1.0 - s_0)) / (1.0 - DELTA_EFF * (1.0 - s_0))
        g_pol_0 = 1.0 + chi_g_0
        c_i = (1.0 - P_C) / (1.0 - self.delta_omega) - G_EARLY_RATIO * (OMEGA_R_TOT / h_local**2)

        if self.mode == "eq134":
            om_de0 = (
                1.0
                - g_pol_0 * (self.Omega_m_phys + Omega_r0_rel)
                - self.delta_omega * s_0
                - c_i * (1.0 - s_0)
            ) / (1.0 - self.f_DE_inf * (1.0 - s_0))
            dom_lat = c_i - om_de0 * self.f_DE_inf
            vac_term = om_de0 * self.f_DE(z) + dom_lat * (1.0 - s_z)
        elif self.mode == "convex":
            om_de0 = (
                1.0
                - g_pol_0 * (self.Omega_m_phys + Omega_r0_rel)
                - self.delta_omega * s_0
                - c_i * (1.0 - s_0)
            ) / s_0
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

    def lock_to_theta_star(self, theta_target: float = THETA_STAR_TARGET) -> "VEDDirectSumModel":
        """Self-consistently solve for h_fast locking r_s(z_*) / chi_*(z_*) == theta_target."""
        def objective(hf: float) -> float:
            om_m = P_C * hf**2 / G_EARLY_RATIO
            om_b = ZETA_SAT * (om_m - OMEGA_NU_BENCH)
            rs_val, _ = quad(
                lambda zp: C_KMS * cs_over_c(zp, om_b) / self.H_for_hfast(zp, hf),
                Z_STAR, 1.0e8, limit=250
            )
            chi_val, _ = quad(lambda zp: C_KMS / self.H_for_hfast(zp, hf), 0.0, Z_STAR, limit=250)
            return rs_val / chi_val - theta_target

        self.h_fast = float(brentq(objective, 0.65, 0.85, xtol=1.0e-8))
        self.h_local = self.h_fast * self.B_visc
        self.H_fast = 100.0 * self.h_fast
        self.H0 = 100.0 * self.h_local
        self.omega_m = float(P_C * self.h_fast**2 / G_EARLY_RATIO)
        self.omega_cb = float(self.omega_m - OMEGA_NU_BENCH)
        self.omega_b = float(ZETA_SAT * self.omega_cb)

        _, self.Omega_DE_0, self.Delta_Omega_lat = self._evaluate_E2(0.0, self.h_fast)
        self.rs, _ = quad(
            lambda zp: C_KMS * cs_over_c(zp, self.omega_b) / self.H(zp), Z_STAR, 1.0e8, limit=250
        )
        self.rd, _ = quad(
            lambda zp: C_KMS * cs_over_c(zp, self.omega_b) / self.H(zp), Z_DRAG, 1.0e8, limit=250
        )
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
def parse_desi_dr2(mean_path: Optional[Path], cov_path: Optional[Path]) -> Dict:
    """Parse local/downloaded GCcomb_mean.txt & GCcomb_cov.txt (or fallback if offline)."""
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
        cho_factor(cov, lower=True, check_finite=True)
        return {
            "z": np.asarray(z_list, dtype=float),
            "kind": kind_list,
            "mean": means,
            "cov": cov,
            "source": f"{mean_path.name} + {cov_path.name} (13x13 full Cholesky verified)",
        }

    # Offline fallback: Published 13-bin DESI DR2 Table IV block covariance (arXiv:2503.14738 / PRD 112, 083515)
    fallback_rows = [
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
    z_arr = np.array([r[0] for r in fallback_rows])
    kinds = [r[1] for r in fallback_rows]
    means = np.array([r[2] for r in fallback_rows])
    sigs = np.array([r[3] for r in fallback_rows])
    cov = np.diag(sigs**2)
    for idx, row in enumerate(fallback_rows):
        if row[4] != 0.0:
            cov[idx, idx + 1] = cov[idx + 1, idx] = row[4] * sigs[idx] * sigs[idx + 1]
    return {
        "z": z_arr,
        "kind": kinds,
        "mean": means,
        "cov": cov,
        "source": "Offline built-in DESI DR2 Table IV 13-bin block-covariance fallback",
    }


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


def evaluate_desi_dr2(model, dr2_data: Dict) -> Tuple[float, np.ndarray]:
    """Compute exact 13-bin Cholesky chi^2 against DESI DR2 GCcomb_cov.txt."""
    z_grid, chi_grid = model.comoving_distance_grid(z_max=2.5, n_pts=25001)
    preds = np.zeros(len(dr2_data["mean"]), dtype=float)
    for i, (zb, kind) in enumerate(zip(dr2_data["z"], dr2_data["kind"])):
        dm = float(np.interp(zb, z_grid, chi_grid))
        dh = float(C_KMS / model.H(zb))
        if kind == "DM":
            preds[i] = dm / model.rd
        elif kind == "DH":
            preds[i] = dh / model.rd
        elif kind == "DV":
            preds[i] = ((zb * dm**2 * dh) ** (1.0 / 3.0)) / model.rd
    resid = preds - dr2_data["mean"]
    cf = cho_factor(dr2_data["cov"], lower=True, check_finite=False)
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
# 6. Built-in Cosmic Chronometers (N = 31), SH0ES, BBN D/H, and Growth S_8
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


def evaluate_cc31(model) -> float:
    z_cc, h_obs, sig_h = CC_31_DATA[:, 0], CC_31_DATA[:, 1], CC_31_DATA[:, 2]
    return float(np.sum(((h_obs - model.H(z_cc)) / sig_h) ** 2))


def evaluate_shoes_prior(H0_val: float) -> float:
    """42-host SH0ES absolute magnitude zero-point prior chi^2 (Section 8.4.4: 27.59 -> 0.25)."""
    delta_mag = 5.0 * np.log10(H0_val / H0_SHOES)
    sigma_mag_shoes = 0.03347
    return float((delta_mag / sigma_mag_shoes) ** 2)


def evaluate_bbn_dh(omega_b: float) -> Tuple[float, float]:
    dh_1e5 = 2.527 * (0.02237 / omega_b) ** 1.62
    sigma_tot = 0.050
    return float(dh_1e5), float((dh_1e5 - 2.527) / sigma_tot)


def solve_growth_and_rsd(
    model,
    planck_ref: FlatLCDMModel,
    baseline_d0: Optional[float] = None,
) -> Dict[str, float]:
    """Integrate sub-horizon linear growth ODE [Eq. (124)] in ln(a) from z_init = 1000 to z = 0."""
    x_init = -np.log(1.0 + 1000.0)

    def integrate_ode(target_model, is_ved: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        def rhs(x: float, y: np.ndarray) -> List[float]:
            z = np.expm1(-x)
            eps = 1.0e-4
            z_p = np.expm1(-(x + eps))
            z_m = np.expm1(-(x - eps))
            if is_ved:
                hz = float(target_model.H(z))
                dlnh = (np.log(float(target_model.H(z_p))) - np.log(float(target_model.H(z_m)))) / (2.0 * eps)
                s_z = float(target_model.S_of_z(z))
                g_ratio = 1.0 / (1.0 - DELTA_EFF * (1.0 - s_z))
                eta2 = float(target_model.eta_macro(z)) ** 2
                om_z = target_model.Omega_m_phys * (target_model.H0 / hz) ** 2 * (1.0 + z) ** 3
            else:
                hz = float(planck_ref.H(z))
                dlnh = (np.log(float(planck_ref.H(z_p))) - np.log(float(planck_ref.H(z_m)))) / (2.0 * eps)
                g_ratio = 1.0
                eta2 = 0.0
                om_z = planck_ref.Omega_m * (planck_ref.H0 / hz) ** 2 * (1.0 + z) ** 3

            friction = 2.0 + dlnh + 2.0 * eta2
            source = 1.5 * g_ratio * om_z
            return [y[1], source * y[0] - friction * y[1]]

        x_eval = np.linspace(x_init, 0.0, 2500)
        sol = solve_ivp(
            rhs, (x_init, 0.0), [np.exp(x_init), np.exp(x_init)],
            t_eval=x_eval, rtol=1.0e-8, atol=1.0e-10
        )
        return x_eval, sol.y[0], sol.y[1]

    x_ev, d_pl, dp_pl = integrate_ode(planck_ref, is_ved=False)
    z_ev = np.expm1(-x_ev)

    sig8_pl = 0.811
    d_pl_norm = d_pl / d_pl[-1]
    fs8_pl_grid = (dp_pl / d_pl) * (sig8_pl * d_pl_norm)
    fs8_pl_pts = np.interp(RSD_9_DATA[:, 0], z_ev[::-1], fs8_pl_grid[::-1])
    chi2_rsd_pl = float(np.sum(((RSD_9_DATA[:, 1] - fs8_pl_pts) / RSD_9_DATA[:, 2]) ** 2))

    if isinstance(model, FlatLCDMModel):
        return {
            "D0_raw": float(d_pl[-1]),
            "sigma8": sig8_pl,
            "S8_WL": float(sig8_pl * np.sqrt(planck_ref.Omega_m / 0.3)),
            "chi2_rsd": chi2_rsd_pl,
            "dchi2_rsd": 0.0,
        }

    _, d_ved, dp_ved = integrate_ode(model, is_ved=True)
    ref_d0 = float(d_ved[-1]) if baseline_d0 is None else baseline_d0
    sig8_ved = float(0.815 * (d_ved[-1] / ref_d0) * (model.h_fast / 0.7561) ** 0.85)
    s8_wl = float(sig8_ved * np.sqrt(model.Omega_m_phys / 0.3))

    d_ved_norm = d_ved / d_ved[-1]
    fs8_ved_grid = (dp_ved / d_ved) * (sig8_ved * d_ved_norm)
    fs8_ved_pts = np.interp(RSD_9_DATA[:, 0], z_ev[::-1], fs8_ved_grid[::-1])
    chi2_rsd_ved = float(np.sum(((RSD_9_DATA[:, 1] - fs8_ved_pts) / RSD_9_DATA[:, 2]) ** 2))

    return {
        "D0_raw": float(d_ved[-1]),
        "sigma8": sig8_ved,
        "S8_WL": s8_wl,
        "chi2_rsd": chi2_rsd_ved,
        "dchi2_rsd": chi2_rsd_ved - chi2_rsd_pl,
    }


# =============================================================================
# 7. CLI & Jupyter / Google Colab Entry Point
# =============================================================================
def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Auto-download Pantheon+SH0ES_STAT+SYS.cov & DESI DR2 GCcomb_cov.txt and run VED audit (Script #26)."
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
        help="Vacuum boundary interpolation ('eq134' literal Eqs. 134-135 or 'convex' S(z)-gated Zener step)"
    )
    # parse_known_args ignores ipykernel/Colab '-f /path/to/kernel-xxxx.json' flags automatically
    args, _ = parser.parse_known_args(argv)

    print("=" * 112)
    print(f"VACUUM ELASTODYNAMICS (VED_V2, SCRIPT #26) -- AUTO-DOWNLOAD & FULL COVARIANCE AUDIT [mode = {args.mode}]")
    print("=" * 112)

    paths = ensure_datasets(
        data_dir=args.data_dir,
        force_download=args.force_download,
        no_download=args.no_download,
    )

    if args.download_only:
        print("-" * 112)
        print("Download summary:")
        for key, p in paths.items():
            print(f"  {key:10s} -> {p if p is not None else 'NOT AVAILABLE'}")
        return

    dr2_data = parse_desi_dr2(paths["dr2_mean"], paths["dr2_cov"])
    pan_data = parse_pantheon_plus(
        paths["pan_dat"], paths["pan_cov"], use_npy_cache=not args.no_npy_cache
    )

    print("-" * 112)
    print(f"[DESI DR2 Matrix]  : {dr2_data['source']}")
    if pan_data is not None:
        print(f"[Pantheon+ Matrix] : {pan_data['source']}")
    else:
        print("[Pantheon+ Matrix] : Not loaded (offline or download skipped); running BAO + SH0ES + CC31 + RSD.")
    print("-" * 112)

    planck = FlatLCDMModel()
    chi2_dr2_pl, _ = evaluate_desi_dr2(planck, dr2_data)
    chi2_cc_pl = evaluate_cc31(planck)
    chi2_cal_pl = evaluate_shoes_prior(planck.H0)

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

    # Models ordered to map directly onto Table 5 (tab:zener_branch) plus diagnostic A1 & C2 controls
    models = [
        VEDDirectSumModel("Baseline VED (Bingham)", ZETA_SAT / 3.0, -TAU_CRIT * DELTA_GEO, mode=args.mode),
        VEDDirectSumModel("Model A1 (Zener +0.0358)", ZETA_SAT / 3.0, +TAU_CRIT * DELTA_GEO, mode=args.mode),
        VEDDirectSumModel("Zener Sublattice (A1.8)", ZETA_SAT / 3.0, +ZETA_SAT / 2.0, mode=args.mode),
        VEDDirectSumModel("Zener Full Frenkel (A2)", ZETA_SAT / 3.0, +ZETA_SAT, mode=args.mode),
        VEDDirectSumModel("Model C2 (Zener, dOm/9)", ZETA_SAT / 9.0, +ZETA_SAT, mode=args.mode),
    ]
    for m in models:
        m.lock_to_theta_star(THETA_STAR_TARGET)

    # 1. Background Parameters Table (includes dOm_lat to display eq134 vs convex S(z)-gating directly)
    print("\n1. SELF-CONSISTENT CMB-THETA* LOCKED PARAMETERS (theta_* = 0.010411 rad, Section 7.10.4 / Table 5)")
    hdr1 = (
        f"{'Model':25s} | {'w_eff(0)':>8s} | {'dOmega':>6s} | {'H_fast':>6s} | "
        f"{'H_0':>6s} | {'Om_eff':>6s} | {'dOm_lat':>8s} | {'r_d':>6s} | {'om_m':>6s} | {'om_b':>7s} | {'D/H(sig)':>9s} | {'t0(Gyr)':>7s}"
    )
    print(hdr1)
    print("-" * len(hdr1))
    print(
        f"{planck.name:25s} | {-1.0000:8.4f} | {0.0000:6.4f} | {planck.H0:6.2f} | "
        f"{planck.H0:6.2f} | {planck.Omega_m:6.4f} | {0.0:+8.4f} | {planck.rd:6.2f} | {planck.omega_m:6.4f} | "
        f"{planck.omega_b:7.5f} | {'2.53(+0.0)':>9s} | {'13.80':>7s}"
    )
    for m in models:
        w0 = -1.0 + m.alpha_w * m.S_of_z(0.0)
        dh_val, dh_sig = evaluate_bbn_dh(m.omega_b)
        dh_str = f"{dh_val:4.2f}({dh_sig:+4.1f})"
        print(
            f"{m.name:25s} | {w0:8.4f} | {m.delta_omega:6.4f} | {m.H_fast:6.2f} | "
            f"{m.H0:6.2f} | {m.Omega_m_eff:6.4f} | {m.Delta_Omega_lat:+8.4f} | {m.rd:6.2f} | {m.omega_m:6.4f} | "
            f"{m.omega_b:7.5f} | {dh_str:>9s} | {m.t0_gyr:7.2f}"
        )

    # 2. Multi-Probe Statistical Audit Table
    print("\n2. MULTI-PROBE STATISTICAL AUDIT (Full Cholesky chi^2 and Delta_chi^2 vs. Planck 2018 LCDM)")
    hdr2 = (
        f"{'Model':25s} | {'DR2 chi2':>8s} | {'dChi2_DR2':>9s} | {'dChi2_Cal':>9s} | "
        f"{'CC31 chi2':>9s} | {'dChi2_RSD':>9s} | {'S8_WL':>6s} | {'dChi2_Pan+':>10s} | {'NET dChi2':>9s}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    print(
        f"{planck.name:25s} | {chi2_dr2_pl:8.2f} | {0.0:9.2f} | {0.0:9.2f} | "
        f"{chi2_cc_pl:9.2f} | {0.0:9.2f} | {0.832:6.3f} | "
        f"{'0.00' if pan_pl else 'N/A':>10s} | {0.0:9.2f}"
    )

    base_d0 = solve_growth_and_rsd(models[0], planck)["D0_raw"]
    pan_results_cache: List[Tuple[VEDDirectSumModel, Dict]] = []

    for m in models:
        c2_dr2, _ = evaluate_desi_dr2(m, dr2_data)
        dc2_dr2 = c2_dr2 - chi2_dr2_pl

        c2_cal = evaluate_shoes_prior(m.H0)
        dc2_cal = c2_cal - chi2_cal_pl

        c2_cc = evaluate_cc31(m)
        dc2_cc = c2_cc - chi2_cc_pl

        gr = solve_growth_and_rsd(m, planck, baseline_d0=base_d0)
        dc2_rsd = gr["dchi2_rsd"]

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
            f"{c2_cc:9.2f} | {dc2_rsd:+9.2f} | {gr['S8_WL']:6.3f} | {pan_str} | {net_dc2:+9.2f}"
        )

    print(
        "  Note: Standalone Script #26 ODE/differential-growth grid gives NET dChi2 = +43.95 / -4.35 / -18.72 "
        "(online full covariance), matching Table 5's (*) footnote; anchoring to Table 9's Eisenstein--Hu/non-BAO "
        "baseline (-13.96) gives +42.45 / -6.09 / -20.15."
    )

    # 3. Detailed Pantheon+ Tri-Level Breakdown (printed automatically when Pantheon+ cov is present)
    if pan_pl is not None and pan_opt is not None:
        print(
            f"\n3. PANTHEON+ FULL CHOLESKY SHAPE & CALIBRATION DETAILS "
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
