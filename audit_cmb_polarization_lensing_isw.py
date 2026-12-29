#!/usr/bin/env python3
"""
VED Validation Suite — Consolidated 4-Stage Linear Boltzmann, CMB, LSS & ISW Audit
(`audit_cmb_polarization_lensing_isw.py` — Synchronized with Manuscript v6.8-v10)

Self-contained Python verification module consolidating the 3-part Boltzmann suite and
standalone CMB/ISW/Thin-Seam cross-check on the r_d^{Planck} = 147.09 Mpc reference grid:
  Stage 1 (`--stage bg`):
    1) Coupled FLRW background across Planck 2018 LCDM, Static Thick-Seam (Bingham, Zener Half & Full),
       Hashin-Shtrikman Thin-Seam Floor (Two-Branch Zener [r0=1, rI=1, BBN] & Pure Elastic w=-1),
       Table 5 Part II Integer p = 3 Triple-Junction Unpinning (k = 1 & k = 2, Two-Branch Zener),
       and Pre-Recombination Radiation-Dipole Unpinning (with post-BBN z_c = 1.5e6, G_BBN = G_0);
    2) Cached Peebles 3-level non-equilibrium H + He II Saha recombination (Radau stiff solver);
    3) Planck PR4 fixed-Yp bare & Xe-dressed net opacity-rate shifts, visibility width, Kaiser Silk-damping,
       13-bin DESI DR2 Table IV BAO chi^2, and strict k = 0 integer-p BBN D/H obstruction check.
  Stage 2 (`--stage cmb`):
    1) Conformal-Newtonian linear Boltzmann hierarchy (z in [1.5e6, 220], l_max = 10) with
       exact Ma-Bertschinger adiabatic ICs, Eq. (94) differential susceptibility chi_diff(z),
       and non-singular (Dhat_pol, Qhat_pol) fluid variables;
    2) Seljak-Zaldarriaga line-of-sight spherical-Bessel D_ell^TT and D_ell^EE projection.
  Stage 3 (`--stage lss`):
    1) Full-range Strang-RK4 early Boltzmann (z = 2.5e7 -> 220) with comoving-gauge Delta_cb
       hand-off to late-time RK4 (z = 220 -> 0), enforcing Section 7.7's zero-enthalpy guard
       (eta_macro == 0 when W_bg == 0 on pure elastic w = -1);
    2) Matter sigma_8, weak-lensing S_{8,WL}, 9-point RSD chi^2 (consistently CAMB-calibrated),
       bias-calibrated tomographic ISW A_ISW, low-ell C_20^ISW auto-power ratio, and Limber C_L^{phiphi}.
  Stage 4 (`--stage vac`):
    1) Direct conformal-Newtonian verification of Section 7.7's S-rescaled luminal-backbone
       perturbation ODEs (tilde_Delta = Delta_rho_bg^(vac)/S, tilde_q = q_bg/S) and Routh-Hurwitz
       eigenvalue stability (Tr J_tilde <= -4, det J_tilde >= +3) from z = 99 -> 0 across the
       z ~ 58.84 float64 underflow boundary.

Usage:
    python3 audit_cmb_polarization_lensing_isw.py              # Runs all 4 stages
    python3 audit_cmb_polarization_lensing_isw.py --stage bg   # Stage 1 only
    python3 audit_cmb_polarization_lensing_isw.py --stage cmb  # Stage 2 only
    python3 audit_cmb_polarization_lensing_isw.py --stage lss  # Stage 3 only
    python3 audit_cmb_polarization_lensing_isw.py --stage vac  # Stage 4 only
"""

import sys
import math
import time
import argparse
sys.dont_write_bytecode = True

import numpy as np
_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import jv


# =============================================================================
# 1. Fundamental Physical Constants, Lattice Invariants & Observational Data
# =============================================================================
C_KMS = 299792.458                 # Speed of light [km/s]
C_MS = 2.99792458e8                # Speed of light [m/s]
HBAR_JS = 1.054571817e-34          # Reduced Planck constant [J s]
KB_JK = 1.380649e-23               # Boltzmann constant [J/K]
EV_J = 1.602176634e-19             # 1 eV [J]
ME_KG = 9.1093837015e-31           # Electron mass [kg]
MP_KG = 1.67262192369e-27          # Proton mass [kg]
G_SI = 6.67430e-11                 # Newton constant G_0 [m^3 kg^-1 s^-2]
SIGMA_T_M2 = 6.6524587321e-29      # Thomson cross section [m^2]
MPC_M = 3.0856775814913673e22      # 1 Mpc [m]
GYR_S = 1.0e9 * 365.25 * 86400.0   # 1 Gyr [s]
H100_S = 100.0e3 / MPC_M           # 100 km/s/Mpc [s^-1]

# Hydrogen atomic constants for Peebles 3-level recombination
E_ION_J = 13.598434599702 * EV_J   # H ground-state ionization energy [J]
E_2S_J = E_ION_J / 4.0             # n=2 ionization energy (3.40 eV) [J]
E_LYA_J = E_ION_J - E_2S_J         # Lyman-alpha transition energy (10.20 eV) [J]
LAMBDA_LYA_M = (2.0 * math.pi * HBAR_JS * C_MS) / E_LYA_J
LAMBDA_2S_S = 8.22458              # 2s -> 1s two-photon decay rate [s^-1]

# Cosmological radiation & VED topological lattice invariants (Sec. 1.2 & Eq. 38)
T_CMB_K = 2.7255
Y_HE_VED = 0.2451
Y_HE_PLANCK = 0.2450
N_EFF = 3.046
OMEGA_GAMMA = 2.4728e-5 * (T_CMB_K / 2.7255) ** 4
OMEGA_NU_1 = OMEGA_GAMMA * (7.0 / 8.0) * (4.0 / 11.0) ** (4.0 / 3.0) * (N_EFF / 3.0)
OMEGA_R_REL = OMEGA_GAMMA + 3.0 * OMEGA_NU_1  # 4.1837e-5
OMEGA_NU_BENCH = 0.00064                      # Manuscript benchmark sum m_nu = 0.06 eV
THETA_STAR_TARGET = 0.010411                  # Planck 2018 CMB acoustic angle [rad]
RD_PLANCK_REF = 147.09                        # Planck 2018 BAO drag horizon [Mpc]
ALPHA_IR_INV = 137.035999                     # Frozen Thomson fine-structure anchor (Eq. 38)

P_C = 0.311608
ZETA_SAT = (1.0 / (2.0 * math.pi)) * (1.0 - 2.0 / ALPHA_IR_INV)  # 0.1568321 (Eq. 46)
DELTA_OMEGA = ZETA_SAT / 3.0                                      # 0.0522774 (Eq. 76)
Y_MAX = 0.418 / 2.0                                               # 0.2090    (Eq. 15)
DELTA_GEO = 0.225                                                 # sin(theta_C) (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)                             # 0.177975  (Eq. 70)
G_EARLY_RATIO = 1.0 / (1.0 - DELTA_EFF)                           # 1.216508  (Eq. 71)
CHI_EARLY = G_EARLY_RATIO - 1.0                                   # 0.216508
Z_TRANS = (2.0 * (1.0 - P_C) / P_C) ** (1.0 / 3.0) - 1.0          # 0.640914  (Eq. 14)
DZ_TRANS = 0.082                                                  # Jacobian width (Eq. 107)

# Precompute exact Fermi-Dirac massive-neutrino table (1 massive state, m_nu = 0.06 eV)
_XS_FD = np.linspace(1e-3, 45.0, 3000)
_F0_FD = 7.0 * math.pi ** 4 / 120.0
_Y_TAB = np.concatenate([[0.0], np.geomspace(1e-4, 1.2e3, 700)])
_FD_TAB = np.array([
    _trapz((_XS_FD ** 2) * np.sqrt(_XS_FD ** 2 + y ** 2) / (np.exp(_XS_FD) + 1.0), _XS_FD) / _F0_FD
    for y in _Y_TAB
])
T_NU0_EV = (4.0 / 11.0) ** (1.0 / 3.0) * T_CMB_K * (KB_JK / EV_J)
Y_NU0 = 0.06 / T_NU0_EV
OMEGA_NU_0 = float(OMEGA_NU_1 * np.interp(Y_NU0, _Y_TAB, _FD_TAB))  # 0.0006476

# Official 13-Bin DESI DR2 BAO Dataset (Table IV, Phys. Rev. D 112, 083515)
DESI_DR2_BINS = [
    {"tracer": "BGS",       "z": 0.295, "type": "DV", "DV": 7.942, "sDV": 0.075},
    {"tracer": "LRG1",      "z": 0.510, "type": "2D", "DM": 13.588, "sDM": 0.167, "DH": 21.863, "sDH": 0.425, "r": -0.459},
    {"tracer": "LRG2",      "z": 0.706, "type": "2D", "DM": 17.351, "sDM": 0.177, "DH": 19.455, "sDH": 0.330, "r": -0.404},
    {"tracer": "LRG3+ELG1", "z": 0.934, "type": "2D", "DM": 21.576, "sDM": 0.152, "DH": 17.641, "sDH": 0.193, "r": -0.416},
    {"tracer": "ELG2",      "z": 1.321, "type": "2D", "DM": 27.601, "sDM": 0.318, "DH": 14.176, "sDH": 0.221, "r": -0.434},
    {"tracer": "QSO",       "z": 1.484, "type": "2D", "DM": 30.512, "sDM": 0.760, "DH": 12.817, "sDH": 0.516, "r": -0.500},
    {"tracer": "Lya",       "z": 2.330, "type": "2D", "DM": 38.988, "sDM": 0.531, "DH":  8.632, "sDH": 0.101, "r": -0.431},
]

# Standard 9-Point Independent RSD f*sigma_8(z) Compilation
RSD_9PT_DATA = [
    {"survey": "6dFGS",       "z": 0.067, "fs8": 0.423, "err": 0.055},
    {"survey": "SDSS_MGS",    "z": 0.150, "fs8": 0.490, "err": 0.145},
    {"survey": "BOSS_DR12_1", "z": 0.380, "fs8": 0.497, "err": 0.045},
    {"survey": "WiggleZ_1",   "z": 0.440, "fs8": 0.413, "err": 0.080},
    {"survey": "BOSS_DR12_2", "z": 0.510, "fs8": 0.458, "err": 0.038},
    {"survey": "VIPERS_v2_1", "z": 0.600, "fs8": 0.550, "err": 0.120},
    {"survey": "BOSS_DR12_3", "z": 0.610, "fs8": 0.436, "err": 0.034},
    {"survey": "WiggleZ_3",   "z": 0.730, "fs8": 0.437, "err": 0.072},
    {"survey": "VIPERS_v2_2", "z": 0.860, "fs8": 0.400, "err": 0.110},
]


def fd_massive_nu_ratio(y):
    """Exact Fermi-Dirac energy density ratio rho_nu(y) / rho_nu_rel."""
    y_arr = np.asarray(y)
    asymp = (120.0 / (7.0 * math.pi ** 4)) * 1.8030853547 * y_arr
    return np.where(y_arr > 1.0e3, asymp, np.interp(y_arr, _Y_TAB, _FD_TAB))


def sigmoid_jam(z):
    """Percolation jamming profile S(z) in [0, 1] centered at z_trans = 0.640914 (Eq. 14)."""
    arg = np.clip((np.asarray(z, dtype=float) - Z_TRANS) / DZ_TRANS, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(arg))


def sigmoid_jam_exact_float(z):
    """Unclipped scalar sigmoid so float64 underflow above z ~ 58.84 evaluates cleanly to 0.0."""
    x = (float(z) - Z_TRANS) / DZ_TRANS
    if x > 709.0:
        return 0.0
    if x < -709.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(x))


def macro_viscosity_eta(z):
    """Zero-parameter inter-grain macroscopic viscosity trajectory Eq. (93)."""
    Sz = sigmoid_jam(z)
    term = math.sqrt(P_C) * (1.0 - Sz) - math.sqrt(P_C - ZETA_SAT) * Sz
    return P_C - (term ** 2)


# Extend _Z_DE_GRID across [-0.20, 1e9] anchored at I(0) == 0 for C^inf derivatives at z = 0
_Z_NEG = np.linspace(-0.20, 0.0, 401, endpoint=False)
_Z_POS = np.linspace(0.0, 6.0, 4001)
_Z_HI = np.geomspace(6.001, 1.0e9, 6000)
_Z_DE_GRID = np.concatenate([_Z_NEG, _Z_POS, _Z_HI])
_IG_DE = sigmoid_jam(_Z_DE_GRID) / (1.0 + _Z_DE_GRID)
_RAW_CUM_DE = np.zeros_like(_Z_DE_GRID)
_RAW_CUM_DE[1:] = np.cumsum(0.5 * (_IG_DE[:-1] + _IG_DE[1:]) * np.diff(_Z_DE_GRID))
_CUM_DE = _RAW_CUM_DE - _RAW_CUM_DE[len(_Z_NEG)]
_I_DE_INF = float(_CUM_DE[-1])


def I_jam_integral(z):
    return np.interp(z, _Z_DE_GRID, _CUM_DE)


def f_de_factor(z, alpha_w, two_branch_mode=None):
    """Dark Energy evolution factor f_DE(z) for single-branch or conserved Two-Branch Zener solid."""
    iz = I_jam_integral(z)
    if two_branch_mode is not None:
        r0 = 1.0 if two_branch_mode == "r0_eq_1" else math.exp(-3.0 * ZETA_SAT * _I_DE_INF)
        return (1.0 + r0 * np.exp(3.0 * ZETA_SAT * iz)) / (1.0 + r0)
    return np.exp(3.0 * alpha_w * iz)


def evaluate_bbn_dh_sigma(omega_b):
    """PArthENoPE / Pitrou et al. primordial Deuterium tension (sigma_tot = 0.050)."""
    dh_1e5 = 2.527 * ((0.02237 / float(omega_b)) ** 1.55)
    return (dh_1e5 - 2.527) / 0.050


# =============================================================================
# 2. Unified VED / LCDM Background + Cached Peebles 3-Level Recombination
# =============================================================================
class CosmologyModel:
    def __init__(
        self,
        name,
        h,
        omega_m,
        omega_b,
        chi_mode="none",       # "none", "thick_seam", "rad_dipole"
        dipole_power=2.0,
        z_c=1.5e6,             # Physical post-BBN saturation crossover in [5e5, 1e7] (G_BBN = G_0)
        delta_omega_jam=0.0,
        pre_eq_pin_frac=0.0,
        alpha_w=0.0,
        convex_gate=True,
        two_branch_mode=None,  # None, "r0_eq_1", or "rI_eq_1"
        c_i_override=None,
        y_he=Y_HE_VED,
    ):
        self.name = name
        self.h = float(h)
        self.H0 = 100.0 * self.h
        self.omega_m = float(omega_m)
        self.omega_b = float(omega_b)
        self.omega_cb = self.omega_m - OMEGA_NU_0
        self.chi_mode = chi_mode
        self.dipole_power = float(dipole_power)
        self.z_c = float(z_c)
        self.delta_omega_jam = float(delta_omega_jam)
        self.pre_eq_pin_frac = float(pre_eq_pin_frac)
        self.alpha_w = float(alpha_w)
        self.two_branch_mode = two_branch_mode
        self.y_he = float(y_he)
        self._rec_cache = None
        self._bg_cache = {}

        if two_branch_mode == "r0_eq_1":
            self.r0_2b = 1.0
        elif two_branch_mode == "rI_eq_1":
            self.r0_2b = math.exp(-3.0 * ZETA_SAT * _I_DE_INF)
        else:
            self.r0_2b = 0.0

        S0 = float(sigmoid_jam(0.0))
        Om_cb_0 = float(self.wcb_of_z(0.0)) / (self.h ** 2)
        Or_tot_0 = (OMEGA_GAMMA + 2.0 * OMEGA_NU_1 + OMEGA_NU_0) / (self.h ** 2)
        g0 = float(self.g_pol(0.0))
        fde_inf = float(f_de_factor(1.0e8, self.alpha_w, self.two_branch_mode))

        if self.chi_mode == "thick_seam":
            Om_phys_full = self.omega_m / (self.h ** 2)
            p_eff = G_EARLY_RATIO * Om_phys_full * (1.0 - self.delta_omega_jam)
            C_I = (1.0 - p_eff) / max(1.0 - self.delta_omega_jam, 1e-6) - G_EARLY_RATIO * (OMEGA_R_REL / (self.h ** 2))
        else:
            C_I = c_i_override

        # Covariantly conserved DE (Thin-Seam Floor OR Pre-Rec Unpinning + 2B-Zener with delta_omega_jam == 0)
        if self.delta_omega_jam == 0.0 and C_I is None and (self.chi_mode == "none" or self.two_branch_mode is not None):
            self.convex_gate = False
            self.Om_DE0 = 1.0 - g0 * (Om_cb_0 + Or_tot_0)
            self.C_I = self.Om_DE0 * fde_inf
            self.delta_omega_lat = 0.0
            self._pure_thin_conserved = True
        else:
            self.convex_gate = bool(convex_gate)
            self._pure_thin_conserved = False
            if self.convex_gate or C_I is None:
                if C_I is None:
                    self.Om_DE0 = 1.0 - g0 * (Om_cb_0 + Or_tot_0) - self.delta_omega_jam * S0
                    self.C_I = self.Om_DE0
                else:
                    self.C_I = float(C_I)
                    self.Om_DE0 = (1.0 - g0 * (Om_cb_0 + Or_tot_0) - self.delta_omega_jam * S0 - self.C_I * (1.0 - S0)) / S0
                self.delta_omega_lat = 0.0
            else:
                self.C_I = float(C_I)
                self.Om_DE0 = (
                    1.0 - g0 * (Om_cb_0 + Or_tot_0) - self.delta_omega_jam * S0 - self.C_I * (1.0 - S0)
                ) / (1.0 - fde_inf * (1.0 - S0))
                self.delta_omega_lat = self.C_I - self.Om_DE0 * fde_inf

    def has_positive_backbone_enthalpy(self):
        """
        Manuscript v6.8-v10 Section 7.7 Eq. (93) Guard:
        Post-jamming quadratic perturbation drag eta_macro(z) requires positive late-time luminal
        backbone enthalpy W_bg > 0 (rho_pin > 0 or rho_rel > 0 / dynamic w != -1). On Planck LCDM
        and on pure elastic w = -1 branches with W_bg == 0, eta_macro == 0 identically.
        """
        if self.name.startswith("Planck"):
            return False
        return (
            (self.delta_omega_jam > 0.0) or
            (self.alpha_w != 0.0) or
            (self.two_branch_mode is not None)
        )

    def wcb_of_z(self, z):
        zv = np.asarray(z, dtype=float)
        if self.pre_eq_pin_frac == 0.0:
            return np.full_like(zv, self.omega_cb, dtype=float) if np.ndim(z) > 0 else self.omega_cb
        wrad_rel = OMEGA_R_REL * ((1.0 + zv) ** 4)
        wmat_post = self.omega_cb * ((1.0 + zv) ** 3)
        fr0 = wrad_rel / (wmat_post + wrad_rel)
        val = self.omega_cb * (1.0 - self.pre_eq_pin_frac * (fr0 ** 2))
        return float(val) if np.ndim(z) == 0 else val

    def chi_raw_unsat(self, z):
        """Unsaturated susceptibility profile chi_un(z) prior to post-BBN (1 + x^2)^(-1/2) factor."""
        zv = np.asarray(z, dtype=float)
        if self.chi_mode == "none":
            return np.zeros_like(zv)
        Sz = sigmoid_jam(zv)
        if self.chi_mode == "thick_seam":
            return (DELTA_EFF * (1.0 - Sz)) / (1.0 - DELTA_EFF * (1.0 - Sz))
        elif self.chi_mode == "rad_dipole":
            wmat = self.wcb_of_z(zv) * ((1.0 + zv) ** 3)
            wrad_rel = OMEGA_R_REL * ((1.0 + zv) ** 4)
            fr = wrad_rel / (wmat + wrad_rel)
            return CHI_EARLY * (fr ** self.dipole_power) * (1.0 - Sz)
        raise ValueError(f"Unknown chi_mode: {self.chi_mode}")

    def x_bi_of_z(self, z):
        zv = np.asarray(z, dtype=float)
        wmat = self.wcb_of_z(zv) * ((1.0 + zv) ** 3)
        wrad_rel = OMEGA_R_REL * ((1.0 + zv) ** 4)
        return (wmat + wrad_rel) / (OMEGA_R_REL * ((1.0 + self.z_c) ** 4))

    def chi_g(self, z):
        zv = np.asarray(z, dtype=float)
        if self.chi_mode == "none":
            return np.zeros_like(zv)
        x_bi = self.x_bi_of_z(zv)
        return self.chi_raw_unsat(zv) / np.sqrt(1.0 + x_bi ** 2)

    def chi_diff(self, z):
        """Exact Eq. (94) Legendre-conjugate differential susceptibility d(rho_pol)/d(rho_phys)."""
        zv = np.asarray(z, dtype=float)
        if self.chi_mode == "none":
            return np.zeros_like(zv)
        x_bi = self.x_bi_of_z(zv)
        return self.chi_raw_unsat(zv) / ((1.0 + x_bi ** 2) ** 1.5)

    def g_pol(self, z):
        return 1.0 + self.chi_g(z)

    def E_of_z(self, z):
        zv = np.asarray(z, dtype=float)
        wmat = self.wcb_of_z(zv) * ((1.0 + zv) ** 3)
        wnu = OMEGA_NU_1 * fd_massive_nu_ratio(Y_NU0 / (1.0 + zv)) * ((1.0 + zv) ** 4)
        wrad_tot = (OMEGA_GAMMA + 2.0 * OMEGA_NU_1) * ((1.0 + zv) ** 4) + wnu
        gp = self.g_pol(zv)
        Sz = sigmoid_jam(zv)
        fde = f_de_factor(zv, self.alpha_w, self.two_branch_mode)
        if self._pure_thin_conserved:
            Ovac = self.Om_DE0 * fde
        elif self.convex_gate:
            Ovac = Sz * self.Om_DE0 * fde + (1.0 - Sz) * self.C_I
        else:
            Ovac = self.Om_DE0 * fde + self.delta_omega_lat * (1.0 - Sz)
        E2 = gp * (wmat + wrad_tot) / (self.h ** 2) + self.delta_omega_jam * Sz * ((1.0 + zv) ** 3) + Ovac
        return np.sqrt(np.maximum(E2, 1e-30))

    def H_si(self, z):
        return self.h * H100_S * self.E_of_z(z)


def solve_peebles_recombination(model, z_ini=2600.0, z_end=150.0, n_eval=3000):
    """Integrates and caches Peebles 3-level non-equilibrium H + He II Saha recombination ODE."""
    if model._rec_cache is not None and z_ini == 2600.0 and z_end == 150.0 and n_eval == 3000:
        return model._rec_cache

    rho_crit_100 = 3.0 * (H100_S ** 2) / (8.0 * math.pi * G_SI)
    y_he = model.y_he
    n_H0 = (model.omega_b * rho_crit_100) * (1.0 - y_he) / MP_KG
    f_He = y_he / (4.0 * (1.0 - y_he))

    def saha_xp(z):
        T = T_CMB_K * (1.0 + z)
        nH = n_H0 * ((1.0 + z) ** 3)
        rhs = ((ME_KG * KB_JK * T / (2.0 * math.pi * (HBAR_JS ** 2))) ** 1.5 / nH) * math.exp(-E_ION_J / (KB_JK * T))
        if rhs > 1e8:
            return 1.0 - 1.0 / rhs
        return 0.5 * (math.sqrt(rhs ** 2 + 4.0 * rhs) - rhs)

    def saha_xhe1(z, xe_approx=1.0):
        T = T_CMB_K * (1.0 + z)
        nH = n_H0 * ((1.0 + z) ** 3)
        e_he1 = 24.587387 * EV_J
        rhs = 4.0 * ((ME_KG * KB_JK * T / (2.0 * math.pi * (HBAR_JS ** 2))) ** 1.5 / nH) * math.exp(-e_he1 / (KB_JK * T))
        return min(f_He, max(0.0, rhs * f_He / (xe_approx + rhs)))

    def peebles_dXp_dz(z, y):
        xp = float(np.clip(y[0], 1e-12, 1.0))
        T = T_CMB_K * (1.0 + z)
        nH = n_H0 * ((1.0 + z) ** 3)
        Hz = float(model.H_si(z))
        xe = xp + saha_xhe1(z, max(xp, 1e-5))

        t4 = T / 1.0e4
        alpha_B = 1.14 * 4.309e-19 * (t4 ** (-0.6166)) / (1.0 + 0.6703 * (t4 ** 0.5300))
        saha_fac = (ME_KG * KB_JK * T / (2.0 * math.pi * (HBAR_JS ** 2))) ** 1.5
        beta_B = alpha_B * saha_fac * math.exp(-E_2S_J / (KB_JK * T))
        beta_lya = alpha_B * saha_fac * math.exp(-E_ION_J / (KB_JK * T))

        n_1s = max(nH * (1.0 - xp), 1e-20)
        R_lya = (8.0 * math.pi * Hz) / ((LAMBDA_LYA_M ** 3) * n_1s)
        C_peebles = (LAMBDA_2S_S + R_lya) / (LAMBDA_2S_S + R_lya + beta_B)
        rate = C_peebles * (nH * xe * xp * alpha_B - (1.0 - xp) * beta_lya)
        return [rate / ((1.0 + z) * Hz)]

    sol = solve_ivp(
        peebles_dXp_dz, (z_ini, z_end), [saha_xp(z_ini)],
        t_eval=np.linspace(z_ini, z_end, n_eval), method="Radau", rtol=1e-7, atol=1e-10
    )
    z_asc = sol.t[::-1]
    xp_asc = sol.y[0][::-1]
    xe_asc = xp_asc + np.array([saha_xhe1(z, xp) for z, xp in zip(z_asc, xp_asc)])

    z_pre = np.linspace(0.0, z_end, 300, endpoint=False)
    z_full = np.concatenate([z_pre, z_asc])
    xe_full = np.concatenate([np.full_like(z_pre, xe_asc[0]), xe_asc])

    Hz_full = model.H_si(z_full)
    ne_full = n_H0 * ((1.0 + z_full) ** 3) * xe_full
    dkappa_prop = ne_full * SIGMA_T_M2 * C_MS
    dtau_dz = dkappa_prop / ((1.0 + z_full) * Hz_full)
    Rb_full = 3.0 * model.omega_b / (4.0 * OMEGA_GAMMA * (1.0 + z_full))
    dtau_d_dz = dtau_dz / Rb_full

    tau_full = np.zeros_like(z_full)
    tau_full[1:] = np.cumsum(0.5 * (dtau_dz[:-1] + dtau_dz[1:]) * np.diff(z_full))
    tau_d_full = np.zeros_like(z_full)
    tau_d_full[1:] = np.cumsum(0.5 * (dtau_d_dz[:-1] + dtau_d_dz[1:]) * np.diff(z_full))

    z_star_tau1 = float(np.interp(1.0, tau_full, z_full))
    z_drag_tau1 = float(np.interp(1.0, tau_d_full, z_full))

    z_eta_hi = np.geomspace(z_ini, 1.0e8, 3000)
    eta_ini = _trapz((C_KMS / model.H0) / model.E_of_z(z_eta_hi), z_eta_hi)
    deta_dz = (C_KMS / model.H0) / model.E_of_z(z_full)
    int_from_0 = np.zeros_like(z_full)
    int_from_0[1:] = np.cumsum(0.5 * (deta_dz[:-1] + deta_dz[1:]) * np.diff(z_full))
    eta_full = eta_ini + (int_from_0[-1] - int_from_0)

    g_vis_eta = (dtau_dz / deta_dz) * np.exp(-tau_full)
    mask_rec = (z_full > 700.0) & (z_full < 1500.0)
    z_vis_pk = float(z_full[mask_rec][np.argmax(g_vis_eta[mask_rec])])
    eta_star = float(np.interp(z_vis_pk, z_full, eta_full))

    etar = eta_full[mask_rec]
    gr = g_vis_eta[mask_rec]
    norm_g = _trapz(gr[::-1], etar[::-1])
    mean_eta = _trapz((etar * gr)[::-1], etar[::-1]) / norm_g
    var_eta = _trapz((((etar - mean_eta) ** 2) * gr)[::-1], etar[::-1]) / norm_g
    delta_eta_rms = math.sqrt(max(var_eta, 0.0))

    xe_1089 = float(np.interp(1089.90, z_full, xe_full))

    z_hi = np.geomspace(z_ini, 2.0e5, 2500)
    z_all = np.concatenate([z_full, z_hi[1:]])
    xe_all = np.concatenate([xe_full, np.full_like(z_hi[1:], 1.0 + f_He)])
    ne_all = n_H0 * ((1.0 + z_all) ** 3) * xe_all
    Rb_all = 3.0 * model.omega_b / (4.0 * OMEGA_GAMMA * (1.0 + z_all))
    kaiser_fac = (Rb_all ** 2 + 16.0 * (1.0 + Rb_all) / 15.0) / (6.0 * ((1.0 + Rb_all) ** 2))
    mfp_com_Mpc = (1.0 + z_all) / (ne_all * SIGMA_T_M2 * MPC_M)
    deta_dz_all = (C_KMS / model.H0) / model.E_of_z(z_all)
    ig_rev = (mfp_com_Mpc * kaiser_fac * deta_dz_all)[::-1]
    dz_rev = np.abs(np.diff(z_all[::-1]))
    kd_inv2_rev = np.zeros_like(z_all)
    kd_inv2_rev[1:] = np.cumsum(0.5 * (ig_rev[:-1] + ig_rev[1:]) * dz_rev)
    kd_inv2_z = kd_inv2_rev[::-1][: len(z_full)]

    gz_norm = dtau_dz * np.exp(-tau_full)
    mask_vis = (z_full >= 600.0) & (z_full <= 1800.0)
    zv_w, gv_w, kd2_w = z_full[mask_vis], gz_norm[mask_vis], kd_inv2_z[mask_vis]
    gv_tot = _trapz(gv_w, zv_w)
    k_D_eff = brentq(
        lambda k: _trapz(gv_w * np.exp(-(k ** 2) * kd2_w), zv_w) / gv_tot - math.exp(-1.0),
        1.0e-4, 5.0,
    )

    res = {
        "z": z_full, "Xe": xe_full, "tau": tau_full, "eta_Mpc": eta_full, "g_vis": g_vis_eta,
        "z_star_tau1": z_star_tau1, "z_vis_pk": z_vis_pk, "z_drag_tau1": z_drag_tau1,
        "Xe_1089": xe_1089, "eta_star_Mpc": eta_star, "delta_eta_Mpc": delta_eta_rms,
        "delta_eta_ratio": delta_eta_rms / eta_star, "r_D_Mpc": 1.0 / k_D_eff,
    }
    if z_ini == 2600.0 and z_end == 150.0 and n_eval == 3000:
        model._rec_cache = res
    return res


def evaluate_bg_and_bao(model, z_star_ref=1089.90, z_drag_ref=1059.855):
    """Computes and caches r_s(z_*), r_d, chi_*, theta_*, cosmic age t_0, and 13-bin DESI DR2 Table IV chi^2."""
    key = (round(float(z_star_ref), 6), round(float(z_drag_ref), 6))
    if key in model._bg_cache:
        return model._bg_cache[key]

    z_lo = np.concatenate([np.linspace(0.0, 3.0, 3001), np.geomspace(3.001, z_star_ref, 3000)])
    chi_lo = np.zeros_like(z_lo)
    inv_E = (C_KMS / model.H0) / model.E_of_z(z_lo)
    chi_lo[1:] = np.cumsum(0.5 * (inv_E[:-1] + inv_E[1:]) * np.diff(z_lo))
    chi_star = float(chi_lo[-1])

    def sound_horizon(z_cut):
        zg = np.geomspace(z_cut, 1.0e9, 5000)
        Rb = 3.0 * model.omega_b / (4.0 * OMEGA_GAMMA * (1.0 + zg))
        cs = C_KMS / np.sqrt(3.0 * (1.0 + Rb))
        return float(_trapz(cs / (model.H0 * model.E_of_z(zg)), zg))

    rs_star = sound_horizon(z_star_ref)
    rd = sound_horizon(z_drag_ref)
    theta_star = rs_star / chi_star

    za = np.concatenate([np.linspace(0.0, 10.0, 2501), np.geomspace(10.001, 1.0e8, 3500)])
    conv_gyr = (MPC_M / 1.0e5) / GYR_S
    t0_gyr = float(_trapz(conv_gyr / (model.h * (1.0 + za) * model.E_of_z(za)), za))

    chi2_dr2 = 0.0
    for b in DESI_DR2_BINS:
        zb = b["z"]
        DM_th = float(np.interp(zb, z_lo, chi_lo)) / rd
        DH_th = (C_KMS / (model.H0 * float(model.E_of_z(zb)))) / rd
        if b["type"] == "DV":
            DV_th = (zb * (DM_th ** 2) * DH_th) ** (1.0 / 3.0)
            c2 = ((DV_th - b["DV"]) / b["sDV"]) ** 2
        else:
            dM = (DM_th - b["DM"]) / b["sDM"]
            dH = (DH_th - b["DH"]) / b["sDH"]
            r = b["r"]
            c2 = (dM ** 2 + dH ** 2 - 2.0 * r * dM * dH) / (1.0 - r ** 2)
        chi2_dr2 += c2

    res = {
        "chi_star_Mpc": chi_star, "rs_star_Mpc": rs_star, "rd_Mpc": rd,
        "h_rd_Mpc": model.h * rd, "theta_star": theta_star,
        "t0_Gyr": t0_gyr, "chi2_DR2_13": chi2_dr2,
    }
    model._bg_cache[key] = res
    return res


def build_reference_models():
    """Constructs Planck 2018 LCDM, Thick-Seam, Thin-Seam Floor (Sec. 7.10.4), and Pre-Recombination Unpinning (Sec. 7.10.5) models."""
    planck = CosmologyModel(
        "Planck18_LCDM", h=0.6736, omega_m=0.3153 * (0.6736 ** 2),
        omega_b=0.02237, chi_mode="none", y_he=Y_HE_PLANCK,
    )
    z_drag_cal = brentq(
        lambda zd: evaluate_bg_and_bao(planck, z_drag_ref=zd)["rd_Mpc"] - RD_PLANCK_REF,
        1050.0, 1070.0,
    )
    theta_pl_grid = evaluate_bg_and_bao(planck, z_drag_ref=z_drag_cal)["theta_star"]

    # Note on theta_* targets: Thick-Seam models lock to THETA_STAR_TARGET = 0.010411 rad (reproducing Sec. 7.2's
    # H0 = 73.61, rd = 132.30 Mpc), while Thin-Seam & RadDipole lock to theta_pl_grid (0.01041204 rad) so the +0.010%
    # fixed-z_* quadrature offset cancels out of Stage 2's differential acoustic peak shifts Delta_ell_m^{TT,EE}.
    def build_bingham(h):
        wm = P_C * ((h / math.sqrt(1.0 - DELTA_OMEGA)) ** 2) / G_EARLY_RATIO
        return CosmologyModel(
            "VED_ThickSeam_Bingham", h=h, omega_m=wm, omega_b=ZETA_SAT * (wm - OMEGA_NU_BENCH),
            chi_mode="thick_seam", z_c=1.5e6, delta_omega_jam=DELTA_OMEGA,
            alpha_w=-(1.0 / (2.0 * math.pi)) * DELTA_GEO, convex_gate=False,
        )
    m_bing = build_bingham(
        brentq(lambda h: evaluate_bg_and_bao(build_bingham(h), z_drag_ref=z_drag_cal)["theta_star"] - THETA_STAR_TARGET, 0.68, 0.78)
    )

    def build_zener_half(h):
        wm = P_C * ((h / math.sqrt(1.0 - DELTA_OMEGA)) ** 2) / G_EARLY_RATIO
        return CosmologyModel(
            "VED_ThickSeam_ZenerHalf", h=h, omega_m=wm, omega_b=ZETA_SAT * (wm - OMEGA_NU_BENCH),
            chi_mode="thick_seam", z_c=1.5e6, delta_omega_jam=DELTA_OMEGA,
            alpha_w=0.5 * ZETA_SAT, convex_gate=False,
        )
    m_zhalf = build_zener_half(
        brentq(lambda h: evaluate_bg_and_bao(build_zener_half(h), z_drag_ref=z_drag_cal)["theta_star"] - THETA_STAR_TARGET, 0.68, 0.78)
    )

    def build_zener_full(h, convex=False, label="VED_ThickSeam_ZenerFull"):
        wm = P_C * ((h / math.sqrt(1.0 - DELTA_OMEGA)) ** 2) / G_EARLY_RATIO
        return CosmologyModel(
            label, h=h, omega_m=wm, omega_b=ZETA_SAT * (wm - OMEGA_NU_BENCH),
            chi_mode="thick_seam", z_c=1.5e6, delta_omega_jam=DELTA_OMEGA,
            alpha_w=ZETA_SAT, convex_gate=convex,
        )
    m_zfull = build_zener_full(
        brentq(lambda h: evaluate_bg_and_bao(build_zener_full(h, False), z_drag_ref=z_drag_cal)["theta_star"] - THETA_STAR_TARGET, 0.68, 0.78),
        False,
    )
    m_zconv = build_zener_full(
        brentq(lambda h: evaluate_bg_and_bao(build_zener_full(h, True, "VED_ThickSeam_ZenerConv"), z_drag_ref=z_drag_cal)["theta_star"] - THETA_STAR_TARGET, 0.68, 0.78),
        True,
        "VED_ThickSeam_ZenerConv",
    )

    # Hashin-Shtrikman Thin-Seam Floor (chi_g = 0, Delta_Omega_pin = 0, Om_m0 = p_c = 0.311608; Manuscript Sec. 7.10.4)
    def build_thin(h, label, tb_mode=None, wb_override=None):
        wm = P_C * (h ** 2)
        wb = wb_override if wb_override is not None else (ZETA_SAT * (wm - OMEGA_NU_BENCH))
        return CosmologyModel(
            label, h=h, omega_m=wm, omega_b=wb,
            chi_mode="none", delta_omega_jam=0.0, alpha_w=0.0, two_branch_mode=tb_mode,
        )
    m_thin_r0 = build_thin(
        brentq(lambda h: evaluate_bg_and_bao(build_thin(h, "Thin_2B_Zener_r0_k0", "r0_eq_1"), z_drag_ref=z_drag_cal)["theta_star"] - theta_pl_grid, 0.60, 0.73),
        "Thin_2B_Zener_r0_k0", "r0_eq_1",
    )
    m_thin_rI = build_thin(
        brentq(lambda h: evaluate_bg_and_bao(build_thin(h, "Thin_2B_Zener_rI_k0", "rI_eq_1"), z_drag_ref=z_drag_cal)["theta_star"] - theta_pl_grid, 0.60, 0.73),
        "Thin_2B_Zener_rI_k0", "rI_eq_1",
    )
    m_thin_bbn = build_thin(
        brentq(lambda h: evaluate_bg_and_bao(build_thin(h, "Thin_2B_Zener_r0_BBN", "r0_eq_1", 0.02237), z_drag_ref=z_drag_cal)["theta_star"] - theta_pl_grid, 0.60, 0.73),
        "Thin_2B_Zener_r0_BBN", "r0_eq_1", 0.02237,
    )
    m_thin_w1 = build_thin(
        brentq(lambda h: evaluate_bg_and_bao(build_thin(h, "Thin_PureElastic_wm1", None), z_drag_ref=z_drag_cal)["theta_star"] - theta_pl_grid, 0.60, 0.73),
        "Thin_PureElastic_wm1", None,
    )

    # Pre-Recombination Radiation-Dipole Unpinning Diagnostics (post-BBN z_c = 1.5e6, G_BBN = G_0; Manuscript Sec. 7.10.5)
    def build_rad_pin(p_exp):
        return CosmologyModel(
            "RadDipole_PinEq_p2.38", h=0.7170, omega_m=0.1518, omega_b=0.02250,
            chi_mode="rad_dipole", dipole_power=p_exp, z_c=1.5e6, pre_eq_pin_frac=DELTA_OMEGA,
            alpha_w=0.5 * ZETA_SAT, convex_gate=True,
        )
    p_pin = brentq(lambda p: evaluate_bg_and_bao(build_rad_pin(p), z_drag_ref=z_drag_cal)["theta_star"] - theta_pl_grid, 1.0, 3.5)
    m_rad_pin = build_rad_pin(p_pin)

    def build_rad_pure(p_exp):
        return CosmologyModel(
            "RadDipole_PureCDM_p2.61", h=0.7170, omega_m=0.1518, omega_b=0.02250,
            chi_mode="rad_dipole", dipole_power=p_exp, z_c=1.5e6, pre_eq_pin_frac=0.0,
            alpha_w=0.5 * ZETA_SAT, convex_gate=True,
        )
    p_pure = brentq(lambda p: evaluate_bg_and_bao(build_rad_pure(p), z_drag_ref=z_drag_cal)["theta_star"] - theta_pl_grid, 1.0, 3.5)
    m_rad_pure = build_rad_pure(p_pure)

    Om_target = P_C / (1.0 + DELTA_OMEGA)
    def build_rad_n2(h):
        wm = Om_target * (h ** 2)
        wb = ZETA_SAT * ((1.0 - DELTA_OMEGA) * (wm - OMEGA_NU_0))
        return CosmologyModel(
            "RadDipole_n2_LockTheta", h=h, omega_m=wm, omega_b=wb,
            chi_mode="rad_dipole", dipole_power=2.0, z_c=1.5e6, pre_eq_pin_frac=DELTA_OMEGA,
            alpha_w=0.5 * ZETA_SAT, convex_gate=True,
        )
    m_rad_n2 = build_rad_n2(
        brentq(lambda h: evaluate_bg_and_bao(build_rad_n2(h), z_drag_ref=z_drag_cal)["theta_star"] - theta_pl_grid, 0.66, 0.77)
    )

    # Table 5 Part II: Integer p = 3 Triple-Junction Unpinning + Conserved Two-Branch Zener (Sec. 7.10.4-7.10.5)
    def build_prerec_p3(h, label, Om_m0, tb_mode):
        return CosmologyModel(
            label, h=h, omega_m=Om_m0 * (h ** 2), omega_b=0.02237,
            chi_mode="rad_dipole", dipole_power=3.0, z_c=1.5e6,
            delta_omega_jam=0.0, two_branch_mode=tb_mode,
        )
    m_p3_k1_r0 = build_prerec_p3(
        brentq(lambda h: evaluate_bg_and_bao(build_prerec_p3(h, "PreRec_p3_k1_r0", P_C, "r0_eq_1"), z_drag_ref=z_drag_cal)["theta_star"] - theta_pl_grid, 0.64, 0.75),
        "PreRec_p3_k1_r0", P_C, "r0_eq_1",
    )
    m_p3_k1_rI = build_prerec_p3(
        brentq(lambda h: evaluate_bg_and_bao(build_prerec_p3(h, "PreRec_p3_k1_rI", P_C, "rI_eq_1"), z_drag_ref=z_drag_cal)["theta_star"] - theta_pl_grid, 0.64, 0.75),
        "PreRec_p3_k1_rI", P_C, "rI_eq_1",
    )
    m_p3_k2_303_r0 = build_prerec_p3(
        brentq(lambda h: evaluate_bg_and_bao(build_prerec_p3(h, "PreRec_p3_k2_Om303_r0", 0.303, "r0_eq_1"), z_drag_ref=z_drag_cal)["theta_star"] - theta_pl_grid, 0.64, 0.75),
        "PreRec_p3_k2_Om303_r0", 0.303, "r0_eq_1",
    )
    m_p3_k2_303_rI = build_prerec_p3(
        brentq(lambda h: evaluate_bg_and_bao(build_prerec_p3(h, "PreRec_p3_k2_Om303_rI", 0.303, "rI_eq_1"), z_drag_ref=z_drag_cal)["theta_star"] - theta_pl_grid, 0.64, 0.75),
        "PreRec_p3_k2_Om303_rI", 0.303, "rI_eq_1",
    )
    m_p3_k2_295_r0 = build_prerec_p3(
        brentq(lambda h: evaluate_bg_and_bao(build_prerec_p3(h, "PreRec_p3_k2_Om295_r0", 0.295, "r0_eq_1"), z_drag_ref=z_drag_cal)["theta_star"] - theta_pl_grid, 0.64, 0.75),
        "PreRec_p3_k2_Om295_r0", 0.295, "r0_eq_1",
    )
    m_p3_k2_295_rI = build_prerec_p3(
        brentq(lambda h: evaluate_bg_and_bao(build_prerec_p3(h, "PreRec_p3_k2_Om295_rI", 0.295, "rI_eq_1"), z_drag_ref=z_drag_cal)["theta_star"] - theta_pl_grid, 0.64, 0.75),
        "PreRec_p3_k2_Om295_rI", 0.295, "rI_eq_1",
    )

    return {
        "z_drag_cal": z_drag_cal, "theta_target": theta_pl_grid,
        "p_pin": p_pin, "p_pure": p_pure,
        "planck": planck, "bingham": m_bing, "zener_half": m_zhalf,
        "zener_full": m_zfull, "zener_conv": m_zconv,
        "thin_r0": m_thin_r0, "thin_rI": m_thin_rI, "thin_bbn": m_thin_bbn, "thin_w1": m_thin_w1,
        "rad_pin": m_rad_pin, "rad_pure": m_rad_pure, "rad_n2": m_rad_n2,
        "p3_k1_r0": m_p3_k1_r0, "p3_k1_rI": m_p3_k1_rI,
        "p3_k2_303_r0": m_p3_k2_303_r0, "p3_k2_303_rI": m_p3_k2_303_rI,
        "p3_k2_295_r0": m_p3_k2_295_r0, "p3_k2_295_rI": m_p3_k2_295_rI,
    }


def run_stage_bg(suite):
    zd = suite["z_drag_cal"]
    planck = suite["planck"]
    rec_pl = solve_peebles_recombination(planck)
    bg_pl = evaluate_bg_and_bao(planck, z_drag_ref=zd)
    ell_D_pl = bg_pl["chi_star_Mpc"] / rec_pl["r_D_Mpc"]
    bare_rate_pl_fixed_yp = planck.omega_b / planck.H_si(1089.90)

    print("=" * 136)
    print(f"STAGE 1: Coupled FLRW Background, Peebles Recombination & 13-Bin DESI DR2 Table IV BAO (r_d^Pl = 147.09 Mpc, z_d = {zd:.3f})")
    print("=" * 136)
    hdr = (
        f"{'Model':26s} | {'H0':5s} | {'wm':6s} | {'wb':7s} | {'BBN_DH':7s} | {'rd':6s} | "
        f"{'h*rd':6s} | {'t0':5s} | {'DR2_T4':6s} | {'dXe%':6s} | {'dk_b/H%':7s} | {'dk_net%':7s} | {'dl_Dv%':6s} | {'Drag':4s}"
    )
    print(hdr)
    print("-" * len(hdr))

    keys = (
        "planck", "bingham", "zener_half", "zener_full", "zener_conv",
        "thin_r0", "thin_rI", "thin_bbn", "thin_w1",
        "p3_k1_r0", "p3_k1_rI",
        "p3_k2_303_r0", "p3_k2_303_rI", "p3_k2_295_r0", "p3_k2_295_rI",
        "rad_pin", "rad_pure", "rad_n2",
    )
    for key in keys:
        m = suite[key]
        bg = evaluate_bg_and_bao(m, z_drag_ref=zd)
        rec = solve_peebles_recombination(m)
        ell_D = bg["chi_star_Mpc"] / rec["r_D_Mpc"]
        dxe = 100.0 * (rec["Xe_1089"] / rec_pl["Xe_1089"] - 1.0)
        dk_b = 100.0 * ((m.omega_b / m.H_si(1089.90)) / bare_rate_pl_fixed_yp - 1.0)
        dk_net = 100.0 * ((1.0 + dk_b / 100.0) * (1.0 + dxe / 100.0) - 1.0)
        dld = 100.0 * (ell_D / ell_D_pl - 1.0)
        dh_sig = evaluate_bbn_dh_sigma(m.omega_b)
        drag_str = "ON" if m.has_positive_backbone_enthalpy() else "OFF"
        print(
            f"{m.name:26s} | {m.H0:5.2f} | {m.omega_m:6.4f} | {m.omega_b:7.5f} | {dh_sig:+6.2f}s | "
            f"{bg['rd_Mpc']:6.2f} | {bg['h_rd_Mpc']:6.2f} | {bg['t0_Gyr']:5.2f} | "
            f"{bg['chi2_DR2_13']:6.2f} | {dxe:+6.2f} | {dk_b:+7.2f} | {dk_net:+7.2f} | {dld:+6.2f} | {drag_str:>4s}"
        )

    print(
        "  [Column Note] DR2_T4 = 3-decimal Table IV BAO chi^2 (vs. 8-decimal ALL_GCcomb in `ved_auto_download_and_verify.py`); "
        "dk_b/H% = fixed-(Yp,Xe) delta[wb/H(1089.9)]; dk_net% = Xe-dressed net delta[dkappa/H]."
    )
    chig_bbn = float(suite["bingham"].chi_g(1.0e8))
    print(f"  [Post-BBN Saturation Check] z_c = {suite['bingham'].z_c:.1e} -> chi_g(z_BBN = 1e8) = {chig_bbn:.2e} (G_BBN == G_0 preserved).")

    print("\n--- Strict k = 0 Integer-Exponent (p in {1, 2, 3}) BBN D/H Obstruction Check (Sec. 7.10.5) ---")
    Om_b4 = P_C / G_EARLY_RATIO
    th_pl = suite["theta_target"]
    int_cases = [
        ("p=1, Om_m0=p_c (0.3116)",             1.0, P_C,                         1.0),
        ("p=2, Om_m0=p_c (0.3116)",             2.0, P_C,                         1.0),
        ("p=2, Om_m0=p_c/(1+dO) (0.2961)",      2.0, P_C / (1.0 + DELTA_OMEGA),   1.0),
        ("p=2, Om_bare=p_c/g_early + dO",       2.0, Om_b4 + DELTA_OMEGA,         Om_b4 / (Om_b4 + DELTA_OMEGA)),
        ("p=3, Om_m0=p_c/(1+dO), wb*(1-dO)",    3.0, P_C / (1.0 + DELTA_OMEGA),   1.0 - DELTA_OMEGA),
        ("p=3, Om_bare=p_c/g_early + dO",       3.0, Om_b4 + DELTA_OMEGA,         Om_b4 / (Om_b4 + DELTA_OMEGA)),
    ]
    for lbl, p_i, Om_v, fb_f in int_cases:
        def _bld(hv):
            wm_v = Om_v * (hv ** 2)
            wb_v = ZETA_SAT * fb_f * (wm_v - OMEGA_NU_0)
            return CosmologyModel(
                lbl, h=hv, omega_m=wm_v, omega_b=wb_v, chi_mode="rad_dipole",
                dipole_power=p_i, z_c=1.5e6, alpha_w=0.5 * ZETA_SAT, convex_gate=True,
            )
        h_s = brentq(lambda hv: evaluate_bg_and_bao(_bld(hv), z_drag_ref=zd)["theta_star"] - th_pl, 0.60, 0.85)
        ms = _bld(h_s)
        bgs = evaluate_bg_and_bao(ms, z_drag_ref=zd)
        dh_sig = evaluate_bbn_dh_sigma(ms.omega_b)
        print(f"  {lbl:36s} -> H0={ms.H0:5.2f}, wm={ms.omega_m:.4f}, wb={ms.omega_b:.5f} ({dh_sig:+6.2f}s BBN D/H), rd={bgs['rd_Mpc']:6.2f}, DR2={bgs['chi2_DR2_13']:5.2f}")
    print()


# =============================================================================
# 3. Stage 2: Line-of-Sight CMB Acoustic Peak Phase & Silk-Damping Engine
# =============================================================================
def _compute_early_closure_profiles(model, x, a, z, H100_2, wc0, wb0, wg0, wnu0):
    """
    Analytic subtraction-free early-universe profiles (z >= 220, S(z) == 0) for:
      (a) Eq. (94) Legendre-conjugate bulk polarization (`dielectric_eq99`):
          chi_diff(z), d ln(1 + chi_diff)/d ln a, and ponderomotive gradient coupling;
      (b) Non-singular (`Dhat_pol`, `Qhat_pol`) fluid variables (`fluid`):
          What_pol = 1.5*H100^2 * a^2*(rho_pol + P_pol), two_plus_3ca2 = 1 - d ln(What_pol)/d ln a,
          and active radiation sound-speed fraction f_act in [0, 1].
    Valid across post-BBN z_c in [5e5, 1e7] without 1 / (1 + w_pol) division singularities.
    """
    wrad_rel = (wg0 + wnu0) * ((1.0 + z) ** 4)
    wmat_post = model.omega_cb * ((1.0 + z) ** 3)
    fr0 = wrad_rel / (wmat_post + wrad_rel)
    one_minus_fr0 = wmat_post / (wmat_post + wrad_rel)

    wcb_z = model.wcb_of_z(z)
    dwcb_dx = 2.0 * model.omega_cb * model.pre_eq_pin_frac * (fr0 ** 2) * one_minus_fr0
    wmat_z = wcb_z * ((1.0 + z) ** 3)
    wmr_z = wmat_z + wrad_rel
    fr = wrad_rel / wmr_z
    one_minus_fr = wmat_z / wmr_z

    dln_wmr_dx = one_minus_fr * (dwcb_dx / np.maximum(wcb_z, 1e-30)) - 3.0 * one_minus_fr - 4.0 * fr
    dln_fr_dx = -4.0 - dln_wmr_dx

    x_bi = model.x_bi_of_z(z)
    chi_g = model.chi_g(z)
    chi_diff = model.chi_diff(z)

    if model.chi_mode == "thick_seam":
        dchi_diff_dx = -3.0 * (x_bi ** 2 / (1.0 + x_bi ** 2)) * dln_wmr_dx * chi_diff
    elif model.chi_mode == "rad_dipole":
        dchi_diff_dx = (
            model.dipole_power * dln_fr_dx -
            3.0 * (x_bi ** 2 / (1.0 + x_bi ** 2)) * dln_wmr_dx
        ) * chi_diff
    else:
        dchi_diff_dx = np.zeros_like(x)
    dln_1pcd_dx = dchi_diff_dx / (1.0 + chi_diff)

    rphys_a2 = 1.5 * H100_2 * (wmr_z * (a ** 2))
    pond_grad_coeff = (
        (-3.0 * (x_bi ** 2 / (1.0 + x_bi ** 2)) * chi_diff) /
        ((1.0 + chi_diff) * np.maximum(rphys_a2, 1e-99))
    )

    p_dip = model.dipole_power if model.chi_mode == "rad_dipole" else 0.0
    one_plus_w_radpol = np.maximum((-p_dip * dln_fr_dx - dln_wmr_dx / (1.0 + x_bi ** 2)) / 3.0, 0.0)
    w_radpol_a2 = chi_g * wmr_z * (a ** 2)
    W_radpol_a2 = one_plus_w_radpol * w_radpol_a2

    w_pin_a2 = model.omega_cb * model.pre_eq_pin_frac * one_minus_fr0 * (1.0 + fr0) / a
    W_pin_a2 = np.maximum(w_pin_a2 - (dwcb_dx / (3.0 * a)), 0.0)

    w_pol_tot_a2 = w_radpol_a2 + w_pin_a2
    W_pol_tot_a2 = W_radpol_a2 + W_pin_a2
    What_pol = 1.5 * H100_2 * W_pol_tot_a2

    if np.max(What_pol) > 1e-45:
        dln_What_dx = np.gradient(np.log(np.maximum(What_pol, 1e-300)), x)
        two_plus_3ca2 = 1.0 - dln_What_dx
        f_act = np.clip(w_radpol_a2 / np.maximum(w_pol_tot_a2, 1e-99), 0.0, 1.0)
    else:
        two_plus_3ca2 = np.full_like(x, 2.0)
        f_act = np.zeros_like(x)

    return {
        "chi_g": chi_g, "chi_diff": chi_diff,
        "dln_1pcd_dx": dln_1pcd_dx, "pond_grad_coeff": pond_grad_coeff,
        "What_pol": What_pol, "two_plus_3ca2": two_plus_3ca2, "f_act": f_act,
    }


def build_acoustic_grid(model, z_drag_ref=1059.855, n_steps=6500):
    rec = solve_peebles_recombination(model)
    bg_exact = evaluate_bg_and_bao(model, z_drag_ref=z_drag_ref)

    x = np.linspace(math.log(1.0 / (1.0 + 1.5e6)), math.log(1.0 / 221.0), n_steps)
    a = np.exp(x)
    z = 1.0 / a - 1.0

    H0_Mpc = model.H0 / C_KMS
    H100_2 = (100.0 / C_KMS) ** 2

    wcb_bare_0 = model.omega_cb * (1.0 - model.pre_eq_pin_frac)
    wb0 = model.omega_b
    wc0 = wcb_bare_0 - wb0
    wg0, wnu0 = OMEGA_GAMMA, 3.0 * OMEGA_NU_1

    wmat_z = model.wcb_of_z(z) * ((1.0 + z) ** 3)
    wrad_z = (wg0 + wnu0) * ((1.0 + z) ** 4)
    gp_z = model.g_pol(z)
    Ovac = model.C_I
    E2_rel = gp_z * (wmat_z + wrad_z) / (model.h ** 2) + Ovac
    calH = a * H0_Mpc * np.sqrt(E2_rel)

    eta = np.zeros_like(x)
    eta[0] = 1.0 / calH[0]
    eta[1:] = eta[0] + np.cumsum(0.5 * (1.0 / calH[:-1] + 1.0 / calH[1:]) * np.diff(x))

    prof = _compute_early_closure_profiles(model, x, a, z, H100_2, wc0, wb0, wg0, wnu0)

    rho_crit_100 = 3.0 * (H100_S ** 2) / (8.0 * math.pi * G_SI)
    y_he = model.y_he
    n_H0 = (model.omega_b * rho_crit_100) * (1.0 - y_he) / MP_KG
    f_He = y_he / (4.0 * (1.0 - y_he))
    xe = np.where(z > rec["z"][-1], 1.0 + f_He, np.interp(z, rec["z"], rec["Xe"]))
    dtau_c = a * (n_H0 * ((1.0 + z) ** 3) * xe) * SIGMA_T_M2 * MPC_M

    tau_low = float(np.interp(220.0, rec["z"], rec["tau"]))
    ig_rev = (dtau_c / calH)[::-1]
    dx = x[1] - x[0]
    tau_rev = np.zeros_like(x)
    tau_rev[1:] = np.cumsum(0.5 * (ig_rev[:-1] + ig_rev[1:]) * dx)
    tau = tau_low + tau_rev[::-1]
    g_vis = dtau_c * np.exp(-tau)

    eta_1089 = float(np.interp(math.log(1.0 / 1090.90), x, eta))
    eta0_eff = eta_1089 + bg_exact["chi_star_Mpc"]

    return {
        "model": model, "x": x, "dx": dx, "a": a, "z": z, "eta": eta, "eta0_eff": eta0_eff,
        "calH": calH, "H100_2": H100_2, "wc0": wc0, "wb0": wb0, "wg0": wg0, "wnu0": wnu0,
        "dtau_c": dtau_c, "tau": tau, "g_vis": g_vis, **prof,
    }


def integrate_boltzmann_los(k_arr, bg, pol_closure="none", cs2_base=1.0, lmax=10):
    """
    Integrates conformal-Newtonian linear Boltzmann hierarchy across z in [1.5e6, 220] with:
      1) Exact Ma-Bertschinger adiabatic super-horizon ICs normalized to R_prim = 1;
      2) Exact Eq. (94) differential susceptibility & ponderomotive conservation (`dielectric_eq99`);
      3) Non-singular (Dhat_pol, Qhat_pol) fluid variables free of 1/(1 + w_pol) division (`fluid`).
    """
    Nk = len(k_arr)
    k = k_arr[None, :]
    k2 = k * k

    idx_Fg = 5
    idx_Gg = idx_Fg + (lmax + 1)
    idx_Nu = idx_Gg + (lmax + 1)
    idx_pol = idx_Nu + (lmax + 1)  # [Dhat_pol, Qhat_pol]
    n_tot = idx_pol + 2

    H100_2 = bg["H100_2"]
    wc0, wb0, wg0, wnu0 = bg["wc0"], bg["wb0"], bg["wg0"], bg["wnu0"]
    a_arr, calH_arr, eta_arr = bg["a"], bg["calH"], bg["eta"]
    cdiff_arr = bg["chi_diff"]
    dln1pcd_arr = bg["dln_1pcd_dx"]
    pgrad_arr = bg["pond_grad_coeff"]
    What_arr = bg["What_pol"]
    tp3ca2_arr = bg["two_plus_3ca2"]
    fact_arr = bg["f_act"]
    dtau_arr = bg["dtau_c"]
    gvis_arr = bg["g_vis"]
    N_s = len(bg["x"])

    is_diel = pol_closure in ("dielectric_eq99", "dielectric_eq94", "dielectric_eq122")

    a0, calH0, eta0 = a_arr[0], calH_arr[0], eta_arr[0]
    gm0 = (1.0 + cdiff_arr[0]) if is_diel else 1.0
    rc0, rb0 = 1.5 * H100_2 * gm0 * (wc0 / a0), 1.5 * H100_2 * gm0 * (wb0 / a0)
    rg0, rnu0 = 1.5 * H100_2 * gm0 * (wg0 / (a0 ** 2)), 1.5 * H100_2 * gm0 * (wnu0 / (a0 ** 2))
    What0 = What_arr[0] if pol_closure == "fluid" else 0.0

    R_fs = rnu0 / (rg0 + rnu0 + 0.75 * What0)
    psi_0 = -1.0 / (1.5 + 0.4 * R_fs)
    phi_0 = (1.0 + 0.4 * R_fs) * psi_0
    t_0 = 0.5 * (k_arr ** 2) * eta0 * psi_0

    Y = np.zeros((n_tot, Nk))
    Y[0] = phi_0
    Y[2], Y[4], Y[idx_Fg + 1], Y[idx_Nu + 1] = t_0, t_0, t_0, t_0
    Y[idx_Nu + 2] = (k_arr ** 2) * (phi_0 - psi_0) / (2.0 * rnu0)

    mom_0 = (rc0 + rb0 + (4.0 / 3.0) * (rg0 + rnu0) + What0) * t_0
    drho_req = -(k_arr ** 2) * phi_0 - 3.0 * calH0 * mom_0 / (k_arr ** 2)
    delta_rad_0 = drho_req / (0.75 * (rc0 + rb0) + rg0 + rnu0 + 0.75 * What0)
    Y[1], Y[3] = 0.75 * delta_rad_0, 0.75 * delta_rad_0
    Y[idx_Fg], Y[idx_Nu] = delta_rad_0, delta_rad_0
    if pol_closure == "fluid" and What0 > 1e-45:
        Qhat_0 = What0 * t_0
        Y[idx_pol] = 0.75 * What0 * delta_rad_0 + 3.0 * calH0 * Qhat_0 / (k_arr ** 2)
        Y[idx_pol + 1] = Qhat_0

    ell_col = np.arange(3, lmax, dtype=float)[:, None]

    def apply_thomson(Y_state, dt_tau, Rb):
        if dt_tau <= 0.0:
            return
        inv_1pR = 1.0 / (1.0 + Rb)
        t_cm = (Rb * Y_state[4] + Y_state[idx_Fg + 1]) * inv_1pR
        slip_new = (Y_state[4] - Y_state[idx_Fg + 1]) * math.exp(-dt_tau * (1.0 + 1.0 / Rb))
        Y_state[4] = t_cm + slip_new * inv_1pR
        Y_state[idx_Fg + 1] = t_cm - Rb * slip_new * inv_1pR

        Pi = Y_state[idx_Fg + 2] + Y_state[idx_Gg] + Y_state[idx_Gg + 2]
        e1 = math.exp(-dt_tau)
        ediff = math.exp(-0.3 * dt_tau) - e1
        Y_state[idx_Fg + 2] = e1 * Y_state[idx_Fg + 2] + (1.0 / 7.0) * ediff * Pi
        Y_state[idx_Gg]     = e1 * Y_state[idx_Gg]     + (5.0 / 7.0) * ediff * Pi
        Y_state[idx_Gg + 2] = e1 * Y_state[idx_Gg + 2] + (1.0 / 7.0) * ediff * Pi
        Y_state[idx_Gg + 1] *= e1
        Y_state[idx_Fg + 3 : idx_Fg + lmax + 1] *= e1
        Y_state[idx_Gg + 3 : idx_Gg + lmax + 1] *= e1

    def adv_rhs(Y_state, i_step):
        a = a_arr[i_step]
        calH = calH_arr[i_step]
        eta = eta_arr[i_step]
        gm = (1.0 + cdiff_arr[i_step]) if is_diel else 1.0
        rc, rb = 1.5 * H100_2 * gm * (wc0 / a), 1.5 * H100_2 * gm * (wb0 / a)
        inv_a2 = 1.0 / (a * a)
        rg, rnu = 1.5 * H100_2 * gm * wg0 * inv_a2, 1.5 * H100_2 * gm * wnu0 * inv_a2
        What = What_arr[i_step] if pol_closure == "fluid" else 0.0

        Fg2, Fnu2 = Y_state[idx_Fg + 2], Y_state[idx_Nu + 2]
        psi = Y_state[0] - 2.0 * (rg * Fg2 + rnu * Fnu2) / k2[0]
        Qhat = Y_state[idx_pol + 1] if pol_closure == "fluid" else 0.0
        mom = rc * Y_state[2] + rb * Y_state[4] + (4.0 / 3.0) * (rg * Y_state[idx_Fg + 1] + rnu * Y_state[idx_Nu + 1]) + Qhat
        phi_p = mom / k2[0] - calH * psi

        if is_diel:
            pond_damp = calH * dln1pcd_arr[i_step]
            drho_phys_a2 = (rc * Y_state[1] + rb * Y_state[3] + rg * Y_state[idx_Fg] + rnu * Y_state[idx_Nu]) / gm
            pond_force = k2[0] * pgrad_arr[i_step] * drho_phys_a2
        else:
            pond_damp = 0.0
            pond_force = 0.0

        dY = np.zeros_like(Y_state)
        dY[0] = phi_p
        dY[1] = 3.0 * phi_p - Y_state[2]
        dY[2] = k2[0] * psi + pond_force - (calH + pond_damp) * Y_state[2]
        dY[3] = 3.0 * phi_p - Y_state[4]
        dY[4] = k2[0] * psi + pond_force - (calH + pond_damp) * Y_state[4]

        dY[idx_Fg] = 4.0 * phi_p - (4.0 / 3.0) * Y_state[idx_Fg + 1]
        dY[idx_Fg + 1] = k2[0] * (0.25 * Y_state[idx_Fg] - 0.5 * Fg2 + psi) + pond_force - pond_damp * Y_state[idx_Fg + 1]
        dY[idx_Fg + 2] = (8.0 / 15.0) * Y_state[idx_Fg + 1] - 0.6 * k[0] * Y_state[idx_Fg + 3]
        dY[idx_Fg + 3 : idx_Fg + lmax] = (k / (2.0 * ell_col + 1.0)) * (
            ell_col * Y_state[idx_Fg + 2 : idx_Fg + lmax - 1] - (ell_col + 1.0) * Y_state[idx_Fg + 4 : idx_Fg + lmax + 1]
        )
        dY[idx_Fg + lmax] = k[0] * Y_state[idx_Fg + lmax - 1] - ((lmax + 1.0) / eta) * Y_state[idx_Fg + lmax]

        dY[idx_Gg] = -k[0] * Y_state[idx_Gg + 1]
        dY[idx_Gg + 1] = (k[0] / 3.0) * (Y_state[idx_Gg] - 2.0 * Y_state[idx_Gg + 2])
        dY[idx_Gg + 2] = (k[0] / 5.0) * (2.0 * Y_state[idx_Gg + 1] - 3.0 * Y_state[idx_Gg + 3])
        dY[idx_Gg + 3 : idx_Gg + lmax] = (k / (2.0 * ell_col + 1.0)) * (
            ell_col * Y_state[idx_Gg + 2 : idx_Gg + lmax - 1] - (ell_col + 1.0) * Y_state[idx_Gg + 4 : idx_Gg + lmax + 1]
        )
        dY[idx_Gg + lmax] = k[0] * Y_state[idx_Gg + lmax - 1] - ((lmax + 1.0) / eta) * Y_state[idx_Gg + lmax]

        dY[idx_Nu] = 4.0 * phi_p - (4.0 / 3.0) * Y_state[idx_Nu + 1]
        dY[idx_Nu + 1] = k2[0] * (0.25 * Y_state[idx_Nu] - 0.5 * Fnu2 + psi) + pond_force - pond_damp * Y_state[idx_Nu + 1]
        dY[idx_Nu + 2] = (8.0 / 15.0) * Y_state[idx_Nu + 1] - 0.6 * k[0] * Y_state[idx_Nu + 3]
        dY[idx_Nu + 3 : idx_Nu + lmax] = (k / (2.0 * ell_col + 1.0)) * (
            ell_col * Y_state[idx_Nu + 2 : idx_Nu + lmax - 1] - (ell_col + 1.0) * Y_state[idx_Nu + 4 : idx_Nu + lmax + 1]
        )
        dY[idx_Nu + lmax] = k[0] * Y_state[idx_Nu + lmax - 1] - ((lmax + 1.0) / eta) * Y_state[idx_Nu + lmax]

        if pol_closure == "fluid" and What > 1e-45:
            cs2 = cs2_base * fact_arr[i_step]
            Dhat = Y_state[idx_pol]
            enth_tot = rc + rb + (4.0 / 3.0) * (rg + rnu) + What
            dY[idx_pol] = 3.0 * What * (phi_p + calH * psi) - calH * Dhat - (1.0 + 3.0 * enth_tot / k2[0]) * Qhat
            dY[idx_pol + 1] = k2[0] * (cs2 * Dhat + What * psi) - calH * tp3ca2_arr[i_step] * Qhat

        return dY, psi, phi_p

    los_indices = np.where(bg["z"] <= 2450.0)[0]
    los_indices = los_indices[:: max(1, len(los_indices) // 220)]
    los_set = {int(idx): pos for pos, idx in enumerate(los_indices)}
    N_los = len(los_indices)

    S_mono = np.zeros((Nk, N_los))
    S_dopp = np.zeros((Nk, N_los))
    S_quad = np.zeros((Nk, N_los))
    psi_hist = np.zeros((Nk, N_los))
    phi_p_hist = np.zeros((Nk, N_los))

    for i in range(N_s - 1):
        deta = eta_arr[i + 1] - eta_arr[i]

        if i in los_set:
            pos = los_set[i]
            _, psi_cur, phip_cur = adv_rhs(Y, i)
            Pi_cur = Y[idx_Fg + 2] + Y[idx_Gg] + Y[idx_Gg + 2]
            gv = gvis_arr[i]
            S_mono[:, pos] = gv * (0.25 * Y[idx_Fg] + psi_cur + (1.0 / 16.0) * Pi_cur)
            S_dopp[:, pos] = gv * (Y[4] / k_arr)
            S_quad[:, pos] = (3.0 / 16.0) * gv * Pi_cur
            psi_hist[:, pos] = psi_cur
            phi_p_hist[:, pos] = phip_cur

        Rb_mid = (3.0 * wb0 * 0.5 * (a_arr[i] + a_arr[i + 1])) / (4.0 * wg0)
        dt_tau_half = 0.5 * deta * 0.5 * (dtau_arr[i] + dtau_arr[i + 1])
        apply_thomson(Y, dt_tau_half, Rb_mid)

        k1, _, _ = adv_rhs(Y, i)
        k2_rhs, _, _ = adv_rhs(Y + deta * k1, i + 1)
        Y = Y + 0.5 * deta * (k1 + k2_rhs)

        apply_thomson(Y, dt_tau_half, Rb_mid)

    if (N_s - 1) in los_set:
        i = N_s - 1
        pos = los_set[i]
        _, psi_cur, phip_cur = adv_rhs(Y, i)
        Pi_cur = Y[idx_Fg + 2] + Y[idx_Gg] + Y[idx_Gg + 2]
        gv = gvis_arr[i]
        S_mono[:, pos] = gv * (0.25 * Y[idx_Fg] + psi_cur + (1.0 / 16.0) * Pi_cur)
        S_dopp[:, pos] = gv * (Y[4] / k_arr)
        S_quad[:, pos] = (3.0 / 16.0) * gv * Pi_cur
        psi_hist[:, pos] = psi_cur
        phi_p_hist[:, pos] = phip_cur

    eta_los = eta_arr[los_indices]
    expmtau_los = np.exp(-bg["tau"][los_indices])
    S_mono += expmtau_los[None, :] * (phi_p_hist + np.gradient(psi_hist, eta_los, axis=1))

    i = N_s - 1
    a, calH = a_arr[i], calH_arr[i]
    gm = (1.0 + cdiff_arr[i]) if is_diel else 1.0
    rc, rb = 1.5 * H100_2 * gm * (wc0 / a), 1.5 * H100_2 * gm * (wb0 / a)
    rg, rnu = 1.5 * H100_2 * gm * (wg0 / (a ** 2)), 1.5 * H100_2 * gm * (wnu0 / (a ** 2))
    Qhat_e = Y[idx_pol + 1] if pol_closure == "fluid" else 0.0
    drho_pol_e = (Y[idx_pol] - 3.0 * calH * Qhat_e / (k_arr ** 2)) if pol_closure == "fluid" else 0.0
    drho = rc * Y[1] + rb * Y[3] + rg * Y[idx_Fg] + rnu * Y[idx_Nu] + drho_pol_e
    mom = rc * Y[2] + rb * Y[4] + (4.0 / 3.0) * (rg * Y[idx_Fg + 1] + rnu * Y[idx_Nu + 1]) + Qhat_e
    c00_max = float(np.max(
        np.abs((k_arr ** 2) * Y[0] + drho + 3.0 * calH * mom / (k_arr ** 2)) /
        (np.abs((k_arr ** 2) * Y[0]) + np.abs(drho))
    ))

    return {
        "eta_los": eta_los, "chi_los": bg["eta0_eff"] - eta_los,
        "S_mono": S_mono, "S_dopp": S_dopp, "S_quad": S_quad, "c00_max": c00_max,
    }


def compute_cmb_spectra(
    k_coarse, boltz_out, ells, jl_tab, jlp_tab, jlpp_tab,
    djl_tab, djlp_tab, djlpp_tab, u_grid, n_s=0.9649, A_s=2.10e-9
):
    k_fine = np.linspace(k_coarse[0], k_coarse[-1], 1400)
    Sm_f = CubicSpline(k_coarse, boltz_out["S_mono"], axis=0)(k_fine)
    Sd_f = CubicSpline(k_coarse, boltz_out["S_dopp"], axis=0)(k_fine)
    Sq_f = CubicSpline(k_coarse, boltz_out["S_quad"], axis=0)(k_fine)

    eta_los = boltz_out["eta_los"]
    w_eta = np.zeros_like(eta_los)
    deta = np.diff(eta_los)
    w_eta[:-1] += 0.5 * deta
    w_eta[1:] += 0.5 * deta

    Sm_w = Sm_f * w_eta[None, :]
    Sd_w = Sd_f * w_eta[None, :]
    Sq_w = Sq_f * w_eta[None, :]

    u_mat = k_fine[:, None] * boltz_out["chi_los"][None, :]
    Sq_E_w = Sq_w / (u_mat ** 2)
    du = u_grid[1] - u_grid[0]
    u_pos = np.clip((u_mat - u_grid[0]) / du, 0.0, len(u_grid) - 1.0001)
    i0 = u_pos.astype(int)
    fr = u_pos - i0

    w_k = np.zeros_like(k_fine)
    dk_arr = np.diff(k_fine)
    w_k[:-1] += 0.5 * dk_arr
    w_k[1:] += 0.5 * dk_arr
    P_R_wk = 4.0 * math.pi * (A_s * ((k_fine / 0.05) ** (n_s - 1.0)) / k_fine) * w_k
    T_uK2 = (T_CMB_K * 1.0e6) ** 2

    Dl_TT = np.zeros(len(ells))
    Dl_EE = np.zeros(len(ells))

    for il, lv in enumerate(ells):
        jl = jl_tab[il, i0] + fr * djl_tab[il, i0]
        jlp = jlp_tab[il, i0] + fr * djlp_tab[il, i0]
        jlpp = jlpp_tab[il, i0] + fr * djlpp_tab[il, i0]

        Delta_T = (
            np.einsum("ij,ij->i", Sm_w, jl) +
            np.einsum("ij,ij->i", Sd_w, jlp) +
            np.einsum("ij,ij->i", Sq_w, jlpp)
        )
        pref_E = math.sqrt((lv + 2.0) * (lv + 1.0) * lv * (lv - 1.0))
        Delta_E = pref_E * np.einsum("ij,ij->i", Sq_E_w, jl)

        fac = lv * (lv + 1.0) / (2.0 * math.pi) * T_uK2
        Dl_TT[il] = fac * float(np.dot(P_R_wk, Delta_T ** 2))
        Dl_EE[il] = fac * float(np.dot(P_R_wk, Delta_E ** 2))

    return Dl_TT, Dl_EE


def extract_peaks(ells, Dl, n_peaks=6, min_ell=150.0, min_sep=180.0):
    cs = CubicSpline(ells, Dl)
    fine_l = np.linspace(ells[0], ells[-1], 8000)
    fine_D = cs(fine_l)
    cands = []
    for i in range(1, len(fine_l) - 1):
        if fine_l[i] >= min_ell and fine_D[i] > fine_D[i - 1] and fine_D[i] > fine_D[i + 1]:
            cands.append((float(fine_l[i]), float(fine_D[i])))
    filtered = []
    for lp, dp in cands:
        if not filtered or (lp - filtered[-1][0]) >= min_sep:
            filtered.append((lp, dp))
        elif dp > filtered[-1][1]:
            filtered[-1] = (lp, dp)
    return filtered[:n_peaks]


def run_stage_cmb(suite):
    zd = suite["z_drag_cal"]
    ells = np.arange(120, 1930, 10, dtype=float)
    u_grid = np.linspace(15.0, 3200.0, 5000)
    sq = np.sqrt(np.pi / (2.0 * u_grid))[None, :]
    jl_tab = sq * jv((ells + 0.5)[:, None], u_grid[None, :])
    jlp1_tab = sq * jv((ells + 1.5)[:, None], u_grid[None, :])
    jlp_tab = (ells[:, None] / u_grid[None, :]) * jl_tab - jlp1_tab
    jlpp_tab = (
        ((ells[:, None] * (ells[:, None] + 1.0)) / (u_grid[None, :] ** 2) - 1.0) * jl_tab -
        (2.0 / u_grid[None, :]) * jlp_tab
    )
    djl_tab = np.diff(jl_tab, axis=1)
    djlp_tab = np.diff(jlp_tab, axis=1)
    djlpp_tab = np.diff(jlpp_tab, axis=1)

    bg_pl = build_acoustic_grid(suite["planck"], z_drag_ref=zd)
    bg_ts = build_acoustic_grid(suite["bingham"], z_drag_ref=zd)
    bg_tr0 = build_acoustic_grid(suite["thin_r0"], z_drag_ref=zd)
    bg_tw1 = build_acoustic_grid(suite["thin_w1"], z_drag_ref=zd)
    bg_p3_303 = build_acoustic_grid(suite["p3_k2_303_r0"], z_drag_ref=zd)
    bg_p3_295 = build_acoustic_grid(suite["p3_k2_295_r0"], z_drag_ref=zd)
    bg_rp = build_acoustic_grid(suite["rad_pin"], z_drag_ref=zd)
    bg_ru = build_acoustic_grid(suite["rad_pure"], z_drag_ref=zd)
    bg_rn = build_acoustic_grid(suite["rad_n2"], z_drag_ref=zd)

    k_coarse = np.linspace(0.0035, 0.185, 85)
    runs = [
        ("Planck18_LCDM",            bg_pl,     "none",            1.0,       0.9649),
        ("ThickSeam_Eq99_ns0.989",   bg_ts,     "dielectric_eq99", 1.0 / 3.0, 0.9890),
        ("Thin_2BZener_r0_k0",       bg_tr0,    "none",            1.0 / 3.0, 0.9649),
        ("Thin_PureElastic_wm1",     bg_tw1,    "none",            1.0 / 3.0, 0.9649),
        ("PreRec_p3_Om303_cs1/3",    bg_p3_303, "fluid",           1.0 / 3.0, 0.9649),
        ("PreRec_p3_Om295_cs1/3",    bg_p3_295, "fluid",           1.0 / 3.0, 0.9649),
        ("RadDip_PinEq_p2.38_cs2=1", bg_rp,     "fluid",           1.0,       0.9649),
        ("RadDip_PinEq_p2.38_cs1/3", bg_rp,     "fluid",           1.0 / 3.0, 0.9649),
        ("RadDip_Pure_p2.61_cs1/3",  bg_ru,     "fluid",           1.0 / 3.0, 0.9649),
        ("RadDip_n2_cs2=1",          bg_rn,     "fluid",           1.0,       0.9649),
    ]

    print("=" * 120)
    print(f"STAGE 2: Line-of-Sight CMB Acoustic Peak Phase & Silk-Damping Hierarchy (Nk = {len(k_coarse)}, l_max = 10, z_c = 1.5e6)")
    print("=" * 120)
    results = {}
    for label, bg_obj, closure, cs2, ns_val in runs:
        bout = integrate_boltzmann_los(k_coarse, bg_obj, pol_closure=closure, cs2_base=cs2)
        Dl_TT, Dl_EE = compute_cmb_spectra(
            k_coarse, bout, ells, jl_tab, jlp_tab, jlpp_tab,
            djl_tab, djlp_tab, djlpp_tab, u_grid, n_s=ns_val
        )
        tt_pks = extract_peaks(ells, Dl_TT, n_peaks=6, min_ell=160.0, min_sep=210.0)
        ee_pks = extract_peaks(ells, Dl_EE, n_peaks=6, min_ell=280.0, min_sep=210.0)
        results[label] = {"TT": tt_pks, "EE": ee_pks}
        l_tt_str = "  ".join(f"{lp:6.1f}" for lp, _ in tt_pks)
        print(f"{label:25s} | max|C00|={bout['c00_max']:.2e} | TT ell_1..6: {l_tt_str}")

    ref_tt = results["Planck18_LCDM"]["TT"]
    ref_ee = results["Planck18_LCDM"]["EE"]

    print("\n--- TT Acoustic Peak Multipole Shifts (Delta_ell_m^TT) & Peak Power Ratios (D_ell_m^TT / D_ell_m^{TT,Pl}) ---")
    for label, _, _, _, _ in runs[1:]:
        pks = results[label]["TT"]
        n_c = min(len(ref_tt), len(pks))
        dl_s = "  ".join(f"{(pks[m][0] - ref_tt[m][0]):+6.2f}" for m in range(n_c))
        rt_s = "  ".join(f"{(pks[m][1] / ref_tt[m][1]):6.3f}" for m in range(n_c))
        print(f"{label:25s} | d_ell^TT : {dl_s} | TT_ratio: {rt_s}")

    print("\n--- EE Peak Multipole Shifts (Delta_ell_m^EE) & Peak Power Ratios (m = 1..5) ---")
    for label, _, _, _, _ in runs[1:]:
        pks = results[label]["EE"]
        n_c = min(5, len(ref_ee), len(pks))
        dl_e = "  ".join(f"{(pks[m][0] - ref_ee[m][0]):+6.2f}" for m in range(n_c))
        re_s = "  ".join(f"{(pks[m][1] / ref_ee[m][1]):6.3f}" for m in range(n_c))
        print(f"{label:25s} | d_ell^EE : {dl_e} | EE_ratio: {re_s}")
    print()


# =============================================================================
# 4. Stage 3: Full-Range LSS Growth, RSD, Tomographic ISW & CMB Lensing Engine
# =============================================================================
def solve_full_lss_isw(
    model, k_arr, z_drag_ref=1059.855, pol_closure="none", cs2_base=1.0 / 3.0,
    n_s=0.9649, A_s=2.10e-9, n_early=6500, n_late=2200, lmax=10
):
    """
    Evolves Nk k-modes from z = 2.5e7 to z = 0 with:
      1) Stage A (z = 2.5e7 -> 220): Strang-split analytical Thomson + RK4 early Boltzmann
         using Eq. (94) differential susceptibility chi_diff(z) (`dielectric_eq99`) or
         non-singular (Dhat_pol, Qhat_pol) fluid variables (`fluid`) across post-BBN z_c = 1.5e6;
      2) Gauge-consistent comoving density hand-off Delta_cb(220) = delta_cb^(CN) + 3*calH*theta_cb/k^2;
      3) Stage B (z = 220 -> 0): RK4 growth with Section 7.7's zero-enthalpy drag guard
         (eta_macro == 0 when W_bg == 0) and 0.06 eV massive-neutrino free-streaming.
    """
    rec = solve_peebles_recombination(model)
    bg_info = evaluate_bg_and_bao(model, z_drag_ref=z_drag_ref)

    x_e = np.linspace(math.log(1.0 / (1.0 + 2.5e7)), math.log(1.0 / 221.0), n_early)
    a_e = np.exp(x_e)
    z_e = 1.0 / a_e - 1.0

    H0_Mpc = model.H0 / C_KMS
    H100_2 = (100.0 / C_KMS) ** 2

    wcb_bare_0 = model.omega_cb * (1.0 - model.pre_eq_pin_frac)
    wb0 = model.omega_b
    wc0 = wcb_bare_0 - wb0
    wg0, wnu0 = OMEGA_GAMMA, 3.0 * OMEGA_NU_1

    wmat_e = model.wcb_of_z(z_e) * ((1.0 + z_e) ** 3)
    wrad_e = (wg0 + wnu0) * ((1.0 + z_e) ** 4)
    gp_e = model.g_pol(z_e)
    Ovac_e = model.C_I
    E2_e = gp_e * (wmat_e + wrad_e) / (model.h ** 2) + Ovac_e
    calH_e = a_e * H0_Mpc * np.sqrt(E2_e)

    eta_e = np.zeros_like(x_e)
    eta_e[0] = 1.0 / calH_e[0]
    eta_e[1:] = eta_e[0] + np.cumsum(0.5 * (1.0 / calH_e[:-1] + 1.0 / calH_e[1:]) * np.diff(x_e))

    prof = _compute_early_closure_profiles(model, x_e, a_e, z_e, H100_2, wc0, wb0, wg0, wnu0)
    cdiff_e = prof["chi_diff"]
    dln1pcd_e = prof["dln_1pcd_dx"]
    pgrad_e = prof["pond_grad_coeff"]
    What_e = prof["What_pol"]
    tp3ca2_e = prof["two_plus_3ca2"]
    fact_e = prof["f_act"]

    rho_crit_100 = 3.0 * (H100_S ** 2) / (8.0 * math.pi * G_SI)
    y_he = model.y_he
    n_H0 = (model.omega_b * rho_crit_100) * (1.0 - y_he) / MP_KG
    f_He = y_he / (4.0 * (1.0 - y_he))
    xe_e = np.where(z_e > rec["z"][-1], 1.0 + f_He, np.interp(z_e, rec["z"], rec["Xe"]))
    dtau_e = a_e * (n_H0 * ((1.0 + z_e) ** 3) * xe_e) * SIGMA_T_M2 * MPC_M

    Nk = len(k_arr)
    k = k_arr[None, :]
    k2 = k * k
    ln_k_arr = np.log(k_arr)
    idx_Fg = 5
    idx_Gg = idx_Fg + (lmax + 1)
    idx_Nu = idx_Gg + (lmax + 1)
    idx_pol = idx_Nu + (lmax + 1)  # [Dhat_pol, Qhat_pol]
    n_tot = idx_pol + 2
    ell_col = np.arange(3, lmax, dtype=float)[:, None]

    is_diel = pol_closure in ("dielectric_eq99", "dielectric_eq94", "dielectric_eq122")

    # Exact Ma-Bertschinger super-horizon ICs at z = 2.5e7 (R_prim == 1)
    a0, calH0, eta0 = a_e[0], calH_e[0], eta_e[0]
    gm0 = (1.0 + cdiff_e[0]) if is_diel else 1.0
    rc0, rb0 = 1.5 * H100_2 * gm0 * (wc0 / a0), 1.5 * H100_2 * gm0 * (wb0 / a0)
    rg0, rnu0 = 1.5 * H100_2 * gm0 * (wg0 / (a0 ** 2)), 1.5 * H100_2 * gm0 * (wnu0 / (a0 ** 2))
    What0 = What_e[0] if pol_closure == "fluid" else 0.0

    R_fs = rnu0 / (rg0 + rnu0 + 0.75 * What0)
    psi_0 = -1.0 / (1.5 + 0.4 * R_fs)
    phi_0 = (1.0 + 0.4 * R_fs) * psi_0
    t_0 = 0.5 * (k_arr ** 2) * eta0 * psi_0

    Y = np.zeros((n_tot, Nk))
    Y[0] = phi_0
    Y[2], Y[4], Y[idx_Fg + 1], Y[idx_Nu + 1] = t_0, t_0, t_0, t_0
    Y[idx_Nu + 2] = (k_arr ** 2) * (phi_0 - psi_0) / (2.0 * rnu0)

    mom_0 = (rc0 + rb0 + (4.0 / 3.0) * (rg0 + rnu0) + What0) * t_0
    drho_req = -(k_arr ** 2) * phi_0 - 3.0 * calH0 * mom_0 / (k_arr ** 2)
    delta_rad_0 = drho_req / (0.75 * (rc0 + rb0) + rg0 + rnu0 + 0.75 * What0)
    Y[1], Y[3] = 0.75 * delta_rad_0, 0.75 * delta_rad_0
    Y[idx_Fg], Y[idx_Nu] = delta_rad_0, delta_rad_0
    if pol_closure == "fluid" and What0 > 1e-45:
        Qhat_0 = What0 * t_0
        Y[idx_pol] = 0.75 * What0 * delta_rad_0 + 3.0 * calH0 * Qhat_0 / (k_arr ** 2)
        Y[idx_pol + 1] = Qhat_0

    def apply_thomson(Ys, dt_tau, Rb):
        inv_1pR = 1.0 / (1.0 + Rb)
        t_cm = (Rb * Ys[4] + Ys[idx_Fg + 1]) * inv_1pR
        slip_new = (Ys[4] - Ys[idx_Fg + 1]) * math.exp(-dt_tau * (1.0 + 1.0 / Rb))
        Ys[4] = t_cm + slip_new * inv_1pR
        Ys[idx_Fg + 1] = t_cm - Rb * slip_new * inv_1pR
        Pi = Ys[idx_Fg + 2] + Ys[idx_Gg] + Ys[idx_Gg + 2]
        e1 = math.exp(-dt_tau)
        ed = math.exp(-0.3 * dt_tau) - e1
        Ys[idx_Fg + 2] = e1 * Ys[idx_Fg + 2] + (1.0 / 7.0) * ed * Pi
        Ys[idx_Gg]     = e1 * Ys[idx_Gg]     + (5.0 / 7.0) * ed * Pi
        Ys[idx_Gg + 2] = e1 * Ys[idx_Gg + 2] + (1.0 / 7.0) * ed * Pi
        Ys[idx_Gg + 1] *= e1
        Ys[idx_Fg + 3 : idx_Fg + lmax + 1] *= e1
        Ys[idx_Gg + 3 : idx_Gg + lmax + 1] *= e1

    def adv_e(Ys, av, chv, etv, cdiff, dln1pcd, pgrad, What, tp3ca2, fact):
        gm = (1.0 + cdiff) if is_diel else 1.0
        rc, rb = 1.5 * H100_2 * gm * (wc0 / av), 1.5 * H100_2 * gm * (wb0 / av)
        inv_a2 = 1.0 / (av * av)
        rg, rnu = 1.5 * H100_2 * gm * wg0 * inv_a2, 1.5 * H100_2 * gm * wnu0 * inv_a2
        What_use = What if pol_closure == "fluid" else 0.0

        Fg2, Fnu2 = Ys[idx_Fg + 2], Ys[idx_Nu + 2]
        psi = Ys[0] - 2.0 * (rg * Fg2 + rnu * Fnu2) / k2[0]
        Qhat = Ys[idx_pol + 1] if pol_closure == "fluid" else 0.0
        mom = rc * Ys[2] + rb * Ys[4] + (4.0 / 3.0) * (rg * Ys[idx_Fg + 1] + rnu * Ys[idx_Nu + 1]) + Qhat
        phip = mom / k2[0] - chv * psi

        if is_diel:
            pond_damp = chv * dln1pcd
            drho_phys_a2 = (rc * Ys[1] + rb * Ys[3] + rg * Ys[idx_Fg] + rnu * Ys[idx_Nu]) / gm
            pond_force = k2[0] * pgrad * drho_phys_a2
        else:
            pond_damp = 0.0
            pond_force = 0.0

        dY = np.zeros_like(Ys)
        dY[0] = phip
        dY[1] = 3.0 * phip - Ys[2]
        dY[2] = k2[0] * psi + pond_force - (chv + pond_damp) * Ys[2]
        dY[3] = 3.0 * phip - Ys[4]
        dY[4] = k2[0] * psi + pond_force - (chv + pond_damp) * Ys[4]

        dY[idx_Fg] = 4.0 * phip - (4.0 / 3.0) * Ys[idx_Fg + 1]
        dY[idx_Fg + 1] = k2[0] * (0.25 * Ys[idx_Fg] - 0.5 * Fg2 + psi) + pond_force - pond_damp * Ys[idx_Fg + 1]
        dY[idx_Fg + 2] = (8.0 / 15.0) * Ys[idx_Fg + 1] - 0.6 * k[0] * Ys[idx_Fg + 3]
        dY[idx_Fg + 3 : idx_Fg + lmax] = (k / (2.0 * ell_col + 1.0)) * (
            ell_col * Ys[idx_Fg + 2 : idx_Fg + lmax - 1] - (ell_col + 1.0) * Ys[idx_Fg + 4 : idx_Fg + lmax + 1]
        )
        dY[idx_Fg + lmax] = k[0] * Ys[idx_Fg + lmax - 1] - ((lmax + 1.0) / etv) * Ys[idx_Fg + lmax]

        dY[idx_Gg] = -k[0] * Ys[idx_Gg + 1]
        dY[idx_Gg + 1] = (k[0] / 3.0) * (Ys[idx_Gg] - 2.0 * Ys[idx_Gg + 2])
        dY[idx_Gg + 2] = (k[0] / 5.0) * (2.0 * Ys[idx_Gg + 1] - 3.0 * Ys[idx_Gg + 3])
        dY[idx_Gg + 3 : idx_Gg + lmax] = (k / (2.0 * ell_col + 1.0)) * (
            ell_col * Ys[idx_Gg + 2 : idx_Gg + lmax - 1] - (ell_col + 1.0) * Ys[idx_Gg + 4 : idx_Gg + lmax + 1]
        )
        dY[idx_Gg + lmax] = k[0] * Ys[idx_Gg + lmax - 1] - ((lmax + 1.0) / etv) * Ys[idx_Gg + lmax]

        dY[idx_Nu] = 4.0 * phip - (4.0 / 3.0) * Ys[idx_Nu + 1]
        dY[idx_Nu + 1] = k2[0] * (0.25 * Ys[idx_Nu] - 0.5 * Fnu2 + psi) + pond_force - pond_damp * Ys[idx_Nu + 1]
        dY[idx_Nu + 2] = (8.0 / 15.0) * Ys[idx_Nu + 1] - 0.6 * k[0] * Ys[idx_Nu + 3]
        dY[idx_Nu + 3 : idx_Nu + lmax] = (k / (2.0 * ell_col + 1.0)) * (
            ell_col * Ys[idx_Nu + 2 : idx_Nu + lmax - 1] - (ell_col + 1.0) * Ys[idx_Nu + 4 : idx_Nu + lmax + 1]
        )
        dY[idx_Nu + lmax] = k[0] * Ys[idx_Nu + lmax - 1] - ((lmax + 1.0) / etv) * Ys[idx_Nu + lmax]

        if pol_closure == "fluid" and What_use > 1e-45:
            cs2 = cs2_base * fact
            Dhat = Ys[idx_pol]
            enth_tot = rc + rb + (4.0 / 3.0) * (rg + rnu) + What_use
            dY[idx_pol] = 3.0 * What_use * (phip + chv * psi) - chv * Dhat - (1.0 + 3.0 * enth_tot / k2[0]) * Qhat
            dY[idx_pol + 1] = k2[0] * (cs2 * Dhat + What_use * psi) - chv * tp3ca2 * Qhat

        return dY

    def extract_comoving_Delta_cb(Ys, i_step):
        """Gauge-invariant comoving clustering density contrast Delta_cb = delta_cb^(CN) + 3*calH*theta_cb/k^2."""
        av, chv = a_e[i_step], calH_e[i_step]
        if pol_closure == "fluid" and model.pre_eq_pin_frac > 0.0:
            D_pin_comov = Ys[idx_pol] / (1.5 * H100_2 / av)
            Delta_bare = (
                wc0 * (Ys[1] + 3.0 * chv * Ys[2] / (k_arr ** 2)) +
                wb0 * (Ys[3] + 3.0 * chv * Ys[4] / (k_arr ** 2))
            )
            return (Delta_bare + D_pin_comov) / model.omega_cb
        dcb_cn = (wc0 * Ys[1] + wb0 * Ys[3]) / (wc0 + wb0)
        tcb_cn = (wc0 * Ys[2] + wb0 * Ys[4]) / (wc0 + wb0)
        return dcb_cn + 3.0 * chv * tcb_cn / (k_arr ** 2)

    Delta_prev = None
    for i in range(n_early - 1):
        if i == n_early - 2:
            Delta_prev = extract_comoving_Delta_cb(Y, i)

        ai, chi, eti = a_e[i], calH_e[i], eta_e[i]
        an, chn, etn = a_e[i + 1], calH_e[i + 1], eta_e[i + 1]
        am, chm, etm = 0.5 * (ai + an), 0.5 * (chi + chn), 0.5 * (eti + etn)
        deta = etn - eti
        Rb_m = (3.0 * wb0 * am) / (4.0 * wg0)
        dt_half = 0.5 * deta * 0.5 * (dtau_e[i] + dtau_e[i + 1])

        apply_thomson(Y, dt_half, Rb_m)

        cd_m = 0.5 * (cdiff_e[i] + cdiff_e[i + 1])
        dl_m = 0.5 * (dln1pcd_e[i] + dln1pcd_e[i + 1])
        pg_m = 0.5 * (pgrad_e[i] + pgrad_e[i + 1])
        Wh_m = 0.5 * (What_e[i] + What_e[i + 1])
        tp_m = 0.5 * (tp3ca2_e[i] + tp3ca2_e[i + 1])
        fa_m = 0.5 * (fact_e[i] + fact_e[i + 1])

        k1 = adv_e(Y, ai, chi, eti, cdiff_e[i], dln1pcd_e[i], pgrad_e[i], What_e[i], tp3ca2_e[i], fact_e[i])
        k2_r = adv_e(Y + 0.5 * deta * k1, am, chm, etm, cd_m, dl_m, pg_m, Wh_m, tp_m, fa_m)
        k3_r = adv_e(Y + 0.5 * deta * k2_r, am, chm, etm, cd_m, dl_m, pg_m, Wh_m, tp_m, fa_m)
        k4_r = adv_e(Y + deta * k3_r, an, chn, etn, cdiff_e[i + 1], dln1pcd_e[i + 1], pgrad_e[i + 1], What_e[i + 1], tp3ca2_e[i + 1], fact_e[i + 1])
        Y += (deta / 6.0) * (k1 + 2.0 * k2_r + 2.0 * k3_r + k4_r)

        apply_thomson(Y, dt_half, Rb_m)

    Delta_cb_220 = extract_comoving_Delta_cb(Y, n_early - 1)
    dDelta_dx_220 = (Delta_cb_220 - Delta_prev) / (x_e[-1] - x_e[-2])

    x_l = np.linspace(x_e[-1], 0.0, n_late)
    a_l = np.exp(x_l)
    z_l = 1.0 / a_l - 1.0
    E_l = model.E_of_z(z_l)
    dlnE_l = np.gradient(np.log(E_l), x_l)
    chig_l = model.chi_g(z_l)
    eta_visc_l = macro_viscosity_eta(z_l) if model.has_positive_backbone_enthalpy() else np.zeros_like(z_l)
    Zeff_l = 1.0 + (eta_visc_l ** 2)

    dx_l = x_l[1] - x_l[0]
    D_hist = np.zeros((Nk, n_late))
    V_hist = np.zeros((Nk, n_late))
    D_hist[:, 0] = Delta_cb_220
    V_hist[:, 0] = dDelta_dx_220

    def late_rhs(av, Ev, dlnEv, cgv, Zeffv, Dv, Vv):
        k_fs = 0.0464 * math.sqrt(model.omega_m) * math.sqrt(av)  # Mpc^-1 for 1 massive state (m_nu = 0.06 eV)
        F_nu_cl = 1.0 / (1.0 + (k_arr / k_fs) ** 2)
        y_nu = Y_NU0 * av
        f_nr = y_nu / math.sqrt(9.9 + y_nu ** 2)
        w_clust = model.omega_cb + OMEGA_NU_0 * f_nr * F_nu_cl
        src = 1.5 * (1.0 + cgv) * (w_clust / (av ** 3)) / ((model.h * Ev) ** 2)
        fric = 2.0 * Zeffv + dlnEv
        return Vv, src * Dv - fric * Vv

    for i in range(n_late - 1):
        D0, V0 = D_hist[:, i], V_hist[:, i]
        ai, Ei, dEi, cgi, Zi = a_l[i], E_l[i], dlnE_l[i], chig_l[i], Zeff_l[i]
        an, En, dEn, cgn, Zn = a_l[i + 1], E_l[i + 1], dlnE_l[i + 1], chig_l[i + 1], Zeff_l[i + 1]
        am, Em, dEm, cgm, Zm = 0.5 * (ai + an), 0.5 * (Ei + En), 0.5 * (dEi + dEn), 0.5 * (cgi + cgn), 0.5 * (Zi + Zn)

        k1d, k1v = late_rhs(ai, Ei, dEi, cgi, Zi, D0, V0)
        k2d, k2v = late_rhs(am, Em, dEm, cgm, Zm, D0 + 0.5 * dx_l * k1d, V0 + 0.5 * dx_l * k1v)
        k3d, k3v = late_rhs(am, Em, dEm, cgm, Zm, D0 + 0.5 * dx_l * k2d, V0 + 0.5 * dx_l * k2v)
        k4d, k4v = late_rhs(an, En, dEn, cgn, Zn, D0 + dx_l * k3d, V0 + dx_l * k3v)
        D_hist[:, i + 1] = D0 + (dx_l / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d)
        V_hist[:, i + 1] = V0 + (dx_l / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

    P_R = A_s * ((k_arr / 0.05) ** (n_s - 1.0))
    u8 = k_arr * (8.0 / model.h)
    W_TH = 3.0 * (np.sin(u8) - u8 * np.cos(u8)) / (u8 ** 3)

    def sigma8_at_idx(idx_z):
        av = a_l[idx_z]
        k_fs = 0.0464 * math.sqrt(model.omega_m) * math.sqrt(av)
        F_nu = 1.0 / (1.0 + (k_arr / k_fs) ** 2)
        y_nu = Y_NU0 * av
        f_nr = y_nu / math.sqrt(9.9 + y_nu ** 2)
        dm = D_hist[:, idx_z] * (model.omega_cb + OMEGA_NU_0 * f_nr * F_nu) / model.omega_m
        return math.sqrt(float(_trapz(P_R * (dm ** 2) * (W_TH ** 2) / k_arr, k_arr)))

    sigma8_0 = sigma8_at_idx(n_late - 1)
    Om_phys_0 = model.omega_m / (model.h ** 2)
    S8_WL = sigma8_0 * math.sqrt(Om_phys_0 / 0.3)

    ik_rsd = int(np.argmin(np.abs(k_arr - 0.10 * model.h)))
    fs8_raw_list = []
    fs8_0067 = 0.0
    for pt in RSD_9PT_DATA:
        zp = pt["z"]
        xp = -math.log(1.0 + zp)
        idx_hi = min(n_late - 1, max(1, int(np.searchsorted(x_l, xp))))
        idx_lo = idx_hi - 1
        wt = (xp - x_l[idx_lo]) / (x_l[idx_hi] - x_l[idx_lo])
        s8_z = (1.0 - wt) * sigma8_at_idx(idx_lo) + wt * sigma8_at_idx(idx_hi)
        f_lo = V_hist[ik_rsd, idx_lo] / D_hist[ik_rsd, idx_lo]
        f_hi = V_hist[ik_rsd, idx_hi] / D_hist[ik_rsd, idx_hi]
        fs8_th = ((1.0 - wt) * f_lo + wt * f_hi) * s8_z
        if abs(zp - 0.067) < 1e-4:
            fs8_0067 = fs8_th
        fs8_raw_list.append(fs8_th)

    z_asc = z_l[::-1]
    a_asc = a_l[::-1]
    H_Mpc_asc = H0_Mpc * E_l[::-1]
    inv_H_asc = 1.0 / H_Mpc_asc
    chi_asc = np.zeros_like(z_asc)
    chi_asc[1:] = np.cumsum(0.5 * (inv_H_asc[:-1] + inv_H_asc[1:]) * np.diff(z_asc))
    dln1pcg_asc = np.gradient(np.log(1.0 + chig_l), x_l)[::-1]
    cg_asc = chig_l[::-1]
    D_rev_all = D_hist[:, ::-1]
    V_rev_all = V_hist[:, ::-1]

    def calc_tomo_isw(z_min, z_max, ell_ref=30.0):
        mask = (z_asc >= z_min) & (z_asc <= z_max)
        zw, aw, Hw, chiw = z_asc[mask], a_asc[mask], H_Mpc_asc[mask], chi_asc[mask]
        cgw, dlncgw = cg_asc[mask], dln1pcg_asc[mask]
        Wg = np.sin(math.pi * (zw - z_min) / (z_max - z_min)) ** 2
        Wg /= _trapz(Wg, zw)

        D_rev, V_rev = D_rev_all[:, mask], V_rev_all[:, mask]
        ig_Tg = np.zeros_like(zw)
        ig_gg = np.zeros_like(zw)
        for j in range(len(zw)):
            kj = (ell_ref + 0.5) / max(chiw[j], 10.0)
            ln_kj = math.log(kj)
            Dj = float(np.interp(ln_kj, ln_k_arr, D_rev[:, j]))
            Vj = float(np.interp(ln_kj, ln_k_arr, V_rev[:, j]))
            PRj = A_s * ((kj / 0.05) ** (n_s - 1.0))
            Pm_j = (2.0 * (math.pi ** 2) / (kj ** 3)) * PRj * (Dj ** 2)
            fj = Vj / Dj
            calHj = aw[j] * Hw[j]
            d2Phi_deta = 3.0 * H100_2 * model.omega_cb * ((1.0 + cgw[j]) / aw[j]) * calHj * (1.0 - fj - dlncgw[j]) / (kj ** 2)
            ig_gg[j] = (Hw[j] / (chiw[j] ** 2)) * (Wg[j] ** 2) * Pm_j
            ig_Tg[j] = (1.0 / (chiw[j] ** 2)) * Wg[j] * d2Phi_deta * Pm_j

        return float(_trapz(ig_Tg, zw)), float(_trapz(ig_gg, zw))

    def calc_c20_isw_auto(ell_val=20.0):
        mask = (z_asc >= 0.015) & (z_asc <= 5.0)
        zw, aw, Hw, chiw = z_asc[mask], a_asc[mask], H_Mpc_asc[mask], chi_asc[mask]
        cgw, dlncgw = cg_asc[mask], dln1pcg_asc[mask]
        D_rev, V_rev = D_rev_all[:, mask], V_rev_all[:, mask]
        ig_auto = np.zeros_like(zw)
        for j in range(len(zw)):
            kj = (ell_val + 0.5) / max(chiw[j], 10.0)
            if kj < k_arr[0] or kj > k_arr[-1]:
                continue
            ln_kj = math.log(kj)
            Dj = float(np.interp(ln_kj, ln_k_arr, D_rev[:, j]))
            Vj = float(np.interp(ln_kj, ln_k_arr, V_rev[:, j]))
            PRj = A_s * ((kj / 0.05) ** (n_s - 1.0))
            Pm_j = (2.0 * (math.pi ** 2) / (kj ** 3)) * PRj * (Dj ** 2)
            fj = Vj / Dj
            calHj = aw[j] * Hw[j]
            d2Phi_deta = 3.0 * H100_2 * model.omega_cb * ((1.0 + cgw[j]) / aw[j]) * calHj * (1.0 - fj - dlncgw[j]) / (kj ** 2)
            ig_auto[j] = (1.0 / (Hw[j] * (chiw[j] ** 2))) * (d2Phi_deta ** 2) * Pm_j
        return float(_trapz(ig_auto, zw))

    CTg_low, Cgg_low = calc_tomo_isw(0.05, 0.40, ell_ref=20.0)
    CTg_jam, Cgg_jam = calc_tomo_isw(0.40, 0.80, ell_ref=30.0)
    C20_isw = calc_c20_isw_auto(20.0)

    chi_star = bg_info["chi_star_Mpc"]
    z_tail = np.geomspace(z_asc[-1] * 1.001, 1089.90, 300)
    a_tail = 1.0 / (1.0 + z_tail)
    H_tail = H0_Mpc * model.E_of_z(z_tail)
    inv_H_t = 1.0 / H_tail
    chi_tail = chi_asc[-1] + (z_tail[0] - z_asc[-1]) * 0.5 * (inv_H_asc[-1] + inv_H_t[0]) + np.concatenate([
        [0.0], np.cumsum(0.5 * (inv_H_t[:-1] + inv_H_t[1:]) * np.diff(z_tail))
    ])
    D_tail = D_rev_all[:, -1][:, None] * (a_tail[None, :] / a_asc[-1])

    z_lens = np.concatenate([z_asc, z_tail])
    a_lens = np.concatenate([a_asc, a_tail])
    H_lens = np.concatenate([H_Mpc_asc, H_tail])
    chi_lens = np.concatenate([chi_asc, chi_tail])
    cg_lens = np.concatenate([cg_asc, model.chi_g(z_tail)])
    D_lens = np.concatenate([D_rev_all, D_tail], axis=1)

    def calc_cl_phiphi(L_val):
        mask_l = (z_lens >= 0.01) & (chi_lens < chi_star * 0.999)
        zl_w, al_w, Hl_w, chil_w, cgl_w = z_lens[mask_l], a_lens[mask_l], H_lens[mask_l], chi_lens[mask_l], cg_lens[mask_l]
        Dl_w = D_lens[:, mask_l]
        ig_lens = np.zeros_like(zl_w)
        Lp = L_val + 0.5
        for j in range(len(zl_w)):
            kj = Lp / max(chil_w[j], 5.0)
            if kj < k_arr[0] or kj > k_arr[-1]:
                continue
            Dj = float(np.interp(math.log(kj), ln_k_arr, Dl_w[:, j]))
            PRj = A_s * ((kj / 0.05) ** (n_s - 1.0))
            Phi_amp = 1.5 * H100_2 * (1.0 + cgl_w[j]) * model.omega_cb * Dj / (al_w[j] * (kj ** 2))
            P_Phi = (2.0 * (math.pi ** 2) / (kj ** 3)) * PRj * (Phi_amp ** 2)
            W_lens = (chi_star - chil_w[j]) / (chi_star * chil_w[j])
            ig_lens[j] = (4.0 / (Hl_w[j] * (chil_w[j] ** 2))) * (W_lens ** 2) * P_Phi
        return float(_trapz(ig_lens, zl_w))

    return {
        "sigma8_raw": sigma8_0, "Om_phys_0": Om_phys_0, "S8_WL_raw": S8_WL,
        "fs8_0067_raw": fs8_0067, "fs8_raw_vec": np.array(fs8_raw_list, dtype=float),
        "CTg_low": CTg_low, "Cgg_low": Cgg_low, "CTg_jam": CTg_jam, "Cgg_jam": Cgg_jam,
        "C20_isw": C20_isw,
        "cl_phi": (calc_cl_phiphi(60.0), calc_cl_phiphi(250.0), calc_cl_phiphi(800.0)),
    }


def run_stage_lss(suite):
    zd = suite["z_drag_cal"]
    k_grid = np.geomspace(1.5e-4, 1.5, 110)

    runs = [
        ("Planck18_LCDM",             suite["planck"],        "none",            1.0 / 3.0, 0.9649),
        ("ThickSeam_Bingham_ns989",   suite["bingham"],       "dielectric_eq99", 1.0 / 3.0, 0.9890),
        ("ThickSeam_ZenerHalf_ns989", suite["zener_half"],    "dielectric_eq99", 1.0 / 3.0, 0.9890),
        ("ThickSeam_ZenerConv_ns989", suite["zener_conv"],    "dielectric_eq99", 1.0 / 3.0, 0.9890),
        ("Thin_2BZener_r0_k0",        suite["thin_r0"],       "none",            1.0 / 3.0, 0.9649),
        ("Thin_2BZener_rI_k0",        suite["thin_rI"],       "none",            1.0 / 3.0, 0.9649),
        ("Thin_2BZener_r0_BBN",       suite["thin_bbn"],      "none",            1.0 / 3.0, 0.9649),
        ("Thin_PureElastic_wm1",      suite["thin_w1"],       "none",            1.0 / 3.0, 0.9649),
        ("PreRec_p3_k1_r0_cs1/3",     suite["p3_k1_r0"],      "fluid",           1.0 / 3.0, 0.9649),
        ("PreRec_p3_k1_rI_cs1/3",     suite["p3_k1_rI"],      "fluid",           1.0 / 3.0, 0.9649),
        ("PreRec_p3_Om303_r0_cs1/3",  suite["p3_k2_303_r0"],  "fluid",           1.0 / 3.0, 0.9649),
        ("PreRec_p3_Om303_rI_cs1/3",  suite["p3_k2_303_rI"],  "fluid",           1.0 / 3.0, 0.9649),
        ("PreRec_p3_Om295_r0_cs1/3",  suite["p3_k2_295_r0"],  "fluid",           1.0 / 3.0, 0.9649),
        ("PreRec_p3_Om295_rI_cs1/3",  suite["p3_k2_295_rI"],  "fluid",           1.0 / 3.0, 0.9649),
        ("RadDip_PinEq_p2.38_cs2=1",  suite["rad_pin"],       "fluid",           1.0,       0.9649),
        ("RadDip_PinEq_p2.38_cs1/3",  suite["rad_pin"],       "fluid",           1.0 / 3.0, 0.9649),
        ("RadDip_Pure_p2.61_cs1/3",   suite["rad_pure"],      "fluid",           1.0 / 3.0, 0.9649),
    ]

    print("=" * 126)
    print(f"STAGE 3: Coupled Boltzmann LSS Growth (sigma_8, S_{{8,WL}}, RSD), ISW & Limber C_L^{{phiphi}} (Nk = {len(k_grid)}, z_c = 1.5e6)")
    print("=" * 126)
    out = {}
    for label, mod, clos, cs2, nsv in runs:
        out[label] = solve_full_lss_isw(mod, k_grid, z_drag_ref=zd, pol_closure=clos, cs2_base=cs2, n_s=nsv)

    pl_res = out["Planck18_LCDM"]
    cal_s8 = 0.8111 / pl_res["sigma8_raw"]
    rsd_obs = np.array([pt["fs8"] for pt in RSD_9PT_DATA], dtype=float)
    rsd_err = np.array([pt["err"] for pt in RSD_9PT_DATA], dtype=float)
    chi2_pl_rsd = float(np.sum(((pl_res["fs8_raw_vec"] * cal_s8 - rsd_obs) / rsd_err) ** 2))

    hdr = (
        f"{'Model / Closure':26s} | {'Om_ph':6s} | {'sig8_c':6s} | {'S8_WL':6s} | "
        f"{'fs8_067':7s} | {'dChi2_RSD':9s} | {'C20_ISW':7s} | {'AISW_lo':7s} | {'AISW_04_08':10s} | {'C_phi(60/250/800)':18s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for label, _, _, _, _ in runs:
        r = out[label]
        s8_cal = r["sigma8_raw"] * cal_s8
        S8_cal = r["S8_WL_raw"] * cal_s8
        fs8_067_cal = r["fs8_0067_raw"] * cal_s8
        chi2_rsd_cal = float(np.sum(((r["fs8_raw_vec"] * cal_s8 - rsd_obs) / rsd_err) ** 2))
        dchi2_rsd = chi2_rsd_cal - chi2_pl_rsd
        c20_rat = r["C20_isw"] / pl_res["C20_isw"]
        A_isw_lo = (r["CTg_low"] / pl_res["CTg_low"]) * math.sqrt(pl_res["Cgg_low"] / r["Cgg_low"])
        A_isw_jam = (r["CTg_jam"] / pl_res["CTg_jam"]) * math.sqrt(pl_res["Cgg_jam"] / r["Cgg_jam"])
        phi_str = f"{r['cl_phi'][0]/pl_res['cl_phi'][0]:4.2f} / {r['cl_phi'][1]/pl_res['cl_phi'][1]:4.2f} / {r['cl_phi'][2]/pl_res['cl_phi'][2]:4.2f}"
        print(
            f"{label:26s} | {r['Om_phys_0']:6.4f} | {s8_cal:6.4f} | {S8_cal:6.4f} | "
            f"{fs8_067_cal:7.4f} | {dchi2_rsd:+9.2f} | {c20_rat:6.2f}x | "
            f"{A_isw_lo:7.2f} | {A_isw_jam:10.2f} | {phi_str:18s}"
        )

    print(
        f"\nPlanck18_LCDM 9-pt RSD chi^2 = {chi2_pl_rsd:.2f} | Boltzmann raw-to-CAMB calibration factor = {cal_s8:.5f}\n"
        "  [Note] Stage 3 reports full-Boltzmann + scale-dependent 0.06 eV massive-nu RSD dChi2 "
        "(vs. Eisenstein-Hu background-ODE RSD in Table 5 / `ved_auto_download_and_verify.py`).\n"
    )


# =============================================================================
# 5. Stage 4: Section 7.7 S-Rescaled (tilde_Delta, tilde_q) Perturbation Gate
# =============================================================================
def run_stage_vac(suite):
    """
    Direct conformal-Newtonian (B = 0) verification of Manuscript v6.8-v10 Section 7.7's S-rescaled
    luminal-backbone perturbation ODEs (tilde_Delta = Delta_rho_bg^(vac)/S, tilde_q = q_bg/S)
    on Thin_2B_Zener_r0_k0 (Delta_Omega_pin = 0, rho_rel > 0) from z = 99 -> 0 across the
    z ~ 58.84 IEEE-754 float64 underflow boundary of S(z) without 1/S division.
    """
    mod = suite["thin_r0"]
    H0_Mpc = mod.H0 / C_KMS
    Om_m0 = mod.omega_m / (mod.h ** 2)
    Om_DE0 = 1.0 - Om_m0  # Exact E^2(0) = 1 closure for 2-component {matter + 2B-Zener DE} ODE test
    r0_2b = mod.r0_2b

    c1_eta = 2.0 * math.sqrt(P_C) * (math.sqrt(P_C) + math.sqrt(P_C - ZETA_SAT))
    c2_eta = ZETA_SAT - 2.0 * P_C - 2.0 * math.sqrt(P_C * (P_C - ZETA_SAT))

    a_ini = 0.01  # z_ini = 99.0 > 58.84 (above float64 underflow of S(z))
    N_ini = math.log(a_ini)

    def rhs_sub_99(N, y):
        z = math.expm1(-N)
        S_val = sigmoid_jam_exact_float(z)
        rz = math.exp(3.0 * ZETA_SAT * float(I_jam_integral(z)))
        rho_m_n = Om_m0 * ((1.0 + z) ** 3)
        rho_rel_n = Om_DE0 * (r0_2b * rz) / (1.0 + r0_2b)
        E2 = rho_m_n + Om_DE0 * (1.0 + r0_2b * rz) / (1.0 + r0_2b)
        W_n = ZETA_SAT * S_val * rho_rel_n
        dlnh = -1.5 * (rho_m_n + W_n) / E2
        eta_val = S_val * (c1_eta + c2_eta * S_val)
        return [float(y[1]), 1.5 * (rho_m_n / E2) * float(y[0]) - (2.0 + dlnh + 2.0 * (eta_val ** 2)) * float(y[1])]

    sol_sub = solve_ivp(rhs_sub_99, (N_ini, 0.0), [a_ini, a_ini], method="Radau", rtol=1e-10, atol=1e-14)
    D_sub_ratio = float(sol_sub.y[0, -1]) / a_ini

    print("=" * 134)
    print("STAGE 4: Section 7.7 S-Rescaled Luminal-Backbone Perturbation Gate (z = 99 -> 0, Crossing z = 58.84 float64 Underflow)")
    print("=" * 134)
    print(
        f"{'Wavenumber k (Mpc^-1)':<21} | {'Tr(J_tilde) [z=99/0]':>21} | {'min det(J_tilde)':>16} | {'00-Einstein Err':>15} | "
        f"{'|drho_bg/drho_m|(0)':>19} | {'1e-16 Roundoff |dqk|':>20} | {'D_rel / D_sub':>13}"
    )
    print("-" * 134)

    S0 = sigmoid_jam_exact_float(0.0)
    for k_Mpc in (1.0e-4, 1.0e-2, 1.0e-1):
        def make_rhs(kv):
            def rhs_coupled(N, y):
                dm, thmk, Dt, qtk, Phi = y
                a = math.exp(N)
                z = 1.0 / a - 1.0
                S_val = sigmoid_jam_exact_float(z)
                dlnS = ((1.0 + z) / DZ_TRANS) * (1.0 - S_val)
                rz = math.exp(3.0 * ZETA_SAT * float(I_jam_integral(z)))
                rho_m_n = Om_m0 * ((1.0 + z) ** 3)
                rho_rel_n = Om_DE0 * (r0_2b * rz) / (1.0 + r0_2b)
                W_over_S = ZETA_SAT * rho_rel_n
                W_n = S_val * W_over_S
                E2 = rho_m_n + Om_DE0 * (1.0 + r0_2b * rz) / (1.0 + r0_2b)
                Hc = a * H0_Mpc * math.sqrt(E2)
                a2H02 = (a * H0_Mpc) ** 2
                dHc_dN = Hc - 1.5 * (a2H02 / Hc) * (rho_m_n + W_n)

                qk = S_val * qtk
                dPhi_dN = 1.5 * (a2H02 / (kv * Hc)) * (rho_m_n * thmk + qk) - Phi

                eta_over_S = c1_eta + c2_eta * S_val
                Ft_kHc = 2.0 * S_val * (eta_over_S ** 2) * rho_m_n * (thmk - qtk / W_over_S)
                F_kHc = S_val * Ft_kHc

                d_dm = 3.0 * dPhi_dN - (kv / Hc) * thmk
                d_thmk = (kv / Hc) * Phi - thmk - (F_kHc / rho_m_n)

                coeff_q = (kv / Hc) + 3.0 * (Hc - dHc_dN) / kv
                d_Dt = 3.0 * W_over_S * (dPhi_dN + Phi) + (3.0 * Hc / kv) * Ft_kHc - (3.0 + dlnS) * Dt - coeff_q * qtk
                d_qtk = (kv / Hc) * (Dt + W_over_S * Phi) - (1.0 + 3.0 * ZETA_SAT * S_val) * qtk + Ft_kHc
                return [d_dm, d_thmk, d_Dt, d_qtk, dPhi_dN]
            return rhs_coupled

        rz_i = math.exp(3.0 * ZETA_SAT * _I_DE_INF)
        E2_i = Om_m0 * (a_ini ** -3) + Om_DE0 * (1.0 + r0_2b * rz_i) / (1.0 + r0_2b)
        Hc_i = a_ini * H0_Mpc * np.sqrt(E2_i)
        a2H02_i = (a_ini * H0_Mpc) ** 2
        rho_m_i = Om_m0 * (a_ini ** -3)
        Delta_m_i = a_ini
        Phi_i = -1.5 * a2H02_i * rho_m_i * Delta_m_i / (k_Mpc ** 2)
        thmk_i = (k_Mpc * Hc_i * Phi_i) / (1.5 * a2H02_i * rho_m_i)
        dm_i = Delta_m_i - 3.0 * (Hc_i / k_Mpc) * thmk_i

        rhs_fn = make_rhs(k_Mpc)
        sol0 = solve_ivp(rhs_fn, (N_ini, 0.0), [dm_i, thmk_i, 0.0, 0.0, Phi_i], method="Radau", rtol=1e-9, atol=1e-18)
        sol_eps = solve_ivp(rhs_fn, (N_ini, 0.0), [dm_i, thmk_i, 1e-16, 1e-16, Phi_i], method="Radau", rtol=1e-9, atol=1e-18)

        dm0, thmk0, Dt0, qtk0, Phi0 = sol0.y[:, -1]
        Dvac0 = S0 * Dt0
        qk0 = S0 * qtk0
        qk0_eps = S0 * float(sol_eps.y[3, -1])
        drho_bg0 = Dvac0 - (3.0 * H0_Mpc / k_Mpc) * qk0
        dPhi0 = 1.5 * (H0_Mpc / k_Mpc) * (Om_m0 * thmk0 + qk0) - Phi0

        lhs_00 = (k_Mpc ** 2) * Phi0 + 3.0 * (H0_Mpc ** 2) * (dPhi0 + Phi0)
        rhs_00 = -1.5 * (H0_Mpc ** 2) * (Om_m0 * dm0 + drho_bg0)
        err_00 = abs(lhs_00 - rhs_00) / abs(rhs_00)

        drho_ratio = abs(drho_bg0) / abs(Om_m0 * dm0)
        Delta_m_0 = dm0 + 3.0 * (H0_Mpc / k_Mpc) * thmk0
        D_rel_ratio = (Delta_m_0 / Delta_m_i) / D_sub_ratio

        S99 = sigmoid_jam_exact_float(99.0)
        tr_99 = -(4.0 + 3.0 * ZETA_SAT * S99 + (100.0 / DZ_TRANS) * (1.0 - S99))
        tr_0 = -(4.0 + 3.0 * ZETA_SAT * S0 + (1.0 / DZ_TRANS) * (1.0 - S0))

        min_det_j = 1.0e99
        for N_pt in sol0.t:
            a_pt = math.exp(float(N_pt))
            z_pt = 1.0 / a_pt - 1.0
            S_pt = sigmoid_jam_exact_float(z_pt)
            dlnS_pt = ((1.0 + z_pt) / DZ_TRANS) * (1.0 - S_pt)
            rz_pt = math.exp(3.0 * ZETA_SAT * float(I_jam_integral(z_pt)))
            rm_pt = Om_m0 * ((1.0 + z_pt) ** 3)
            rrel_pt = Om_DE0 * (r0_2b * rz_pt) / (1.0 + r0_2b)
            E2_pt = rm_pt + Om_DE0 * (1.0 + r0_2b * rz_pt) / (1.0 + r0_2b)
            Hc_pt = a_pt * H0_Mpc * math.sqrt(E2_pt)
            one_p_wtot = (rm_pt + ZETA_SAT * S_pt * rrel_pt) / E2_pt
            det_pt = (3.0 + dlnS_pt) * (1.0 + 3.0 * ZETA_SAT * S_pt) + ((k_Mpc / Hc_pt) ** 2) + 4.5 * one_p_wtot
            if det_pt < min_det_j:
                min_det_j = det_pt

        print(
            f"k = {k_Mpc:<17.4f} | {tr_99:9.1f} / {tr_0:8.3f} | {min_det_j:16.4f} | {err_00:15.2e} | "
            f"{drho_ratio:19.2e} | {abs(qk0_eps - qk0):20.2e} | {D_rel_ratio:13.6f}"
        )
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="VED Consolidated 4-Stage Linear Boltzmann, CMB, LSS, ISW & Vacuum Perturbation Audit (v6.8-v10)"
    )
    parser.add_argument(
        "--stage",
        choices=["all", "bg", "cmb", "lss", "vac"],
        default="all",
        help="Select audit stage to execute (all, bg, cmb, lss, vac)",
    )
    args, _ = parser.parse_known_args(argv)

    t0 = time.time()
    suite = build_reference_models()
    if args.stage in ("all", "bg"):
        run_stage_bg(suite)
    if args.stage in ("all", "cmb"):
        run_stage_cmb(suite)
    if args.stage in ("all", "lss"):
        run_stage_lss(suite)
    if args.stage in ("all", "vac"):
        run_stage_vac(suite)
    print(f"Completed `audit_cmb_polarization_lensing_isw.py` (--stage {args.stage}) in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
