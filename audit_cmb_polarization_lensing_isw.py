#!/usr/bin/env python3
"""
VED Validation Suite — Script #27: Coupled Linear Boltzmann, CMB, LSS & ISW Audit
(`audit_cmb_polarization_lensing_isw.py`)

Single self-contained, zero-cache Python verification module combining:
  Stage 1 (Background, Recombination & BAO):
    - Coupled FLRW background unified on the r_d^{Planck} = 147.09 Mpc quadrature grid;
    - Peebles 3-level non-equilibrium H + He II Saha recombination (Radau stiff solver);
    - Planck PR4 opacity-rate (\dot{\kappa}/H), visibility width (\Delta\eta_*/\eta_*),
      and Hu-Sugiyama Kaiser Silk-damping (\ell_D) diagnostics;
    - Official 13-bin DESI DR2 BAO block-covariance audit and strict k = 0 integer-exponent
      (p in {1, 2, 3}) BBN D/H obstruction check for radiation-dipole susceptibility decay.

  Stage 2 (CMB Acoustic Phase & Silk-Damping Hierarchy):
    - Vectorized Bianchi-conserving conformal-Newtonian linear Boltzmann hierarchy
      (z in [1.5e6, 220], l_max = 10, Strang-split exact analytical Thomson step + RK2);
    - Seljak-Zaldarriaga line-of-sight spherical-Bessel projection for unlensed
      D_ell^TT and D_ell^EE across ell in [120, 1920] (peak shifts \Delta\ell_1..\ell_6
      and Silk-damping / polarization peak ratios).

  Stage 3 (Full-Range LSS Growth, RSD, Tomographic ISW & CMB Lensing):
    - Full-range Strang-RK4 early Boltzmann (z = 2.5e7 -> 220) coupled to late-time RK4
      (z = 220 -> 0) with pure quadratic perturbation impedance Z_eff = 1 + \eta_macro^2
      and 0.06 eV massive-neutrino free-streaming across Nk = 110 log-spaced k-modes;
    - Matter clustering \sigma_8, weak-lensing S_{{8,WL}}, 9-point RSD f\sigma_8(z) \chi^2,
      bias-calibrated tomographic ISW cross-correlation amplitudes A_ISW(0.05 < z < 0.40)
      and A_ISW(0.40 < z < 0.80), and Limber CMB lensing ratios C_L^{\phi\phi}/C_L^{\phi\phi,Pl}
      at L = 60, 250, 800.

Usage:
    python3 audit_cmb_polarization_lensing_isw.py              # Runs all 3 stages (~20-25s)
    python3 audit_cmb_polarization_lensing_isw.py --stage bg   # Stage 1 only
    python3 audit_cmb_polarization_lensing_isw.py --stage cmb  # Stage 2 only
    python3 audit_cmb_polarization_lensing_isw.py --stage lss  # Stage 3 only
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

# Cosmological radiation & VED topological lattice invariants
T_CMB_K = 2.7255
Y_HE = 0.2451
N_EFF = 3.046
OMEGA_GAMMA = 2.4728e-5 * (T_CMB_K / 2.7255) ** 4
OMEGA_NU_1 = OMEGA_GAMMA * (7.0 / 8.0) * (4.0 / 11.0) ** (4.0 / 3.0) * (N_EFF / 3.0)
OMEGA_R_REL = OMEGA_GAMMA + 3.0 * OMEGA_NU_1  # 4.1837e-5

P_C = 0.311608
ZETA_SAT = (1.0 / (2.0 * math.pi)) * (1.0 - 2.0 / 137.0)   # 0.1568315
DELTA_OMEGA = ZETA_SAT / 3.0                                # 0.0522772
Y_MAX = 0.418 / 2.0                                         # 0.2090
DELTA_GEO = 0.225
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)                       # 0.177975
G_EARLY_RATIO = 1.0 / (1.0 - DELTA_EFF)                     # 1.216508
CHI_EARLY = G_EARLY_RATIO - 1.0                             # 0.216508
Z_TRANS = (2.0 * (1.0 - P_C) / P_C) ** (1.0 / 3.0) - 1.0    # 0.64097
DZ_TRANS = 0.082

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
OMEGA_NU_0 = float(OMEGA_NU_1 * np.interp(Y_NU0, _Y_TAB, _FD_TAB))  # 0.0006445

# Official 13-Bin DESI DR2 BAO Dataset (Table IV, arXiv:2503.14738)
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
    """Percolation jamming profile S(z) in [0, 1] centered at z_trans = 0.641."""
    arg = np.clip(-(Z_TRANS - np.asarray(z)) / DZ_TRANS, -100.0, 100.0)
    return 1.0 / (1.0 + np.exp(arg))


def macro_viscosity_eta(z):
    """Zero-parameter inter-grain macroscopic viscosity trajectory Eq. (121)."""
    Sz = sigmoid_jam(z)
    term = math.sqrt(P_C) * (1.0 - Sz) - math.sqrt(P_C - ZETA_SAT) * Sz
    return P_C - (term ** 2)


_Z_DE_GRID = np.concatenate([np.linspace(0.0, 6.0, 4001), np.geomspace(6.001, 1e9, 6000)])
_IG_DE = sigmoid_jam(_Z_DE_GRID) / (1.0 + _Z_DE_GRID)
_CUM_DE = np.zeros_like(_Z_DE_GRID)
_CUM_DE[1:] = np.cumsum(0.5 * (_IG_DE[:-1] + _IG_DE[1:]) * np.diff(_Z_DE_GRID))


def f_de_factor(z, alpha_w):
    """Evolution factor exp(+3 * alpha_w * int_0^z S(z')/(1+z') dz') for w_eff(z) = -1 + alpha_w*S(z)."""
    return np.exp(3.0 * alpha_w * np.interp(z, _Z_DE_GRID, _CUM_DE))


# =============================================================================
# 2. Unified VED / LCDM Background + Peebles 3-Level Recombination Engine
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
        z_c=2.0e6,
        delta_omega_jam=0.0,
        pre_eq_pin_frac=0.0,
        alpha_w=0.0,
        convex_gate=True,
        c_i_override=None,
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
        self.convex_gate = bool(convex_gate)

        S0 = float(sigmoid_jam(0.0))
        Om_phys_0 = self.omega_cb / (self.h ** 2)
        Or_tot_0 = (OMEGA_GAMMA + 2.0 * OMEGA_NU_1 + OMEGA_NU_0) / (self.h ** 2)
        g0 = float(self.g_pol(0.0))

        if self.chi_mode == "thick_seam":
            C_I = (1.0 - P_C) / (1.0 - self.delta_omega_jam) - G_EARLY_RATIO * (OMEGA_R_REL / (self.h ** 2))
        else:
            C_I = c_i_override

        if self.convex_gate:
            if C_I is None:
                self.Om_DE0 = 1.0 - g0 * (Om_phys_0 + Or_tot_0) - self.delta_omega_jam * S0
                self.C_I = self.Om_DE0
            else:
                self.C_I = float(C_I)
                self.Om_DE0 = (1.0 - g0 * (Om_phys_0 + Or_tot_0) - self.delta_omega_jam * S0 - self.C_I * (1.0 - S0)) / S0
            self.delta_omega_lat = 0.0
        else:
            fde_inf = float(f_de_factor(1.0e8, self.alpha_w))
            self.C_I = float(C_I)
            self.Om_DE0 = (
                1.0 - g0 * (Om_phys_0 + Or_tot_0) - self.delta_omega_jam * S0 - self.C_I * (1.0 - S0)
            ) / (1.0 - fde_inf * (1.0 - S0))
            self.delta_omega_lat = self.C_I - self.Om_DE0 * fde_inf

    def wcb_of_z(self, z):
        zv = np.asarray(z)
        if self.pre_eq_pin_frac == 0.0:
            return np.full_like(zv, self.omega_cb, dtype=float)
        wrad_rel = OMEGA_R_REL * ((1.0 + zv) ** 4)
        wmat_post = self.omega_cb * ((1.0 + zv) ** 3)
        fr0 = wrad_rel / (wmat_post + wrad_rel)
        return self.omega_cb * (1.0 - self.pre_eq_pin_frac * (fr0 ** 2))

    def chi_g(self, z):
        zv = np.asarray(z, dtype=float)
        if self.chi_mode == "none":
            return np.zeros_like(zv)
        wmat = self.wcb_of_z(zv) * ((1.0 + zv) ** 3)
        wrad_rel = OMEGA_R_REL * ((1.0 + zv) ** 4)
        x_bi = (wmat + wrad_rel) / (OMEGA_R_REL * ((1.0 + self.z_c) ** 4))
        sat = 1.0 / np.sqrt(1.0 + x_bi ** 2)
        if self.chi_mode == "thick_seam":
            Sz = sigmoid_jam(zv)
            chi_raw = (DELTA_EFF * (1.0 - Sz)) / (1.0 - DELTA_EFF * (1.0 - Sz))
            return chi_raw * sat
        elif self.chi_mode == "rad_dipole":
            fr = wrad_rel / (wmat + wrad_rel)
            return CHI_EARLY * (fr ** self.dipole_power) * sat
        raise ValueError(f"Unknown chi_mode: {self.chi_mode}")

    def g_pol(self, z):
        return 1.0 + self.chi_g(z)

    def E_of_z(self, z):
        zv = np.asarray(z, dtype=float)
        wmat = self.wcb_of_z(zv) * ((1.0 + zv) ** 3)
        wnu = OMEGA_NU_1 * fd_massive_nu_ratio(Y_NU0 / (1.0 + zv)) * ((1.0 + zv) ** 4)
        wrad_tot = (OMEGA_GAMMA + 2.0 * OMEGA_NU_1) * ((1.0 + zv) ** 4) + wnu
        gp = self.g_pol(zv)
        Sz = sigmoid_jam(zv)
        fde = f_de_factor(zv, self.alpha_w)
        if self.convex_gate:
            Ovac = Sz * self.Om_DE0 * fde + (1.0 - Sz) * self.C_I
        else:
            Ovac = self.Om_DE0 * fde + self.delta_omega_lat * (1.0 - Sz)
        E2 = gp * (wmat + wrad_tot) / (self.h ** 2) + self.delta_omega_jam * Sz * ((1.0 + zv) ** 3) + Ovac
        return np.sqrt(np.maximum(E2, 1e-30))

    def H_si(self, z):
        return self.h * H100_S * self.E_of_z(z)


def solve_peebles_recombination(model, z_ini=2600.0, z_end=150.0, n_eval=3000):
    """Integrates Peebles 3-level non-equilibrium H + He II Saha recombination ODE."""
    rho_crit_100 = 3.0 * (H100_S ** 2) / (8.0 * math.pi * G_SI)
    n_H0 = (model.omega_b * rho_crit_100) * (1.0 - Y_HE) / MP_KG
    f_He = Y_HE / (4.0 * (1.0 - Y_HE))

    def saha_xp(z):
        T = T_CMB_K * (1.0 + z)
        nH = n_H0 * ((1.0 + z) ** 3)
        rhs = ((ME_KG * KB_JK * T / (2.0 * math.pi * (HBAR_JS ** 2))) ** 1.5 / nH) * math.exp(-E_ION_J / (KB_JK * T))
        if rhs > 1e8:
            return 1.0 - 1.0 / rhs
        return 0.5 * (-rhs + math.sqrt(rhs ** 2 + 4.0 * rhs))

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
    dz_rev = -np.diff(z_all[::-1])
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

    return {
        "z": z_full, "Xe": xe_full, "tau": tau_full, "eta_Mpc": eta_full, "g_vis": g_vis_eta,
        "z_star_tau1": z_star_tau1, "z_vis_pk": z_vis_pk, "z_drag_tau1": z_drag_tau1,
        "Xe_1089": xe_1089, "eta_star_Mpc": eta_star, "delta_eta_Mpc": delta_eta_rms,
        "delta_eta_ratio": delta_eta_rms / eta_star, "r_D_Mpc": 1.0 / k_D_eff,
    }


def evaluate_bg_and_bao(model, z_star_ref=1089.90, z_drag_ref=1060.036):
    """Computes r_s(z_*), r_d, chi_*, theta_*, cosmic age t_0, and 13-bin DESI DR2 BAO chi^2."""
    z_lo = np.concatenate([np.linspace(0.0, 3.0, 2001), np.geomspace(3.001, z_star_ref, 3000)])
    chi_lo = np.zeros_like(z_lo)
    inv_E = (C_KMS / model.H0) / model.E_of_z(z_lo)
    chi_lo[1:] = np.cumsum(0.5 * (inv_E[:-1] + inv_E[1:]) * np.diff(z_lo))
    chi_star = float(chi_lo[-1])

    def sound_horizon(z_cut):
        zg = np.geomspace(z_cut, 1.0e9, 4500)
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

    return {
        "chi_star_Mpc": chi_star, "rs_star_Mpc": rs_star, "rd_Mpc": rd,
        "h_rd_Mpc": model.h * rd, "theta_star": theta_star,
        "t0_Gyr": t0_gyr, "chi2_DR2_13": chi2_dr2,
    }


# =============================================================================
# 3. Stage 2: Line-of-Sight CMB Acoustic Peak Phase & Silk-Damping Engine
# =============================================================================
def build_acoustic_grid(model, z_drag_ref=1060.036, n_steps=6500):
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

    w_tot_a2 = E2_rel * (model.h ** 2) * (a ** 2)
    w_std_a2 = (wc0 + wb0) / a + (wg0 + wnu0) / (a ** 2) + (model.h ** 2) * Ovac * (a ** 2)
    w_pol_a2 = np.maximum(w_tot_a2 - w_std_a2, 0.0)
    w_radpol_a2 = np.maximum((gp_z - 1.0) * (wmat_z + wrad_z) * (a ** 2), 0.0)

    if np.max(w_pol_a2) > 1e-30:
        dln_dx = np.gradient(np.log(np.maximum(w_pol_a2, 1e-90)), x)
        w_pol = -1.0 / 3.0 - dln_dx / 3.0
        ca2_pol = w_pol - np.gradient(w_pol, x) / (3.0 * (1.0 + w_pol))
        f_act = np.clip(w_radpol_a2 / np.maximum(w_pol_a2, 1e-90), 0.0, 1.0)
    else:
        w_pol = np.zeros_like(x)
        ca2_pol = np.zeros_like(x)
        f_act = np.zeros_like(x)

    rho_crit_100 = 3.0 * (H100_S ** 2) / (8.0 * math.pi * G_SI)
    n_H0 = (model.omega_b * rho_crit_100) * (1.0 - Y_HE) / MP_KG
    f_He = Y_HE / (4.0 * (1.0 - Y_HE))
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
        "w_pol_a2": w_pol_a2, "w_pol": w_pol, "ca2_pol": ca2_pol, "f_act": f_act,
        "chi_g": model.chi_g(z), "dtau_c": dtau_c, "tau": tau, "g_vis": g_vis,
    }


def integrate_boltzmann_los(k_arr, bg, pol_closure="none", cs2_base=1.0, lmax=10):
    Nk = len(k_arr)
    k = k_arr[None, :]
    k2 = k * k

    idx_Fg = 5
    idx_Gg = idx_Fg + (lmax + 1)
    idx_Nu = idx_Gg + (lmax + 1)
    idx_pol = idx_Nu + (lmax + 1)
    n_tot = idx_pol + 2

    H100_2 = bg["H100_2"]
    wc0, wb0, wg0, wnu0 = bg["wc0"], bg["wb0"], bg["wg0"], bg["wnu0"]
    N_s = len(bg["x"])

    a0, calH0, eta0 = bg["a"][0], bg["calH"][0], bg["eta"][0]
    wpol_a2_0, wpol0, chig0 = bg["w_pol_a2"][0], bg["w_pol"][0], bg["chi_g"][0]
    gm0 = (1.0 + chig0) if pol_closure == "dielectric_eq122" else 1.0
    rc0, rb0 = 1.5 * H100_2 * gm0 * (wc0 / a0), 1.5 * H100_2 * gm0 * (wb0 / a0)
    rg0, rnu0 = 1.5 * H100_2 * gm0 * (wg0 / (a0 ** 2)), 1.5 * H100_2 * gm0 * (wnu0 / (a0 ** 2))
    rpol0 = (1.5 * H100_2 * wpol_a2_0) if pol_closure == "fluid" else 0.0

    R_fs = rnu0 / (rg0 + rnu0 + rpol0)
    psi_seed = -1.0 / (1.5 + 0.4 * R_fs)
    t_seed = 0.5 * (k_arr ** 2) * eta0 * psi_seed

    Y = np.zeros((n_tot, Nk))
    Y[1], Y[2] = -1.5 * psi_seed, t_seed
    Y[3], Y[4] = -1.5 * psi_seed, t_seed
    Y[idx_Fg], Y[idx_Fg + 1] = -2.0 * psi_seed, t_seed
    Y[idx_Nu], Y[idx_Nu + 1] = -2.0 * psi_seed, t_seed
    Y[idx_Nu + 2] = (4.0 / 15.0) * ((k_arr * eta0) ** 2) * psi_seed
    if pol_closure == "fluid" and rpol0 > 1e-45:
        Y[idx_pol] = -1.5 * (1.0 + wpol0) * psi_seed
        Y[idx_pol + 1] = t_seed

    drho_0 = rc0 * Y[1] + rb0 * Y[3] + rg0 * Y[idx_Fg] + rnu0 * Y[idx_Nu] + rpol0 * Y[idx_pol]
    mom_0 = rc0 * Y[2] + rb0 * Y[4] + (4.0 / 3.0) * (rg0 * Y[idx_Fg + 1] + rnu0 * Y[idx_Nu + 1]) + (1.0 + wpol0) * rpol0 * Y[idx_pol + 1]
    Y[0] = -(drho_0 + 3.0 * calH0 * mom_0 / (k_arr ** 2)) / (k_arr ** 2)
    R_ini = -Y[0] - (mom_0 / (k_arr ** 2)) / (2.0 * calH0)
    Y /= R_ini[None, :]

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

    def adv_rhs(Y_state, a, calH, eta, wpol_a2, wpol, ca2, fact, chig):
        gm = (1.0 + chig) if pol_closure == "dielectric_eq122" else 1.0
        rc, rb = 1.5 * H100_2 * gm * (wc0 / a), 1.5 * H100_2 * gm * (wb0 / a)
        inv_a2 = 1.0 / (a * a)
        rg, rnu = 1.5 * H100_2 * gm * wg0 * inv_a2, 1.5 * H100_2 * gm * wnu0 * inv_a2
        rpol = (1.5 * H100_2 * wpol_a2) if pol_closure == "fluid" else 0.0

        Fg2, Fnu2 = Y_state[idx_Fg + 2], Y_state[idx_Nu + 2]
        psi = Y_state[0] - 2.0 * (rg * Fg2 + rnu * Fnu2) / k2[0]
        mom = rc * Y_state[2] + rb * Y_state[4] + (4.0 / 3.0) * (rg * Y_state[idx_Fg + 1] + rnu * Y_state[idx_Nu + 1]) + (1.0 + wpol) * rpol * Y_state[idx_pol + 1]
        phi_p = -calH * psi + mom / k2[0]

        dY = np.zeros_like(Y_state)
        dY[0] = phi_p
        dY[1], dY[2] = -Y_state[2] + 3.0 * phi_p, -calH * Y_state[2] + k2[0] * psi
        dY[3], dY[4] = -Y_state[4] + 3.0 * phi_p, -calH * Y_state[4] + k2[0] * psi

        dY[idx_Fg] = -(4.0 / 3.0) * Y_state[idx_Fg + 1] + 4.0 * phi_p
        dY[idx_Fg + 1] = k2[0] * (0.25 * Y_state[idx_Fg] - 0.5 * Fg2 + psi)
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

        dY[idx_Nu] = -(4.0 / 3.0) * Y_state[idx_Nu + 1] + 4.0 * phi_p
        dY[idx_Nu + 1] = k2[0] * (0.25 * Y_state[idx_Nu] - 0.5 * Fnu2 + psi)
        dY[idx_Nu + 2] = (8.0 / 15.0) * Y_state[idx_Nu + 1] - 0.6 * k[0] * Y_state[idx_Nu + 3]
        dY[idx_Nu + 3 : idx_Nu + lmax] = (k / (2.0 * ell_col + 1.0)) * (
            ell_col * Y_state[idx_Nu + 2 : idx_Nu + lmax - 1] - (ell_col + 1.0) * Y_state[idx_Nu + 4 : idx_Nu + lmax + 1]
        )
        dY[idx_Nu + lmax] = k[0] * Y_state[idx_Nu + lmax - 1] - ((lmax + 1.0) / eta) * Y_state[idx_Nu + lmax]

        if pol_closure == "fluid" and rpol > 1e-45:
            cs2 = cs2_base * fact
            dY[idx_pol] = (
                -(1.0 + wpol) * (Y_state[idx_pol + 1] - 3.0 * phi_p)
                - 3.0 * calH * (cs2 - wpol) * Y_state[idx_pol]
                - 9.0 * (calH ** 2) * (1.0 + wpol) * (cs2 - ca2) * (Y_state[idx_pol + 1] / k2[0])
            )
            dY[idx_pol + 1] = -calH * (1.0 - 3.0 * cs2) * Y_state[idx_pol + 1] + (cs2 / (1.0 + wpol)) * k2[0] * Y_state[idx_pol] + k2[0] * psi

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
        a_i, calH_i, eta_i = bg["a"][i], bg["calH"][i], bg["eta"][i]
        a_n, calH_n, eta_n = bg["a"][i + 1], bg["calH"][i + 1], bg["eta"][i + 1]
        deta = eta_n - eta_i

        if i in los_set:
            pos = los_set[i]
            _, psi_cur, phip_cur = adv_rhs(Y, a_i, calH_i, eta_i, bg["w_pol_a2"][i], bg["w_pol"][i], bg["ca2_pol"][i], bg["f_act"][i], bg["chi_g"][i])
            Pi_cur = Y[idx_Fg + 2] + Y[idx_Gg] + Y[idx_Gg + 2]
            gv = bg["g_vis"][i]
            S_mono[:, pos] = gv * (0.25 * Y[idx_Fg] + psi_cur + (1.0 / 16.0) * Pi_cur)
            S_dopp[:, pos] = gv * (Y[4] / k_arr)
            S_quad[:, pos] = (3.0 / 16.0) * gv * Pi_cur
            psi_hist[:, pos] = psi_cur
            phi_p_hist[:, pos] = phip_cur

        Rb_mid = (3.0 * wb0 * 0.5 * (a_i + a_n)) / (4.0 * wg0)
        dt_tau_half = 0.5 * deta * 0.5 * (bg["dtau_c"][i] + bg["dtau_c"][i + 1])
        apply_thomson(Y, dt_tau_half, Rb_mid)

        k1, _, _ = adv_rhs(Y, a_i, calH_i, eta_i, bg["w_pol_a2"][i], bg["w_pol"][i], bg["ca2_pol"][i], bg["f_act"][i], bg["chi_g"][i])
        k2_rhs, _, _ = adv_rhs(Y + deta * k1, a_n, calH_n, eta_n, bg["w_pol_a2"][i + 1], bg["w_pol"][i + 1], bg["ca2_pol"][i + 1], bg["f_act"][i + 1], bg["chi_g"][i + 1])
        Y = Y + 0.5 * deta * (k1 + k2_rhs)

        apply_thomson(Y, dt_tau_half, Rb_mid)

    if (N_s - 1) in los_set:
        i = N_s - 1
        pos = los_set[i]
        _, psi_cur, phip_cur = adv_rhs(Y, bg["a"][i], bg["calH"][i], bg["eta"][i], bg["w_pol_a2"][i], bg["w_pol"][i], bg["ca2_pol"][i], bg["f_act"][i], bg["chi_g"][i])
        Pi_cur = Y[idx_Fg + 2] + Y[idx_Gg] + Y[idx_Gg + 2]
        gv = bg["g_vis"][i]
        S_mono[:, pos] = gv * (0.25 * Y[idx_Fg] + psi_cur + (1.0 / 16.0) * Pi_cur)
        S_dopp[:, pos] = gv * (Y[4] / k_arr)
        S_quad[:, pos] = (3.0 / 16.0) * gv * Pi_cur
        psi_hist[:, pos] = psi_cur
        phi_p_hist[:, pos] = phip_cur

    eta_los = bg["eta"][los_indices]
    expmtau_los = np.exp(-bg["tau"][los_indices])
    S_mono += expmtau_los[None, :] * (phi_p_hist + np.gradient(psi_hist, eta_los, axis=1))

    i = N_s - 1
    a, calH, wpol_a2, wpol, chig = bg["a"][i], bg["calH"][i], bg["w_pol_a2"][i], bg["w_pol"][i], bg["chi_g"][i]
    gm = (1.0 + chig) if pol_closure == "dielectric_eq122" else 1.0
    rc, rb = 1.5 * H100_2 * gm * (wc0 / a), 1.5 * H100_2 * gm * (wb0 / a)
    rg, rnu = 1.5 * H100_2 * gm * (wg0 / (a ** 2)), 1.5 * H100_2 * gm * (wnu0 / (a ** 2))
    rpol = (1.5 * H100_2 * wpol_a2) if pol_closure == "fluid" else 0.0
    drho = rc * Y[1] + rb * Y[3] + rg * Y[idx_Fg] + rnu * Y[idx_Nu] + rpol * Y[idx_pol]
    mom = rc * Y[2] + rb * Y[4] + (4.0 / 3.0) * (rg * Y[idx_Fg + 1] + rnu * Y[idx_Nu + 1]) + (1.0 + wpol) * rpol * Y[idx_pol + 1]
    c00_max = float(np.max(np.abs((k_arr ** 2) * Y[0] + drho + 3.0 * calH * mom / (k_arr ** 2)) / (np.abs((k_arr ** 2) * Y[0]) + np.abs(drho))))

    return {
        "eta_los": eta_los, "chi_los": bg["eta0_eff"] - eta_los,
        "S_mono": S_mono, "S_dopp": S_dopp, "S_quad": S_quad, "c00_max": c00_max,
    }


def compute_cmb_spectra(k_coarse, boltz_out, ells, jl_tab, jlp_tab, jlpp_tab, u_grid, n_s=0.9649, A_s=2.10e-9):
    k_fine = np.linspace(k_coarse[0], k_coarse[-1], 1400)
    Sm_f = CubicSpline(k_coarse, boltz_out["S_mono"], axis=0)(k_fine)
    Sd_f = CubicSpline(k_coarse, boltz_out["S_dopp"], axis=0)(k_fine)
    Sq_f = CubicSpline(k_coarse, boltz_out["S_quad"], axis=0)(k_fine)

    deta = np.diff(boltz_out["eta_los"])
    u_mat = k_fine[:, None] * boltz_out["chi_los"][None, :]
    du = u_grid[1] - u_grid[0]
    u_pos = np.clip((u_mat - u_grid[0]) / du, 0.0, len(u_grid) - 1.0001)
    i0 = u_pos.astype(int)
    fr = u_pos - i0

    P_R = A_s * ((k_fine / 0.05) ** (n_s - 1.0))
    T_uK2 = (T_CMB_K * 1.0e6) ** 2
    dk_arr = np.diff(k_fine)

    Dl_TT = np.zeros(len(ells))
    Dl_EE = np.zeros(len(ells))

    for il, lv in enumerate(ells):
        jl = jl_tab[il, i0] + fr * (jl_tab[il, i0 + 1] - jl_tab[il, i0])
        jlp = jlp_tab[il, i0] + fr * (jlp_tab[il, i0 + 1] - jlp_tab[il, i0])
        jlpp = jlpp_tab[il, i0] + fr * (jlpp_tab[il, i0 + 1] - jlpp_tab[il, i0])

        ig_T = Sm_f * jl + Sd_f * jlp + Sq_f * jlpp
        Delta_T = np.sum(0.5 * (ig_T[:, :-1] + ig_T[:, 1:]) * deta[None, :], axis=1)

        pref_E = math.sqrt((lv + 2.0) * (lv + 1.0) * lv * (lv - 1.0))
        ig_E = pref_E * Sq_f * (jl / (u_mat ** 2))
        Delta_E = np.sum(0.5 * (ig_E[:, :-1] + ig_E[:, 1:]) * deta[None, :], axis=1)

        w_T = (P_R / k_fine) * (Delta_T ** 2)
        w_E = (P_R / k_fine) * (Delta_E ** 2)
        Cl_T = 4.0 * math.pi * np.sum(0.5 * (w_T[:-1] + w_T[1:]) * dk_arr)
        Cl_E = 4.0 * math.pi * np.sum(0.5 * (w_E[:-1] + w_E[1:]) * dk_arr)
        fac = lv * (lv + 1.0) / (2.0 * math.pi) * T_uK2
        Dl_TT[il] = fac * Cl_T
        Dl_EE[il] = fac * Cl_E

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


# =============================================================================
# 4. Stage 3: Full-Range LSS Growth, RSD, Tomographic ISW & CMB Lensing Engine
# =============================================================================
def solve_full_lss_isw(
    model, k_arr, z_drag_ref=1060.036, pol_closure="none", cs2_base=1.0 / 3.0,
    n_s=0.9649, A_s=2.10e-9, n_early=6500, n_late=2200, lmax=10
):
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

    w_tot_a2 = E2_e * (model.h ** 2) * (a_e ** 2)
    w_std_a2 = (wc0 + wb0) / a_e + (wg0 + wnu0) / (a_e ** 2) + (model.h ** 2) * Ovac_e * (a_e ** 2)
    w_pol_a2 = np.maximum(w_tot_a2 - w_std_a2, 0.0)
    w_radpol_a2 = np.maximum((gp_e - 1.0) * (wmat_e + wrad_e) * (a_e ** 2), 0.0)

    if np.max(w_pol_a2) > 1e-30:
        dln_dx = np.gradient(np.log(np.maximum(w_pol_a2, 1e-90)), x_e)
        w_pol = -1.0 / 3.0 - dln_dx / 3.0
        ca2_pol = w_pol - np.gradient(w_pol, x_e) / (3.0 * (1.0 + w_pol))
        f_act = np.clip(w_radpol_a2 / np.maximum(w_pol_a2, 1e-90), 0.0, 1.0)
    else:
        w_pol = np.zeros_like(x_e)
        ca2_pol = np.zeros_like(x_e)
        f_act = np.zeros_like(x_e)

    rho_crit_100 = 3.0 * (H100_S ** 2) / (8.0 * math.pi * G_SI)
    n_H0 = (model.omega_b * rho_crit_100) * (1.0 - Y_HE) / MP_KG
    f_He = Y_HE / (4.0 * (1.0 - Y_HE))
    xe_e = np.where(z_e > rec["z"][-1], 1.0 + f_He, np.interp(z_e, rec["z"], rec["Xe"]))
    dtau_e = a_e * (n_H0 * ((1.0 + z_e) ** 3) * xe_e) * SIGMA_T_M2 * MPC_M
    chig_e = model.chi_g(z_e)

    Nk = len(k_arr)
    k = k_arr[None, :]
    k2 = k * k
    idx_Fg = 5
    idx_Gg = idx_Fg + (lmax + 1)
    idx_Nu = idx_Gg + (lmax + 1)
    idx_pol = idx_Nu + (lmax + 1)
    n_tot = idx_pol + 2
    ell_col = np.arange(3, lmax, dtype=float)[:, None]

    a0, calH0, eta0 = a_e[0], calH_e[0], eta_e[0]
    gm0 = (1.0 + chig_e[0]) if pol_closure == "dielectric_eq122" else 1.0
    rc0, rb0 = 1.5 * H100_2 * gm0 * (wc0 / a0), 1.5 * H100_2 * gm0 * (wb0 / a0)
    rg0, rnu0 = 1.5 * H100_2 * gm0 * (wg0 / (a0 ** 2)), 1.5 * H100_2 * gm0 * (wnu0 / (a0 ** 2))
    rpol0 = (1.5 * H100_2 * w_pol_a2[0]) if pol_closure == "fluid" else 0.0

    R_fs = rnu0 / (rg0 + rnu0 + rpol0)
    psi_0 = -1.0 / (1.5 + 0.4 * R_fs)
    phi_0 = (1.0 + 0.4 * R_fs) * psi_0
    t_0 = 0.5 * (k_arr ** 2) * eta0 * psi_0

    Y = np.zeros((n_tot, Nk))
    Y[0] = phi_0
    Y[2], Y[4], Y[idx_Fg + 1], Y[idx_Nu + 1] = t_0, t_0, t_0, t_0
    Y[idx_Nu + 2] = (k_arr ** 2) * (phi_0 - psi_0) / (2.0 * rnu0)
    if pol_closure == "fluid" and rpol0 > 1e-45:
        Y[idx_pol + 1] = t_0

    mom_0 = (rc0 + rb0 + (4.0 / 3.0) * (rg0 + rnu0) + (1.0 + w_pol[0]) * rpol0) * t_0
    drho_req = -(k_arr ** 2) * phi_0 - 3.0 * calH0 * mom_0 / (k_arr ** 2)
    pol_wt = 0.75 * (1.0 + w_pol[0]) * rpol0 if (pol_closure == "fluid" and rpol0 > 1e-45) else 0.0
    delta_rad_0 = drho_req / (0.75 * (rc0 + rb0) + rg0 + rnu0 + pol_wt)
    Y[1], Y[3] = 0.75 * delta_rad_0, 0.75 * delta_rad_0
    Y[idx_Fg], Y[idx_Nu] = delta_rad_0, delta_rad_0
    if pol_closure == "fluid" and rpol0 > 1e-45:
        Y[idx_pol] = 0.75 * (1.0 + w_pol[0]) * delta_rad_0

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

    def adv_e(Ys, av, chv, etv, wpa2, wp, ca2, fact, cg):
        gm = (1.0 + cg) if pol_closure == "dielectric_eq122" else 1.0
        rc, rb = 1.5 * H100_2 * gm * (wc0 / av), 1.5 * H100_2 * gm * (wb0 / av)
        inv_a2 = 1.0 / (av * av)
        rg, rnu = 1.5 * H100_2 * gm * wg0 * inv_a2, 1.5 * H100_2 * gm * wnu0 * inv_a2
        rpol = (1.5 * H100_2 * wpa2) if pol_closure == "fluid" else 0.0

        Fg2, Fnu2 = Ys[idx_Fg + 2], Ys[idx_Nu + 2]
        psi = Ys[0] - 2.0 * (rg * Fg2 + rnu * Fnu2) / k2[0]
        mom = rc * Ys[2] + rb * Ys[4] + (4.0 / 3.0) * (rg * Ys[idx_Fg + 1] + rnu * Ys[idx_Nu + 1]) + (1.0 + wp) * rpol * Ys[idx_pol + 1]
        phip = -chv * psi + mom / k2[0]

        dY = np.zeros_like(Ys)
        dY[0] = phip
        dY[1], dY[2] = -Ys[2] + 3.0 * phip, -chv * Ys[2] + k2[0] * psi
        dY[3], dY[4] = -Ys[4] + 3.0 * phip, -chv * Ys[4] + k2[0] * psi

        dY[idx_Fg] = -(4.0 / 3.0) * Ys[idx_Fg + 1] + 4.0 * phip
        dY[idx_Fg + 1] = k2[0] * (0.25 * Ys[idx_Fg] - 0.5 * Fg2 + psi)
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

        dY[idx_Nu] = -(4.0 / 3.0) * Ys[idx_Nu + 1] + 4.0 * phip
        dY[idx_Nu + 1] = k2[0] * (0.25 * Ys[idx_Nu] - 0.5 * Fnu2 + psi)
        dY[idx_Nu + 2] = (8.0 / 15.0) * Ys[idx_Nu + 1] - 0.6 * k[0] * Ys[idx_Nu + 3]
        dY[idx_Nu + 3 : idx_Nu + lmax] = (k / (2.0 * ell_col + 1.0)) * (
            ell_col * Ys[idx_Nu + 2 : idx_Nu + lmax - 1] - (ell_col + 1.0) * Ys[idx_Nu + 4 : idx_Nu + lmax + 1]
        )
        dY[idx_Nu + lmax] = k[0] * Ys[idx_Nu + lmax - 1] - ((lmax + 1.0) / etv) * Ys[idx_Nu + lmax]

        if pol_closure == "fluid" and rpol > 1e-45:
            cs2 = cs2_base * fact
            dY[idx_pol] = (
                -(1.0 + wp) * (Ys[idx_pol + 1] - 3.0 * phip)
                - 3.0 * chv * (cs2 - wp) * Ys[idx_pol]
                - 9.0 * (chv ** 2) * (1.0 + wp) * (cs2 - ca2) * (Ys[idx_pol + 1] / k2[0])
            )
            dY[idx_pol + 1] = -chv * (1.0 - 3.0 * cs2) * Ys[idx_pol + 1] + (cs2 / (1.0 + wp)) * k2[0] * Ys[idx_pol] + k2[0] * psi

        return dY

    for i in range(n_early - 1):
        ai, chi, eti = a_e[i], calH_e[i], eta_e[i]
        an, chn, etn = a_e[i + 1], calH_e[i + 1], eta_e[i + 1]
        am, chm, etm = 0.5 * (ai + an), 0.5 * (chi + chn), 0.5 * (eti + etn)
        deta = etn - eti
        Rb_m = (3.0 * wb0 * am) / (4.0 * wg0)
        dt_half = 0.5 * deta * 0.5 * (dtau_e[i] + dtau_e[i + 1])

        apply_thomson(Y, dt_half, Rb_m)

        wpa_m = 0.5 * (w_pol_a2[i] + w_pol_a2[i + 1])
        wp_m = 0.5 * (w_pol[i] + w_pol[i + 1])
        ca2_m = 0.5 * (ca2_pol[i] + ca2_pol[i + 1])
        fa_m = 0.5 * (f_act[i] + f_act[i + 1])
        cg_m = 0.5 * (chig_e[i] + chig_e[i + 1])

        k1 = adv_e(Y, ai, chi, eti, w_pol_a2[i], w_pol[i], ca2_pol[i], f_act[i], chig_e[i])
        k2_r = adv_e(Y + 0.5 * deta * k1, am, chm, etm, wpa_m, wp_m, ca2_m, fa_m, cg_m)
        k3_r = adv_e(Y + 0.5 * deta * k2_r, am, chm, etm, wpa_m, wp_m, ca2_m, fa_m, cg_m)
        k4_r = adv_e(Y + deta * k3_r, an, chn, etn, w_pol_a2[i + 1], w_pol[i + 1], ca2_pol[i + 1], f_act[i + 1], chig_e[i + 1])
        Y += (deta / 6.0) * (k1 + 2.0 * k2_r + 2.0 * k3_r + k4_r)

        apply_thomson(Y, dt_half, Rb_m)

    if pol_closure == "fluid" and model.pre_eq_pin_frac > 0.0:
        wpin0 = model.omega_cb * model.pre_eq_pin_frac
        dcb_220 = (wc0 * Y[1] + wb0 * Y[3] + wpin0 * Y[idx_pol]) / model.omega_cb
        tcb_220 = (wc0 * Y[2] + wb0 * Y[4] + wpin0 * Y[idx_pol + 1]) / model.omega_cb
    else:
        dcb_220 = (wc0 * Y[1] + wb0 * Y[3]) / (wc0 + wb0)
        tcb_220 = (wc0 * Y[2] + wb0 * Y[4]) / (wc0 + wb0)

    ae, che = a_e[-1], calH_e[-1]
    gme = (1.0 + chig_e[-1]) if pol_closure == "dielectric_eq122" else 1.0
    rce, rbe = 1.5 * H100_2 * gme * (wc0 / ae), 1.5 * H100_2 * gme * (wb0 / ae)
    rge, rnue = 1.5 * H100_2 * gme * (wg0 / (ae ** 2)), 1.5 * H100_2 * gme * (wnu0 / (ae ** 2))
    rpole = (1.5 * H100_2 * w_pol_a2[-1]) if pol_closure == "fluid" else 0.0
    psie = Y[0] - 2.0 * (rge * Y[idx_Fg + 2] + rnue * Y[idx_Nu + 2]) / (k_arr ** 2)
    mome = rce * Y[2] + rbe * Y[4] + (4.0 / 3.0) * (rge * Y[idx_Fg + 1] + rnue * Y[idx_Nu + 1]) + (1.0 + w_pol[-1]) * rpole * Y[idx_pol + 1]
    phipe = -che * psie + mome / (k_arr ** 2)
    ddcb_dx_220 = (-tcb_220 + 3.0 * phipe) / che

    x_l = np.linspace(x_e[-1], 0.0, n_late)
    a_l = np.exp(x_l)
    z_l = 1.0 / a_l - 1.0
    E_l = model.E_of_z(z_l)
    dlnE_l = np.gradient(np.log(E_l), x_l)
    chig_l = model.chi_g(z_l)
    eta_visc_l = np.zeros_like(z_l) if (model.chi_mode == "none" and model.alpha_w == 0.0) else macro_viscosity_eta(z_l)
    Zeff_l = 1.0 + (eta_visc_l ** 2)

    dx_l = x_l[1] - x_l[0]
    D_hist = np.zeros((Nk, n_late))
    V_hist = np.zeros((Nk, n_late))
    D_hist[:, 0] = dcb_220
    V_hist[:, 0] = ddcb_dx_220

    def late_rhs(av, Ev, dlnEv, cgv, Zeffv, Dv, Vv):
        k_fs = 0.018 * model.h * math.sqrt(model.omega_m) * math.sqrt(av)
        F_nu_cl = 1.0 / (1.0 + (k_arr / k_fs) ** 2)
        y_nu = Y_NU0 * av
        f_nr = y_nu / math.sqrt(9.9 + y_nu ** 2)
        w_clust = model.omega_cb + OMEGA_NU_0 * f_nr * F_nu_cl
        src = 1.5 * (1.0 + cgv) * (w_clust / (av ** 3)) / ((model.h * Ev) ** 2)
        fric = 2.0 * Zeffv + dlnEv
        return Vv, -fric * Vv + src * Dv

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
        k_fs = 0.018 * model.h * math.sqrt(model.omega_m) * math.sqrt(av)
        F_nu = 1.0 / (1.0 + (k_arr / k_fs) ** 2)
        dm = D_hist[:, idx_z] * (model.omega_cb + OMEGA_NU_0 * F_nu) / model.omega_m
        return math.sqrt(float(_trapz(P_R * (dm ** 2) * (W_TH ** 2) / k_arr, k_arr)))

    sigma8_0 = sigma8_at_idx(n_late - 1)
    Om_phys_0 = model.omega_m / (model.h ** 2)
    S8_WL = sigma8_0 * math.sqrt(Om_phys_0 / 0.3)

    ik_rsd = int(np.argmin(np.abs(k_arr - 0.10 * model.h)))
    chi2_rsd9 = 0.0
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
        chi2_rsd9 += ((fs8_th - pt["fs8"]) / pt["err"]) ** 2

    z_asc = z_l[::-1]
    a_asc = a_l[::-1]
    H_Mpc_asc = H0_Mpc * E_l[::-1]
    inv_H_asc = 1.0 / H_Mpc_asc
    chi_asc = np.zeros_like(z_asc)
    chi_asc[1:] = np.cumsum(0.5 * (inv_H_asc[:-1] + inv_H_asc[1:]) * np.diff(z_asc))

    def calc_tomo_isw(z_min, z_max, ell_ref=30.0):
        mask = (z_asc >= z_min) & (z_asc <= z_max)
        zw, aw, Hw, chiw = z_asc[mask], a_asc[mask], H_Mpc_asc[mask], chi_asc[mask]
        cgw = chig_l[::-1][mask]
        Wg = np.sin(math.pi * (zw - z_min) / (z_max - z_min)) ** 2
        Wg /= _trapz(Wg, zw)

        D_rev = D_hist[:, ::-1][:, mask]
        V_rev = V_hist[:, ::-1][:, mask]
        dln1pcg_dx = np.gradient(np.log(1.0 + chig_l), x_l)[::-1][mask]

        ig_Tg = np.zeros_like(zw)
        ig_gg = np.zeros_like(zw)
        for j in range(len(zw)):
            kj = (ell_ref + 0.5) / max(chiw[j], 10.0)
            Dj = float(np.interp(kj, k_arr, D_rev[:, j]))
            Vj = float(np.interp(kj, k_arr, V_rev[:, j]))
            PRj = A_s * ((kj / 0.05) ** (n_s - 1.0))
            Pm_j = (2.0 * (math.pi ** 2) / (kj ** 3)) * PRj * (Dj ** 2)
            fj = Vj / Dj
            calHj = aw[j] * Hw[j]
            decay_fac = 1.0 - fj - dln1pcg_dx[j]
            d2Phi_deta = 3.0 * H100_2 * model.omega_cb * ((1.0 + cgw[j]) / aw[j]) * calHj * decay_fac / (kj ** 2)
            ig_gg[j] = (Hw[j] / (chiw[j] ** 2)) * (Wg[j] ** 2) * Pm_j
            ig_Tg[j] = (1.0 / (chiw[j] ** 2)) * Wg[j] * d2Phi_deta * Pm_j

        return float(_trapz(ig_Tg, zw)), float(_trapz(ig_gg, zw))

    CTg_low, Cgg_low = calc_tomo_isw(0.05, 0.40, ell_ref=20.0)
    CTg_jam, Cgg_jam = calc_tomo_isw(0.40, 0.80, ell_ref=30.0)

    chi_star = bg_info["chi_star_Mpc"]
    D_rev_all = D_hist[:, ::-1]
    cg_asc = chig_l[::-1]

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
            Dj = float(np.interp(kj, k_arr, Dl_w[:, j]))
            PRj = A_s * ((kj / 0.05) ** (n_s - 1.0))
            Phi_amp = 1.5 * H100_2 * (1.0 + cgl_w[j]) * model.omega_cb * Dj / (al_w[j] * (kj ** 2))
            P_Phi = (2.0 * (math.pi ** 2) / (kj ** 3)) * PRj * (Phi_amp ** 2)
            W_lens = (chi_star - chil_w[j]) / (chi_star * chil_w[j])
            ig_lens[j] = (4.0 / (Hl_w[j] * (chil_w[j] ** 2))) * (W_lens ** 2) * P_Phi
        return float(_trapz(ig_lens, zl_w))

    return {
        "sigma8_raw": sigma8_0, "Om_phys_0": Om_phys_0, "S8_WL_raw": S8_WL,
        "fs8_0067": fs8_0067, "chi2_rsd9": chi2_rsd9,
        "CTg_low": CTg_low, "Cgg_low": Cgg_low, "CTg_jam": CTg_jam, "Cgg_jam": Cgg_jam,
        "cl_phi": (calc_cl_phiphi(60.0), calc_cl_phiphi(250.0), calc_cl_phiphi(800.0)),
    }


# =============================================================================
# 5. Master Model Suite Builder & Three-Stage Runner
# =============================================================================
def build_reference_models():
    planck = CosmologyModel("Planck18_LCDM", h=0.6736, omega_m=0.1430, omega_b=0.02237, chi_mode="none")
    z_drag_cal = brentq(
        lambda zd: evaluate_bg_and_bao(planck, z_drag_ref=zd)["rd_Mpc"] - 147.09,
        1050.0, 1070.0,
    )
    theta_target = evaluate_bg_and_bao(planck, z_drag_ref=z_drag_cal)["theta_star"]

    def build_bingham(h):
        wm = P_C * ((h / math.sqrt(1.0 - DELTA_OMEGA)) ** 2) / G_EARLY_RATIO
        return CosmologyModel(
            "VED_ThickSeam_Bingham", h=h, omega_m=wm, omega_b=ZETA_SAT * (wm - OMEGA_NU_0),
            chi_mode="thick_seam", z_c=1.0e8, delta_omega_jam=DELTA_OMEGA,
            alpha_w=-(1.0 / (2.0 * math.pi)) * DELTA_GEO, convex_gate=False,
        )
    m_bing = build_bingham(brentq(lambda h: evaluate_bg_and_bao(build_bingham(h), z_drag_ref=z_drag_cal)["theta_star"] - theta_target, 0.68, 0.78))

    def build_zener_full(h):
        wm = P_C * ((h / math.sqrt(1.0 - DELTA_OMEGA)) ** 2) / G_EARLY_RATIO
        return CosmologyModel(
            "VED_ThickSeam_ZenerFull", h=h, omega_m=wm, omega_b=ZETA_SAT * (wm - OMEGA_NU_0),
            chi_mode="thick_seam", z_c=1.0e8, delta_omega_jam=DELTA_OMEGA,
            alpha_w=+ZETA_SAT, convex_gate=True,
        )
    m_zfull = build_zener_full(brentq(lambda h: evaluate_bg_and_bao(build_zener_full(h), z_drag_ref=z_drag_cal)["theta_star"] - theta_target, 0.68, 0.78))

    def build_rad_pin(p_exp):
        return CosmologyModel(
            "RadDipole_PinEq_p2.38", h=0.7170, omega_m=0.1518, omega_b=0.02250,
            chi_mode="rad_dipole", dipole_power=p_exp, z_c=1.0e8, pre_eq_pin_frac=DELTA_OMEGA,
            alpha_w=+0.5 * ZETA_SAT, convex_gate=True,
        )
    p_pin = brentq(lambda p: evaluate_bg_and_bao(build_rad_pin(p), z_drag_ref=z_drag_cal)["theta_star"] - theta_target, 1.0, 3.5)
    m_rad_pin = build_rad_pin(p_pin)

    def build_rad_pure(p_exp):
        return CosmologyModel(
            "RadDipole_PureCDM_p2.61", h=0.7170, omega_m=0.1518, omega_b=0.02250,
            chi_mode="rad_dipole", dipole_power=p_exp, z_c=1.0e8, pre_eq_pin_frac=0.0,
            alpha_w=+0.5 * ZETA_SAT, convex_gate=True,
        )
    p_pure = brentq(lambda p: evaluate_bg_and_bao(build_rad_pure(p), z_drag_ref=z_drag_cal)["theta_star"] - theta_target, 1.0, 3.5)
    m_rad_pure = build_rad_pure(p_pure)

    Om_target = P_C / (1.0 + DELTA_OMEGA)
    def build_rad_n2(h):
        wm = Om_target * (h ** 2)
        wb = ZETA_SAT * ((1.0 - DELTA_OMEGA) * (wm - OMEGA_NU_0))
        return CosmologyModel(
            "RadDipole_n2_LockTheta", h=h, omega_m=wm, omega_b=wb,
            chi_mode="rad_dipole", dipole_power=2.0, z_c=1.0e8, pre_eq_pin_frac=DELTA_OMEGA,
            alpha_w=+0.5 * ZETA_SAT, convex_gate=True,
        )
    m_rad_n2 = build_rad_n2(brentq(lambda h: evaluate_bg_and_bao(build_rad_n2(h), z_drag_ref=z_drag_cal)["theta_star"] - theta_target, 0.66, 0.77))

    return {
        "z_drag_cal": z_drag_cal, "theta_target": theta_target,
        "p_pin": p_pin, "p_pure": p_pure,
        "planck": planck, "bingham": m_bing, "zener_full": m_zfull,
        "rad_pin": m_rad_pin, "rad_pure": m_rad_pure, "rad_n2": m_rad_n2,
    }


def run_stage_bg(suite):
    zd = suite["z_drag_cal"]
    th_pl = suite["theta_target"]
    planck = suite["planck"]
    rec_pl = solve_peebles_recombination(planck)
    bg_pl = evaluate_bg_and_bao(planck, z_drag_ref=zd)
    ell_D_pl = bg_pl["chi_star_Mpc"] / rec_pl["r_D_Mpc"]
    bare_rate_pl = planck.omega_b / planck.H_si(1089.90)

    print("=" * 116)
    print(f"STAGE 1: Coupled FLRW Background, Peebles Recombination & 13-Bin DESI DR2 BAO (r_d^Pl = 147.09 Mpc, z_d = {zd:.3f})")
    print("=" * 116)
    hdr = f"{'Model':26s} | {'H0':5s} | {'wm':6s} | {'wb':7s} | {'rd':6s} | {'h*rd':6s} | {'dth*%':6s} | {'t0':5s} | {'DR2_13':6s} | {'dXe%':6s} | {'dk/H%':7s} | {'dl_D%':6s}"
    print(hdr)
    print("-" * len(hdr))

    for key in ("planck", "bingham", "zener_full", "rad_pin", "rad_pure", "rad_n2"):
        m = suite[key]
        bg = evaluate_bg_and_bao(m, z_drag_ref=zd)
        rec = rec_pl if m is planck else solve_peebles_recombination(m)
        ell_D = bg["chi_star_Mpc"] / rec["r_D_Mpc"]
        d_th = 100.0 * (bg["theta_star"] / th_pl - 1.0)
        dxe = 100.0 * (rec["Xe_1089"] / rec_pl["Xe_1089"] - 1.0)
        dk_b = 100.0 * ((m.omega_b / m.H_si(1089.90)) / bare_rate_pl - 1.0)
        dld = 100.0 * (ell_D / ell_D_pl - 1.0)
        print(
            f"{m.name:26s} | {m.H0:5.2f} | {m.omega_m:6.4f} | {m.omega_b:7.5f} | "
            f"{bg['rd_Mpc']:6.2f} | {bg['h_rd_Mpc']:6.2f} | {d_th:+6.3f} | {bg['t0_Gyr']:5.2f} | "
            f"{bg['chi2_DR2_13']:6.2f} | {dxe:+6.2f} | {dk_b:+7.2f} | {dld:+6.2f}"
        )

    print("\n--- Strict k = 0 Integer-Exponent (p in {1, 2, 3}) BBN D/H Obstruction Check (Sec. 7.10.5.1) ---")
    Om_b4 = P_C / G_EARLY_RATIO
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
            return CosmologyModel(lbl, h=hv, omega_m=wm_v, omega_b=wb_v, chi_mode="rad_dipole", dipole_power=p_i, z_c=1.0e8, alpha_w=+0.5 * ZETA_SAT, convex_gate=True)
        h_s = brentq(lambda hv: evaluate_bg_and_bao(_bld(hv), z_drag_ref=zd)["theta_star"] - th_pl, 0.60, 0.85)
        ms = _bld(h_s)
        bgs = evaluate_bg_and_bao(ms, z_drag_ref=zd)
        dh_sig = ((2.527 - 170.0 * (ms.omega_b - 0.02237)) - 2.527) / 0.050
        print(f"  {lbl:36s} -> H0={ms.H0:5.2f}, wm={ms.omega_m:.4f}, wb={ms.omega_b:.5f} ({dh_sig:+6.2f} sigma BBN D/H), rd={bgs['rd_Mpc']:6.2f}, DR2={bgs['chi2_DR2_13']:5.2f}")
    print()


def run_stage_cmb(suite):
    zd = suite["z_drag_cal"]
    ells = np.arange(120, 1930, 10, dtype=float)
    u_grid = np.linspace(15.0, 3200.0, 5000)
    sq = np.sqrt(np.pi / (2.0 * u_grid))[None, :]
    jl_tab = sq * jv((ells + 0.5)[:, None], u_grid[None, :])
    jlp1_tab = sq * jv((ells + 1.5)[:, None], u_grid[None, :])
    jlp_tab = (ells[:, None] / u_grid[None, :]) * jl_tab - jlp1_tab
    jlpp_tab = -(2.0 / u_grid[None, :]) * jlp_tab + (
        (ells[:, None] * (ells[:, None] + 1.0)) / (u_grid[None, :] ** 2) - 1.0
    ) * jl_tab

    bg_pl = build_acoustic_grid(suite["planck"], z_drag_ref=zd)
    bg_ts = build_acoustic_grid(suite["bingham"], z_drag_ref=zd)
    bg_rp = build_acoustic_grid(suite["rad_pin"], z_drag_ref=zd)
    bg_ru = build_acoustic_grid(suite["rad_pure"], z_drag_ref=zd)
    bg_rn = build_acoustic_grid(suite["rad_n2"], z_drag_ref=zd)

    k_coarse = np.linspace(0.0035, 0.185, 85)
    runs = [
        ("Planck18_LCDM",            bg_pl, "none",             1.0,       0.9649),
        ("ThickSeam_Eq122_ns0.989",  bg_ts, "dielectric_eq122", 1.0 / 3.0, 0.9890),
        ("RadDip_PinEq_p2.38_cs2=1", bg_rp, "fluid",            1.0,       0.9649),
        ("RadDip_PinEq_p2.38_cs1/3", bg_rp, "fluid",            1.0 / 3.0, 0.9649),
        ("RadDip_Pure_p2.61_cs1/3",  bg_ru, "fluid",            1.0 / 3.0, 0.9649),
        ("RadDip_n2_cs2=1",          bg_rn, "fluid",            1.0,       0.9649),
    ]

    print("=" * 116)
    print(f"STAGE 2: Line-of-Sight CMB Acoustic Peak Phase & Silk-Damping Hierarchy (Nk = {len(k_coarse)}, l_max = 10)")
    print("=" * 116)
    results = {}
    for label, bg_obj, closure, cs2, ns_val in runs:
        bout = integrate_boltzmann_los(k_coarse, bg_obj, pol_closure=closure, cs2_base=cs2)
        Dl_TT, Dl_EE = compute_cmb_spectra(k_coarse, bout, ells, jl_tab, jlp_tab, jlpp_tab, u_grid, n_s=ns_val)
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


def run_stage_lss(suite):
    zd = suite["z_drag_cal"]
    k_grid = np.geomspace(1.5e-4, 1.5, 110)

    runs = [
        ("Planck18_LCDM",             suite["planck"],     "none",             1.0 / 3.0, 0.9649),
        ("ThickSeam_Bingham_ns989",   suite["bingham"],    "dielectric_eq122", 1.0 / 3.0, 0.9890),
        ("ThickSeam_ZenerFull_ns989", suite["zener_full"], "dielectric_eq122", 1.0 / 3.0, 0.9890),
        ("RadDip_PinEq_p2.38_cs2=1",  suite["rad_pin"],    "fluid",            1.0,       0.9649),
        ("RadDip_PinEq_p2.38_cs1/3",  suite["rad_pin"],    "fluid",            1.0 / 3.0, 0.9649),
        ("RadDip_Pure_p2.61_cs1/3",   suite["rad_pure"],   "fluid",            1.0 / 3.0, 0.9649),
    ]

    print("=" * 116)
    print(f"STAGE 3: Coupled Boltzmann LSS Growth (sigma_8, S_{{8,WL}}, RSD), Tomographic ISW & Limber C_L^{{phiphi}} (Nk = {len(k_grid)})")
    print("=" * 116)
    out = {}
    for label, mod, clos, cs2, nsv in runs:
        out[label] = solve_full_lss_isw(mod, k_grid, z_drag_ref=zd, pol_closure=clos, cs2_base=cs2, n_s=nsv)

    pl_res = out["Planck18_LCDM"]
    cal_s8 = 0.8111 / pl_res["sigma8_raw"]

    hdr = f"{'Model / Closure':26s} | {'Om_ph':6s} | {'sig8_r':6s} | {'sig8_c':6s} | {'S8_WL':6s} | {'fs8_067':7s} | {'dChi2_RSD':9s} | {'AISW_lo':7s} | {'AISW_04_08':10s} | {'C_phi(60/250/800)':18s}"
    print(hdr)
    print("-" * len(hdr))

    for label, _, _, _, _ in runs:
        r = out[label]
        s8_cal = r["sigma8_raw"] * cal_s8
        S8_cal = r["S8_WL_raw"] * cal_s8
        dchi2_rsd = r["chi2_rsd9"] - pl_res["chi2_rsd9"]
        A_isw_lo = (r["CTg_low"] / pl_res["CTg_low"]) * math.sqrt(pl_res["Cgg_low"] / r["Cgg_low"])
        A_isw_jam = (r["CTg_jam"] / pl_res["CTg_jam"]) * math.sqrt(pl_res["Cgg_jam"] / r["Cgg_jam"])
        phi_str = f"{r['cl_phi'][0]/pl_res['cl_phi'][0]:4.2f} / {r['cl_phi'][1]/pl_res['cl_phi'][1]:4.2f} / {r['cl_phi'][2]/pl_res['cl_phi'][2]:4.2f}"
        print(
            f"{label:26s} | {r['Om_phys_0']:6.4f} | {r['sigma8_raw']:6.4f} | {s8_cal:6.4f} | "
            f"{S8_cal:6.4f} | {r['fs8_0067']:7.4f} | {dchi2_rsd:+9.2f} | "
            f"{A_isw_lo:7.2f} | {A_isw_jam:10.2f} | {phi_str:18s}"
        )

    print(f"\nPlanck18_LCDM 9-pt RSD chi^2 = {pl_res['chi2_rsd9']:.2f} | Boltzmann raw-to-CAMB calibration factor = {cal_s8:.5f}\n")


def main():
    parser = argparse.ArgumentParser(description="VED Coupled Linear Boltzmann, CMB, LSS & ISW Audit")
    parser.add_argument("--stage", choices=["all", "bg", "cmb", "lss"], default="all", help="Select audit stage to execute")
    args = parser.parse_args()

    t0 = time.time()
    suite = build_reference_models()
    if args.stage in ("all", "bg"):
        run_stage_bg(suite)
    if args.stage in ("all", "cmb"):
        run_stage_cmb(suite)
    if args.stage in ("all", "lss"):
        run_stage_lss(suite)
    print(f"Completed `audit_cmb_polarization_lensing_isw.py` (--stage {args.stage}) in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
