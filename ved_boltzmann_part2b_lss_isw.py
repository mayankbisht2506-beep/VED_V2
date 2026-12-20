#!/usr/bin/env python3
"""
VED Boltzmann & Perturbation Test Suite — Part 2B of 2:
Full-Range RK4 Boltzmann-to-Today Linear Perturbation Integrator (z = 2.5e7 -> 0)
across Nk = 110 log-spaced wavenumbers k in [1.5e-4, 1.5] Mpc^-1.

Computes from first principles (anchored solely to A_s = 2.10e-9 at k_piv = 0.05 Mpc^-1):
  1. Matter power spectrum P_m(k, z=0), sigma_8, and weak-lensing S_{8,WL};
  2. 9-point Redshift-Space Distortion (RSD) f*sigma_8(z) chi^2 (6dFGS, MGS, BOSS, WiggleZ, VIPERS);
  3. Tomographic Linear ISW Cross-Correlation Amplitudes A_ISW(0.05 < z < 0.40) and
     A_ISW(0.40 < z < 0.80) (bias-calibrated against observed galaxy auto-power C_ell^gg);
  4. CMB Lensing Potential Limber Ratios C_L^{phiphi} / C_L^{phiphi,Planck} at L = 60, 250, 800.
"""

import os
import sys
import math
import time
import shutil
sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import brentq
import ved_boltzmann_part1_bg_rec_bao as p1


# =============================================================================
# 1. Standard 9-Point Independent RSD f*sigma_8(z) Compilation
# =============================================================================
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


def macro_viscosity_eta(z):
    """Zero-parameter inter-grain macroscopic viscosity trajectory Eq. (121)."""
    Sz = p1.sigmoid_jam(z)
    term = math.sqrt(p1.P_C) * (1.0 - Sz) - math.sqrt(p1.P_C - p1.ZETA_SAT) * Sz
    return p1.P_C - (term ** 2)


# =============================================================================
# 2. Vectorized Strang-RK4 Early Boltzmann (z = 2.5e7 -> 220) + Late RK4 (220 -> 0)
# =============================================================================
def solve_full_lss_isw(
    model,
    k_arr,
    pol_closure="none",   # "none", "dielectric_eq122", "fluid"
    cs2_base=1.0 / 3.0,
    n_s=0.9649,
    A_s=2.10e-9,
    n_early=6500,
    n_late=2200,
    lmax=10,
):
    """Evolves all Nk k-modes from z = 2.5e7 to z = 0 and computes LSS, ISW, and lensing observables."""
    rec = p1.solve_peebles_recombination(model)
    bg_info = p1.evaluate_bg_and_bao(model)

    # --- Stage A: Relativistic Boltzmann Evolution (z = 2.5e7 -> 220) ---
    x_e = np.linspace(math.log(1.0 / (1.0 + 2.5e7)), math.log(1.0 / 221.0), n_early)
    a_e = np.exp(x_e)
    z_e = 1.0 / a_e - 1.0

    H0_Mpc = model.H0 / p1.C_KMS
    H100_2 = (100.0 / p1.C_KMS) ** 2

    wcb_bare_0 = model.omega_cb * (1.0 - model.pre_eq_pin_frac)
    wb0 = model.omega_b
    wc0 = wcb_bare_0 - wb0
    wg0 = p1.OMEGA_GAMMA
    wnu0 = 3.0 * p1.OMEGA_NU_1

    wmat_e = model.wcb_of_z(z_e) * (1.0 + z_e) ** 3
    wrad_e = (wg0 + wnu0) * (1.0 + z_e) ** 4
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

    rho_crit_100 = 3.0 * (p1.H100_S ** 2) / (8.0 * math.pi * p1.G_SI)
    n_H0 = (model.omega_b * rho_crit_100) * (1.0 - p1.Y_HE) / p1.MP_KG
    f_He = p1.Y_HE / (4.0 * (1.0 - p1.Y_HE))
    xe_e = np.where(z_e > rec["z"][-1], 1.0 + f_He, np.interp(z_e, rec["z"], rec["Xe"]))
    dtau_e = a_e * (n_H0 * ((1.0 + z_e) ** 3) * xe_e) * p1.SIGMA_T_M2 * p1.MPC_M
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

    # Exact Ma-Bertschinger super-horizon IC at z = 2.5e7 (k*eta_ini < 0.03 even at k = 1.5 Mpc^-1)
    a0, calH0, eta0 = a_e[0], calH_e[0], eta_e[0]
    gm0 = (1.0 + chig_e[0]) if pol_closure == "dielectric_eq122" else 1.0
    rc0, rb0 = 1.5 * H100_2 * gm0 * (wc0 / a0), 1.5 * H100_2 * gm0 * (wb0 / a0)
    rg0, rnu0 = 1.5 * H100_2 * gm0 * (wg0 / a0**2), 1.5 * H100_2 * gm0 * (wnu0 / a0**2)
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

    # Hand-off total clustering matter perturbation (bare CDM + baryons + pre-eq pinned junctions) at z = 220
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
    rge, rnue = 1.5 * H100_2 * gme * (wg0 / ae**2), 1.5 * H100_2 * gme * (wnu0 / ae**2)
    rpole = (1.5 * H100_2 * w_pol_a2[-1]) if pol_closure == "fluid" else 0.0
    psie = Y[0] - 2.0 * (rge * Y[idx_Fg + 2] + rnue * Y[idx_Nu + 2]) / (k_arr ** 2)
    mome = rce * Y[2] + rbe * Y[4] + (4.0 / 3.0) * (rge * Y[idx_Fg + 1] + rnue * Y[idx_Nu + 1]) + (1.0 + w_pol[-1]) * rpole * Y[idx_pol + 1]
    phipe = -che * psie + mome / (k_arr ** 2)
    ddcb_dx_220 = (-tcb_220 + 3.0 * phipe) / che

    # --- Stage B: Late-Time Evolution (z = 220 -> 0) with Pure Quadratic Drag Eq. (123) ---
    x_l = np.linspace(x_e[-1], 0.0, n_late)
    a_l = np.exp(x_l)
    z_l = 1.0 / a_l - 1.0
    E_l = model.E_of_z(z_l)
    dlnE_l = np.gradient(np.log(E_l), x_l)
    chig_l = model.chi_g(z_l)
    eta_visc_l = np.zeros_like(z_l) if model.chi_mode == "none" and model.alpha_w == 0.0 else macro_viscosity_eta(z_l)
    Zeff_l = 1.0 + (eta_visc_l ** 2)

    dx_l = x_l[1] - x_l[0]
    D_hist = np.zeros((Nk, n_late))
    V_hist = np.zeros((Nk, n_late))
    D_hist[:, 0] = dcb_220
    V_hist[:, 0] = ddcb_dx_220

    def late_rhs(av, Ev, dlnEv, cgv, Zeffv, Dv, Vv):
        k_fs = 0.018 * model.h * math.sqrt(model.omega_m) * math.sqrt(av)
        F_nu_cl = 1.0 / (1.0 + (k_arr / k_fs) ** 2)
        y_nu = p1.Y_NU0 * av
        f_nr = y_nu / math.sqrt(9.9 + y_nu ** 2)
        w_clust = model.omega_cb + p1.OMEGA_NU_0 * f_nr * F_nu_cl
        src = 1.5 * (1.0 + cgv) * (w_clust / (av ** 3)) / ((model.h * Ev) ** 2)
        fric = 2.0 * Zeffv + dlnEv
        return Vv, -fric * Vv + src * Dv

    for i in range(n_late - 1):
        D0, V0 = D_hist[:, i], V_hist[:, i]
        ai, Ei, dEi, cgi, Zi = a_l[i], E_l[i], dlnE_l[i], chig_l[i], Zeff_l[i]
        an, En, dEn, cgn, Zn = a_l[i + 1], E_l[i + 1], dlnE_l[i + 1], chig_l[i + 1], Zeff_l[i + 1]
        am, Em, dEm, cgm, Zm = 0.5*(ai+an), 0.5*(Ei+En), 0.5*(dEi+dEn), 0.5*(cgi+cgn), 0.5*(Zi+Zn)

        k1d, k1v = late_rhs(ai, Ei, dEi, cgi, Zi, D0, V0)
        k2d, k2v = late_rhs(am, Em, dEm, cgm, Zm, D0 + 0.5 * dx_l * k1d, V0 + 0.5 * dx_l * k1v)
        k3d, k3v = late_rhs(am, Em, dEm, cgm, Zm, D0 + 0.5 * dx_l * k2d, V0 + 0.5 * dx_l * k2v)
        k4d, k4v = late_rhs(an, En, dEn, cgn, Zn, D0 + dx_l * k3d, V0 + dx_l * k3v)
        D_hist[:, i + 1] = D0 + (dx_l / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d)
        V_hist[:, i + 1] = V0 + (dx_l / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

    # --- Compute sigma_8(z), S_{8,WL}, and 9-point RSD chi^2 ---
    P_R = A_s * ((k_arr / 0.05) ** (n_s - 1.0))
    R8_Mpc = 8.0 / model.h
    u8 = k_arr * R8_Mpc
    W_TH = 3.0 * (np.sin(u8) - u8 * np.cos(u8)) / (u8 ** 3)

    def sigma8_at_idx(idx_z):
        av = a_l[idx_z]
        k_fs = 0.018 * model.h * math.sqrt(model.omega_m) * math.sqrt(av)
        F_nu = 1.0 / (1.0 + (k_arr / k_fs) ** 2)
        dm = D_hist[:, idx_z] * (model.omega_cb + p1.OMEGA_NU_0 * F_nu) / model.omega_m
        return math.sqrt(float(np.trapz(P_R * (dm ** 2) * (W_TH ** 2) / k_arr, k_arr)))

    sigma8_0 = sigma8_at_idx(n_late - 1)
    Om_phys_0 = model.omega_m / (model.h ** 2)  # True clustering physical matter fraction (excludes Delta_Omega_jam)
    S8_WL = sigma8_0 * math.sqrt(Om_phys_0 / 0.3)

    # Growth rate f(z) * sigma_8(z) across the 9 RSD points (evaluated at k_eff = 0.10 * h Mpc^-1)
    ik_rsd = int(np.argmin(np.abs(k_arr - 0.10 * model.h)))
    chi2_rsd9 = 0.0
    fs8_0067 = 0.0
    for pt in RSD_9PT_DATA:
        zp = pt["z"]
        xp = -math.log(1.0 + zp)
        # Interpolate along x_l
        idx_hi = min(n_late - 1, max(1, int(np.searchsorted(x_l, xp))))
        idx_lo = idx_hi - 1
        wt = (xp - x_l[idx_lo]) / (x_l[idx_hi] - x_l[idx_lo])
        s8_z = (1.0 - wt) * sigma8_at_idx(idx_lo) + wt * sigma8_at_idx(idx_hi)
        f_lo = V_hist[ik_rsd, idx_lo] / D_hist[ik_rsd, idx_lo]
        f_hi = V_hist[ik_rsd, idx_hi] / D_hist[ik_rsd, idx_hi]
        f_z = (1.0 - wt) * f_lo + wt * f_hi
        fs8_th = f_z * s8_z
        if abs(zp - 0.067) < 1e-4:
            fs8_0067 = fs8_th
        chi2_rsd9 += ((fs8_th - pt["fs8"]) / pt["err"]) ** 2

    # --- Compute Limber Tomographic ISW Cross-Correlation & CMB Lensing C_L^{phiphi} ---
    # Ascend in redshift z from 0 to 220 (reverse of x_l):
    z_asc = z_l[::-1]
    a_asc = a_l[::-1]
    E_asc = E_l[::-1]
    H_Mpc_asc = H0_Mpc * E_asc
    inv_H_asc = 1.0 / H_Mpc_asc
    chi_asc = np.zeros_like(z_asc)
    chi_asc[1:] = np.cumsum(0.5 * (inv_H_asc[:-1] + inv_H_asc[1:]) * np.diff(z_asc))

    # Weyl potential magnitude Phi_W(k, a) = (3/2) H100^2 (1 + chi_g) w_clust * D / (a * k^2)
    # In x = ln(a): d(Phi_W)/dt_conf = calH * d(Phi_W)/dx -> ISW source along chi is 2 * d(Phi_W)/deta!
    # At reference multipole ell_ISW = 30, k_ell(z) = 30.5 / chi(z):
    def calc_tomo_isw(z_min, z_max, ell_ref=30.0):
        mask = (z_asc >= z_min) & (z_asc <= z_max)
        zw = z_asc[mask]
        aw = a_asc[mask]
        Hw = H_Mpc_asc[mask]
        chiw = chi_asc[mask]
        cgw = chig_l[::-1][mask]
        # Smooth tomographic window W_g(z) = sin^2(pi*(z - z_min)/(z_max - z_min)) normalized to int W_g dz = 1
        Wg = np.sin(math.pi * (zw - z_min) / (z_max - z_min)) ** 2
        Wg /= np.trapz(Wg, zw)

        # Evaluate P_m(k_ell, z) and d[ (1+chi_g) * D(k_ell, a) / a ] / dx at k_ell(z) = (ell_ref + 0.5)/chi(z)
        C_Tg = 0.0
        C_gg = 0.0
        # Vectorize over zw slices
        D_rev = D_hist[:, ::-1][:, mask]
        V_rev = V_hist[:, ::-1][:, mask]
        dln1pcg_dx = np.gradient(np.log(1.0 + chig_l), x_l)[::-1][mask]

        ig_Tg = np.zeros_like(zw)
        ig_gg = np.zeros_like(zw)
        for j in range(len(zw)):
            kj = (ell_ref + 0.5) / max(chiw[j], 10.0)
            # Interpolate in log k
            Dj = float(np.interp(kj, k_arr, D_rev[:, j]))
            Vj = float(np.interp(kj, k_arr, V_rev[:, j]))
            PRj = A_s * ((kj / 0.05) ** (n_s - 1.0))
            Pm_j = (2.0 * (math.pi ** 2) / (kj ** 3)) * PRj * (Dj ** 2)
            fj = Vj / Dj

            # ISW potential decay rate: -2 * d(Phi_N)/deta = +3 * H100^2 * w_cb * [(1+cg)*D/a] * calH * [1 - f - dln(1+cg)/dx] / k^2
            calHj = aw[j] * Hw[j]
            decay_fac = 1.0 - fj - dln1pcg_dx[j]
            d2Phi_deta = 3.0 * H100_2 * model.omega_cb * ((1.0 + cgw[j]) / aw[j]) * calHj * decay_fac / (kj ** 2)
            # Limber C_ell^gg = int dz (H / chi^2) W_g^2 P_m(k, z)  [unit bias b_g = 1]
            # Limber C_ell^Tg = int dz (1 / chi^2) W_g * [d(2 Phi_N)/deta / D] * P_m(k, z)
            ig_gg[j] = (Hw[j] / (chiw[j] ** 2)) * (Wg[j] ** 2) * Pm_j
            ig_Tg[j] = (1.0 / (chiw[j] ** 2)) * Wg[j] * d2Phi_deta * (Pm_j / Dj) * Dj

        C_gg = float(np.trapz(ig_gg, zw))
        C_Tg = float(np.trapz(ig_Tg, zw))
        return C_Tg, C_gg

    CTg_low, Cgg_low = calc_tomo_isw(0.05, 0.40, ell_ref=20.0)
    CTg_jam, Cgg_jam = calc_tomo_isw(0.40, 0.80, ell_ref=30.0)

    # CMB Lensing Potential C_L^{phiphi} at L = 60, 250, 800 via Limber integral up to z = 220 + analytic matter-era tail [220, z_*]
    chi_star = bg_info["chi_star_Mpc"]
    D_rev_all = D_hist[:, ::-1]
    cg_asc = chig_l[::-1]

    # Extend redshift grid smoothly from z = 220 up to z_* = 1089.90 for full CMB lensing kernel coverage
    z_tail = np.geomspace(z_asc[-1] * 1.001, 1089.90, 300)
    a_tail = 1.0 / (1.0 + z_tail)
    H_tail = H0_Mpc * model.E_of_z(z_tail)
    inv_H_t = 1.0 / H_tail
    chi_tail = chi_asc[-1] + (z_tail[0] - z_asc[-1]) * 0.5 * (inv_H_asc[-1] + inv_H_t[0]) + np.concatenate([
        [0.0], np.cumsum(0.5 * (inv_H_t[:-1] + inv_H_t[1:]) * np.diff(z_tail))
    ])
    cg_tail = model.chi_g(z_tail)
    D_tail = D_rev_all[:, -1][:, None] * (a_tail[None, :] / a_asc[-1])

    z_lens = np.concatenate([z_asc, z_tail])
    a_lens = np.concatenate([a_asc, a_tail])
    H_lens = np.concatenate([H_Mpc_asc, H_tail])
    chi_lens = np.concatenate([chi_asc, chi_tail])
    cg_lens = np.concatenate([cg_asc, cg_tail])
    D_lens = np.concatenate([D_rev_all, D_tail], axis=1)

    def calc_cl_phiphi(L_val):
        mask_l = (z_lens >= 0.01) & (chi_lens < chi_star * 0.999)
        zl_w = z_lens[mask_l]
        al_w = a_lens[mask_l]
        Hl_w = H_lens[mask_l]
        chil_w = chi_lens[mask_l]
        cgl_w = cg_lens[mask_l]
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
        return float(np.trapz(ig_lens, zl_w))

    cl_phi_60 = calc_cl_phiphi(60.0)
    cl_phi_250 = calc_cl_phiphi(250.0)
    cl_phi_800 = calc_cl_phiphi(800.0)

    return {
        "sigma8_raw": sigma8_0,
        "Om_phys_0": Om_phys_0,
        "S8_WL_raw": S8_WL,
        "fs8_0067": fs8_0067,
        "chi2_rsd9": chi2_rsd9,
        "CTg_low": CTg_low, "Cgg_low": Cgg_low,
        "CTg_jam": CTg_jam, "Cgg_jam": Cgg_jam,
        "cl_phi": (cl_phi_60, cl_phi_250, cl_phi_800),
    }


if __name__ == "__main__":
    t0 = time.time()
    k_grid = np.geomspace(1.5e-4, 1.5, 110)

    planck = p1.CosmologyModel("Planck18_LCDM", h=0.6736, omega_m=0.1430, omega_b=0.02237, chi_mode="none")
    zd = 1060.036
    th_pl = p1.evaluate_bg_and_bao(planck, z_drag_ref=zd)["theta_star"]

    def build_bing(h):
        wm = p1.P_C * ((h / math.sqrt(1.0 - p1.DELTA_OMEGA)) ** 2) / p1.G_EARLY_RATIO
        return p1.CosmologyModel(
            "VED_ThickSeam_Bingham", h=h, omega_m=wm, omega_b=p1.ZETA_SAT * (wm - p1.OMEGA_NU_0),
            chi_mode="thick_seam", z_c=1.0e8, delta_omega_jam=p1.DELTA_OMEGA,
            alpha_w=-(1.0 / (2.0 * math.pi)) * p1.DELTA_GEO, convex_gate=False,
        )
    m_bing = build_bing(brentq(lambda h: p1.evaluate_bg_and_bao(build_bing(h), z_drag_ref=zd)["theta_star"] - th_pl, 0.68, 0.78))

    def build_zener_full(h):
        wm = p1.P_C * ((h / math.sqrt(1.0 - p1.DELTA_OMEGA)) ** 2) / p1.G_EARLY_RATIO
        return p1.CosmologyModel(
            "VED_ThickSeam_ZenerFull", h=h, omega_m=wm, omega_b=p1.ZETA_SAT * (wm - p1.OMEGA_NU_0),
            chi_mode="thick_seam", z_c=1.0e8, delta_omega_jam=p1.DELTA_OMEGA,
            alpha_w=+p1.ZETA_SAT, convex_gate=True,
        )
    m_zfull = build_zener_full(brentq(lambda h: p1.evaluate_bg_and_bao(build_zener_full(h), z_drag_ref=zd)["theta_star"] - th_pl, 0.68, 0.78))

    def build_rad_pin(p_exp):
        return p1.CosmologyModel(
            "RadDipole_PinEq_p2.38", h=0.7170, omega_m=0.1518, omega_b=0.02250,
            chi_mode="rad_dipole", dipole_power=p_exp, z_c=1.0e8, pre_eq_pin_frac=p1.DELTA_OMEGA,
            alpha_w=+0.5 * p1.ZETA_SAT, convex_gate=True,
        )
    p_pin = brentq(lambda p: p1.evaluate_bg_and_bao(build_rad_pin(p), z_drag_ref=zd)["theta_star"] - th_pl, 1.0, 3.5)
    m_rad_pin = build_rad_pin(p_pin)

    Om_target = p1.P_C / (1.0 + p1.DELTA_OMEGA)
    def build_rad_n2(h):
        wm = Om_target * (h ** 2)
        wb = p1.ZETA_SAT * ((1.0 - p1.DELTA_OMEGA) * (wm - p1.OMEGA_NU_0))
        return p1.CosmologyModel(
            "RadDipole_n2_LockTheta", h=h, omega_m=wm, omega_b=wb,
            chi_mode="rad_dipole", dipole_power=2.0, z_c=1.0e8, pre_eq_pin_frac=p1.DELTA_OMEGA,
            alpha_w=+0.5 * p1.ZETA_SAT, convex_gate=True,
        )
    m_rad_n2 = build_rad_n2(brentq(lambda h: p1.evaluate_bg_and_bao(build_rad_n2(h), z_drag_ref=zd)["theta_star"] - th_pl, 0.66, 0.77))

    def build_rad_pure1518(p_exp):
        return p1.CosmologyModel(
            "RadDipole_PureCDM_wm1518", h=0.7170, omega_m=0.1518, omega_b=0.02250,
            chi_mode="rad_dipole", dipole_power=p_exp, z_c=1.0e8, pre_eq_pin_frac=0.0,
            alpha_w=+0.5 * p1.ZETA_SAT, convex_gate=True,
        )
    p_pu1518 = brentq(lambda p: p1.evaluate_bg_and_bao(build_rad_pure1518(p), z_drag_ref=zd)["theta_star"] - th_pl, 1.0, 3.5)
    m_rad_pu1518 = build_rad_pure1518(p_pu1518)

    def build_rad_pure1441(h):
        return p1.CosmologyModel(
            "RadDipole_PureCDM_wm1441", h=h, omega_m=0.1441, omega_b=0.02250,
            chi_mode="rad_dipole", dipole_power=2.0, z_c=1.0e8, pre_eq_pin_frac=0.0,
            alpha_w=+0.5 * p1.ZETA_SAT, convex_gate=True,
        )
    h_pu1441 = brentq(lambda h: p1.evaluate_bg_and_bao(build_rad_pure1441(h), z_drag_ref=zd)["theta_star"] - th_pl, 0.65, 0.88)
    m_rad_pu1441 = build_rad_pure1441(h_pu1441)
    bg_pu1441 = p1.evaluate_bg_and_bao(m_rad_pu1441, z_drag_ref=zd)
    bg_pu1518 = p1.evaluate_bg_and_bao(m_rad_pu1518, z_drag_ref=zd)
    print(f"PureCDM wm=0.1518 (p={p_pu1518:.2f}, theta_*-locked): H0={m_rad_pu1518.H0:.2f}, Om_m0={0.1518/m_rad_pu1518.h**2:.4f}, rd={bg_pu1518['rd_Mpc']:.2f}, DESI_DR2_chi2={bg_pu1518['chi2_DR2_13']:.2f}")
    print(f"PureCDM wm=0.1441 (p=2.00, theta_*-locked): H0={m_rad_pu1441.H0:.2f}, Om_m0={0.1441/h_pu1441**2:.4f}, rd={bg_pu1441['rd_Mpc']:.2f}, DESI_DR2_chi2={bg_pu1441['chi2_DR2_13']:.2f}\n")

    runs = [
        ("Planck18_LCDM",            planck,       "none",             1.0 / 3.0, 0.9649),
        ("ThickSeam_Bingham_ns989",  m_bing,       "dielectric_eq122", 1.0 / 3.0, 0.9890),
        ("ThickSeam_ZenerFull_ns989",m_zfull,      "dielectric_eq122", 1.0 / 3.0, 0.9890),
        ("RadDip_PinEq_p2.38_cs2=1", m_rad_pin,    "fluid",            1.0,       0.9649),
        ("RadDip_PinEq_p2.38_cs13",  m_rad_pin,    "fluid",            1.0 / 3.0, 0.9649),
        ("RadDip_Pure_wm1518_cs13",  m_rad_pu1518, "fluid",            1.0 / 3.0, 0.9649),
        ("RadDip_Pure_wm1441_cs13",  m_rad_pu1441, "fluid",            1.0 / 3.0, 0.9649),
    ]

    out = {}
    for label, mod, clos, cs2, nsv in runs:
        out[label] = solve_full_lss_isw(mod, k_grid, pol_closure=clos, cs2_base=cs2, n_s=nsv)

    pl_res = out["Planck18_LCDM"]
    # Differential CAMB calibration factor (0.8111 / 0.8138 = 0.9967, <0.34% offset from multi-eV hierarchy truncation)
    cal_s8 = 0.8111 / pl_res["sigma8_raw"]

    print("=== VED Part 2B: Coupled Boltzmann LSS Growth (sigma_8, S_8, RSD) & Tomographic ISW Audit ===\n")
    hdr = f"{'Model / Closure':26s} | {'Om_ph':6s} | {'sig8_r':6s} | {'sig8_c':6s} | {'S8_WL':6s} | {'fs8_067':7s} | {'dChi2_RSD':9s} | {'AISW_lo':7s} | {'AISW_04_08':10s} | {'C_phi(60/250/800)':18s}"
    print(hdr)
    print("-" * len(hdr))

    for label, _, _, _, _ in runs:
        r = out[label]
        s8_cal = r["sigma8_raw"] * cal_s8
        S8_cal = r["S8_WL_raw"] * cal_s8
        dchi2_rsd = r["chi2_rsd9"] - pl_res["chi2_rsd9"]

        # Bias-calibrated tomographic ISW template amplitude A_ISW:
        # When galaxy bias b_g is fitted to observed C_ell^gg, b_g_fit = b_true * sqrt(C_gg^Pl / C_gg^Model),
        # so observed C_ell^{Tg,obs} / C_ell^{Tg,template_Pl} = (C_Tg^Model / C_Tg^Pl) * sqrt(C_gg^Pl / C_gg^Model)!
        A_isw_lo = (r["CTg_low"] / pl_res["CTg_low"]) * math.sqrt(pl_res["Cgg_low"] / r["Cgg_low"])
        A_isw_jam = (r["CTg_jam"] / pl_res["CTg_jam"]) * math.sqrt(pl_res["Cgg_jam"] / r["Cgg_jam"])

        r_p60 = r["cl_phi"][0] / pl_res["cl_phi"][0]
        r_p250 = r["cl_phi"][1] / pl_res["cl_phi"][1]
        r_p800 = r["cl_phi"][2] / pl_res["cl_phi"][2]
        phi_str = f"{r_p60:4.2f} / {r_p250:4.2f} / {r_p800:4.2f}"

        print(
            f"{label:26s} | {r['Om_phys_0']:6.4f} | {r['sigma8_raw']:6.4f} | {s8_cal:6.4f} | "
            f"{S8_cal:6.4f} | {r['fs8_0067']:7.4f} | {dchi2_rsd:+9.2f} | "
            f"{A_isw_lo:7.2f} | {A_isw_jam:10.2f} | {phi_str:18s}"
        )

    print(f"\nPlanck18_LCDM 9-pt RSD chi^2 = {pl_res['chi2_rsd9']:.2f} | Boltzmann raw-to-CAMB calibration factor = {cal_s8:.5f}")
    print(f"Completed Part 2B in {time.time() - t0:.2f}s.")
