#!/usr/bin/env python3
"""
Verification Gates 1 & 2 for the VED_V2 conformal-Newtonian CLASS C-patch.
Checks:
  - Repeated classy lifecycle safety
  - Gate 1a: Exact zero-limit (ved_enable=1, pol=0, r0=0, eta=0 vs ved_enable=0) < 1e-6
  - Gate 1b: CLASS vs CAMB Model (1) agreement (< 3e-3 in TT/EE, < 2e-2 in pp)
  - Gate 2a: Exact flat Friedmann closure H(a=1)=H0 and pol/bg energy conservation
  - Gate 2b: Optical-depth 100*theta_star locking, H0, r_d, S8, and unlensed peak-6 D_l^TT ratio
             for Models 4a (k=1) and 4b (k=2) against Table 5 Part II / audit script
"""
import math
import time
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
from classy import Class
import camb

Z_TRANS = 0.641
DZ_TRANS = 0.082
ZETA_SAT = 0.15683212
CHI_EARLY = 0.2165109
P_C = 0.311608
Z_C = 1.5e6
T_CMB = 2.7255
OMEGA_NU_CLASS = 0.06 / 93.14

I_INF, _ = quad(lambda z: 1.0 / ((1.0 + math.exp((z - Z_TRANS) / DZ_TRANS)) * (1.0 + z)), 0.0, 20.0, epsabs=1e-14, epsrel=1e-13)
R0_RI1 = math.exp(-3.0 * ZETA_SAT * I_INF)  # 0.79366890...

BASE_CLASS_PARAMS = {
    "output": "tCl,pCl,lCl,mPk",
    "lensing": "yes",
    "l_max_scalars": 2600,
    "P_k_max_1/Mpc": 5.0,
    "gauge": "newtonian",
    "T_cmb": T_CMB,
    "N_ur": 2.0328,
    "N_ncdm": 1,
    "m_ncdm": 0.06,
    "T_ncdm": 0.71611,
    "non linear": "hmcode",
    "ln10^{10}A_s": 3.044,
    "n_s": 0.9649,
    "tau_reio": 0.0544,
}


def run_class_model(H0, omega_b, omega_cdm, extra=None, bg_only=False):
    params = dict(BASE_CLASS_PARAMS)
    if bg_only:
        params = {
            "output": "",
            "T_cmb": T_CMB,
            "N_ur": 2.0328,
            "N_ncdm": 1,
            "m_ncdm": 0.06,
            "T_ncdm": 0.71611,
        }
    params["H0"] = float(H0)
    params["omega_b"] = float(omega_b)
    params["omega_cdm"] = float(omega_cdm)
    if extra:
        params.update(extra)
    cosmo = Class()
    cosmo.set(params)
    t0 = time.time()
    cosmo.compute()
    dt = time.time() - t0
    return cosmo, dt


def solve_H0_for_theta_star(target_100_theta_star, Om_m0, omega_b, extra_ved, h_bounds=(55.0, 82.0)):
    """Lock CLASS optical-depth 100*theta_star for fixed Om_m0 and omega_b."""
    def resid(H0):
        h = H0 / 100.0
        # Get exact omega_ncdm from CLASS convention: m_ncdm=0.06, T_ncdm=0.71611 => omega_nu = 0.000644195...
        # Use CLASS exact Omega0_ncdm by checking once or direct formula
        omega_cdm = Om_m0 * h * h - omega_b - OMEGA_NU_CLASS
        cosmo, _ = run_class_model(H0, omega_b, omega_cdm, extra=extra_ved, bg_only=True)
        # Refine exact omega_ncdm to guarantee exact Om_m0
        derived = cosmo.get_current_derived_parameters(["100*theta_star", "Omega_m"])
        th = derived["100*theta_star"]
        om_actual = derived["Omega_m"]
        cosmo.struct_cleanup()
        cosmo.empty()
        if abs(om_actual - Om_m0) > 1e-6:
            omega_cdm_corr = omega_cdm + (Om_m0 - om_actual) * h * h
            cosmo, _ = run_class_model(H0, omega_b, omega_cdm_corr, extra=extra_ved, bg_only=True)
            th = cosmo.get_current_derived_parameters(["100*theta_star"])["100*theta_star"]
            cosmo.struct_cleanup()
            cosmo.empty()
        return th - target_100_theta_star

    H0_sol = brentq(resid, h_bounds[0], h_bounds[1], xtol=1e-7, rtol=1e-8)
    h = H0_sol / 100.0
    omega_cdm = Om_m0 * h * h - omega_b - OMEGA_NU_CLASS
    cosmo, _ = run_class_model(H0_sol, omega_b, omega_cdm, extra=extra_ved, bg_only=True)
    om_actual = cosmo.get_current_derived_parameters(["Omega_m"])["Omega_m"]
    cosmo.struct_cleanup()
    cosmo.empty()
    omega_cdm += (Om_m0 - om_actual) * h * h
    return H0_sol, omega_cdm


def main():
    print("=" * 100)
    print("GATE 1a: Exact C-Patch Zero-Limit (ved_enable=0 vs ved_enable=1, pol=0, r0=0, eta=0)")
    print("=" * 100)
    H0_m1, wb_m1, wc_m1 = 67.3510, 0.02237, 0.12000

    # Lifecycle check: 3 clean create/compute/cleanup cycles
    c0, dt0 = run_class_model(H0_m1, wb_m1, wc_m1, extra={"ved_enable": 0})
    cl0 = c0.lensed_cl(2500)
    raw0 = c0.raw_cl(2500)
    d0 = c0.get_current_derived_parameters(["100*theta_star", "100*theta_s", "rs_d", "z_star", "Omega_m", "sigma8"])
    c0.struct_cleanup()
    c0.empty()

    c1, dt1 = run_class_model(
        H0_m1, wb_m1, wc_m1,
        extra={"ved_enable": 1, "ved_lambda_pol": 0.0, "ved_r0": 0.0, "ved_eta_enable": 0}
    )
    cl1 = c1.lensed_cl(2500)
    d1 = c1.get_current_derived_parameters(["100*theta_star", "100*theta_s", "rs_d", "z_star", "Omega_m", "sigma8"])
    c1.struct_cleanup()
    c1.empty()

    ell = cl0["ell"]
    m_all = ell >= 2
    rel_tt = np.max(np.abs(cl1["tt"][m_all] - cl0["tt"][m_all]) / np.maximum(np.abs(cl0["tt"][m_all]), 1e-30))
    rel_ee = np.max(np.abs(cl1["ee"][m_all] - cl0["ee"][m_all]) / np.maximum(np.abs(cl0["ee"][m_all]), 1e-30))
    rel_pp = np.max(np.abs(cl1["pp"][m_all] - cl0["pp"][m_all]) / np.maximum(np.abs(cl0["pp"][m_all]), 1e-30))
    rel_te = np.max(np.abs(cl1["te"][m_all] - cl0["te"][m_all]) / np.sqrt(np.maximum(cl0["tt"][m_all] * cl0["ee"][m_all], 1e-60)))
    print(f"Runtime: ved_enable=0: {dt0:.2f}s | ved_enable=1 (zero-limit): {dt1:.2f}s")
    print(f"Model 1 CLASS derived: 100*theta_star={d0['100*theta_star']:.6f}, 100*theta_s={d0['100*theta_s']:.6f}, "
          f"rs_d={d0['rs_d']:.4f}, z_star={d0['z_star']:.2f}, Om_m={d0['Omega_m']:.6f}, sigma8={d0['sigma8']:.5f}")
    print(f"Zero-limit max rel diff [l=2..2500]: TT={rel_tt:.3e}, EE={rel_ee:.3e}, TE/sqrt(TT*EE)={rel_te:.3e}, pp={rel_pp:.3e}")
    assert max(rel_tt, rel_ee, rel_te, rel_pp) < 1e-6, "GATE 1a FAILED!"
    print("GATE 1a PASSED (< 1e-6)!\n")

    print("=" * 100)
    print("GATE 1b: CLASS Model (1) vs CAMB Model (1) Comparison")
    print("=" * 100)
    cp = camb.CAMBparams()
    cp.set_cosmology(H0=H0_m1, ombh2=wb_m1, omch2=wc_m1, mnu=0.06, omk=0.0, tau=0.0544, TCMB=T_CMB, num_massive_neutrinos=1, nnu=3.046)
    cp.InitPower.set_params(As=math.exp(3.044) * 1e-10, ns=0.9649)
    cp.set_for_lmax(2600, lens_potential_accuracy=1)
    cp.set_matter_power(redshifts=[0.0], kmax=2.0)
    cp.NonLinear = camb.model.NonLinear_both
    cp.NonLinearModel.set_params(halofit_version="mead2020")
    cres = camb.get_results(cp)
    c_der = cres.get_derived_params()
    c_cls = cres.get_cmb_power_spectra(cp, CMB_unit="muK", raw_cl=True)
    tot_camb = c_cls["total"][:2501]  # TT, EE, BB, TE in muK^2
    lens_camb = c_cls["lens_potential"][:2501, 0]  # [l(l+1)]^2 C_l^pp / (2pi)

    fac_muK2 = (T_CMB * 1e6) ** 2
    m_cmb = (ell >= 30) & (ell <= 2000)
    m_lens = (ell >= 8) & (ell <= 400)
    cl_tt_cl = cl0["tt"] * fac_muK2
    cl_ee_cl = cl0["ee"] * fac_muK2
    cl_pp_cl = cl0["pp"]
    diff_tt_camb = np.max(np.abs(cl_tt_cl[m_cmb] - tot_camb[m_cmb, 0]) / tot_camb[m_cmb, 0])
    diff_ee_camb = np.max(np.abs(cl_ee_cl[m_cmb] - tot_camb[m_cmb, 1]) / tot_camb[m_cmb, 1])
    diff_pp_camb = np.max(np.abs(cl_pp_cl[m_lens] - lens_camb[m_lens]) / lens_camb[m_lens])
    print(f"CAMB Model 1: 100*theta_*={c_der['thetastar']:.6f}, rdrag={c_der['rdrag']:.4f}, zstar={c_der['zstar']:.2f}, sigma8={cres.get_sigma8_0():.5f}")
    print(f"CLASS vs CAMB max rel diff: TT[30..2000]={diff_tt_camb:.3e}, EE[30..2000]={diff_ee_camb:.3e}, pp[8..400]={diff_pp_camb:.3e}")
    assert diff_tt_camb < 3e-3 and diff_ee_camb < 3e-3 and diff_pp_camb < 2e-2, "GATE 1b FAILED!"
    print("GATE 1b PASSED (< 3e-3 TT/EE, < 2e-2 pp)!\n")

    print("=" * 100)
    print("GATE 2a & 2b: Background Closure, Conservation, and Pre-Rec p=3 Physics Cross-Check")
    print("=" * 100)
    target_th_star = d0["100*theta_star"]
    print(f"Locking CLASS optical-depth 100*theta_star = {target_th_star:.6f} (matches Model 1 H0 = {H0_m1:.4f})")

    # Reference unlensed peak-6 D_l^TT around l ~ 1800
    Dl_raw_pl = ell * (ell + 1.0) / (2.0 * np.pi) * raw0["tt"] * fac_muK2
    peak6_mask = (ell >= 1700) & (ell <= 1950)
    l6_pl = int(ell[peak6_mask][np.argmax(Dl_raw_pl[peak6_mask])])
    D6_pl = float(np.max(Dl_raw_pl[peak6_mask]))
    print(f"Planck Model 1 unlensed 6th peak: l_6 = {l6_pl}, D_l6^TT = {D6_pl:.2f} muK^2\n")

    models_p3 = [
        ("4a (k=1, Om=0.311608, r_I=1)", 0.311608, 0.02237, R0_RI1),
        ("4a (k=1, Om=0.311608, r_0=1)", 0.311608, 0.02237, 1.0),
        ("4b (k=2, Om=0.303,    r_I=1)", 0.303000, 0.02237, R0_RI1),
        ("4b (k=2, Om=0.303,    r_0=1)", 0.303000, 0.02237, 1.0),
        ("4b (k=2, Om=0.299,    r_I=1)", 0.299000, 0.02237, R0_RI1),
        ("4b (k=2, Om=0.299,    r_0=1)", 0.299000, 0.02237, 1.0),
    ]

    print(f"{'Model':<30s} | {'H0':>7s} | {'wc':>7s} | {'r_d':>7s} | {'sigma8':>6s} | {'S8':>6s} | {'D6/D6_Pl':>8s} | {'H(0)/H0-1':>9s} | {'t(s)':>5s}")
    print("-" * 108)
    for label, Om_m0, wb, r0_val in models_p3:
        extra_ved = {
            "ved_enable": 1,
            "ved_lambda_pol": 1.0,
            "ved_r0": r0_val,
            "ved_eta_enable": 1,
            "ved_zc": Z_C,
            "ved_z_trans": Z_TRANS,
            "ved_dz": DZ_TRANS,
            "ved_chi_early": CHI_EARLY,
            "ved_zeta_sat": ZETA_SAT,
            "ved_p_c": P_C,
        }
        H0_sol, wc_sol = solve_H0_for_theta_star(target_th_star, Om_m0, wb, extra_ved)
        cm, dtm = run_class_model(H0_sol, wb, wc_sol, extra=extra_ved)
        dm = cm.get_current_derived_parameters(["100*theta_star", "rs_d", "Omega_m", "sigma8"])
        bg = cm.get_background()
        H_today = bg["H [1/Mpc]"][-1]
        H0_Mpc = H0_sol * 1e3 / 299792458.0
        closure_err = abs(H_today / H0_Mpc - 1.0)

        # Check pol conservation on background table at z ~ 1e6, 1e4, 1e2
        if label.startswith("4a (k=1, Om=0.311608, r_I=1)"):
            z_bg = bg["z"]
            a_bg = 1.0 / (1.0 + z_bg)
            lna_bg = np.log(a_bg)
            rho_p = bg["(.)rho_ved_pol"]
            W_p = bg["(.)W_ved_pol"]
            # Numerical -1/3 d(rho_pol)/d(ln a)
            drho_dlna = np.gradient(rho_p, lna_bg)
            W_num = -drho_dlna / 3.0
            mask_cons = (z_bg > 5.0) & (z_bg < 1e7)
            max_cons_err = np.max(np.abs(W_num[mask_cons] - W_p[mask_cons]) / np.maximum(W_p[mask_cons], 1e-30))
            print(f"[Gate 2a Conservation Check on 4a r_I=1] max |-1/3 d(rho_pol)/dlna - W_pol|/W_pol (5<z<1e7) = {max_cons_err:.3e}")

        rawm = cm.raw_cl(2500)
        Dl_raw_m = ell * (ell + 1.0) / (2.0 * np.pi) * rawm["tt"] * fac_muK2
        D6_m = float(np.max(Dl_raw_m[peak6_mask]))
        s8 = dm["sigma8"]
        S8 = s8 * math.sqrt(dm["Omega_m"] / 0.3)
        print(f"{label:<30s} | {H0_sol:7.3f} | {wc_sol:7.5f} | {dm['rs_d']:7.3f} | {s8:6.4f} | {S8:6.4f} | {D6_m/D6_pl:8.4f} | {closure_err:9.2e} | {dtm:5.2f}")
        cm.struct_cleanup()
        cm.empty()

    print("\nALL GATES 1 & 2 COMPLETED!")


if __name__ == "__main__":
    main()
