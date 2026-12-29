#!/usr/bin/env python3
# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q numpy scipy matplotlib

import sys
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import root_scalar
from scipy.special import expit

# =============================================================================
# VACUUM ELASTODYNAMICS: COSMOGRAPHIC DECELERATION & JERK AUDIT
# Canonical Module: ved_sec8_7_jerk_cosmography_audit.py
#
# Synchronized with main_updated_v6_8-v11.tex (Secs. 2.3, 3.2.2, 7.2.2, 7.2.4,
# 7.10.4, 8.3.1-8.3.2, 8.7, 9.10 & 9.18):
#   1) Verifies C^inf adiabatic smoothness of the Direct-Sum single-metric
#      forward model (Sec. 8.3.1, Eqs. 105-106) across percolation jamming
#      (z_trans = 0.640914 ~ 0.641, Eq. 14; width Delta_z = 0.082, Eq. 107)
#      using exact analytic first and second derivatives of E^2(z) cross-checked
#      against high-resolution CubicSpline differentiation.
#   2) Evaluates deceleration q(z), zero-acceleration crossing z_{q=0}, and
#      Visser cosmographic jerk j(z) = (d^3a/dt^3)/(a H^3) across the full
#      Tier II homogenization bracket:
#        - Hashin-Shtrikman Thin-Seam Two-Branch Zener [r_0 = 1, r_I = 1] (k = 0):
#          q_0 in [-0.461, -0.452], z_{q=0} in [0.670, 0.675], j_0 in [0.795, 0.819]
#          (0.818 in pure matter+DE)
#        - Hashin-Shtrikman Thin-Seam Pure Elastic w = -1 (k = 0):
#          q_0 = -0.532, z_{q=0} = 0.641 (exact 2:1 balance), j(z) = 1.000
#        - Pre-Rec p = 3 Triple-Junction 2B Zener (k = 1, Omega_{m,0} = p_c):
#          chi_g^rad(z <= 2) < 10^-11 -> matches Thin-Seam 2B Zener low-z kinematics
#        - Static Thick-Seam Bingham Ceiling (k = 0):
#          Delta_Omega_lat = +0.0838 (at z_trans = 0.641; +0.0837 exact),
#          q_0 = -0.5522 ~ -0.552, q(0.641) = +0.134, z_{q=0} = 0.526,
#          j_0 = 1.115, bounded j(z) in [-0.002, 2.01] on 0 <= z <= 2
#        - Static Thick-Seam Zener Ceiling (+zeta_sat/2 & +zeta_sat, k = 0):
#          q_0 in [-0.437, -0.357] (convex-gated Delta_Omega_lat = +0.0489 > 0)
# =============================================================================

# --- 1. FUNDAMENTAL CONSTANTS & VED INVARIANTS (SECS. 1.2, 2.3, 5.1, 7.2 & 8.3) ---
ALPHA_IR_INV = 137.035999                       # Frozen Thomson anchor (Eq. 38)
P_C = 0.311608                                  # Simple Cubic site percolation (Eq. 12 / Eq. 61)
Y_MAX = 0.418 / 2.0                             # 0.2090 percolation compliance (Eq. 15)
TAU_CRIT = 1.0 / (2.0 * np.pi)                  # Frenkel spinodal limit (Eq. 4)
ZETA_SAT = TAU_CRIT * (1.0 - 2.0 / ALPHA_IR_INV)  # 0.1568321 interfacial capacity (Eq. 46)

Z_TRANS_EXACT = (2.0 * (1.0 - P_C) / P_C) ** (1.0 / 3.0) - 1.0  # 0.640914 (Eq. 14)
Z_TRANS_REF = 0.641                             # 3-decimal reference midpoint (Sec. 8.3.1)
WIDTH = 0.082                                   # Jacobian transition width (Eq. 107)
Z_C = 1.5e6                                     # Post-BBN dielectric saturation benchmark (Sec. 7.11.1, Eq. 99)

DELTA_GEO = 0.2250                              # sin(theta_C) thick-seam ansatz (Eq. 69)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)           # 0.177975 compliance shift (Eq. 70)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)               # 1.216508 Epoch I thick-seam ceiling (Eq. 71)
CHI_EARLY = G_EARLY - 1.0                       # 0.216508
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO        # 0.1074296 Bingham creep exponent (Eq. 26)

DELTA_OMEGA = ZETA_SAT / 3.0                    # 0.0522774 thick-seam pinned load (Eq. 76)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)             # 0.9735105 viscous braking factor (Eq. 78)
H_FAST_THICK = 75.6129                          # Thick-seam Epoch I ceiling (Eq. 73)
H_LOCAL_THICK = H_FAST_THICK * B_VISC           # 73.6100 km s^-1 Mpc^-1 (Eq. 79)
OM_PHYS_THICK = P_C / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270278 clustering matter (Eq. 75)
OM_EFF_THICK = OM_PHYS_THICK + DELTA_OMEGA             # 0.322555 late-time load (Eq. 77)

# Radiation densities at T_CMB = 2.7255 K, N_eff = 3.046:
# For 0 <= z <= 50 (well below the 0.06 eV massive-nu non-relativistic transition z_nr ~ 110),
# omega_nu = 0.00064 is included inside Omega_{m,0}^{phys}, leaving photons + 2 massless nu states
# in active relativistic radiation Omega_{r,0}^{act}(z) (Eq. 105, zero double-counting).
N_EFF = 3.046
OMEGA_GAMMA_PHYS = 2.4728e-5
OMEGA_NU_1 = OMEGA_GAMMA_PHYS * (7.0 / 8.0) * ((4.0 / 11.0) ** (4.0 / 3.0)) * (N_EFF / 3.0)
OMEGA_R_FULL = OMEGA_GAMMA_PHYS + 3.0 * OMEGA_NU_1
OMEGA_R_ACT_LOWZ = OMEGA_GAMMA_PHYS + 2.0 * OMEGA_NU_1

H0_PLANCK = 67.36
OM_PLANCK = 0.3153


# --- 2. EXACT C^INF SIGMOID & JAMMING INTEGRAL TABLES ---

def build_jam_spline(z_trans, z_max=6.0, n_pts=15000):
    """Precomputes I(z) = int_0^z S(z')/(1+z') dz' and I(inf) using overflow-free C^inf expit."""
    i_inf, _ = quad(lambda zv: float(expit((z_trans - zv) / WIDTH)) / (1.0 + zv), 0.0, np.inf, epsrel=1.0e-13)
    z_sp = np.linspace(0.0, z_max, n_pts)
    s_sp = expit((z_trans - z_sp) / WIDTH)
    ig = s_sp / (1.0 + z_sp)
    cum = np.zeros_like(z_sp)
    cum[1:] = np.cumsum(0.5 * (ig[:-1] + ig[1:]) * np.diff(z_sp))
    return float(i_inf), CubicSpline(z_sp, cum)


_I_INF_EXACT, _I_SPL_EXACT = build_jam_spline(Z_TRANS_EXACT)
_I_INF_REF, _I_SPL_REF = build_jam_spline(Z_TRANS_REF)


# --- 3. UNIFIED ANALYTIC COSMOGRAPHY ENGINE (E^2, q, j) ACROSS TIER II BRANCHES ---

class CosmographyBranch:
    def __init__(
        self,
        name,
        h0,
        om_phys_0,
        chi_mode="none",          # "none", "thick_seam", "rad_p3"
        delta_omega_pin=0.0,
        de_mode="lambda",         # "lambda", "single_exp", "two_branch"
        alpha_w=0.0,              # exponent for "single_exp": f_DE = exp(3 * alpha_w * I(z))
        r0_2b=0.0,                # ratio rho_rel(0)/rho_DE,inf for "two_branch"
        convex_gate=False,
        z_trans=Z_TRANS_EXACT,
        include_rad=True,
    ):
        self.name = name
        self.H0 = float(h0)
        self.h = self.H0 / 100.0
        self.om_phys_0 = float(om_phys_0)
        self.chi_mode = chi_mode
        self.delta_omega_pin = float(delta_omega_pin)
        self.de_mode = de_mode
        self.alpha_w = float(alpha_w)
        self.r0_2b = float(r0_2b)
        self.convex_gate = bool(convex_gate)
        self.z_trans = float(z_trans)
        self.or_0 = (OMEGA_R_ACT_LOWZ / (self.h ** 2)) if include_rad else 0.0
        self.or_full_0 = OMEGA_R_FULL / (self.h ** 2)

        if abs(self.z_trans - Z_TRANS_REF) < 1.0e-9:
            self.i_inf, self.i_spl = _I_INF_REF, _I_SPL_REF
        else:
            self.i_inf, self.i_spl = _I_INF_EXACT, _I_SPL_EXACT

        # Verify post-BBN saturation x(z)^2 << 1 across 0 <= z <= 2
        x_z2 = (self.om_phys_0 * 27.0 + self.or_0 * 81.0) / (self.or_full_0 * ((1.0 + Z_C) ** 4))
        assert (x_z2 ** 2) < 1.0e-35

        s0 = float(expit(self.z_trans / WIDTH))
        gp0 = float(self._g_pol_and_derivs(np.array([0.0]))[0][0])
        fde_inf = self._fde_at_inf()

        if self.chi_mode == "thick_seam":
            p_eff = G_EARLY * self.om_phys_0 * (1.0 - self.delta_omega_pin)
            self.c_i = (1.0 - p_eff) / (1.0 - self.delta_omega_pin) - G_EARLY * self.or_0
            if self.convex_gate:
                self.om_de_0 = (
                    1.0 - gp0 * (self.om_phys_0 + self.or_0) - self.delta_omega_pin * s0 - self.c_i * (1.0 - s0)
                ) / s0
                self.dom_lat = self.c_i - self.om_de_0
            else:
                self.om_de_0 = (
                    1.0 - gp0 * (self.om_phys_0 + self.or_0) - self.delta_omega_pin * s0 - self.c_i * (1.0 - s0)
                ) / (1.0 - fde_inf * (1.0 - s0))
                self.dom_lat = self.c_i - self.om_de_0 * fde_inf
        else:
            # Covariantly conserved DE (Planck LCDM, Thin-Seam Floor, or Pre-Rec p=3 2B Zener)
            self.om_de_0 = 1.0 - gp0 * (self.om_phys_0 + self.or_0)
            self.c_i = self.om_de_0 * fde_inf
            self.dom_lat = 0.0

    def _fde_at_inf(self):
        if self.de_mode == "lambda":
            return 1.0
        if self.de_mode == "single_exp":
            return float(np.exp(3.0 * self.alpha_w * self.i_inf))
        if self.de_mode == "two_branch":
            return float((1.0 + self.r0_2b * np.exp(3.0 * ZETA_SAT * self.i_inf)) / (1.0 + self.r0_2b))
        raise ValueError(f"Unknown de_mode: {self.de_mode}")

    def _g_pol_and_derivs(self, z_arr):
        zp1 = 1.0 + z_arr
        S = expit((self.z_trans - z_arr) / WIDTH)
        S1 = -(1.0 / WIDTH) * S * (1.0 - S)
        S2 = (1.0 / (WIDTH ** 2)) * S * (1.0 - S) * (1.0 - 2.0 * S)

        if self.chi_mode == "none":
            return np.ones_like(z_arr), np.zeros_like(z_arr), np.zeros_like(z_arr)

        if self.chi_mode == "thick_seam":
            D = 1.0 - DELTA_EFF * (1.0 - S)
            D1, D2 = DELTA_EFF * S1, DELTA_EFF * S2
            gp = 1.0 / D
            gp1 = -D1 / (D ** 2)
            gp2 = (2.0 * (D1 ** 2) - D * D2) / (D ** 3)
            return gp, gp1, gp2

        if self.chi_mode == "rad_p3":
            # chi_g^rad(z) = chi_early * [f_rad(z)]^3 * (1 - S(z))
            wr = self.or_full_0 * (zp1 ** 4)
            wm = self.om_phys_0 * (zp1 ** 3)
            tot = wm + wr
            fr = wr / tot
            fr1 = fr * (1.0 - fr) / zp1
            fr2 = fr1 * ((1.0 - 2.0 * fr) / zp1 - 1.0 / zp1)
            f3 = fr ** 3
            f3_1 = 3.0 * (fr ** 2) * fr1
            f3_2 = 6.0 * fr * (fr1 ** 2) + 3.0 * (fr ** 2) * fr2
            gp = 1.0 + CHI_EARLY * f3 * (1.0 - S)
            gp1 = CHI_EARLY * (f3_1 * (1.0 - S) - f3 * S1)
            gp2 = CHI_EARLY * (f3_2 * (1.0 - S) - 2.0 * f3_1 * S1 - f3 * S2)
            return gp, gp1, gp2

        raise ValueError(f"Unknown chi_mode: {self.chi_mode}")

    def _fde_and_derivs(self, z_arr, S, S1):
        zp1 = 1.0 + z_arr
        iz = self.i_spl(z_arr)
        if self.de_mode == "lambda":
            return np.ones_like(z_arr), np.zeros_like(z_arr), np.zeros_like(z_arr)
        if self.de_mode == "single_exp":
            c = 3.0 * self.alpha_w
            fde = np.exp(c * iz)
            fde1 = c * (S / zp1) * fde
            fde2 = c * (((S1 * zp1 - S) / (zp1 ** 2)) * fde + (S / zp1) * fde1)
            return fde, fde1, fde2
        if self.de_mode == "two_branch":
            c = 3.0 * ZETA_SAT
            ez = np.exp(c * iz)
            ez1 = c * (S / zp1) * ez
            ez2 = c * (((S1 * zp1 - S) / (zp1 ** 2)) * ez + (S / zp1) * ez1)
            wt = self.r0_2b / (1.0 + self.r0_2b)
            return (1.0 + self.r0_2b * ez) / (1.0 + self.r0_2b), wt * ez1, wt * ez2
        raise ValueError(f"Unknown de_mode: {self.de_mode}")

    def evaluate(self, z):
        """Returns exact analytic E^2(z), deceleration q(z), and Visser jerk j(z)."""
        scalar_in = np.ndim(z) == 0
        z_arr = np.atleast_1d(np.asarray(z, dtype=float))
        zp1 = 1.0 + z_arr

        S = expit((self.z_trans - z_arr) / WIDTH)
        S1 = -(1.0 / WIDTH) * S * (1.0 - S)
        S2 = (1.0 / (WIDTH ** 2)) * S * (1.0 - S) * (1.0 - 2.0 * S)

        gp, gp1, gp2 = self._g_pol_and_derivs(z_arr)

        M = self.om_phys_0 * (zp1 ** 3) + self.or_0 * (zp1 ** 4)
        M1 = 3.0 * self.om_phys_0 * (zp1 ** 2) + 4.0 * self.or_0 * (zp1 ** 3)
        M2 = 6.0 * self.om_phys_0 * zp1 + 12.0 * self.or_0 * (zp1 ** 2)

        Z3, Z3_1, Z3_2 = zp1 ** 3, 3.0 * (zp1 ** 2), 6.0 * zp1
        P = self.delta_omega_pin * S * Z3
        P1 = self.delta_omega_pin * (S1 * Z3 + S * Z3_1)
        P2 = self.delta_omega_pin * (S2 * Z3 + 2.0 * S1 * Z3_1 + S * Z3_2)

        fde, fde1, fde2 = self._fde_and_derivs(z_arr, S, S1)

        if self.chi_mode == "thick_seam" and self.convex_gate:
            V = S * self.om_de_0 * fde + (1.0 - S) * self.c_i
            V1 = self.om_de_0 * (S1 * fde + S * fde1) - self.c_i * S1
            V2 = self.om_de_0 * (S2 * fde + 2.0 * S1 * fde1 + S * fde2) - self.c_i * S2
        elif self.chi_mode == "thick_seam":
            V = self.om_de_0 * fde + self.dom_lat * (1.0 - S)
            V1 = self.om_de_0 * fde1 - self.dom_lat * S1
            V2 = self.om_de_0 * fde2 - self.dom_lat * S2
        else:
            V = self.om_de_0 * fde
            V1 = self.om_de_0 * fde1
            V2 = self.om_de_0 * fde2

        E2 = (gp * M) + P + V
        E2_1 = (gp1 * M + gp * M1) + P1 + V1
        E2_2 = (gp2 * M + 2.0 * gp1 * M1 + gp * M2) + P2 + V2

        q = 0.5 * zp1 * (E2_1 / E2) - 1.0
        j = 1.0 - zp1 * (E2_1 / E2) + 0.5 * (zp1 ** 2) * (E2_2 / E2)
        if scalar_in:
            return float(E2[0]), float(q[0]), float(j[0])
        return E2, q, j


def run_jerk_cosmography_audit():
    print("=" * 116)
    print("VACUUM ELASTODYNAMICS (v6.8-v11): COSMOGRAPHIC DECELERATION & JERK STABILITY AUDIT (SECS. 7.2, 8.3 & 8.7)")
    print("=" * 116)

    r0_from_rI1 = float(np.exp(-3.0 * ZETA_SAT * _I_INF_EXACT))

    branches = [
        CosmographyBranch("Planck 2018 LCDM", H0_PLANCK, OM_PLANCK, chi_mode="none", de_mode="lambda"),
        CosmographyBranch("Thin-Seam Pure Elastic (w=-1, k=0)", 67.47, P_C, chi_mode="none", de_mode="lambda"),
        CosmographyBranch("Thin-Seam 2B Zener r_I=1 (k=0)", 66.46, P_C, chi_mode="none", de_mode="two_branch", r0_2b=r0_from_rI1),
        CosmographyBranch("Thin-Seam 2B Zener r_0=1 (k=0)", 66.33, P_C, chi_mode="none", de_mode="two_branch", r0_2b=1.0),
        CosmographyBranch("Pre-Rec p=3 2B Zener r_0=1 (k=1)", 69.62, P_C, chi_mode="rad_p3", de_mode="two_branch", r0_2b=1.0),
        CosmographyBranch(
            "Thick-Seam Bingham (k=0, z_tr=0.641)", H_LOCAL_THICK, OM_PHYS_THICK,
            chi_mode="thick_seam", delta_omega_pin=DELTA_OMEGA, de_mode="single_exp",
            alpha_w=-(TAU_CRIT * DELTA_GEO), convex_gate=False, z_trans=Z_TRANS_REF,
        ),
        CosmographyBranch(
            "Thick-Seam Zener +zeta/2 (k=0)", 72.84, OM_PHYS_THICK,
            chi_mode="thick_seam", delta_omega_pin=DELTA_OMEGA, de_mode="single_exp",
            alpha_w=0.5 * ZETA_SAT, convex_gate=False, z_trans=Z_TRANS_REF,
        ),
        CosmographyBranch(
            "Thick-Seam Zener +zeta (k=0, ungated)", 72.31, OM_PHYS_THICK,
            chi_mode="thick_seam", delta_omega_pin=DELTA_OMEGA, de_mode="single_exp",
            alpha_w=ZETA_SAT, convex_gate=False, z_trans=Z_TRANS_REF,
        ),
        CosmographyBranch(
            "Thick-Seam Zener +zeta (k=0, convex)", 72.28, OM_PHYS_THICK,
            chi_mode="thick_seam", delta_omega_pin=DELTA_OMEGA, de_mode="single_exp",
            alpha_w=ZETA_SAT, convex_gate=True, z_trans=Z_TRANS_REF,
        ),
    ]

    # Pure matter + DE reference check for Thin-Seam (matching analytic j(z) === 1.000 and j_0 in [0.795, 0.818])
    thin_w1_nrad = CosmographyBranch("Thin w=-1 (no rad)", 67.47, P_C, de_mode="lambda", include_rad=False)
    thin_rI_nrad = CosmographyBranch("Thin rI=1 (no rad)", 66.46, P_C, de_mode="two_branch", r0_2b=r0_from_rI1, include_rad=False)
    thick_exact_ztr = CosmographyBranch(
        "Thick Bingham (exact z_tr)", H_LOCAL_THICK, OM_PHYS_THICK,
        chi_mode="thick_seam", delta_omega_pin=DELTA_OMEGA, de_mode="single_exp",
        alpha_w=-(TAU_CRIT * DELTA_GEO), convex_gate=False, z_trans=Z_TRANS_EXACT,
    )

    z_grid = np.linspace(0.0, 2.0, 5000)
    hdr = (
        f"{'Tier II Branch / Baseline':38s} | {'H0':5s} | {'dOm_lat':8s} | {'q_0':7s} | "
        f"{'q(z_tr)':7s} | {'z_{q=0}':7s} | {'j_0':6s} | {'j(z) on [0, 2]':16s}"
    )
    print(hdr)
    print("-" * len(hdr))

    results = {}
    for br in branches:
        E2, q_arr, j_arr = br.evaluate(z_grid)
        assert abs(float(E2[0]) - 1.0) < 1.0e-12, f"E^2(0) != 1 for {br.name}: {E2[0]}"

        # Cross-check analytic j(z) against CubicSpline numerical derivatives of E^2(z)
        sp_e2 = CubicSpline(z_grid, E2)
        j_num = 1.0 - (1.0 + z_grid) * (sp_e2(z_grid, 1) / E2) + 0.5 * ((1.0 + z_grid) ** 2) * (sp_e2(z_grid, 2) / E2)
        assert float(np.max(np.abs(j_arr - j_num))) < 1.0e-5, f"Jerk derivative mismatch on {br.name}"

        z_q0 = root_scalar(lambda zv: br.evaluate(zv)[1], bracket=[0.1, 1.2]).root
        _, q_tr, _ = br.evaluate(br.z_trans)
        j_min, j_max = float(np.min(j_arr)), float(np.max(j_arr))
        results[br.name] = {"br": br, "E2": E2, "q": q_arr, "j": j_arr, "z_q0": z_q0, "q_tr": q_tr}

        print(
            f"{br.name:38s} | {br.H0:5.2f} | {br.dom_lat:+8.4f} | {q_arr[0]:+7.4f} | "
            f"{q_tr:+7.3f} | {z_q0:7.3f} | {j_arr[0]:6.3f} | [{j_min:6.3f}, {j_max:6.2f}]"
        )

    # Assertions verifying manuscript benchmarks across Thin-Seam and Thick-Seam limits
    tb_bing = results["Thick-Seam Bingham (k=0, z_tr=0.641)"]
    t2b_r0 = results["Thin-Seam 2B Zener r_0=1 (k=0)"]
    t2b_rI = results["Thin-Seam 2B Zener r_I=1 (k=0)"]
    tw1 = results["Thin-Seam Pure Elastic (w=-1, k=0)"]
    tz_half = results["Thick-Seam Zener +zeta/2 (k=0)"]
    tz_full = results["Thick-Seam Zener +zeta (k=0, ungated)"]
    tz_conv = results["Thick-Seam Zener +zeta (k=0, convex)"]

    assert abs(tb_bing["br"].dom_lat - 0.0838) < 1.0e-4
    assert abs(float(tb_bing["q"][0]) - (-0.5522)) < 1.0e-4 and abs(tb_bing["q_tr"] - 0.134) < 6.0e-4
    assert abs(tb_bing["z_q0"] - 0.526) < 6.0e-4 and abs(float(tb_bing["j"][0]) - 1.115) < 6.0e-4
    assert abs(float(np.min(tb_bing["j"])) - (-0.002)) < 6.0e-4 and abs(float(np.max(tb_bing["j"])) - 2.01) < 6.0e-3
    assert abs(float(t2b_rI["q"][0]) - (-0.461)) < 6.0e-4 and abs(float(t2b_r0["q"][0]) - (-0.452)) < 6.0e-4
    assert abs(t2b_rI["z_q0"] - 0.670) < 6.0e-4 and abs(t2b_r0["z_q0"] - 0.675) < 6.0e-4
    assert abs(float(t2b_r0["j"][0]) - 0.795) < 6.0e-4 and abs(float(thin_rI_nrad.evaluate(0.0)[2]) - 0.818) < 6.0e-4
    assert abs(float(tw1["q"][0]) - (-0.532)) < 6.0e-4 and abs(float(thin_w1_nrad.evaluate(0.0)[2]) - 1.000) < 1.0e-12
    assert abs(float(tz_half["q"][0]) - (-0.437)) < 6.0e-4 and abs(float(tz_full["q"][0]) - (-0.357)) < 6.0e-4
    assert abs(tz_conv["br"].dom_lat - 0.0489) < 1.0e-4

    print("-" * 116)
    print(
        f"  [Exact-Grid Notes] Thick-Seam Bingham at unrounded z_trans = {Z_TRANS_EXACT:.6f} gives dOm_lat = {thick_exact_ztr.dom_lat:+.4f}; "
        f"pure matter+DE Thin-Seam j_0 = {thin_rI_nrad.evaluate(0.0)[2]:.3f} (r_I=1) and j(z) === {thin_w1_nrad.evaluate(0.0)[2]:.3f} (w=-1)."
    )
    print("  [PASS] All Tier II trajectories are C^inf smooth across z_trans = 0.641 with zero kinematic whiplash.")
    print("=" * 116)

    # --- 4. TWO-PANEL PUBLICATION FIGURE ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6))

    pl_res = results["Planck 2018 LCDM"]

    # Panel (a): Deceleration Parameter q(z) & Zero-Acceleration Crossings
    ax1.axhline(0.0, color="black", lw=1.1, ls="-", alpha=0.75)
    ax1.axvspan(0.64 - 0.16, 0.64 + 0.16, color="gold", alpha=0.14, label=r"Observed $z_t = 0.64 \pm 0.16$ (Hu et al. 2025)")
    ax1.axvline(Z_TRANS_REF, color="darkorange", ls=":", lw=1.7, label=r"Percolation Midpoint ($z_{\mathrm{trans}} = 0.641$)")

    ax1.plot(z_grid, pl_res["q"], "k--", lw=1.9, label=rf"Planck $\Lambda$CDM ($q_0 = {pl_res['q'][0]:.3f}$, $z_{{q=0}} = {pl_res['z_q0']:.3f}$)")
    ax1.plot(z_grid, tw1["q"], color="teal", ls="-.", lw=2.0, label=rf"Thin-Seam Pure Elastic $w=-1$ ($q_0 = {tw1['q'][0]:.3f}$, $z_{{q=0}} = 0.641$)")
    ax1.fill_between(z_grid, t2b_rI["q"], t2b_r0["q"], color="seagreen", alpha=0.25)
    ax1.plot(z_grid, t2b_r0["q"], color="darkgreen", lw=2.3, label=r"Thin-Seam 2B Zener $[r_{\mathrm{I}},r_0]=1$ ($q_0 \in [-0.461,-0.452]$, $z_{q=0} \in [0.670,0.675]$)")
    ax1.plot(z_grid, tb_bing["q"], color="crimson", lw=2.4, label=rf"Thick-Seam Bingham ($q_0 = {tb_bing['q'][0]:.3f}$, $z_{{q=0}} = {tb_bing['z_q0']:.3f}$)")

    ax1.set_xlim(1.4, 0.0)
    ax1.set_ylim(-0.65, 0.45)
    ax1.set_xlabel(r"Redshift $z$", fontsize=11.2)
    ax1.set_ylabel(r"Deceleration Parameter $q(z) \equiv -\ddot{a}/(aH^2)$", fontsize=11.2)
    ax1.set_title(r"(a) Deceleration & Zero-Acceleration Crossings ($q(z_{q=0}) = 0$)", fontsize=11.5, fontweight="bold")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="lower left", fontsize=7.8, framealpha=0.94)

    # Panel (b): Visser Cosmographic Jerk Parameter j(z) Across 0 <= z <= 2
    ax2.axvline(Z_TRANS_REF, color="darkorange", ls=":", lw=1.7, label=r"Percolation Midpoint ($z_{\mathrm{trans}} = 0.641$)")
    ax2.axvline(tb_bing["z_q0"], color="royalblue", ls="-.", lw=1.4, alpha=0.82, label=rf"Thick-Seam $z_{{q=0}} = {tb_bing['z_q0']:.3f}$")
    ax2.axhline(0.0, color="slategray", ls="--", lw=0.9, alpha=0.55)

    ax2.plot(z_grid, pl_res["j"], "k--", lw=1.9, label=r"Planck $\Lambda$CDM & Thin-Seam $w=-1$ ($j(z) \simeq 1.000$)")
    ax2.fill_between(z_grid, t2b_r0["j"], t2b_rI["j"], color="seagreen", alpha=0.25)
    ax2.plot(z_grid, t2b_r0["j"], color="darkgreen", lw=2.3, label=r"Thin-Seam 2B Zener $[r_0,r_{\mathrm{I}}]=1$ ($j_0 \in [0.795, 0.818]$)")
    ax2.plot(
        z_grid, tb_bing["j"], color="crimson", lw=2.5,
        label=rf"Thick-Seam Bingham ($j_0 = {tb_bing['j'][0]:.3f}$, range $[{np.min(tb_bing['j']):.3f}, {np.max(tb_bing['j']):.2f}]$)",
    )

    ax2.set_xlim(2.0, 0.0)
    ax2.set_ylim(-0.15, 2.25)
    ax2.set_xlabel(r"Redshift $z$", fontsize=11.2)
    ax2.set_ylabel(r"Jerk Parameter $j(z) \equiv \dddot{a}/(aH^3)$", fontsize=11.2)
    ax2.set_title(r"(b) $C^\infty$ Cosmographic Jerk Stability Across Tier II Branches", fontsize=11.5, fontweight="bold")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper left", fontsize=7.9, framealpha=0.94)

    fig.tight_layout()
    for fname in ("Jerk_Stability_Test.png", "Jerk_Stability_Test.pdf"):
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    print("Saved 'Jerk_Stability_Test.png' and 'Jerk_Stability_Test.pdf'.")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_jerk_cosmography_audit()
