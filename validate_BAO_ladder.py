# Uncomment the line below if running in Google Colab / Jupyter
# !pip install -q scipy numpy matplotlib

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

print("==========================================================================")
print("   CROSS-EPOCH BAO CONSISTENCY AUDIT (TABLE 4 & DESI DR2, k = 0 THEORY)")
print("   Engine: Direct-Sum Single-Metric Trajectory (75.61 -> 73.61, rd = 132.30)")
print("==========================================================================")

# ==========================================
# 1. BAO DATASETS: 16-PT GOLD+DR1 (TABLE 4) & 13-BIN OFFICIAL DESI DR2
# ==========================================
# A. 16-Point Cross-Epoch Gold+DESI DR1 Compilation (Sec. 7.10.3, Table 4)
bao_data_16 = [
    # I. Post-Jamming Viscoelastic Regime (z < z_trans = 0.641)
    ("6dFGS",          0.106, "rd_DV",     0.336,   0.015,     0.323),
    ("SDSS MGS",       0.150, "DV_rd",     4.465,   0.168,     4.317),
    ("BOSS DR12",      0.380, "DM_rd",    10.23,    0.17,     10.43),
    ("BOSS DR12",      0.380, "H_rd",  12000.0,   354.0,   12189.0),
    ("BOSS DR12",      0.510, "DM_rd",    13.36,    0.20,     13.50),
    ("BOSS DR12",      0.510, "H_rd",  13433.0,   340.0,   13183.0),
    ("BOSS DR12",      0.610, "DM_rd",    15.61,    0.25,     15.71),
    ("BOSS DR12",      0.610, "H_rd",  14379.0,   310.0,   14014.0),
    # II. Pre-Jamming Superfluid Regime (z > z_trans = 0.641, DESI DR1)
    ("DESI LRG2",      0.706, "DM_rd",    16.85,    0.32,     17.86),
    ("DESI LRG2",      0.706, "DH_rd",    20.08,    0.60,     20.00),
    ("DESI LRG3+ELG1", 0.930, "DM_rd",    21.71,    0.28,     22.05),
    ("DESI LRG3+ELG1", 0.930, "DH_rd",    17.88,    0.35,     17.53),
    ("DESI ELG2",      1.317, "DM_rd",    27.79,    0.69,     28.10),
    ("DESI ELG2",      1.317, "DH_rd",    13.82,    0.42,     14.03),
    ("DESI Lya",       2.330, "DM_rd",    39.71,    0.94,     39.20),
    ("DESI Lya",       2.330, "DH_rd",     8.52,    0.17,      8.58),
]

# B. Official 13-Bin DESI DR2 Block-Covariance Release (Abdul-Karim et al. 2025 [Ref. 82])
desi_dr2_iso = ("DESI DR2 BGS", 0.295, 7.942, 0.075)  # DV / r_d
desi_dr2_aniso = [
    # (Tracer, z_eff, DM/rd, err_DM, DH/rd, err_DH, r_{DM,DH})
    ("DESI DR2 LRG1",      0.510, 13.588, 0.167, 21.863, 0.425, -0.459),
    ("DESI DR2 LRG2",      0.706, 17.351, 0.177, 19.455, 0.330, -0.404),
    ("DESI DR2 LRG3+ELG1", 0.934, 21.576, 0.152, 17.641, 0.193, -0.416),
    ("DESI DR2 ELG2",      1.321, 27.601, 0.318, 14.176, 0.221, -0.434),
    ("DESI DR2 QSO",       1.484, 30.512, 0.760, 12.817, 0.516, -0.500),
    ("DESI DR2 Lya",       2.330, 38.988, 0.531,  8.632, 0.101, -0.431),
]

# ==========================================
# 2. DIRECT-SUM SINGLE-METRIC PHYSICS ENGINE (EQS. 126, 134-135)
# ==========================================
C_LIGHT = 299792.458
OMEGA_R_PHYS = 4.1837e-5

# --- MODEL A: Planck 2018 Baseline ---
H0_PLANCK = 67.36
OM_PLANCK = 0.3153
RD_PLANCK = 147.09
OR_0_PLANCK = OMEGA_R_PHYS / ((H0_PLANCK / 100.0) ** 2)

# --- MODEL B: Vacuum Elastodynamics (k = 0 Late-Time Fitted Parameters) ---
Z_TRANS = 0.641                            # Percolation transition redshift (Eq. 14)
WIDTH = 0.082                              # Derived transition width (Eq. 136)
Z_C = 1.0e6                                # Born-Infeld crossover benchmark (Sec. 7.11.1)
OM_EPOCH_I = 0.311608                      # Simple Cubic site percolation (Eq. 90)
TAU_CRIT = 1.0 / (2.0 * np.pi)             # Frenkel spinodal limit (Eq. 4)
SAFETY_MARGIN = 1.0 - 2.0 / 137.0          # Radiative safety margin (Eq. 61)
ZETA_SAT = TAU_CRIT * SAFETY_MARGIN        # 0.1568315 (Eq. 62)
DELTA_OMEGA = ZETA_SAT / 3.0               # 0.0522772 (Eq. 105)
B_VISC = np.sqrt(1.0 - DELTA_OMEGA)        # 0.9735106 (Eq. 107)

Y_MAX = 0.418 / 2.0                        # 0.2090 (Eq. 15)
DELTA_GEO = 0.225                          # sin(theta_C) (Eq. 98)
DELTA_EFF = DELTA_GEO * (1.0 - Y_MAX)      # 0.177975 (Eq. 99)
G_EARLY = 1.0 / (1.0 - DELTA_EFF)          # 1.216508 (Eq. 100)
CREEP_COEFF = 3.0 * TAU_CRIT * DELTA_GEO   # 0.1074296 (Sec. 3.2.2, Eq. 31)

H_FAST_EXACT = 75.6129                     # CMB theta_*-locked ceiling (Eq. 102)
H_LOCAL_EXACT = H_FAST_EXACT * B_VISC      # 73.6100 km s^-1 Mpc^-1 (Eq. 108)
OM_PHYS_THEORY = OM_EPOCH_I / (G_EARLY * (1.0 - DELTA_OMEGA))  # 0.270279 (Eq. 104)
OM_EFF_THEORY = OM_PHYS_THEORY + DELTA_OMEGA                   # 0.322556 (Eq. 106)
RD_VED = 132.30                            # Simultaneous quadrature drag horizon (Eq. 126)


def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


# Smooth C^2 CubicSpline for Bingham creep f_DE(z) so adaptive quad has zero kinks
F_DE_INF = float(
    np.exp(
        -CREEP_COEFF
        * quad(lambda z: safe_sigmoid((Z_TRANS - z) / WIDTH) / (1.0 + z), 0.0, np.inf, epsrel=1e-11)[0]
    )
)
z_sp = np.linspace(0.0, 12.0, 6000)
s_sp = safe_sigmoid((Z_TRANS - z_sp) / WIDTH)
fde_sp_vals = np.exp(
    -CREEP_COEFF
    * np.concatenate([
        [0.0],
        np.cumsum(0.5 * (s_sp[:-1] / (1.0 + z_sp[:-1]) + s_sp[1:] / (1.0 + z_sp[1:])) * np.diff(z_sp)),
    ])
)
FDE_SPLINE = CubicSpline(z_sp, fde_sp_vals)

OR_0_VED = OMEGA_R_PHYS / ((H_LOCAL_EXACT / 100.0) ** 2)


def x_bi_ratio(z):
    return (OM_PHYS_THEORY * ((1.0 + z) ** 3) + OR_0_VED * ((1.0 + z) ** 4)) / (
        OR_0_VED * ((1.0 + Z_C) ** 4)
    )


S_AT_0 = float(safe_sigmoid(Z_TRANS / WIDTH))
CHI_G_0 = (DELTA_EFF * (1.0 - S_AT_0)) / (1.0 - DELTA_EFF * (1.0 - S_AT_0))
G_POL_0 = 1.0 + CHI_G_0 / np.sqrt(1.0 + (x_bi_ratio(0.0) ** 2))
C_I_VED = (1.0 - OM_EPOCH_I) / (1.0 - DELTA_OMEGA) - G_EARLY * OR_0_VED
OM_DE_0_VED = (
    1.0 - G_POL_0 * (OM_PHYS_THEORY + OR_0_VED) - DELTA_OMEGA * S_AT_0 - C_I_VED * (1.0 - S_AT_0)
) / (1.0 - F_DE_INF * (1.0 - S_AT_0))
DOM_LAT_VED = C_I_VED - OM_DE_0_VED * F_DE_INF


def h_lcdm(z):
    return H0_PLANCK * np.sqrt(
        OM_PLANCK * (1.0 + z) ** 3 + OR_0_PLANCK * (1.0 + z) ** 4 + (1.0 - OM_PLANCK - OR_0_PLANCK)
    )


def h_ved_direct_sum(z):
    s_val = safe_sigmoid((Z_TRANS - z) / WIDTH)
    chi_g = (DELTA_EFF * (1.0 - s_val)) / (1.0 - DELTA_EFF * (1.0 - s_val))
    gp = 1.0 + chi_g / np.sqrt(1.0 + (x_bi_ratio(z) ** 2))
    fde = F_DE_INF if z >= 12.0 else float(FDE_SPLINE(z))
    e2 = (
        gp * (OM_PHYS_THEORY * (1.0 + z) ** 3 + OR_0_VED * (1.0 + z) ** 4)
        + DELTA_OMEGA * s_val * (1.0 + z) ** 3
        + OM_DE_0_VED * fde
        + DOM_LAT_VED * (1.0 - s_val)
    )
    return H_LOCAL_EXACT * np.sqrt(e2)


def eval_kinematics(z, h_fn):
    hz = h_fn(z)
    dm, _ = quad(lambda zp: C_LIGHT / h_fn(zp), 0.0, z, epsrel=1e-10)
    dh = C_LIGHT / hz
    dv = (z * (dm ** 2) * dh) ** (1.0 / 3.0)
    return {"H": hz, "DM": dm, "DH": dh, "DV": dv}


def eval_observable(z, kind, h_fn, rd_val):
    kin = eval_kinematics(z, h_fn)
    if kind == "rd_DV":
        return rd_val / kin["DV"]
    if kind == "DV_rd":
        return kin["DV"] / rd_val
    if kind == "DM_rd":
        return kin["DM"] / rd_val
    if kind == "DH_rd":
        return kin["DH"] / rd_val
    if kind == "H_rd":
        return kin["H"] * rd_val
    raise ValueError(f"Unknown BAO observable type: {kind}")


# ==========================================
# 3. PART I: 16-POINT GOLD+DESI DR1 AUDIT (TABLE 4 & TABLE 8)
# ==========================================
print("\n[PART I: 16-POINT CROSS-EPOCH BAO AUDIT (0.106 <= z <= 2.330, Table 4)]")
print(f"{'Survey':<15} | {'z':<5} | {'Type':<5} | {'Data':>9} | {'Planck':>8} | {'VED(k=0)':>8} | {'Sigma':>7}")
print("-" * 74)

chi2_pl_exact, chi2_pl_tab4, chi2_ved_16 = 0.0, 0.0, 0.0
zvec_pltab, zvec_ved = [], []

dm_obs_z, dm_obs_y, dm_obs_e = [], [], []
dh_obs_z, dh_obs_y, dh_obs_e = [], [], []

for idx, (survey, zb, kind, obs, err, pl_tab) in enumerate(bao_data_16):
    if idx == 8:
        print("-" * 74)
    pred_p = eval_observable(zb, kind, h_lcdm, RD_PLANCK)
    pred_v = eval_observable(zb, kind, h_ved_direct_sum, RD_VED)

    chi2_pl_exact += ((obs - pred_p) / err) ** 2
    chi2_pl_tab4 += ((obs - pl_tab) / err) ** 2
    chi2_ved_16 += ((obs - pred_v) / err) ** 2
    sig_v = (pred_v - obs) / err
    zvec_pltab.append((pl_tab - obs) / err)
    zvec_ved.append(sig_v)

    if kind == "DM_rd":
        dm_obs_z.append(zb); dm_obs_y.append(obs); dm_obs_e.append(err)
    elif kind == "DH_rd":
        dh_obs_z.append(zb); dh_obs_y.append(obs); dh_obs_e.append(err)
    elif kind == "H_rd":
        dh_val = C_LIGHT / obs
        dh_err = dh_val * (err / obs)
        dh_obs_z.append(zb); dh_obs_y.append(dh_val); dh_obs_e.append(dh_err)

    fmt_d = f"{obs:.0f}" if kind == "H_rd" else (f"{obs:.3f}" if zb <= 0.15 else f"{obs:.2f}")
    fmt_p = f"{pred_p:.0f}" if kind == "H_rd" else (f"{pred_p:.3f}" if zb <= 0.15 else f"{pred_p:.2f}")
    fmt_v = f"{pred_v:.0f}" if kind == "H_rd" else (f"{pred_v:.3f}" if zb <= 0.15 else f"{pred_v:.2f}")
    print(f"{survey:<15} | {zb:<5.3f} | {kind:<5} | {fmt_d:>9} | {fmt_p:>8} | {fmt_v:>8} | {sig_v:>+6.2f}s")


def eval_16pt_correlated_chi2(z_vec, r_dm_dh=-0.40):
    """Applies r(DM/rd, DH/rd) = -0.40 (r(DM/rd, H*rd) = +0.40 on BOSS DR12) across 7 anisotropic pairs."""
    tot = (z_vec[0] ** 2) + (z_vec[1] ** 2)
    for i in range(2, 16, 2):
        r = -r_dm_dh if i < 8 else r_dm_dh
        u, v = z_vec[i], z_vec[i + 1]
        tot += (u ** 2 - 2.0 * r * u * v + v ** 2) / (1.0 - (r ** 2))
    return tot


chi2_pl_16_corr = eval_16pt_correlated_chi2(zvec_pltab, -0.40)
chi2_ved_16_corr = eval_16pt_correlated_chi2(zvec_ved, -0.40)

print("-" * 74)
print(f"16-Pt Diagonal Chi2:   Planck = {chi2_pl_tab4:.2f} (strict {chi2_pl_exact:.2f}) | VED = {chi2_ved_16:.2f} (Delta = {chi2_ved_16 - chi2_pl_tab4:+.2f})")
print(f"16-Pt Correlated Chi2: Planck = {chi2_pl_16_corr:.1f} | VED = {chi2_ved_16_corr:.1f} (Delta = {chi2_ved_16_corr - chi2_pl_16_corr:+.2f}; Table 8: +27.69)")

# ==========================================
# 4. PART II: OFFICIAL 13-BIN DESI DR2 BLOCK-COVARIANCE AUDIT (SEC. 7.10.3 & TABLE 8)
# ==========================================
def eval_dr2_block_chi2(h_fn, rd_val):
    dv_bgs = eval_observable(desi_dr2_iso[1], "DV_rd", h_fn, rd_val)
    c2_tot = ((dv_bgs - desi_dr2_iso[2]) / desi_dr2_iso[3]) ** 2
    details = {}
    for name, zb, dm_o, dm_e, dh_o, dh_e, r_mh in desi_dr2_aniso:
        dm_th = eval_observable(zb, "DM_rd", h_fn, rd_val)
        dh_th = eval_observable(zb, "DH_rd", h_fn, rd_val)
        u, v = (dm_th - dm_o) / dm_e, (dh_th - dh_o) / dh_e
        c2_bin = (u ** 2 - 2.0 * r_mh * u * v + v ** 2) / (1.0 - (r_mh ** 2))
        c2_tot += c2_bin
        details[name] = (dm_th, dh_th, u, v, c2_bin)
    return c2_tot, details


chi2_dr2_pl, _ = eval_dr2_block_chi2(h_lcdm, RD_PLANCK)
chi2_dr2_ved, dr2_ved_bins = eval_dr2_block_chi2(h_ved_direct_sum, RD_VED)
qso_dm, qso_dh, _, _, qso_c2 = dr2_ved_bins["DESI DR2 QSO"]
lya_dm, lya_dh, lya_u, lya_v, lya_c2 = dr2_ved_bins["DESI DR2 Lya"]

print("\n[PART II: OFFICIAL 13-BIN DESI DR2 BLOCK-COVARIANCE AUDIT (Sec. 7.10.3 & Table 8)]")
print(f"DESI DR2 QSO (z = 1.484): DM/rd = {qso_dm:.2f} (30.51+/-0.76) | DH/rd = {qso_dh:.2f} (12.82+/-0.52) | 2D Chi2 = {qso_c2:.2f}")
print(f"DESI DR2 Lya (z = 2.330): DM/rd = {lya_dm:.2f} ({lya_u:+.2f}s vs 38.99+/-0.53) | DH/rd = {lya_dh:.2f} ({lya_v:+.2f}s vs 8.63+/-0.10) | 2D Chi2 = {lya_c2:.2f}")
print(f"13-Bin DESI DR2 Total:    Planck = {chi2_dr2_pl:.1f} ({chi2_dr2_pl:.2f}) | VED = {chi2_dr2_ved:.1f} ({chi2_dr2_ved:.2f}) -> Delta Chi2 = {chi2_dr2_ved - chi2_dr2_pl:+.2f} (Table 8: +60.59)")

# ==========================================
# 5. PART III: TWO-PANEL CROSS-EPOCH VISUALIZATION (0.1 <= z <= 2.45)
# ==========================================
print("\n[PART III: GENERATING TWO-PANEL CROSS-EPOCH VISUALIZATION...]")

z_grid = np.linspace(0.08, 2.45, 300)
dm_pl_curve = [eval_observable(zv, "DM_rd", h_lcdm, RD_PLANCK) for zv in z_grid]
dm_vd_curve = [eval_observable(zv, "DM_rd", h_ved_direct_sum, RD_VED) for zv in z_grid]
dh_pl_curve = [eval_observable(zv, "DH_rd", h_lcdm, RD_PLANCK) for zv in z_grid]
dh_vd_curve = [eval_observable(zv, "DH_rd", h_ved_direct_sum, RD_VED) for zv in z_grid]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.5))

# Panel (a): Transverse Comoving BAO Distance D_M(z) / r_d
ax1.axvline(Z_TRANS, color="darkorange", linestyle=":", linewidth=1.8, label=rf"Jamming Transition ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")
ax1.errorbar(dm_obs_z, dm_obs_y, yerr=dm_obs_e, fmt="o", color="black", capsize=4, markersize=5.5,
             label=r"BOSS DR12 + DESI Data ($D_M / r_d$)", zorder=5)
ax1.plot(z_grid, dm_pl_curve, "k--", linewidth=2.0, label=rf"Planck $\Lambda$CDM ($H_0={H0_PLANCK}$, $r_d={RD_PLANCK}$ Mpc)")
ax1.plot(z_grid, dm_vd_curve, "r-", linewidth=2.6,
         label=rf"VED Direct-Sum ($75.61\to 73.61$, $r_d={RD_VED:.2f}$ Mpc)")
ax1.set_title(r"(a) Transverse BAO Scale $D_M(z) / r_d$", fontsize=12.5, fontweight="bold")
ax1.set_xlabel("Redshift $z$", fontsize=11.5)
ax1.set_ylabel(r"$D_M(z) / r_d$", fontsize=11.5)
ax1.grid(True, alpha=0.3)
ax1.legend(loc="lower right", fontsize=8.8, framealpha=0.93)

# Panel (b): Radial Hubble BAO Distance D_H(z) / r_d = c / [H(z) r_d]
ax2.axvline(Z_TRANS, color="darkorange", linestyle=":", linewidth=1.8, label=rf"Jamming Transition ($z_{{\mathrm{{trans}}}} = {Z_TRANS}$)")
ax2.errorbar(dh_obs_z, dh_obs_y, yerr=dh_obs_e, fmt="s", color="black", capsize=4, markersize=5.5,
             label=r"BOSS DR12 + DESI Data ($D_H / r_d$)", zorder=5)
ax2.plot(z_grid, dh_pl_curve, "k--", linewidth=2.0, label=r"Planck $\Lambda$CDM ($k = 0$)")
ax2.plot(z_grid, dh_vd_curve, "r-", linewidth=2.6, label=r"VED Direct-Sum ($k = 0$)")
ax2.set_title(r"(b) Radial BAO Scale $D_H(z) / r_d \equiv c / [H(z)r_d]$", fontsize=12.5, fontweight="bold")
ax2.set_xlabel("Redshift $z$", fontsize=11.5)
ax2.set_ylabel(r"$D_H(z) / r_d$", fontsize=11.5)
ax2.grid(True, alpha=0.3)
ax2.legend(loc="upper right", fontsize=9.0, framealpha=0.93)

plt.tight_layout()
for fname in ("Figure_BAO_Unified_Audit_Exact.pdf", "Figure_BAO_Unified_Audit_Exact.png"):
    plt.savefig(fname, dpi=300, bbox_inches="tight")
print("Saved 'Figure_BAO_Unified_Audit_Exact.pdf' and 'Figure_BAO_Unified_Audit_Exact.png'.")
plt.show()
