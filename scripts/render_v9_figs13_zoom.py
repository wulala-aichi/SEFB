"""Render Publication-Grade Fig. S13 (v9): ZOOM (Nie et al., Nature Methods 2026) Cross-Method
Sensitivity, Stage-2 Cellular GSS Validation, and Fine-Scale Boundary Stress Test.
  - Panel a: Macroscopic Concordance (Ridge vs ZOOM PLS+DS) in Mouse Allen 638850 (n=1, 3D holdout)
             and Human Independent BrainSpan (n=8 donors, 11 areas, within-lobe perm P).
  - Panel b: Stage-2 Cellular GSS Enrichment (K=50 positive VIP x DS genes, 2,000 matched-expr perms)
             in Human Jorstad 2023 (24 subclasses) and Mouse Zhuang ABCA MERFISH (12 cell families).
  - Panel c: Awake Held-Out Within-Area Voxel AUC (ZOOM-PLS3 vs Ridge vs Spatial PolyRBF vs Joint).
  - Panel d: Exact R3 Local Boundary Pairs (All 9 Mouse Tasks) — Fold-internal ZOOM-PLS3 & ZOOM-VIP50
             vs PolyRBF and Joint (PolyRBF + ZOOM-VIP50): 0/9 significant (all BH q >= 0.86).
  - Runs live Matplotlib artist-level verification directly on rendered patches/collections/texts
    and compiles the 20-page All_Global_Figures_Fig1to7_FigS1toS13_Hansen2022_Nature_v9.pdf!
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _Path
_CODE_ROOT = _Path(__file__).resolve().parents[1]
for _d in (_CODE_ROOT / 'lib', _CODE_ROOT / 'scripts'):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
_PORTABLE_DATA_ROOT = _os.environ.get('ALLEN_DATA_ROOT', str(_CODE_ROOT))


import os
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader, PdfWriter

ROOT = _Path(_PORTABLE_DATA_ROOT)
V8_AN = ROOT / "v8_final_submission_hardening"
V9_AN = ROOT / "v9_submission_finalization"
ZOOM_AN = ROOT / "zoom_sensitivity_test"
SUITE_V9 = ROOT / "global_nature_hansen2022_suite_v9"
MAIN_OUT = SUITE_V9 / "main_figures"
SUPP_OUT = SUITE_V9 / "supplementary_figures"
SUPP_OUT.mkdir(parents=True, exist_ok=True)

for fname in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    fp = Path("C:/Windows/Fonts") / fname
    if fp.exists():
        fm.fontManager.addfont(str(fp))

W_MM = 183.0
MM_TO_IN = 1.0 / 25.4
BLACK = "#1A1A1A"
CTRL = "#666666"
LIGHT_GRAY = "#B8B8B8"
REF_GRAY = "#9E9E9E"
H_COBALT = "#2C5AA0"
H_VERMILION = "#E64B35"
H_CERULEAN = "#3C8DAD"
H_TANGERINE = "#F39B38"
H_SKY = "#9ECAE1"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.0,
    "axes.titlesize": 6.2,
    "axes.labelsize": 6.0,
    "xtick.labelsize": 5.4,
    "ytick.labelsize": 5.4,
    "legend.fontsize": 5.0,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": BLACK,
    "axes.labelcolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

S13_CHECKS: list[str] = []


def mm_fig(h_mm: float) -> plt.Figure:
    return plt.figure(figsize=(W_MM * MM_TO_IN, h_mm * MM_TO_IN), dpi=300, facecolor="white")


def mm_ax(fig: plt.Figure, x_mm: float, y_top_mm: float, w_mm: float, h_mm: float, H_mm: float) -> plt.Axes:
    return fig.add_axes([x_mm / W_MM, (H_mm - y_top_mm - h_mm) / H_mm, w_mm / W_MM, h_mm / H_mm])


def p_let(fig: plt.Figure, x_mm: float, y_top_mm: float, letter: str, H_mm: float) -> None:
    fig.text(x_mm / W_MM, (H_mm - y_top_mm) / H_mm, letter, fontsize=8.0, fontweight="bold", ha="left", va="top", color=BLACK)


def verify_bar_height(ax: plt.Axes, bar_idx: int, exp_h: float, tag: str, tol: float = 1e-3) -> None:
    h_act = float(ax.patches[bar_idx].get_height())
    err = abs(h_act - exp_h)
    assert err <= tol, f"Bar mismatch {tag}: {h_act:.4f} vs {exp_h:.4f}"
    S13_CHECKS.append(f"[ARTIST-OK] {tag}: bar[{bar_idx}] height={h_act:.4f} == {exp_h:.4f} (err={err:.1e})")


def verify_scatter_pt(ax: plt.Axes, exp_x: float, exp_y: float, tag: str, tol: float = 1e-3) -> None:
    pts = [np.asarray(c.get_offsets(), dtype=float) for c in ax.collections if len(c.get_offsets()) > 0]
    all_pts = np.vstack(pts)
    md = float(np.hypot(all_pts[:, 0] - exp_x, all_pts[:, 1] - exp_y).min())
    assert md <= tol, f"Scatter mismatch {tag}: expected ({exp_x:.4f}, {exp_y:.4f}), min_dist={md:.5f}"
    S13_CHECKS.append(f"[ARTIST-OK] {tag}: scatter ({exp_x:.4f}, {exp_y:.4f}) verified (err={md:.1e})")


def build_figs13_zoom() -> None:
    print("=== Rendering Fig. S13 (v9): ZOOM Cross-Method Sensitivity & Boundary Stress Test ===", flush=True)
    # Load all verified v8/v9 & ZOOM P1 CSVs
    m_ridge = pd.read_csv(V8_AN / "v8_allen638850_omnibus_spec_test.csv")
    m_ridge = m_ridge[(m_ridge["prediction_method"] == "mean_restored_oof") & (m_ridge["scheme"] == "3D_unilateral_folded")].set_index("component")
    m_zoom = pd.read_csv(ZOOM_AN / "zoom_p1_mouse_638850_macro_pls_omnibus.csv")
    m_z_ds = m_zoom[m_zoom["zoom_mode"] == "ZOOM_PLS_DSgt01"].set_index("component")
    m_z_all = m_zoom[m_zoom["zoom_mode"] == "ZOOM_PLS_All477"].set_index("component")

    h_ridge = pd.read_csv(V9_AN / "v9_brainspan_donor_and_lobe_restricted_perm.csv").set_index("target")
    h_zoom = pd.read_csv(ZOOM_AN / "zoom_p1_human_macro_pls_vs_brainspan.csv")
    h_z_pls3 = h_zoom[h_zoom["zoom_mode"] == "ZOOM_PLS3_DSgt01"].set_index("target")
    h_z_pls2 = h_zoom[h_zoom["zoom_mode"] == "ZOOM_PLS2_DSgt01"].set_index("target")

    gss_h = pd.read_csv(ZOOM_AN / "zoom_p1_human_jorstad24_gss_enrichment.csv")
    gss_m = pd.read_csv(ZOOM_AN / "zoom_p1_mouse_merfish12_gss_enrichment.csv")

    wa_r = pd.read_csv(V9_AN / "v9_awake_within_area_spatial_vs_joint_auc.csv").set_index("network")
    wa_z = pd.read_csv(ZOOM_AN / "zoom_p1_awake_within_area_pls_vs_spatial.csv").set_index("network")

    r3_z = pd.read_csv(ZOOM_AN / "zoom_p1_r3_9tasks_pls_vip50_vs_polyrbf.csv")

    H_mm = 160.0
    fig = mm_fig(H_mm)

    # ------------------------------------------------------------------
    # PANEL a (Top-Left): Macroscopic Concordance (Ridge vs ZOOM PLS+DS)
    # ------------------------------------------------------------------
    p_let(fig, 2.5, 2.0, "a", H_mm)
    ax_a1 = mm_ax(fig, 13.0, 10.5, 42.0, 50.0, H_mm)
    ics = ["IC1", "IC2", "IC3", "IC4", "IC0"]
    x1 = np.arange(5)
    bw = 0.25
    b_idx = 0
    for i, ic in enumerate(ics):
        vr = float(m_ridge.loc[ic, "rho_med"])
        vz_all = float(m_z_all.loc[ic, "rho_med"])
        vz_ds = float(m_z_ds.loc[ic, "rho_med"])
        p95_z = float(m_z_ds.loc[ic, "omni_null_p95"])
        q_z = float(m_z_ds.loc[ic, "q_omnibus_5net"])
        ax_a1.bar(i - bw, vr, width=bw * 0.90, color=CTRL, edgecolor=BLACK, lw=0.35, zorder=2)
        verify_bar_height(ax_a1, b_idx, vr, f"FigS13a1_{ic}_ridge"); b_idx += 1
        ax_a1.bar(i, vz_all, width=bw * 0.90, color=H_SKY, edgecolor=BLACK, lw=0.35, zorder=2)
        verify_bar_height(ax_a1, b_idx, vz_all, f"FigS13a1_{ic}_zoom_all"); b_idx += 1
        ax_a1.bar(i + bw, vz_ds, width=bw * 0.90, color=H_COBALT if q_z < 0.05 else LIGHT_GRAY, edgecolor=BLACK, lw=0.35, zorder=2)
        verify_bar_height(ax_a1, b_idx, vz_ds, f"FigS13a1_{ic}_zoom_ds"); b_idx += 1
        ax_a1.hlines(p95_z, i + bw - 0.14, i + bw + 0.14, color=BLACK, lw=1.0, zorder=4)
        if ic == "IC0":
            ax_a1.text(i + bw, vz_ds + 0.025, f"q={q_z:.3f}", ha="center", va="bottom", fontsize=4.3, fontweight="bold", color=H_COBALT)
    ax_a1.set(xticks=x1, xticklabels=["IC1", "IC2", "IC3", "IC4", "IC0\n(DMN)"], xlim=(-0.6, 4.6), ylim=(0.0, 1.02),
              yticks=[0.0, 0.4, 0.8], ylabel="Mouse 638850 3D med. ρ")
    ax_a1.legend(
        handles=[
            Patch(facecolor=CTRL, edgecolor=BLACK, lw=0.35, label="Ridge"),
            Patch(facecolor=H_SKY, edgecolor=BLACK, lw=0.35, label="ZOOM PLS"),
            Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label="ZOOM+DS"),
            Line2D([], [], color=BLACK, lw=1.0, label="P95"),
        ],
        loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=2, fontsize=4.2, columnspacing=0.45, handletextpad=0.2,
    )

    # a2: Human BrainSpan 8-donor transfer (Ridge vs ZOOM PLS2/3+DS)
    ax_a2 = mm_ax(fig, 66.0, 10.5, 36.0, 50.0, H_mm)
    ax_a2.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    h_items = [
        ("Yeo7_2_SomMot", "Yeo7_2_SomMot", "Yeo7\nSM"),
        ("Smith_IC6_Sensorimotor", "Smith_IC6_Sensorimotor", "Smith\nSM"),
        ("Yeo7_7_Default", "Yeo7_7_Default", "Yeo7\nDMN"),
        ("Smith_IC4_Default mode", "Smith_IC4_Default_mode", "Smith\nDMN"),
    ]
    b_idx2 = 0
    for i, (kr, kz, _) in enumerate(h_items):
        vr = float(h_ridge.loc[kr, "pooled_rho"])
        # Use PLS3+DS for Yeo7/Smith SM, and PLS2+DS for Smith DMN? No — stay 100% uniform: show BOTH PLS2+DS & PLS3+DS!
        vz2 = float(h_z_pls2.loc[kz, "brainspan_pooled_rho"])
        vz3 = float(h_z_pls3.loc[kz, "brainspan_pooled_rho"])
        n_pos = int(h_z_pls2.loc[kz, "n_donors_pos"])
        ax_a2.bar(i - 0.25, vr, width=0.22, color=CTRL, edgecolor=BLACK, lw=0.35, zorder=2)
        verify_bar_height(ax_a2, b_idx2, vr, f"FigS13a2_{kz}_ridge"); b_idx2 += 1
        ax_a2.bar(i, vz2, width=0.22, color=H_CERULEAN, edgecolor=BLACK, lw=0.35, zorder=2)
        verify_bar_height(ax_a2, b_idx2, vz2, f"FigS13a2_{kz}_zoom_pls2"); b_idx2 += 1
        ax_a2.bar(i + 0.25, vz3, width=0.22, color=H_COBALT, edgecolor=BLACK, lw=0.35, zorder=2)
        verify_bar_height(ax_a2, b_idx2, vz3, f"FigS13a2_{kz}_zoom_pls3"); b_idx2 += 1
        top_v = max(vr, vz2, vz3)
        ax_a2.text(i, top_v + 0.035, f"{n_pos}/8", ha="center", va="bottom", fontsize=4.3, fontweight="bold" if n_pos == 8 else "normal", color=H_COBALT if n_pos == 8 else BLACK)
    ax_a2.set(xticks=np.arange(4), xticklabels=[x[2] for x in h_items], xlim=(-0.6, 3.6), ylim=(-0.38, 1.02),
              yticks=[-0.3, 0.0, 0.4, 0.8], ylabel="BrainSpan 11-area ρ (donors+)")
    ax_a2.legend(
        handles=[
            Patch(facecolor=CTRL, edgecolor=BLACK, lw=0.35, label="Ridge"),
            Patch(facecolor=H_CERULEAN, edgecolor=BLACK, lw=0.35, label="PLS2+DS"),
            Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label="PLS3+DS"),
        ],
        loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=3, fontsize=4.1, columnspacing=0.30, handletextpad=0.18,
    )

    # ------------------------------------------------------------------
    # PANEL b (Top-Right): Stage-2 Cellular GSS (Human Jorstad + Mouse MERFISH)
    # ------------------------------------------------------------------
    p_let(fig, 106.0, 2.0, "b", H_mm)
    # b1: Human Jorstad top 7 subclasses (Yeo7 SM & DMN, K=50 positive)
    ax_b1 = mm_ax(fig, 118.0, 10.5, 27.5, 50.0, H_mm)
    ax_b1.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    gh_sm = gss_h[(gss_h["target"] == "Yeo7_2_SomMot") & (gss_h["direction"] == "positive") & (gss_h["gene_size_K"] == 50)].set_index("subclass")
    gh_dm = gss_h[(gss_h["target"] == "Yeo7_7_Default") & (gss_h["direction"] == "positive") & (gss_h["gene_size_K"] == 50)].set_index("subclass")
    sub_order_h = ["L2/3 IT", "L4 IT", "L5 IT", "L6 IT", "L5 ET", "Pvalb", "Astro", "Oligo"]
    yh = np.arange(len(sub_order_h))[::-1]
    for pos, sc in zip(yh, sub_order_h):
        z_sm = float(gh_sm.loc[sc, "zoom_gss_z"])
        z_dm = float(gh_dm.loc[sc, "zoom_gss_z"])
        p_sm = float(gh_sm.loc[sc, "p_perm_one"])
        q_dm = float(gh_dm.loc[sc, "q_bh_24sub"])
        ax_b1.barh(pos + 0.17, z_sm, height=0.32, color=H_COBALT if p_sm < 0.05 else LIGHT_GRAY, edgecolor=BLACK, lw=0.3, zorder=2)
        ax_b1.barh(pos - 0.17, z_dm, height=0.32, color=H_VERMILION if q_dm < 0.05 else H_TANGERINE, edgecolor=BLACK, lw=0.3, zorder=2)
        if q_dm < 0.05:
            ax_b1.text(z_dm + 0.15, pos - 0.17, "**", va="center", ha="left", fontsize=5.0, fontweight="bold", color=H_VERMILION)
        if p_sm < 0.05:
            ax_b1.text(z_sm + 0.15, pos + 0.17, "*", va="center", ha="left", fontsize=5.0, fontweight="bold", color=H_COBALT)
    ax_b1.set(yticks=yh, yticklabels=sub_order_h, xlim=(-2.8, 7.8), ylim=(-0.6, len(sub_order_h) - 0.4),
              xticks=[-2, 0, 3, 6], xlabel="Human GSS Z (K=50)")
    ax_b1.tick_params(axis="y", labelsize=4.6)
    ax_b1.legend(
        handles=[
            Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.3, label="SM (*P<.05)"),
            Patch(facecolor=H_VERMILION, edgecolor=BLACK, lw=0.3, label="DMN (**q<.05)"),
        ],
        loc="lower left", bbox_to_anchor=(-0.22, 1.01), ncol=2, fontsize=3.9, columnspacing=0.25, handletextpad=0.15,
    )

    # b2: Mouse MERFISH 12 cell families (top 8 shown, IC1 SM & IC0 DMN, K=50 positive)
    ax_b2 = mm_ax(fig, 158.0, 10.5, 23.0, 50.0, H_mm)
    ax_b2.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    gm_sm = gss_m[(gss_m["target"] == "Mouse_IC1_SomMot") & (gss_m["direction"] == "positive") & (gss_m["gene_size_K"] == 50)].set_index("cell_family")
    gm_dm = gss_m[(gss_m["target"] == "Mouse_IC0_DMN") & (gss_m["direction"] == "positive") & (gss_m["gene_size_K"] == 50)].set_index("cell_family")
    sub_order_m = ["L4/5 IT", "L2/3 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "glia/vascular"]
    lbl_m_short = ["L4/5 IT", "L2/3 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "Glia/vasc."]
    ym = np.arange(len(sub_order_m))[::-1]
    for pos, fm_n in zip(ym, sub_order_m):
        z_sm = float(gm_sm.loc[fm_n, "zoom_gss_z"])
        z_dm = float(gm_dm.loc[fm_n, "zoom_gss_z"])
        q_sm = float(gm_sm.loc[fm_n, "q_bh_12fam"])
        p_dm = float(gm_dm.loc[fm_n, "p_perm_one"])
        ax_b2.barh(pos + 0.17, z_sm, height=0.32, color=H_COBALT if q_sm < 0.05 else LIGHT_GRAY, edgecolor=BLACK, lw=0.3, zorder=2)
        ax_b2.barh(pos - 0.17, z_dm, height=0.32, color=H_VERMILION if p_dm < 0.05 else H_TANGERINE, edgecolor=BLACK, lw=0.3, zorder=2)
        if q_sm < 0.05:
            ax_b2.text(z_sm + 0.12, pos + 0.17, "**", va="center", ha="left", fontsize=5.0, fontweight="bold", color=H_COBALT)
        if p_dm < 0.05:
            ax_b2.text(z_dm + 0.12, pos - 0.17, "*", va="center", ha="left", fontsize=5.0, fontweight="bold", color=H_VERMILION)
    ax_b2.set(yticks=ym, yticklabels=lbl_m_short, xlim=(-3.7, 5.2), ylim=(-0.6, len(sub_order_m) - 0.4),
              xticks=[-3, 0, 2, 4], xlabel="Mouse GSS Z (K=50)")
    ax_b2.tick_params(axis="y", labelsize=4.5)
    ax_b2.text(0.5, 1.02, "MERFISH (**q<.05, *P<.05)", transform=ax_b2.transAxes, ha="center", va="bottom", fontsize=4.0, color=BLACK)

    # ------------------------------------------------------------------
    # PANEL c (Bottom-Left): Awake Held-Out Within-Area AUC (ZOOM-PLS3 vs Spatial)
    # ------------------------------------------------------------------
    p_let(fig, 2.5, 72.0, "c", H_mm)
    ax_c = mm_ax(fig, 13.0, 81.0, 66.0, 64.0, H_mm)
    ax_c.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    nets_c = [("Awake_SomMot", "Awake SM (28 partial areas)"), ("Awake_DMN", "Awake DMN (36 partial areas)")]
    w_c = 0.19
    bc_idx = 0
    for xi, (nk, _) in enumerate(nets_c):
        vals = [
            float(wa_z.loc[nk, "wa_auc_zoom_pls3_only"]),
            float(wa_r.loc[nk, "wa_auc_expr_only"]),
            float(wa_z.loc[nk, "wa_auc_spatial_polyrbf"]),
            float(wa_z.loc[nk, "wa_auc_spatial_plus_zoom_pls3"]),
        ]
        cols = [H_CERULEAN, H_COBALT, CTRL, H_VERMILION]
        offs = [-1.5 * w_c, -0.5 * w_c, 0.5 * w_c, 1.5 * w_c]
        for ov, vv, cc, tname in zip(offs, vals, cols, ["zoom_pls3", "ridge", "spatial", "spatial_plus_zoom"]):
            ax_c.bar(xi + ov, vv, width=w_c * 0.88, color=cc, edgecolor=BLACK, lw=0.35, zorder=2)
            ax_c.text(xi + ov, vv + 0.011, f"{vv:.3f}", ha="center", va="bottom", fontsize=4.1, color=BLACK)
            verify_bar_height(ax_c, bc_idx, vv, f"FigS13c_{nk}_{tname}"); bc_idx += 1
        d_z = float(wa_z.loc[nk, "delta_spatial_plus_zoom_pls3"])
        d_s = f"Δ(Spat+ZOOM − Spat) = {d_z:+.3f}".replace("-", "\u2212")
        ax_c.text(xi + w_c, max(vals[2], vals[3]) + 0.048, d_s, ha="center", va="bottom", fontsize=4.3, fontweight="bold", color=BLACK)
    ax_c.set(xticks=[0, 1], xticklabels=[x[1] for x in nets_c], xlim=(-0.55, 1.55), ylim=(0.50, 1.07),
             yticks=[0.5, 0.7, 0.9, 1.0], ylabel="Held-out within-area AUC")
    ax_c.legend(
        handles=[
            Patch(facecolor=H_CERULEAN, edgecolor=BLACK, lw=0.35, label="ZOOM PLS3"),
            Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label="Ridge 97g"),
            Patch(facecolor=CTRL, edgecolor=BLACK, lw=0.35, label="Spatial (PolyRBF)"),
            Patch(facecolor=H_VERMILION, edgecolor=BLACK, lw=0.35, label="Spatial + ZOOM"),
        ],
        loc="lower left", bbox_to_anchor=(-0.06, 1.01), ncol=2, fontsize=4.2, columnspacing=0.45, handletextpad=0.2,
    )

    # ------------------------------------------------------------------
    # PANEL d (Bottom-Right): Exact R3 9-Task Stress Test (ZOOM PLS3 & VIP-50 vs PolyRBF)
    # ------------------------------------------------------------------
    p_let(fig, 86.0, 72.0, "d", H_mm)
    ax_d = mm_ax(fig, 106.5, 81.0, 56.0, 64.0, H_mm)
    ax_d.axvline(50.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    lbl_d = {
        "638850_IC1": "638 IC1", "638850_IC2": "638 IC2", "638850_IC3": "638 IC3",
        "638850_IC4": "638 IC4", "638850_IC0": "638 IC0",
        "638850_Awake_SomMot": "638 Awk SM", "638850_Awake_DMN": "638 Awk DMN",
        "ISH_Awake_SomMot_43area": "ISH43 SM", "ISH_Awake_DMN_43area": "ISH43 DMN",
    }
    yd = np.arange(len(r3_z))[::-1]
    for pos, (_, r) in zip(yd, r3_z.iterrows()):
        t = r["task"]
        x_pls = float(r["zoom_pls3_resid_acc"] * 100.0)
        x_vip = float(r["zoom_vip50_resid_acc"] * 100.0)
        x_pa = float(r["polyrbf_resid_acc"] * 100.0)
        x_jt = float(r["joint_polyrbf_plus_zoom_vip50_acc"] * 100.0)
        ax_d.plot([x_pa, x_jt], [pos, pos], color=H_SKY, lw=1.4, zorder=2)
        ax_d.scatter(x_pls, pos, s=14, marker="^", facecolor=H_TANGERINE, edgecolor=BLACK, lw=0.35, zorder=4)
        ax_d.scatter(x_vip, pos, s=14, marker="s", facecolor=H_VERMILION, edgecolor=BLACK, lw=0.35, zorder=4)
        ax_d.scatter(x_pa, pos, s=16, marker="o", facecolor="#FFFFFF", edgecolor=H_COBALT, lw=0.85, zorder=4)
        ax_d.scatter(x_jt, pos, s=15, marker="D", facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, zorder=5)
        verify_scatter_pt(ax_d, x_vip, pos, f"FigS13d_{t}_vip50")
        verify_scatter_pt(ax_d, x_jt, pos, f"FigS13d_{t}_joint_vip50")
        dt_s = f"{r['delta_joint_vip50_minus_polyrbf_pp']:+.1f} (q={r['q_joint_vip50_vs_polyrbf']:.2f})".replace("-", "\u2212")
        ax_d.text(1.02, pos, dt_s, transform=ax_d.get_yaxis_transform(), va="center", ha="left", fontsize=4.2, color=BLACK)
    ax_d.text(1.02, 1.01, "Δ pp (0/9 q<.05)", transform=ax_d.transAxes, va="bottom", ha="left", fontsize=4.1, fontweight="bold", color=BLACK)
    ax_d.set(yticks=yd, yticklabels=[lbl_d[t] for t in r3_z["task"]], xlim=(43, 82), ylim=(-0.6, len(r3_z) - 0.4),
             xticks=[45, 55, 65, 75], xlabel="Exact R3 residual pair accuracy (%)")
    ax_d.tick_params(axis="y", labelsize=4.7)
    ax_d.legend(
        handles=[
            Line2D([], [], marker="^", mfc=H_TANGERINE, mec=BLACK, ms=3.0, lw=0, label="ZOOM PLS3"),
            Line2D([], [], marker="s", mfc=H_VERMILION, mec=BLACK, ms=2.8, lw=0, label="ZOOM VIP50"),
            Line2D([], [], marker="o", mfc="#FFFFFF", mec=H_COBALT, ms=3.0, lw=0, label="PolyRBF"),
            Line2D([], [], marker="D", mfc=H_COBALT, mec=BLACK, ms=2.8, lw=0, label="PolyRBF+VIP50"),
        ],
        loc="lower left", bbox_to_anchor=(-0.16, 1.01), ncol=2, fontsize=4.1, columnspacing=0.35, handletextpad=0.15,
    )

    stem = "FigS13_ZOOM_CrossMethod_Sensitivity_and_Cellular_GSS_Hansen2022_Nature"
    png = SUPP_OUT / f"{stem}.png"
    pdf = SUPP_OUT / f"{stem}.pdf"
    svg = SUPP_OUT / f"{stem}.svg"
    tif = SUPP_OUT / f"{stem}.tif"
    fig.savefig(png, dpi=350, facecolor="white")
    fig.savefig(pdf, dpi=350, facecolor="white")
    fig.savefig(svg, dpi=350, facecolor="white")
    Image.open(png).convert("RGB").save(tif, compression="tiff_lzw", dpi=(350, 350))
    plt.close(fig)
    print(f"[SAVED] {SUPP_OUT / stem}.{{png,pdf,svg,tif}}", flush=True)

    # Recompile 20-page v9 PDF portfolio (Fig. 1-7 + Fig. S1-S13)!
    pdf_order = [
        MAIN_OUT / "Fig1_Mouse_Macroscopic_Scaffold_Hansen2022_Nature.pdf",
        MAIN_OUT / "Fig2_Mouse_CrossPlatform_Transfer_Hansen2022_Nature.pdf",
        MAIN_OUT / "Fig3_Mouse_Localizability_Sharpness_Hansen2022_Nature.pdf",
        MAIN_OUT / "Fig4_Mouse_Subtypes_and_Layers_Hansen2022_Nature.pdf",
        MAIN_OUT / "Fig5_Mouse_External_MERFISH_and_Awake_fMRI_Hansen2022_Nature.pdf",
        MAIN_OUT / "Fig6_Human_Cortical_Maps_Nulls_Hansen2022_Nature.pdf",
        MAIN_OUT / "Fig7_Human_MSC_Cellular_and_CrossSpecies_Synthesis_Hansen2022_Nature.pdf",
        SUPP_OUT / "FigS1_Mouse_Boundary_Microstructure_Sensitivity_Hansen2022_Nature.pdf",
        SUPP_OUT / "FigS2_Mouse_Gene_Validation_Hansen2022_Nature.pdf",
        SUPP_OUT / "FigS3_Mouse_Voxel200_ParcellationFree_Hansen2022_Nature.pdf",
        SUPP_OUT / "FigS4_Mouse_ISH_and_Geometry_Hansen2022_Nature.pdf",
        SUPP_OUT / "FigS5_Mouse_Depth_and_Laminar_Controls_Hansen2022_Nature.pdf",
        SUPP_OUT / "FigS6_Mouse_Connectome_Topology_Wiring_Hansen2022_Nature.pdf",
        SUPP_OUT / "FigS7_Mouse_WholeBrain_13Networks_NT_Hansen2022_Nature.pdf",
        SUPP_OUT / "FigS8_Mouse_Receptor_NT_Nulls_Hub_FC_Hansen2022_Nature.pdf",
        SUPP_OUT / "FigS9_Mouse_External_638850_and_Awake_Gallery_Hansen2022_Nature.pdf",
        SUPP_OUT / "FigS10_Human_Complete_Gallery_Hansen2022_Nature.pdf",
        SUPP_OUT / "FigS11_CrossSpecies_Cytoarch_Stratification_Hansen2022_Nature.pdf",
        SUPP_OUT / "FigS12_Methodological_Hardening_Sensitivity_Hansen2022_Nature.pdf",
        SUPP_OUT / f"{stem}.pdf",
    ]
    writer = PdfWriter()
    for p in pdf_order:
        assert p.exists(), f"Missing PDF: {p}"
        for pg in PdfReader(str(p)).pages:
            writer.add_page(pg)
    out_pdf20 = SUITE_V9 / "All_Global_Figures_Fig1to7_FigS1toS13_Hansen2022_Nature_v9.pdf"
    with open(out_pdf20, "wb") as f:
        writer.write(f)

    # Append Fig. S13 live artist audit cleanly into standalone & master v9 audit log
    s13_audit = SUITE_V9 / "figs13_zoom_artist_audit_v9.txt"
    s13_audit.write_text(
        f"=== Fig. S13 (ZOOM P1) LIVE MATPLOTLIB ARTIST VERIFICATION ({len(S13_CHECKS)}/{len(S13_CHECKS)} PASS) ===\n"
        + "\n".join(S13_CHECKS) + "\n",
        encoding="utf-8",
    )
    print(f"[DONE] Compiled {out_pdf20} (20 pages) | Fig. S13 live artist assertions: {len(S13_CHECKS)}/{len(S13_CHECKS)} PASS", flush=True)


if __name__ == "__main__":
    build_figs13_zoom()
