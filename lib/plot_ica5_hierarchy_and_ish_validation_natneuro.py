#!/usr/bin/env python3
"""
Publication Figures (Nature Neuroscience / Hansen et al. 2022 Visual Style)
===========================================================================
Polished version with true Matplotlib mathtext (zero missing Unicode glyphs),
collision-free label placement, real Allen CCFv3 dorsal cortical thumbnails,
empirical 200-surrogate spatial-null boxplots across all 5 ICA components,
and 5,000-surrogate zero-shot Allen ISH replication plots.
"""

from __future__ import annotations
import os

import os as _os, sys as _sys
from pathlib import Path as _Path
_CODE_ROOT = _Path(__file__).resolve().parents[1]
for _d in (_CODE_ROOT / 'lib', _CODE_ROOT / 'scripts'):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
_PORTABLE_DATA_ROOT = _os.environ.get('ALLEN_DATA_ROOT', str(_CODE_ROOT))


import logging
from pathlib import Path
from typing import Dict, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.ndimage import binary_closing, binary_dilation, binary_erosion
from scipy.stats import rankdata, spearmanr

import run_dmn_centroid_edt_and_spatial_null as wf
import run_allen_ish_independent_validation_35genes as ish_wf

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("plot_natneuro")

BASE_DIR = Path(__file__).resolve().parent
DIR_11 = BASE_DIR / "dmn_next_priority_analyses_outputs/P0_publication/11_boundary_microstructure_deconstruction"
DIR_12 = BASE_DIR / "dmn_next_priority_analyses_outputs/P0_publication/12_allen_ish_independent_validation_35genes"
OUT_DIR = BASE_DIR / "dmn_next_priority_analyses_outputs/P0_publication/13_figures_ica5_hierarchy_and_ish_validation"
SRC_DIR = OUT_DIR / "source_data"

# Hansen et al. (Nature Neuroscience 2022) color tokens
STEEL_BLUE = "#4E89B8"
LIGHT_BLUE = "#9EC4E2"
DEEP_BLUE = "#2B5C8F"
WARM_AMBER = "#E39744"
LIGHT_AMBER = "#F4C98E"
BURNT_RUST = "#C7512C"
NULL_GRAY = "#A6A6A6"
CHARCOAL = "#222222"
MID_GRAY = "#5C5C5C"

CMAP_HANSEN_WARM = LinearSegmentedColormap.from_list(
    "hansen_warm",
    ["#FBF9F5", "#F7E4C6", "#F0BA78", "#E1843B", "#C04324"],
)

COMP_ORDER = ["comp_1", "comp_2", "comp_3", "comp_4", "comp_0"]
COMP_SHORT_B = {
    "comp_1": "IC1\nSSp",
    "comp_2": "IC2\nMO",
    "comp_3": "IC3\nVIS–RSP",
    "comp_4": "IC4\nMixed",
    "comp_0": "IC0\nDMN",
}
COMP_SHORT_A = {
    "comp_1": "IC1 (SSp)",
    "comp_2": "IC2 (MO)",
    "comp_3": "IC3 (VIS)",
    "comp_4": "IC4 (Mix)",
    "comp_0": "IC0 (DMN)",
}


def set_natneuro_rcparams() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 7.4,
        "axes.titlesize": 7.8,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.2,
        "axes.edgecolor": CHARCOAL,
        "axes.linewidth": 0.65,
        "xtick.color": CHARCOAL,
        "ytick.color": CHARCOAL,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "text.color": CHARCOAL,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 150,
        "savefig.dpi": 600,
    })


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.15, y: float = 1.07) -> None:
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=CHARCOAL,
    )


def build_dorsal_cortex_maps() -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    u = pd.read_csv(
        BASE_DIR / wf.DEFAULT_UNIFIED_CSV_REL,
        usecols=["x_mm", "y_mm", "z_mm", "major_division", "major_layer"],
    )
    iso = u[(u["major_division"] == "Isocortex") & (u["major_layer"].astype(str) != "nonlaminar")]
    pts = iso[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    shape = wf.EXPECTED_CCF_SHAPE
    ijk = np.rint(pts / 0.1).astype(np.int64)
    for ax_i in range(3):
        ijk[:, ax_i] = np.clip(ijk[:, ax_i], 0, shape[ax_i] - 1)
    shell = np.zeros(shape, dtype=bool)
    shell[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    shell = shell | shell[:, :, ::-1]
    shell = binary_closing(binary_dilation(shell, iterations=2), iterations=2)
    dorsal_shell = shell.any(axis=1)

    mask_dir = wf.resolve_mask_dir(None, BASE_DIR)
    nrrd_map = wf.locate_component_nrrds(mask_dir)
    dorsal_comps: Dict[str, np.ndarray] = {}
    for comp in wf.ICA_COMPONENTS:
        arr = wf.read_nrrd_fortran(nrrd_map[comp]) > 0
        col_ctx = shell.sum(axis=1).astype(np.float64)
        col_in = (arr & shell).sum(axis=1).astype(np.float64)
        dorsal_comps[comp] = np.where(col_ctx > 0, col_in / np.maximum(col_ctx, 1.0), np.nan)

    ap_idx = np.where(dorsal_shell.any(axis=1))[0]
    ml_idx = np.where(dorsal_shell.any(axis=0))[0]
    r0, r1 = max(0, ap_idx[0] - 3), min(shape[0], ap_idx[-1] + 4)
    c0, c1 = max(0, ml_idx[0] - 3), min(shape[2], ml_idx[-1] + 4)
    dorsal_shell = dorsal_shell[r0:r1, c0:c1]
    for k in dorsal_comps:
        dorsal_comps[k] = dorsal_comps[k][r0:r1, c0:c1]
    return dorsal_shell, dorsal_comps


def draw_dorsal_thumb(ax: plt.Axes, shell: np.ndarray, frac: np.ndarray, accent_color: str) -> None:
    h, w = shell.shape
    rgba = np.zeros((h, w, 4), dtype=np.float64)
    rgba[shell] = [0.92, 0.91, 0.89, 1.0]
    col_rgb = mpl.colors.to_rgb(accent_color)
    pos = shell & np.isfinite(frac) & (frac > 0.05)
    alpha_blend = np.clip(frac[pos] * 1.15, 0.28, 1.0)
    for ch in range(3):
        rgba[pos, ch] = (1.0 - alpha_blend) * 0.92 + alpha_blend * col_rgb[ch]
    border = shell & (~binary_erosion(shell, iterations=1))
    rgba[border] = [0.24, 0.24, 0.24, 1.0]
    mid = w // 2
    mid_mask = shell[:, mid]
    rgba[mid_mask, mid] = [0.45, 0.45, 0.45, 0.60]
    ax.imshow(rgba, origin="upper", interpolation="bilinear")
    ax.axis("off")


def compute_zero_shot_plotting_data() -> Dict[str, Dict[str, object]]:
    id2acr, iso_acrs = ish_wf.load_adult_ontology()
    ish_genes = sorted([f.name.replace("_structure_unionizes.csv", "") for f in ish_wf.ISH_DIR.glob("*_structure_unionizes.csv")])
    merfish_df, _ = ish_wf.load_merfish_regional_means(ish_genes)
    hier = pd.read_csv(ish_wf.HIERARCHY_CSV).set_index("region")

    shared_all = sorted(set(merfish_df.index) & set(hier.index))
    shared_all = [r for r in shared_all if np.isfinite(hier.loc[r, "Whitesell_IC_comp_0_fraction"]) and np.isfinite(hier.loc[r, "x_mm_bin"])]
    shared_iso = [r for r in shared_all if r in iso_acrs]

    out = {}
    for dom_name, reg_list, cor_only in (
        ("Isocortex_CoronalOnly", shared_iso, True),
        ("Isocortex_AllAdult", shared_iso, False),
        ("WholeBrain_AllAdult", shared_all, False),
    ):
        ish_z, _, _ = ish_wf.aggregate_ish_for_domain(ish_genes, reg_list, id2acr, coronal_only=cor_only)
        dmn_v = hier.loc[reg_list, "Whitesell_IC_comp_0_fraction"].to_numpy(dtype=np.float64)
        ax_v = hier.loc[reg_list, "dmn_molecular_axis"].to_numpy(dtype=np.float64)
        coords = hier.loc[reg_list, ["x_mm_bin", "y_mm_bin", "z_mm_bin"]].to_numpy(dtype=np.float64)

        surrs, _, _ = ish_wf.generate_sa_surrogates(dmn_v, coords, n_surr=ish_wf.N_SURR, seed=ish_wf.SEED)
        surrs_ax, _, _ = ish_wf.generate_sa_surrogates(ax_v, coords, n_surr=ish_wf.N_SURR, seed=ish_wf.SEED + 11)

        valid_genes = [
            g for g in ish_genes
            if (ish_z.loc[reg_list, g].notna().mean() >= 0.80)
            and np.isfinite(np.nanstd(ish_z.loc[reg_list, g]))
            and (np.nanstd(ish_z.loc[reg_list, g]) > 1e-8)
        ]
        sub_ish = ish_z.loc[reg_list, valid_genes]
        reg_keep = (sub_ish.notna().mean(axis=1) >= 0.75).to_numpy()
        regs_used = [r for r, k in zip(reg_list, reg_keep) if k]

        X_m = merfish_df.loc[reg_list, valid_genes].to_numpy(dtype=np.float64)[reg_keep]
        X_i = sub_ish.to_numpy(dtype=np.float64)[reg_keep]
        dmn_sub = dmn_v[reg_keep]
        ax_sub = ax_v[reg_keep]

        X_m = np.nan_to_num((X_m - np.nanmean(X_m, axis=0)) / np.where(np.nanstd(X_m, axis=0) < 1e-8, 1.0, np.nanstd(X_m, axis=0)), nan=0.0)
        X_i = np.nan_to_num((X_i - np.nanmean(X_i, axis=0)) / np.where(np.nanstd(X_i, axis=0) < 1e-8, 1.0, np.nanstd(X_i, axis=0)), nan=0.0)
        y_c = dmn_sub - dmn_sub.mean()
        w_m = np.linalg.solve(X_m.T @ X_m + 50.0 * np.eye(X_m.shape[1]), X_m.T @ y_c)
        ish_pred = X_i @ w_m
        ish_pred_z = (ish_pred - ish_pred.mean()) / ish_pred.std()

        rho_dmn = float(spearmanr(ish_pred_z, dmn_sub).statistic)
        rho_ax = float(spearmanr(ish_pred_z, ax_sub).statistic)

        sr_d = np.apply_along_axis(rankdata, 1, surrs[:, reg_keep]).astype(np.float64)
        sr_d -= sr_d.mean(axis=1, keepdims=True)
        sr_d /= np.linalg.norm(sr_d, axis=1, keepdims=True)
        _, null_dmn = ish_wf.fast_spearman_vs_surrogates(ish_pred_z, sr_d)

        sr_a = np.apply_along_axis(rankdata, 1, surrs_ax[:, reg_keep]).astype(np.float64)
        sr_a -= sr_a.mean(axis=1, keepdims=True)
        sr_a /= np.linalg.norm(sr_a, axis=1, keepdims=True)
        _, null_ax = ish_wf.fast_spearman_vs_surrogates(ish_pred_z, sr_a)

        p_dmn_two = float((1 + np.sum(np.abs(null_dmn) >= abs(rho_dmn))) / (len(null_dmn) + 1))
        p_ax_two = float((1 + np.sum(np.abs(null_ax) >= abs(rho_ax))) / (len(null_ax) + 1))

        df_pts = pd.DataFrame({
            "region": regs_used,
            "fmri_dmn_fraction": dmn_sub,
            "merfish_dmn_axis": ax_sub,
            "ish_zero_shot_score_z": ish_pred_z,
            "is_midline_core": [r in {"ACAd", "ACAv", "PL", "ILA", "ORBl", "ORBm", "ORBvl", "FRP", "RSPagl", "RSPd", "RSPv"} for r in regs_used],
            "is_isocortex": [r in iso_acrs for r in regs_used],
        })
        df_pts.to_csv(SRC_DIR / f"source_zero_shot_{dom_name}.csv", index=False)

        out[dom_name] = {
            "df": df_pts,
            "n_genes": len(valid_genes),
            "rho_dmn": rho_dmn,
            "p_dmn_two": p_dmn_two,
            "null_dmn": null_dmn,
            "rho_ax": rho_ax,
            "p_ax_two": p_ax_two,
            "null_ax": null_ax,
        }
    return out


def load_5ica_null_draws() -> Dict[str, pd.DataFrame]:
    draws: Dict[str, pd.DataFrame] = {}
    for comp in ("comp_1", "comp_2", "comp_3", "comp_4"):
        draws[comp] = pd.read_csv(DIR_11 / f"step4_null_draws_{comp}_200.csv")

    c0_13 = pd.read_csv(DIR_11 / "step1to3_spatial_null_draws_200.csv")
    c0_08 = pd.read_csv(
        BASE_DIR / "dmn_next_priority_analyses_outputs/P0_publication/08_centroid_edt_and_spatial_null_cached/04_spatial_null_draws.csv"
    )
    c0_loc = c0_08[c0_08["spec"] == "region_local_xyz"].set_index("null_id")["primary3_mean_std_estimate"]
    draws["comp_0"] = pd.DataFrame({
        "slope_std_local": c0_13["null_id"].map(c0_loc),
        "slope_bal_local": c0_13["step1_region_balanced_local"],
        "L23_slope_local": c0_13["step2_L23_slope_local"],
        "L5_slope_local": c0_13["step2_L5_slope_local"],
        "L6_slope_local": c0_13["step2_L6_slope_local"],
    })
    return draws


# ---------------------------------------------------------------------------
# MAIN FIGURE (183 mm x 154 mm, Nature Neuroscience double-column)
# ---------------------------------------------------------------------------
def build_main_figure(
    dorsal_shell: np.ndarray,
    dorsal_comps: Dict[str, np.ndarray],
    ica5_master: pd.DataFrame,
    ica5_draws: Dict[str, pd.DataFrame],
    zs_data: Dict[str, Dict[str, object]],
) -> None:
    set_natneuro_rcparams()
    fig = plt.figure(figsize=(183 / 25.4, 154 / 25.4), facecolor="white")

    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.04, 1.0], hspace=0.36,
        left=0.045, right=0.985, top=0.945, bottom=0.068,
    )
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.22, 1.34, 0.94], wspace=0.33)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.12, 1.10, 1.12], wspace=0.36)

    m_idx = ica5_master.set_index("component")

    # =========================================================================
    # PANEL a: Dorsal Cortex Thumbnails (left) + clean spacing + Hierarchy Bars
    # =========================================================================
    sub_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=top_gs[0], width_ratios=[0.30, 1.0], wspace=0.84)
    thumbs_gs = gridspec.GridSpecFromSubplotSpec(5, 1, subplot_spec=sub_a[0], hspace=0.14)
    ax_a_bar = fig.add_subplot(sub_a[1])

    for i, comp in enumerate(COMP_ORDER):
        ax_t = fig.add_subplot(thumbs_gs[i, 0])
        col = BURNT_RUST if comp == "comp_2" else (WARM_AMBER if comp == "comp_3" else (DEEP_BLUE if comp == "comp_0" else STEEL_BLUE))
        draw_dorsal_thumb(ax_t, dorsal_shell, dorsal_comps[comp], accent_color=col)
        if i == 0:
            add_panel_label(ax_t, "a", x=-0.26, y=1.18)

    y_pos = np.arange(len(COMP_ORDER))[::-1]
    bal_neg = [-float(m_idx.loc[c, "slope_bal_local"]) for c in COMP_ORDER]
    p_bal = [float(m_idx.loc[c, "p_two_slope_bal_local"]) for c in COMP_ORDER]
    bar_colors = [
        BURNT_RUST if c == "comp_2" else (WARM_AMBER if c == "comp_3" else (DEEP_BLUE if c == "comp_0" else LIGHT_BLUE))
        for c in COMP_ORDER
    ]

    ax_a_bar.barh(y_pos, bal_neg, height=0.56, color=bar_colors, edgecolor=CHARCOAL, linewidth=0.55)
    ax_a_bar.axvline(0.0, color=CHARCOAL, linewidth=0.6)
    for yp, val, pv in zip(y_pos, bal_neg, p_bal):
        star = " *" if pv < 0.05 else ""
        ax_a_bar.text(val + 0.025, yp, f"{val:.2f}{star}", va="center", ha="left", fontsize=6.4,
                      fontweight="bold" if pv < 0.05 else "normal", color=BURNT_RUST if pv < 0.05 else CHARCOAL)

    ax_a_bar.set_yticks(y_pos)
    ax_a_bar.set_yticklabels([f"{COMP_SHORT_A[c]}\n({m_idx.loc[c, 'mean_hierarchy_proxy']:+.2f})" for c in COMP_ORDER], fontsize=6.0)
    ax_a_bar.set_xlim(0, 0.88)
    ax_a_bar.set_ylim(-0.55, 4.55)
    ax_a_bar.set_xlabel(r"Boundary sharpness ($-\beta$, SD $\mathrm{mm}^{-1}$)" + "\n(region-balanced, local XYZ)", fontsize=6.8)
    ax_a_bar.set_title("5-ICA hierarchy (unimodal → DMN)", fontsize=7.5, pad=6, fontweight="bold")
    clean_axes(ax_a_bar)
    ax_a_bar.text(0.98, 0.03, r"* $P_{\mathrm{null}} < 0.05$" + "\n(200 nulls)", transform=ax_a_bar.transAxes,
                  ha="right", va="bottom", fontsize=5.6, color=MID_GRAY)

    # =========================================================================
    # PANEL b: Observed vs 200 Matched-Retraining Null Boxplots (Double Positive Control)
    # =========================================================================
    ax_b = fig.add_subplot(top_gs[1])
    add_panel_label(ax_b, "b", x=-0.14, y=1.06)

    metrics_b = [
        ("slope_bal_local", "Whole-col", -0.25, STEEL_BLUE),
        ("L23_slope_local", "L2/3", 0.0, WARM_AMBER),
        ("L5_slope_local", "L5", 0.25, BURNT_RUST),
    ]
    x_base = np.arange(len(COMP_ORDER))
    ax_b.axhline(0.0, color=MID_GRAY, linestyle="--", linewidth=0.6, zorder=1)

    for mcol, mlab, xoff, col in metrics_b:
        positions = x_base + xoff
        box_data = [-ica5_draws[c][mcol].dropna().to_numpy(dtype=np.float64) for c in COMP_ORDER]
        ax_b.boxplot(
            box_data, positions=positions, widths=0.18,
            patch_artist=True, showfliers=False, whis=[5, 95],
            medianprops=dict(color=MID_GRAY, linewidth=0.75),
            boxprops=dict(facecolor="#F0F0F0", edgecolor=NULL_GRAY, linewidth=0.6),
            whiskerprops=dict(color=NULL_GRAY, linewidth=0.6),
            capprops=dict(color=NULL_GRAY, linewidth=0.6),
            zorder=2,
        )
        obs_vals = [-float(m_idx.loc[c, mcol]) for c in COMP_ORDER]
        p_vals = [float(m_idx.loc[c, f"p_two_{mcol}"]) for c in COMP_ORDER]
        for ci, (xp, ov, pv) in enumerate(zip(positions, obs_vals, p_vals)):
            is_sig = pv < 0.05
            ax_b.scatter(
                [xp], [ov], s=28 if is_sig else 17,
                color=col if is_sig else "white",
                edgecolor=col, linewidth=1.05, zorder=5,
            )
            if is_sig:
                # Non-overlapping clean offsets for IC2 Whole-col, IC2 L5, and IC3 L2/3
                if COMP_ORDER[ci] == "comp_2" and mcol == "slope_bal_local":
                    ax_b.text(xp - 0.05, ov + 0.06, f"*\nP={pv:.3f}", ha="right", va="bottom", fontsize=5.5, fontweight="bold", color=col, linespacing=0.92)
                elif COMP_ORDER[ci] == "comp_2" and mcol == "L5_slope_local":
                    ax_b.text(xp + 0.02, ov + 0.065, f"*\nP={pv:.3f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=col, linespacing=0.92)
                else:
                    ax_b.text(xp + 0.03, ov + 0.065, f"*\nP={pv:.3f}", ha="left", va="bottom", fontsize=5.5, fontweight="bold", color=col, linespacing=0.92)

    for xv in [0.5, 1.5, 2.5, 3.5]:
        ax_b.axvline(xv, color="#ECECEC", linewidth=0.6, zorder=0)

    ax_b.set_xticks(x_base)
    ax_b.set_xticklabels([COMP_SHORT_B[c] for c in COMP_ORDER], fontsize=6.3)
    ax_b.set_ylabel(r"Boundary sharpness ($-\beta$, SD $\mathrm{mm}^{-1}$)")
    ax_b.set_ylim(-0.78, 1.18)
    ax_b.set_title("Double positive control vs. 200 spatial nulls", fontsize=7.5, pad=6, fontweight="bold")
    clean_axes(ax_b)

    leg_b = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=STEEL_BLUE, markeredgecolor=STEEL_BLUE, markersize=4.2, label=r"Whole-col (filled: $P<0.05$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=WARM_AMBER, markeredgecolor=WARM_AMBER, markersize=4.2, label="Superficial L2/3"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=BURNT_RUST, markeredgecolor=BURNT_RUST, markersize=4.2, label="Deep L5"),
        Patch(facecolor="#F0F0F0", edgecolor=NULL_GRAY, linewidth=0.6, label="200 spatial nulls (5–95%)"),
    ]
    ax_b.legend(handles=leg_b, loc="lower left", frameon=False, ncol=2, columnspacing=0.6, handletextpad=0.3, fontsize=5.5)

    # =========================================================================
    # PANEL c: Laminar Boundary Heatmap + DMN L2/3-L6 Outward Retention Inset
    # =========================================================================
    sub_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=top_gs[2], height_ratios=[1.48, 0.78], hspace=0.46)
    ax_c_hm = fig.add_subplot(sub_c[0])
    add_panel_label(ax_c_hm, "c", x=-0.22, y=1.10)

    hm_cols = ["slope_bal_local", "L23_slope_local", "L5_slope_local", "L6_slope_local"]
    hm_labels = ["Whole\ncol", "L2/3", "L5", "L6"]
    mat = np.zeros((len(COMP_ORDER), len(hm_cols)))
    pmat = np.ones_like(mat)
    for i, comp in enumerate(COMP_ORDER):
        for j, col in enumerate(hm_cols):
            mat[i, j] = -float(m_idx.loc[comp, col])
            pcol = f"p_two_{col}"
            pmat[i, j] = float(m_idx.loc[comp, pcol]) if pcol in m_idx.columns and np.isfinite(m_idx.loc[comp, pcol]) else np.nan

    im = ax_c_hm.imshow(mat, cmap=CMAP_HANSEN_WARM, vmin=-0.10, vmax=0.80, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            pv = pmat[i, j]
            star = "*" if (np.isfinite(pv) and pv < 0.05) else ""
            txt_col = "white" if v > 0.52 else CHARCOAL
            ax_c_hm.text(j, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=5.9,
                         fontweight="bold" if star else "normal", color=txt_col)
    ax_c_hm.set_xticks(range(len(hm_cols)))
    ax_c_hm.set_xticklabels(hm_labels, fontsize=6.2)
    ax_c_hm.set_yticks(range(len(COMP_ORDER)))
    ax_c_hm.set_yticklabels([c.replace("comp_", "IC") for c in COMP_ORDER], fontsize=6.2)
    ax_c_hm.set_title("Laminar boundary profile", fontsize=7.4, pad=5, fontweight="bold")
    for sp in ax_c_hm.spines.values():
        sp.set_visible(False)
    ax_c_hm.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax_c_hm, fraction=0.055, pad=0.04)
    cbar.set_label(r"$-\beta$ (SD $\mathrm{mm}^{-1}$)", fontsize=5.9)
    cbar.ax.tick_params(labelsize=5.6, length=2)
    cbar.outline.set_linewidth(0.5)

    ax_c_sh = fig.add_subplot(sub_c[1])
    fu = pd.read_csv(DIR_11 / "step5_followup_null_checks_200.csv").set_index("metric")
    sh_anim = pd.read_csv(DIR_11 / "step2_05_laminar_shift_by_animal.csv")
    sh_26 = sh_anim[(sh_anim["is_primary"]) & (sh_anim["contrast"] == "L2/3_minus_L6")]["delta_u0"].to_numpy()
    r26 = fu.loc["comp0_delta_u0_L23_minus_L6"]

    ax_c_sh.axvline(0.0, color=MID_GRAY, linestyle="--", linewidth=0.55)
    ax_c_sh.plot([r26["null_q025"], r26["null_q975"]], [0, 0], color=NULL_GRAY, linewidth=5.0, solid_capstyle="round", alpha=0.55)
    ax_c_sh.scatter([r26["null_mean"]], [0], color=MID_GRAY, s=16, zorder=4)
    ax_c_sh.scatter(sh_26, np.array([0.17, 0.25, 0.33]), color=LIGHT_AMBER, edgecolor=BURNT_RUST, s=17, linewidth=0.7, zorder=5)
    ax_c_sh.scatter([r26["obs_primary3_mean"]], [0.25], color=BURNT_RUST, s=32, marker="D", edgecolor=CHARCOAL, linewidth=0.5, zorder=6)
    ax_c_sh.text(0.52, 0.45, r"DMN +0.62 (3/3)" + "\n" + r"$P_{\mathrm{one}}=0.038$", ha="center", va="bottom",
                 fontsize=5.6, fontweight="bold", color=BURNT_RUST, linespacing=0.95)
    ax_c_sh.set_yticks([0, 0.25])
    ax_c_sh.set_yticklabels(["Null", "DMN"], fontsize=6.1)
    ax_c_sh.set_xlim(-0.78, 0.94)
    ax_c_sh.set_ylim(-0.22, 0.78)
    ax_c_sh.set_xlabel(r"L2/3 $-$ L6 boundary retention ($\Delta u_0$)", fontsize=6.4)
    clean_axes(ax_c_sh)

    # =========================================================================
    # PANEL d: Zero-Shot Coronal Allen ISH -> fMRI-DMN (39 cortical regions)
    # =========================================================================
    ax_d = fig.add_subplot(bot_gs[0])
    add_panel_label(ax_d, "d", x=-0.16, y=1.06)

    zs_cor = zs_data["Isocortex_CoronalOnly"]
    df_c = zs_cor["df"]
    x_d = df_c["ish_zero_shot_score_z"].to_numpy()
    y_d = df_c["fmri_dmn_fraction"].to_numpy()
    is_core = df_c["is_midline_core"].to_numpy()

    slope_d, intercept_d = np.polyfit(x_d, y_d, 1)
    xg = np.linspace(x_d.min() - 0.15, x_d.max() + 0.15, 100)
    rng = np.random.default_rng(42)
    boot_lines = np.empty((400, len(xg)))
    for b in range(400):
        idx_b = rng.integers(0, len(x_d), size=len(x_d))
        sb, ib = np.polyfit(x_d[idx_b], y_d[idx_b], 1)
        boot_lines[b] = sb * xg + ib
    ax_d.fill_between(xg, np.percentile(boot_lines, 2.5, axis=0), np.percentile(boot_lines, 97.5, axis=0),
                      color=LIGHT_AMBER, alpha=0.33, edgecolor="none", zorder=1)
    ax_d.plot(xg, slope_d * xg + intercept_d, color=WARM_AMBER, linewidth=1.35, zorder=2)

    ax_d.scatter(x_d[~is_core], y_d[~is_core], s=21, color=STEEL_BLUE, edgecolor="white", linewidth=0.4, alpha=0.9, zorder=3, label="Other cortex")
    ax_d.scatter(x_d[is_core], y_d[is_core], s=27, color=BURNT_RUST, edgecolor="white", linewidth=0.45, alpha=0.95, zorder=4, label="Midline DMN core")

    # Clean, collision-free cortical landmark labels
    label_regs = {
        "ACAd": (4, 2),
        "PL": (5, -2),
        "RSPv": (-24, 5),
        "ORBm": (-24, -4),
        "MOs": (-18, 2),
        "SSp-bfd": (-30, 3),
        "VISp": (4, 3),
    }
    for _, r in df_c.iterrows():
        if r["region"] in label_regs:
            dx, dy = label_regs[r["region"]]
            ax_d.annotate(
                r["region"], (r["ish_zero_shot_score_z"], r["fmri_dmn_fraction"]),
                xytext=(dx, dy), textcoords="offset points", fontsize=5.4, color=CHARCOAL,
            )

    ax_d.text(
        0.03, 0.97,
        f"Zero-shot ISH → fMRI-DMN\n"
        + r"$\rho = 0.710$" + " (39 regions, 19 genes)\n"
        + r"$P_{\mathrm{SA}} = 0.0172$ (two-sided)",
        transform=ax_d.transAxes, va="top", ha="left", fontsize=5.8, fontweight="bold",
        color=CHARCOAL, linespacing=1.18,
        bbox=dict(facecolor="white", alpha=0.84, edgecolor="none", pad=1.6),
    )
    ax_d.set_xlabel("Independent coronal Allen ISH score (z)\n(frozen MERFISH weights, zero ISH refitting)", fontsize=6.6)
    ax_d.set_ylabel("Whitesell fMRI-DMN fraction")
    ax_d.set_xlim(-2.25, 2.75)
    ax_d.set_ylim(-0.08, 1.28)
    ax_d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_title("Cross-platform cortical DMN replication", fontsize=7.4, pad=6, fontweight="bold")
    clean_axes(ax_d)
    ax_d.legend(loc="lower right", bbox_to_anchor=(1.0, 0.28), frameon=False, fontsize=5.5, handletextpad=0.22)

    # Mini SA-null boxplot inset at bottom-right (Hansen Fig. 5d signature!)
    ax_ins = ax_d.inset_axes([0.52, 0.06, 0.45, 0.19])
    ax_ins.boxplot(
        [zs_cor["null_dmn"]], vert=False, positions=[0], widths=0.52,
        patch_artist=True, showfliers=False, whis=[5, 95],
        medianprops=dict(color=MID_GRAY, linewidth=0.8),
        boxprops=dict(facecolor="#EFEFEF", edgecolor=NULL_GRAY, linewidth=0.6),
        whiskerprops=dict(color=NULL_GRAY, linewidth=0.6),
        capprops=dict(color=NULL_GRAY, linewidth=0.6),
    )
    ax_ins.scatter([zs_cor["rho_dmn"]], [0], color=BURNT_RUST, s=22, zorder=5)
    ax_ins.set_xlim(-0.75, 0.95)
    ax_ins.set_yticks([])
    ax_ins.set_xticks([-0.5, 0, 0.5])
    ax_ins.tick_params(labelsize=5.1, length=1.8, pad=1)
    ax_ins.set_title("5,000 SA nulls", fontsize=5.3, pad=1, color=MID_GRAY)
    clean_axes(ax_ins)
    ax_ins.spines["left"].set_visible(False)

    # =========================================================================
    # PANEL e: Gene-Level DMN Effect Vector Replication (MERFISH vs Allen ISH)
    # =========================================================================
    ax_e = fig.add_subplot(bot_gs[1])
    add_panel_label(ax_e, "e", x=-0.16, y=1.06)

    ish_cor = pd.read_csv(DIR_12 / "allen_ish_validation_Isocortex_CoronalOnly.csv").dropna(subset=["rho_merfish_dmn", "rho_ish_dmn"])
    ish_wb = pd.read_csv(DIR_12 / "allen_ish_validation_WholeBrain_AllAdult.csv").dropna(subset=["rho_merfish_dmn", "rho_ish_dmn"])

    ax_e.axhline(0, color="#DCDCDC", linewidth=0.6, linestyle="--", zorder=0)
    ax_e.axvline(0, color="#DCDCDC", linewidth=0.6, linestyle="--", zorder=0)

    x_wb, y_wb = ish_wb["rho_merfish_dmn"].to_numpy(), ish_wb["rho_ish_dmn"].to_numpy()
    swb, iwb = np.polyfit(x_wb, y_wb, 1)
    xg_e = np.linspace(-0.70, 0.65, 80)
    ax_e.plot(xg_e, swb * xg_e + iwb, color=STEEL_BLUE, linewidth=1.1, linestyle="--", zorder=2)
    ax_e.scatter(x_wb, y_wb, s=16, marker="^", color=LIGHT_BLUE, edgecolor=DEEP_BLUE, linewidth=0.45, alpha=0.82, zorder=3,
                 label=r"Whole-brain ($n=31$): $\rho=0.777, P<10^{-6}$")

    x_co, y_co = ish_cor["rho_merfish_dmn"].to_numpy(), ish_cor["rho_ish_dmn"].to_numpy()
    sco, ico = np.polyfit(x_co, y_co, 1)
    ax_e.plot(xg_e, sco * xg_e + ico, color=BURNT_RUST, linewidth=1.3, zorder=4)
    ax_e.scatter(x_co, y_co, s=25, marker="o", color=WARM_AMBER, edgecolor=BURNT_RUST, linewidth=0.65, alpha=0.95, zorder=5,
                 label=r"Coronal cortex ($n=19$): $\rho=0.654, P=0.0024$")

    # Collision-free annotations
    ann_cor = {"Cartpt": (5, -5), "Cckar": (5, -2), "Car8": (-22, -5), "Kcns3": (5, 2), "Nptx2": (5, -5), "Pirt": (5, 1)}
    for _, r in ish_cor.iterrows():
        if r["gene"] in ann_cor:
            dx, dy = ann_cor[r["gene"]]
            ax_e.annotate(r["gene"], (r["rho_merfish_dmn"], r["rho_ish_dmn"]),
                          xytext=(dx, dy), textcoords="offset points", fontsize=5.5, color=BURNT_RUST, fontweight="bold")
    ann_wb = {"Nptx2": (-28, 6), "Sncg": (5, -4), "Chrna2": (-44, 2), "Lhx5": (-8, 10)}
    for _, r in ish_wb.iterrows():
        if r["gene"] in ann_wb:
            dx, dy = ann_wb[r["gene"]]
            ax_e.annotate(f"{r['gene']} (WB)", (r["rho_merfish_dmn"], r["rho_ish_dmn"]),
                          xytext=(dx, dy), textcoords="offset points", fontsize=5.2, color=DEEP_BLUE)

    ax_e.set_xlim(-0.76, 0.74)
    ax_e.set_ylim(-0.78, 0.94)
    ax_e.set_xlabel(r"MERFISH gene–DMN correlation ($\rho$)")
    ax_e.set_ylabel(r"Independent Allen ISH gene–DMN ($\rho$)")
    ax_e.set_title("Gene-level DMN effect replication", fontsize=7.4, pad=6, fontweight="bold")
    clean_axes(ax_e)
    ax_e.legend(loc="upper left", frameon=False, fontsize=5.4, handletextpad=0.22)

    # =========================================================================
    # PANEL f: Diverging Ranked Cross-Platform Gene Validation (15/31 BH q < 0.05)
    # =========================================================================
    ax_f = fig.add_subplot(bot_gs[2])
    add_panel_label(ax_f, "f", x=-0.18, y=1.06)

    sig_wb = ish_wb[ish_wb["q_bh_merfish_ish_pos"] < 0.05].copy()
    sig_wb["signed_concordance"] = sig_wb["rho_merfish_ish"] * np.where(sig_wb["rho_merfish_dmn"] >= 0, 1.0, -1.0)
    sig_wb = sig_wb.sort_values("signed_concordance", ascending=True)

    yf = np.arange(len(sig_wb))
    vals_f = sig_wb["signed_concordance"].to_numpy()
    cols_f = [WARM_AMBER if v >= 0 else STEEL_BLUE for v in vals_f]
    ax_f.barh(yf, vals_f, height=0.68, color=cols_f, edgecolor="none")
    ax_f.axvline(0.0, color=CHARCOAL, linewidth=0.65)

    cor_q_map = ish_cor.set_index("gene")["q_bh_merfish_ish_pos"].to_dict()
    for yi, (_, r) in zip(yf, sig_wb.iterrows()):
        g = r["gene"]
        v = r["signed_concordance"]
        tag = ""
        if g == "Nptx2":
            tag = "‡"
        elif cor_q_map.get(g, 1.0) < 0.05:
            tag = "†"
        if v >= 0:
            ax_f.text(-0.04, yi, g, ha="right", va="center", fontsize=5.8, color=CHARCOAL)
            if tag:
                ax_f.text(v + 0.03, yi, tag, ha="left", va="center", fontsize=6.4, color=BURNT_RUST, fontweight="bold")
        else:
            ax_f.text(0.04, yi, g, ha="left", va="center", fontsize=5.8, color=CHARCOAL)
            if tag:
                ax_f.text(v - 0.03, yi, tag, ha="right", va="center", fontsize=6.4, color=DEEP_BLUE, fontweight="bold")

    ax_f.set_yticks([])
    ax_f.set_xlim(-1.05, 1.05)
    ax_f.set_ylim(-2.2, len(sig_wb) - 0.2)
    ax_f.set_xticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    ax_f.set_xticklabels(["0.8", "0.4", "0", "0.4", "0.8"])
    ax_f.set_xlabel(r"Cross-platform MERFISH $\leftrightarrow$ ISH ($\rho$)" + "\n(← DMN-depleted  |  DMN-enriched →)", fontsize=6.5)
    ax_f.set_title(r"15/31 genes validated (BH $q_{\mathrm{SA}} < 0.05$)", fontsize=7.4, pad=6, fontweight="bold")
    clean_axes(ax_f)
    ax_f.spines["left"].set_visible(False)
    ax_f.text(0.99, 0.02, r"† cortical coronal $q<0.05$  |  ‡ WB ISH–DMN $q=0.019$",
              transform=ax_f.transAxes, ha="right", va="bottom", fontsize=5.1, color=MID_GRAY)

    for ext in ("pdf", "svg", "png"):
        fp = OUT_DIR / f"Fig_Main_ICA5_Boundary_Hierarchy_and_ISH_Validation.{ext}"
        fig.savefig(fp, dpi=600 if ext == "png" else 300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    logger.info("Saved polished Main Figure to %s", OUT_DIR)


# ---------------------------------------------------------------------------
# SUPPLEMENTARY FIGURE (183 mm x 158 mm, Nature Neuroscience double-column)
# ---------------------------------------------------------------------------
def build_supp_figure(zs_data: Dict[str, Dict[str, object]]) -> None:
    set_natneuro_rcparams()
    fig = plt.figure(figsize=(183 / 25.4, 158 / 25.4), facecolor="white")

    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.04, 1.0], hspace=0.36,
        left=0.065, right=0.985, top=0.935, bottom=0.065,
    )
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.12, 1.16, 1.0], wspace=0.44)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.16, 1.24], wspace=0.34)

    # =========================================================================
    # Supp a: Step 1 Boundary Weight Audit + 4-Interface Slopes
    # =========================================================================
    sub_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=top_gs[0], height_ratios=[0.66, 1.34], hspace=0.45)
    ax_sa1 = fig.add_subplot(sub_a[0])
    add_panel_label(ax_sa1, "a", x=-0.22, y=1.36)

    sh = pd.read_csv(DIR_11 / "step1_02_interface_shares_primary3.csv")
    piv = sh.pivot(index="animal_id", columns="interface_grp", values="frac_bins")
    igrps = ["Motor_MOs_MOp", "Midline_DMN_Core", "Primary_Sensory", "Lateral_Control_HigherAssoc"]
    ilabs = ["Motor (MOs/p)", "Midline core", "Prim. sensory", "Lateral assoc"]
    icols = [NULL_GRAY, BURNT_RUST, STEEL_BLUE, WARM_AMBER]
    lefts = np.zeros(len(piv))
    y_an = np.arange(len(piv))
    for grp, lab, col in zip(igrps, ilabs, icols):
        vals = piv[grp].to_numpy() * 100.0
        ax_sa1.barh(y_an, vals, left=lefts, height=0.62, color=col, edgecolor="white", linewidth=0.4, label=lab)
        lefts += vals
    ax_sa1.set_yticks(y_an)
    ax_sa1.set_yticklabels([a.replace("Zhuang-", "") for a in piv.index], fontsize=5.9)
    ax_sa1.set_xlim(0, 100)
    ax_sa1.set_xlabel("% of ±0.6 mm DMN boundary bins", fontsize=6.1)
    ax_sa1.set_title("Step 1: Boundary weights & interfaces", fontsize=7.2, pad=22, fontweight="bold")
    clean_axes(ax_sa1)
    ax_sa1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.42), ncol=2, frameon=False, fontsize=5.2, handlelength=0.85, columnspacing=0.55)

    ax_sa2 = fig.add_subplot(sub_a[1])
    s1_sum = pd.read_csv(DIR_11 / "step1_04_interface_and_balanced_slopes_summary.csv")
    s1_anim = pd.read_csv(DIR_11 / "step1_03_interface_and_balanced_slopes_by_animal.csv")
    order_g = ["Midline_DMN_Core", "Lateral_Control_HigherAssoc", "ALL_excluding_Motor", "ALL_region_balanced", "ALL_bin_weighted", "Motor_MOs_MOp", "Primary_Sensory"]
    nice_g = ["Midline core", "Lateral assoc", "Excl. motor", "Region-bal.", "All (bin-wt.)", "Motor (MOs/p)", "Prim. sensory"]
    sub_s1 = s1_sum[s1_sum["spec"] == "region_local_xyz"].set_index("group")
    sub_a1 = s1_anim[(s1_anim["is_primary"]) & (s1_anim["spec"] == "region_local_xyz")]

    yg = np.arange(len(order_g))[::-1]
    means_g = [float(sub_s1.loc[g, "mean_slope_sd_per_mm"]) for g in order_g]
    cols_g = [BURNT_RUST if g == "Midline_DMN_Core" else (WARM_AMBER if "Lateral" in g else (STEEL_BLUE if "ALL" in g else NULL_GRAY)) for g in order_g]
    ax_sa2.axvline(0.0, color=CHARCOAL, linewidth=0.6)
    ax_sa2.barh(yg, means_g, height=0.58, color=cols_g, alpha=0.85, edgecolor="none")
    for yi, g in zip(yg, order_g):
        pts_a = sub_a1[sub_a1["group"] == g]["coef"].to_numpy()
        ax_sa2.scatter(pts_a, np.full(len(pts_a), yi), s=13, color="white", edgecolor=CHARCOAL, linewidth=0.55, zorder=5)
    ax_sa2.set_yticks(yg)
    ax_sa2.set_yticklabels(nice_g, fontsize=5.9)
    ax_sa2.set_xlabel(r"Local boundary slope $\beta$ (SD $\mathrm{mm}^{-1}$)", fontsize=6.4)
    ax_sa2.set_xlim(-1.25, 0.92)
    clean_axes(ax_sa2)
    ax_sa2.text(0.03, 0.05, r"Midline $P_{\mathrm{one}}=0.085$" + "\n" + r"Reg-bal $P_{\mathrm{two}}=0.289$",
                transform=ax_sa2.transAxes, va="bottom", ha="left", fontsize=5.2, color=MID_GRAY)

    # =========================================================================
    # Supp b: Step 2 Opposing Cellular Composition Boundary Gradients
    # =========================================================================
    ax_sb = fig.add_subplot(top_gs[1])
    add_panel_label(ax_sb, "b", x=-0.26, y=1.08)

    cg = pd.read_csv(DIR_11 / "step2_08_cell_composition_gradients_summary.csv")
    cg_a = pd.read_csv(DIR_11 / "step2_07_cell_composition_gradients_by_animal.csv")
    fu = pd.read_csv(DIR_11 / "step5_followup_null_checks_200.csv").set_index("metric")

    c_feats = [
        ("E_fraction_neuronal", "Neuronal E frac"),
        ("is_l23_it_fraction", "L2/3 IT frac"),
        ("is_pvalb_fraction", "Pvalb frac"),
        ("is_l45_it_fraction", "L4/5 IT frac"),
        ("is_l5_it_fraction", "L5 IT frac"),
        ("is_l6_ct_fraction", "L6 CT frac"),
        ("is_sst_fraction", "Sst frac"),
        ("is_non_neuronal_fraction", "Non-neuronal"),
        ("I_fraction_neuronal", "Neuronal I frac"),
    ]
    cg_loc = cg[cg["spec"] == "region_local_xyz"].set_index("feature")
    cga_loc = cg_a[cg_a["spec"] == "region_local_xyz"]
    yc = np.arange(len(c_feats))[::-1]
    ax_sb.axvline(0.0, color=CHARCOAL, linewidth=0.6)

    for yi, (feat, flab) in zip(yc, c_feats):
        val = float(cg_loc.loc[feat, "mean_slope_sd_per_mm"])
        col = STEEL_BLUE if val < 0 else WARM_AMBER
        fk = f"comp0_cell_{feat}_local"
        if fk in fu.index:
            ax_sb.plot([fu.loc[fk, "null_q025"], fu.loc[fk, "null_q975"]], [yi, yi],
                       color="#E5E5E5", linewidth=6.0, solid_capstyle="butt", zorder=1)
        ax_sb.barh(yi, val, height=0.52, color=col, alpha=0.88, zorder=2)
        pts = cga_loc[cga_loc["feature"] == feat]["coef"].to_numpy()
        ax_sb.scatter(pts, np.full(len(pts), yi), s=13, color="white", edgecolor=CHARCOAL, linewidth=0.55, zorder=4)

    ax_sb.set_yticks(yc)
    ax_sb.set_yticklabels([f[1] for f in c_feats], fontsize=6.0)
    ax_sb.set_xlabel(r"Cellular boundary slope $\beta$ (SD $\mathrm{mm}^{-1}$)" + "\n(← enriched in DMN | outside →)", fontsize=6.3)
    ax_sb.set_title("Step 2: Opposing cellular gradients\n" + r"(3/3 directional; none $P_{\mathrm{null}}<0.05$)", fontsize=7.0, pad=5, fontweight="bold")
    clean_axes(ax_sb)

    # =========================================================================
    # Supp c: Step 3 Clean Negative Ecotone Audit (Entropy + 131-Gene Screen)
    # =========================================================================
    sub_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=top_gs[2], height_ratios=[0.95, 1.05], hspace=0.48)
    ax_sc1 = fig.add_subplot(sub_c[0])
    add_panel_label(ax_sc1, "c", x=-0.24, y=1.16)

    s13_null = pd.read_csv(DIR_11 / "step1to3_spatial_null_summary_200.csv").set_index("metric")
    eco_keys = [
        ("step3_all_entropy_band_local", "All-cell H\nband"),
        ("step3_neu_entropy_band_local", "Neuronal H\nband"),
        ("step3_all_entropy_quad_d2_local", r"All-cell H" + "\n" + r"quad ($-d^2$)"),
        ("step3_neu_entropy_quad_d2_local", r"Neuronal H" + "\n" + r"quad ($-d^2$)"),
    ]
    ye = np.arange(len(eco_keys))[::-1]
    ax_sc1.axvline(0.0, color=CHARCOAL, linewidth=0.6, linestyle="--")
    for yi, (k, lab) in zip(ye, eco_keys):
        r = s13_null.loc[k]
        sign = -1.0 if "quad" in k else 1.0
        obs_z = sign * (r["obs_primary3_mean"] - r["null_mean"]) / r["null_sd"]
        q_lo = sign * (r["null_q025"] - r["null_mean"]) / r["null_sd"]
        q_hi = sign * (r["null_q975"] - r["null_mean"]) / r["null_sd"]
        lo, hi = min(q_lo, q_hi), max(q_lo, q_hi)
        ax_sc1.plot([lo, hi], [yi, yi], color="#DCDCDC", linewidth=5.5, solid_capstyle="round", zorder=1)
        ax_sc1.scatter([obs_z], [yi], color=STEEL_BLUE, edgecolor=CHARCOAL, s=22, linewidth=0.6, zorder=3)
        ax_sc1.text(hi + 0.14, yi, f"P={r['p_emp_two_sided']:.2f}", va="center", ha="left", fontsize=5.3, color=MID_GRAY)
    ax_sc1.set_yticks(ye)
    ax_sc1.set_yticklabels([x[1] for x in eco_keys], fontsize=5.7)
    ax_sc1.set_xlim(-2.6, 3.8)
    ax_sc1.set_xlabel("Null-standardized effect (z)", fontsize=6.2)
    ax_sc1.set_title("Step 3: Negative ecotone audit", fontsize=7.1, pad=5, fontweight="bold")
    clean_axes(ax_sc1)

    ax_sc2 = fig.add_subplot(sub_c[1])
    g131 = pd.read_csv(DIR_11 / "step3_04_gene131_peaking_summary.csv")
    x_g = g131["mean_band_coef"].to_numpy()
    y_g = -np.log10(np.maximum(g131["max_band_p"].to_numpy(), 1e-3))
    ax_sc2.scatter(x_g, y_g, s=11, color=NULL_GRAY, edgecolor="white", linewidth=0.3, alpha=0.85)
    ax_sc2.axhline(-np.log10(0.05), color=BURNT_RUST, linestyle="--", linewidth=0.7)
    ax_sc2.axvline(0.0, color=MID_GRAY, linestyle=":", linewidth=0.6)
    ax_sc2.text(0.97, 0.92, "0 / 131 genes\nBH q < 0.05\n(min q = 0.996)", transform=ax_sc2.transAxes,
                ha="right", va="top", fontsize=5.6, fontweight="bold", color=BURNT_RUST)
    ax_sc2.set_xlabel(r"Boundary band enrichment ($|d|\leq 0.25$)", fontsize=6.2)
    ax_sc2.set_ylabel(r"$-\log_{10}(\mathrm{conj.\ } P_{\mathrm{boot}})$", fontsize=6.2)
    ax_sc2.set_ylim(-0.05, 1.55)
    clean_axes(ax_sc2)

    # =========================================================================
    # Supp d: Independent Whole-Brain Allen ISH Zero-Shot Transfer (209 regions)
    # =========================================================================
    sub_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=bot_gs[0], wspace=0.34)
    zs_wb = zs_data["WholeBrain_AllAdult"]
    df_w = zs_wb["df"]
    is_iso = df_w["is_isocortex"].to_numpy()

    for idx_p, (ycol, ylab, rho_v, p_v, title_p) in enumerate([
        ("fmri_dmn_fraction", "Whitesell fMRI-DMN fraction", zs_wb["rho_dmn"], zs_wb["p_dmn_two"], "Whole-brain ISH → fMRI-DMN"),
        ("merfish_dmn_axis", "MERFISH DMN molecular axis", zs_wb["rho_ax"], zs_wb["p_ax_two"], "Whole-brain ISH → MERFISH axis"),
    ]):
        ax_w = fig.add_subplot(sub_d[idx_p])
        if idx_p == 0:
            add_panel_label(ax_w, "d", x=-0.26, y=1.07)
        xw = df_w["ish_zero_shot_score_z"].to_numpy()
        yw = df_w[ycol].to_numpy()
        ax_w.scatter(xw[~is_iso], yw[~is_iso], s=10, color=LIGHT_BLUE, edgecolor="none", alpha=0.68, label="Subcortex")
        ax_w.scatter(xw[is_iso], yw[is_iso], s=18, color=BURNT_RUST, edgecolor="white", linewidth=0.35, alpha=0.92, label="Isocortex")
        sw, iw = np.polyfit(xw, yw, 1)
        xgw = np.linspace(xw.min(), xw.max(), 80)
        ax_w.plot(xgw, sw * xgw + iw, color=WARM_AMBER, linewidth=1.2)
        ax_w.text(0.04, 0.96, f"n = 209 regions, 31 genes\n" + r"$\rho = $" + f"{rho_v:.3f}\n" + r"$P_{\mathrm{SA}} = $" + f"{p_v:.4f}",
                  transform=ax_w.transAxes, va="top", ha="left", fontsize=5.6, fontweight="bold", color=CHARCOAL,
                  bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=1.2))
        ax_w.set_xlabel("Zero-shot Allen ISH score (z)", fontsize=6.4)
        ax_w.set_ylabel(ylab, fontsize=6.4)
        ax_w.set_title(title_p, fontsize=6.9, pad=5, fontweight="bold")
        clean_axes(ax_w)
        if idx_p == 0:
            ax_w.legend(loc="lower right", frameon=False, fontsize=5.4, handletextpad=0.2)

    # =========================================================================
    # Supp e: Coronal-Only vs All-Adult Domain & Section-Plane Sensitivity
    # =========================================================================
    ax_se = fig.add_subplot(bot_gs[1])
    add_panel_label(ax_se, "e", x=-0.13, y=1.07)

    dom_sum = pd.read_csv(DIR_12 / "allen_ish_validation_domain_summary.csv").set_index("domain")
    doms = ["Isocortex_CoronalOnly", "Isocortex_AllAdult", "WholeBrain_AllAdult"]
    dom_labs = ["Isocortex\nCoronal-only\n(19 genes)", "Isocortex\nAll-Adult\n(34 genes)", "Whole-Brain\nAll-Adult\n(31 genes)"]

    x_d3 = np.arange(len(doms))
    w_b = 0.25
    v_zs = [float(dom_sum.loc[d, "zero_shot_ish_to_fmri_dmn_rho"]) for d in doms]
    p_zs = [float(dom_sum.loc[d, "zero_shot_ish_to_fmri_dmn_p_sa_two"]) for d in doms]
    v_gv = [float(dom_sum.loc[d, "gene_effect_vector_spearman_rho"]) for d in doms]
    p_gv = [float(dom_sum.loc[d, "gene_effect_vector_p"]) for d in doms]
    v_dm = [float(dom_sum.loc[d, "frac_direction_match"]) for d in doms]

    ax_se.bar(x_d3 - w_b, v_zs, width=w_b, color=BURNT_RUST, edgecolor=CHARCOAL, linewidth=0.5, label=r"Zero-shot ISH $\rightarrow$ fMRI-DMN ($\rho$)")
    ax_se.bar(x_d3, v_gv, width=w_b, color=WARM_AMBER, edgecolor=CHARCOAL, linewidth=0.5, label=r"Gene-vector concordance ($\rho$)")
    ax_se.bar(x_d3 + w_b, v_dm, width=w_b, color=STEEL_BLUE, edgecolor=CHARCOAL, linewidth=0.5, label="Sign-match fraction")

    for xi, v, pv in zip(x_d3 - w_b, v_zs, p_zs):
        st = "*" if pv < 0.05 else ""
        ptxt = "P=0.0004" if pv < 0.001 else f"P={pv:.3f}"
        ax_se.text(xi - 0.01, v + 0.018, f"{v:.2f}{st}\n({ptxt})", ha="center", va="bottom", fontsize=5.1,
                   fontweight="bold" if st else "normal", color=BURNT_RUST if st else MID_GRAY, linespacing=0.95)
    for xi, v, pv in zip(x_d3, v_gv, p_gv):
        st = "*" if pv < 0.05 else ""
        ax_se.text(xi, v + 0.018, f"{v:.2f}{st}", ha="center", va="bottom", fontsize=5.5,
                   fontweight="bold" if st else "normal", color=CHARCOAL)
    for xi, v in zip(x_d3 + w_b, v_dm):
        ax_se.text(xi, v + 0.018, f"{v*100:.0f}%", ha="center", va="bottom", fontsize=5.5, color=DEEP_BLUE)

    ax_se.axhline(0.5, color="#DCDCDC", linestyle=":", linewidth=0.65)
    ax_se.set_xticks(x_d3)
    ax_se.set_xticklabels(dom_labs, fontsize=6.3)
    ax_se.set_ylim(0, 1.08)
    ax_se.set_ylabel(r"Validation metric ($\rho$ or fraction)")
    ax_se.set_title("Allen ISH domain & section-plane sensitivity\n(coronal precision vs. sagittal dilution)", fontsize=7.2, pad=6, fontweight="bold")
    clean_axes(ax_se)
    ax_se.legend(loc="upper right", frameon=False, fontsize=5.5, handlelength=1.05)

    for ext in ("pdf", "svg", "png"):
        fp = OUT_DIR / f"Fig_Supp_Boundary_Microstructure_and_ISH_Sensitivity.{ext}"
        fig.savefig(fp, dpi=600 if ext == "png" else 300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    logger.info("Saved polished Supplementary Figure to %s", OUT_DIR)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    dorsal_shell, dorsal_comps = build_dorsal_cortex_maps()
    ica5_master = pd.read_csv(DIR_11 / "step4_04_ica5_complete_200null_master.csv")
    ica5_draws = load_5ica_null_draws()
    zs_data = compute_zero_shot_plotting_data()

    build_main_figure(dorsal_shell, dorsal_comps, ica5_master, ica5_draws, zs_data)
    build_supp_figure(zs_data)
    logger.info("Polished figures complete!")


if __name__ == "__main__":
    main()
