#!/usr/bin/env python3
"""
Strict Journal Publication Figure Suite (Nature Neuroscience / Hansen et al. 2022 Style)
========================================================================================
Publication-format artwork:
  - ZERO in-figure titles, ZERO explanatory prose callouts, ZERO embedded tables.
  - All figure titles, statistical values, P/q values, and symbol definitions live in the
    standalone `Figure_Legends_Publication_ZH_EN.md` document (and `Table1_Evidence_and_Guardrails_Summary`).
  - Exports editable vector PDF (fonttype=42), SVG, 600 DPI LZW TIFF, and 600 DPI PNG.

Outputs:
  dmn_next_priority_analyses_outputs/P0_publication/14_unified_dmn_boundary_validation_synthesis/figures/
    - Fig1_Macroscopic_Scaffold_CrossAnimal_and_ICA5_Prediction.{pdf,svg,tif,png}
    - Fig2_Real_3D_Boundary_Dissection_and_Spatial_Null.{pdf,svg,tif,png}
    - Fig3_ICA5_Boundary_Hierarchy_and_Laminar_Microstructure.{pdf,svg,tif,png}
    - Fig4_Allen_ISH_Independent_CrossPlatform_Validation.{pdf,svg,tif,png}
    - Fig5_Connectome_Topology_and_Wiring_Limits.{pdf,svg,tif,png}
    - FigS1_Boundary_Microstructure_and_Sensitivity_Audit.{pdf,svg,tif,png}
    - FigS2_Complete_35Gene_Allen_ISH_and_Animal_Coverage_Audit.{pdf,svg,tif,png}
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import pandas as pd
import nibabel as nib
from PIL import Image
from scipy import ndimage as ndi
from scipy.ndimage import zoom
from scipy.spatial import cKDTree
from skimage.measure import find_contours, marching_cubes
import vedo
from vedo import Light, Line, Mesh, Plotter

import draw_dmn_brain_slices_nature as slice_src
import plot_ica5_hierarchy_and_ish_validation_natneuro as ref_plot

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("pub_natneuro")

BASE_DIR = Path(__file__).resolve().parent
P0_DIR = BASE_DIR / "dmn_next_priority_analyses_outputs/P0_publication"
REINT_DIR = BASE_DIR / "dmn_old_resource_reintegration_outputs"
GSP_DIR = BASE_DIR / "dmn_data_mining_v3_outputs/04_graph_signal_processing"

DIR_01 = P0_DIR / "01_effective_sample_audit"
DIR_04 = P0_DIR / "04_subtype_module_stability"
DIR_06 = P0_DIR / "06_animal_resolved_validation"
DIR_07 = P0_DIR / "07_boundary_pair_and_gradient_test_gene_columns_only"
DIR_08 = P0_DIR / "08_centroid_edt_and_spatial_null_cached"
DIR_10 = P0_DIR / "10_native_atlas_studio_slices"
DIR_11 = P0_DIR / "11_boundary_microstructure_deconstruction"
DIR_12 = P0_DIR / "12_allen_ish_independent_validation_35genes"
DIR_15 = P0_DIR / "15_route1_5ica_ish_and_sc_validation"
PLANB_DIR = DIR_15 / "planB_5ica_tables"
WB_DIR = BASE_DIR / "whole_brain_neuroscience_questions_v2_outputs"
NT_JOINT_DIR = BASE_DIR / "mouse_fmri_network_nt_joint_outputs/14_current_results_package/tables"

OUT_ROOT = P0_DIR / "14_unified_dmn_boundary_validation_synthesis"
FIG_DIR = OUT_ROOT / "figures"

# Exact Hansen et al. (Nature Neuroscience 2022) palette tokens
STEEL_BLUE = ref_plot.STEEL_BLUE      # "#4E89B8"
LIGHT_BLUE = ref_plot.LIGHT_BLUE      # "#9EC4E2"
DEEP_BLUE = ref_plot.DEEP_BLUE        # "#2B5C8F"
WARM_AMBER = ref_plot.WARM_AMBER      # "#E39744"
LIGHT_AMBER = ref_plot.LIGHT_AMBER    # "#F4C98E"
BURNT_RUST = ref_plot.BURNT_RUST      # "#C7512C"
NULL_GRAY = ref_plot.NULL_GRAY        # "#A6A6A6"
CHARCOAL = ref_plot.CHARCOAL          # "#222222"
MID_GRAY = ref_plot.MID_GRAY          # "#5C5C5C"

CMAP_WARM = ref_plot.CMAP_HANSEN_WARM
CMAP_DIV = LinearSegmentedColormap.from_list(
    "hansen_div",
    ["#2B5C8F", "#6CA1CC", "#F7F7F7", "#E9A55C", "#C7512C"],
)
CMAP_BLUES = LinearSegmentedColormap.from_list(
    "hansen_blues",
    ["#F6F9FC", "#C9DFEE", "#7BB0D4", "#3C78A8", "#1F4873"],
)

COMP_ORDER = ref_plot.COMP_ORDER
COMP_SHORT_A = ref_plot.COMP_SHORT_A
COMP_SHORT_B = ref_plot.COMP_SHORT_B


def set_style() -> None:
    ref_plot.set_natneuro_rcparams()


def clean_axes(ax: plt.Axes) -> None:
    ref_plot.clean_axes(ax)


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.16, y: float = 1.04) -> None:
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=CHARCOAL,
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        fp = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(fp, dpi=600 if ext == "png" else 300, bbox_inches="tight", pad_inches=0.05)
    # Save publication 600 DPI LZW TIFF from the 600 DPI PNG
    png_path = FIG_DIR / f"{stem}.png"
    tif_path = FIG_DIR / f"{stem}.tif"
    with Image.open(png_path) as im:
        im.convert("RGB").save(tif_path, compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    logger.info("Saved %s.{pdf,svg,tif,png}", stem)


# =============================================================================
# FIGURE 1: Symmetric 5-ICA Macroscopic Architecture, Reproducibility & Oaxaca
# =============================================================================
def build_fig1(dorsal_shell: np.ndarray, dorsal_comps: Dict[str, np.ndarray]) -> None:
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 140 / 25.4), facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.02, 1.04], hspace=0.42,
        left=0.068, right=0.975, top=0.955, bottom=0.075,
    )
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.12, 1.08], wspace=0.34)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.06, 1.02, 1.18], wspace=0.44)

    ica_ord = ["comp_1", "comp_2", "comp_3", "comp_4", "comp_0"]
    ica_short = ["IC1", "IC2", "IC3", "IC4", "IC0"]
    ica_labs = ["IC1 (SSp)", "IC2 (MO)", "IC3 (VIS)", "IC4 (Mix)", "IC0 (DMN)"]
    net_cols = [DEEP_BLUE, BURNT_RUST, WARM_AMBER, LIGHT_BLUE, "#6A7682"]

    macro_df = pd.read_csv(PLANB_DIR / "planB_fig1_5ica_macro_summary.csv").set_index("component")
    loao_df = pd.read_csv(PLANB_DIR / "planB_fig1_5ica_loao_auc.csv")
    oax_df = pd.read_csv(PLANB_DIR / "planB_fig1_5ica_oaxaca_summary.csv")

    # Panel a: 5-ICA 200-um Parcellation-Free Voxel Dorsal Fields + Out-of-Spatial-Block Macro Alignment (n = 296 regions)
    sub_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=top_gs[0], height_ratios=[0.42, 1.0], hspace=0.10)
    thumbs_a = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=sub_a[0], wspace=0.06)
    vox_npz_path = DIR_15 / "voxel200_parcellation_free/voxel200_dorsal_maps.npz"
    if vox_npz_path.exists():
        vdata = np.load(vox_npz_path)
        iso200_d = vdata["dorsal_iso_200"].astype(bool)
        iso100_d = vdata["iso100_dorsal"].astype(bool)
        ys_v, xs_v = np.where(iso100_d)
        vr0, vr1 = max(0, int(ys_v.min()) - 3), min(iso100_d.shape[0], int(ys_v.max()) + 4)
        vc0, vc1 = max(0, int(xs_v.min()) - 3), min(iso100_d.shape[1], int(xs_v.max()) + 4)
        sh_crop = iso100_d[vr0:vr1, vc0:vc1]
        for i, cid in enumerate(ica_ord):
            ax_t = fig.add_subplot(thumbs_a[0, i])
            g2 = vdata[f"field_{cid}"]
            vm = np.isfinite(g2) & iso200_d
            n2 = ndi.zoom(np.where(vm, g2, 0.0), 2, order=1)
            d2 = ndi.zoom(vm.astype(np.float64), 2, order=1)
            hi = np.where((d2 > 0.35) & iso100_d, n2 / np.maximum(d2, 1e-6), np.nan)[vr0:vr1, vc0:vc1]
            bg = np.ones((sh_crop.shape[0], sh_crop.shape[1], 3), dtype=np.float64)
            bg[sh_crop] = [0.90, 0.90, 0.91]
            rgba = CMAP_DIV(np.clip((np.nan_to_num(hi, 0.0) + 1.8) / 3.6, 0.0, 1.0))
            vis = np.isfinite(hi)
            rgb = bg.copy()
            rgb[vis] = rgba[vis, :3]
            ax_t.imshow(rgb, origin="upper", interpolation="bilinear")
            for path in find_contours(sh_crop.astype(float), 0.5):
                ax_t.plot(path[:, 1], path[:, 0], color="#6E7680", lw=0.45, zorder=3)
            cmask = (vdata[f"mask_{cid}"][vr0:vr1, vc0:vc1] > 0.15) & sh_crop
            csoft = ndi.gaussian_filter(cmask.astype(np.float64), sigma=1.0)
            for path in find_contours(csoft, 0.45):
                ax_t.plot(path[:, 1], path[:, 0], color="#15191F", lw=0.72, ls=(0, (2.2, 1.3)), dash_capstyle="round", zorder=4)
            ax_t.set_aspect("equal")
            ax_t.axis("off")
            if i == 0:
                add_panel_label(ax_t, "a", x=-0.52, y=0.92)
    else:
        for i, (cid, col_c) in enumerate(zip(ica_ord, net_cols)):
            ax_t = fig.add_subplot(thumbs_a[0, i])
            ref_plot.draw_dorsal_thumb(ax_t, dorsal_shell, dorsal_comps[cid], accent_color=col_c)
            if i == 0:
                add_panel_label(ax_t, "a", x=-0.52, y=0.92)

    ax_a = fig.add_subplot(sub_a[1])
    xa = np.arange(len(ica_ord))
    rhos_a = [float(macro_df.loc[c, "macro_oof_rho"]) for c in ica_ord]
    pmor_a = [float(macro_df.loc[c, "macro_p_moran"]) for c in ica_ord]
    ax_a.bar(xa, rhos_a, width=0.56, color=net_cols, edgecolor=CHARCOAL, linewidth=0.45)
    for xi, rv, pm in zip(xa, rhos_a, pmor_a):
        st = "**" if pm < 0.01 else ("*" if pm < 0.05 else "")
        ax_a.text(xi, rv + 0.016, f"{rv:.2f}{st}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=CHARCOAL)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(ica_labs, fontsize=5.6)
    ax_a.set_ylim(0, 0.72)
    ax_a.set_ylabel(r"OOF alignment ($\rho$)")
    clean_axes(ax_a)

    # Panel b: 5-ICA Four-Animal Regional Reproducibility (n = 125 shared regions)
    ax_b = fig.add_subplot(top_gs[1])
    add_panel_label(ax_b, "b", x=-0.18, y=1.04)

    xb = np.arange(len(ica_ord))
    w_b = 0.34
    icc4 = [float(macro_df.loc[c, "icc_4animal"]) for c in ica_ord]
    p3_r = [float(macro_df.loc[c, "median_rho_primary3"]) for c in ica_ord]
    a4_r = [float(macro_df.loc[c, "median_rho_abca4"]) for c in ica_ord]

    ax_b.bar(xb - w_b / 2, icc4, width=w_b, color=DEEP_BLUE, edgecolor=CHARCOAL, linewidth=0.45, label="4-donor ICC(3,1)")
    ax_b.bar(xb + w_b / 2, p3_r, width=w_b, color=WARM_AMBER, edgecolor=CHARCOAL, linewidth=0.45, label=r"Primary-3 med. $\rho$")
    ax_b.plot(xb, a4_r, color=BURNT_RUST, marker="D", markersize=4.0, linewidth=1.0, linestyle="--", zorder=5, label=r"ABCA-4 med. $\rho$")

    for xi, v1, v2 in zip(xb, icc4, p3_r):
        ax_b.text(xi - w_b / 2, v1 + 0.014, f"{v1:.2f}", ha="center", va="bottom", fontsize=5.0, color=DEEP_BLUE, fontweight="bold")
        ax_b.text(xi + w_b / 2, v2 + 0.014, f"{v2:.2f}", ha="center", va="bottom", fontsize=5.0, color=CHARCOAL)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(ica_short, fontsize=6.0)
    ax_b.set_ylim(0.35, 1.12)
    ax_b.set_ylabel("Cross-donor consistency")
    clean_axes(ax_b)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, 1.03), ncol=3, frameon=False, fontsize=4.8, columnspacing=0.65, handlelength=0.95, handletextpad=0.25)

    # Panel c: 5-ICA Strict Cortex-Only LOAO Classification (Coord vs Coord + Mol ROC-AUC)
    ax_c = fig.add_subplot(bot_gs[0])
    add_panel_label(ax_c, "c", x=-0.22, y=1.03)

    xc = np.arange(len(ica_ord))
    c_lo = [float(macro_df.loc[c, "loao_coord_auc_mean"]) for c in ica_ord]
    c_hi = [float(macro_df.loc[c, "loao_comb_auc_mean"]) for c in ica_ord]
    for xi, cid, y0, y1, col_c in zip(xc, ica_ord, c_lo, c_hi, net_cols):
        ax_c.plot([xi - 0.16, xi + 0.16], [y0, y1], color=col_c, linewidth=1.35, zorder=3)
        sub_l = loao_df[loao_df["component"] == cid]
        ax_c.scatter(np.full(len(sub_l), xi - 0.16), sub_l["coord_roc_auc"], s=10, color="#E0E0E0", edgecolor=MID_GRAY, linewidth=0.4, zorder=4)
        ax_c.scatter(np.full(len(sub_l), xi + 0.16), sub_l["comb_roc_auc"], s=11, color="white", edgecolor=col_c, linewidth=0.55, zorder=4)
        ax_c.scatter([xi - 0.16], [y0], s=26, color=NULL_GRAY, edgecolor=CHARCOAL, linewidth=0.5, zorder=5, label="Coord" if xi == 0 else None)
        ax_c.scatter([xi + 0.16], [y1], s=30, color=col_c, edgecolor=CHARCOAL, linewidth=0.5, zorder=6, label="Coord + Mol" if xi == 0 else None)
        top_pt = max(float(sub_l["comb_roc_auc"].max()), float(sub_l["coord_roc_auc"].max()), y1)
        ax_c.text(xi + 0.04, top_pt + 0.008, f"+{(y1 - y0):.2f}", ha="center", va="bottom", fontsize=5.0, color=CHARCOAL)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(ica_short, fontsize=6.0)
    ax_c.set_xlim(-0.55, 4.55)
    ax_c.set_ylim(0.84, 1.045)
    ax_c.set_yticks([0.85, 0.90, 0.95, 1.00])
    ax_c.set_ylabel("LOAO ROC-AUC")
    clean_axes(ax_c)
    ax_c.legend(loc="lower left", frameon=False, fontsize=5.1, handletextpad=0.25)

    # Panel d: 5-ICA Competitive Cross-Animal Regression Prediction (R^2 + Molecular Increment)
    ax_d = fig.add_subplot(bot_gs[1])
    add_panel_label(ax_d, "d", x=-0.24, y=1.03)

    ica_perf = pd.read_csv(REINT_DIR / "09_nature_figures/source_data/Figure2_ICA_model_performance.csv")
    r2_coord = [float(ica_perf[(ica_perf["component"] == c) & (ica_perf["model"] == "coordinate_only")]["mean_r2"].iloc[0]) for c in ica_ord]
    r2_comb = [float(ica_perf[(ica_perf["component"] == c) & (ica_perf["model"] == "combined")]["mean_r2"].iloc[0]) for c in ica_ord]
    dr2 = [b - a for a, b in zip(r2_coord, r2_comb)]
    q_perm = [float(ica_perf[(ica_perf["component"] == c) & (ica_perf["model"] == "combined")]["permutation_q"].iloc[0]) for c in ica_ord]

    yd = np.arange(len(ica_ord))[::-1]
    ax_d.barh(yd, r2_coord, height=0.56, color="#DCDCDC", edgecolor=CHARCOAL, linewidth=0.45, label="Coordinates")
    ax_d.barh(yd, dr2, left=r2_coord, height=0.56, color=net_cols, edgecolor=CHARCOAL, linewidth=0.45, label=r"$+\,\Delta R^2$ molecular")

    for yi, c, tot, g, qv in zip(yd, ica_ord, r2_comb, dr2, q_perm):
        star = "*" if qv < 0.05 else ""
        ax_d.text(tot + 0.015, yi, f"+{g:.2f}{star}", va="center", ha="left", fontsize=5.6,
                  fontweight="bold" if g >= 0.25 else "normal", color=CHARCOAL)

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(ica_short, fontsize=6.0)
    ax_d.set_xlim(0, 0.88)
    ax_d.set_ylim(-0.60, 4.95)
    ax_d.set_xlabel(r"Cross-animal $R^2$")
    clean_axes(ax_d)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.52, 1.04), ncol=2, frameon=False, fontsize=4.8, columnspacing=0.6, handlelength=0.85, handletextpad=0.25)

    # Panel e: 5-ICA x 8 Cell-Family Oaxaca Total Contribution Heatmap (Composition + Within-Family Expr.)
    ax_e = fig.add_subplot(bot_gs[2])
    add_panel_label(ax_e, "e", x=-0.30, y=1.03)

    fams_e = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "glia/vascular"]
    fam_labs_e = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "Glia/vasc"]
    mat_e = np.zeros((len(fams_e), len(ica_ord)), dtype=np.float64)
    for i, f in enumerate(fams_e):
        for j, cid in enumerate(ica_ord):
            sub_o = oax_df[(oax_df["component"] == cid) & (oax_df["cell_family"] == f)]
            if len(sub_o):
                mat_e[i, j] = float(sub_o["tot_mean"].iloc[0])

    im_e = ax_e.imshow(mat_e, cmap=CMAP_WARM, vmin=0.0, vmax=0.80, aspect="auto")
    for i in range(len(fams_e)):
        for j in range(len(ica_ord)):
            v = mat_e[i, j]
            tc = "white" if v > 0.48 else CHARCOAL
            ax_e.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.0,
                      fontweight="bold" if v >= 0.28 else "normal", color=tc)
    ax_e.set_yticks(range(len(fams_e)))
    ax_e.set_yticklabels(fam_labs_e, fontsize=5.7)
    ax_e.set_xticks(range(len(ica_ord)))
    ax_e.set_xticklabels(ica_short, fontsize=5.8)
    for sp in ax_e.spines.values():
        sp.set_visible(False)
    ax_e.tick_params(length=0)
    div_e = make_axes_locatable(ax_e)
    cax_e = div_e.append_axes("right", size="6.0%", pad=0.05)
    cb_e = fig.colorbar(im_e, cax=cax_e)
    cb_e.set_label("Oaxaca contrib. (SD)", fontsize=5.5, labelpad=2)
    cb_e.ax.tick_params(labelsize=5.0, length=1.8)
    cb_e.outline.set_linewidth(0.5)

    save_figure(fig, "Fig1_Macroscopic_Scaffold_CrossAnimal_and_ICA5_Prediction")


# =============================================================================
# FIGURE 2: Real 3D Single-Cell Boundary Dissection Across the 5-ICA Hierarchy
# =============================================================================
def _load_single_cell_slice_data() -> Dict[str, object]:
    m = json.loads((DIR_10 / "layers/manifest.json").read_text("utf-8"))
    tpl50 = nib.load(str(Path(m["template"]))).get_fdata().astype(np.float64)  # (264, 160, 228) at 50 um
    ccf_dir = next(p for p in slice_src.DEFAULT_CCF_DIR_CANDIDATES if p.exists())
    mask_dir = next(p for p in slice_src.DEFAULT_MASK_DIR_CANDIDATES if p.exists())
    ann100 = slice_src.read_nrrd_fortran(ccf_dir / "annotation_100.nrrd")
    iso_ids = slice_src.cortex_labels(BASE_DIR / "BRAIN_P_release/data/allen_structure_tree.json")
    iso100 = np.isin(ann100, list(iso_ids))
    slice_comps = [("comp_2", 2), ("comp_3", 3), ("comp_0", 0)]
    masks = {
        k: slice_src.read_nrrd_fortran(slice_src.locate_comp_nrrd(mask_dir, i)) > 0
        for k, i in slice_comps
    }
    sdfs = {k: slice_src.compute_sdf(v) for k, v in masks.items()}

    # Primary-3 cortical 131-pure-gene LOAO field (all 3 primary animals)
    df_bins = slice_src.load_animals_and_compute_loao(
        BASE_DIR / slice_src.DEFAULT_PSEUDOBULK_REL,
        BASE_DIR / slice_src.DEFAULT_CELL_INDEX_REL,
        BASE_DIR / slice_src.DEFAULT_WHITELIST_REL,
        sdfs,
    )
    df_bins = df_bins[df_bins["is_eligible_cortical"] & df_bins["animal_id"].isin(slice_src.PRIMARY_ANIMALS)].copy()
    bin_xyz = df_bins[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    tree = cKDTree(bin_xyz)
    bin_scores = {
        k: df_bins[f"loao_std_{k}"].to_numpy(dtype=np.float64)
        for k, _ in slice_comps
    }

    # Single-cell MERFISH positions from pure-coronal primary donors (ABCA-1 & ABCA-2) -> zero sagittal stripes
    cdir = BASE_DIR / slice_src.DEFAULT_CELL_INDEX_REL
    aps = [2.6, 4.4, 7.2, 8.8]
    slab_half = 0.12
    cells_by_ap: Dict[float, List[np.ndarray]] = {ap: [] for ap in aps}
    for anim in ("Zhuang-ABCA-1", "Zhuang-ABCA-2"):
        cdf = pd.read_parquet(cdir / f"{anim}_cell_index.parquet", columns=["x", "y", "z", "division"])
        cdf = cdf[(cdf["division"] == "Isocortex") & (cdf["z"] <= 5.70)]
        for ap in aps:
            sub = cdf[(cdf["x"] >= ap - slab_half) & (cdf["x"] <= ap + slab_half)][["x", "y", "z"]]
            if len(sub):
                cells_by_ap[ap].append(sub.to_numpy(dtype=np.float64))

    rng = np.random.default_rng(42)
    cell_panels: Dict[float, Dict[str, np.ndarray]] = {}
    sigma_k = 0.17
    for ap in aps:
        pts = np.vstack(cells_by_ap[ap])
        if len(pts) > 15000:
            pts = pts[rng.choice(len(pts), size=15000, replace=False)]
        dists, nbrs = tree.query(pts, k=10, distance_upper_bound=0.55)
        valid = np.isfinite(dists[:, 0]) & (dists[:, 0] <= 0.40)
        pts, dists, nbrs = pts[valid], dists[valid], nbrs[valid]
        w = np.where(np.isfinite(dists), np.exp(-0.5 * (dists / sigma_k) ** 2), 0.0)
        safe_nbrs = np.where(np.isfinite(dists), nbrs, 0)
        w_sum = np.maximum(np.sum(w, axis=1), 1e-12)

        ml_L = pts[:, 2]
        dv_L = pts[:, 1]
        keep_r = ml_L <= 5.68
        ml_all = np.concatenate([ml_L, 11.40 - ml_L[keep_r]])
        dv_all = np.concatenate([dv_L, dv_L[keep_r]])
        perm = rng.permutation(len(ml_all))
        entry = {"ml": ml_all[perm], "dv": dv_all[perm]}
        for k, _ in slice_comps:
            sk = np.sum(w * bin_scores[k][safe_nbrs], axis=1) / w_sum
            sk_all = np.concatenate([sk, sk[keep_r]])
            entry[k] = sk_all[perm]
        cell_panels[ap] = entry

    return {
        "tpl50": tpl50,
        "ann100": ann100,
        "iso100": iso100,
        "sdfs": sdfs,
        "aps": aps,
        "cell_panels": cell_panels,
        "tree": tree,
        "bin_scores": bin_scores,
    }


def build_fig2() -> None:
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 174 / 25.4), facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.48, 0.92], hspace=0.24,
        left=0.068, right=0.985, top=0.960, bottom=0.062,
    )

    # Panel a: 3 x 4 Single-Cell MERFISH Overlays on 50-um STPT CCFv3 Coronal Slices (IC2 MO, IC3 VIS, IC0 DMN)
    sc_data = _load_single_cell_slice_data()
    tpl50 = sc_data["tpl50"]
    iso100 = sc_data["iso100"]
    sdfs = sc_data["sdfs"]
    aps = sc_data["aps"]
    cell_panels = sc_data["cell_panels"]
    tree = sc_data["tree"]
    bin_scores = sc_data["bin_scores"]

    pad_x_mm, pad_y_mm = 0.50, 0.38
    slice_meta = {}
    for ap in aps:
        ap50 = int(round(ap * 20))
        sl = tpl50[ap50]
        br = sl > 0
        ys, xs = np.where(br)
        ml_min, ml_max = float(xs.min()) * 0.05, float(xs.max() + 1) * 0.05
        dv_min, dv_max = float(ys.min()) * 0.05, float(ys.max() + 1) * 0.05
        slice_meta[ap] = {
            "ap50": ap50,
            "y0": max(0, int(ys.min()) - 3),
            "y1": min(sl.shape[0], int(ys.max()) + 4),
            "x0": max(0, int(xs.min()) - 3),
            "x1": min(sl.shape[1], int(xs.max()) + 4),
            "ml_mid": 0.5 * (ml_min + ml_max),
            "dv_mid": 0.5 * (dv_min + dv_max),
            "w_mm": (ml_max - ml_min) + pad_x_mm,
            "h_mm": (dv_max - dv_min) + pad_y_mm,
        }
    h_max_mm = max(m["h_mm"] for m in slice_meta.values())
    w_ratios = [slice_meta[ap]["w_mm"] for ap in aps]
    sub_a = gridspec.GridSpecFromSubplotSpec(
        3, 5, subplot_spec=outer[0],
        width_ratios=[*w_ratios, 1.55], wspace=0.06, hspace=0.10,
    )
    row_specs = [
        ("comp_2", "IC2 (MO)", BURNT_RUST),
        ("comp_3", "IC3 (VIS)", WARM_AMBER),
        ("comp_0", "IC0 (DMN)", CHARCOAL),
    ]
    for r_i, (ckey, rlabel, rcol) in enumerate(row_specs):
        for j, ap in enumerate(aps):
            ax_s = fig.add_subplot(sub_a[r_i, j])
            meta = slice_meta[ap]
            ap50 = meta["ap50"]
            ap100 = int(round(ap * 10))
            sl = tpl50[ap50]
            br = sl > 0
            y0, y1 = meta["y0"], meta["y1"]
            x0, x1 = meta["x0"], meta["x1"]
            sl_c, br_c = sl[y0:y1, x0:x1], br[y0:y1, x0:x1]
            up = 4
            sl_hi = zoom(sl_c, up, order=3)
            br_hi_soft = ndi.gaussian_filter(zoom(br_c.astype(np.float64), up, order=1), sigma=2.0)
            edge_alpha = np.clip((br_hi_soft - 0.36) / 0.30, 0.0, 1.0)
            p5, p99 = np.percentile(sl_c[br_c], [5.0, 99.0])
            g_hi = np.clip((sl_hi - p5) / max(p99 - p5, 1e-6), 0.0, 1.0)
            g_hi = 0.24 + 0.71 * g_hi
            rgb = edge_alpha[..., None] * g_hi[..., None] + (1.0 - edge_alpha[..., None]) * 1.0
            rgb = np.repeat(rgb, 3, axis=-1)
            ext = [x0 * 0.05, x1 * 0.05, y1 * 0.05, y0 * 0.05]
            ax_s.imshow(np.clip(rgb, 0.0, 1.0), extent=ext, origin="upper", interpolation="bilinear", zorder=1)
            step_hi = 0.05 / up

            # Hole-free 12.5-um anti-aliased bilateral continuous LOAO cortical field underlayer
            ml_vec = np.linspace(x0 * 0.05 + 0.5 * step_hi, x1 * 0.05 - 0.5 * step_hi, sl_hi.shape[1])
            dv_vec = np.linspace(y0 * 0.05 + 0.5 * step_hi, y1 * 0.05 - 0.5 * step_hi, sl_hi.shape[0])
            dv_grid, ml_grid = np.meshgrid(dv_vec, ml_vec, indexing="ij")
            iso_sym = np.maximum(iso100[ap100], iso100[ap100][:, ::-1]).astype(np.float64)
            iso_hi_raw = ndi.map_coordinates(
                iso_sym,
                [dv_grid / 0.10 - 0.5, ml_grid / 0.10 - 0.5],
                order=1, mode="constant", cval=0.0,
            )
            iso_hi_soft = ndi.gaussian_filter(iso_hi_raw, sigma=1.8)
            iso_alpha = np.clip((iso_hi_soft - 0.24) / 0.36, 0.0, 1.0) * edge_alpha
            eval_mask = iso_alpha > 0.01
            ml_sym = np.minimum(ml_grid[eval_mask], 11.40 - ml_grid[eval_mask])
            eval_xyz = np.column_stack([
                np.full(int(eval_mask.sum()), ap, dtype=np.float64),
                dv_grid[eval_mask],
                ml_sym,
            ])
            d_g, n_g = tree.query(eval_xyz, k=12, distance_upper_bound=0.75)
            w_g = np.where(np.isfinite(d_g), np.exp(-0.5 * (d_g / 0.20) ** 2), 0.0)
            sn_g = np.where(np.isfinite(d_g), n_g, 0)
            ws_g = np.maximum(np.sum(w_g, axis=1), 1e-12)
            val_eval = np.sum(w_g * bin_scores[ckey][sn_g], axis=1) / ws_g

            val_img = np.zeros(sl_hi.shape, dtype=np.float64)
            wt_img = np.zeros(sl_hi.shape, dtype=np.float64)
            val_img[eval_mask] = val_eval
            wt_img[eval_mask] = 1.0
            num_f = ndi.gaussian_filter(val_img, sigma=1.2)
            den_f = ndi.gaussian_filter(wt_img, sigma=1.2)
            smooth_f = np.where(den_f > 1e-4, num_f / np.maximum(den_f, 1e-4), 0.0)
            rgba_f = CMAP_DIV(np.clip((smooth_f + 2.0) / 4.0, 0.0, 1.0))
            rgba_f[..., 3] = 0.84 * iso_alpha
            ax_s.imshow(rgba_f, extent=ext, origin="upper", interpolation="bilinear", zorder=2.5)

            cp = cell_panels[ap]
            ax_s.scatter(
                cp["ml"], cp["dv"],
                c=cp[ckey], cmap=CMAP_DIV, vmin=-2.0, vmax=2.0,
                s=0.24, linewidths=0, alpha=0.34, rasterized=True, zorder=3.0,
            )

            for path in find_contours(br_hi_soft, 0.52):
                ax_s.plot(x0 * 0.05 + path[:, 1] * step_hi, y0 * 0.05 + path[:, 0] * step_hi,
                          color="#7A828A", lw=0.40, alpha=0.80, zorder=3.4)

            sdf_hi = zoom(ndi.gaussian_filter(sdfs[ckey][ap100], sigma=0.9), 2, order=3)
            iso_hi = zoom(ndi.binary_dilation(iso100[ap100], iterations=1).astype(np.float64), 2, order=1) > 0.5
            for path in find_contours(sdf_hi, 0.0, mask=iso_hi):
                ax_s.plot(path[:, 1] * 0.05, path[:, 0] * 0.05, color="#15191F", lw=1.30,
                          ls=(0, (3.0, 1.6)), dash_capstyle="round", alpha=0.96, zorder=4)

            ax_s.set_xlim(meta["ml_mid"] - 0.5 * meta["w_mm"], meta["ml_mid"] + 0.5 * meta["w_mm"])
            ax_s.set_ylim(meta["dv_mid"] + 0.5 * h_max_mm, meta["dv_mid"] - 0.5 * h_max_mm)
            ax_s.set_aspect("equal")
            ax_s.set_anchor("C")
            ax_s.axis("off")
            if r_i == 0:
                ax_s.text(0.5, 1.04, f"AP {ap:.1f} mm", transform=ax_s.transAxes,
                          ha="center", va="bottom", fontsize=6.3, color=CHARCOAL)
            if j == 0:
                if r_i == 0:
                    add_panel_label(ax_s, "a", x=-0.36, y=1.06)
                ax_s.text(-0.14, 0.5, rlabel, transform=ax_s.transAxes, ha="right", va="center",
                          fontsize=6.2, fontweight="bold", color=rcol, rotation=90)

    cax = fig.add_subplot(sub_a[:, 4])
    cax.axis("off")
    cb_ax = cax.inset_axes([0.16, 0.18, 0.36, 0.64])
    sm = mpl.cm.ScalarMappable(norm=Normalize(-2.0, 2.0), cmap=CMAP_DIV)
    cb = fig.colorbar(sm, cax=cb_ax)
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.ax.tick_params(labelsize=5.4, length=2)
    cb.set_label("LOAO score (SD)", fontsize=5.8)
    cb.outline.set_linewidth(0.5)

    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.12, 1.16, 1.08], wspace=0.38)
    ica_ord = ["comp_1", "comp_2", "comp_3", "comp_4", "comp_0"]
    ica_short = ["IC1", "IC2", "IC3", "IC4", "IC0"]
    net_cols = [DEEP_BLUE, BURNT_RUST, WARM_AMBER, LIGHT_BLUE, "#6A7682"]

    # Panel b: 5-ICA Matched-Pair Step-Cliff Test (LOAO score, All pairs vs Guard band)
    ax_b = fig.add_subplot(bot_gs[0])
    add_panel_label(ax_b, "b", x=-0.20, y=1.05)

    pair_sum = pd.read_csv(DIR_07 / "02_boundary_pair_test_primary3_summary.csv")
    pair_an = pd.read_csv(DIR_07 / "02_boundary_pair_test_by_animal.csv")
    xb = np.arange(len(ica_ord))
    ax_b.axhline(0.0, color=CHARCOAL, linewidth=0.6, linestyle="--")
    for reg_name, xoff, col_r, lab_r in [("center_all", -0.17, STEEL_BLUE, "All pairs"), ("guard_band_clean", 0.17, WARM_AMBER, "Guard band")]:
        mvals = [float(pair_sum[(pair_sum["component"] == c) & (pair_sum["regime"] == reg_name) & (pair_sum["metric"] == "loao_mol_score")]["mean_delta"].iloc[0]) for c in ica_ord]
        ax_b.bar(xb + xoff, mvals, width=0.31, color=col_r, alpha=0.88, edgecolor=CHARCOAL, linewidth=0.40, label=lab_r)
        for xi, c in zip(xb, ica_ord):
            pts = pair_an[(pair_an["is_primary_animal"]) & (pair_an["component"] == c) & (pair_an["regime"] == reg_name) & (pair_an["metric"] == "loao_mol_score")]["delta"].to_numpy()
            ax_b.scatter(np.full(len(pts), xi + xoff), pts, s=11, color="white", edgecolor=CHARCOAL, linewidth=0.5, zorder=5)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(ica_short, fontsize=6.0)
    ax_b.set_ylim(-0.075, 0.155)
    ax_b.set_ylabel(r"Cross $-$ within LOAO ($\Delta$)")
    clean_axes(ax_b)
    ax_b.legend(loc="upper left", frameon=False, fontsize=5.2, handlelength=0.9)

    # Panel c: 5-ICA Continuous 3D Centroid EDT Gradients (+-0.6 mm: Global XYZ, Local XYZ, Region-Balanced)
    ax_c = fig.add_subplot(bot_gs[1])
    add_panel_label(ax_c, "c", x=-0.20, y=1.05)

    ica5_m = pd.read_csv(DIR_11 / "step4_04_ica5_complete_200null_master.csv").set_index("component")
    g_an = pd.read_csv(DIR_08 / "03_ica5_standardized_gradient_by_animal.csv")
    xc = np.arange(len(ica_ord))
    ax_c.axhline(0.0, color=MID_GRAY, linestyle="--", linewidth=0.6)
    specs_c = [
        ("slope_std_global", "global_xyz", "Global XYZ", -0.24, LIGHT_BLUE),
        ("slope_std_local", "region_local_xyz", "Local XYZ", 0.0, STEEL_BLUE),
        ("slope_bal_local", None, "Region-bal.", 0.24, BURNT_RUST),
    ]
    for mcol, an_spec, splab, xoff, scol in specs_c:
        vals_c = [float(ica5_m.loc[c, mcol]) for c in ica_ord]
        ax_c.bar(xc + xoff, vals_c, width=0.22, color=scol, alpha=0.88, edgecolor=CHARCOAL, linewidth=0.40, label=splab, zorder=2)
        if an_spec is not None:
            for xi, c in zip(xc, ica_ord):
                pts_a = g_an[(g_an["is_primary_animal"]) & (g_an["component"] == c) & (g_an["spec"] == an_spec)]["std_estimate"].to_numpy()
                ax_c.scatter(np.full(len(pts_a), xi + xoff), pts_a, s=10, color="white", edgecolor=CHARCOAL, linewidth=0.48, zorder=5)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(ica_short, fontsize=6.0)
    ax_c.set_ylim(-0.82, 0.22)
    ax_c.set_ylabel(r"3D boundary slope $\beta$ (SD $\mathrm{mm}^{-1}$)")
    clean_axes(ax_c)
    ax_c.legend(loc="lower right", frameon=False, fontsize=5.0, handlelength=0.85, labelspacing=0.18)

    # Panel d: 5-ICA Whole-Column Region-Balanced Slope vs 200 Matched-Retraining Spatial Nulls
    ax_d = fig.add_subplot(bot_gs[2])
    add_panel_label(ax_d, "d", x=-0.20, y=1.05)

    draws_map = {
        "comp_0": pd.read_csv(DIR_11 / "step1to3_spatial_null_draws_200.csv").rename(columns={"step1_region_balanced_local": "slope_bal_local"}),
        "comp_1": pd.read_csv(DIR_11 / "step4_null_draws_comp_1_200.csv"),
        "comp_2": pd.read_csv(DIR_11 / "step4_null_draws_comp_2_200.csv"),
        "comp_3": pd.read_csv(DIR_11 / "step4_null_draws_comp_3_200.csv"),
        "comp_4": pd.read_csv(DIR_11 / "step4_null_draws_comp_4_200.csv"),
    }
    xd = np.arange(len(ica_ord))
    ax_d.axhline(0.0, color=MID_GRAY, linestyle="--", linewidth=0.6)
    bdata = [-draws_map[c]["slope_bal_local"].dropna().to_numpy(dtype=np.float64) for c in ica_ord]
    ax_d.boxplot(
        bdata, positions=xd, widths=0.44, patch_artist=True, showfliers=False, whis=[5, 95],
        medianprops=dict(color=MID_GRAY, linewidth=0.8),
        boxprops=dict(facecolor="#EFEFEF", edgecolor=NULL_GRAY, linewidth=0.6),
        whiskerprops=dict(color=NULL_GRAY, linewidth=0.6),
        capprops=dict(color=NULL_GRAY, linewidth=0.6),
        zorder=2,
    )
    for xi, c, ocol in zip(xd, ica_ord, net_cols):
        ov = -float(ica5_m.loc[c, "slope_bal_local"])
        pv = float(ica5_m.loc[c, "p_two_slope_bal_local"])
        is_sig = pv < 0.05
        ax_d.scatter([xi], [ov], s=34 if is_sig else 24, color=ocol if is_sig else "white",
                     edgecolor=ocol, linewidth=1.35, zorder=5)
        if is_sig:
            ax_d.text(xi, ov + 0.05, "*", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=ocol)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(ica_short, fontsize=6.0)
    ax_d.set_ylim(-0.46, 0.90)
    ax_d.set_ylabel(r"Whole-col sharpness ($-\beta$)")
    clean_axes(ax_d)
    leg_d = [
        Patch(facecolor="#EFEFEF", edgecolor=NULL_GRAY, lw=0.6, label="200 spatial nulls"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=BURNT_RUST, markeredgecolor=BURNT_RUST, markersize=4.2, label=r"Observed ($P<0.05$)"),
    ]
    ax_d.legend(handles=leg_d, loc="lower left", frameon=False, fontsize=4.9, handlelength=0.95)

    save_figure(fig, "Fig2_Real_3D_Boundary_Dissection_and_Spatial_Null")


# =============================================================================
# FIGURE 3: 5-ICA Boundary Hierarchy (Double Positive Control) & Microstructure
# =============================================================================
def build_fig3(
    dorsal_shell: np.ndarray,
    dorsal_comps: Dict[str, np.ndarray],
    ica5_master: pd.DataFrame,
    ica5_draws: Dict[str, pd.DataFrame],
) -> None:
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 146 / 25.4), facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.04, 1.0], hspace=0.36,
        left=0.052, right=0.985, top=0.955, bottom=0.072,
    )
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.22, 1.38, 0.92], wspace=0.34)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[0.98, 1.04, 1.04], wspace=0.58)

    m_idx = ica5_master.set_index("component")

    # Panel a: 5-ICA Dorsal Cortex Thumbnails + Hierarchy Sharpness Bars
    sub_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=top_gs[0], width_ratios=[0.30, 1.0], wspace=0.84)
    thumbs_gs = gridspec.GridSpecFromSubplotSpec(5, 1, subplot_spec=sub_a[0], hspace=0.14)
    ax_a_bar = fig.add_subplot(sub_a[1])

    unified_col = {"comp_1": DEEP_BLUE, "comp_2": BURNT_RUST, "comp_3": WARM_AMBER, "comp_4": LIGHT_BLUE, "comp_0": "#6A7682"}
    for i, comp in enumerate(COMP_ORDER):
        ax_t = fig.add_subplot(thumbs_gs[i, 0])
        ref_plot.draw_dorsal_thumb(ax_t, dorsal_shell, dorsal_comps[comp], accent_color=unified_col[comp])
        if i == 0:
            add_panel_label(ax_t, "a", x=-0.26, y=1.12)

    y_pos = np.arange(len(COMP_ORDER))[::-1]
    bal_neg = [-float(m_idx.loc[c, "slope_bal_local"]) for c in COMP_ORDER]
    p_bal = [float(m_idx.loc[c, "p_two_slope_bal_local"]) for c in COMP_ORDER]
    bar_colors = [unified_col[c] for c in COMP_ORDER]
    ax_a_bar.barh(y_pos, bal_neg, height=0.56, color=bar_colors, edgecolor=CHARCOAL, linewidth=0.55)
    ax_a_bar.axvline(0.0, color=CHARCOAL, linewidth=0.6)
    for yp, val, pv in zip(y_pos, bal_neg, p_bal):
        star = " *" if pv < 0.05 else ""
        ax_a_bar.text(val + 0.025, yp, f"{val:.2f}{star}", va="center", ha="left", fontsize=6.2,
                      fontweight="bold" if pv < 0.05 else "normal", color=BURNT_RUST if pv < 0.05 else CHARCOAL)
    ax_a_bar.set_yticks(y_pos)
    ax_a_bar.set_yticklabels([f"{COMP_SHORT_A[c]}\n({m_idx.loc[c, 'mean_hierarchy_proxy']:+.2f})" for c in COMP_ORDER], fontsize=6.0)
    ax_a_bar.set_xlim(0, 0.88)
    ax_a_bar.set_ylim(-0.55, 4.55)
    ax_a_bar.set_xlabel(r"Boundary sharpness ($-\beta$, SD $\mathrm{mm}^{-1}$)", fontsize=6.6)
    clean_axes(ax_a_bar)

    # Panel b: Double Positive Control vs 200 Spatial Null Boxplots
    ax_b = fig.add_subplot(top_gs[1])
    add_panel_label(ax_b, "b", x=-0.14, y=1.03)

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
            box_data, positions=positions, widths=0.18, patch_artist=True, showfliers=False, whis=[5, 95],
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
            ax_b.scatter([xp], [ov], s=28 if is_sig else 17, color=col if is_sig else "white",
                         edgecolor=col, linewidth=1.05, zorder=5)
            if is_sig:
                ax_b.text(xp, ov + 0.055, "*", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)
    for xv in [0.5, 1.5, 2.5, 3.5]:
        ax_b.axvline(xv, color="#ECECEC", linewidth=0.6, zorder=0)
    ax_b.set_xticks(x_base)
    ax_b.set_xticklabels([COMP_SHORT_B[c] for c in COMP_ORDER], fontsize=6.2)
    ax_b.set_ylabel(r"Boundary sharpness ($-\beta$, SD $\mathrm{mm}^{-1}$)")
    ax_b.set_ylim(-0.78, 1.05)
    clean_axes(ax_b)
    leg_b = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=STEEL_BLUE, markeredgecolor=STEEL_BLUE, markersize=4.2, label="Whole-col"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=WARM_AMBER, markeredgecolor=WARM_AMBER, markersize=4.2, label="L2/3"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=BURNT_RUST, markeredgecolor=BURNT_RUST, markersize=4.2, label="L5"),
        Patch(facecolor="#F0F0F0", edgecolor=NULL_GRAY, linewidth=0.6, label="200 nulls"),
    ]
    ax_b.legend(handles=leg_b, loc="lower left", frameon=False, ncol=2, columnspacing=0.7, handletextpad=0.3, fontsize=5.4)

    # Panel c: 5-ICA x 4-Layer Heatmap
    ax_c = fig.add_subplot(top_gs[2])
    add_panel_label(ax_c, "c", x=-0.20, y=1.03)

    hm_cols = ["slope_bal_local", "L23_slope_local", "L5_slope_local", "L6_slope_local"]
    hm_labels = ["Whole\ncol", "L2/3", "L5", "L6"]
    mat = np.zeros((len(COMP_ORDER), len(hm_cols)))
    pmat = np.ones_like(mat)
    for i, comp in enumerate(COMP_ORDER):
        for j, col in enumerate(hm_cols):
            mat[i, j] = -float(m_idx.loc[comp, col])
            pcol = f"p_two_{col}"
            pmat[i, j] = float(m_idx.loc[comp, pcol]) if pcol in m_idx.columns and np.isfinite(m_idx.loc[comp, pcol]) else np.nan

    im = ax_c.imshow(mat, cmap=CMAP_WARM, vmin=-0.10, vmax=0.80, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v, pv = mat[i, j], pmat[i, j]
            star = "*" if (np.isfinite(pv) and pv < 0.05) else ""
            ax_c.text(j, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=6.0,
                      fontweight="bold" if star else "normal", color="white" if v > 0.52 else CHARCOAL)
    ax_c.set_xticks(range(len(hm_cols)))
    ax_c.set_xticklabels(hm_labels, fontsize=6.1)
    ax_c.set_yticks(range(len(COMP_ORDER)))
    ax_c.set_yticklabels([c.replace("comp_", "IC") for c in COMP_ORDER], fontsize=6.2)
    for sp in ax_c.spines.values():
        sp.set_visible(False)
    ax_c.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.06, pad=0.04)
    cbar.set_label(r"$-\beta$ (SD $\mathrm{mm}^{-1}$)", fontsize=5.8)
    cbar.ax.tick_params(labelsize=5.5, length=2)
    cbar.outline.set_linewidth(0.5)

    # Panel d: Symmetric Deep-to-Superficial Boundary Retention Reversal (L2/3 - L6) across Networks
    sub_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=bot_gs[0], hspace=0.52)
    fu = pd.read_csv(DIR_11 / "step5_followup_null_checks_200.csv").set_index("metric")
    sh_an = pd.read_csv(PLANB_DIR / "planB_fig3_5ica_laminar_shift_by_animal.csv")
    sh_an26 = sh_an[sh_an["contrast"] == "L2/3_minus_L6"]
    sh_comps = [("comp_2", "IC2", BURNT_RUST), ("comp_1", "IC1", DEEP_BLUE), ("comp_0", "IC0", "#5C6773")]

    for idx_m, (mkey, acol, xlab, xlim_d) in enumerate([
        ("comp0_delta_u0_L23_minus_L6", "delta_u0", r"$\Delta u_0$ (L2/3 $-$ L6)", (-2.85, 1.05)),
        ("comp0_delta_d05_L23_minus_L6_mm", "delta_d05_mm", r"$\Delta d_{0.5}$ (L2/3 $-$ L6, mm)", (-0.36, 0.42)),
    ]):
        ax_d = fig.add_subplot(sub_d[idx_m])
        if idx_m == 0:
            add_panel_label(ax_d, "d", x=-0.22, y=1.10)
        rm = fu.loc[mkey]
        ax_d.axvline(0.0, color=MID_GRAY, linestyle="--", linewidth=0.55)
        # IC0 200-surrogate spatial null reference band
        ax_d.plot([rm["null_q025"], rm["null_q975"]], [0, 0], color=NULL_GRAY, linewidth=5.0, solid_capstyle="round", alpha=0.50)
        ax_d.scatter([rm["null_mean"]], [0], color=MID_GRAY, s=16, zorder=4)
        for yi_s, (cid, clab, ccol) in enumerate(sh_comps, start=1):
            sub_c = sh_an26[sh_an26["component"] == cid][acol].dropna().to_numpy()
            if len(sub_c):
                mu_c = float(np.mean(sub_c))
                ax_d.barh(yi_s, mu_c, height=0.46, color=ccol, alpha=0.78, edgecolor=CHARCOAL, linewidth=0.40, zorder=2)
                ax_d.scatter(sub_c, np.full(len(sub_c), yi_s), s=13, color="white", edgecolor=CHARCOAL, linewidth=0.55, zorder=5)
                if idx_m == 0 and cid == "comp_0":
                    ax_d.text(mu_c + 0.14, yi_s, "*", va="center", ha="left", fontsize=8.5, fontweight="bold", color=CHARCOAL)
        ax_d.set_yticks([0, 1, 2, 3])
        ax_d.set_yticklabels(["Null", "IC2", "IC1", "IC0"], fontsize=5.8)
        ax_d.set_xlim(*xlim_d)
        ax_d.set_ylim(-0.45, 3.55)
        ax_d.set_xlabel(xlab, fontsize=6.0)
        clean_axes(ax_d)

    # Panel e: 5-ICA x 9 Cellular Composition Boundary Gradients Heatmap (Local XYZ, +-0.6 mm)
    ax_e = fig.add_subplot(bot_gs[1])
    add_panel_label(ax_e, "e", x=-0.30, y=1.04)

    cg5 = pd.read_csv(PLANB_DIR / "planB_fig3_5ica_cell_gradients_summary.csv")
    c_ord = ["comp_1", "comp_2", "comp_3", "comp_4", "comp_0"]
    c_short = ["IC1", "IC2", "IC3", "IC4", "IC0"]
    feat_ord = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Neuronal E", "Neuronal I", "Non-neuronal"]
    mat_cg = np.zeros((len(feat_ord), len(c_ord)), dtype=np.float64)
    con_cg = np.zeros_like(mat_cg, dtype=bool)
    for i, fl in enumerate(feat_ord):
        for j, cid in enumerate(c_ord):
            sub_g = cg5[(cg5["component"] == cid) & (cg5["feature_label"] == fl)]
            if len(sub_g):
                mat_cg[i, j] = float(sub_g["mean_coef"].iloc[0])
                con_cg[i, j] = (int(sub_g["n_pos"].iloc[0]) == 3) or (int(sub_g["n_neg"].iloc[0]) == 3)

    im_e = ax_e.imshow(mat_cg, cmap=CMAP_DIV, vmin=-0.42, vmax=0.42, aspect="auto")
    for i in range(len(feat_ord)):
        for j in range(len(c_ord)):
            v = mat_cg[i, j]
            tc = "white" if abs(v) > 0.27 else CHARCOAL
            ax_e.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=4.8,
                      fontweight="bold" if con_cg[i, j] else "normal", color=tc)
    ax_e.set_yticks(range(len(feat_ord)))
    ax_e.set_yticklabels(feat_ord, fontsize=5.5)
    ax_e.set_xticks(range(len(c_ord)))
    ax_e.set_xticklabels(c_short, fontsize=5.8)
    for sp in ax_e.spines.values():
        sp.set_visible(False)
    ax_e.tick_params(length=0)
    div_e3 = make_axes_locatable(ax_e)
    cax_e3 = div_e3.append_axes("right", size="6.0%", pad=0.05)
    cb_e3 = fig.colorbar(im_e, cax=cax_e3)
    cb_e3.set_label(r"Cell $\beta$ (SD $\mathrm{mm}^{-1}$)", fontsize=5.3, labelpad=2)
    cb_e3.ax.tick_params(labelsize=4.9, length=1.8)
    cb_e3.outline.set_linewidth(0.5)

    # Panel f: 5-ICA Boundary-Band Cell Subclass Shannon Entropy Audit (Universal Negative Ecotone)
    ax_f = fig.add_subplot(bot_gs[2])
    add_panel_label(ax_f, "f", x=-0.22, y=1.04)

    en_sum = pd.read_csv(PLANB_DIR / "planB_fig3_5ica_ecotone_summary.csv")
    en_an = pd.read_csv(PLANB_DIR / "planB_fig3_5ica_ecotone_by_animal.csv")
    xf = np.arange(len(c_ord))
    ax_f.axhline(0.0, color=CHARCOAL, linewidth=0.65, linestyle="--")
    for m_name, xoff, col_m in [("All-cell H", -0.17, STEEL_BLUE), ("Neuronal H", 0.17, WARM_AMBER)]:
        vals_h = [float(en_sum[(en_sum["component"] == c) & (en_sum["metric"] == m_name)]["mean_band"].iloc[0]) for c in c_ord]
        ax_f.bar(xf + xoff, vals_h, width=0.31, color=col_m, alpha=0.86, edgecolor=CHARCOAL, linewidth=0.40, label=m_name)
        for xi, c in zip(xf, c_ord):
            pts_h = en_an[(en_an["component"] == c) & (en_an["metric"] == m_name)]["band_coef"].to_numpy()
            ax_f.scatter(np.full(len(pts_h), xi + xoff), pts_h, s=11, color="white", edgecolor=CHARCOAL, linewidth=0.48, zorder=5)
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(c_short, fontsize=6.0)
    ax_f.set_ylim(-0.26, 0.16)
    ax_f.set_ylabel(r"Boundary-band $H$ (SD)")
    clean_axes(ax_f)
    ax_f.legend(loc="upper right", frameon=False, fontsize=5.1, handlelength=0.9)

    save_figure(fig, "Fig3_ICA5_Boundary_Hierarchy_and_Laminar_Microstructure")


# =============================================================================
# FIGURE 4: Symmetric 123-Gene Independent Adult Allen ISH 5-ICA Replication
# =============================================================================
def build_fig4(zs_data: Optional[Dict[str, Dict[str, object]]] = None) -> None:
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 148 / 25.4), facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.02, 1.06], hspace=0.40,
        left=0.068, right=0.982, top=0.955, bottom=0.072,
    )
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[0.95, 1.14, 1.14], wspace=0.52)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.12, 1.10, 1.10], wspace=0.42)

    zs_sum = pd.read_csv(DIR_15 / "ica5_allen_ish_zeroshot_summary.csv")
    cor_pred = pd.read_csv(DIR_15 / "zeroshot_region_predictions_Isocortex_CoronalOnly.csv")
    cor_nulls = pd.read_csv(PLANB_DIR / "planB_fig4_123gene_coronal_null_draws.csv")
    gc_wb = pd.read_csv(DIR_15 / "ica5_allen_ish_gene_concordance.csv")
    gc_wb = gc_wb[gc_wb["domain"] == "WholeBrain_AllAdult"].copy()
    anchors = pd.read_csv(PLANB_DIR / "planB_fig4_123gene_network_anchors.csv")

    ica_ord = ["comp_1", "comp_2", "comp_3", "comp_4", "comp_0"]
    ica_labs = ["IC1 (SSp)", "IC2 (MO)", "IC3 (VIS)", "IC4 (Mix)", "IC0 (DMN)"]
    net_col_map = {"comp_1": DEEP_BLUE, "comp_2": BURNT_RUST, "comp_3": WARM_AMBER, "comp_4": STEEL_BLUE, "comp_0": "#5C6773"}
    dom_ord = [
        ("Isocortex_CoronalOnly", "Coronal\ncortex"),
        ("Isocortex_AllAdult", "All-adult\ncortex"),
        ("WholeBrain_AllAdult", "All-adult\nwhole brain"),
    ]

    # Panel a: Symmetric 123-Gene 5-ICA x 3-Domain Zero-Shot Allen ISH Heatmap
    ax_a = fig.add_subplot(top_gs[0])
    ax_a.set_anchor("C")
    add_panel_label(ax_a, "a", x=-0.30, y=1.03)

    mat_a = np.zeros((len(ica_ord), len(dom_ord)), dtype=np.float64)
    p_a = np.ones_like(mat_a)
    for i, cid in enumerate(ica_ord):
        for j, (dkey, _) in enumerate(dom_ord):
            sub_r = zs_sum[(zs_sum["component"] == cid) & (zs_sum["domain"] == dkey)]
            if len(sub_r):
                mat_a[i, j] = float(sub_r["zeroshot_ish_fmri_rho"].iloc[0])
                p_a[i, j] = float(sub_r["p_sa_two_sided"].iloc[0])

    im_a = ax_a.imshow(mat_a, cmap=CMAP_WARM, vmin=0.25, vmax=0.90, aspect="auto")
    for i in range(len(ica_ord)):
        for j in range(len(dom_ord)):
            v, pv = mat_a[i, j], p_a[i, j]
            st = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
            tc = "white" if v > 0.62 else CHARCOAL
            ax_a.text(j, i, f"{v:+.2f}{st}", ha="center", va="center", fontsize=5.4,
                      fontweight="bold" if st else "normal", color=tc)
    ax_a.set_yticks(range(len(ica_ord)))
    ax_a.set_yticklabels(ica_labs, fontsize=5.8)
    ax_a.set_xticks(range(len(dom_ord)))
    ax_a.set_xticklabels([d[1] for d in dom_ord], fontsize=5.3)
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    ax_a.tick_params(length=0)
    div_a = make_axes_locatable(ax_a)
    cax_a = div_a.append_axes("right", size="5.8%", pad=0.05)
    cb_a = fig.colorbar(im_a, cax=cax_a)
    cb_a.set_label(r"Zero-shot $\rho$", fontsize=5.5, labelpad=2)
    cb_a.ax.tick_params(labelsize=5.0, length=1.8, pad=1.5)
    cb_a.outline.set_linewidth(0.5)

    # Helper for symmetric coronal zero-shot scatter + 5,000 SA null inset
    def _draw_coronal_zeroshot_panel(
        ax: plt.Axes,
        cid: str,
        x_col: str,
        y_col: str,
        hi_regs: set,
        hi_label: str,
        hi_color: str,
        other_color: str,
        xlab: str,
        ylab: str,
        ann_offsets: Dict[str, Tuple[int, int]],
        panel_letter: str,
        obs_rho: float,
    ) -> None:
        add_panel_label(ax, panel_letter, x=-0.18, y=1.03)
        xv = cor_pred[x_col].to_numpy(dtype=np.float64)
        yv = cor_pred[y_col].to_numpy(dtype=np.float64)
        hi = cor_pred["region"].isin(hi_regs).to_numpy(dtype=bool)
        slp, icp = np.polyfit(xv, yv, 1)
        xg = np.linspace(xv.min() - 0.15, xv.max() + 0.15, 100)
        rng = np.random.default_rng(42)
        boots = np.empty((400, len(xg)))
        for b in range(400):
            ib = rng.integers(0, len(xv), size=len(xv))
            sb, cb = np.polyfit(xv[ib], yv[ib], 1)
            boots[b] = sb * xg + cb
        ax.fill_between(xg, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0),
                        color=LIGHT_AMBER, alpha=0.28, edgecolor="none", zorder=1)
        ax.plot(xg, np.clip(slp * xg + icp, -0.06, 1.08), color=WARM_AMBER, linewidth=1.3, zorder=2)
        ax.scatter(xv[~hi], yv[~hi], s=18, color=other_color, edgecolor="white", linewidth=0.38, alpha=0.88, zorder=3, label="Other cortex")
        ax.scatter(xv[hi], yv[hi], s=25, color=hi_color, edgecolor="white", linewidth=0.45, alpha=0.96, zorder=4, label=hi_label)

        for _, r in cor_pred.iterrows():
            reg = str(r["region"])
            if reg in ann_offsets:
                dx, dy = ann_offsets[reg]
                ax.annotate(reg, (float(r[x_col]), float(r[y_col])), xytext=(dx, dy),
                            textcoords="offset points", fontsize=5.1, color=CHARCOAL)

        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.set_xlim(xv.min() - 0.35, xv.max() + 0.72)
        ax.set_ylim(-0.08, 1.16)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        clean_axes(ax)
        ax.legend(loc="upper left", frameon=False, fontsize=5.0, handletextpad=0.2)

        ax_ins = ax.inset_axes([0.62, 0.14, 0.36, 0.18])
        null_vec = cor_nulls[cid].dropna().to_numpy(dtype=np.float64)
        ax_ins.boxplot([null_vec], vert=False, positions=[0], widths=0.52, patch_artist=True, showfliers=False, whis=[5, 95],
                       medianprops=dict(color=MID_GRAY, linewidth=0.8),
                       boxprops=dict(facecolor="#EFEFEF", edgecolor=NULL_GRAY, linewidth=0.6),
                       whiskerprops=dict(color=NULL_GRAY, linewidth=0.6), capprops=dict(color=NULL_GRAY, linewidth=0.6))
        ax_ins.scatter([obs_rho], [0], color=hi_color, s=20, zorder=5)
        ax_ins.set_xlim(-0.78, 1.02)
        ax_ins.set_yticks([])
        ax_ins.set_xticks([-0.5, 0, 0.5])
        ax_ins.tick_params(labelsize=4.8, length=1.8, pad=1)
        ax_ins.set_xlabel(r"Null $\rho$", fontsize=4.8, labelpad=1)
        clean_axes(ax_ins)
        ax_ins.spines["left"].set_visible(False)

    ssp_core = {"SSp-bfd", "SSp-ll", "SSp-m", "SSp-n", "SSp-tr", "SSp-ul", "SSp-un", "SSs"}
    mid_core = {"ACAd", "ACAv", "PL", "ILA", "ORBl", "ORBm", "ORBvl", "FRP", "RSPagl", "RSPd", "RSPv"}

    # Panel b: Unimodal Sensorimotor Lead IC1 (SSp) Coronal Zero-Shot (rho = +0.869***)
    ax_b = fig.add_subplot(top_gs[1])
    rho_ic1_cor = float(zs_sum[(zs_sum["component"] == "comp_1") & (zs_sum["domain"] == "Isocortex_CoronalOnly")]["zeroshot_ish_fmri_rho"].iloc[0])
    _draw_coronal_zeroshot_panel(
        ax_b, "comp_1", "ish_zeroshot_comp_1_z", "fmri_comp_1", ssp_core,
        "SSp / SSs core", DEEP_BLUE, LIGHT_BLUE,
        "Coronal ISH IC1 score (z)", "Whitesell IC1 (SSp) fraction",
        {"SSp-bfd": (4, -2), "SSp-n": (-25, 3), "SSp-ll": (-26, -3), "SSs": (5, -2), "VISpm": (4, 4)},
        "b", rho_ic1_cor,
    )

    # Panel c: Association Pole IC0 (DMN) Coronal Zero-Shot (rho = +0.836***)
    ax_c = fig.add_subplot(top_gs[2])
    rho_ic0_cor = float(zs_sum[(zs_sum["component"] == "comp_0") & (zs_sum["domain"] == "Isocortex_CoronalOnly")]["zeroshot_ish_fmri_rho"].iloc[0])
    _draw_coronal_zeroshot_panel(
        ax_c, "comp_0", "ish_zeroshot_comp_0_z", "fmri_comp_0", mid_core,
        "Midline IC0 core", BURNT_RUST, STEEL_BLUE,
        "Coronal ISH IC0 score (z)", "Whitesell IC0 (DMN) fraction",
        {"ACAv": (-22, 4), "ACAd": (-25, -4), "PL": (5, -2), "ORBm": (-27, 2), "SSp-bfd": (-28, 6)},
        "c", rho_ic0_cor,
    )

    # Panel d: Whole-Brain 118-Gene Effect Vector Concordance (IC1 vs IC0)
    ax_d = fig.add_subplot(bot_gs[0])
    add_panel_label(ax_d, "d", x=-0.18, y=1.03)
    ax_d.axhline(0, color="#DCDCDC", linewidth=0.6, linestyle="--", zorder=0)
    ax_d.axvline(0, color="#DCDCDC", linewidth=0.6, linestyle="--", zorder=0)

    xg_d = np.linspace(-0.58, 0.62, 80)
    x1, y1 = gc_wb["merfish_r_comp_1"].to_numpy(), gc_wb["ish_r_comp_1"].to_numpy()
    s1, i1 = np.polyfit(x1, y1, 1)
    ax_d.plot(xg_d, s1 * xg_d + i1, color=DEEP_BLUE, linewidth=1.25, zorder=3)
    ax_d.scatter(x1, y1, s=15, marker="o", color=STEEL_BLUE, edgecolor=DEEP_BLUE, linewidth=0.45, alpha=0.82, zorder=4, label=r"IC1 (SSp, $\rho=0.80^{***}$)")

    x0, y0 = gc_wb["merfish_r_comp_0"].to_numpy(), gc_wb["ish_r_comp_0"].to_numpy()
    s0, i0 = np.polyfit(x0, y0, 1)
    ax_d.plot(xg_d, s0 * xg_d + i0, color=BURNT_RUST, linewidth=1.2, linestyle="--", zorder=2)
    ax_d.scatter(x0, y0, s=14, marker="^", color=LIGHT_AMBER, edgecolor=BURNT_RUST, linewidth=0.45, alpha=0.80, zorder=3, label=r"IC0 (DMN, $\rho=0.77^{***}$)")

    ann_ic1 = {"Lamp5": (8, -9), "Itih3": (8, -8)}
    for _, r in gc_wb.iterrows():
        if r["gene"] in ann_ic1:
            dx, dy = ann_ic1[r["gene"]]
            ax_d.annotate(
                r["gene"], (r["merfish_r_comp_1"], r["ish_r_comp_1"]),
                xytext=(dx, dy), textcoords="offset points", fontsize=5.0, color=DEEP_BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=DEEP_BLUE, lw=0.45, shrinkA=0, shrinkB=2.5),
            )
    ann_ic0 = {"Nptx2": (-28, 7), "Ptk2b": (8, -5), "Sncg": (12, -8)}
    for _, r in gc_wb.iterrows():
        if r["gene"] in ann_ic0:
            dx, dy = ann_ic0[r["gene"]]
            ax_d.annotate(
                r["gene"], (r["merfish_r_comp_0"], r["ish_r_comp_0"]),
                xytext=(dx, dy), textcoords="offset points", fontsize=5.0, color=BURNT_RUST, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=BURNT_RUST, lw=0.45, shrinkA=0, shrinkB=2.5),
            )

    ax_d.set_xlim(-0.68, 0.72)
    ax_d.set_ylim(-0.65, 0.78)
    ax_d.set_xlabel(r"MERFISH gene–network ($\rho$)")
    ax_d.set_ylabel(r"Allen ISH gene–network ($\rho$)")
    clean_axes(ax_d)
    ax_d.legend(loc="upper left", frameon=False, fontsize=4.9, handletextpad=0.2)

    # Panel e: Top-3 Cross-Platform Validated Exclusive Anchor Genes per Network (15 Genes across 5-ICA)
    ax_e = fig.add_subplot(bot_gs[1])
    add_panel_label(ax_e, "e", x=-0.26, y=1.03)

    anc_plot = anchors.iloc[::-1].reset_index(drop=True)
    ye = np.arange(len(anc_plot))
    bar_c_e = [net_col_map[c] for c in anc_plot["component"]]
    vals_e = anc_plot["wb_merfish_ish_r"].to_numpy()
    ax_e.barh(ye, vals_e, height=0.68, color=bar_c_e, edgecolor="none", alpha=0.90)
    for yi, (_, r) in zip(ye, anc_plot.iterrows()):
        tag = "†" if (np.isfinite(r["cor_q_sa_bh"]) and r["cor_q_sa_bh"] < 0.05) else ""
        if tag:
            ax_e.text(r["wb_merfish_ish_r"] + 0.02, yi, tag, ha="left", va="center", fontsize=6.0, fontweight="bold", color=net_col_map[r["component"]])
    for sep_y in [2.5, 5.5, 8.5, 11.5]:
        ax_e.axhline(sep_y, color="#E8E8E8", linewidth=0.55)
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([f"{r['gene']} ({r['component'].replace('comp_', 'IC')})" for _, r in anc_plot.iterrows()], fontsize=5.2)
    ax_e.set_xlim(0.0, 0.96)
    ax_e.set_xticks([0.0, 0.3, 0.6, 0.9])
    ax_e.set_xlabel(r"MERFISH $\leftrightarrow$ ISH ($\rho$)")
    clean_axes(ax_e)

    # Panel f: 5-ICA Cross-Platform Robustness (Coronal Cortex, All-Adult Cortex & WB Gene-Vector)
    ax_f = fig.add_subplot(bot_gs[2])
    add_panel_label(ax_f, "f", x=-0.18, y=1.03)

    xf = np.arange(len(ica_ord))
    wb_w = 0.34
    sub_cor = zs_sum[zs_sum["domain"] == "Isocortex_CoronalOnly"].set_index("component")
    sub_all = zs_sum[zs_sum["domain"] == "Isocortex_AllAdult"].set_index("component")
    sub_wbg = zs_sum[zs_sum["domain"] == "WholeBrain_AllAdult"].set_index("component")

    v_cor = [float(sub_cor.loc[c, "zeroshot_ish_fmri_rho"]) for c in ica_ord]
    p_cor = [float(sub_cor.loc[c, "p_sa_two_sided"]) for c in ica_ord]
    v_all = [float(sub_all.loc[c, "zeroshot_ish_fmri_rho"]) for c in ica_ord]
    p_all = [float(sub_all.loc[c, "p_sa_two_sided"]) for c in ica_ord]
    v_gvw = [float(sub_wbg.loc[c, "gene_vector_rho"]) for c in ica_ord]

    ax_f.bar(xf - wb_w / 2, v_cor, width=wb_w, color=DEEP_BLUE, edgecolor=CHARCOAL, linewidth=0.45, label="Coronal ctx")
    ax_f.bar(xf + wb_w / 2, v_all, width=wb_w, color=WARM_AMBER, edgecolor=CHARCOAL, linewidth=0.45, label="All-adult ctx")
    ax_f.plot(xf, v_gvw, color=BURNT_RUST, marker="D", markersize=3.8, linewidth=1.0, linestyle="--", zorder=5, label=r"WB gene-vec $\rho$")

    for xi, vc, pc, va, pa in zip(xf, v_cor, p_cor, v_all, p_all):
        if pc < 0.05:
            st = "***" if pc < 0.001 else ("**" if pc < 0.01 else "*")
            ax_f.text(xi - wb_w / 2, vc + 0.014, st, ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=DEEP_BLUE)
        if pa < 0.05:
            st = "***" if pa < 0.001 else ("**" if pa < 0.01 else "*")
            ax_f.text(xi + wb_w / 2, va + 0.014, st, ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=BURNT_RUST)

    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(["IC1", "IC2", "IC3", "IC4", "IC0"], fontsize=6.0)
    ax_f.set_ylim(0, 1.12)
    ax_f.set_ylabel(r"Cross-platform correlation ($\rho$)")
    clean_axes(ax_f)
    ax_f.legend(loc="upper center", bbox_to_anchor=(0.50, 1.03), ncol=1, frameon=False, fontsize=4.8, handlelength=1.0, labelspacing=0.16)

    save_figure(fig, "Fig4_Allen_ISH_Independent_CrossPlatform_Validation")


# =============================================================================
# FIGURE 6: 5-ICA Connectome Spectral Divergence & Directed Wiring Limits
# =============================================================================
def build_fig6() -> None:
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 126 / 25.4), facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.04, 1.00], hspace=0.42,
        left=0.068, right=0.982, top=0.950, bottom=0.085,
    )
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.18, 1.00, 1.06], wspace=0.40)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.08, 1.00, 1.02], wspace=0.42)

    spec_5 = pd.read_csv(DIR_15 / "ica5_sc_graph_fourier_spectra.csv")
    sum_5 = pd.read_csv(DIR_15 / "ica5_sc_spectral_and_edge_summary.csv").set_index("component")
    null_5 = pd.read_csv(DIR_15 / "ica5_sc_smoothness_null_draws.csv")

    ica_ord = ["comp_1", "comp_2", "comp_3", "comp_4", "comp_0"]
    ica_short = ["IC1", "IC2", "IC3", "IC4", "IC0"]

    # Panel a: 5-ICA Cumulative SC Graph Fourier Curves across 91 Harmonic Modes
    ax_a = fig.add_subplot(top_gs[0])
    add_panel_label(ax_a, "a", x=-0.18, y=1.05)

    n_modes = int(sum_5.loc["comp_1", "n_sc_nodes"])
    low_cut = max(1, int(0.20 * n_modes))
    high_cut = int(0.80 * n_modes)
    ax_a.axvspan(0, low_cut - 0.5, color="#EBF3FA", alpha=0.75, zorder=0)
    ax_a.axvspan(high_cut - 0.5, n_modes - 1, color="#FDF1EB", alpha=0.75, zorder=0)

    curve_styles = [
        ("comp_1", "IC1 (SSp)", DEEP_BLUE, "-", 1.45),
        ("comp_2", "IC2 (MO)", BURNT_RUST, "-", 1.45),
        ("comp_3", "IC3 (VIS)", WARM_AMBER, "--", 1.15),
        ("comp_4", "IC4 (Mix)", NULL_GRAY, ":", 1.05),
        ("comp_0", "IC0 (DMN)", CHARCOAL, "-.", 1.35),
    ]
    for cid, clab, ccol, cls, clw in curve_styles:
        sub_s = spec_5[spec_5["component"] == cid].sort_values("rank")
        ax_a.plot(sub_s["rank"].to_numpy(), sub_s["cumulative_energy"].to_numpy() * 100.0,
                  color=ccol, linestyle=cls, linewidth=clw, label=clab, zorder=3)

    ax_a.set_xlim(0, n_modes - 1)
    ax_a.set_ylim(0, 105)
    ax_a.set_xlabel("SC Laplacian harmonic rank")
    ax_a.set_ylabel("Cumulative energy (%)")
    clean_axes(ax_a)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, fontsize=4.9, handlelength=1.3, labelspacing=0.20)

    # Panel b: 5-ICA High-Frequency Local (Top 20%) Spectral Energy Divergence
    ax_b = fig.add_subplot(top_gs[1])
    add_panel_label(ax_b, "b", x=-0.22, y=1.05)

    xb = np.arange(len(ica_ord))
    hi_vals = [float(sum_5.loc[c, "high20_energy_frac"]) * 100.0 for c in ica_ord]
    bar_cols_b = [DEEP_BLUE, BURNT_RUST, WARM_AMBER, LIGHT_BLUE, "#8C96A0"]
    ax_b.bar(xb, hi_vals, width=0.56, color=bar_cols_b, edgecolor=CHARCOAL, linewidth=0.45)
    for xi, hv, c in zip(xb, hi_vals, ica_ord):
        ax_b.text(xi, hv + 0.7, f"{hv:.1f}%", ha="center", va="bottom", fontsize=5.5,
                  fontweight="bold" if c in ("comp_1", "comp_2", "comp_0") else "normal",
                  color=DEEP_BLUE if c == "comp_1" else (BURNT_RUST if c == "comp_2" else CHARCOAL))
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(ica_short, fontsize=6.0)
    ax_b.set_ylim(0, 30.5)
    ax_b.set_ylabel("High-freq. SC energy (%)")
    clean_axes(ax_b)

    # Panel c: 5-ICA SC Graph Smoothness vs 1,000 Degree-Stratified Nulls
    ax_c = fig.add_subplot(top_gs[2])
    add_panel_label(ax_c, "c", x=-0.22, y=1.05)

    xc_pos = np.arange(len(ica_ord))
    deg_boxes = [null_5[f"{c}_degree"].to_numpy() for c in ica_ord]
    ax_c.boxplot(
        deg_boxes, positions=xc_pos, widths=0.42, patch_artist=True, showfliers=False, whis=[5, 95],
        medianprops=dict(color=MID_GRAY, linewidth=0.8),
        boxprops=dict(facecolor="#EFEFEF", edgecolor=NULL_GRAY, linewidth=0.6),
        whiskerprops=dict(color=NULL_GRAY, linewidth=0.6),
        capprops=dict(color=NULL_GRAY, linewidth=0.6),
        zorder=2,
    )
    for xi, c, ocol in zip(xc_pos, ica_ord, bar_cols_b):
        obs_v = float(sum_5.loc[c, "observed_smoothness"])
        pv_d = float(sum_5.loc[c, "p_degree_lower"])
        ax_c.scatter([xi], [obs_v], s=26, color=ocol, edgecolor=CHARCOAL, linewidth=0.55, zorder=5)
        if pv_d < 0.05:
            st = "**" if pv_d <= 0.002 else "*"
            ax_c.text(xi, obs_v - 0.045, st, ha="center", va="top", fontsize=6.8, fontweight="bold",
                      color=DEEP_BLUE if c == "comp_1" else (BURNT_RUST if c == "comp_2" else CHARCOAL))
    ax_c.set_xticks(xc_pos)
    ax_c.set_xticklabels(ica_short, fontsize=6.0)
    ax_c.set_ylim(0.08, 0.86)
    ax_c.set_ylabel("SC graph smoothness")
    clean_axes(ax_c)

    # Panel d: 5-ICA Directed Pairwise SC Delta R2 over Anatomy Baseline (6,320 pairs)
    ax_d = fig.add_subplot(bot_gs[0])
    add_panel_label(ax_d, "d", x=-0.20, y=1.05)

    xd_pos = np.arange(len(ica_ord))
    dr2_5 = [float(sum_5.loc[c, "directed_sc_delta_r2"]) * 1000.0 for c in ica_ord]
    p_dr2_5 = [float(sum_5.loc[c, "directed_sc_node_perm_p"]) for c in ica_ord]
    ax_d.bar(xd_pos, dr2_5, width=0.56, color=bar_cols_b, edgecolor=CHARCOAL, linewidth=0.45)
    for xi, dv, pv, c in zip(xd_pos, dr2_5, p_dr2_5, ica_ord):
        st = "*" if pv < 0.05 else ""
        ax_d.text(xi, dv + 0.18, f"{dv:.2f}{st}", ha="center", va="bottom", fontsize=5.4,
                  fontweight="bold" if c in ("comp_2", "comp_1") else "normal",
                  color=BURNT_RUST if c == "comp_2" else (DEEP_BLUE if c == "comp_1" else CHARCOAL))
    ax_d.set_xticks(xd_pos)
    ax_d.set_xticklabels(ica_short, fontsize=6.0)
    ax_d.set_ylim(0, 6.6)
    ax_d.set_ylabel(r"Directed SC $\Delta R^2$ ($\times 10^{-3}$)")
    clean_axes(ax_d)

    # Panel e: 26-Family Leave-Node-Family-Out Generalization Collapse
    ax_e = fig.add_subplot(bot_gs[1])
    add_panel_label(ax_e, "e", x=-0.24, y=1.05)

    lnfo = pd.read_csv(REINT_DIR / "09_nature_figures/source_data/Figure4_leave_node_family_out.csv")
    vals_ln = lnfo["delta_test_r2_full_vs_anatomy"].to_numpy()
    med_ln = float(np.median(vals_ln))
    rng = np.random.default_rng(7)
    jitter = rng.uniform(-0.18, 0.18, size=len(vals_ln))
    ax_e.axhline(0.0, color=CHARCOAL, linestyle="--", linewidth=0.6)
    ax_e.scatter(jitter[vals_ln <= 0], vals_ln[vals_ln <= 0], s=18, color=NULL_GRAY, edgecolor=CHARCOAL, linewidth=0.4, alpha=0.85, zorder=3)
    ax_e.scatter(jitter[vals_ln > 0], vals_ln[vals_ln > 0], s=20, color=WARM_AMBER, edgecolor=BURNT_RUST, linewidth=0.5, zorder=4)
    ax_e.plot([-0.28, 0.28], [med_ln, med_ln], color=BURNT_RUST, linewidth=1.6, zorder=5)
    ax_e.set_xlim(-0.42, 0.42)
    ax_e.set_ylim(-0.48, 0.16)
    ax_e.set_xticks([0])
    ax_e.set_xticklabels(["Global wiring (held-out)"], fontsize=5.8)
    ax_e.set_ylabel(r"Held-out $\Delta R^2$")
    clean_axes(ax_e)

    # Panel f: Multi-Modal SC Constraint (Molecular vs Cell vs Receptor similarity)
    ax_f = fig.add_subplot(bot_gs[2])
    add_panel_label(ax_f, "f", x=-0.24, y=1.05)

    perm_df = pd.read_csv(WB_DIR / "02_molecular_connectivity_constraint/molecular_constraint_permutation_summary_v2.csv")
    sims = [("molecular_similarity", "Mol."), ("cell_type_similarity", "Cell"), ("receptor_module_similarity", "Rec.")]
    xf_pos = np.arange(len(sims))
    sim_cols = [DEEP_BLUE, STEEL_BLUE, WARM_AMBER]
    sub_p = perm_df[perm_df["response"] == "log_sc_strength"].set_index("similarity")
    vals_f = [float(sub_p.loc[s[0], "node_label_delta_adj_r2"]) * 1000.0 for s in sims]
    pvs_f = [float(sub_p.loc[s[0], "node_label_permutation_p"]) for s in sims]
    ax_f.axhline(0.0, color=CHARCOAL, linewidth=0.6)
    ax_f.bar(xf_pos, vals_f, width=0.56, color=sim_cols, edgecolor=CHARCOAL, linewidth=0.45)
    ylim_f = (-0.48, 2.35)
    for xi, v, pv in zip(xf_pos, vals_f, pvs_f):
        st = "*" if (pv < 0.05 and v > 0) else ""
        va_t = "bottom" if v >= 0 else "top"
        off_y = (ylim_f[1] - ylim_f[0]) * 0.03 * (1 if v >= 0 else -1)
        ax_f.text(xi, v + off_y, f"{v:+.2f}{st}", ha="center", va=va_t, fontsize=5.6,
                  fontweight="bold" if st else "normal", color=DEEP_BLUE if st else MID_GRAY)
    ax_f.set_xticks(xf_pos)
    ax_f.set_xticklabels([s[1] for s in sims], fontsize=6.0)
    ax_f.set_xlim(-0.65, 2.65)
    ax_f.set_ylim(*ylim_f)
    ax_f.set_ylabel(r"SC $\Delta\mathrm{adj.\ }R^2$ ($\times 10^{-3}$)")
    clean_axes(ax_f)

    save_figure(fig, "Fig5_Connectome_Topology_and_Wiring_Limits")


# =============================================================================
# FIGURE S1: Boundary Microstructure, Multi-Window/SDF Sensitivity & 5-ICA Pairs
# =============================================================================
def build_figs1() -> None:
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 144 / 25.4), facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.02, 1.0], hspace=0.36,
        left=0.062, right=0.985, top=0.955, bottom=0.072,
    )
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.18, 1.12], wspace=0.38)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.05, 1.25], wspace=0.36)

    # Panel a: Multi-window & SDF-source animal-resolved sensitivity
    ax_a = fig.add_subplot(top_gs[0])
    add_panel_label(ax_a, "a", x=-0.16, y=1.03)

    edt_an = pd.read_csv(DIR_08 / "02_centroid_edt_gradient_by_animal.csv")
    sub_loc = edt_an[edt_an["spec"] == "region_local_xyz"]
    wins = [0.4, 0.6, 1.0]
    anim_order = ["Zhuang-ABCA-1", "Zhuang-ABCA-2", "Zhuang-ABCA-3", "Zhuang-ABCA-4"]
    a_cols = [DEEP_BLUE, STEEL_BLUE, WARM_AMBER, NULL_GRAY]
    ax_a.axhline(0.0, color=MID_GRAY, linestyle="--", linewidth=0.6)

    x_pos_map = {(0.4, "animal_centroid_sdf"): 0.0, (0.4, "shared_atlas_sdf"): 0.32,
                 (0.6, "animal_centroid_sdf"): 1.0, (0.6, "shared_atlas_sdf"): 1.32,
                 (1.0, "animal_centroid_sdf"): 2.0, (1.0, "shared_atlas_sdf"): 2.32}
    for ai, (an, acol) in enumerate(zip(anim_order, a_cols)):
        off = (ai - 1.5) * 0.055
        for sdf, mk in [("animal_centroid_sdf", "o"), ("shared_atlas_sdf", "^")]:
            xs, ys, lo, hi = [], [], [], []
            for w in wins:
                r = sub_loc[(sub_loc["animal_id"] == an) & (sub_loc["sdf_source"] == sdf) & (sub_loc["window_mm"] == w)].iloc[0]
                xs.append(x_pos_map[(w, sdf)] + off)
                ys.append(float(r["std_estimate"]))
                lo.append(float(r["std_estimate"] - r["std_ci_low"]))
                hi.append(float(r["std_ci_high"] - r["std_estimate"]))
            lbl = an.replace("Zhuang-", "") if sdf == "animal_centroid_sdf" else None
            ax_a.errorbar(xs, ys, yerr=[lo, hi], fmt=mk, markersize=4.0, color=acol, ecolor=acol,
                          elinewidth=0.75, capsize=1.4, alpha=0.88 if "4" not in an else 0.55, label=lbl, zorder=4)

    ax_a.set_xticks([0.16, 1.16, 2.16])
    ax_a.set_xticklabels(["±0.4 mm", "±0.6 mm", "±1.0 mm"], fontsize=6.0)
    ax_a.set_ylim(-1.25, 1.35)
    ax_a.set_ylabel(r"Local XYZ slope $\beta$ (SD $\mathrm{mm}^{-1}$)")
    clean_axes(ax_a)
    leg_a = [
        Line2D([0], [0], marker="o", color=DEEP_BLUE, lw=0, markersize=4.2, label="ABCA-1"),
        Line2D([0], [0], marker="o", color=STEEL_BLUE, lw=0, markersize=4.2, label="ABCA-2"),
        Line2D([0], [0], marker="o", color=WARM_AMBER, lw=0, markersize=4.2, label="ABCA-3"),
        Line2D([0], [0], marker="o", color=NULL_GRAY, lw=0, markersize=4.2, label="ABCA-4"),
        Line2D([0], [0], marker="o", color=CHARCOAL, lw=0, markersize=3.8, label="Centroid SDF"),
        Line2D([0], [0], marker="^", color=CHARCOAL, lw=0, markersize=3.8, label="Atlas SDF"),
    ]
    ax_a.legend(handles=leg_a, loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.88,
                ncol=2, fontsize=5.0, columnspacing=0.6, handletextpad=0.25)

    # Panel b: Complete Step 2 Cellular Gradients with 200-Null Bands
    ax_b = fig.add_subplot(top_gs[1])
    add_panel_label(ax_b, "b", x=-0.22, y=1.03)

    cg = pd.read_csv(DIR_11 / "step2_08_cell_composition_gradients_summary.csv")
    cg_a = pd.read_csv(DIR_11 / "step2_07_cell_composition_gradients_by_animal.csv")
    fu = pd.read_csv(DIR_11 / "step5_followup_null_checks_200.csv").set_index("metric")
    c_feats = [
        ("E_fraction_neuronal", "Neuronal E"), ("is_l23_it_fraction", "L2/3 IT"),
        ("is_pvalb_fraction", "Pvalb"), ("is_l45_it_fraction", "L4/5 IT"),
        ("is_l5_it_fraction", "L5 IT"), ("is_l6_ct_fraction", "L6 CT"),
        ("is_sst_fraction", "Sst"), ("is_non_neuronal_fraction", "Non-neuronal"),
        ("I_fraction_neuronal", "Neuronal I"),
    ]
    cg_loc = cg[cg["spec"] == "region_local_xyz"].set_index("feature")
    cga_loc = cg_a[cg_a["spec"] == "region_local_xyz"]
    yc = np.arange(len(c_feats))[::-1]
    ax_b.axvline(0.0, color=CHARCOAL, linewidth=0.6)
    for yi, (feat, flab) in zip(yc, c_feats):
        val = float(cg_loc.loc[feat, "mean_slope_sd_per_mm"])
        col = STEEL_BLUE if val < 0 else WARM_AMBER
        fk = f"comp0_cell_{feat}_local"
        if fk in fu.index:
            ax_b.plot([fu.loc[fk, "null_q025"], fu.loc[fk, "null_q975"]], [yi, yi],
                      color="#E3E3E3", linewidth=6.0, solid_capstyle="butt", zorder=1)
        ax_b.barh(yi, val, height=0.52, color=col, alpha=0.88, zorder=2)
        pts = cga_loc[cga_loc["feature"] == feat]["coef"].to_numpy()
        ax_b.scatter(pts, np.full(len(pts), yi), s=14, color="white", edgecolor=CHARCOAL, linewidth=0.55, zorder=4)
    ax_b.set_yticks(yc)
    ax_b.set_yticklabels([f[1] for f in c_feats], fontsize=6.0)
    ax_b.set_xlabel(r"Cellular boundary slope $\beta$ (SD $\mathrm{mm}^{-1}$)")
    clean_axes(ax_b)

    # Panel c: Step 3 Negative Ecotone Audit
    sub_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=bot_gs[0], height_ratios=[0.95, 1.05], hspace=0.50)
    ax_c1 = fig.add_subplot(sub_c[0])
    add_panel_label(ax_c1, "c", x=-0.24, y=1.08)

    s13_null = pd.read_csv(DIR_11 / "step1to3_spatial_null_summary_200.csv").set_index("metric")
    eco_keys = [
        ("step3_all_entropy_band_local", "All-cell H band"),
        ("step3_neu_entropy_band_local", "Neuronal H band"),
        ("step3_all_entropy_quad_d2_local", r"All-cell H ($-d^2$)"),
        ("step3_neu_entropy_quad_d2_local", r"Neuronal H ($-d^2$)"),
    ]
    ye = np.arange(len(eco_keys))[::-1]
    ax_c1.axvline(0.0, color=CHARCOAL, linewidth=0.6, linestyle="--")
    for yi, (k, lab) in zip(ye, eco_keys):
        r = s13_null.loc[k]
        sign = -1.0 if "quad" in k else 1.0
        obs_z = sign * (r["obs_primary3_mean"] - r["null_mean"]) / r["null_sd"]
        lo = min(sign * (r["null_q025"] - r["null_mean"]) / r["null_sd"], sign * (r["null_q975"] - r["null_mean"]) / r["null_sd"])
        hi = max(sign * (r["null_q025"] - r["null_mean"]) / r["null_sd"], sign * (r["null_q975"] - r["null_mean"]) / r["null_sd"])
        ax_c1.plot([lo, hi], [yi, yi], color="#DCDCDC", linewidth=5.5, solid_capstyle="round", zorder=1)
        ax_c1.scatter([obs_z], [yi], color=STEEL_BLUE, edgecolor=CHARCOAL, s=22, linewidth=0.6, zorder=3)
    ax_c1.set_yticks(ye)
    ax_c1.set_yticklabels([x[1] for x in eco_keys], fontsize=5.8)
    ax_c1.set_xlim(-2.6, 2.8)
    ax_c1.set_xlabel("Null-standardized effect (z)", fontsize=6.1)
    clean_axes(ax_c1)

    ax_c2 = fig.add_subplot(sub_c[1])
    g131 = pd.read_csv(DIR_11 / "step3_04_gene131_peaking_summary.csv")
    ax_c2.scatter(g131["mean_band_coef"], -np.log10(np.maximum(g131["max_band_p"], 1e-3)),
                  s=11, color=NULL_GRAY, edgecolor="white", linewidth=0.3, alpha=0.85)
    ax_c2.axhline(-np.log10(0.05), color=BURNT_RUST, linestyle="--", linewidth=0.7)
    ax_c2.axvline(0.0, color=MID_GRAY, linestyle=":", linewidth=0.6)
    ax_c2.set_xlabel(r"Boundary band enrichment ($|d|\leq 0.25$)", fontsize=6.1)
    ax_c2.set_ylabel(r"$-\log_{10}(\mathrm{conj.\ }P_{\mathrm{boot}})$", fontsize=6.1)
    ax_c2.set_ylim(-0.05, 1.50)
    clean_axes(ax_c2)

    # Panel d: All 5 ICA Components Matched-Pair Audit
    ax_d = fig.add_subplot(bot_gs[1])
    add_panel_label(ax_d, "d", x=-0.14, y=1.03)

    pair_sum = pd.read_csv(DIR_07 / "02_boundary_pair_test_primary3_summary.csv")
    pair_an = pd.read_csv(DIR_07 / "02_boundary_pair_test_by_animal.csv")
    xd = np.arange(len(COMP_ORDER))
    ax_d.axhline(0.0, color=CHARCOAL, linewidth=0.6, linestyle="--")

    for reg_n, mcol, xoff, col_d, lab_d in [
        ("center_all", "loao_mol_score", -0.24, STEEL_BLUE, "LOAO (all)"),
        ("guard_band_clean", "loao_mol_score", -0.08, DEEP_BLUE, "LOAO (guard)"),
        ("center_all", "gene_cosine_dist", 0.08, LIGHT_AMBER, "Cosine (all)"),
        ("guard_band_clean", "gene_cosine_dist", 0.24, WARM_AMBER, "Cosine (guard)"),
    ]:
        mvs = [float(pair_sum[(pair_sum["component"] == c) & (pair_sum["regime"] == reg_n) & (pair_sum["metric"] == mcol)]["mean_delta"].iloc[0]) for c in COMP_ORDER]
        ax_d.bar(xd + xoff, mvs, width=0.14, color=col_d, edgecolor=CHARCOAL, linewidth=0.38, label=lab_d, zorder=2)
        for ci, c in enumerate(COMP_ORDER):
            pts_c = pair_an[(pair_an["is_primary_animal"]) & (pair_an["component"] == c) & (pair_an["regime"] == reg_n) & (pair_an["metric"] == mcol)]["delta"].to_numpy()
            ax_d.scatter(np.full(len(pts_c), ci + xoff), pts_c, s=9, color="white", edgecolor=CHARCOAL, linewidth=0.45, zorder=5)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([COMP_SHORT_B[c] for c in COMP_ORDER], fontsize=6.1)
    ax_d.set_ylim(-0.045, 0.135)
    ax_d.set_ylabel(r"Cross $-$ within difference ($\Delta$)")
    clean_axes(ax_d)
    ax_d.legend(loc="upper right", frameon=False, ncol=2, fontsize=5.2, columnspacing=0.6, handlelength=0.9)

    save_figure(fig, "FigS1_Boundary_Microstructure_and_Sensitivity_Audit")


# =============================================================================
# FIGURE S2: Complete 35-Gene Allen ISH Matrix, 4-Animal Scale & Stability
# =============================================================================
def build_figs2() -> None:
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 154 / 25.4), facecolor="white")
    gs = gridspec.GridSpec(
        1, 2, width_ratios=[1.48, 1.0], wspace=0.34,
        left=0.075, right=0.98, top=0.955, bottom=0.07,
    )

    # Panel a: Complete 35-Gene Allen ISH Validation Heatmap
    ax_a = fig.add_subplot(gs[0])
    add_panel_label(ax_a, "a", x=-0.16, y=1.015)

    wb = pd.read_csv(DIR_12 / "allen_ish_validation_WholeBrain_AllAdult.csv").set_index("gene")
    co = pd.read_csv(DIR_12 / "allen_ish_validation_Isocortex_CoronalOnly.csv").set_index("gene")
    ia = pd.read_csv(DIR_12 / "allen_ish_validation_Isocortex_AllAdult.csv").set_index("gene")

    genes35 = wb.sort_values(by=["rho_merfish_ish"], ascending=False, na_position="last").index.tolist()
    mat_g = np.full((len(genes35), 6), np.nan)
    sig_g = np.zeros((len(genes35), 6), dtype=bool)
    for i, g in enumerate(genes35):
        for j, (df_dom, col_v, col_q) in enumerate([
            (wb, "rho_merfish_ish", "q_bh_merfish_ish_pos"),
            (co, "rho_merfish_ish", "q_bh_merfish_ish_pos"),
            (ia, "rho_merfish_ish", "q_bh_merfish_ish_pos"),
            (wb, "rho_ish_dmn", "q_bh_ish_dmn_two"),
            (co, "rho_ish_dmn", "q_bh_ish_dmn_two"),
            (ia, "rho_ish_dmn", "q_bh_ish_dmn_two"),
        ]):
            if g in df_dom.index:
                v = df_dom.loc[g, col_v]
                q = df_dom.loc[g, col_q] if col_q in df_dom.columns else np.nan
                if np.isfinite(v):
                    mat_g[i, j] = float(v)
                if np.isfinite(q) and float(q) < 0.05:
                    sig_g[i, j] = True

    cmap_masked = CMAP_DIV.copy()
    cmap_masked.set_bad("#EEEEEE")
    im_g = ax_a.imshow(mat_g, cmap=cmap_masked, vmin=-0.9, vmax=0.9, aspect="auto")
    ax_a.axvline(2.5, color=CHARCOAL, linewidth=1.0)
    for i in range(len(genes35)):
        for j in range(6):
            v = mat_g[i, j]
            if np.isfinite(v):
                st = "*" if sig_g[i, j] else ""
                tc = "white" if abs(v) > 0.58 else CHARCOAL
                ax_a.text(j, i, f"{v:+.2f}{st}", ha="center", va="center", fontsize=4.6,
                          fontweight="bold" if st else "normal", color=tc)
            else:
                ax_a.text(j, i, "—", ha="center", va="center", fontsize=4.6, color="#999999")

    ax_a.set_yticks(range(len(genes35)))
    ax_a.set_yticklabels(genes35, fontsize=5.3)
    ax_a.set_xticks(range(6))
    ax_a.set_xticklabels(["WB\nM↔I", "Cor.\nM↔I", "AllCtx\nM↔I", "WB\nI↔DMN", "Cor.\nI↔DMN", "AllCtx\nI↔DMN"], fontsize=5.5)
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    ax_a.tick_params(length=0)
    cbar = fig.colorbar(im_g, ax=ax_a, fraction=0.04, pad=0.03)
    cbar.set_label(r"Spearman $\rho$", fontsize=5.9)
    cbar.ax.tick_params(labelsize=5.4, length=2)
    cbar.outline.set_linewidth(0.5)

    right_gs = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[1], height_ratios=[0.96, 0.60, 1.06], hspace=0.56)

    # Panel b: Four-animal Zhuang-ABCA Coverage Audit
    ax_b = fig.add_subplot(right_gs[0])
    add_panel_label(ax_b, "b", x=-0.20, y=1.03)

    an_meta = json.loads((DIR_06 / "dmn_animal_resolved_validation_summary.json").read_text("utf-8"))["index_audits"]
    df_am = pd.DataFrame(an_meta)
    an_labs = [a.replace("Zhuang-", "") for a in df_am["animal_id"]]
    metrics_m = [
        ("n_joined_cells", "CCF cells", 1e6, "M", DEEP_BLUE),
        ("n_sections", "Sections", 1.0, "", STEEL_BLUE),
        ("n_200um_bins", "200-μm bins", 1e3, "k", WARM_AMBER),
        ("n_regions", "Regions", 1.0, "", BURNT_RUST),
    ]
    xb = np.arange(len(an_labs))
    w_m = 0.19
    for mi, (col, lab, div, suf, mcol) in enumerate(metrics_m):
        raw = df_am[col].to_numpy(dtype=np.float64)
        pct = raw / raw.max() * 100.0
        pos = xb + (mi - 1.5) * w_m
        ax_b.bar(pos, pct, width=w_m, color=mcol, edgecolor=CHARCOAL, linewidth=0.38, label=lab)
        for xp, pval, rval in zip(pos, pct, raw):
            txt = f"{rval/div:.1f}{suf}" if div > 1 else f"{int(rval)}"
            ax_b.text(xp, pval + 2.0, txt, ha="center", va="bottom", fontsize=4.6, rotation=90, color=CHARCOAL)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(an_labs, fontsize=6.0)
    ax_b.set_ylim(0, 130)
    ax_b.set_ylabel("% of max coverage")
    clean_axes(ax_b)
    ax_b.legend(loc="upper right", frameon=False, ncol=2, fontsize=5.1, columnspacing=0.5, handlelength=0.85)

    # Panel c: Relocated DMN Subtype Consensus Stability (ST01-ST04, 5,345 bins)
    ax_c = fig.add_subplot(right_gs[1])
    add_panel_label(ax_c, "c", x=-0.20, y=1.06)

    st = pd.read_csv(DIR_04 / "subtype_stability_and_claim_status.csv")
    y_st = np.arange(len(st))[::-1]
    cols_st = [STEEL_BLUE if s == "stable_candidate" else NULL_GRAY for s in st["biological_claim_status"]]
    ax_c.barh(y_st, st["mean"].to_numpy(), height=0.60, color=cols_st, edgecolor=CHARCOAL, linewidth=0.45)
    for yi, (_, r) in zip(y_st, st.iterrows()):
        ax_c.text(r["mean"] + 0.025, yi, f"{int(r['n_bins']):,} bins", va="center", ha="left", fontsize=5.1, color=MID_GRAY)
    ax_c.set_yticks(y_st)
    ax_c.set_yticklabels([s.replace("DMN-", "") for s in st["subtype"]], fontsize=5.8)
    ax_c.set_xlim(0, 1.38)
    ax_c.set_xticks([0.0, 0.5, 1.0])
    ax_c.set_xlabel("Subtype consensus", fontsize=6.0)
    clean_axes(ax_c)

    # Panel d: 8 DMN Gene Modules Preservation
    ax_d = fig.add_subplot(right_gs[2])
    add_panel_label(ax_d, "d", x=-0.20, y=1.08)

    gm = pd.read_csv(DIR_04 / "gene_module_preservation.csv")
    yg = np.arange(len(gm))[::-1]
    h_b = 0.34
    is_stab = gm["preservation_claim_status"] == "stable_candidate"
    ax_d.barh(yg + h_b / 2, gm["bootstrap_loading_correlation_median"], height=h_b,
              color=[STEEL_BLUE if s else NULL_GRAY for s in is_stab], edgecolor=CHARCOAL, linewidth=0.38)
    ax_d.barh(yg - h_b / 2, gm["left_right_loading_preservation"], height=h_b,
              color=[WARM_AMBER if s else "#D8D8D8" for s in is_stab], edgecolor=CHARCOAL, linewidth=0.38)
    ax_d.axvline(0.5, color=BURNT_RUST, linestyle="--", linewidth=0.65)
    for yi, (_, r) in zip(yg, gm.iterrows()):
        ax_d.text(1.02, yi, f"n={int(r['n_genes'])}", va="center", ha="left", fontsize=5.3,
                  color=CHARCOAL if r["preservation_claim_status"] == "stable_candidate" else MID_GRAY)
    ax_d.set_yticks(yg)
    ax_d.set_yticklabels(gm["module"], fontsize=6.0)
    ax_d.set_xlim(0, 1.24)
    ax_d.set_ylim(-0.6, 8.25)
    ax_d.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_d.set_xlabel("Preservation correlation (r)")
    clean_axes(ax_d)
    leg_d = [
        Patch(facecolor=STEEL_BLUE, edgecolor=CHARCOAL, lw=0.38, label="Bootstrap r"),
        Patch(facecolor=WARM_AMBER, edgecolor=CHARCOAL, lw=0.38, label="L–R hem. r"),
        Patch(facecolor=NULL_GRAY, edgecolor=CHARCOAL, lw=0.38, label="Unstable / low-n"),
    ]
    ax_d.legend(handles=leg_d, loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=3, frameon=False,
                fontsize=4.9, handlelength=0.8, columnspacing=0.55)

    save_figure(fig, "FigS2_Complete_35Gene_Allen_ISH_and_Animal_Coverage_Audit")


# =============================================================================
# SHARED CCFv3 100-um CORONAL BRAIN-SLICE OVERLAY ENGINE (NT & Receptor Maps)
# =============================================================================
def _load_ccf_slice_resources() -> Dict[str, object]:
    ccf_dir = next(p for p in slice_src.DEFAULT_CCF_DIR_CANDIDATES if p.exists())
    mask_dir = next(p for p in slice_src.DEFAULT_MASK_DIR_CANDIDATES if p.exists())
    tpl = slice_src.read_nrrd_fortran(ccf_dir / "average_template_100.nrrd").astype(np.float64)
    ann = slice_src.read_nrrd_fortran(ccf_dir / "annotation_100.nrrd").astype(np.int64)
    dmn = slice_src.read_nrrd_fortran(slice_src.locate_comp_nrrd(mask_dir, 0)) > 0
    ic1_mask = slice_src.read_nrrd_fortran(slice_src.locate_comp_nrrd(mask_dir, 1)) > 0

    tree = json.loads((BASE_DIR / "BRAIN_P_release/data/allen_structure_tree.json").read_text("utf-8"))
    nodes = tree["msg"][0] if isinstance(tree, dict) and "msg" in tree else tree
    id_to_path: Dict[int, List[str]] = {}
    acr_to_depth: Dict[str, int] = {}

    def walk(n: dict, anc: List[str], depth: int) -> None:
        cur = anc + [n["acronym"]]
        id_to_path[int(n["id"])] = cur
        acr_to_depth[n["acronym"]] = depth
        for ch in n.get("children", []):
            walk(ch, cur, depth + 1)

    if isinstance(nodes, list):
        for nd in nodes:
            walk(nd, [], 0)
    else:
        walk(nodes, [], 0)

    # Identify gray-matter voxels (exclude ventricles VS and fiber tracts) and Isocortex
    exclude_containers = {"VS", "fiber tracts"}
    gm_ids = set()
    iso_ids = set()
    for aid, path in id_to_path.items():
        if not any(x in exclude_containers for x in path):
            gm_ids.add(aid)
        if "Isocortex" in path:
            iso_ids.add(aid)
    iso_mask = np.isin(ann, list(iso_ids))

    # Build ultra-smooth whole-brain 3D Allen CCFv3 surface mesh (Huntenburg et al. 2021 style)
    brain_mask = ndi.binary_fill_holes(ndi.binary_closing(ann > 0, iterations=2))
    brain_vol = ndi.gaussian_filter(brain_mask.astype(np.float32), sigma=1.50)
    s_verts, s_faces, _, _ = marching_cubes(brain_vol, level=0.48, step_size=1)
    # World mm: X = AP (anterior=0 left -> posterior=13.2 right), Y = ML (-5.7..+5.7), Z = dorsal UP
    w_verts = np.column_stack([s_verts[:, 0] * 0.1, (s_verts[:, 2] - 57.0) * 0.1, (80.0 - s_verts[:, 1]) * 0.1])
    whole_mesh = Mesh([w_verts, s_faces])
    whole_mesh.clean().smooth(niter=40, pass_band=0.05).compute_normals()

    pts = whole_mesh.vertices.copy()
    nrms = whole_mesh.vertex_normals.copy()
    center = pts.mean(axis=0)
    out_sign = 1.0 if np.mean(np.sum(nrms * (pts - center), axis=1)) > 0 else -1.0
    out_nrms = nrms * out_sign

    # Precompute 3-depth mid-cortical voxel sampling coordinates for every surface vertex
    sample_coords = []
    for depth_mm in (0.20, 0.40, 0.65):
        pin = pts - out_nrms * depth_mm
        sample_coords.append(np.vstack([pin[:, 0] * 10.0, 80.0 - pin[:, 2] * 10.0, pin[:, 1] * 10.0 + 57.0]))

    # Helper to build smooth dashed 3D 0-mm cortical surface boundary contour actors for any ICA mask
    def _build_dashed_surface_actors(mask_vol: np.ndarray, color_rgb: Tuple[float, float, float], lw_val: float = 2.0) -> List[object]:
        m_iso = mask_vol & iso_mask
        m_lbl, _ = ndi.label(m_iso)
        m_sizes = np.bincount(m_lbl.ravel())
        m_sizes[0] = 0
        keep_l = np.where(m_sizes >= 0.15 * m_sizes.max())[0]
        m_clean = ndi.binary_opening(ndi.binary_closing(np.isin(m_lbl, keep_l), iterations=3), iterations=1)
        m_soft = ndi.gaussian_filter(m_clean.astype(np.float64), sigma=2.4)
        m_acc = np.zeros(len(pts), dtype=np.float64)
        for coords in sample_coords:
            m_acc = np.maximum(m_acc, ndi.map_coordinates(m_soft, coords, order=1, mode="constant", cval=0.0))
        iso_h = whole_mesh.clone()
        iso_h.vertices = pts + out_nrms * 0.016
        iso_h.pointdata["m"] = m_acc
        raw_i = iso_h.isolines(n=1, vmin=0.48, vmax=0.48)
        actors_out: List[object] = []
        for sl in raw_i.split():
            if sl.npoints < 45:
                continue
            sp = sl.vertices
            adj: Dict[int, List[int]] = {}
            for seg in sl.lines:
                for a_i, b_i in zip(seg[:-1], seg[1:]):
                    adj.setdefault(a_i, []).append(b_i)
                    adj.setdefault(b_i, []).append(a_i)
            visited = set()
            for start in sorted(adj.keys(), key=lambda u: len(adj[u])):
                if start in visited:
                    continue
                chain = [start]
                visited.add(start)
                cur = start
                while True:
                    nxts = [v for v in adj[cur] if v not in visited]
                    if not nxts:
                        break
                    cur = nxts[0]
                    visited.add(cur)
                    chain.append(cur)
                if len(chain) < 45:
                    continue
                is_closed = len(chain) > 3 and (start in adj[chain[-1]])
                arr = sp[chain]
                mode = "wrap" if is_closed else "nearest"
                sm = np.column_stack([ndi.gaussian_filter1d(arr[:, k], sigma=2.6, mode=mode) for k in range(3)])
                if is_closed:
                    sm = np.vstack([sm, sm[0]])
                seg_d = np.linalg.norm(np.diff(sm, axis=0), axis=1)
                s_arc = np.concatenate([[0.0], np.cumsum(seg_d)])
                if s_arc[-1] < 0.36:
                    continue
                u_arc = np.arange(0.0, s_arc[-1], 0.035)
                pts_u = np.column_stack([np.interp(u_arc, s_arc, sm[:, k]) for k in range(3)])
                dash_mm, gap_mm = 0.36, 0.22
                in_dash = np.mod(u_arc, dash_mm + gap_mm) <= dash_mm
                i_u = 0
                while i_u < len(u_arc) - 1:
                    if in_dash[i_u]:
                        j_u = i_u
                        while j_u < len(u_arc) and in_dash[j_u]:
                            j_u += 1
                        if j_u - i_u >= 2:
                            actors_out.append(Line(pts_u[i_u:j_u], c=color_rgb, lw=lw_val, alpha=0.78))
                        i_u = j_u
                    else:
                        i_u += 1
        return actors_out

    dmn_iso_actors = _build_dashed_surface_actors(dmn, (0.22, 0.25, 0.30), lw_val=2.0)
    ic1_iso_actors = _build_dashed_surface_actors(ic1_mask, (0.14, 0.34, 0.56), lw_val=2.0)

    # Precompute fixed tight crop boxes for dorsal and lateral views so all brains share exact scale
    focal = np.array([6.5, 0.0, 3.8])
    view_specs = {
        "dorsal": {
            "pos": np.array([6.5, 0.0, 28.0]),
            "viewup": (0, 1, 0),
            "lights": [
                ((4.0, -10.0, 28.0), 0.68),
                ((10.0, 12.0, 24.0), 0.45),
            ],
        },
        "lateral": {
            "pos": np.array([6.5, -28.0, 3.8]),
            "viewup": (0, 0, 1),
            "lights": [
                ((2.0, -26.0, 16.0), 0.68),
                ((12.0, -24.0, -4.0), 0.42),
            ],
        },
    }
    crop_boxes: Dict[str, Tuple[int, int, int, int]] = {}
    probe_mesh = whole_mesh.clone()
    probe_mesh.c((0.82, 0.82, 0.83)).lighting("default", ambient=0.58, diffuse=0.46, specular=0.06, specular_power=12)
    for vname, vs in view_specs.items():
        p_probe = Plotter(offscreen=True, bg="white", size=(1000, 700), axes=0)
        lights = [Light(pos=lp, focal_point=focal.tolist(), intensity=li) for lp, li in vs["lights"]]
        p_probe.show([probe_mesh, *lights], interactive=False, resetcam=True)
        cam = p_probe.camera
        cam.SetPosition(*vs["pos"].tolist())
        cam.SetFocalPoint(*focal.tolist())
        cam.SetViewUp(*vs["viewup"])
        cam.SetParallelProjection(True)
        p_probe.reset_clipping_range()
        cam.SetParallelScale(6.2)
        p_probe.render()
        arr_p = p_probe.screenshot(asarray=True, scale=2)
        p_probe.close()
        nonwhite = np.any(arr_p[:, :, :3] < 252, axis=2)
        ys, xs = np.where(nonwhite)
        pad_y, pad_x = 24, 28
        crop_boxes[vname] = (
            max(0, int(ys.min()) - pad_y),
            min(arr_p.shape[0], int(ys.max()) + pad_y),
            max(0, int(xs.min()) - pad_x),
            min(arr_p.shape[1], int(xs.max()) + pad_x),
        )

    # Enforce shared horizontal crop across dorsal and lateral so both views share identical pixel width and A-P alignment
    x0_sh = min(crop_boxes["dorsal"][2], crop_boxes["lateral"][2])
    x1_sh = max(crop_boxes["dorsal"][3], crop_boxes["lateral"][3])
    crop_boxes["dorsal"] = (crop_boxes["dorsal"][0], crop_boxes["dorsal"][1], x0_sh, x1_sh)
    crop_boxes["lateral"] = (crop_boxes["lateral"][0], crop_boxes["lateral"][1], x0_sh, x1_sh)

    return {
        "tpl": tpl,
        "ann": ann,
        "dmn": dmn,
        "id_to_path": id_to_path,
        "acr_to_depth": acr_to_depth,
        "gm_ids": gm_ids,
        "iso_mask": iso_mask,
        "whole_mesh": whole_mesh,
        "sample_coords": sample_coords,
        "dmn_iso_actors": dmn_iso_actors,
        "ic1_iso_actors": ic1_iso_actors,
        "focal": focal,
        "view_specs": view_specs,
        "crop_boxes": crop_boxes,
    }


def _render_huntenburg_surface_views(
    ccf_res: Dict[str, object],
    val_map_z: Dict[str, float],
    cmap: mpl.colors.Colormap,
    vmin: float = -2.0,
    vmax: float = 2.0,
    smooth_sigma: float = 2.6,
    bipolar_contours: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render Huntenburg et al. (2021) style smooth 3D whole-brain surface overlays (dorsal, lateral)."""
    ann = ccf_res["ann"]
    iso_mask = ccf_res["iso_mask"]
    id_to_path = ccf_res["id_to_path"]
    whole_mesh: Mesh = ccf_res["whole_mesh"]
    sample_coords: List[np.ndarray] = ccf_res["sample_coords"]
    dmn_iso_actors: List[object] = ccf_res["dmn_iso_actors"]
    ic1_iso_actors: List[object] = ccf_res.get("ic1_iso_actors", [])
    overlay_actors = (dmn_iso_actors + ic1_iso_actors) if bipolar_contours else dmn_iso_actors
    focal: np.ndarray = ccf_res["focal"]
    view_specs: dict = ccf_res["view_specs"]
    crop_boxes: dict = ccf_res["crop_boxes"]

    # Map measured isocortical regions -> z-scores and apply masked normalized Gaussian smoothing
    val_vol = np.full(ann.shape, np.nan, dtype=np.float64)
    for aid in np.unique(ann[iso_mask]):
        aid_i = int(aid)
        if aid_i == 0:
            continue
        for acr in reversed(id_to_path.get(aid_i, [])):
            if acr in val_map_z:
                val_vol[ann == aid_i] = val_map_z[acr]
                break

    meas_mask = np.isfinite(val_vol) & iso_mask
    num = ndi.gaussian_filter(np.where(meas_mask, val_vol, 0.0), sigma=smooth_sigma)
    den = ndi.gaussian_filter(meas_mask.astype(np.float64), sigma=smooth_sigma)
    smooth_val = np.where(den > 1e-4, num / np.maximum(den, 1e-4), np.nan)
    meas_soft = ndi.gaussian_filter(meas_mask.astype(np.float64), sigma=1.15)
    meas_f = meas_mask.astype(np.float64)
    smooth_val_z = np.nan_to_num(smooth_val, nan=0.0)

    n_pts = whole_mesh.npoints
    val_acc = np.zeros(n_pts, dtype=np.float64)
    w_acc = np.zeros(n_pts, dtype=np.float64)
    m_acc = np.zeros(n_pts, dtype=np.float64)
    for coords in sample_coords:
        mv = ndi.map_coordinates(meas_soft, coords, order=1, mode="constant", cval=0.0)
        sv = ndi.map_coordinates(smooth_val_z, coords, order=1, mode="constant", cval=0.0)
        vv = np.maximum(ndi.map_coordinates(meas_f, coords, order=1, mode="constant", cval=0.0), 0.0)
        val_acc += sv * vv
        w_acc += vv
        m_acc = np.maximum(m_acc, mv)

    vert_val = np.where(w_acc > 0.05, val_acc / np.maximum(w_acc, 1e-6), np.nan)
    w_col = np.clip((m_acc - 0.32) / 0.34, 0.0, 1.0)
    w_col = np.where(np.isfinite(vert_val), w_col, 0.0)

    base_gray = np.array([0.82, 0.82, 0.83])
    normed = np.clip((np.nan_to_num(vert_val, nan=0.0) - vmin) / (vmax - vmin), 0.0, 1.0)
    mapped_rgb = cmap(normed)[:, :3]
    final_rgb = (1.0 - w_col[:, None]) * base_gray[None, :] + w_col[:, None] * mapped_rgb

    mesh_draw = whole_mesh.clone()
    mesh_draw.pointcolors = np.column_stack([
        np.clip(final_rgb * 255.0, 0, 255).astype(np.uint8),
        np.full(n_pts, 255, dtype=np.uint8),
    ])
    mesh_draw.lighting("default", ambient=0.58, diffuse=0.46, specular=0.06, specular_power=12)

    imgs = {}
    for vname in ("dorsal", "lateral"):
        vs = view_specs[vname]
        y0, y1, x0, x1 = crop_boxes[vname]
        plt3d = Plotter(offscreen=True, bg="white", size=(1000, 700), axes=0)
        lights = [Light(pos=lp, focal_point=focal.tolist(), intensity=li) for lp, li in vs["lights"]]
        plt3d.show([mesh_draw, *overlay_actors, *lights], interactive=False, resetcam=True)
        cam = plt3d.camera
        cam.SetPosition(*vs["pos"].tolist())
        cam.SetFocalPoint(*focal.tolist())
        cam.SetViewUp(*vs["viewup"])
        cam.SetParallelProjection(True)
        plt3d.reset_clipping_range()
        cam.SetParallelScale(6.2)
        plt3d.render()
        arr = plt3d.screenshot(asarray=True, scale=2)
        plt3d.close()
        imgs[vname] = arr[y0:y1, x0:x1, :3]

    return imgs["dorsal"], imgs["lateral"]


def _render_ccf_coronal_overlay(
    ax: plt.Axes,
    ccf_res: Dict[str, object],
    ap_idx: int,
    val_map_z: Dict[str, float],
    cmap: mpl.colors.Colormap,
    vmin: float = -2.0,
    vmax: float = 2.0,
    alpha_overlay: float = 0.72,
    contour_lw: float = 0.75,
) -> None:
    tpl_sl = ccf_res["tpl"][ap_idx]
    ann_sl = ccf_res["ann"][ap_idx]
    dmn_sl = ccf_res["dmn"][ap_idx]
    id_to_path = ccf_res["id_to_path"]
    gm_ids = ccf_res["gm_ids"]

    brain = ann_sl > 0
    ys, xs = np.where(brain)
    y0, y1 = max(0, ys.min() - 2), min(ann_sl.shape[0], ys.max() + 3)
    x0, x1 = max(0, xs.min() - 2), min(ann_sl.shape[1], xs.max() + 3)

    tpl_c = tpl_sl[y0:y1, x0:x1]
    ann_c = ann_sl[y0:y1, x0:x1]
    dmn_c = (dmn_sl[y0:y1, x0:x1]) & (ann_c > 0)
    br_c = ann_c > 0

    # Map region acronyms -> z-scores (gray-matter regions only)
    val_c = np.full(ann_c.shape, np.nan, dtype=np.float64)
    for aid in np.unique(ann_c):
        aid_i = int(aid)
        if aid_i == 0 or aid_i not in gm_ids:
            continue
        for acr in reversed(id_to_path.get(aid_i, [])):
            if acr in val_map_z:
                val_c[ann_c == aid_i] = val_map_z[acr]
                break

    # Upsample 3x for razor-sharp print rendering
    up = 3
    tpl_hi = zoom(tpl_c, up, order=3)
    br_hi = zoom(br_c.astype(np.float64), up, order=1) > 0.5
    val_hi = np.repeat(np.repeat(val_c, up, axis=0), up, axis=1)
    dmn_hi = zoom(dmn_c.astype(np.float64), up, order=1) > 0.5

    # Normalize anatomical template cleanly inside brain
    bvals = tpl_hi[br_hi]
    p1, p99 = np.percentile(bvals, [1, 99.2])
    gray = np.clip((tpl_hi - p1) / max(p99 - p1, 1e-6), 0.0, 1.0)
    # Slight luminance lift so dark cortex still shows color cleanly
    gray = 0.14 + 0.80 * gray

    rgba = np.ones((tpl_hi.shape[0], tpl_hi.shape[1], 4), dtype=np.float64)
    for ch in range(3):
        rgba[br_hi, ch] = gray[br_hi]

    valid = br_hi & np.isfinite(val_hi)
    if valid.any():
        normed = np.clip((val_hi[valid] - vmin) / (vmax - vmin), 0.0, 1.0)
        cols = cmap(normed)[:, :3]
        g_v = gray[valid, None]
        # Multiply/blend so anatomical texture shows subtly through the overlay
        blended = (1.0 - alpha_overlay) * g_v + alpha_overlay * (cols * (0.58 + 0.42 * g_v))
        rgba[valid, :3] = np.clip(blended, 0.0, 1.0)

    ax.imshow(rgba, origin="upper", interpolation="bilinear")

    # Subtle outer brain silhouette
    for path in find_contours(br_hi.astype(np.float64), 0.5):
        ax.plot(path[:, 1], path[:, 0], color="#444444", linewidth=0.42, zorder=3)

    # Crisp 0-mm Whitesell DMN functional boundary contour
    for path in find_contours(dmn_hi.astype(np.float64), 0.5):
        ax.plot(path[:, 1], path[:, 0], color="#111111", linewidth=contour_lw, zorder=4)

    ax.set_aspect("equal")
    ax.axis("off")


def _build_z_region_map(df: pd.DataFrame, col: str, acr_to_depth: Dict[str, int]) -> Dict[str, float]:
    sub = df[["region", col]].dropna()
    sub = sub[sub["region"].map(lambda x: acr_to_depth.get(x, 99) >= 4)]
    vals = sub[col].to_numpy(dtype=np.float64)
    mu, sd = float(np.mean(vals)), float(np.std(vals))
    if sd < 1e-12:
        sd = 1.0
    return {str(r): float((v - mu) / sd) for r, v in zip(sub["region"], vals)}


# =============================================================================
# FIGURE 5: Whole-Brain 3D Surface NT/Receptor Maps, 13 Networks & Gradients
# =============================================================================
def build_fig5(ccf_res: Dict[str, object]) -> None:
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 158 / 25.4), facecolor="white")
    y0_d, y1_d, _, _ = ccf_res["crop_boxes"]["dorsal"]
    y0_l, y1_l, _, _ = ccf_res["crop_boxes"]["lateral"]
    h_d, h_l = float(y1_d - y0_d), float(y1_l - y0_l)
    top_gs = gridspec.GridSpec(
        2, 4, width_ratios=[1, 1, 1, 0.14], height_ratios=[h_d, h_l],
        wspace=0.06, hspace=0.05,
        left=0.052, right=0.972, top=0.955, bottom=0.520,
    )
    bot_gs = gridspec.GridSpec(
        1, 2, width_ratios=[1.00, 1.32], wspace=0.38,
        left=0.078, right=0.982, top=0.445, bottom=0.065,
    )

    # Panel a: 2 (Dorsal, Lateral) x 3 Smooth 3D Cortical Surface Maps (S-A Hierarchy & Receptor Context; IC1 & IC0 Contours)
    rhier = pd.read_csv(WB_DIR / "03_boundary_hierarchy_gradients/region_cortical_hierarchy_proxy_table_v2.csv")
    rrec = pd.read_csv(BASE_DIR / "dmn_neurotransmitter_distribution_outputs_v2_statsfix/05_receptor_transporter_stability/receptor_transporter_family_module_scores.csv")
    acr_depth = ccf_res["acr_to_depth"]

    surf_specs = [
        ("S–A hierarchy", _build_z_region_map(rhier, "cortical_hierarchy_proxy", acr_depth), DEEP_BLUE),
        ("Glutamate rec.", _build_z_region_map(rrec, "glutamate_module_score", acr_depth), BURNT_RUST),
        ("Serotonin rec.", _build_z_region_map(rrec, "serotonin_module_score", acr_depth), WARM_AMBER),
    ]

    for ci, (rlab, zmap, rcol) in enumerate(surf_specs):
        img_d, img_l = _render_huntenburg_surface_views(ccf_res, zmap, CMAP_DIV, vmin=-2.0, vmax=2.0, bipolar_contours=True)
        ax_d = fig.add_subplot(top_gs[0, ci])
        ax_d.imshow(img_d, interpolation="bilinear")
        ax_d.axis("off")
        ax_d.text(0.50, 1.03, rlab, transform=ax_d.transAxes, ha="center", va="bottom",
                  fontsize=6.5, fontweight="bold", color=rcol)
        if ci == 0:
            add_panel_label(ax_d, "a", x=-0.12, y=1.08)
            ax_d.text(-0.06, 0.50, "Dorsal", transform=ax_d.transAxes, ha="right", va="center",
                      fontsize=5.8, color=MID_GRAY, rotation=90)

        ax_l = fig.add_subplot(top_gs[1, ci])
        ax_l.imshow(img_l, interpolation="bilinear")
        ax_l.axis("off")
        if ci == 0:
            ax_l.text(-0.06, 0.50, "Lateral", transform=ax_l.transAxes, ha="right", va="center",
                      fontsize=5.8, color=MID_GRAY, rotation=90)

    cax = fig.add_subplot(top_gs[:, 3])
    cax.axis("off")
    cb_ax = cax.inset_axes([0.14, 0.14, 0.34, 0.72])
    sm = mpl.cm.ScalarMappable(norm=Normalize(-2.0, 2.0), cmap=CMAP_DIV)
    cb = fig.colorbar(sm, cax=cb_ax)
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.ax.tick_params(labelsize=5.4, length=2)
    cb.set_label("Regional score (z)", fontsize=5.8)
    cb.outline.set_linewidth(0.5)

    # Panel b: 13-Network Gene Predictability (5 Empirical ICA Highlighted Symmetrically vs 8 Atlas Proxies)
    ax_b = fig.add_subplot(bot_gs[0])
    add_panel_label(ax_b, "b", x=-0.24, y=1.03)

    net_df = pd.read_csv(WB_DIR / "01_network_gene_encoding_map/network_gene_predictability_summary_v2.csv")
    net_df = net_df.sort_values("spatial_block_2mm", ascending=True).reset_index(drop=True)
    yb = np.arange(len(net_df))
    ax_b.axvline(0.0, color=CHARCOAL, linewidth=0.6, linestyle="--")

    for yi, (_, r) in zip(yb, net_df.iterrows()):
        v_blk = float(r["spatial_block_2mm"])
        v_fam = float(r["leave_region_family_out"])
        v_rnd = float(r["random_5fold"])
        ax_b.plot([min(v_blk, v_fam), max(v_blk, v_fam, v_rnd)], [yi, yi], color="#DCDCDC", linewidth=1.0, zorder=1)
        ax_b.scatter([v_rnd], [yi], s=17, marker="D", color="#CFCFCF", edgecolor=MID_GRAY, linewidth=0.4, zorder=2)
        ax_b.scatter([v_fam], [yi], s=20, marker="s", color=WARM_AMBER, edgecolor=BURNT_RUST, linewidth=0.45, zorder=3)
        is_ica = "ICA" in str(r["network_source"])
        ax_b.scatter([v_blk], [yi], s=26 if is_ica else 22, marker="o",
                     color=DEEP_BLUE if is_ica else LIGHT_BLUE,
                     edgecolor=CHARCOAL, linewidth=0.45, zorder=4)

    nice_net = {
        "Whitesell_IC_comp_0": "IC0 (DMN)", "Whitesell_IC_comp_1": "IC1 (SSp)",
        "Whitesell_IC_comp_2": "IC2 (MO)", "Whitesell_IC_comp_3": "IC3 (VIS)",
        "Whitesell_IC_comp_4": "IC4 (Mix)", "Atlas_DMN_prior": "Atlas DMN",
        "Atlas_sensorimotor": "Sensorimotor", "Atlas_visual": "Visual",
        "Atlas_auditory": "Auditory", "Atlas_hippocampal": "Hippocampal",
        "Atlas_thalamic": "Thalamic", "Atlas_striatal": "Striatal",
        "Atlas_control_salience_frontal": "Frontal/ctrl",
    }
    ax_b.set_yticks(yb)
    yt_objs = ax_b.set_yticklabels([nice_net.get(x, x) for x in net_df["network_id"]], fontsize=5.8)
    for lbl_obj, (_, r) in zip(yt_objs, net_df.iterrows()):
        if "ICA" in str(r["network_source"]):
            lbl_obj.set_fontweight("bold")
            lbl_obj.set_color(DEEP_BLUE)
    ax_b.set_xlim(-0.14, 0.74)
    ax_b.set_xlabel(r"Gene-to-network CV $R^2$", fontsize=6.4)
    clean_axes(ax_b)
    leg_b = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=DEEP_BLUE, markeredgecolor=CHARCOAL, markersize=4.2, label="Spatial block (5-ICA)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=WARM_AMBER, markeredgecolor=BURNT_RUST, markersize=3.8, label="Leave family"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#CFCFCF", markeredgecolor=MID_GRAY, markersize=3.7, label="Random 5-fold"),
    ]
    ax_b.legend(handles=leg_b, loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, fontsize=4.9, handletextpad=0.22)

    # Panel c: Symmetric 5-ICA Boundary-Hierarchy Molecular Gradient Matrix (14 x 7, Spatial-Block FDR)
    ax_c = fig.add_subplot(bot_gs[1])
    add_panel_label(ax_c, "c", x=-0.18, y=1.03)

    bh5 = pd.read_csv(PLANB_DIR / "planB_fig5_5ica_boundary_gradients.csv")
    pred_cols = [
        ("cortical_hierarchy_proxy", "S–A"),
        ("Whitesell_IC_comp_1_signed_distance_to_boundary_mm", "IC1"),
        ("Whitesell_IC_comp_2_signed_distance_to_boundary_mm", "IC2"),
        ("Whitesell_IC_comp_3_signed_distance_to_boundary_mm", "IC3"),
        ("Whitesell_IC_comp_4_signed_distance_to_boundary_mm", "IC4"),
        ("Whitesell_IC_comp_0_signed_distance_to_boundary_mm", "IC0"),
        ("Atlas_sensorimotor_signed_distance_to_boundary_mm", "SMN"),
    ]
    targ_rows = [
        ("comp_1_molecular_axis", "IC1 axis"), ("comp_2_molecular_axis", "IC2 axis"),
        ("comp_3_molecular_axis", "IC3 axis"), ("comp_4_molecular_axis", "IC4 axis"),
        ("comp_0_molecular_axis", "IC0 axis"),
        ("EI_cell_ratio", "E/I ratio"), ("L5_IT_fraction", "L5 IT"),
        ("L6_CT_fraction", "L6 CT"), ("Pvalb_fraction", "Pvalb"), ("Sst_fraction", "Sst"),
        ("glutamate_module_score", "Glut rec."), ("gaba_module_score", "GABA rec."),
        ("serotonin_module_score", "Sero rec."), ("dopamine_module_score", "Dopa rec."),
    ]
    index = pd.MultiIndex.from_product([[t for t, _ in targ_rows], [p for p, _ in pred_cols]])
    results = bh5.set_index(["target", "predictor"], verify_integrity=True).loc[index]
    if results[["spearman_r", "block_mean_rho", "q_block", "q_moran_3d"]].isna().any().any():
        raise ValueError("Missing regional, whole-block mean or Moran result for Fig. S7c.")
    shape = (len(targ_rows), len(pred_cols))
    mat_bh = results["spearman_r"].to_numpy().reshape(shape)
    sig_bh = results["q_block"].to_numpy().reshape(shape) < 0.05

    im_c = ax_c.imshow(mat_bh, cmap=CMAP_DIV, vmin=-0.80, vmax=0.80, aspect="auto")
    for i in range(mat_bh.shape[0]):
        for j in range(mat_bh.shape[1]):
            v = mat_bh[i, j]
            st = "*" if sig_bh[i, j] else ""
            tc = "white" if abs(v) > 0.48 else CHARCOAL
            ax_c.text(j, i, f"{v:+.2f}{st}", ha="center", va="center", fontsize=4.9,
                      fontweight="bold" if st else "normal", color=tc)
    ax_c.axhline(4.5, color="white", linewidth=1.2)
    ax_c.axhline(9.5, color="white", linewidth=1.2)
    ax_c.set_xticks(range(len(pred_cols)))
    ax_c.set_xticklabels([x[1] for x in pred_cols], fontsize=5.8)
    ax_c.set_yticks(range(len(targ_rows)))
    ax_c.set_yticklabels([x[1] for x in targ_rows], fontsize=5.6)
    for sp in ax_c.spines.values():
        sp.set_visible(False)
    ax_c.tick_params(length=0)
    cbar_c = fig.colorbar(im_c, ax=ax_c, fraction=0.038, pad=0.025)
    cbar_c.set_label(r"Regional Spearman $\rho$", fontsize=5.8)
    cbar_c.ax.tick_params(labelsize=5.3, length=2)
    cbar_c.outline.set_linewidth(0.5)

    save_figure(fig, "FigS3_WholeBrain_13Networks_NT_Surface_and_Boundary_Gradients")


# =============================================================================
# FIGURE S3: Smooth 3D Surface Atlas of NT Phenotypes & Receptors (Huntenburg)
# =============================================================================
def build_figs3(ccf_res: Dict[str, object]) -> None:
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 146 / 25.4), facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.0, 1.0], hspace=0.20,
        left=0.032, right=0.972, top=0.945, bottom=0.030,
    )

    rloo = pd.read_csv(BASE_DIR / "dmn_neurotransmitter_distribution_outputs_v2_statsfix/02_leave_one_nt_out_similarity/region_leave_one_nt_out_similarity.csv")
    rrec = pd.read_csv(BASE_DIR / "dmn_neurotransmitter_distribution_outputs_v2_statsfix/05_receptor_transporter_stability/receptor_transporter_family_module_scores.csv")
    acr_depth = ccf_res["acr_to_depth"]

    def _draw_duo_grid(parent_spec, specs, panel_letter: str, cb_label: str) -> None:
        sub = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=parent_spec, width_ratios=[1, 1, 0.10], wspace=0.08, hspace=0.22)
        for idx_m, (rlab, zmap, rcol) in enumerate(specs):
            ri, ci = divmod(idx_m, 2)
            duo_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=sub[ri, ci], width_ratios=[1.0, 1.0], wspace=0.04)
            img_d, img_l = _render_huntenburg_surface_views(ccf_res, zmap, CMAP_DIV, vmin=-2.0, vmax=2.0)
            ax_d = fig.add_subplot(duo_gs[0, 0])
            ax_d.imshow(img_d, interpolation="bilinear")
            ax_d.axis("off")
            ax_l = fig.add_subplot(duo_gs[0, 1])
            ax_l.imshow(img_l, interpolation="bilinear")
            ax_l.axis("off")
            if idx_m == 0:
                add_panel_label(ax_d, panel_letter, x=-0.08, y=1.14)
            # Centered label spanning across the paired [Dorsal | Lateral] Huntenburg duo
            ax_d.text(1.02, 1.04, rlab, transform=ax_d.transAxes, ha="center", va="bottom",
                      fontsize=6.4, fontweight="bold", color=rcol)

        cax = fig.add_subplot(sub[:, 2])
        cax.axis("off")
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-2.0, 2.0), cmap=CMAP_DIV),
                          cax=cax.inset_axes([0.14, 0.14, 0.36, 0.72]))
        cb.set_ticks([-2, -1, 0, 1, 2])
        cb.ax.tick_params(labelsize=5.4, length=2)
        cb.set_label(cb_label, fontsize=5.8)
        cb.outline.set_linewidth(0.5)

    nt_specs = [
        ("Glut (NT)", _build_z_region_map(rloo, "Glut", acr_depth), DEEP_BLUE),
        ("GABA (NT)", _build_z_region_map(rloo, "GABA", acr_depth), STEEL_BLUE),
        ("Dopa (NT)", _build_z_region_map(rloo, "Dopa", acr_depth), WARM_AMBER),
        ("Chol (NT)", _build_z_region_map(rloo, "Chol", acr_depth), BURNT_RUST),
    ]
    _draw_duo_grid(outer[0], nt_specs, "a", "NT phenotype (z)")

    rec_specs = [
        ("GABA rec.", _build_z_region_map(rrec, "gaba_module_score", acr_depth), DEEP_BLUE),
        ("Dopa rec.", _build_z_region_map(rrec, "dopamine_module_score", acr_depth), STEEL_BLUE),
        ("Chol rec.", _build_z_region_map(rrec, "cholinergic_module_score", acr_depth), WARM_AMBER),
        ("Adren rec.", _build_z_region_map(rrec, "adrenergic_noradrenergic_module_score", acr_depth), BURNT_RUST),
    ]
    _draw_duo_grid(outer[1], rec_specs, "b", "Receptor module (z)")

    save_figure(fig, "FigS4_NT_and_Receptor_3D_Surface_Atlas")


# =============================================================================
# FIGURE S4: Receptor/NT Spatial-Nulls, Hub, Disease Seeds & Exploratory FC
# =============================================================================
def build_figs4() -> None:
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 166 / 25.4), facecolor="white")
    outer = gridspec.GridSpec(
        3, 1, height_ratios=[1.05, 1.08, 0.94], hspace=0.42,
        left=0.088, right=0.985, top=0.965, bottom=0.062,
    )
    mid_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.12, 1.0], wspace=0.46)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], width_ratios=[1.22, 0.90], wspace=0.46)

    # Panel a: 8 Receptor Modules x 13 Networks Heatmap
    ax_a = fig.add_subplot(outer[0])
    add_panel_label(ax_a, "a", x=-0.10, y=1.03)

    rm = pd.read_csv(NT_JOINT_DIR / "receptor_network_module_associations.csv")
    rm_f = rm[rm["target_metric"] == "network_fraction"]
    net_ord_c = [
        ("Whitesell_IC_comp_0", "IC0 (DMN)"), ("Whitesell_IC_comp_1", "IC1"),
        ("Whitesell_IC_comp_2", "IC2"), ("Whitesell_IC_comp_3", "IC3"),
        ("Whitesell_IC_comp_4", "IC4"), ("Atlas_DMN_prior", "DMN*"),
        ("Atlas_control_salience_frontal", "Ctrl"), ("Atlas_sensorimotor", "SMN"),
        ("Atlas_visual", "VIS"), ("Atlas_auditory", "AUD"),
        ("Atlas_hippocampal", "HIP"), ("Atlas_thalamic", "TH"), ("Atlas_striatal", "STR"),
    ]
    mod_ord_c = [
        ("glutamatergic", "Glutamate"), ("gaba_glycine", "GABA/Gly"),
        ("dopaminergic", "Dopamine"), ("serotonergic", "Serotonin"),
        ("cholinergic", "Cholinergic"), ("adrenergic", "Adrenergic"),
        ("histaminergic", "Histamine"), ("global_mean", "Global mean"),
    ]
    mat_a = np.zeros((len(mod_ord_c), len(net_ord_c)))
    sig_a = np.zeros_like(mat_a, dtype=bool)
    for i, (m_id, _) in enumerate(mod_ord_c):
        for j, (n_id, _) in enumerate(net_ord_c):
            sr = rm_f[(rm_f["receptor_transporter_module"] == m_id) & (rm_f["network_id"] == n_id)]
            if len(sr):
                mat_a[i, j] = float(sr["spearman_r"].iloc[0])
                sig_a[i, j] = str(sr["association_class"].iloc[0]) == "spatial_block_supported"

    im_a = ax_a.imshow(mat_a, cmap=CMAP_DIV, vmin=-0.65, vmax=0.65, aspect="auto")
    ax_a.axvline(4.5, color=CHARCOAL, linewidth=1.0)
    for i in range(mat_a.shape[0]):
        for j in range(mat_a.shape[1]):
            v = mat_a[i, j]
            st = "*" if sig_a[i, j] else ""
            tc = "white" if abs(v) > 0.42 else CHARCOAL
            ax_a.text(j, i, f"{v:+.2f}{st}" if abs(v) >= 0.005 else "0.00", ha="center", va="center",
                      fontsize=4.9, fontweight="bold" if st else "normal", color=tc)
    ax_a.set_xticks(range(len(net_ord_c)))
    ax_a.set_xticklabels([x[1] for x in net_ord_c], fontsize=5.8)
    ax_a.set_yticks(range(len(mod_ord_c)))
    ax_a.set_yticklabels([x[1] for x in mod_ord_c], fontsize=5.9)
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    ax_a.tick_params(length=0)
    cbar_a = fig.colorbar(im_a, ax=ax_a, fraction=0.025, pad=0.02)
    cbar_a.set_label(r"Spearman $\rho$", fontsize=5.8)
    cbar_a.ax.tick_params(labelsize=5.3, length=2)
    cbar_a.outline.set_linewidth(0.5)

    # Panel b: 9 Single NT Maps x 5 Whitesell ICA Networks (Spatial-Null Audit)
    ax_b = fig.add_subplot(mid_gs[0])
    add_panel_label(ax_b, "b", x=-0.20, y=1.05)

    nt_df = pd.read_csv(NT_JOINT_DIR / "network_nt_spatial_null_associations.csv")
    nt_f = nt_df[nt_df["target_metric"] == "network_fraction"]
    nt_ord = ["Glut", "GABA", "Glut-GABA", "Dopa", "Chol", "Hist", "Sero", "Nora", "GABA-Glyc"]
    low_cov = {"Hist", "Sero", "Nora", "GABA-Glyc"}
    ica_ord = ["Whitesell_IC_comp_0", "Whitesell_IC_comp_1", "Whitesell_IC_comp_2", "Whitesell_IC_comp_3", "Whitesell_IC_comp_4"]
    ica_lbl = ["IC0", "IC1", "IC2", "IC3", "IC4"]

    mat_nt = np.full((len(nt_ord), len(ica_ord)), np.nan)
    ord_sig = np.zeros_like(mat_nt, dtype=bool)
    sp_sig = np.zeros_like(mat_nt, dtype=bool)
    for i, nt_m in enumerate(nt_ord):
        for j, ic_n in enumerate(ica_ord):
            sr = nt_f[(nt_f["neurotransmitter"] == nt_m) & (nt_f["network_id"] == ic_n)]
            if len(sr):
                mat_nt[i, j] = float(sr["spearman_r"].iloc[0])
                ord_sig[i, j] = float(sr["ordinary_q"].iloc[0]) < 0.05
                sp_sig[i, j] = str(sr["association_class"].iloc[0]) == "spatial_block_supported"

    im_b = ax_b.imshow(mat_nt, cmap=CMAP_DIV, vmin=-0.75, vmax=0.75, aspect="auto")
    for i in range(len(nt_ord)):
        for j in range(len(ica_ord)):
            v = mat_nt[i, j]
            if np.isfinite(v):
                mk = "*" if sp_sig[i, j] else ("°" if ord_sig[i, j] else "")
                tc = "white" if abs(v) > 0.48 else CHARCOAL
                ax_b.text(j, i, f"{v:+.2f}{mk}", ha="center", va="center", fontsize=4.6,
                          fontweight="bold" if mk == "*" else "normal", color=tc)
    ax_b.set_xticks(range(len(ica_ord)))
    ax_b.set_xticklabels(ica_lbl, fontsize=5.8)
    ax_b.set_yticks(range(len(nt_ord)))
    ax_b.set_yticklabels([f"{n}†" if n in low_cov else n for n in nt_ord], fontsize=5.6)
    for sp in ax_b.spines.values():
        sp.set_visible(False)
    ax_b.tick_params(length=0)
    cbar_b = fig.colorbar(im_b, ax=ax_b, fraction=0.052, pad=0.03)
    cbar_b.set_label(r"Spearman $\rho$", fontsize=5.6)
    cbar_b.ax.tick_params(labelsize=5.1, length=2)
    cbar_b.outline.set_linewidth(0.5)

    # Panel c: 83-Region SC Hubness vs Modeling Vulnerability Proxy
    ax_c = fig.add_subplot(mid_gs[1])
    add_panel_label(ax_c, "c", x=-0.18, y=1.05)

    hub = pd.read_csv(WB_DIR / "04_hub_vulnerability/hub_vulnerability_region_table_v2.csv")
    class_style = [
        ("non_hub", "Non-hub", STEEL_BLUE, 16, "o"),
        ("provincial_hub", "Provincial hub", WARM_AMBER, 24, "s"),
        ("connector_hub", "Connector hub", BURNT_RUST, 32, "D"),
    ]
    for ck, clab, ccol, csz, cmk in class_style:
        sub_h = hub[hub["hub_class"] == ck]
        ax_c.scatter(sub_h["hubness_index"], sub_h["vulnerability_index"], s=csz, marker=cmk,
                     color=ccol, edgecolor="white", linewidth=0.45, alpha=0.92, label=clab, zorder=4 if ck != "non_hub" else 2)

    lbl_hub = {"AAA": (-18, 2), "SSp-ll": (4, 1), "NLOT": (-22, -4), "AIv": (4, -3), "CLA": (4, 2)}
    for _, r in hub.iterrows():
        if r["region"] in lbl_hub:
            dx, dy = lbl_hub[r["region"]]
            ax_c.annotate(r["region"], (r["hubness_index"], r["vulnerability_index"]),
                          xytext=(dx, dy), textcoords="offset points", fontsize=5.1, color=CHARCOAL)
    ax_c.set_xlabel("SC hubness index")
    ax_c.set_ylabel("Vulnerability proxy")
    clean_axes(ax_c)
    ax_c.legend(loc="lower right", frameon=False, fontsize=5.0, handletextpad=0.2)

    # Panel d: 9 Exploratory Disease Seed Sets Coverage Audit
    ax_d = fig.add_subplot(bot_gs[0])
    add_panel_label(ax_d, "d", x=-0.24, y=1.05)

    ds = pd.read_csv(WB_DIR / "05_disease_risk_enrichment/disease_seed_gene_module_enrichment_v2.csv")
    ds_g = ds.groupby("gene_set", as_index=False).agg(
        seed=("seed_gene_count", "first"),
        det=("detected_in_1122_modules", "first"),
        frac=("detectability_fraction", "first"),
    ).sort_values("frac", ascending=True).reset_index(drop=True)

    nice_ds = {
        "AD_neurodegeneration_seed": "AD neurodegen.",
        "autism_neurodevelopment_seed": "Autism neurodev.",
        "depression_stress_monoamine_seed": "Depression/monoam.",
        "immune_microglia_seed": "Immune/microglia",
        "myelin_oligodendrocyte_seed": "Myelin/oligo.",
        "schizophrenia_synaptic_seed": "Schiz. synaptic",
        "sleep_circadian_seed": "Sleep/circadian",
        "synaptic_plasticity_seed": "Synaptic plast.",
        "vascular_endothelial_seed": "Vascular/endoth.",
    }
    yd = np.arange(len(ds_g))
    pcts = ds_g["frac"].to_numpy() * 100.0
    cols_ds = [STEEL_BLUE if p > 0 else NULL_GRAY for p in pcts]
    ax_d.barh(yd, pcts, height=0.62, color=cols_ds, edgecolor=CHARCOAL, linewidth=0.45)
    for yi, (_, r) in zip(yd, ds_g.iterrows()):
        p = float(r["frac"]) * 100.0
        ax_d.text(p + 2.2, yi, f"{int(r['det'])}/{int(r['seed'])}", va="center", ha="left", fontsize=5.2, color=MID_GRAY)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([nice_ds.get(x, x) for x in ds_g["gene_set"]], fontsize=5.6)
    ax_d.set_xlim(0, 108)
    ax_d.set_xlabel("MERFISH panel coverage (%)")
    clean_axes(ax_d)

    # Panel e: Exploratory Single-Subject FC Multi-Modal Constraint
    ax_e = fig.add_subplot(bot_gs[1])
    add_panel_label(ax_e, "e", x=-0.22, y=1.05)

    perm_df = pd.read_csv(WB_DIR / "02_molecular_connectivity_constraint/molecular_constraint_permutation_summary_v2.csv")
    sims_e = [("molecular_similarity", "Mol."), ("cell_type_similarity", "Cell"), ("receptor_module_similarity", "Rec.")]
    xe = np.arange(len(sims_e))
    sim_cols_e = [DEEP_BLUE, STEEL_BLUE, WARM_AMBER]
    sub_fc = perm_df[perm_df["response"] == "fc_fisher_z"].set_index("similarity")
    vals_fc = [float(sub_fc.loc[s[0], "node_label_delta_adj_r2"]) for s in sims_e]
    pvs_fc = [float(sub_fc.loc[s[0], "node_label_permutation_p"]) for s in sims_e]
    ax_e.axhline(0.0, color=CHARCOAL, linewidth=0.6)
    ax_e.bar(xe, vals_fc, width=0.58, color=sim_cols_e, edgecolor=CHARCOAL, linewidth=0.45)
    ylim_fc = (-0.008, 0.105)
    for xi, v, pv in zip(xe, vals_fc, pvs_fc):
        st = "*" if (pv < 0.05 and v > 0) else ""
        va_t = "bottom" if v >= 0 else "top"
        off_y = (ylim_fc[1] - ylim_fc[0]) * 0.03 * (1 if v >= 0 else -1)
        ax_e.text(xi, v + off_y, f"{v:+.3f}{st}", ha="center", va=va_t, fontsize=5.6,
                  fontweight="bold" if st else "normal", color=DEEP_BLUE if st else MID_GRAY)
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels([s[1] for s in sims_e], fontsize=6.0)
    ax_e.set_xlim(-0.68, 2.60)
    ax_e.set_ylim(*ylim_fc)
    ax_e.set_ylabel(r"FC $\Delta\mathrm{adj.\ }R^2$ (1 subj.)", fontsize=6.2)
    clean_axes(ax_e)

    save_figure(fig, "FigS5_Receptor_NT_Nulls_Hub_FC_and_Disease_Audit")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Clean legacy filenames so figures/ holds ONLY the exact 10 final publication figures (5 Main + 5 Supp)
    for pat in (
        "Fig5_Connectome_Topology_and_Evidence_Synthesis.*",
        "Fig5_WholeBrain_13Networks_NT_Surface_and_Boundary_Gradients.*",
        "Fig6_Connectome_Topology_and_Wiring_Limits.*",
        "Fig6_WholeBrain_13Networks_Receptors_and_Boundary_Gradients.*",
        "Fig6_WholeBrain_13Networks_NT_Slices_and_Boundary_Gradients.*",
        "FigS3_NT_Nulls_Hub_Vulnerability_and_Disease_Seed_Audit.*",
        "FigS3_NT_and_Receptor_Coronal_BrainSlices_Atlas.*",
        "FigS3_NT_and_Receptor_3D_Surface_Atlas.*",
        "FigS4_Receptor_NT_Nulls_Hub_and_Disease_Audit.*",
        "FigS4_Receptor_NT_Nulls_Hub_FC_and_Disease_Audit.*",
    ):
        for old_f in FIG_DIR.glob(pat):
            old_f.unlink()

    logger.info("Building dorsal cortex maps, CCFv3 surface resources, and loading datasets...")
    dorsal_shell, dorsal_comps = ref_plot.build_dorsal_cortex_maps()
    ccf_res = _load_ccf_slice_resources()
    ica5_master = pd.read_csv(DIR_11 / "step4_04_ica5_complete_200null_master.csv")
    ica5_draws = ref_plot.load_5ica_null_draws()
    zs_data = ref_plot.compute_zero_shot_plotting_data()

    build_fig1(dorsal_shell, dorsal_comps)
    build_fig2()
    build_fig3(dorsal_shell, dorsal_comps, ica5_master, ica5_draws)
    build_fig4(zs_data)
    build_fig5(ccf_res)
    build_fig6()
    build_figs1()
    build_figs2()
    build_figs3(ccf_res)
    build_figs4()
    logger.info("All 10 strict publication-format figures saved in %s", FIG_DIR)


if __name__ == "__main__":
    main()
