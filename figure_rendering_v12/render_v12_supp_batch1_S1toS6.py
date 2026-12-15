"""v12 Deduplicated Supplementary Figures — Batch 1: Fig. S1 through Fig. S6.

Zero legacy SVG pasting, zero duplicate panels (S4a-f, S3a, S5b permanently deleted!),
100% pure black (#000000) Arial typography, every visible font >= 5.0 pt, 350 DPI PNG/PDF/SVG/TIF.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_closing, gaussian_filter, zoom
from scipy.stats import spearmanr
from skimage.measure import find_contours

ROOT = Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve()
for p in (
    Path(__file__).resolve().parent.parent / "lib_render_helpers",
    ROOT,
    ROOT / "cross_species_hansen2022_compact_v3",
    ROOT / "global_nature_hansen2022_suite_v4",
    ROOT / "global_nature_hansen2022_suite_v6",
    ROOT / "global_nature_hansen2022_suite_v8",
    ROOT / "global_nature_hansen2022_suite_v9",
    ROOT / "global_nature_hansen2022_suite_v10",
    ROOT / "global_nature_hansen2022_suite_v11",
    ROOT / "global_nature_hansen2022_suite_v12",
    ROOT / "dmn_unified_natneuro_synthesis_20261129",
    ROOT / "dmn_boundary_scientific_review_round3",
    ROOT / "dmn_next_priority_analyses_outputs/P0_publication/17_dmn_localizability_boundary_sharpness/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import render_mouse_primary_fig1to4 as f14  # noqa: E402
import render_v8_fig3_fig6_fig7_compact as v8c  # noqa: E402
import render_v10_batch1_main_and_s12_s13 as b1  # noqa: E402
import plot_dmn_unified_synthesis_natneuro as p0  # noqa: E402

for fname in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    fp = Path("C:/Windows/Fonts") / fname
    if fp.exists():
        fm.fontManager.addfont(str(fp))

SUITE_V12 = ROOT / "global_nature_hansen2022_suite_v12"
SUPP_OUT = SUITE_V12 / "supplementary_figures"
SUPP_OUT.mkdir(parents=True, exist_ok=True)

D11 = v8c.D11
D15 = f14.D15
D16 = f14.D16
ISH_DIR = f14.ISH_DIR
COLUM = f14.COLUM
RADIAL = COLUM / "single_cell_radial"

W_MM = 183.0
MM_TO_IN = 1.0 / 25.4
BLACK = "#000000"
CTRL = "#666666"
LIGHT_GRAY = "#BDBDBD"
PALE_GRAY = "#DCDCDC"
REF_GRAY = "#9E9E9E"
H_COBALT = "#2C5AA0"
H_VERMILION = "#E64B35"
H_CERULEAN = "#3C8DAD"
H_TANGERINE = "#F39B38"
H_SKY = "#9ECAE1"
DIV = b1.DIV

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "text.color": BLACK,
    "font.size": 6.0,
    "axes.titlesize": 6.0,
    "axes.labelsize": 5.9,
    "xtick.labelsize": 5.4,
    "ytick.labelsize": 5.4,
    "legend.fontsize": 5.1,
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

CHECKS: list[str] = []


def mm_fig(h_mm: float) -> plt.Figure:
    return plt.figure(figsize=(W_MM * MM_TO_IN, h_mm * MM_TO_IN), dpi=350, facecolor="white")


def mm_ax(fig: plt.Figure, x_mm: float, y_top_mm: float, w_mm: float, h_mm: float, H_mm: float) -> plt.Axes:
    return fig.add_axes([x_mm / W_MM, (H_mm - y_top_mm - h_mm) / H_mm, w_mm / W_MM, h_mm / H_mm])


def p_let(fig: plt.Figure, x_mm: float, y_top_mm: float, letter: str, H_mm: float) -> None:
    fig.text(x_mm / W_MM, (H_mm - y_top_mm) / H_mm, letter, fontsize=8.0, fontweight="bold", ha="left", va="top", color=BLACK)


def mm_text(fig: plt.Figure, x_mm: float, y_top_mm: float, s: str, H_mm: float, **kw) -> None:
    kw.setdefault("fontsize", 5.8)
    kw.setdefault("color", BLACK)
    fig.text(x_mm / W_MM, (H_mm - y_top_mm) / H_mm, s, **kw)


def save_supp_black_arial(fig: plt.Figure, stem: str, dpi: int = 350, min_pt_req: float = 5.0) -> None:
    min_fs = 999.0
    min_txt = ""
    for txt in fig.findobj(mpl.text.Text):
        s = txt.get_text().strip()
        if not s or not txt.get_visible():
            continue
        rgb = mpl.colors.to_rgb(txt.get_color())
        if min(rgb) < 0.95:
            txt.set_color(BLACK)
        txt.set_fontfamily("Arial")
        fs = float(txt.get_fontsize())
        if fs < min_fs:
            min_fs = fs
            min_txt = s.replace("\n", " ")[:40]
    assert min_fs >= min_pt_req - 1e-6, f"Font below {min_pt_req} pt in {stem}: {min_fs:.2f} ('{min_txt}')"
    CHECKS.append(f"[FONT-OK] {stem}: pure-black Arial, min_fs={min_fs:.2f} pt (sample='{min_txt}')")
    png = SUPP_OUT / f"{stem}.png"
    pdf = SUPP_OUT / f"{stem}.pdf"
    svg = SUPP_OUT / f"{stem}.svg"
    tif = SUPP_OUT / f"{stem}.tif"
    fig.savefig(png, dpi=dpi, facecolor="white")
    fig.savefig(pdf, dpi=dpi, facecolor="white")
    fig.savefig(svg, dpi=dpi, facecolor="white")
    Image.open(png).convert("RGB").save(tif, compression="tiff_lzw", dpi=(dpi, dpi))
    plt.close(fig)
    print(f"[SAVED] {stem}.{{png,pdf,svg,tif}} (min_fs={min_fs:.2f}pt)", flush=True)


def draw_dorsal_cont_smooth(ax: plt.Axes, field_200: np.ndarray, atlas, contour_100: np.ndarray, cmap, vmin: float, vmax: float) -> None:
    cortex = atlas["iso100_dorsal"].astype(bool)
    surface = atlas["dorsal_iso_200"].astype(bool)
    valid = np.isfinite(field_200) & surface
    num = zoom(np.where(valid, field_200, 0.0), 2, order=1)
    mass = zoom(valid.astype(float), 2, order=1)
    field = np.where((mass > 0.35) & cortex, num / np.maximum(mass, 1e-6), np.nan)
    centers = np.argwhere(cortex)
    s0 = np.maximum(0, centers.min(axis=0) - 3)
    s1 = np.minimum(cortex.shape, centers.max(axis=0) + 4)
    roi = np.s_[s0[0]:s1[0], s0[1]:s1[1]]
    bg = np.ones((*cortex.shape, 3), dtype=float)
    bg[cortex] = mpl.colors.to_rgb("#E8E8E8")
    m = np.isfinite(field)
    bg[m] = cmap(Normalize(vmin, vmax, clip=True)(field[m]))[:, :3]
    ax.imshow(bg[roi], interpolation="bilinear", origin="upper")
    cropped = cortex[roi]
    b_crop = binary_closing(contour_100[roi] & cropped, iterations=1)
    for line in find_contours(gaussian_filter(cropped.astype(float), 0.9), 0.5):
        v8c.plot_smooth_outline_2d(ax, line[:, 1], line[:, 0], color="#A2AAB4", lw=0.42)
    for line in find_contours(gaussian_filter(b_crop.astype(float), 1.7), 0.45):
        v8c.plot_halo_contour_2d(ax, line[:, 1], line[:, 0], core_lw=0.48, halo_lw=0.98, sigma_arc=3.6, min_len=18.0)
    ax.axis("off")


# ---------------------------------------------------------------------------
# FIG. S1 (v12): Mouse QC, Cross-Donor Consistency & Cross-Platform Sensitivity
#                (Moved old Fig. 1b + old Fig. 2b + clean S2e/g gene concordance!)
# ---------------------------------------------------------------------------
def build_figs1_v12() -> None:
    print("=== [S1/11] Rendering Fig. S1 (v12): Mouse QC, Donor Consistency & Transfer Sensitivity ===", flush=True)
    macro = pd.read_csv(f14.PLAN / "planB_fig1_5ica_macro_summary.csv").set_index("component").loc[f14.ORDER]
    DOMAINS = ["Isocortex_CoronalOnly", "Isocortex_AllAdult", "WholeBrain_AllAdult"]
    regional = pd.read_csv(D16 / "04_fig4_refit/fig4_refit_summary.csv").set_index(["domain", "component"])
    ho = pd.read_csv(ROOT / "dmn_boundary_scientific_review/fig2_regional_holdout.csv")
    gs = pd.read_csv(ROOT / "dmn_boundary_scientific_review/fig2_gene_sensitivity.csv")
    jh = pd.read_csv(ROOT / "dmn_boundary_scientific_review_round2/fig2_joint_holdout.csv")
    g_conc = pd.read_csv(D15 / "ica5_allen_ish_gene_concordance.csv").query("domain == 'WholeBrain_AllAdult'").set_index("gene")
    zsum = pd.read_csv(D15 / "ica5_allen_ish_zeroshot_summary.csv").set_index(["domain", "component"])

    H_mm = 138.0
    fig = mm_fig(H_mm)
    x = np.arange(5)

    # Panel a: Cross-donor consistency (moved cleanly from old Fig. 1b!)
    p_let(fig, 2.5, 2.0, "a", H_mm)
    ax_a = mm_ax(fig, 15.0, 12.0, 68.0, 48.0, H_mm)
    ax_a.bar(x - 0.16, macro.icc_4animal, width=0.28, color=H_COBALT, edgecolor=BLACK, lw=0.35, label="4-donor ICC(3,1)")
    ax_a.bar(x + 0.16, macro.median_rho_primary3, width=0.28, color=H_TANGERINE, edgecolor=BLACK, lw=0.35, label="ABCA 1–3 median ρ")
    ax_a.plot(x, macro.median_rho_abca4, color=H_VERMILION, marker="D", ls=(0, (3, 2)), lw=0.8, ms=3.6,
              markeredgecolor="#FFFFFF", markeredgewidth=0.3, label="ABCA-4 (sparse) median ρ", zorder=4)
    ax_a.set(xlim=(-0.55, 4.55), ylim=(0.0, 1.05), xticks=x, xticklabels=f14.LABELS,
             yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], ylabel=r"Cross-donor consistency ($\mathit{n}$ = 125 areas)")
    ax_a.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, fontsize=5.1, handlelength=0.95, handletextpad=0.3, columnspacing=0.6)

    # Panel b: Fixed vs Refit null counts & IC1 spatial-block / anchor-gene sensitivity (moved from old Fig. 2b!)
    p_let(fig, 90.0, 2.0, "b", H_mm)
    ax_b1 = mm_ax(fig, 105.0, 12.0, 28.0, 48.0, H_mm)
    dom_short = ["Coronal", "All-adult", "Whole br."]
    for i, dom in enumerate(DOMAINS):
        sub = regional.loc[dom]
        n_fix = int((sub["fixed_q"] < 0.05).sum())
        n_ref = int((sub["refit_q"] < 0.05).sum())
        y = 2 - i
        ax_b1.hlines(y, n_ref, n_fix, lw=1.0, color=REF_GRAY, zorder=2)
        ax_b1.scatter(n_fix, y, s=20, marker="o", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.8, zorder=3)
        ax_b1.scatter(n_ref, y, s=22, marker="D", facecolor=H_COBALT, edgecolor="#FFFFFF", lw=0.35, zorder=4)
    ax_b1.set(yticks=[2, 1, 0], yticklabels=dom_short, xticks=[0, 2, 4, 5], xlim=(-0.4, 5.4), ylim=(-0.5, 2.5),
              xlabel=r"Count ($\mathit{q}$ < 0.05)")
    ax_b1.legend(handles=[
        Line2D([], [], lw=0, marker="o", mfc="#FFFFFF", mec=CTRL, mew=0.8, ms=3.8, label="Fixed"),
        Line2D([], [], lw=0, marker="D", mfc=H_COBALT, mec="#FFFFFF", mew=0.3, ms=3.8, label="Refit"),
    ], loc="lower left", bbox_to_anchor=(-0.15, 1.01), ncol=2, fontsize=5.1, handletextpad=0.25, columnspacing=0.55)

    ax_b2 = mm_ax(fig, 150.0, 12.0, 30.0, 48.0, H_mm)
    ic1_rows = [
        ("Same reg.", ho[(ho.component == "comp_1") & (ho.design == "same_regions_original")]),
        ("2-mm cube", ho[(ho.component == "comp_1") & (ho.design == "leave_one_2mm_cube_out")]),
        ("No ranked", gs[(gs.component == "comp_1") & (gs.panel == "exclude_any_ranked_gene")]),
        ("Cube + no rk", jh[(jh.component == "comp_1") & (jh.panel == "exclude_any_ranked_gene")]),
    ]
    for ri, (_, sub) in enumerate(ic1_rows):
        y = 3 - ri
        sub = sub.set_index("domain")
        for dom, dy, col, mk in [("Isocortex_CoronalOnly", 0.14, H_COBALT, "o"), ("Isocortex_AllAdult", -0.14, H_VERMILION, "s")]:
            val, qq = float(sub.loc[dom, "rho"]), float(sub.loc[dom, "refit_q"])
            ax_b2.scatter(val, y + dy, s=18, marker=mk, facecolor=col if qq < 0.05 else "#FFFFFF", edgecolor=col, lw=0.8, zorder=4)
    ax_b2.set(yticks=[3, 2, 1, 0], yticklabels=[r[0] for r in ic1_rows], xlim=(0.55, 0.92), ylim=(-0.55, 3.55),
              xticks=[0.60, 0.75, 0.90], xlabel="IC1 transfer ρ")
    ax_b2.legend(handles=[
        Line2D([], [], lw=0, marker="o", mfc=H_COBALT, mec=H_COBALT, ms=3.6, label="Coronal"),
        Line2D([], [], lw=0, marker="s", mfc=H_VERMILION, mec=H_VERMILION, ms=3.6, label="All-adult"),
    ], loc="lower left", bbox_to_anchor=(-0.15, 1.01), ncol=2, fontsize=5.1, handletextpad=0.25, columnspacing=0.55)

    # Row 2: Panel c (Whole-brain 118-gene MERFISH-ISH concordance, dynamic P!) | Panel d (Cross-domain regional & gene-vec concordance)
    p_let(fig, 2.5, 70.0, "c", H_mm)
    ax_c = mm_ax(fig, 15.0, 77.0, 68.0, 50.0, H_mm)
    ax_c.axhline(0.0, color=REF_GRAY, lw=0.5, ls="--", zorder=0)
    ax_c.axvline(0.0, color=REF_GRAY, lw=0.5, ls="--", zorder=0)
    lx = np.linspace(-0.58, 0.62, 80)
    for comp_n, lbl, mk, fc, ec, ls, offs in [
        (1, "IC1 (SSp)", "o", H_SKY, H_COBALT, "-", {"Lamp5": (8, -9), "Itih3": (8, -8)}),
        (0, "IC0 (DMN)", "^", "#F4C98E", H_VERMILION, "--", {"Nptx2": (-28, 7), "Ptk2b": (4, 8), "Sncg": (10, -8)}),
    ]:
        xv, yv = g_conc[f"merfish_r_comp_{comp_n}"].to_numpy(), g_conc[f"ish_r_comp_{comp_n}"].to_numpy()
        slp, icp = np.polyfit(xv, yv, 1)
        res = spearmanr(xv, yv)
        rv, pv = float(res.statistic), float(res.pvalue)
        stars = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
        ax_c.plot(lx, slp * lx + icp, color=ec, ls=ls, lw=1.1, zorder=2)
        ax_c.scatter(xv, yv, s=14, marker=mk, facecolors=fc, edgecolors=ec, lw=0.45, alpha=0.85, zorder=3,
                     label=f"{lbl}: ρ={rv:.2f}{stars}")
        for gname, off in offs.items():
            if gname in g_conc.index:
                ax_c.annotate(gname, (g_conc.loc[gname, f"merfish_r_comp_{comp_n}"], g_conc.loc[gname, f"ish_r_comp_{comp_n}"]),
                              xytext=off, textcoords="offset points", fontsize=5.1, fontweight="bold",
                              arrowprops=dict(arrowstyle="-", color=BLACK, lw=0.4))
    ax_c.set(xlim=(-0.68, 0.77), ylim=(-0.65, 0.78), xticks=[-0.5, -0.25, 0.0, 0.25, 0.5, 0.75],
             yticks=[-0.6, -0.3, 0.0, 0.3, 0.6], xlabel="MERFISH gene–network (ρ; 118 genes)", ylabel="Allen ISH gene–network (ρ)")
    ax_c.legend(loc="upper left", fontsize=5.2, handletextpad=0.25)

    p_let(fig, 90.0, 70.0, "d", H_mm)
    ax_d = mm_ax(fig, 105.0, 77.0, 75.0, 50.0, H_mm)
    cor_r = [float(zsum.loc[("Isocortex_CoronalOnly", c), "zeroshot_ish_fmri_rho"]) for c in f14.ORDER]
    cor_p = [float(zsum.loc[("Isocortex_CoronalOnly", c), "p_sa_two_sided"]) for c in f14.ORDER]
    all_r = [float(zsum.loc[("Isocortex_AllAdult", c), "zeroshot_ish_fmri_rho"]) for c in f14.ORDER]
    all_p = [float(zsum.loc[("Isocortex_AllAdult", c), "p_sa_two_sided"]) for c in f14.ORDER]
    wb_gv = [float(zsum.loc[("WholeBrain_AllAdult", c), "gene_vector_rho"]) for c in f14.ORDER]
    ax_d.bar(x - 0.17, cor_r, width=0.30, color=H_COBALT, edgecolor=BLACK, lw=0.35, label="Coronal ctx (fixed P)")
    ax_d.bar(x + 0.17, all_r, width=0.30, color=H_TANGERINE, edgecolor=BLACK, lw=0.35, label="All-adult ctx (fixed P)")
    ax_d.plot(x, wb_gv, color=H_VERMILION, marker="D", ls="--", lw=0.9, ms=4.0, markeredgecolor="white", lw_unused=None if False else None, label="WB 118-gene vec. ρ", zorder=5) if False else \
        ax_d.plot(x, wb_gv, color=H_VERMILION, marker="D", ls="--", lw=0.9, ms=4.0, markeredgecolor="white", markeredgewidth=0.35, label="WB 118-gene vec. ρ", zorder=5)
    for i in range(5):
        for off, rv, pv in [(-0.17, cor_r[i], cor_p[i]), (0.17, all_r[i], all_p[i])]:
            st = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
            if st:
                ax_d.text(i + off, rv + 0.02, st, ha="center", va="bottom", fontsize=5.3, fontweight="bold")
    ax_d.set(xlim=(-0.55, 4.55), ylim=(0.0, 1.08), xticks=x, xticklabels=f14.LABELS,
             yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], ylabel="Cross-platform correlation (ρ)")
    ax_d.legend(loc="upper right", ncol=1, fontsize=5.1, handlelength=1.0, handletextpad=0.3, labelspacing=0.22)

    save_supp_black_arial(fig, "FigS1_Mouse_QC_Consistency_and_Transfer_Sensitivity_v12")


# ---------------------------------------------------------------------------
# FIG. S2 (v12): Boundary Microstructure, Sharpness Contrasts & Nested Fusion Weights
#                (S1a-d + moved Fig. 3c + rescued S4g,h; old S4a-f DELETED!)
# ---------------------------------------------------------------------------
def build_figs2_v12() -> None:
    print("=== [S2/11] Rendering Fig. S2 (v12): Boundary Microstructure, Sharpness Contrasts & Nested Weights ===", flush=True)
    H_mm = 188.0
    fig = mm_fig(H_mm)

    # Row 1: Panel a (Animal-resolved local XYZ slopes, unclipped ABCA-4!) & Panel b (Cellular boundary slopes)
    p_let(fig, 2.5, 2.0, "a", H_mm)
    ax_a = mm_ax(fig, 15.0, 8.5, 72.0, 48.0, H_mm)
    edt_an = pd.read_csv(p0.DIR_08 / "02_centroid_edt_gradient_by_animal.csv")
    sub_loc = edt_an[edt_an["spec"] == "region_local_xyz"]
    wins = [0.4, 0.6, 1.0]
    anim_order = ["Zhuang-ABCA-1", "Zhuang-ABCA-2", "Zhuang-ABCA-3", "Zhuang-ABCA-4"]
    a_cols = [H_COBALT, H_CERULEAN, H_TANGERINE, LIGHT_GRAY]
    ax_a.axhline(0.0, color=REF_GRAY, ls="--", lw=0.6)
    x_pos_map = {(0.4, "animal_centroid_sdf"): 0.0, (0.4, "shared_atlas_sdf"): 0.32,
                 (0.6, "animal_centroid_sdf"): 1.0, (0.6, "shared_atlas_sdf"): 1.32,
                 (1.0, "animal_centroid_sdf"): 2.0, (1.0, "shared_atlas_sdf"): 2.32}
    for ai, (an, acol) in enumerate(zip(anim_order, a_cols)):
        off = (ai - 1.5) * 0.055
        for sdf, mk in [("animal_centroid_sdf", "o"), ("shared_atlas_sdf", "^")]:
            xs, ys, lo, hi = [], [], [], []
            for w in wins:
                r = sub_loc[(sub_loc["animal_id"] == an) & (sub_loc["sdf_source"] == sdf) & (sub_loc["window_mm"] == w)].iloc[0]
                xs.append(x_pos_map[(w, sdf)] + off); ys.append(float(r["std_estimate"]))
                lo.append(float(r["std_estimate"] - r["std_ci_low"])); hi.append(float(r["std_ci_high"] - r["std_estimate"]))
            ax_a.errorbar(xs, ys, yerr=[lo, hi], fmt=mk, markersize=3.8, color=acol, ecolor=acol, elinewidth=0.75, capsize=1.3, zorder=4)
    ax_a.set(xticks=[0.16, 1.16, 2.16], xticklabels=["±0.4 mm", "±0.6 mm", "±1.0 mm"], ylim=(-1.68, 3.48), yticks=[-1, 0, 1, 2, 3],
             ylabel=r"Local XYZ slope $\beta$ (SD $\mathrm{mm}^{-1}$)")
    ax_a.legend(handles=[
        Line2D([0], [0], marker="o", color=H_COBALT, lw=0, ms=3.8, label="ABCA-1"),
        Line2D([0], [0], marker="o", color=H_CERULEAN, lw=0, ms=3.8, label="ABCA-2"),
        Line2D([0], [0], marker="o", color=H_TANGERINE, lw=0, ms=3.8, label="ABCA-3"),
        Line2D([0], [0], marker="o", color=LIGHT_GRAY, lw=0, ms=3.8, label="ABCA-4 (sparse)"),
        Line2D([0], [0], marker="o", color=BLACK, lw=0, ms=3.4, label="Centroid SDF"),
        Line2D([0], [0], marker="^", color=BLACK, lw=0, ms=3.4, label="Atlas SDF"),
    ], loc="upper right", ncol=2, fontsize=5.0, columnspacing=0.45, handletextpad=0.2)

    p_let(fig, 94.0, 2.0, "b", H_mm)
    ax_b = mm_ax(fig, 114.5, 8.5, 65.5, 48.0, H_mm)
    cg = pd.read_csv(D11 / "step2_08_cell_composition_gradients_summary.csv")
    cg_a = pd.read_csv(D11 / "step2_07_cell_composition_gradients_by_animal.csv")
    fu = pd.read_csv(D11 / "step5_followup_null_checks_200.csv").set_index("metric")
    c_feats = [("E_fraction_neuronal", "Neuronal E"), ("is_l23_it_fraction", "L2/3 IT"), ("is_pvalb_fraction", "Pvalb"),
               ("is_l45_it_fraction", "L4/5 IT"), ("is_l5_it_fraction", "L5 IT"), ("is_l6_ct_fraction", "L6 CT"),
               ("is_sst_fraction", "Sst"), ("is_non_neuronal_fraction", "Non-neuronal"), ("I_fraction_neuronal", "Neuronal I")]
    cg_loc = cg[cg["spec"] == "region_local_xyz"].set_index("feature")
    cga_loc = cg_a[cg_a["spec"] == "region_local_xyz"]
    yc = np.arange(len(c_feats))[::-1]
    ax_b.axvline(0.0, color=BLACK, lw=0.6)
    for yi, (feat, _) in zip(yc, c_feats):
        val = float(cg_loc.loc[feat, "mean_slope_sd_per_mm"])
        fk = f"comp0_cell_{feat}_local"
        if fk in fu.index:
            ax_b.plot([fu.loc[fk, "null_q025"], fu.loc[fk, "null_q975"]], [yi, yi], color="#E3E3E3", lw=5.5, solid_capstyle="butt", zorder=1)
        ax_b.barh(yi, val, height=0.52, color=H_CERULEAN if val < 0 else H_TANGERINE, alpha=0.90, zorder=2)
        pts = cga_loc[cga_loc["feature"] == feat]["coef"].to_numpy()
        ax_b.scatter(pts, np.full(len(pts), yi), s=13, color="white", edgecolor=BLACK, lw=0.55, zorder=4)
    ax_b.set(yticks=yc, yticklabels=[f[1] for f in c_feats], xlabel=r"Cellular boundary slope $\beta$ (SD $\mathrm{mm}^{-1}$)")

    # Row 2: Panel c (Negative ecotone audit) & Panel d (Matched-pair contrast)
    p_let(fig, 2.5, 65.5, "c", H_mm)
    ax_c1 = mm_ax(fig, 28.0, 69.5, 59.0, 21.0, H_mm)
    s13_null = pd.read_csv(D11 / "step1to3_spatial_null_summary_200.csv").set_index("metric")
    eco_keys = [("step3_all_entropy_band_local", "All-cell H band"), ("step3_neu_entropy_band_local", "Neuronal H band"),
                ("step3_all_entropy_quad_d2_local", r"All-cell H ($-d^2$)"), ("step3_neu_entropy_quad_d2_local", r"Neuronal H ($-d^2$)")]
    ye = np.arange(len(eco_keys))[::-1]
    ax_c1.axvline(0.0, color=BLACK, lw=0.55, ls="--")
    for yi, (k, _) in zip(ye, eco_keys):
        r = s13_null.loc[k]
        sign = -1.0 if "quad" in k else 1.0
        obs_z = sign * (r["obs_primary3_mean"] - r["null_mean"]) / r["null_sd"]
        lo = min(sign * (r["null_q025"] - r["null_mean"]) / r["null_sd"], sign * (r["null_q975"] - r["null_mean"]) / r["null_sd"])
        hi = max(sign * (r["null_q025"] - r["null_mean"]) / r["null_sd"], sign * (r["null_q975"] - r["null_mean"]) / r["null_sd"])
        ax_c1.plot([lo, hi], [yi, yi], color="#DCDCDC", lw=5.0, solid_capstyle="round", zorder=1)
        ax_c1.scatter([obs_z], [yi], color=H_COBALT, edgecolor=BLACK, s=20, lw=0.6, zorder=3)
    ax_c1.set(yticks=ye, yticklabels=[x[1] for x in eco_keys], xlim=(-2.6, 2.8), xlabel="Null-standardized effect (z)")

    ax_c2 = mm_ax(fig, 28.0, 99.5, 59.0, 21.0, H_mm)
    g131 = pd.read_csv(D11 / "step3_04_gene131_peaking_summary.csv")
    ax_c2.scatter(g131["mean_band_coef"], -np.log10(np.maximum(g131["max_band_p"], 1e-3)), s=10, color=LIGHT_GRAY, edgecolor="white", lw=0.3)
    ax_c2.axhline(-np.log10(0.05), color=H_VERMILION, ls="--", lw=0.7)
    ax_c2.axvline(0.0, color=REF_GRAY, ls=":", lw=0.6)
    ax_c2.set(ylim=(-0.05, 1.50), xlabel=r"Boundary band enrichment ($|d|\leq 0.25$)", ylabel=r"$-\log_{10} P_{\mathrm{boot}}$")

    p_let(fig, 94.0, 65.5, "d", H_mm)
    ax_d = mm_ax(fig, 108.0, 72.0, 72.0, 48.5, H_mm)
    pair_sum = pd.read_csv(p0.DIR_07 / "02_boundary_pair_test_primary3_summary.csv")
    pair_an = pd.read_csv(p0.DIR_07 / "02_boundary_pair_test_by_animal.csv")
    xd = np.arange(len(p0.COMP_ORDER))
    ax_d.axhline(0.0, color=BLACK, lw=0.55, ls="--")
    for reg_n, mcol, xoff, col_d, lab_d in [
        ("center_all", "loao_mol_score", -0.24, H_CERULEAN, "LOAO (all)"),
        ("guard_band_clean", "loao_mol_score", -0.08, H_COBALT, "LOAO (guard)"),
        ("center_all", "gene_cosine_dist", 0.08, "#F8C98A", "Cosine (all)"),
        ("guard_band_clean", "gene_cosine_dist", 0.24, H_TANGERINE, "Cosine (guard)"),
    ]:
        mvs = [float(pair_sum[(pair_sum["component"] == c) & (pair_sum["regime"] == reg_n) & (pair_sum["metric"] == mcol)]["mean_delta"].iloc[0]) for c in p0.COMP_ORDER]
        ax_d.bar(xd + xoff, mvs, width=0.14, color=col_d, edgecolor=BLACK, lw=0.35, label=lab_d, zorder=2)
        for ci, c in enumerate(p0.COMP_ORDER):
            pts_c = pair_an[(pair_an["is_primary_animal"]) & (pair_an["component"] == c) & (pair_an["regime"] == reg_n) & (pair_an["metric"] == mcol)]["delta"].to_numpy()
            ax_d.scatter(np.full(len(pts_c), ci + xoff), pts_c, s=8.5, color="white", edgecolor=BLACK, lw=0.45, zorder=5)
    ax_d.set(xticks=xd, xticklabels=[p0.COMP_SHORT_B[c] for c in p0.COMP_ORDER], ylabel="Matched-pair Δ (across − within)")
    ax_d.legend(loc="upper right", ncol=2, fontsize=5.0, columnspacing=0.45, handletextpad=0.22)

    # Row 3: Panel e (Moved Fig. 3c sharpness contrasts) | Panel f (Rescued S4g,h nested gain & fusion weights!)
    p_let(fig, 2.5, 130.5, "e", H_mm)
    ax_e = mm_ax(fig, 18.0, 141.0, 44.0, 36.0, H_mm)
    sharp = pd.read_csv(COLUM / "paired_sharpness_contrasts.csv")
    sharp = sharp[sharp.block_mm.eq(1) & sharp.donor.isin(["Allen ISH atlas", "fixed primary-3 mean"])]
    clip_df = pd.read_csv(ISH_DIR / "allen_ish_200um_isocortex_clipped_boundary_sensitivity.csv")
    f14.ref_line(ax_e, 0.0, vertical=True)
    for r in sharp.itertuples():
        yv = (1.0 if r.contrast == "IC0-IC1" else 0.0) + (0.22 if r.platform == "MERFISH" else 0.0)
        col, mk = (H_COBALT, "o") if r.platform == "MERFISH" else (H_VERMILION, "s")
        ax_e.hlines(yv, r.lo95, r.hi95, color=col, lw=0.8, zorder=3)
        ax_e.scatter(r.estimate, yv, s=15, marker=mk, facecolor=col if r.q_bh < 0.05 else "#FFFFFF", edgecolor=col, lw=0.85, zorder=4)
        ax_e.text(1.03, yv, f14.fmt_pq("q", float(r.q_bh)), transform=ax_e.get_yaxis_transform(), va="center", fontsize=5.0)
    for r in clip_df[clip_df.mask_definition.eq("isocortex_clipped_edt")].itertuples():
        yv = (1.0 if r.contrast == "IC0-IC1" else 0.0) - 0.22
        ax_e.hlines(yv, r.lo95, r.hi95, color=H_TANGERINE, lw=0.8, zorder=3)
        ax_e.scatter(r.estimate, yv, s=15, marker="D", facecolor=H_TANGERINE if r.q_bh < 0.05 else "#FFFFFF", edgecolor=H_TANGERINE, lw=0.85, zorder=4)
        ax_e.text(1.03, yv, f14.fmt_pq("q", float(r.q_bh)), transform=ax_e.get_yaxis_transform(), va="center", fontsize=5.0)
    ax_e.set(ylim=(-0.52, 1.52), yticks=[1, 0], yticklabels=["IC0−IC1", "IC2−IC1"], xlim=(-0.45, 0.70), xticks=[-0.4, 0.0, 0.4], xlabel="Sharpness diff. (SD/mm)")
    ax_e.legend(handles=[
        Line2D([], [], lw=0, marker="o", mfc=H_COBALT, mec=H_COBALT, ms=3.3, label="MERFISH"),
        Line2D([], [], lw=0, marker="s", mfc=H_VERMILION, mec=H_VERMILION, ms=3.3, label="ISH full"),
        Line2D([], [], lw=0, marker="D", mfc=H_TANGERINE, mec=H_TANGERINE, ms=3.3, label="ISH clip."),
    ], loc="lower left", bbox_to_anchor=(-0.14, 1.02), ncol=3, fontsize=5.0, handletextpad=0.18, columnspacing=0.35)

    p_let(fig, 76.0, 130.5, "f", H_mm)
    # f1: Nested local-pair gain (Combined - geometry, pp)
    ns = pd.read_csv(D16 / "02_local_discrimination/network_summary.csv")
    ax_f1 = mm_ax(fig, 86.5, 141.0, 36.5, 36.0, H_mm)
    ax_f1.axvline(0.0, color=REF_GRAY, lw=0.55, ls="--", zorder=0)
    ord_f1 = ["comp_0", "comp_1", "comp_2", "comp_3", "comp_4"]
    for i, cid in enumerate(ord_f1):
        yv = 4 - i
        for plat, dy, col, mk in [("MERFISH", 0.14, H_COBALT, "o"), ("ISH", -0.14, H_VERMILION, "s")]:
            r = ns[(ns["platform"] == plat) & (ns["component"] == cid)].iloc[0]
            ax_f1.hlines(yv + dy, r["increment_ci_low"] * 100, r["increment_ci_high"] * 100, color=col, lw=0.85, zorder=2)
            ax_f1.scatter(r["increment"] * 100, yv + dy, s=14, marker=mk, facecolor=col, edgecolor="white", lw=0.3, zorder=4)
    ax_f1.set(yticks=[4, 3, 2, 1, 0], yticklabels=["IC0", "IC1", "IC2", "IC3", "IC4"], xlim=(-2.8, 1.5), xticks=[-2, -1, 0, 1],
              xlabel="Combined − geo. (pp)")
    ax_f1.legend(handles=[
        Line2D([], [], lw=0, marker="o", mfc=H_COBALT, mec="none", ms=3.5, label="MERFISH"),
        Line2D([], [], lw=0, marker="s", mfc=H_VERMILION, mec="none", ms=3.5, label="Allen ISH"),
    ], loc="lower left", bbox_to_anchor=(-0.05, 1.02), ncol=2, fontsize=5.0, handletextpad=0.22, columnspacing=0.5)

    # f2: Nonnegative molecular residual fusion weights selected inside nested outer folds
    wg = pd.read_csv(D16 / "02_local_discrimination/inner_weight_grid.csv")
    wg_sel = wg[wg["selected"]].copy()
    w_cols = [0.0, 0.125, 0.25, 0.5, 1.0, 2.0]
    row_specs = [("MERFISH", c, f"M {l}") for c, l in zip(ord_f1, ["IC0", "IC1", "IC2", "IC3", "IC4"])] + \
                [("ISH", c, f"I {l}") for c, l in zip(ord_f1, ["IC0", "IC1", "IC2", "IC3", "IC4"])]
    cnt_mat = np.zeros((len(row_specs), len(w_cols)), dtype=int)
    frac_mat = np.zeros_like(cnt_mat, dtype=float)
    for ri, (plat, cid, _) in enumerate(row_specs):
        sub_w = wg_sel[(wg_sel["platform"] == plat) & (wg_sel["component"] == cid)]
        tot = max(len(sub_w), 1)
        for ci, wv in enumerate(w_cols):
            cnt_mat[ri, ci] = int((np.abs(sub_w["chosen_w"] - wv) < 1e-6).sum())
            frac_mat[ri, ci] = cnt_mat[ri, ci] / tot
    ax_f2 = mm_ax(fig, 134.5, 139.0, 41.0, 38.0, H_mm)
    ax_f2.imshow(frac_mat, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    for ri in range(len(row_specs)):
        for ci in range(len(w_cols)):
            ax_f2.text(ci, ri, str(cnt_mat[ri, ci]), ha="center", va="center", fontsize=5.0,
                       color="white" if frac_mat[ri, ci] >= 0.58 else BLACK)
        ax_f2.text(len(w_cols) - 0.35, ri, str(int(cnt_mat[ri].sum())), ha="left", va="center", fontsize=5.0)
    ax_f2.axhline(4.5, color="white", lw=1.0)
    ax_f2.text(len(w_cols) - 0.35, -0.75, "n", ha="left", va="bottom", fontsize=5.0, fontweight="bold")
    ax_f2.set_xticks(range(len(w_cols))); ax_f2.set_xticklabels(["0", ".125", ".25", ".5", "1", "2"], fontsize=5.0)
    ax_f2.set_yticks(range(len(row_specs))); ax_f2.set_yticklabels([r[2] for r in row_specs], fontsize=5.0)
    ax_f2.set_xlabel("Selected nested weight w")
    for sp in ax_f2.spines.values():
        sp.set_visible(False)
    ax_f2.tick_params(length=0)

    save_supp_black_arial(fig, "FigS2_Mouse_Boundary_Microstructure_and_Nested_Weights_v12")


# ---------------------------------------------------------------------------
# FIG. S3 (v12): 200-um Voxel Gradients, Laminar Profiles & ISH Curves
#                (Duplicate S3a DELETED! Moved Fig. 3e unbridged ISH curves here!)
# ---------------------------------------------------------------------------
def build_figs3_v12(atlas) -> None:
    print("=== [S3/11] Rendering Fig. S3 (v12): Voxel Gradients, Laminar Profiles & ISH Curves (No S3a Dup) ===", flush=True)
    vdir = D15 / "voxel200_parcellation_free"
    icc = pd.read_csv(vdir / "voxel200_5ica_3donor_icc.csv").set_index("component").loc[f14.ORDER]
    grad = pd.read_csv(vdir / "voxel200_5ica_3d_gradient_enrichment.csv").set_index("component").loc[f14.ORDER]
    prof = pd.read_csv(vdir / "voxel200_5ica_laminar_distance_profiles.csv")
    loao = pd.read_csv(vdir / "voxel200_5ica_loao_auc.csv")
    curves = pd.read_csv(ISH_DIR / "allen_ish_200um_voxel_boundary_curves.csv")

    H_mm = 172.0
    fig = mm_fig(H_mm)

    # Row 1: Panel a (Tangential gradient maps ONLY — old S3a duplicate MERFISH maps DELETED!)
    p_let(fig, 2.5, 2.0, "a", H_mm)
    for j, cid in enumerate(f14.ORDER):
        ax_g = mm_ax(fig, 18.0 + j * 28.0, 6.2, 25.0, 20.5, H_mm)
        draw_dorsal_cont_smooth(ax_g, atlas["grad_" + cid], atlas, atlas["mask_" + cid] > 0.15, cmap=f14.HEAT_HANSEN, vmin=0.25, vmax=1.75)
        ax_g.set_title(f14.LABELS[j], fontsize=6.0, pad=1.2)
    mm_text(fig, 16.0, 16.5, r"$\|\nabla_{\mathrm{tang}} s\|$", H_mm, ha="right", va="center", fontsize=6.0, fontweight="bold")
    cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0.25, 1.75), cmap=f14.HEAT_HANSEN), cax=mm_ax(fig, 161.0, 7.5, 1.8, 18.0, H_mm), ticks=[0.3, 1.0, 1.7])
    cb1.outline.set_linewidth(0.5); cb1.ax.tick_params(labelsize=5.4, width=0.5, length=1.8, pad=1.5); cb1.set_label("Grad. (SD/mm)", fontsize=5.7, labelpad=1.8)

    # Row 2: Panel b (Layer-resolved 3D signed-distance profiles, unclipped IC3 L2/3 peak 3.79±0.65 n=2!)
    p_let(fig, 2.5, 32.5, "b", H_mm)
    layer_styles = [("L2/3", H_TANGERINE, "-"), ("L5", H_VERMILION, "-"), ("L6", H_COBALT, (0, (3, 2)))]
    for idx_p, (cid, net_title) in enumerate([("comp_2", "IC2 (MO)"), ("comp_3", "IC3 (VIS)"), ("comp_0", "IC0 (DMN)")]):
        ax_c = mm_ax(fig, 15.0 + idx_p * 56.5, 37.5, 49.5, 35.0, H_mm)
        ax_c.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
        ax_c.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
        sub = prof[prof.component == cid]
        for lay, col, ls in layer_styles:
            sl = sub[sub.layer == lay].sort_values("dist_mm")
            if len(sl):
                xv, yv, sv = sl.dist_mm.to_numpy(), sl.mean_score.to_numpy(), sl.sem_score.fillna(0).to_numpy()
                ax_c.fill_between(xv, yv - sv, yv + sv, color=col, alpha=0.14, lw=0)
                ax_c.plot(xv, yv, color=col, lw=0.95, ls=ls, label=lay if idx_p == 0 else None)
                if "n_animals" in sl.columns:
                    for _, lr in sl[sl["n_animals"] < 3].iterrows():
                        ax_c.scatter(lr["dist_mm"], lr["mean_score"], s=18, marker="o", facecolor="#FFFFFF", edgecolor=col, lw=0.9, zorder=5)
                        if cid == "comp_3" and lay == "L2/3" and abs(lr["dist_mm"] + 0.25) < 0.02:
                            ax_c.annotate(f"n={int(lr['n_animals'])}\n(3.79±0.65)", (lr["dist_mm"], lr["mean_score"]),
                                          xytext=(12, -4), textcoords="offset points", fontsize=5.0,
                                          arrowprops=dict(arrowstyle="-", color=col, lw=0.5))
        ax_c.set_title(net_title, fontsize=6.0, pad=2.0)
        ax_c.set(xlim=(-1.0, 1.0), ylim=(-0.90, 4.70), xticks=[-1.0, -0.5, 0.0, 0.5, 1.0], yticks=[0.0, 1.0, 2.0, 3.0, 4.0], xlabel="3D distance to boundary (mm)")
        if idx_p == 0:
            ax_c.set_ylabel("200-µm LOAO (SD; mean±SEM)")
            ax_c.legend(loc="upper right", fontsize=5.2, handlelength=1.2, labelspacing=0.25)

    # Row 3: Panel c (Moved Fig. 3e: Unbridged Allen ISH 200-um signed-distance profiles!)
    p_let(fig, 2.5, 82.0, "c", H_mm)
    ax_ish = mm_ax(fig, 15.0, 86.0, 143.0, 29.0, H_mm)
    f14.ref_line(ax_ish, 0.0, vertical=True); f14.ref_line(ax_ish, 0.0, vertical=False)
    for n in f14.IDS:
        s = curves.loc[curves.component.eq(f"comp_{n}")].dropna(subset=["mean_ish_z"]).sort_values("dist_mm")
        centers, mean, sem = s.dist_mm.to_numpy(), s.mean_ish_z.to_numpy(), s.sem_ish_z.to_numpy()
        col = f14.NET_COLORS[n]
        breaks = np.flatnonzero(np.diff(centers) > 0.1 + 1e-8)
        for seg_no, idx in enumerate(np.split(np.arange(len(centers)), breaks + 1)):
            ax_ish.fill_between(centers[idx], mean[idx] - sem[idx], mean[idx] + sem[idx], color=col, alpha=0.13, lw=0)
            ax_ish.plot(centers[idx], mean[idx], color=col, lw=0.95, marker=f14.NET_MARKERS[n], ms=2.4,
                        markeredgecolor="#FFFFFF", markeredgewidth=0.25, zorder=3, label=f"IC{n}" if seg_no == 0 else None)
    ax_ish.set(xlim=(-1.0, 1.0), xticks=[-1.0, -0.5, 0.0, 0.5, 1.0], ylim=(-0.6, 1.58), yticks=[-0.5, 0.0, 0.5, 1.0, 1.5],
               xlabel="Allen ISH signed distance to fMRI boundary (mm; negative inside; gaps = empty bins)", ylabel="ISH score (SD)")
    ax_ish.legend(loc="center left", bbox_to_anchor=(1.015, 0.5), fontsize=5.3, handlelength=1.3, labelspacing=0.30)

    # Row 4: Panels d, e, f
    p_let(fig, 2.5, 125.0, "d", H_mm); p_let(fig, 64.5, 125.0, "e", H_mm); p_let(fig, 126.5, 125.0, "f", H_mm)
    x = np.arange(5)
    ax_d = mm_ax(fig, 15.0, 131.5, 45.0, 32.0, H_mm)
    ax_d.bar(x - 0.17, icc["voxel_icc_3donor"], width=0.30, color=H_COBALT, edgecolor=BLACK, lw=0.35, label="ICC(3,1)")
    ax_d.bar(x + 0.17, icc["median_pairwise_rho"], width=0.30, color=H_TANGERINE, edgecolor=BLACK, lw=0.35, label="Median ρ")
    ax_d.set(xticks=x, xticklabels=f14.LABELS, xlim=(-0.55, 4.55), ylim=(0.0, 0.65), yticks=[0.0, 0.2, 0.4, 0.6], ylabel="200-µm voxel consistency")
    ax_d.legend(loc="lower left", bbox_to_anchor=(-0.04, 1.01), ncol=2, fontsize=5.1, handlelength=0.9, handletextpad=0.25, columnspacing=0.55)

    ax_e = mm_ax(fig, 76.5, 131.5, 45.0, 32.0, H_mm)
    for i, cid in enumerate(f14.ORDER):
        sub_l = loao[loao.component == cid]
        m_mol, m_crd, m_cmb = float(sub_l["mol_only_roc_auc"].mean()), float(sub_l["coord_roc_auc"].mean()), float(sub_l["comb_roc_auc"].mean())
        for _, r in sub_l.iterrows():
            ax_e.plot([i - 0.14, i + 0.14], [r.coord_roc_auc, r.comb_roc_auc], color=REF_GRAY, lw=0.45, zorder=1)
            ax_e.scatter(i - 0.14, r.coord_roc_auc, s=7, facecolor="#FFFFFF", edgecolor=CTRL, lw=0.5, zorder=2)
            ax_e.scatter(i + 0.14, r.comb_roc_auc, s=7, facecolor=H_COBALT, edgecolor="#FFFFFF", lw=0.25, zorder=3)
        ax_e.scatter(i - 0.14, m_crd, s=16, marker="o", facecolor=LIGHT_GRAY, edgecolor=BLACK, lw=0.45, zorder=4, label="Coord." if i == 0 else None)
        ax_e.scatter(i + 0.14, m_cmb, s=16, marker="o", facecolor=H_COBALT, edgecolor=BLACK, lw=0.45, zorder=4, label="+ Expr." if i == 0 else None)
        ax_e.scatter(i, m_mol, s=18, marker="D", facecolor=H_TANGERINE, edgecolor=BLACK, lw=0.45, zorder=5, label="Expr. only" if i == 0 else None)
        d3 = m_cmb - m_crd
        ax_e.text(i, max(float(sub_l["comb_roc_auc"].max()), m_cmb) + 0.015, "0.000" if abs(d3) < 0.0005 else f"{d3:+.3f}".replace("-", "\u2212"), ha="center", va="bottom", fontsize=5.0)
    ax_e.set(xticks=x, xticklabels=f14.LABELS, xlim=(-0.55, 4.55), ylim=(0.66, 1.00), yticks=[0.7, 0.8, 0.9, 1.0], ylabel="Voxel LOAO ROC-AUC")
    ax_e.legend(loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=3, fontsize=5.0, handletextpad=0.2, columnspacing=0.35)

    ax_f = mm_ax(fig, 137.0, 131.5, 42.0, 32.0, H_mm)
    ax_f.axhline(1.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    ratios = grad["boundary_to_nonboundary_ratio"].to_numpy()
    cols_f = [f14.NET_COLORS[n] if ratios[j] > 1.05 else LIGHT_GRAY for j, n in enumerate(f14.IDS)]
    ax_f.bar(x, ratios, width=0.52, color=cols_f, edgecolor=BLACK, lw=0.35, zorder=2)
    for j, rv in enumerate(ratios):
        ax_f.text(j, float(rv) + 0.025, f"{rv:.2f}×", ha="center", va="bottom", fontsize=5.3)
    ax_f.set(xticks=x, xticklabels=f14.LABELS, xlim=(-0.55, 4.55), ylim=(0.60, 1.62), yticks=[0.6, 0.8, 1.0, 1.2, 1.4, 1.6], ylabel=r"Boundary / interior $\|\nabla s\|$")

    save_supp_black_arial(fig, "FigS3_Mouse_Voxel200_Gradients_and_ISH_Profiles_v12")


# ---------------------------------------------------------------------------
# FIG. S4 (v12): Single-Cell Subtypes, Gradients, Entropy & Laminar Sharpness (Moved old Fig. 4!)
# ---------------------------------------------------------------------------
def build_figs4_v12() -> None:
    print("=== [S4/11] Rendering Fig. S4 (v12): Single-Cell Subtypes, Entropy & Laminar Sharpness ===", flush=True)
    H_mm = 148.0
    fig = mm_fig(H_mm)
    p_let(fig, 2.5, 2.2, "a", H_mm); p_let(fig, 94.0, 2.2, "b", H_mm)

    sub_all = pd.read_csv(D16 / "03_subtype_decomposition/animal_level_summary.csv")
    sub = sub_all[sub_all.analysis.eq("cluster_primary")].pivot(index="component", columns="contrast", values=["mean", "min_donor", "max_donor"])
    sub_loc = sub_all[sub_all.analysis.eq("cluster_local_1mm")].pivot(index="component", columns="contrast", values=["mean", "min_donor", "max_donor"])

    ax_a = mm_ax(fig, 15.0, 9.5, 68.0, 42.0, H_mm)
    f14.ref_line(ax_a, 0.0, vertical=True)
    for j, cid in enumerate(f14.ORDER):
        y0 = 4 - j
        for dy, df_use, key_c, col, mk, filled in [
            (0.18, sub, "within_subtype", H_COBALT, "o", True),
            (0.0, sub_loc, "within_subtype", H_CERULEAN, "D", False),
            (-0.18, sub, "subtype_proportions", H_VERMILION, "s", True),
        ]:
            mv, lo, hi = float(df_use.loc[cid, ("mean", key_c)]), float(df_use.loc[cid, ("min_donor", key_c)]), float(df_use.loc[cid, ("max_donor", key_c)])
            ax_a.hlines(y0 + dy, lo, hi, color=col, lw=0.8, zorder=2)
            ax_a.scatter(mv, y0 + dy, s=16, marker=mk, facecolor=col if filled else "#FFFFFF", edgecolor=col, lw=0.85, zorder=4)
    ax_a.set(yticks=np.arange(4, -1, -1), yticklabels=f14.LABELS, ylim=(-0.55, 4.55), xlim=(-0.13, 0.45),
             xticks=[-0.1, 0.0, 0.1, 0.2, 0.3, 0.4], xlabel="Inside − outside contribution (SD)")
    ax_a.legend(handles=[
        Line2D([], [], lw=0, marker="o", mfc=H_COBALT, mec=H_COBALT, ms=3.6, label="Within-subtype"),
        Line2D([], [], lw=0, marker="D", mfc="#FFFFFF", mec=H_CERULEAN, mew=0.85, ms=3.6, label="1-mm matched"),
        Line2D([], [], lw=0, marker="s", mfc=H_VERMILION, mec=H_VERMILION, ms=3.6, label="Proportion"),
    ], loc="lower left", bbox_to_anchor=(-0.06, 1.01), ncol=3, fontsize=5.2, handletextpad=0.25, columnspacing=0.55)

    comp = pd.read_csv(f14.PLAN / "planB_fig3_5ica_cell_gradients_summary.csv")
    features = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Neuronal E", "Neuronal I", "Non-neuronal"]
    dat = comp.set_index(["feature_label", "component"]).loc[pd.MultiIndex.from_product([features, f14.ORDER])]
    mat = dat.mean_coef.to_numpy().reshape(9, 5)
    same = (dat.n_pos.eq(3) | dat.n_neg.eq(3)).to_numpy().reshape(9, 5)
    ax_b = mm_ax(fig, 114.0, 7.5, 51.0, 45.0, H_mm)
    scale = max(float(np.abs(mat).max()), 0.42)
    sm_b = f14.vector_heatmap(ax_b, mat, DIV, -scale, scale, features, f14.LABELS,
                              fmt_fn=lambda r, c, v: f"{v:+.2f}".replace("-", "\u2212"),
                              dark_thresh_fn=lambda v: abs(v) >= 0.31, bold_mask=same, val_fontsize=5.3, tick_fontsize=5.4)
    cax_b = mm_ax(fig, 168.0, 7.5, 1.8, 45.0, H_mm)
    cb_b = fig.colorbar(sm_b, cax=cax_b, ticks=[-0.4, 0.0, 0.4])
    cb_b.outline.set_linewidth(0.5); cb_b.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.6); cb_b.set_label("Gradient β (SD)", fontsize=5.9, labelpad=2.0)

    p_let(fig, 2.5, 61.5, "c", H_mm); p_let(fig, 94.0, 61.5, "d", H_mm)
    en = pd.read_csv(f14.PLAN / "planB_fig3_5ica_ecotone_summary.csv")
    en_don = pd.read_csv(f14.PLAN / "planB_fig3_5ica_ecotone_by_animal.csv")
    ax_c = mm_ax(fig, 15.0, 68.5, 68.0, 29.0, H_mm)
    f14.ref_line(ax_c, 0.0)
    for i, cid in enumerate(f14.ORDER):
        for off, metric, col, mk in [(-0.16, "All-cell H", H_COBALT, "o"), (0.16, "Neuronal H", H_VERMILION, "s")]:
            mv = float(en.loc[en.component.eq(cid) & en.metric.eq(metric), "mean_band"].item())
            ds = en_don.loc[en_don.component.eq(cid) & en_don.metric.eq(metric), "band_coef"].to_numpy()
            ax_c.scatter(i + off + np.array([-0.05, 0.0, 0.05]), ds, s=9.5, facecolor="#FFFFFF", edgecolor=col, lw=0.65, zorder=3)
            ax_c.scatter(i + off, mv, s=20, marker=mk, facecolor=col, edgecolor="#FFFFFF", lw=0.35, zorder=5)
    ax_c.set(xlim=(-0.55, 4.55), ylim=(-0.21, 0.11), xticks=np.arange(5), xticklabels=f14.LABELS, yticks=[-0.2, -0.1, 0.0, 0.1], ylabel="Boundary entropy β (SD)")
    ax_c.legend(handles=[
        Line2D([], [], lw=0, marker="o", mfc=H_COBALT, mec="#FFFFFF", ms=3.8, label="All cells"),
        Line2D([], [], lw=0, marker="s", mfc=H_VERMILION, mec="#FFFFFF", ms=3.8, label="Neurons"),
    ], loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=5.3, handletextpad=0.3, columnspacing=0.9)

    src = pd.read_csv(D11 / "step4_04_ica5_complete_200null_master.csv").set_index("component")
    mer_draws = {f"comp_{n}": (pd.read_csv(D11 / "step1to3_spatial_null_draws_200.csv").rename(columns={"step1_region_balanced_local": "slope_bal_local", "step2_L23_slope_local": "L23_slope_local", "step2_L5_slope_local": "L5_slope_local"}) if n == 0 else pd.read_csv(D11 / f"step4_null_draws_comp_{n}_200.csv")) for n in f14.IDS}
    ax_d = mm_ax(fig, 108.0, 68.5, 71.0, 29.0, H_mm)
    f14.ref_line(ax_d, 0.0)
    for i, cid in enumerate(f14.ORDER):
        for off, metric, col, mk in [(-0.24, "slope_bal_local", H_COBALT, "o"), (0.0, "L23_slope_local", H_TANGERINE, "D"), (0.24, "L5_slope_local", H_VERMILION, "s")]:
            f14.nature_boxplot(ax_d, -mer_draws[cid][metric].to_numpy(), i + off, color=CTRL, width=0.18)
            pv, obs = float(src.loc[cid, "p_two_" + metric]), -float(src.loc[cid, metric])
            ax_d.scatter(i + off, obs, s=16, marker=mk, facecolor=col if pv < 0.05 else "#FFFFFF", edgecolor=col, lw=0.85, zorder=6)
    ax_d.text(0.99, 0.99, r"Min BH $\mathit{q}$ = 0.24 (19 net×layer tests)", transform=ax_d.transAxes, ha="right", va="top", fontsize=5.2)
    ax_d.set(xlim=(-0.6, 4.6), ylim=(-0.78, 1.15), xticks=np.arange(5), xticklabels=f14.LABELS, yticks=[-0.5, 0.0, 0.5, 1.0], ylabel="Sharpness (SD/mm)")
    ax_d.legend(handles=[
        Line2D([], [], lw=0, marker="o", mfc=H_COBALT, mec=H_COBALT, ms=3.5, label="All layers"),
        Line2D([], [], lw=0, marker="D", mfc=H_TANGERINE, mec=H_TANGERINE, ms=3.5, label="L2/3"),
        Line2D([], [], lw=0, marker="s", mfc=H_VERMILION, mec=H_VERMILION, ms=3.5, label="L5"),
    ], loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=5.2, handletextpad=0.25, columnspacing=0.7)

    p_let(fig, 2.5, 107.0, "e", H_mm)
    ra = pd.read_csv(RADIAL / "network_by_layer_by_distance.csv")
    ov = pd.read_csv(RADIAL / "three_animal_contrast_overview.csv")
    ax_e = mm_ax(fig, 26.0, 113.5, 126.0, 24.5, H_mm)
    f14.ref_line(ax_e, 0.0, vertical=True)
    for yv, (na, nb, deep) in enumerate([(0, 1, "L2/3-L6"), (3, 2, "L2/3-L5")]):
        s = ra.loc[ra.model.eq("tangent_primary") & ra.network_a.eq(na) & ra.network_b.eq(nb) & ra.layers.eq(deep) & ra.block_mm.eq(1)].set_index("scope")
        summ = ov.loc[ov.model.eq("tangent_primary") & ov.network_a.eq(na) & ov.network_b.eq(nb) & ov.layers.eq(deep)].iloc[0]
        for j, mk in enumerate(["o", "^", "s"], 1):
            ax_e.scatter(float(s.loc[f"Zhuang-ABCA-{j}", "estimate"]), yv + 0.14 + 0.09 * (j - 2), marker=mk, s=15, facecolor="#FFFFFF", edgecolor=BLACK, lw=0.75, zorder=3)
        ax_e.hlines(yv - 0.18, summ.strict_1mm_ci_low, summ.strict_1mm_ci_high, color=H_COBALT, lw=0.95, zorder=4)
        ax_e.scatter(summ.estimate, yv - 0.18, marker="D", s=20, facecolor=H_COBALT, edgecolor="#FFFFFF", lw=0.35, zorder=5)
        ax_e.text(1.02, yv - 0.18, f14.fmt_pq("q", float(summ.strict_1mm_q_planned_six)), transform=ax_e.get_yaxis_transform(), va="center", fontsize=5.6)
    ax_e.set(yticks=[0, 1], yticklabels=["IC0−IC1\n(L2/3−L6)", "IC3−IC2\n(L2/3−L5)"], ylim=(-0.6, 1.6), xlim=(-4.5, 7.5), xticks=[-4, -2, 0, 2, 4, 6],
             xlabel="Paired laminar contrast difference (SD/mm)")
    ax_e.legend(handles=[
        Line2D([], [], lw=0, marker="o", mfc="#FFFFFF", mec=BLACK, mew=0.75, ms=3.5, label="ABCA-1"),
        Line2D([], [], lw=0, marker="^", mfc="#FFFFFF", mec=BLACK, mew=0.75, ms=3.5, label="ABCA-2"),
        Line2D([], [], lw=0, marker="s", mfc="#FFFFFF", mec=BLACK, mew=0.75, ms=3.5, label="ABCA-3"),
        Line2D([], [], color=H_COBALT, marker="D", mfc=H_COBALT, mec="#FFFFFF", ms=3.8, lw=0.95, label="3-donor mean & 1-mm 95% CI"),
    ], loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=4, fontsize=5.2, handletextpad=0.25, columnspacing=0.65)

    save_supp_black_arial(fig, "FigS4_Mouse_SingleCell_Subtypes_Entropy_and_Laminar_Sharpness_v12")


# ---------------------------------------------------------------------------
# FIG. S5 (v12): Laminar Depth-Artifact Synthetic Controls & Spline Sensitivity
#                (100% Native Pure Black Arial — Duplicate S5b DELETED!)
# ---------------------------------------------------------------------------
def build_figs5_v12() -> None:
    print("=== [S5/11] Rendering Fig. S5 (v12): Native Depth-Artifact & Laminar Spline Controls (No S5b Dup) ===", flush=True)
    src = pd.read_csv(D11 / "step4_04_ica5_complete_200null_master.csv").set_index("component").loc[f14.ORDER]
    audit = pd.read_csv(RADIAL / "historical_patch_estimand/pure_depth_synthetic_control.csv")
    exact = pd.read_csv(RADIAL / "historical_patch_estimand/fixed_depth_synthetic_recovery.csv")
    rad = pd.read_csv(RADIAL / "three_animal_contrast_overview.csv")

    H_mm = 136.0
    fig = mm_fig(H_mm)

    # Row 1: Panel a (Full 5-net x 4-layer sharpness matrix incl. L6) & Panel b (Pure-depth synthetic control)
    p_let(fig, 2.5, 2.0, "a", H_mm)
    ax_a = mm_ax(fig, 15.0, 9.0, 56.0, 44.0, H_mm)
    cols_m = ["slope_bal_local", "L23_slope_local", "L5_slope_local", "L6_slope_local"]
    p_cols = ["p_two_slope_bal_local", "p_two_L23_slope_local", "p_two_L5_slope_local", "p_two_L6_slope_local"]
    mat_l = -src[cols_m].to_numpy(float)
    sig_l = src[p_cols].to_numpy(float) < 0.05
    sm_a = f14.vector_heatmap(
        ax_a, mat_l, f14.HEAT_HANSEN, -0.10, 0.82, f14.LABELS, ["Whole\ncol.", "L2/3", "L5", "L6"],
        fmt_fn=lambda r, c, v: f"{v:.2f}*" if sig_l[r, c] else f"{v:.2f}",
        dark_thresh_fn=lambda v: v >= 0.56, bold_mask=sig_l, val_fontsize=5.3, tick_fontsize=5.4,
    )
    ax_a.set_title("Layer-resolved sharpness (*nom. P<0.05)", fontsize=5.4, pad=2.5)
    cax_a = mm_ax(fig, 73.5, 9.0, 1.8, 44.0, H_mm)
    cb_a = fig.colorbar(sm_a, cax=cax_a, ticks=[0.0, 0.4, 0.8])
    cb_a.outline.set_linewidth(0.5); cb_a.ax.tick_params(labelsize=5.3, width=0.5, length=1.8, pad=1.5)
    cb_a.set_label(r"$-\beta$ (SD/mm)", fontsize=5.6, labelpad=1.8)

    p_let(fig, 88.0, 2.0, "b", H_mm)
    ax_b = mm_ax(fig, 121.0, 11.0, 58.0, 42.0, H_mm)
    old = audit[audit.support.eq("within_layer_span")].set_index("width_um")
    effects = [float(old.loc[w, "old_sharpness_sup_minus_deep"]) for w in [0, 100, 200]] + [float(exact.synthetic_slope.iloc[0])]
    texts = ["Original, 0 µm", "Original, 100 µm", "Original, 200 µm", "Matched-column model"]
    ax_b.barh([3, 2, 1, 0], effects, height=0.45, color=[LIGHT_GRAY] * 3 + [H_COBALT], edgecolor=BLACK, lw=0.35)
    for k, val in enumerate(effects):
        ax_b.scatter(val, 3 - k, s=16, color=H_COBALT if k == 3 else BLACK, zorder=4)
        ax_b.text(max(val, 0) + 0.04, 3 - k, "≈0" if abs(val) < 1e-12 else f"{val:.3f}", va="center", fontsize=5.4)
    ax_b.axvline(0.0, color=BLACK, lw=0.55)
    ax_b.set(yticks=[3, 2, 1, 0], yticklabels=texts, xlim=(-0.03, 1.32), ylim=(-0.5, 3.5), xlabel="Shallow–deep difference (synthetic units/mm)")
    ax_b.set_title("Pure-depth synthetic control (ABCA-1, L2/3−L5)", fontsize=5.4, pad=2.5)

    # Row 2: Panels c & d (Full 6-contrast observed & nonlinear depth-only spline controls with explicit L2/3-L5 & L2/3-L6!)
    order_c = [(na, nb, lay) for lay in ["L2/3-L5", "L2/3-L6"] for na, nb in [(0, 1), (2, 1), (3, 2)]]
    full_ylbls = [f"IC{a}−IC{b}  {lay.replace('-', '−')}" for a, b, lay in reversed(order_c)]
    for let, x0, models, title, xlab in [
        ("c", 28.0, ["tangent_primary", "tangent_natural_depth_spline"], "Observed scores on matched columns", "Network difference in layer contrast (SD/mm)"),
        ("d", 119.0, ["synthetic_depth_only", "synthetic_natural_depth_spline"], "Nonlinear depth-only control", "Network difference (synthetic units/mm)"),
    ]:
        p_let(fig, x0 - 25.5, 64.5, let, H_mm)
        ax_cd = mm_ax(fig, x0, 75.0, 61.0, 48.0, H_mm)
        ax_cd.axvline(0.0, color=REF_GRAY, lw=0.55, ls="--", zorder=0)
        for j, (model_k, col, mk, lbl_m) in enumerate(zip(models, [H_COBALT, H_VERMILION], ["o", "s"], ["Cubic depth", "Natural spline"])):
            vals = rad[rad.model.eq(model_k)].set_index(["network_a", "network_b", "layers"])
            for i, k in enumerate(order_c):
                r = vals.loc[k]
                yv = 5 - i + (0.16 if j == 0 else -0.16)
                ax_cd.hlines(yv, r.strict_1mm_ci_low, r.strict_1mm_ci_high, color=col, lw=0.85, zorder=2)
                ax_cd.scatter(r.estimate, yv, s=16, marker=mk, edgecolor=col, lw=0.8,
                              facecolor=col if r.strict_1mm_q_planned_six < 0.05 else "#FFFFFF", zorder=4, label=lbl_m if i == 0 else None)
        ax_cd.set(yticks=range(6), yticklabels=full_ylbls, ylim=(-0.55, 5.55), xlabel=xlab)
        ax_cd.set_title(title, fontsize=5.5, fontweight="bold", pad=16.5)
        ax_cd.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=5.1, handletextpad=0.25, columnspacing=0.7)

    mm_text(fig, 15.0, 133.5, "c–d: Full laminar contrasts (L2/3−L5, L2/3−L6); horizontal bars show 1-mm spatial-block 95% CIs; filled markers denote 6-test BH q < 0.05.", H_mm, fontsize=5.0)
    save_supp_black_arial(fig, "FigS5_Mouse_Depth_and_Laminar_Controls_v12")


# ---------------------------------------------------------------------------
# FIG. S6 (v12): Mouse Whole-Brain 13-Network & Neurotransmitter Receptor Maps (Exact 296/292/121!)
# ---------------------------------------------------------------------------
def build_figs6_v12() -> None:
    print("=== [S6/11] Rendering Fig. S6 (v12): Whole-Brain 13-Network & Receptor Maps (296/292/121) ===", flush=True)
    ccf_res = p0._load_ccf_slice_resources()
    fig = plt.figure(figsize=(183 / 25.4, 174 / 25.4), facecolor="white")
    y0_d, y1_d, _, _ = ccf_res["crop_boxes"]["dorsal"]
    y0_l, y1_l, _, _ = ccf_res["crop_boxes"]["lateral"]
    h_d, h_l = float(y1_d - y0_d), float(y1_l - y0_l)
    top_gs = gridspec.GridSpec(2, 4, width_ratios=[1, 1, 1, 0.14], height_ratios=[h_d, h_l], wspace=0.06, hspace=0.05, left=0.052, right=0.972, top=0.955, bottom=0.560)
    bot_gs = gridspec.GridSpec(1, 3, width_ratios=[0.70, 0.82, 0.88], wspace=0.26, left=0.092, right=0.922, top=0.475, bottom=0.060)

    rhier = pd.read_csv(p0.WB_DIR / "03_boundary_hierarchy_gradients/region_cortical_hierarchy_proxy_table_v2.csv")
    rrec = pd.read_csv(p0.BASE_DIR / "dmn_neurotransmitter_distribution_outputs_v2_statsfix/05_receptor_transporter_stability/receptor_transporter_family_module_scores.csv")
    acr_depth = ccf_res["acr_to_depth"]
    for ci, (rlab, zmap) in enumerate([
        ("S–A hierarchy", p0._build_z_region_map(rhier, "cortical_hierarchy_proxy", acr_depth)),
        ("Glutamate rec.", p0._build_z_region_map(rrec, "glutamate_module_score", acr_depth)),
        ("Serotonin rec.", p0._build_z_region_map(rrec, "serotonin_module_score", acr_depth)),
    ]):
        img_d, img_l = p0._render_huntenburg_surface_views(ccf_res, zmap, DIV, vmin=-2.0, vmax=2.0, bipolar_contours=True)
        ax_d = fig.add_subplot(top_gs[0, ci]); ax_d.imshow(img_d, interpolation="bilinear"); ax_d.axis("off")
        ax_d.text(0.50, 1.03, rlab, transform=ax_d.transAxes, ha="center", va="bottom", fontsize=6.2, fontweight="bold")
        if ci == 0:
            ax_d.text(-0.12, 1.08, "a", transform=ax_d.transAxes, fontsize=8.0, fontweight="bold", ha="left", va="top")
            ax_d.text(-0.06, 0.50, "Dorsal", transform=ax_d.transAxes, ha="right", va="center", fontsize=5.8, rotation=90)
        ax_l = fig.add_subplot(top_gs[1, ci]); ax_l.imshow(img_l, interpolation="bilinear"); ax_l.axis("off")
        if ci == 0:
            ax_l.text(-0.06, 0.50, "Lateral", transform=ax_l.transAxes, ha="right", va="center", fontsize=5.8, rotation=90)
    cax = fig.add_subplot(top_gs[:, 3]); cax.axis("off")
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-2.0, 2.0), cmap=DIV), cax=cax.inset_axes([0.14, 0.14, 0.34, 0.72]))
    cb.set_ticks([-2, -1, 0, 1, 2]); cb.ax.tick_params(labelsize=5.4, length=2); cb.set_label("Regional score (z)", fontsize=5.8); cb.outline.set_linewidth(0.5)

    ax_b = fig.add_subplot(bot_gs[0])
    ax_b.text(-0.35, 1.05, "b", transform=ax_b.transAxes, fontsize=8.0, fontweight="bold", ha="left", va="top")
    net_df = pd.read_csv(p0.WB_DIR / "01_network_gene_encoding_map/network_gene_predictability_summary_v2.csv").sort_values("spatial_block_2mm", ascending=True).reset_index(drop=True)
    yb = np.arange(len(net_df)); ax_b.axvline(0.0, color=BLACK, lw=0.6, ls="--")
    for yi, (_, r) in zip(yb, net_df.iterrows()):
        v_blk, v_fam, v_rnd = float(r["spatial_block_2mm"]), float(r["leave_region_family_out"]), float(r["random_5fold"])
        ax_b.plot([min(v_blk, v_fam), max(v_blk, v_fam, v_rnd)], [yi, yi], color="#DCDCDC", lw=1.0, zorder=1)
        ax_b.scatter([v_rnd], [yi], s=15, marker="D", color="#CFCFCF", edgecolor=CTRL, lw=0.4, zorder=2)
        ax_b.scatter([v_fam], [yi], s=17, marker="s", color=H_TANGERINE, edgecolor=H_VERMILION, lw=0.45, zorder=3)
        is_ica = "ICA" in str(r["network_source"])
        ax_b.scatter([v_blk], [yi], s=23 if is_ica else 19, marker="o", color=H_COBALT if is_ica else H_SKY, edgecolor=BLACK, lw=0.45, zorder=4)
    nice_net = {
        "Whitesell_IC_comp_0": "IC0 (DMN)", "Whitesell_IC_comp_1": "IC1 (SSp)", "Whitesell_IC_comp_2": "IC2 (MO)",
        "Whitesell_IC_comp_3": "IC3 (VIS)", "Whitesell_IC_comp_4": "IC4 (Mix)", "Atlas_DMN_prior": "Atlas DMN",
        "Atlas_sensorimotor": "Sensorimotor", "Atlas_visual": "Visual", "Atlas_auditory": "Auditory",
        "Atlas_hippocampal": "Hippocampal", "Atlas_thalamic": "Thalamic", "Atlas_striatal": "Striatal",
        "Atlas_control_salience_frontal": "Frontal/ctrl",
    }
    ax_b.set_yticks(yb)
    for lbl_obj, (_, r) in zip(ax_b.set_yticklabels([nice_net.get(x, x) for x in net_df["network_id"]], fontsize=5.4), net_df.iterrows()):
        if "ICA" in str(r["network_source"]):
            lbl_obj.set_fontweight("bold")
    ax_b.set_xlim(-0.14, 0.74); ax_b.set_xlabel(r"Gene-to-network CV $R^2$", fontsize=5.9)
    ax_b.legend(handles=[
        Line2D([0], [0], marker="o", color="w", mfc=H_COBALT, mec=BLACK, ms=3.8, label="2-mm blk (ICA)"),
        Line2D([0], [0], marker="s", color="w", mfc=H_TANGERINE, mec=H_VERMILION, ms=3.5, label="Leave fam."),
        Line2D([0], [0], marker="D", color="w", mfc="#CFCFCF", mec=CTRL, ms=3.4, label="Rand 5-fold"),
    ], loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, fontsize=5.0, handletextpad=0.2)

    bh5 = pd.read_csv(p0.PLANB_DIR / "planB_fig5_5ica_boundary_gradients.csv")
    pred_cols = [("cortical_hierarchy_proxy", "S–A"), ("Whitesell_IC_comp_1_signed_distance_to_boundary_mm", "IC1"),
                 ("Whitesell_IC_comp_2_signed_distance_to_boundary_mm", "IC2"), ("Whitesell_IC_comp_3_signed_distance_to_boundary_mm", "IC3"),
                 ("Whitesell_IC_comp_4_signed_distance_to_boundary_mm", "IC4"), ("Whitesell_IC_comp_0_signed_distance_to_boundary_mm", "IC0"),
                 ("Atlas_sensorimotor_signed_distance_to_boundary_mm", "SMN")]
    targ_rows = [("comp_1_molecular_axis", "IC1 axis"), ("comp_2_molecular_axis", "IC2 axis"), ("comp_3_molecular_axis", "IC3 axis"),
                 ("comp_4_molecular_axis", "IC4 axis"), ("comp_0_molecular_axis", "IC0 axis"),
                 ("EI_cell_ratio", "E/I ratio"), ("L5_IT_fraction", "L5 IT"), ("L6_CT_fraction", "L6 CT"), ("Pvalb_fraction", "Pvalb"), ("Sst_fraction", "Sst"),
                 ("glutamate_module_score", "Glut rec."), ("gaba_module_score", "GABA rec."), ("serotonin_module_score", "Sero rec."), ("dopamine_module_score", "Dopa rec.")]
    results = bh5.set_index(["target", "predictor"], verify_integrity=True).loc[pd.MultiIndex.from_product([[t for t, _ in targ_rows], [p for p, _ in pred_cols]])]
    shape = (len(targ_rows), len(pred_cols))
    mat_reg, sig_reg = results["spearman_r"].to_numpy().reshape(shape), results["q_moran_3d"].to_numpy().reshape(shape) < 0.05
    mat_blk, sig_blk = results["block_mean_rho"].to_numpy().reshape(shape), results["q_block"].to_numpy().reshape(shape) < 0.05

    def fmt_rho(v: float, starred: bool) -> str:
        s_v = "0.00" if abs(v) < 0.005 else f"{v:+.2f}"
        return f"{s_v}*" if starred else s_v

    ax_c1 = fig.add_subplot(bot_gs[1])
    ax_c1.text(-0.32, 1.05, "c", transform=ax_c1.transAxes, fontsize=8.0, fontweight="bold", ha="left", va="top")
    ax_c1.imshow(mat_reg, cmap=DIV, vmin=-0.80, vmax=0.80, aspect="auto")
    for i in range(shape[0]):
        for j in range(shape[1]):
            v, st = mat_reg[i, j], bool(sig_reg[i, j])
            ax_c1.text(j, i, fmt_rho(v, st), ha="center", va="center", fontsize=5.0, fontweight="bold" if st else "normal", color="white" if abs(v) > 0.48 else BLACK)
    ax_c1.axhline(4.5, color="white", lw=1.2); ax_c1.axhline(9.5, color="white", lw=1.2)
    ax_c1.set_xticks(range(len(pred_cols))); ax_c1.set_xticklabels([x[1] for x in pred_cols], fontsize=5.2)
    ax_c1.set_yticks(range(len(targ_rows))); ax_c1.set_yticklabels([x[1] for x in targ_rows], fontsize=5.2)
    ax_c1.set_title(r"Regional $\rho$ (*Moran $q$<.05)" + "\n(296 / 292 / 121 areas)", fontsize=5.3, pad=3.0)
    for y_grp, grp_txt in [(2.0, "296a\n43b"), (7.0, "292a\n43b"), (11.5, "121a\n24b")]:
        ax_c1.text(1.04, y_grp, grp_txt, transform=ax_c1.get_yaxis_transform(), ha="left", va="center", fontsize=5.0, fontweight="bold")
    for sp in ax_c1.spines.values():
        sp.set_visible(False)
    ax_c1.tick_params(length=0)

    ax_c2 = fig.add_subplot(bot_gs[2])
    im_c2 = ax_c2.imshow(mat_blk, cmap=DIV, vmin=-0.80, vmax=0.80, aspect="auto")
    for i in range(shape[0]):
        for j in range(shape[1]):
            v, st = mat_blk[i, j], bool(sig_blk[i, j])
            ax_c2.text(j, i, fmt_rho(v, st), ha="center", va="center", fontsize=5.0, fontweight="bold" if st else "normal", color="white" if abs(v) > 0.48 else BLACK)
    ax_c2.axhline(4.5, color="white", lw=1.2); ax_c2.axhline(9.5, color="white", lw=1.2)
    ax_c2.set_xticks(range(len(pred_cols))); ax_c2.set_xticklabels([x[1] for x in pred_cols], fontsize=5.2)
    ax_c2.set_yticks(range(len(targ_rows))); ax_c2.set_yticklabels([])
    ax_c2.set_title(r"Block $\rho$ (*block $q$<.05)" + "\n(43 / 43 / 24 blocks)", fontsize=5.3, pad=3.0)
    for sp in ax_c2.spines.values():
        sp.set_visible(False)
    ax_c2.tick_params(length=0)
    cbar_c = fig.colorbar(im_c2, ax=ax_c2, fraction=0.055, pad=0.03)
    cbar_c.set_label(r"Spearman $\rho$", fontsize=5.6); cbar_c.ax.tick_params(labelsize=5.1, length=2); cbar_c.outline.set_linewidth(0.5)

    save_supp_black_arial(fig, "FigS6_Mouse_WholeBrain_13Networks_and_Receptors_v12")


def main() -> None:
    CHECKS.clear()
    build_figs1_v12()
    build_figs2_v12()
    with np.load(D15 / "voxel200_parcellation_free/voxel200_dorsal_maps.npz") as atlas:
        build_figs3_v12(atlas)
    build_figs4_v12()
    build_figs5_v12()
    build_figs6_v12()
    log_path = SUITE_V12 / "supp_batch1_audit_v12.txt"
    log_path.write_text("\n".join(CHECKS) + "\n", encoding="utf-8")
    print(f"[SUPP BATCH 1 COMPLETE] {len(CHECKS)} checks PASSED -> {log_path}", flush=True)


if __name__ == "__main__":
    main()
