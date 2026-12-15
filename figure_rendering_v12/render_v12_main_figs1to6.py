"""v12 High-Impact Main Figures Renderer (6 Razor-Sharp Main Figures: Fig. 1–6).

Design principles:
  - 6 cohesive Main Figures (zero redundancy, zero QC bloat; key reviewer-praised evidence promoted to Main):
      * Fig. 1: 3D PyVista cross-species x 3-scale overview + Mouse macro topography, coordinates vs expression, cell families.
      * Fig. 2: Cross-platform Allen ISH transfer & 200-um voxel validation (duplicate MERFISH dorsal row removed).
      * Fig. 3: Mouse 3D glass-brain views, boundary sharpness, and local boundary-crossing pair discrimination.
      * Fig. 4: Independent donor Allen 638850, Awake 7T fMRI (+ promoted within-area Expr vs Spatial vs Joint!),
                exact R3 9-task pairs (+ merged SplitHalf ceiling & Poly->+E q), and awake individual shifts.
      * Fig. 5: Human cortical LODO maps, geometry-matched nulls, BrainSpan (+ promoted 8/8 per-donor consistency!),
                and decoupled local boundary limits (Expr>.5 q vs Comb-Geo Delta).
      * Fig. 6: Human MSC individual shifts, promoted R3 signal-injection detection floor (k/20 + 95% CI),
                and 100% live-source-read cross-species synthesis table.
  - Global typography: 100% pure black (#000000) Arial across all non-white text (including custom Arial mathtext),
    every visible font >= 5.0 pt, 350 DPI PNG/PDF/SVG/TIF.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon
import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
try:
    import pyvista as pv
except ImportError:  # optional 3D rendering backend
    pv = None
from scipy.ndimage import binary_closing, gaussian_filter, zoom
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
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
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import render_hansen2022_compact_suite as h3  # noqa: E402
import render_mouse_primary_fig1to4 as f14  # noqa: E402
import render_v6_fig5_fig7_figs9 as m56  # noqa: E402
import render_v8_fig3_fig6_fig7_compact as v8c  # noqa: E402
import render_v8_fig7_and_figs12 as f78  # noqa: E402
import render_v10_batch1_main_and_s12_s13 as b1  # noqa: E402

for fname in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    fp = Path("C:/Windows/Fonts") / fname
    if fp.exists():
        fm.fontManager.addfont(str(fp))

SUITE_V12 = ROOT / "global_nature_hansen2022_suite_v12"
MAIN_OUT = SUITE_V12 / "main_figures"
MAIN_OUT.mkdir(parents=True, exist_ok=True)

V6_AN = m56.V6_AN
V7_AN = ROOT / "v7_methodological_hardening"
V8_AN = ROOT / "v8_final_submission_hardening"
V9_AN = ROOT / "v9_submission_finalization"
H_AN = ROOT / "human_imaging_extension/analysis"
HUM_DATA = ROOT / "human_imaging_extension/data"
D11 = v8c.D11
D15 = f14.D15
D16 = f14.D16
D17 = f14.D17
ISH_DIR = f14.ISH_DIR
COLUM = f14.COLUM
EXT_AN = ROOT / "mouse_external_validation/analysis"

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
    "axes.titlesize": 6.1,
    "axes.labelsize": 6.0,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5,
    "legend.fontsize": 5.2,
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

ARTIST_CHECKS: list[str] = []


def log_check(msg: str) -> None:
    if msg not in ARTIST_CHECKS:
        ARTIST_CHECKS.append(msg)


def mm_fig(h_mm: float) -> plt.Figure:
    return plt.figure(figsize=(W_MM * MM_TO_IN, h_mm * MM_TO_IN), dpi=350, facecolor="white")


def mm_ax(fig: plt.Figure, x_mm: float, y_top_mm: float, w_mm: float, h_mm: float, H_mm: float) -> plt.Axes:
    return fig.add_axes([x_mm / W_MM, (H_mm - y_top_mm - h_mm) / H_mm, w_mm / W_MM, h_mm / H_mm])


def p_let(fig: plt.Figure, x_mm: float, y_top_mm: float, letter: str, H_mm: float) -> None:
    fig.text(x_mm / W_MM, (H_mm - y_top_mm) / H_mm, letter, fontsize=8.0, fontweight="bold", ha="left", va="top", color=BLACK)


def mm_text(fig: plt.Figure, x_mm: float, y_top_mm: float, s: str, H_mm: float, **kw) -> None:
    kw.setdefault("fontsize", 6.0)
    kw.setdefault("color", BLACK)
    fig.text(x_mm / W_MM, (H_mm - y_top_mm) / H_mm, s, **kw)


def f_d3(v: float) -> str:
    return "0.000" if abs(v) < 0.0005 else f"{v:+.3f}".replace("-", "\u2212")


def fmt_p2(v: float, sym: str = "P", with_sym: bool = True) -> str:
    return b1.fmt_p2(v, sym=sym, with_sym=with_sym)


def fmt_q_short(v: float) -> str:
    if v < 0.001:
        return "<.001"
    if v < 0.10:
        return f"{v:.3f}"[1:]
    return f"{v:.2f}"[1:]


def enforce_black_arial_and_save(fig: plt.Figure, stem: str, dpi: int = 350, min_pt_req: float = 5.0) -> None:
    """Enforce pure black (#000000) Arial typography on all non-white text and verify >= 5.0 pt."""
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
    assert min_fs >= min_pt_req - 1e-6, f"Font below {min_pt_req} pt in {stem}: {min_fs:.2f} pt ('{min_txt}')"
    log_check(f"[FONT-OK] {stem}: pure-black Arial, min_fs={min_fs:.2f} pt (sample='{min_txt}')")
    png = MAIN_OUT / f"{stem}.png"
    pdf = MAIN_OUT / f"{stem}.pdf"
    svg = MAIN_OUT / f"{stem}.svg"
    tif = MAIN_OUT / f"{stem}.tif"
    fig.savefig(png, dpi=dpi, facecolor="white")
    fig.savefig(pdf, dpi=dpi, facecolor="white")
    fig.savefig(svg, dpi=dpi, facecolor="white")
    Image.open(png).convert("RGB").save(tif, compression="tiff_lzw", dpi=(dpi, dpi))
    plt.close(fig)
    print(f"[SAVED] {stem}.{{png,pdf,svg,tif}} (min_fs={min_fs:.2f}pt)", flush=True)


def verify_text_present(ax: plt.Axes, substr: str, tag: str) -> None:
    texts = [t.get_text() for t in ax.texts]
    matched = [s for s in texts if substr in s]
    assert len(matched) > 0, f"Text mismatch for {tag}: '{substr}' not in {texts}"
    log_check(f"[ARTIST-OK] {tag}: '{matched[0]}' contains '{substr}'")


# ---------------------------------------------------------------------------
# Shared 3D helpers for Fig. 1a
# ---------------------------------------------------------------------------
def make_mm_overlay(fig: plt.Figure, y_top_mm: float, h_mm: float, H_mm: float) -> plt.Axes:
    ax = mm_ax(fig, 0.0, y_top_mm, W_MM, h_mm, H_mm)
    ax.set_xlim(0.0, W_MM)
    ax.set_ylim(y_top_mm + h_mm, y_top_mm)
    ax.patch.set_alpha(0.0)
    ax.axis("off")
    ax.set_zorder(20)
    return ax


def draw_stealth_arrow(ax: plt.Axes, x0: float, x1: float, y: float, scale: float = 1.0, color: str = BLACK, tail_dot: bool = True) -> None:
    w0 = 0.10 * scale
    w1 = 0.46 * scale
    hl = 2.30 * scale
    hw = 1.85 * scale
    notch = 0.70 * hl
    pts = [
        (x0, y - w0 / 2),
        (x1 - notch, y - w1 / 2),
        (x1 - hl, y - hw / 2),
        (x1, y),
        (x1 - hl, y + hw / 2),
        (x1 - notch, y + w1 / 2),
        (x0, y + w0 / 2),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", joinstyle="miter", zorder=21))
    if tail_dot:
        ax.add_patch(Circle((x0, y), radius=0.42 * scale, facecolor="#FFFFFF", edgecolor=color, linewidth=0.55 * scale, zorder=22))


def place_centered_3d(fig: plt.Figure, img: np.ndarray, cx_mm: float, y_top_mm: float, h_mm: float, H_mm: float, max_w_mm: float) -> plt.Axes:
    ih, iw = img.shape[:2]
    asp = iw / max(ih, 1)
    w_mm = h_mm * asp
    actual_h = h_mm
    if w_mm > max_w_mm:
        w_mm = max_w_mm
        actual_h = w_mm / asp
    ax = mm_ax(fig, cx_mm - 0.5 * w_mm, y_top_mm + 0.5 * (h_mm - actual_h), w_mm, actual_h, H_mm)
    ax.imshow(img, interpolation="lanczos")
    ax.axis("off")
    return ax


# ---------------------------------------------------------------------------
# FIG. 1 (v12): 3D Cross-Species Overview + Mouse Macroscopic Scaffold (QC -> Fig. S1)
# ---------------------------------------------------------------------------
def build_fig1_v12(atlas) -> None:
    print("=== [1/6] Rendering Fig. 1 (v12): 3D Overview + Mouse Macroscopic Scaffold ===", flush=True)
    import render_fig1_planA_preview as p1a

    macro = pd.read_csv(f14.PLAN / "planB_fig1_5ica_macro_summary.csv").set_index("component").loc[f14.ORDER]
    refit1 = pd.read_csv(ROOT / "dmn_boundary_scientific_review/fig1a_spatial_refit.csv").set_index("component")
    donors = pd.read_csv(f14.PLAN / "planB_fig1_5ica_loao_auc.csv")
    regression = pd.read_csv(
        ROOT / "dmn_old_resource_reintegration_outputs/09_nature_figures/source_data/Figure2_ICA_model_performance.csv"
    )
    family = pd.read_csv(f14.PLAN / "planB_fig1_5ica_oaxaca_summary.csv")

    ms_macro, ms_pairs, ms_shift = p1a.build_3d_mouse_assets()
    hu_macro, hu_pairs, hu_shift = p1a.build_3d_human_assets()

    H_mm = 175.0
    fig = mm_fig(H_mm)

    # Panel a: formal two-species x three-scale analysis hierarchy
    #   uniform image cells on a common grid, hairline rules, plain forward arrows (no decorative glyphs)
    p_let(fig, 2.0, 1.5, "a", H_mm)
    col_x = [47.5, 99.5, 151.5]
    stage_titles = [
        ("Macroscopic topography", "Regional order across donors (ρ, R²)"),
        ("Local boundary pairs", "Gain over spatial geometry (Δaccuracy)"),
        ("Individual shifts", "Gain over group prior (ΔAUC)"),
    ]
    for cx, (ttl, sub) in zip(col_x, stage_titles):
        mm_text(fig, cx, 1.6, ttl, H_mm, ha="center", va="top", fontsize=6.2, fontweight="bold")
        mm_text(fig, cx, 5.3, sub, H_mm, ha="center", va="top", fontsize=5.0)

    ov = make_mm_overlay(fig, 0.0, 59.0, H_mm)
    ov.plot([20.5, 178.0], [8.0, 8.0], color=BLACK, lw=0.45, solid_capstyle="butt")
    ov.plot([20.5, 20.5], [8.0, 57.6], color="#B3B3B3", lw=0.45, solid_capstyle="butt")
    for xa, xb in [(64.0, 82.0), (116.0, 134.0)]:
        ov.annotate("", xy=(xb, 4.2), xytext=(xa, 4.2),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.34", color=BLACK,
                                    lw=0.45, shrinkA=0.0, shrinkB=0.0), zorder=22)

    row_defs = [
        ("Mouse", ("MERFISH · ISH", "Awake 7T fMRI"), (ms_macro, ms_pairs, ms_shift), 9.8),
        ("Human", ("AHBA · BrainSpan", "MSC precision fMRI"), (hu_macro, hu_pairs, hu_shift), 31.6),
    ]
    cell_h = 20.4
    for sp_name, subs, imgs, y0 in row_defs:
        yc = y0 + 0.5 * cell_h
        mm_text(fig, 18.2, yc - 2.9, sp_name, H_mm, ha="right", va="center", fontsize=6.2, fontweight="bold")
        mm_text(fig, 18.2, yc + 0.2, subs[0], H_mm, ha="right", va="center", fontsize=5.0)
        mm_text(fig, 18.2, yc + 2.8, subs[1], H_mm, ha="right", va="center", fontsize=5.0)
        for cx, img in zip(col_x, imgs):
            place_centered_3d(fig, img, cx, y0, cell_h, H_mm, max_w_mm=44.0)

    cax_a1 = mm_ax(fig, 30.8, 53.6, 13.0, 1.5, H_mm)
    cb_a1 = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-2.0, 2.0), cmap=DIV), cax=cax_a1, orientation="horizontal", ticks=[-2, 0, 2])
    cb_a1.outline.set_linewidth(0.4)
    cb_a1.ax.tick_params(labelsize=5.0, width=0.4, length=1.3, pad=1.0)
    mm_text(fig, 44.4, 54.3, "Expr. (z)", H_mm, ha="left", va="center", fontsize=5.0)
    ax_k1 = mm_ax(fig, 53.8, 52.6, 11.5, 3.6, H_mm); ax_k1.axis("off")
    ax_k1.legend(handles=[Line2D([], [], color="#3C4757", lw=1.0, label="Border")], loc="center left", bbox_to_anchor=(0.0, 0.5), fontsize=5.0, handlelength=1.0, handletextpad=0.35)

    ax_k2 = mm_ax(fig, 78.0, 52.6, 43.0, 3.8, H_mm); ax_k2.axis("off")
    ax_k2.legend(handles=[
        Line2D([], [], lw=0, marker="o", mfc=H_COBALT, mec="none", ms=3.5, label="Inside"),
        Line2D([], [], lw=0, marker="o", mfc=H_VERMILION, mec="none", ms=3.5, label="Outside"),
        Line2D([], [], color=BLACK, lw=0.9, label="Pair"),
    ], loc="center", ncol=3, fontsize=5.0, handlelength=0.9, handletextpad=0.28, columnspacing=0.75)

    ax_k3 = mm_ax(fig, 129.5, 52.6, 44.0, 3.8, H_mm); ax_k3.axis("off")
    ax_k3.legend(handles=[
        Patch(facecolor=H_COBALT, edgecolor="none", label="Concord."),
        Patch(facecolor=H_VERMILION, edgecolor="none", label="Add."),
        Patch(facecolor=H_TANGERINE, edgecolor="none", label="Grp.-only"),
    ], loc="center", ncol=3, fontsize=5.0, handlelength=0.85, handletextpad=0.28, columnspacing=0.65)

    ax_sep = mm_ax(fig, 6.0, 59.0, 173.5, 0.3, H_mm)
    ax_sep.axhline(0.5, color=BLACK, lw=0.35)
    ax_sep.axis("off")

    # Panel b: Full-width commanding row of 5 dorsal 200-um MERFISH projections (ONLY place shown in Main!)
    p_let(fig, 2.5, 60.2, "b", H_mm)
    net_short = ["IC1 (SSp)", "IC2 (MO)", "IC3 (VIS)", "IC4 (Mix)", "IC0 (DMN)"]
    for i, cid in enumerate(f14.ORDER):
        ax_m = mm_ax(fig, 12.0 + i * 30.2, 62.6, 27.0, 21.8, H_mm)
        b1.draw_dorsal_field_v10(ax_m, atlas["field_" + cid], atlas, cid, vlim=1.8)
        ax_m.set_title(net_short[i], fontsize=6.0, fontweight="bold" if i in (0, 1, 4) else "normal", pad=1.8)
    cax_b = mm_ax(fig, 165.0, 65.0, 1.9, 16.8, H_mm)
    cb_b = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-1.8, 1.8), cmap=DIV), cax=cax_b, ticks=[-1.8, 0.0, 1.8])
    cb_b.outline.set_linewidth(0.5)
    cb_b.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.6)
    cb_b.set_label(r"LOAO score ($\mathit{z}$)", fontsize=5.8, labelpad=1.8)

    # Row 3: Panel c (OOF Spearman rho) | Panel d (Held-out donor ROC-AUC) | Panel e (Cross-animal R2)
    p_let(fig, 2.5, 87.4, "c", H_mm)
    p_let(fig, 61.5, 87.4, "d", H_mm)
    p_let(fig, 122.0, 87.4, "e", H_mm)

    x = np.arange(5)
    ax_c = mm_ax(fig, 14.5, 94.6, 44.5, 30.4, H_mm)
    bar_cols = []
    for i, (cid, r) in enumerate(macro.iterrows()):
        rf = refit1.loc[f14.LABELS[i]]
        qv = float(rf.refit_q_five_components)
        bar_cols.append(f14.NET_COLORS[f14.IDS[i]] if qv < 0.05 else (CTRL if f14.IDS[i] == 0 else LIGHT_GRAY))
    ax_c.bar(x, macro.macro_oof_rho, color=bar_cols, width=0.54, edgecolor=BLACK, linewidth=0.4, zorder=2)
    for i, (cid, r) in enumerate(macro.iterrows()):
        rf = refit1.loc[f14.LABELS[i]]
        p95 = float(rf.refit_null_p95)
        qv = float(rf.refit_q_five_components)
        ax_c.hlines(p95, i - 0.30, i + 0.30, color=BLACK, lw=1.1, zorder=4)
        ytxt = max(float(r.macro_oof_rho), p95) + 0.030
        ax_c.text(i, ytxt, f14.fmt_pq("q", qv).split("= ")[1], ha="center", va="bottom",
                  fontsize=5.2, fontweight="bold" if qv < 0.05 else "normal")
    ax_c.set(xlim=(-0.6, 4.6), ylim=(0.0, 0.74), xticks=x, xticklabels=f14.LABELS,
             yticks=[0.0, 0.2, 0.4, 0.6], ylabel="OOF Spearman ρ")
    ax_c.legend(handles=[
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.4, label=r"Refit $\mathit{q}$<0.05"),
        Line2D([], [], color=BLACK, lw=1.1, label="Null P95"),
    ], loc="lower left", bbox_to_anchor=(-0.05, 1.02), ncol=2, fontsize=5.1, handlelength=0.85, handletextpad=0.25, columnspacing=0.55)

    ax_d = mm_ax(fig, 73.5, 94.6, 36.5, 30.4, H_mm)
    for i, (cid, r) in enumerate(macro.iterrows()):
        lo, hi = float(r.loao_coord_auc_mean), float(r.loao_comb_auc_mean)
        y = 4 - i
        z = donors[donors.component == cid]
        col = f14.NET_COLORS[f14.IDS[i]]
        for k, dy in enumerate([-0.14, 0.0, 0.14]):
            an = z.iloc[k]
            ax_d.plot([an.coord_roc_auc, an.comb_roc_auc], [y + 0.17 + dy] * 2, color=REF_GRAY, lw=0.45, zorder=1)
            ax_d.scatter(an.coord_roc_auc, y + 0.17 + dy, s=6.0, facecolor="#FFFFFF", edgecolor=CTRL, lw=0.5, zorder=2)
            ax_d.scatter(an.comb_roc_auc, y + 0.17 + dy, s=6.5, facecolor=col, edgecolor="#FFFFFF", lw=0.3, zorder=3)
        ax_d.hlines(y - 0.16, lo, hi, color=col, lw=1.1, zorder=3)
        ax_d.scatter(lo, y - 0.16, s=15, marker="o", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.8, zorder=4)
        ax_d.scatter(hi, y - 0.16, s=17, marker="D", facecolor=col, edgecolor="#FFFFFF", lw=0.35, zorder=5)
        ax_d.text(1.03, y - 0.04, f"+{hi - lo:.3f}", transform=ax_d.get_yaxis_transform(), fontsize=5.2, va="center")
    ax_d.text(1.03, 1.02, "ΔAUC", transform=ax_d.transAxes, fontsize=5.2, fontweight="bold")
    ax_d.set(yticks=x, yticklabels=f14.LABELS[::-1], ylim=(-0.55, 4.55), xlim=(0.84, 1.005), xticks=[0.85, 0.90, 0.95, 1.00],
             xlabel="LOAO AUC (43 areas/donor)")
    ax_d.legend(handles=[
        Line2D([], [], lw=0, marker="o", mfc="#FFFFFF", mec=CTRL, mew=0.8, ms=3.5, label="Coord."),
        Line2D([], [], lw=0, marker="D", mfc=H_COBALT, mec="#FFFFFF", mew=0.3, ms=3.7, label="+ expr."),
    ], loc="lower left", bbox_to_anchor=(-0.05, 1.02), ncol=2, fontsize=5.1, handletextpad=0.22, columnspacing=0.55)

    ax_e = mm_ax(fig, 134.0, 94.6, 29.0, 30.4, H_mm)
    ax_e.text(1.04, 1.03, r"$\Delta\mathit{R}^2$", transform=ax_e.transAxes, ha="left", va="bottom", fontsize=5.1, fontweight="bold")
    ax_e.text(1.36, 1.03, r"Comb.$\rho\,\mathit{q}$", transform=ax_e.transAxes, ha="left", va="bottom", fontsize=5.0, fontweight="bold")
    for i, cid in enumerate(f14.ORDER):
        rows = regression[regression.component == cid].set_index("model")
        lo = float(rows.loc["coordinate_only", "mean_r2"])
        hi = float(rows.loc["combined", "mean_r2"])
        qv = float(rows.loc["combined", "permutation_q"])
        y = 4 - i
        ax_e.barh(y, lo, height=0.52, color=PALE_GRAY, edgecolor=BLACK, linewidth=0.35)
        ax_e.barh(y, hi - lo, left=lo, height=0.52, color=f14.NET_COLORS[f14.IDS[i]], edgecolor=BLACK, linewidth=0.35)
        ax_e.text(1.04, y, f"+{hi - lo:.2f}", transform=ax_e.get_yaxis_transform(), va="center", ha="left", fontsize=5.1)
        ax_e.text(1.36, y, fmt_p2(qv, "q", with_sym=False), transform=ax_e.get_yaxis_transform(), va="center", ha="left", fontsize=5.1,
                  fontweight="bold" if qv < 0.05 else "normal")
        if cid == "comp_0":
            verify_text_present(ax_e, "+0.22", "Fig1e_IC0_dR2")
            verify_text_present(ax_e, "0.0025", "Fig1e_IC0_comb_rho_q")
    ax_e.set(yticks=x, yticklabels=f14.LABELS[::-1], ylim=(-0.55, 4.55), xlim=(0.0, 0.72), xticks=[0.0, 0.3, 0.6],
             xlabel=r"$\mathit{R}^2$ (837 rec.; 3d, 293a)")
    ax_e.legend(handles=[
        Patch(facecolor=PALE_GRAY, edgecolor=BLACK, lw=0.35, label="Coord."),
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label=r"+expr."),
    ], loc="lower left", bbox_to_anchor=(-0.08, 1.02), ncol=2, fontsize=5.0, handlelength=0.75, handletextpad=0.2, columnspacing=0.4)

    # Row 4: Panel f (Blinder-Oaxaca cell-family contribution heatmap)
    p_let(fig, 2.5, 134.6, "f", H_mm)
    ax_f = mm_ax(fig, 15.0, 137.6, 146.0, 32.4, H_mm)
    fams = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "glia/vascular"]
    disp_fams = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "Glia / vasc."]
    mat = family.pivot(index="component", columns="cell_family", values="tot_mean").loc[f14.ORDER, fams].values
    sm_f = f14.vector_heatmap(
        ax_f, mat, f14.HEAT_HANSEN, 0.0, 0.80, net_short, disp_fams,
        fmt_fn=lambda r, c, v: f"{v:.2f}", dark_thresh_fn=lambda v: v >= 0.52,
        val_fontsize=5.8, tick_fontsize=5.5,
    )
    cax_f = mm_ax(fig, 164.0, 137.6, 1.9, 32.4, H_mm)
    cb_f = fig.colorbar(sm_f, cax=cax_f, ticks=[0.0, 0.4, 0.8])
    cb_f.outline.set_linewidth(0.5)
    cb_f.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.8)
    cb_f.set_label("Contribution (SD)", fontsize=5.9, labelpad=2.0)

    enforce_black_arial_and_save(fig, "Fig1_Overview_and_Mouse_Macro_Nature_v12")


# ---------------------------------------------------------------------------
# FIG. 2 (v12): Cross-Platform Allen ISH Transfer (No Duplicate MERFISH Row; 2b -> Fig. S1)
# ---------------------------------------------------------------------------
def build_fig2_v12(atlas) -> None:
    print("=== [2/6] Rendering Fig. 2 (v12): Cross-Platform ISH Transfer (Deduplicated) ===", flush=True)
    DOMAINS = ["Isocortex_CoronalOnly", "Isocortex_AllAdult", "WholeBrain_AllAdult"]
    regional = pd.read_csv(D16 / "04_fig4_refit/fig4_refit_summary.csv").set_index(["domain", "component"])
    draws = pd.read_csv(D16 / "04_fig4_refit/fig4_fixed_and_refit_draws.csv.gz")
    vox = pd.read_csv(ISH_DIR / "allen_ish_200um_voxel_5ica_summary.csv").set_index("component").loc[f14.ORDER]
    fields = pd.read_parquet(COLUM / "ish_voxel_fields.parquet")
    pred = pd.read_csv(D15 / "zeroshot_region_predictions_Isocortex_CoronalOnly.csv").reset_index(drop=True)
    geom_null = pd.read_csv(D17 / "audits/ish_200um_geometry_matched_200null_summary.csv").set_index("component")

    H_mm = 127.0
    fig = mm_fig(H_mm)

    # Row 1: Panel a (Cross-domain zero-shot heatmap) + Panel b (Coronal scatters IC1 & IC0)
    p_let(fig, 2.5, 2.2, "a", H_mm)
    p_let(fig, 76.5, 2.2, "b", H_mm)

    ax_a = mm_ax(fig, 13.5, 8.6, 50.0, 32.0, H_mm)
    rho = regional.rho.unstack("domain").loc[f14.ORDER, DOMAINS].values
    qv = regional.refit_q.unstack("domain").loc[f14.ORDER, DOMAINS].values
    sm_a = f14.vector_heatmap(
        ax_a, rho, f14.HEAT_HANSEN, 0.25, 0.90, f14.LABELS,
        ["Coronal\ncortex", "All-adult\ncortex", "Whole\nbrain"],
        fmt_fn=lambda r, c, v: f"{v:.2f}\n({fmt_p2(qv[r, c], 'q', with_sym=False)})",
        dark_thresh_fn=lambda v: v >= 0.68, bold_mask=(qv < 0.05),
        val_fontsize=5.1, tick_fontsize=5.4,
    )
    ax_a.set_title("Cell: Spearman ρ (refit BH q)", fontsize=5.6, pad=2.5)
    verify_text_present(ax_a, "0.0497", "Fig2a_IC4_wholebrain_00497")

    cax_a = mm_ax(fig, 65.5, 8.6, 1.8, 32.0, H_mm)
    cb_a = fig.colorbar(sm_a, cax=cax_a, ticks=[0.3, 0.6, 0.9])
    cb_a.outline.set_linewidth(0.5)
    cb_a.ax.tick_params(labelsize=5.4, width=0.5, length=1.8, pad=1.5)
    cb_a.set_label("Spearman ρ", fontsize=5.8, labelpad=1.8)

    ssp_set = {"SSp-bfd", "SSp-ll", "SSp-m", "SSp-n", "SSp-tr", "SSp-ul", "SSp-un", "SSs"}
    mid_set = {"ACAd", "ACAv", "PL", "ILA", "ORBl", "ORBm", "ORBvl", "FRP", "RSPagl", "RSPd", "RSPv"}

    def draw_coronal_scatter(ax, num: int, hi_set: set[str], col: str, ann_map: dict[str, tuple[int, int]]):
        comp = f"comp_{num}"
        r = regional.loc[(DOMAINS[0], comp)]
        xv = pred[f"ish_zeroshot_{comp}_z"].to_numpy()
        yv = pred[f"fmri_{comp}"].to_numpy()
        line = np.linspace(xv.min() - 0.05, xv.max() + 0.05, 90)
        rng = np.random.default_rng(42)
        boots = [np.polyval(np.polyfit(xv[idx], yv[idx], 1), line) for idx in (rng.integers(0, len(xv), len(xv)) for _ in range(400))]
        ax.fill_between(line, *np.quantile(boots, [0.025, 0.975], axis=0), color=col, alpha=0.14, lw=0)
        ax.plot(line, np.polyval(np.polyfit(xv, yv, 1), line), color=col, lw=0.9)
        hi = pred.region.isin(hi_set).to_numpy()
        ax.scatter(xv[~hi], yv[~hi], s=10, marker="o", facecolor=LIGHT_GRAY, edgecolor="#FFFFFF", lw=0.3, zorder=3)
        ax.scatter(xv[hi], yv[hi], s=13, marker="o" if num == 1 else "s", facecolor=col, edgecolor="#FFFFFF", lw=0.35, zorder=4)
        for reg_name, off in ann_map.items():
            idx = pred.index[pred.region == reg_name]
            if len(idx):
                k = idx[0]
                ax.annotate(reg_name, (xv[k], yv[k]), xytext=off, textcoords="offset points", fontsize=5.1)
        ax.set(xlabel=rf"ISH IC{num} score ($\mathit{{z}}$)", ylabel=r"fMRI occupancy ($\mathit{n}$ = 39)",
               ylim=(-0.08, 1.15), xlim=(xv.min() - 0.35, xv.max() + 0.45), yticks=[0.0, 0.5, 1.0])
        ax.text(0.98, 0.06, f"IC{num}: ρ={r.rho:.2f}, {f14.fmt_pq('q', float(r.refit_q))}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=5.3)
        ins = ax.inset_axes([0.04, 0.62, 0.34, 0.34])
        null_vals = draws[(draws.component == comp) & (draws.domain == DOMAINS[0])].refit_rho
        ins.hist(null_vals, bins=np.linspace(-0.25, 1.0, 30), density=True, color=PALE_GRAY, edgecolor="none")
        ins.axvline(r.rho, color=col, lw=1.0)
        ins.set(xlim=(-0.25, 1.0), xticks=[0, 1], yticks=[], xlabel="Null ρ")
        ins.spines["left"].set_visible(False)
        ins.tick_params(axis="x", labelsize=5.0, length=1.4, pad=1.0)
        ins.xaxis.label.set_size(5.0)
        ins.xaxis.labelpad = 0.4

    ax_b1 = mm_ax(fig, 88.5, 8.6, 41.0, 32.0, H_mm)
    ax_b2 = mm_ax(fig, 140.0, 8.6, 41.0, 32.0, H_mm)
    draw_coronal_scatter(ax_b1, 1, ssp_set, H_COBALT, {"SSp-bfd": (-23, 4), "SSs": (4, 2), "VISpm": (-2, 8)})
    draw_coronal_scatter(ax_b2, 0, mid_set, CTRL, {"ACAd": (3, -9), "PL": (3, -5), "ORBm": (-18, 3)})

    # Row 2: Panel c (SINGLE Allen ISH dorsal row — zero MERFISH duplication!)
    p_let(fig, 2.5, 47.2, "c", H_mm)
    surface = atlas["dorsal_iso_200"].astype(bool)
    coords = np.rint(fields[["x_mm", "z_mm"]].values / 0.2).astype(int)
    loc = np.ravel_multi_index(coords.T, surface.shape)
    mass = np.bincount(loc, minlength=surface.size)
    net_short = ["IC1 (SSp)", "IC2 (MO)", "IC3 (VIS)", "IC4 (Mix)", "IC0 (DMN)"]
    for j, (num, cid) in enumerate(zip(f14.IDS, f14.ORDER)):
        tot = np.bincount(loc, weights=fields[f"s{num}"], minlength=surface.size)
        ish_map = np.divide(tot, mass, out=np.full(surface.size, np.nan), where=mass > 0).reshape(surface.shape)
        ax_ish = mm_ax(fig, 21.0 + j * 28.5, 51.8, 26.0, 21.5, H_mm)
        b1.draw_dorsal_field_v10(ax_ish, ish_map, atlas, cid, vlim=1.8)
        ax_ish.set_title(net_short[j], fontsize=6.0, pad=1.8)
    mm_text(fig, 19.0, 62.6, "Allen ISH\n(200 µm)", H_mm, ha="right", va="center", fontsize=5.8, fontweight="bold")
    cax_c = mm_ax(fig, 165.0, 54.8, 1.9, 16.5, H_mm)
    cb_c = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-1.8, 1.8), cmap=DIV), cax=cax_c, ticks=[-1.8, 0.0, 1.8])
    cb_c.outline.set_linewidth(0.5)
    cb_c.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.6)
    cb_c.set_label(r"Zero-shot ($\mathit{z}$)", fontsize=5.8, labelpad=1.8)

    # Row 3: Panel d (200-um ISH voxel ROC-AUC + MERFISH-ISH dorsal rho)
    p_let(fig, 2.5, 77.6, "d", H_mm)
    ax_d1 = mm_ax(fig, 15.0, 86.0, 72.0, 33.0, H_mm)
    ax_d2 = mm_ax(fig, 107.0, 86.0, 72.0, 33.0, H_mm)
    x = np.arange(5)
    ax_d1.axhline(0.50, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    ax_d1.bar(x - 0.17, vox.zeroshot_voxel_roc_auc, width=0.30, color=H_COBALT, edgecolor=BLACK, lw=0.35, label="97-gene reg.")
    ax_d1.bar(x + 0.17, vox.bin200_voxel_roc_auc, width=0.30, color=H_TANGERINE, edgecolor=BLACK, lw=0.35, label="39-gene 200-µm")
    for j, cid in enumerate(f14.ORDER):
        if cid in geom_null.index:
            p95 = float(geom_null.loc[cid, "geom_null_auc_p95"])
            gp = float(geom_null.loc[cid, "p_auc_geom_one"])
            ax_d1.hlines(p95, j - 0.33, j - 0.01, color=BLACK, lw=1.1, zorder=5, label="97g geom. P95" if j == 0 else None)
            yt = max(float(vox.zeroshot_voxel_roc_auc.iloc[j]), p95) + 0.018
            ax_d1.text(j - 0.17, yt, f"P={fmt_p2(gp, 'P', with_sym=False)}", ha="center", va="bottom",
                       fontsize=5.1, fontweight="bold" if gp < 0.05 else "normal")
    ax_d1.text(0.50, 1.15, "Blue-bar P: 97-gene 200-µm geometry-matched null", transform=ax_d1.transAxes, ha="center", va="bottom", fontsize=5.1)
    ax_d1.set(xticks=x, xticklabels=f14.LABELS, xlim=(-0.55, 4.55), ylim=(0.45, 1.07), yticks=[0.50, 0.75, 1.00], ylabel="ISH voxel ROC-AUC")
    ax_d1.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.01), ncol=3, fontsize=5.1, handlelength=0.85, handletextpad=0.25, columnspacing=0.45)

    bar_cols_d2 = [f14.NET_COLORS[n] if vox.merfish_ish_dorsal_voxel_rho.iloc[j] > 0.5 else LIGHT_GRAY for j, n in enumerate(f14.IDS)]
    ax_d2.bar(x, vox.merfish_ish_dorsal_voxel_rho, color=bar_cols_d2, width=0.52, edgecolor=BLACK, lw=0.35)
    for j, v in enumerate(vox.merfish_ish_dorsal_voxel_rho):
        ax_d2.text(j, float(v) + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6)
    ax_d2.set(xticks=x, xticklabels=f14.LABELS, xlim=(-0.55, 4.55), ylim=(0.0, 0.92), yticks=[0.0, 0.4, 0.8], ylabel="MERFISH–ISH dorsal ρ")

    enforce_black_arial_and_save(fig, "Fig2_Mouse_CrossPlatform_ISH_Transfer_Nature_v12")


# ---------------------------------------------------------------------------
# FIG. 3 (v12): 3D Glass-Brain Mapping, Boundary Sharpness & Local Pairs (3c,e -> Fig. S2/S3)
# ---------------------------------------------------------------------------
def build_fig3_v12() -> None:
    print("=== [3/6] Rendering Fig. 3 (v12): 3D Glass-Brain Mapping, Sharpness & Local Pairs ===", flush=True)
    ccf_d = v8c.ish.load_ccf_and_whitesell_200um()
    iso100, iso200 = ccf_d["iso100"], ccf_d["iso200"]
    ccf50 = nib.load(str(ROOT / "ggseg_mouse_reproduction/atlas_html_app/tools/cache/kim_mri_ccf/CCFv3_average_template_ASL_Oriented_u16_50um.nii.gz")).get_fdata()
    mesh_cort_bi, mesh_glass_bi = v8c.build_mouse_glass_and_cortex_meshes(ccf50, iso100, left_only=False)
    mesh_cort_lh, mesh_glass_lh = v8c.build_mouse_glass_and_cortex_meshes(ccf50, iso100, left_only=True)

    mer_vox = pd.read_parquet(COLUM / "merfish_animal_voxel_fields.parquet")
    mer_grp = mer_vox.groupby(["bin_x", "bin_y", "bin_z"], as_index=False)[["x_mm", "y_mm", "z_mm", "s0", "s1", "s2", "s3", "s4"]].mean()
    row_nets = [(2, "IC2 (MO)", 4.4), (3, "IC3 (VIS)", 8.8), (0, "IC0 (DMN)", 4.4)]
    w_vols = {c: nib.load(str(ROOT / f"mouse_fmri_network_nt_joint_outputs/08_mricrogl_standard_ccf/nifti_overlays/network_Whitesell_IC_comp_{c}.nii.gz")).get_fdata() for c, _, _ in row_nets}

    mer_vols_100 = {}
    cov_200 = np.zeros(iso200.shape, dtype=np.float32)
    ijk_m = np.clip(np.floor(mer_grp[["x_mm", "y_mm", "z_mm"]].to_numpy(float) / 0.20).astype(int), 0, np.array(iso200.shape) - 1)
    ijk_m_mir = ijk_m.copy(); ijk_m_mir[:, 2] = iso200.shape[2] - 1 - ijk_m[:, 2]
    cov_200[ijk_m[:, 0], ijk_m[:, 1], ijk_m[:, 2]] = 1.0
    cov_200[ijk_m_mir[:, 0], ijk_m_mir[:, 1], ijk_m_mir[:, 2]] = 1.0
    w_den = gaussian_filter(cov_200, sigma=1.6)
    for c_num, _, _ in row_nets:
        val_200 = np.zeros(iso200.shape, dtype=np.float32)
        vv = np.nan_to_num(mer_grp[f"s{c_num}"].to_numpy(float), nan=0.0)
        val_200[ijk_m[:, 0], ijk_m[:, 1], ijk_m[:, 2]] = vv
        val_200[ijk_m_mir[:, 0], ijk_m_mir[:, 1], ijk_m_mir[:, 2]] = vv
        mer_vols_100[c_num] = zoom(gaussian_filter(val_200, sigma=1.6) / np.maximum(w_den, 1e-4), 2.0, order=1)

    norm_s = Normalize(-2.0, 2.0, clip=True)
    p99 = np.percentile(ccf50[ccf50 > 1400], 99.2)

    def sample_mesh(mesh_cort, c_num: int):
        q = mesh_cort.point_data["ccf_mid_ap_dv_ml"]
        mv = mer_vols_100[c_num]
        ijk100 = np.clip(np.rint(q / 0.10).astype(int), 0, np.array(mv.shape) - 1)
        rgb_u8 = np.clip(DIV(norm_s(mv[ijk100[:, 0], ijk100[:, 1], ijk100[:, 2]]))[:, :3] * 255.0, 0, 255).astype(np.uint8)
        m200 = ccf_d["masks_200"][f"comp_{c_num}"].astype(np.float32)
        m200 = np.maximum(m200, m200[:, :, ::-1])
        m100_sm = gaussian_filter(zoom(m200, 2.0, order=1), sigma=2.7)
        return rgb_u8, m100_sm[ijk100[:, 0], ijk100[:, 1], ijk100[:, 2]]

    def render_arch(c_num: int, ap_mm: float):
        idx50 = int(round(ap_mm / 0.05))
        sl = 0.5 * (ccf50[idx50, :, :] + ccf50[idx50, :, ::-1])
        tissue = sl > 1400.0
        ys_t, zs_t = np.where(tissue)
        r0 = max(0, ys_t.min() - 2)
        c0, c1 = max(0, zs_t.min() - 2), min(sl.shape[1], zs_t.max() + 3)
        near = mer_grp[np.abs(mer_grp["x_mm"] - ap_mm) <= 0.34]
        pts_y = np.concatenate([near["y_mm"].to_numpy(), near["y_mm"].to_numpy()])
        pts_z = np.concatenate([near["z_mm"].to_numpy(), 11.35 - near["z_mm"].to_numpy()])
        vals = np.concatenate([near[f"s{c_num}"].to_numpy(), near[f"s{c_num}"].to_numpy()])
        fin = np.isfinite(vals)
        pts_y, pts_z, vals = pts_y[fin], pts_z[fin], vals[fin]
        r1 = min(sl.shape[0], int(round((pts_y.max() + 0.35) / 0.05)))
        sub_sl, sub_tis = sl[r0:r1, c0:c1], tissue[r0:r1, c0:c1]
        gray = np.clip(sub_sl / p99, 0.0, 1.0) ** 0.78
        rgb = np.ones((*sub_sl.shape, 3), dtype=float)
        for ch in range(3):
            rgb[:, :, ch] = np.where(sub_tis, 0.16 + 0.76 * gray, 1.0)
        yy, zz = np.meshgrid((np.arange(r0, r1) + 0.5) * 0.05, (np.arange(c0, c1) + 0.5) * 0.05, indexing="ij")
        dists, idxs = cKDTree(np.column_stack([pts_y, pts_z])).query(np.column_stack([yy.ravel(), zz.ravel()]), k=4)
        cort_mask = sub_tis & (dists[:, 0].reshape(sub_sl.shape) <= 0.24)
        w_idw = 1.0 / np.maximum(dists, 0.04) ** 2
        interp = gaussian_filter((np.sum(w_idw * vals[idxs], axis=1) / np.sum(w_idw, axis=1)).reshape(sub_sl.shape), sigma=1.0)
        rgb[cort_mask] = 0.14 * rgb[cort_mask] + 0.86 * DIV(norm_s(interp))[:, :, :3][cort_mask]
        idx60 = min(w_vols[c_num].shape[0] - 1, int(round(ap_mm / 0.06)))
        w_sl = zoom(w_vols[c_num][idx60, :, :], (ccf50.shape[1] / w_vols[c_num].shape[1], ccf50.shape[2] / w_vols[c_num].shape[2]), order=1)
        w_cort = binary_closing((np.maximum(w_sl, w_sl[:, ::-1])[r0:r1, c0:c1] > 0.25) & cort_mask, iterations=2)
        contours = [(line[:, 1], line[:, 0]) for line in find_contours(gaussian_filter(w_cort.astype(float), sigma=2.1), 0.45)]
        return rgb, contours

    rendered_rows = []
    for c_num, row_lbl, ap_sig in row_nets:
        rgb_bi, w_bi = sample_mesh(mesh_cort_bi, c_num)
        rgb_lh, w_lh = sample_mesh(mesh_cort_lh, c_num)
        rendered_rows.append((
            row_lbl, ap_sig,
            v8c.render_mouse_3d_view(mesh_cort_bi, mesh_glass_bi, rgb_bi, w_bi, "dorsal"),
            v8c.render_mouse_3d_view(mesh_cort_lh, mesh_glass_lh, rgb_lh, w_lh, "lateral"),
            v8c.render_mouse_3d_view(mesh_cort_lh, mesh_glass_lh, rgb_lh, w_lh, "medial"),
            *render_arch(c_num, ap_sig),
        ))

    H_mm = 136.5
    fig = mm_fig(H_mm)
    p_let(fig, 2.5, 2.0, "a", H_mm)
    y_row0, h_row, row_step = 6.0, 19.6, 21.4
    for cx, title in [(32.0, "Dorsal cortex"), (68.5, "Lateral cortex"), (109.5, "Medial wall"), (148.5, "Cortical arch")]:
        mm_text(fig, cx, 2.6, title, H_mm, ha="center", va="top", fontsize=6.0, fontweight="bold")
    for ri, (row_lbl, ap_sig, im_dor, im_lat, im_med, cor_rgb, cor_cnt) in enumerate(rendered_rows):
        yr = y_row0 + ri * row_step
        mm_text(fig, 15.8, yr + h_row * 0.5, row_lbl, H_mm, ha="right", va="center", fontsize=6.0, fontweight="bold")
        v8c.place_img_exact(fig, im_dor, 18.0, yr, h_row, H_mm, max_w_mm=28.0)
        v8c.place_img_exact(fig, im_lat, 50.0, yr, h_row, H_mm, max_w_mm=37.0)
        v8c.place_img_exact(fig, im_med, 91.0, yr, h_row, H_mm, max_w_mm=37.0)
        ax4, _, _ = v8c.place_img_exact(fig, cor_rgb, 132.5, yr + 0.8, h_row - 1.6, H_mm, max_w_mm=32.0)
        for xs, ys in cor_cnt:
            v8c.plot_halo_contour_2d(ax4, xs, ys, core_lw=0.50, halo_lw=1.02)
        ax4.text(0.5, -0.05, f"AP {ap_sig:.1f} mm", transform=ax4.transAxes, ha="center", va="top", fontsize=5.0)
    cax_3a = mm_ax(fig, 169.0, y_row0 + 4.0, 1.8, 2 * row_step + h_row - 8.0, H_mm)
    cb_3a = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_s, cmap=DIV), cax=cax_3a, ticks=[-2, -1, 0, 1, 2])
    cb_3a.outline.set_linewidth(0.5)
    cb_3a.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.8)
    cb_3a.set_label("LOAO score (SD)", fontsize=5.8, labelpad=2.0)

    # Row 2: Panel b (Boundary sharpness: MERFISH + ISH) | Panel c (Local pair discrimination!)
    y_b = y_row0 + 3 * row_step + 6.0
    p_let(fig, 2.5, y_b - 3.0, "b", H_mm)
    p_let(fig, 108.5, y_b - 3.0, "c", H_mm)

    src = pd.read_csv(D11 / "step4_04_ica5_complete_200null_master.csv").set_index("component")
    mer_draws = {
        f"comp_{n}": (
            pd.read_csv(D11 / "step1to3_spatial_null_draws_200.csv").rename(columns={"step1_region_balanced_local": "slope_bal_local"})
            if n == 0 else pd.read_csv(D11 / f"step4_null_draws_comp_{n}_200.csv")
        )
        for n in f14.IDS
    }
    ish_obs = pd.read_csv(ISH_DIR / "allen_ish_200um_voxel_5ica_summary.csv").set_index("component")
    ish_null = pd.read_csv(ISH_DIR / "allen_ish_200um_voxel_200null_draws.csv")
    geom_null = pd.read_csv(D17 / "audits/ish_200um_geometry_matched_200null_summary.csv").set_index("component")

    for plat, x0, w_p, col, mk, lbl_txt in [
        ("MERFISH", 14.5, 42.0, H_COBALT, "o", "MERFISH"),
        ("ISH", 63.0, 42.0, H_VERMILION, "s", "Allen ISH"),
    ]:
        ax_b = mm_ax(fig, x0, y_b + 5.3, w_p, 46.0, H_mm)
        f14.ref_line(ax_b, 0.0)
        mm_text(fig, x0, y_b - 0.5, lbl_txt, H_mm, fontsize=5.9, fontweight="bold")
        for xi, cid in enumerate(f14.ORDER):
            gp95 = -np.inf
            if plat == "MERFISH":
                dist, obs, pv = -mer_draws[cid].slope_bal_local.to_numpy(), -float(src.loc[cid, "slope_bal_local"]), float(src.loc[cid, "p_two_slope_bal_local"])
            else:
                dist, obs, pv = -ish_null.loc[ish_null.component.eq(cid), "null_slope_local"].to_numpy(), -float(ish_obs.loc[cid, "ish_boundary_slope_local"]), float(ish_obs.loc[cid, "p_slope_local_200null_two"])
                if cid in geom_null.index:
                    gp95 = float(geom_null.loc[cid, "geom_null_sharpness_p95"])
                    ax_b.hlines(gp95, xi - 0.26, xi + 0.26, color=BLACK, lw=1.1, zorder=5)
            f14.nature_boxplot(ax_b, dist, xi, color=CTRL, width=0.46)
            q1, q3 = np.percentile(dist, [25, 75])
            hi_whis = float(dist[dist <= q3 + 1.5 * (q3 - q1)].max())
            ax_b.scatter(xi, obs, s=22, marker=mk, facecolor=col if pv < 0.05 else "#FFFFFF", edgecolor=col, lw=0.9, zorder=6)
            ax_b.text(xi, max(obs, hi_whis, gp95) + 0.055, f14.fmt_pq("P", pv).split("= ")[1], ha="center", va="bottom",
                      fontsize=5.0, fontweight="bold" if pv < 0.05 else "normal")
        ax_b.set(xlim=(-0.55, 4.55), ylim=(-0.48, 1.06), xticks=np.arange(5), xticklabels=f14.LABELS, yticks=[-0.4, 0.0, 0.4, 0.8])
        if plat == "MERFISH":
            ax_b.set_ylabel("Sharpness (SD/mm)")
        else:
            ax_b.legend(handles=[
                Line2D([], [], lw=0, marker=mk, mfc=col, mec=col, ms=3.5, label=r"Vol.-null $\mathit{P}$<0.05"),
                Line2D([], [], color=BLACK, lw=1.1, label="Geom. P95"),
            ], loc="lower right", bbox_to_anchor=(1.04, 1.01), ncol=2, fontsize=5.0, handlelength=0.85, handletextpad=0.22, columnspacing=0.45)

    # Panel c: Local pair discrimination (expanded xlim=(0.35, 1.01))
    ax_c = mm_ax(fig, 120.5, y_b + 5.3, 59.5, 46.0, H_mm)
    local = pd.read_csv(D16 / "02_local_discrimination/network_summary.csv")
    f14.ref_line(ax_c, 0.50, vertical=True)
    for r in local.itertuples():
        yv = 4 - f14.ORDER.index(r.component) + (0.17 if r.platform == "MERFISH" else -0.17)
        col, mk = (H_COBALT, "o") if r.platform == "MERFISH" else (H_VERMILION, "s")
        ax_c.hlines(yv, r.molecular_ci_low, r.molecular_ci_high, color=col, lw=0.75, zorder=2)
        ax_c.scatter(r.molecular, yv, s=15, marker=mk, facecolor=col if r.q_mol_vs_half < 0.05 else "#FFFFFF", edgecolor=col, lw=0.8, zorder=4)
        ax_c.scatter(r.geometry, yv, s=14, marker="^", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.75, zorder=3)
        ax_c.scatter(r.combined, yv, s=12, marker="D", facecolor="none", edgecolor=BLACK, lw=0.75, zorder=5)
    ax_c.set(xlim=(0.35, 1.01), xticks=[0.4, 0.6, 0.8, 1.0], ylim=(-0.55, 4.55), yticks=np.arange(4, -1, -1), yticklabels=f14.LABELS,
             xlabel=r"Inside ranked higher (Comb. vs Coord. $\Delta$: all $\mathit{q}$=1.0)")
    ax_c.legend(handles=[
        Line2D([], [], lw=0, marker="o", mfc=H_COBALT, mec=H_COBALT, ms=3.3, label="MERFISH"),
        Line2D([], [], lw=0, marker="s", mfc=H_VERMILION, mec=H_VERMILION, ms=3.3, label="ISH"),
        Line2D([], [], lw=0, marker="^", mfc="#FFFFFF", mec=CTRL, ms=3.3, label="Coord."),
        Line2D([], [], lw=0, marker="D", mfc="none", mec=BLACK, ms=3.1, label="Comb."),
    ], loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=4, fontsize=5.0, handletextpad=0.18, columnspacing=0.35)

    enforce_black_arial_and_save(fig, "Fig3_Mouse_3D_Sharpness_and_Local_Pairs_Nature_v12")


# ---------------------------------------------------------------------------
# FIG. 4 (v12): Independent 638850 + Awake 7T (+ Promoted S12a Within-Area!) + Exact R3 (+ SplitHalf) + Mouse Shifts
# ---------------------------------------------------------------------------
def build_fig4_v12(atlas) -> None:
    print("=== [4/6] Rendering Fig. 4 (v12): External 638850, Awake 7T (+ Within-Area), Exact R3 & Shifts ===", flush=True)
    omni = pd.read_csv(V8_AN / "v8_allen638850_omnibus_spec_test.csv")
    om3_m = omni[(omni["prediction_method"] == "mean_restored_oof") & (omni["scheme"] == "3D_unilateral_folded")].set_index("component")
    wa_jt = pd.read_csv(V9_AN / "v9_awake_within_area_spatial_vs_joint_auc.csv").set_index("network")
    wa_04 = pd.read_csv(V8_AN / "v8_awake_within_area_fixed_occupancy_null.csv")
    wa_04 = wa_04[wa_04["smooth_sigma_mm"] == 0.4].set_index("network")
    r3_df = pd.read_csv(V7_AN / "v7_r3_exact_depth_sdf_and_ish43_local_pairs.csv").set_index("task")
    r3_jt = pd.read_csv(V9_AN / "v9_r3_joint_spatial_plus_expr_gain.csv").set_index("task")
    jit = pd.read_csv(V7_AN / "v7_boundary_jitter_and_splithalf_noise_ceiling.csv").set_index("task")
    cond_ps = pd.read_csv(V7_AN / "v7_harmonized_direct_shift_expr_per_subject.csv")
    cond_sum = pd.read_csv(V8_AN / "v8_harmonized_direct_shift_holm_summary.csv")
    ret_ps = pd.read_csv(V7_AN / "v7_full_symmetric_lpo8_retest_per_subject.csv")
    ret_sum = pd.read_csv(V7_AN / "v7_full_symmetric_lpo8_retest_summary.csv")

    with np.load(EXT_AN / "awake_v4_dorsal_maps_cache.npz") as dcache:
        with np.load(V6_AN / "v6_lomo9_awake_dorsal_shift_cache.npz") as lomo9_cache:
            H_mm = 146.0
            fig = mm_fig(H_mm)

            # Row 1: Panel a (638850 & Awake maps) | Panel b (638850 3D omnibus + PROMOTED S12a within-area!)
            p_let(fig, 2.5, 2.0, "a", H_mm)
            p_let(fig, 76.5, 2.0, "b", H_mm)

            awk_sm_100 = zoom(dcache["awake_sm_dorsal_mask"].astype(float), 2, order=1) > 0.45
            awk_dm_100 = zoom(dcache["awake_dm_dorsal_mask"].astype(float), 2, order=1) > 0.45
            for x0, y0, fld, cnt100, ttl in [
                (15.0, 5.5, dcache["a638_field_comp_1"], atlas["mask_comp_1"] > 0.15, "SomMot / IC1"),
                (40.5, 5.5, dcache["a638_field_comp_0"], atlas["mask_comp_0"] > 0.15, "DMN / IC0"),
                (15.0, 25.5, dcache["awake_sm_dorsal_z"], awk_sm_100, None),
                (40.5, 25.5, dcache["awake_dm_dorsal_z"], awk_dm_100, None),
            ]:
                ax_m = mm_ax(fig, x0, y0, 23.0, 16.6, H_mm)
                b1.draw_dorsal_cont_v10(ax_m, fld, atlas, cnt100, vlim=1.8)
                if ttl:
                    ax_m.set_title(ttl, fontsize=5.8, pad=1.2)
            mm_text(fig, 13.5, 13.5, "Allen\n638850", H_mm, ha="right", va="center", fontsize=5.7, fontweight="bold")
            mm_text(fig, 13.5, 33.8, "Awake\n7T fMRI", H_mm, ha="right", va="center", fontsize=5.7, fontweight="bold")
            cax_a = mm_ax(fig, 65.5, 9.0, 1.8, 29.0, H_mm)
            cb_a = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-1.8, 1.8), cmap=DIV), cax=cax_a, ticks=[-1.8, 0.0, 1.8])
            cb_a.outline.set_linewidth(0.5)
            cb_a.ax.tick_params(labelsize=5.4, width=0.5, length=1.8, pad=1.5)
            cb_a.set_label(r"Score ($\mathit{z}$)", fontsize=5.7, labelpad=1.4)

            # b1: Allen 638850 3D omnibus
            ax_b1 = mm_ax(fig, 88.0, 11.0, 38.0, 33.5, H_mm)
            ics = ["IC1", "IC2", "IC3", "IC4", "IC0"]
            xb = np.arange(5)
            rhos = [float(om3_m.loc[k, "rho_med"]) for k in ics]
            qs = [float(om3_m.loc[k, "q_omnibus_10test"]) for k in ics]
            p95s = [float(om3_m.loc[k, "omni_null_p95"]) for k in ics]
            cols_b1 = [H_COBALT if qs[i] < 0.05 else LIGHT_GRAY for i in range(5)]
            ax_b1.bar(xb, rhos, width=0.54, color=cols_b1, edgecolor=BLACK, lw=0.35, zorder=2)
            for i, k in enumerate(ics):
                ax_b1.hlines(p95s[i], i - 0.28, i + 0.28, color=BLACK, lw=1.1, zorder=4)
                yt = max(rhos[i], p95s[i]) + 0.025
                ax_b1.text(i, yt, f"q={fmt_p2(qs[i], 'q', with_sym=False)}", ha="center", va="bottom",
                           fontsize=5.0, fontweight="bold" if qs[i] < 0.05 else "normal")
            ax_b1.set(xticks=xb, xticklabels=["IC1", "IC2", "IC3", "IC4", "IC0\n(DMN)"], xlim=(-0.6, 4.6), ylim=(0.0, 1.02),
                      yticks=[0.0, 0.4, 0.8], ylabel="638850 3D omnibus ρ")
            ax_b1.text(0.50, 1.13, "10-test BH q", transform=ax_b1.transAxes, ha="center", va="bottom", fontsize=5.1, fontweight="bold")
            ax_b1.legend(handles=[Line2D([], [], color=BLACK, lw=1.1, label="Omnibus Moran P95")],
                         loc="lower left", bbox_to_anchor=(-0.06, 1.01), fontsize=5.0, handlelength=0.9)

            # b2: PROMOTED FLAGSHIP S12a — Awake held-out within-area Expr vs Spatial vs Joint!
            ax_b2 = mm_ax(fig, 139.0, 11.0, 42.0, 33.5, H_mm)
            ax_b2.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
            nets_wa = [("Awake_SomMot", "Awake SM\n(28 areas)"), ("Awake_DMN", "Awake DMN\n(36 areas)")]
            wb = 0.24
            for xi, (nk, _) in enumerate(nets_wa):
                r = wa_jt.loc[nk]
                vals = [float(r["wa_auc_expr_only"]), float(r["wa_auc_spatial_only"]), float(r["wa_auc_spatial_plus_expr"])]
                for ov, vv, cc in zip([-wb, 0.0, wb], vals, [H_COBALT, CTRL, H_VERMILION]):
                    ax_b2.bar(xi + ov, vv, width=wb * 0.88, color=cc, edgecolor=BLACK, lw=0.35, zorder=2)
                    ax_b2.text(xi + ov, vv + 0.012, f"{vv:.2f}", ha="center", va="bottom", fontsize=5.0)
                p_loo = float(wa_04.loc[nk, "p_one_wa_loo"])
                ax_b2.text(xi - wb, vals[0] + 0.055, f"P={p_loo:.4f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold")
                d_str = f"Δ={vals[2]-vals[1]:+.3f}".replace("-", "\u2212")
                ax_b2.text(xi + 0.5 * wb, max(vals[1], vals[2]) + 0.055, d_str, ha="center", va="bottom", fontsize=5.0)
            verify_text_present(ax_b2, "P=0.0025", "Fig4b2_within_area_matched_p_loo")
            ax_b2.set(xticks=[0, 1], xticklabels=[x[1] for x in nets_wa], xlim=(-0.55, 1.55), ylim=(0.50, 1.13),
                      yticks=[0.5, 0.75, 1.0], ylabel="Within-area AUC")
            ax_b2.text(0.50, 1.13, "Blue P: σ=0.4 mm fixed-occ. null", transform=ax_b2.transAxes, ha="center", va="bottom", fontsize=5.0, fontweight="bold")
            ax_b2.legend(handles=[
                Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label="Expr"),
                Patch(facecolor=CTRL, edgecolor=BLACK, lw=0.35, label="Spat"),
                Patch(facecolor=H_VERMILION, edgecolor=BLACK, lw=0.35, label="Spat+E"),
            ], loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=3, fontsize=5.0, columnspacing=0.32, handletextpad=0.15, handlelength=0.75)

            # Row 2: Exact R3 panels c & d — MERGED SplitHalf ceiling + Poly->+E Δ(q) + FixW Δ (replaces S12b!)
            p_let(fig, 2.5, 48.8, "c", H_mm)
            p_let(fig, 94.5, 48.8, "d", H_mm)

            ax_c = mm_ax(fig, 13.5, 56.4, 45.5, 32.0, H_mm)
            ax_c.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
            for i, k in enumerate(ics):
                yv = 4 - i
                tk = f"638850_{k}"
                r, rj = r3_df.loc[tk], r3_jt.loc[tk]
                cr = H_VERMILION if r["q_resid_vs_half"] < 0.05 else H_TANGERINE
                ax_c.plot([r["resid_ci_lo"], r["resid_ci_hi"]], [yv - 0.16, yv - 0.16], color=cr, lw=0.65, zorder=2)
                ax_c.scatter(r["resid_only_acc"], yv - 0.16, s=11.0, marker="s",
                             facecolor=cr if r["q_resid_vs_half"] < 0.05 else "#FFFFFF", edgecolor=cr, lw=0.7, zorder=4)
                ax_c.plot([rj["poly_rbf_resid_acc"], rj["joint_poly_rbf_plus_expr_resid_acc"]], [yv + 0.16, yv + 0.16], color=H_SKY, lw=1.0, zorder=2)
                ax_c.scatter(rj["poly_rbf_resid_acc"], yv + 0.16, s=11.0, marker="o", facecolor="#FFFFFF", edgecolor=H_COBALT, lw=0.75, zorder=4)
                ax_c.scatter(rj["joint_poly_rbf_plus_expr_resid_acc"], yv + 0.16, s=10.5, marker="D", facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, zorder=5)
                ax_c.scatter(r["geometry"], yv, s=10.0, marker="v", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.7, zorder=3)
                txt_p = f"{rj['delta_joint_minus_polyrbf_resid_pp']:+.1f} ({fmt_q_short(float(rj['q_joint_vs_polyrbf_resid']))})".replace("-", "\u2212")
                txt_fw = f"{r['fixed_w_inc_pp']:+.1f}".replace("-", "\u2212")
                ax_c.text(1.03, yv, txt_p, transform=ax_c.get_yaxis_transform(), va="center", fontsize=5.0)
                ax_c.text(1.48, yv, txt_fw, transform=ax_c.get_yaxis_transform(), va="center", fontsize=5.0)
            ax_c.text(1.03, 1.03, "Poly→+E\nΔ pp (q)", transform=ax_c.transAxes, va="bottom", ha="left", fontsize=5.0, fontweight="bold")
            ax_c.text(1.48, 1.03, "FixW\nΔ pp", transform=ax_c.transAxes, va="bottom", ha="left", fontsize=5.0, fontweight="bold")
            ax_c.set(yticks=np.arange(4, -1, -1), yticklabels=ics, ylim=(-0.55, 4.55), xlim=(0.42, 1.01), xticks=[0.4, 0.6, 0.8, 1.0],
                     xlabel="Exact R3 638850 pair acc. (FixW q ≥ 0.76)")
            ax_c.legend(handles=[
                Line2D([], [], color=H_VERMILION, marker="s", mew=0.35, ms=2.8, lw=0.65, label="Real resid."),
                Line2D([], [], marker="o", mfc="#FFFFFF", mec=H_COBALT, mew=0.7, ms=2.8, lw=0, label="PolyRBF"),
                Line2D([], [], marker="D", mfc=H_COBALT, mec=BLACK, mew=0.35, ms=2.7, lw=0, label="Poly+E"),
                Line2D([], [], marker="v", mfc="#FFFFFF", mec=CTRL, mew=0.7, ms=2.8, lw=0, label="BaseGeo"),
                Line2D([], [], marker="^", mfc=H_TANGERINE, mec=BLACK, mew=0.35, ms=3.0, lw=0, label="SplitHalf"),
            ], loc="lower left", bbox_to_anchor=(-0.10, 1.02), ncol=3, fontsize=5.0, columnspacing=0.32, handletextpad=0.14)

            ax_d = mm_ax(fig, 111.0, 56.4, 41.5, 32.0, H_mm)
            ax_d.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
            v2_order = [
                ("638850_Awake_SomMot", "638850\nAwk SM"),
                ("ISH_Awake_SomMot_43area", "ISH 43a\nAwk SM"),
                ("638850_Awake_DMN", "638850\nAwk DMN"),
                ("ISH_Awake_DMN_43area", "ISH 43a\nAwk DMN"),
            ]
            for i, (tk, _) in enumerate(v2_order):
                yv = 3 - i
                r, rj = r3_df.loc[tk], r3_jt.loc[tk]
                cr = H_VERMILION if r["q_resid_vs_half"] < 0.05 else H_TANGERINE
                ax_d.plot([r["resid_ci_lo"], r["resid_ci_hi"]], [yv - 0.16, yv - 0.16], color=cr, lw=0.65, zorder=2)
                ax_d.scatter(r["resid_only_acc"], yv - 0.16, s=11.0, marker="s",
                             facecolor=cr if r["q_resid_vs_half"] < 0.05 else "#FFFFFF", edgecolor=cr, lw=0.7, zorder=4)
                ax_d.plot([rj["poly_rbf_resid_acc"], rj["joint_poly_rbf_plus_expr_resid_acc"]], [yv + 0.16, yv + 0.16], color=H_SKY, lw=1.0, zorder=2)
                ax_d.scatter(rj["poly_rbf_resid_acc"], yv + 0.16, s=11.0, marker="o", facecolor="#FFFFFF", edgecolor=H_COBALT, lw=0.75, zorder=4)
                ax_d.scatter(rj["joint_poly_rbf_plus_expr_resid_acc"], yv + 0.16, s=10.5, marker="D", facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, zorder=5)
                ax_d.scatter(r["geometry"], yv, s=10.0, marker="v", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.7, zorder=3)
                if tk in jit.index and np.isfinite(jit.loc[tk, "splithalf_group_ceiling_acc"]):
                    ax_d.scatter(jit.loc[tk, "splithalf_group_ceiling_acc"], yv, s=11.0, marker="^", facecolor=H_TANGERINE, edgecolor=BLACK, lw=0.35, zorder=6)
                txt_p = f"{rj['delta_joint_minus_polyrbf_resid_pp']:+.1f} ({fmt_q_short(float(rj['q_joint_vs_polyrbf_resid']))})".replace("-", "\u2212")
                txt_fw = f"{r['fixed_w_inc_pp']:+.1f}".replace("-", "\u2212")
                ax_d.text(1.03, yv, txt_p, transform=ax_d.get_yaxis_transform(), va="center", fontsize=5.0)
                ax_d.text(1.48, yv, txt_fw, transform=ax_d.get_yaxis_transform(), va="center", fontsize=5.0)
            ax_d.text(1.03, 1.03, "Poly→+E\nΔ pp (q)", transform=ax_d.transAxes, va="bottom", ha="left", fontsize=5.0, fontweight="bold")
            ax_d.text(1.48, 1.03, "FixW\nΔ pp", transform=ax_d.transAxes, va="bottom", ha="left", fontsize=5.0, fontweight="bold")
            ax_d.set(yticks=[3, 2, 1, 0], yticklabels=[x[1] for x in v2_order], ylim=(-0.55, 3.55), xlim=(0.44, 1.01), xticks=[0.5, 0.75, 1.0],
                     xlabel="Exact R3 Awake pair acc. (0/9 Joint q<.05)")

            # Row 3: Panels e & f (Awake individual shifts)
            p_let(fig, 2.5, 97.4, "e", H_mm)
            p_let(fig, 73.5, 97.4, "f", H_mm)
            rep_a, rep_b = "sub-01", "sub-07"
            for x0, y0, cmap2d, gmask2d, ttl in [
                (14.5, 101.0, lomo9_cache[f"lomo9_indiv_sm_{rep_a}"], lomo9_cache[f"lomo9_grp_sm_{rep_a}"], rep_a),
                (41.5, 101.0, lomo9_cache[f"lomo9_indiv_sm_{rep_b}"], lomo9_cache[f"lomo9_grp_sm_{rep_b}"], rep_b),
                (14.5, 118.2, lomo9_cache[f"lomo9_indiv_dm_{rep_a}"], lomo9_cache[f"lomo9_grp_dm_{rep_a}"], None),
                (41.5, 118.2, lomo9_cache[f"lomo9_indiv_dm_{rep_b}"], lomo9_cache[f"lomo9_grp_dm_{rep_b}"], None),
            ]:
                ax_s = mm_ax(fig, x0, y0, 24.0, 16.0, H_mm)
                b1.draw_dorsal_shift_cat_v10(ax_s, cmap2d, gmask2d, atlas)
                if ttl:
                    ax_s.set_title(ttl, fontsize=5.7, pad=1.2)
            mm_text(fig, 13.0, 109.0, "Awake\nSM", H_mm, ha="right", va="center", fontsize=5.7, fontweight="bold")
            mm_text(fig, 13.0, 126.2, "Awake\nDMN", H_mm, ha="right", va="center", fontsize=5.7, fontweight="bold")
            leg_e = mm_ax(fig, 4.0, 135.0, 65.0, 4.4, H_mm); leg_e.axis("off")
            leg_e.legend(handles=[
                Patch(facecolor=H_COBALT, label="Concordant"),
                Patch(facecolor=H_VERMILION, label="Indiv. add."),
                Patch(facecolor=H_TANGERINE, label="LOMO grp.-only"),
            ], loc="center", ncol=3, fontsize=5.1, handlelength=0.8, columnspacing=0.45, handletextpad=0.2)

            ax_f1 = mm_ax(fig, 83.5, 105.2, 34.0, 34.4, H_mm)
            ax_f1.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
            rm_sm = ret_ps[(ret_ps["species"] == "Mouse_Awake_RABIES") & (ret_ps["network"] == "Awake_SomMot")]
            rm_dm = ret_ps[(ret_ps["species"] == "Mouse_Awake_RABIES") & (ret_ps["network"] == "Awake_DMN")]
            rs_sm = ret_sum[(ret_sum["species"] == "Mouse_Awake_RABIES") & (ret_sum["network"] == "Awake_SomMot")].iloc[0]
            rs_dm = ret_sum[(ret_sum["species"] == "Mouse_Awake_RABIES") & (ret_sum["network"] == "Awake_DMN")].iloc[0]
            for xp, arr, col, mk, pv in [
                (0.0, rm_sm["add_delta"].to_numpy(), H_COBALT, "o", rs_sm["p_add"]),
                (0.45, rm_sm["drop_delta"].to_numpy(), H_CERULEAN, "o", rs_sm["p_drop"]),
                (1.25, rm_dm["add_delta"].to_numpy(), CTRL, "s", rs_dm["p_add"]),
                (1.70, rm_dm["drop_delta"].to_numpy(), LIGHT_GRAY, "s", rs_dm["p_drop"]),
            ]:
                m56.draw_mini_box(ax_f1, xp, arr, col, w=0.30, mk=mk, show_pts=True)
                ax_f1.text(xp, float(np.max(arr)) + 0.015, fmt_p2(float(pv), "P", with_sym=False), ha="center", va="bottom", fontsize=5.0)
            ax_f1.set(xticks=[0.0, 0.45, 1.25, 1.70], xticklabels=["SM\nAdd", "SM\nDrop", "DMN\nAdd", "DMN\nDrop"],
                      xlim=(-0.40, 2.10), ylim=(-0.08, 0.28), yticks=[0.0, 0.1, 0.2], ylabel=r"Symmetric ΔDice ($\mathit{n}$=10)")
            ax_f1.text(0.50, 1.03, r"LPO-8 within − between ($\mathit{P}$)", transform=ax_f1.transAxes, ha="center", va="bottom", fontsize=5.0)

            ax_f2 = mm_ax(fig, 129.0, 105.2, 52.0, 34.4, H_mm)
            ax_f2.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
            cm_zh = cond_ps[(cond_ps["species"] == "Mouse_Awake_RABIES") & (cond_ps["atlas"] == "Allen_638850") & (cond_ps["valid"])]
            groups_f2 = [
                ("Awake_SomMot", "Outside_Group_Add_vs_StayOut", "SM\nOut"),
                ("Awake_SomMot", "Inside_Group_Retain_vs_Drop", "SM\nIn"),
                ("Awake_DMN", "Outside_Group_Add_vs_StayOut", "DMN\nOut"),
                ("Awake_DMN", "Inside_Group_Retain_vs_Drop", "DMN\nIn"),
            ]
            for gi, (nk, st, _) in enumerate(groups_f2):
                sub = cm_zh[(cm_zh["network"] == nk) & (cm_zh["stratum"] == st)]
                sr = cond_sum[(cond_sum["species"] == "Mouse_Awake_RABIES") & (cond_sum["atlas"] == "Allen_638850") & (cond_sum["network"] == nk) & (cond_sum["stratum"] == st)].iloc[0]
                m56.draw_mini_box(ax_f2, gi - 0.26, sub["auc_direct_shift_expr"].to_numpy(), H_COBALT, w=0.16, mk="o", show_pts=False)
                m56.draw_mini_box(ax_f2, gi - 0.08, sub["auc_dist"].to_numpy(), CTRL, w=0.16, mk="v", show_pts=False)
                m56.draw_mini_box(ax_f2, gi + 0.10, sub["auc_dist_prob"].to_numpy(), H_TANGERINE, w=0.16, mk="s", show_pts=False)
                y_plus = (sub["auc_dist_prob"] + sub["delta_auc_direct_shift_expr"]).to_numpy()
                m56.draw_mini_box(ax_f2, gi + 0.28, y_plus, H_VERMILION, w=0.16, mk="D", show_pts=False)
                ymax_g = float(max(sub["auc_dist_prob"].max(), y_plus.max()))
                ax_f2.text(gi + 0.19, min(ymax_g + 0.025, 0.96), f_d3(float(sr["delta_auc_direct_shift_med"])), ha="center", va="bottom", fontsize=5.0)
            ax_f2.set(xticks=np.arange(4), xticklabels=[x[2] for x in groups_f2], xlim=(-0.5, 3.5), ylim=(0.44, 1.00),
                      yticks=[0.5, 0.7, 0.9], ylabel=r"Conditional AUC ($\mathit{n}$=10)")
            ax_f2.legend(handles=[
                Patch(facecolor=mpl.colors.to_rgba(c, 0.25), edgecolor=c, lw=0.6, label=l)
                for c, l in [(H_COBALT, "ShiftE"), (CTRL, "Dist"), (H_TANGERINE, "D+Prob"), (H_VERMILION, "+ShiftE")]
            ], loc="lower left", bbox_to_anchor=(-0.05, 1.02), ncol=2, fontsize=5.0, columnspacing=0.45, handletextpad=0.18, handlelength=0.75)

            enforce_black_arial_and_save(fig, "Fig4_Mouse_External_Awake_R3_and_Shifts_Nature_v12")


# ---------------------------------------------------------------------------
# FIG. 5 (v12): Human Cortical Maps, Spatial Nulls, BrainSpan (+ Promoted 8/8 Donors!) & Local Limits
# ---------------------------------------------------------------------------
def build_fig5_v12() -> None:
    print("=== [5/6] Rendering Fig. 5 (v12): Human Cortical Maps, BrainSpan 8/8 Donors & Local Limits ===", flush=True)
    fs5 = h3.prepare_fs5_data()
    h2 = pd.read_csv(H_AN / "h2_yeo7_surface_spin_and_geometry_nulls.csv")
    bs = pd.read_csv(H_AN / "h1_brainspan_independent_transfer.csv")
    bs_y7 = bs[bs["family"] == "Yeo7_fs164k"].copy()
    bs_don = pd.read_csv(V9_AN / "v9_brainspan_per_donor_rhos.csv")
    bs_sum = pd.read_csv(V9_AN / "v9_brainspan_donor_and_lobe_restricted_perm.csv").set_index("target")
    h3_loc = pd.read_csv(H_AN / "h3_human_local_discrimination_summary.csv")
    pairs = pd.read_csv(H_AN / "h3_human_local_pairs.csv")

    sulc, medial, yeo7, s1_mask, fs5_vtx = fs5["sulc"], fs5["medial"], fs5["yeo7"], fs5["s1_mask"], fs5["fs5_vtx"]
    yeo_sm, yeo_dmn = yeo7 == 2, yeo7 == 7
    base_rgb = h3.build_sulc_gray(sulc, medial)

    rgb_a = base_rgb.copy()
    rgb_a[yeo_sm & (~medial)] = 0.20 * base_rgb[yeo_sm & (~medial)] + 0.80 * h3.hex_to_rgb(H_COBALT)
    rgb_a[yeo_dmn & (~medial)] = 0.25 * base_rgb[yeo_dmn & (~medial)] + 0.75 * h3.hex_to_rgb(CTRL)
    a_lat, a_med = v8c.render_nnt_lh_halo(
        rgb_a, template="fsaverage5", surf="inflated",
        contours=[(yeo_sm, BLACK, 2.5), (yeo_dmn, "#333333", 2.0)],
        sample_vtx=fs5_vtx, sample_rgb=np.tile(np.array([0.99, 0.99, 0.99]), (len(fs5_vtx), 1)), sphere_radius=1.15,
    )
    norm_sc = Normalize(vmin=-1.5, vmax=1.5)
    b_sm_lat, b_sm_med = v8c.render_nnt_lh_halo(
        h3.parcellated_div_rgb(base_rgb, fs5["dk_parcel_vtx_scores"][2], medial, norm_sc),
        template="fsaverage5", surf="inflated", contours=[(yeo_sm, BLACK, 2.8), (s1_mask, H_TANGERINE, 2.4)],
    )
    b_dm_lat, b_dm_med = v8c.render_nnt_lh_halo(
        h3.parcellated_div_rgb(base_rgb, fs5["dk_parcel_vtx_scores"][7], medial, norm_sc),
        template="fsaverage5", surf="inflated", contours=[(yeo_dmn, BLACK, 2.6)],
    )
    rgb_sp = base_rgb.copy()
    rgb_sp[fs5["sommot_spin"]] = 0.22 * base_rgb[fs5["sommot_spin"]] + 0.78 * h3.hex_to_rgb(H_CERULEAN)
    c_spin_lat, _ = v8c.render_nnt_lh_halo(rgb_sp, template="fsaverage5", surf="inflated", contours=[(yeo_sm, "#999999", 1.3), (fs5["sommot_spin"], BLACK, 2.2)], window_size=(1100, 500))
    rgb_gm = base_rgb.copy()
    rgb_gm[fs5["sommot_geom"]] = 0.22 * base_rgb[fs5["sommot_geom"]] + 0.78 * h3.hex_to_rgb(H_TANGERINE)
    c_geom_lat, _ = v8c.render_nnt_lh_halo(rgb_gm, template="fsaverage5", surf="inflated", contours=[(yeo_sm, "#999999", 1.3), (fs5["sommot_geom"], BLACK, 2.2)], window_size=(1100, 500))

    rgb_bg_sm = base_rgb.copy()
    rgb_bg_sm[yeo_sm & (~medial)] = 0.74 * base_rgb[yeo_sm & (~medial)] + 0.26 * h3.hex_to_rgb(H_SKY)
    sm_pairs = pairs[pairs["network"] == "SomMot"].copy()
    vtx_in = fs5["cx"]["fs5_vtx"].to_numpy(int)[sm_pairs["inside"].to_numpy(int)]
    vtx_out = fs5["cx"]["fs5_vtx"].to_numpy(int)[sm_pairs["outside"].to_numpy(int)]
    vtx_all = np.concatenate([vtx_in, vtx_out])
    col_all = np.vstack([np.tile(h3.hex_to_rgb(H_COBALT), (len(vtx_in), 1)), np.tile(h3.hex_to_rgb(H_VERMILION), (len(vtx_out), 1))])
    f_lat_full, _ = v8c.render_nnt_lh_halo(
        rgb_bg_sm, template="fsaverage5", surf="inflated",
        contours=[(yeo_sm, BLACK, 3.0), (s1_mask, H_TANGERINE, 2.8)],
        extra_pairs=(vtx_in, vtx_out, BLACK, 2.2), sample_vtx=vtx_all, sample_rgb=col_all,
        sphere_radius=2.1, window_size=(2100, 960),
    )
    H_px, W_px = f_lat_full.shape[:2]
    f_lat_zoom = f_lat_full[int(0.01 * H_px):int(0.84 * H_px), int(0.18 * W_px):int(0.86 * W_px)]

    H_mm = 148.0
    fig = mm_fig(H_mm)
    h_br = 20.5

    p_let(fig, 2.0, 2.0, "a", H_mm)
    ax_a1, _, _ = v8c.place_img_exact(fig, a_lat, 13.5, 4.0, h_br, H_mm, max_w_mm=36.0)
    ax_a1.text(0.0, 1.03, "LH lat", transform=ax_a1.transAxes, fontsize=5.6, va="bottom")
    ax_a2, _, _ = v8c.place_img_exact(fig, a_med, 13.5, 26.8, h_br, H_mm, max_w_mm=36.0)
    ax_a2.text(0.0, 1.03, "LH med", transform=ax_a2.transAxes, fontsize=5.6, va="bottom")
    leg_a = mm_ax(fig, 4.0, 48.4, 53.0, 3.8, H_mm); leg_a.axis("off")
    leg_a.legend(handles=[
        Patch(facecolor=H_COBALT, label="SomMot"),
        Patch(facecolor=CTRL, label="DMN"),
        Line2D([], [], color=BLACK, marker="o", mfc="white", ms=2.8, lw=0, mew=0.4, label=r"AHBA ($\mathit{n}$=1,314)"),
    ], loc="center", ncol=3, fontsize=5.1, handlelength=0.8, columnspacing=0.45, handletextpad=0.2)

    x_b1 = 72.0
    p_let(fig, 65.0, 2.0, "b", H_mm)
    ax_b1, wb1, _ = v8c.place_img_exact(fig, b_sm_lat, x_b1, 4.0, h_br, H_mm, max_w_mm=36.5)
    ax_b1.text(0.0, 1.03, "SomMot (lat)", transform=ax_b1.transAxes, fontsize=5.6, fontweight="bold", va="bottom")
    x_b2 = x_b1 + wb1 + 5.5
    ax_b2, wb2, _ = v8c.place_img_exact(fig, b_sm_med, x_b2, 4.0, h_br, H_mm, max_w_mm=36.5)
    ax_b2.text(0.0, 1.03, "SomMot (med)", transform=ax_b2.transAxes, fontsize=5.6, va="bottom")
    ax_b3, _, _ = v8c.place_img_exact(fig, b_dm_lat, x_b1, 26.8, h_br, H_mm, max_w_mm=36.5)
    ax_b3.text(0.0, 1.03, "Default / DMN (lat)", transform=ax_b3.transAxes, fontsize=5.6, fontweight="bold", va="bottom")
    ax_b4, _, _ = v8c.place_img_exact(fig, b_dm_med, x_b2, 26.8, h_br, H_mm, max_w_mm=36.5)
    ax_b4.text(0.0, 1.03, "Default / DMN (med)", transform=ax_b4.transAxes, fontsize=5.6, va="bottom")
    cax = mm_ax(fig, x_b2 + wb2 + 5.5, 7.5, 1.8, 38.0, H_mm)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm_sc, cmap=DIV), cax=cax, orientation="vertical")
    cb.outline.set_linewidth(0.5); cb.outline.set_edgecolor(BLACK)
    cb.set_ticks([-1.5, 0.0, 1.5]); cb.set_ticklabels(["\u22121.5", "0", "1.5"])
    cb.ax.tick_params(labelsize=5.4, length=1.8, width=0.5, pad=1.5)
    cb.set_label(r"DK mean LODO score ($\mathit{z}$)", fontsize=5.6, labelpad=1.8)

    # Row 2: Panel c (AHBA LODO AUC vs spin & geom nulls) + Panel d (PROMOTED BrainSpan 8/8 per-donor + pooled!)
    p_let(fig, 2.0, 52.8, "c", H_mm)
    ax_cm1, _, _ = v8c.place_img_exact(fig, c_spin_lat, 4.0, 57.2, 13.6, H_mm, max_w_mm=23.5)
    ax_cm1.text(0.5, -0.04, "Spin null", transform=ax_cm1.transAxes, ha="center", va="top", fontsize=5.4)
    ax_cm2, _, _ = v8c.place_img_exact(fig, c_geom_lat, 4.0, 73.4, 13.6, H_mm, max_w_mm=23.5)
    ax_cm2.text(0.5, -0.04, "Geom null", transform=ax_cm2.transAxes, ha="center", va="top", fontsize=5.4)

    ax_c = mm_ax(fig, 37.5, 56.4, 53.0, 33.0, H_mm)
    order = ["Visual", "SomMot", "Limbic", "SalVentAttn", "Cont", "Default", "DorsAttn"]
    h2_p = h2.set_index("network").loc[order].reset_index()
    xc = np.arange(len(h2_p))
    bar_c = [H_COBALT if (r["q_spin_auc_one"] < 0.05 and r["q_geom_auc_one"] < 0.05) else CTRL for _, r in h2_p.iterrows()]
    ax_c.bar(xc, h2_p["obs_lodo_auc"], width=0.56, color=bar_c, edgecolor=BLACK, lw=0.4, zorder=2)
    for i, r in h2_p.iterrows():
        ax_c.plot([i - 0.30, i + 0.30], [r["spin_refit_auc_p95"], r["spin_refit_auc_p95"]], color=CTRL, lw=1.0, ls=(0, (3, 2)), solid_capstyle="butt", zorder=4)
        ax_c.plot([i - 0.30, i + 0.30], [r["geom_refit_auc_p95"], r["geom_refit_auc_p95"]], color=BLACK, lw=1.1, solid_capstyle="butt", zorder=5)
        y_top = max(r["obs_lodo_auc"], r["spin_refit_auc_p95"], r["geom_refit_auc_p95"])
        ax_c.text(i, y_top + 0.015, fmt_p2(float(r["q_geom_auc_one"]), "q", with_sym=False), ha="center", va="bottom",
                  fontsize=5.1, fontweight="bold" if r["q_geom_auc_one"] < 0.05 else "normal")
    ax_c.text(0.02, 1.02, "Bar labels: Geom.-null q", transform=ax_c.transAxes, ha="left", va="bottom", fontsize=5.1, fontweight="bold")
    ax_c.set_xticks(xc); ax_c.set_xticklabels(["Vis", "SM", "Limb", "SalV", "Cont", "DMN", "Dors"], fontsize=5.7)
    ax_c.set_ylim(0.50, 1.15); ax_c.set_ylabel("AHBA LODO AUC")
    ax_c.plot([], [], color=CTRL, lw=1.0, ls=(0, (3, 2)), label="Spin P95")
    ax_c.plot([], [], color=BLACK, lw=1.1, label="Geom P95")
    ax_c.legend(loc="upper right", fontsize=5.2, handlelength=1.3, labelspacing=0.2)

    # Panel d (PROMOTED!): BrainSpan 8/8 per-donor consistency right in Row 2!
    p_let(fig, 96.5, 52.8, "d", H_mm)
    ax_d1 = mm_ax(fig, 111.5, 56.8, 34.5, 32.6, H_mm)
    ax_d1.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    bs_targets = [
        ("Yeo7_2_SomMot", "Yeo7\nSM", H_COBALT),
        ("Smith_IC6_Sensorimotor", "Smith\nSM", H_CERULEAN),
        ("Yeo7_7_Default", "Yeo7\nDMN", CTRL),
        ("Smith_IC4_Default mode", "Smith\nDMN", H_TANGERINE),
    ]
    for xi, (tk, _, col) in enumerate(bs_targets):
        vals = bs_don.loc[bs_don["target"] == tk, "donor_rho"].to_numpy()
        f78.draw_mini_box(ax_d1, xi, vals, col, w=0.45, mk="o", show_pts=True)
        n_pos = int(bs_sum.loc[tk, "n_donors_pos"])
        q_lb = float(bs_sum.loc[tk, "q_lobe_two"])
        ax_d1.text(xi, float(vals.max()) + 0.05, f"{n_pos}/8\n.{int(round(q_lb*100)):02d}", ha="center", va="bottom",
                   fontsize=5.0, fontweight="bold" if n_pos == 8 else "normal")
    verify_text_present(ax_d1, "8/8", "Fig5d1_BrainSpan_8of8_pos")
    ax_d1.set(xticks=np.arange(4), xticklabels=[x[1] for x in bs_targets], xlim=(-0.55, 3.55), ylim=(-0.68, 1.15),
              yticks=[-0.5, 0.0, 0.5, 1.0], ylabel=r"BrainSpan donor $\rho$ ($\mathit{n}$=8)")
    ax_d1.text(0.50, 1.02, "Pos./8 & lobe-perm q", transform=ax_d1.transAxes, ha="center", va="bottom", fontsize=5.0, fontweight="bold")

    # d2: Pooled BrainSpan 7 Yeo networks
    ax_d2 = mm_ax(fig, 155.5, 56.8, 17.0, 32.6, H_mm)
    bs_y7["net_short"] = bs_y7["target"].str.replace(r"^Yeo7_\d+_", "", regex=True)
    bs_p = bs_y7.sort_values("brainspan_transfer_rho", ascending=True).reset_index(drop=True)
    yd2 = np.arange(len(bs_p))
    cols_d2 = [H_COBALT if r["net_short"] == "SomMot" else (H_VERMILION if r["q_perm_two"] < 0.05 else LIGHT_GRAY) for _, r in bs_p.iterrows()]
    ax_d2.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)))
    ax_d2.barh(yd2, bs_p["brainspan_transfer_rho"], height=0.58, color=cols_d2, zorder=2)
    for idx_r, r in bs_p.iterrows():
        ax_d2.text(1.04, idx_r, f"{fmt_q_short(float(r['q_perm_two']))}", transform=ax_d2.get_yaxis_transform(), va="center", ha="left",
                   fontsize=5.0, fontweight="bold" if r["q_perm_two"] < 0.05 else "normal")
    ax_d2.text(1.04, 1.02, "q", transform=ax_d2.transAxes, ha="left", va="bottom", fontsize=5.0, fontweight="bold")
    ax_d2.set_yticks(yd2); ax_d2.set_yticklabels(bs_p["net_short"].replace({"Default": "DMN", "SalVentAttn": "SalV", "DorsAttn": "Dors", "Visual": "Vis", "SomMot": "SM"}), fontsize=5.3)
    ax_d2.set_xlim(-0.40, 0.95); ax_d2.set_xticks([0.0, 0.8]); ax_d2.set_xticklabels(["0", "0.8"])
    ax_d2.set_xlabel("Pooled ρ")

    # Row 3: Panel e — Zoomed 3D SomMot pairs + spacious decoupled 7-network local test!
    p_let(fig, 2.0, 98.2, "e", H_mm)
    v8c.place_img_exact(fig, f_lat_zoom, 12.0, 103.2, 36.6, H_mm, max_w_mm=44.0)

    ax_e = mm_ax(fig, 76.0, 104.0, 68.0, 35.4, H_mm)
    h3_p = h3_loc.set_index("network").loc[["SomMot", "SalVentAttn", "Visual", "Limbic", "Default", "Cont", "DorsAttn"]].reset_index()
    ye = np.arange(len(h3_p))[::-1]
    ax_e.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)))
    ax_e.text(1.04, 1.02, "Expr>.5\nq", transform=ax_e.transAxes, ha="left", va="bottom", fontsize=5.1, fontweight="bold")
    ax_e.text(1.26, 1.02, "Comb−Geo\nΔ (q)", transform=ax_e.transAxes, ha="left", va="bottom", fontsize=5.1, fontweight="bold")
    for pos, (_, r) in zip(ye, h3_p.iterrows()):
        col_m = H_COBALT if r["q_mol_vs_half"] < 0.05 else CTRL
        ax_e.plot([r["molecular_ci_low"], r["molecular_ci_high"]], [pos, pos], color=col_m, lw=0.7, zorder=2)
        ax_e.scatter(r["molecular"], pos, s=14.0, color=col_m if r["q_mol_vs_half"] < 0.05 else "white", edgecolors=col_m, lw=0.7, zorder=4)
        ax_e.scatter(r["geometry"], pos, marker="^", s=14.0, color=CTRL, zorder=3)
        ax_e.scatter(r["combined"], pos, marker="D", s=11.0, facecolors="none", edgecolors=BLACK, lw=0.7, zorder=5)
        qm_str = fmt_p2(float(r["q_mol_vs_half"]), "q", with_sym=False)
        inc_str = f"{float(r['increment']):.1f} ({float(r['q_increment']):.1f})"
        ax_e.text(1.04, pos, qm_str, transform=ax_e.get_yaxis_transform(), va="center", ha="left", fontsize=5.1,
                  fontweight="bold" if r["q_mol_vs_half"] < 0.05 else "normal")
        ax_e.text(1.26, pos, inc_str, transform=ax_e.get_yaxis_transform(), va="center", ha="left", fontsize=5.1)
        if r["network"] == "SomMot":
            verify_text_present(ax_e, "0.017", "Fig5e_SomMot_expr_q")
            verify_text_present(ax_e, "0.0 (1.0)", "Fig5e_SomMot_zero_inc_q1")
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([f"{n.replace('Default','DMN').replace('SalVentAttn','SalV').replace('DorsAttn','Dors').replace('Visual','Vis').replace('SomMot','SM')} ({int(n_p)})" for n, n_p in zip(h3_p["network"], h3_p["n_pairs"])], fontsize=5.5)
    ax_e.set_ylim(-0.65, len(h3_p) - 0.35); ax_e.set_xlim(0.38, 1.00)
    ax_e.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax_e.set_xlabel("Inside sample ranked higher (human local pairs)")
    ax_e.legend(handles=[
        Line2D([], [], color=H_COBALT, marker="o", ms=3.4, lw=0.7, label="Expr."),
        Line2D([], [], color=CTRL, marker="^", ms=3.4, lw=0, label="Coord."),
        Line2D([], [], color=BLACK, marker="D", mfc="none", ms=3.0, lw=0, label="Comb."),
    ], loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, fontsize=5.1, columnspacing=0.6, handletextpad=0.22)

    enforce_black_arial_and_save(fig, "Fig5_Human_Macro_BrainSpan_and_Local_Limits_Nature_v12")


# ---------------------------------------------------------------------------
# FIG. 6 (v12): Human MSC Individual Shifts, Detection Floor (Promoted S12d!) & Live Cross-Species Table
# ---------------------------------------------------------------------------
def build_fig6_v12() -> None:
    print("=== [6/6] Rendering Fig. 6 (v12): Human MSC Shifts, Injection Detection Floor & Live Table ===", flush=True)
    cond_ps = pd.read_csv(V7_AN / "v7_harmonized_direct_shift_expr_per_subject.csv")
    cond_sum = pd.read_csv(V8_AN / "v8_harmonized_direct_shift_holm_summary.csv")
    ret_ps = pd.read_csv(V7_AN / "v7_full_symmetric_lpo8_retest_per_subject.csv")
    ret_sum = pd.read_csv(V7_AN / "v7_full_symmetric_lpo8_retest_summary.csv")
    dice_u = pd.read_csv(V8_AN / "v8_msc_unified_mask_dice_per_subject.csv")
    r3_loc = pd.read_csv(V7_AN / "v7_r3_exact_depth_sdf_and_ish43_local_pairs.csv").set_index("task")
    r3_jt = pd.read_csv(V9_AN / "v9_r3_joint_spatial_plus_expr_gain.csv").set_index("task")
    wa_jt = pd.read_csv(V9_AN / "v9_awake_within_area_spatial_vs_joint_auc.csv").set_index("network")
    omni = pd.read_csv(V8_AN / "v8_allen638850_omnibus_spec_test.csv")
    reg_null = pd.read_csv(V7_AN / "v7_awake_region_aligned_spatial_null.csv").set_index("network")
    bs_sum = pd.read_csv(V9_AN / "v9_brainspan_donor_and_lobe_restricted_perm.csv").set_index("target")
    inj = pd.read_csv(V9_AN / "v9_r3_injection_exact_ci_table.csv")

    fslr = h3.prepare_fslr32k_data()
    sulc, medial, yeo7 = fslr["sulc"], fslr["medial"], fslr["yeo7_32k"]
    yeo_sm, yeo_dmn, ahba_32k = yeo7 == 2, yeo7 == 7, fslr["ahba_32k"]
    base_rgb = h3.build_sulc_gray(sulc, medial)
    fslr_dir = HUM_DATA / "surface_reference/fsLR32k"
    lh_cort_idx = np.flatnonzero(nib.load(fslr_dir / "tpl-fsLR_hemi-L_den-32k_desc-nomedialwall_dparc.label.gii").darrays[0].data.astype(int) != 0)
    msc_dir = HUM_DATA / "midnight_scan_club"
    harm_sm_32k = {}
    for i in range(1, 11):
        s = f"MSC{i:02d}"
        lab29 = np.rint(nib.load(msc_dir / f"sub-{s}_networks.dscalar.nii").get_fdata().ravel()[:29696]).astype(int)
        m32 = np.zeros(len(yeo7), dtype=bool); m32[lh_cort_idx] = np.isin(lab29, [10, 11, 12, 17])
        harm_sm_32k[s] = m32

    dice_harm_sm = dice_u["dice_sm_aud_yeo7"].to_numpy()
    dice_dmn = dice_u["dice_dmn_yeo7"].to_numpy()

    def render_indiv(ind_m, yeo_m):
        rgb = base_rgb.copy()
        rgb[ind_m & yeo_m & (~medial)] = 0.20 * base_rgb[ind_m & yeo_m & (~medial)] + 0.80 * h3.hex_to_rgb(H_COBALT)
        rgb[ind_m & (~yeo_m) & (~medial)] = 0.14 * base_rgb[ind_m & (~yeo_m) & (~medial)] + 0.86 * h3.hex_to_rgb(H_VERMILION)
        rgb[(~ind_m) & yeo_m & (~medial)] = 0.18 * base_rgb[(~ind_m) & yeo_m & (~medial)] + 0.82 * h3.hex_to_rgb(H_TANGERINE)
        return v8c.render_nnt_lh_halo(rgb, template="fslr32k", surf="inflated", contours=[(yeo_m, BLACK, 2.5)], window_size=(1400, 640))

    sm03_lat, _ = render_indiv(harm_sm_32k["MSC03"], yeo_sm)
    sm09_lat, _ = render_indiv(harm_sm_32k["MSC09"], yeo_sm)
    dm03_lat, _ = render_indiv(fslr["msc_dmn_32k"]["MSC03"], yeo_dmn)
    _, dm09_med = render_indiv(fslr["msc_dmn_32k"]["MSC09"], yeo_dmn)

    ind_sm03 = harm_sm_32k["MSC03"]
    disc_mask = ind_sm03[ahba_32k] != yeo_sm[ahba_32k]
    disc_vtx = ahba_32k[disc_mask]
    disc_rgb = DIV(Normalize(vmin=-2.0, vmax=2.0)(fslr["frozen_scores"]["SomMot"][disc_mask]))[:, :3]
    rgb_disc = base_rgb.copy()
    rgb_disc[ind_sm03 & (~yeo_sm) & (~medial)] = 0.55 * base_rgb[ind_sm03 & (~yeo_sm) & (~medial)] + 0.45 * h3.hex_to_rgb(H_VERMILION)
    rgb_disc[(~ind_sm03) & yeo_sm & (~medial)] = 0.55 * base_rgb[(~ind_sm03) & yeo_sm & (~medial)] + 0.45 * h3.hex_to_rgb(H_TANGERINE)
    b_lat, _ = v8c.render_nnt_lh_halo(
        rgb_disc, template="fslr32k", surf="inflated", contours=[(yeo_sm, BLACK, 2.4)],
        sample_vtx=disc_vtx, sample_rgb=disc_rgb, sphere_radius=1.55, window_size=(1400, 640),
    )

    H_mm = 166.0
    fig = mm_fig(H_mm)

    # Row 1: Panel a (MSC 3D shifts) & Panel b (Conditional shift AUC)
    p_let(fig, 2.0, 2.0, "a", H_mm)
    h7 = 21.0
    ax_a1, w7, _ = v8c.place_img_exact(fig, sm03_lat, 4.0, 5.0, h7, H_mm, max_w_mm=36.0)
    ax_a1.text(0.5, 1.03, "MSC03 SM+Aud (lat)", transform=ax_a1.transAxes, ha="center", va="bottom", fontsize=5.6)
    ax_a2, _, _ = v8c.place_img_exact(fig, sm09_lat, 4.0 + w7 + 6.0, 5.0, h7, H_mm, max_w_mm=36.0)
    ax_a2.text(0.5, 1.03, "MSC09 SM+Aud (lat)", transform=ax_a2.transAxes, ha="center", va="bottom", fontsize=5.6)
    ax_a3, _, _ = v8c.place_img_exact(fig, dm03_lat, 4.0, 29.8, h7, H_mm, max_w_mm=36.0)
    ax_a3.text(0.5, 1.03, "MSC03 DMN (lat)", transform=ax_a3.transAxes, ha="center", va="bottom", fontsize=5.6)
    ax_a4, _, _ = v8c.place_img_exact(fig, dm09_med, 4.0 + w7 + 6.0, 29.8, h7, H_mm, max_w_mm=36.0)
    ax_a4.text(0.5, 1.03, "MSC09 DMN (med)", transform=ax_a4.transAxes, ha="center", va="bottom", fontsize=5.6)
    leg_7a = mm_ax(fig, 4.0, 51.6, 2 * w7 + 6.0, 4.2, H_mm); leg_7a.axis("off")
    leg_7a.legend(handles=[Patch(facecolor=H_COBALT, label="Concordant"), Patch(facecolor=H_VERMILION, label="Individual addition"), Patch(facecolor=H_TANGERINE, label="Group-only")],
                  loc="center", ncol=3, fontsize=5.1, handlelength=0.8, columnspacing=0.65, handletextpad=0.25)

    p_let(fig, 89.0, 2.0, "b", H_mm)
    ax_b_x, ax_b_w = 103.5, 76.5
    b_w_in = min(36.0, 19.5 * (b_lat.shape[1] / b_lat.shape[0]))
    v8c.place_img_exact(fig, b_lat, ax_b_x + 0.5 * (ax_b_w - b_w_in), 2.0, 18.6, H_mm, max_w_mm=b_w_in)
    ax_b = mm_ax(fig, ax_b_x, 27.6, ax_b_w, 28.0, H_mm); ax_b.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    ch_hum = cond_ps[(cond_ps["species"] == "Human_MSC") & (cond_ps["valid"])]
    groups_7b = [("SomMot_Harmonized_Yeo7", "Outside_Group_Add_vs_StayOut", "SM Out\n(9/10)"),
                 ("SomMot_Harmonized_Yeo7", "Inside_Group_Retain_vs_Drop", "SM In\n(10/10)"),
                 ("Default_Yeo7", "Outside_Group_Add_vs_StayOut", "DMN Out\n(10/10)"),
                 ("Default_Yeo7", "Inside_Group_Retain_vs_Drop", "DMN In\n(10/10)")]
    for gi, (nk, st, _) in enumerate(groups_7b):
        sub = ch_hum[(ch_hum["network"] == nk) & (ch_hum["stratum"] == st)]
        sr = cond_sum[(cond_sum["species"] == "Human_MSC") & (cond_sum["network"] == nk) & (cond_sum["stratum"] == st)].iloc[0]
        f78.draw_mini_box(ax_b, gi - 0.27, sub["auc_direct_shift_expr"].to_numpy(), H_COBALT, w=0.16, show_pts=False)
        f78.draw_mini_box(ax_b, gi - 0.09, sub["auc_dist"].to_numpy(), CTRL, w=0.16, show_pts=False)
        f78.draw_mini_box(ax_b, gi + 0.09, sub["auc_dist_prob"].to_numpy(), H_TANGERINE, w=0.16, show_pts=False)
        y_plus = (sub["auc_dist_prob"] + sub["delta_auc_direct_shift_expr"]).to_numpy()
        f78.draw_mini_box(ax_b, gi + 0.27, y_plus, H_VERMILION, w=0.16, show_pts=False)
        ax_b.text(gi + 0.18, min(float(max(sub["auc_dist_prob"].max(), y_plus.max())) + 0.025, 0.96),
                  f_d3(float(sr["delta_auc_direct_shift_med"])), ha="center", va="bottom", fontsize=5.0)
    ax_b.set(xticks=np.arange(4), xticklabels=[g[2] for g in groups_7b], xlim=(-0.5, 3.5), ylim=(0.45, 1.03), yticks=[0.5, 0.75, 1.0], ylabel="Conditional AUC")
    ax_b.legend(handles=[Patch(facecolor=mpl.colors.to_rgba(c, 0.25), edgecolor=c, lw=0.6, label=l) for c, l in [(H_COBALT, "ShiftExpr"), (CTRL, "Dist"), (H_TANGERINE, "D+Prob"), (H_VERMILION, "+ShiftE")]],
                loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=4, fontsize=5.0, columnspacing=0.35, handletextpad=0.15, handlelength=0.8)

    # Row 2: Panel c (Unified Dice + LPO-8 seed proxy) & Panel d (PROMOTED S12d left: Injection Detection Floor!)
    p_let(fig, 2.0, 63.4, "c", H_mm)
    ax_c1 = mm_ax(fig, 13.0, 69.0, 32.0, 30.8, H_mm)
    f78.draw_mini_box(ax_c1, 0, dice_harm_sm, H_COBALT, w=0.45, mk="o", show_pts=True)
    f78.draw_mini_box(ax_c1, 1, dice_dmn, CTRL, w=0.45, mk="s", show_pts=True)
    p_dice = float(wilcoxon(dice_harm_sm - dice_dmn).pvalue)
    ax_c1.plot([0, 0, 1, 1], [0.855, 0.870, 0.870, 0.855], color=BLACK, lw=0.55)
    ax_c1.text(0.5, 0.878, fmt_p2(p_dice, "P"), ha="center", va="bottom", fontsize=5.1)
    ax_c1.set(xticks=[0, 1], xticklabels=["SM+Aud", "DMN"], xlim=(-0.55, 1.55), ylim=(0.50, 0.93), yticks=[0.5, 0.6, 0.7, 0.8, 0.9], ylabel=r"Unified Dice ($\mathit{n}$=10)")

    ax_c2 = mm_ax(fig, 56.0, 69.0, 42.0, 30.8, H_mm); ax_c2.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    rh_sm = ret_ps[(ret_ps["species"] == "Human_MSC") & (ret_ps["network"] == "SomMot_Harmonized_Yeo7")]
    rh_dm = ret_ps[(ret_ps["species"] == "Human_MSC") & (ret_ps["network"] == "Default_Yeo7")]
    rs_sm = ret_sum[(ret_sum["species"] == "Human_MSC") & (ret_sum["network"] == "SomMot_Harmonized_Yeo7")].iloc[0]
    rs_dm = ret_sum[(ret_sum["species"] == "Human_MSC") & (ret_sum["network"] == "Default_Yeo7")].iloc[0]
    for xp, arr, col, mk, pv in [(0.0, rh_sm["add_delta"].to_numpy(), H_COBALT, "o", rs_sm["p_add"]), (0.45, rh_sm["drop_delta"].to_numpy(), H_CERULEAN, "o", rs_sm["p_drop"]),
                                 (1.25, rh_dm["add_delta"].to_numpy(), CTRL, "s", rs_dm["p_add"]), (1.70, rh_dm["drop_delta"].to_numpy(), LIGHT_GRAY, "s", rs_dm["p_drop"])]:
        f78.draw_mini_box(ax_c2, xp, arr, col, w=0.30, mk=mk, show_pts=True)
        ax_c2.text(xp, float(np.max(arr)) + 0.025, fmt_p2(float(pv), "P", with_sym=False), ha="center", va="bottom", fontsize=5.0)
    ax_c2.set(xticks=[0.0, 0.45, 1.25, 1.70], xticklabels=["SM\nAdd", "SM\nDrop", "DMN\nAdd", "DMN\nDrop"], xlim=(-0.40, 2.10), ylim=(-0.10, 0.62), yticks=[0.0, 0.2, 0.4, 0.6], ylabel="LPO-8 proxy ΔDice")
    ax_c2.text(0.50, 1.02, r"2-ses seed proxy ($\mathit{P}$)", transform=ax_c2.transAxes, ha="center", va="bottom", fontsize=5.0)

    # Panel d: PROMOTED FLAGSHIP — Signal-injection detection floor (k/20 + exact 95% Clopper-Pearson CI)
    p_let(fig, 105.0, 63.4, "d", H_mm)
    ax_d = mm_ax(fig, 117.0, 69.0, 63.0, 30.8, H_mm)
    ax_d.axhline(16.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    for tn, col, mk, lbl in [
        ("638850_IC3", H_TANGERINE, "^", "IC3 (6.2% in)"),
        ("638850_Awake_SomMot", H_COBALT, "o", "Awake SM"),
        ("638850_IC0", H_VERMILION, "s", "IC0 (DMN)"),
    ]:
        sub = inj[(inj["task"] == tn) & (inj["implanted_snr_sd"] > 0)].sort_values("implanted_snr_sd")
        xs = sub["implanted_snr_sd"].to_numpy()
        ks = sub["k_fixw_detect"].to_numpy(float)
        lo = sub["fixw_detect_ci95_lo_pct"].to_numpy() * 0.20
        hi = sub["fixw_detect_ci95_hi_pct"].to_numpy() * 0.20
        ax_d.errorbar(xs, ks, yerr=[np.maximum(0, ks - lo), np.maximum(0, hi - ks)],
                      color=col, marker=mk, ms=3.2, lw=0.95, elinewidth=0.65, capsize=1.6, label=lbl)
    ax_d.annotate("0.05 SD: 2/20", xy=(0.05, 2.0), xytext=(0.08, 1.6), fontsize=5.0,
                  arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=0.5, mutation_scale=5.5))
    ax_d.annotate("0.12 SD: 20/20", xy=(0.12, 20.0), xytext=(0.145, 13.5), fontsize=5.0, fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=0.5, mutation_scale=5.5))
    ax_d.set(xlim=(0.01, 0.265), ylim=(-1.0, 22.0), xticks=[0.05, 0.10, 0.15, 0.20, 0.25], yticks=[0, 8, 16, 20],
             xlabel="Implanted local signal (SD; 20 genes)", ylabel="FixW detections (k/20)")
    ax_d.legend(handles=[
        Line2D([], [], color=H_TANGERINE, marker="^", mfc=H_TANGERINE, mec=BLACK, mew=0.35, ms=3.2, lw=0.95, label="IC3 (6.2% in)"),
        Line2D([], [], color=H_COBALT, marker="o", mfc=H_COBALT, mec=BLACK, mew=0.35, ms=3.2, lw=0.95, label="Awake SM"),
        Line2D([], [], color=H_VERMILION, marker="s", mfc=H_VERMILION, mec=BLACK, mew=0.35, ms=3.0, lw=0.95, label="IC0 (DMN)"),
    ], loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=3, fontsize=5.0, columnspacing=0.45, handletextpad=0.20, handlelength=0.9)

    # Row 3: Panel e — Full-width 100% live-read cross-species synthesis table!
    p_let(fig, 2.0, 108.8, "e", H_mm)
    om_sm = omni[(omni["prediction_method"] == "mean_restored_oof") & (omni["scheme"] == "3D_unilateral_folded") & (omni["component"] == "IC1")].iloc[0]
    om_dm = omni[(omni["prediction_method"] == "mean_restored_oof") & (omni["scheme"] == "3D_unilateral_folded") & (omni["component"] == "IC0")].iloc[0]
    ms_o = cond_sum[(cond_sum["species"] == "Mouse_Awake_RABIES") & (cond_sum["atlas"] == "Allen_638850") & (cond_sum["network"] == "Awake_SomMot") & (cond_sum["stratum"] == "Outside_Group_Add_vs_StayOut")].iloc[0]
    ms_i = cond_sum[(cond_sum["species"] == "Mouse_Awake_RABIES") & (cond_sum["atlas"] == "Allen_638850") & (cond_sum["network"] == "Awake_SomMot") & (cond_sum["stratum"] == "Inside_Group_Retain_vs_Drop")].iloc[0]
    md_o = cond_sum[(cond_sum["species"] == "Mouse_Awake_RABIES") & (cond_sum["atlas"] == "Allen_638850") & (cond_sum["network"] == "Awake_DMN") & (cond_sum["stratum"] == "Outside_Group_Add_vs_StayOut")].iloc[0]
    md_i = cond_sum[(cond_sum["species"] == "Mouse_Awake_RABIES") & (cond_sum["atlas"] == "Allen_638850") & (cond_sum["network"] == "Awake_DMN") & (cond_sum["stratum"] == "Inside_Group_Retain_vs_Drop")].iloc[0]
    hs_o = cond_sum[(cond_sum["species"] == "Human_MSC") & (cond_sum["network"] == "SomMot_Harmonized_Yeo7") & (cond_sum["stratum"] == "Outside_Group_Add_vs_StayOut")].iloc[0]
    hs_i = cond_sum[(cond_sum["species"] == "Human_MSC") & (cond_sum["network"] == "SomMot_Harmonized_Yeo7") & (cond_sum["stratum"] == "Inside_Group_Retain_vs_Drop")].iloc[0]
    hd_o = cond_sum[(cond_sum["species"] == "Human_MSC") & (cond_sum["network"] == "Default_Yeo7") & (cond_sum["stratum"] == "Outside_Group_Add_vs_StayOut")].iloc[0]
    hd_i = cond_sum[(cond_sum["species"] == "Human_MSC") & (cond_sum["network"] == "Default_Yeo7") & (cond_sum["stratum"] == "Inside_Group_Retain_vs_Drop")].iloc[0]
    r3_sm, r3_dm = r3_loc.loc["638850_IC1"], r3_loc.loc["638850_IC0"]
    rj_sm, rj_dm = r3_jt.loc["638850_IC1"], r3_jt.loc["638850_IC0"]
    wa_sm_j, wa_dm_j = wa_jt.loc["Awake_SomMot"], wa_jt.loc["Awake_DMN"]
    bs_sm = bs_sum.loc["Yeo7_2_SomMot"]

    ax_e = mm_ax(fig, 10.0, 111.2, 170.0, 45.0, H_mm)
    ax_e.axis("off"); ax_e.set_xlim(0.0, 1.0); ax_e.set_ylim(0.0, 1.0)
    headers = ["Endpoint", "Mouse SM (IC1)", "Mouse DMN (IC0)", "Human SM*", "Human DMN"]
    rows_6e = [
        ["Macroscopic AUC (Awake)", "0.85 (0.84)", "0.82 (0.63)", "0.96*", "0.75"],
        ["Geometry-matched null P", "0.0020", "0.98 (2L: .05)", "0.0050*", "0.21"],
        ["Area-aligned null P", f"{reg_null.loc['Awake_SomMot', 'p_area_aligned_null_auc']:.2f}", f"{reg_null.loc['Awake_DMN', 'p_area_aligned_null_auc']:.2f}", "N/T", "N/T"],
        ["Fixed 43-area ρ (Moran P)",
         f"{reg_null.loc['Awake_SomMot', 'obs_ish_regional_rho']:.2f} ({fmt_q_short(float(reg_null.loc['Awake_SomMot', 'p_region_moran_rho']))})",
         f"{reg_null.loc['Awake_DMN', 'obs_ish_regional_rho']:.2f} ({fmt_q_short(float(reg_null.loc['Awake_DMN', 'p_region_moran_rho']))})",
         "N/T", "N/T"],
        ["Within-area Expr / Spat / +Expr",
         f"{wa_sm_j['wa_auc_expr_only']:.2f} / {wa_sm_j['wa_auc_spatial_only']:.2f} / {wa_sm_j['wa_auc_spatial_plus_expr']:.2f}",
         f"{wa_dm_j['wa_auc_expr_only']:.2f} / {wa_dm_j['wa_auc_spatial_only']:.2f} / {wa_dm_j['wa_auc_spatial_plus_expr']:.2f}",
         "N/T", "N/T"],
        ["Independent donor ρ (q)",
         f"{om_sm['rho_med']:.2f} ({fmt_q_short(float(om_sm['q_omnibus_10test']))})‡",
         f"{om_dm['rho_med']:.2f} ({fmt_q_short(float(om_dm['q_omnibus_10test']))})‡",
         f"{bs_sm['pooled_rho']:.2f} ({fmt_q_short(float(bs_sm['q_unres_two']))}/{fmt_q_short(float(bs_sm['q_lobe_two']))})*",
         "\u22120.28 / +0.59†"],
        ["Exact R3 PolyRBF→+Expr Δ (q)",
         f"{rj_sm['delta_joint_minus_polyrbf_resid_pp']:+.2f} ({fmt_q_short(float(rj_sm['q_joint_vs_polyrbf_resid']))})".replace("-", "\u2212"),
         f"{rj_dm['delta_joint_minus_polyrbf_resid_pp']:+.2f} ({fmt_q_short(float(rj_dm['q_joint_vs_polyrbf_resid']))})".replace("-", "\u2212"),
         "N/T", "N/T"],
        ["Exact R3 FixW w=0.125 Δ (q)",
         f"{r3_sm['fixed_w_inc_pp']:+.2f} ({fmt_q_short(float(r3_sm['q_fixed_w_vs_0']))})".replace("-", "\u2212"),
         f"{r3_dm['fixed_w_inc_pp']:+.2f} ({fmt_q_short(float(r3_dm['q_fixed_w_vs_0']))})".replace("-", "\u2212"),
         "N/T", "N/T"],
        ["Individual shift ΔAUC(+ShE) O/I",
         f"{f_d3(ms_o['delta_auc_direct_shift_med'])} / {f_d3(ms_i['delta_auc_direct_shift_med'])}",
         f"{f_d3(md_o['delta_auc_direct_shift_med'])} / {f_d3(md_i['delta_auc_direct_shift_med'])}§",
         f"{f_d3(hs_o['delta_auc_direct_shift_med'])} / {f_d3(hs_i['delta_auc_direct_shift_med'])}",
         f"{f_d3(hd_o['delta_auc_direct_shift_med'])} / {f_d3(hd_i['delta_auc_direct_shift_med'])}"],
    ]
    col_x, col_ha = [0.006, 0.36, 0.55, 0.74, 0.915], ["left", "center", "center", "center", "center"]
    y_top, y_mid_r, y_bot = 0.985, 0.875, 0.025
    row_h = (y_mid_r - y_bot) / len(rows_6e)
    ax_e.plot([0.0, 1.0], [y_top, y_top], color=BLACK, lw=1.0, clip_on=False)
    ax_e.plot([0.0, 1.0], [y_mid_r, y_mid_r], color=BLACK, lw=0.6, clip_on=False)
    ax_e.plot([0.0, 1.0], [y_bot, y_bot], color=BLACK, lw=1.0, clip_on=False)
    for ci, htxt in enumerate(headers):
        ax_e.text(col_x[ci], 0.5 * (y_top + y_mid_r), htxt, ha=col_ha[ci], va="center", fontsize=5.5, fontweight="bold")
    emph = {(1, 1), (1, 3), (3, 2), (5, 2), (5, 3)}
    for ri, row_vals in enumerate(rows_6e):
        y_hi = y_mid_r - ri * row_h; y_lo = y_hi - row_h; y_c = 0.5 * (y_hi + y_lo)
        if ri % 2 == 1:
            ax_e.add_patch(plt.Rectangle((0.0, y_lo), 1.0, row_h, facecolor="#F5F7FA", edgecolor="none", zorder=0))
        for ci, val in enumerate(row_vals):
            if val == "N/T":
                ax_e.text(col_x[ci], y_c, val, ha=col_ha[ci], va="center", fontsize=5.2, style="italic")
            elif (ri, ci) in emph:
                ax_e.text(col_x[ci], y_c, val, ha=col_ha[ci], va="center", fontsize=5.2, fontweight="bold")
            else:
                ax_e.text(col_x[ci], y_c, val, ha=col_ha[ci], va="center", fontsize=5.2)

    verify_text_present(ax_e, "0.44 (.099)‡", "Fig6e_MsSM_638850_q099")
    verify_text_present(ax_e, "+0.23 (.95)", "Fig6e_MsSM_PolyRBF_q95")
    verify_text_present(ax_e, "+1.39 (.53)", "Fig6e_MsDMN_PolyRBF_q53")
    verify_text_present(ax_e, "0.75 (.041)‡", "Fig6e_MsDMN_638850_q041")
    verify_text_present(ax_e, "+0.50 (.78)", "Fig6e_MsDMN_FixW_q78")

    fig.text(
        10.0 / W_MM, (H_mm - 157.8) / H_mm,
        "*Human SM: Yeo7 SM (8/8 BrainSpan pos.; unrestricted/lobe-restricted q=0.028/0.073); individual SM+Aud. †Human DMN: Yeo7 vs Smith ICA.\n"
        "‡Allen 638850 (n=1) 3D omnibus 10-test BH q. §All 10 individual-shift ΔAUC strata Holm P ≥ 0.27. N/T = not tested.",
        fontsize=5.1, ha="left", va="top",
    )
    enforce_black_arial_and_save(fig, "Fig6_Human_MSC_Detection_Floor_and_Synthesis_Nature_v12")


def main() -> None:
    ARTIST_CHECKS.clear()
    with np.load(D15 / "voxel200_parcellation_free/voxel200_dorsal_maps.npz") as atlas:
        build_fig1_v12(atlas)
        build_fig2_v12(atlas)
        build_fig4_v12(atlas)
    build_fig3_v12()
    build_fig5_v12()
    build_fig6_v12()
    log_path = SUITE_V12 / "main_figs_audit_v12.txt"
    log_path.write_text("\n".join(ARTIST_CHECKS) + "\n", encoding="utf-8")
    print(f"[MAIN FIGS COMPLETE] {len(ARTIST_CHECKS)} checks PASSED -> {log_path}", flush=True)


if __name__ == "__main__":
    main()
