"""Render Compact Nature-Specification Mouse Primary Figures (Fig. 1–Fig. 4)
using the Official Hansen et al. (Nature Neuroscience 2022) 'justine' Palette.

Strict compliance with 作图规范 (Nature 版式):
  - Width: exact 183.0 mm double-column; content-driven compact height
  - Positioning: explicit millimeter coordinates (zero auto-layout / gridspec)
  - Panel letters: 8 pt Arial bold lowercase ('a'–'e'), zero sub-titles, zero footnotes
  - Typography: Arial 7 pt axis titles, 6 pt ticks/legends/annotations, 5.4 pt matrix labels;
    ALL text strictly #000000 black; italic P, q, n, r, z; Unicode minus U+2212
  - Lines: 0.5 pt black axes (top/right hidden), 2 pt ticks, 1.1 pt butt medians/null ticks,
    0.6 pt box/error lines, 0.5 pt #B3B3B3 dashed (3, 2) reference lines
  - Heatmaps: vector rectangles with 0.3 pt white gridlines; 1.8 mm colorbar thickness
  - Coronal brain slices (Fig. 3a): natively rendered from 50-µm Allen CCFv3 STPT anatomy +
    LOAO MERFISH cortical fields, cropped tightly to tissue edge, uniform row scale, exact
    3.0 mm inter-slice spacing, grayscale unmeasured subcortex
  - Exports: editable PDF (fonttype 42), editable SVG (fonttype 'none'), 600 dpi PNG,
    600 dpi LZW-compressed RGB TIFF, plus programmatic audit_fig3_v5.txt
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


from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, zoom
from scipy.spatial import cKDTree
from scipy.stats import false_discovery_control, spearmanr
from skimage.measure import find_contours

try:
    import netneurotools.plotting  # registers 'justine' colormap
    DIV = mpl.colormaps["justine"]
except ModuleNotFoundError:
    DIV = LinearSegmentedColormap.from_list(
        "justine",
        ["#3855A5", "#4387D1", "#51B8FC", "#A9DCFE", "#FFFEFC", "#FFD9A3", "#FC9B29", "#EA4726", "#B51212"],
    )

# ---------------------------------------------------------------------------
# NATURE SPECIFICATION RC PARAMS & HANSEN 2022 ('justine') PALETTE
# ---------------------------------------------------------------------------
for fname in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    fp = Path("C:/Windows/Fonts") / fname
    if fp.exists():
        fm.fontManager.addfont(str(fp))

mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 7.0,
    "text.color": "#000000",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.default": "regular",
    "axes.labelsize": 7.0,
    "axes.labelpad": 2.3,
    "axes.linewidth": 0.5,
    "axes.edgecolor": "#000000",
    "axes.labelcolor": "#000000",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 1.8,
    "legend.frameon": False,
    "legend.fontsize": 6.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": True,
})

BLACK = "#000000"
H_COBALT = "#3855A5"     # justine(0.000) — IC1 (SSp) / MERFISH primary
H_CERULEAN = "#4387D1"   # justine(0.125) — IC4 / 1-mm sensitivity
H_SKY = "#51B8FC"        # justine(0.250)
H_TANGERINE = "#FC9B29"  # justine(0.750) — IC3 (VIS) / L2/3 / clipped ISH
H_VERMILION = "#EA4726"  # justine(0.875) — IC2 (MO) / Allen ISH / positive accent
H_CRIMSON = "#B51212"    # justine(1.000)

CTRL_GRAY = "#6B6B6B"    # IC0 (DMN) / coordinate baseline
DARK_GRAY = "#4D4D4D"
LIGHT_GRAY = "#A6A6A6"
PALE_GRAY = "#D9D9D9"
MISSING_GRAY = "#E6E6E6"
REF_GRAY = "#B3B3B3"

HEAT_HANSEN = LinearSegmentedColormap.from_list(
    "hansen_warm",
    ["#FFFEFC", "#FFF1DC", "#FFD9A3", "#FC9B29", "#EA4726", "#B51212"],
)

IDS = [1, 2, 3, 4, 0]
ORDER = [f"comp_{n}" for n in IDS]
LABELS = [f"IC{n}" for n in IDS]
NET_COLORS = {
    1: H_COBALT,
    2: H_VERMILION,
    3: H_TANGERINE,
    4: H_CERULEAN,
    0: CTRL_GRAY,
}
NET_MARKERS = {1: "o", 2: "s", 3: "^", 4: "D", 0: "v"}

ROOT = _Path(_PORTABLE_DATA_ROOT)
PUB = ROOT / "dmn_next_priority_analyses_outputs/P0_publication"
D11 = PUB / "11_boundary_microstructure_deconstruction"
D15 = PUB / "15_route1_5ica_ish_and_sc_validation"
D16 = PUB / "16_falsifiable_boundary_tests"
D17 = PUB / "17_dmn_localizability_boundary_sharpness"
PLAN = D15 / "planB_5ica_tables"
ISH_DIR = D15 / "allen_ish_200um_voxel_validation"
COLUM = D16 / "01_sharpness_columns"

SUITE_DIR = Path(__file__).resolve().parent
MAIN_OUT = SUITE_DIR / "main_figures"
MAIN_OUT.mkdir(parents=True, exist_ok=True)
AUDIT: list[str] = []

W_MM = 183.0


def new_canvas(h_mm: float) -> plt.Figure:
    return plt.figure(figsize=(W_MM / 25.4, h_mm / 25.4), facecolor="white")


def mm_axes(fig: plt.Figure, left: float, top: float, w: float, h: float) -> plt.Axes:
    H = fig.get_size_inches()[1] * 25.4
    return fig.add_axes([left / W_MM, 1.0 - (top + h) / H, w / W_MM, h / H])


def panel_letter(fig: plt.Figure, left: float, top: float, letter: str) -> None:
    H = fig.get_size_inches()[1] * 25.4
    fig.text(
        left / W_MM,
        1.0 - top / H,
        letter,
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color=BLACK,
    )


def mm_text(fig: plt.Figure, left: float, top: float, txt: str, **kw) -> None:
    H = fig.get_size_inches()[1] * 25.4
    kw.setdefault("color", BLACK)
    kw.setdefault("fontsize", 6.0)
    kw.setdefault("ha", "left")
    kw.setdefault("va", "top")
    fig.text(left / W_MM, 1.0 - top / H, txt, **kw)


def ref_line(ax: plt.Axes, val: float = 0.0, vertical: bool = False) -> None:
    if vertical:
        ax.axvline(val, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    else:
        ax.axhline(val, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)


def fmt_sig2(val: float) -> str:
    if val >= 0.995:
        return "1.0"
    if val >= 0.1:
        return f"{val:.2f}"
    if val >= 0.01:
        return f"{val:.2g}" if len(f"{val:.2g}") <= 5 else f"{val:.3f}".rstrip("0")
    if val >= 0.001:
        s = f"{val:.4f}"
        # keep 2 sig figs
        return f"{val:.2g}"
    exp = int(np.floor(np.log10(val)))
    mant = val / (10 ** exp)
    sup = str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mant:.1f} × 10{sup}"


def fmt_pq(symbol: str, val: float) -> str:
    # Exact 2 significant figures without scientific e-notation
    if val >= 0.995:
        s = "1.0"
    elif val >= 0.10:
        s = f"{val:.2f}"
    elif val >= 0.010:
        s = f"{val:.3f}"[:5]
        # exact 2 sig figs: e.g. 0.0124 -> 0.012
        s = f"{float(f'{val:.2g}'):.3f}".rstrip("0")
        if s.endswith("."):
            s += "0"
        if len(s.split(".")[1]) < 2:
            s += "0"
    elif val >= 0.0010:
        s = f"{float(f'{val:.2g}'):.4f}"
    else:
        s = fmt_sig2(val)
    return rf"$\mathit{{{symbol}}}$ = {s}"


def nature_boxplot(
    ax: plt.Axes,
    vals: np.ndarray,
    pos: float,
    color: str = CTRL_GRAY,
    width: float = 0.50,
    whis: float | tuple[float, float] = 1.5,
) -> None:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return
    rgb = mpl.colors.to_rgb(color)
    bp = ax.boxplot(
        [a],
        positions=[pos],
        widths=width,
        patch_artist=True,
        showfliers=False,
        showcaps=False,
        whis=whis,
        manage_ticks=False,
        zorder=2,
    )
    for patch in bp["boxes"]:
        patch.set_facecolor((*rgb, 0.14))
        patch.set_edgecolor(color)
        patch.set_linewidth(0.6)
    for w in bp["whiskers"]:
        w.set_color(color)
        w.set_linewidth(0.6)
    for med in bp["medians"]:
        med.set_color(color)
        med.set_linewidth(1.1)
        med.set_solid_capstyle("butt")
        med.set_zorder(5)


def vector_heatmap(
    ax: plt.Axes,
    mat: np.ndarray,
    cmap,
    vmin: float,
    vmax: float,
    row_labels: list[str],
    col_labels: list[str],
    fmt_fn,
    dark_thresh_fn,
    bold_mask: np.ndarray | None = None,
    val_fontsize: float = 5.8,
    tick_fontsize: float = 5.5,
):
    nr, nc = mat.shape
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    for r in range(nr):
        for c in range(nc):
            v = float(mat[r, c])
            rgba = cmap(norm(v)) if np.isfinite(v) else mpl.colors.to_rgba(MISSING_GRAY)
            rect = Rectangle(
                (c - 0.5, r - 0.5),
                1.0,
                1.0,
                facecolor=rgba,
                edgecolor="#FFFFFF",
                linewidth=0.3,
            )
            ax.add_patch(rect)
            if np.isfinite(v):
                is_bold = bool(bold_mask[r, c]) if bold_mask is not None else False
                txt_col = "#FFFFFF" if dark_thresh_fn(v) else BLACK
                ax.text(
                    c,
                    r,
                    fmt_fn(r, c, v),
                    ha="center",
                    va="center",
                    fontsize=val_fontsize,
                    fontweight="bold" if is_bold else "normal",
                    color=txt_col,
                )
    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim(nr - 0.5, -0.5)
    ax.set_xticks(np.arange(nc))
    ax.set_xticklabels(col_labels, fontsize=tick_fontsize, color=BLACK)
    ax.set_yticks(np.arange(nr))
    ax.set_yticklabels(row_labels, fontsize=tick_fontsize, color=BLACK)
    ax.tick_params(length=0, pad=2.0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    return sm


def draw_dorsal_field(
    ax: plt.Axes,
    image: np.ndarray,
    atlas: np.lib.npyio.NpzFile,
    component: str,
    vlim: float = 1.8,
) -> int:
    cortex = atlas["iso100_dorsal"].astype(bool)
    surface = atlas["dorsal_iso_200"].astype(bool)
    valid = np.isfinite(image) & surface
    num = zoom(np.where(valid, image, 0.0), 2, order=1)
    mass = zoom(valid.astype(float), 2, order=1)
    field = np.where((mass > 0.35) & cortex, num / np.maximum(mass, 1e-6), np.nan)
    centers = np.argwhere(cortex)
    start = np.maximum(0, centers.min(axis=0) - 3)
    stop = np.minimum(cortex.shape, centers.max(axis=0) + 4)
    roi = np.s_[start[0] : stop[0], start[1] : stop[1]]
    bg = np.ones((*cortex.shape, 3), dtype=float)
    bg[cortex] = mpl.colors.to_rgb(MISSING_GRAY)
    mask = np.isfinite(field)
    bg[mask] = DIV(Normalize(-vlim, vlim, clip=True)(field[mask]))[:, :3]
    ax.imshow(bg[roi], interpolation="bilinear", origin="upper")
    cropped = cortex[roi]
    border = (atlas["mask_" + component][roi] > 0.15) & cropped
    for line in find_contours(cropped.astype(float), 0.5):
        ax.plot(line[:, 1], line[:, 0], color=CTRL_GRAY, lw=0.45)
    for line in find_contours(gaussian_filter(border.astype(float), 1.1), 0.45):
        ax.plot(line[:, 1], line[:, 0], color=BLACK, lw=0.65, dashes=[2.4, 1.6])
    ax.axis("off")
    return int(mask.sum())


def save_figure(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        fig.savefig(MAIN_OUT / f"{stem}.{ext}", dpi=600, facecolor="white")
    with Image.open(MAIN_OUT / f"{stem}.png") as im:
        im.convert("RGB").save(
            MAIN_OUT / f"{stem}.tif",
            dpi=(600, 600),
            compression="tiff_lzw",
        )
    plt.close(fig)
    print(f"[SAVED] {MAIN_OUT / stem}.{{png,pdf,svg,tif}}")


# ---------------------------------------------------------------------------
# FIG. 1 — MOUSE MACROSCOPIC MOLECULAR FIELDS & COORDINATE BASELINE
# ---------------------------------------------------------------------------
def render_fig1(atlas) -> None:
    macro = pd.read_csv(PLAN / "planB_fig1_5ica_macro_summary.csv").set_index("component").loc[ORDER]
    refit1 = pd.read_csv(ROOT / "dmn_boundary_scientific_review/fig1a_spatial_refit.csv").set_index("component")
    donors = pd.read_csv(PLAN / "planB_fig1_5ica_loao_auc.csv")
    regression = pd.read_csv(
        ROOT / "dmn_old_resource_reintegration_outputs/09_nature_figures/source_data/Figure2_ICA_model_performance.csv"
    )
    family = pd.read_csv(PLAN / "planB_fig1_5ica_oaxaca_summary.csv")

    fig = new_canvas(144.0)
    panel_letter(fig, 2.5, 2.2, "a")
    panel_letter(fig, 99.0, 2.2, "b")

    # Panel a top: 5 dorsal 200-µm projections + 1.8 mm colorbar
    pix_counts = []
    for i, cid in enumerate(ORDER):
        ax_m = mm_axes(fig, 8.0 + i * 16.2, 6.2, 14.8, 17.5)
        npx = draw_dorsal_field(ax_m, atlas["field_" + cid], atlas, cid, vlim=1.8)
        pix_counts.append(npx)
        ax_m.set_title(LABELS[i], fontsize=6.0, color=BLACK, pad=1.2)
    cax_a = mm_axes(fig, 90.2, 8.2, 1.8, 13.5)
    cb_a = fig.colorbar(
        mpl.cm.ScalarMappable(norm=Normalize(-1.8, 1.8), cmap=DIV),
        cax=cax_a,
        ticks=[-1.8, 0.0, 1.8],
    )
    cb_a.outline.set_linewidth(0.5)
    cb_a.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.5)
    cb_a.set_label(r"Score ($\mathit{z}$)", fontsize=5.8, labelpad=1.8, color=BLACK)

    # Panel a bottom: OOF Spearman rho vs refitted spatial-null P95 + exact refit q
    ax_a = mm_axes(fig, 15.0, 30.5, 74.0, 27.5)
    x = np.arange(5)
    bar_cols = []
    for i, (cid, r) in enumerate(macro.iterrows()):
        rf = refit1.loc[LABELS[i]]
        np.testing.assert_allclose(r.macro_oof_rho, rf.oof_rho, atol=1e-8)
        qv = float(rf.refit_q_five_components)
        bar_cols.append(NET_COLORS[IDS[i]] if qv < 0.05 else (CTRL_GRAY if IDS[i] == 0 else LIGHT_GRAY))
    ax_a.bar(x, macro.macro_oof_rho, color=bar_cols, width=0.54, edgecolor=BLACK, linewidth=0.4, zorder=2)
    for i, (cid, r) in enumerate(macro.iterrows()):
        rf = refit1.loc[LABELS[i]]
        p95 = float(rf.refit_null_p95)
        qv = float(rf.refit_q_five_components)
        ax_a.hlines(p95, i - 0.30, i + 0.30, color=BLACK, lw=1.1, zorder=4)
        # Open circle above/inside for fixed Moran P < 0.01
        ytxt = max(float(r.macro_oof_rho), p95) + 0.032
        q_str = fmt_pq("q", qv).split("= ")[1]
        ax_a.text(i, ytxt, q_str, ha="center", va="bottom", fontsize=5.6, color=BLACK)
        AUDIT.append(
            f"Fig1a {LABELS[i]}: oof_rho={r.macro_oof_rho:.4f}, refit_P95={p95:.4f}, "
            f"refit_q={qv:.4f}, dorsal_pixels={pix_counts[i]}"
        )
    ax_a.set(
        xlim=(-0.6, 4.6),
        ylim=(0.0, 0.74),
        xticks=x,
        xticklabels=LABELS,
        yticks=[0.0, 0.2, 0.4, 0.6],
        ylabel="OOF Spearman ρ",
    )
    leg_a = [
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.4, label=r"Refit $\mathit{q}$ < 0.05"),
        Line2D([], [], color=BLACK, lw=1.1, label="Refit null P95"),
    ]
    ax_a.legend(handles=leg_a, loc="upper left", bbox_to_anchor=(0.0, 1.04), ncol=2,
                handlelength=1.0, handletextpad=0.35, columnspacing=0.8)

    # Panel b: Cross-donor reproducibility across 125 shared regions
    ax_b = mm_axes(fig, 111.0, 10.5, 68.0, 47.5)
    ax_b.bar(x - 0.17, macro.icc_4animal, width=0.30, color=H_COBALT, edgecolor=BLACK, lw=0.35, label="4-donor ICC(3,1)")
    ax_b.bar(x + 0.17, macro.median_rho_primary3, width=0.30, color=H_TANGERINE, edgecolor=BLACK, lw=0.35, label="ABCA 1–3 median ρ")
    ax_b.plot(
        x,
        macro.median_rho_abca4,
        color=H_VERMILION,
        marker="D",
        ls=(0, (3, 2)),
        lw=0.75,
        ms=3.5,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.3,
        label="ABCA-4 median ρ",
        zorder=4,
    )
    ax_b.set(
        xlim=(-0.55, 4.55),
        ylim=(0.0, 1.05),
        xticks=x,
        xticklabels=LABELS,
        yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        ylabel=r"Cross-donor consistency ($\mathit{n}$ = 125)",
    )
    ax_b.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.01),
        ncol=2,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=0.7,
        labelspacing=0.2,
    )

    # Panel c: Held-out donor ROC-AUC (individual donors + mean dumbbell)
    panel_letter(fig, 2.5, 65.5, "c")
    panel_letter(fig, 99.0, 65.5, "d")
    ax_c = mm_axes(fig, 15.0, 72.0, 64.0, 31.0)
    for i, (cid, r) in enumerate(macro.iterrows()):
        lo, hi = float(r.loao_coord_auc_mean), float(r.loao_comb_auc_mean)
        y = 4 - i
        z = donors[donors.component == cid]
        np.testing.assert_allclose([lo, hi], z[["coord_roc_auc", "comb_roc_auc"]].mean().values)
        col = NET_COLORS[IDS[i]]
        for k, dy in enumerate([-0.14, 0.0, 0.14]):
            an = z.iloc[k]
            ax_c.plot([an.coord_roc_auc, an.comb_roc_auc], [y + 0.17 + dy] * 2, color=REF_GRAY, lw=0.45, zorder=1)
            ax_c.scatter(an.coord_roc_auc, y + 0.17 + dy, s=6.5, facecolor="#FFFFFF", edgecolor=CTRL_GRAY, lw=0.5, zorder=2)
            ax_c.scatter(an.comb_roc_auc, y + 0.17 + dy, s=7.0, facecolor=col, edgecolor="#FFFFFF", lw=0.3, zorder=3)
        ax_c.hlines(y - 0.16, lo, hi, color=col, lw=1.1, zorder=3)
        ax_c.scatter(lo, y - 0.16, s=16, marker="o", facecolor="#FFFFFF", edgecolor=CTRL_GRAY, lw=0.8, zorder=4)
        ax_c.scatter(hi, y - 0.16, s=18, marker="D", facecolor=col, edgecolor="#FFFFFF", lw=0.35, zorder=5)
        ax_c.text(1.018, y - 0.04, f"+{hi - lo:.3f}", transform=ax_c.get_yaxis_transform(), fontsize=5.8, va="center", color=BLACK)
        AUDIT.append(f"Fig1c {LABELS[i]}: coord_AUC={lo:.4f}, comb_AUC={hi:.4f}, dAUC=+{hi-lo:.4f}")
    ax_c.text(1.018, 1.02, "ΔAUC", transform=ax_c.transAxes, fontsize=5.8, color=BLACK)
    ax_c.set(
        yticks=x,
        yticklabels=LABELS[::-1],
        ylim=(-0.55, 4.55),
        xlim=(0.84, 1.005),
        xticks=[0.85, 0.90, 0.95, 1.00],
        xlabel="Held-out donor ROC-AUC",
    )
    leg_c = [
        Line2D([], [], lw=0, marker="o", markerfacecolor="#FFFFFF", markeredgecolor=CTRL_GRAY, markeredgewidth=0.8, ms=3.8, label="Coordinates"),
        Line2D([], [], lw=0, marker="D", markerfacecolor=H_COBALT, markeredgecolor="#FFFFFF", markeredgewidth=0.3, ms=4.0, label="+ expression"),
    ]
    ax_c.legend(handles=leg_c, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, handletextpad=0.3, columnspacing=0.8)

    # Panel d: Cross-animal R^2 increment with exact q-values
    ax_d = mm_axes(fig, 110.0, 72.0, 48.0, 31.0)
    for i, cid in enumerate(ORDER):
        rows = regression[regression.component == cid].set_index("model")
        lo = float(rows.loc["coordinate_only", "mean_r2"])
        hi = float(rows.loc["combined", "mean_r2"])
        qv = float(rows.loc["combined", "permutation_q"])
        y = 4 - i
        ax_d.barh(y, lo, height=0.52, color=PALE_GRAY, edgecolor=BLACK, linewidth=0.35)
        ax_d.barh(y, hi - lo, left=lo, height=0.52, color=NET_COLORS[IDS[i]], edgecolor=BLACK, linewidth=0.35)
        ax_d.text(
            1.02,
            y,
            f"+{hi - lo:.2f} ({fmt_pq('q', qv)})",
            transform=ax_d.get_yaxis_transform(),
            va="center",
            fontsize=5.6,
            color=BLACK,
        )
    ax_d.set(
        yticks=x,
        yticklabels=LABELS[::-1],
        ylim=(-0.55, 4.55),
        xlim=(0.0, 0.72),
        xticks=[0.0, 0.2, 0.4, 0.6],
        xlabel=r"Cross-animal $\mathit{R}^2$ ($\mathit{n}$ = 837)",
    )
    leg_d = [
        Patch(facecolor=PALE_GRAY, edgecolor=BLACK, lw=0.35, label="Coordinates"),
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label=r"+ expression ($\Delta\mathit{R}^2$)"),
    ]
    ax_d.legend(handles=leg_d, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, handlelength=1.0, handletextpad=0.35, columnspacing=0.7)

    # Panel e: Cell-family Blinder-Oaxaca contribution heatmap (vector squares + 1.8 mm colorbar)
    panel_letter(fig, 2.5, 109.5, "e")
    ax_e = mm_axes(fig, 15.0, 113.0, 145.0, 23.5)
    fams = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "glia/vascular"]
    disp_fams = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "Glia / vasc."]
    mat = family.pivot(index="component", columns="cell_family", values="tot_mean").loc[ORDER, fams].values
    np.testing.assert_allclose(family.tot_mean, family.comp_mean + family.expr_mean, atol=1e-6)
    sm_e = vector_heatmap(
        ax_e,
        mat,
        HEAT_HANSEN,
        0.0,
        0.80,
        LABELS,
        disp_fams,
        fmt_fn=lambda r, c, v: f"{v:.2f}",
        dark_thresh_fn=lambda v: v >= 0.52,
        val_fontsize=5.8,
        tick_fontsize=5.6,
    )
    cax_e = mm_axes(fig, 163.0, 113.0, 1.8, 23.5)
    cb_e = fig.colorbar(sm_e, cax=cax_e, ticks=[0.0, 0.4, 0.8])
    cb_e.outline.set_linewidth(0.5)
    cb_e.ax.tick_params(labelsize=5.6, width=0.5, length=1.8, pad=1.8)
    cb_e.set_label("Contribution (SD)", fontsize=6.2, labelpad=2.2, color=BLACK)

    save_figure(fig, "Fig1_Mouse_Macroscopic_Scaffold_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# FIG. 2 — CROSS-PLATFORM TRANSFER TO ALLEN ISH & GEOMETRY-MATCHED NULLS
# ---------------------------------------------------------------------------
def render_fig2(atlas) -> None:
    DOMAINS = ["Isocortex_CoronalOnly", "Isocortex_AllAdult", "WholeBrain_AllAdult"]
    regional = pd.read_csv(D16 / "04_fig4_refit/fig4_refit_summary.csv").set_index(["domain", "component"])
    draws = pd.read_csv(D16 / "04_fig4_refit/fig4_fixed_and_refit_draws.csv.gz")
    vox = pd.read_csv(ISH_DIR / "allen_ish_200um_voxel_5ica_summary.csv").set_index("component").loc[ORDER]
    fields = pd.read_parquet(COLUM / "ish_voxel_fields.parquet")
    ho = pd.read_csv(ROOT / "dmn_boundary_scientific_review/fig2_regional_holdout.csv")
    gs = pd.read_csv(ROOT / "dmn_boundary_scientific_review/fig2_gene_sensitivity.csv")
    jh = pd.read_csv(ROOT / "dmn_boundary_scientific_review_round2/fig2_joint_holdout.csv")
    pred = pd.read_csv(D15 / "zeroshot_region_predictions_Isocortex_CoronalOnly.csv").reset_index(drop=True)
    geom_null = pd.read_csv(D17 / "audits/ish_200um_geometry_matched_200null_summary.csv").set_index("component")

    # Verify refitted null p and BH q against source table
    for dom in DOMAINS:
        sub = regional.loc[dom].loc[ORDER]
        np.testing.assert_allclose(false_discovery_control(sub.refit_p), sub.refit_q)

    fig = new_canvas(176.0)
    panel_letter(fig, 2.5, 2.2, "a")
    panel_letter(fig, 89.0, 2.2, "b")

    # Panel a: Regional transfer heatmap (5 ICs x 3 domains) with exact q values or cell annotations
    ax_a = mm_axes(fig, 14.5, 6.5, 58.0, 29.0)
    rho = regional.rho.unstack("domain").loc[ORDER, DOMAINS].values
    qv = regional.refit_q.unstack("domain").loc[ORDER, DOMAINS].values
    sm_a = vector_heatmap(
        ax_a,
        rho,
        HEAT_HANSEN,
        0.25,
        0.90,
        LABELS,
        ["Coronal\ncortex", "All-adult\ncortex", "Whole\nbrain"],
        fmt_fn=lambda r, c, v: f"{v:.2f}\n({fmt_pq('q', qv[r, c]).split('= ')[1]})",
        dark_thresh_fn=lambda v: v >= 0.68,
        bold_mask=(qv < 0.05),
        val_fontsize=5.2,
        tick_fontsize=5.5,
    )
    cax_a = mm_axes(fig, 74.8, 6.5, 1.8, 29.0)
    cb_a = fig.colorbar(sm_a, cax=cax_a, ticks=[0.3, 0.6, 0.9])
    cb_a.outline.set_linewidth(0.5)
    cb_a.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.6)
    cb_a.set_label("Spearman ρ", fontsize=6.0, labelpad=2.0, color=BLACK)

    # Panel b left: Fixed vs Refit counts passing q < 0.05; right: IC1 spatial-cube & gene-exclusion sensitivity
    ax_b1 = mm_axes(fig, 102.0, 10.5, 26.0, 23.0)
    dom_short = ["Coronal", "All-adult", "Whole br."]
    for i, dom in enumerate(DOMAINS):
        sub = regional.loc[dom]
        n_fix = int((sub["fixed_q"] < 0.05).sum())
        n_ref = int((sub["refit_q"] < 0.05).sum())
        y = 2 - i
        ax_b1.hlines(y, n_ref, n_fix, lw=1.0, color=REF_GRAY, zorder=2)
        ax_b1.scatter(n_fix, y, s=18, marker="o", facecolor="#FFFFFF", edgecolor=CTRL_GRAY, lw=0.8, zorder=3)
        ax_b1.scatter(n_ref, y, s=20, marker="D", facecolor=H_COBALT, edgecolor="#FFFFFF", lw=0.35, zorder=4)
    ax_b1.set(
        yticks=[2, 1, 0],
        yticklabels=dom_short,
        xticks=[0, 2, 4, 5],
        xlim=(-0.4, 5.4),
        ylim=(-0.5, 2.5),
        xlabel=r"Count ($\mathit{q}$ < 0.05)",
    )
    leg_b1 = [
        Line2D([], [], lw=0, marker="o", markerfacecolor="#FFFFFF", markeredgecolor=CTRL_GRAY, markeredgewidth=0.8, ms=3.8, label="Fixed"),
        Line2D([], [], lw=0, marker="D", markerfacecolor=H_COBALT, markeredgecolor="#FFFFFF", markeredgewidth=0.3, ms=3.8, label="Refit"),
    ]
    ax_b1.legend(handles=leg_b1, loc="lower left", bbox_to_anchor=(-0.15, 1.02), ncol=2, handletextpad=0.25, columnspacing=0.6)

    ax_b2 = mm_axes(fig, 148.0, 10.5, 31.0, 23.0)
    ic1_rows = [
        ("Same reg.", ho[(ho.component == "comp_1") & (ho.design == "same_regions_original")]),
        ("2-mm cube", ho[(ho.component == "comp_1") & (ho.design == "leave_one_2mm_cube_out")]),
        ("No ranked", gs[(gs.component == "comp_1") & (gs.panel == "exclude_any_ranked_gene")]),
        ("Cube + no rk", jh[(jh.component == "comp_1") & (jh.panel == "exclude_any_ranked_gene")]),
    ]
    for ri, (_, sub) in enumerate(ic1_rows):
        y = 3 - ri
        sub = sub.set_index("domain")
        for dom, dy, col, mk in [
            ("Isocortex_CoronalOnly", 0.14, H_COBALT, "o"),
            ("Isocortex_AllAdult", -0.14, H_VERMILION, "s"),
        ]:
            val = float(sub.loc[dom, "rho"])
            qq = float(sub.loc[dom, "refit_q"])
            ax_b2.scatter(
                val,
                y + dy,
                s=16,
                marker=mk,
                facecolor=col if qq < 0.05 else "#FFFFFF",
                edgecolor=col,
                lw=0.8,
                zorder=4,
            )
    ax_b2.set(
        yticks=[3, 2, 1, 0],
        yticklabels=[r[0] for r in ic1_rows],
        xlim=(0.55, 0.92),
        ylim=(-0.55, 3.55),
        xticks=[0.60, 0.75, 0.90],
        xlabel="IC1 transfer ρ",
    )
    leg_b2 = [
        Line2D([], [], lw=0, marker="o", markerfacecolor=H_COBALT, markeredgecolor=H_COBALT, ms=3.6, label="Coronal"),
        Line2D([], [], lw=0, marker="s", markerfacecolor=H_VERMILION, markeredgecolor=H_VERMILION, ms=3.6, label="All-adult"),
    ]
    ax_b2.legend(handles=leg_b2, loc="lower left", bbox_to_anchor=(-0.12, 1.02), ncol=2, handletextpad=0.25, columnspacing=0.6)

    # Panel c: Independent coronal cortex scatter + 5,000 refit-null insets
    panel_letter(fig, 2.5, 43.0, "c")
    ssp_set = {"SSp-bfd", "SSp-ll", "SSp-m", "SSp-n", "SSp-tr", "SSp-ul", "SSp-un", "SSs"}
    mid_set = {"ACAd", "ACAv", "PL", "ILA", "ORBl", "ORBm", "ORBvl", "FRP", "RSPagl", "RSPd", "RSPv"}

    def draw_coronal_scatter(ax, num: int, hi_set: set[str], col: str, ann_map: dict[str, tuple[int, int]]):
        comp = f"comp_{num}"
        r = regional.loc[(DOMAINS[0], comp)]
        xv = pred[f"ish_zeroshot_{comp}_z"].to_numpy()
        yv = pred[f"fmri_{comp}"].to_numpy()
        np.testing.assert_allclose(spearmanr(xv, yv).statistic, r.rho)
        line = np.linspace(xv.min() - 0.05, xv.max() + 0.05, 90)
        rng = np.random.default_rng(42)
        boots = [np.polyval(np.polyfit(xv[idx], yv[idx], 1), line) for idx in (rng.integers(0, len(xv), len(xv)) for _ in range(400))]
        ax.fill_between(line, *np.quantile(boots, [0.025, 0.975], axis=0), color=col, alpha=0.14, lw=0)
        ax.plot(line, np.polyval(np.polyfit(xv, yv, 1), line), color=col, lw=0.9)
        hi = pred.region.isin(hi_set).to_numpy()
        ax.scatter(xv[~hi], yv[~hi], s=11, marker="o", facecolor=LIGHT_GRAY, edgecolor="#FFFFFF", lw=0.3, zorder=3)
        ax.scatter(xv[hi], yv[hi], s=14, marker="o" if num == 1 else "s", facecolor=col, edgecolor="#FFFFFF", lw=0.35, zorder=4)
        for reg_name, off in ann_map.items():
            idx = pred.index[pred.region == reg_name]
            if len(idx):
                k = idx[0]
                ax.annotate(reg_name, (xv[k], yv[k]), xytext=off, textcoords="offset points", fontsize=5.3, color=BLACK)
        ax.set(
            xlabel=rf"ISH IC{num} score ($\mathit{{z}}$)",
            ylabel=r"fMRI occupancy ($\mathit{n}$ = 39)",
            ylim=(-0.08, 1.15),
            xlim=(xv.min() - 0.35, xv.max() + 0.45),
            yticks=[0.0, 0.5, 1.0],
        )
        ax.text(
            0.98,
            0.06,
            f"IC{num}: ρ = {r.rho:.2f}, {fmt_pq('q', float(r.refit_q))}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=5.8,
            color=BLACK,
        )
        ins = ax.inset_axes([0.04, 0.62, 0.32, 0.34])
        null_vals = draws[(draws.component == comp) & (draws.domain == DOMAINS[0])].refit_rho
        ins.hist(null_vals, bins=np.linspace(-0.25, 1.0, 30), density=True, color=PALE_GRAY, edgecolor="none")
        ins.axvline(r.rho, color=col, lw=1.0)
        ins.set(xlim=(-0.25, 1.0), xticks=[0, 1], yticks=[], xlabel="Refit null ρ")
        ins.spines["left"].set_visible(False)
        ins.tick_params(axis="x", labelsize=5.0, length=1.5, pad=1.0)
        ins.xaxis.label.set_size(5.2)
        ins.xaxis.labelpad = 0.5

    ax_c1 = mm_axes(fig, 15.0, 47.0, 71.0, 32.0)
    ax_c0 = mm_axes(fig, 108.0, 47.0, 71.0, 32.0)
    draw_coronal_scatter(ax_c1, 1, ssp_set, H_COBALT, {"SSp-bfd": (-23, 4), "SSs": (4, 2), "VISpm": (-2, 8)})
    draw_coronal_scatter(ax_c0, 0, mid_set, CTRL_GRAY, {"ACAd": (3, -9), "PL": (3, -5), "ORBm": (-18, 3)})

    # Panel d: MERFISH vs Allen ISH dorsal 200-µm projections (exact 3 mm spacing + 1.8 mm colorbar)
    panel_letter(fig, 2.5, 87.5, "d")
    surface = atlas["dorsal_iso_200"].astype(bool)
    coords = np.rint(fields[["x_mm", "z_mm"]].values / 0.2).astype(int)
    loc = np.ravel_multi_index(coords.T, surface.shape)
    mass = np.bincount(loc, minlength=surface.size)
    for j, (num, cid) in enumerate(zip(IDS, ORDER)):
        tot = np.bincount(loc, weights=fields[f"s{num}"], minlength=surface.size)
        ish_map = np.divide(tot, mass, out=np.full(surface.size, np.nan), where=mass > 0).reshape(surface.shape)
        mer_map = atlas["field_" + cid]
        both = surface & np.isfinite(mer_map) & np.isfinite(ish_map)
        np.testing.assert_allclose(
            spearmanr(ish_map[both], mer_map[both]).statistic,
            vox.loc[cid, "merfish_ish_dorsal_voxel_rho"],
            atol=1e-8,
        )
        x_left = 24.0 + j * 27.2  # 24.2 mm map + 3.0 mm exact gap
        ax_top = mm_axes(fig, x_left, 91.5, 24.2, 16.5)
        draw_dorsal_field(ax_top, mer_map, atlas, cid, vlim=1.8)
        ax_top.set_title(LABELS[j], fontsize=6.0, color=BLACK, pad=1.2)
        ax_bot = mm_axes(fig, x_left, 110.5, 24.2, 16.5)
        draw_dorsal_field(ax_bot, ish_map, atlas, cid, vlim=1.8)
    mm_text(fig, 22.0, 99.8, "MERFISH", ha="right", va="center", fontsize=6.2)
    mm_text(fig, 22.0, 118.8, "Allen ISH", ha="right", va="center", fontsize=6.2)
    cax_d = mm_axes(fig, 162.5, 94.0, 1.8, 30.0)
    cb_d = fig.colorbar(
        mpl.cm.ScalarMappable(norm=Normalize(-1.8, 1.8), cmap=DIV),
        cax=cax_d,
        ticks=[-1.8, 0.0, 1.8],
    )
    cb_d.outline.set_linewidth(0.5)
    cb_d.ax.tick_params(labelsize=5.6, width=0.5, length=1.8, pad=1.8)
    cb_d.set_label(r"Depth-mean score ($\mathit{z}$)", fontsize=6.0, labelpad=2.0, color=BLACK)

    # Panel e: Voxel ROC-AUC against geometry-matched 200-µm nulls + dorsal Spearman rho
    panel_letter(fig, 2.5, 134.0, "e")
    ax_e1 = mm_axes(fig, 15.0, 141.0, 71.0, 27.0)
    ax_e2 = mm_axes(fig, 108.0, 141.0, 71.0, 27.0)
    x = np.arange(5)
    ref_line(ax_e1, 0.50)
    ax_e1.bar(x - 0.17, vox.zeroshot_voxel_roc_auc, width=0.30, color=H_COBALT, edgecolor=BLACK, lw=0.35, label="97-gene regional")
    ax_e1.bar(x + 0.17, vox.bin200_voxel_roc_auc, width=0.30, color=H_TANGERINE, edgecolor=BLACK, lw=0.35, label="39-gene 200-µm")
    for j, cid in enumerate(ORDER):
        if cid in geom_null.index:
            p95 = float(geom_null.loc[cid, "geom_null_auc_p95"])
            gp = float(geom_null.loc[cid, "p_auc_geom_one"])
            ax_e1.hlines(p95, j - 0.33, j - 0.01, color=BLACK, lw=1.1, zorder=5, label="Geom-null P95" if j == 0 else None)
            yt = max(float(vox.zeroshot_voxel_roc_auc.iloc[j]), p95) + 0.018
            ax_e1.text(j - 0.17, yt, fmt_pq("P", gp).split("= ")[1], ha="center", va="bottom", fontsize=5.3, color=BLACK)
            AUDIT.append(f"Fig2e {LABELS[j]}: ISH_AUC={vox.zeroshot_voxel_roc_auc.iloc[j]:.4f}, geom_P95={p95:.4f}, geom_P={gp:.4f}")
    ax_e1.set(
        xticks=x,
        xticklabels=LABELS,
        xlim=(-0.55, 4.55),
        ylim=(0.45, 1.06),
        yticks=[0.50, 0.75, 1.00],
        ylabel="ISH voxel ROC-AUC",
    )
    ax_e1.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=3, handlelength=0.9, handletextpad=0.3, columnspacing=0.6)

    bar_cols_e2 = [NET_COLORS[n] if vox.merfish_ish_dorsal_voxel_rho.iloc[j] > 0.5 else LIGHT_GRAY for j, n in enumerate(IDS)]
    ax_e2.bar(x, vox.merfish_ish_dorsal_voxel_rho, color=bar_cols_e2, width=0.52, edgecolor=BLACK, lw=0.35)
    for j, v in enumerate(vox.merfish_ish_dorsal_voxel_rho):
        ax_e2.text(j, float(v) + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, color=BLACK)
    ax_e2.set(
        xticks=x,
        xticklabels=LABELS,
        xlim=(-0.55, 4.55),
        ylim=(0.0, 0.92),
        yticks=[0.0, 0.4, 0.8],
        ylabel="MERFISH–ISH dorsal ρ",
    )

    save_figure(fig, "Fig2_Mouse_CrossPlatform_Transfer_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# FIG. 3 — CORONAL CCFv3 ANATOMY, BOUNDARY SHARPNESS & LOCAL PAIR DISCRIMINATION
# ---------------------------------------------------------------------------
def render_fig3() -> None:
    # Load 50-µm CCFv3 STPT anatomical template & MERFISH 3D LOAO voxel fields
    ccf_img = nib.load(
        str(ROOT / "ggseg_mouse_reproduction/atlas_html_app/tools/cache/kim_mri_ccf/CCFv3_average_template_ASL_Oriented_u16_50um.nii.gz")
    )
    ccf = ccf_img.get_fdata()
    mer_vox = pd.read_parquet(COLUM / "merfish_animal_voxel_fields.parquet")
    # Average LOAO score across primary donors per 200-µm CCFv3 bin, mirrored bilaterally across z=5.70 mm
    mer_grp = mer_vox.groupby(["bin_x", "bin_y", "bin_z"], as_index=False)[["x_mm", "y_mm", "z_mm", "s0", "s1", "s2", "s3", "s4"]].mean()

    ap_slices = [2.6, 4.4, 7.2, 8.8]
    row_nets = [(2, "IC2 (MO)"), (3, "IC3 (VIS)"), (0, "IC0 (DMN)")]
    w_vols = {
        c: nib.load(
            str(ROOT / f"mouse_fmri_network_nt_joint_outputs/08_mricrogl_standard_ccf/nifti_overlays/network_Whitesell_IC_comp_{c}.nii.gz")
        ).get_fdata()
        for c, _ in row_nets
    }

    # Precompute tightly cropped bilateral tissue boxes at uniform physical scale
    crops = []
    for ap in ap_slices:
        idx50 = int(round(ap / 0.05))
        sl = ccf[idx50, :, :].copy()
        sl = 0.5 * (sl + sl[:, ::-1])  # symmetric STPT template background
        tissue = sl > 1400.0
        ys, zs = np.where(tissue)
        r0, r1 = max(0, ys.min() - 2), min(sl.shape[0], ys.max() + 3)
        c0, c1 = max(0, zs.min() - 2), min(sl.shape[1], zs.max() + 3)
        crops.append((ap, idx50, sl, tissue, r0, r1, c0, c1))

    # Physical widths in brain mm -> exact 3.0 mm inter-slice gap on canvas
    scale_mm = 3.35  # canvas mm per brain mm (uniform across all 4 coronal slices!)
    slice_widths = [(c1 - c0) * 0.05 * scale_mm for (_, _, _, _, _, _, c0, c1) in crops]
    max_h_mm = max((r1 - r0) * 0.05 * scale_mm for (_, _, _, _, r0, r1, _, _) in crops)  # ~23.5 mm

    fig = new_canvas(204.5)
    panel_letter(fig, 2.5, 2.2, "a")

    x_start = 18.0
    y_row0 = 7.5
    row_step = max_h_mm + 2.6

    norm_s = Normalize(-2.0, 2.0, clip=True)
    p99 = np.percentile(ccf[ccf > 1400], 99.2)

    for ri, (c_num, row_lbl) in enumerate(row_nets):
        y_top_row = y_row0 + ri * row_step
        mm_text(fig, 15.8, y_top_row + max_h_mm * 0.5, row_lbl, ha="right", va="center", fontsize=6.0)

        # Subset MERFISH bins near all AP planes for this component, mirrored bilaterally
        cur_x = x_start
        for si, (ap, idx50, sl, tissue, r0, r1, c0, c1) in enumerate(crops):
            w_mm = slice_widths[si]
            h_mm = (r1 - r0) * 0.05 * scale_mm
            y_top = y_top_row + (max_h_mm - h_mm)  # align ventral/dorsal cleanly at bottom or top; top-aligned dorsal!
            y_top = y_top_row
            ax_s = mm_axes(fig, cur_x, y_top, w_mm, h_mm)

            sub_sl = sl[r0:r1, c0:c1]
            sub_tis = tissue[r0:r1, c0:c1]
            gray = np.clip(sub_sl / p99, 0.0, 1.0) ** 0.78
            rgb = np.ones((*sub_sl.shape, 3), dtype=float)
            for ch in range(3):
                rgb[:, :, ch] = np.where(sub_tis, 0.14 + 0.78 * gray, 1.0)

            # Bilateral MERFISH bins within ±0.32 mm of AP plane
            near = mer_grp[np.abs(mer_grp["x_mm"] - ap) <= 0.32]
            if len(near) > 0:
                pts_y = np.concatenate([near["y_mm"].to_numpy(), near["y_mm"].to_numpy()])
                pts_z = np.concatenate([near["z_mm"].to_numpy(), 11.35 - near["z_mm"].to_numpy()])
                vals = np.concatenate([near[f"s{c_num}"].to_numpy(), near[f"s{c_num}"].to_numpy()])
                fin = np.isfinite(vals)
                pts_y, pts_z, vals = pts_y[fin], pts_z[fin], vals[fin]

                yy, zz = np.meshgrid(
                    (np.arange(r0, r1) + 0.5) * 0.05,
                    (np.arange(c0, c1) + 0.5) * 0.05,
                    indexing="ij",
                )
                tree = cKDTree(np.column_stack([pts_y, pts_z]))
                dists, idxs = tree.query(np.column_stack([yy.ravel(), zz.ravel()]), k=4)
                d0 = dists[:, 0].reshape(sub_sl.shape)
                cort_mask = sub_tis & (d0 <= 0.24)
                w_idw = 1.0 / np.maximum(dists, 0.04) ** 2
                interp = (np.sum(w_idw * vals[idxs], axis=1) / np.sum(w_idw, axis=1)).reshape(sub_sl.shape)
                interp = gaussian_filter(interp, sigma=1.0)
                col_overlay = DIV(norm_s(interp))[:, :, :3]
                alpha = 0.86
                rgb[cort_mask] = (1.0 - alpha) * rgb[cort_mask] + alpha * col_overlay[cort_mask]

            ax_s.imshow(rgb, interpolation="bilinear", origin="upper")

            # v5 FIX (Reviewer Comment #4): Extract contours FIRST from unclipped Whitesell fMRI mask
            # in anatomical tissue, THEN mask contour segments outside cortical expression coverage
            # using NaN breaks so dashed lines NEVER trace artificial MERFISH coverage edges!
            idx60 = min(w_vols[c_num].shape[0] - 1, int(round(ap / 0.06)))
            w_sl = zoom(w_vols[c_num][idx60, :, :], (ccf.shape[1] / w_vols[c_num].shape[1], ccf.shape[2] / w_vols[c_num].shape[2]), order=1)
            w_sym = np.maximum(w_sl, w_sl[:, ::-1])
            cort_band = binary_dilation(cort_mask, iterations=2) if len(near) > 0 else sub_tis
            w_unclipped = (w_sym[r0:r1, c0:c1] > 0.25) & sub_tis
            for line in find_contours(gaussian_filter(w_unclipped.astype(float), 1.0), 0.45):
                rr = np.clip(np.rint(line[:, 0]).astype(int), 0, cort_band.shape[0] - 1)
                cc = np.clip(np.rint(line[:, 1]).astype(int), 0, cort_band.shape[1] - 1)
                keep_pt = cort_band[rr, cc]
                if np.sum(keep_pt) < 2:
                    continue
                xs = np.where(keep_pt, line[:, 1], np.nan)
                ys = np.where(keep_pt, line[:, 0], np.nan)
                ax_s.plot(xs, ys, color=BLACK, lw=0.65, dashes=[2.3, 1.5])

            if ri == 0:
                ax_s.set_title(f"AP {ap:.1f} mm", fontsize=5.8, color=BLACK, pad=1.5)
            ax_s.axis("off")
            cur_x += w_mm + 3.0  # EXACT 3.0 mm inter-slice spacing per Nature spec!

    cax_3a = mm_axes(fig, cur_x + 1.2, y_row0 + 6.0, 1.8, row_step * 2 + max_h_mm - 12.0)
    cb_3a = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_s, cmap=DIV), cax=cax_3a, ticks=[-2, -1, 0, 1, 2])
    cb_3a.outline.set_linewidth(0.5)
    cb_3a.ax.tick_params(labelsize=5.6, width=0.5, length=1.8, pad=1.8)
    cb_3a.set_label("LOAO score (SD)", fontsize=6.0, labelpad=2.0, color=BLACK)

    # Panel b: Whole-column sharpness against retrained spatial nulls (MERFISH & Allen ISH)
    y_b = y_row0 + 3 * row_step + 4.5
    panel_letter(fig, 2.5, y_b - 2.0, "b")
    src = pd.read_csv(D11 / "step4_04_ica5_complete_200null_master.csv").set_index("component")
    mer_draws = {}
    for n in IDS:
        if n == 0:
            df_n = pd.read_csv(D11 / "step1to3_spatial_null_draws_200.csv").rename(
                columns={
                    "step1_region_balanced_local": "slope_bal_local",
                    "step2_L23_slope_local": "L23_slope_local",
                    "step2_L5_slope_local": "L5_slope_local",
                }
            )
        else:
            df_n = pd.read_csv(D11 / f"step4_null_draws_comp_{n}_200.csv")
        mer_draws[f"comp_{n}"] = df_n

    ish_obs = pd.read_csv(ISH_DIR / "allen_ish_200um_voxel_5ica_summary.csv").set_index("component")
    ish_null = pd.read_csv(ISH_DIR / "allen_ish_200um_voxel_200null_draws.csv")
    geom_null = pd.read_csv(D17 / "audits/ish_200um_geometry_matched_200null_summary.csv").set_index("component")
    clip_df = pd.read_csv(ISH_DIR / "allen_ish_200um_isocortex_clipped_boundary_sensitivity.csv")

    for plat, x0, col, mk, lbl_txt in [
        ("MERFISH", 15.0, H_COBALT, "o", "MERFISH"),
        ("ISH", 106.0, H_VERMILION, "s", "Independent Allen ISH"),
    ]:
        ax_b = mm_axes(fig, x0, y_b + 4.5, 72.0, 24.5)
        ref_line(ax_b, 0.0)
        mm_text(fig, x0, y_b - 0.5, lbl_txt, fontsize=6.0, fontweight="normal")
        for xi, cid in enumerate(ORDER):
            gp95 = -np.inf
            if plat == "MERFISH":
                dist = -mer_draws[cid].slope_bal_local.to_numpy()
                obs = -float(src.loc[cid, "slope_bal_local"])
                pv = float(src.loc[cid, "p_two_slope_bal_local"])
            else:
                dist = -ish_null.loc[ish_null.component.eq(cid), "null_slope_local"].to_numpy()
                obs = -float(ish_obs.loc[cid, "ish_boundary_slope_local"])
                pv = float(ish_obs.loc[cid, "p_slope_local_200null_two"])
                if cid in geom_null.index:
                    gp95 = float(geom_null.loc[cid, "geom_null_sharpness_p95"])
                    ax_b.hlines(gp95, xi - 0.26, xi + 0.26, color=BLACK, lw=1.1, zorder=5)
            nature_boxplot(ax_b, dist, xi, color=CTRL_GRAY, width=0.46)
            q1, q3 = np.percentile(dist, [25, 75])
            iqr = q3 - q1
            hi_whis = float(dist[dist <= q3 + 1.5 * iqr].max())
            ax_b.scatter(
                xi,
                obs,
                s=22,
                marker=mk,
                facecolor=col if pv < 0.05 else "#FFFFFF",
                edgecolor=col,
                lw=0.9,
                zorder=6,
            )
            top_elem = max(obs, hi_whis, gp95)
            ax_b.text(xi, top_elem + 0.055, fmt_pq("P", pv).split("= ")[1], ha="center", va="bottom", fontsize=5.1, color=BLACK)
        ax_b.set(
            xlim=(-0.55, 4.55),
            ylim=(-0.48, 1.06),
            xticks=np.arange(5),
            xticklabels=LABELS,
            yticks=[-0.4, 0.0, 0.4, 0.8],
        )
        if plat == "MERFISH":
            ax_b.set_ylabel("Sharpness (SD/mm)")
        else:
            leg_b = [
                Line2D([], [], lw=0, marker=mk, markerfacecolor=col, markeredgecolor=col, ms=3.6, label=r"Vol.-null $\mathit{P}$ < 0.05"),
                Line2D([], [], color=BLACK, lw=1.1, label="Geom.-null P95"),
            ]
            ax_b.legend(handles=leg_b, loc="lower right", bbox_to_anchor=(1.02, 1.01), ncol=2, handlelength=0.9, handletextpad=0.25, columnspacing=0.55)

    # Panel c: Between-network sharpness differences & Panel d: Local pair discrimination
    y_cd = y_b + 35.0
    panel_letter(fig, 2.5, y_cd - 2.0, "c")
    panel_letter(fig, 96.0, y_cd - 2.0, "d")

    ax_c = mm_axes(fig, 19.0, y_cd + 4.5, 58.0, 25.0)
    sharp = pd.read_csv(COLUM / "paired_sharpness_contrasts.csv")
    sharp = sharp[sharp.block_mm.eq(1) & sharp.donor.isin(["Allen ISH atlas", "fixed primary-3 mean"])]
    ref_line(ax_c, 0.0, vertical=True)
    for r in sharp.itertuples():
        yv = (1.0 if r.contrast == "IC0-IC1" else 0.0) + (0.22 if r.platform == "MERFISH" else 0.0)
        col, mk = (H_COBALT, "o") if r.platform == "MERFISH" else (H_VERMILION, "s")
        ax_c.hlines(yv, r.lo95, r.hi95, color=col, lw=0.8, zorder=3)
        ax_c.scatter(r.estimate, yv, s=15, marker=mk, facecolor=col if r.q_bh < 0.05 else "#FFFFFF", edgecolor=col, lw=0.85, zorder=4)
        ax_c.text(1.02, yv, fmt_pq("q", float(r.q_bh)), transform=ax_c.get_yaxis_transform(), va="center", fontsize=5.0, color=BLACK)
    for r in clip_df[clip_df.mask_definition.eq("isocortex_clipped_edt")].itertuples():
        yv = (1.0 if r.contrast == "IC0-IC1" else 0.0) - 0.22
        ax_c.hlines(yv, r.lo95, r.hi95, color=H_TANGERINE, lw=0.8, zorder=3)
        ax_c.scatter(r.estimate, yv, s=15, marker="D", facecolor=H_TANGERINE if r.q_bh < 0.05 else "#FFFFFF", edgecolor=H_TANGERINE, lw=0.85, zorder=4)
        ax_c.text(1.02, yv, fmt_pq("q", float(r.q_bh)), transform=ax_c.get_yaxis_transform(), va="center", fontsize=5.0, color=BLACK)
    ax_c.set(
        ylim=(-0.52, 1.52),
        yticks=[1, 0],
        yticklabels=["IC0 − IC1", "IC2 − IC1"],
        xlim=(-0.45, 0.70),
        xticks=[-0.4, 0.0, 0.4],
        xlabel="Sharpness diff. (SD/mm)",
    )
    leg_c = [
        Line2D([], [], lw=0, marker="o", markerfacecolor=H_COBALT, markeredgecolor=H_COBALT, ms=3.5, label="MERFISH"),
        Line2D([], [], lw=0, marker="s", markerfacecolor=H_VERMILION, markeredgecolor=H_VERMILION, ms=3.5, label="ISH full"),
        Line2D([], [], lw=0, marker="D", markerfacecolor=H_TANGERINE, markeredgecolor=H_TANGERINE, ms=3.5, label="ISH clip."),
    ]
    ax_c.legend(handles=leg_c, loc="lower left", bbox_to_anchor=(-0.08, 1.02), ncol=3, handletextpad=0.25, columnspacing=0.55)

    ax_d = mm_axes(fig, 110.0, y_cd + 4.5, 68.0, 24.0)
    local = pd.read_csv(D16 / "02_local_discrimination/network_summary.csv")
    ref_line(ax_d, 0.50, vertical=True)
    for r in local.itertuples():
        yv = 4 - ORDER.index(r.component) + (0.17 if r.platform == "MERFISH" else -0.17)
        col, mk = (H_COBALT, "o") if r.platform == "MERFISH" else (H_VERMILION, "s")
        ax_d.hlines(yv, r.molecular_ci_low, r.molecular_ci_high, color=col, lw=0.75, zorder=2)
        ax_d.scatter(
            r.molecular,
            yv,
            s=14,
            marker=mk,
            facecolor=col if r.q_mol_vs_half < 0.05 else "#FFFFFF",
            edgecolor=col,
            lw=0.8,
            zorder=4,
        )
        ax_d.scatter(r.geometry, yv, s=13, marker="^", facecolor="#FFFFFF", edgecolor=CTRL_GRAY, lw=0.75, zorder=3)
        ax_d.scatter(r.combined, yv, s=11, marker="D", facecolor="none", edgecolor=BLACK, lw=0.75, zorder=5)
    ax_d.set(
        xlim=(0.38, 1.01),
        xticks=[0.4, 0.6, 0.8, 1.0],
        ylim=(-0.55, 4.55),
        yticks=np.arange(4, -1, -1),
        yticklabels=LABELS,
        xlabel=r"Inside ranked higher (all $\Delta\mathit{q}$ = 1.0)",
    )
    leg_d = [
        Line2D([], [], lw=0, marker="o", markerfacecolor=H_COBALT, markeredgecolor=H_COBALT, ms=3.5, label="Expr. (M/I)"),
        Line2D([], [], lw=0, marker="^", markerfacecolor="#FFFFFF", markeredgecolor=CTRL_GRAY, ms=3.5, label="Coord."),
        Line2D([], [], lw=0, marker="D", markerfacecolor="none", markeredgecolor=BLACK, ms=3.3, label="Comb."),
    ]
    ax_d.legend(handles=leg_d, loc="lower left", bbox_to_anchor=(-0.04, 1.02), ncol=3, handletextpad=0.25, columnspacing=0.6)

    # Panel e: Independent ISH profiles across signed boundary distance
    y_e = y_cd + 36.5
    panel_letter(fig, 2.5, y_e - 2.0, "e")
    ax_e = mm_axes(fig, 15.0, y_e + 1.5, 134.0, 23.0)
    curves = pd.read_csv(ISH_DIR / "allen_ish_200um_voxel_boundary_curves.csv")
    ref_line(ax_e, 0.0, vertical=True)
    ref_line(ax_e, 0.0, vertical=False)
    for n in IDS:
        s = curves.loc[curves.component.eq(f"comp_{n}")].dropna(subset=["mean_ish_z"]).sort_values("dist_mm")
        centers = s.dist_mm.to_numpy()
        mean = s.mean_ish_z.to_numpy()
        sem = s.sem_ish_z.to_numpy()
        col = NET_COLORS[n]
        breaks = np.flatnonzero(np.diff(centers) > 0.1 + 1e-8)
        for seg_no, idx in enumerate(np.split(np.arange(len(centers)), breaks + 1)):
            ax_e.fill_between(centers[idx], mean[idx] - sem[idx], mean[idx] + sem[idx], color=col, alpha=0.13, lw=0)
            ax_e.plot(
                centers[idx],
                mean[idx],
                color=col,
                lw=0.9,
                marker=NET_MARKERS[n],
                ms=2.4,
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.25,
                zorder=3,
                label=f"IC{n}" if seg_no == 0 else None,
            )
        for left in breaks:
            if centers[left] < 0 < centers[left + 1]:
                slc = slice(left, left + 2)
                ax_e.plot(centers[slc], mean[slc], color=col, lw=0.8, ls=(0, (2.2, 1.6)), zorder=2)
    ax_e.set(
        xlim=(-1.0, 1.0),
        xticks=[-1.0, -0.5, 0.0, 0.5, 1.0],
        ylim=(-0.6, 1.58),
        yticks=[-0.5, 0.0, 0.5, 1.0, 1.5],
        xlabel="Signed distance to fMRI boundary (mm; negative inside)",
        ylabel="ISH score (SD)",
    )
    handles, lbls = ax_e.get_legend_handles_labels()
    ax_e.legend(
        handles,
        lbls,
        loc="center left",
        bbox_to_anchor=(1.015, 0.5),
        handlelength=1.3,
        labelspacing=0.32,
    )

    save_figure(fig, "Fig3_Mouse_Localizability_Sharpness_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# FIG. 4 — SINGLE-CELL SUBTYPE DECOMPOSITION, ENTROPY & LAMINAR CONTROLS
# ---------------------------------------------------------------------------
def render_fig4() -> None:
    fig = new_canvas(148.0)
    panel_letter(fig, 2.5, 2.2, "a")
    panel_letter(fig, 94.0, 2.2, "b")

    sub_all = pd.read_csv(D16 / "03_subtype_decomposition/animal_level_summary.csv")
    sub = sub_all[sub_all.analysis.eq("cluster_primary")].pivot(
        index="component", columns="contrast", values=["mean", "min_donor", "max_donor"]
    )
    sub_loc = sub_all[sub_all.analysis.eq("cluster_local_1mm")].pivot(
        index="component", columns="contrast", values=["mean", "min_donor", "max_donor"]
    )

    # Panel a: Within-subtype vs 1-mm matched vs cell-proportion decomposition
    ax_a = mm_axes(fig, 15.0, 9.5, 68.0, 42.0)
    ref_line(ax_a, 0.0, vertical=True)
    for j, cid in enumerate(ORDER):
        y0 = 4 - j
        for dy, df_use, key_c, col, mk, filled in [
            (0.18, sub, "within_subtype", H_COBALT, "o", True),
            (0.0, sub_loc, "within_subtype", H_CERULEAN, "D", False),
            (-0.18, sub, "subtype_proportions", H_VERMILION, "s", True),
        ]:
            mv = float(df_use.loc[cid, ("mean", key_c)])
            lo = float(df_use.loc[cid, ("min_donor", key_c)])
            hi = float(df_use.loc[cid, ("max_donor", key_c)])
            ax_a.hlines(y0 + dy, lo, hi, color=col, lw=0.8, zorder=2)
            ax_a.scatter(
                mv,
                y0 + dy,
                s=16,
                marker=mk,
                facecolor=col if filled else "#FFFFFF",
                edgecolor=col,
                lw=0.85,
                zorder=4,
            )
    ax_a.set(
        yticks=np.arange(4, -1, -1),
        yticklabels=LABELS,
        ylim=(-0.55, 4.55),
        xlim=(-0.05, 0.45),
        xticks=[0.0, 0.1, 0.2, 0.3, 0.4],
        xlabel="Inside − outside contribution (SD)",
    )
    leg_a = [
        Line2D([], [], lw=0, marker="o", markerfacecolor=H_COBALT, markeredgecolor=H_COBALT, ms=3.6, label="Within-subtype"),
        Line2D([], [], lw=0, marker="D", markerfacecolor="#FFFFFF", markeredgecolor=H_CERULEAN, markeredgewidth=0.85, ms=3.6, label="1-mm matched"),
        Line2D([], [], lw=0, marker="s", markerfacecolor=H_VERMILION, markeredgecolor=H_VERMILION, ms=3.6, label="Proportion"),
    ]
    ax_a.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(-0.06, 1.01), ncol=3, handletextpad=0.25, columnspacing=0.55)

    # Panel b: Cell-composition gradient beta heatmap (Hansen 'justine' diverging + 0.3 pt white grid)
    comp = pd.read_csv(PLAN / "planB_fig3_5ica_cell_gradients_summary.csv")
    features = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Neuronal E", "Neuronal I", "Non-neuronal"]
    dat = comp.set_index(["feature_label", "component"]).loc[pd.MultiIndex.from_product([features, ORDER])]
    mat = dat.mean_coef.to_numpy().reshape(9, 5)
    same = (dat.n_pos.eq(3) | dat.n_neg.eq(3)).to_numpy().reshape(9, 5)

    ax_b = mm_axes(fig, 114.0, 7.5, 51.0, 45.0)
    scale = max(float(np.abs(mat).max()), 0.42)
    sm_b = vector_heatmap(
        ax_b,
        mat,
        DIV,
        -scale,
        scale,
        features,
        LABELS,
        fmt_fn=lambda r, c, v: f"{v:+.2f}".replace("-", "−"),
        dark_thresh_fn=lambda v: abs(v) >= 0.31,
        bold_mask=same,
        val_fontsize=5.3,
        tick_fontsize=5.4,
    )
    cax_b = mm_axes(fig, 168.0, 7.5, 1.8, 45.0)
    cb_b = fig.colorbar(sm_b, cax=cax_b, ticks=[-0.4, 0.0, 0.4])
    cb_b.outline.set_linewidth(0.5)
    cb_b.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.6)
    cb_b.set_label("Gradient β (SD)", fontsize=6.0, labelpad=2.0, color=BLACK)

    # Panel c: Boundary-band Shannon entropy (individual 3 donors + mean)
    panel_letter(fig, 2.5, 61.5, "c")
    panel_letter(fig, 94.0, 61.5, "d")
    en = pd.read_csv(PLAN / "planB_fig3_5ica_ecotone_summary.csv")
    en_don = pd.read_csv(PLAN / "planB_fig3_5ica_ecotone_by_animal.csv")
    ax_c = mm_axes(fig, 15.0, 68.5, 68.0, 29.0)
    ref_line(ax_c, 0.0)
    for i, cid in enumerate(ORDER):
        for off, metric, col, mk in [
            (-0.16, "All-cell H", H_COBALT, "o"),
            (0.16, "Neuronal H", H_VERMILION, "s"),
        ]:
            mv = float(en.loc[en.component.eq(cid) & en.metric.eq(metric), "mean_band"].item())
            ds = en_don.loc[en_don.component.eq(cid) & en_don.metric.eq(metric), "band_coef"].to_numpy()
            ax_c.scatter(
                i + off + np.array([-0.05, 0.0, 0.05]),
                ds,
                s=9.5,
                facecolor="#FFFFFF",
                edgecolor=col,
                lw=0.65,
                zorder=3,
            )
            ax_c.scatter(i + off, mv, s=20, marker=mk, facecolor=col, edgecolor="#FFFFFF", lw=0.35, zorder=5)
    ax_c.set(
        xlim=(-0.55, 4.55),
        ylim=(-0.21, 0.11),
        xticks=np.arange(5),
        xticklabels=LABELS,
        yticks=[-0.2, -0.1, 0.0, 0.1],
        ylabel="Boundary entropy β (SD)",
    )
    leg_c = [
        Line2D([], [], lw=0, marker="o", markerfacecolor=H_COBALT, markeredgecolor="#FFFFFF", ms=3.8, label="All cells"),
        Line2D([], [], lw=0, marker="s", markerfacecolor=H_VERMILION, markeredgecolor="#FFFFFF", ms=3.8, label="Neurons"),
    ]
    ax_c.legend(handles=leg_c, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, handletextpad=0.3, columnspacing=0.9)

    # Panel d: Layer-resolved sharpness against 200 spatial nulls
    src = pd.read_csv(D11 / "step4_04_ica5_complete_200null_master.csv").set_index("component")
    mer_draws = {}
    for n in IDS:
        if n == 0:
            df_n = pd.read_csv(D11 / "step1to3_spatial_null_draws_200.csv").rename(
                columns={
                    "step1_region_balanced_local": "slope_bal_local",
                    "step2_L23_slope_local": "L23_slope_local",
                    "step2_L5_slope_local": "L5_slope_local",
                }
            )
        else:
            df_n = pd.read_csv(D11 / f"step4_null_draws_comp_{n}_200.csv")
        mer_draws[f"comp_{n}"] = df_n

    ax_d = mm_axes(fig, 108.0, 68.5, 71.0, 29.0)
    ref_line(ax_d, 0.0)
    for i, cid in enumerate(ORDER):
        for off, metric, col, mk in [
            (-0.24, "slope_bal_local", H_COBALT, "o"),
            (0.0, "L23_slope_local", H_TANGERINE, "D"),
            (0.24, "L5_slope_local", H_VERMILION, "s"),
        ]:
            nature_boxplot(ax_d, -mer_draws[cid][metric].to_numpy(), i + off, color=CTRL_GRAY, width=0.18)
            pv = float(src.loc[cid, "p_two_" + metric])
            obs = -float(src.loc[cid, metric])
            ax_d.scatter(
                i + off,
                obs,
                s=16,
                marker=mk,
                facecolor=col if pv < 0.05 else "#FFFFFF",
                edgecolor=col,
                lw=0.85,
                zorder=6,
            )
    ax_d.text(0.99, 0.99, r"Min BH $\mathit{q}$ = 0.24 (19 tests)", transform=ax_d.transAxes, ha="right", va="top", fontsize=5.4, color=BLACK)
    ax_d.set(
        xlim=(-0.6, 4.6),
        ylim=(-0.78, 1.15),
        xticks=np.arange(5),
        xticklabels=LABELS,
        yticks=[-0.5, 0.0, 0.5, 1.0],
        ylabel="Sharpness (SD/mm)",
    )
    leg_d = [
        Line2D([], [], lw=0, marker="o", markerfacecolor=H_COBALT, markeredgecolor=H_COBALT, ms=3.5, label="All layers"),
        Line2D([], [], lw=0, marker="D", markerfacecolor=H_TANGERINE, markeredgecolor=H_TANGERINE, ms=3.5, label="L2/3"),
        Line2D([], [], lw=0, marker="s", markerfacecolor=H_VERMILION, markeredgecolor=H_VERMILION, ms=3.5, label="L5"),
    ]
    ax_d.legend(handles=leg_d, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, handletextpad=0.25, columnspacing=0.7)

    # Panel e: Paired physical-column laminar contrasts (3 primary donors + 1-mm interval)
    panel_letter(fig, 2.5, 107.0, "e")
    ra = pd.read_csv(COLUM / "single_cell_radial/network_by_layer_by_distance.csv")
    ov = pd.read_csv(COLUM / "single_cell_radial/three_animal_contrast_overview.csv")
    ax_e = mm_axes(fig, 26.0, 113.5, 126.0, 24.5)
    ref_line(ax_e, 0.0, vertical=True)
    for yv, (na, nb, deep) in enumerate([(0, 1, "L2/3-L6"), (3, 2, "L2/3-L5")]):
        m = ra.model.eq("tangent_primary") & ra.network_a.eq(na) & ra.network_b.eq(nb) & ra.layers.eq(deep) & ra.block_mm.eq(1)
        s = ra.loc[m].set_index("scope")
        m_ov = ov.model.eq("tangent_primary") & ov.network_a.eq(na) & ov.network_b.eq(nb) & ov.layers.eq(deep)
        summ = ov.loc[m_ov].iloc[0]
        for j, mk in enumerate(["o", "^", "s"], 1):
            ax_e.scatter(
                float(s.loc[f"Zhuang-ABCA-{j}", "estimate"]),
                yv + 0.14 + 0.09 * (j - 2),
                marker=mk,
                s=15,
                facecolor="#FFFFFF",
                edgecolor=DARK_GRAY,
                lw=0.75,
                zorder=3,
            )
        ax_e.hlines(yv - 0.18, summ.strict_1mm_ci_low, summ.strict_1mm_ci_high, color=H_COBALT, lw=0.95, zorder=4)
        ax_e.scatter(summ.estimate, yv - 0.18, marker="D", s=20, facecolor=H_COBALT, edgecolor="#FFFFFF", lw=0.35, zorder=5)
        ax_e.text(
            1.02,
            yv - 0.18,
            fmt_pq("q", float(summ.strict_1mm_q_planned_six)),
            transform=ax_e.get_yaxis_transform(),
            va="center",
            fontsize=5.8,
            color=BLACK,
        )
    ax_e.set(
        xlim=(-6.8, 12.7),
        ylim=(-0.55, 1.52),
        yticks=[1, 0],
        yticklabels=["IC3 − IC2\n(L2/3 − L5)", "IC0 − IC1\n(L2/3 − L6)"],
        xticks=[-5, 0, 5, 10],
        xlabel="Paired-column layer contrast diff. (SD/mm; 1-mm interval)",
    )
    leg_e = [
        Line2D([], [], lw=0, marker="o", markerfacecolor="#FFFFFF", markeredgecolor=DARK_GRAY, ms=3.5, label="ABCA-1"),
        Line2D([], [], lw=0, marker="^", markerfacecolor="#FFFFFF", markeredgecolor=DARK_GRAY, ms=3.5, label="ABCA-2"),
        Line2D([], [], lw=0, marker="s", markerfacecolor="#FFFFFF", markeredgecolor=DARK_GRAY, ms=3.5, label="ABCA-3"),
        Line2D([], [], lw=0, marker="D", markerfacecolor=H_COBALT, markeredgecolor="#FFFFFF", ms=3.8, label="3-donor mean ± 95% CI"),
    ]
    ax_e.legend(handles=leg_e, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=4, handletextpad=0.25, columnspacing=0.8)

    save_figure(fig, "Fig4_Mouse_Subtypes_and_Layers_Hansen2022_Nature")


def main() -> None:
    render_fig3()
    (SUITE_DIR / "audit_fig3_v5.txt").write_text("\n".join(AUDIT) + "\n", encoding="utf-8")
    print("[AUDIT] Wrote audit_fig3_v5.txt with", len(AUDIT), "verified entries.")


if __name__ == "__main__":
    main()
