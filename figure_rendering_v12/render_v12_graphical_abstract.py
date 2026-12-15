"""v12 Unified Nature-Style Minimalist Graphical Abstract (183 mm x 92 mm).

Visually unified 1:1 with Main Figs. 1-6 (render_v12_main_figs1to6.py):
  - Exact 183.0 mm Nature Communications full-width canvas, pure white background, zero pastel
    bubble fills, lowercase bold panel letters (a, b, c), hairline black/gray editorial rules,
    and razor-sharp architectural cards with crisp Hansen/Nature left accent bars:
      * H_COBALT    (#2C5AA0): expression / reproducible macroscale transfer
      * H_TANGERINE (#F39B38): spatial geometry baseline / geometry-dominated boundaries
      * H_VERMILION (#E64B35): joint model / individual shifts
      * CTRL/BLACK  (#555555 / #000000): strict spatial validation & Fig. 1a-style thin arrows
  - Embeds REAL 3D PyVista mouse CCFv3 and human fsaverage5 brain renders (zero AI artwork,
    zero busy bar charts).
  - Pure-black editable Arial vector typography (pdf.fonttype=42, svg.fonttype='none', >= 5.2 pt).
  - Exports PNG (350 DPI), PDF (vector), SVG (editable vector), and TIFF (350 DPI LZW)
    to global_nature_hansen2022_suite_v12/natcomms_submission_package/.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve()
for p in (
    Path(__file__).resolve().parent.parent / "lib_render_helpers",
    ROOT,
    ROOT / "global_nature_hansen2022_suite_v12",
    ROOT / "global_nature_hansen2022_suite_v11",
    ROOT / "global_nature_hansen2022_suite_v10",
    ROOT / "global_nature_hansen2022_suite_v8",
    ROOT / "global_nature_hansen2022_suite_v6",
    ROOT / "global_nature_hansen2022_suite_v4",
    ROOT / "cross_species_hansen2022_compact_v3",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import render_fig1_planA_preview as p1a  # noqa: E402

for fname in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    fp = Path("C:/Windows/Fonts") / fname
    if fp.exists():
        fm.fontManager.addfont(str(fp))

# Exact v12 Main Figure palette (from render_v12_main_figs1to6.py)
BLACK = "#000000"
CTRL = "#555555"
HAIR_GRAY = "#C8C8C8"
BOX_EDGE = "#BDBDBD"
SOFT_FILL = "#F7F8FA"
H_COBALT = "#2C5AA0"
H_CERULEAN = "#3C8DAD"
H_TANGERINE = "#F39B38"
H_VERMILION = "#E64B35"

FS_TITLE = 7.0   # Strictly 2 font sizes across the entire figure (Arial Bold)
FS_BODY = 5.6    # Strictly 2 font sizes across the entire figure (Arial Regular)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "text.color": BLACK,
})

W_MM = 183.0
H_MM = 92.0
MM_TO_IN = 1.0 / 25.4


def mm_ax(fig: plt.Figure, x_mm: float, y_top_mm: float, w_mm: float, h_mm: float) -> plt.Axes:
    return fig.add_axes([x_mm / W_MM, (H_MM - y_top_mm - h_mm) / H_MM, w_mm / W_MM, h_mm / H_MM])


def add_accent_card(
    ax: plt.Axes,
    x: float,
    y_top: float,
    w: float,
    h: float,
    accent: str | None = None,
    fc: str = "#FFFFFF",
    ec: str = BOX_EDGE,
    lw: float = 0.55,
    accent_w: float = 1.4,
    zorder: int = 2,
) -> None:
    ax.add_patch(
        Rectangle((x, y_top), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    )
    if accent is not None:
        ax.add_patch(
            Rectangle((x, y_top), accent_w, h, facecolor=accent, edgecolor="none", zorder=zorder + 1)
        )


def add_top_accent_card(
    ax: plt.Axes,
    x: float,
    y_top: float,
    w: float,
    h: float,
    accent: str,
    fc: str = "#FFFFFF",
    ec: str = BOX_EDGE,
    lw: float = 0.55,
    accent_h: float = 1.2,
    zorder: int = 2,
) -> None:
    ax.add_patch(
        Rectangle((x, y_top), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    )
    ax.add_patch(
        Rectangle((x, y_top), w, accent_h, facecolor=accent, edgecolor="none", zorder=zorder + 1)
    )


def place_img(
    fig: plt.Figure,
    img: np.ndarray,
    x_mm: float,
    y_top_mm: float,
    w_mm: float,
    h_mm: float,
    zorder: int = 5,
) -> plt.Axes:
    ih, iw = img.shape[:2]
    asp = iw / max(ih, 1)
    if w_mm / h_mm > asp:
        use_h = h_mm
        use_w = h_mm * asp
    else:
        use_w = w_mm
        use_h = w_mm / asp
    ax = mm_ax(fig, x_mm + 0.5 * (w_mm - use_w), y_top_mm + 0.5 * (h_mm - use_h), use_w, use_h)
    ax.imshow(img, interpolation="lanczos")
    ax.axis("off")
    ax.set_zorder(zorder)
    return ax


def trim_white(img: np.ndarray, thresh: int = 250, pad: int = 4) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[2] == 4:
        mask = (arr[:, :, 3] > 10) & (np.min(arr[:, :, :3], axis=2) < thresh)
    else:
        mask = np.min(arr[:, :, :3], axis=2) < thresh
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return arr
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(arr.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(arr.shape[1], int(xs.max()) + pad + 1)
    return arr[y0:y1, x0:x1]


def main() -> None:
    # Load REAL PyVista 3D renders from existing v12 pipeline (zero AI artwork)
    ms_macro, _, _ = p1a.build_3d_mouse_assets()
    hu_macro, hu_pairs, hu_shift = p1a.build_3d_human_assets()

    ms_macro_t = trim_white(ms_macro)
    hu_macro_t = trim_white(hu_macro)
    hu_pairs_t = trim_white(hu_pairs)
    hu_shift_t = trim_white(hu_shift)

    fig = plt.figure(figsize=(W_MM * MM_TO_IN, H_MM * MM_TO_IN), dpi=350, facecolor="white")
    bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg.set_xlim(0.0, W_MM)
    bg.set_ylim(H_MM, 0.0)
    bg.axis("off")
    bg.set_zorder(1)

    # Editorial header row (exact Fig. 1a hairline rule + lowercase bold panel letters)
    bg.plot([3.0, 180.0], [11.2, 11.2], color=BLACK, lw=0.5, solid_capstyle="butt", zorder=3)
    for xv in (59.5, 121.0):
        bg.plot([xv, xv], [11.2, 88.8], color=HAIR_GRAY, lw=0.5, solid_capstyle="butt", zorder=2)

    # Column headers + Fig. 1a-style thin crisp forward arrows
    headers = [
        (3.2, 31.0, "a", "Cross-species atlases", "Multimodal expression & fMRI"),
        (62.2, 90.2, "b", "Geometry-controlled test", "Incremental gain beyond position"),
        (123.7, 151.8, "c", "Scale-dependent findings", "From macroscale to individuals"),
    ]
    for lx, cx, let, ttl, sub in headers:
        bg.text(lx, 4.4, let, fontsize=FS_TITLE, fontweight="bold", ha="left", va="center")
        bg.text(cx, 4.4, ttl, fontsize=FS_TITLE, fontweight="bold", ha="center", va="center")
        bg.text(cx, 8.2, sub, fontsize=FS_BODY, ha="center", va="center")

    for xa, xb in [(49.5, 58.2), (111.5, 120.0)]:
        bg.annotate(
            "",
            xy=(xb, 4.4),
            xytext=(xa, 4.4),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.16,head_length=0.34",
                color=BLACK,
                lw=0.55,
                shrinkA=0.0,
                shrinkB=0.0,
            ),
            zorder=10,
        )

    # =========================================================================
    # PANEL a: Cross-species atlases (x = 4..56.5 mm, clean white Fig. 1a aesthetic)
    # =========================================================================
    # Mouse block
    add_accent_card(bg, 4.0, 15.0, 52.0, 34.5, accent=H_COBALT, fc="#FFFFFF", ec=BOX_EDGE, lw=0.5)
    bg.text(30.7, 18.6, "Mouse (CCFv3)", fontsize=FS_TITLE, fontweight="bold", ha="center", va="center")
    place_img(fig, ms_macro_t, 8.5, 21.0, 44.0, 21.4, zorder=5)
    bg.text(30.7, 45.8, "MERFISH · Allen ISH · Awake fMRI", fontsize=FS_BODY, ha="center", va="center")

    # Human block
    add_accent_card(bg, 4.0, 53.0, 52.0, 34.5, accent=H_CERULEAN, fc="#FFFFFF", ec=BOX_EDGE, lw=0.5)
    bg.text(30.7, 56.6, "Human (Cortex)", fontsize=FS_TITLE, fontweight="bold", ha="center", va="center")
    place_img(fig, hu_macro_t, 8.5, 59.0, 44.0, 21.4, zorder=5)
    bg.text(30.7, 83.8, "AHBA · BrainSpan · MSC fMRI", fontsize=FS_BODY, ha="center", va="center")

    # =========================================================================
    # PANEL b: Geometry-controlled test (x = 63..117.5 mm, crisp architectural blocks)
    # =========================================================================
    # Top side-by-side input branches with v12 top-accent rules
    add_top_accent_card(bg, 63.0, 15.0, 25.8, 21.0, accent=H_COBALT, fc="#FFFFFF", ec=BOX_EDGE, lw=0.5)
    bg.text(75.9, 22.0, "Static gene\nexpression", fontsize=FS_TITLE, fontweight="bold", ha="center", va="center", linespacing=1.18)
    bg.text(75.9, 31.8, "Ridge / ZOOM PLS", fontsize=FS_BODY, ha="center", va="center")

    add_top_accent_card(bg, 91.7, 15.0, 25.8, 21.0, accent=H_TANGERINE, fc="#FFFFFF", ec=BOX_EDGE, lw=0.5)
    bg.text(104.6, 22.0, "Spatial geometry\nbaseline", fontsize=FS_TITLE, fontweight="bold", ha="center", va="center", linespacing=1.18)
    bg.text(104.6, 31.8, "PolyRBF + depth", fontsize=FS_BODY, ha="center", va="center")

    # Clean orthogonal convergence into '+' node at (90.25, 43.2)
    bg.plot([75.9, 75.9, 87.9], [36.0, 43.2, 43.2], color=BLACK, lw=0.65, zorder=6)
    bg.plot([104.6, 104.6, 92.6], [36.0, 43.2, 43.2], color=BLACK, lw=0.65, zorder=6)
    bg.add_patch(FancyArrowPatch((84.2, 43.2), (87.9, 43.2), arrowstyle="-|>,head_width=1.4,head_length=2.0", color=BLACK, lw=0.65, zorder=7))
    bg.add_patch(FancyArrowPatch((96.3, 43.2), (92.6, 43.2), arrowstyle="-|>,head_width=1.4,head_length=2.0", color=BLACK, lw=0.65, zorder=7))

    bg.add_patch(Circle((90.25, 43.2), radius=2.2, facecolor="#FFFFFF", edgecolor=BLACK, lw=0.65, zorder=8))
    bg.text(90.25, 43.3, "+", fontsize=FS_TITLE, fontweight="bold", ha="center", va="center", zorder=9)
    bg.add_patch(FancyArrowPatch((90.25, 45.4), (90.25, 51.0), arrowstyle="-|>,head_width=1.6,head_length=2.3", color=BLACK, lw=0.65, zorder=7))

    # Joint model card
    add_accent_card(bg, 63.0, 51.2, 54.5, 16.0, accent=H_VERMILION, fc="#FFFFFF", ec=BOX_EDGE, lw=0.5)
    bg.text(90.9, 56.6, "Joint model (geometry + expression)", fontsize=FS_TITLE, fontweight="bold", ha="center", va="center")
    bg.text(90.9, 62.5, "Direct out-of-sample incremental test", fontsize=FS_BODY, ha="center", va="center")

    # Validation footer block (whisper-neutral gray fill matching v12 subtle table headers)
    add_accent_card(bg, 63.0, 72.0, 54.5, 15.5, accent=CTRL, fc=SOFT_FILL, ec=BOX_EDGE, lw=0.5)
    bg.text(90.9, 77.2, "Strict spatial validation", fontsize=FS_TITLE, fontweight="bold", ha="center", va="center")
    bg.text(90.9, 82.9, "Refit nulls · LRDO / R3 · Injection floor", fontsize=FS_BODY, ha="center", va="center")

    # =========================================================================
    # PANEL c: Scale-dependent findings (x = 124.5..179.5 mm, 3 crisp cards)
    # =========================================================================
    cards = [
        (
            15.0,
            H_COBALT,
            ms_macro_t,
            "Macroscale regions",
            "Reproducible across donors",
            "Mouse DMN · Human SomMot",
        ),
        (
            40.2,
            H_TANGERINE,
            hu_pairs_t,
            "Local boundaries",
            "Little gain over geometry",
            "Spatial baseline dominates",
        ),
        (
            65.4,
            H_VERMILION,
            hu_shift_t,
            "Individual shifts",
            "No gain over group prior",
            "Calibrated by injection floor",
        ),
    ]

    for y0, acc, img_arr, ttl, sub1, sub2 in cards:
        add_accent_card(bg, 124.5, y0, 55.0, 22.1, accent=acc, fc="#FFFFFF", ec=BOX_EDGE, lw=0.5)
        place_img(fig, img_arr, 127.0, y0 + 1.8, 19.5, 18.5, zorder=5)
        bg.text(148.5, y0 + 5.8, ttl, fontsize=FS_TITLE, fontweight="bold", ha="left", va="center")
        bg.text(148.5, y0 + 11.4, sub1, fontsize=FS_BODY, ha="left", va="center")
        bg.plot([148.5, 177.0], [y0 + 14.3, y0 + 14.3], color=HAIR_GRAY, lw=0.45, zorder=3)
        bg.text(148.5, y0 + 17.6, sub2, fontsize=FS_BODY, ha="left", va="center")

    # Enforce pure black Arial & STRICTLY <= 2 font sizes across the entire figure
    seen_sizes: set[float] = set()
    for txt in fig.findobj(mpl.text.Text):
        s = txt.get_text().strip()
        if not s or not txt.get_visible():
            continue
        txt.set_color(BLACK)
        txt.set_fontfamily("Arial")
        fs = round(float(txt.get_fontsize()), 2)
        seen_sizes.add(fs)
    sorted_sizes = sorted(seen_sizes)
    assert len(sorted_sizes) <= 2, f"Expected <= 2 font sizes, got {sorted_sizes}"
    assert sorted_sizes[0] >= 5.0, f"Font below 5.0 pt: {sorted_sizes}"

    out_dir = ROOT / "global_nature_hansen2022_suite_v12" / "natcomms_submission_package"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "Graphical_Abstract_NatureComms_v12"
    fig.savefig(f"{stem}.png", dpi=350, facecolor="white")
    fig.savefig(f"{stem}.pdf", dpi=350, facecolor="white")
    fig.savefig(f"{stem}.svg", dpi=350, facecolor="white")
    Image.open(f"{stem}.png").convert("RGB").save(f"{stem}.tif", compression="tiff_lzw", dpi=(350, 350))
    plt.close(fig)
    print(f"[UNIFIED V12 GA OK] {stem}.{{png,pdf,svg,tif}} (Arial-only, exact sizes={sorted_sizes} pt)", flush=True)


if __name__ == "__main__":
    main()
