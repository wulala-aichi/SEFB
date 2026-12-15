"""Render & Harmonize Mouse Supplementary Figures (Fig. S1–Fig. S8) into the
Global Nature 183-mm + Official Hansen et al. (Nature Neuroscience 2022) 'justine' Suite.

- Fig. S3 is rendered 100% natively in matplotlib from frozen 200-µm voxel tables + dorsal maps.
- Fig. S1, S2, S4, S5, S6, S7, S8 are harmonized from editable vector SVGs:
    * Exact 183.0 mm double-column width
    * Zero panel subtitles & zero in-figure footnotes (moved to figure legends)
    * Lowercase bold 8 pt panel letters
    * Pure #000000 black text everywhere (except white inside dark heatmap cells)
    * True italic mouse gene names (e.g., Cartpt, Lamp5, Ptk2b) per Nature spec
    * Vector strokes/fills & embedded heatmap/brain-map rasters mapped to exact Hansen 'justine'
    * Exported to editable SVG + PDF + 600 dpi PNG + 600 dpi LZW RGB TIFF
"""
from __future__ import annotations
import os

import base64
import io
from pathlib import Path
import re
import subprocess

import lxml.etree as ET
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
from skimage.measure import find_contours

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
    "axes.labelpad": 2.2,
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
H_COBALT = "#3855A5"
H_CERULEAN = "#4387D1"
H_SKY = "#51B8FC"
H_TANGERINE = "#FC9B29"
H_VERMILION = "#EA4726"
H_CRIMSON = "#B51212"
CTRL_GRAY = "#6B6B6B"
LIGHT_GRAY = "#A6A6A6"
MISSING_GRAY = "#E6E6E6"
REF_GRAY = "#B3B3B3"

DIV = LinearSegmentedColormap.from_list(
    "justine",
    ["#3855A5", "#4387D1", "#51B8FC", "#A9DCFE", "#FFFEFC", "#FFD9A3", "#FC9B29", "#EA4726", "#B51212"],
)
HEAT_HANSEN = LinearSegmentedColormap.from_list(
    "hansen_warm",
    ["#FFFEFC", "#FFF1DC", "#FFD9A3", "#FC9B29", "#EA4726", "#B51212"],
)

ROOT = Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve()
PUB = ROOT / "dmn_next_priority_analyses_outputs/P0_publication"
D15 = PUB / "15_route1_5ica_ish_and_sc_validation"
D17 = PUB / "17_dmn_localizability_boundary_sharpness"
RSCRIPT = Path(os.environ.get("RSCRIPT_EXE", "Rscript"))

SUITE_DIR = Path(__file__).resolve().parent
SUPP_OUT = SUITE_DIR / "supplementary_figures"
SUPP_OUT.mkdir(parents=True, exist_ok=True)

IDS = [1, 2, 3, 4, 0]
ORDER = [f"comp_{n}" for n in IDS]
LABELS = [f"IC{n}" for n in IDS]
NET_COLORS = {1: H_COBALT, 2: H_VERMILION, 3: H_TANGERINE, 4: H_CERULEAN, 0: CTRL_GRAY}
W_MM = 183.0


# ---------------------------------------------------------------------------
# 1. NATIVE MATPLOTLIB RENDERER FOR FIG. S3 (PARCELLATION-FREE 200-µm VOXELS)
# ---------------------------------------------------------------------------
def mm_axes(fig: plt.Figure, left: float, top: float, w: float, h: float) -> plt.Axes:
    H = fig.get_size_inches()[1] * 25.4
    return fig.add_axes([left / W_MM, 1.0 - (top + h) / H, w / W_MM, h / H])


def panel_letter(fig: plt.Figure, left: float, top: float, letter: str) -> None:
    H = fig.get_size_inches()[1] * 25.4
    fig.text(left / W_MM, 1.0 - top / H, letter, ha="left", va="top", fontsize=8.0, fontweight="bold", color=BLACK)


def draw_dorsal_map(ax: plt.Axes, image: np.ndarray, atlas, component: str, cmap, vmin: float, vmax: float) -> None:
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
    bg[mask] = cmap(Normalize(vmin, vmax, clip=True)(field[mask]))[:, :3]
    ax.imshow(bg[roi], interpolation="bilinear", origin="upper")
    cropped = cortex[roi]
    border = (atlas["mask_" + component][roi] > 0.15) & cropped
    for line in find_contours(cropped.astype(float), 0.5):
        ax.plot(line[:, 1], line[:, 0], color=CTRL_GRAY, lw=0.45)
    for line in find_contours(gaussian_filter(border.astype(float), 1.1), 0.45):
        ax.plot(line[:, 1], line[:, 0], color=BLACK, lw=0.65, dashes=[2.4, 1.6])
    ax.axis("off")


def render_figs3_native() -> None:
    vdir = D15 / "voxel200_parcellation_free"
    icc = pd.read_csv(vdir / "voxel200_5ica_3donor_icc.csv").set_index("component").loc[ORDER]
    grad = pd.read_csv(vdir / "voxel200_5ica_3d_gradient_enrichment.csv").set_index("component").loc[ORDER]
    prof = pd.read_csv(vdir / "voxel200_5ica_laminar_distance_profiles.csv")
    loao = pd.read_csv(vdir / "voxel200_5ica_loao_auc.csv")

    fig = plt.figure(figsize=(W_MM / 25.4, 152.0 / 25.4), facecolor="white")
    H = 152.0
    panel_letter(fig, 2.5, 2.2, "a")
    panel_letter(fig, 2.5, 29.0, "b")

    with np.load(vdir / "voxel200_dorsal_maps.npz") as atlas:
        for j, cid in enumerate(ORDER):
            x0 = 18.0 + j * 28.0  # 25.0 mm map + 3.0 mm exact spacing
            ax_a = mm_axes(fig, x0, 5.5, 25.0, 19.5)
            draw_dorsal_map(ax_a, atlas["field_" + cid], atlas, cid, DIV, -1.5, 1.5)
            ax_a.set_title(LABELS[j], fontsize=6.0, color=BLACK, pad=1.2)

            ax_b = mm_axes(fig, x0, 31.0, 25.0, 19.5)
            draw_dorsal_map(ax_b, atlas["grad_" + cid], atlas, cid, HEAT_HANSEN, 0.25, 1.75)

    fig.text(15.5 / W_MM, 1.0 - 15.2 / H, "200-µm field", ha="right", va="center", fontsize=6.0, color=BLACK)
    fig.text(15.5 / W_MM, 1.0 - 40.8 / H, r"$\|\nabla_{\mathrm{tang}} s\|$", ha="right", va="center", fontsize=6.0, color=BLACK)

    cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-1.5, 1.5), cmap=DIV), cax=mm_axes(fig, 160.5, 6.5, 1.8, 17.5), ticks=[-1.5, 0.0, 1.5])
    cb1.outline.set_linewidth(0.5)
    cb1.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.5)
    cb1.set_label("LOAO (SD)", fontsize=5.8, labelpad=1.8)

    cb2 = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0.25, 1.75), cmap=HEAT_HANSEN), cax=mm_axes(fig, 160.5, 32.0, 1.8, 17.5), ticks=[0.3, 1.0, 1.7])
    cb2.outline.set_linewidth(0.5)
    cb2.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.5)
    cb2.set_label("Grad. (SD/mm)", fontsize=5.8, labelpad=1.8)

    # Panel c: Layer-resolved 3D signed-distance profiles for IC2, IC3, IC0
    panel_letter(fig, 2.5, 55.5, "c")
    layer_styles = [("L2/3", H_TANGERINE, "-"), ("L5", H_VERMILION, "-"), ("L6", H_COBALT, (0, (3, 2)))]
    for idx_p, (cid, net_title) in enumerate([("comp_2", "IC2 (MO)"), ("comp_3", "IC3 (VIS)"), ("comp_0", "IC0 (DMN)")]):
        ax_c = mm_axes(fig, 15.0 + idx_p * 56.5, 60.5, 49.5, 32.0)
        ax_c.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
        ax_c.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
        sub = prof[prof.component == cid]
        for lay, col, ls in layer_styles:
            sl = sub[sub.layer == lay].sort_values("dist_mm")
            if len(sl):
                xv = sl.dist_mm.to_numpy()
                yv = sl.mean_score.to_numpy()
                sv = sl.sem_score.fillna(0).to_numpy()
                ax_c.fill_between(xv, yv - sv, yv + sv, color=col, alpha=0.14, lw=0)
                ax_c.plot(xv, yv, color=col, lw=0.9, ls=ls, label=lay if idx_p == 0 else None)
        ax_c.set_title(net_title, fontsize=6.0, color=BLACK, pad=2.0)
        ax_c.set(xlim=(-1.0, 1.0), ylim=(-0.85, 1.95), xticks=[-1.0, -0.5, 0.0, 0.5, 1.0], yticks=[-0.5, 0.0, 0.5, 1.0, 1.5])
        ax_c.set_xlabel("3D distance to boundary (mm)")
        if idx_p == 0:
            ax_c.set_ylabel("200-µm LOAO (SD)")
            ax_c.legend(loc="upper right", handlelength=1.2, labelspacing=0.25)

    # Panels d, e, f bottom row
    panel_letter(fig, 2.5, 102.5, "d")
    panel_letter(fig, 64.5, 102.5, "e")
    panel_letter(fig, 126.5, 102.5, "f")
    x = np.arange(5)

    ax_d = mm_axes(fig, 15.0, 108.5, 46.0, 33.5)
    ax_d.bar(x - 0.17, icc["voxel_icc_3donor"], width=0.30, color=H_COBALT, edgecolor=BLACK, lw=0.35, label="ICC(3,1)")
    ax_d.bar(x + 0.17, icc["median_pairwise_rho"], width=0.30, color=H_TANGERINE, edgecolor=BLACK, lw=0.35, label="Median ρ")
    ax_d.set(xticks=x, xticklabels=LABELS, xlim=(-0.55, 4.55), ylim=(0.0, 0.65), yticks=[0.0, 0.2, 0.4, 0.6], ylabel="200-µm voxel consistency")
    ax_d.legend(loc="lower left", bbox_to_anchor=(-0.04, 1.01), ncol=2, handlelength=0.9, handletextpad=0.25, columnspacing=0.55)

    ax_e = mm_axes(fig, 76.5, 108.5, 46.0, 33.5)
    for i, cid in enumerate(ORDER):
        sub_l = loao[loao.component == cid]
        m_mol = float(sub_l["mol_only_roc_auc"].mean())
        m_crd = float(sub_l["coord_roc_auc"].mean())
        m_cmb = float(sub_l["comb_roc_auc"].mean())
        for _, r in sub_l.iterrows():
            ax_e.plot([i - 0.14, i + 0.14], [r.coord_roc_auc, r.comb_roc_auc], color=REF_GRAY, lw=0.45, zorder=1)
            ax_e.scatter(i - 0.14, r.coord_roc_auc, s=7, facecolor="#FFFFFF", edgecolor=CTRL_GRAY, lw=0.5, zorder=2)
            ax_e.scatter(i + 0.14, r.comb_roc_auc, s=7, facecolor=H_COBALT, edgecolor="#FFFFFF", lw=0.25, zorder=3)
        ax_e.scatter(i - 0.14, m_crd, s=16, marker="o", facecolor=LIGHT_GRAY, edgecolor=BLACK, lw=0.45, zorder=4, label="Coord." if i == 0 else None)
        ax_e.scatter(i + 0.14, m_cmb, s=16, marker="o", facecolor=H_COBALT, edgecolor=BLACK, lw=0.45, zorder=4, label="+ Expr." if i == 0 else None)
        ax_e.scatter(i, m_mol, s=18, marker="D", facecolor=H_TANGERINE, edgecolor=BLACK, lw=0.45, zorder=5, label="Expr. only" if i == 0 else None)
        ax_e.text(i, max(float(sub_l["comb_roc_auc"].max()), m_cmb) + 0.015, f"{m_cmb - m_crd:+.2f}".replace("-", "−"), ha="center", va="bottom", fontsize=5.1, color=BLACK)
    ax_e.set(xticks=x, xticklabels=LABELS, xlim=(-0.55, 4.55), ylim=(0.66, 0.99), yticks=[0.7, 0.8, 0.9, 1.0], ylabel="Voxel LOAO ROC-AUC")
    ax_e.legend(loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=3, handletextpad=0.2, columnspacing=0.4)

    ax_f = mm_axes(fig, 137.0, 108.5, 42.0, 33.5)
    ax_f.axhline(1.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    ratios = grad["boundary_to_nonboundary_ratio"].to_numpy()
    cols_f = [NET_COLORS[n] if ratios[j] > 1.05 else LIGHT_GRAY for j, n in enumerate(IDS)]
    ax_f.bar(x, ratios, width=0.52, color=cols_f, edgecolor=BLACK, lw=0.35, zorder=2)
    for j, rv in enumerate(ratios):
        ax_f.text(j, float(rv) + 0.025, f"{rv:.2f}×", ha="center", va="bottom", fontsize=5.3, color=BLACK)
    ax_f.set(xticks=x, xticklabels=LABELS, xlim=(-0.55, 4.55), ylim=(0.60, 1.62), yticks=[0.6, 0.8, 1.0, 1.2, 1.4, 1.6], ylabel=r"Boundary / interior $\|\nabla s\|$")

    stem = "FigS3_Mouse_Voxel200_ParcellationFree_Hansen2022_Nature"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(SUPP_OUT / f"{stem}.{ext}", dpi=600, facecolor="white")
    with Image.open(SUPP_OUT / f"{stem}.png") as im:
        im.convert("RGB").save(SUPP_OUT / f"{stem}.tif", dpi=(600, 600), compression="tiff_lzw")
    plt.close(fig)
    print(f"[SAVED NATIVE] {SUPP_OUT / stem}")


# ---------------------------------------------------------------------------
# 2. VECTOR SVG + EMBEDDED RASTER HARMONIZER FOR FIG. S1, S2, S4, S5, S6, S7, S8
# ---------------------------------------------------------------------------
HEX_MAP = {
    "#2b5c8f": H_COBALT,
    "#366e91": H_COBALT,
    "#246481": H_COBALT,
    "#1f5a8a": H_COBALT,
    "#2166ac": H_COBALT,
    "#2b6cb0": H_COBALT,
    "#4e89b8": H_CERULEAN,
    "#4e86b2": H_CERULEAN,
    "#5997b3": H_CERULEAN,
    "#6ca1cc": H_CERULEAN,
    "#5b9bd5": H_CERULEAN,
    "#387591": H_CERULEAN,
    "#9ec4e2": H_SKY,
    "#8ecae6": H_SKY,
    "#a2bbc8": H_SKY,
    "#c7512c": H_VERMILION,
    "#b25936": H_VERMILION,
    "#ad522d": H_VERMILION,
    "#ae522e": H_VERMILION,
    "#9a3c23": H_CRIMSON,
    "#b2182b": H_CRIMSON,
    "#b4613f": H_VERMILION,
    "#d55e00": H_VERMILION,
    "#e39744": H_TANGERINE,
    "#dda55e": H_TANGERINE,
    "#df925d": H_TANGERINE,
    "#e9a55c": H_TANGERINE,
    "#d78547": H_TANGERINE,
    "#d69b59": H_TANGERINE,
    "#e69f00": H_TANGERINE,
    "#a77a29": H_TANGERINE,
    "#f4c98e": "#FFD9A3",
    "#f0ca8c": "#FFD9A3",
    "#222a32": BLACK,
    "#23343c": BLACK,
    "#243844": BLACK,
    "#181d21": BLACK,
    "#222222": BLACK,
    "#333333": BLACK,
    "#5b6873": CTRL_GRAY,
    "#6a7682": CTRL_GRAY,
    "#647780": CTRL_GRAY,
    "#717984": CTRL_GRAY,
    "#777777": CTRL_GRAY,
}

REMOVE_TEXTS = {
    "Whole-brain gene effects",
    "Unique anchor genes",
    "Cross-domain concordance",
    "Bar stars show fixed-prediction nominal P.",
    "Gain over atlas geometry",
    "Fusion weights selected within training folds",
    "Cells show counts of evaluated outer folds; shading shows row fractions.",
    "Coordinate-adjusted 3D slopes",
    "Network hierarchy and sharpness",
    "Layer-resolved sharpness",
    "Area-by-hemisphere retention",
    "Depth-only synthetic score at the IC3 boundary",
    "ABCA-1, L2/3−L5. Both scores depend on cortical depth alone.",
    "ABCA-1, L2/3-L5. Both scores depend on cortical depth alone.",
    "At 0 μm, the original span criterion retained 22 shared columns (137 cells).",
    "At 0 µm, the original span criterion retained 22 shared columns (137 cells).",
    "Observed scores on matched columns",
    "Nonlinear depth-only control",
}

GENE_REGEX = re.compile(
    r"^(Cartpt|Sncg|Glra1|Slc17a6|Nptx2|Crh|Slc17a8|Galr1|Lhx5|Dbh|A2m|Kcns3|Robo3|"
    r"Adra2a|Chrna2|Lhx1|Car8|En1|Glp2r|Pax5|Hoxb3|Chrdl1|Vit|En2|Cd79a|Rab38|Pirt|"
    r"Pax8|Ttn|Tmem132c|Cckar|Epsti1|Evx2|Hmx2|Slc6a5|Lamp5|Igfbp6|Slc30a3|Meis2|"
    r"Caln1|Ppp1r1b|Adcy8|Zbtb16|Neurod6|Adcy2|Egr3|Tshz3|Necab1|Ptk2b|Itih3)(\s*\(IC\d\))?$"
)


def remap_hex_in_str(val: str) -> str:
    def repl(m):
        h = m.group(0).lower()
        return HEX_MAP.get(h, m.group(0))
    return re.sub(r"#[0-9a-fA-F]{6}\b", repl, val)


def remap_png_bytes_to_hansen(png_bytes: bytes) -> bytes:
    with Image.open(io.BytesIO(png_bytes)) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3:4]

    cmax = rgb.max(axis=-1)
    cmin = rgb.min(axis=-1)
    sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

    # Signed warm-minus-cool polarization: positive for orange/rust, negative for steel-blue
    rb = rgb[:, :, 0] - rgb[:, :, 2]
    # Also detect sequential blue-only heatmaps (like FigS4h Blues cmap where R < B and lum varies)
    t = np.clip(0.5 + 0.92 * rb, 0.0, 1.0)
    mapped = DIV(t)[:, :, :3]

    # Blend smoothly so neutral gray 3D brain anatomy (sat < 0.09 and |rb| < 0.06) stays untouched!
    weight = np.clip((np.maximum(sat - 0.07, np.abs(rb) - 0.045)) / 0.14, 0.0, 1.0)[..., None]
    # Preserve original shading/luminance modulation on 3D lit surfaces while adopting Hansen hue/chroma
    mapped_lum = (0.2126 * mapped[:, :, 0] + 0.7152 * mapped[:, :, 1] + 0.0722 * mapped[:, :, 2])[..., None]
    shade_ratio = np.clip((lum[..., None] + 0.06) / (mapped_lum + 0.06), 0.62, 1.15)
    mapped_shaded = np.clip(mapped * shade_ratio, 0.0, 1.0)

    out_rgb = (1.0 - weight) * rgb + weight * mapped_shaded
    out_rgba = np.concatenate([out_rgb, alpha], axis=-1)
    out_u8 = np.clip(np.rint(out_rgba * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(out_u8, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def flatten_nested_svgs(root: ET._Element) -> None:
    """Convert nested <svg x y width height viewBox> wrappers into standard <g transform clip-path>
    so librsvg renders every cropped sub-panel with 100% fidelity."""
    SVG_NS = "http://www.w3.org/2000/svg"
    defs = root.find(f"{{{SVG_NS}}}defs")
    if defs is None:
        defs = ET.Element(f"{{{SVG_NS}}}defs")
        root.insert(0, defs)

    nested = [el for el in list(root.iter(f"{{{SVG_NS}}}svg")) if el is not root]
    for idx, sub in enumerate(nested):
        parent = sub.getparent()
        if parent is None:
            continue
        x = float(sub.get("x", "0").replace("pt", ""))
        y = float(sub.get("y", "0").replace("pt", ""))
        w = float(sub.get("width", "1").replace("pt", ""))
        h = float(sub.get("height", "1").replace("pt", ""))
        vb = [float(v) for v in sub.get("viewBox", f"0 0 {w} {h}").split()]
        vx, vy, vw, vh = vb
        sx, sy = w / vw, h / vh

        clip_id = f"flat_clip_{idx}"
        cp = ET.SubElement(defs, f"{{{SVG_NS}}}clipPath", id=clip_id)
        ET.SubElement(cp, f"{{{SVG_NS}}}rect", x=f"{vx}", y=f"{vy}", width=f"{vw}", height=f"{vh}")

        g_outer = ET.Element(
            f"{{{SVG_NS}}}g",
            transform=f"translate({x - vx * sx:.4f},{y - vy * sy:.4f}) scale({sx:.6f},{sy:.6f})",
        )
        g_inner = ET.SubElement(g_outer, f"{{{SVG_NS}}}g", attrib={"clip-path": f"url(#{clip_id})"})
        for child in list(sub):
            g_inner.append(child)
        parent.replace(sub, g_outer)


def harmonize_svg_file(src_svg: Path, dst_stem: str) -> None:
    SVG_NS = "http://www.w3.org/2000/svg"
    XLINK_NS = "http://www.w3.org/1999/xlink"
    parser = ET.XMLParser(huge_tree=True)
    tree = ET.parse(str(src_svg), parser)
    root = tree.getroot()

    flatten_nested_svgs(root)

    vb = [float(v) for v in root.get("viewBox").split()]
    vw, vh = vb[2], vb[3]
    # Scale factor from SVG user units (pt) to exact 183.0 mm double-column width (183 mm = 518.74016 pt)
    target_w_pt = W_MM * 72.0 / 25.4
    pt_scale = vw / target_w_pt  # multiply target 8pt font by pt_scale in user coordinates
    h_mm = W_MM * (vh / vw)
    root.set("width", f"{W_MM:.3f}mm")
    root.set("height", f"{h_mm:.3f}mm")

    # 1. Process <text> elements: strip subtitles/footnotes, enforce pure black #000000, 8pt lowercase panel letters, italic genes
    for txt_el in list(root.iter(f"{{{SVG_NS}}}text")):
        full_txt = "".join(txt_el.itertext()).strip()
        if not full_txt:
            continue
        if full_txt in REMOVE_TEXTS or full_txt.startswith("f–g  L5 and L6 denote") or full_txt.startswith("f-g  L5 and L6 denote"):
            parent = txt_el.getparent()
            if parent is not None:
                parent.remove(txt_el)
            continue

        # Check if white text inside dark heatmap cell
        style_all = (txt_el.get("style", "") + " " + txt_el.get("fill", "")).lower()
        for sp in txt_el.iter():
            style_all += " " + (sp.get("style", "") + " " + sp.get("fill", "")).lower()
        is_white = ("#ffffff" in style_all) or ("fill: white" in style_all) or ("fill:white" in style_all) or (txt_el.get("fill", "").lower() == "white")

        if not is_white:
            for el in [txt_el, *list(txt_el.iter())]:
                if "fill" in el.attrib and el.attrib["fill"].lower() != "none":
                    el.attrib["fill"] = BLACK
                if "style" in el.attrib:
                    st = re.sub(r"fill\s*:\s*[^;]+", f"fill: {BLACK}", el.attrib["style"])
                    el.attrib["style"] = st
                elif el is txt_el and "fill" not in el.attrib:
                    el.attrib["fill"] = BLACK

        # Normalize bold single-letter panel labels ('a'..'h') to exact 8 pt lowercase bold
        if len(full_txt) == 1 and full_txt.lower() in "abcdefgh":
            if ("bold" in style_all) or ("700" in style_all) or (txt_el.get("font-weight", "") in ("bold", "700")):
                fs_pt = 8.0 * pt_scale
                for el in [txt_el, *list(txt_el.iter())]:
                    if el.text and el.text.strip():
                        el.text = el.text.strip().lower()
                    if "font-size" in el.attrib:
                        el.attrib["font-size"] = f"{fs_pt:.2f}"
                    if "style" in el.attrib:
                        el.attrib["style"] = re.sub(r"font-size\s*:\s*[^;]+", f"font-size: {fs_pt:.2f}px", el.attrib["style"])

        # Replace DejaVu Sans Display with Arial so librsvg renders every glyph cleanly without warnings
        for el in [txt_el, *list(txt_el.iter())]:
            if "font-family" in el.attrib:
                el.attrib["font-family"] = "Arial"
            if "style" in el.attrib:
                el.attrib["style"] = re.sub(r"font-family\s*:\s*[^;]+", "font-family: Arial", el.attrib["style"])

        # Add shape legend markers next to pure-black text where old FigS5f/g had color-only text labels
        if full_txt == "Cubic depth":
            for el in [txt_el, *list(txt_el.iter())]:
                if el.text and "Cubic depth" in el.text:
                    tsp_m = ET.Element(f"{{{SVG_NS}}}tspan", fill=H_COBALT)
                    tsp_m.text = "● "
                    tsp_t = ET.Element(f"{{{SVG_NS}}}tspan", fill=BLACK)
                    tsp_t.text = "Cubic depth"
                    el.text = None
                    el.append(tsp_m)
                    el.append(tsp_t)
                    break

        # Italicize standalone mouse gene symbols per Nature spec
        elif full_txt == "Natural spline":
            for el in [txt_el, *list(txt_el.iter())]:
                if el.text and "Natural spline" in el.text:
                    tsp_m = ET.Element(f"{{{SVG_NS}}}tspan", fill=H_VERMILION)
                    tsp_m.text = "■ "
                    tsp_t = ET.Element(f"{{{SVG_NS}}}tspan", fill=BLACK)
                    tsp_t.text = "Natural spline"
                    el.text = None
                    el.append(tsp_m)
                    el.append(tsp_t)
                    break

        # Italicize standalone mouse gene symbols per Nature spec
        m_gene = GENE_REGEX.match(full_txt)
        if m_gene and m_gene.group(2) is None:
            st = txt_el.get("style", "")
            if "font-style" in st:
                txt_el.set("style", re.sub(r"font-style\s*:\s*[^;]+", "font-style: italic", st))
            else:
                txt_el.set("font-style", "italic")

    # 2. Remap all vector hex colors & embedded PNG rasters
    for el in root.iter():
        if el.tag == f"{{{SVG_NS}}}text" or el.getparent() is not None and el.getparent().tag == f"{{{SVG_NS}}}text":
            continue
        for attr in ("fill", "stroke", "stop-color", "style"):
            if attr in el.attrib:
                el.attrib[attr] = remap_hex_in_str(el.attrib[attr])
        if el.tag == f"{{{SVG_NS}}}image":
            for href_key in (f"{{{XLINK_NS}}}href", "href"):
                val = el.get(href_key, "")
                if val.startswith("data:image/png;base64,"):
                    b64 = val.split(",", 1)[1].strip()
                    new_png = remap_png_bytes_to_hansen(base64.b64decode(b64))
                    el.set(href_key, "data:image/png;base64," + base64.b64encode(new_png).decode("ascii"))

    out_svg = SUPP_OUT / f"{dst_stem}.svg"
    out_pdf = SUPP_OUT / f"{dst_stem}.pdf"
    out_png = SUPP_OUT / f"{dst_stem}.png"
    out_tif = SUPP_OUT / f"{dst_stem}.tif"
    tree.write(str(out_svg), encoding="utf-8", xml_declaration=True)

    # Render PDF and 600-dpi PNG (183 mm @ 600 dpi = 4323 px wide) via R librsvg
    px_w = int(round(W_MM / 25.4 * 600.0))
    r_code = (
        f"rsvg::rsvg_pdf({out_svg.as_posix()!r}, {out_pdf.as_posix()!r}); "
        f"rsvg::rsvg_png({out_svg.as_posix()!r}, {out_png.as_posix()!r}, width={px_w})"
    )
    subprocess.run([str(RSCRIPT), "-e", r_code], check=True)
    with Image.open(out_png) as im:
        im.convert("RGB").save(out_tif, dpi=(600, 600), compression="tiff_lzw")
    print(f"[SAVED HARMONIZED] {SUPP_OUT / dst_stem}")


def main() -> None:
    render_figs3_native()
    svg_jobs = [
        ("FigS1_Boundary_Microstructure_and_Sensitivity_Audit.svg", "FigS1_Mouse_Boundary_Microstructure_Sensitivity_Hansen2022_Nature"),
        ("FigS2_Gene_Validation.svg", "FigS2_Mouse_Gene_Validation_Hansen2022_Nature"),
        ("FigS4_ISH_and_Geometry.svg", "FigS4_Mouse_ISH_and_Geometry_Hansen2022_Nature"),
        ("FigS5_Depth_and_Laminar_Controls.svg", "FigS5_Mouse_Depth_and_Laminar_Controls_Hansen2022_Nature"),
        ("FigS6_Connectome_Topology_and_Wiring_Limits.svg", "FigS6_Mouse_Connectome_Topology_Wiring_Hansen2022_Nature"),
        ("FigS7_WholeBrain_13Networks_NT_Surface_and_Boundary_Gradients.svg", "FigS7_Mouse_WholeBrain_13Networks_NT_Hansen2022_Nature"),
        ("FigS8_Receptor_NT_Nulls_Hub_FC_and_Disease_Audit.svg", "FigS8_Mouse_Receptor_NT_Nulls_Hub_FC_Hansen2022_Nature"),
    ]
    src_dir = D17 / "figures"
    for src_name, dst_stem in svg_jobs:
        harmonize_svg_file(src_dir / src_name, dst_stem)


if __name__ == "__main__":
    main()
