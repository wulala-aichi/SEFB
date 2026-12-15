#!/usr/bin/env python3
"""
Generate Nature-style coronal brain-slice visualizations for the DMN boundary
and continuous transcriptional gradient study.

Strictly adheres to `作图规范.md`:
- 183 mm double-column width, explicit mm coordinates (no auto-layout)
- Coronal slices cropped tightly to tissue edge (annotation > 0), uniform scale
  within each row, 3 mm horizontal gap between slices, 4.5 mm vertical gap
- Unmeasured / non-cortical regions preserve grayscale anatomy (never filled with 0)
- Diverging colormap #2166ac – #f7f7f7 – #b2182b centered at 0; single shared
  1.8 mm thick colorbar for rows sharing the same standardized score scale
- Arial 7 pt / 6 pt, 8 pt bold lowercase panel letters, Unicode minus (U+2212)
- Outputs: PDF (fonttype 42), SVG (editable), PNG (600 dpi RGB), TIFF (600 dpi LZW)
- Verification log outputs colored pixel counts, value ranges, and hex endpoints

Figures produced:
1. `Fig2_DMN_brain_slices_main`:
   - Row a: Reference DMN (comp_0) mask & +-0.6 mm boundary band on CCF anatomy
   - Row b: Primary-3 mean 131-gene LOAO DMN score + DMN boundary contour
   - Row c: Steepest ICA comparator (comp_2) 131-gene LOAO score + comp_2 contour
2. `FigS2_DMN_brain_slices_by_animal`:
   - 4 rows (Zhuang-ABCA-1, ABCA-2, ABCA-3, and sparse ABCA-4) x 4 coronal AP
     levels showing animal-resolved 131-gene LOAO DMN score + DMN contour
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


import argparse
import gzip
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, map_coordinates
from run_dmn_centroid_edt_and_spatial_null import FastLOAORidgeScorer, DEFAULT_UNIFIED_CSV_REL

# ---------------------------------------------------------------------------
# Default local Windows paths
# ---------------------------------------------------------------------------
DEFAULT_BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PSEUDOBULK_REL = Path(
    r"dmn_next_priority_analyses_outputs\P0_publication\06_animal_resolved_validation\02_pseudobulk"
)
DEFAULT_CELL_INDEX_REL = Path(
    r"dmn_next_priority_analyses_outputs\P0_publication\06_animal_resolved_validation\01_cell_index_and_bins"
)
DEFAULT_WHITELIST_REL = Path(
    r"dmn_next_priority_analyses_outputs\P0_publication\07_boundary_pair_and_gradient_test_gene_columns_only\gene_whitelist_131.txt"
)
DEFAULT_MASK_DIR_CANDIDATES = [
    DEFAULT_BASE_DIR / "external_mouse_rsfmri/whitesell_2021_fmri_masks_ccfv3",
    Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve() / "external_mouse_rsfmri/whitesell_2021_fmri_masks_ccfv3",
]
DEFAULT_CCF_DIR_CANDIDATES = [
    DEFAULT_BASE_DIR / "external_mouse_rsfmri/allen_ccf_100um",
    Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve() / "external_mouse_rsfmri/allen_ccf_100um",
]
DEFAULT_OUTPUT_REL = Path(
    r"dmn_next_priority_analyses_outputs\P0_publication\09_nature_brain_slices"
)

ALL_ANIMALS = [
    "Zhuang-ABCA-1",
    "Zhuang-ABCA-2",
    "Zhuang-ABCA-3",
    "Zhuang-ABCA-4",
]
PRIMARY_ANIMALS = [
    "Zhuang-ABCA-1",
    "Zhuang-ABCA-2",
    "Zhuang-ABCA-3",
]
EXPECTED_CCF_SHAPE = (132, 80, 114)  # (AP, DV, ML) at 100 um

# Nature palette (作图规范.md)
COL_ACCENT = "#D55E00"
COL_GRAY = "#6B6B6B"
COL_DARK = "#404040"
COL_LIGHT = "#A6A6A6"
COL_TISSUE_BG = "#E6E6E6"
COL_CONTOUR = "#000000"
DIV_COLORS = ["#2166ac", "#f7f7f7", "#b2182b"]

MM_TO_IN = 1.0 / 25.4

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("dmn_brain_slices")


# ---------------------------------------------------------------------------
# Typography & NRRD utilities
# ---------------------------------------------------------------------------
def configure_nature_style() -> str:
    chosen_font = "Liberation Sans"
    win_fonts = [Path(f"C:/Windows/Fonts/{f}") for f in ("arial.ttf", "arialbd.ttf", "ariali.ttf")]
    if all(p.exists() for p in win_fonts):
        for p in win_fonts:
            fm.fontManager.addfont(str(p))
        chosen_font = "Arial"
    else:
        for p in [
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Italic.ttf"),
        ]:
            if p.exists():
                fm.fontManager.addfont(str(p))

    mpl.rcParams.update(
        {
            "font.family": chosen_font,
            "font.sans-serif": [chosen_font, "Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7,
            "text.color": "#000000",
            "mathtext.fontset": "custom",
            "mathtext.rm": chosen_font,
            "mathtext.it": f"{chosen_font}:italic",
            "mathtext.default": "regular",
            "axes.labelsize": 7,
            "axes.linewidth": 0.5,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
        }
    )
    return chosen_font


_NRRD_DTYPE_MAP = {
    "signed char": "i1", "int8": "i1", "int8_t": "i1",
    "uchar": "u1", "unsigned char": "u1", "uint8": "u1", "uint8_t": "u1",
    "short": "i2", "int16": "i2", "int16_t": "i2",
    "ushort": "u2", "uint16": "u2", "uint16_t": "u2",
    "int": "i4", "int32": "i4", "int32_t": "i4",
    "uint": "u4", "uint32": "u4", "uint32_t": "u4",
    "longlong": "i8", "int64": "i8", "int64_t": "i8",
    "ulonglong": "u8", "uint64": "u8", "uint64_t": "u8",
    "float": "f4", "double": "f8",
}


def read_nrrd_fortran(path: Path) -> np.ndarray:
    try:
        import nrrd  # type: ignore

        data, _ = nrrd.read(str(path))
        return np.asarray(data)
    except ImportError:
        pass

    raw = path.read_bytes()
    sep_idx = raw.find(b"\n\n")
    sep_len = 2
    if sep_idx == -1:
        sep_idx = raw.find(b"\r\n\r\n")
        sep_len = 4
    header_text = raw[:sep_idx].decode("ascii", errors="ignore")
    payload = raw[sep_idx + sep_len :]
    header: Dict[str, str] = {}
    for line in header_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("NRRD"):
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            header[k.strip().lower()] = v.strip()

    dtype_code = _NRRD_DTYPE_MAP[header["type"].lower()]
    prefix = ">" if header.get("endian", "little").lower() == "big" else "<"
    dtype = np.dtype(prefix + dtype_code) if dtype_code not in ("i1", "u1") else np.dtype(dtype_code)
    sizes = tuple(int(s) for s in header["sizes"].split())
    enc = header.get("encoding", "raw").lower()
    if enc in ("gzip", "gz"):
        payload = gzip.decompress(payload)
    arr = np.frombuffer(payload, dtype=dtype)
    return arr.reshape(sizes, order="F")


def locate_comp_nrrd(mask_dir: Path, comp_idx: int) -> Path:
    nrrds = sorted(mask_dir.glob("*.nrrd"))
    for pat in (
        rf"(?i)comp[_-]?0*{comp_idx}(?!\d)",
        rf"(?i)ic[_-]?0*{comp_idx}(?!\d)",
        rf"(?i)component[_-]?0*{comp_idx}(?!\d)",
    ):
        hits = [p for p in nrrds if re.search(pat, p.stem)]
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Could not find comp_{comp_idx} NRRD in {mask_dir}")


def compute_sdf(mask: np.ndarray) -> np.ndarray:
    m = mask > 0
    sdf = distance_transform_edt(~m, sampling=(0.1, 0.1, 0.1))
    sdf -= distance_transform_edt(m, sampling=(0.1, 0.1, 0.1))
    return sdf


def unicode_tick_formatter(decimals: int = 1) -> FuncFormatter:
    def _fn(x: float, _pos: int) -> str:
        if abs(x) < 1e-12:
            return "0"
        s = f"{x:.{decimals}f}".rstrip("0").rstrip(".")
        return s.replace("-", "\u2212")
    return FuncFormatter(_fn)


def mm_ax(fig: plt.Figure, x: float, y: float, w: float, h: float, W: float, H: float) -> plt.Axes:
    return fig.add_axes([x / W, y / H, w / W, h / H])


def add_panel_letter(fig: plt.Figure, letter: str, x: float, y: float, W: float, H: float) -> None:
    fig.text(x / W, y / H, letter, fontsize=8, fontweight="bold", color="#000000", va="top", ha="left")


def save_all_formats(fig: plt.Figure, stem: str, out_dir: Path) -> Dict[str, Path]:
    pdf_p = out_dir / f"{stem}.pdf"
    svg_p = out_dir / f"{stem}.svg"
    png_p = out_dir / f"{stem}.png"
    tif_p = out_dir / f"{stem}.tif"
    fig.savefig(pdf_p, format="pdf", dpi=600)
    fig.savefig(svg_p, format="svg", dpi=600)
    fig.savefig(png_p, format="png", dpi=600)
    with Image.open(png_p) as im:
        rgb = im.convert("RGB")
    rgb.save(png_p, dpi=(600, 600))
    rgb.save(tif_p, format="TIFF", compression="tiff_lzw", dpi=(600, 600))
    return {"pdf": pdf_p, "svg": svg_p, "png": png_p, "tif": tif_p}


# ---------------------------------------------------------------------------
# Strict 131-gene LOAO score & 100 um coronal slice projection
# ---------------------------------------------------------------------------
def load_animals_and_compute_loao(
    pseudobulk_dir: Path,
    cell_index_dir: Path,
    whitelist_path: Path,
    comp_sdfs: Dict[str, np.ndarray],
    min_isocortex_frac: float = 0.8,
    min_cells: int = 5,
    ridge_alpha: float = 100.0,
) -> pd.DataFrame:
    genes = [g.strip() for g in whitelist_path.read_text(encoding="utf-8").splitlines() if g.strip()]
    if len(genes) != 131 or len(set(genes)) != 131:
        raise ValueError("Expected 131 distinct whitelist genes.")
    pb_list, ci_list = [], []
    for animal in ALL_ANIMALS:
        pb = pd.read_parquet(pseudobulk_dir / f"{animal}_bin200_selected_genes.parquet")
        pb_list.append(pb)
        ci = pd.read_parquet(
            cell_index_dir / f"{animal}_cell_index.parquet",
            columns=["animal_id", "bin_x", "bin_y", "bin_z", "division"],
        )
        ci["is_iso"] = (ci["division"].astype(str) == "Isocortex").astype(np.float64)
        ci_agg = (
            ci.groupby(["animal_id", "bin_x", "bin_y", "bin_z"], sort=False, observed=True)["is_iso"]
            .mean()
            .rename("isocortex_fraction")
            .reset_index()
        )
        ci_list.append(ci_agg)

    df = pd.concat(pb_list, ignore_index=True)
    ci_all = pd.concat(ci_list, ignore_index=True)
    for k in ("bin_x", "bin_y", "bin_z"):
        df[k] = df[k].astype(np.int64)
        ci_all[k] = ci_all[k].astype(np.int64)
    df = df.merge(ci_all, on=["animal_id", "bin_x", "bin_y", "bin_z"], how="left", validate="one_to_one")

    xyz = df[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    ijk = xyz.T / 0.1
    for comp, sdf in comp_sdfs.items():
        df[f"sdf_{comp}"] = map_coordinates(sdf, ijk, order=1, mode="constant", cval=np.nan, prefilter=False)

    elig = (
        (df["isocortex_fraction"] >= min_isocortex_frac)
        & (df["major_region_fraction"] >= 0.8)
        & (df["major_layer_fraction"] >= 0.7)
        & (df["major_layer"].astype(str) != "nonlaminar")
        & (df["n_cells"] >= min_cells)
    ).to_numpy()

    scorer = FastLOAORidgeScorer(df, genes, elig, ridge_alpha)
    for comp in comp_sdfs.keys():
        lbl = np.where(df[f"sdf_{comp}"].notna(), (df[f"sdf_{comp}"] < 0.0).astype(np.float64), np.nan)
        _, std_score = scorer.fit_predict_loao(lbl)
        df[f"loao_std_{comp}"] = std_score

    df["is_eligible_cortical"] = elig
    return df


def build_coronal_anatomy_bg(
    annotation_vol: np.ndarray,
    template_vol: Optional[np.ndarray],
    ap_idx: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a clean grayscale coronal anatomy image (DV x ML) for slice `ap_idx`:
    - Tissue mask: annotation > 0
    - Internal anatomical region borders (subtle light-gray lines)
    - If `average_template_100.nrrd` is available, uses normalized grayscale template;
      otherwise uses neutral light-gray silhouette (#E6E6E6) + subtle region edges.
    """
    ann_sl = annotation_vol[ap_idx, :, :]  # (DV=80, ML=114)
    tissue = ann_sl > 0

    # Subtle internal region edges
    edges = np.zeros_like(tissue, dtype=bool)
    edges[:-1, :] |= ann_sl[:-1, :] != ann_sl[1:, :]
    edges[:, :-1] |= ann_sl[:, :-1] != ann_sl[:, 1:]
    edges &= tissue

    if template_vol is not None:
        tpl = template_vol[ap_idx, :, :].astype(np.float64)
        vals = tpl[tissue]
        lo, hi = np.percentile(vals, [2, 98]) if vals.size > 0 else (0.0, 1.0)
        norm_tpl = np.clip((tpl - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        # Keep grayscale bright and subtle (0.76..0.94) so colored overlay pops cleanly
        bg = np.ones((ann_sl.shape[0], ann_sl.shape[1], 3), dtype=np.float64)
        gray = 0.76 + 0.18 * norm_tpl
        for c in range(3):
            bg[:, :, c] = np.where(tissue, gray, 1.0)
    else:
        bg = np.ones((ann_sl.shape[0], ann_sl.shape[1], 3), dtype=np.float64)
        # Neutral #E6E6E6 (0.902) inside tissue, white outside
        for c in range(3):
            bg[:, :, c] = np.where(tissue, 0.902, 1.0)

    # Subtle anatomical boundary lines (#C8C8C8)
    for c in range(3):
        bg[:, :, c] = np.where(edges, 0.78, bg[:, :, c])

    # Outer tissue boundary (#8C8C8C)
    outer = tissue & (~binary_erosion(tissue, iterations=1))
    for c in range(3):
        bg[:, :, c] = np.where(outer, 0.52, bg[:, :, c])

    return bg, tissue, ann_sl


def project_bins_to_coronal_slice(
    df_sub: pd.DataFrame,
    value_col: str,
    ap_mm: float,
    slab_half_mm: float = 0.20,
    shape_dv_ml: Tuple[int, int] = (80, 114),
) -> np.ndarray:
    """
    Project 200 um cortical bins within [ap_mm - slab_half_mm, ap_mm + slab_half_mm]
    onto the 100 um coronal plane (each 200 um bin covers a 2x2 block of 100 um pixels).
    Unmeasured pixels remain NaN (never filled with 0).
    """
    slab = df_sub[
        (np.abs(df_sub["x_mm"] - ap_mm) <= slab_half_mm) & df_sub[value_col].notna()
    ]
    sum_grid = np.zeros(shape_dv_ml, dtype=np.float64)
    cnt_grid = np.zeros(shape_dv_ml, dtype=np.float64)

    for _, row in slab.iterrows():
        iy = int(np.floor(row["bin_y"] * 2))
        iz = int(np.floor(row["bin_z"] * 2))
        val = float(row[value_col])
        for dy in (0, 1):
            for dz in (0, 1):
                yy, zz = iy + dy, iz + dz
                if 0 <= yy < shape_dv_ml[0] and 0 <= zz < shape_dv_ml[1]:
                    sum_grid[yy, zz] += val
                    cnt_grid[yy, zz] += 1.0

    out = np.full(shape_dv_ml, np.nan, dtype=np.float64)
    has = cnt_grid > 0
    out[has] = sum_grid[has] / cnt_grid[has]
    return out


def compute_uniform_row_bbox(annotation_vol: np.ndarray, ap_indices: Sequence[int], pad: int = 2) -> Tuple[int, int, int, int]:
    """Compute a single tight tissue bounding box (y0, y1, z0, z1) shared across slices for uniform row scale."""
    y0, y1, z0, z1 = 80, 0, 114, 0
    for ap_i in ap_indices:
        ys, zs = np.where(annotation_vol[ap_i, :, :] > 0)
        if ys.size == 0:
            continue
        y0 = min(y0, int(ys.min()))
        y1 = max(y1, int(ys.max()))
        z0 = min(z0, int(zs.min()))
        z1 = max(z1, int(zs.max()))
    y0 = max(0, y0 - pad)
    y1 = min(annotation_vol.shape[1] - 1, y1 + pad)
    z0 = max(0, z0 - pad)
    z1 = min(annotation_vol.shape[2] - 1, z1 + pad)
    return y0, y1, z0, z1


def cortex_labels(path):
    def walk(nodes, inside=False):
        for node in nodes:
            iso = inside or node["acronym"] == "Isocortex"
            if iso:
                yield node["id"]
            yield from walk(node["children"], iso)
    ids = list(walk(json.loads(path.read_text(encoding="utf-8"))["msg"]))
    if not ids:
        raise ValueError("Isocortex missing in structure tree")
    return ids


def primary_mean(df, col, ap, cortex):
    stack = np.stack([project_bins_to_coronal_slice(df[df.animal_id == a], col, ap)
                      for a in PRIMARY_ANIMALS])
    stack[:, ~cortex] = np.nan
    # A three-animal estimate exists only on their common projected support.
    return stack.mean(axis=0)


def pixel_stats(grid, vlim):
    v = grid[np.isfinite(grid)]
    if not len(v):
        return "n=0 (no observed support)"
    return f"n={len(v)}, raw=[{v.min():.4f}, {v.max():.4f}], beyond color limits={np.sum(np.abs(v) > vlim)}"


def render_slice_panel(
    ax: plt.Axes,
    bg_rgb: np.ndarray,
    overlay: Optional[np.ndarray],
    contour_mask: Optional[np.ndarray],
    bbox: Tuple[int, int, int, int],
    cmap=None,
    norm=None,
    band_mask: Optional[np.ndarray] = None,
) -> int:
    """Render one cropped coronal slice; returns number of colored data pixels."""
    y0, y1, z0, z1 = bbox
    bg_crop = bg_rgb[y0 : y1 + 1, z0 : z1 + 1, :]
    ax.imshow(bg_crop, interpolation="nearest", aspect="equal", origin="upper", zorder=1)

    n_colored = 0
    if band_mask is not None:
        bm = band_mask[y0 : y1 + 1, z0 : z1 + 1]
        rgba = np.zeros((bm.shape[0], bm.shape[1], 4), dtype=np.float64)
        rgba[bm] = [0.42, 0.42, 0.42, 0.32]  # subtle gray +-0.6 mm edge band
        ax.imshow(rgba, interpolation="nearest", aspect="equal", origin="upper", zorder=4)

    if overlay is not None:
        ov = overlay[y0 : y1 + 1, z0 : z1 + 1]
        n_colored = int(np.isfinite(ov).sum())
        if cmap is not None and norm is not None:
            ax.imshow(ov, cmap=cmap, norm=norm, interpolation="nearest", aspect="equal", origin="upper", zorder=3)
        else:
            # Binary mask highlight in accent orange-red (#D55E00)
            rgba = np.zeros((ov.shape[0], ov.shape[1], 4), dtype=np.float64)
            pos = np.isfinite(ov) & (ov > 0)
            rgba[pos] = [213 / 255.0, 94 / 255.0, 0.0, 0.78]
            ax.imshow(rgba, interpolation="nearest", aspect="equal", origin="upper", zorder=3)

    if contour_mask is not None:
        cm = contour_mask[y0 : y1 + 1, z0 : z1 + 1].astype(float)
        if cm.max() > 0 and cm.min() < 1:
            ax.contour(cm, levels=[0.5], colors=[COL_CONTOUR], linewidths=0.55, zorder=5)

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return n_colored


# ---------------------------------------------------------------------------
# Main Figure & By-Animal Figure Builders
# ---------------------------------------------------------------------------
def draw_main_slice_figure(
    df: pd.DataFrame,
    annotation_vol: np.ndarray,
    template_vol: Optional[np.ndarray],
    comp_masks: Dict[str, np.ndarray],
    comp_sdfs: Dict[str, np.ndarray],
    ap_mm_list: Sequence[float],
    cortex_vol: np.ndarray,
    vlim: float = 2.0,
) -> Tuple[plt.Figure, List[str]]:
    W = 183.0
    ap_indices = [int(np.clip(round(ap / 0.1), 0, EXPECTED_CCF_SHAPE[0] - 1)) for ap in ap_mm_list]
    bbox = compute_uniform_row_bbox(annotation_vol, ap_indices, pad=2)
    crop_h = bbox[1] - bbox[0] + 1
    crop_w = bbox[3] - bbox[2] + 1
    aspect = crop_h / crop_w  # DV / ML

    # Layout: 4 columns with exact 3 mm horizontal gaps, leaving room on left (10 mm) and right (15 mm for 1.8 mm colorbar)
    n_cols = len(ap_mm_list)
    x_left = 10.0
    gap_x = 3.0
    right_margin = 16.0
    slice_w = (W - x_left - right_margin - gap_x * (n_cols - 1)) / n_cols
    slice_h = slice_w * aspect
    gap_y = 4.5

    bottom_margin = 4.0
    top_header = 8.5
    H = bottom_margin + 3 * slice_h + 2 * gap_y + top_header

    fig = plt.figure(figsize=(W * MM_TO_IN, H * MM_TO_IN))
    cmap = LinearSegmentedColormap.from_list("nature_div", DIV_COLORS, N=256)
    cmap.set_bad(alpha=0.0)
    norm = TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)

    df_prim = df[df["animal_id"].isin(PRIMARY_ANIMALS) & df["is_eligible_cortical"]].copy()
    ver_lines: List[str] = [
        f"=== BRAIN SLICE VERIFICATION (vlim=+-{vlim} SD, cmap={DIV_COLORS}) ===",
        f"AP slices (mm): {list(ap_mm_list)} -> indices {ap_indices}, uniform crop DV={crop_h}, ML={crop_w}",
    ]

    row_y = [
        bottom_margin + 2 * (slice_h + gap_y),  # Row a (top)
        bottom_margin + 1 * (slice_h + gap_y),  # Row b (mid)
        bottom_margin,                          # Row c (bottom)
    ]
    row_letters = ["a", "b", "c"]
    row_titles = [
        "DMN (comp_0) & \u00b10.6 mm zone",
        "DMN 131-gene LOAO score (3-animal mean)",
        "comp_2 131-gene LOAO score (3-animal mean)",
    ]

    for r_i, (ry, let, rtitle) in enumerate(zip(row_y, row_letters, row_titles)):
        add_panel_letter(fig, let, 1.8, ry + slice_h + 1.2, W, H)
        fig.text(
            x_left / W,
            (ry + slice_h + 0.8) / H,
            rtitle,
            fontsize=6.5,
            color="#000000",
            va="bottom",
            ha="left",
        )

    for c_i, (ap_mm, ap_idx) in enumerate(zip(ap_mm_list, ap_indices)):
        cx = x_left + c_i * (slice_w + gap_x)
        bg_rgb, tissue, _ = build_coronal_anatomy_bg(annotation_vol, template_vol, ap_idx)

        # AP coordinate column header above top row
        fig.text(
            (cx + slice_w / 2.0) / W,
            (row_y[0] + slice_h + 4.4) / H,
            f"AP {ap_mm:.1f} mm",
            fontsize=6.5,
            color="#000000",
            ha="center",
            va="bottom",
        )

        # Row a: DMN mask + +-0.6 mm edge band
        ax_a = mm_ax(fig, cx, row_y[0], slice_w, slice_h, W, H)
        dmn_sl = comp_masks["comp_0"][ap_idx, :, :].astype(float)
        dmn_sl[(dmn_sl == 0) | ~tissue] = np.nan
        dmn_contour = comp_masks["comp_0"][ap_idx] & tissue
        edge_band = (np.abs(comp_sdfs["comp_0"][ap_idx, :, :]) <= 0.6) & tissue
        n_a = render_slice_panel(ax_a, bg_rgb, dmn_sl, dmn_contour, bbox, band_mask=edge_band)
        ver_lines.append(f"[Fig2 Row a AP={ap_mm:.1f}mm] DMN mask pixels={n_a}, +-0.6mm band pixels={int(edge_band.sum())}")

        # Row b: Primary-3 mean LOAO DMN score + DMN contour
        ax_b = mm_ax(fig, cx, row_y[1], slice_w, slice_h, W, H)
        grid_b = primary_mean(df_prim, "loao_std_comp_0", ap_mm, cortex_vol[ap_idx])
        render_slice_panel(ax_b, bg_rgb, grid_b, dmn_contour, bbox, cmap=cmap, norm=norm)
        ver_lines.append(f"[Fig2 Row b AP={ap_mm:.1f}mm] DMN LOAO {pixel_stats(grid_b, vlim)}")

        # Row c: Primary-3 mean LOAO comp_2 score + comp_2 contour
        ax_c = mm_ax(fig, cx, row_y[2], slice_w, slice_h, W, H)
        grid_c = primary_mean(df_prim, "loao_std_comp_2", ap_mm, cortex_vol[ap_idx])
        render_slice_panel(ax_c, bg_rgb, grid_c, comp_masks["comp_2"][ap_idx] & tissue, bbox, cmap=cmap, norm=norm)
        ver_lines.append(f"[Fig2 Row c AP={ap_mm:.1f}mm] comp_2 LOAO {pixel_stats(grid_c, vlim)}")

        # 1 mm scale bar on bottom-right slice (last col, Row c)
        if c_i == n_cols - 1:
            # 1 mm = 10 voxels at 100 um
            bar_x1 = crop_w - 4
            bar_x0 = bar_x1 - 10
            bar_y = crop_h - 4
            ax_c.plot([bar_x0, bar_x1], [bar_y, bar_y], color="#000000", linewidth=1.0, solid_capstyle="butt", zorder=6)
            ax_c.text((bar_x0 + bar_x1) / 2.0, bar_y - 2.0, "1 mm", fontsize=5.5, ha="center", va="bottom", color="#000000")

    # Legend for Row a on right margin
    leg_a = [
        Patch(facecolor=COL_ACCENT, alpha=0.78, edgecolor="#000000", linewidth=0.4, label="DMN"),
        Patch(facecolor="#6B6B6B", alpha=0.32, edgecolor="none", label="\u00b10.6 mm"),
        Line2D([0], [0], color="#000000", linewidth=0.6, label="Edge"),
    ]
    fig.legend(
        handles=leg_a,
        loc="center left",
        bbox_to_anchor=((W - right_margin + 1.2) / W, (row_y[0] + slice_h / 2.0) / H),
        frameon=False,
        fontsize=5.5,
        handlelength=1.0,
        handletextpad=0.35,
        labelspacing=0.45,
    )

    # Single shared 1.8 mm thick colorbar spanning Row b and Row c (exact spec: 1.8 mm!)
    cb_x = W - right_margin + 2.8
    cb_y = row_y[2] + 3.0
    cb_h = (row_y[1] + slice_h - 3.0) - cb_y
    cax = mm_ax(fig, cb_x, cb_y, 1.8, cb_h, W, H)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=5.8, length=2.0, width=0.5, pad=1.5)
    cb.set_ticks([-vlim, -vlim / 2, 0.0, vlim / 2, vlim])
    cb.ax.yaxis.set_major_formatter(unicode_tick_formatter(1))
    cb.set_label("LOAO score (SD)\n(b: DMN; c: comp_2)", fontsize=6.0, labelpad=2.5, color="#000000")

    return fig, ver_lines


def draw_by_animal_slice_figure(
    df: pd.DataFrame,
    annotation_vol: np.ndarray,
    template_vol: Optional[np.ndarray],
    comp0_mask: np.ndarray,
    ap_mm_list: Sequence[float],
    cortex_vol: np.ndarray,
    vlim: float = 2.0,
) -> Tuple[plt.Figure, List[str]]:
    W = 183.0
    ap_indices = [int(np.clip(round(ap / 0.1), 0, EXPECTED_CCF_SHAPE[0] - 1)) for ap in ap_mm_list]
    bbox = compute_uniform_row_bbox(annotation_vol, ap_indices, pad=2)
    crop_h = bbox[1] - bbox[0] + 1
    crop_w = bbox[3] - bbox[2] + 1
    aspect = crop_h / crop_w

    n_cols = len(ap_mm_list)
    x_left = 14.0
    gap_x = 3.0
    right_margin = 16.0
    slice_w = (W - x_left - right_margin - gap_x * (n_cols - 1)) / n_cols
    slice_h = slice_w * aspect
    gap_y = 4.5
    bottom_margin = 3.5
    top_header = 8.0
    H = bottom_margin + 4 * slice_h + 3 * gap_y + top_header

    fig = plt.figure(figsize=(W * MM_TO_IN, H * MM_TO_IN))
    cmap = LinearSegmentedColormap.from_list("nature_div", DIV_COLORS, N=256)
    cmap.set_bad(alpha=0.0)
    norm = TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)

    row_y = [bottom_margin + (3 - i) * (slice_h + gap_y) for i in range(4)]
    letters = ["a", "b", "c", "d"]
    labels = ["ABCA-1", "ABCA-2", "ABCA-3", "ABCA-4\n(sparse)"]
    ver_lines: List[str] = []

    for r_i, (animal, ry, let, lbl) in enumerate(zip(ALL_ANIMALS, row_y, letters, labels)):
        add_panel_letter(fig, let, 1.5, ry + slice_h, W, H)
        fig.text(
            x_left / W - 0.008,
            (ry + slice_h / 2.0) / H,
            lbl,
            fontsize=6.0,
            color="#000000",
            ha="right",
            va="center",
        )
        df_a = df[(df["animal_id"] == animal) & df["is_eligible_cortical"]]
        for c_i, (ap_mm, ap_idx) in enumerate(zip(ap_mm_list, ap_indices)):
            cx = x_left + c_i * (slice_w + gap_x)
            if r_i == 0:
                fig.text(
                    (cx + slice_w / 2.0) / W,
                    (row_y[0] + slice_h + 2.2) / H,
                    f"AP {ap_mm:.1f} mm",
                    fontsize=6.5,
                    color="#000000",
                    ha="center",
                    va="bottom",
                )
            bg_rgb, tissue, _ = build_coronal_anatomy_bg(annotation_vol, template_vol, ap_idx)
            ax = mm_ax(fig, cx, ry, slice_w, slice_h, W, H)
            grid = project_bins_to_coronal_slice(df_a, "loao_std_comp_0", ap_mm)
            grid[~cortex_vol[ap_idx]] = np.nan
            render_slice_panel(ax, bg_rgb, grid, comp0_mask[ap_idx] & tissue, bbox, cmap=cmap, norm=norm)
            ver_lines.append(f"[FigS2 {animal} AP={ap_mm:.1f}mm] {pixel_stats(grid, vlim)}")

    # Single shared 1.8 mm colorbar
    cb_x = W - right_margin + 2.8
    cb_y = row_y[3] + 5.0
    cb_h = (row_y[0] + slice_h - 5.0) - cb_y
    cax = mm_ax(fig, cb_x, cb_y, 1.8, cb_h, W, H)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="vertical")
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=5.8, length=2.0, width=0.5, pad=1.5)
    cb.set_ticks([-vlim, -vlim / 2, 0.0, vlim / 2, vlim])
    cb.ax.yaxis.set_major_formatter(unicode_tick_formatter(1))
    cb.set_label("DMN LOAO score (SD)\n(a–d: ABCA-1–4)", fontsize=6.0, labelpad=2.5, color="#000000")

    return fig, ver_lines


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def resolve_dir(cli: Optional[Path], base: Path, rel: str, cands: Sequence[Path]) -> Path:
    if cli is not None:
        return cli
    for p in [base / rel] + list(cands):
        if p.exists():
            return p
    return cands[0]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Draw Nature-style coronal brain-slice figures for DMN boundary study.")
    p.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    p.add_argument("--pseudobulk-dir", type=Path, default=None)
    p.add_argument("--cell-index-dir", type=Path, default=None)
    p.add_argument("--gene-whitelist", type=Path, default=None)
    p.add_argument("--mask-dir", type=Path, default=None)
    p.add_argument("--ccf-dir", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--ap-mm", type=float, nargs="+", default=[2.6, 4.4, 7.2, 8.8])
    p.add_argument("--vlim", type=float, default=2.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    font_used = configure_nature_style()
    base = args.base_dir
    pb_dir = args.pseudobulk_dir or (base / DEFAULT_PSEUDOBULK_REL)
    ci_dir = args.cell_index_dir or (base / DEFAULT_CELL_INDEX_REL)
    wl_path = args.gene_whitelist or (base / DEFAULT_WHITELIST_REL)
    mask_dir = resolve_dir(args.mask_dir, base, r"external_mouse_rsfmri\whitesell_2021_fmri_masks_ccfv3", DEFAULT_MASK_DIR_CANDIDATES)
    ccf_dir = resolve_dir(args.ccf_dir, base, r"external_mouse_rsfmri\allen_ccf_100um", DEFAULT_CCF_DIR_CANDIDATES)
    out_dir = args.output_dir or (base / DEFAULT_OUTPUT_REL)
    out_dir.mkdir(parents=True, exist_ok=True)

    ann_vol = read_nrrd_fortran(ccf_dir / "annotation_100.nrrd")
    tpl_path = ccf_dir / "average_template_100.nrrd"
    tpl_vol = read_nrrd_fortran(tpl_path) if tpl_path.exists() else None
    if ann_vol.shape != EXPECTED_CCF_SHAPE or (tpl_vol is not None and tpl_vol.shape != ann_vol.shape):
        raise ValueError("Unexpected CCF dimensions")
    if any(not (0 <= ap <= 13.1 and np.isclose(ap * 10, round(ap * 10))) for ap in args.ap_mm):
        raise ValueError("Choose AP coordinates on the 0.1-mm atlas grid within [0, 13.1]")
    cortex_vol = np.isin(ann_vol, cortex_labels(base / "BRAIN_P_release/data/allen_structure_tree.json"))

    comp_masks = {
        "comp_0": read_nrrd_fortran(locate_comp_nrrd(mask_dir, 0)) > 0,
        "comp_2": read_nrrd_fortran(locate_comp_nrrd(mask_dir, 2)) > 0,
    }
    keys = ["bin_x", "bin_y", "bin_z"]
    centers = pd.read_csv(base / DEFAULT_UNIFIED_CSV_REL, usecols=keys + [k + "_center" for k in comp_masks])
    checks = []
    for k, mask in comp_masks.items():
        if mask.shape != ann_vol.shape:
            raise ValueError(f"Unexpected {k} grid")
        ref = centers.dropna(subset=[k + "_center"])
        ijk = ref[keys].to_numpy(dtype=int).T * 2 + 1
        valid = np.all((ijk >= 0) & (ijk < np.array(mask.shape)[:, None]), axis=0)
        fit = (mask[tuple(ijk[:, valid])] == (ref[k + "_center"].to_numpy()[valid] > 0)).mean()
        checks.append(f"{k}: atlas bin-center agreement={fit:.6f}, compared bins={valid.sum()}")
        if not (fit >= .98):
            raise ValueError(checks[-1])
    comp_sdfs = {k: compute_sdf(v) for k, v in comp_masks.items()}

    df = load_animals_and_compute_loao(pb_dir, ci_dir, wl_path, comp_sdfs)

    fig_main, log1 = draw_main_slice_figure(df, ann_vol, tpl_vol, comp_masks, comp_sdfs, args.ap_mm, cortex_vol, vlim=args.vlim)
    p1 = save_all_formats(fig_main, "Fig2_DMN_brain_slices_main", out_dir)
    plt.close(fig_main)

    fig_anim, log2 = draw_by_animal_slice_figure(df, ann_vol, tpl_vol, comp_masks["comp_0"], args.ap_mm, cortex_vol, vlim=args.vlim)
    p2 = save_all_formats(fig_anim, "FigS2_DMN_brain_slices_by_animal", out_dir)
    plt.close(fig_anim)

    ver_log = [f"Font: {font_used}", f"Annotation: {ccf_dir / 'annotation_100.nrrd'}", f"Template: {tpl_path if tpl_vol is not None else 'none'}",
               f"Masks: {mask_dir}", f"Genes: {wl_path}", "AP in mm from anterior CCF grid origin, dorsal up; not bregma.",
               "Each score pixel is a projection of eligible 200-um bins from a +/-0.2 mm slab onto the central slice's Isocortex.",
               "Main b/c: within-animal mean, then equal mean of all 3 on their common support; other pixels are anatomical background.",
               "Within-animal SD scores; no smoothing, mirroring, missing-value imputation, or significance filtering."] + checks + log1 + log2
    (out_dir / "brain_slice_verification_report.txt").write_text("\n".join(ver_log) + "\n", encoding="utf-8")
    logger.info("Saved main slices: %s", p1["png"])
    logger.info("Saved by-animal slices: %s", p2["png"])


if __name__ == "__main__":
    main()
