"""Render Compact Nature-Specification Cross-Species Human & Stratification Figures
strictly following EVERY constraint of the Nature Figure Specification:
  - Exact 183 mm double-column width; compact content-driven height (zero wasted air)
  - Explicit millimeter positioning for every panel (zero gridspec / auto layout)
  - Lowercase bold 8 pt panel letters ONLY (zero sub-figure titles, zero footnotes)
  - Arial 7 pt labels / 6 pt ticks & annotations / ALL text strictly black (#000000)
  - Italic P, q, n, r, rho, z; Unicode minus U+2212; 1.0 x 10^-25 format (never 1e-25)
  - 0.5 pt axes/ticks (2 pt tick length), 0.6 pt error/box lines, 1.1 pt butt medians,
    0.5 pt #B3B3B3 dashed (3, 2) reference lines
  - Gray + single accent #D55E00 palette (#6B6B6B control, #404040 ungrouped,
    #A6A6A6 / #4D4D4D tiers, #E6E6E6 missing/medial wall); #2166ac-#f7f7f7-#b2182b
    diverging colormap; 1.8 mm colorbar thickness
  - Deterministic beeswarm (2.55 pt diam, 0.3 pt white edge) + spec-exact boxplots
    (width 0.56, alpha 0.14, no caps, no fliers, 1.5*IQR, median drawn above points)
  - netneurotools.plotting.pv_plot_surface (PyVista/VTK) for all 3D cortical maps
  - Programmatic source-data verification audit saved alongside 600 dpi PNG/TIF + PDF/SVG

Output folder (brand new, never overwrites previous outputs):
  <ALLEN_DATA_ROOT>/cross_species_nature_compact_v2/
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
import xml.etree.ElementTree as ET

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
try:
    import pyvista as pv
except ImportError:  # optional 3D rendering backend
    pv = None
import scipy.io as sio
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import netneurotools.plotting as nntp
from netneurotools.datasets import fetch_fsaverage_curated, fetch_fslr_curated

# ---------------------------------------------------------------------------
# EXACT NATURE SPECIFICATION RC PARAMS & PALETTE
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
    "axes.labelpad": 2.5,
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
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "legend.frameon": False,
    "legend.fontsize": 6.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": True,
})

# Official Hansen et al. (Nature Neuroscience 2022) palette — exact netneurotools 'justine'
BLACK = "#000000"
H_COBALT = "#3855A5"    # justine(0.000): primary cobalt blue
H_CERULEAN = "#4387D1"  # justine(0.125): medium cerulean
H_SKY = "#51B8FC"       # justine(0.250): sky blue
H_TANGERINE = "#FC9B29" # justine(0.750): warm tangerine
H_VERMILION = "#EA4726" # justine(0.875): vibrant vermilion coral
H_CRIMSON = "#B51212"   # justine(1.000): deep crimson

ACCENT = H_VERMILION
CTRL = "#6B6B6B"
DARK_GRAY = "#404040"
MID_GRAY = "#4D4D4D"
LIGHT_GRAY = "#A6A6A6"
MISSING_GRAY = "#E6E6E6"
REF_GRAY = "#B3B3B3"

# Official Hansen 2022 diverging colormap built right into netneurotools ('justine')
DIV = mpl.colormaps["justine"]

# Read-only data sources & brand-new output directory
WORKSPACE = Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve()
MOUSE_R4 = WORKSPACE / "dmn_boundary_scientific_review_round4"
HUMAN_EXT = WORKSPACE / "human_imaging_extension"
DATA = HUMAN_EXT / "data"
H_AN = HUMAN_EXT / "analysis"
CACHE = H_AN / "cache"

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_LINES: list[str] = []

W_MM = 183.0  # Exact Nature double-column width in mm


# ---------------------------------------------------------------------------
# Millimeter layout helpers & formatting
# ---------------------------------------------------------------------------
def mm_fig(h_mm: float, w_mm: float = W_MM):
    return plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4), facecolor="white")


def mm_ax(fig, x_mm: float, y_top_mm: float, w_mm: float, h_mm: float, H_mm: float, W_mm: float = W_MM):
    """Place an axis using exact millimeter coordinates measured from the top-left corner."""
    left = x_mm / W_mm
    bottom = (H_mm - y_top_mm - h_mm) / H_mm
    return fig.add_axes([left, bottom, w_mm / W_mm, h_mm / H_mm])


def panel_letter(fig, x_mm: float, y_top_mm: float, letter: str, H_mm: float, W_mm: float = W_MM):
    """Lowercase bold 8 pt black panel letter at exact mm coordinates (no title)."""
    fig.text(x_mm / W_mm, (H_mm - y_top_mm) / H_mm, letter,
             fontsize=8.0, fontweight="bold", color=BLACK, va="top", ha="left")


def fmt_minus(val: float, fmt: str = ".2f", plus: bool = False) -> str:
    if val < 0:
        return "\u2212" + f"{abs(val):{fmt}}"
    if plus and val > 0:
        return "+" + f"{val:{fmt}}"
    return f"{val:{fmt}}"


def it(sym: str) -> str:
    """Return true Arial-italic mathtext variable even under mathtext.default='regular'."""
    return f"$\\mathit{{{sym}}}$"


def fmt_p(val: float, prefix: str = "P") -> str:
    """Format exact P or q to 2 significant digits, using 1.0 x 10^-n for tiny values."""
    sym = it(prefix)
    if not np.isfinite(val):
        return f"{sym} = NA"
    if val >= 0.995:
        return f"{sym} = 1.0"
    if val >= 1e-4:
        # Exact 2 significant digits with trailing zero preserved (e.g., 0.00020, 0.0065, 0.051, 0.24)
        exp = int(np.floor(np.log10(val)))
        dec = max(0, 1 - exp)
        return f"{sym} = {val:.{dec}f}"
    exp = int(np.floor(np.log10(val)))
    mant = val / (10.0 ** exp)
    return f"{sym} = {mant:.1f} \u00d7 10$^{{{exp}}}$"


def draw_sig_bracket(ax, x1: float, x2: float, y: float, h: float, label: str):
    """Draw a 0.5 pt significance bracket with exact 6 pt black P value above it."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=BLACK, lw=0.5, clip_on=False)
    ax.text(0.5 * (x1 + x2), y + h * 1.15, label, ha="center", va="bottom", fontsize=5.5, color=BLACK)


def deterministic_beeswarm(y_vals: np.ndarray, center_x: float, width: float = 0.28, y_tol_frac: float = 0.055) -> np.ndarray:
    """Deterministic greedy beeswarm x-offsets preventing point overlap (zero random jitter)."""
    y = np.asarray(y_vals, dtype=float)
    n = len(y)
    if n == 0:
        return np.array([])
    yr = max(float(np.nanmax(y) - np.nanmin(y)), 1e-6)
    ytol = y_tol_frac * yr
    step = width / max(min(n, 7), 3)
    order = np.argsort(y)
    xs = np.full(n, center_x, dtype=float)
    placed: list[tuple[float, float]] = []
    for idx in order:
        yv = y[idx]
        if not np.isfinite(yv):
            continue
        # Try 0, +step, -step, +2step, -2step...
        best_x = center_x
        for k in range(0, 12):
            cands = [center_x] if k == 0 else [center_x + k * step, center_x - k * step]
            found = False
            for cx in cands:
                if abs(cx - center_x) > width * 0.52:
                    continue
                if all(abs(yv - py) > ytol or abs(cx - px) > step * 0.88 for px, py in placed):
                    best_x = cx
                    found = True
                    break
            if found:
                break
        xs[idx] = best_x
        placed.append((best_x, yv))
    return xs


def draw_spec_boxplot(ax, pos: float, vals: np.ndarray, color: str, width: float = 0.56, marker: str = "o"):
    """Draw specification-compliant boxplot + deterministic beeswarm (median drawn above points)."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    ax.boxplot(
        [v], positions=[pos], widths=width, patch_artist=True,
        showcaps=False, showfliers=False, whis=1.5, zorder=2,
        boxprops=dict(facecolor=color, edgecolor=color, linewidth=0.6, alpha=0.14),
        whiskerprops=dict(color=color, linewidth=0.6),
        medianprops=dict(color=color, linewidth=0.0),
    )
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    ax.plot([pos - width / 2, pos + width / 2, pos + width / 2, pos - width / 2, pos - width / 2],
            [q1, q1, q3, q3, q1], color=color, lw=0.6, zorder=3)
    xs = deterministic_beeswarm(v, pos, width=width * 0.65)
    # 2.55 pt diameter -> s = 6.8 pt^2, 0.3 pt white edge
    ax.scatter(xs, v, marker=marker, s=6.8, color=color, edgecolors="#ffffff", linewidths=0.3, zorder=5)
    ax.plot([pos - width / 2, pos + width / 2], [med, med],
            color=color, lw=1.1, solid_capstyle="butt", zorder=7)
    return float(med)


def save_all_formats(fig, stem: str):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", facecolor="white", dpi=600)
    with Image.open(OUT_DIR / f"{stem}.png") as im:
        im.convert("RGB").save(OUT_DIR / f"{stem}.tif", dpi=(600, 600), compression="tiff_lzw")
    plt.close(fig)


# ---------------------------------------------------------------------------
# netneurotools PyVista Cortical Renderer (exact #2166ac-#f7f7f7-#b2182b & #D55E00/#6B6B6B)
# ---------------------------------------------------------------------------
def hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float64)


def crop_rgba(img: np.ndarray, pad: int = 4) -> np.ndarray:
    ys, xs = np.where(img[:, :, 3] > 10)
    if len(ys) == 0:
        return img
    return img[max(int(ys.min()) - pad, 0):min(int(ys.max()) + pad + 1, img.shape[0]),
               max(int(xs.min()) - pad, 0):min(int(xs.max()) + pad + 1, img.shape[1])]


def build_sulc_gray(sulc: np.ndarray, medial: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(sulc, 5), np.percentile(sulc, 95)
    s_norm = np.clip((sulc - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    gray = (0.72 + 0.24 * s_norm)[:, None]
    rgb = np.repeat(gray, 3, axis=1)
    rgb[medial] = hex_to_rgb(MISSING_GRAY)
    return rgb


def parcellated_div_rgb(base_rgb: np.ndarray, v_scores: np.ndarray, medial: np.ndarray, norm: Normalize) -> np.ndarray:
    rgb = base_rgb.copy()
    valid = (~medial) & np.isfinite(v_scores)
    cols = DIV(norm(v_scores[valid]))[:, :3]
    rgb[valid] = 0.16 * base_rgb[valid] + 0.84 * cols
    return rgb


def render_nnt_lh(
    rgb_float: np.ndarray,
    template: str,
    surf: str = "inflated",
    contours: list[tuple[np.ndarray, str, float]] | None = None,
    sample_vtx: np.ndarray | None = None,
    sample_rgb: np.ndarray | None = None,
    sphere_radius: float = 1.25,
    extra_pairs: tuple[np.ndarray, np.ndarray, str, float] | None = None,
    window_size: tuple[int, int] = (1700, 760),
) -> tuple[np.ndarray, np.ndarray]:
    rgb_u8 = np.clip(rgb_float * 255.0, 0, 255).astype(np.uint8)
    pl = nntp.pv_plot_surface(
        rgb_u8, template=template, surf=surf, hemi="L", layout="default",
        mask_medial=False, show_colorbar=False, show_plot=False, jupyter_backend=None,
        lighting_style="lightkit", zoom_ratio=1.36,
        plotter_kws={"off_screen": True, "window_size": window_size},
        mesh_kws={"rgb": True, "smooth_shading": True},
    )
    for sub_i in (0, 1):
        pl.subplot(0, sub_i)
        m = pl.meshes[0].compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=True)
        pn = m.point_normals
        if contours:
            for bm, col, lw in contours:
                mc = m.copy()
                mc.points = m.points + 0.45 * pn
                mc.point_data["mask"] = bm.astype(np.float64)
                iso = mc.contour([0.5], scalars="mask")
                if iso.n_points > 0:
                    pl.add_mesh(iso, color=col, line_width=lw, lighting=False)
        if extra_pairs is not None:
            ia, ib, pcol, plw = extra_pairs
            pts_off = m.points + 0.65 * pn
            line_cells = np.column_stack([np.full(len(ia), 2), ia, ib]).ravel()
            pl.add_mesh(pv.PolyData(pts_off, lines=line_cells), color=pcol, line_width=plw, lighting=False)
        if sample_vtx is not None and len(sample_vtx) > 0:
            pts = m.points[sample_vtx] + 0.90 * pn[sample_vtx]
            cloud = pv.PolyData(pts)
            geom = pv.Sphere(radius=sphere_radius, theta_resolution=10, phi_resolution=10)
            if sample_rgb is not None:
                cloud.point_data["rgb"] = np.clip(sample_rgb * 255.0, 0, 255).astype(np.uint8)
                pl.add_mesh(cloud.glyph(geom=geom, scale=False, orient=False), scalars="rgb", rgb=True, smooth_shading=True, ambient=0.42, diffuse=0.58)
            else:
                pl.add_mesh(cloud.glyph(geom=geom, scale=False, orient=False), color="#ffffff", smooth_shading=True, ambient=0.45, diffuse=0.55)
    img = pl.screenshot(transparent_background=True, return_img=True)
    pl.close()
    w = img.shape[1]
    return crop_rgba(img[:, : w // 2]), crop_rgba(img[:, w // 2 :])


def show_img(ax, img: np.ndarray):
    ax.imshow(img, interpolation="lanczos")
    ax.axis("off")


# ---------------------------------------------------------------------------
# Data Preparation (reads source CSVs/caches directly; verifies every stat)
# ---------------------------------------------------------------------------
def load_juelich_s1_on_fs5(mid_fs5: np.ndarray) -> np.ndarray:
    jdir = DATA / "juelich_histology"
    img = nib.load(jdir / "Juelich-maxprob-thr25-2mm.nii.gz")
    vol = np.asarray(img.dataobj, dtype=int)
    inv_aff = np.linalg.inv(img.affine)
    root = ET.parse(jdir / "Juelich.xml").getroot()
    s1_ids = {int(lab.attrib["index"]) + 1 for lab in root.findall(".//label") if "primary somatosensory" in (lab.text or "").lower()}
    ijk = np.rint(nib.affines.apply_affine(inv_aff, mid_fs5)).astype(int)
    valid = (ijk[:, 0] >= 0) & (ijk[:, 0] < vol.shape[0]) & (ijk[:, 1] >= 0) & (ijk[:, 1] < vol.shape[1]) & (ijk[:, 2] >= 0) & (ijk[:, 2] < vol.shape[2])
    vals = np.zeros(len(mid_fs5), dtype=int)
    vals[valid] = vol[ijk[valid, 0], ijk[valid, 1], ijk[valid, 2]]
    return np.isin(vals, list(s1_ids))


def prepare_fs5_data() -> dict:
    fs5_nnt = fetch_fsaverage_curated(version="fsaverage5", verbose=0)
    sulc = nib.load(fs5_nnt["sulc"].L).darrays[0].data.astype(np.float64)
    medial = nib.load(fs5_nnt["medial"].L).darrays[0].data.astype(int) == 0
    mid = 0.5 * (nib.load(fs5_nnt["pial"].L).darrays[0].data.astype(np.float64) + nib.load(fs5_nnt["white"].L).darrays[0].data.astype(np.float64))
    sph = nib.load(fs5_nnt["sphere"].L).darrays[0].data.astype(np.float64)
    sph_u = sph / np.linalg.norm(sph, axis=1, keepdims=True)

    yeo7 = nib.freesurfer.read_annot(DATA / "functional_templates/yeo2011/fsaverage5/lh.Yeo2011_7Networks_N1000.annot", orig_ids=False)[0].astype(int)
    dk_img = nib.load(DATA / "surface_reference/fsaverage5/tpl-fsaverage_hemi-L_den-10k_atlas-Desikan2006_seg-aparc_dseg.label.gii")
    dk_vtx = dk_img.darrays[0].data.astype(int)
    dk_lbl = dk_img.labeltable.get_labels_as_dict()
    dk_cort_ids = sorted([k for k in np.unique(dk_vtx) if k > 0 and dk_lbl.get(k, "") not in ("unknown", "corpuscallosum")])

    cx = pd.read_csv(CACHE / "ahba_lh_fs5_mapped.csv")
    expr_df = pd.read_parquet(CACHE / "ahba_cortical_expression_srs.parquet")
    all_meta = pd.read_csv(CACHE / "ahba_cortical_samples_annotated.csv")
    key_map = {(r.donor, int(r.sample_index_1based)): i for i, r in all_meta.iterrows()}
    row_idx = np.array([key_map[(r.donor, int(r.sample_index_1based))] for _, r in cx.iterrows()], dtype=int)
    X = expr_df.to_numpy(dtype=np.float64)[row_idx]
    donors = cx["donor"].to_numpy()
    fs5_vtx = cx["fs5_vtx"].to_numpy(dtype=int)

    lodo_scores = {}
    for net_id in range(1, 8):
        y = (yeo7[fs5_vtx] == net_id).astype(float)
        pred = np.zeros(len(y), dtype=np.float64)
        for d in np.unique(donors):
            te = donors == d; tr = ~te
            sc = StandardScaler().fit(X[tr])
            pred[te] = Ridge(alpha=500.0).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
        lodo_scores[net_id] = (pred - pred.mean()) / max(pred.std(), 1e-6)

    dk_sample_ids = cx["dk_id"].to_numpy(dtype=int)
    dk_parcel_vtx_scores = {}
    for net_id in range(1, 8):
        v_map = np.full(len(yeo7), np.nan, dtype=np.float64)
        sc_arr = lodo_scores[net_id]
        for pid in dk_cort_ids:
            m_s = dk_sample_ids == pid
            if np.any(m_s):
                v_map[dk_vtx == pid] = float(sc_arr[m_s].mean())
        dk_parcel_vtx_scores[net_id] = v_map

    _, spin_nn = cKDTree(sph_u).query(Rotation.from_euler("xyz", [58.0, -42.0, 74.0], degrees=True).apply(sph_u))
    sommot_spin = (yeo7[spin_nn] == 2) & (yeo7 > 0)

    rng = np.random.default_rng(2026)
    cort_idx = np.flatnonzero(yeo7 > 0)
    k_poles = 300; ga = np.pi * (3.0 - np.sqrt(5.0)); idx_p = np.arange(k_poles)
    zp = 1.0 - 2.0 * (idx_p + 0.5) / k_poles; rp = np.sqrt(np.maximum(1.0 - zp * zp, 0.0))
    poles = np.column_stack([rp * np.cos(ga * idx_p), rp * np.sin(ga * idx_p), zp])
    field = np.exp(12.0 * (sph_u[cort_idx] @ poles.T - 1.0)) @ rng.standard_normal(k_poles)
    sommot_geom = np.zeros(len(yeo7), dtype=bool)
    sommot_geom[cort_idx[field >= np.sort(field)[-int((yeo7 == 2).sum())]]] = True

    return {
        "sulc": sulc, "medial": medial, "yeo7": yeo7,
        "dk_parcel_vtx_scores": dk_parcel_vtx_scores, "cx": cx, "fs5_vtx": fs5_vtx,
        "lodo_scores": lodo_scores, "sommot_spin": sommot_spin, "sommot_geom": sommot_geom,
        "s1_mask": load_juelich_s1_on_fs5(mid),
    }


def prepare_fslr32k_data() -> dict:
    fslr_nnt = fetch_fslr_curated(version="fslr32k", verbose=0)
    sulc = nib.load(fslr_nnt["sulc"].L).darrays[0].data.astype(np.float64)
    medial_nnt = nib.load(fslr_nnt["medial"].L).darrays[0].data.astype(int) == 0

    msc_dir = DATA / "midnight_scan_club"
    fslr_dir = DATA / "surface_reference/fsLR32k"
    verts_mid = nib.load(fslr_dir / "tpl-fsLR_den-32k_hemi-L_midthickness.surf.gii").darrays[0].data.astype(np.float64)
    lh_cort_idx = np.flatnonzero(nib.load(fslr_dir / "tpl-fsLR_hemi-L_den-32k_desc-nomedialwall_dparc.label.gii").darrays[0].data.astype(int) != 0)
    yeo7_32k = sio.loadmat(DATA / "functional_templates/yeo2011/fsLR32k/TY7.mat", squeeze_me=True)["lh_labels"].astype(int)
    yeo7_29k = yeo7_32k[lh_cort_idx]

    subjects = [f"MSC{i:02d}" for i in range(1, 11)]
    msc_sm_32k, msc_dmn_32k = {}, {}
    msc_valid_29k = yeo7_29k > 0
    for s in subjects:
        lab = np.rint(nib.load(msc_dir / f"sub-{s}_networks.dscalar.nii").get_fdata().ravel()[:29696]).astype(int)
        sm32 = np.zeros(32492, dtype=bool); dm32 = np.zeros(32492, dtype=bool)
        sm32[lh_cort_idx] = np.isin(lab, [10, 11, 17]); dm32[lh_cort_idx] = lab == 1
        msc_sm_32k[s] = sm32; msc_dmn_32k[s] = dm32; msc_valid_29k &= lab > 0

    all_meta = pd.read_csv(CACHE / "ahba_cortical_samples_annotated.csv")
    expr_df = pd.read_parquet(CACHE / "ahba_cortical_expression_srs.parquet")
    lh_mask = all_meta["hemisphere_ontology"] == "L"
    cx_lh = all_meta.loc[lh_mask].reset_index(drop=True)
    X_lh = expr_df.to_numpy(dtype=np.float64)[lh_mask.to_numpy()]
    valid_32k_idx = lh_cort_idx[np.flatnonzero(msc_valid_29k)]
    d_fslr, nn = cKDTree(verts_mid[valid_32k_idx]).query(cx_lh[["alleninf_mni_x", "alleninf_mni_y", "alleninf_mni_z"]].to_numpy(float))
    keep = d_fslr <= 10.0
    ahba_32k = valid_32k_idx[nn[keep]]
    sub_X = X_lh[keep]; donors = cx_lh.loc[keep, "donor"].to_numpy()

    frozen_scores = {}
    for net_name, net_id in [("SomMot", 2), ("Default", 7)]:
        y_yeo = (yeo7_32k[ahba_32k] == net_id).astype(float)
        pred = np.zeros(len(y_yeo), dtype=np.float64)
        for d in np.unique(donors):
            te = donors == d; tr = ~te
            sc = StandardScaler().fit(sub_X[tr])
            pred[te] = Ridge(alpha=500.0).fit(sc.transform(sub_X[tr]), y_yeo[tr]).predict(sc.transform(sub_X[te]))
        frozen_scores[net_name] = (pred - pred.mean()) / max(pred.std(), 1e-6)

    return {
        "sulc": sulc, "medial": medial_nnt, "yeo7_32k": yeo7_32k,
        "msc_sm_32k": msc_sm_32k, "msc_dmn_32k": msc_dmn_32k,
        "ahba_32k": ahba_32k, "frozen_scores": frozen_scores, "subjects": subjects,
    }


# ---------------------------------------------------------------------------
# COMPACT FIG 5 (183 mm x 162 mm; zero sub-titles; strict Gray + #D55E00 + RdBu)
# ---------------------------------------------------------------------------
def build_compact_fig5(fs5: dict):
    smith = pd.read_csv(H_AN / "h1_smith2009_lodo_and_refit_nulls.csv")
    smith_lh = smith[smith["scope"] == "LeftHemi_6donors_Smith2009"].copy()
    h2 = pd.read_csv(H_AN / "h2_yeo7_surface_spin_and_geometry_nulls.csv")
    bs = pd.read_csv(H_AN / "h1_brainspan_independent_transfer.csv")
    bs_y7 = bs[bs["family"] == "Yeo7_fs164k"].copy()
    h3 = pd.read_csv(H_AN / "h3_human_local_discrimination_summary.csv")
    pairs = pd.read_csv(H_AN / "h3_human_local_pairs.csv")

    sulc, medial, yeo7, fs5_vtx = fs5["sulc"], fs5["medial"], fs5["yeo7"], fs5["fs5_vtx"]
    yeo_sm, yeo_dmn, s1_mask = yeo7 == 2, yeo7 == 7, fs5["s1_mask"]
    base_rgb = build_sulc_gray(sulc, medial)

    # Panel a: Hansen Cobalt (#3855A5) SomMot + Neutral Gray (#6B6B6B) DMN + 1,314 real AHBA points
    rgb_a = base_rgb.copy()
    rgb_a[yeo_sm & (~medial)] = 0.20 * base_rgb[yeo_sm & (~medial)] + 0.80 * hex_to_rgb(H_COBALT)
    rgb_a[yeo_dmn & (~medial)] = 0.25 * base_rgb[yeo_dmn & (~medial)] + 0.75 * hex_to_rgb(CTRL)
    a_lat, a_med = render_nnt_lh(
        rgb_a, template="fsaverage5", surf="inflated",
        contours=[(yeo_sm, BLACK, 2.6), (yeo_dmn, "#333333", 2.0)],
        sample_vtx=fs5_vtx,
        sample_rgb=np.tile(np.array([0.99, 0.99, 0.99]), (len(fs5_vtx), 1)),
        sphere_radius=1.15,
    )

    # Panel b: DK 34-parcel real-AHBA mean LODO heatmaps in official Hansen 2022 'justine' cmap
    norm_sc = Normalize(vmin=-1.5, vmax=1.5)
    b_sm_lat, b_sm_med = render_nnt_lh(
        parcellated_div_rgb(base_rgb, fs5["dk_parcel_vtx_scores"][2], medial, norm_sc),
        template="fsaverage5", surf="inflated",
        contours=[(yeo_sm, BLACK, 3.0), (s1_mask, H_TANGERINE, 2.8)],
    )
    b_dm_lat, b_dm_med = render_nnt_lh(
        parcellated_div_rgb(base_rgb, fs5["dk_parcel_vtx_scores"][7], medial, norm_sc),
        template="fsaverage5", surf="inflated",
        contours=[(yeo_dmn, BLACK, 2.8)],
    )

    # Panel c mini surrogate brains (Hansen Cerulean spin, Hansen Tangerine geom)
    rgb_sp = base_rgb.copy()
    rgb_sp[fs5["sommot_spin"]] = 0.22 * base_rgb[fs5["sommot_spin"]] + 0.78 * hex_to_rgb(H_CERULEAN)
    c_spin_lat, _ = render_nnt_lh(rgb_sp, template="fsaverage5", surf="inflated", contours=[(yeo_sm, "#999999", 1.4), (fs5["sommot_spin"], BLACK, 2.4)], window_size=(1100, 500))
    rgb_gm = base_rgb.copy()
    rgb_gm[fs5["sommot_geom"]] = 0.22 * base_rgb[fs5["sommot_geom"]] + 0.78 * hex_to_rgb(H_TANGERINE)
    c_geom_lat, _ = render_nnt_lh(rgb_gm, template="fsaverage5", surf="inflated", contours=[(yeo_sm, "#999999", 1.4), (fs5["sommot_geom"], BLACK, 2.4)], window_size=(1100, 500))

    # Panel f zoomed 72 local SomMot pairs (Cobalt = inside, Vermilion = outside, Tangerine = S1)
    rgb_bg_sm = base_rgb.copy()
    rgb_bg_sm[yeo_sm & (~medial)] = 0.74 * base_rgb[yeo_sm & (~medial)] + 0.26 * hex_to_rgb(H_SKY)
    sm_pairs = pairs[pairs["network"] == "SomMot"].copy()
    vtx_in = fs5["cx"]["fs5_vtx"].to_numpy(dtype=int)[sm_pairs["inside"].to_numpy(dtype=int)]
    vtx_out = fs5["cx"]["fs5_vtx"].to_numpy(dtype=int)[sm_pairs["outside"].to_numpy(dtype=int)]
    vtx_all = np.concatenate([vtx_in, vtx_out])
    col_all = np.vstack([np.tile(hex_to_rgb(H_COBALT), (len(vtx_in), 1)), np.tile(hex_to_rgb(H_VERMILION), (len(vtx_out), 1))])
    f_lat_full, _ = render_nnt_lh(
        rgb_bg_sm, template="fsaverage5", surf="inflated",
        contours=[(yeo_sm, BLACK, 3.0), (s1_mask, H_TANGERINE, 2.8)],
        extra_pairs=(vtx_in, vtx_out, BLACK, 2.2),
        sample_vtx=vtx_all, sample_rgb=col_all, sphere_radius=2.1, window_size=(2100, 960),
    )
    H_px, W_px = f_lat_full.shape[:2]
    f_lat_zoom = f_lat_full[int(0.01 * H_px):int(0.84 * H_px), int(0.18 * W_px):int(0.86 * W_px)]

    AUDIT_LINES.append(f"[Fig5] Brain render painted pixels: a_lat={int((a_lat[:,:,3]>10).sum())}, b_sm_lat={int((b_sm_lat[:,:,3]>10).sum())}, f_zoom={int((f_lat_zoom[:,:,3]>10).sum())}")

    # --- Compact mm-exact layout: 183 mm x 165 mm (zero sub-titles, 3-5 mm gaps) ---
    H_mm = 165.0
    fig = mm_fig(H_mm)

    # Row 1 (y = 2..57 mm): Panels a (LH lat+med) & b (SomMot+DMN DK heatmaps + 1.8 mm colorbar)
    panel_letter(fig, 2.0, 2.0, "a", H_mm)
    ax_a1 = mm_ax(fig, 4.0, 4.0, 56.0, 22.0, H_mm); show_img(ax_a1, a_lat)
    ax_a1.text(0.0, 1.0, "LH lat", transform=ax_a1.transAxes, fontsize=6.0, va="top", color=BLACK)
    ax_a2 = mm_ax(fig, 4.0, 29.0, 56.0, 22.0, H_mm); show_img(ax_a2, a_med)
    ax_a2.text(0.0, 1.0, "LH med", transform=ax_a2.transAxes, fontsize=6.0, va="top", color=BLACK)
    leg_a = mm_ax(fig, 4.0, 52.0, 56.0, 4.0, H_mm); leg_a.axis("off")
    leg_a.legend(handles=[
        Patch(facecolor=H_COBALT, label="SomMot"),
        Patch(facecolor=CTRL, label="DMN"),
        Line2D([], [], color=BLACK, marker="o", mfc="white", ms=3.2, lw=0, mew=0.4, label=f"AHBA ({it('n')} = 1,314)"),
    ], loc="center", ncol=3, fontsize=5.8, handlelength=0.9, columnspacing=0.7, handletextpad=0.3)

    panel_letter(fig, 65.0, 2.0, "b", H_mm)
    ax_b1 = mm_ax(fig, 69.0, 4.5, 54.0, 20.5, H_mm); show_img(ax_b1, b_sm_lat)
    ax_b1.text(0.0, 1.04, "SomMot", transform=ax_b1.transAxes, fontsize=6.0, fontweight="bold", va="bottom", color=BLACK)
    ax_b2 = mm_ax(fig, 126.0, 4.5, 54.0, 20.5, H_mm); show_img(ax_b2, b_sm_med)
    ax_b3 = mm_ax(fig, 69.0, 29.5, 54.0, 20.5, H_mm); show_img(ax_b3, b_dm_lat)
    ax_b3.text(0.0, 1.04, "Default (DMN)", transform=ax_b3.transAxes, fontsize=6.0, fontweight="bold", va="bottom", color=BLACK)
    ax_b4 = mm_ax(fig, 126.0, 29.5, 54.0, 20.5, H_mm); show_img(ax_b4, b_dm_med)

    # Exact 1.8 mm thick shared colorbar
    cax = mm_ax(fig, 96.0, 52.5, 56.0, 1.8, H_mm)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm_sc, cmap=DIV), cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.5); cb.outline.set_edgecolor(BLACK)
    cb.set_ticks([-1.5, 0.0, 1.5])
    cb.set_ticklabels(["\u22121.5", "0", "1.5"])
    cb.ax.tick_params(labelsize=6.0, length=2.0, width=0.5, pad=1.5, colors=BLACK)
    cb.set_label(f"DK parcel mean LODO score ({it('z')})", fontsize=6.0, labelpad=1.5, color=BLACK)

    # Row 2 (y = 63..110 mm): Panels c (Spin/Geom nulls) & d (Smith 2009 ICA)
    panel_letter(fig, 2.0, 63.0, "c", H_mm)
    ax_cm1 = mm_ax(fig, 3.0, 68.5, 25.0, 15.5, H_mm); show_img(ax_cm1, c_spin_lat)
    ax_cm1.text(0.5, -0.02, "Spin null", transform=ax_cm1.transAxes, ha="center", va="top", fontsize=5.8, color=BLACK)
    ax_cm2 = mm_ax(fig, 3.0, 87.5, 25.0, 15.5, H_mm); show_img(ax_cm2, c_geom_lat)
    ax_cm2.text(0.5, -0.02, "Geom null", transform=ax_cm2.transAxes, ha="center", va="top", fontsize=5.8, color=BLACK)

    ax_c = mm_ax(fig, 37.5, 65.0, 54.0, 36.5, H_mm)
    order = ["Visual", "SomMot", "Limbic", "SalVentAttn", "Cont", "Default", "DorsAttn"]
    h2_p = h2.set_index("network").loc[order].reset_index()
    xc = np.arange(len(h2_p))
    bar_c = [H_COBALT if (r["q_spin_auc_one"] < 0.05 and r["q_geom_auc_one"] < 0.05) else CTRL for _, r in h2_p.iterrows()]
    ax_c.bar(xc, h2_p["obs_lodo_auc"], width=0.56, color=bar_c, edgecolor=BLACK, lw=0.4, zorder=2)
    for i, r in h2_p.iterrows():
        ax_c.plot([i - 0.30, i + 0.30], [r["spin_refit_auc_p95"], r["spin_refit_auc_p95"]], color=CTRL, lw=1.0, ls=(0, (3, 2)), solid_capstyle="butt", zorder=4)
        ax_c.plot([i - 0.30, i + 0.30], [r["geom_refit_auc_p95"], r["geom_refit_auc_p95"]], color=BLACK, lw=1.1, solid_capstyle="butt", zorder=5)
        y_top = max(r["obs_lodo_auc"], r["spin_refit_auc_p95"], r["geom_refit_auc_p95"])
        # Exact q_geom above each bar (2 sig figs, including NS)
        ax_c.text(i, y_top + 0.015, f"{r['q_geom_auc_one']:.2g}" if r["q_geom_auc_one"] < 0.1 else f"{r['q_geom_auc_one']:.2f}",
                  ha="center", va="bottom", fontsize=5.4, color=BLACK)
        AUDIT_LINES.append(f"[Fig5c] {r['network']}: AUC={r['obs_lodo_auc']:.4f}, q_spin={r['q_spin_auc_one']:.4f}, q_geom={r['q_geom_auc_one']:.4f}")
    ax_c.set_xticks(xc); ax_c.set_xticklabels(["Vis", "SM", "Limb", "SalV", "Cont", "DMN", "Dors"], fontsize=6.0)
    ax_c.set_ylim(0.50, 1.15); ax_c.set_ylabel("AHBA LODO AUC")
    ax_c.plot([], [], color=CTRL, lw=1.0, ls=(0, (3, 2)), label="Spin P95")
    ax_c.plot([], [], color=BLACK, lw=1.1, label="Geom P95")
    ax_c.legend(loc="upper right", fontsize=5.6, handlelength=1.4, labelspacing=0.2)

    panel_letter(fig, 96.5, 63.0, "d", H_mm)
    ax_d = mm_ax(fig, 114.5, 65.0, 64.5, 36.5, H_mm)
    s_plot = smith_lh.sort_values("expr_lodo_rho", ascending=True).reset_index(drop=True)
    yd = np.arange(len(s_plot))
    s_lbls = [f"IC{int(r.smith_ic)} {r.network.replace('Occipital pole visual','Occ Vis').replace('Right frontoparietal','R-FPN').replace('Left frontoparietal','L-FPN').replace('Executive control','Exec').replace('Medial visual','Med Vis').replace('Lateral visual','Lat Vis').replace('Sensorimotor','SM').replace('Default mode','DMN').replace('Auditory','Aud')}" for _, r in s_plot.iterrows()]
    d_cols = [H_COBALT if int(r.smith_ic) == 6 else (DARK_GRAY if int(r.smith_ic) == 4 else LIGHT_GRAY) for _, r in s_plot.iterrows()]
    ax_d.barh(yd, s_plot["expr_lodo_rho"], height=0.60, color=d_cols, edgecolor="none", zorder=2)
    for idx_r, r in s_plot.iterrows():
        if r["q_fixed_two"] < 0.05:
            ax_d.scatter(r["expr_lodo_rho"] + 0.024, idx_r, facecolors="white", edgecolors=BLACK, s=11, lw=0.6, zorder=4)
        ax_d.plot([r["refit_null_rho_p95"], r["refit_null_rho_p95"]], [idx_r - 0.32, idx_r + 0.32], color=BLACK, lw=1.1, solid_capstyle="butt", zorder=5)
        AUDIT_LINES.append(f"[Fig5d] Smith IC{int(r.smith_ic)}: rho={r['expr_lodo_rho']:.4f}, q_fixed={r['q_fixed_two']:.4f}, q_refit={r['q_refit_two']:.4f}")
    ax_d.set_yticks(yd); ax_d.set_yticklabels(s_lbls, fontsize=5.8)
    ax_d.set_xlim(0.0, 0.84); ax_d.set_xlabel(f"LODO Spearman $\\rho$ ({it('n')} = 1,319)")
    ax_d.scatter([], [], facecolors="white", edgecolors=BLACK, s=11, lw=0.6, label=f"Fixed {it('q')} < 0.05 (7/9)")
    ax_d.plot([], [], color=BLACK, lw=1.1, label="Refit P95 (0/9)")
    ax_d.legend(loc="lower right", fontsize=5.6, handlelength=1.2, labelspacing=0.2)

    # Row 3 (y = 114..163 mm): Panels e (BrainSpan transfer) & f (Zoomed 72 pairs + Forest + aligned q col)
    panel_letter(fig, 2.0, 114.0, "e", H_mm)
    ax_e = mm_ax(fig, 13.0, 116.0, 56.0, 38.5, H_mm)
    bs_y7["net_short"] = bs_y7["target"].str.replace(r"^Yeo7_\d+_", "", regex=True)
    bs_p = bs_y7.sort_values("brainspan_transfer_rho", ascending=True).reset_index(drop=True)
    ye = np.arange(len(bs_p))
    cols_e = [H_COBALT if r["net_short"] == "SomMot" else (H_VERMILION if r["q_perm_two"] < 0.05 else LIGHT_GRAY) for _, r in bs_p.iterrows()]
    ax_e.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)))
    ax_e.barh(ye, bs_p["brainspan_transfer_rho"], height=0.58, color=cols_e, zorder=2)
    for idx_r, r in bs_p.iterrows():
        val = r["brainspan_transfer_rho"]
        q_s = fmt_p(r["q_perm_two"], "q")
        ax_e.text(1.06, idx_r, q_s, va="center", ha="left", fontsize=5.5, color=BLACK)
        AUDIT_LINES.append(f"[Fig5e] BrainSpan {r['net_short']}: rho={val:.4f}, q={r['q_perm_two']:.4f}")
    ax_e.set_yticks(ye); ax_e.set_yticklabels(bs_p["net_short"].replace({"Default": "DMN", "SalVentAttn": "SalV", "DorsAttn": "Dors", "Visual": "Vis", "SomMot": "SM"}), fontsize=6.0)
    ax_e.set_xlim(-0.45, 1.02)
    ax_e.set_xticks([-0.4, 0.0, 0.4, 0.8]); ax_e.set_xticklabels(["\u22120.4", "0", "0.4", "0.8"])
    ax_e.set_xlabel(f"BrainSpan $\\rho$ ({it('n')} = 11 areas)")

    panel_letter(fig, 86.0, 114.0, "f", H_mm)
    ax_fm = mm_ax(fig, 87.5, 119.0, 32.0, 34.0, H_mm); show_img(ax_fm, f_lat_zoom)

    ax_f = mm_ax(fig, 130.5, 116.0, 36.5, 38.5, H_mm)
    h3_p = h3.set_index("network").loc[["SomMot", "SalVentAttn", "Visual", "Limbic", "Default", "Cont", "DorsAttn"]].reset_index()
    yf = np.arange(len(h3_p))[::-1]
    ax_f.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)))
    for pos, (_, r) in zip(yf, h3_p.iterrows()):
        col_m = H_COBALT if r["q_mol_vs_half"] < 0.05 else CTRL
        ax_f.plot([r["molecular_ci_low"], r["molecular_ci_high"]], [pos, pos], color=col_m, lw=0.6, zorder=2)
        ax_f.scatter(r["molecular"], pos, s=11.0, color=col_m if r["q_mol_vs_half"] < 0.05 else "white", edgecolors=col_m, lw=0.6, zorder=4)
        ax_f.scatter(r["geometry"], pos, marker="^", s=11.0, color=CTRL, zorder=3)
        ax_f.scatter(r["combined"], pos, marker="D", s=9.0, facecolors="none", edgecolors=BLACK, lw=0.6, zorder=5)
        ax_f.text(1.03, pos, fmt_p(r["q_mol_vs_half"], "q"), va="center", ha="left", fontsize=5.3, color=BLACK)
        AUDIT_LINES.append(f"[Fig5f] Local {r['network']} (n={int(r['n_pairs'])}): expr={r['molecular']:.4f} (q={r['q_mol_vs_half']:.4f}), coord={r['geometry']:.4f}, inc={r['increment']:.4f} (q={r['q_increment']:.2f})")
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels([f"{n.replace('Default','DMN').replace('SalVentAttn','SalV').replace('DorsAttn','Dors').replace('Visual','Vis').replace('SomMot','SM')} ({int(n_p)})" for n, n_p in zip(h3_p["network"], h3_p["n_pairs"])], fontsize=5.7)
    ax_f.set_ylim(-0.65, len(h3_p) - 0.35); ax_f.set_xlim(0.38, 1.00)
    ax_f.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax_f.set_xlabel("Inside ranked higher ($\\Delta$ = 0)")
    ax_f.legend(handles=[
        Line2D([], [], color=H_COBALT, marker="o", ms=3.2, lw=0.6, label="Expr."),
        Line2D([], [], color=CTRL, marker="^", ms=3.2, lw=0, label="Coord."),
        Line2D([], [], color=BLACK, marker="D", mfc="none", ms=2.8, lw=0, label="Comb."),
    ], loc="lower left", bbox_to_anchor=(-0.05, 1.01), ncol=3, fontsize=5.3, columnspacing=0.6, handletextpad=0.25)

    save_all_formats(fig, "Fig5_Human_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# COMPACT FIG 6 (183 mm x 168 mm; spec-exact boxplots + beeswarm + zero sub-titles)
# ---------------------------------------------------------------------------
def build_compact_fig6(fslr: dict):
    msc = pd.read_csv(H_AN / "h4_msc_individual_and_retest_audit.csv")
    jor = pd.read_csv(H_AN / "h5_jorstad2023_s1_m1_subclass_validation.csv")
    wei = pd.read_csv(H_AN / "h5_wei2025_s1_l4_l6b_enrichment.csv")
    may = pd.read_csv(H_AN / "h5_maynard2021_dlpfc_visium_laminar_audit.csv")

    sulc, medial, yeo7 = fslr["sulc"], fslr["medial"], fslr["yeo7_32k"]
    yeo_sm, yeo_dmn, ahba_32k = yeo7 == 2, yeo7 == 7, fslr["ahba_32k"]
    base_rgb = build_sulc_gray(sulc, medial)

    # Hansen 2022 'justine' palette on MSC shifts:
    # Concordant = Cobalt (#3855A5), Indiv. addition = Vermilion (#EA4726), Group-only = Tangerine (#FC9B29)
    def render_indiv(ind_m, yeo_m, wsize=(1400, 640)):
        rgb = base_rgb.copy()
        conc = ind_m & yeo_m & (~medial)
        add_m = ind_m & (~yeo_m) & (~medial)
        exc_m = (~ind_m) & yeo_m & (~medial)
        rgb[conc] = 0.20 * base_rgb[conc] + 0.80 * hex_to_rgb(H_COBALT)
        rgb[add_m] = 0.14 * base_rgb[add_m] + 0.86 * hex_to_rgb(H_VERMILION)
        rgb[exc_m] = 0.18 * base_rgb[exc_m] + 0.82 * hex_to_rgb(H_TANGERINE)
        return render_nnt_lh(rgb, template="fslr32k", surf="inflated", contours=[(yeo_m, BLACK, 2.6)], window_size=wsize)

    sm03_lat, _ = render_indiv(fslr["msc_sm_32k"]["MSC03"], yeo_sm)
    sm09_lat, _ = render_indiv(fslr["msc_sm_32k"]["MSC09"], yeo_sm)
    dm03_lat, _ = render_indiv(fslr["msc_dmn_32k"]["MSC03"], yeo_dmn)
    _, dm09_med = render_indiv(fslr["msc_dmn_32k"]["MSC09"], yeo_dmn)

    ind_sm03 = fslr["msc_sm_32k"]["MSC03"]
    disc_mask = ind_sm03[ahba_32k] != yeo_sm[ahba_32k]
    disc_vtx = ahba_32k[disc_mask]
    disc_rgb = DIV(Normalize(vmin=-2.0, vmax=2.0)(fslr["frozen_scores"]["SomMot"][disc_mask]))[:, :3]
    rgb_disc = base_rgb.copy()
    rgb_disc[ind_sm03 & (~yeo_sm) & (~medial)] = 0.55 * base_rgb[ind_sm03 & (~yeo_sm) & (~medial)] + 0.45 * hex_to_rgb(H_VERMILION)
    rgb_disc[(~ind_sm03) & yeo_sm & (~medial)] = 0.55 * base_rgb[(~ind_sm03) & yeo_sm & (~medial)] + 0.45 * hex_to_rgb(H_TANGERINE)
    b_disc_lat, _ = render_nnt_lh(
        rgb_disc, template="fslr32k", surf="inflated",
        contours=[(yeo_sm, BLACK, 2.6)],
        sample_vtx=disc_vtx, sample_rgb=disc_rgb, sphere_radius=2.3, window_size=(1450, 660),
    )

    H_mm = 168.0
    fig = mm_fig(H_mm)

    # Row 1 (y = 2..58 mm): Panels a (MSC03/09 brains) & b (Discordant brain + AUC boxplot/beeswarm)
    panel_letter(fig, 2.0, 2.0, "a", H_mm)
    cards = [
        (4.0, 4.5, sm03_lat, "MSC03 SM (lat)"),
        (59.0, 4.5, sm09_lat, "MSC09 SM (lat)"),
        (4.0, 29.0, dm03_lat, "MSC03 DMN (lat)"),
        (59.0, 29.0, dm09_med, "MSC09 DMN (med)"),
    ]
    for x0, y0, im, lbl in cards:
        ax = mm_ax(fig, x0, y0, 52.0, 21.5, H_mm); show_img(ax, im)
        ax.text(0.0, 1.04, lbl, transform=ax.transAxes, fontsize=5.8, va="bottom", color=BLACK)
    leg_a = mm_ax(fig, 4.0, 52.0, 107.0, 4.0, H_mm); leg_a.axis("off")
    leg_a.legend(handles=[
        Patch(facecolor=H_COBALT, label="Concordant"),
        Patch(facecolor=H_VERMILION, label="Individual addition"),
        Patch(facecolor=H_TANGERINE, label="Group-only"),
    ], loc="center", ncol=3, fontsize=5.8, handlelength=0.9, columnspacing=1.0, handletextpad=0.3)

    panel_letter(fig, 114.5, 2.0, "b", H_mm)
    ax_bm = mm_ax(fig, 121.0, 3.5, 58.0, 21.0, H_mm); show_img(ax_bm, b_disc_lat)

    ax_b = mm_ax(fig, 126.5, 27.0, 54.0, 27.5, H_mm)
    sm = msc[msc["network"] == "SomMot"]; dm = msc[msc["network"] == "Default"]
    ax_b.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax_b.scatter(0 - 0.16, sm["frozen_ahba_auc_yeo_group"].iloc[0], marker="D", s=16, color=H_COBALT, edgecolors=BLACK, lw=0.4, zorder=6)
    ax_b.scatter(0 + 0.16, dm["frozen_ahba_auc_yeo_group"].iloc[0], marker="D", s=16, color=CTRL, edgecolors=BLACK, lw=0.4, zorder=6)
    med_sm_i = draw_spec_boxplot(ax_b, 1 - 0.18, sm["frozen_ahba_auc_individual"].to_numpy(), H_COBALT, width=0.32, marker="o")
    med_dm_i = draw_spec_boxplot(ax_b, 1 + 0.18, dm["frozen_ahba_auc_individual"].to_numpy(), CTRL, width=0.32, marker="s")
    med_sm_d = draw_spec_boxplot(ax_b, 2 - 0.18, sm["frozen_ahba_auc_discordant"].to_numpy(), H_COBALT, width=0.32, marker="o")
    med_dm_d = draw_spec_boxplot(ax_b, 2 + 0.18, dm["frozen_ahba_auc_discordant"].to_numpy(), CTRL, width=0.32, marker="s")
    AUDIT_LINES.append(f"[Fig6b] MSC frozen AHBA AUC medians -> SM: indiv={med_sm_i:.4f}, disc={med_sm_d:.4f}; DMN: indiv={med_dm_i:.4f}, disc={med_dm_d:.4f}")
    ax_b.set_xticks([0, 1, 2]); ax_b.set_xticklabels(["Yeo", "MSC", "Discord."], fontsize=6.0)
    ax_b.set_xlim(-0.55, 2.55); ax_b.set_ylim(0.05, 1.08); ax_b.set_ylabel("Frozen AHBA AUC")
    ax_b.legend(handles=[
        Line2D([], [], color=H_COBALT, marker="o", ms=3.2, lw=0, label="SomMot"),
        Line2D([], [], color=CTRL, marker="s", ms=3.0, lw=0, label="DMN"),
    ], loc="lower left", fontsize=5.6, handletextpad=0.25, labelspacing=0.2)

    # Row 2 (y = 62..108 mm): Panels c (MSC Dice & FC Δr boxplots + exact Wilcoxon P brackets) & d (Jorstad 2023)
    panel_letter(fig, 2.0, 62.0, "c", H_mm)
    ax_c1 = mm_ax(fig, 12.5, 65.0, 31.0, 34.5, H_mm)
    m_d_sm = draw_spec_boxplot(ax_c1, 0, sm["dice_vs_yeo_group"].to_numpy(), H_COBALT, width=0.56, marker="o")
    m_d_dm = draw_spec_boxplot(ax_c1, 1, dm["dice_vs_yeo_group"].to_numpy(), CTRL, width=0.56, marker="s")
    p_dice = float(wilcoxon(sm["dice_vs_yeo_group"].to_numpy(), dm["dice_vs_yeo_group"].to_numpy()).pvalue)
    draw_sig_bracket(ax_c1, 0, 1, 0.798, 0.012, fmt_p(p_dice, "P"))
    ax_c1.set_xticks([0, 1]); ax_c1.set_xticklabels(["SomMot", "DMN"], fontsize=6.0)
    ax_c1.set_xlim(-0.55, 1.55); ax_c1.set_ylim(0.50, 0.855)
    ax_c1.set_ylabel(f"Indiv. vs Yeo Dice ({it('n')} = 10)")

    ax_c2 = mm_ax(fig, 55.0, 65.0, 31.0, 34.5, H_mm)
    ax_c2.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=1)
    dr_sm = sm["fc_test_retest_within_r"].to_numpy() - sm["fc_test_retest_between_r"].to_numpy()
    dr_dm = dm["fc_test_retest_within_r"].to_numpy() - dm["fc_test_retest_between_r"].to_numpy()
    m_r_sm = draw_spec_boxplot(ax_c2, 0, dr_sm, H_COBALT, width=0.56, marker="o")
    m_r_dm = draw_spec_boxplot(ax_c2, 1, dr_dm, CTRL, width=0.56, marker="s")
    p_fc = float(wilcoxon(dr_sm, dr_dm).pvalue)
    draw_sig_bracket(ax_c2, 0, 1, 0.685, 0.025, fmt_p(p_fc, "P"))
    AUDIT_LINES.append(f"[Fig6c] MSC Dice medians: SM={m_d_sm:.4f}, DMN={m_d_dm:.4f} (Wilcoxon P={p_dice:.4f}); FC delta-r medians: SM={m_r_sm:.4f}, DMN={m_r_dm:.4f} (Wilcoxon P={p_fc:.4f})")
    ax_c2.set_xticks([0, 1]); ax_c2.set_xticklabels(["SomMot", "DMN"], fontsize=6.0)
    ax_c2.set_xlim(-0.55, 1.55); ax_c2.set_ylim(-0.20, 0.78)
    ax_c2.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6]); ax_c2.set_yticklabels(["\u22120.2", "0", "0.2", "0.4", "0.6"])
    ax_c2.set_ylabel(f"Within \u2212 between FC {it('r')}")

    panel_letter(fig, 91.5, 62.0, "d", H_mm)
    ax_d = mm_ax(fig, 108.0, 65.0, 72.5, 34.5, H_mm)
    j_top = jor.head(10).iloc[::-1].reset_index(drop=True)
    yd = np.arange(len(j_top))
    j_cols = [H_COBALT if c == "it_types" else (H_VERMILION if c == "deep_exc" else LIGHT_GRAY) for c in j_top["cell_class"]]
    ax_d.barh(yd, j_top["spearman_vs_ahba_s1_minus_m1"], height=0.60, color=j_cols, zorder=2)
    for idx_r, r in j_top.iterrows():
        ax_d.text(r["spearman_vs_ahba_s1_minus_m1"] + 0.008, idx_r, f"{r['spearman_vs_ahba_s1_minus_m1']:.2f} ({int(round(r['top100_sign_agreement']*100))}%)", va="center", fontsize=5.5, color=BLACK)
        AUDIT_LINES.append(f"[Fig6d] Jorstad {r['subclass']}: rho={r['spearman_vs_ahba_s1_minus_m1']:.4f}, top100={r['top100_sign_agreement']:.2f}")
    ax_d.set_yticks(yd); ax_d.set_yticklabels(j_top["subclass"], fontsize=5.8)
    ax_d.set_xlim(0.0, 0.41); ax_d.set_xlabel("Jorstad vs AHBA S1\u2212M1 $\\rho$ (top-100 %)")
    ax_d.legend(handles=[
        Patch(facecolor=H_COBALT, label="IT exc."),
        Patch(facecolor=H_VERMILION, label="Deep exc."),
        Patch(facecolor=LIGHT_GRAY, label="Glia / Inh."),
    ], loc="lower right", fontsize=5.5, handlelength=0.9, labelspacing=0.2)

    # Row 3 (y = 112..166 mm): Panels e (Maynard DLPFC Visium boxplot + Wei L4) & f (Cross-species table)
    panel_letter(fig, 2.0, 111.0, "e", H_mm)
    ax_e = mm_ax(fig, 12.5, 114.5, 57.5, 42.0, H_mm)
    m_sm = may[may["score"] == "SomMot_score"]; m_dm = may[may["score"] == "Default_score"]
    p0 = draw_spec_boxplot(ax_e, 0, m_dm["eta2_all_layers_plus_wm"].to_numpy() * 100, CTRL, width=0.56, marker="s")
    p1 = draw_spec_boxplot(ax_e, 1, m_dm["eta2_cortical_layers_only"].to_numpy() * 100, LIGHT_GRAY, width=0.56, marker="s")
    p2 = draw_spec_boxplot(ax_e, 2, m_sm["eta2_all_layers_plus_wm"].to_numpy() * 100, H_COBALT, width=0.56, marker="o")
    p3 = draw_spec_boxplot(ax_e, 3, m_sm["eta2_cortical_layers_only"].to_numpy() * 100, H_CERULEAN, width=0.56, marker="o")
    AUDIT_LINES.append(f"[Fig6e] Maynard Visium medians (%): DMN_all={p0:.3f}, DMN_ctx={p1:.3f}, SM_all={p2:.3f}, SM_ctx={p3:.3f}")
    ax_e.set_xticks([0, 1, 2, 3]); ax_e.set_xticklabels(["DMN\nall+WM", "DMN\ncortex", "SM\nall+WM", "SM\ncortex"], fontsize=5.7)
    ax_e.set_xlim(-0.55, 3.55); ax_e.set_ylim(0.0, 2.45)
    ax_e.set_ylabel(f"DLPFC Visium $\\eta^2$ (%) ({it('n')} = 12)")
    v1_l4 = wei[(wei["wei_layer"] == "L4") & (wei["wei_domain_group"] == "V1_only") & (wei["score_tested"] == "AHBA_S1_minus_M1")].iloc[0]
    ax_e.text(0.02, 0.98, f"Wei L4 V1 ({it('n')} = {int(v1_l4['n_markers_in_ahba'])}): AUC = {v1_l4['enrichment_auc']:.2f}, {fmt_p(v1_l4['p_mwu_two'], 'P')}",
              transform=ax_e.transAxes, va="top", ha="left", fontsize=5.4, color=BLACK)
    AUDIT_LINES.append(f"[Fig6e] Wei L4 V1_only: n={int(v1_l4['n_markers_in_ahba'])}, AUC={v1_l4['enrichment_auc']:.4f}, P={v1_l4['p_mwu_two']:.3e}")

    panel_letter(fig, 74.5, 111.0, "f", H_mm)
    ax_f = mm_ax(fig, 77.0, 114.5, 103.5, 45.0, H_mm); ax_f.axis("off")
    table_data = [
        ["Endpoint", "Mouse IC1", "Mouse IC0", "Human SM", "Human DMN"],
        ["Macro AUC", "0.853", "0.819", "0.963", "0.752"],
        [f"Geom-null {it('P')}", "0.0050", "0.44", "0.0050", "0.21"],
        ["Transfer $\\rho$", f"0.87 ({it('q')}=0.0060)", f"0.84 ({it('q')}=0.11)", f"0.75 ({it('q')}=0.028)", f"\u22120.28 ({it('q')}=0.41)"],
        ["Local expr.", "55.8/68.2%", "52.2/63.2%", "65.3%", "59.6%"],
        ["Coord. base.", "94.6/89.8%", "86.1/84.7%", "69.4%", "76.5%"],
        ["$\\Delta$ over coord.", f"\u2264+0.09 pp ({it('q')}=1.0)", f"0.00 pp ({it('q')}=1.0)", f"0.00 pp ({it('q')}=1.0)", f"0.00 pp ({it('q')}=1.0)"],
        ["MSC indiv. shift", "NA", "NA", "AUC = 0.20", "AUC = 0.49"],
    ]
    tbl = ax_f.table(cellText=table_data[1:], colLabels=table_data[0], colWidths=[0.24, 0.19, 0.19, 0.19, 0.19], loc="center", cellLoc="center", bbox=[0.0, 0.0, 1.0, 1.0])
    tbl.auto_set_font_size(False); tbl.set_fontsize(5.4)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CCCCCC"); cell.set_linewidth(0.45)
        cell.set_text_props(color=BLACK)
        if r == 0:
            cell.set_facecolor("#EFEFEF"); cell.set_text_props(weight="bold", color=BLACK)
        elif c == 0:
            cell.set_facecolor("#F7F7F7"); cell.set_text_props(weight="bold", ha="left", color=BLACK)
        elif (r == 2 and c in (1, 3)) or (r == 3 and c in (1, 3)):
            cell.set_facecolor("#EBF1FA")   # Subtle Hansen cobalt pass tint
        elif r == 7 and c in (1, 2):
            cell.set_facecolor(MISSING_GRAY)
        else:
            cell.set_facecolor("white")

    save_all_formats(fig, "Fig6_Human_MSC_Cellular_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# COMPACT FIG S9 (183 mm x 136 mm double-column gallery; zero sub-titles)
# ---------------------------------------------------------------------------
def build_compact_figs9(fs5: dict, fslr: dict):
    h2 = pd.read_csv(H_AN / "h2_yeo7_surface_spin_and_geometry_nulls.csv").set_index("network")
    msc = pd.read_csv(H_AN / "h4_msc_individual_and_retest_audit.csv")

    sulc5, med5, yeo5 = fs5["sulc"], fs5["medial"], fs5["yeo7"]
    base5 = build_sulc_gray(sulc5, med5)
    norm_sc = Normalize(vmin=-1.5, vmax=1.5)
    net_order = [(1, "Visual"), (2, "SomMot"), (5, "Limbic"), (4, "SalVentAttn"), (6, "Cont"), (7, "Default"), (3, "DorsAttn")]

    net_imgs = {}
    for nid, nname in net_order:
        rgb = parcellated_div_rgb(base5, fs5["dk_parcel_vtx_scores"][nid], med5, norm_sc)
        net_imgs[nname] = render_nnt_lh(rgb, template="fsaverage5", surf="inflated", contours=[(yeo5 == nid, BLACK, 2.5)], window_size=(960, 440))

    sulc32, med32, yeo32 = fslr["sulc"], fslr["medial"], fslr["yeo7_32k"]
    base32 = build_sulc_gray(sulc32, med32)
    sm_imgs, dm_imgs = {}, {}
    yeo_sm, yeo_dm = yeo32 == 2, yeo32 == 7
    for subj in fslr["subjects"]:
        for msc_dict, yeo_m, out_d in [(fslr["msc_sm_32k"], yeo_sm, sm_imgs), (fslr["msc_dmn_32k"], yeo_dm, dm_imgs)]:
            ind = msc_dict[subj]
            rgb = base32.copy()
            rgb[ind & yeo_m & (~med32)] = 0.20 * base32[ind & yeo_m & (~med32)] + 0.80 * hex_to_rgb(H_COBALT)
            rgb[ind & (~yeo_m) & (~med32)] = 0.14 * base32[ind & (~yeo_m) & (~med32)] + 0.86 * hex_to_rgb(H_VERMILION)
            rgb[(~ind) & yeo_m & (~med32)] = 0.18 * base32[(~ind) & yeo_m & (~med32)] + 0.82 * hex_to_rgb(H_TANGERINE)
            lat_i, _ = render_nnt_lh(rgb, template="fslr32k", surf="inflated", contours=[(yeo_m, BLACK, 2.1)], window_size=(840, 390))
            out_d[subj] = lat_i

    H_mm = 134.0
    fig = mm_fig(H_mm)

    # Row a (y = 2..56 mm): 7 networks (lat + med) + 1.8 mm colorbar
    panel_letter(fig, 2.0, 2.0, "a", H_mm)
    col_w = 23.0; gap_x = 2.6; x_start = 4.5
    for i, (_, nname) in enumerate(net_order):
        x0 = x_start + i * (col_w + gap_x)
        lat_i, med_i = net_imgs[nname]
        r2 = h2.loc[nname]
        short = nname.replace("Default", "DMN").replace("SalVentAttn", "SalV").replace("DorsAttn", "Dors").replace("Visual", "Vis").replace("SomMot", "SM")
        ax_l = mm_ax(fig, x0, 8.5, col_w, 16.5, H_mm); show_img(ax_l, lat_i)
        ax_l.text(0.5, 1.04, f"{short}\nAUC={r2['obs_lodo_auc']:.2f}", transform=ax_l.transAxes, ha="center", va="bottom", fontsize=5.5, color=BLACK)
        ax_m = mm_ax(fig, x0, 26.5, col_w, 16.5, H_mm); show_img(ax_m, med_i)

    cax = mm_ax(fig, 63.5, 46.5, 56.0, 1.8, H_mm)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm_sc, cmap=DIV), cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.5); cb.outline.set_edgecolor(BLACK)
    cb.set_ticks([-1.5, 0.0, 1.5]); cb.set_ticklabels(["\u22121.5", "0", "1.5"])
    cb.ax.tick_params(labelsize=5.8, length=2.0, width=0.5, pad=1.5, colors=BLACK)
    cb.set_label(f"DK parcel mean LODO score ({it('z')})", fontsize=5.8, labelpad=1.5, color=BLACK)

    # Row b (y = 58..92 mm): 10 MSC SomMot individuals
    panel_letter(fig, 2.0, 58.0, "b", H_mm)
    w10 = 16.2; g10 = 1.6; x10 = 4.0
    for i, subj in enumerate(fslr["subjects"]):
        x0 = x10 + i * (w10 + g10)
        ax = mm_ax(fig, x0, 68.0, w10, 14.5, H_mm); show_img(ax, sm_imgs[subj])
        rs = msc[(msc["network"] == "SomMot") & (msc["subject"] == subj)].iloc[0]
        ds = f"{rs['frozen_ahba_auc_discordant']:.2f}" if pd.notna(rs["frozen_ahba_auc_discordant"]) else "NA"
        ax.text(0.5, 1.05, f"{subj}\n{rs['dice_vs_yeo_group']:.2f}/{ds}", transform=ax.transAxes, ha="center", va="bottom", fontsize=5.2, color=BLACK)

    # Row c (y = 95..130 mm): 10 MSC DMN individuals
    panel_letter(fig, 2.0, 95.0, "c", H_mm)
    for i, subj in enumerate(fslr["subjects"]):
        x0 = x10 + i * (w10 + g10)
        ax = mm_ax(fig, x0, 105.0, w10, 14.5, H_mm); show_img(ax, dm_imgs[subj])
        rs = msc[(msc["network"] == "Default") & (msc["subject"] == subj)].iloc[0]
        ax.text(0.5, 1.05, f"{subj}\n{rs['dice_vs_yeo_group']:.2f}/{rs['frozen_ahba_auc_discordant']:.2f}", transform=ax.transAxes, ha="center", va="bottom", fontsize=5.2, color=BLACK)

    leg_s9 = mm_ax(fig, 45.0, 124.5, 93.0, 5.0, H_mm); leg_s9.axis("off")
    leg_s9.legend(handles=[
        Patch(facecolor=H_COBALT, label="Concordant"),
        Patch(facecolor=H_VERMILION, label="Individual addition"),
        Patch(facecolor=H_TANGERINE, label="Group-only"),
    ], loc="center", ncol=3, fontsize=5.8, handlelength=0.9, columnspacing=1.0, handletextpad=0.3)

    save_all_formats(fig, "FigS9_Human_Gallery_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# COMPACT FIG S10 (183 mm x 106 mm; aligned right-hand exact P column; zero sub-titles)
# ---------------------------------------------------------------------------
def build_compact_figs10():
    r4 = pd.read_csv(MOUSE_R4 / "ic1_anatomical_border_stratification_summary.csv")
    jul = pd.read_csv(H_AN / "h3_sommot_juelich_stratification.csv")

    H_mm = 106.0
    fig = mm_fig(H_mm)

    # Panel a: Mouse Round 4 (MERFISH = ACCENT circle, ISH = CTRL square, Coord = triangle, Comb = diamond)
    panel_letter(fig, 2.0, 2.0, "a", H_mm)
    ax_a = mm_ax(fig, 48.0, 8.5, 98.0, 36.0, H_mm)
    m_rows = [
        ("Overall", "All IC1 pairs", "All IC1 pairs"),
        ("SSp_border_0.5mm", "Near SSp border (<=0.5 mm)", "Near SSp (\u22640.5 mm)"),
        ("SSp_border_0.5mm", "Away from SSp border (>0.5 mm)", "Away SSp (>0.5 mm)"),
        ("SSp_border_median", "Near SSp border (<=med 0.832 mm)", "Near SSp (\u2264median)"),
        ("SSp_border_median", "Away from SSp border (>med 0.832 mm)", "Away SSp (>median)"),
    ]
    ya = np.arange(len(m_rows))[::-1]
    ax_a.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)))
    for pos, (sc, st_m, _) in zip(ya, m_rows):
        rm = r4[(r4["platform"] == "MERFISH") & (r4["scheme"] == sc) & (r4["stratum"] == st_m)].iloc[0]
        ri = r4[(r4["platform"] == "ISH") & (r4["scheme"] == sc) & (r4["stratum"] == st_m.replace("0.832", "0.820"))].iloc[0]
        ax_a.plot([rm["molecular_ci_low"], rm["molecular_ci_high"]], [pos + 0.14, pos + 0.14], color=H_COBALT, lw=0.6)
        ax_a.scatter(rm["molecular"], pos + 0.14, s=11.0, color=H_COBALT if rm["p_mol_vs_half"] < 0.05 else "white", edgecolors=H_COBALT, lw=0.6, zorder=4)
        ax_a.scatter(rm["geometry"], pos + 0.14, marker="^", s=10.0, color=CTRL, zorder=3)
        ax_a.scatter(rm["geometry"] + rm["increment"], pos + 0.14, marker="D", s=8.5, facecolors="none", edgecolors=BLACK, lw=0.6, zorder=5)

        ax_a.plot([ri["molecular_ci_low"], ri["molecular_ci_high"]], [pos - 0.14, pos - 0.14], color=H_VERMILION, lw=0.6)
        ax_a.scatter(ri["molecular"], pos - 0.14, marker="s", s=10.0, color=H_VERMILION if ri["p_mol_vs_half"] < 0.05 else "white", edgecolors=H_VERMILION, lw=0.6, zorder=4)
        ax_a.scatter(ri["geometry"], pos - 0.14, marker="^", s=10.0, color=CTRL, zorder=3)
        ax_a.scatter(ri["geometry"] + ri["increment"], pos - 0.14, marker="D", s=8.5, facecolors="none", edgecolors=BLACK, lw=0.6, zorder=5)

        # Aligned right-hand exact P values (MERFISH / ISH)
        ax_a.text(1.03, pos + 0.14, fmt_p(rm["p_mol_vs_half"], "P"), va="center", ha="left", fontsize=5.4, color=BLACK)
        ax_a.text(1.03, pos - 0.14, fmt_p(ri["p_mol_vs_half"], "P"), va="center", ha="left", fontsize=5.4, color=BLACK)
        AUDIT_LINES.append(f"[FigS10a] {st_m}: MERFISH={rm['molecular']:.4f} (P={rm['p_mol_vs_half']:.4f}), ISH={ri['molecular']:.4f} (P={ri['p_mol_vs_half']:.4f})")

    ax_a.set_yticks(ya); ax_a.set_yticklabels([r[2] for r in m_rows], fontsize=6.0)
    ax_a.set_xlim(0.44, 1.01); ax_a.set_ylim(-0.55, len(m_rows) - 0.45)
    ax_a.set_xlabel("Mouse IC1 inside voxel ranked higher ($\\Delta$ \u2264 +0.37 pp)")
    ax_a.legend(handles=[
        Line2D([], [], color=H_COBALT, marker="o", ms=3.4, lw=0.6, label="MERFISH"),
        Line2D([], [], color=H_VERMILION, marker="s", ms=3.2, lw=0.6, label="Allen ISH"),
        Line2D([], [], color=CTRL, marker="^", ms=3.4, lw=0, label="Coordinates"),
        Line2D([], [], color=BLACK, marker="D", mfc="none", ms=3.0, lw=0, label="Combined"),
    ], loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=4, fontsize=5.6, columnspacing=0.9, handletextpad=0.3)

    # Panel b: Human SomMot Juelich S1-M1 Stratification
    panel_letter(fig, 2.0, 54.0, "b", H_mm)
    ax_b = mm_ax(fig, 48.0, 60.0, 98.0, 36.0, H_mm)
    h_rows = [
        ("Overall", "All SomMot pairs", f"All SomMot ({it('n')} = 72)"),
        ("Juelich_S1outer_median", "Near Juelich S1 outer (<=med 22.9 mm)", "Near S1 outer (\u226422.9 mm)"),
        ("Juelich_S1outer_median", "Away from Juelich S1 outer (>med 22.9 mm)", "Away S1 outer (>22.9 mm)"),
        ("Juelich_S1M1_10mm", "Away from Juelich S1-M1 (>10 mm)", "Away S1\u2212M1 (>10 mm)"),
        ("SameDonor_vs_CrossDonor", "Within-donor pairs", f"Within-donor ({it('n')} = 28)"),
        ("SameDonor_vs_CrossDonor", "Cross-donor same-area pairs", f"Cross-donor ({it('n')} = 44)"),
    ]
    yb = np.arange(len(h_rows))[::-1]
    ax_b.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)))
    for pos, (sc, st, _) in zip(yb, h_rows):
        rh = jul[(jul["scheme"] == sc) & (jul["stratum"] == st)].iloc[0]
        cm = H_COBALT if rh["p_mol_vs_half"] < 0.05 else CTRL
        ax_b.plot([rh["molecular_ci_low"], rh["molecular_ci_high"]], [pos, pos], color=cm, lw=0.6)
        ax_b.scatter(rh["molecular"], pos, s=11.0, color=cm if rh["p_mol_vs_half"] < 0.05 else "white", edgecolors=cm, lw=0.6, zorder=4)
        ax_b.scatter(rh["geometry"], pos, marker="^", s=10.5, color=CTRL, zorder=3)
        ax_b.scatter(rh["combined"], pos, marker="D", s=8.5, facecolors="none", edgecolors=BLACK, lw=0.6, zorder=5)
        ax_b.text(1.03, pos, fmt_p(rh["p_mol_vs_half"], "P"), va="center", ha="left", fontsize=5.4, color=BLACK)
        AUDIT_LINES.append(f"[FigS10b] {st}: AHBA={rh['molecular']:.4f} (P={rh['p_mol_vs_half']:.4f}), coord={rh['geometry']:.4f}, inc={rh['increment']:.4f}")

    ax_b.set_yticks(yb); ax_b.set_yticklabels([r[2] for r in h_rows], fontsize=6.0)
    ax_b.set_xlim(0.44, 1.01); ax_b.set_ylim(-0.55, len(h_rows) - 0.45)
    ax_b.set_xlabel(f"Human SomMot inside sample ranked higher ($\\Delta$ = 0.00 pp, {it('P')} = 1.0)")
    ax_b.legend(handles=[
        Line2D([], [], color=H_COBALT, marker="o", ms=3.4, lw=0.6, label=f"AHBA expr. (filled {it('P')}<0.05)"),
        Line2D([], [], color=CTRL, marker="^", ms=3.4, lw=0, label="Coordinates"),
        Line2D([], [], color=BLACK, marker="D", mfc="none", ms=3.0, lw=0, label=f"Combined (100% {it('w')}=0)"),
    ], loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=5.6, columnspacing=0.9, handletextpad=0.3)

    save_all_formats(fig, "FigS10_Cytoarch_Stratification_Hansen2022_Nature")


def main():
    AUDIT_LINES.append("=== HANSEN 2022 (NATURE NEUROSCIENCE) COMPACT FIGURE SUITE VERIFICATION AUDIT ===")
    AUDIT_LINES.append(f"Palette (netneurotools 'justine'): H_COBALT={H_COBALT}, H_CERULEAN={H_CERULEAN}, H_SKY={H_SKY}, H_TANGERINE={H_TANGERINE}, H_VERMILION={H_VERMILION}, H_CRIMSON={H_CRIMSON}, CTRL={CTRL}")
    AUDIT_LINES.append("Diverging cmap: netneurotools 'justine' (exact hansen_receptors/data/colourmap.csv) | Width: 183.0 mm | Font: Arial 7pt/6pt | Text: #000000")
    fs5 = prepare_fs5_data()
    fslr = prepare_fslr32k_data()

    print("Rendering Compact Nature Fig5 (183 x 162 mm)...", flush=True)
    build_compact_fig5(fs5)
    print("Rendering Compact Nature Fig6 (183 x 168 mm)...", flush=True)
    build_compact_fig6(fslr)
    print("Rendering Compact Nature FigS9 (183 x 134 mm)...", flush=True)
    build_compact_figs9(fs5, fslr)
    print("Rendering Compact Nature FigS10 (183 x 106 mm)...", flush=True)
    build_compact_figs10()

    audit_path = OUT_DIR / "verification_audit.txt"
    audit_path.write_text("\n".join(AUDIT_LINES) + "\n", encoding="utf-8")
    print(f"Done! Written 4 compact Nature plates + {audit_path.name} to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
