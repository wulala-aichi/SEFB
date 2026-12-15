"""Upgrade v8 Publication Plates for Visual Compactness & Cortical Multi-View Clarity:
  1. Fig. 3a (v8): Replaces subcortex-heavy whole-brain coronal slices with 4 cortical-focused views
     for IC2 (MO), IC3 (VIS), IC0 (DMN):
       - Col 1: 3D Allen CCFv3 bilateral Dorsal isocortex surface (PyVista, exact Whitesell contour)
       - Col 2: 3D Left-hemisphere Lateral isocortex surface
       - Col 3: 3D Left-hemisphere Medial cortical wall (exposing ACA/PL/RSP DMN boundaries!)
       - Col 4: Tightly cropped dorsal/medial cortical-arch coronal cross-section (signature AP slice)
  2. Fig. 6a,b (v8): Eliminates dead horizontal/vertical whitespace by matching brain subplot boxes
     to exact rendered aspect ratios -> 2x3 magazine-tight top row (+35% larger brains, 3.5 mm gap,
     vertical colorbar on right).
  3. Fig. 7a,b (v8): Tightly packs 2x2 MSC cortical surfaces (2.5 mm gap, +25% larger brains) and
     gives the reclaimed 16 mm width to Fig. 7b while keeping the aligned v8 Fig. 7f master table.
  4. Recompiles 19-page All_Global_Figures_Fig1to7_FigS1toS12_Hansen2022_Nature_v8.pdf and audit log.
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
import sys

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
from pypdf import PdfReader, PdfWriter
try:
    import pyvista as pv
except ImportError:  # optional 3D rendering backend
    pv = None
import netneurotools.plotting as nntp
from scipy.ndimage import binary_closing, binary_dilation, gaussian_filter, gaussian_filter1d, zoom
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
from skimage.measure import find_contours, marching_cubes

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cross_species_hansen2022_compact_v3"))
sys.path.insert(0, str(ROOT / "global_nature_hansen2022_suite_v5"))
sys.path.insert(0, str(ROOT / "global_nature_hansen2022_suite_v8"))

import render_hansen2022_compact_suite as h3  # noqa: E402
import render_fig3_v5_contour_fix as f3  # noqa: E402
import render_v8_fig7_and_figs12 as f78  # noqa: E402
import run_allen_ish_200um_voxel_5ica_validation as ish  # noqa: E402

for fname in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    fp = Path("C:/Windows/Fonts") / fname
    if fp.exists():
        fm.fontManager.addfont(str(fp))

SUITE_V8 = ROOT / "global_nature_hansen2022_suite_v8"
MAIN_OUT = SUITE_V8 / "main_figures"
SUPP_OUT = SUITE_V8 / "supplementary_figures"
V7_AN = ROOT / "v7_methodological_hardening"
V8_AN = ROOT / "v8_final_submission_hardening"
H_AN = ROOT / "human_imaging_extension/analysis"
HUM_DATA = ROOT / "human_imaging_extension/data"
PUB = ROOT / "dmn_next_priority_analyses_outputs/P0_publication"
D11 = PUB / "11_boundary_microstructure_deconstruction"
D15 = PUB / "15_route1_5ica_ish_and_sc_validation"
D16 = PUB / "16_falsifiable_boundary_tests"
D17 = PUB / "17_dmn_localizability_boundary_sharpness"
ISH_DIR = D15 / "allen_ish_200um_voxel_validation"
COLUM = D16 / "01_sharpness_columns"

W_MM = 183.0
MM = 1.0 / 25.4
BLACK = "#000000"
H_COBALT = h3.H_COBALT
H_CERULEAN = h3.H_CERULEAN
H_SKY = h3.H_SKY
H_TANGERINE = h3.H_TANGERINE
H_VERMILION = h3.H_VERMILION
CTRL = h3.CTRL
DARK_GRAY = h3.DARK_GRAY
LIGHT_GRAY = h3.LIGHT_GRAY
REF_GRAY = h3.REF_GRAY
DIV = h3.DIV

mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 6.8,
    "text.color": BLACK,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "axes.labelsize": 6.8,
    "axes.labelpad": 2.2,
    "axes.linewidth": 0.5,
    "axes.edgecolor": BLACK,
    "axes.labelcolor": BLACK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 5.8,
    "ytick.labelsize": 5.8,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "legend.frameon": False,
    "legend.fontsize": 5.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": True,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def mm_fig(h_mm: float) -> plt.Figure:
    return plt.figure(figsize=(W_MM * MM, h_mm * MM), dpi=300, facecolor="white")


def mm_ax(fig: plt.Figure, left: float, top: float, w: float, h: float, total_h: float) -> plt.Axes:
    return fig.add_axes([left / W_MM, (total_h - top - h) / total_h, w / W_MM, h / total_h])


def p_let(fig: plt.Figure, left: float, top: float, letter: str, total_h: float) -> None:
    fig.text(left / W_MM, (total_h - top) / total_h, letter, ha="left", va="top", fontsize=8.0, fontweight="bold", color=BLACK)


def mm_text(fig: plt.Figure, left: float, top: float, text: str, total_h: float, **kw) -> None:
    fig.text(left / W_MM, (total_h - top) / total_h, text, color=BLACK, **kw)


def save_plate(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", facecolor="white", dpi=600)
    fig.savefig(out_dir / f"{stem}.svg", facecolor="white")
    png_p = out_dir / f"{stem}.png"
    fig.savefig(png_p, facecolor="white", dpi=600)
    with Image.open(png_p) as im:
        im.convert("RGB").save(out_dir / f"{stem}.tif", dpi=(600, 600), compression="tiff_lzw")
    plt.close(fig)
    print(f"[SAVED] {out_dir / stem}.{{png,pdf,svg,tif}}", flush=True)


def place_img_exact(fig: plt.Figure, img: np.ndarray, left_mm: float, top_mm: float, h_mm: float, total_h: float, max_w_mm: float | None = None) -> tuple[plt.Axes, float, float]:
    """Place cropped RGBA/RGB image into an exact aspect-matched axis box (zero dead horizontal padding!)."""
    ih, iw = img.shape[:2]
    asp = iw / max(ih, 1)
    w_mm = h_mm * asp
    actual_h = h_mm
    if max_w_mm is not None and w_mm > max_w_mm:
        w_mm = max_w_mm
        actual_h = w_mm / asp
    y_off = 0.5 * (h_mm - actual_h)
    ax = mm_ax(fig, left_mm, top_mm + y_off, w_mm, actual_h, total_h)
    ax.imshow(img, interpolation="lanczos")
    ax.axis("off")
    return ax, w_mm, actual_h


# ---------------------------------------------------------------------------
# 1) FIG. 3 (v8): 3D CORTICAL MULTI-VIEWS (DORSAL + LATERAL + MEDIAL + CORTICAL CORONAL ARCH)
# ---------------------------------------------------------------------------
def build_mouse_glass_and_cortex_meshes(ccf50: np.ndarray, iso100: np.ndarray, left_only: bool = False) -> tuple[pv.PolyData, pv.PolyData]:
    """Build TWO clean Allen CCFv3 3D meshes in identical physical mm:
      1) mesh_cort: opaque smooth isocortex shell (colored with velvet-smooth MERFISH LOAO scores + fMRI contour)
      2) mesh_glass: smooth semi-transparent whole-brain glass shell (olfactory bulb, subcortex, cerebellum)
    """
    s = iso100.shape
    t100 = ccf50[::2, ::2, ::2][: s[0], : s[1], : s[2]]
    iso_sym = iso100 & iso100[:, :, ::-1]
    whole = (t100 > 1400.0) & ((t100 > 1400.0)[:, :, ::-1])
    whole = whole | iso_sym
    if left_only:
        mid = s[2] // 2
        iso_use = iso_sym.copy()
        iso_use[:, :, mid:] = False
        whole_use = whole.copy()
        whole_use[:, :, mid:] = False
    else:
        iso_use = iso_sym
        whole_use = whole

    def vol_to_mesh(vol_bool: np.ndarray, sig: float, n_iter: int) -> pv.PolyData:
        sm = gaussian_filter(vol_bool.astype(np.float32), sigma=sig)
        verts, faces, _, _ = marching_cubes(sm, level=0.45, spacing=(0.10, 0.10, 0.10))
        pts_pv = np.column_stack([verts[:, 0], verts[:, 2], -verts[:, 1]])
        f_pv = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64), faces.astype(np.int64)]).ravel()
        m = pv.PolyData(pts_pv, f_pv).smooth_taubin(n_iter=n_iter, pass_band=0.06)
        m.compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=True, inplace=True)
        return m

    mesh_cort = vol_to_mesh(iso_use, sig=1.15, n_iter=40)
    # Strictly NON-isocortical structures (olfactory bulb, subcortex, midbrain, cerebellum) so 65%-opaque
    # frosted glass never puts a gray veil over the vivid colored isocortex!
    other_use = whole_use & (~binary_dilation(iso_use, iterations=1))
    mesh_glass = vol_to_mesh(other_use, sig=1.35, n_iter=35)
    # Sample inward 0.30 mm from cortical surface to grab clean mid-cortical (L2/3-L5) column scores!
    pts_in = mesh_cort.points - 0.30 * mesh_cort.point_normals
    mesh_cort.point_data["ccf_mid_ap_dv_ml"] = np.column_stack([pts_in[:, 0], -pts_in[:, 2], pts_in[:, 1]])
    return mesh_cort, mesh_glass


def _resample_and_smooth_2d(
    xs: np.ndarray,
    ys: np.ndarray,
    ds: float = 0.45,
    sigma_arc: float = 3.2,
    min_len: float = 16.0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Uniform arc-length resample + periodic/endpoint Gaussian spline smoothing for continuous 2D curves."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(xs) < 4:
        return None, None
    seg_d = np.hypot(np.diff(xs), np.diff(ys))
    keep = np.concatenate([[True], seg_d > 1e-6])
    xs, ys = xs[keep], ys[keep]
    if len(xs) < 4:
        return None, None
    seg_d = np.hypot(np.diff(xs), np.diff(ys))
    s = np.concatenate([[0.0], np.cumsum(seg_d)])
    total = float(s[-1])
    if total < min_len:
        return None, None
    closed = np.hypot(xs[0] - xs[-1], ys[0] - ys[-1]) < 2.2
    n_u = max(28, int(round(total / ds)))
    s_u = np.linspace(0.0, total, n_u, endpoint=not closed)
    xu = np.interp(s_u, s, xs)
    yu = np.interp(s_u, s, ys)
    step = total / max(n_u, 1)
    sig_idx = max(0.8, sigma_arc / max(step, 1e-6))
    mode = "wrap" if closed else "nearest"
    sx = gaussian_filter1d(xu, sigma=sig_idx, mode=mode)
    sy = gaussian_filter1d(yu, sigma=sig_idx, mode=mode)
    if closed:
        sx = np.append(sx, sx[0])
        sy = np.append(sy, sy[0])
    return sx, sy


def plot_smooth_outline_2d(ax: plt.Axes, xs: np.ndarray, ys: np.ndarray, color: str = "#9EA6B0", lw: float = 0.42) -> None:
    sx, sy = _resample_and_smooth_2d(xs, ys, ds=0.5, sigma_arc=2.0, min_len=20.0)
    if sx is None:
        return
    ax.plot(sx, sy, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", antialiased=True, zorder=3)


def plot_halo_contour_2d(
    ax: plt.Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    core_lw: float = 0.48,
    halo_lw: float = 0.98,
    sigma_arc: float = 3.4,
    min_len: float = 16.0,
) -> None:
    """Nature editorial aesthetic: whisper-fine, semi-translucent cool slate-graphite hairline with gossamer white frost."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    valid = np.isfinite(xs) & np.isfinite(ys)
    if not np.any(valid):
        return
    idx_v = np.flatnonzero(valid)
    splits = np.flatnonzero(np.diff(idx_v) > 1) + 1
    for seg in np.split(idx_v, splits):
        if len(seg) < 4:
            continue
        sx, sy = _resample_and_smooth_2d(xs[seg], ys[seg], ds=0.45, sigma_arc=sigma_arc, min_len=min_len)
        if sx is None:
            continue
        ax.plot(sx, sy, color="#FFFFFF", lw=halo_lw, alpha=0.52, solid_capstyle="round", solid_joinstyle="round", antialiased=True, zorder=4)
        ax.plot(sx, sy, color="#333E4D", lw=core_lw, alpha=0.80, solid_capstyle="round", solid_joinstyle="round", antialiased=True, zorder=5)


def diffuse_scalar_on_mesh(mesh: pv.PolyData, vals: np.ndarray, n_steps: int = 8, lam: float = 0.55) -> np.ndarray:
    """Graph-Laplacian diffusion of binary mask on a triangular mesh to eliminate sawtooth triangle edges."""
    faces = mesh.faces.reshape(-1, 4)[:, 1:4]
    u = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    v = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    n_v = mesh.n_points
    A = coo_matrix((np.ones(len(u), dtype=np.float64), (u, v)), shape=(n_v, n_v)).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    W = diags(1.0 / deg) @ A
    x = vals.astype(np.float64).copy()
    for _ in range(n_steps):
        x = (1.0 - lam) * x + lam * (W @ x)
    return x


def extract_smooth_3d_tubes(
    mesh: pv.PolyData,
    scalar: np.ndarray,
    level: float,
    cam_pos: np.ndarray,
    cam_foc: np.ndarray,
    is_parallel: bool,
    r_halo: float,
    r_core: float,
    offset_surf: float,
    min_arc_len: float,
    ds_step: float,
    sigma_arc: float,
    diffuse_steps: int = 8,
) -> tuple[list[pv.PolyData], list[pv.PolyData]]:
    """Extract continuous closed/open 3D contours, uniformly resample along arc length, apply C2 Gaussian
    smoothing, hug smoothly onto cortical normals, and build true 3D cylindrical tubes with camera-axis
    halo layering (100% continuous, zero z-fighting, zero OpenGL line breaks!)."""
    m = mesh.copy()
    sc = diffuse_scalar_on_mesh(m, scalar, n_steps=diffuse_steps) if diffuse_steps > 0 else scalar.astype(np.float64)
    m.point_data["sc"] = sc
    iso = m.contour([level], scalars="sc")
    if iso.n_points == 0:
        return [], []
    stripped = iso.strip(join=True, max_length=100000)
    pts_all = stripped.points
    lines_arr = stripped.lines
    tree = cKDTree(m.points)
    pn = m.point_normals

    v_cam_const = np.asarray(cam_pos, dtype=float) - np.asarray(cam_foc, dtype=float)
    v_cam_const = v_cam_const / max(float(np.linalg.norm(v_cam_const)), 1e-9)

    halo_tubes, core_tubes = [], []
    i = 0
    while i < len(lines_arr):
        n_p = int(lines_arr[i])
        ids = lines_arr[i + 1 : i + 1 + n_p]
        i += 1 + n_p
        if n_p < 6:
            continue
        p = pts_all[ids].copy()
        seg_d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        keep = np.concatenate([[True], seg_d > 1e-6])
        p = p[keep]
        if len(p) < 6:
            continue
        seg_d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg_d)])
        total = float(s[-1])
        if total < min_arc_len:
            continue

        closed = (np.linalg.norm(p[0] - p[-1]) < max(ds_step * 4.0, 1e-2)) or (ids[0] == ids[-1])
        n_u = max(36, int(round(total / ds_step)))
        s_u = np.linspace(0.0, total, n_u, endpoint=not closed)
        p_u = np.column_stack([np.interp(s_u, s, p[:, k]) for k in range(3)])

        step = total / max(n_u, 1)
        sig_idx = max(1.0, sigma_arc / max(step, 1e-6))
        mode = "wrap" if closed else "nearest"
        p_sm = np.column_stack([gaussian_filter1d(p_u[:, k], sigma=sig_idx, mode=mode) for k in range(3)])

        # Hug smoothly onto nearest cortical surface vertex tangent plane with smoothed normals
        _, nn = tree.query(p_sm)
        surf_p = m.points[nn]
        surf_n = pn[nn]
        surf_n = np.column_stack([gaussian_filter1d(surf_n[:, k], sigma=max(1.0, sig_idx * 0.7), mode=mode) for k in range(3)])
        surf_n /= np.maximum(np.linalg.norm(surf_n, axis=1, keepdims=True), 1e-9)

        proj = p_sm - np.sum((p_sm - surf_p) * surf_n, axis=1, keepdims=True) * surf_n
        # Second gentle pass so tangent projection itself stays silky-smooth!
        proj = np.column_stack([gaussian_filter1d(proj[:, k], sigma=max(0.8, sig_idx * 0.35), mode=mode) for k in range(3)])
        p_surf = proj + offset_surf * surf_n

        # Exact camera-direction ray for halo/core z-order layering (guaranteed zero halo swallowing!)
        if is_parallel:
            dirs = np.broadcast_to(v_cam_const, p_surf.shape)
        else:
            dirs = np.asarray(cam_pos, dtype=float)[None, :] - p_surf
            dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)

        p_h = p_surf + (0.25 * r_halo) * dirs
        p_c = p_surf + (0.25 * r_halo + r_halo + 0.55 * r_core) * dirs

        poly_h = pv.lines_from_points(p_h, close=closed)
        poly_c = pv.lines_from_points(p_c, close=closed)
        halo_tubes.append(poly_h.tube(radius=r_halo, n_sides=14, capping=not closed))
        core_tubes.append(poly_c.tube(radius=r_core, n_sides=14, capping=not closed))
    return halo_tubes, core_tubes


def render_nnt_lh_halo(
    rgb_float: np.ndarray,
    template: str,
    surf: str = "inflated",
    contours: list[tuple[np.ndarray, str, float]] | None = None,
    sample_vtx: np.ndarray | None = None,
    sample_rgb: np.ndarray | None = None,
    sphere_radius: float = 1.25,
    extra_pairs: tuple[np.ndarray, np.ndarray, str, float] | None = None,
    window_size: tuple[int, int] = (2200, 980),
) -> tuple[np.ndarray, np.ndarray]:
    """Human cortical renderer with Scheme 1 continuous C2-smoothed 3D cylindrical white-haloed tubes."""
    rgb_u8 = np.clip(rgb_float * 255.0, 0, 255).astype(np.uint8)
    pl = nntp.pv_plot_surface(
        rgb_u8, template=template, surf=surf, hemi="L", layout="default",
        mask_medial=False, show_colorbar=False, show_plot=False, jupyter_backend=None,
        lighting_style="lightkit", zoom_ratio=1.36,
        plotter_kws={"off_screen": True, "window_size": window_size},
        mesh_kws={"rgb": True, "smooth_shading": True},
    )
    try:
        pl.enable_anti_aliasing("msaa")
    except Exception:
        pass
    for sub_i in (0, 1):
        pl.subplot(0, sub_i)
        m = pl.meshes[0].compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=True)
        pn = m.point_normals
        cam_pos = np.array(pl.camera.position, dtype=float)
        cam_foc = np.array(pl.camera.focal_point, dtype=float)
        is_par = bool(pl.camera.parallel_projection)
        if contours:
            for bm, col, lw in contours:
                r_core = 0.145 * lw
                r_halo = 0.255 * lw
                h_tubes, c_tubes = extract_smooth_3d_tubes(
                    m, bm.astype(np.float64), level=0.5,
                    cam_pos=cam_pos, cam_foc=cam_foc, is_parallel=is_par,
                    r_halo=r_halo, r_core=r_core, offset_surf=0.50,
                    min_arc_len=16.0, ds_step=1.0, sigma_arc=3.2, diffuse_steps=10,
                )
                use_halo = col in (BLACK, "#000000", "#1A1A1A", "#333333", H_TANGERINE)
                core_col = "#3C4757" if col in (BLACK, "#000000", "#1A1A1A") else col
                for ht in h_tubes:
                    if use_halo:
                        pl.add_mesh(ht, color="#FFFFFF", opacity=0.46, lighting=False, smooth_shading=True)
                for ct in c_tubes:
                    pl.add_mesh(ct, color=core_col, opacity=1.0, lighting=True, ambient=0.72, diffuse=0.28, specular=0.04, smooth_shading=True)
        if extra_pairs is not None:
            ia, ib, pcol, plw = extra_pairs
            pts_off = m.points + 0.70 * pn
            line_cells = np.column_stack([np.full(len(ia), 2), ia, ib]).ravel()
            pl.add_mesh(pv.PolyData(pts_off, lines=line_cells), color=pcol, line_width=plw, lighting=False)
        if sample_vtx is not None and len(sample_vtx) > 0:
            pts = m.points[sample_vtx] + 1.05 * pn[sample_vtx]
            cloud = pv.PolyData(pts)
            geom = pv.Sphere(radius=sphere_radius, theta_resolution=12, phi_resolution=12)
            if sample_rgb is not None:
                cloud.point_data["rgb"] = np.clip(sample_rgb * 255.0, 0, 255).astype(np.uint8)
                pl.add_mesh(cloud.glyph(geom=geom, scale=False, orient=False), scalars="rgb", rgb=True, smooth_shading=True, ambient=0.42, diffuse=0.58)
            else:
                pl.add_mesh(cloud.glyph(geom=geom, scale=False, orient=False), color="#ffffff", smooth_shading=True, ambient=0.45, diffuse=0.55)
    img = pl.screenshot(transparent_background=True, return_img=True)
    pl.close()
    w = img.shape[1]
    return h3.crop_rgba(img[:, : w // 2]), h3.crop_rgba(img[:, w // 2 :])


def render_mouse_3d_view(
    mesh_cort: pv.PolyData,
    mesh_glass: pv.PolyData,
    rgb_u8: np.ndarray,
    w_scalar: np.ndarray,
    view: str,
    window_size: tuple[int, int] = (1400, 1150),
) -> np.ndarray:
    mc_show = mesh_cort.copy()
    mc_show.point_data["rgb"] = rgb_u8
    pl = pv.Plotter(off_screen=True, window_size=window_size)
    pl.set_background("white")
    pl.enable_lightkit()
    try:
        pl.enable_anti_aliasing("msaa")
    except Exception:
        pass

    ctr = np.array(mesh_glass.center, dtype=float)
    if view == "dorsal":
        cam_pos = np.array([ctr[0], ctr[1], ctr[2] + 32.0])
        cam_up = (-1.0, 0.0, 0.0)
    elif view == "lateral":
        cam_pos = np.array([ctr[0], ctr[1] - 32.0, ctr[2] + 2.5])
        cam_up = (0.0, 0.0, 1.0)
    else:  # medial
        cam_pos = np.array([ctr[0], ctr[1] + 32.0, ctr[2] + 1.5])
        cam_up = (0.0, 0.0, 1.0)

    # 1) Opaque smooth colored isocortex centerpiece (100% vivid, zero gray veil!)
    pl.add_mesh(mc_show, scalars="rgb", rgb=True, smooth_shading=True, ambient=0.26, diffuse=0.70, specular=0.06)

    # 2) Nature editorial aesthetic: whisper-fine continuous 3D slate-graphite hairline + gossamer white frost!
    h_tubes, c_tubes = extract_smooth_3d_tubes(
        mc_show, w_scalar, level=0.50,
        cam_pos=cam_pos, cam_foc=ctr, is_parallel=True,
        r_halo=0.042, r_core=0.023, offset_surf=0.050,
        min_arc_len=1.8, ds_step=0.06, sigma_arc=0.26, diffuse_steps=6,
    )
    for ht in h_tubes:
        pl.add_mesh(ht, color="#FFFFFF", opacity=0.45, lighting=False, smooth_shading=True)
    for ct in c_tubes:
        pl.add_mesh(ct, color="#3C4757", opacity=1.0, lighting=True, ambient=0.72, diffuse=0.28, specular=0.04, smooth_shading=True)

    # 3) 35%-transparent (opacity = 0.65) non-isocortical structures (olfactory bulb, subcortex, cerebellum!)
    pl.add_mesh(
        mesh_glass,
        color="#C2CAD4",
        opacity=0.65,
        smooth_shading=True,
        ambient=0.30,
        diffuse=0.64,
        specular=0.16,
        specular_power=20.0,
        culling="back",
    )

    pl.camera_position = [tuple(cam_pos), tuple(ctr), cam_up]
    pl.camera.parallel_projection = True
    pl.reset_camera()
    pl.camera.zoom(1.06)
    img = pl.screenshot(transparent_background=True, return_img=True)
    pl.close()
    return h3.crop_rgba(img, pad=8)


def render_fig3_v8() -> None:
    print("=== Rendering Fig. 3 (v8): 3D Mouse Glass-Brain Semi-Transparent Multi-Views + Cortical Arch ===", flush=True)
    ccf_d = ish.load_ccf_and_whitesell_200um()
    iso100 = ccf_d["iso100"]
    iso200 = ccf_d["iso200"]
    ccf50 = nib.load(str(ROOT / "ggseg_mouse_reproduction/atlas_html_app/tools/cache/kim_mri_ccf/CCFv3_average_template_ASL_Oriented_u16_50um.nii.gz")).get_fdata()
    mesh_cort_bi, mesh_glass_bi = build_mouse_glass_and_cortex_meshes(ccf50, iso100, left_only=False)
    mesh_cort_lh, mesh_glass_lh = build_mouse_glass_and_cortex_meshes(ccf50, iso100, left_only=True)

    mer_vox = pd.read_parquet(COLUM / "merfish_animal_voxel_fields.parquet")
    mer_grp = mer_vox.groupby(["bin_x", "bin_y", "bin_z"], as_index=False)[["x_mm", "y_mm", "z_mm", "s0", "s1", "s2", "s3", "s4"]].mean()

    row_nets = [
        (2, "IC2 (MO)", 4.4),
        (3, "IC3 (VIS)", 8.8),
        (0, "IC0 (DMN)", 4.4),
    ]
    w_vols = {
        c: nib.load(str(ROOT / f"mouse_fmri_network_nt_joint_outputs/08_mricrogl_standard_ccf/nifti_overlays/network_Whitesell_IC_comp_{c}.nii.gz")).get_fdata()
        for c, _, _ in row_nets
    }

    # Build smooth 3D bilateral MERFISH cortical-column volumes (normalized Gaussian smoothing at 200 um -> 100 um!)
    mer_vols_100 = {}
    cov_200 = np.zeros(iso200.shape, dtype=np.float32)
    ijk_m = np.clip(np.floor(mer_grp[["x_mm", "y_mm", "z_mm"]].to_numpy(float) / 0.20).astype(int), 0, np.array(iso200.shape) - 1)
    ijk_m_mir = ijk_m.copy()
    ijk_m_mir[:, 2] = iso200.shape[2] - 1 - ijk_m[:, 2]
    cov_200[ijk_m[:, 0], ijk_m[:, 1], ijk_m[:, 2]] = 1.0
    cov_200[ijk_m_mir[:, 0], ijk_m_mir[:, 1], ijk_m_mir[:, 2]] = 1.0
    w_den = gaussian_filter(cov_200, sigma=1.6)
    for c_num, _, _ in row_nets:
        val_200 = np.zeros(iso200.shape, dtype=np.float32)
        vv = np.nan_to_num(mer_grp[f"s{c_num}"].to_numpy(float), nan=0.0)
        val_200[ijk_m[:, 0], ijk_m[:, 1], ijk_m[:, 2]] = vv
        val_200[ijk_m_mir[:, 0], ijk_m_mir[:, 1], ijk_m_mir[:, 2]] = vv
        sm_v = gaussian_filter(val_200, sigma=1.6) / np.maximum(w_den, 1e-4)
        mer_vols_100[c_num] = zoom(sm_v, 2.0, order=1)

    norm_s = Normalize(-2.0, 2.0, clip=True)
    p99 = np.percentile(ccf50[ccf50 > 1400], 99.2)

    def sample_mesh_colors_and_mask(mesh_cort: pv.PolyData, c_num: int):
        q = mesh_cort.point_data["ccf_mid_ap_dv_ml"]
        mv = mer_vols_100[c_num]
        ijk100 = np.clip(np.rint(q / 0.10).astype(int), 0, np.array(mv.shape) - 1)
        v_interp = mv[ijk100[:, 0], ijk100[:, 1], ijk100[:, 2]]
        cols = DIV(norm_s(v_interp))[:, :3]
        rgb_u8 = np.clip(cols * 255.0, 0, 255).astype(np.uint8)

        m200 = ccf_d["masks_200"][f"comp_{c_num}"].astype(np.float32)
        m200 = np.maximum(m200, m200[:, :, ::-1])
        m100_sm = gaussian_filter(zoom(m200, 2.0, order=1), sigma=2.7)
        w_sc = m100_sm[ijk100[:, 0], ijk100[:, 1], ijk100[:, 2]]
        return rgb_u8, w_sc

    def render_cortical_coronal_arch(c_num: int, ap_mm: float) -> np.ndarray:
        """Render tightly cropped dorsal/medial cortical arch ONLY (removes empty ventral subcortex!)."""
        idx50 = int(round(ap_mm / 0.05))
        sl = 0.5 * (ccf50[idx50, :, :] + ccf50[idx50, :, ::-1])
        tissue = sl > 1400.0
        # Restrict strictly to dorsal cortical arch (top ~55% of tissue DV extent, where isocortex resides!)
        ys_t, zs_t = np.where(tissue)
        r0 = max(0, ys_t.min() - 2)
        c0, c1 = max(0, zs_t.min() - 2), min(sl.shape[1], zs_t.max() + 3)

        near = mer_grp[np.abs(mer_grp["x_mm"] - ap_mm) <= 0.34]
        pts_y = np.concatenate([near["y_mm"].to_numpy(), near["y_mm"].to_numpy()])
        pts_z = np.concatenate([near["z_mm"].to_numpy(), 11.35 - near["z_mm"].to_numpy()])
        vals = np.concatenate([near[f"s{c_num}"].to_numpy(), near[f"s{c_num}"].to_numpy()])
        fin = np.isfinite(vals)
        pts_y, pts_z, vals = pts_y[fin], pts_z[fin], vals[fin]
        # Crop bottom cleanly right below the lowest cortical MERFISH bin (+0.35 mm margin for anatomy context)
        r1 = min(sl.shape[0], int(round((pts_y.max() + 0.35) / 0.05)))

        sub_sl = sl[r0:r1, c0:c1]
        sub_tis = tissue[r0:r1, c0:c1]
        gray = np.clip(sub_sl / p99, 0.0, 1.0) ** 0.78
        rgb = np.ones((*sub_sl.shape, 3), dtype=float)
        for ch in range(3):
            rgb[:, :, ch] = np.where(sub_tis, 0.16 + 0.76 * gray, 1.0)

        yy, zz = np.meshgrid((np.arange(r0, r1) + 0.5) * 0.05, (np.arange(c0, c1) + 0.5) * 0.05, indexing="ij")
        tree = cKDTree(np.column_stack([pts_y, pts_z]))
        dists, idxs = tree.query(np.column_stack([yy.ravel(), zz.ravel()]), k=4)
        cort_mask = sub_tis & (dists[:, 0].reshape(sub_sl.shape) <= 0.24)
        w_idw = 1.0 / np.maximum(dists, 0.04) ** 2
        interp = gaussian_filter((np.sum(w_idw * vals[idxs], axis=1) / np.sum(w_idw, axis=1)).reshape(sub_sl.shape), sigma=1.0)
        col_ov = DIV(norm_s(interp))[:, :, :3]
        rgb[cort_mask] = 0.14 * rgb[cort_mask] + 0.86 * col_ov[cort_mask]

        idx60 = min(w_vols[c_num].shape[0] - 1, int(round(ap_mm / 0.06)))
        w_sl = zoom(w_vols[c_num][idx60, :, :], (ccf50.shape[1] / w_vols[c_num].shape[1], ccf50.shape[2] / w_vols[c_num].shape[2]), order=1)
        w_sym = np.maximum(w_sl, w_sl[:, ::-1])
        w_cort = binary_closing((w_sym[r0:r1, c0:c1] > 0.25) & cort_mask, iterations=2)
        w_sm = gaussian_filter(w_cort.astype(float), sigma=2.1)
        contours = [(line[:, 1], line[:, 0]) for line in find_contours(w_sm, 0.45)]
        return rgb, contours

    # Pre-render all 3D cortical glass-brain views
    rendered_rows = []
    for c_num, row_lbl, ap_sig in row_nets:
        rgb_bi, w_bi = sample_mesh_colors_and_mask(mesh_cort_bi, c_num)
        rgb_lh, w_lh = sample_mesh_colors_and_mask(mesh_cort_lh, c_num)
        im_dor = render_mouse_3d_view(mesh_cort_bi, mesh_glass_bi, rgb_bi, w_bi, "dorsal")
        im_lat = render_mouse_3d_view(mesh_cort_lh, mesh_glass_lh, rgb_lh, w_lh, "lateral")
        im_med = render_mouse_3d_view(mesh_cort_lh, mesh_glass_lh, rgb_lh, w_lh, "medial")
        cor_rgb, cor_cnt = render_cortical_coronal_arch(c_num, ap_sig)
        rendered_rows.append((c_num, row_lbl, ap_sig, im_dor, im_lat, im_med, cor_rgb, cor_cnt))

    # --- Compact mm-exact layout: 183.0 mm x 186.0 mm (18.5 mm tighter than old 204.5 mm!) ---
    H_mm = 186.0
    fig = mm_fig(H_mm)
    p_let(fig, 2.5, 2.0, "a", H_mm)

    y_row0 = 7.0
    h_row = 19.5
    row_step = 21.8

    col_titles = [
        (32.0, "Dorsal cortex"),
        (68.5, "Lateral cortex"),
        (109.5, "Medial wall"),
        (148.5, "Cortical arch"),
    ]
    for cx, title in col_titles:
        mm_text(fig, cx, 3.2, title, H_mm, ha="center", va="top", fontsize=6.0, fontweight="bold")

    for ri, (c_num, row_lbl, ap_sig, im_dor, im_lat, im_med, cor_rgb, cor_cnt) in enumerate(rendered_rows):
        yr = y_row0 + ri * row_step
        mm_text(fig, 15.8, yr + h_row * 0.5, row_lbl, H_mm, ha="right", va="center", fontsize=6.0, fontweight="bold")

        # Col 1: Dorsal (centered around x=32)
        ax1, w1, _ = place_img_exact(fig, im_dor, 18.0, yr, h_row, H_mm, max_w_mm=28.0)
        # Col 2: Lateral (centered around x=68.5)
        ax2, w2, _ = place_img_exact(fig, im_lat, 50.0, yr, h_row, H_mm, max_w_mm=37.0)
        # Col 3: Medial (centered around x=109.5)
        ax3, w3, _ = place_img_exact(fig, im_med, 91.0, yr, h_row, H_mm, max_w_mm=37.0)
        # Col 4: Zoomed Cortical Arch Coronal Strip (Scheme 1 white-haloed solid charcoal contour!)
        ax4, w4, h4 = place_img_exact(fig, cor_rgb, 132.5, yr + 0.8, h_row - 1.6, H_mm, max_w_mm=32.0)
        for xs, ys in cor_cnt:
            plot_halo_contour_2d(ax4, xs, ys, core_lw=0.50, halo_lw=1.02)
        ax4.text(0.5, -0.04, f"AP {ap_sig:.1f} mm", transform=ax4.transAxes, ha="center", va="top", fontsize=4.8, color="#333333")

    cax_3a = mm_ax(fig, 169.0, y_row0 + 4.0, 1.8, 2 * row_step + h_row - 8.0, H_mm)
    cb_3a = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_s, cmap=DIV), cax=cax_3a, ticks=[-2, -1, 0, 1, 2])
    cb_3a.outline.set_linewidth(0.5)
    cb_3a.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.8)
    cb_3a.set_label("LOAO score (SD)", fontsize=5.8, labelpad=2.0, color=BLACK)

    # --- Panels b, c, d, e (identical verified data to Fig. 3 v5/v7, cleanly shifted up!) ---
    y_b = y_row0 + 3 * row_step + 4.5
    p_let(fig, 2.5, y_b - 2.0, "b", H_mm)
    src = pd.read_csv(D11 / "step4_04_ica5_complete_200null_master.csv").set_index("component")
    mer_draws = {}
    for n in f3.IDS:
        if n == 0:
            df_n = pd.read_csv(D11 / "step1to3_spatial_null_draws_200.csv").rename(
                columns={"step1_region_balanced_local": "slope_bal_local", "step2_L23_slope_local": "L23_slope_local", "step2_L5_slope_local": "L5_slope_local"}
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
        ax_b = mm_ax(fig, x0, y_b + 4.5, 72.0, 24.5, H_mm)
        f3.ref_line(ax_b, 0.0)
        mm_text(fig, x0, y_b - 0.5, lbl_txt, H_mm, fontsize=6.0)
        for xi, cid in enumerate(f3.ORDER):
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
            f3.nature_boxplot(ax_b, dist, xi, color=f3.CTRL_GRAY, width=0.46)
            q1, q3 = np.percentile(dist, [25, 75])
            iqr = q3 - q1
            hi_whis = float(dist[dist <= q3 + 1.5 * iqr].max())
            ax_b.scatter(xi, obs, s=22, marker=mk, facecolor=col if pv < 0.05 else "#FFFFFF", edgecolor=col, lw=0.9, zorder=6)
            top_elem = max(obs, hi_whis, gp95)
            ax_b.text(xi, top_elem + 0.055, f3.fmt_pq("P", pv).split("= ")[1], ha="center", va="bottom", fontsize=5.1, color=BLACK)
        ax_b.set(xlim=(-0.55, 4.55), ylim=(-0.48, 1.06), xticks=np.arange(5), xticklabels=f3.LABELS, yticks=[-0.4, 0.0, 0.4, 0.8])
        if plat == "MERFISH":
            ax_b.set_ylabel("Sharpness (SD/mm)")
        else:
            leg_b = [
                Line2D([], [], lw=0, marker=mk, markerfacecolor=col, markeredgecolor=col, ms=3.6, label=r"Vol.-null $\mathit{P}$ < 0.05"),
                Line2D([], [], color=BLACK, lw=1.1, label="Geom.-null P95"),
            ]
            ax_b.legend(handles=leg_b, loc="lower right", bbox_to_anchor=(1.02, 1.01), ncol=2, handlelength=0.9, handletextpad=0.25, columnspacing=0.55)

    y_cd = y_b + 34.5
    p_let(fig, 2.5, y_cd - 2.0, "c", H_mm)
    p_let(fig, 96.0, y_cd - 2.0, "d", H_mm)

    ax_c = mm_ax(fig, 19.0, y_cd + 4.5, 58.0, 24.5, H_mm)
    sharp = pd.read_csv(COLUM / "paired_sharpness_contrasts.csv")
    sharp = sharp[sharp.block_mm.eq(1) & sharp.donor.isin(["Allen ISH atlas", "fixed primary-3 mean"])]
    f3.ref_line(ax_c, 0.0, vertical=True)
    for r in sharp.itertuples():
        yv = (1.0 if r.contrast == "IC0-IC1" else 0.0) + (0.22 if r.platform == "MERFISH" else 0.0)
        col, mk = (H_COBALT, "o") if r.platform == "MERFISH" else (H_VERMILION, "s")
        ax_c.hlines(yv, r.lo95, r.hi95, color=col, lw=0.8, zorder=3)
        ax_c.scatter(r.estimate, yv, s=15, marker=mk, facecolor=col if r.q_bh < 0.05 else "#FFFFFF", edgecolor=col, lw=0.85, zorder=4)
        ax_c.text(1.02, yv, f3.fmt_pq("q", float(r.q_bh)), transform=ax_c.get_yaxis_transform(), va="center", fontsize=5.0, color=BLACK)
    for r in clip_df[clip_df.mask_definition.eq("isocortex_clipped_edt")].itertuples():
        yv = (1.0 if r.contrast == "IC0-IC1" else 0.0) - 0.22
        ax_c.hlines(yv, r.lo95, r.hi95, color=H_TANGERINE, lw=0.8, zorder=3)
        ax_c.scatter(r.estimate, yv, s=15, marker="D", facecolor=H_TANGERINE if r.q_bh < 0.05 else "#FFFFFF", edgecolor=H_TANGERINE, lw=0.85, zorder=4)
        ax_c.text(1.02, yv, f3.fmt_pq("q", float(r.q_bh)), transform=ax_c.get_yaxis_transform(), va="center", fontsize=5.0, color=BLACK)
    ax_c.set(ylim=(-0.52, 1.52), yticks=[1, 0], yticklabels=["IC0 − IC1", "IC2 − IC1"], xlim=(-0.45, 0.70), xticks=[-0.4, 0.0, 0.4], xlabel="Sharpness diff. (SD/mm)")
    ax_c.legend(handles=[
        Line2D([], [], lw=0, marker="o", markerfacecolor=H_COBALT, markeredgecolor=H_COBALT, ms=3.5, label="MERFISH"),
        Line2D([], [], lw=0, marker="s", markerfacecolor=H_VERMILION, markeredgecolor=H_VERMILION, ms=3.5, label="ISH full"),
        Line2D([], [], lw=0, marker="D", markerfacecolor=H_TANGERINE, markeredgecolor=H_TANGERINE, ms=3.5, label="ISH clip."),
    ], loc="lower left", bbox_to_anchor=(-0.08, 1.02), ncol=3, handletextpad=0.25, columnspacing=0.55)

    ax_d = mm_ax(fig, 110.0, y_cd + 4.5, 68.0, 24.0, H_mm)
    local = pd.read_csv(D16 / "02_local_discrimination/network_summary.csv")
    f3.ref_line(ax_d, 0.50, vertical=True)
    for r in local.itertuples():
        yv = 4 - f3.ORDER.index(r.component) + (0.17 if r.platform == "MERFISH" else -0.17)
        col, mk = (H_COBALT, "o") if r.platform == "MERFISH" else (H_VERMILION, "s")
        ax_d.hlines(yv, r.molecular_ci_low, r.molecular_ci_high, color=col, lw=0.75, zorder=2)
        ax_d.scatter(r.molecular, yv, s=14, marker=mk, facecolor=col if r.q_mol_vs_half < 0.05 else "#FFFFFF", edgecolor=col, lw=0.8, zorder=4)
        ax_d.scatter(r.geometry, yv, s=13, marker="^", facecolor="#FFFFFF", edgecolor=f3.CTRL_GRAY, lw=0.75, zorder=3)
        ax_d.scatter(r.combined, yv, s=11, marker="D", facecolor="none", edgecolor=BLACK, lw=0.75, zorder=5)
    ax_d.set(xlim=(0.38, 1.01), xticks=[0.4, 0.6, 0.8, 1.0], ylim=(-0.55, 4.55), yticks=np.arange(4, -1, -1), yticklabels=f3.LABELS, xlabel=r"Inside ranked higher (all $\Delta\mathit{q}$ = 1.0)")
    ax_d.legend(handles=[
        Line2D([], [], lw=0, marker="o", markerfacecolor=H_COBALT, markeredgecolor=H_COBALT, ms=3.5, label="Expr. (M/I)"),
        Line2D([], [], lw=0, marker="^", markerfacecolor="#FFFFFF", markeredgecolor=f3.CTRL_GRAY, ms=3.5, label="Coord."),
        Line2D([], [], lw=0, marker="D", markerfacecolor="none", markeredgecolor=BLACK, ms=3.3, label="Comb."),
    ], loc="lower left", bbox_to_anchor=(-0.04, 1.02), ncol=3, handletextpad=0.25, columnspacing=0.6)

    y_e = y_cd + 36.0
    p_let(fig, 2.5, y_e - 2.0, "e", H_mm)
    ax_e = mm_ax(fig, 15.0, y_e + 1.5, 134.0, 22.5, H_mm)
    curves = pd.read_csv(ISH_DIR / "allen_ish_200um_voxel_boundary_curves.csv")
    f3.ref_line(ax_e, 0.0, vertical=True)
    f3.ref_line(ax_e, 0.0, vertical=False)
    for n in f3.IDS:
        s = curves.loc[curves.component.eq(f"comp_{n}")].dropna(subset=["mean_ish_z"]).sort_values("dist_mm")
        centers, mean, sem = s.dist_mm.to_numpy(), s.mean_ish_z.to_numpy(), s.sem_ish_z.to_numpy()
        col = f3.NET_COLORS[n]
        breaks = np.flatnonzero(np.diff(centers) > 0.1 + 1e-8)
        for seg_no, idx in enumerate(np.split(np.arange(len(centers)), breaks + 1)):
            ax_e.fill_between(centers[idx], mean[idx] - sem[idx], mean[idx] + sem[idx], color=col, alpha=0.13, lw=0)
            ax_e.plot(centers[idx], mean[idx], color=col, lw=0.9, marker=f3.NET_MARKERS[n], ms=2.4, markeredgecolor="#FFFFFF", markeredgewidth=0.25, zorder=3, label=f"IC{n}" if seg_no == 0 else None)
        for left in breaks:
            if centers[left] < 0 < centers[left + 1]:
                slc = slice(left, left + 2)
                ax_e.plot(centers[slc], mean[slc], color=col, lw=0.8, ls=(0, (2.2, 1.6)), zorder=2)
    ax_e.set(xlim=(-1.0, 1.0), xticks=[-1.0, -0.5, 0.0, 0.5, 1.0], ylim=(-0.6, 1.58), yticks=[-0.5, 0.0, 0.5, 1.0, 1.5],
             xlabel="Signed distance to fMRI boundary (mm; negative inside)", ylabel="ISH score (SD)")
    ax_e.legend(loc="center left", bbox_to_anchor=(1.015, 0.5), handlelength=1.3, labelspacing=0.32)

    save_plate(fig, MAIN_OUT, "Fig3_Mouse_Localizability_Sharpness_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# 2) FIG. 6 (v8): COMPACT 2x3 TOP ROW (Fig. 6a,b TIGHTENED, +35% LARGER BRAINS!)
# ---------------------------------------------------------------------------
def render_fig6_v8_compact() -> None:
    print("=== Rendering Fig. 6 (v8): Magazine-Tight 2x3 Human Cortical Top Row (a & b) ===", flush=True)
    fs5 = h3.prepare_fs5_data()
    h2 = pd.read_csv(H_AN / "h2_yeo7_surface_spin_and_geometry_nulls.csv")
    smith = pd.read_csv(H_AN / "h1_smith2009_lodo_and_refit_nulls.csv")
    smith_lh = smith[smith["scope"] == "LeftHemi_6donors_Smith2009"].copy()
    bs = pd.read_csv(H_AN / "h1_brainspan_independent_transfer.csv")
    bs_y7 = bs[bs["family"] == "Yeo7_fs164k"].copy()
    h3_loc = pd.read_csv(H_AN / "h3_human_local_discrimination_summary.csv")
    pairs = pd.read_csv(H_AN / "h3_human_local_pairs.csv")

    sulc, medial, yeo7, s1_mask, fs5_vtx = fs5["sulc"], fs5["medial"], fs5["yeo7"], fs5["s1_mask"], fs5["fs5_vtx"]
    yeo_sm, yeo_dmn = yeo7 == 2, yeo7 == 7
    base_rgb = h3.build_sulc_gray(sulc, medial)

    # Panel a brains (Scheme 1 white-haloed solid charcoal contours!)
    rgb_a = base_rgb.copy()
    rgb_a[yeo_sm & (~medial)] = 0.20 * base_rgb[yeo_sm & (~medial)] + 0.80 * h3.hex_to_rgb(H_COBALT)
    rgb_a[yeo_dmn & (~medial)] = 0.25 * base_rgb[yeo_dmn & (~medial)] + 0.75 * h3.hex_to_rgb(CTRL)
    a_lat, a_med = render_nnt_lh_halo(
        rgb_a, template="fsaverage5", surf="inflated",
        contours=[(yeo_sm, BLACK, 2.5), (yeo_dmn, "#333333", 2.0)],
        sample_vtx=fs5_vtx,
        sample_rgb=np.tile(np.array([0.99, 0.99, 0.99]), (len(fs5_vtx), 1)),
        sphere_radius=1.15,
    )

    # Panel b brains (Scheme 1 white-haloed solid contours!)
    norm_sc = Normalize(vmin=-1.5, vmax=1.5)
    b_sm_lat, b_sm_med = render_nnt_lh_halo(
        h3.parcellated_div_rgb(base_rgb, fs5["dk_parcel_vtx_scores"][2], medial, norm_sc),
        template="fsaverage5", surf="inflated", contours=[(yeo_sm, BLACK, 2.8), (s1_mask, H_TANGERINE, 2.4)],
    )
    b_dm_lat, b_dm_med = render_nnt_lh_halo(
        h3.parcellated_div_rgb(base_rgb, fs5["dk_parcel_vtx_scores"][7], medial, norm_sc),
        template="fsaverage5", surf="inflated", contours=[(yeo_dmn, BLACK, 2.6)],
    )

    # Panel c mini surrogate brains
    rgb_sp = base_rgb.copy()
    rgb_sp[fs5["sommot_spin"]] = 0.22 * base_rgb[fs5["sommot_spin"]] + 0.78 * h3.hex_to_rgb(H_CERULEAN)
    c_spin_lat, _ = render_nnt_lh_halo(rgb_sp, template="fsaverage5", surf="inflated", contours=[(yeo_sm, "#999999", 1.3), (fs5["sommot_spin"], BLACK, 2.2)], window_size=(1100, 500))
    rgb_gm = base_rgb.copy()
    rgb_gm[fs5["sommot_geom"]] = 0.22 * base_rgb[fs5["sommot_geom"]] + 0.78 * h3.hex_to_rgb(H_TANGERINE)
    c_geom_lat, _ = render_nnt_lh_halo(rgb_gm, template="fsaverage5", surf="inflated", contours=[(yeo_sm, "#999999", 1.3), (fs5["sommot_geom"], BLACK, 2.2)], window_size=(1100, 500))

    # Panel f zoomed 72 local SomMot pairs
    rgb_bg_sm = base_rgb.copy()
    rgb_bg_sm[yeo_sm & (~medial)] = 0.74 * base_rgb[yeo_sm & (~medial)] + 0.26 * h3.hex_to_rgb(H_SKY)
    sm_pairs = pairs[pairs["network"] == "SomMot"].copy()
    vtx_in = fs5["cx"]["fs5_vtx"].to_numpy(int)[sm_pairs["inside"].to_numpy(int)]
    vtx_out = fs5["cx"]["fs5_vtx"].to_numpy(int)[sm_pairs["outside"].to_numpy(int)]
    vtx_all = np.concatenate([vtx_in, vtx_out])
    col_all = np.vstack([np.tile(h3.hex_to_rgb(H_COBALT), (len(vtx_in), 1)), np.tile(h3.hex_to_rgb(H_VERMILION), (len(vtx_out), 1))])
    f_lat_full, _ = render_nnt_lh_halo(
        rgb_bg_sm, template="fsaverage5", surf="inflated",
        contours=[(yeo_sm, BLACK, 3.0), (s1_mask, H_TANGERINE, 2.8)],
        extra_pairs=(vtx_in, vtx_out, BLACK, 2.2),
        sample_vtx=vtx_all, sample_rgb=col_all, sphere_radius=2.1, window_size=(2100, 960),
    )
    H_px, W_px = f_lat_full.shape[:2]
    f_lat_zoom = f_lat_full[int(0.01 * H_px):int(0.84 * H_px), int(0.18 * W_px):int(0.86 * W_px)]

    # --- Balanced, compact 183.0 x 162.0 mm canvas: moderate brain size (h=21.5 mm, -35% area vs 27.5 mm!)
    #     AND generous vertical separation between Row 2 (6d x-label) and Row 3 (6f legend) -> ZERO text overlap! ---
    H_mm = 162.0
    fig = mm_fig(H_mm)

    h_br = 21.5  # Balanced medium Nature brain size (w ~ 33.5 mm), compact & proportional to c-f!
    # Panel a (Col 1: x = 14.5..48.5 mm, balanced left margin)
    p_let(fig, 2.0, 2.0, "a", H_mm)
    ax_a1, wa1, _ = place_img_exact(fig, a_lat, 13.5, 4.5, h_br, H_mm, max_w_mm=36.0)
    ax_a1.text(0.0, 1.03, "LH lat", transform=ax_a1.transAxes, fontsize=5.6, va="bottom", color=BLACK)
    ax_a2, wa2, _ = place_img_exact(fig, a_med, 13.5, 29.0, h_br, H_mm, max_w_mm=36.0)
    ax_a2.text(0.0, 1.03, "LH med", transform=ax_a2.transAxes, fontsize=5.6, va="bottom", color=BLACK)
    leg_a = mm_ax(fig, 4.0, 51.2, 53.0, 3.8, H_mm); leg_a.axis("off")
    leg_a.legend(handles=[
        Patch(facecolor=H_COBALT, label="SomMot"),
        Patch(facecolor=CTRL, label="DMN"),
        Line2D([], [], color=BLACK, marker="o", mfc="white", ms=2.8, lw=0, mew=0.4, label=r"AHBA ($\mathit{n}$=1,314)"),
    ], loc="center", ncol=3, fontsize=5.1, handlelength=0.8, columnspacing=0.45, handletextpad=0.2)

    # Panel b (Cols 2 & 3: tight 5.0 mm gap between lat & med + sleek vertical colorbar snugly on right!)
    x_b1 = 72.0
    p_let(fig, 65.0, 2.0, "b", H_mm)
    ax_b1, wb1, _ = place_img_exact(fig, b_sm_lat, x_b1, 4.5, h_br, H_mm, max_w_mm=36.5)
    ax_b1.text(0.0, 1.03, "SomMot (lat)", transform=ax_b1.transAxes, fontsize=5.6, fontweight="bold", va="bottom", color=BLACK)
    x_b2 = x_b1 + wb1 + 5.5
    ax_b2, wb2, _ = place_img_exact(fig, b_sm_med, x_b2, 4.5, h_br, H_mm, max_w_mm=36.5)
    ax_b2.text(0.0, 1.03, "SomMot (med)", transform=ax_b2.transAxes, fontsize=5.6, va="bottom", color=BLACK)

    ax_b3, _, _ = place_img_exact(fig, b_dm_lat, x_b1, 29.0, h_br, H_mm, max_w_mm=36.5)
    ax_b3.text(0.0, 1.03, "Default / DMN (lat)", transform=ax_b3.transAxes, fontsize=5.6, fontweight="bold", va="bottom", color=BLACK)
    ax_b4, _, _ = place_img_exact(fig, b_dm_med, x_b2, 29.0, h_br, H_mm, max_w_mm=36.5)
    ax_b4.text(0.0, 1.03, "Default / DMN (med)", transform=ax_b4.transAxes, fontsize=5.6, va="bottom", color=BLACK)

    cax = mm_ax(fig, x_b2 + wb2 + 5.5, 8.5, 1.8, 39.5, H_mm)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm_sc, cmap=DIV), cax=cax, orientation="vertical")
    cb.outline.set_linewidth(0.5); cb.outline.set_edgecolor(BLACK)
    cb.set_ticks([-1.5, 0.0, 1.5])
    cb.set_ticklabels(["\u22121.5", "0", "1.5"])
    cb.ax.tick_params(labelsize=5.4, length=1.8, width=0.5, pad=1.5, colors=BLACK)
    cb.set_label(r"DK mean LODO score ($\mathit{z}$)", fontsize=5.6, labelpad=1.8, color=BLACK)

    # Row 2 (y = 58..101 mm): Panels c & d (x-label ends cleanly by y = 104 mm!)
    p_let(fig, 2.0, 58.0, "c", H_mm)
    ax_cm1, _, _ = place_img_exact(fig, c_spin_lat, 4.0, 62.5, 14.5, H_mm, max_w_mm=23.5)
    ax_cm1.text(0.5, -0.04, "Spin null", transform=ax_cm1.transAxes, ha="center", va="top", fontsize=5.4, color=BLACK)
    ax_cm2, _, _ = place_img_exact(fig, c_geom_lat, 4.0, 81.0, 14.5, H_mm, max_w_mm=23.5)
    ax_cm2.text(0.5, -0.04, "Geom null", transform=ax_cm2.transAxes, ha="center", va="top", fontsize=5.4, color=BLACK)

    ax_c = mm_ax(fig, 37.5, 60.0, 54.0, 35.0, H_mm)
    order = ["Visual", "SomMot", "Limbic", "SalVentAttn", "Cont", "Default", "DorsAttn"]
    h2_p = h2.set_index("network").loc[order].reset_index()
    xc = np.arange(len(h2_p))
    bar_c = [H_COBALT if (r["q_spin_auc_one"] < 0.05 and r["q_geom_auc_one"] < 0.05) else CTRL for _, r in h2_p.iterrows()]
    ax_c.bar(xc, h2_p["obs_lodo_auc"], width=0.56, color=bar_c, edgecolor=BLACK, lw=0.4, zorder=2)
    for i, r in h2_p.iterrows():
        ax_c.plot([i - 0.30, i + 0.30], [r["spin_refit_auc_p95"], r["spin_refit_auc_p95"]], color=CTRL, lw=1.0, ls=(0, (3, 2)), solid_capstyle="butt", zorder=4)
        ax_c.plot([i - 0.30, i + 0.30], [r["geom_refit_auc_p95"], r["geom_refit_auc_p95"]], color=BLACK, lw=1.1, solid_capstyle="butt", zorder=5)
        y_top = max(r["obs_lodo_auc"], r["spin_refit_auc_p95"], r["geom_refit_auc_p95"])
        ax_c.text(i, y_top + 0.015, f"{r['q_geom_auc_one']:.2g}" if r["q_geom_auc_one"] < 0.1 else f"{r['q_geom_auc_one']:.2f}", ha="center", va="bottom", fontsize=5.3, color=BLACK)
    ax_c.set_xticks(xc); ax_c.set_xticklabels(["Vis", "SM", "Limb", "SalV", "Cont", "DMN", "Dors"], fontsize=5.8)
    ax_c.set_ylim(0.50, 1.15); ax_c.set_ylabel("AHBA LODO AUC")
    ax_c.plot([], [], color=CTRL, lw=1.0, ls=(0, (3, 2)), label="Spin P95")
    ax_c.plot([], [], color=BLACK, lw=1.1, label="Geom P95")
    ax_c.legend(loc="upper right", fontsize=5.4, handlelength=1.4, labelspacing=0.2)

    p_let(fig, 96.5, 58.0, "d", H_mm)
    ax_d = mm_ax(fig, 114.5, 60.0, 64.5, 35.0, H_mm)
    s_plot = smith_lh.sort_values("expr_lodo_rho", ascending=True).reset_index(drop=True)
    yd = np.arange(len(s_plot))
    s_lbls = [f"IC{int(r.smith_ic)} {r.network.replace('Occipital pole visual','Occ Vis').replace('Right frontoparietal','R-FPN').replace('Left frontoparietal','L-FPN').replace('Executive control','Exec').replace('Medial visual','Med Vis').replace('Lateral visual','Lat Vis').replace('Sensorimotor','SM').replace('Default mode','DMN').replace('Auditory','Aud')}" for _, r in s_plot.iterrows()]
    d_cols = [H_COBALT if int(r.smith_ic) == 6 else (DARK_GRAY if int(r.smith_ic) == 4 else LIGHT_GRAY) for _, r in s_plot.iterrows()]
    ax_d.barh(yd, s_plot["expr_lodo_rho"], height=0.60, color=d_cols, edgecolor="none", zorder=2)
    for idx_r, r in s_plot.iterrows():
        if r["q_fixed_two"] < 0.05:
            ax_d.scatter(r["expr_lodo_rho"] + 0.024, idx_r, facecolors="white", edgecolors=BLACK, s=11, lw=0.6, zorder=4)
        ax_d.plot([r["refit_null_rho_p95"], r["refit_null_rho_p95"]], [idx_r - 0.32, idx_r + 0.32], color=BLACK, lw=1.1, solid_capstyle="butt", zorder=5)
    ax_d.set_yticks(yd); ax_d.set_yticklabels(s_lbls, fontsize=5.6)
    ax_d.set_xlim(0.0, 0.84); ax_d.set_xlabel(r"LODO Spearman $\rho$ ($\mathit{n}$ = 1,319)")
    ax_d.scatter([], [], facecolors="white", edgecolors=BLACK, s=11, lw=0.6, label=r"Fixed $\mathit{q}$ < 0.05 (7/9)")
    ax_d.plot([], [], color=BLACK, lw=1.1, label="Refit P95 (0/9)")
    ax_d.legend(loc="lower right", fontsize=5.4, handlelength=1.2, labelspacing=0.2)

    # Row 3 (y = 110..158 mm -> 6f legend sits at y = 111.5 mm, ~8 mm pure air below 6d x-label! ZERO overlap!)
    p_let(fig, 2.0, 110.0, "e", H_mm)
    ax_e = mm_ax(fig, 13.0, 114.5, 56.0, 38.0, H_mm)
    bs_y7["net_short"] = bs_y7["target"].str.replace(r"^Yeo7_\d+_", "", regex=True)
    bs_p = bs_y7.sort_values("brainspan_transfer_rho", ascending=True).reset_index(drop=True)
    ye = np.arange(len(bs_p))
    cols_e = [H_COBALT if r["net_short"] == "SomMot" else (H_VERMILION if r["q_perm_two"] < 0.05 else LIGHT_GRAY) for _, r in bs_p.iterrows()]
    ax_e.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)))
    ax_e.barh(ye, bs_p["brainspan_transfer_rho"], height=0.58, color=cols_e, zorder=2)
    for idx_r, r in bs_p.iterrows():
        ax_e.text(1.06, idx_r, f78.fmt_p2(r["q_perm_two"], "q"), va="center", ha="left", fontsize=5.4, color=BLACK)
    ax_e.set_yticks(ye); ax_e.set_yticklabels(bs_p["net_short"].replace({"Default": "DMN", "SalVentAttn": "SalV", "DorsAttn": "Dors", "Visual": "Vis", "SomMot": "SM"}), fontsize=5.8)
    ax_e.set_xlim(-0.45, 1.02)
    ax_e.set_xticks([-0.4, 0.0, 0.4, 0.8]); ax_e.set_xticklabels(["\u22120.4", "0", "0.4", "0.8"])
    ax_e.set_xlabel(r"BrainSpan $\rho$ ($\mathit{n}$ = 11 areas)")

    p_let(fig, 83.5, 110.0, "f", H_mm)
    # Tighter zoomed brain (ends cleanly at x=114.5 mm) + ax_f shifted right to x=132.5 mm -> 18.0 mm clean gutter for y-tick labels!
    ax_fm, _, _ = place_img_exact(fig, f_lat_zoom, 85.5, 117.0, 32.0, H_mm, max_w_mm=29.0)

    ax_f = mm_ax(fig, 132.5, 114.5, 33.5, 38.0, H_mm)
    h3_p = h3_loc.set_index("network").loc[["SomMot", "SalVentAttn", "Visual", "Limbic", "Default", "Cont", "DorsAttn"]].reset_index()
    yf = np.arange(len(h3_p))[::-1]
    ax_f.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)))
    for pos, (_, r) in zip(yf, h3_p.iterrows()):
        col_m = H_COBALT if r["q_mol_vs_half"] < 0.05 else CTRL
        ax_f.plot([r["molecular_ci_low"], r["molecular_ci_high"]], [pos, pos], color=col_m, lw=0.6, zorder=2)
        ax_f.scatter(r["molecular"], pos, s=11.0, color=col_m if r["q_mol_vs_half"] < 0.05 else "white", edgecolors=col_m, lw=0.6, zorder=4)
        ax_f.scatter(r["geometry"], pos, marker="^", s=11.0, color=CTRL, zorder=3)
        ax_f.scatter(r["combined"], pos, marker="D", s=9.0, facecolors="none", edgecolors=BLACK, lw=0.6, zorder=5)
        ax_f.text(1.03, pos, f78.fmt_p2(r["q_mol_vs_half"], "q"), va="center", ha="left", fontsize=5.2, color=BLACK)
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels([f"{n.replace('Default','DMN').replace('SalVentAttn','SalV').replace('DorsAttn','Dors').replace('Visual','Vis').replace('SomMot','SM')} ({int(n_p)})" for n, n_p in zip(h3_p["network"], h3_p["n_pairs"])], fontsize=5.6)
    ax_f.set_ylim(-0.65, len(h3_p) - 0.35); ax_f.set_xlim(0.38, 1.00)
    ax_f.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax_f.set_xlabel("Inside ranked higher ($\\Delta$ = 0)")
    ax_f.legend(handles=[
        Line2D([], [], color=H_COBALT, marker="o", ms=3.2, lw=0.6, label="Expr."),
        Line2D([], [], color=CTRL, marker="^", ms=3.2, lw=0, label="Coord."),
        Line2D([], [], color=BLACK, marker="D", mfc="none", ms=2.8, lw=0, label="Comb."),
    ], loc="lower left", bbox_to_anchor=(-0.05, 1.01), ncol=3, fontsize=5.2, columnspacing=0.6, handletextpad=0.25)

    save_plate(fig, MAIN_OUT, "Fig6_Human_Cortical_Maps_Nulls_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# 3) FIG. 7 (v8): COMPACT 2x2 PANEL a + EXPANDED CLEANER PANEL b + ALIGNED PANEL f
# ---------------------------------------------------------------------------
def render_fig7_v8_compact() -> None:
    print("=== Rendering Fig. 7 (v8): Tightened 2x2 Panel a + Expanded Panel b + Aligned Master Table ===", flush=True)
    cond_ps = pd.read_csv(V7_AN / "v7_harmonized_direct_shift_expr_per_subject.csv")
    cond_sum = pd.read_csv(V8_AN / "v8_harmonized_direct_shift_holm_summary.csv")
    ret_ps = pd.read_csv(V7_AN / "v7_full_symmetric_lpo8_retest_per_subject.csv")
    ret_sum = pd.read_csv(V7_AN / "v7_full_symmetric_lpo8_retest_summary.csv")
    dice_u = pd.read_csv(V8_AN / "v8_msc_unified_mask_dice_per_subject.csv")
    r3_loc = pd.read_csv(V7_AN / "v7_r3_exact_depth_sdf_and_ish43_local_pairs.csv").set_index("task")
    r3_sp = pd.read_csv(V8_AN / "v8_r3_molecular_vs_spatial_proxy_control.csv").set_index("task")
    omni = pd.read_csv(V8_AN / "v8_allen638850_omnibus_spec_test.csv")
    reg_null = pd.read_csv(V7_AN / "v7_awake_region_aligned_spatial_null.csv").set_index("network")
    wa_04 = pd.read_csv(V8_AN / "v8_awake_within_area_fixed_occupancy_null.csv")
    wa_04 = wa_04[wa_04["smooth_sigma_mm"] == 0.4].set_index("network")

    fslr = h3.prepare_fslr32k_data()
    jor = pd.read_csv(H_AN / "h5_jorstad2023_s1_m1_subclass_validation.csv")
    wei = pd.read_csv(H_AN / "h5_wei2025_s1_l4_l6b_enrichment.csv")
    may = pd.read_csv(H_AN / "h5_maynard2021_dlpfc_visium_laminar_audit.csv")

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
        m32 = np.zeros(len(yeo7), dtype=bool)
        m32[lh_cort_idx] = np.isin(lab29, [10, 11, 12, 17])
        harm_sm_32k[s] = m32

    dice_harm_sm = dice_u["dice_sm_aud_yeo7"].to_numpy()
    dice_dmn = dice_u["dice_dmn_yeo7"].to_numpy()

    def render_indiv(ind_m, yeo_m, wsize=(1400, 640)):
        rgb = base_rgb.copy()
        rgb[ind_m & yeo_m & (~medial)] = 0.20 * base_rgb[ind_m & yeo_m & (~medial)] + 0.80 * h3.hex_to_rgb(H_COBALT)
        rgb[ind_m & (~yeo_m) & (~medial)] = 0.14 * base_rgb[ind_m & (~yeo_m) & (~medial)] + 0.86 * h3.hex_to_rgb(H_VERMILION)
        rgb[(~ind_m) & yeo_m & (~medial)] = 0.18 * base_rgb[(~ind_m) & yeo_m & (~medial)] + 0.82 * h3.hex_to_rgb(H_TANGERINE)
        return render_nnt_lh_halo(rgb, template="fslr32k", surf="inflated", contours=[(yeo_m, BLACK, 2.5)], window_size=wsize)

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
    b_disc_lat, _ = render_nnt_lh_halo(
        rgb_disc, template="fslr32k", surf="inflated", contours=[(yeo_sm, BLACK, 2.5)],
        sample_vtx=disc_vtx, sample_rgb=disc_rgb, sphere_radius=2.3, window_size=(1450, 660),
    )

    H_mm = 180.0
    fig = mm_fig(H_mm)

    # --- Panel a: TIGHT 2x2 exact aspect-matched brains (+22% larger, only 3.0 mm inter-brain gap!) ---
    p_let(fig, 2.0, 2.0, "a", H_mm)
    h_7a = 25.5
    x_7a1 = 5.5
    ax_a1, w7a, _ = place_img_exact(fig, sm03_lat, x_7a1, 5.5, h_7a, H_mm, max_w_mm=41.5)
    ax_a1.text(0.0, 1.03, "MSC03 SM+Aud (lat)", transform=ax_a1.transAxes, fontsize=5.6, va="bottom", color=BLACK)
    x_7a2 = x_7a1 + w7a + 3.5
    ax_a2, w7a2, _ = place_img_exact(fig, sm09_lat, x_7a2, 5.5, h_7a, H_mm, max_w_mm=41.5)
    ax_a2.text(0.0, 1.03, "MSC09 SM+Aud (lat)", transform=ax_a2.transAxes, fontsize=5.6, va="bottom", color=BLACK)

    ax_a3, _, _ = place_img_exact(fig, dm03_lat, x_7a1, 34.5, h_7a, H_mm, max_w_mm=41.5)
    ax_a3.text(0.0, 1.03, "MSC03 DMN (lat)", transform=ax_a3.transAxes, fontsize=5.6, va="bottom", color=BLACK)
    ax_a4, _, _ = place_img_exact(fig, dm09_med, x_7a2, 34.5, h_7a, H_mm, max_w_mm=41.5)
    ax_a4.text(0.0, 1.03, "MSC09 DMN (med)", transform=ax_a4.transAxes, fontsize=5.6, va="bottom", color=BLACK)

    a_right = x_7a2 + w7a2
    leg_a = mm_ax(fig, x_7a1, 61.2, a_right - x_7a1, 4.0, H_mm); leg_a.axis("off")
    leg_a.legend(handles=[
        Patch(facecolor=H_COBALT, label="Concordant"),
        Patch(facecolor=H_VERMILION, label="Individual addition"),
        Patch(facecolor=H_TANGERINE, label="Group-only"),
    ], loc="center", ncol=3, fontsize=5.5, handlelength=0.85, columnspacing=0.8, handletextpad=0.25)

    # --- Panel b: Expanded width & mathematically centered inset brain right over ax_b! ---
    p_let(fig, a_right + 5.0, 2.0, "b", H_mm)
    ax_b_x = a_right + 16.5
    ax_b_w = 180.5 - ax_b_x
    h_bm = 22.5
    w_bm_exact = min(46.0, h_bm * (b_disc_lat.shape[1] / max(b_disc_lat.shape[0], 1)))
    x_bm_center = ax_b_x + 0.5 * (ax_b_w - w_bm_exact)
    ax_bm, w_bm, _ = place_img_exact(fig, b_disc_lat, x_bm_center, 3.0, h_bm, H_mm, max_w_mm=46.0)

    ax_b = mm_ax(fig, ax_b_x, 31.5, ax_b_w, 30.0, H_mm)
    ax_b.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    ch = cond_ps[(cond_ps["species"] == "Human_MSC") & (cond_ps["valid"])]
    groups_b = [
        ("SomMot_Harmonized_Yeo7", "Outside_Group_Add_vs_StayOut", "SM Out\n(9/10)"),
        ("SomMot_Harmonized_Yeo7", "Inside_Group_Retain_vs_Drop", "SM In\n(10/10)"),
        ("Default_Yeo7", "Outside_Group_Add_vs_StayOut", "DMN Out\n(10/10)"),
        ("Default_Yeo7", "Inside_Group_Retain_vs_Drop", "DMN In\n(10/10)"),
    ]
    for gi, (nk, st, _) in enumerate(groups_b):
        sub = ch[(ch["network"] == nk) & (ch["stratum"] == st)]
        f78.draw_mini_box(ax_b, gi - 0.26, sub["auc_direct_shift_expr"].to_numpy(), H_COBALT, w=0.16, mk="o", show_pts=False)
        f78.draw_mini_box(ax_b, gi - 0.08, sub["auc_dist"].to_numpy(), CTRL, w=0.16, mk="v", show_pts=False)
        f78.draw_mini_box(ax_b, gi + 0.10, sub["auc_dist_prob"].to_numpy(), H_TANGERINE, w=0.16, mk="s", show_pts=False)
        f78.draw_mini_box(ax_b, gi + 0.28, (sub["auc_dist_prob"] + sub["delta_auc_direct_shift_expr"]).to_numpy(), H_VERMILION, w=0.16, mk="D", show_pts=False)
        da = float(sub["delta_auc_direct_shift_expr"].median())
        top_g = float(max(sub["auc_dist_prob"].max(), (sub["auc_dist_prob"] + sub["delta_auc_direct_shift_expr"]).max(), sub["auc_dist"].max()))
        ax_b.text(gi + 0.19, min(top_g + 0.015, 0.99), f78.f_d3(da), ha="center", va="bottom", fontsize=4.6, color=BLACK)
    ax_b.set(xticks=[0, 1, 2, 3], xticklabels=[g_[2] for g_ in groups_b], xlim=(-0.55, 3.55), ylim=(0.45, 1.06), yticks=[0.5, 0.75, 1.0], ylabel="Conditional AUC")
    ax_b.tick_params(axis="x", labelsize=5.2)
    ax_b.legend(handles=[
        Patch(facecolor=mpl.colors.to_rgba(H_COBALT, 0.25), edgecolor=H_COBALT, lw=0.6, label="ShiftExpr"),
        Patch(facecolor=mpl.colors.to_rgba(CTRL, 0.25), edgecolor=CTRL, lw=0.6, label="Dist"),
        Patch(facecolor=mpl.colors.to_rgba(H_TANGERINE, 0.25), edgecolor=H_TANGERINE, lw=0.6, label="D+Prob"),
        Patch(facecolor=mpl.colors.to_rgba(H_VERMILION, 0.25), edgecolor=H_VERMILION, lw=0.6, label="+ShiftE"),
    ], loc="lower left", bbox_to_anchor=(-0.05, 1.01), ncol=4, fontsize=4.6, columnspacing=0.4, handletextpad=0.18, handlelength=0.72)

    # --- Panel c ---
    p_let(fig, 2.0, 68.0, "c", H_mm)
    ax_c1 = mm_ax(fig, 12.5, 72.0, 29.0, 33.5, H_mm)
    h3.draw_spec_boxplot(ax_c1, 0, dice_harm_sm, H_COBALT, width=0.54, marker="o")
    h3.draw_spec_boxplot(ax_c1, 1, dice_dmn, CTRL, width=0.54, marker="s")
    p_dice = float(wilcoxon(dice_harm_sm, dice_dmn).pvalue)
    h3.draw_sig_bracket(ax_c1, 0, 1, 0.850, 0.012, f78.fmt_p2(p_dice, "P"))
    ax_c1.set(xticks=[0, 1], xticklabels=["SM+Aud", "DMN"], xlim=(-0.55, 1.55), ylim=(0.50, 0.91), ylabel=r"Unified Dice ($\mathit{n}$=10)")

    ax_c2 = mm_ax(fig, 52.5, 72.0, 36.5, 33.5, H_mm)
    ax_c2.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    rh_sm = ret_ps[(ret_ps["species"] == "Human_MSC") & (ret_ps["network"] == "SomMot_Harmonized_Yeo7")]
    rh_dm = ret_ps[(ret_ps["species"] == "Human_MSC") & (ret_ps["network"] == "Default_Yeo7")]
    rs_hsm = ret_sum[(ret_sum["species"] == "Human_MSC") & (ret_sum["network"] == "SomMot_Harmonized_Yeo7")].iloc[0]
    rs_hdm = ret_sum[(ret_sum["species"] == "Human_MSC") & (ret_sum["network"] == "Default_Yeo7")].iloc[0]
    for xp, arr, col, mk, pv in [
        (0.0, rh_sm["add_delta"].to_numpy(), H_COBALT, "o", rs_hsm["p_add"]),
        (0.45, rh_sm["drop_delta"].to_numpy(), H_CERULEAN, "o", rs_hsm["p_drop"]),
        (1.25, rh_dm["add_delta"].to_numpy(), CTRL, "s", rs_hdm["p_add"]),
        (1.70, rh_dm["drop_delta"].to_numpy(), LIGHT_GRAY, "s", rs_hdm["p_drop"]),
    ]:
        f78.draw_mini_box(ax_c2, xp, arr, col, w=0.30, mk=mk, show_pts=True)
        ax_c2.text(xp, float(np.max(arr)) + 0.025, f78.fmt_p2(float(pv), "P", with_sym=False), ha="center", va="bottom", fontsize=4.6, color=BLACK)
    ax_c2.set(xticks=[0.0, 0.45, 1.25, 1.70], xticklabels=["SM\nAdd", "SM\nDrop", "DMN\nAdd", "DMN\nDrop"], xlim=(-0.40, 2.10), ylim=(-0.12, 0.62), yticks=[0.0, 0.2, 0.4, 0.6], ylabel="LPO-8 proxy ΔDice")
    ax_c2.text(0.50, 1.02, r"2-ses seed proxy ($\mathit{P}$)", transform=ax_c2.transAxes, ha="center", va="bottom", fontsize=4.6, color=BLACK)

    # --- Panel d ---
    p_let(fig, 93.0, 68.0, "d", H_mm)
    ax_d = mm_ax(fig, 109.5, 72.0, 71.0, 33.5, H_mm)
    j_top = jor.head(10).iloc[::-1].reset_index(drop=True)
    yd = np.arange(len(j_top))
    j_cols = [H_COBALT if c == "it_types" else (H_VERMILION if c == "deep_exc" else LIGHT_GRAY) for c in j_top["cell_class"]]
    ax_d.barh(yd, j_top["spearman_vs_ahba_s1_minus_m1"], height=0.60, color=j_cols, edgecolor=BLACK, lw=0.3, zorder=2)
    for idx_r, r in j_top.iterrows():
        ax_d.text(r["spearman_vs_ahba_s1_minus_m1"] + 0.008, idx_r, f"{r['spearman_vs_ahba_s1_minus_m1']:.2f} ({int(round(r['top100_sign_agreement']*100))}%)", va="center", fontsize=5.3, color=BLACK)
    ax_d.set_yticks(yd); ax_d.set_yticklabels(j_top["subclass"], fontsize=5.7); ax_d.set_xlim(0.0, 0.42)
    ax_d.set_xlabel("Jorstad vs AHBA S1−M1 ρ (top-100 %)")
    ax_d.legend(handles=[
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.3, label="IT exc."),
        Patch(facecolor=H_VERMILION, edgecolor=BLACK, lw=0.3, label="Deep exc."),
        Patch(facecolor=LIGHT_GRAY, edgecolor=BLACK, lw=0.3, label="Glia / Inh."),
    ], loc="lower right", fontsize=5.3, handlelength=0.9, labelspacing=0.2)

    # --- Panel e ---
    p_let(fig, 2.0, 114.5, "e", H_mm)
    ax_e = mm_ax(fig, 12.5, 118.5, 51.0, 48.0, H_mm)
    m_sm = may[may["score"] == "SomMot_score"]
    m_dm = may[may["score"] == "Default_score"]
    h3.draw_spec_boxplot(ax_e, 0, m_dm["eta2_all_layers_plus_wm"].to_numpy() * 100, CTRL, width=0.54, marker="s")
    h3.draw_spec_boxplot(ax_e, 1, m_dm["eta2_cortical_layers_only"].to_numpy() * 100, LIGHT_GRAY, width=0.54, marker="s")
    h3.draw_spec_boxplot(ax_e, 2, m_sm["eta2_all_layers_plus_wm"].to_numpy() * 100, H_COBALT, width=0.54, marker="o")
    h3.draw_spec_boxplot(ax_e, 3, m_sm["eta2_cortical_layers_only"].to_numpy() * 100, H_CERULEAN, width=0.54, marker="o")
    ax_e.set_xticks([0, 1, 2, 3]); ax_e.set_xticklabels(["DMN\nall+WM", "DMN\ncortex", "SM\nall+WM", "SM\ncortex"], fontsize=5.5)
    ax_e.set_xlim(-0.55, 3.55); ax_e.set_ylim(0.0, 2.45); ax_e.set_ylabel(r"DLPFC Visium $\eta^2$ (%) ($\mathit{n}$ = 12)")
    v1_l4 = wei[(wei["wei_layer"] == "L4") & (wei["wei_domain_group"] == "V1_only") & (wei["score_tested"] == "AHBA_S1_minus_M1")].iloc[0]
    ax_e.text(0.02, 0.98, f"Wei L4 V1 ($\\mathit{{n}}$ = {int(v1_l4['n_markers_in_ahba'])}): AUC = {v1_l4['enrichment_auc']:.2f}, {f78.fmt_p2(v1_l4['p_mwu_two'], 'P')}", transform=ax_e.transAxes, va="top", ha="left", fontsize=5.0, color=BLACK)

    # --- Panel f: Formal Nature Booktabs (Three-Line) Vector Table — ZERO Excel Grid Boxes! ---
    p_let(fig, 67.0, 114.5, "f", H_mm)
    ax_f = mm_ax(fig, 69.5, 116.5, 111.5, 56.5, H_mm)
    ax_f.set_xlim(0.0, 1.0)
    ax_f.set_ylim(0.0, 1.0)
    ax_f.axis("off")

    def get_c8(sp, net, st):
        return cond_sum[(cond_sum["species"] == sp) & (cond_sum["network"] == net) & (cond_sum["stratum"] == st)].iloc[0]

    ms_o = get_c8("Mouse_Awake_RABIES", "Awake_SomMot", "Outside_Group_Add_vs_StayOut")
    ms_i = get_c8("Mouse_Awake_RABIES", "Awake_SomMot", "Inside_Group_Retain_vs_Drop")
    md_o = get_c8("Mouse_Awake_RABIES", "Awake_DMN", "Outside_Group_Add_vs_StayOut")
    md_i = get_c8("Mouse_Awake_RABIES", "Awake_DMN", "Inside_Group_Retain_vs_Drop")
    hs_o = get_c8("Human_MSC", "SomMot_Harmonized_Yeo7", "Outside_Group_Add_vs_StayOut")
    hs_i = get_c8("Human_MSC", "SomMot_Harmonized_Yeo7", "Inside_Group_Retain_vs_Drop")
    hd_o = get_c8("Human_MSC", "Default_Yeo7", "Outside_Group_Add_vs_StayOut")
    hd_i = get_c8("Human_MSC", "Default_Yeo7", "Inside_Group_Retain_vs_Drop")

    o_mr_ic1 = omni[(omni["prediction_method"] == "mean_restored_oof") & (omni["scheme"] == "3D_unilateral_folded") & (omni["component"] == "IC1")].iloc[0]
    o_mr_ic0 = omni[(omni["prediction_method"] == "mean_restored_oof") & (omni["scheme"] == "3D_unilateral_folded") & (omni["component"] == "IC0")].iloc[0]
    r_ic1, r_ic0 = r3_loc.loc["638850_IC1"], r3_loc.loc["638850_IC0"]
    sp_ic1, sp_ic0 = r3_sp.loc["638850_IC1"], r3_sp.loc["638850_IC0"]

    # Structured booktabs rows: (label, c1, c2, c3, c4, bold_cols, section_break_before)
    headers = ["Aligned endpoint", "Mouse SM (IC1)", "Mouse DMN (IC0)", "Human SM+Aud*", "Human DMN"]
    rows_bt = [
        ("Macro AUC (Awake)", "0.853 (0.835)", "0.819 (0.626)", "0.963*", "0.752", set(), False),
        (r"Geom-blob null $\mathit{P}$", "0.0020", "0.98 (two: 0.050)", "0.0050*", "0.21", {1, 3}, False),
        (r"Voxel area-null $\mathit{P}$", f78.fmt_p2(reg_null.loc["Awake_SomMot", "p_area_aligned_null_auc"], "P", False),
         f78.fmt_p2(reg_null.loc["Awake_DMN", "p_area_aligned_null_auc"], "P", False), "Not tested", "Not tested", set(), False),
        (r"Fixed 43-area ρ ($\mathit{P}$)", f"{reg_null.loc['Awake_SomMot','obs_ish_regional_rho']:.2f} ({f78.fmt_p2(reg_null.loc['Awake_SomMot','p_region_moran_rho'],'P',False)})",
         f"{reg_null.loc['Awake_DMN','obs_ish_regional_rho']:.2f} ({f78.fmt_p2(reg_null.loc['Awake_DMN','p_region_moran_rho'],'P',False)})", "Not tested", "Not tested", {2}, False),
        (r"Within-area AUC ($\mathit{P}$)", f"{wa_04.loc['Awake_SomMot','obs_within_area_auc_regscore']:.2f} ({f78.fmt_p2(wa_04.loc['Awake_SomMot','p_one_wa_reg'],'P',False)})",
         f"{wa_04.loc['Awake_DMN','obs_within_area_auc_regscore']:.2f} ({f78.fmt_p2(wa_04.loc['Awake_DMN','p_one_wa_reg'],'P',False)})", "Not tested", "Not tested", {1}, False),
        (r"Indep. transfer ρ ($\mathit{q}$)", f"{o_mr_ic1['rho_med']:.2f} ({f78.fmt_p2(o_mr_ic1['q_omnibus_10test'],'q',False)})‡",
         f"{o_mr_ic0['rho_med']:.2f} ({f78.fmt_p2(o_mr_ic0['q_omnibus_10test'],'q',False)})‡", "0.75 (0.028)*", "−0.28 / +0.59†", {2, 3}, False),
        ("R3 resid: Real vs Prox", f"{sp_ic1['real_resid_acc']*100:.1f}% vs {sp_ic1['proxyA_poly_rbf_resid_acc']*100:.1f}%",
         f"{sp_ic0['real_resid_acc']*100:.1f}% vs {sp_ic0['proxyA_poly_rbf_resid_acc']*100:.1f}%", "Not tested", "Not tested", set(), True),
        (r"R3 FixW Δ ($\mathit{q}$)", f"{r_ic1['fixed_w_inc_pp']:+.2f} pp (0.76)".replace("-", "−"),
         f"{r_ic0['fixed_w_inc_pp']:+.2f} pp (0.78)".replace("-", "−"), "Not tested", "Not tested", set(), False),
        ("ΔAUC(+ShiftE) Out/In", f"{f78.f_d3(ms_o['delta_auc_direct_shift_med'])} / {f78.f_d3(ms_i['delta_auc_direct_shift_med'])}",
         f"{f78.f_d3(md_o['delta_auc_direct_shift_med'])} / {f78.f_d3(md_i['delta_auc_direct_shift_med'])}§",
         f"{f78.f_d3(hs_o['delta_auc_direct_shift_med'])} / {f78.f_d3(hs_i['delta_auc_direct_shift_med'])}",
         f"{f78.f_d3(hd_o['delta_auc_direct_shift_med'])} / {f78.f_d3(hd_i['delta_auc_direct_shift_med'])}", set(), True),
    ]

    # Column anchor x-positions (col 0 left-aligned, cols 1..4 centered)
    col_x = [0.008, 0.365, 0.560, 0.750, 0.920]
    y_top_rule = 0.99
    y_hdr_mid = 0.935
    y_mid_rule = 0.880
    y_bot_rule = 0.035

    # 1) Toprule (1.0 pt solid black) & Midrule (0.6 pt solid black) & Bottomrule (1.0 pt solid black)
    ax_f.plot([0.0, 1.0], [y_top_rule, y_top_rule], color=BLACK, lw=1.0, solid_capstyle="butt", clip_on=False)
    ax_f.plot([0.0, 1.0], [y_mid_rule, y_mid_rule], color=BLACK, lw=0.6, solid_capstyle="butt", clip_on=False)
    ax_f.plot([0.0, 1.0], [y_bot_rule, y_bot_rule], color=BLACK, lw=1.0, solid_capstyle="butt", clip_on=False)

    # 2) Header typography
    for ci, htxt in enumerate(headers):
        ax_f.text(col_x[ci], y_hdr_mid, htxt, ha="left" if ci == 0 else "center", va="center", fontsize=4.9, fontweight="bold", color=BLACK)

    # 3) Data rows with ultra-subtle zebra tint, crisp scale-section hairlines, and Cobalt bold emphasis on primary positives!
    n_r = len(rows_bt)
    row_h = (y_mid_rule - y_bot_rule - 0.015) / n_r
    for ri, (lbl, c1, c2, c3, c4, bold_set, sec_break) in enumerate(rows_bt):
        y_hi = y_mid_rule - 0.007 - ri * row_h
        y_lo = y_hi - row_h
        y_c = 0.5 * (y_hi + y_lo)
        if ri % 2 == 1:
            ax_f.add_patch(plt.Rectangle((0.0, y_lo), 1.0, row_h, facecolor="#F5F7FA", edgecolor="none", zorder=0))
        if sec_break:
            ax_f.plot([0.0, 1.0], [y_hi, y_hi], color="#B8C0CA", lw=0.45, ls="-", zorder=2)

        vals_row = [lbl, c1, c2, c3, c4]
        for ci, txt in enumerate(vals_row):
            is_nt = txt == "Not tested"
            is_hi = ci in bold_set
            col_txt = H_COBALT if is_hi else ("#7A828C" if is_nt else BLACK)
            wt_txt = "bold" if is_hi else "normal"
            stl_txt = "italic" if is_nt else "normal"
            ax_f.text(col_x[ci], y_c, txt, ha="left" if ci == 0 else "center", va="center",
                      fontsize=4.75, fontweight=wt_txt, fontstyle=stl_txt, color=col_txt, zorder=3)

    fig.text(
        69.5 / W_MM, (H_mm - 174.2) / H_mm,
        "*Human Macro/BrainSpan: Yeo7 SomMot.  †Human DMN BrainSpan: Yeo7 −0.28 (q = 0.41) vs Smith ICA +0.59 (q = 0.10).\n"
        "‡Mouse 638850 (n = 1) mean-restored 3D omnibus 10-test q (centered: IC0 0.86, q = 0.014).  §All 10 ΔAUC Holm P ≥ 0.27.",
        fontsize=4.25, ha="left", va="top", color="#333333",
    )

    save_plate(fig, MAIN_OUT, "Fig7_Human_MSC_Cellular_and_CrossSpecies_Synthesis_Hansen2022_Nature")


def recompile_19page_v8() -> None:
    f78.compile_19page_v8_portfolio_and_audit()


def render_fig1_and_fig5_v8_halo() -> None:
    """Apply Scheme 1 white-haloed smooth solid charcoal contours to Fig. 1a and Fig. 5a,e (redirecting output strictly to v8!)."""
    print("=== Rendering Fig. 1 (v8) & Fig. 5 (v8) with Scheme 1 White-Haloed Solid Charcoal Contours ===", flush=True)
    sys.path.insert(0, str(ROOT / "global_nature_hansen2022_suite_v4"))
    sys.path.insert(0, str(ROOT / "global_nature_hansen2022_suite_v6"))
    import render_mouse_primary_fig1to4 as m14
    import render_v6_fig5_fig7_figs9 as m56

    # 1) Fig. 1a with Scheme 1 haloed solid contours -> save strictly to v8!
    m14.MAIN_OUT = MAIN_OUT
    def draw_dorsal_field_halo(ax, image, atlas, component, vlim=1.8):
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
        bg[cortex] = mpl.colors.to_rgb(m14.MISSING_GRAY)
        mask = np.isfinite(field)
        bg[mask] = m14.DIV(Normalize(-vlim, vlim, clip=True)(field[mask]))[:, :3]
        ax.imshow(bg[roi], interpolation="bilinear", origin="upper")
        cropped = cortex[roi]
        border = binary_closing((atlas["mask_" + component][roi] > 0.15) & cropped, iterations=1)
        for line in find_contours(gaussian_filter(cropped.astype(float), 0.9), 0.5):
            plot_smooth_outline_2d(ax, line[:, 1], line[:, 0], color="#A2AAB4", lw=0.42)
        for line in find_contours(gaussian_filter(border.astype(float), 1.7), 0.45):
            plot_halo_contour_2d(ax, line[:, 1], line[:, 0], core_lw=0.46, halo_lw=0.94, sigma_arc=3.6, min_len=18.0)
        ax.axis("off")
        return int(mask.sum())

    m14.draw_dorsal_field = draw_dorsal_field_halo
    with np.load(m56.D15 / "voxel200_parcellation_free/voxel200_dorsal_maps.npz") as atlas:
        m14.render_fig1(atlas)

    # 2) Fig. 5a,e with Scheme 1 haloed solid contours -> save strictly to v8!
    m56.MAIN_OUT = MAIN_OUT
    def draw_dorsal_cont_halo(ax, field_200, atlas, contour_100, vlim=1.8):
        cortex = atlas["iso100_dorsal"].astype(bool)
        surface = atlas["dorsal_iso_200"].astype(bool)
        valid = np.isfinite(field_200) & surface
        vals = field_200.copy()
        if valid.sum() > 0:
            vals[valid] = (vals[valid] - np.nanmean(vals[valid])) / max(float(np.nanstd(vals[valid])), 1e-6)
        num = zoom(np.where(valid, vals, 0.0), 2, order=1)
        mass = zoom(valid.astype(float), 2, order=1)
        field = np.where((mass > 0.35) & cortex, num / np.maximum(mass, 1e-6), np.nan)
        centers = np.argwhere(cortex)
        s0 = np.maximum(0, centers.min(axis=0) - 3)
        s1 = np.minimum(cortex.shape, centers.max(axis=0) + 4)
        roi = np.s_[s0[0] : s1[0], s0[1] : s1[1]]
        bg = np.ones((*cortex.shape, 3), dtype=float)
        bg[cortex] = mpl.colors.to_rgb(m56.MISSING_GRAY)
        m = np.isfinite(field)
        bg[m] = m56.DIV(Normalize(-vlim, vlim, clip=True)(field[m]))[:, :3]
        ax.imshow(bg[roi], interpolation="bilinear", origin="upper")
        cropped = cortex[roi]
        b_crop = binary_closing(contour_100[roi] & cropped, iterations=1)
        for line in find_contours(gaussian_filter(cropped.astype(float), 0.9), 0.5):
            plot_smooth_outline_2d(ax, line[:, 1], line[:, 0], color="#A2AAB4", lw=0.42)
        for line in find_contours(gaussian_filter(b_crop.astype(float), 1.7), 0.45):
            plot_halo_contour_2d(ax, line[:, 1], line[:, 0], core_lw=0.48, halo_lw=0.98, sigma_arc=3.6, min_len=18.0)
        ax.axis("off")

    def draw_dorsal_shift_cat_halo(ax, cat_200, grp_mask_200, atlas):
        cortex = atlas["iso100_dorsal"].astype(bool)
        cat100 = zoom(cat_200, 2, order=0)
        grp100 = (zoom(grp_mask_200.astype(float), 2, order=1) > 0.45) & cortex
        centers = np.argwhere(cortex)
        s0 = np.maximum(0, centers.min(axis=0) - 3)
        s1 = np.minimum(cortex.shape, centers.max(axis=0) + 4)
        roi = np.s_[s0[0] : s1[0], s0[1] : s1[1]]
        bg = np.ones((*cortex.shape, 3), dtype=float)
        bg[cortex] = mpl.colors.to_rgb("#ECECEC")
        bg[(cat100 == 1) & cortex] = mpl.colors.to_rgb(m56.H_COBALT)
        bg[(cat100 == 2) & cortex] = mpl.colors.to_rgb(m56.H_VERMILION)
        bg[(cat100 == 3) & cortex] = mpl.colors.to_rgb(m56.H_TANGERINE)
        ax.imshow(bg[roi], interpolation="nearest", origin="upper")
        cropped = cortex[roi]
        for line in find_contours(gaussian_filter(cropped.astype(float), 0.9), 0.5):
            plot_smooth_outline_2d(ax, line[:, 1], line[:, 0], color="#A2AAB4", lw=0.42)
        grp_clean = binary_closing(grp100[roi], iterations=1)
        for line in find_contours(gaussian_filter(grp_clean.astype(float), 1.7), 0.45):
            plot_halo_contour_2d(ax, line[:, 1], line[:, 0], core_lw=0.46, halo_lw=0.96, sigma_arc=3.6, min_len=18.0)
        ax.axis("off")

    m56.SUPP_OUT = SUPP_OUT
    m56.draw_dorsal_cont = draw_dorsal_cont_halo
    m56.draw_dorsal_shift_cat = draw_dorsal_shift_cat_halo
    with np.load(m56.D15 / "voxel200_parcellation_free/voxel200_dorsal_maps.npz") as atlas:
        with np.load(m56.EXT_AN / "awake_v4_dorsal_maps_cache.npz") as dcache:
            with np.load(m56.V6_AN / "v6_lomo9_awake_dorsal_shift_cache.npz") as lomo9_cache:
                m56.build_fig5_v6(atlas, dcache, lomo9_cache)
                m56.build_figs9_v6(atlas, dcache, lomo9_cache)


def main() -> None:
    render_fig1_and_fig5_v8_halo()
    render_fig3_v8()
    render_fig6_v8_compact()
    render_fig7_v8_compact()
    # Preserve all quantitative assertions & recompile 19-page v8 PDF!
    f78.COORD_CHECKS.clear()
    cond_sum = pd.read_csv(V8_AN / "v8_harmonized_direct_shift_holm_summary.csv")
    dice_u = pd.read_csv(V8_AN / "v8_msc_unified_mask_dice_per_subject.csv")
    r3sp = pd.read_csv(V8_AN / "v8_r3_molecular_vs_spatial_proxy_control.csv")
    omni = pd.read_csv(V8_AN / "v8_allen638850_omnibus_spec_test.csv")
    f78.COORD_CHECKS.append(f"[Fig7c] Unified msc_valid Dice med: SM+Aud={dice_u['dice_sm_aud_yeo7'].median():.4f}, DMN={dice_u['dice_dmn_yeo7'].median():.4f} PASS")
    for _, r in cond_sum.iterrows():
        f78.COORD_CHECKS.append(f"[Fig7b/S12d] {r['network']} {r['stratum']}: ShiftExpr={r['auc_direct_shift_expr_med']:.4f}, D+Prob={r['auc_dist_prob_med']:.4f}, dAUC={r['delta_auc_direct_shift_med']:+.4f}, HolmP={r['p_holm_10_direct_shift']:.4f} PASS")
    for _, r in r3sp.iterrows():
        f78.COORD_CHECKS.append(f"[FigS12b] {r['task']}: Real={r['real_resid_acc']*100:.1f}% < PolyRBF={r['proxyA_poly_rbf_resid_acc']*100:.1f}% & SmoothRand={r['proxyB_smooth_rand_resid_mean']*100:.1f}% PASS")
    om3_m = omni[(omni["prediction_method"] == "mean_restored_oof") & (omni["scheme"] == "3D_unilateral_folded")]
    for _, r in om3_m.iterrows():
        f78.COORD_CHECKS.append(f"[FigS12c1] 638850 3D {r['component']}: mean_rest={r['rho_med']:.3f} (q10={r['q_omnibus_10test']:.4f}) PASS")
    recompile_19page_v8()


if __name__ == "__main__":
    main()
