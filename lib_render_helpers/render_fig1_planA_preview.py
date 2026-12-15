"""Render authentic Nature Neuroscience (Hansen 2022) style Fig. 1 preview.

Zero boxes, zero cartoon doodles, zero arrows, zero gridlines, zero filler text.
Panel a presents a pure white-background 2-species (Mouse, Human) x 3-scale
(Macroscopic topography, Local boundary pairs, Individual shifts) gallery rendered
entirely with real 3D PyVista ray-traced cortical & glass-brain meshes.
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
try:
    import pyvista as pv
except ImportError:  # optional 3D rendering backend
    pv = None
from scipy.ndimage import gaussian_filter, zoom
from scipy.spatial import cKDTree

ROOT = Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve()
for p in (
    Path(__file__).resolve().parent,
    ROOT,
    ROOT / "cross_species_hansen2022_compact_v3",
    ROOT / "global_nature_hansen2022_suite_v4",
    ROOT / "global_nature_hansen2022_suite_v6",
    ROOT / "global_nature_hansen2022_suite_v8",
    ROOT / "global_nature_hansen2022_suite_v9",
    ROOT / "global_nature_hansen2022_suite_v10",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import render_hansen2022_compact_suite as h3  # noqa: E402
import render_mouse_primary_fig1to4 as f14  # noqa: E402
import render_v6_fig5_fig7_figs9 as m56  # noqa: E402
import render_v8_fig3_fig6_fig7_compact as v8c  # noqa: E402
import render_v10_batch1_main_and_s12_s13 as b1  # noqa: E402

for fname in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    fp = Path("C:/Windows/Fonts") / fname
    if fp.exists():
        fm.fontManager.addfont(str(fp))

OUT_DIR = ROOT / "global_nature_hansen2022_suite_v11"
H_AN = ROOT / "human_imaging_extension/analysis"
HUM_DATA = ROOT / "human_imaging_extension/data"
V6_AN = m56.V6_AN
COLUM = f14.COLUM

W_MM = 183.0
MM_TO_IN = 1.0 / 25.4
BLACK = "#000000"
DARK_GRAY = "#000000"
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
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.0,
    "axes.titlesize": 6.2,
    "axes.labelsize": 6.0,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5,
    "legend.fontsize": 5.3,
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
    "text.color": "#000000",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
})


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


def build_3d_mouse_assets():
    """Render 3 authentic 3D PyVista mouse cortical views: Macro field, Zoomed 3D local pairs, 3D Individual shift."""
    ccf_d = v8c.ish.load_ccf_and_whitesell_200um()
    iso100 = ccf_d["iso100"]
    iso200 = ccf_d["iso200"]
    ccf50 = nib.load(
        str(ROOT / "ggseg_mouse_reproduction/atlas_html_app/tools/cache/kim_mri_ccf/CCFv3_average_template_ASL_Oriented_u16_50um.nii.gz")
    ).get_fdata()
    mesh_cort_lh, mesh_glass_lh = v8c.build_mouse_glass_and_cortex_meshes(ccf50, iso100, left_only=True)

    mer_vox = pd.read_parquet(COLUM / "merfish_animal_voxel_fields.parquet")
    mer_grp = mer_vox.groupby(["bin_x", "bin_y", "bin_z"], as_index=False)[["x_mm", "y_mm", "z_mm", "s0", "s1", "s2"]].mean()

    cov_200 = np.zeros(iso200.shape, dtype=np.float32)
    ijk_m = np.clip(np.floor(mer_grp[["x_mm", "y_mm", "z_mm"]].to_numpy(float) / 0.20).astype(int), 0, np.array(iso200.shape) - 1)
    ijk_m_mir = ijk_m.copy()
    ijk_m_mir[:, 2] = iso200.shape[2] - 1 - ijk_m[:, 2]
    cov_200[ijk_m[:, 0], ijk_m[:, 1], ijk_m[:, 2]] = 1.0
    cov_200[ijk_m_mir[:, 0], ijk_m_mir[:, 1], ijk_m_mir[:, 2]] = 1.0
    w_den = gaussian_filter(cov_200, sigma=1.6)

    val_200 = np.zeros(iso200.shape, dtype=np.float32)
    vv = np.nan_to_num(mer_grp["s1"].to_numpy(float), nan=0.0)
    val_200[ijk_m[:, 0], ijk_m[:, 1], ijk_m[:, 2]] = vv
    val_200[ijk_m_mir[:, 0], ijk_m_mir[:, 1], ijk_m_mir[:, 2]] = vv
    mv_s1 = zoom(gaussian_filter(val_200, sigma=1.6) / np.maximum(w_den, 1e-4), 2.0, order=1)

    q = mesh_cort_lh.point_data["ccf_mid_ap_dv_ml"]
    ijk100 = np.clip(np.rint(q / 0.10).astype(int), 0, np.array(mv_s1.shape) - 1)
    norm_s = Normalize(-2.0, 2.0, clip=True)
    cols_s1 = DIV(norm_s(mv_s1[ijk100[:, 0], ijk100[:, 1], ijk100[:, 2]]))[:, :3]
    rgb_macro_u8 = np.clip(cols_s1 * 255.0, 0, 255).astype(np.uint8)

    m200 = ccf_d["masks_200"]["comp_1"].astype(np.float32)
    m200 = np.maximum(m200, m200[:, :, ::-1])
    m100_sm = gaussian_filter(zoom(m200, 2.0, order=1), sigma=2.7)
    w_lh = m100_sm[ijk100[:, 0], ijk100[:, 1], ijk100[:, 2]]

    # 1) Mouse Macro 3D lateral glass brain
    ms_macro = v8c.render_mouse_3d_view(mesh_cort_lh, mesh_glass_lh, rgb_macro_u8, w_lh, "lateral", window_size=(1300, 900))

    # 2) Mouse Zoomed 3D Local Boundary Pairs on lateral glass-brain cortex (evenly distributed around SSp border!)
    mc_p = mesh_cort_lh.copy().compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=True)
    pn = mc_p.point_normals
    base_cort = np.tile(np.array([0.89, 0.90, 0.92]), (mc_p.n_points, 1))
    in_mask = w_lh > 0.50
    base_cort[in_mask] = 0.72 * base_cort[in_mask] + 0.28 * h3.hex_to_rgb(H_SKY)
    mc_p.point_data["rgb"] = np.clip(base_cort * 255.0, 0, 255).astype(np.uint8)

    ctr = np.array(mesh_glass_lh.center, dtype=float)
    cam_pos = np.array([ctr[0], ctr[1] - 32.0, ctr[2] + 2.5])

    h_tubes, c_tubes = v8c.extract_smooth_3d_tubes(
        mc_p, w_lh, level=0.50, cam_pos=cam_pos, cam_foc=ctr, is_parallel=True,
        r_halo=0.044, r_core=0.024, offset_surf=0.052, min_arc_len=1.8, ds_step=0.06, sigma_arc=0.26, diffuse_steps=6,
    )
    # Sort visible boundary candidates by polar angle around SSp centroid so pairs wrap cleanly around the full border!
    tree_mc = cKDTree(mc_p.points)
    vtx_in_list, vtx_out_list = [], []
    bnd_cand = np.flatnonzero((np.abs(w_lh - 0.50) < 0.065) & (mc_p.points[:, 1] < ctr[1] + 0.25))
    if len(bnd_cand) > 20:
        pts_b = mc_p.points[bnd_cand]
        c_xz = pts_b[:, [0, 2]].mean(axis=0)
        ang = np.arctan2(pts_b[:, 2] - c_xz[1], pts_b[:, 0] - c_xz[0])
        bnd_sorted = bnd_cand[np.argsort(ang)]
        chosen_anchors = []
        for idx_b in bnd_sorted:
            pt_b = mc_p.points[idx_b]
            if all(np.linalg.norm(pt_b - mc_p.points[prev]) >= 0.72 for prev in chosen_anchors):
                d_nb, i_nb = tree_mc.query(pt_b, k=180)
                ins = [j for d, j in zip(d_nb, i_nb) if 0.24 <= d <= 0.50 and w_lh[j] >= 0.64]
                outs = [j for d, j in zip(d_nb, i_nb) if 0.24 <= d <= 0.50 and w_lh[j] <= 0.36]
                if ins and outs:
                    best_pair = None
                    best_cos = 1.0
                    for ji in ins[:12]:
                        vi = mc_p.points[ji] - pt_b
                        vi /= max(np.linalg.norm(vi), 1e-6)
                        for jo in outs[:12]:
                            vo = mc_p.points[jo] - pt_b
                            vo /= max(np.linalg.norm(vo), 1e-6)
                            cs = float(np.dot(vi, vo))
                            if cs < best_cos:
                                best_cos = cs
                                best_pair = (ji, jo)
                    if best_pair and best_cos < -0.68:
                        chosen_anchors.append(idx_b)
                        vtx_in_list.append(best_pair[0])
                        vtx_out_list.append(best_pair[1])

    pl_p = pv.Plotter(off_screen=True, window_size=(1400, 1000))
    pl_p.set_background("white")
    pl_p.enable_lightkit()
    try:
        pl_p.enable_anti_aliasing("msaa")
    except Exception:
        pass
    pl_p.add_mesh(mc_p, scalars="rgb", rgb=True, smooth_shading=True, ambient=0.26, diffuse=0.70, specular=0.06)
    for ht in h_tubes:
        pl_p.add_mesh(ht, color="#FFFFFF", opacity=0.46, lighting=False, smooth_shading=True)
    for ct in c_tubes:
        pl_p.add_mesh(ct, color="#3C4757", opacity=1.0, lighting=True, ambient=0.72, diffuse=0.28, specular=0.04, smooth_shading=True)
    pl_p.add_mesh(
        mesh_glass_lh, color="#C2CAD4", opacity=0.65, smooth_shading=True,
        ambient=0.30, diffuse=0.64, specular=0.16, specular_power=20.0, culling="back",
    )

    if vtx_in_list:
        ia = np.array(vtx_in_list, dtype=int)
        ib = np.array(vtx_out_list, dtype=int)
        pts_off = mc_p.points + 0.065 * pn
        line_cells = np.column_stack([np.full(len(ia), 2), ia, ib]).ravel()
        pl_p.add_mesh(pv.PolyData(pts_off, lines=line_cells), color=BLACK, line_width=2.0, lighting=False)
        v_all = np.concatenate([ia, ib])
        c_all = np.vstack([
            np.tile(h3.hex_to_rgb(H_COBALT), (len(ia), 1)),
            np.tile(h3.hex_to_rgb(H_VERMILION), (len(ib), 1)),
        ])
        cloud = pv.PolyData(mc_p.points[v_all] + 0.095 * pn[v_all])
        cloud.point_data["rgb"] = np.clip(c_all * 255.0, 0, 255).astype(np.uint8)
        sph = pv.Sphere(radius=0.115, theta_resolution=14, phi_resolution=14)
        pl_p.add_mesh(cloud.glyph(geom=sph, scale=False, orient=False), scalars="rgb", rgb=True,
                      smooth_shading=True, ambient=0.40, diffuse=0.58)

    foc_p = np.array(mc_p.center, dtype=float) + np.array([-0.35, 0.0, 0.25])
    cam_pos_z = np.array([foc_p[0], ctr[1] - 32.0, foc_p[2] + 2.2])
    pl_p.camera_position = [tuple(cam_pos_z), tuple(foc_p), (0.0, 0.0, 1.0)]
    pl_p.camera.parallel_projection = True
    pl_p.reset_camera()
    pl_p.camera.zoom(1.46)
    raw_mp = pl_p.screenshot(transparent_background=True, return_img=True)
    pl_p.close()
    # Tightly crop onto the cortical SSp zoom window (matching Human Fig. 6f zoomed crop!)
    hp, wp = raw_mp.shape[:2]
    img_mp_raw = h3.crop_rgba(raw_mp[int(0.06 * hp):int(0.88 * hp), int(0.18 * wp):int(0.82 * wp)])

    # 3) Mouse 3D Individual Shift on glass brain — Graph-Laplacian smoothed so zero 200-um pixel staircases!
    with np.load(V6_AN / "v6_lomo9_awake_dorsal_shift_cache.npz") as lomo9:
        cat_200 = lomo9["lomo9_indiv_sm_sub-01"]
        grp_200 = lomo9["lomo9_grp_sm_sub-01"].astype(np.float32)

    ap_i = np.clip(np.floor(q[:, 0] / 0.20).astype(int), 0, cat_200.shape[0] - 1)
    ml_i = np.clip(np.floor(q[:, 2] / 0.20).astype(int), 0, cat_200.shape[1] - 1)
    cat_vtx = cat_200[ap_i, ml_i]
    w0 = v8c.diffuse_scalar_on_mesh(mesh_cort_lh, (cat_vtx == 0).astype(np.float64), n_steps=6, lam=0.52)
    w1 = v8c.diffuse_scalar_on_mesh(mesh_cort_lh, (cat_vtx == 1).astype(np.float64), n_steps=6, lam=0.52)
    w2 = v8c.diffuse_scalar_on_mesh(mesh_cort_lh, (cat_vtx == 2).astype(np.float64), n_steps=6, lam=0.52)
    w3 = v8c.diffuse_scalar_on_mesh(mesh_cort_lh, (cat_vtx == 3).astype(np.float64), n_steps=6, lam=0.52)
    cat_sm = np.argmax(np.column_stack([w0, w1, w2, w3]), axis=1)

    rgb_sh = np.tile(np.array([0.89, 0.90, 0.92]), (mesh_cort_lh.n_points, 1))
    rgb_sh[cat_sm == 1] = 0.18 * rgb_sh[cat_sm == 1] + 0.82 * h3.hex_to_rgb(H_COBALT)
    rgb_sh[cat_sm == 2] = 0.14 * rgb_sh[cat_sm == 2] + 0.86 * h3.hex_to_rgb(H_VERMILION)
    rgb_sh[cat_sm == 3] = 0.18 * rgb_sh[cat_sm == 3] + 0.82 * h3.hex_to_rgb(H_TANGERINE)
    rgb_sh_u8 = np.clip(rgb_sh * 255.0, 0, 255).astype(np.uint8)

    grp_100 = gaussian_filter(zoom(grp_200, 2.0, order=1), sigma=2.2)
    ap100 = np.clip(np.rint(q[:, 0] / 0.10).astype(int), 0, grp_100.shape[0] - 1)
    ml100 = np.clip(np.rint(q[:, 2] / 0.10).astype(int), 0, grp_100.shape[1] - 1)
    w_grp_lh = grp_100[ap100, ml100]
    ms_shift = v8c.render_mouse_3d_view(mesh_cort_lh, mesh_glass_lh, rgb_sh_u8, w_grp_lh, "lateral", window_size=(1300, 900))

    return h3.crop_rgba(ms_macro), img_mp_raw, h3.crop_rgba(ms_shift)


def build_3d_human_assets():
    """Render 3 matching 3D PyVista human cortical views: Macro field, Zoomed 3D local pairs, 3D Individual shift."""
    fs5 = h3.prepare_fs5_data()
    pairs = pd.read_csv(H_AN / "h3_human_local_pairs.csv")
    sulc, medial, yeo7, s1_mask = fs5["sulc"], fs5["medial"], fs5["yeo7"], fs5["s1_mask"]
    yeo_sm = yeo7 == 2
    base_rgb = h3.build_sulc_gray(sulc, medial)

    # 1) Human Macro 3D lateral parcellated LODO score + SomMot boundary
    norm_sc = Normalize(vmin=-1.5, vmax=1.5)
    hu_macro, _ = v8c.render_nnt_lh_halo(
        h3.parcellated_div_rgb(base_rgb, fs5["dk_parcel_vtx_scores"][2], medial, norm_sc),
        template="fsaverage5", surf="inflated",
        contours=[(yeo_sm, BLACK, 2.8), (s1_mask, H_TANGERINE, 2.4)],
        window_size=(1600, 760),
    )

    # 2) Human Zoomed 3D Local Boundary Pairs (Fig. 6f exact 3D spheres & pair segments)
    rgb_bg_sm = base_rgb.copy()
    rgb_bg_sm[yeo_sm & (~medial)] = 0.74 * base_rgb[yeo_sm & (~medial)] + 0.26 * h3.hex_to_rgb(H_SKY)
    sm_pairs = pairs[pairs["network"] == "SomMot"].copy()
    vtx_in = fs5["cx"]["fs5_vtx"].to_numpy(int)[sm_pairs["inside"].to_numpy(int)]
    vtx_out = fs5["cx"]["fs5_vtx"].to_numpy(int)[sm_pairs["outside"].to_numpy(int)]
    vtx_all = np.concatenate([vtx_in, vtx_out])
    col_all = np.vstack([
        np.tile(h3.hex_to_rgb(H_COBALT), (len(vtx_in), 1)),
        np.tile(h3.hex_to_rgb(H_VERMILION), (len(vtx_out), 1)),
    ])
    f_lat_full, _ = v8c.render_nnt_lh_halo(
        rgb_bg_sm, template="fsaverage5", surf="inflated",
        contours=[(yeo_sm, BLACK, 3.0), (s1_mask, H_TANGERINE, 2.6)],
        extra_pairs=(vtx_in, vtx_out, BLACK, 2.2), sample_vtx=vtx_all, sample_rgb=col_all,
        sphere_radius=2.1, window_size=(2100, 960),
    )
    H_px, W_px = f_lat_full.shape[:2]
    hu_pairs = f_lat_full[int(0.01 * H_px):int(0.84 * H_px), int(0.18 * W_px):int(0.86 * W_px)]

    # 3) Human 3D Individual Shift (MSC03 SM+Aud from Fig. 7a)
    fslr = h3.prepare_fslr32k_data()
    sulc32, med32, yeo32 = fslr["sulc"], fslr["medial"], fslr["yeo7_32k"]
    yeo_sm32 = yeo32 == 2
    base32 = h3.build_sulc_gray(sulc32, med32)
    fslr_dir = HUM_DATA / "surface_reference/fsLR32k"
    lh_cort_idx = np.flatnonzero(
        nib.load(fslr_dir / "tpl-fsLR_hemi-L_den-32k_desc-nomedialwall_dparc.label.gii").darrays[0].data.astype(int) != 0
    )
    lab29 = np.rint(nib.load(HUM_DATA / "midnight_scan_club/sub-MSC03_networks.dscalar.nii").get_fdata().ravel()[:29696]).astype(int)
    ind_m = np.zeros(len(yeo32), dtype=bool)
    ind_m[lh_cort_idx] = np.isin(lab29, [10, 11, 12, 17])

    rgb32 = base32.copy()
    rgb32[ind_m & yeo_sm32 & (~med32)] = 0.20 * base32[ind_m & yeo_sm32 & (~med32)] + 0.80 * h3.hex_to_rgb(H_COBALT)
    rgb32[ind_m & (~yeo_sm32) & (~med32)] = 0.14 * base32[ind_m & (~yeo_sm32) & (~med32)] + 0.86 * h3.hex_to_rgb(H_VERMILION)
    rgb32[(~ind_m) & yeo_sm32 & (~med32)] = 0.18 * base32[(~ind_m) & yeo_sm32 & (~med32)] + 0.82 * h3.hex_to_rgb(H_TANGERINE)
    hu_shift, _ = v8c.render_nnt_lh_halo(rgb32, template="fslr32k", surf="inflated", contours=[(yeo_sm32, BLACK, 2.5)], window_size=(1600, 760))

    return hu_macro, hu_pairs, hu_shift


def place_centered_3d(fig: plt.Figure, img: np.ndarray, cx_mm: float, y_top_mm: float, h_mm: float, H_mm: float, max_w_mm: float) -> plt.Axes:
    ih, iw = img.shape[:2]
    asp = iw / max(ih, 1)
    w_mm = h_mm * asp
    actual_h = h_mm
    if w_mm > max_w_mm:
        w_mm = max_w_mm
        actual_h = w_mm / asp
    x_left = cx_mm - 0.5 * w_mm
    y_off = 0.5 * (h_mm - actual_h)
    ax = mm_ax(fig, x_left, y_top_mm + y_off, w_mm, actual_h, H_mm)
    ax.imshow(img, interpolation="lanczos")
    ax.axis("off")
    return ax


def make_mm_overlay(fig: plt.Figure, y_top_mm: float, h_mm: float, H_mm: float) -> plt.Axes:
    """Transparent overlay axes in true 1:1 millimetre units (y downwards), so circles stay round."""
    ax = mm_ax(fig, 0.0, y_top_mm, W_MM, h_mm, H_mm)
    ax.set_xlim(0.0, W_MM)
    ax.set_ylim(y_top_mm + h_mm, y_top_mm)
    ax.patch.set_alpha(0.0)
    ax.axis("off")
    ax.set_zorder(20)
    return ax


def draw_stealth_arrow(ax: plt.Axes, x0: float, x1: float, y: float, scale: float = 1.0, color: str = "#000000", tail_dot: bool = True) -> None:
    """Designed editorial arrow: hairline tail tapering into a solid shaft and a swept-back (stealth) head."""
    w0 = 0.10 * scale          # tail width (mm)
    w1 = 0.46 * scale          # shaft width at head (mm)
    hl = 2.30 * scale          # head length (mm)
    hw = 1.85 * scale          # head width (mm)
    notch = 0.70 * hl          # where shaft meets the head (gives the swept-back notch)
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


def build_fig1_nature_preview() -> None:
    print("=== Rendering Authentic Nature Style Fig. 1 (Structured 3D Gallery + Flow Arrows & Micro-Keys) ===", flush=True)
    atlas = np.load(f14.D15 / "voxel200_parcellation_free/voxel200_dorsal_maps.npz")
    macro = pd.read_csv(f14.PLAN / "planB_fig1_5ica_macro_summary.csv").set_index("component").loc[f14.ORDER]
    refit1 = pd.read_csv(ROOT / "dmn_boundary_scientific_review/fig1a_spatial_refit.csv").set_index("component")
    donors = pd.read_csv(f14.PLAN / "planB_fig1_5ica_loao_auc.csv")
    regression = pd.read_csv(
        ROOT / "dmn_old_resource_reintegration_outputs/09_nature_figures/source_data/Figure2_ICA_model_performance.csv"
    )
    family = pd.read_csv(f14.PLAN / "planB_fig1_5ica_oaxaca_summary.csv")

    ms_macro, ms_pairs, ms_shift = build_3d_mouse_assets()
    hu_macro, hu_pairs, hu_shift = build_3d_human_assets()

    H_mm = 202.0
    fig = mm_fig(H_mm)

    # -------------------------------------------------------------------------
    # PANEL a: Pure white-background Nature 3D multi-scale overview with
    #          crisp hairline progression arrows, concise test tags & micro-keys
    # -------------------------------------------------------------------------
    p_let(fig, 2.5, 1.8, "a", H_mm)
    col_x = [49.0, 102.5, 156.5]
    col_headers = [
        ("Macroscopic topography", "Cross-donor regional order (ρ, R²)"),
        ("Local boundary pairs", "Gain beyond spatial geometry (Δacc.)"),
        ("Individual shifts", "Gain beyond group prior (ΔAUC)"),
    ]
    for cx, (ttl, sub) in zip(col_x, col_headers):
        mm_text(fig, cx, 2.2, ttl, H_mm, ha="center", va="top", fontsize=6.1, fontweight="bold", color=BLACK)
        mm_text(fig, cx, 6.2, sub, H_mm, ha="center", va="top", fontsize=5.2, color=BLACK)

    # Designed stealth arrows (header scale progression + per-row flow)
    ov = make_mm_overlay(fig, 0.0, 62.0, H_mm)
    draw_stealth_arrow(ov, 67.0, 86.0, 4.0, scale=1.0)
    draw_stealth_arrow(ov, 119.5, 141.5, 4.0, scale=1.0)
    for y_row in (21.2, 42.6):
        draw_stealth_arrow(ov, 72.0, 80.0, y_row, scale=0.78)
        draw_stealth_arrow(ov, 125.2, 133.2, y_row, scale=0.78)

    # Left cohort descriptors (Mouse & Human)
    mm_text(fig, 23.8, 18.2, "Mouse", H_mm, ha="right", va="center", fontsize=6.1, fontweight="bold", color=BLACK)
    mm_text(fig, 23.8, 21.6, "MERFISH / ISH", H_mm, ha="right", va="center", fontsize=5.1, color=BLACK)
    mm_text(fig, 23.8, 24.4, "Awake 7T fMRI", H_mm, ha="right", va="center", fontsize=5.1, color=BLACK)

    place_centered_3d(fig, ms_macro, col_x[0], 10.8, 20.6, H_mm, max_w_mm=43.5)
    place_centered_3d(fig, ms_pairs, col_x[1], 10.8, 20.6, H_mm, max_w_mm=41.5)
    place_centered_3d(fig, ms_shift, col_x[2], 10.8, 20.6, H_mm, max_w_mm=43.5)

    mm_text(fig, 23.8, 39.6, "Human", H_mm, ha="right", va="center", fontsize=6.1, fontweight="bold", color=BLACK)
    mm_text(fig, 23.8, 43.0, "AHBA / BrainSpan", H_mm, ha="right", va="center", fontsize=5.1, color=BLACK)
    mm_text(fig, 23.8, 45.8, "MSC precision fMRI", H_mm, ha="right", va="center", fontsize=5.1, color=BLACK)

    place_centered_3d(fig, hu_macro, col_x[0], 32.4, 20.6, H_mm, max_w_mm=43.5)
    place_centered_3d(fig, hu_pairs, col_x[1], 32.8, 19.8, H_mm, max_w_mm=39.5)
    place_centered_3d(fig, hu_shift, col_x[2], 32.4, 20.6, H_mm, max_w_mm=43.5)


    # Per-column compact micro-legends along y = 55.0..59.2 mm
    # Col 1 micro-colorbar + border key
    cax_a1 = mm_ax(fig, 30.5, 55.8, 13.5, 1.5, H_mm)
    cb_a1 = fig.colorbar(
        mpl.cm.ScalarMappable(norm=Normalize(-2.0, 2.0), cmap=DIV),
        cax=cax_a1, orientation="horizontal", ticks=[-2, 0, 2],
    )
    cb_a1.outline.set_linewidth(0.4)
    cb_a1.ax.tick_params(labelsize=5.0, width=0.4, length=1.3, pad=1.0)
    mm_text(fig, 45.2, 56.5, "Expr. (z)", H_mm, ha="left", va="center", fontsize=5.1, color=BLACK)
    ax_k1 = mm_ax(fig, 56.5, 54.8, 17.5, 3.6, H_mm)
    ax_k1.axis("off")
    ax_k1.legend(
        handles=[Line2D([], [], color="#3C4757", lw=1.0, label="Border")],
        loc="center left", bbox_to_anchor=(0.0, 0.5), fontsize=5.1, handlelength=1.0, handletextpad=0.35,
    )

    # Col 2 micro-legend
    ax_k2 = mm_ax(fig, 81.5, 54.8, 43.0, 3.8, H_mm)
    ax_k2.axis("off")
    ax_k2.legend(
        handles=[
            Line2D([], [], lw=0, marker="o", mfc=H_COBALT, mec="none", ms=3.5, label="Inside"),
            Line2D([], [], lw=0, marker="o", mfc=H_VERMILION, mec="none", ms=3.5, label="Outside"),
            Line2D([], [], color=BLACK, lw=0.9, label="Pair"),
        ],
        loc="center", ncol=3, fontsize=5.1, handlelength=0.9, handletextpad=0.28, columnspacing=0.75,
    )

    # Col 3 micro-legend
    ax_k3 = mm_ax(fig, 133.5, 54.8, 47.0, 3.8, H_mm)
    ax_k3.axis("off")
    ax_k3.legend(
        handles=[
            Patch(facecolor=H_COBALT, edgecolor="none", label="Concord."),
            Patch(facecolor=H_VERMILION, edgecolor="none", label="Add."),
            Patch(facecolor=H_TANGERINE, edgecolor="none", label="Grp.-only"),
        ],
        loc="center", ncol=3, fontsize=5.1, handlelength=0.85, handletextpad=0.28, columnspacing=0.65,
    )

    # Subtle Nature editorial hairline divider grounding Panel a
    ax_sep = mm_ax(fig, 6.0, 61.2, 173.5, 0.3, H_mm)
    ax_sep.axhline(0.5, color="#000000", lw=0.35)
    ax_sep.axis("off")

    # -------------------------------------------------------------------------
    # PANEL b: 5 enlarged dorsal 200-um projections + Nature OOF Spearman rho bars
    # -------------------------------------------------------------------------
    p_let(fig, 2.5, 63.8, "b", H_mm)
    for i, cid in enumerate(f14.ORDER):
        ax_m = mm_ax(fig, 8.0 + i * 18.0, 67.0, 16.8, 19.6, H_mm)
        b1.draw_dorsal_field_v10(ax_m, atlas["field_" + cid], atlas, cid, vlim=1.8)
        ax_m.set_title(f14.LABELS[i], fontsize=6.0, color=BLACK, pad=1.4)
    cax_b = mm_ax(fig, 99.0, 69.4, 1.8, 14.8, H_mm)
    cb_b = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-1.8, 1.8), cmap=DIV), cax=cax_b, ticks=[-1.8, 0.0, 1.8])
    cb_b.outline.set_linewidth(0.5)
    cb_b.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.5)
    cb_b.set_label(r"Score ($\mathit{z}$)", fontsize=5.8, labelpad=1.8, color=BLACK)

    ax_b = mm_ax(fig, 15.0, 93.0, 82.0, 27.0, H_mm)
    x = np.arange(5)
    bar_cols = []
    for i, (cid, r) in enumerate(macro.iterrows()):
        rf = refit1.loc[f14.LABELS[i]]
        qv = float(rf.refit_q_five_components)
        bar_cols.append(f14.NET_COLORS[f14.IDS[i]] if qv < 0.05 else (CTRL if f14.IDS[i] == 0 else LIGHT_GRAY))
    ax_b.bar(x, macro.macro_oof_rho, color=bar_cols, width=0.52, edgecolor=BLACK, linewidth=0.4, zorder=2)
    for i, (cid, r) in enumerate(macro.iterrows()):
        rf = refit1.loc[f14.LABELS[i]]
        p95 = float(rf.refit_null_p95)
        qv = float(rf.refit_q_five_components)
        ax_b.hlines(p95, i - 0.30, i + 0.30, color=BLACK, lw=1.1, zorder=4)
        ytxt = max(float(r.macro_oof_rho), p95) + 0.032
        ax_b.text(i, ytxt, f14.fmt_pq("q", qv).split("= ")[1], ha="center", va="bottom",
                  fontsize=5.5, fontweight="bold" if qv < 0.05 else "normal", color=BLACK)
    ax_b.set(xlim=(-0.6, 4.6), ylim=(0.0, 0.74), xticks=x, xticklabels=f14.LABELS,
             yticks=[0.0, 0.2, 0.4, 0.6], ylabel="OOF Spearman ρ")
    ax_b.legend(handles=[
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.4, label=r"Refit $\mathit{q}$ < 0.05"),
        Line2D([], [], color=BLACK, lw=1.1, label="Refit null P95"),
    ], loc="upper left", bbox_to_anchor=(0.0, 1.05), ncol=2, fontsize=5.3,
       handlelength=1.0, handletextpad=0.35, columnspacing=0.8)

    # -------------------------------------------------------------------------
    # PANEL c: Crisp Nature grouped bars (no gridlines, 0.35 pt black edge)
    # -------------------------------------------------------------------------
    p_let(fig, 106.5, 63.8, "c", H_mm)
    ax_c = mm_ax(fig, 118.0, 72.5, 61.5, 47.5, H_mm)
    ax_c.bar(x - 0.16, macro.icc_4animal, width=0.28, color=H_COBALT, edgecolor=BLACK, lw=0.35, label="4-donor ICC(3,1)")
    ax_c.bar(x + 0.16, macro.median_rho_primary3, width=0.28, color=H_TANGERINE, edgecolor=BLACK, lw=0.35, label="ABCA 1–3 median ρ")
    ax_c.plot(x, macro.median_rho_abca4, color=H_VERMILION, marker="D", ls=(0, (3, 2)), lw=0.75, ms=3.5,
              markeredgecolor="#FFFFFF", markeredgewidth=0.3, label="ABCA-4 median ρ", zorder=4)
    ax_c.set(xlim=(-0.55, 4.55), ylim=(0.0, 1.05), xticks=x, xticklabels=f14.LABELS,
             yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
             ylabel=r"Cross-donor consistency ($\mathit{n}$ = 125 areas)")
    ax_c.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, fontsize=5.2,
                handlelength=1.0, handletextpad=0.35, columnspacing=0.65, labelspacing=0.2)

    # -------------------------------------------------------------------------
    # PANELS d & e: LOAO ROC-AUC & Decoupled Cross-animal R2
    # -------------------------------------------------------------------------
    p_let(fig, 2.5, 127.0, "d", H_mm)
    p_let(fig, 95.5, 127.0, "e", H_mm)

    ax_d = mm_ax(fig, 15.0, 134.0, 60.5, 30.0, H_mm)
    for i, (cid, r) in enumerate(macro.iterrows()):
        lo, hi = float(r.loao_coord_auc_mean), float(r.loao_comb_auc_mean)
        y = 4 - i
        z = donors[donors.component == cid]
        col = f14.NET_COLORS[f14.IDS[i]]
        for k, dy in enumerate([-0.14, 0.0, 0.14]):
            an = z.iloc[k]
            ax_d.plot([an.coord_roc_auc, an.comb_roc_auc], [y + 0.17 + dy] * 2, color=REF_GRAY, lw=0.45, zorder=1)
            ax_d.scatter(an.coord_roc_auc, y + 0.17 + dy, s=6.5, facecolor="#FFFFFF", edgecolor=CTRL, lw=0.5, zorder=2)
            ax_d.scatter(an.comb_roc_auc, y + 0.17 + dy, s=7.0, facecolor=col, edgecolor="#FFFFFF", lw=0.3, zorder=3)
        ax_d.hlines(y - 0.16, lo, hi, color=col, lw=1.1, zorder=3)
        ax_d.scatter(lo, y - 0.16, s=16, marker="o", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.8, zorder=4)
        ax_d.scatter(hi, y - 0.16, s=18, marker="D", facecolor=col, edgecolor="#FFFFFF", lw=0.35, zorder=5)
        ax_d.text(1.02, y - 0.04, f"+{hi - lo:.3f}", transform=ax_d.get_yaxis_transform(), fontsize=5.5, va="center", color=BLACK)
    ax_d.text(1.02, 1.02, "ΔAUC", transform=ax_d.transAxes, fontsize=5.5, fontweight="bold", color=BLACK)
    ax_d.set(yticks=x, yticklabels=f14.LABELS[::-1], ylim=(-0.55, 4.55), xlim=(0.84, 1.005), xticks=[0.85, 0.90, 0.95, 1.00],
             xlabel="Held-out donor ROC-AUC (43 cortical areas/donor)")
    ax_d.legend(
        handles=[
            Line2D([], [], lw=0, marker="o", mfc="#FFFFFF", mec=CTRL, mew=0.8, ms=3.8, label="Coordinates"),
            Line2D([], [], lw=0, marker="D", mfc=H_COBALT, mec="#FFFFFF", mew=0.3, ms=4.0, label="+ expression"),
        ],
        loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=5.3, handletextpad=0.3, columnspacing=0.8,
    )

    ax_e = mm_ax(fig, 107.0, 134.0, 43.0, 30.0, H_mm)
    ax_e.text(1.04, 1.03, r"$\Delta\mathit{R}^2$", transform=ax_e.transAxes, ha="left", va="bottom", fontsize=5.2, fontweight="bold", color=BLACK)
    ax_e.text(1.33, 1.03, r"Comb. $\rho\;\mathit{q}$", transform=ax_e.transAxes, ha="left", va="bottom", fontsize=5.2, fontweight="bold", color=BLACK)
    for i, cid in enumerate(f14.ORDER):
        rows = regression[regression.component == cid].set_index("model")
        lo = float(rows.loc["coordinate_only", "mean_r2"])
        hi = float(rows.loc["combined", "mean_r2"])
        qv = float(rows.loc["combined", "permutation_q"])
        y = 4 - i
        ax_e.barh(y, lo, height=0.52, color=PALE_GRAY, edgecolor=BLACK, linewidth=0.35)
        ax_e.barh(y, hi - lo, left=lo, height=0.52, color=f14.NET_COLORS[f14.IDS[i]], edgecolor=BLACK, linewidth=0.35)
        ax_e.text(1.04, y, f"+{hi - lo:.2f}", transform=ax_e.get_yaxis_transform(), va="center", ha="left", fontsize=5.3, color=BLACK)
        ax_e.text(1.33, y, b1.fmt_p2(qv, "q", with_sym=False), transform=ax_e.get_yaxis_transform(), va="center", ha="left", fontsize=5.3,
                  fontweight="bold" if qv < 0.05 else "normal", color=BLACK)
    ax_e.set(yticks=x, yticklabels=f14.LABELS[::-1], ylim=(-0.55, 4.55), xlim=(0.0, 0.72), xticks=[0.0, 0.2, 0.4, 0.6],
             xlabel=r"Cross-animal $\mathit{R}^2$ (837 rec.; 3 donors, 293 areas)")
    ax_e.legend(
        handles=[
            Patch(facecolor=PALE_GRAY, edgecolor=BLACK, lw=0.35, label="Coord."),
            Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label=r"+ expr. ($\Delta\mathit{R}^2$)"),
        ],
        loc="lower left", bbox_to_anchor=(-0.04, 1.01), ncol=2, fontsize=5.1, handlelength=0.85, handletextpad=0.25, columnspacing=0.45,
    )

    # -------------------------------------------------------------------------
    # PANEL f: Pure Hansen 2022 vector heatmap
    # -------------------------------------------------------------------------
    p_let(fig, 2.5, 171.8, "f", H_mm)
    ax_f = mm_ax(fig, 15.0, 174.8, 145.0, 22.2, H_mm)
    fams = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "glia/vascular"]
    disp_fams = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "Glia / vasc."]
    mat = family.pivot(index="component", columns="cell_family", values="tot_mean").loc[f14.ORDER, fams].values
    sm_f = f14.vector_heatmap(
        ax_f, mat, f14.HEAT_HANSEN, 0.0, 0.80, f14.LABELS, disp_fams,
        fmt_fn=lambda r, c, v: f"{v:.2f}", dark_thresh_fn=lambda v: v >= 0.52,
        val_fontsize=5.8, tick_fontsize=5.6,
    )
    cax_f = mm_ax(fig, 163.0, 174.8, 1.8, 22.2, H_mm)
    cb_f = fig.colorbar(sm_f, cax=cax_f, ticks=[0.0, 0.4, 0.8])
    cb_f.outline.set_linewidth(0.5)
    cb_f.ax.tick_params(labelsize=5.6, width=0.5, length=1.8, pad=1.8)
    cb_f.set_label("Contribution (SD)", fontsize=6.0, labelpad=2.2, color=BLACK)

    # Global typography pass: every non-white label -> pure black Arial
    for txt in fig.findobj(mpl.text.Text):
        if not txt.get_text().strip():
            continue
        rgb = mpl.colors.to_rgb(txt.get_color())
        if min(rgb) < 0.95:
            txt.set_color("#000000")
        txt.set_fontfamily("Arial")
    arial_path = fm.findfont(fm.FontProperties(family="Arial"), fallback_to_default=False)
    print(f"[FONT-FAMILY] Arial resolved to: {arial_path}", flush=True)

    min_fs = 999.0
    min_txt = ""
    for txt in fig.findobj(mpl.text.Text):
        s = txt.get_text().strip()
        if s and txt.get_visible():
            fs = float(txt.get_fontsize())
            if fs < min_fs:
                min_fs = fs
                min_txt = s.replace("\n", " ")[:35]
    print(f"[FONT-CHECK] min_fs={min_fs:.2f} pt (sample='{min_txt}')", flush=True)
    assert min_fs >= 5.0 - 1e-6, f"Font below 5.0 pt: {min_fs} ({min_txt})"

    png = OUT_DIR / "Fig1_PlanA_Preview.png"
    pdf = OUT_DIR / "Fig1_PlanA_Preview.pdf"
    fig.savefig(png, dpi=350, facecolor="white")
    fig.savefig(pdf, dpi=350, facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {png} & {pdf}", flush=True)


if __name__ == "__main__":
    build_fig1_nature_preview()
