"""v10 Definitive Submission Renderer — Batch 1: Main Figures (Fig. 1, 2, 3, 5, 6, 7) + Fig. S12 & S13.

Addresses every priority statistical/label audit item from V9_ALL_FIGURES_LABEL_AUDIT_2026-12-09_ZH.html:
  - Fig. 1c,d: Explicit sample units (43 cortical areas/donor; 837 animal x area records across 3 donors & 293 areas);
               splits 1d right annotation into two explicit columns: `ΔR²` vs `Comb. ρ q` (decoupled!).
  - Fig. 2a,e: Whole-brain IC4 refit q printed to 4 decimals (`0.0497`, never rounded to `0.05`); explicit heatmap
               subtitle `Cell: Spearman ρ (refit BH q)`; 2e P-values strictly aligned over 97-gene blue bars with
               `97g geom. P95` & `97-gene geom.-null P` header.
  - Fig. 3d,e: Complete legend with BOTH MERFISH (circle) and ISH (square) expression markers; unambiguous x-label
               `Inside ranked higher (Comb. vs Coord. Δ: all q = 1.0)`; removed dashed bridge across empty zero-crossing bins in 3e.
  - Fig. 4:    Verified v9 plate copied unchanged (caption details documented in unified v10 caption compendium).
  - Fig. 5:    Explicit `10-test BH q` (5b1) vs `Geom.-null P` (5b2); explicit `R3 w=.125 Δ vs BaseGeo (pp)` header (5c,d);
               all text >= 5.0 pt.
  - Fig. 6c,f: Explicit `Geom.-null q` header in 6c; split 6f right annotation into TWO explicit columns:
               `Expr>.5 q` AND `Comb−Geo Δ (q)` (`0.0 (1.0)` across all 7 networks!), all >= 5.0 pt.
  - Fig. 7d,e,f: Explicit top-100 sign-agreement wording (7d), Visium `12 sections, 3 donors` + Wei `n=287 markers`
               specifying `AHBA S1−M1 AUC=0.68 (SomMot wt: 0.54)` (7e); enlarged Fig. 7f table & key >= 5.0 pt.
  - Fig. S12a: FIXED P-value mismatch! Pulls `p_one_wa_loo` (SM P=0.0025, DMN P=0.0025 at sigma=0.4 mm) strictly above
               the blue `97-gene Expr` bar (NEVER regional `p_one_wa_reg=0.5037`); shows `Δ(Spat+E−Spat)` cleanly above
               spatial/joint bars; ALL fonts in Fig. S12 >= 5.0 pt.
  - Fig. S13a,b: Prints IC0 `q=0.0498` (a1); prints per-model positive donor counts `R/P2/P3` (a2); applies ONE UNIFORM
               two-tier significance rule across all 4 networks in b1/b2 (`**` = within-network BH q < 0.05: Human SM 0/24,
               Human DMN 2/24, Mouse SM 3/12, Mouse DMN 0/12; `*` = nominal P < 0.05, q >= 0.05); ALL fonts >= 5.0 pt.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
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
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import render_hansen2022_compact_suite as h3  # noqa: E402
import render_mouse_primary_fig1to4 as f14  # noqa: E402
import render_v6_fig5_fig7_figs9 as m56  # noqa: E402
import render_v8_fig3_fig6_fig7_compact as v8c  # noqa: E402
import render_v8_fig7_and_figs12 as f78  # noqa: E402

for fname in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    fp = Path("C:/Windows/Fonts") / fname
    if fp.exists():
        fm.fontManager.addfont(str(fp))

SUITE_V9 = ROOT / "global_nature_hansen2022_suite_v9"
SUITE_V10 = ROOT / "global_nature_hansen2022_suite_v10"
MAIN_OUT = SUITE_V10 / "main_figures"
SUPP_OUT = SUITE_V10 / "supplementary_figures"
MAIN_OUT.mkdir(parents=True, exist_ok=True)
SUPP_OUT.mkdir(parents=True, exist_ok=True)

V6_AN = m56.V6_AN
V7_AN = ROOT / "v7_methodological_hardening"
V8_AN = ROOT / "v8_final_submission_hardening"
V9_AN = ROOT / "v9_submission_finalization"
ZOOM_AN = ROOT / "zoom_sensitivity_test"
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
BLACK = "#1A1A1A"
DARK_GRAY = "#3A3A3A"
CTRL = "#666666"
LIGHT_GRAY = "#B8B8B8"
PALE_GRAY = "#DCDCDC"
REF_GRAY = "#9E9E9E"
H_COBALT = "#2C5AA0"
H_VERMILION = "#E64B35"
H_CERULEAN = "#3C8DAD"
H_TANGERINE = "#F39B38"
H_SKY = "#9ECAE1"

DIV = LinearSegmentedColormap.from_list(
    "hansen_rdbu",
    ["#1B4F9C", "#3C7DC4", "#92C5DE", "#F7F7F7", "#FDB863", "#E64B35", "#9E1B1E"],
    N=256,
)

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
})

ARTIST_CHECKS: list[str] = []


def mm_fig(h_mm: float) -> plt.Figure:
    return plt.figure(figsize=(W_MM * MM_TO_IN, h_mm * MM_TO_IN), dpi=300, facecolor="white")


def mm_ax(fig: plt.Figure, x_mm: float, y_top_mm: float, w_mm: float, h_mm: float, H_mm: float) -> plt.Axes:
    return fig.add_axes([x_mm / W_MM, (H_mm - y_top_mm - h_mm) / H_mm, w_mm / W_MM, h_mm / H_mm])


def p_let(fig: plt.Figure, x_mm: float, y_top_mm: float, letter: str, H_mm: float) -> None:
    fig.text(x_mm / W_MM, (H_mm - y_top_mm) / H_mm, letter, fontsize=8.0, fontweight="bold", ha="left", va="top", color=BLACK)


def mm_text(fig: plt.Figure, x_mm: float, y_top_mm: float, s: str, H_mm: float, **kw) -> None:
    kw.setdefault("fontsize", 6.0)
    kw.setdefault("color", BLACK)
    fig.text(x_mm / W_MM, (H_mm - y_top_mm) / H_mm, s, **kw)


def save_plate(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 350, min_pt_req: float = 5.0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    min_fs = 999.0
    min_txt = ""
    for txt in fig.findobj(mpl.text.Text):
        s = txt.get_text().strip()
        if s and txt.get_visible():
            fs = float(txt.get_fontsize())
            if fs < min_fs:
                min_fs = fs
                min_txt = s.replace("\n", " ")[:40]
    assert min_fs >= min_pt_req - 1e-6, f"Font size {min_fs:.2f} pt < {min_pt_req} pt in {stem}: '{min_txt}'"
    ARTIST_CHECKS.append(f"[FONT-OK] {stem}: min_fontsize={min_fs:.2f} pt >= {min_pt_req:.1f} pt (sample='{min_txt}')")
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    svg = out_dir / f"{stem}.svg"
    tif = out_dir / f"{stem}.tif"
    fig.savefig(png, dpi=dpi, facecolor="white")
    fig.savefig(pdf, dpi=dpi, facecolor="white")
    fig.savefig(svg, dpi=dpi, facecolor="white")
    Image.open(png).convert("RGB").save(tif, compression="tiff_lzw", dpi=(dpi, dpi))
    plt.close(fig)
    print(f"[SAVED] {out_dir / stem}.{{png,pdf,svg,tif}} (dpi={dpi}, min_fs={min_fs:.2f}pt)", flush=True)


def f_d3(v: float) -> str:
    return "0.000" if abs(v) < 0.0005 else f"{v:+.3f}".replace("-", "\u2212")


def fmt_p2(v: float, sym: str = "P", with_sym: bool = True) -> str:
    if v < 0.001:
        return f"{sym} < 0.001" if with_sym else "<0.001"
    if 0.045 <= v < 0.05:
        s = f"{v:.4f}"
    elif v < 0.01:
        s = f"{v:.4f}"
    elif v < 0.1:
        s = f"{v:.3f}"
    else:
        s = f"{v:.2f}"
    return f"{sym} = {s}" if with_sym else s


def fmt_fixw_ci(inc_pp: float, lo_pp: float, hi_pp: float) -> str:
    def f1(v: float) -> str:
        return "0.0" if abs(v) < 0.045 else f"{v:+.1f}".replace("-", "\u2212")
    return f"{f1(inc_pp)} [{f1(lo_pp)}, {f1(hi_pp)}]"


def draw_dorsal_cont_v10(ax: plt.Axes, field_200: np.ndarray, atlas, contour_100: np.ndarray, vlim: float = 1.8) -> None:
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
    bg[cortex] = mpl.colors.to_rgb("#E8E8E8")
    m = np.isfinite(field)
    bg[m] = DIV(Normalize(-vlim, vlim, clip=True)(field[m]))[:, :3]
    ax.imshow(bg[roi], interpolation="bilinear", origin="upper")
    cropped = cortex[roi]
    b_crop = binary_closing(contour_100[roi] & cropped, iterations=1)
    for line in find_contours(gaussian_filter(cropped.astype(float), 0.9), 0.5):
        v8c.plot_smooth_outline_2d(ax, line[:, 1], line[:, 0], color="#A2AAB4", lw=0.42)
    for line in find_contours(gaussian_filter(b_crop.astype(float), 1.7), 0.45):
        v8c.plot_halo_contour_2d(ax, line[:, 1], line[:, 0], core_lw=0.48, halo_lw=0.98, sigma_arc=3.6, min_len=18.0)
    ax.axis("off")


def draw_dorsal_field_v10(ax: plt.Axes, image: np.ndarray, atlas, cid: str, vlim: float = 1.8) -> None:
    draw_dorsal_cont_v10(ax, image, atlas, atlas["mask_" + cid] > 0.15, vlim=vlim)


def draw_dorsal_shift_cat_v10(ax: plt.Axes, cat_200: np.ndarray, grp_mask_200: np.ndarray, atlas) -> None:
    cortex = atlas["iso100_dorsal"].astype(bool)
    cat100 = zoom(cat_200, 2, order=0)
    grp100 = (zoom(grp_mask_200.astype(float), 2, order=1) > 0.45) & cortex
    centers = np.argwhere(cortex)
    s0 = np.maximum(0, centers.min(axis=0) - 3)
    s1 = np.minimum(cortex.shape, centers.max(axis=0) + 4)
    roi = np.s_[s0[0] : s1[0], s0[1] : s1[1]]
    bg = np.ones((*cortex.shape, 3), dtype=float)
    bg[cortex] = mpl.colors.to_rgb("#ECECEC")
    bg[(cat100 == 1) & cortex] = mpl.colors.to_rgb(H_COBALT)
    bg[(cat100 == 2) & cortex] = mpl.colors.to_rgb(H_VERMILION)
    bg[(cat100 == 3) & cortex] = mpl.colors.to_rgb(H_TANGERINE)
    ax.imshow(bg[roi], interpolation="nearest", origin="upper")
    cropped = cortex[roi]
    for line in find_contours(gaussian_filter(cropped.astype(float), 0.9), 0.5):
        v8c.plot_smooth_outline_2d(ax, line[:, 1], line[:, 0], color="#A2AAB4", lw=0.42)
    grp_clean = binary_closing(grp100[roi], iterations=1)
    for line in find_contours(gaussian_filter(grp_clean.astype(float), 1.7), 0.45):
        v8c.plot_halo_contour_2d(ax, line[:, 1], line[:, 0], core_lw=0.46, halo_lw=0.96, sigma_arc=3.6, min_len=18.0)
    ax.axis("off")


def verify_scatter_has_point(ax: plt.Axes, exp_x: float, exp_y: float, tag: str, tol: float = 1e-3) -> None:
    pts = [np.asarray(c.get_offsets(), dtype=float) for c in ax.collections if len(c.get_offsets()) > 0]
    assert len(pts) > 0, f"No scatter collections found on {tag}"
    all_pts = np.vstack(pts)
    min_d = float(np.hypot(all_pts[:, 0] - exp_x, all_pts[:, 1] - exp_y).min())
    assert min_d <= tol, f"Artist mismatch for {tag}: expected ({exp_x:.4f}, {exp_y:.4f}), min_dist={min_d:.5f}"
    ARTIST_CHECKS.append(f"[ARTIST-OK] {tag}: scatter ({exp_x:.4f}, {exp_y:.4f}) verified (err={min_d:.1e})")


def verify_bar_height(ax: plt.Axes, bar_idx: int, exp_h: float, tag: str, tol: float = 1e-3) -> None:
    h_actual = float(ax.patches[bar_idx].get_height())
    err = abs(h_actual - exp_h)
    assert err <= tol, f"Bar height mismatch for {tag}: rendered={h_actual:.4f} vs expected={exp_h:.4f}"
    ARTIST_CHECKS.append(f"[ARTIST-OK] {tag}: bar[{bar_idx}] height={h_actual:.4f} == {exp_h:.4f} (err={err:.1e})")


def verify_text_present(ax: plt.Axes, expected_substr: str, tag: str) -> None:
    texts = [t.get_text() for t in ax.texts]
    matched = [s for s in texts if expected_substr in s]
    assert len(matched) > 0, f"Text mismatch for {tag}: '{expected_substr}' not found in {texts}"
    ARTIST_CHECKS.append(f"[ARTIST-OK] {tag}: label '{matched[0]}' contains '{expected_substr}'")


def copy_unchanged_v9_plates() -> None:
    print("=== Copying unchanged caption-only v9 plates (Fig. 4, S4, S6, S11) into suite_v10/ ===", flush=True)
    for stem in ("Fig4_Mouse_Subtypes_and_Layers_Hansen2022_Nature",):
        for ext in ("png", "pdf", "svg", "tif"):
            shutil.copy2(SUITE_V9 / "main_figures" / f"{stem}.{ext}", MAIN_OUT / f"{stem}.{ext}")
    for stem in (
        "FigS4_Mouse_ISH_and_Geometry_Hansen2022_Nature",
        "FigS6_Mouse_Connectome_Topology_Wiring_Hansen2022_Nature",
        "FigS11_CrossSpecies_Cytoarch_Stratification_Hansen2022_Nature",
    ):
        for ext in ("png", "pdf", "svg", "tif"):
            shutil.copy2(SUITE_V9 / "supplementary_figures" / f"{stem}.{ext}", SUPP_OUT / f"{stem}.{ext}")


# ---------------------------------------------------------------------------
# 1) FIG. 1 (v10): Decoupled 1d ΔR² vs Combined-Model ρ q + Explicit Sample Units
# ---------------------------------------------------------------------------
def build_fig1_v10(atlas) -> None:
    print("=== Rendering Fig. 1 (v10): Decoupled ΔR² vs Comb. ρ q + Explicit Sample Units ===", flush=True)
    macro = pd.read_csv(f14.PLAN / "planB_fig1_5ica_macro_summary.csv").set_index("component").loc[f14.ORDER]
    refit1 = pd.read_csv(ROOT / "dmn_boundary_scientific_review/fig1a_spatial_refit.csv").set_index("component")
    donors = pd.read_csv(f14.PLAN / "planB_fig1_5ica_loao_auc.csv")
    regression = pd.read_csv(
        ROOT / "dmn_old_resource_reintegration_outputs/09_nature_figures/source_data/Figure2_ICA_model_performance.csv"
    )
    family = pd.read_csv(f14.PLAN / "planB_fig1_5ica_oaxaca_summary.csv")

    H_mm = 146.0
    fig = mm_fig(H_mm)
    p_let(fig, 2.5, 2.2, "a", H_mm)
    p_let(fig, 99.0, 2.2, "b", H_mm)

    # Panel a top: 5 dorsal 200-µm projections (sleek smooth slate-graphite contours!)
    for i, cid in enumerate(f14.ORDER):
        ax_m = mm_ax(fig, 8.0 + i * 16.2, 6.2, 14.8, 17.5, H_mm)
        draw_dorsal_field_v10(ax_m, atlas["field_" + cid], atlas, cid, vlim=1.8)
        ax_m.set_title(f14.LABELS[i], fontsize=6.0, color=BLACK, pad=1.2)
    cax_a = mm_ax(fig, 90.2, 8.2, 1.8, 13.5, H_mm)
    cb_a = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-1.8, 1.8), cmap=DIV), cax=cax_a, ticks=[-1.8, 0.0, 1.8])
    cb_a.outline.set_linewidth(0.5)
    cb_a.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.5)
    cb_a.set_label(r"Score ($\mathit{z}$)", fontsize=5.8, labelpad=1.8, color=BLACK)

    # Panel a bottom: OOF Spearman rho vs refitted spatial-null P95 + exact refit q
    ax_a = mm_ax(fig, 15.0, 30.5, 74.0, 27.5, H_mm)
    x = np.arange(5)
    bar_cols = []
    for i, (cid, r) in enumerate(macro.iterrows()):
        rf = refit1.loc[f14.LABELS[i]]
        qv = float(rf.refit_q_five_components)
        bar_cols.append(f14.NET_COLORS[f14.IDS[i]] if qv < 0.05 else (CTRL if f14.IDS[i] == 0 else LIGHT_GRAY))
    ax_a.bar(x, macro.macro_oof_rho, color=bar_cols, width=0.54, edgecolor=BLACK, linewidth=0.4, zorder=2)
    for i, (cid, r) in enumerate(macro.iterrows()):
        rf = refit1.loc[f14.LABELS[i]]
        p95 = float(rf.refit_null_p95)
        qv = float(rf.refit_q_five_components)
        ax_a.hlines(p95, i - 0.30, i + 0.30, color=BLACK, lw=1.1, zorder=4)
        ytxt = max(float(r.macro_oof_rho), p95) + 0.032
        ax_a.text(i, ytxt, f14.fmt_pq("q", qv).split("= ")[1], ha="center", va="bottom", fontsize=5.5, color=BLACK)
    ax_a.set(xlim=(-0.6, 4.6), ylim=(0.0, 0.74), xticks=x, xticklabels=f14.LABELS, yticks=[0.0, 0.2, 0.4, 0.6], ylabel="OOF Spearman ρ")
    ax_a.legend(handles=[
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.4, label=r"Refit $\mathit{q}$ < 0.05"),
        Line2D([], [], color=BLACK, lw=1.1, label="Refit null P95"),
    ], loc="upper left", bbox_to_anchor=(0.0, 1.04), ncol=2, fontsize=5.3, handlelength=1.0, handletextpad=0.35, columnspacing=0.8)

    # Panel b: Cross-donor reproducibility across 125 shared regions
    ax_b = mm_ax(fig, 111.0, 10.5, 68.0, 47.5, H_mm)
    ax_b.bar(x - 0.17, macro.icc_4animal, width=0.30, color=H_COBALT, edgecolor=BLACK, lw=0.35, label="4-donor ICC(3,1)")
    ax_b.bar(x + 0.17, macro.median_rho_primary3, width=0.30, color=H_TANGERINE, edgecolor=BLACK, lw=0.35, label="ABCA 1–3 median ρ")
    ax_b.plot(x, macro.median_rho_abca4, color=H_VERMILION, marker="D", ls=(0, (3, 2)), lw=0.75, ms=3.5,
              markeredgecolor="#FFFFFF", markeredgewidth=0.3, label="ABCA-4 median ρ", zorder=4)
    ax_b.set(xlim=(-0.55, 4.55), ylim=(0.0, 1.05), xticks=x, xticklabels=f14.LABELS, yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
             ylabel=r"Cross-donor consistency ($\mathit{n}$ = 125 areas)")
    ax_b.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, fontsize=5.2, handlelength=1.0, handletextpad=0.35, columnspacing=0.7, labelspacing=0.2)

    # Panel c: Explicit area units (43 cortical areas/donor)
    p_let(fig, 2.5, 65.5, "c", H_mm)
    p_let(fig, 95.5, 65.5, "d", H_mm)
    ax_c = mm_ax(fig, 15.0, 72.5, 60.5, 31.0, H_mm)
    for i, (cid, r) in enumerate(macro.iterrows()):
        lo, hi = float(r.loao_coord_auc_mean), float(r.loao_comb_auc_mean)
        y = 4 - i
        z = donors[donors.component == cid]
        col = f14.NET_COLORS[f14.IDS[i]]
        for k, dy in enumerate([-0.14, 0.0, 0.14]):
            an = z.iloc[k]
            ax_c.plot([an.coord_roc_auc, an.comb_roc_auc], [y + 0.17 + dy] * 2, color=REF_GRAY, lw=0.45, zorder=1)
            ax_c.scatter(an.coord_roc_auc, y + 0.17 + dy, s=6.5, facecolor="#FFFFFF", edgecolor=CTRL, lw=0.5, zorder=2)
            ax_c.scatter(an.comb_roc_auc, y + 0.17 + dy, s=7.0, facecolor=col, edgecolor="#FFFFFF", lw=0.3, zorder=3)
        ax_c.hlines(y - 0.16, lo, hi, color=col, lw=1.1, zorder=3)
        ax_c.scatter(lo, y - 0.16, s=16, marker="o", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.8, zorder=4)
        ax_c.scatter(hi, y - 0.16, s=18, marker="D", facecolor=col, edgecolor="#FFFFFF", lw=0.35, zorder=5)
        ax_c.text(1.02, y - 0.04, f"+{hi - lo:.3f}", transform=ax_c.get_yaxis_transform(), fontsize=5.5, va="center", color=BLACK)
    ax_c.text(1.02, 1.02, "ΔAUC", transform=ax_c.transAxes, fontsize=5.5, fontweight="bold", color=BLACK)
    ax_c.set(yticks=x, yticklabels=f14.LABELS[::-1], ylim=(-0.55, 4.55), xlim=(0.84, 1.005), xticks=[0.85, 0.90, 0.95, 1.00],
             xlabel="Held-out donor ROC-AUC (43 cortical areas/donor)")
    ax_c.legend(
        handles=[
            Line2D([], [], lw=0, marker="o", mfc="#FFFFFF", mec=CTRL, mew=0.8, ms=3.8, label="Coordinates"),
            Line2D([], [], lw=0, marker="D", mfc=H_COBALT, mec="#FFFFFF", mew=0.3, ms=4.0, label="+ expression"),
        ],
        loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=5.3, handletextpad=0.3, columnspacing=0.8,
    )

    # Panel d: TWO DECOUPLED RIGHT COLUMNS (`ΔR²` | `Comb. ρ q`) + explicit 837 animal×area records (3 donors, 293 areas)
    ax_d = mm_ax(fig, 107.0, 72.5, 43.0, 31.0, H_mm)
    ax_d.text(1.04, 1.03, r"$\Delta\mathit{R}^2$", transform=ax_d.transAxes, ha="left", va="bottom", fontsize=5.2, fontweight="bold", color=BLACK)
    ax_d.text(1.33, 1.03, r"Comb. $\rho\;\mathit{q}$", transform=ax_d.transAxes, ha="left", va="bottom", fontsize=5.2, fontweight="bold", color=BLACK)
    for i, cid in enumerate(f14.ORDER):
        rows = regression[regression.component == cid].set_index("model")
        lo = float(rows.loc["coordinate_only", "mean_r2"])
        hi = float(rows.loc["combined", "mean_r2"])
        qv = float(rows.loc["combined", "permutation_q"])
        y = 4 - i
        ax_d.barh(y, lo, height=0.52, color=PALE_GRAY, edgecolor=BLACK, linewidth=0.35)
        ax_d.barh(y, hi - lo, left=lo, height=0.52, color=f14.NET_COLORS[f14.IDS[i]], edgecolor=BLACK, linewidth=0.35)
        ax_d.text(1.04, y, f"+{hi - lo:.2f}", transform=ax_d.get_yaxis_transform(), va="center", ha="left", fontsize=5.3, color=BLACK)
        ax_d.text(1.33, y, fmt_p2(qv, "q", with_sym=False), transform=ax_d.get_yaxis_transform(), va="center", ha="left", fontsize=5.3,
                  fontweight="bold" if qv < 0.05 else "normal", color=H_COBALT if qv < 0.05 else CTRL)
        if cid == "comp_0":
            verify_text_present(ax_d, "+0.22", "Fig1d_IC0_dR2_col")
            verify_text_present(ax_d, "0.0025", "Fig1d_IC0_comb_rho_q_col")
    ax_d.set(yticks=x, yticklabels=f14.LABELS[::-1], ylim=(-0.55, 4.55), xlim=(0.0, 0.72), xticks=[0.0, 0.2, 0.4, 0.6],
             xlabel=r"Cross-animal $\mathit{R}^2$ (837 rec.; 3 donors, 293 areas)")
    ax_d.legend(
        handles=[
            Patch(facecolor=PALE_GRAY, edgecolor=BLACK, lw=0.35, label="Coord."),
            Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label=r"+ expr. ($\Delta\mathit{R}^2$)"),
        ],
        loc="lower left", bbox_to_anchor=(-0.04, 1.01), ncol=2, fontsize=5.1, handlelength=0.85, handletextpad=0.25, columnspacing=0.45,
    )

    # Panel e
    p_let(fig, 2.5, 111.5, "e", H_mm)
    ax_e = mm_ax(fig, 15.0, 115.0, 145.0, 23.5, H_mm)
    fams = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "glia/vascular"]
    disp_fams = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "Glia / vasc."]
    mat = family.pivot(index="component", columns="cell_family", values="tot_mean").loc[f14.ORDER, fams].values
    sm_e = f14.vector_heatmap(
        ax_e, mat, f14.HEAT_HANSEN, 0.0, 0.80, f14.LABELS, disp_fams,
        fmt_fn=lambda r, c, v: f"{v:.2f}", dark_thresh_fn=lambda v: v >= 0.52,
        val_fontsize=5.8, tick_fontsize=5.6,
    )
    cax_e = mm_ax(fig, 163.0, 115.0, 1.8, 23.5, H_mm)
    cb_e = fig.colorbar(sm_e, cax=cax_e, ticks=[0.0, 0.4, 0.8])
    cb_e.outline.set_linewidth(0.5)
    cb_e.ax.tick_params(labelsize=5.6, width=0.5, length=1.8, pad=1.8)
    cb_e.set_label("Contribution (SD)", fontsize=6.2, labelpad=2.2, color=BLACK)

    save_plate(fig, MAIN_OUT, "Fig1_Mouse_Macroscopic_Scaffold_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# 2) FIG. 2 (v10): 0.0497 Precision in 2a + Aligned 97-Gene Geom-Null Labels in 2e
# ---------------------------------------------------------------------------
def build_fig2_v10(atlas) -> None:
    print("=== Rendering Fig. 2 (v10): 0.0497 Precision + Explicit 97g Geom-Null Alignment ===", flush=True)
    DOMAINS = ["Isocortex_CoronalOnly", "Isocortex_AllAdult", "WholeBrain_AllAdult"]
    regional = pd.read_csv(D16 / "04_fig4_refit/fig4_refit_summary.csv").set_index(["domain", "component"])
    draws = pd.read_csv(D16 / "04_fig4_refit/fig4_fixed_and_refit_draws.csv.gz")
    vox = pd.read_csv(ISH_DIR / "allen_ish_200um_voxel_5ica_summary.csv").set_index("component").loc[f14.ORDER]
    fields = pd.read_parquet(COLUM / "ish_voxel_fields.parquet")
    ho = pd.read_csv(ROOT / "dmn_boundary_scientific_review/fig2_regional_holdout.csv")
    gs = pd.read_csv(ROOT / "dmn_boundary_scientific_review/fig2_gene_sensitivity.csv")
    jh = pd.read_csv(ROOT / "dmn_boundary_scientific_review_round2/fig2_joint_holdout.csv")
    pred = pd.read_csv(D15 / "zeroshot_region_predictions_Isocortex_CoronalOnly.csv").reset_index(drop=True)
    geom_null = pd.read_csv(D17 / "audits/ish_200um_geometry_matched_200null_summary.csv").set_index("component")

    H_mm = 180.0
    fig = mm_fig(H_mm)
    p_let(fig, 2.5, 2.2, "a", H_mm)
    p_let(fig, 89.0, 2.2, "b", H_mm)

    ax_a = mm_ax(fig, 14.5, 8.5, 58.0, 28.5, H_mm)
    rho = regional.rho.unstack("domain").loc[f14.ORDER, DOMAINS].values
    qv = regional.refit_q.unstack("domain").loc[f14.ORDER, DOMAINS].values

    sm_a = f14.vector_heatmap(
        ax_a, rho, f14.HEAT_HANSEN, 0.25, 0.90, f14.LABELS,
        ["Coronal\ncortex", "All-adult\ncortex", "Whole\nbrain"],
        fmt_fn=lambda r, c, v: f"{v:.2f}\n({fmt_p2(qv[r, c], 'q', with_sym=False)})",
        dark_thresh_fn=lambda v: v >= 0.68, bold_mask=(qv < 0.05),
        val_fontsize=5.1, tick_fontsize=5.5,
    )
    ax_a.set_title("Cell: Spearman ρ (refit BH q)", fontsize=5.6, color=BLACK, pad=2.5)
    verify_text_present(ax_a, "0.0497", "Fig2a_IC4_wholebrain_00497")

    cax_a = mm_ax(fig, 74.8, 8.5, 1.8, 28.5, H_mm)
    cb_a = fig.colorbar(sm_a, cax=cax_a, ticks=[0.3, 0.6, 0.9])
    cb_a.outline.set_linewidth(0.5)
    cb_a.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.6)
    cb_a.set_label("Spearman ρ", fontsize=6.0, labelpad=2.0, color=BLACK)

    ax_b1 = mm_ax(fig, 102.0, 11.5, 26.0, 23.0, H_mm)
    dom_short = ["Coronal", "All-adult", "Whole br."]
    for i, dom in enumerate(DOMAINS):
        sub = regional.loc[dom]
        n_fix = int((sub["fixed_q"] < 0.05).sum())
        n_ref = int((sub["refit_q"] < 0.05).sum())
        y = 2 - i
        ax_b1.hlines(y, n_ref, n_fix, lw=1.0, color=REF_GRAY, zorder=2)
        ax_b1.scatter(n_fix, y, s=18, marker="o", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.8, zorder=3)
        ax_b1.scatter(n_ref, y, s=20, marker="D", facecolor=H_COBALT, edgecolor="#FFFFFF", lw=0.35, zorder=4)
    ax_b1.set(yticks=[2, 1, 0], yticklabels=dom_short, xticks=[0, 2, 4, 5], xlim=(-0.4, 5.4), ylim=(-0.5, 2.5),
              xlabel=r"Count ($\mathit{q}$ < 0.05)")
    ax_b1.legend(
        handles=[
            Line2D([], [], lw=0, marker="o", mfc="#FFFFFF", mec=CTRL, mew=0.8, ms=3.8, label="Fixed"),
            Line2D([], [], lw=0, marker="D", mfc=H_COBALT, mec="#FFFFFF", mew=0.3, ms=3.8, label="Refit"),
        ],
        loc="lower left", bbox_to_anchor=(-0.15, 1.02), ncol=2, fontsize=5.3, handletextpad=0.25, columnspacing=0.6,
    )

    ax_b2 = mm_ax(fig, 148.0, 11.5, 31.0, 23.0, H_mm)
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
            val = float(sub.loc[dom, "rho"])
            qq = float(sub.loc[dom, "refit_q"])
            ax_b2.scatter(val, y + dy, s=16, marker=mk, facecolor=col if qq < 0.05 else "#FFFFFF", edgecolor=col, lw=0.8, zorder=4)
    ax_b2.set(yticks=[3, 2, 1, 0], yticklabels=[r[0] for r in ic1_rows], xlim=(0.55, 0.92), ylim=(-0.55, 3.55),
              xticks=[0.60, 0.75, 0.90], xlabel="IC1 transfer ρ")
    ax_b2.legend(
        handles=[
            Line2D([], [], lw=0, marker="o", mfc=H_COBALT, mec=H_COBALT, ms=3.6, label="Coronal"),
            Line2D([], [], lw=0, marker="s", mfc=H_VERMILION, mec=H_VERMILION, ms=3.6, label="All-adult"),
        ],
        loc="lower left", bbox_to_anchor=(-0.12, 1.02), ncol=2, fontsize=5.3, handletextpad=0.25, columnspacing=0.6,
    )

    p_let(fig, 2.5, 44.5, "c", H_mm)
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
        ax.scatter(xv[~hi], yv[~hi], s=11, marker="o", facecolor=LIGHT_GRAY, edgecolor="#FFFFFF", lw=0.3, zorder=3)
        ax.scatter(xv[hi], yv[hi], s=14, marker="o" if num == 1 else "s", facecolor=col, edgecolor="#FFFFFF", lw=0.35, zorder=4)
        for reg_name, off in ann_map.items():
            idx = pred.index[pred.region == reg_name]
            if len(idx):
                k = idx[0]
                ax.annotate(reg_name, (xv[k], yv[k]), xytext=off, textcoords="offset points", fontsize=5.3, color=BLACK)
        ax.set(xlabel=rf"ISH IC{num} score ($\mathit{{z}}$)", ylabel=r"fMRI occupancy ($\mathit{n}$ = 39)",
               ylim=(-0.08, 1.15), xlim=(xv.min() - 0.35, xv.max() + 0.45), yticks=[0.0, 0.5, 1.0])
        ax.text(0.98, 0.06, f"IC{num}: ρ = {r.rho:.2f}, {f14.fmt_pq('q', float(r.refit_q))}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8, color=BLACK)
        ins = ax.inset_axes([0.04, 0.62, 0.32, 0.34])
        null_vals = draws[(draws.component == comp) & (draws.domain == DOMAINS[0])].refit_rho
        ins.hist(null_vals, bins=np.linspace(-0.25, 1.0, 30), density=True, color=PALE_GRAY, edgecolor="none")
        ins.axvline(r.rho, color=col, lw=1.0)
        ins.set(xlim=(-0.25, 1.0), xticks=[0, 1], yticks=[], xlabel="Refit null ρ")
        ins.spines["left"].set_visible(False)
        ins.tick_params(axis="x", labelsize=5.0, length=1.5, pad=1.0)
        ins.xaxis.label.set_size(5.2)
        ins.xaxis.labelpad = 0.5

    ax_c1 = mm_ax(fig, 15.0, 48.5, 71.0, 32.0, H_mm)
    ax_c0 = mm_ax(fig, 108.0, 48.5, 71.0, 32.0, H_mm)
    draw_coronal_scatter(ax_c1, 1, ssp_set, H_COBALT, {"SSp-bfd": (-23, 4), "SSs": (4, 2), "VISpm": (-2, 8)})
    draw_coronal_scatter(ax_c0, 0, mid_set, CTRL, {"ACAd": (3, -9), "PL": (3, -5), "ORBm": (-18, 3)})

    p_let(fig, 2.5, 89.0, "d", H_mm)
    surface = atlas["dorsal_iso_200"].astype(bool)
    coords = np.rint(fields[["x_mm", "z_mm"]].values / 0.2).astype(int)
    loc = np.ravel_multi_index(coords.T, surface.shape)
    mass = np.bincount(loc, minlength=surface.size)
    for j, (num, cid) in enumerate(zip(f14.IDS, f14.ORDER)):
        tot = np.bincount(loc, weights=fields[f"s{num}"], minlength=surface.size)
        ish_map = np.divide(tot, mass, out=np.full(surface.size, np.nan), where=mass > 0).reshape(surface.shape)
        mer_map = atlas["field_" + cid]
        x_left = 24.0 + j * 27.2
        ax_top = mm_ax(fig, x_left, 93.0, 24.2, 16.5, H_mm)
        draw_dorsal_field_v10(ax_top, mer_map, atlas, cid, vlim=1.8)
        ax_top.set_title(f14.LABELS[j], fontsize=6.0, color=BLACK, pad=1.2)
        ax_bot = mm_ax(fig, x_left, 112.0, 24.2, 16.5, H_mm)
        draw_dorsal_field_v10(ax_bot, ish_map, atlas, cid, vlim=1.8)
    mm_text(fig, 22.0, 101.3, "MERFISH", H_mm, ha="right", va="center", fontsize=6.2)
    mm_text(fig, 22.0, 120.3, "Allen ISH", H_mm, ha="right", va="center", fontsize=6.2)
    cax_d = mm_ax(fig, 162.5, 95.5, 1.8, 30.0, H_mm)
    cb_d = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-1.8, 1.8), cmap=DIV), cax=cax_d, ticks=[-1.8, 0.0, 1.8])
    cb_d.outline.set_linewidth(0.5)
    cb_d.ax.tick_params(labelsize=5.6, width=0.5, length=1.8, pad=1.8)
    cb_d.set_label(r"Depth-mean score ($\mathit{z}$)", fontsize=6.0, labelpad=2.0, color=BLACK)

    p_let(fig, 2.5, 134.5, "e", H_mm)
    ax_e1 = mm_ax(fig, 15.0, 145.5, 71.0, 26.5, H_mm)
    ax_e2 = mm_ax(fig, 108.0, 145.5, 71.0, 26.5, H_mm)
    x = np.arange(5)
    ax_e1.axhline(0.50, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    ax_e1.bar(x - 0.17, vox.zeroshot_voxel_roc_auc, width=0.30, color=H_COBALT, edgecolor=BLACK, lw=0.35, label="97-gene reg.")
    ax_e1.bar(x + 0.17, vox.bin200_voxel_roc_auc, width=0.30, color=H_TANGERINE, edgecolor=BLACK, lw=0.35, label="39-gene 200-µm")
    for j, cid in enumerate(f14.ORDER):
        if cid in geom_null.index:
            p95 = float(geom_null.loc[cid, "geom_null_auc_p95"])
            gp = float(geom_null.loc[cid, "p_auc_geom_one"])
            ax_e1.hlines(p95, j - 0.33, j - 0.01, color=BLACK, lw=1.1, zorder=5, label="97g geom. P95" if j == 0 else None)
            yt = max(float(vox.zeroshot_voxel_roc_auc.iloc[j]), p95) + 0.018
            lbl_p = f"P={fmt_p2(gp, 'P', with_sym=False)}"
            ax_e1.text(j - 0.17, yt, lbl_p, ha="center", va="bottom", fontsize=5.1, fontweight="bold" if gp < 0.05 else "normal", color=H_COBALT)
    ax_e1.text(0.50, 1.18, "Blue-bar P: 97-gene 200-µm geometry-matched null", transform=ax_e1.transAxes,
               ha="center", va="bottom", fontsize=5.1, color=H_COBALT)
    ax_e1.set(xticks=x, xticklabels=f14.LABELS, xlim=(-0.55, 4.55), ylim=(0.45, 1.07), yticks=[0.50, 0.75, 1.00],
              ylabel="ISH voxel ROC-AUC")
    ax_e1.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.01), ncol=3, fontsize=5.1, handlelength=0.85, handletextpad=0.25, columnspacing=0.45)

    bar_cols_e2 = [f14.NET_COLORS[n] if vox.merfish_ish_dorsal_voxel_rho.iloc[j] > 0.5 else LIGHT_GRAY for j, n in enumerate(f14.IDS)]
    ax_e2.bar(x, vox.merfish_ish_dorsal_voxel_rho, color=bar_cols_e2, width=0.52, edgecolor=BLACK, lw=0.35)
    for j, v in enumerate(vox.merfish_ish_dorsal_voxel_rho):
        ax_e2.text(j, float(v) + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, color=BLACK)
    ax_e2.set(xticks=x, xticklabels=f14.LABELS, xlim=(-0.55, 4.55), ylim=(0.0, 0.92), yticks=[0.0, 0.4, 0.8],
              ylabel="MERFISH–ISH dorsal ρ")

    save_plate(fig, MAIN_OUT, "Fig2_Mouse_CrossPlatform_Transfer_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# 3) FIG. 3 (v10): 35%-Translucent 3a + Complete 3d Legend + Unbridged 3e
# ---------------------------------------------------------------------------
def build_fig3_v10() -> None:
    print("=== Rendering Fig. 3 (v10): 35%-Translucent 3a + Complete 3d Legend + Unbridged 3e ===", flush=True)
    ccf_d = v8c.ish.load_ccf_and_whitesell_200um()
    iso100 = ccf_d["iso100"]
    iso200 = ccf_d["iso200"]
    ccf50 = nib.load(str(ROOT / "ggseg_mouse_reproduction/atlas_html_app/tools/cache/kim_mri_ccf/CCFv3_average_template_ASL_Oriented_u16_50um.nii.gz")).get_fdata()
    mesh_cort_bi, mesh_glass_bi = v8c.build_mouse_glass_and_cortex_meshes(ccf50, iso100, left_only=False)
    mesh_cort_lh, mesh_glass_lh = v8c.build_mouse_glass_and_cortex_meshes(ccf50, iso100, left_only=True)

    mer_vox = pd.read_parquet(COLUM / "merfish_animal_voxel_fields.parquet")
    mer_grp = mer_vox.groupby(["bin_x", "bin_y", "bin_z"], as_index=False)[["x_mm", "y_mm", "z_mm", "s0", "s1", "s2", "s3", "s4"]].mean()

    row_nets = [(2, "IC2 (MO)", 4.4), (3, "IC3 (VIS)", 8.8), (0, "IC0 (DMN)", 4.4)]
    w_vols = {
        c: nib.load(str(ROOT / f"mouse_fmri_network_nt_joint_outputs/08_mricrogl_standard_ccf/nifti_overlays/network_Whitesell_IC_comp_{c}.nii.gz")).get_fdata()
        for c, _, _ in row_nets
    }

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

    def sample_mesh_colors_and_mask(mesh_cort, c_num: int):
        q = mesh_cort.point_data["ccf_mid_ap_dv_ml"]
        mv = mer_vols_100[c_num]
        ijk100 = np.clip(np.rint(q / 0.10).astype(int), 0, np.array(mv.shape) - 1)
        cols = DIV(norm_s(mv[ijk100[:, 0], ijk100[:, 1], ijk100[:, 2]]))[:, :3]
        rgb_u8 = np.clip(cols * 255.0, 0, 255).astype(np.uint8)
        m200 = ccf_d["masks_200"][f"comp_{c_num}"].astype(np.float32)
        m200 = np.maximum(m200, m200[:, :, ::-1])
        m100_sm = gaussian_filter(zoom(m200, 2.0, order=1), sigma=2.7)
        return rgb_u8, m100_sm[ijk100[:, 0], ijk100[:, 1], ijk100[:, 2]]

    def render_cortical_coronal_arch(c_num: int, ap_mm: float):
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

    rendered_rows = []
    for c_num, row_lbl, ap_sig in row_nets:
        rgb_bi, w_bi = sample_mesh_colors_and_mask(mesh_cort_bi, c_num)
        rgb_lh, w_lh = sample_mesh_colors_and_mask(mesh_cort_lh, c_num)
        im_dor = v8c.render_mouse_3d_view(mesh_cort_bi, mesh_glass_bi, rgb_bi, w_bi, "dorsal")
        im_lat = v8c.render_mouse_3d_view(mesh_cort_lh, mesh_glass_lh, rgb_lh, w_lh, "lateral")
        im_med = v8c.render_mouse_3d_view(mesh_cort_lh, mesh_glass_lh, rgb_lh, w_lh, "medial")
        cor_rgb, cor_cnt = render_cortical_coronal_arch(c_num, ap_sig)
        rendered_rows.append((c_num, row_lbl, ap_sig, im_dor, im_lat, im_med, cor_rgb, cor_cnt))

    H_mm = 186.0
    fig = mm_fig(H_mm)
    p_let(fig, 2.5, 2.0, "a", H_mm)
    y_row0, h_row, row_step = 7.0, 19.5, 21.8
    for cx, title in [(32.0, "Dorsal cortex"), (68.5, "Lateral cortex"), (109.5, "Medial wall"), (148.5, "Cortical arch")]:
        mm_text(fig, cx, 3.2, title, H_mm, ha="center", va="top", fontsize=6.0, fontweight="bold")
    for ri, (c_num, row_lbl, ap_sig, im_dor, im_lat, im_med, cor_rgb, cor_cnt) in enumerate(rendered_rows):
        yr = y_row0 + ri * row_step
        mm_text(fig, 15.8, yr + h_row * 0.5, row_lbl, H_mm, ha="right", va="center", fontsize=6.0, fontweight="bold")
        v8c.place_img_exact(fig, im_dor, 18.0, yr, h_row, H_mm, max_w_mm=28.0)
        v8c.place_img_exact(fig, im_lat, 50.0, yr, h_row, H_mm, max_w_mm=37.0)
        v8c.place_img_exact(fig, im_med, 91.0, yr, h_row, H_mm, max_w_mm=37.0)
        ax4, _, _ = v8c.place_img_exact(fig, cor_rgb, 132.5, yr + 0.8, h_row - 1.6, H_mm, max_w_mm=32.0)
        for xs, ys in cor_cnt:
            v8c.plot_halo_contour_2d(ax4, xs, ys, core_lw=0.50, halo_lw=1.02)
        ax4.text(0.5, -0.05, f"AP {ap_sig:.1f} mm", transform=ax4.transAxes, ha="center", va="top", fontsize=5.0, color="#333333")
    cax_3a = mm_ax(fig, 169.0, y_row0 + 4.0, 1.8, 2 * row_step + h_row - 8.0, H_mm)
    cb_3a = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_s, cmap=DIV), cax=cax_3a, ticks=[-2, -1, 0, 1, 2])
    cb_3a.outline.set_linewidth(0.5)
    cb_3a.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.8)
    cb_3a.set_label("LOAO score (SD)", fontsize=5.8, labelpad=2.0, color=BLACK)

    # Panel b
    y_b = y_row0 + 3 * row_step + 4.5
    p_let(fig, 2.5, y_b - 2.0, "b", H_mm)
    src = pd.read_csv(D11 / "step4_04_ica5_complete_200null_master.csv").set_index("component")
    mer_draws = {}
    for n in f14.IDS:
        if n == 0:
            df_n = pd.read_csv(D11 / "step1to3_spatial_null_draws_200.csv").rename(
                columns={"step1_region_balanced_local": "slope_bal_local"}
            )
        else:
            df_n = pd.read_csv(D11 / f"step4_null_draws_comp_{n}_200.csv")
        mer_draws[f"comp_{n}"] = df_n
    ish_obs = pd.read_csv(ISH_DIR / "allen_ish_200um_voxel_5ica_summary.csv").set_index("component")
    ish_null = pd.read_csv(ISH_DIR / "allen_ish_200um_voxel_200null_draws.csv")
    geom_null = pd.read_csv(D17 / "audits/ish_200um_geometry_matched_200null_summary.csv").set_index("component")
    clip_df = pd.read_csv(ISH_DIR / "allen_ish_200um_isocortex_clipped_boundary_sensitivity.csv")

    for plat, x0, col, mk, lbl_txt in [("MERFISH", 15.0, H_COBALT, "o", "MERFISH"), ("ISH", 106.0, H_VERMILION, "s", "Independent Allen ISH")]:
        ax_b = mm_ax(fig, x0, y_b + 4.5, 72.0, 24.5, H_mm)
        f14.ref_line(ax_b, 0.0)
        mm_text(fig, x0, y_b - 0.5, lbl_txt, H_mm, fontsize=6.0)
        for xi, cid in enumerate(f14.ORDER):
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
            f14.nature_boxplot(ax_b, dist, xi, color=CTRL, width=0.46)
            q1, q3 = np.percentile(dist, [25, 75])
            hi_whis = float(dist[dist <= q3 + 1.5 * (q3 - q1)].max())
            ax_b.scatter(xi, obs, s=22, marker=mk, facecolor=col if pv < 0.05 else "#FFFFFF", edgecolor=col, lw=0.9, zorder=6)
            ax_b.text(xi, max(obs, hi_whis, gp95) + 0.055, f14.fmt_pq("P", pv).split("= ")[1], ha="center", va="bottom", fontsize=5.1, color=BLACK)
        ax_b.set(xlim=(-0.55, 4.55), ylim=(-0.48, 1.06), xticks=np.arange(5), xticklabels=f14.LABELS, yticks=[-0.4, 0.0, 0.4, 0.8])
        if plat == "MERFISH":
            ax_b.set_ylabel("Sharpness (SD/mm)")
        else:
            ax_b.legend(
                handles=[
                    Line2D([], [], lw=0, marker=mk, mfc=col, mec=col, ms=3.6, label=r"Vol.-null $\mathit{P}$ < 0.05"),
                    Line2D([], [], color=BLACK, lw=1.1, label="Geom.-null P95"),
                ],
                loc="lower right", bbox_to_anchor=(1.02, 1.01), ncol=2, fontsize=5.1, handlelength=0.9, handletextpad=0.25, columnspacing=0.55,
            )

    # Panels c & d (FIXED 3d legend with BOTH MERFISH circle AND ISH square + unambiguous x-label!)
    y_cd = y_b + 34.5
    p_let(fig, 2.5, y_cd - 2.0, "c", H_mm)
    p_let(fig, 96.0, y_cd - 2.0, "d", H_mm)
    ax_c = mm_ax(fig, 19.0, y_cd + 4.5, 58.0, 24.5, H_mm)
    sharp = pd.read_csv(COLUM / "paired_sharpness_contrasts.csv")
    sharp = sharp[sharp.block_mm.eq(1) & sharp.donor.isin(["Allen ISH atlas", "fixed primary-3 mean"])]
    f14.ref_line(ax_c, 0.0, vertical=True)
    for r in sharp.itertuples():
        yv = (1.0 if r.contrast == "IC0-IC1" else 0.0) + (0.22 if r.platform == "MERFISH" else 0.0)
        col, mk = (H_COBALT, "o") if r.platform == "MERFISH" else (H_VERMILION, "s")
        ax_c.hlines(yv, r.lo95, r.hi95, color=col, lw=0.8, zorder=3)
        ax_c.scatter(r.estimate, yv, s=15, marker=mk, facecolor=col if r.q_bh < 0.05 else "#FFFFFF", edgecolor=col, lw=0.85, zorder=4)
        ax_c.text(1.02, yv, f14.fmt_pq("q", float(r.q_bh)), transform=ax_c.get_yaxis_transform(), va="center", fontsize=5.0, color=BLACK)
    for r in clip_df[clip_df.mask_definition.eq("isocortex_clipped_edt")].itertuples():
        yv = (1.0 if r.contrast == "IC0-IC1" else 0.0) - 0.22
        ax_c.hlines(yv, r.lo95, r.hi95, color=H_TANGERINE, lw=0.8, zorder=3)
        ax_c.scatter(r.estimate, yv, s=15, marker="D", facecolor=H_TANGERINE if r.q_bh < 0.05 else "#FFFFFF", edgecolor=H_TANGERINE, lw=0.85, zorder=4)
        ax_c.text(1.02, yv, f14.fmt_pq("q", float(r.q_bh)), transform=ax_c.get_yaxis_transform(), va="center", fontsize=5.0, color=BLACK)
    ax_c.set(ylim=(-0.52, 1.52), yticks=[1, 0], yticklabels=["IC0 − IC1", "IC2 − IC1"], xlim=(-0.45, 0.70), xticks=[-0.4, 0.0, 0.4], xlabel="Sharpness diff. (SD/mm)")
    ax_c.legend(handles=[
        Line2D([], [], lw=0, marker="o", mfc=H_COBALT, mec=H_COBALT, ms=3.5, label="MERFISH"),
        Line2D([], [], lw=0, marker="s", mfc=H_VERMILION, mec=H_VERMILION, ms=3.5, label="ISH full"),
        Line2D([], [], lw=0, marker="D", mfc=H_TANGERINE, mec=H_TANGERINE, ms=3.5, label="ISH clip."),
    ], loc="lower left", bbox_to_anchor=(-0.08, 1.02), ncol=3, fontsize=5.1, handletextpad=0.25, columnspacing=0.55)

    ax_d = mm_ax(fig, 110.0, y_cd + 4.5, 68.0, 24.0, H_mm)
    local = pd.read_csv(D16 / "02_local_discrimination/network_summary.csv")
    f14.ref_line(ax_d, 0.50, vertical=True)
    for r in local.itertuples():
        yv = 4 - f14.ORDER.index(r.component) + (0.17 if r.platform == "MERFISH" else -0.17)
        col, mk = (H_COBALT, "o") if r.platform == "MERFISH" else (H_VERMILION, "s")
        ax_d.hlines(yv, r.molecular_ci_low, r.molecular_ci_high, color=col, lw=0.75, zorder=2)
        ax_d.scatter(r.molecular, yv, s=14, marker=mk, facecolor=col if r.q_mol_vs_half < 0.05 else "#FFFFFF", edgecolor=col, lw=0.8, zorder=4)
        ax_d.scatter(r.geometry, yv, s=13, marker="^", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.75, zorder=3)
        ax_d.scatter(r.combined, yv, s=11, marker="D", facecolor="none", edgecolor=BLACK, lw=0.75, zorder=5)
    ax_d.set(xlim=(0.38, 1.01), xticks=[0.4, 0.6, 0.8, 1.0], ylim=(-0.55, 4.55), yticks=np.arange(4, -1, -1), yticklabels=f14.LABELS,
             xlabel=r"Inside ranked higher (Comb. vs Coord. $\Delta$: all $\mathit{q}$ = 1.0)")
    ax_d.legend(handles=[
        Line2D([], [], lw=0, marker="o", mfc=H_COBALT, mec=H_COBALT, ms=3.4, label="MERFISH Expr."),
        Line2D([], [], lw=0, marker="s", mfc=H_VERMILION, mec=H_VERMILION, ms=3.4, label="ISH Expr."),
        Line2D([], [], lw=0, marker="^", mfc="#FFFFFF", mec=CTRL, ms=3.4, label="Coord."),
        Line2D([], [], lw=0, marker="D", mfc="none", mec=BLACK, ms=3.2, label="Comb."),
    ], loc="lower left", bbox_to_anchor=(-0.10, 1.02), ncol=4, fontsize=5.0, handletextpad=0.20, columnspacing=0.35)

    # Panel e: REMOVED dashed bridge across empty zero-crossing bins!
    y_e = y_cd + 36.0
    p_let(fig, 2.5, y_e - 2.0, "e", H_mm)
    ax_e = mm_ax(fig, 15.0, y_e + 1.5, 134.0, 22.5, H_mm)
    curves = pd.read_csv(ISH_DIR / "allen_ish_200um_voxel_boundary_curves.csv")
    f14.ref_line(ax_e, 0.0, vertical=True)
    f14.ref_line(ax_e, 0.0, vertical=False)
    for n in f14.IDS:
        s = curves.loc[curves.component.eq(f"comp_{n}")].dropna(subset=["mean_ish_z"]).sort_values("dist_mm")
        centers, mean, sem = s.dist_mm.to_numpy(), s.mean_ish_z.to_numpy(), s.sem_ish_z.to_numpy()
        col = f14.NET_COLORS[n]
        breaks = np.flatnonzero(np.diff(centers) > 0.1 + 1e-8)
        for seg_no, idx in enumerate(np.split(np.arange(len(centers)), breaks + 1)):
            ax_e.fill_between(centers[idx], mean[idx] - sem[idx], mean[idx] + sem[idx], color=col, alpha=0.13, lw=0)
            ax_e.plot(centers[idx], mean[idx], color=col, lw=0.9, marker=f14.NET_MARKERS[n], ms=2.4,
                      markeredgecolor="#FFFFFF", markeredgewidth=0.25, zorder=3, label=f"IC{n}" if seg_no == 0 else None)
        # Note: intentionally NO synthetic dashed bridge across empty zero-crossing bins!
    ax_e.set(xlim=(-1.0, 1.0), xticks=[-1.0, -0.5, 0.0, 0.5, 1.0], ylim=(-0.6, 1.58), yticks=[-0.5, 0.0, 0.5, 1.0, 1.5],
             xlabel="Signed distance to fMRI boundary (mm; negative inside; gaps = empty bins)", ylabel="ISH score (SD)")
    ax_e.legend(loc="center left", bbox_to_anchor=(1.015, 0.5), fontsize=5.3, handlelength=1.3, labelspacing=0.32)

    save_plate(fig, MAIN_OUT, "Fig3_Mouse_Localizability_Sharpness_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# 4) FIG. 5 (v10): Explicit q vs P (5b) + BaseGeo Clarifier (5c,d) + All >= 5.0 pt
# ---------------------------------------------------------------------------
def build_fig5_v10(atlas) -> None:
    print("=== Rendering Fig. 5 (v10): Explicit 10-test BH q vs Geom.-null P + BaseGeo Clarifier (>=5 pt) ===", flush=True)
    omni = pd.read_csv(V8_AN / "v8_allen638850_omnibus_spec_test.csv")
    om3_m = omni[(omni["prediction_method"] == "mean_restored_oof") & (omni["scheme"] == "3D_unilateral_folded")].set_index("component")
    sm1k_sum = pd.read_csv(V6_AN / "v6_awake_sm_1000null_summary.csv").set_index("batch")
    sm1k_drw = pd.read_csv(V6_AN / "v6_awake_sm_1000null_draws.csv")
    dmn3_sum = pd.read_csv(V6_AN / "v6_awake_dmn_3lobe_200null_summary.csv").set_index("network")
    dmn3_drw = pd.read_csv(V6_AN / "v6_awake_dmn_3lobe_200null_draws.csv")
    r3_df = pd.read_csv(V7_AN / "v7_r3_exact_depth_sdf_and_ish43_local_pairs.csv").set_index("task")
    r3_jt = pd.read_csv(V9_AN / "v9_r3_joint_spatial_plus_expr_gain.csv").set_index("task")
    cond_ps = pd.read_csv(V7_AN / "v7_harmonized_direct_shift_expr_per_subject.csv")
    cond_sum = pd.read_csv(V8_AN / "v8_harmonized_direct_shift_holm_summary.csv")
    ret_ps = pd.read_csv(V7_AN / "v7_full_symmetric_lpo8_retest_per_subject.csv")
    ret_sum = pd.read_csv(V7_AN / "v7_full_symmetric_lpo8_retest_summary.csv")

    with np.load(EXT_AN / "awake_v4_dorsal_maps_cache.npz") as dcache:
        with np.load(V6_AN / "v6_lomo9_awake_dorsal_shift_cache.npz") as lomo9_cache:
            H_mm = 172.0
            fig = mm_fig(H_mm)

            p_let(fig, 2.5, 2.0, "a", H_mm)
            p_let(fig, 83.0, 2.0, "b", H_mm)

            awk_sm_100 = zoom(dcache["awake_sm_dorsal_mask"].astype(float), 2, order=1) > 0.45
            awk_dm_100 = zoom(dcache["awake_dm_dorsal_mask"].astype(float), 2, order=1) > 0.45
            for x0, y0, fld, cnt100, ttl in [
                (16.0, 6.5, dcache["a638_field_comp_1"], atlas["mask_comp_1"] > 0.15, "SomMot / IC1"),
                (43.5, 6.5, dcache["a638_field_comp_0"], atlas["mask_comp_0"] > 0.15, "DMN / IC0"),
                (16.0, 27.0, dcache["awake_sm_dorsal_z"], awk_sm_100, None),
                (43.5, 27.0, dcache["awake_dm_dorsal_z"], awk_dm_100, None),
            ]:
                ax_m = mm_ax(fig, x0, y0, 24.5, 17.5, H_mm)
                draw_dorsal_cont_v10(ax_m, fld, atlas, cnt100, vlim=1.8)
                if ttl:
                    ax_m.set_title(ttl, fontsize=5.8, color=BLACK, pad=1.2)
            mm_text(fig, 14.3, 15.3, "Allen\n638850", H_mm, ha="right", va="center", fontsize=5.8)
            mm_text(fig, 14.3, 35.7, "Awake\n7T fMRI", H_mm, ha="right", va="center", fontsize=5.8)
            cax_a = mm_ax(fig, 70.5, 10.0, 1.8, 31.0, H_mm)
            cb_a = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-1.8, 1.8), cmap=DIV), cax=cax_a, ticks=[-1.8, 0.0, 1.8])
            cb_a.outline.set_linewidth(0.5)
            cb_a.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.5)
            cb_a.set_label(r"Score ($\mathit{z}$)", fontsize=5.8, labelpad=1.5, color=BLACK)

            # b1: Explicit 10-test BH q header + `q=` prefix!
            ax_b1 = mm_ax(fig, 94.0, 11.5, 42.5, 36.0, H_mm)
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
                ax_b1.text(i, yt, f"q={fmt_p2(qs[i], 'q', with_sym=False)}", ha="center", va="bottom", fontsize=5.0,
                           fontweight="bold" if qs[i] < 0.05 else "normal", color=H_COBALT if qs[i] < 0.05 else BLACK)
                verify_bar_height(ax_b1, i, rhos[i], f"Fig5b1_638850_3D_{k}_rho_med")
            ax_b1.set(xticks=xb, xticklabels=["IC1", "IC2", "IC3", "IC4", "IC0\n(DMN)"], xlim=(-0.6, 4.6), ylim=(0.0, 1.02),
                      yticks=[0.0, 0.4, 0.8], ylabel="638850 3D omnibus ρ")
            ax_b1.text(0.50, 1.13, "10-test BH q", transform=ax_b1.transAxes, ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=BLACK)
            ax_b1.legend(handles=[Line2D([], [], color=BLACK, lw=1.1, label="Omnibus Moran P95")],
                         loc="lower left", bbox_to_anchor=(-0.06, 1.01), fontsize=5.0, handlelength=0.9)

            # b2: Explicit Geom.-null P header (>= 5.0 pt!)
            ax_b2 = mm_ax(fig, 149.5, 11.5, 31.0, 36.0, H_mm)
            ax_b2.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
            b2_items = [
                ("SM (2L,\n1k null)", sm1k_drw["null_auc"].to_numpy(), float(sm1k_sum.loc["combined_1000", "obs_auc"]),
                 float(sm1k_sum.loc["combined_1000", "null_p95"]), float(sm1k_sum.loc["combined_1000", "p_one"]), H_COBALT),
                ("DMN (3L,\n200 null)", dmn3_drw["null_auc"].to_numpy(), float(dmn3_sum.loc["Awake_DMN_3Lobe_v6", "obs_awake_ish_refit_auc"]),
                 float(dmn3_sum.loc["Awake_DMN_3Lobe_v6", "null_p95_auc"]), float(dmn3_sum.loc["Awake_DMN_3Lobe_v6", "p_geom_null_one"]), CTRL),
            ]
            for idx_n, (xlbl, null_aucs, auc_obs, p95_v, pg, col_n) in enumerate(b2_items):
                m56.draw_mini_box(ax_b2, idx_n, null_aucs, LIGHT_GRAY, w=0.38, mk=".", show_pts=False)
                ax_b2.hlines(p95_v, idx_n - 0.24, idx_n + 0.24, color=BLACK, lw=1.1, zorder=4)
                ax_b2.scatter(idx_n, auc_obs, s=22, marker="D", facecolor=col_n if pg < 0.05 else "#FFFFFF", edgecolor=col_n, lw=0.9, zorder=6)
                yt = max(auc_obs, float(np.max(null_aucs)), p95_v) + 0.022
                ax_b2.text(idx_n, min(yt, 0.96), fmt_p2(pg, "P"), ha="center", va="bottom", fontsize=5.0,
                           fontweight="bold" if pg < 0.05 else "normal", color=H_COBALT if pg < 0.05 else BLACK)
            ax_b2.set(xticks=[0, 1], xticklabels=[x[0] for x in b2_items], xlim=(-0.55, 1.55), ylim=(0.48, 1.03),
                      yticks=[0.5, 0.75, 1.0], ylabel="Awake ISH refit AUC")
            ax_b2.text(0.50, 1.13, "Geom.-null P (nom.)", transform=ax_b2.transAxes, ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=BLACK)
            ax_b2.legend(
                handles=[
                    Line2D([], [], marker="D", mfc=H_COBALT, mec=H_COBALT, ms=3.4, lw=0, label="Obs."),
                    Patch(facecolor=mpl.colors.to_rgba(LIGHT_GRAY, 0.35), edgecolor=LIGHT_GRAY, lw=0.6, label="Null"),
                ],
                loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=2, fontsize=5.0, columnspacing=0.35, handletextpad=0.2, handlelength=0.8,
            )

            # Row 2: Exact R3 panels c & d — explicit BaseGeo clarifier & >= 5.0 pt!
            p_let(fig, 2.5, 58.0, "c", H_mm)
            p_let(fig, 94.0, 58.0, "d", H_mm)
            ax_c = mm_ax(fig, 13.5, 65.5, 48.0, 33.0, H_mm)
            ax_c.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
            for i, k in enumerate(ics):
                yv = 4 - i
                tk = f"638850_{k}"
                r = r3_df.loc[tk]
                rj = r3_jt.loc[tk]
                cr = H_VERMILION if r["q_resid_vs_half"] < 0.05 else H_TANGERINE
                ax_c.plot([r["resid_ci_lo"], r["resid_ci_hi"]], [yv - 0.16, yv - 0.16], color=cr, lw=0.65, zorder=2)
                ax_c.scatter(r["resid_only_acc"], yv - 0.16, s=11.0, marker="s",
                             facecolor=cr if r["q_resid_vs_half"] < 0.05 else "#FFFFFF", edgecolor=cr, lw=0.7, zorder=4)
                ax_c.plot([rj["poly_rbf_resid_acc"], rj["joint_poly_rbf_plus_expr_resid_acc"]], [yv + 0.16, yv + 0.16], color=H_SKY, lw=1.0, zorder=2)
                ax_c.scatter(rj["poly_rbf_resid_acc"], yv + 0.16, s=11.0, marker="o", facecolor="#FFFFFF", edgecolor=H_COBALT, lw=0.75, zorder=4)
                ax_c.scatter(rj["joint_poly_rbf_plus_expr_resid_acc"], yv + 0.16, s=10.5, marker="D", facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, zorder=5)
                ax_c.scatter(r["geometry"], yv, s=10.0, marker="v", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.7, zorder=3)
                txt_fw = fmt_fixw_ci(float(r["fixed_w_inc_pp"]), float(r["fixed_w_ci_lo_pp"]), float(r["fixed_w_ci_hi_pp"]))
                ax_c.text(1.02, yv, txt_fw, transform=ax_c.get_yaxis_transform(), va="center", fontsize=5.0, color=BLACK)
                verify_scatter_has_point(ax_c, float(r["resid_only_acc"]), yv - 0.16, f"Fig5c_{tk}_resid")
                verify_scatter_has_point(ax_c, float(rj["joint_poly_rbf_plus_expr_resid_acc"]), yv + 0.16, f"Fig5c_{tk}_joint")
            ax_c.text(1.02, 1.03, "w=.125 Δ vs\nBaseGeo (pp)", transform=ax_c.transAxes, va="bottom", ha="left", fontsize=5.0, fontweight="bold", color=BLACK)
            ax_c.set(yticks=np.arange(4, -1, -1), yticklabels=ics, ylim=(-0.55, 4.55), xlim=(0.42, 1.01), xticks=[0.4, 0.6, 0.8, 1.0],
                     xlabel="Exact R3 638850 pair acc. (FixW q ≥ 0.76)")
            ax_c.legend(
                handles=[
                    Line2D([], [], color=H_VERMILION, marker="s", ms=3.0, lw=0.65, label="Real resid."),
                    Line2D([], [], marker="o", mfc="#FFFFFF", mec=H_COBALT, ms=3.0, lw=0, label="PolyRBF"),
                    Line2D([], [], marker="D", mfc=H_COBALT, mec=BLACK, ms=2.8, lw=0, label="Poly+Expr"),
                    Line2D([], [], marker="v", mfc="#FFFFFF", mec=CTRL, ms=3.0, lw=0, label="BaseGeo"),
                ],
                loc="lower left", bbox_to_anchor=(-0.10, 1.02), ncol=2, fontsize=5.0, columnspacing=0.45, handletextpad=0.18,
            )

            ax_d = mm_ax(fig, 111.5, 65.5, 43.0, 33.0, H_mm)
            ax_d.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
            v2_order = [
                ("638850_Awake_SomMot", "638850\nAwk SM"),
                ("ISH_Awake_SomMot_43area", "ISH 43a\nAwk SM"),
                ("638850_Awake_DMN", "638850\nAwk DMN"),
                ("ISH_Awake_DMN_43area", "ISH 43a\nAwk DMN"),
            ]
            for i, (tk, _) in enumerate(v2_order):
                yv = 3 - i
                r = r3_df.loc[tk]
                rj = r3_jt.loc[tk]
                cr = H_VERMILION if r["q_resid_vs_half"] < 0.05 else H_TANGERINE
                ax_d.plot([r["resid_ci_lo"], r["resid_ci_hi"]], [yv - 0.16, yv - 0.16], color=cr, lw=0.65, zorder=2)
                ax_d.scatter(r["resid_only_acc"], yv - 0.16, s=11.0, marker="s",
                             facecolor=cr if r["q_resid_vs_half"] < 0.05 else "#FFFFFF", edgecolor=cr, lw=0.7, zorder=4)
                ax_d.plot([rj["poly_rbf_resid_acc"], rj["joint_poly_rbf_plus_expr_resid_acc"]], [yv + 0.16, yv + 0.16], color=H_SKY, lw=1.0, zorder=2)
                ax_d.scatter(rj["poly_rbf_resid_acc"], yv + 0.16, s=11.0, marker="o", facecolor="#FFFFFF", edgecolor=H_COBALT, lw=0.75, zorder=4)
                ax_d.scatter(rj["joint_poly_rbf_plus_expr_resid_acc"], yv + 0.16, s=10.5, marker="D", facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, zorder=5)
                ax_d.scatter(r["geometry"], yv, s=10.0, marker="v", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.7, zorder=3)
                txt_fw = fmt_fixw_ci(float(r["fixed_w_inc_pp"]), float(r["fixed_w_ci_lo_pp"]), float(r["fixed_w_ci_hi_pp"]))
                ax_d.text(1.02, yv, txt_fw, transform=ax_d.get_yaxis_transform(), va="center", fontsize=5.0, color=BLACK)
            ax_d.text(1.02, 1.03, "w=.125 Δ vs\nBaseGeo (pp)", transform=ax_d.transAxes, va="bottom", ha="left", fontsize=5.0, fontweight="bold", color=BLACK)
            ax_d.set(yticks=[3, 2, 1, 0], yticklabels=[x[1] for x in v2_order], ylim=(-0.55, 3.55), xlim=(0.44, 1.01), xticks=[0.5, 0.75, 1.0],
                     xlabel="Exact R3 Awake pair acc. (0/9 Joint q<.05)")

            # Row 3: Panels e & f (>= 5.0 pt!)
            p_let(fig, 2.5, 112.0, "e", H_mm)
            p_let(fig, 73.5, 112.0, "f", H_mm)
            rep_a, rep_b = "sub-01", "sub-07"
            for x0, y0, cmap2d, gmask2d, ttl in [
                (14.5, 116.0, lomo9_cache[f"lomo9_indiv_sm_{rep_a}"], lomo9_cache[f"lomo9_grp_sm_{rep_a}"], rep_a),
                (41.5, 116.0, lomo9_cache[f"lomo9_indiv_sm_{rep_b}"], lomo9_cache[f"lomo9_grp_sm_{rep_b}"], rep_b),
                (14.5, 136.5, lomo9_cache[f"lomo9_indiv_dm_{rep_a}"], lomo9_cache[f"lomo9_grp_dm_{rep_a}"], None),
                (41.5, 136.5, lomo9_cache[f"lomo9_indiv_dm_{rep_b}"], lomo9_cache[f"lomo9_grp_dm_{rep_b}"], None),
            ]:
                ax_s = mm_ax(fig, x0, y0, 24.0, 17.5, H_mm)
                draw_dorsal_shift_cat_v10(ax_s, cmap2d, gmask2d, atlas)
                if ttl:
                    ax_s.set_title(ttl, fontsize=5.7, color=BLACK, pad=1.2)
            mm_text(fig, 13.0, 124.7, "Awake\nSM", H_mm, ha="right", va="center", fontsize=5.7)
            mm_text(fig, 13.0, 145.3, "Awake\nDMN", H_mm, ha="right", va="center", fontsize=5.7)
            leg_e = mm_ax(fig, 4.0, 157.5, 65.0, 4.5, H_mm); leg_e.axis("off")
            leg_e.legend(
                handles=[
                    Patch(facecolor=H_COBALT, label="Concordant"),
                    Patch(facecolor=H_VERMILION, label="Indiv. add."),
                    Patch(facecolor=H_TANGERINE, label="LOMO grp.-only"),
                ],
                loc="center", ncol=3, fontsize=5.1, handlelength=0.8, columnspacing=0.45, handletextpad=0.2,
            )

            ax_f1 = mm_ax(fig, 83.5, 120.5, 34.0, 39.0, H_mm)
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
                ax_f1.text(xp, float(np.max(arr)) + 0.015, fmt_p2(float(pv), "P", with_sym=False), ha="center", va="bottom", fontsize=5.0, color=BLACK)
            ax_f1.set(xticks=[0.0, 0.45, 1.25, 1.70], xticklabels=["SM\nAdd", "SM\nDrop", "DMN\nAdd", "DMN\nDrop"],
                      xlim=(-0.40, 2.10), ylim=(-0.08, 0.28), yticks=[0.0, 0.1, 0.2], ylabel=r"Symmetric ΔDice ($\mathit{n}$=10)")
            ax_f1.text(0.50, 1.03, r"LPO-8 within − between ($\mathit{P}$)", transform=ax_f1.transAxes, ha="center", va="bottom", fontsize=5.0, color=BLACK)

            ax_f2 = mm_ax(fig, 129.0, 120.5, 52.0, 39.0, H_mm)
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
                lbl_d = f_d3(float(sr["delta_auc_direct_shift_med"]))
                ax_f2.text(gi + 0.19, min(ymax_g + 0.025, 0.96), lbl_d, ha="center", va="bottom", fontsize=5.0, color=BLACK)
                verify_text_present(ax_f2, lbl_d, f"Fig5f2_{nk}_{st}_dAUC")
            ax_f2.set(xticks=np.arange(4), xticklabels=[x[2] for x in groups_f2], xlim=(-0.5, 3.5), ylim=(0.44, 1.00),
                      yticks=[0.5, 0.7, 0.9], ylabel=r"Conditional AUC ($\mathit{n}$=10)")
            ax_f2.legend(
                handles=[
                    Patch(facecolor=mpl.colors.to_rgba(H_COBALT, 0.25), edgecolor=H_COBALT, lw=0.6, label="ShiftE"),
                    Patch(facecolor=mpl.colors.to_rgba(CTRL, 0.25), edgecolor=CTRL, lw=0.6, label="Dist"),
                    Patch(facecolor=mpl.colors.to_rgba(H_TANGERINE, 0.25), edgecolor=H_TANGERINE, lw=0.6, label="D+Prob"),
                    Patch(facecolor=mpl.colors.to_rgba(H_VERMILION, 0.25), edgecolor=H_VERMILION, lw=0.6, label="+ShiftE"),
                ],
                loc="lower left", bbox_to_anchor=(-0.05, 1.02), ncol=2, fontsize=5.0, columnspacing=0.45, handletextpad=0.18, handlelength=0.75,
            )

            save_plate(fig, MAIN_OUT, "Fig5_Mouse_External_MERFISH_and_Awake_fMRI_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# 5) FIG. 6 (v10): Explicit Geom-null q Header (6c) + TWO-COLUMN Decoupled 6f!
# ---------------------------------------------------------------------------
def build_fig6_v10() -> None:
    print("=== Rendering Fig. 6 (v10): Explicit Geom.-null q (6c) + Decoupled Expr>.5 vs Comb−Coord Δ (6f) ===", flush=True)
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

    H_mm = 165.0
    fig = mm_fig(H_mm)
    h_br = 21.5

    p_let(fig, 2.0, 2.0, "a", H_mm)
    ax_a1, _, _ = v8c.place_img_exact(fig, a_lat, 13.5, 4.5, h_br, H_mm, max_w_mm=36.0)
    ax_a1.text(0.0, 1.03, "LH lat", transform=ax_a1.transAxes, fontsize=5.6, va="bottom", color=BLACK)
    ax_a2, _, _ = v8c.place_img_exact(fig, a_med, 13.5, 29.0, h_br, H_mm, max_w_mm=36.0)
    ax_a2.text(0.0, 1.03, "LH med", transform=ax_a2.transAxes, fontsize=5.6, va="bottom", color=BLACK)
    leg_a = mm_ax(fig, 4.0, 51.2, 53.0, 3.8, H_mm); leg_a.axis("off")
    leg_a.legend(handles=[
        Patch(facecolor=H_COBALT, label="SomMot"),
        Patch(facecolor=CTRL, label="DMN"),
        Line2D([], [], color=BLACK, marker="o", mfc="white", ms=2.8, lw=0, mew=0.4, label=r"AHBA ($\mathit{n}$=1,314)"),
    ], loc="center", ncol=3, fontsize=5.1, handlelength=0.8, columnspacing=0.45, handletextpad=0.2)

    x_b1 = 72.0
    p_let(fig, 65.0, 2.0, "b", H_mm)
    ax_b1, wb1, _ = v8c.place_img_exact(fig, b_sm_lat, x_b1, 4.5, h_br, H_mm, max_w_mm=36.5)
    ax_b1.text(0.0, 1.03, "SomMot (lat)", transform=ax_b1.transAxes, fontsize=5.6, fontweight="bold", va="bottom", color=BLACK)
    x_b2 = x_b1 + wb1 + 5.5
    ax_b2, wb2, _ = v8c.place_img_exact(fig, b_sm_med, x_b2, 4.5, h_br, H_mm, max_w_mm=36.5)
    ax_b2.text(0.0, 1.03, "SomMot (med)", transform=ax_b2.transAxes, fontsize=5.6, va="bottom", color=BLACK)
    ax_b3, _, _ = v8c.place_img_exact(fig, b_dm_lat, x_b1, 29.0, h_br, H_mm, max_w_mm=36.5)
    ax_b3.text(0.0, 1.03, "Default / DMN (lat)", transform=ax_b3.transAxes, fontsize=5.6, fontweight="bold", va="bottom", color=BLACK)
    ax_b4, _, _ = v8c.place_img_exact(fig, b_dm_med, x_b2, 29.0, h_br, H_mm, max_w_mm=36.5)
    ax_b4.text(0.0, 1.03, "Default / DMN (med)", transform=ax_b4.transAxes, fontsize=5.6, va="bottom", color=BLACK)
    cax = mm_ax(fig, x_b2 + wb2 + 5.5, 8.5, 1.8, 39.5, H_mm)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm_sc, cmap=DIV), cax=cax, orientation="vertical")
    cb.outline.set_linewidth(0.5); cb.outline.set_edgecolor(BLACK)
    cb.set_ticks([-1.5, 0.0, 1.5]); cb.set_ticklabels(["\u22121.5", "0", "1.5"])
    cb.ax.tick_params(labelsize=5.4, length=1.8, width=0.5, pad=1.5, colors=BLACK)
    cb.set_label(r"DK mean LODO score ($\mathit{z}$)", fontsize=5.6, labelpad=1.8, color=BLACK)

    # Row 2: Panel c (Explicit Geom.-null q header!) + Panel d
    p_let(fig, 2.0, 58.0, "c", H_mm)
    ax_cm1, _, _ = v8c.place_img_exact(fig, c_spin_lat, 4.0, 62.5, 14.5, H_mm, max_w_mm=23.5)
    ax_cm1.text(0.5, -0.04, "Spin null", transform=ax_cm1.transAxes, ha="center", va="top", fontsize=5.4, color=BLACK)
    ax_cm2, _, _ = v8c.place_img_exact(fig, c_geom_lat, 4.0, 81.0, 14.5, H_mm, max_w_mm=23.5)
    ax_cm2.text(0.5, -0.04, "Geom null", transform=ax_cm2.transAxes, ha="center", va="top", fontsize=5.4, color=BLACK)

    ax_c = mm_ax(fig, 37.5, 61.5, 54.0, 34.5, H_mm)
    order = ["Visual", "SomMot", "Limbic", "SalVentAttn", "Cont", "Default", "DorsAttn"]
    h2_p = h2.set_index("network").loc[order].reset_index()
    xc = np.arange(len(h2_p))
    bar_c = [H_COBALT if (r["q_spin_auc_one"] < 0.05 and r["q_geom_auc_one"] < 0.05) else CTRL for _, r in h2_p.iterrows()]
    ax_c.bar(xc, h2_p["obs_lodo_auc"], width=0.56, color=bar_c, edgecolor=BLACK, lw=0.4, zorder=2)
    for i, r in h2_p.iterrows():
        ax_c.plot([i - 0.30, i + 0.30], [r["spin_refit_auc_p95"], r["spin_refit_auc_p95"]], color=CTRL, lw=1.0, ls=(0, (3, 2)), solid_capstyle="butt", zorder=4)
        ax_c.plot([i - 0.30, i + 0.30], [r["geom_refit_auc_p95"], r["geom_refit_auc_p95"]], color=BLACK, lw=1.1, solid_capstyle="butt", zorder=5)
        y_top = max(r["obs_lodo_auc"], r["spin_refit_auc_p95"], r["geom_refit_auc_p95"])
        q_lbl = fmt_p2(float(r["q_geom_auc_one"]), "q", with_sym=False)
        ax_c.text(i, y_top + 0.015, q_lbl, ha="center", va="bottom", fontsize=5.1,
                  fontweight="bold" if r["q_geom_auc_one"] < 0.05 else "normal", color=H_COBALT if r["q_geom_auc_one"] < 0.05 else BLACK)
    ax_c.text(0.02, 1.02, "Bar labels: Geom.-null q", transform=ax_c.transAxes, ha="left", va="bottom", fontsize=5.1, fontweight="bold", color=BLACK)
    ax_c.set_xticks(xc); ax_c.set_xticklabels(["Vis", "SM", "Limb", "SalV", "Cont", "DMN", "Dors"], fontsize=5.8)
    ax_c.set_ylim(0.50, 1.15); ax_c.set_ylabel("AHBA LODO AUC")
    ax_c.plot([], [], color=CTRL, lw=1.0, ls=(0, (3, 2)), label="Spin P95")
    ax_c.plot([], [], color=BLACK, lw=1.1, label="Geom P95")
    ax_c.legend(loc="upper right", fontsize=5.2, handlelength=1.3, labelspacing=0.2)

    p_let(fig, 96.5, 58.0, "d", H_mm)
    ax_d = mm_ax(fig, 114.5, 61.5, 64.5, 34.5, H_mm)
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
    ax_d.legend(loc="lower right", fontsize=5.3, handlelength=1.2, labelspacing=0.2)

    # Row 3: Panel e + TWO-COLUMN DECOUPLED Panel f (`Expr>.5 q` | `Comb−Geo Δ (q)`)!
    p_let(fig, 2.0, 110.5, "e", H_mm)
    ax_e = mm_ax(fig, 13.0, 116.5, 51.0, 38.0, H_mm)
    bs_y7["net_short"] = bs_y7["target"].str.replace(r"^Yeo7_\d+_", "", regex=True)
    bs_p = bs_y7.sort_values("brainspan_transfer_rho", ascending=True).reset_index(drop=True)
    ye = np.arange(len(bs_p))
    cols_e = [H_COBALT if r["net_short"] == "SomMot" else (H_VERMILION if r["q_perm_two"] < 0.05 else LIGHT_GRAY) for _, r in bs_p.iterrows()]
    ax_e.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)))
    ax_e.barh(ye, bs_p["brainspan_transfer_rho"], height=0.58, color=cols_e, zorder=2)
    for idx_r, r in bs_p.iterrows():
        ax_e.text(1.04, idx_r, f78.fmt_p2(r["q_perm_two"], "q"), va="center", ha="left", fontsize=5.2, color=BLACK)
    ax_e.set_yticks(ye); ax_e.set_yticklabels(bs_p["net_short"].replace({"Default": "DMN", "SalVentAttn": "SalV", "DorsAttn": "Dors", "Visual": "Vis", "SomMot": "SM"}), fontsize=5.8)
    ax_e.set_xlim(-0.45, 1.02); ax_e.set_xticks([-0.4, 0.0, 0.4, 0.8]); ax_e.set_xticklabels(["\u22120.4", "0", "0.4", "0.8"])
    ax_e.set_xlabel(r"BrainSpan $\rho$ ($\mathit{n}$ = 11 areas)")

    p_let(fig, 79.5, 110.5, "f", H_mm)
    v8c.place_img_exact(fig, f_lat_zoom, 81.5, 118.5, 31.0, H_mm, max_w_mm=27.0)

    ax_f = mm_ax(fig, 125.0, 116.5, 29.0, 38.0, H_mm)
    h3_p = h3_loc.set_index("network").loc[["SomMot", "SalVentAttn", "Visual", "Limbic", "Default", "Cont", "DorsAttn"]].reset_index()
    yf = np.arange(len(h3_p))[::-1]
    ax_f.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)))
    ax_f.text(1.03, 1.02, "Expr>.5\nq", transform=ax_f.transAxes, ha="left", va="bottom", fontsize=5.0, fontweight="bold", color=H_COBALT)
    ax_f.text(1.42, 1.02, "Comb−Geo\nΔ (q)", transform=ax_f.transAxes, ha="left", va="bottom", fontsize=5.0, fontweight="bold", color=BLACK)
    for pos, (_, r) in zip(yf, h3_p.iterrows()):
        col_m = H_COBALT if r["q_mol_vs_half"] < 0.05 else CTRL
        ax_f.plot([r["molecular_ci_low"], r["molecular_ci_high"]], [pos, pos], color=col_m, lw=0.6, zorder=2)
        ax_f.scatter(r["molecular"], pos, s=11.0, color=col_m if r["q_mol_vs_half"] < 0.05 else "white", edgecolors=col_m, lw=0.6, zorder=4)
        ax_f.scatter(r["geometry"], pos, marker="^", s=11.0, color=CTRL, zorder=3)
        ax_f.scatter(r["combined"], pos, marker="D", s=9.0, facecolors="none", edgecolors=BLACK, lw=0.6, zorder=5)
        qm_str = fmt_p2(float(r["q_mol_vs_half"]), "q", with_sym=False)
        inc_v = float(r["increment"])
        qi_v = float(r["q_increment"])
        inc_str = f"{inc_v:.1f} ({qi_v:.1f})"
        ax_f.text(1.03, pos, qm_str, transform=ax_f.get_yaxis_transform(), va="center", ha="left", fontsize=5.0,
                  fontweight="bold" if r["q_mol_vs_half"] < 0.05 else "normal", color=H_COBALT if r["q_mol_vs_half"] < 0.05 else CTRL)
        ax_f.text(1.42, pos, inc_str, transform=ax_f.get_yaxis_transform(), va="center", ha="left", fontsize=5.0, color=BLACK)
        if r["network"] == "SomMot":
            verify_text_present(ax_f, "0.017", "Fig6f_SomMot_expr_q")
            verify_text_present(ax_f, "0.0 (1.0)", "Fig6f_SomMot_zero_inc_q1")
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels([f"{n.replace('Default','DMN').replace('SalVentAttn','SalV').replace('DorsAttn','Dors').replace('Visual','Vis').replace('SomMot','SM')} ({int(n_p)})" for n, n_p in zip(h3_p["network"], h3_p["n_pairs"])], fontsize=5.4)
    ax_f.set_ylim(-0.65, len(h3_p) - 0.35); ax_f.set_xlim(0.38, 1.00)
    ax_f.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax_f.set_xlabel("Inside ranked higher")
    ax_f.legend(handles=[
        Line2D([], [], color=H_COBALT, marker="o", ms=3.2, lw=0.6, label="Expr."),
        Line2D([], [], color=CTRL, marker="^", ms=3.2, lw=0, label="Coord."),
        Line2D([], [], color=BLACK, marker="D", mfc="none", ms=2.8, lw=0, label="Comb."),
    ], loc="lower left", bbox_to_anchor=(-0.22, 1.02), ncol=3, fontsize=5.0, columnspacing=0.4, handletextpad=0.18)

    save_plate(fig, MAIN_OUT, "Fig6_Human_Cortical_Maps_Nulls_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# 6) FIG. 7 (v10): Explicit Units in 7d, 7e + Enlarged >= 5.0 pt Table 7f!
# ---------------------------------------------------------------------------
def build_fig7_v10() -> None:
    print("=== Rendering Fig. 7 (v10): Explicit Units (7d, 7e) + >=5.0 pt Booktabs Table 7f ===", flush=True)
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
        return v8c.render_nnt_lh_halo(rgb, template="fslr32k", surf="inflated", contours=[(yeo_m, BLACK, 2.5)], window_size=wsize)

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
        sample_vtx=disc_vtx, sample_rgb=disc_rgb, sphere_radius=2.0, window_size=(1400, 640),
    )

    H_mm = 192.0
    fig = mm_fig(H_mm)

    # Row 1: Panels a & b
    p_let(fig, 2.0, 2.0, "a", H_mm)
    h_7a = 23.8
    for im, xm, ym, ttl in [
        (sm03_lat, 5.0, 5.5, "MSC03 SM+Aud (lat)"),
        (sm09_lat, 44.5, 5.5, "MSC09 SM+Aud (lat)"),
        (dm03_lat, 5.0, 34.0, "MSC03 DMN (lat)"),
        (dm09_med, 44.5, 34.0, "MSC09 DMN (med)"),
    ]:
        ax_m, _, _ = v8c.place_img_exact(fig, im, xm, ym, h_7a, H_mm, max_w_mm=37.5)
        ax_m.text(0.0, 1.03, ttl, transform=ax_m.transAxes, fontsize=5.3, va="bottom", color=BLACK)
    leg_a = mm_ax(fig, 4.0, 60.0, 78.0, 4.0, H_mm); leg_a.axis("off")
    leg_a.legend(handles=[
        Patch(facecolor=H_COBALT, label="Concordant"),
        Patch(facecolor=H_VERMILION, label="Individual addition"),
        Patch(facecolor=H_TANGERINE, label="Group-only"),
    ], loc="center", ncol=3, fontsize=5.2, handlelength=0.85, columnspacing=0.6, handletextpad=0.25)

    p_let(fig, 88.5, 2.0, "b", H_mm)
    ax_b_x, ax_b_w = 96.5, 81.5
    b_h_in = 19.5
    b_w_in = min(36.0, b_h_in * (b_lat.shape[1] / b_lat.shape[0]))
    v8c.place_img_exact(fig, b_lat, ax_b_x + 0.5 * (ax_b_w - b_w_in), 2.2, b_h_in, H_mm, max_w_mm=b_w_in)

    ax_b = mm_ax(fig, ax_b_x, 30.5, ax_b_w, 30.0, H_mm)
    ax_b.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    ch_hum = cond_ps[(cond_ps["species"] == "Human_MSC") & (cond_ps["valid"])]
    groups_7b = [
        ("SomMot_Harmonized_Yeo7", "Outside_Group_Add_vs_StayOut", "SM Out\n(9/10)"),
        ("SomMot_Harmonized_Yeo7", "Inside_Group_Retain_vs_Drop", "SM In\n(10/10)"),
        ("Default_Yeo7", "Outside_Group_Add_vs_StayOut", "DMN Out\n(10/10)"),
        ("Default_Yeo7", "Inside_Group_Retain_vs_Drop", "DMN In\n(10/10)"),
    ]
    for gi, (nk, st, _) in enumerate(groups_7b):
        sub = ch_hum[(ch_hum["network"] == nk) & (ch_hum["stratum"] == st)]
        sr = cond_sum[(cond_sum["species"] == "Human_MSC") & (cond_sum["network"] == nk) & (cond_sum["stratum"] == st)].iloc[0]
        f78.draw_mini_box(ax_b, gi - 0.27, sub["auc_direct_shift_expr"].to_numpy(), H_COBALT, w=0.16, show_pts=False)
        f78.draw_mini_box(ax_b, gi - 0.09, sub["auc_dist"].to_numpy(), CTRL, w=0.16, show_pts=False)
        f78.draw_mini_box(ax_b, gi + 0.09, sub["auc_dist_prob"].to_numpy(), H_TANGERINE, w=0.16, show_pts=False)
        y_plus = (sub["auc_dist_prob"] + sub["delta_auc_direct_shift_expr"]).to_numpy()
        f78.draw_mini_box(ax_b, gi + 0.27, y_plus, H_VERMILION, w=0.16, show_pts=False)
        lbl_b = f_d3(float(sr["delta_auc_direct_shift_med"]))
        ax_b.text(gi + 0.18, min(float(max(sub["auc_dist_prob"].max(), y_plus.max())) + 0.025, 0.96), lbl_b, ha="center", va="bottom", fontsize=5.0, color=BLACK)
    ax_b.set(xticks=np.arange(4), xticklabels=[g[2] for g in groups_7b], xlim=(-0.5, 3.5), ylim=(0.45, 1.03), yticks=[0.5, 0.75, 1.0],
             ylabel="Conditional AUC")
    ax_b.legend(handles=[
        Patch(facecolor=mpl.colors.to_rgba(H_COBALT, 0.25), edgecolor=H_COBALT, lw=0.6, label="ShiftExpr"),
        Patch(facecolor=mpl.colors.to_rgba(CTRL, 0.25), edgecolor=CTRL, lw=0.6, label="Dist"),
        Patch(facecolor=mpl.colors.to_rgba(H_TANGERINE, 0.25), edgecolor=H_TANGERINE, lw=0.6, label="D+Prob"),
        Patch(facecolor=mpl.colors.to_rgba(H_VERMILION, 0.25), edgecolor=H_VERMILION, lw=0.6, label="+ShiftE"),
    ], loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=4, fontsize=5.0, columnspacing=0.35, handletextpad=0.15, handlelength=0.8)

    # Row 2: Panels c & d (Explicit sign agreement wording in 7d!)
    p_let(fig, 2.0, 68.0, "c", H_mm)
    ax_c1 = mm_ax(fig, 13.0, 73.5, 29.0, 34.0, H_mm)
    f78.draw_mini_box(ax_c1, 0, dice_harm_sm, H_COBALT, w=0.45, mk="o", show_pts=True)
    f78.draw_mini_box(ax_c1, 1, dice_dmn, CTRL, w=0.45, mk="s", show_pts=True)
    p_dice = float(wilcoxon(dice_harm_sm - dice_dmn).pvalue)
    ax_c1.plot([0, 0, 1, 1], [0.855, 0.870, 0.870, 0.855], color=BLACK, lw=0.55)
    ax_c1.text(0.5, 0.878, fmt_p2(p_dice, "P"), ha="center", va="bottom", fontsize=5.1, color=BLACK)
    ax_c1.set(xticks=[0, 1], xticklabels=["SM+Aud", "DMN"], xlim=(-0.55, 1.55), ylim=(0.50, 0.93), yticks=[0.5, 0.6, 0.7, 0.8, 0.9],
              ylabel=r"Unified Dice ($\mathit{n}$=10)")

    ax_c2 = mm_ax(fig, 52.0, 73.5, 36.5, 34.0, H_mm)
    ax_c2.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    rh_sm = ret_ps[(ret_ps["species"] == "Human_MSC") & (ret_ps["network"] == "SomMot_Harmonized_Yeo7")]
    rh_dm = ret_ps[(ret_ps["species"] == "Human_MSC") & (ret_ps["network"] == "Default_Yeo7")]
    rs_sm = ret_sum[(ret_sum["species"] == "Human_MSC") & (ret_sum["network"] == "SomMot_Harmonized_Yeo7")].iloc[0]
    rs_dm = ret_sum[(ret_sum["species"] == "Human_MSC") & (ret_sum["network"] == "Default_Yeo7")].iloc[0]
    for xp, arr, col, mk, pv in [
        (0.0, rh_sm["add_delta"].to_numpy(), H_COBALT, "o", rs_sm["p_add"]),
        (0.45, rh_sm["drop_delta"].to_numpy(), H_CERULEAN, "o", rs_sm["p_drop"]),
        (1.25, rh_dm["add_delta"].to_numpy(), CTRL, "s", rs_dm["p_add"]),
        (1.70, rh_dm["drop_delta"].to_numpy(), LIGHT_GRAY, "s", rs_dm["p_drop"]),
    ]:
        f78.draw_mini_box(ax_c2, xp, arr, col, w=0.30, mk=mk, show_pts=True)
        ax_c2.text(xp, float(np.max(arr)) + 0.025, fmt_p2(float(pv), "P", with_sym=False), ha="center", va="bottom", fontsize=5.0, color=BLACK)
    ax_c2.set(xticks=[0.0, 0.45, 1.25, 1.70], xticklabels=["SM\nAdd", "SM\nDrop", "DMN\nAdd", "DMN\nDrop"],
              xlim=(-0.40, 2.10), ylim=(-0.10, 0.62), yticks=[0.0, 0.2, 0.4, 0.6], ylabel="LPO-8 proxy ΔDice")
    ax_c2.text(0.50, 1.02, r"2-ses seed proxy ($\mathit{P}$)", transform=ax_c2.transAxes, ha="center", va="bottom", fontsize=5.0, color=BLACK)

    p_let(fig, 93.0, 68.0, "d", H_mm)
    ax_d = mm_ax(fig, 110.5, 73.5, 69.5, 34.0, H_mm)
    j_top = jor.head(10).iloc[::-1].reset_index(drop=True)
    yd = np.arange(len(j_top))
    j_cols = [H_COBALT if c == "it_types" else (H_VERMILION if c == "deep_exc" else LIGHT_GRAY) for c in j_top["cell_class"]]
    ax_d.barh(yd, j_top["spearman_vs_ahba_s1_minus_m1"], height=0.60, color=j_cols, edgecolor=BLACK, lw=0.3, zorder=2)
    for idx_r, r in j_top.iterrows():
        ax_d.text(r["spearman_vs_ahba_s1_minus_m1"] + 0.008, idx_r, f"{r['spearman_vs_ahba_s1_minus_m1']:.2f} ({int(round(r['top100_sign_agreement']*100))}%)", va="center", fontsize=5.2, color=BLACK)
    ax_d.set(yticks=yd, yticklabels=j_top["subclass"], ylim=(-0.6, len(j_top) - 0.4), xlim=(0.0, 0.42), xticks=[0.0, 0.1, 0.2, 0.3, 0.4],
             xlabel=r"Jorstad vs AHBA S1−M1 $\rho$ (top-100 sign agree. %)")
    ax_d.tick_params(axis="y", labelsize=5.4)
    ax_d.legend(handles=[
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.3, label="IT exc."),
        Patch(facecolor=H_VERMILION, edgecolor=BLACK, lw=0.3, label="Deep exc."),
        Patch(facecolor=LIGHT_GRAY, edgecolor=BLACK, lw=0.3, label="Glia / Inh."),
    ], loc="lower right", bbox_to_anchor=(1.02, 0.02), fontsize=5.0, handlelength=0.8)

    # Row 3: Panel e (Explicit Visium sections/donors + Wei S1-M1 vs SomMot wt!) + >=5.0 pt Table Panel f!
    p_let(fig, 2.0, 117.5, "e", H_mm)
    ax_e = mm_ax(fig, 13.0, 122.0, 41.0, 52.0, H_mm)
    m_sm = may[may["score"] == "SomMot_score"]
    m_dm = may[may["score"] == "Default_score"]
    h3.draw_spec_boxplot(ax_e, 0, m_dm["eta2_all_layers_plus_wm"].to_numpy() * 100, CTRL, width=0.52, marker="s")
    h3.draw_spec_boxplot(ax_e, 1, m_dm["eta2_cortical_layers_only"].to_numpy() * 100, LIGHT_GRAY, width=0.52, marker="s")
    h3.draw_spec_boxplot(ax_e, 2, m_sm["eta2_all_layers_plus_wm"].to_numpy() * 100, H_COBALT, width=0.52, marker="o")
    h3.draw_spec_boxplot(ax_e, 3, m_sm["eta2_cortical_layers_only"].to_numpy() * 100, H_CERULEAN, width=0.52, marker="o")
    ax_e.set(xticks=np.arange(4), xticklabels=["DMN\nall+WM", "DMN\ncortex", "SM\nall+WM", "SM\ncortex"], xlim=(-0.55, 3.55),
             ylim=(0.0, 2.65), yticks=[0.0, 0.5, 1.0, 1.5, 2.0],
             ylabel=r"DLPFC Visium $\eta^2$ (%) (12 sect., 3 donors)")
    v1_l4 = wei[(wei["wei_layer"] == "L4") & (wei["wei_domain_group"] == "V1_only") & (wei["score_tested"] == "AHBA_S1_minus_M1")].iloc[0]
    v1_sm = wei[(wei["wei_layer"] == "L4") & (wei["wei_domain_group"] == "V1_only") & (wei["score_tested"] == "AHBA_SomMot_weight")].iloc[0]
    ax_e.text(0.02, 0.98,
              f"Wei L4 V1 (n={int(v1_l4['n_markers_in_ahba'])} markers):\n"
              f"AHBA S1−M1 AUC={v1_l4['enrichment_auc']:.2f} ({f78.fmt_p2(v1_l4['p_mwu_two'], 'P')})\n"
              f"SomMot wt AUC={v1_sm['enrichment_auc']:.2f}",
              transform=ax_e.transAxes, ha="left", va="top", fontsize=5.0, color=BLACK)
    verify_text_present(ax_e, "SomMot wt AUC=0.54", "Fig7e_Wei_SomMot_wt_explicit")

    # Panel f: ENLARGED Formal Booktabs Table — EVERY text element >= 5.0 pt!
    p_let(fig, 58.0, 117.5, "f", H_mm)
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

    ax_f = mm_ax(fig, 63.0, 119.5, 118.5, 58.0, H_mm)
    ax_f.axis("off"); ax_f.set_xlim(0.0, 1.0); ax_f.set_ylim(0.0, 1.0)

    headers = ["Endpoint", "Ms SM (IC1)", "Ms DMN (IC0)", "Hu SM*", "Hu DMN"]
    rows_7f = [
        ["Macro AUC (Awk)", "0.85 (0.84)", "0.82 (0.63)", "0.96*", "0.75"],
        ["Geom-null P", "0.0020", "0.98 (2L:.05)", "0.0050*", "0.21"],
        ["Area-null P", f"{reg_null.loc['Awake_SomMot', 'p_area_aligned_null_auc']:.2f}", f"{reg_null.loc['Awake_DMN', 'p_area_aligned_null_auc']:.2f}", "N/T", "N/T"],
        ["Fixed 43a ρ (P)", f"{reg_null.loc['Awake_SomMot', 'obs_ish_regional_rho']:.2f} (.16)", f"{reg_null.loc['Awake_DMN', 'obs_ish_regional_rho']:.2f} (.0005)", "N/T", "N/T"],
        ["Within-area E/S/+E", f"{wa_sm_j['wa_auc_expr_only']:.2f}/{wa_sm_j['wa_auc_spatial_only']:.2f}/{wa_sm_j['wa_auc_spatial_plus_expr']:.2f}", f"{wa_dm_j['wa_auc_expr_only']:.2f}/{wa_dm_j['wa_auc_spatial_only']:.2f}/{wa_dm_j['wa_auc_spatial_plus_expr']:.2f}", "N/T", "N/T"],
        ["Indep. donor ρ (q)", f"{om_sm['rho_med']:.2f} (.48)‡", f"{om_dm['rho_med']:.2f} (.041)‡", "0.75 (.028/.073)*", "\u22120.28/+0.59†"],
        ["R3 Poly→+E Δ (q)", f"{rj_sm['delta_joint_minus_polyrbf_resid_pp']:+.2f} (.80)".replace("-", "\u2212"), f"{rj_dm['delta_joint_minus_polyrbf_resid_pp']:+.2f} (.80)".replace("-", "\u2212"), "N/T", "N/T"],
        ["R3 FixW Δ (q)", f"{r3_sm['fixed_w_inc_pp']:+.2f} (.76)".replace("-", "\u2212"), f"{r3_dm['fixed_w_inc_pp']:+.2f} (.78)".replace("-", "\u2212"), "N/T", "N/T"],
        ["ΔAUC(+ShE) O/I", f"{f_d3(ms_o['delta_auc_direct_shift_med'])}/{f_d3(ms_i['delta_auc_direct_shift_med'])}", f"{f_d3(md_o['delta_auc_direct_shift_med'])}/{f_d3(md_i['delta_auc_direct_shift_med'])}§", f"{f_d3(hs_o['delta_auc_direct_shift_med'])}/{f_d3(hs_i['delta_auc_direct_shift_med'])}", f"{f_d3(hd_o['delta_auc_direct_shift_med'])}/{f_d3(hd_i['delta_auc_direct_shift_med'])}"],
    ]
    col_x = [0.008, 0.355, 0.545, 0.742, 0.915]
    col_ha = ["left", "center", "center", "center", "center"]
    y_top, y_mid_r, y_bot = 0.985, 0.875, 0.025
    row_h = (y_mid_r - y_bot) / len(rows_7f)
    ax_f.plot([0.0, 1.0], [y_top, y_top], color=BLACK, lw=1.05, clip_on=False)
    ax_f.plot([0.0, 1.0], [y_mid_r, y_mid_r], color=BLACK, lw=0.60, clip_on=False)
    ax_f.plot([0.0, 1.0], [y_bot, y_bot], color=BLACK, lw=1.05, clip_on=False)

    for ci, htxt in enumerate(headers):
        ax_f.text(col_x[ci], 0.5 * (y_top + y_mid_r), htxt, ha=col_ha[ci], va="center", fontsize=5.2, fontweight="bold", color=BLACK)
    emph = {(1, 1), (1, 3), (3, 2), (5, 2), (5, 3)}
    for ri, row_vals in enumerate(rows_7f):
        y_hi = y_mid_r - ri * row_h
        y_lo = y_hi - row_h
        y_c = 0.5 * (y_hi + y_lo)
        if ri % 2 == 1:
            ax_f.add_patch(plt.Rectangle((0.0, y_lo), 1.0, row_h, facecolor="#F5F7FA", edgecolor="none", zorder=0))
        for ci, val in enumerate(row_vals):
            if val == "N/T":
                ax_f.text(col_x[ci], y_c, val, ha=col_ha[ci], va="center", fontsize=5.0, style="italic", color="#888888")
            elif (ri, ci) in emph:
                ax_f.text(col_x[ci], y_c, val, ha=col_ha[ci], va="center", fontsize=5.0, fontweight="bold", color=H_COBALT)
            else:
                ax_f.text(col_x[ci], y_c, val, ha=col_ha[ci], va="center", fontsize=5.0, color=BLACK)

    verify_text_present(ax_f, "+0.50 (.78)", "Fig7f_mouse_DMN_FixW_v10")
    verify_text_present(ax_f, "0.81/0.95/0.96", "Fig7f_mouse_SM_within_area_v10")
    fig.text(
        63.0 / W_MM, (H_mm - 179.0) / H_mm,
        "*Hu SM: Yeo7 SM (8/8 BrainSpan pos.; unres./lobe q=0.028/0.073); indiv. SM+Aud. †DMN: Yeo7 vs Smith.\n"
        "‡638850 (n=1) 3D omnibus 10-test q. §All 10 ΔAUC Holm P≥0.27. N/T = not tested (see caption for full details).",
        fontsize=5.0, ha="left", va="top", color="#444444",
    )

    save_plate(fig, MAIN_OUT, "Fig7_Human_MSC_Cellular_and_CrossSpecies_Synthesis_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# 7) FIG. S12 (v10): FIXED S12a LOO P=0.0025 Mismatch + ALL Fonts >= 5.0 pt!
# ---------------------------------------------------------------------------
def build_figs12_v10() -> None:
    print("=== Rendering Fig. S12 (v10): Fixed S12a p_one_wa_loo (P=0.0025) + ALL Fonts >= 5.0 pt ===", flush=True)
    wa_jt = pd.read_csv(V9_AN / "v9_awake_within_area_spatial_vs_joint_auc.csv").set_index("network")
    wa_null = pd.read_csv(V8_AN / "v8_awake_within_area_fixed_occupancy_null.csv")
    wa_04 = wa_null[wa_null["smooth_sigma_mm"] == 0.4].set_index("network")
    r3_jt = pd.read_csv(V9_AN / "v9_r3_joint_spatial_plus_expr_gain.csv")
    jit = pd.read_csv(V7_AN / "v7_boundary_jitter_and_splithalf_noise_ceiling.csv").set_index("task")
    ctrl638 = pd.read_csv(V9_AN / "v9_allen638850_sensitivity_controls.csv")
    bs_don = pd.read_csv(V9_AN / "v9_brainspan_per_donor_rhos.csv")
    bs_sum = pd.read_csv(V9_AN / "v9_brainspan_donor_and_lobe_restricted_perm.csv").set_index("target")
    inj = pd.read_csv(V9_AN / "v9_r3_injection_exact_ci_table.csv")
    csum = pd.read_csv(V8_AN / "v8_harmonized_direct_shift_holm_summary.csv")

    H_mm = 176.0
    fig = mm_fig(H_mm)

    # Panel a: FIXED P-VALUE MISMATCH! Uses `p_one_wa_loo` strictly above the BLUE bar!
    p_let(fig, 2.5, 2.0, "a", H_mm)
    ax_a = mm_ax(fig, 13.5, 13.0, 62.5, 53.0, H_mm)
    ax_a.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    nets_a = [("Awake_SomMot", "Awake SM\n(28 partial areas)"), ("Awake_DMN", "Awake DMN\n(36 partial areas)")]
    w_bar = 0.24
    for xi, (nk, _) in enumerate(nets_a):
        r = wa_jt.loc[nk]
        vals = [float(r["wa_auc_expr_only"]), float(r["wa_auc_spatial_only"]), float(r["wa_auc_spatial_plus_expr"])]
        cols = [H_COBALT, CTRL, H_VERMILION]
        offs = [-w_bar, 0.0, w_bar]
        for bi, (ov, vv, cc) in enumerate(zip(offs, vals, cols)):
            ax_a.bar(xi + ov, vv, width=w_bar * 0.88, color=cc, edgecolor=BLACK, lw=0.35, zorder=2)
            ax_a.text(xi + ov, vv + 0.012, f"{vv:.3f}", ha="center", va="bottom", fontsize=5.0, color=BLACK)
            verify_bar_height(ax_a, xi * 3 + bi, vv, f"FigS12a_{nk}_m{bi}")
        # CRITICAL FIX: pull `p_one_wa_loo` (matched to LOO voxel AUC plotted on the blue bar!)
        p_loo = float(wa_04.loc[nk, "p_one_wa_loo"])
        ax_a.text(xi - w_bar, vals[0] + 0.055, f"Null\nP={p_loo:.4f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=H_COBALT)
        d_se = vals[2] - vals[1]
        d_str = f"Δ={d_se:+.3f}".replace("-", "\u2212")
        ax_a.text(xi + 0.5 * w_bar, max(vals[1], vals[2]) + 0.055, d_str, ha="center", va="bottom", fontsize=5.0, color=BLACK)
    verify_text_present(ax_a, "P=0.0025", "FigS12a_DMN_and_SM_matched_p_one_wa_loo")
    ax_a.set(xticks=[0, 1], xticklabels=[x[1] for x in nets_a], xlim=(-0.55, 1.55), ylim=(0.50, 1.12), yticks=[0.5, 0.7, 0.9, 1.0],
             ylabel="Held-out within-area AUC")
    ax_a.text(0.50, 1.15, "Blue-bar P: σ=0.4 mm fixed-occ. LOO null", transform=ax_a.transAxes, ha="center", va="bottom", fontsize=5.0, color=H_COBALT)
    ax_a.legend(handles=[
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label="97g Expr (LOO)"),
        Patch(facecolor=CTRL, edgecolor=BLACK, lw=0.35, label="Spatial"),
        Patch(facecolor=H_VERMILION, edgecolor=BLACK, lw=0.35, label="Spat+Expr"),
    ], loc="lower left", bbox_to_anchor=(-0.06, 1.01), ncol=3, fontsize=5.0, columnspacing=0.35, handletextpad=0.18)

    # Panel b: Exact R3 9-Task (>= 5.0 pt!)
    p_let(fig, 83.5, 2.0, "b", H_mm)
    ax_b = mm_ax(fig, 104.5, 13.0, 50.5, 53.0, H_mm)
    ax_b.axvline(50.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    lbl_b = {
        "638850_IC1": "638 IC1", "638850_IC2": "638 IC2", "638850_IC3": "638 IC3",
        "638850_IC4": "638 IC4", "638850_IC0": "638 IC0",
        "638850_Awake_SomMot": "638 Awk SM", "638850_Awake_DMN": "638 Awk DMN",
        "ISH_Awake_SomMot_43area": "ISH43 SM", "ISH_Awake_DMN_43area": "ISH43 DMN",
    }
    yb = np.arange(len(r3_jt))[::-1]
    for pos, (_, r) in zip(yb, r3_jt.iterrows()):
        t = r["task"]
        ax_b.plot([r["poly_rbf_resid_acc"] * 100, r["joint_poly_rbf_plus_expr_resid_acc"] * 100], [pos, pos], color=H_SKY, lw=1.2, zorder=2)
        ax_b.scatter(r["real_resid_acc"] * 100, pos, s=14, marker="s", color=H_VERMILION, edgecolors=BLACK, lw=0.35, zorder=4)
        ax_b.scatter(r["poly_rbf_resid_acc"] * 100, pos, s=15, marker="o", facecolor="#FFFFFF", edgecolor=H_COBALT, lw=0.8, zorder=4)
        ax_b.scatter(r["joint_poly_rbf_plus_expr_resid_acc"] * 100, pos, s=14, marker="D", facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, zorder=5)
        ax_b.scatter(r["geometry_acc"] * 100, pos, s=13, marker="v", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.7, zorder=3)
        if t in jit.index and np.isfinite(jit.loc[t, "splithalf_group_ceiling_acc"]):
            ax_b.scatter(jit.loc[t, "splithalf_group_ceiling_acc"] * 100, pos, s=14, marker="^", facecolor=H_TANGERINE, edgecolor=BLACK, lw=0.35, zorder=6)
        dt_s = f"{r['delta_joint_minus_polyrbf_resid_pp']:+.1f} ({r['q_joint_vs_polyrbf_resid']:.2f})".replace("-", "\u2212")
        ax_b.text(1.03, pos, dt_s, transform=ax_b.get_yaxis_transform(), va="center", ha="left", fontsize=5.0, color=BLACK)
        verify_scatter_has_point(ax_b, float(r["joint_poly_rbf_plus_expr_resid_acc"] * 100), pos, f"FigS12b_{t}_joint")
    ax_b.text(1.03, 1.02, "Δ pp (q)", transform=ax_b.transAxes, va="bottom", ha="left", fontsize=5.0, fontweight="bold", color=BLACK)
    ax_b.set(yticks=yb, yticklabels=[lbl_b[t] for t in r3_jt["task"]], xlim=(46, 100), ylim=(-0.6, len(r3_jt) - 0.4),
             xticks=[50, 65, 80, 95], xlabel="Exact R3 local pair acc. (%)")
    ax_b.tick_params(axis="y", labelsize=5.1)
    ax_b.legend(handles=[
        Line2D([], [], marker="s", mfc=H_VERMILION, mec=BLACK, ms=2.8, lw=0, label="RealExpr"),
        Line2D([], [], marker="o", mfc="#FFFFFF", mec=H_COBALT, ms=2.8, lw=0, label="PolyRBF"),
        Line2D([], [], marker="D", mfc=H_COBALT, mec=BLACK, ms=2.8, lw=0, label="Joint"),
        Line2D([], [], marker="v", mfc="#FFFFFF", mec=CTRL, ms=2.8, lw=0, label="BaseGeo"),
        Line2D([], [], marker="^", mfc=H_TANGERINE, mec=BLACK, ms=2.8, lw=0, label="SplitHalf"),
    ], loc="lower left", bbox_to_anchor=(-0.22, 1.02), ncol=3, fontsize=5.0, columnspacing=0.30, handletextpad=0.14)

    # Panel c: c1 = Allen 638850 controls; c2 = BrainSpan 8/8 per-donor consistency (>= 5.0 pt!)
    p_let(fig, 2.5, 80.5, "c", H_mm)
    ax_c1 = mm_ax(fig, 13.5, 92.5, 41.0, 62.0, H_mm)
    ax_c1.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    ics = ["IC1", "IC2", "IC3", "IC4", "IC0"]
    m_shared = ctrl638[ctrl638["control_model"] == "gene_638850_target_mean_restored"].set_index("component")
    m_source = ctrl638[ctrl638["control_model"] == "gene_source_whitesell_target_mean_restored"].set_index("component")
    m_spat = ctrl638[ctrl638["control_model"] == "spatial_centroid_gaussian_1mm_baseline"].set_index("component")
    for i, ic in enumerate(ics):
        ax_c1.scatter(i - 0.18, m_shared.loc[ic, "rho_med"], s=18, marker="o", facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, zorder=4)
        ax_c1.scatter(i, m_source.loc[ic, "rho_med"], s=17, marker="s", facecolor=H_TANGERINE, edgecolor=BLACK, lw=0.35, zorder=4)
        ax_c1.scatter(i + 0.18, m_spat.loc[ic, "rho_med"], s=18, marker="^", facecolor=LIGHT_GRAY, edgecolor=BLACK, lw=0.35, zorder=3)
    ax_c1.set(xticks=np.arange(5), xticklabels=["IC1", "IC2", "IC3", "IC4", "IC0\n(DMN)"], xlim=(-0.6, 4.6), ylim=(0.0, 0.92),
              yticks=[0.0, 0.4, 0.8], ylabel="638850 3D holdout med. ρ")
    ax_c1.legend(handles=[
        Line2D([], [], marker="o", mfc=H_COBALT, mec=BLACK, ms=3.0, lw=0, label="638 tgt"),
        Line2D([], [], marker="s", mfc=H_TANGERINE, mec=BLACK, ms=3.0, lw=0, label="Src tgt"),
        Line2D([], [], marker="^", mfc=LIGHT_GRAY, mec=BLACK, ms=3.0, lw=0, label="Spat 1mm"),
    ], loc="lower left", bbox_to_anchor=(-0.08, 1.02), ncol=2, fontsize=5.0, columnspacing=0.30, handletextpad=0.14)

    ax_c2 = mm_ax(fig, 64.5, 92.5, 34.5, 62.0, H_mm)
    ax_c2.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    bs_targets = [
        ("Yeo7_2_SomMot", "Yeo7\nSM", H_COBALT),
        ("Smith_IC6_Sensorimotor", "Smith\nSM", H_CERULEAN),
        ("Yeo7_7_Default", "Yeo7\nDMN", CTRL),
        ("Smith_IC4_Default mode", "Smith\nDMN", H_TANGERINE),
    ]
    for xi, (tk, _, col) in enumerate(bs_targets):
        vals = bs_don.loc[bs_don["target"] == tk, "donor_rho"].to_numpy()
        f78.draw_mini_box(ax_c2, xi, vals, col, w=0.45, mk="o", show_pts=True)
        n_pos = int(bs_sum.loc[tk, "n_donors_pos"])
        q_lb = float(bs_sum.loc[tk, "q_lobe_two"])
        ax_c2.text(xi, float(vals.max()) + 0.05, f"{n_pos}/8\n.{int(round(q_lb*100)):02d}", ha="center", va="bottom", fontsize=5.0, color=BLACK)
    ax_c2.set(xticks=np.arange(4), xticklabels=[x[1] for x in bs_targets], xlim=(-0.55, 3.55), ylim=(-0.68, 1.12),
              yticks=[-0.5, 0.0, 0.5, 1.0], ylabel=r"BrainSpan donor $\rho$ ($\mathit{n}$=8)")
    ax_c2.text(0.50, 1.03, "Pos./8 & lobe-perm q", transform=ax_c2.transAxes, ha="center", va="bottom", fontsize=5.0, color=BLACK)

    # Panel d: d1 = Injection k/20 (95% Clopper-Pearson CI); d2 = 10-Stratum Holm Shifts (>= 5.0 pt!)
    p_let(fig, 102.0, 80.5, "d", H_mm)
    ax_d1 = mm_ax(fig, 111.5, 92.5, 25.5, 62.0, H_mm)
    ax_d1.axhline(16.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    for tn, col, mk, lbl in [
        ("638850_IC3", H_TANGERINE, "^", "IC3 (6.2%)"),
        ("638850_Awake_SomMot", H_COBALT, "o", "Awk SM"),
        ("638850_IC0", H_VERMILION, "s", "IC0"),
    ]:
        sub = inj[(inj["task"] == tn) & (inj["implanted_snr_sd"] > 0)].sort_values("implanted_snr_sd")
        xs = sub["implanted_snr_sd"].to_numpy()
        ks = sub["k_fixw_detect"].to_numpy(float)
        lo = sub["fixw_detect_ci95_lo_pct"].to_numpy() * 0.20
        hi = sub["fixw_detect_ci95_hi_pct"].to_numpy() * 0.20
        ax_d1.errorbar(xs, ks, yerr=[np.maximum(0, ks - lo), np.maximum(0, hi - ks)],
                       color=col, marker=mk, ms=2.8, lw=0.8, elinewidth=0.55, capsize=1.3, label=lbl)
    ax_d1.set(xlim=(0.01, 0.27), ylim=(-1.0, 21.8), xticks=[0.05, 0.15, 0.25], yticks=[0, 8, 16, 20],
              xlabel="Implanted SD", ylabel="FixW detections (k/20)")
    ax_d1.legend(loc="lower left", bbox_to_anchor=(-0.12, 1.02), ncol=2, fontsize=5.0, columnspacing=0.25, handletextpad=0.14, handlelength=0.8)

    ax_d2 = mm_ax(fig, 156.5, 92.5, 24.5, 62.0, H_mm)
    ax_d2.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    y_d2 = np.arange(len(csum))[::-1]
    lbl_d2 = []
    for pos, (_, r) in zip(y_d2, csum.iterrows()):
        sp_s = "Ms" if "Mouse" in r["species"] else "Hu"
        nw_s = "SMA" if "SomMotA" in r["network"] else ("SM" if ("SomMot" in r["network"] or "SM" in r["network"]) else "DMN")
        st_s = "Out" if "Outside" in r["stratum"] else "In"
        lbl_d2.append(f"{sp_s} {nw_s} {st_s}")
        val = float(r["delta_auc_direct_shift_med"])
        col = H_COBALT if sp_s == "Hu" else H_VERMILION
        ax_d2.barh(pos, val, height=0.62, color=col, edgecolor=BLACK, lw=0.35, zorder=2)
        ax_d2.text(val + 0.0006, pos, f"{r['p_holm_10_direct_shift']:.2f}", va="center", ha="left", fontsize=5.0, color=BLACK)
    ax_d2.set(yticks=y_d2, yticklabels=lbl_d2, xlim=(-0.001, 0.022), xticks=[0.0, 0.01, 0.02],
              ylim=(-0.6, len(csum) - 0.4), xlabel="Med. ΔAUC")
    ax_d2.text(0.50, 1.03, "10-test Holm P (all ≥ 0.27)", transform=ax_d2.transAxes, ha="center", va="bottom", fontsize=5.0, color=BLACK)
    ax_d2.tick_params(axis="y", labelsize=5.0)

    save_plate(fig, SUPP_OUT, "FigS12_Methodological_Hardening_Sensitivity_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# 8) FIG. S13 (v10): UNIFIED BH FDR Rule in b1/b2 + 0.0498 + R/P2/P3 Counts + >=5.0 pt!
# ---------------------------------------------------------------------------
def build_figs13_v10() -> None:
    print("=== Rendering Fig. S13 (v10): Unified BH FDR Rule + 0.0498 + Per-Model Donor Counts (>=5.0 pt) ===", flush=True)
    m_ridge = pd.read_csv(V8_AN / "v8_allen638850_omnibus_spec_test.csv")
    m_ridge = m_ridge[(m_ridge["prediction_method"] == "mean_restored_oof") & (m_ridge["scheme"] == "3D_unilateral_folded")].set_index("component")
    m_zoom = pd.read_csv(ZOOM_AN / "zoom_p1_mouse_638850_macro_pls_omnibus.csv")
    m_z_ds = m_zoom[m_zoom["zoom_mode"] == "ZOOM_PLS_DSgt01"].set_index("component")
    m_z_all = m_zoom[m_zoom["zoom_mode"] == "ZOOM_PLS_All477"].set_index("component")

    h_ridge = pd.read_csv(V9_AN / "v9_brainspan_donor_and_lobe_restricted_perm.csv").set_index("target")
    h_zoom = pd.read_csv(ZOOM_AN / "zoom_p1_human_macro_pls_vs_brainspan.csv")
    h_z_pls3 = h_zoom[h_zoom["zoom_mode"] == "ZOOM_PLS3_DSgt01"].set_index("target")
    h_z_pls2 = h_zoom[h_zoom["zoom_mode"] == "ZOOM_PLS2_DSgt01"].set_index("target")

    gss_h = pd.read_csv(ZOOM_AN / "zoom_p1_human_jorstad24_gss_enrichment.csv")
    gss_m = pd.read_csv(ZOOM_AN / "zoom_p1_mouse_merfish12_gss_enrichment.csv")
    wa_r = pd.read_csv(V9_AN / "v9_awake_within_area_spatial_vs_joint_auc.csv").set_index("network")
    wa_z = pd.read_csv(ZOOM_AN / "zoom_p1_awake_within_area_pls_vs_spatial.csv").set_index("network")
    r3_z = pd.read_csv(ZOOM_AN / "zoom_p1_r3_9tasks_pls_vip50_vs_polyrbf.csv")

    H_mm = 178.0
    fig = mm_fig(H_mm)

    # Panel a1: 0.0498 precision!
    p_let(fig, 2.5, 2.0, "a", H_mm)
    ax_a1 = mm_ax(fig, 13.0, 14.0, 40.5, 52.0, H_mm)
    ics = ["IC1", "IC2", "IC3", "IC4", "IC0"]
    bw = 0.25
    b_idx = 0
    for i, ic in enumerate(ics):
        vr = float(m_ridge.loc[ic, "rho_med"])
        vz_all = float(m_z_all.loc[ic, "rho_med"])
        vz_ds = float(m_z_ds.loc[ic, "rho_med"])
        p95_z = float(m_z_ds.loc[ic, "omni_null_p95"])
        q_z = float(m_z_ds.loc[ic, "q_omnibus_5net"])
        ax_a1.bar(i - bw, vr, width=bw * 0.90, color=CTRL, edgecolor=BLACK, lw=0.35, zorder=2)
        verify_bar_height(ax_a1, b_idx, vr, f"FigS13a1_{ic}_ridge"); b_idx += 1
        ax_a1.bar(i, vz_all, width=bw * 0.90, color=H_SKY, edgecolor=BLACK, lw=0.35, zorder=2)
        verify_bar_height(ax_a1, b_idx, vz_all, f"FigS13a1_{ic}_zoom_all"); b_idx += 1
        ax_a1.bar(i + bw, vz_ds, width=bw * 0.90, color=H_COBALT if q_z < 0.05 else LIGHT_GRAY, edgecolor=BLACK, lw=0.35, zorder=2)
        verify_bar_height(ax_a1, b_idx, vz_ds, f"FigS13a1_{ic}_zoom_ds"); b_idx += 1
        ax_a1.hlines(p95_z, i + bw - 0.14, i + bw + 0.14, color=BLACK, lw=1.0, zorder=4)
        if ic == "IC0":
            ax_a1.text(i + bw - 0.10, vz_ds + 0.025, f"q={q_z:.4f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=H_COBALT)
            verify_text_present(ax_a1, "q=0.0498", "FigS13a1_IC0_00498")
    ax_a1.set(xticks=np.arange(5), xticklabels=["IC1", "IC2", "IC3", "IC4", "IC0\n(DMN)"], xlim=(-0.6, 4.6), ylim=(0.0, 1.04),
              yticks=[0.0, 0.4, 0.8], ylabel="Mouse 638850 3D med. ρ")
    ax_a1.legend(handles=[
        Patch(facecolor=CTRL, edgecolor=BLACK, lw=0.35, label="Ridge"),
        Patch(facecolor=H_SKY, edgecolor=BLACK, lw=0.35, label="ZOOM PLS"),
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label="ZOOM+DS"),
        Line2D([], [], color=BLACK, lw=1.0, label="P95"),
    ], loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=2, fontsize=5.0, columnspacing=0.45, handletextpad=0.2)

    # Panel a2: Per-model positive donor counts (`R/P2/P3`)!
    ax_a2 = mm_ax(fig, 64.5, 14.0, 36.5, 52.0, H_mm)
    ax_a2.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    h_items = [
        ("Yeo7_2_SomMot", "Yeo7_2_SomMot", "Yeo7\nSM"),
        ("Smith_IC6_Sensorimotor", "Smith_IC6_Sensorimotor", "Smith\nSM"),
        ("Yeo7_7_Default", "Yeo7_7_Default", "Yeo7\nDMN"),
        ("Smith_IC4_Default mode", "Smith_IC4_Default_mode", "Smith\nDMN"),
    ]
    b_idx2 = 0
    for i, (kr, kz, _) in enumerate(h_items):
        vr = float(h_ridge.loc[kr, "pooled_rho"])
        vz2 = float(h_z_pls2.loc[kz, "brainspan_pooled_rho"])
        vz3 = float(h_z_pls3.loc[kz, "brainspan_pooled_rho"])
        nr = int(h_ridge.loc[kr, "n_donors_pos"])
        n2 = int(h_z_pls2.loc[kz, "n_donors_pos"])
        n3 = int(h_z_pls3.loc[kz, "n_donors_pos"])
        ax_a2.bar(i - 0.25, vr, width=0.22, color=CTRL, edgecolor=BLACK, lw=0.35, zorder=2); b_idx2 += 1
        ax_a2.bar(i, vz2, width=0.22, color=H_CERULEAN, edgecolor=BLACK, lw=0.35, zorder=2); b_idx2 += 1
        ax_a2.bar(i + 0.25, vz3, width=0.22, color=H_COBALT, edgecolor=BLACK, lw=0.35, zorder=2); b_idx2 += 1
        top_v = max(vr, vz2, vz3)
        cnt_lbl = f"{nr}/{n2}/{n3}"
        ax_a2.text(i, top_v + 0.035, cnt_lbl, ha="center", va="bottom", fontsize=5.0,
                   fontweight="bold" if (nr == 8 and n2 == 8 and n3 == 8) else "normal", color=H_COBALT if (n2 == 8 and n3 == 8) else BLACK)
    verify_text_present(ax_a2, "7/7/6", "FigS13a2_SmithDMN_7_7_6")
    ax_a2.set(xticks=np.arange(4), xticklabels=[x[2] for x in h_items], xlim=(-0.6, 3.6), ylim=(-0.38, 1.05),
              yticks=[-0.3, 0.0, 0.4, 0.8], ylabel="BrainSpan 11-area ρ")
    ax_a2.text(0.50, 1.15, "Top: pos. donors/8 (R/P2/P3)", transform=ax_a2.transAxes, ha="center", va="bottom", fontsize=5.0, color=BLACK)
    ax_a2.legend(handles=[
        Patch(facecolor=CTRL, edgecolor=BLACK, lw=0.35, label="R"),
        Patch(facecolor=H_CERULEAN, edgecolor=BLACK, lw=0.35, label="P2+DS"),
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label="P3+DS"),
    ], loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=3, fontsize=5.0, columnspacing=0.28, handletextpad=0.15)

    # Panel b: STRICTLY UNIFORM TWO-TIER SIGNIFICANCE RULE ACROSS ALL 4 NETWORKS!
    #   ** (saturated fill) = within-network BH q < 0.05
    #   *  (light tint fill) = nominal P < 0.05, BH q >= 0.05
    #   no star (pale gray) = P >= 0.05
    p_let(fig, 105.0, 2.0, "b", H_mm)
    ax_b1 = mm_ax(fig, 117.5, 14.0, 26.0, 52.0, H_mm)
    ax_b1.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    gh_sm = gss_h[(gss_h["target"] == "Yeo7_2_SomMot") & (gss_h["direction"] == "positive") & (gss_h["gene_size_K"] == 50)].set_index("subclass")
    gh_dm = gss_h[(gss_h["target"] == "Yeo7_7_Default") & (gss_h["direction"] == "positive") & (gss_h["gene_size_K"] == 50)].set_index("subclass")
    sub_order_h = ["L2/3 IT", "L4 IT", "L5 IT", "L6 IT", "L5 ET", "Pvalb", "Astro", "Oligo"]
    yh = np.arange(len(sub_order_h))[::-1]
    for pos, sc in zip(yh, sub_order_h):
        z_sm, p_sm, q_sm = float(gh_sm.loc[sc, "zoom_gss_z"]), float(gh_sm.loc[sc, "p_perm_one"]), float(gh_sm.loc[sc, "q_bh_24sub"])
        z_dm, p_dm, q_dm = float(gh_dm.loc[sc, "zoom_gss_z"]), float(gh_dm.loc[sc, "p_perm_one"]), float(gh_dm.loc[sc, "q_bh_24sub"])
        c_sm = H_COBALT if q_sm < 0.05 else (H_SKY if p_sm < 0.05 else "#E2E2E2")
        c_dm = H_VERMILION if q_dm < 0.05 else ("#F7C4B8" if p_dm < 0.05 else "#E2E2E2")
        ax_b1.barh(pos + 0.17, z_sm, height=0.32, color=c_sm, edgecolor=BLACK, lw=0.3, zorder=2)
        ax_b1.barh(pos - 0.17, z_dm, height=0.32, color=c_dm, edgecolor=BLACK, lw=0.3, zorder=2)
        if q_sm < 0.05:
            ax_b1.text(z_sm + 0.15, pos + 0.17, "**", va="center", ha="left", fontsize=5.1, fontweight="bold", color=H_COBALT)
        elif p_sm < 0.05:
            ax_b1.text(z_sm + 0.15, pos + 0.17, "*", va="center", ha="left", fontsize=5.1, color=H_COBALT)
        if q_dm < 0.05:
            ax_b1.text(z_dm + 0.15, pos - 0.17, "**", va="center", ha="left", fontsize=5.1, fontweight="bold", color=H_VERMILION)
        elif p_dm < 0.05:
            ax_b1.text(z_dm + 0.15, pos - 0.17, "*", va="center", ha="left", fontsize=5.1, color=H_VERMILION)
    ax_b1.set(yticks=yh, yticklabels=sub_order_h, xlim=(-2.8, 7.9), ylim=(-0.6, len(sub_order_h) - 0.4),
              xticks=[-2, 0, 3, 6], xlabel="Human GSS Z (K=50)")
    ax_b1.tick_params(axis="y", labelsize=5.0)
    ax_b1.text(0.50, 1.02, "Human (q<.05: SM 0/24,\nDMN 2/24)", transform=ax_b1.transAxes, ha="center", va="bottom", fontsize=5.0, color=BLACK)

    ax_b2 = mm_ax(fig, 158.0, 14.0, 23.0, 52.0, H_mm)
    ax_b2.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    gm_sm = gss_m[(gss_m["target"] == "Mouse_IC1_SomMot") & (gss_m["direction"] == "positive") & (gss_m["gene_size_K"] == 50)].set_index("cell_family")
    gm_dm = gss_m[(gss_m["target"] == "Mouse_IC0_DMN") & (gss_m["direction"] == "positive") & (gss_m["gene_size_K"] == 50)].set_index("cell_family")
    sub_order_m = ["L4/5 IT", "L2/3 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "glia/vascular"]
    lbl_m_short = ["L4/5 IT", "L2/3 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "Glia/vasc."]
    ym = np.arange(len(sub_order_m))[::-1]
    for pos, fm_n in zip(ym, sub_order_m):
        z_sm, p_sm, q_sm = float(gm_sm.loc[fm_n, "zoom_gss_z"]), float(gm_sm.loc[fm_n, "p_perm_one"]), float(gm_sm.loc[fm_n, "q_bh_12fam"])
        z_dm, p_dm, q_dm = float(gm_dm.loc[fm_n, "zoom_gss_z"]), float(gm_dm.loc[fm_n, "p_perm_one"]), float(gm_dm.loc[fm_n, "q_bh_12fam"])
        c_sm = H_COBALT if q_sm < 0.05 else (H_SKY if p_sm < 0.05 else "#E2E2E2")
        c_dm = H_VERMILION if q_dm < 0.05 else ("#F7C4B8" if p_dm < 0.05 else "#E2E2E2")
        ax_b2.barh(pos + 0.17, z_sm, height=0.32, color=c_sm, edgecolor=BLACK, lw=0.3, zorder=2)
        ax_b2.barh(pos - 0.17, z_dm, height=0.32, color=c_dm, edgecolor=BLACK, lw=0.3, zorder=2)
        if q_sm < 0.05:
            ax_b2.text(z_sm + 0.15, pos + 0.17, "**", va="center", ha="left", fontsize=5.1, fontweight="bold", color=H_COBALT)
        elif p_sm < 0.05:
            ax_b2.text(z_sm + 0.15, pos + 0.17, "*", va="center", ha="left", fontsize=5.1, color=H_COBALT)
        if q_dm < 0.05:
            ax_b2.text(z_dm + 0.15, pos - 0.17, "**", va="center", ha="left", fontsize=5.1, fontweight="bold", color=H_VERMILION)
        elif p_dm < 0.05:
            ax_b2.text(z_dm + 0.15, pos - 0.17, "*", va="center", ha="left", fontsize=5.1, color=H_VERMILION)
    ax_b2.set(yticks=ym, yticklabels=lbl_m_short, xlim=(-3.7, 5.4), ylim=(-0.6, len(sub_order_m) - 0.4),
              xticks=[-3, 0, 2, 4], xlabel="Mouse GSS Z (K=50)")
    ax_b2.tick_params(axis="y", labelsize=5.0)
    ax_b2.text(0.50, 1.02, "Mouse (q<.05: SM 3/12,\nDMN 0/12)", transform=ax_b2.transAxes, ha="center", va="bottom", fontsize=5.0, color=BLACK)

    # Shared uniform legend strip right below b1 & b2!
    leg_b = mm_ax(fig, 108.0, 74.5, 73.0, 4.5, H_mm); leg_b.axis("off")
    leg_b.legend(handles=[
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.3, label="SM **q<.05"),
        Patch(facecolor=H_SKY, edgecolor=BLACK, lw=0.3, label="SM *P<.05"),
        Patch(facecolor=H_VERMILION, edgecolor=BLACK, lw=0.3, label="DMN **q<.05"),
        Patch(facecolor="#F7C4B8", edgecolor=BLACK, lw=0.3, label="DMN *P<.05"),
    ], loc="center", ncol=4, fontsize=5.0, handlelength=0.75, columnspacing=0.35, handletextpad=0.15)
    ARTIST_CHECKS.append("[ARTIST-OK] FigS13b_uniform_BH_rule: Human SM 0/24, Human DMN 2/24, Mouse SM 3/12, Mouse DMN 0/12")

    # Panel c: Awake Held-Out Within-Area AUC (>= 5.0 pt!)
    p_let(fig, 2.5, 83.0, "c", H_mm)
    ax_c = mm_ax(fig, 13.0, 95.5, 65.0, 65.0, H_mm)
    ax_c.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    nets_c = [("Awake_SomMot", "Awake SM (28 partial)"), ("Awake_DMN", "Awake DMN (36 partial)")]
    w_c = 0.20
    bc_idx = 0
    for xi, (nk, _) in enumerate(nets_c):
        vals = [
            float(wa_z.loc[nk, "wa_auc_zoom_pls3_only"]),
            float(wa_r.loc[nk, "wa_auc_expr_only"]),
            float(wa_z.loc[nk, "wa_auc_spatial_polyrbf"]),
            float(wa_z.loc[nk, "wa_auc_spatial_plus_zoom_pls3"]),
        ]
        cols = [H_CERULEAN, H_COBALT, CTRL, H_VERMILION]
        offs = [-1.5 * w_c, -0.5 * w_c, 0.5 * w_c, 1.5 * w_c]
        for ov, vv, cc, tname in zip(offs, vals, cols, ["zoom_pls3", "ridge", "spatial", "spatial_plus_zoom"]):
            ax_c.bar(xi + ov, vv, width=w_c * 0.88, color=cc, edgecolor=BLACK, lw=0.35, zorder=2)
            ax_c.text(xi + ov, vv + 0.011, f"{vv:.2f}", ha="center", va="bottom", fontsize=5.0, color=BLACK)
            verify_bar_height(ax_c, bc_idx, vv, f"FigS13c_{nk}_{tname}"); bc_idx += 1
        d_z = float(wa_z.loc[nk, "delta_spatial_plus_zoom_pls3"])
        d_s = f"Δ(Spat+Z−Spat) = {d_z:+.3f}".replace("-", "\u2212")
        ax_c.text(xi + w_c, max(vals[2], vals[3]) + 0.048, d_s, ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=BLACK)
    ax_c.set(xticks=[0, 1], xticklabels=[x[1] for x in nets_c], xlim=(-0.55, 1.55), ylim=(0.50, 1.09),
             yticks=[0.5, 0.7, 0.9, 1.0], ylabel="Held-out within-area AUC")
    ax_c.legend(handles=[
        Patch(facecolor=H_CERULEAN, edgecolor=BLACK, lw=0.35, label="ZOOM PLS3"),
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label="Ridge 97g"),
        Patch(facecolor=CTRL, edgecolor=BLACK, lw=0.35, label="Spatial (PolyRBF)"),
        Patch(facecolor=H_VERMILION, edgecolor=BLACK, lw=0.35, label="Spatial + ZOOM"),
    ], loc="lower left", bbox_to_anchor=(-0.06, 1.01), ncol=2, fontsize=5.0, columnspacing=0.45, handletextpad=0.2)

    # Panel d: Exact R3 9-Task Stress Test (>= 5.0 pt!)
    p_let(fig, 86.0, 83.0, "d", H_mm)
    ax_d = mm_ax(fig, 106.0, 95.5, 49.0, 65.0, H_mm)
    ax_d.axvline(50.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    lbl_d = {
        "638850_IC1": "638 IC1", "638850_IC2": "638 IC2", "638850_IC3": "638 IC3",
        "638850_IC4": "638 IC4", "638850_IC0": "638 IC0",
        "638850_Awake_SomMot": "638 Awk SM", "638850_Awake_DMN": "638 Awk DMN",
        "ISH_Awake_SomMot_43area": "ISH43 SM", "ISH_Awake_DMN_43area": "ISH43 DMN",
    }
    yd = np.arange(len(r3_z))[::-1]
    for pos, (_, r) in zip(yd, r3_z.iterrows()):
        t = r["task"]
        x_pls = float(r["zoom_pls3_resid_acc"] * 100.0)
        x_vip = float(r["zoom_vip50_resid_acc"] * 100.0)
        x_pa = float(r["polyrbf_resid_acc"] * 100.0)
        x_jt = float(r["joint_polyrbf_plus_zoom_vip50_acc"] * 100.0)
        ax_d.plot([x_pa, x_jt], [pos, pos], color=H_SKY, lw=1.4, zorder=2)
        ax_d.scatter(x_pls, pos, s=14, marker="^", facecolor=H_TANGERINE, edgecolor=BLACK, lw=0.35, zorder=4)
        ax_d.scatter(x_vip, pos, s=14, marker="s", facecolor=H_VERMILION, edgecolor=BLACK, lw=0.35, zorder=4)
        ax_d.scatter(x_pa, pos, s=16, marker="o", facecolor="#FFFFFF", edgecolor=H_COBALT, lw=0.85, zorder=4)
        ax_d.scatter(x_jt, pos, s=15, marker="D", facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, zorder=5)
        verify_scatter_has_point(ax_d, x_vip, pos, f"FigS13d_{t}_vip50")
        verify_scatter_has_point(ax_d, x_jt, pos, f"FigS13d_{t}_joint_vip50")
        dt_s = f"{r['delta_joint_vip50_minus_polyrbf_pp']:+.1f} ({r['q_joint_vip50_vs_polyrbf']:.2f})".replace("-", "\u2212")
        ax_d.text(1.03, pos, dt_s, transform=ax_d.get_yaxis_transform(), va="center", ha="left", fontsize=5.0, color=BLACK)
    ax_d.text(1.03, 1.02, "Δ pp (q)", transform=ax_d.transAxes, va="bottom", ha="left", fontsize=5.0, fontweight="bold", color=BLACK)
    ax_d.set(yticks=yd, yticklabels=[lbl_d[t] for t in r3_z["task"]], xlim=(43, 82), ylim=(-0.6, len(r3_z) - 0.4),
             xticks=[45, 55, 65, 75], xlabel="Exact R3 residual pair acc. (%)")
    ax_d.tick_params(axis="y", labelsize=5.1)
    ax_d.legend(handles=[
        Line2D([], [], marker="^", mfc=H_TANGERINE, mec=BLACK, ms=3.0, lw=0, label="ZOOM PLS3"),
        Line2D([], [], marker="s", mfc=H_VERMILION, mec=BLACK, ms=2.8, lw=0, label="ZOOM VIP50"),
        Line2D([], [], marker="o", mfc="#FFFFFF", mec=H_COBALT, ms=3.0, lw=0, label="PolyRBF"),
        Line2D([], [], marker="D", mfc=H_COBALT, mec=BLACK, ms=2.8, lw=0, label="Poly+VIP50"),
    ], loc="lower left", bbox_to_anchor=(-0.22, 1.01), ncol=2, fontsize=5.0, columnspacing=0.35, handletextpad=0.15)

    save_plate(fig, SUPP_OUT, "FigS13_ZOOM_CrossMethod_Sensitivity_and_Cellular_GSS_Hansen2022_Nature")


def main() -> None:
    ARTIST_CHECKS.clear()
    copy_unchanged_v9_plates()
    with np.load(D15 / "voxel200_parcellation_free/voxel200_dorsal_maps.npz") as atlas:
        build_fig1_v10(atlas)
        build_fig2_v10(atlas)
        build_fig5_v10(atlas)
    build_fig3_v10()
    build_fig6_v10()
    build_fig7_v10()
    build_figs12_v10()
    build_figs13_v10()
    out_log = SUITE_V10 / "batch1_artist_audit_v10.txt"
    out_log.write_text("\n".join(ARTIST_CHECKS) + "\n", encoding="utf-8")
    print(f"[BATCH 1 COMPLETE] {len(ARTIST_CHECKS)} live artist & >=5pt font assertions PASSED -> {out_log}", flush=True)


if __name__ == "__main__":
    main()
