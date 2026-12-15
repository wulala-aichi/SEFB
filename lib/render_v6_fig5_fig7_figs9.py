"""Render Final Pre-Submission v6 Plates (Nature Communications, 183-mm + Hansen 2022 'justine'):
  - Fig. 5: Mouse External Validation:
      5a: Allen 638850 (n=1 donor) & Awake 7T fMRI dorsal maps
      5b1: TRUE 3D Unilateral-Folded 1.5-mm Buffered 17-Block Holdout on Allen 638850 (all 5 ICs)
      5b2: N=1,000 Multi-Seed Awake SM (2L) & N=200 Awake DMN (3L) Topology-Matched Nulls
      5c & 5d: Non-Degenerate Local Pair Readouts (Pure Expr, Residual-Only Expr [95% CI],
               Coord, Fixed-w=0.125 Delta [95% CI] & TOST < +2 pp — ZERO degenerate [0, 0] CIs!)
      5e: Synchronized Strict LOMO-9 Dorsal Shift Maps
      5f1: Common-Reference Pairwise LPO-8 Shift-Zone Retest (n=10 awake mice)
      5f2: Zero-Leakage Outer-Fold LPO-8 Conditional Shifts (Population Atlas Expr vs Dist & PopProb)
  - Fig. 7: Human MSC Zero-Leakage Conditional Shifts (flagging underpowered SM Out 6/10*),
            Honest Common-Reference LPO-8 Retest (P=0.19 / P=0.11), Jorstad/Maynard/Wei,
            & Complete v6 Cross-Species Master Synthesis Table (both dAUC & Residual AUC + 12-q)
  - Fig. S9: 638850 5-IC 1.5-mm Buffered Holdout Atlas, Synchronized LOMO-9 10-Mouse Gallery,
             Awake Surrogate Diagnostics (SM 1k-null, DMN 1C vs 3L), Implanted Positive-Control
             MDE Curve (IC3 K=20 genes), & LOIO Boundary Distance Retest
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
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
from scipy.stats import wilcoxon
from skimage.measure import find_contours

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT / "cross_species_hansen2022_compact_v3"))
import render_hansen2022_compact_suite as h3  # noqa: E402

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
H_COBALT = "#3855A5"
H_CERULEAN = "#4387D1"
H_SKY = "#51B8FC"
H_TANGERINE = "#FC9B29"
H_VERMILION = "#EA4726"
H_CRIMSON = "#B51212"
CTRL = "#6B6B6B"
LIGHT_GRAY = "#A6A6A6"
MISSING_GRAY = "#E6E6E6"
REF_GRAY = "#B3B3B3"
DIV = h3.DIV
W_MM = 183.0

PUB = ROOT / "dmn_next_priority_analyses_outputs/P0_publication"
D15 = PUB / "15_route1_5ica_ish_and_sc_validation"
EXT_AN = ROOT / "mouse_external_validation/analysis"
H_AN = ROOT / "human_imaging_extension/analysis"
V5_AN = ROOT / "v5_major_revision_analyses"
V6_AN = ROOT / "v6_targeted_revision_analyses"

SUITE_DIR = Path(__file__).resolve().parent
MAIN_OUT = SUITE_DIR / "main_figures"
SUPP_OUT = SUITE_DIR / "supplementary_figures"
MAIN_OUT.mkdir(parents=True, exist_ok=True)
SUPP_OUT.mkdir(parents=True, exist_ok=True)


def fmt_p2(val: float, sym: str = "P", with_sym: bool = True) -> str:
    if not np.isfinite(val):
        return "NA"
    if val >= 0.995:
        s = "1.0"
    elif val >= 0.10:
        s = f"{val:.2f}"
    elif val >= 0.010:
        v_r = float(f"{val:.2g}")
        s = f"{v_r:.3f}" if v_r < 0.1 else f"{v_r:.2f}"
    elif val >= 0.0010:
        v_r = float(f"{val:.2g}")
        s = f"{v_r:.4f}" if v_r < 0.01 else f"{v_r:.3f}"
    elif val >= 0.0001:
        v_r = float(f"{val:.2g}")
        s = f"{v_r:.5f}" if v_r < 0.001 else f"{v_r:.4f}"
    else:
        exp = int(np.floor(np.log10(val)))
        mant = val / (10 ** exp)
        if with_sym:
            return rf"$\mathit{{{sym}}}$ = {mant:.1f} × $10^{{{exp}}}$"
        return rf"{mant:.1f} × $10^{{{exp}}}$"
    return rf"$\mathit{{{sym}}}$ = {s}" if with_sym else s


def mm_fig(h_mm: float) -> plt.Figure:
    return plt.figure(figsize=(W_MM / 25.4, h_mm / 25.4), facecolor="white")


def mm_ax(fig: plt.Figure, left: float, top: float, w: float, h: float, H_mm: float) -> plt.Axes:
    return fig.add_axes([left / W_MM, 1.0 - (top + h) / H_mm, w / W_MM, h / H_mm])


def p_let(fig: plt.Figure, left: float, top: float, letter: str, H_mm: float) -> None:
    fig.text(left / W_MM, 1.0 - top / H_mm, letter, ha="left", va="top", fontsize=8.0, fontweight="bold", color=BLACK)


def save_plate(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=600, facecolor="white")
    with Image.open(out_dir / f"{stem}.png") as im:
        im.convert("RGB").save(out_dir / f"{stem}.tif", dpi=(600, 600), compression="tiff_lzw")
    plt.close(fig)
    print(f"[SAVED] {out_dir / stem}.{{png,pdf,svg,tif}}")


def draw_dorsal_cont(ax: plt.Axes, field_200: np.ndarray, atlas, contour_100: np.ndarray, vlim: float = 1.8) -> None:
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
    bg[cortex] = mpl.colors.to_rgb(MISSING_GRAY)
    m = np.isfinite(field)
    bg[m] = DIV(Normalize(-vlim, vlim, clip=True)(field[m]))[:, :3]
    ax.imshow(bg[roi], interpolation="bilinear", origin="upper")
    cropped = cortex[roi]
    b_crop = contour_100[roi] & cropped
    for line in find_contours(cropped.astype(float), 0.5):
        ax.plot(line[:, 1], line[:, 0], color=CTRL, lw=0.45)
    for line in find_contours(gaussian_filter(b_crop.astype(float), 1.1), 0.45):
        ax.plot(line[:, 1], line[:, 0], color=BLACK, lw=0.65, dashes=[2.3, 1.5])
    ax.axis("off")


def draw_dorsal_shift_cat(ax: plt.Axes, cat_200: np.ndarray, grp_mask_200: np.ndarray, atlas) -> None:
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
    for line in find_contours(cropped.astype(float), 0.5):
        ax.plot(line[:, 1], line[:, 0], color=CTRL, lw=0.45)
    for line in find_contours(gaussian_filter(grp100[roi].astype(float), 1.0), 0.45):
        ax.plot(line[:, 1], line[:, 0], color=BLACK, lw=0.60, dashes=[2.2, 1.5])
    ax.axis("off")


def draw_mini_box(ax: plt.Axes, x: float, vals: np.ndarray, col: str, w: float = 0.22, mk: str = "o", show_pts: bool = True) -> float:
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    iqr = q3 - q1
    lo_w = float(np.min(vals[vals >= q1 - 1.5 * iqr]))
    hi_w = float(np.max(vals[vals <= q3 + 1.5 * iqr]))
    fc = mpl.colors.to_rgba(col, alpha=0.22)
    ax.add_patch(plt.Rectangle((x - w / 2, q1), w, max(q3 - q1, 1e-6), facecolor=fc, edgecolor=col, lw=0.6, zorder=2))
    ax.plot([x - w / 2, x + w / 2], [med, med], color=col, lw=1.1, solid_capstyle="butt", zorder=4)
    ax.plot([x, x], [lo_w, q1], color=col, lw=0.55, zorder=2)
    ax.plot([x, x], [q3, hi_w], color=col, lw=0.55, zorder=2)
    if show_pts:
        rng = np.random.default_rng(int(round((x + 10.0) * 1000)))
        jx = x + rng.uniform(-w * 0.25, w * 0.25, size=len(vals))
        ax.scatter(jx, vals, s=5.5, marker=mk, facecolor="#FFFFFF", edgecolor=col, lw=0.5, zorder=5)
    return float(med)


def f_d3(v: float) -> str:
    return "0.000" if abs(v) < 0.0005 else f"{v:+.3f}".replace("-", "−")


def fmt_fixw_ci(inc_pp: float, lo_pp: float, hi_pp: float) -> str:
    def f1(v):
        return "0.0" if abs(v) < 0.045 else f"{v:+.1f}".replace("-", "−")
    return f"{f1(inc_pp)} [{f1(lo_pp)}, {f1(hi_pp)}]"


# ---------------------------------------------------------------------------
# FIG. 5 (v6) — MOUSE EXTERNAL VALIDATION (ALLEN 638850 n=1 & AWAKE 7T rs-fMRI)
# ---------------------------------------------------------------------------
def build_fig5_v6(atlas, dcache, lomo9_cache) -> None:
    buf_df = pd.read_csv(V6_AN / "v6_allen638850_3d_folded_buffered_holdout.csv")
    buf15 = buf_df[buf_df["buffer_mm"] == 1.5].set_index("component")
    sm1k_sum = pd.read_csv(V6_AN / "v6_awake_sm_1000null_summary.csv").set_index("batch")
    sm1k_drw = pd.read_csv(V6_AN / "v6_awake_sm_1000null_draws.csv")
    dmn3_sum = pd.read_csv(V6_AN / "v6_awake_dmn_3lobe_200null_summary.csv").set_index("network")
    dmn3_drw = pd.read_csv(V6_AN / "v6_awake_dmn_3lobe_200null_draws.csv")
    loc_nd = pd.read_csv(V6_AN / "v6_local_pairs_nondegenerate_resid_and_tost.csv").set_index("task")
    cond_ps = pd.read_csv(V6_AN / "v6_zero_leakage_conditional_shifts_per_subject.csv")
    ret_ps = pd.read_csv(V6_AN / "v6_common_ref_lpo8_retest_per_subject.csv")
    ret_sum = pd.read_csv(V6_AN / "v6_common_ref_lpo8_retest_summary.csv")

    H_mm = 166.0
    fig = mm_fig(H_mm)

    # --- ROW 1 (y = 2..54 mm) ---
    p_let(fig, 2.5, 2.0, "a", H_mm)
    p_let(fig, 83.0, 2.0, "b", H_mm)

    awk_sm_100 = zoom(dcache["awake_sm_dorsal_mask"].astype(float), 2, order=1) > 0.45
    awk_dm_100 = zoom(dcache["awake_dm_dorsal_mask"].astype(float), 2, order=1) > 0.45

    maps_a = [
        (16.0, 6.0, dcache["a638_field_comp_1"], atlas["mask_comp_1"] > 0.15, "SomMot / IC1"),
        (43.5, 6.0, dcache["a638_field_comp_0"], atlas["mask_comp_0"] > 0.15, "DMN / IC0"),
        (16.0, 26.5, dcache["awake_sm_dorsal_z"], awk_sm_100, None),
        (43.5, 26.5, dcache["awake_dm_dorsal_z"], awk_dm_100, None),
    ]
    for x0, y0, fld, cnt100, ttl in maps_a:
        ax_m = mm_ax(fig, x0, y0, 24.5, 17.5, H_mm)
        draw_dorsal_cont(ax_m, fld, atlas, cnt100, vlim=1.8)
        if ttl:
            ax_m.set_title(ttl, fontsize=5.8, color=BLACK, pad=1.2)

    fig.text(14.3 / W_MM, 1.0 - 14.8 / H_mm, "Allen\n638850", ha="right", va="center", fontsize=5.8, color=BLACK)
    fig.text(14.3 / W_MM, 1.0 - 35.2 / H_mm, "Awake\n7T fMRI", ha="right", va="center", fontsize=5.8, color=BLACK)

    cax_a = mm_ax(fig, 70.5, 9.5, 1.8, 31.0, H_mm)
    cb_a = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-1.8, 1.8), cmap=DIV), cax=cax_a, ticks=[-1.8, 0.0, 1.8])
    cb_a.outline.set_linewidth(0.5)
    cb_a.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.5)
    cb_a.set_label(r"Score ($\mathit{z}$)", fontsize=5.8, labelpad=1.5, color=BLACK)

    # Panel b1: TRUE 3D Unilateral-Folded 1.5-mm Buffered 17-Block Holdout (Allen 638850, n=1 donor, all 5 ICs)
    ax_b1 = mm_ax(fig, 94.0, 9.5, 42.0, 36.5, H_mm)
    ics = ["IC1", "IC2", "IC3", "IC4", "IC0"]
    xb = np.arange(5)
    rhos = [float(buf15.loc[k, "rho_3d_folded_buffered"]) for k in ics]
    qs = [float(buf15.loc[k, "q_refit"]) for k in ics]
    p95s = [float(buf15.loc[k, "refit_null_p95"]) for k in ics]
    cols_b1 = [H_COBALT if k == "IC1" else (H_VERMILION if k == "IC2" else (H_CERULEAN if k == "IC0" else LIGHT_GRAY)) for k in ics]
    ax_b1.bar(xb, rhos, width=0.54, color=cols_b1, edgecolor=BLACK, lw=0.35, zorder=2)
    for i in range(5):
        ax_b1.hlines(p95s[i], i - 0.28, i + 0.28, color=BLACK, lw=1.1, zorder=4)
        yt = max(rhos[i], p95s[i]) + 0.025
        ax_b1.text(i, yt, fmt_p2(qs[i], "q", with_sym=False), ha="center", va="bottom", fontsize=5.0, color=BLACK)
    ax_b1.set(xticks=xb, xticklabels=["IC1", "IC2", "IC3", "IC4", "IC0\n(DMN)"], xlim=(-0.6, 4.6), ylim=(0.0, 1.05), yticks=[0.0, 0.4, 0.8],
              ylabel="3D 1.5-mm buf. holdout ρ")
    ax_b1.legend(handles=[Line2D([], [], color=BLACK, lw=1.1, label="Refit Moran P95")],
                 loc="lower left", bbox_to_anchor=(-0.05, 1.01), fontsize=5.2, handlelength=0.9)

    # Panel b2: N=1,000 Awake SM (2-Lobe) & N=200 Awake DMN (3-Lobe) Topology- & Geometry-Matched Nulls!
    ax_b2 = mm_ax(fig, 149.0, 9.5, 31.5, 36.5, H_mm)
    ax_b2.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    b2_items = [
        ("SM (2L,\n1k null)", sm1k_drw["null_auc"].to_numpy(), float(sm1k_sum.loc["combined_1000", "obs_auc"]),
         float(sm1k_sum.loc["combined_1000", "null_p95"]), float(sm1k_sum.loc["combined_1000", "p_one"]),
         2727, int(round(sm1k_drw["surr_faces"].median())), H_COBALT),
        ("DMN (3L,\n200 null)", dmn3_drw["null_auc"].to_numpy(), float(dmn3_sum.loc["Awake_DMN_3Lobe_v6", "obs_awake_ish_refit_auc"]),
         float(dmn3_sum.loc["Awake_DMN_3Lobe_v6", "null_p95_auc"]), float(dmn3_sum.loc["Awake_DMN_3Lobe_v6", "p_geom_null_one"]),
         3477, int(round(dmn3_drw["surr_faces"].median())), CTRL),
    ]
    for idx_n, (xlbl, null_aucs, auc_obs, p95_v, pg, f_obs, f_med, col_n) in enumerate(b2_items):
        draw_mini_box(ax_b2, idx_n, null_aucs, LIGHT_GRAY, w=0.38, mk=".", show_pts=False)
        ax_b2.hlines(p95_v, idx_n - 0.24, idx_n + 0.24, color=BLACK, lw=1.1, zorder=4)
        ax_b2.scatter(idx_n, auc_obs, s=22, marker="D", facecolor=col_n if pg < 0.05 else "#FFFFFF", edgecolor=col_n, lw=0.9, zorder=6)
        yt = max(auc_obs, float(np.max(null_aucs)), p95_v) + 0.022
        ax_b2.text(idx_n, min(yt, 0.96), fmt_p2(pg, "P"), ha="center", va="bottom", fontsize=5.0, color=BLACK)
        ax_b2.text(idx_n, 0.512, f"{f_obs}/{f_med}\nfaces", ha="center", va="bottom", fontsize=4.4, color=CTRL)
    ax_b2.set(xticks=[0, 1], xticklabels=[x[0] for x in b2_items], xlim=(-0.55, 1.55), ylim=(0.48, 1.02), yticks=[0.5, 0.75, 1.0],
              ylabel="Awake ISH refit AUC")
    ax_b2.legend(
        handles=[
            Line2D([], [], marker="D", mfc=H_COBALT, mec=H_COBALT, ms=3.4, lw=0, label="Obs."),
            Patch(facecolor=mpl.colors.to_rgba(LIGHT_GRAY, 0.35), edgecolor=LIGHT_GRAY, lw=0.6, label="Matched null"),
        ],
        loc="lower left", bbox_to_anchor=(-0.10, 1.01), ncol=2, fontsize=4.9, columnspacing=0.35, handletextpad=0.2, handlelength=0.8,
    )

    # --- ROW 2 (y = 58..103 mm): NON-DEGENERATE Local Pair Readouts (Resid-Only + Fixed-w=0.125 CI!) ---
    p_let(fig, 2.5, 57.0, "c", H_mm)
    p_let(fig, 94.0, 57.0, "d", H_mm)

    ax_c = mm_ax(fig, 13.5, 63.0, 50.0, 32.5, H_mm)
    ax_c.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    for i, k in enumerate(ics):
        yv = 4 - i
        r = loc_nd.loc[f"638850_{k}"]
        # Pure molecular (shifted +0.16)
        cm = H_COBALT if r["p_mol_vs_half"] < 0.05 else CTRL
        ax_c.plot([r["mol_ci_lo"], r["mol_ci_hi"]], [yv + 0.14, yv + 0.14], color=cm, lw=0.65, zorder=2)
        ax_c.scatter(r["molecular"], yv + 0.14, s=10.5, marker="o", facecolor=cm if r["p_mol_vs_half"] < 0.05 else "#FFFFFF", edgecolor=cm, lw=0.7, zorder=4)
        # Residual-only expression AFTER removing coordinates (shifted -0.14, NON-DEGENERATE!)
        cr = H_VERMILION if r["q_resid_vs_half"] < 0.05 else H_TANGERINE
        ax_c.plot([r["resid_ci_lo"], r["resid_ci_hi"]], [yv - 0.14, yv - 0.14], color=cr, lw=0.65, zorder=2)
        ax_c.scatter(r["resid_only_acc"], yv - 0.14, s=10.5, marker="s", facecolor=cr if r["q_resid_vs_half"] < 0.05 else "#FFFFFF", edgecolor=cr, lw=0.7, zorder=4)
        # Coordinate baseline
        ax_c.scatter(r["geometry"], yv, s=10.0, marker="v", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.7, zorder=3)
        # Right column: NON-DEGENERATE Fixed-w=0.125 Delta [95% CI] pp!
        ax_c.text(1.02, yv, fmt_fixw_ci(r["fixed_w_inc_pp"], r["fixed_w_ci_lo_pp"], r["fixed_w_ci_hi_pp"]),
                  transform=ax_c.get_yaxis_transform(), va="center", fontsize=4.6, color=BLACK)
    ax_c.text(1.02, 1.02, "w=0.125 Δ pp", transform=ax_c.transAxes, va="bottom", ha="left", fontsize=4.6, fontweight="bold", color=BLACK)
    ax_c.set(yticks=np.arange(4, -1, -1), yticklabels=ics, ylim=(-0.55, 4.55), xlim=(0.42, 1.01), xticks=[0.4, 0.6, 0.8, 1.0],
             xlabel=r"638850 pair acc. (4/5 TOST<+2 pp)")
    ax_c.legend(
        handles=[
            Line2D([], [], color=H_COBALT, marker="o", ms=3.0, lw=0.65, label="Expr."),
            Line2D([], [], color=H_TANGERINE, marker="s", mfc="#FFFFFF", ms=3.0, lw=0.65, label="Resid."),
            Line2D([], [], marker="v", mfc="#FFFFFF", mec=CTRL, ms=3.0, lw=0, label="Coord."),
        ],
        loc="lower left", bbox_to_anchor=(-0.05, 1.01), ncol=3, fontsize=5.1, columnspacing=0.5, handletextpad=0.2,
    )

    ax_d = mm_ax(fig, 111.0, 63.0, 44.0, 32.5, H_mm)
    ax_d.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    v2_order = [
        ("638850_Awake_SomMot", "638850\nAwk SM", H_COBALT),
        ("ISH_Awake_SomMot", "Allen ISH\nAwk SM", H_VERMILION),
        ("638850_Awake_DMN", "638850\nAwk DMN", H_COBALT),
        ("ISH_Awake_DMN", "Allen ISH\nAwk DMN", H_VERMILION),
    ]
    for i, (tk, _, col) in enumerate(v2_order):
        yv = 3 - i
        r = loc_nd.loc[tk]
        ax_d.plot([r["mol_ci_lo"], r["mol_ci_hi"]], [yv + 0.14, yv + 0.14], color=col, lw=0.65, zorder=2)
        ax_d.scatter(r["molecular"], yv + 0.14, s=10.5, marker="o", facecolor=col, edgecolor=col, lw=0.7, zorder=4)
        cr = H_VERMILION if r["q_resid_vs_half"] < 0.05 else H_TANGERINE
        ax_d.plot([r["resid_ci_lo"], r["resid_ci_hi"]], [yv - 0.14, yv - 0.14], color=cr, lw=0.65, zorder=2)
        ax_d.scatter(r["resid_only_acc"], yv - 0.14, s=10.5, marker="s", facecolor=cr if r["q_resid_vs_half"] < 0.05 else "#FFFFFF", edgecolor=cr, lw=0.7, zorder=4)
        ax_d.scatter(r["geometry"], yv, s=10.0, marker="v", facecolor="#FFFFFF", edgecolor=CTRL, lw=0.7, zorder=3)
        ax_d.text(1.02, yv, fmt_fixw_ci(r["fixed_w_inc_pp"], r["fixed_w_ci_lo_pp"], r["fixed_w_ci_hi_pp"]),
                  transform=ax_d.get_yaxis_transform(), va="center", fontsize=4.6, color=BLACK)
    ax_d.text(1.02, 1.02, "w=0.125 Δ pp", transform=ax_d.transAxes, va="bottom", ha="left", fontsize=4.6, fontweight="bold", color=BLACK)
    ax_d.set(yticks=[3, 2, 1, 0], yticklabels=[x[1] for x in v2_order], ylim=(-0.55, 3.55), xlim=(0.44, 1.01), xticks=[0.5, 0.75, 1.0],
             xlabel=r"Awake pair acc. (4/4 TOST<+2 pp)")

    # --- ROW 3 (y = 109..162 mm): SYNCHRONIZED LOMO-9 Maps + Common-Ref LPO-8 Retest + Zero-Leakage Shifts ---
    p_let(fig, 2.5, 108.5, "e", H_mm)
    p_let(fig, 73.5, 108.5, "f", H_mm)

    rep_a, rep_b = "sub-01", "sub-07"
    shift_cards = [
        (14.5, 112.5, lomo9_cache[f"lomo9_indiv_sm_{rep_a}"], lomo9_cache[f"lomo9_grp_sm_{rep_a}"], rep_a),
        (41.5, 112.5, lomo9_cache[f"lomo9_indiv_sm_{rep_b}"], lomo9_cache[f"lomo9_grp_sm_{rep_b}"], rep_b),
        (14.5, 133.0, lomo9_cache[f"lomo9_indiv_dm_{rep_a}"], lomo9_cache[f"lomo9_grp_dm_{rep_a}"], None),
        (41.5, 133.0, lomo9_cache[f"lomo9_indiv_dm_{rep_b}"], lomo9_cache[f"lomo9_grp_dm_{rep_b}"], None),
    ]
    for x0, y0, cmap2d, gmask2d, ttl in shift_cards:
        ax_s = mm_ax(fig, x0, y0, 24.0, 17.5, H_mm)
        draw_dorsal_shift_cat(ax_s, cmap2d, gmask2d, atlas)
        if ttl:
            ax_s.set_title(ttl, fontsize=5.7, color=BLACK, pad=1.2)
    fig.text(13.0 / W_MM, 1.0 - 121.2 / H_mm, "Awake\nSM", ha="right", va="center", fontsize=5.7, color=BLACK)
    fig.text(13.0 / W_MM, 1.0 - 141.8 / H_mm, "Awake\nDMN", ha="right", va="center", fontsize=5.7, color=BLACK)

    leg_e = mm_ax(fig, 4.0, 153.5, 65.0, 4.5, H_mm)
    leg_e.axis("off")
    leg_e.legend(
        handles=[
            Patch(facecolor=H_COBALT, label="Concordant"),
            Patch(facecolor=H_VERMILION, label="Indiv. add."),
            Patch(facecolor=H_TANGERINE, label="LOMO grp.-only"),
        ],
        loc="center", ncol=3, fontsize=5.1, handlelength=0.8, columnspacing=0.45, handletextpad=0.2,
    )

    # Panel f1: Exact Common-Reference Pairwise LPO-8 Retest
    ax_f1 = mm_ax(fig, 83.5, 115.0, 34.0, 39.0, H_mm)
    ax_f1.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    rm_sm = ret_ps[(ret_ps["species"] == "Mouse_Awake_RABIES") & (ret_ps["network"] == "Awake_SomMot")]
    rm_dm = ret_ps[(ret_ps["species"] == "Mouse_Awake_RABIES") & (ret_ps["network"] == "Awake_DMN")]
    rs_sm = ret_sum[(ret_sum["species"] == "Mouse_Awake_RABIES") & (ret_sum["network"] == "Awake_SomMot")].iloc[0]
    rs_dm = ret_sum[(ret_sum["species"] == "Mouse_Awake_RABIES") & (ret_sum["network"] == "Awake_DMN")].iloc[0]

    for xp, arr, col, mk, pv in [
        (0.0, rm_sm["add_dice_delta_commonref"].to_numpy(), H_COBALT, "o", rs_sm["p_add_dice_commonref"]),
        (0.45, rm_sm["drop_dice_delta_commonref"].to_numpy(), H_CERULEAN, "o", rs_sm["p_drop_dice_commonref"]),
        (1.25, rm_dm["add_dice_delta_commonref"].to_numpy(), CTRL, "s", rs_dm["p_add_dice_commonref"]),
        (1.70, rm_dm["drop_dice_delta_commonref"].to_numpy(), LIGHT_GRAY, "s", rs_dm["p_drop_dice_commonref"]),
    ]:
        draw_mini_box(ax_f1, xp, arr, col, w=0.30, mk=mk, show_pts=True)
        ax_f1.text(xp, float(np.max(arr)) + 0.015, fmt_p2(float(pv), "P", with_sym=False), ha="center", va="bottom", fontsize=4.6, color=BLACK)
    ax_f1.set(
        xticks=[0.0, 0.45, 1.25, 1.70], xticklabels=["SM\nAdd", "SM\nDrop", "DMN\nAdd", "DMN\nDrop"],
        xlim=(-0.40, 2.10), ylim=(-0.08, 0.28), yticks=[0.0, 0.1, 0.2],
        ylabel=r"Common-ref ΔDice ($\mathit{n}$=10)",
    )
    ax_f1.text(0.50, 1.02, r"LPO-8 within − between ($\mathit{P}$)", transform=ax_f1.transAxes, ha="center", va="bottom", fontsize=4.8, color=BLACK)

    # Panel f2: Zero-Leakage Outer-Fold LPO-8 Conditional Shifts (Population Atlas Expr vs Dist & PopProb)
    ax_f2 = mm_ax(fig, 129.0, 115.0, 52.0, 39.0, H_mm)
    ax_f2.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    cm_zh = cond_ps[(cond_ps["species"] == "Mouse_Awake_RABIES") & (cond_ps["atlas"] == "Zhuang_ABCA") & (cond_ps["valid"])]
    groups_f2 = [
        ("Awake_SomMot", "Outside_Group_Add_vs_StayOut", "SM\nOut"),
        ("Awake_SomMot", "Inside_Group_Retain_vs_Drop", "SM\nIn"),
        ("Awake_DMN", "Outside_Group_Add_vs_StayOut", "DMN\nOut"),
        ("Awake_DMN", "Inside_Group_Retain_vs_Drop", "DMN\nIn"),
    ]
    for gi, (nk, st, _) in enumerate(groups_f2):
        sub = cm_zh[(cm_zh["network"] == nk) & (cm_zh["stratum"] == st)]
        draw_mini_box(ax_f2, gi - 0.26, sub["auc_expr"].to_numpy(), H_COBALT, w=0.16, mk="o", show_pts=False)
        draw_mini_box(ax_f2, gi - 0.08, sub["auc_dist"].to_numpy(), CTRL, w=0.16, mk="v", show_pts=False)
        draw_mini_box(ax_f2, gi + 0.10, sub["auc_loio_dist_prob"].to_numpy(), H_TANGERINE, w=0.16, mk="s", show_pts=False)
        draw_mini_box(ax_f2, gi + 0.28, sub["auc_loio_dist_prob_expr"].to_numpy(), H_VERMILION, w=0.16, mk="D", show_pts=False)
        da = float(sub["delta_auc_dist_prob_plus_expr"].median())
        top_g = float(max(sub["auc_loio_dist_prob"].max(), sub["auc_loio_dist_prob_expr"].max(), sub["auc_expr"].max()))
        ax_f2.text(gi + 0.19, top_g + 0.02, f_d3(da), ha="center", va="bottom", fontsize=4.6, color=BLACK)
    ax_f2.set(
        xticks=[0, 1, 2, 3], xticklabels=[g_[2] for g_ in groups_f2],
        xlim=(-0.55, 3.55), ylim=(0.40, 0.98), yticks=[0.5, 0.7, 0.9],
        ylabel=r"Conditional AUC ($\mathit{n}$=10)",
    )
    ax_f2.legend(
        handles=[
            Patch(facecolor=mpl.colors.to_rgba(H_COBALT, 0.25), edgecolor=H_COBALT, lw=0.6, label="Atlas"),
            Patch(facecolor=mpl.colors.to_rgba(CTRL, 0.25), edgecolor=CTRL, lw=0.6, label="Dist"),
            Patch(facecolor=mpl.colors.to_rgba(H_TANGERINE, 0.25), edgecolor=H_TANGERINE, lw=0.6, label="D+Prob"),
            Patch(facecolor=mpl.colors.to_rgba(H_VERMILION, 0.25), edgecolor=H_VERMILION, lw=0.6, label="+Atlas"),
        ],
        loc="lower left", bbox_to_anchor=(-0.06, 1.01), ncol=4, fontsize=4.7, columnspacing=0.32, handletextpad=0.18, handlelength=0.72,
    )

    save_plate(fig, MAIN_OUT, "Fig5_Mouse_External_MERFISH_and_Awake_fMRI_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# FIG. 7 (v6) — HUMAN MSC ZERO-LEAKAGE SHIFTS, COMMON-REF RETEST & COMPLETE MASTER TABLE
# ---------------------------------------------------------------------------
def build_fig7_v6() -> None:
    cond_ps = pd.read_csv(V6_AN / "v6_zero_leakage_conditional_shifts_per_subject.csv")
    df12 = pd.read_csv(V6_AN / "v6_12stratum_zero_leakage_complete_fdr_audit.csv")
    ret_ps = pd.read_csv(V6_AN / "v6_common_ref_lpo8_retest_per_subject.csv")
    ret_sum = pd.read_csv(V6_AN / "v6_common_ref_lpo8_retest_summary.csv")
    buf15 = pd.read_csv(V6_AN / "v6_allen638850_3d_folded_buffered_holdout.csv")
    buf15 = buf15[buf15["buffer_mm"] == 1.5].set_index("component")
    sm1k_sum = pd.read_csv(V6_AN / "v6_awake_sm_1000null_summary.csv").set_index("batch")
    dmn3_sum = pd.read_csv(V6_AN / "v6_awake_dmn_3lobe_200null_summary.csv").set_index("network")
    loc_nd = pd.read_csv(V6_AN / "v6_local_pairs_nondegenerate_resid_and_tost.csv").set_index("task")

    fslr = h3.prepare_fslr32k_data()
    msc = pd.read_csv(H_AN / "h4_msc_individual_and_retest_audit.csv")
    jor = pd.read_csv(H_AN / "h5_jorstad2023_s1_m1_subclass_validation.csv")
    wei = pd.read_csv(H_AN / "h5_wei2025_s1_l4_l6b_enrichment.csv")
    may = pd.read_csv(H_AN / "h5_maynard2021_dlpfc_visium_laminar_audit.csv")

    sulc, medial, yeo7 = fslr["sulc"], fslr["medial"], fslr["yeo7_32k"]
    yeo_sm, yeo_dmn, ahba_32k = yeo7 == 2, yeo7 == 7, fslr["ahba_32k"]
    base_rgb = h3.build_sulc_gray(sulc, medial)

    def render_indiv(ind_m, yeo_m, wsize=(1400, 640)):
        rgb = base_rgb.copy()
        rgb[ind_m & yeo_m & (~medial)] = 0.20 * base_rgb[ind_m & yeo_m & (~medial)] + 0.80 * h3.hex_to_rgb(H_COBALT)
        rgb[ind_m & (~yeo_m) & (~medial)] = 0.14 * base_rgb[ind_m & (~yeo_m) & (~medial)] + 0.86 * h3.hex_to_rgb(H_VERMILION)
        rgb[(~ind_m) & yeo_m & (~medial)] = 0.18 * base_rgb[(~ind_m) & yeo_m & (~medial)] + 0.82 * h3.hex_to_rgb(H_TANGERINE)
        return h3.render_nnt_lh(rgb, template="fslr32k", surf="inflated", contours=[(yeo_m, BLACK, 2.6)], window_size=wsize)

    sm03_lat, _ = render_indiv(fslr["msc_sm_32k"]["MSC03"], yeo_sm)
    sm09_lat, _ = render_indiv(fslr["msc_sm_32k"]["MSC09"], yeo_sm)
    dm03_lat, _ = render_indiv(fslr["msc_dmn_32k"]["MSC03"], yeo_dmn)
    _, dm09_med = render_indiv(fslr["msc_dmn_32k"]["MSC09"], yeo_dmn)

    ind_sm03 = fslr["msc_sm_32k"]["MSC03"]
    disc_mask = ind_sm03[ahba_32k] != yeo_sm[ahba_32k]
    disc_vtx = ahba_32k[disc_mask]
    disc_rgb = DIV(Normalize(vmin=-2.0, vmax=2.0)(fslr["frozen_scores"]["SomMot"][disc_mask]))[:, :3]
    rgb_disc = base_rgb.copy()
    rgb_disc[ind_sm03 & (~yeo_sm) & (~medial)] = 0.55 * base_rgb[ind_sm03 & (~yeo_sm) & (~medial)] + 0.45 * h3.hex_to_rgb(H_VERMILION)
    rgb_disc[(~ind_sm03) & yeo_sm & (~medial)] = 0.55 * base_rgb[(~ind_sm03) & yeo_sm & (~medial)] + 0.45 * h3.hex_to_rgb(H_TANGERINE)
    b_disc_lat, _ = h3.render_nnt_lh(
        rgb_disc, template="fslr32k", surf="inflated", contours=[(yeo_sm, BLACK, 2.6)],
        sample_vtx=disc_vtx, sample_rgb=disc_rgb, sphere_radius=2.3, window_size=(1450, 660),
    )

    H_mm = 172.0
    fig = mm_fig(H_mm)

    # Panel a
    p_let(fig, 2.0, 2.0, "a", H_mm)
    for x0, y0, im, lbl in [
        (4.0, 4.5, sm03_lat, "MSC03 SM (lat)"),
        (58.0, 4.5, sm09_lat, "MSC09 SM (lat)"),
        (4.0, 29.0, dm03_lat, "MSC03 DMN (lat)"),
        (58.0, 29.0, dm09_med, "MSC09 DMN (med)"),
    ]:
        ax = mm_ax(fig, x0, y0, 51.0, 21.5, H_mm)
        h3.show_img(ax, im)
        ax.text(0.0, 1.04, lbl, transform=ax.transAxes, fontsize=5.8, va="bottom", color=BLACK)
    leg_a = mm_ax(fig, 4.0, 52.0, 105.0, 4.0, H_mm)
    leg_a.axis("off")
    leg_a.legend(
        handles=[
            Patch(facecolor=H_COBALT, label="Concordant"),
            Patch(facecolor=H_VERMILION, label="Individual addition"),
            Patch(facecolor=H_TANGERINE, label="Group-only"),
        ],
        loc="center", ncol=3, fontsize=5.8, handlelength=0.9, columnspacing=1.0, handletextpad=0.3,
    )

    # Panel b: Zero-Leakage Outer-Fold Conditional Shifts (flagging underpowered SM Out 6/10*)
    p_let(fig, 112.5, 2.0, "b", H_mm)
    ax_bm = mm_ax(fig, 120.5, 3.0, 58.0, 19.0, H_mm)
    h3.show_img(ax_bm, b_disc_lat)

    ax_b = mm_ax(fig, 124.5, 27.5, 56.5, 28.5, H_mm)
    ax_b.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    ch = cond_ps[(cond_ps["species"] == "Human_MSC") & (cond_ps["valid"])]
    groups_b = [
        ("SomMot", "Outside_Group_Add_vs_StayOut", "SM Out\n(6/10*)"),
        ("SomMot", "Inside_Group_Retain_vs_Drop", "SM In\n(10/10)"),
        ("Default", "Outside_Group_Add_vs_StayOut", "DMN Out\n(10/10)"),
        ("Default", "Inside_Group_Retain_vs_Drop", "DMN In\n(10/10)"),
    ]
    for gi, (nk, st, _) in enumerate(groups_b):
        sub = ch[(ch["network"] == nk) & (ch["stratum"] == st)]
        draw_mini_box(ax_b, gi - 0.26, sub["auc_expr"].to_numpy(), H_COBALT, w=0.16, mk="o", show_pts=False)
        draw_mini_box(ax_b, gi - 0.08, sub["auc_dist"].to_numpy(), CTRL, w=0.16, mk="v", show_pts=False)
        draw_mini_box(ax_b, gi + 0.10, sub["auc_loio_dist_prob"].to_numpy(), H_TANGERINE, w=0.16, mk="s", show_pts=False)
        draw_mini_box(ax_b, gi + 0.28, sub["auc_loio_dist_prob_expr"].to_numpy(), H_VERMILION, w=0.16, mk="D", show_pts=False)
        da = float(sub["delta_auc_dist_prob_plus_expr"].median())
        top_g = float(max(sub["auc_loio_dist_prob"].max(), sub["auc_loio_dist_prob_expr"].max(), sub["auc_dist"].max()))
        ax_b.text(gi + 0.19, min(top_g + 0.015, 0.99), f_d3(da), ha="center", va="bottom", fontsize=4.5, color=BLACK)
    ax_b.set(xticks=[0, 1, 2, 3], xticklabels=[g_[2] for g_ in groups_b], xlim=(-0.55, 3.55), ylim=(0.45, 1.06), yticks=[0.5, 0.75, 1.0],
             ylabel="Conditional AUC")
    ax_b.tick_params(axis="x", labelsize=5.2)
    ax_b.legend(
        handles=[
            Patch(facecolor=mpl.colors.to_rgba(H_COBALT, 0.25), edgecolor=H_COBALT, lw=0.6, label="Atlas"),
            Patch(facecolor=mpl.colors.to_rgba(CTRL, 0.25), edgecolor=CTRL, lw=0.6, label="Dist"),
            Patch(facecolor=mpl.colors.to_rgba(H_TANGERINE, 0.25), edgecolor=H_TANGERINE, lw=0.6, label="D+Prob"),
            Patch(facecolor=mpl.colors.to_rgba(H_VERMILION, 0.25), edgecolor=H_VERMILION, lw=0.6, label="+Atlas"),
        ],
        loc="lower left", bbox_to_anchor=(-0.06, 1.01), ncol=4, fontsize=4.7, columnspacing=0.32, handletextpad=0.18, handlelength=0.72,
    )

    # Panel c: Indiv vs Yeo Dice + Exact Common-Reference LPO-8 Retest
    p_let(fig, 2.0, 62.5, "c", H_mm)
    sm = msc[msc["network"] == "SomMot"]
    dm = msc[msc["network"] == "Default"]
    ax_c1 = mm_ax(fig, 12.5, 66.5, 29.0, 34.0, H_mm)
    h3.draw_spec_boxplot(ax_c1, 0, sm["dice_vs_yeo_group"].to_numpy(), H_COBALT, width=0.54, marker="o")
    h3.draw_spec_boxplot(ax_c1, 1, dm["dice_vs_yeo_group"].to_numpy(), CTRL, width=0.54, marker="s")
    p_dice = float(wilcoxon(sm["dice_vs_yeo_group"].to_numpy(), dm["dice_vs_yeo_group"].to_numpy()).pvalue)
    h3.draw_sig_bracket(ax_c1, 0, 1, 0.798, 0.012, fmt_p2(p_dice, "P"))
    ax_c1.set(xticks=[0, 1], xticklabels=["SM", "DMN"], xlim=(-0.55, 1.55), ylim=(0.50, 0.855),
              ylabel=r"Indiv. vs Yeo Dice ($\mathit{n}$=10)")

    ax_c2 = mm_ax(fig, 52.5, 66.5, 36.5, 34.0, H_mm)
    ax_c2.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    rh_sm = ret_ps[(ret_ps["species"] == "Human_MSC") & (ret_ps["network"] == "SomMot")]
    rh_dm = ret_ps[(ret_ps["species"] == "Human_MSC") & (ret_ps["network"] == "Default")]
    rs_hsm = ret_sum[(ret_sum["species"] == "Human_MSC") & (ret_sum["network"] == "SomMot")].iloc[0]
    rs_hdm = ret_sum[(ret_sum["species"] == "Human_MSC") & (ret_sum["network"] == "Default")].iloc[0]
    for xp, arr, col, mk, pv in [
        (0.0, rh_sm["add_dice_delta_commonref"].to_numpy(), H_COBALT, "o", rs_hsm["p_add_dice_commonref"]),
        (0.45, rh_sm["drop_dice_delta_commonref"].to_numpy(), H_CERULEAN, "o", rs_hsm["p_drop_dice_commonref"]),
        (1.25, rh_dm["add_dice_delta_commonref"].to_numpy(), CTRL, "s", rs_hdm["p_add_dice_commonref"]),
        (1.70, rh_dm["drop_dice_delta_commonref"].to_numpy(), LIGHT_GRAY, "s", rs_hdm["p_drop_dice_commonref"]),
    ]:
        draw_mini_box(ax_c2, xp, arr, col, w=0.30, mk=mk, show_pts=True)
        ax_c2.text(xp, float(np.max(arr)) + 0.025, fmt_p2(float(pv), "P", with_sym=False), ha="center", va="bottom", fontsize=4.6, color=BLACK)
    ax_c2.set(
        xticks=[0.0, 0.45, 1.25, 1.70], xticklabels=["SM\nAdd", "SM\nDrop", "DMN\nAdd", "DMN\nDrop"],
        xlim=(-0.40, 2.10), ylim=(-0.12, 0.62), yticks=[0.0, 0.2, 0.4, 0.6],
        ylabel="Common-ref ΔDice",
    )
    ax_c2.text(0.50, 1.02, r"LPO-8 ses 1 vs 2 within − between ($\mathit{P}$)", transform=ax_c2.transAxes, ha="center", va="bottom", fontsize=4.6, color=BLACK)

    # Panel d
    p_let(fig, 93.0, 62.5, "d", H_mm)
    ax_d = mm_ax(fig, 109.5, 66.5, 71.0, 34.0, H_mm)
    j_top = jor.head(10).iloc[::-1].reset_index(drop=True)
    yd = np.arange(len(j_top))
    j_cols = [H_COBALT if c == "it_types" else (H_VERMILION if c == "deep_exc" else LIGHT_GRAY) for c in j_top["cell_class"]]
    ax_d.barh(yd, j_top["spearman_vs_ahba_s1_minus_m1"], height=0.60, color=j_cols, edgecolor=BLACK, lw=0.3, zorder=2)
    for idx_r, r in j_top.iterrows():
        ax_d.text(r["spearman_vs_ahba_s1_minus_m1"] + 0.008, idx_r, f"{r['spearman_vs_ahba_s1_minus_m1']:.2f} ({int(round(r['top100_sign_agreement']*100))}%)", va="center", fontsize=5.3, color=BLACK)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(j_top["subclass"], fontsize=5.7)
    ax_d.set_xlim(0.0, 0.42)
    ax_d.set_xlabel("Jorstad vs AHBA S1−M1 ρ (top-100 %)")
    ax_d.legend(
        handles=[
            Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.3, label="IT exc."),
            Patch(facecolor=H_VERMILION, edgecolor=BLACK, lw=0.3, label="Deep exc."),
            Patch(facecolor=LIGHT_GRAY, edgecolor=BLACK, lw=0.3, label="Glia / Inh."),
        ],
        loc="lower right", fontsize=5.3, handlelength=0.9, labelspacing=0.2,
    )

    # Panel e
    p_let(fig, 2.0, 111.5, "e", H_mm)
    ax_e = mm_ax(fig, 12.5, 115.5, 53.5, 45.0, H_mm)
    m_sm = may[may["score"] == "SomMot_score"]
    m_dm = may[may["score"] == "Default_score"]
    h3.draw_spec_boxplot(ax_e, 0, m_dm["eta2_all_layers_plus_wm"].to_numpy() * 100, CTRL, width=0.54, marker="s")
    h3.draw_spec_boxplot(ax_e, 1, m_dm["eta2_cortical_layers_only"].to_numpy() * 100, LIGHT_GRAY, width=0.54, marker="s")
    h3.draw_spec_boxplot(ax_e, 2, m_sm["eta2_all_layers_plus_wm"].to_numpy() * 100, H_COBALT, width=0.54, marker="o")
    h3.draw_spec_boxplot(ax_e, 3, m_sm["eta2_cortical_layers_only"].to_numpy() * 100, H_CERULEAN, width=0.54, marker="o")
    ax_e.set_xticks([0, 1, 2, 3])
    ax_e.set_xticklabels(["DMN\nall+WM", "DMN\ncortex", "SM\nall+WM", "SM\ncortex"], fontsize=5.6)
    ax_e.set_xlim(-0.55, 3.55)
    ax_e.set_ylim(0.0, 2.45)
    ax_e.set_ylabel(r"DLPFC Visium $\eta^2$ (%) ($\mathit{n}$ = 12)")
    v1_l4 = wei[(wei["wei_layer"] == "L4") & (wei["wei_domain_group"] == "V1_only") & (wei["score_tested"] == "AHBA_S1_minus_M1")].iloc[0]
    ax_e.text(0.02, 0.98, f"Wei L4 V1 ($\\mathit{{n}}$ = {int(v1_l4['n_markers_in_ahba'])}): AUC = {v1_l4['enrichment_auc']:.2f}, {fmt_p2(v1_l4['p_mwu_two'], 'P')}",
              transform=ax_e.transAxes, va="top", ha="left", fontsize=5.1, color=BLACK)

    # Panel f: Complete v6 Cross-Species Master Synthesis Table (BOTH dAUC & Residual AUC + 12-q + TOST + 1k-null!)
    p_let(fig, 69.5, 111.5, "f", H_mm)
    ax_f = mm_ax(fig, 72.0, 115.5, 109.0, 49.0, H_mm)
    ax_f.axis("off")

    def get12(sp, atl, net, st):
        return df12[(df12["species"] == sp) & (df12["atlas"] == atl) & (df12["network"] == net) & (df12["stratum"] == st)].iloc[0]

    m_sm_o = get12("Mouse_Awake_RABIES", "Zhuang_ABCA", "Awake_SomMot", "Outside_Group_Add_vs_StayOut")
    m_sm_i = get12("Mouse_Awake_RABIES", "Zhuang_ABCA", "Awake_SomMot", "Inside_Group_Retain_vs_Drop")
    m_dm_o = get12("Mouse_Awake_RABIES", "Zhuang_ABCA", "Awake_DMN", "Outside_Group_Add_vs_StayOut")
    m_dm_i = get12("Mouse_Awake_RABIES", "Zhuang_ABCA", "Awake_DMN", "Inside_Group_Retain_vs_Drop")
    h_sm_o = get12("Human_MSC", "AHBA_LODO", "SomMot", "Outside_Group_Add_vs_StayOut")
    h_sm_i = get12("Human_MSC", "AHBA_LODO", "SomMot", "Inside_Group_Retain_vs_Drop")
    h_dm_o = get12("Human_MSC", "AHBA_LODO", "Default", "Outside_Group_Add_vs_StayOut")
    h_dm_i = get12("Human_MSC", "AHBA_LODO", "Default", "Inside_Group_Retain_vs_Drop")

    p_sm_1k = fmt_p2(float(sm1k_sum.loc["combined_1000", "p_one"]), "P", False)
    p_dmn_3l = fmt_p2(float(dmn3_sum.loc["Awake_DMN_3Lobe_v6", "p_geom_null_one"]), "P", False)

    r_ic1 = loc_nd.loc["638850_IC1"]
    r_ic0 = loc_nd.loc["638850_IC0"]

    table_data = [
        ["Endpoint (median)", "Mouse SM (IC1)", "Mouse DMN (IC0)", "Human SM", "Human DMN"],
        ["Macro AUC (Awk)", "0.853 (0.835)", "0.819 (0.626)", "0.963", "0.752"],
        [r"Geom-null $\mathit{P}$ (Awk)", f"0.0050 ({p_sm_1k})", f"0.44 ({p_dmn_3l})", "0.0050", "0.21"],
        ["3D buf./Indep. ρ", f"{buf15.loc['IC1','rho_3d_folded_buffered']:.2f} ({fmt_p2(buf15.loc['IC1','q_refit'],'q')})",
         f"{buf15.loc['IC0','rho_3d_folded_buffered']:.2f} ({fmt_p2(buf15.loc['IC0','q_refit'],'q')})",
         r"0.75 ($\mathit{q}$ = 0.028)", r"−0.28 ($\mathit{q}$ = 0.41)"],
        ["Local resid. acc.", f"{r_ic1['resid_only_acc']*100:.1f}% ({fmt_p2(r_ic1['p_resid_vs_half'],'P')})",
         f"{r_ic0['resid_only_acc']*100:.1f}% ({fmt_p2(r_ic0['p_resid_vs_half'],'P')})", "w=0 (100%)", "w=0 (100%)"],
        ["Fix-w TOST<2pp", f"{r_ic1['fixed_w_inc_pp']:+.1f} pp ({fmt_p2(r_ic1['p_fixed_w_tost_lt_2pp'],'P')})".replace("-", "−"),
         f"{r_ic0['fixed_w_inc_pp']:+.1f} pp ({fmt_p2(r_ic0['p_fixed_w_tost_lt_2pp'],'P')})".replace("-", "−"), "0.00 pp (w=0)", "0.00 pp (w=0)"],
        ["Atlas Out/In ΔAUC", f"{f_d3(m_sm_o['delta_auc_med'])} / {f_d3(m_sm_i['delta_auc_med'])}",
         f"{f_d3(m_dm_o['delta_auc_med'])} / {f_d3(m_dm_i['delta_auc_med'])}",
         f"{f_d3(h_sm_o['delta_auc_med'])}* / {f_d3(h_sm_i['delta_auc_med'])}",
         f"{f_d3(h_dm_o['delta_auc_med'])} / {f_d3(h_dm_i['delta_auc_med'])}"],
        ["Resid AUC (12-q)", f"{m_sm_o['resid_expr_auc_med']:.2f}/{m_sm_i['resid_expr_auc_med']:.2f} ({m_sm_i['q_resid_expr_12tests']:.2f})",
         f"{m_dm_o['resid_expr_auc_med']:.2f}/{m_dm_i['resid_expr_auc_med']:.2f} ({m_dm_i['q_resid_expr_12tests']:.2f})",
         f"{h_sm_o['resid_expr_auc_med']:.2f}*/{h_sm_i['resid_expr_auc_med']:.2f} ({h_sm_i['q_resid_expr_12tests']:.2f})",
         f"{h_dm_o['resid_expr_auc_med']:.2f}/{h_dm_i['resid_expr_auc_med']:.2f} ({h_dm_o['q_resid_expr_12tests']:.2f})"],
        [r"LPO-8 Drop/Bnd $\mathit{P}$", f"{fmt_p2(float(ret_sum[(ret_sum['species']=='Mouse_Awake_RABIES')&(ret_sum['network']=='Awake_SomMot')]['p_drop_dice_commonref'].iloc[0]),'P',False)} / 0.027",
         f"{fmt_p2(float(ret_sum[(ret_sum['species']=='Mouse_Awake_RABIES')&(ret_sum['network']=='Awake_DMN')]['p_drop_dice_commonref'].iloc[0]),'P',False)} / 0.0020",
         f"{fmt_p2(float(ret_sum[(ret_sum['species']=='Human_MSC')&(ret_sum['network']=='SomMot')]['p_drop_dice_commonref'].iloc[0]),'P',False)} / 0.064",
         f"{fmt_p2(float(ret_sum[(ret_sum['species']=='Human_MSC')&(ret_sum['network']=='Default')]['p_drop_dice_commonref'].iloc[0]),'P',False)} / 0.084"],
    ]
    tbl = ax_f.table(
        cellText=table_data[1:], colLabels=table_data[0],
        colWidths=[0.23, 0.195, 0.205, 0.185, 0.185], loc="center", cellLoc="center", bbox=[0.0, 0.0, 1.0, 1.0],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(4.65)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        cell.set_linewidth(0.42)
        cell.set_text_props(color=BLACK)
        if r == 0:
            cell.set_facecolor("#EFEFEF")
            cell.set_text_props(weight="bold", color=BLACK)
        elif c == 0:
            cell.set_facecolor("#F7F7F7")
            cell.set_text_props(weight="bold", ha="left", color=BLACK)
        elif (r == 2 and c in (1, 3)) or (r == 3 and c in (2, 3)):
            cell.set_facecolor("#EBF1FA")
        elif r == 6 and c in (1, 2, 3, 4):
            cell.set_facecolor("#FFF4EB")
        else:
            cell.set_facecolor("white")

    save_plate(fig, MAIN_OUT, "Fig7_Human_MSC_Cellular_and_CrossSpecies_Synthesis_Hansen2022_Nature")


# ---------------------------------------------------------------------------
# FIG. S9 (v6) — 638850 1.5-mm BUFFERED ATLAS, LOMO-9 10-MOUSE GALLERY,
#                SURROGATE DIAGNOSTICS, IMPLANTED POSITIVE-CONTROL MDE & BOUNDARY DIST
# ---------------------------------------------------------------------------
def build_figs9_v6(atlas, dcache, lomo9_cache) -> None:
    buf_df = pd.read_csv(V6_AN / "v6_allen638850_3d_folded_buffered_holdout.csv")
    buf15 = buf_df[buf_df["buffer_mm"] == 1.5].set_index("component")
    sm1k_sum = pd.read_csv(V6_AN / "v6_awake_sm_1000null_summary.csv").set_index("batch")
    sm1k_drw = pd.read_csv(V6_AN / "v6_awake_sm_1000null_draws.csv")
    v5_draws = pd.read_csv(V5_AN / "v5_awake_specific_200null_draws.csv")
    dmn3_sum = pd.read_csv(V6_AN / "v6_awake_dmn_3lobe_200null_summary.csv").set_index("network")
    dmn3_drw = pd.read_csv(V6_AN / "v6_awake_dmn_3lobe_200null_draws.csv")
    pc_df = pd.read_csv(V6_AN / "v6_local_pairs_positive_control_mde_curve.csv")
    cond_ps = pd.read_csv(V6_AN / "v6_zero_leakage_conditional_shifts_per_subject.csv")
    ret_ps = pd.read_csv(V6_AN / "v6_common_ref_lpo8_retest_per_subject.csv")
    ret_sum = pd.read_csv(V6_AN / "v6_common_ref_lpo8_retest_summary.csv")
    subjs = [f"sub-{k:02d}" for k in range(1, 11)]

    cm_zh = cond_ps[(cond_ps["species"] == "Mouse_Awake_RABIES") & (cond_ps["atlas"] == "Zhuang_ABCA")]

    H_mm = 168.0
    fig = mm_fig(H_mm)

    # Row a: All 5 ICs on Allen 638850 (n=1) with 1.5-mm 3D folded buffered holdout rho & q
    p_let(fig, 2.5, 2.0, "a", H_mm)
    ics = [(1, "IC1"), (2, "IC2"), (3, "IC3"), (4, "IC4"), (0, "IC0")]
    for j, (num, lbl) in enumerate(ics):
        x0 = 15.0 + j * 31.0
        ax_m = mm_ax(fig, x0, 8.5, 28.0, 21.0, H_mm)
        draw_dorsal_cont(ax_m, dcache[f"a638_field_comp_{num}"], atlas, atlas[f"mask_comp_{num}"] > 0.15, vlim=1.8)
        rho_v = float(buf15.loc[lbl, "rho_3d_folded_buffered"])
        q_v = float(buf15.loc[lbl, "q_refit"])
        ax_m.set_title(f"{lbl}: ρ={rho_v:.2f} ({fmt_p2(q_v, 'q')})", fontsize=5.1, color=BLACK, pad=1.5)

    cax = mm_ax(fig, 63.5, 32.5, 56.0, 1.8, H_mm)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-1.8, 1.8), cmap=DIV), cax=cax, orientation="horizontal", ticks=[-1.8, 0.0, 1.8])
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.5)
    cb.set_label(r"Allen 638850 ($\mathit{n}$=1) depth-mean transfer score ($\mathit{z}$)", fontsize=5.6, labelpad=1.5, color=BLACK)

    # Row b & c: Synchronized LOMO-9 10-mouse galleries
    p_let(fig, 2.5, 43.0, "b", H_mm)
    w10, g10, x10 = 15.6, 2.0, 4.5
    for i, s in enumerate(subjs):
        x0 = x10 + i * (w10 + g10)
        ax_s = mm_ax(fig, x0, 52.0, w10, 14.2, H_mm)
        cat_s = lomo9_cache[f"lomo9_indiv_sm_{s}"]
        grp_s = lomo9_cache[f"lomo9_grp_sm_{s}"]
        draw_dorsal_shift_cat(ax_s, cat_s, grp_s, atlas)
        d2 = float(2 * np.sum(cat_s == 1) / max(2 * np.sum(cat_s == 1) + np.sum(cat_s == 2) + np.sum(cat_s == 3), 1))
        c_out = cm_zh[(cm_zh["network"] == "Awake_SomMot") & (cm_zh["stratum"] == "Outside_Group_Add_vs_StayOut") & (cm_zh["subject"] == s)].iloc[0]
        c_in = cm_zh[(cm_zh["network"] == "Awake_SomMot") & (cm_zh["stratum"] == "Inside_Group_Retain_vs_Drop") & (cm_zh["subject"] == s)].iloc[0]
        ax_s.set_title(f"{s}\n{d2:.2f} | {c_out['auc_expr']:.2f}/{c_in['auc_expr']:.2f}", fontsize=4.6, color=BLACK, pad=1.2)

    p_let(fig, 2.5, 72.5, "c", H_mm)
    for i, s in enumerate(subjs):
        x0 = x10 + i * (w10 + g10)
        ax_d = mm_ax(fig, x0, 81.5, w10, 14.2, H_mm)
        cat_d = lomo9_cache[f"lomo9_indiv_dm_{s}"]
        grp_d = lomo9_cache[f"lomo9_grp_dm_{s}"]
        draw_dorsal_shift_cat(ax_d, cat_d, grp_d, atlas)
        d2 = float(2 * np.sum(cat_d == 1) / max(2 * np.sum(cat_d == 1) + np.sum(cat_d == 2) + np.sum(cat_d == 3), 1))
        c_out = cm_zh[(cm_zh["network"] == "Awake_DMN") & (cm_zh["stratum"] == "Outside_Group_Add_vs_StayOut") & (cm_zh["subject"] == s)].iloc[0]
        c_in = cm_zh[(cm_zh["network"] == "Awake_DMN") & (cm_zh["stratum"] == "Inside_Group_Retain_vs_Drop") & (cm_zh["subject"] == s)].iloc[0]
        ax_d.set_title(f"{s}\n{d2:.2f} | {c_out['auc_expr']:.2f}/{c_in['auc_expr']:.2f}", fontsize=4.6, color=BLACK, pad=1.2)

    leg_s9 = mm_ax(fig, 32.0, 99.5, 119.0, 4.5, H_mm)
    leg_s9.axis("off")
    leg_s9.legend(
        handles=[
            Patch(facecolor=H_COBALT, label="Concordant"),
            Patch(facecolor=H_VERMILION, label="Individual addition"),
            Patch(facecolor=H_TANGERINE, label="LOMO-9 group-only (titles: LOMO Dice | Out/In Atlas AUC)"),
        ],
        loc="center", ncol=3, fontsize=5.1, handlelength=0.85, columnspacing=0.75, handletextpad=0.25,
    )

    # Row d: 4-Panel Comprehensive Diagnostic Strip (Faces, 1k/3L Null AUC, Implanted Positive-Control MDE, LOIO BndDist)
    p_let(fig, 2.5, 109.0, "d", H_mm)

    diag_sets = [
        (sm1k_drw, 2727, float(sm1k_sum.loc["combined_1000", "obs_auc"]), float(sm1k_sum.loc["combined_1000", "null_p95"]), float(sm1k_sum.loc["combined_1000", "p_one"]), H_COBALT, "SM\n(2L)", 1819, 2102),
        (v5_draws[v5_draws["network"] == "Awake_DMN"], 3477, float(dmn3_sum.loc["Awake_DMN_1Comp_v5", "obs_awake_ish_refit_auc"]), float(dmn3_sum.loc["Awake_DMN_1Comp_v5", "null_p95_auc"]), float(dmn3_sum.loc["Awake_DMN_1Comp_v5", "p_geom_null_one"]), LIGHT_GRAY, "DMN\n(1C)", 1841, 2338),
        (dmn3_drw, 3477, float(dmn3_sum.loc["Awake_DMN_3Lobe_v6", "obs_awake_ish_refit_auc"]), float(dmn3_sum.loc["Awake_DMN_3Lobe_v6", "null_p95_auc"]), float(dmn3_sum.loc["Awake_DMN_3Lobe_v6", "p_geom_null_one"]), CTRL, "DMN\n(3L)", 1841, 2338),
    ]

    ax_d1 = mm_ax(fig, 13.5, 116.0, 32.0, 39.5, H_mm)
    for xi, (df_d, f_obs, _, _, _, col_n, _, olo, ohi) in enumerate(diag_sets):
        ax_d1.fill_between([xi - 0.25, xi + 0.25], olo, ohi, color="#ECECEC", edgecolor=LIGHT_GRAY, lw=0.4, ls="--", zorder=1)
        draw_mini_box(ax_d1, xi, df_d["surr_faces"].to_numpy(), col_n, w=0.38, mk=".", show_pts=False)
        ax_d1.scatter(xi, f_obs, marker="D", s=18, facecolor=H_VERMILION, edgecolor=BLACK, lw=0.5, zorder=6)
    ax_d1.set(xticks=[0, 1, 2], xticklabels=[x[6] for x in diag_sets], xlim=(-0.55, 2.55),
              ylim=(1650, 4050), yticks=[2000, 2800, 3600], ylabel="Interface faces")

    ax_d2 = mm_ax(fig, 57.5, 116.0, 32.0, 39.5, H_mm)
    ax_d2.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    for xi, (df_d, _, obs_a, p95_v, pg, col_n, _, _, _) in enumerate(diag_sets):
        a_drw = df_d["null_auc"].to_numpy()
        draw_mini_box(ax_d2, xi, a_drw, col_n, w=0.38, mk=".", show_pts=False)
        ax_d2.hlines(p95_v, xi - 0.24, xi + 0.24, color=BLACK, lw=1.0, zorder=4)
        ax_d2.scatter(xi, obs_a, marker="D", s=18, facecolor=H_VERMILION if pg < 0.05 else "#FFFFFF", edgecolor=BLACK, lw=0.5, zorder=6)
        ax_d2.text(xi, min(max(obs_a, float(a_drw.max())) + 0.02, 0.90), fmt_p2(pg, "P", False), ha="center", va="bottom", fontsize=4.6, color=BLACK)
    ax_d2.set(xticks=[0, 1, 2], xticklabels=[x[6] for x in diag_sets], xlim=(-0.55, 2.55), ylim=(0.50, 0.96), yticks=[0.5, 0.7, 0.9],
              ylabel="Null ISH AUC")

    # d3: Implanted Positive-Control & MDE Sensitivity Curve (IC3, K=20 genes)
    ax_d3 = mm_ax(fig, 102.0, 116.0, 34.0, 39.5, H_mm)
    ax_d3.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    snrs = pc_df["implanted_snr"].to_numpy()
    nest_inc = pc_df["nested_inc_pp"].to_numpy()
    nest_lo = pc_df["nested_ci_lo_pp"].to_numpy()
    nest_hi = pc_df["nested_ci_hi_pp"].to_numpy()
    fix_inc = pc_df["fixed_w_inc_pp"].to_numpy()
    ax_d3.fill_between(snrs, nest_lo, nest_hi, color=mpl.colors.to_rgba(H_COBALT, 0.18), zorder=1)
    ax_d3.plot(snrs, nest_inc, color=H_COBALT, lw=1.0, marker="o", ms=3.2, label="Nested Δ", zorder=3)
    ax_d3.plot(snrs, fix_inc, color=H_VERMILION, lw=0.85, ls="--", marker="s", ms=2.8, label="w=0.125 Δ", zorder=2)
    ax_d3.set(xlim=(-0.05, 1.06), ylim=(-3.0, 22.0), xticks=[0.0, 0.5, 1.0], yticks=[0, 10, 20],
              xlabel="Implanted SNR (SD)", ylabel="IC3 gain over coord. (pp)")
    ax_d3.legend(loc="lower right", fontsize=4.5, handlelength=1.1, labelspacing=0.2)

    # d4: Direct LOIO Boundary Distance Gain (%)
    ax_d4 = mm_ax(fig, 148.5, 116.0, 32.5, 39.5, H_mm)
    ax_d4.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    items_d4 = [
        ("Mouse_Awake_RABIES", "Awake_SomMot", "M\nSM", H_COBALT, "o"),
        ("Mouse_Awake_RABIES", "Awake_DMN", "M\nDMN", CTRL, "s"),
        ("Human_MSC", "SomMot", "H\nSM", H_CERULEAN, "o"),
        ("Human_MSC", "Default", "H\nDMN", LIGHT_GRAY, "s"),
    ]
    for xi, (sp, nk, _, col, mk) in enumerate(items_d4):
        sub = ret_ps[(ret_ps["species"] == sp) & (ret_ps["network"] == nk)]
        rsm = ret_sum[(ret_sum["species"] == sp) & (ret_sum["network"] == nk)].iloc[0]
        pct = 100.0 * (sub["boundary_dist_mm_between"].to_numpy() - sub["boundary_dist_mm_within"].to_numpy()) / np.maximum(sub["boundary_dist_mm_between"].to_numpy(), 1e-6)
        draw_mini_box(ax_d4, xi, pct, col, w=0.44, mk=mk, show_pts=True)
        ax_d4.text(xi, float(np.max(pct)) + 2.5, fmt_p2(float(rsm["p_bnd_dist"]), "P", False), ha="center", va="bottom", fontsize=4.5, color=BLACK)
    ax_d4.set(xticks=[0, 1, 2, 3], xticklabels=[x[2] for x in items_d4], xlim=(-0.55, 3.55), ylim=(-20, 68), yticks=[0, 20, 40, 60],
              ylabel="LOIO bnd. gain (%)")

    save_plate(fig, SUPP_OUT, "FigS9_Mouse_External_638850_and_Awake_Gallery_Hansen2022_Nature")


def main() -> None:
    with np.load(D15 / "voxel200_parcellation_free/voxel200_dorsal_maps.npz") as atlas:
        with np.load(EXT_AN / "awake_v4_dorsal_maps_cache.npz") as dcache:
            with np.load(V6_AN / "v6_lomo9_awake_dorsal_shift_cache.npz") as lomo9_cache:
                build_fig5_v6(atlas, dcache, lomo9_cache)
                build_figs9_v6(atlas, dcache, lomo9_cache)
    build_fig7_v6()
    print("[DONE] Rendered v6 Fig. 5, Fig. 7, and Fig. S9.")


if __name__ == "__main__":
    main()
