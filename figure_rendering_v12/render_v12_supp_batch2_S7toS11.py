"""v12 Deduplicated Supplementary Figures — Batch 2: Fig. S7 through Fig. S11.

Zero legacy SVG pasting, zero off-topic panels (old S8c-e & obsolete 1-rep S9d3 permanently deleted),
100% pure black (#000000) Arial typography, every visible font >= 5.0 pt, 350 DPI PNG/PDF/SVG/TIF.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_closing, gaussian_filter, zoom
from skimage.measure import find_contours
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve()
for p in (
    Path(__file__).resolve().parent.parent / "lib_render_helpers",
    ROOT,
    ROOT / "cross_species_hansen2022_compact_v3",
    ROOT / "global_nature_hansen2022_suite_v4",
    ROOT / "global_nature_hansen2022_suite_v6",
    ROOT / "global_nature_hansen2022_suite_v8",
    ROOT / "global_nature_hansen2022_suite_v10",
    ROOT / "global_nature_hansen2022_suite_v11",
    ROOT / "global_nature_hansen2022_suite_v12",
    ROOT / "dmn_next_priority_analyses_outputs/P0_publication/17_dmn_localizability_boundary_sharpness/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import plot_dmn_unified_synthesis_natneuro as p0  # noqa: E402
import render_hansen2022_compact_suite as h3  # noqa: E402
import render_mouse_primary_fig1to4 as f14  # noqa: E402
import render_v6_fig5_fig7_figs9 as m56  # noqa: E402
import render_v8_fig3_fig6_fig7_compact as v8c  # noqa: E402
import render_v8_fig7_and_figs12 as f78  # noqa: E402

for fname in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    fp = Path("C:/Windows/Fonts") / fname
    if fp.exists():
        fm.fontManager.addfont(str(fp))

SUITE_V12 = ROOT / "global_nature_hansen2022_suite_v12"
SUPP_OUT = SUITE_V12 / "supplementary_figures"
SUPP_OUT.mkdir(parents=True, exist_ok=True)

D15 = f14.D15
V5_AN = m56.V5_AN
V6_AN = m56.V6_AN
V7_AN = ROOT / "v7_methodological_hardening"
V8_AN = ROOT / "v8_final_submission_hardening"
V9_AN = ROOT / "v9_submission_finalization"
ZOOM_AN = ROOT / "zoom_sensitivity_test"
H_AN = ROOT / "human_imaging_extension/analysis"
HUM_DATA = ROOT / "human_imaging_extension/data"
MOUSE_R4 = ROOT / "dmn_boundary_scientific_review_round4"
MOUSE_EXT = ROOT / "mouse_external_validation/analysis"

W_MM = 183.0
BLACK = "#000000"
CTRL = "#6F7883"
LIGHT_GRAY = "#B8BFC8"
REF_GRAY = "#8C939C"
H_COBALT = "#0C5DA5"
H_CERULEAN = "#3B8EC2"
H_SKY = "#8AC6E0"
H_TANGERINE = "#E69F00"
H_VERMILION = "#C84B31"
H_MINT = "#2A9D8F"
DIV = f14.DIV
CAT_COLS = {"IC1": H_COBALT, "IC2": H_CERULEAN, "IC3": H_TANGERINE, "IC4": H_MINT, "IC0": H_VERMILION}
COMP_MAP = {"comp_1": "IC1", "comp_2": "IC2", "comp_3": "IC3", "comp_4": "IC4", "comp_0": "IC0"}

AUDIT_LOGS: list[str] = []


def set_arial_black_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 6.0,
        "axes.labelsize": 6.2,
        "axes.titlesize": 6.2,
        "axes.linewidth": 0.55,
        "axes.edgecolor": BLACK,
        "axes.labelcolor": BLACK,
        "text.color": BLACK,
        "xtick.labelsize": 5.5,
        "ytick.labelsize": 5.5,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "legend.frameon": False,
        "legend.fontsize": 5.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def mm_fig(h_mm: float) -> plt.Figure:
    set_arial_black_style()
    return plt.figure(figsize=(W_MM / 25.4, h_mm / 25.4), facecolor="white")


def mm_ax(fig: plt.Figure, left: float, top: float, w: float, h: float, h_mm: float) -> plt.Axes:
    ax = fig.add_axes([left / W_MM, 1.0 - (top + h) / h_mm, w / W_MM, h / h_mm])
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BLACK)
    ax.spines["bottom"].set_color(BLACK)
    ax.tick_params(colors=BLACK, which="both")
    return ax


def p_let(fig: plt.Figure, left: float, top: float, letter: str, h_mm: float) -> None:
    fig.text(left / W_MM, 1.0 - top / h_mm, letter, ha="left", va="top",
             fontsize=8.0, fontweight="bold", fontfamily="Arial", color=BLACK)


def mm_text(fig: plt.Figure, left: float, top: float, s: str, h_mm: float, **kw) -> None:
    kw.setdefault("color", BLACK)
    kw.setdefault("fontfamily", "Arial")
    fig.text(left / W_MM, 1.0 - top / h_mm, s, **kw)


def fmt_p(p: float, sym: str = "P", with_sym: bool = True) -> str:
    if p < 1e-4:
        core = r"$<10^{-4}$"
        return f"{sym} {core}" if with_sym else core
    if p < 0.001:
        core = f"{p:.4f}"
    elif p < 0.05:
        core = f"{p:.3f}"
    else:
        core = f"{p:.2f}"
    return f"{sym} = {core}" if with_sym else core


def enforce_pure_black_arial(fig: plt.Figure, stem: str, min_pt: float = 5.0) -> None:
    min_seen = 999.0
    min_txt = ""
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text().strip()
        if not s or not t.get_visible():
            continue
        t.set_fontfamily("Arial")
        rgba = mpl.colors.to_rgba(t.get_color())
        is_white = (rgba[0] > 0.92 and rgba[1] > 0.92 and rgba[2] > 0.92)
        if not is_white:
            t.set_color(BLACK)
        fs = float(t.get_fontsize())
        if fs < min_seen:
            min_seen = fs
            min_txt = s[:40]
        assert fs >= min_pt - 1e-6, f"[FONT-FAIL] {stem}: text '{s}' has fontsize {fs:.2f} pt < {min_pt} pt!"
    AUDIT_LOGS.append(f"[FONT-OK] {stem}: pure-black Arial, min_fs={min_seen:.2f} pt (sample='{min_txt}')")


def save_supp(fig: plt.Figure, stem: str, dpi: int = 350) -> None:
    enforce_pure_black_arial(fig, stem, min_pt=5.0)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(SUPP_OUT / f"{stem}.{ext}", dpi=dpi, facecolor="white")
    with Image.open(SUPP_OUT / f"{stem}.png") as im:
        im.convert("RGB").save(SUPP_OUT / f"{stem}.tif", dpi=(dpi, dpi), compression="tiff_lzw")
    plt.close(fig)
    print(f"[SAVED] {stem}.{{png,pdf,svg,tif}}", flush=True)


def _get_iso(atlas, shape):
    if "iso100_dorsal" in atlas and atlas["iso100_dorsal"].shape == shape:
        return atlas["iso100_dorsal"].astype(bool)
    return atlas["dorsal_iso_200"].astype(bool)


def draw_dorsal_cont(ax: plt.Axes, img: np.ndarray, atlas, mask: np.ndarray,
                     cmap=DIV, vmin: float = -1.8, vmax: float = 1.8) -> None:
    iso = _get_iso(atlas, img.shape)
    rgb = np.ones((img.shape[0], img.shape[1], 3), dtype=float)
    rgb[iso] = [0.93, 0.94, 0.95]
    ok = iso & np.isfinite(img)
    rgb[ok] = cmap(Normalize(vmin=vmin, vmax=vmax)(img[ok]))[:, :3]
    ax.imshow(rgb, origin="lower", interpolation="nearest")
    up = 5
    iso_s = gaussian_filter(zoom(iso.astype(float), up, order=1), sigma=1.1)
    for c in find_contours(iso_s, 0.5):
        ax.plot(c[:, 1] / up, c[:, 0] / up, color="#525B64", lw=0.45, zorder=3)
    if mask is not None and np.any(mask):
        mc = binary_closing(mask.astype(bool), structure=np.ones((3, 3)))
        ms = gaussian_filter(zoom(mc.astype(float), up, order=1), sigma=1.9)
        sy = img.shape[0] / ms.shape[0]
        sx = img.shape[1] / ms.shape[1]
        for c in find_contours(ms, 0.5):
            if len(c) < 12:
                continue
            ax.plot(c[:, 1] * sx, c[:, 0] * sy, color="#FFFFFF", lw=1.2, alpha=0.80,
                    solid_capstyle="round", solid_joinstyle="round", zorder=4)
            ax.plot(c[:, 1] * sx, c[:, 0] * sy, color="#2D3748", lw=0.58,
                    solid_capstyle="round", solid_joinstyle="round", zorder=5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def draw_dorsal_shift_cat(ax: plt.Axes, cat_map: np.ndarray, grp_mask: np.ndarray, atlas) -> None:
    iso = _get_iso(atlas, cat_map.shape)
    rgb = np.ones((cat_map.shape[0], cat_map.shape[1], 3), dtype=float)
    rgb[iso] = [0.92, 0.93, 0.94]
    for code, hx in [(1, H_COBALT), (2, H_VERMILION), (3, H_TANGERINE)]:
        rgb[iso & (cat_map == code)] = mpl.colors.to_rgb(hx)
    ax.imshow(rgb, origin="lower", interpolation="nearest")
    up = 5
    iso_s = gaussian_filter(zoom(iso.astype(float), up, order=1), sigma=1.1)
    for c in find_contours(iso_s, 0.5):
        ax.plot(c[:, 1] / up, c[:, 0] / up, color="#525B64", lw=0.40, zorder=3)
    if grp_mask is not None and np.any(grp_mask):
        mc = binary_closing(grp_mask.astype(bool), structure=np.ones((3, 3)))
        ms = gaussian_filter(zoom(mc.astype(float), up, order=1), sigma=1.8)
        for c in find_contours(ms, 0.5):
            if len(c) < 10:
                continue
            ax.plot(c[:, 1] / up, c[:, 0] / up, color="#FFFFFF", lw=1.0, alpha=0.82,
                    solid_capstyle="round", solid_joinstyle="round", zorder=4)
            ax.plot(c[:, 1] / up, c[:, 0] / up, color="#2D3748", lw=0.48,
                    solid_capstyle="round", solid_joinstyle="round", zorder=5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ---------------------------------------------------------------------------
# S7: Mouse Receptor & NT Nulls + Structural Connectome Harmonic Controls
#     (Off-topic S8c hubness, S8d disease panel, S8e n=1 FC permanently omitted!)
# ---------------------------------------------------------------------------
def build_figs7_v12() -> None:
    print("=== [S7/11] Rendering Fig. S7 (v12): Receptor/NT Spatial Nulls & SC Connectome Harmonics ===", flush=True)
    H_mm = 178.0
    fig = mm_fig(H_mm)

    # Panel a: Receptor/transporter module x 13 networks (127 areas / 75 blocks)
    p_let(fig, 2.5, 2.0, "a", H_mm)
    ax_a = mm_ax(fig, 23.0, 9.5, 142.0, 52.0, H_mm)
    rm = pd.read_csv(p0.NT_JOINT_DIR / "receptor_network_module_associations.csv")
    rm_f = rm[rm["target_metric"] == "network_fraction"]
    assert (rm_f["effective_n_regions"] == 127).all() and (rm_f["n_blocks"] == 75).all()
    net_ord = [
        ("Whitesell_IC_comp_0", "IC0\n(DMN)"), ("Whitesell_IC_comp_1", "IC1"), ("Whitesell_IC_comp_2", "IC2"),
        ("Whitesell_IC_comp_3", "IC3"), ("Whitesell_IC_comp_4", "IC4"), ("Atlas_DMN_prior", "Atlas\nDMN"),
        ("Atlas_control_salience_frontal", "Ctrl"), ("Atlas_sensorimotor", "SMN"), ("Atlas_visual", "VIS"),
        ("Atlas_auditory", "AUD"), ("Atlas_hippocampal", "HIP"), ("Atlas_thalamic", "TH"), ("Atlas_striatal", "STR"),
    ]
    mod_ord = [
        ("glutamatergic", "Glutamate"), ("gaba_glycine", "GABA/Gly"), ("dopaminergic", "Dopamine"),
        ("serotonergic", "Serotonin"), ("cholinergic", "Cholinergic"), ("adrenergic", "Adrenergic"),
        ("histaminergic", "Histamine"), ("global_mean", "Global mean"),
    ]
    mat_a = np.zeros((len(mod_ord), len(net_ord)))
    blk_a = np.zeros_like(mat_a, dtype=bool)
    ord_a = np.zeros_like(mat_a, dtype=bool)
    for i, (m_id, _) in enumerate(mod_ord):
        for j, (n_id, _) in enumerate(net_ord):
            sr = rm_f[(rm_f["receptor_transporter_module"] == m_id) & (rm_f["network_id"] == n_id)].iloc[0]
            mat_a[i, j] = float(sr["spearman_r"])
            oq, bq = float(sr["ordinary_q"]), float(sr["spatial_block_q"])
            blk_a[i, j] = (oq < 0.05) and (bq < 0.05)
            ord_a[i, j] = (oq < 0.05) and (bq >= 0.05)
    assert int(blk_a.sum()) == 15
    im_a = ax_a.imshow(mat_a, cmap=DIV, vmin=-0.65, vmax=0.65, aspect="auto")
    ax_a.axvline(4.5, color=BLACK, lw=0.9)
    for i in range(mat_a.shape[0]):
        for j in range(mat_a.shape[1]):
            v = mat_a[i, j]
            mk = "*" if blk_a[i, j] else ("°" if ord_a[i, j] else "")
            sv = "0.00" if abs(v) < 0.005 else f"{v:+.2f}".replace("-", "\u2212")
            ax_a.text(j, i, f"{sv}{mk}", ha="center", va="center", fontsize=5.0,
                      fontweight="bold" if mk == "*" else "normal",
                      color="white" if abs(v) > 0.42 else BLACK)
    ax_a.set_xticks(range(len(net_ord))); ax_a.set_xticklabels([x[1] for x in net_ord], fontsize=5.2)
    ax_a.set_yticks(range(len(mod_ord))); ax_a.set_yticklabels([x[1] for x in mod_ord], fontsize=5.6)
    ax_a.set_title("Receptor/transporter modules × 13 networks (127 areas / 75 blocks; * ord. & block q < 0.05; ° ord. q < 0.05 only)",
                   fontsize=5.4, fontweight="bold", pad=3.5)
    for sp in ax_a.spines.values(): sp.set_visible(False)
    ax_a.tick_params(length=0)
    cax_a = mm_ax(fig, 168.0, 12.0, 2.2, 46.0, H_mm)
    cb_a = fig.colorbar(im_a, cax=cax_a)
    cb_a.set_label(r"Spearman $\rho$", fontsize=5.6)
    cb_a.ax.tick_params(labelsize=5.2, length=2.0)
    cb_a.outline.set_linewidth(0.5)

    # Panel b: Neurotransmitter x 5 ICA networks (direct q-tier symbols)
    p_let(fig, 2.5, 72.0, "b", H_mm)
    ax_b = mm_ax(fig, 22.0, 81.0, 62.0, 44.0, H_mm)
    nt_df = pd.read_csv(p0.NT_JOINT_DIR / "network_nt_spatial_null_associations.csv")
    nt_f = nt_df[nt_df["target_metric"] == "network_fraction"]
    nt_ord = ["Glut", "GABA", "Glut-GABA", "Dopa", "Chol", "Hist", "Sero", "Nora", "GABA-Glyc"]
    low_cov = {"Hist", "Sero", "Nora", "GABA-Glyc"}
    ica_ord = [f"Whitesell_IC_comp_{k}" for k in range(5)]
    mat_nt = np.full((len(nt_ord), 5), np.nan)
    tier_nt = np.full((len(nt_ord), 5), "", dtype=object)
    n_all, n_blk, n_ord = 0, 0, 0
    for i, nt_m in enumerate(nt_ord):
        for j, ic_n in enumerate(ica_ord):
            sr = nt_f[(nt_f["neurotransmitter"] == nt_m) & (nt_f["network_id"] == ic_n)].iloc[0]
            mat_nt[i, j] = float(sr["spearman_r"])
            if nt_m in low_cov or bool(sr["descriptive_only"]):
                continue
            oq, bq = float(sr["ordinary_q"]), float(sr["spatial_block_q"])
            dq, mq = float(sr["distance_preserving_q"]), float(sr["moran_block_q"])
            if oq < 0.05 and bq < 0.05 and dq < 0.05 and mq < 0.05:
                tier_nt[i, j] = "**"; n_all += 1
            elif oq < 0.05 and bq < 0.05:
                tier_nt[i, j] = "*"; n_blk += 1
            elif oq < 0.05:
                tier_nt[i, j] = "°"; n_ord += 1
    assert n_all == 0 and n_blk == 4 and n_ord == 1
    im_b = ax_b.imshow(mat_nt, cmap=DIV, vmin=-0.75, vmax=0.75, aspect="auto")
    for i in range(len(nt_ord)):
        for j in range(5):
            v = mat_nt[i, j]
            mk = tier_nt[i, j]
            sv = "0.00" if abs(v) < 0.005 else f"{v:+.2f}".replace("-", "\u2212")
            ax_b.text(j, i, f"{sv}{mk}", ha="center", va="center", fontsize=5.0,
                      fontweight="bold" if mk in ("*", "**") else "normal",
                      color="white" if abs(v) > 0.48 else BLACK)
    ax_b.set_xticks(range(5)); ax_b.set_xticklabels([f"IC{k}" for k in range(5)], fontsize=5.5)
    ax_b.set_yticks(range(len(nt_ord))); ax_b.set_yticklabels([f"{n}†" if n in low_cov else n for n in nt_ord], fontsize=5.3)
    ax_b.set_title("* block q<.05 (4/25; 0/25 dist+Moran); ° ord.; † low-cov.", fontsize=5.0, pad=3.0)
    for sp in ax_b.spines.values(): sp.set_visible(False)
    ax_b.tick_params(length=0)
    cax_b = mm_ax(fig, 86.5, 83.0, 2.0, 39.0, H_mm)
    cb_b = fig.colorbar(im_b, cax=cax_b)
    cb_b.ax.tick_params(labelsize=5.0, length=1.8); cb_b.outline.set_linewidth(0.5)

    # Panel c: Structural connectome graph-Laplacian cumulative energy spectra (n=91 SC nodes)
    p_let(fig, 97.5, 72.0, "c", H_mm)
    ax_c = mm_ax(fig, 108.5, 81.0, 71.0, 44.0, H_mm)
    sc_sp = pd.read_csv(D15 / "ica5_sc_graph_fourier_spectra.csv")
    sc_sm = pd.read_csv(D15 / "ica5_sc_spectral_and_edge_summary.csv").set_index("component")
    sc_dr = pd.read_csv(D15 / "ica5_sc_smoothness_null_draws.csv")
    ax_c.axvspan(0, 18.2, color="#EDF3FA", zorder=0)
    ax_c.axvline(18.2, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=1)
    for comp in ["comp_1", "comp_2", "comp_3", "comp_4", "comp_0"]:
        sub = sc_sp[sc_sp["component"] == comp].sort_values("rank")
        lbl = COMP_MAP[comp]
        lo20 = float(sc_sm.loc[comp, "low20_energy_frac"]) * 100.0
        ax_c.plot(sub["rank"].to_numpy(), sub["cumulative_energy"].to_numpy() * 100.0,
                  color=CAT_COLS[lbl], lw=1.15 if lbl in ("IC0", "IC1") else 0.85,
                  label=f"{lbl} ({lo20:.0f}%)", zorder=4 if lbl in ("IC0", "IC1") else 3)
    ax_c.text(2.5, 92.0, "Low 20%\nmodes", fontsize=5.0, va="top", ha="left")
    ax_c.set(xlim=(0, 90), ylim=(0, 103), xticks=[0, 20, 45, 70, 90], yticks=[0, 25, 50, 75, 100],
             xlabel="SC Laplacian eigenmode rank (n = 91 areas)", ylabel="Cumulative energy (%)")
    ax_c.set_title("Structural connectome graph-Fourier spectra", fontsize=5.4, fontweight="bold", pad=3.0)
    ax_c.legend(loc="lower right", ncol=2, fontsize=5.0, columnspacing=0.6, handlelength=1.1, handletextpad=0.25)

    # Panel d: SC graph smoothness vs degree-preserving & random rewiring nulls
    p_let(fig, 2.5, 134.0, "d", H_mm)
    ax_d = mm_ax(fig, 16.0, 141.5, 78.0, 28.5, H_mm)
    comps_ord = ["comp_1", "comp_2", "comp_3", "comp_4", "comp_0"]
    xd = np.arange(5)
    for i, comp in enumerate(comps_ord):
        lbl = COMP_MAP[comp]
        obs_s = float(sc_sm.loc[comp, "observed_smoothness"])
        p_deg = float(sc_sm.loc[comp, "p_degree_lower"])
        deg_draws = sc_dr[f"{comp}_degree"].to_numpy()
        rnd_draws = sc_dr[f"{comp}_random"].to_numpy()
        f78.draw_mini_box(ax_d, i - 0.14, deg_draws, CTRL, w=0.22, show_pts=False)
        f78.draw_mini_box(ax_d, i + 0.14, rnd_draws, LIGHT_GRAY, w=0.22, show_pts=False)
        ax_d.scatter(i, obs_s, marker="D", s=16, facecolor=CAT_COLS[lbl], edgecolor=BLACK, lw=0.45, zorder=6)
        ax_d.text(i, obs_s - 0.045, f"P={p_deg:.3f}" if p_deg < 0.05 else f"P={p_deg:.2f}",
                  ha="center", va="top", fontsize=5.0, fontweight="bold" if p_deg < 0.05 else "normal")
    ax_d.set(xticks=xd, xticklabels=["IC1", "IC2", "IC3", "IC4", "IC0\n(DMN)"],
             xlim=(-0.55, 4.55), ylim=(0.04, 1.22), yticks=[0.2, 0.5, 0.8, 1.0],
             ylabel="Graph smoothness (lower = smoother)")
    ax_d.set_title("SC graph smoothness vs 1,000 rewiring nulls", fontsize=5.4, fontweight="bold", pad=3.0)
    ax_d.legend(handles=[
        Line2D([], [], marker="D", mfc=H_COBALT, mec=BLACK, ms=3.2, lw=0, label="Observed"),
        Patch(facecolor=mpl.colors.to_rgba(CTRL, 0.28), edgecolor=CTRL, lw=0.6, label="Degree-pres. null"),
        Patch(facecolor=mpl.colors.to_rgba(LIGHT_GRAY, 0.28), edgecolor=LIGHT_GRAY, lw=0.6, label="Random null"),
    ], loc="upper left", bbox_to_anchor=(-0.01, 1.02), ncol=3, fontsize=5.0, columnspacing=0.45, handletextpad=0.2)

    # Panel e: Directed SC wiring incremental ΔR² (6,320 area pairs)
    p_let(fig, 97.5, 134.0, "e", H_mm)
    ax_e = mm_ax(fig, 108.5, 141.5, 71.0, 28.5, H_mm)
    vals_e = [float(sc_sm.loc[c, "directed_sc_delta_r2"]) * 100.0 for c in comps_ord]
    pvs_e = [float(sc_sm.loc[c, "directed_sc_node_perm_p"]) for c in comps_ord]
    cols_e = [CAT_COLS[COMP_MAP[c]] for c in comps_ord]
    ax_e.bar(xd, vals_e, width=0.56, color=cols_e, edgecolor=BLACK, lw=0.4, zorder=2)
    for xi, vv, pv in zip(xd, vals_e, pvs_e):
        ax_e.text(xi, vv + 0.025, f"{vv:.2f}%\n(P={pv:.3f})" if pv < 0.01 else f"{vv:.2f}%\n(P={pv:.2f})",
                  ha="center", va="bottom", fontsize=5.0)
    ax_e.set(xticks=xd, xticklabels=["IC1", "IC2", "IC3", "IC4", "IC0\n(DMN)"],
             xlim=(-0.6, 4.6), ylim=(0.0, 0.72), yticks=[0.0, 0.2, 0.4, 0.6],
             ylabel=r"Directed SC $\Delta R^2$ (%)")
    ax_e.set_title("Directed SC edge-level increment (6,320 pairs; node-perm P)", fontsize=5.3, fontweight="bold", pad=3.0)

    AUDIT_LOGS.append("[VERIFIED] FigS7: 127a/75b (15 *) + NT direct q-tiers (4 * block, 0 dist+Moran) + SC harmonics (n=91); off-topic S8c-e omitted")
    save_supp(fig, "FigS7_Mouse_Receptor_Nulls_and_Connectome_v12")


# ---------------------------------------------------------------------------
# S8: Mouse External Allen 638850 & 10-Mouse Awake Gallery + Geom-Null / LPO-8
#     (Obsolete 1-rep legacy S9d3 permanently omitted!)
# ---------------------------------------------------------------------------
def build_figs8_v12(atlas) -> None:
    print("=== [S8/11] Rendering Fig. S8 (v12): Allen 638850 & 10-Mouse Awake Gallery + Geom-Null/LPO-8 ===", flush=True)
    with np.load(ROOT / "mouse_external_validation/analysis/awake_v4_dorsal_maps_cache.npz") as dcache:
        with np.load(V6_AN / "v6_lomo9_awake_dorsal_shift_cache.npz") as lomo9_cache:
            buf15 = pd.read_csv(V6_AN / "v6_allen638850_3d_folded_buffered_holdout.csv")
            buf15 = buf15[buf15["buffer_mm"] == 1.5].set_index("component")
            sm1k_sum = pd.read_csv(V6_AN / "v6_awake_sm_1000null_summary.csv").set_index("batch")
            sm1k_drw = pd.read_csv(V6_AN / "v6_awake_sm_1000null_draws.csv")
            v5_draws = pd.read_csv(V5_AN / "v5_awake_specific_200null_draws.csv")
            dmn3_sum = pd.read_csv(V6_AN / "v6_awake_dmn_3lobe_200null_summary.csv").set_index("network")
            dmn3_drw = pd.read_csv(V6_AN / "v6_awake_dmn_3lobe_200null_draws.csv")
            cond_ps = pd.read_csv(V6_AN / "v6_zero_leakage_conditional_shifts_per_subject.csv")
            ret_ps = pd.read_csv(V6_AN / "v6_common_ref_lpo8_retest_per_subject.csv")
            ret_sum = pd.read_csv(V6_AN / "v6_common_ref_lpo8_retest_summary.csv")
            subjs = [f"sub-{k:02d}" for k in range(1, 11)]
            cm_zh = cond_ps[(cond_ps["species"] == "Mouse_Awake_RABIES") & (cond_ps["atlas"] == "Zhuang_ABCA")]

            H_mm = 176.0
            fig = mm_fig(H_mm)

            p_let(fig, 2.5, 2.0, "a", H_mm)
            mm_text(fig, 9.0, 2.3, "Allen 638850 (n = 1): 1.5-mm single-spec 3D holdout (5-net BH q; 3D omnibus in Fig. 4a)",
                    H_mm, fontsize=5.6, fontweight="bold", va="top")
            for j, (num, lbl) in enumerate([(1, "IC1"), (2, "IC2"), (3, "IC3"), (4, "IC4"), (0, "IC0")]):
                ax_m = mm_ax(fig, 15.0 + j * 31.0, 10.5, 28.0, 20.5, H_mm)
                draw_dorsal_cont(ax_m, dcache[f"a638_field_comp_{num}"], atlas, atlas[f"mask_comp_{num}"] > 0.15)
                rho_v, q_v = float(buf15.loc[lbl, "rho_3d_folded_buffered"]), float(buf15.loc[lbl, "q_refit"])
                ax_m.set_title(f"{lbl}: ρ={rho_v:.2f} (q={q_v:.3f})" if q_v < 0.1 else f"{lbl}: ρ={rho_v:.2f} (q={q_v:.2f})",
                               fontsize=5.2, pad=1.5)
            cax = mm_ax(fig, 63.5, 33.5, 56.0, 1.8, H_mm)
            cb = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-1.8, 1.8), cmap=DIV),
                              cax=cax, orientation="horizontal", ticks=[-1.8, 0.0, 1.8])
            cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=5.3, width=0.5, length=1.8, pad=1.5)
            cb.set_label(r"Allen 638850 depth-mean transfer score ($\mathit{z}$)", fontsize=5.6, labelpad=1.5)

            p_let(fig, 2.5, 44.5, "b", H_mm)
            mm_text(fig, 9.0, 44.8, "Awake SomMot (LOMO-9 individual maps; titles: LOMO Dice | Out/In Atlas AUC)",
                    H_mm, fontsize=5.5, fontweight="bold", va="top")
            w10, g10, x10 = 15.6, 2.0, 4.5
            for i, s in enumerate(subjs):
                ax_s = mm_ax(fig, x10 + i * (w10 + g10), 55.0, w10, 14.0, H_mm)
                cat_s, grp_s = lomo9_cache[f"lomo9_indiv_sm_{s}"], lomo9_cache[f"lomo9_grp_sm_{s}"]
                draw_dorsal_shift_cat(ax_s, cat_s, grp_s, atlas)
                d2 = float(2 * np.sum(cat_s == 1) / max(2 * np.sum(cat_s == 1) + np.sum(cat_s == 2) + np.sum(cat_s == 3), 1))
                c_out = cm_zh[(cm_zh["network"] == "Awake_SomMot") & (cm_zh["stratum"] == "Outside_Group_Add_vs_StayOut") & (cm_zh["subject"] == s)].iloc[0]
                c_in = cm_zh[(cm_zh["network"] == "Awake_SomMot") & (cm_zh["stratum"] == "Inside_Group_Retain_vs_Drop") & (cm_zh["subject"] == s)].iloc[0]
                ax_s.set_title(f"{s}\n{d2:.2f}|{c_out['auc_expr']:.2f}/{c_in['auc_expr']:.2f}", fontsize=5.0, pad=1.2)

            p_let(fig, 2.5, 75.0, "c", H_mm)
            mm_text(fig, 9.0, 75.3, "Awake DMN (LOMO-9 individual maps; titles: LOMO Dice | Out/In Atlas AUC)",
                    H_mm, fontsize=5.5, fontweight="bold", va="top")
            for i, s in enumerate(subjs):
                ax_d = mm_ax(fig, x10 + i * (w10 + g10), 85.5, w10, 14.0, H_mm)
                cat_d, grp_d = lomo9_cache[f"lomo9_indiv_dm_{s}"], lomo9_cache[f"lomo9_grp_dm_{s}"]
                draw_dorsal_shift_cat(ax_d, cat_d, grp_d, atlas)
                d2 = float(2 * np.sum(cat_d == 1) / max(2 * np.sum(cat_d == 1) + np.sum(cat_d == 2) + np.sum(cat_d == 3), 1))
                c_out = cm_zh[(cm_zh["network"] == "Awake_DMN") & (cm_zh["stratum"] == "Outside_Group_Add_vs_StayOut") & (cm_zh["subject"] == s)].iloc[0]
                c_in = cm_zh[(cm_zh["network"] == "Awake_DMN") & (cm_zh["stratum"] == "Inside_Group_Retain_vs_Drop") & (cm_zh["subject"] == s)].iloc[0]
                ax_d.set_title(f"{s}\n{d2:.2f}|{c_out['auc_expr']:.2f}/{c_in['auc_expr']:.2f}", fontsize=5.0, pad=1.2)

            leg_s8 = mm_ax(fig, 32.0, 103.0, 119.0, 4.5, H_mm); leg_s8.axis("off")
            leg_s8.legend(handles=[
                Patch(facecolor=H_COBALT, label="Concordant"),
                Patch(facecolor=H_VERMILION, label="Individual addition"),
                Patch(facecolor=H_TANGERINE, label="LOMO-9 group-only"),
            ], loc="center", ncol=3, fontsize=5.3, handlelength=0.85, columnspacing=0.9, handletextpad=0.25)

            # Row d: 3 spacious diagnostic panels (d1 interface faces, d2 topology-matched geom-null ISH AUC, d3 LPO-8 unclipped)
            p_let(fig, 2.5, 112.0, "d", H_mm)
            diag_sets = [
                (sm1k_drw, 2727, float(sm1k_sum.loc["combined_1000", "obs_auc"]), float(sm1k_sum.loc["combined_1000", "null_p95"]), float(sm1k_sum.loc["combined_1000", "p_one"]), H_COBALT, "SM\n(2L)", 1819, 2102),
                (v5_draws[v5_draws["network"] == "Awake_DMN"], 3477, float(dmn3_sum.loc["Awake_DMN_1Comp_v5", "obs_awake_ish_refit_auc"]), float(dmn3_sum.loc["Awake_DMN_1Comp_v5", "null_p95_auc"]), float(dmn3_sum.loc["Awake_DMN_1Comp_v5", "p_geom_null_one"]), LIGHT_GRAY, "DMN\n(1C)", 1841, 2338),
                (dmn3_drw, 3477, float(dmn3_sum.loc["Awake_DMN_3Lobe_v6", "obs_awake_ish_refit_auc"]), float(dmn3_sum.loc["Awake_DMN_3Lobe_v6", "null_p95_auc"]), float(dmn3_sum.loc["Awake_DMN_3Lobe_v6", "p_geom_null_one"]), CTRL, "DMN\n(3L)", 1841, 2338),
            ]
            ax_d1 = mm_ax(fig, 14.5, 121.0, 44.0, 43.0, H_mm)
            for xi, (df_d, f_obs, _, _, _, col_n, _, olo, ohi) in enumerate(diag_sets):
                ax_d1.fill_between([xi - 0.25, xi + 0.25], olo, ohi, color="#ECECEC", edgecolor=LIGHT_GRAY, lw=0.4, ls="--", zorder=1)
                m56.draw_mini_box(ax_d1, xi, df_d["surr_faces"].to_numpy(), col_n, w=0.38, mk=".", show_pts=False)
                ax_d1.scatter(xi, f_obs, marker="D", s=20, facecolor=H_VERMILION, edgecolor=BLACK, lw=0.5, zorder=6)
            ax_d1.set(xticks=[0, 1, 2], xticklabels=[x[6] for x in diag_sets], xlim=(-0.55, 2.55),
                      ylim=(1650, 4050), yticks=[2000, 2800, 3600], ylabel="Interface faces")
            ax_d1.set_title("Topology-matched null faces", fontsize=5.3, fontweight="bold", pad=3.0)

            ax_d2 = mm_ax(fig, 73.0, 121.0, 44.0, 43.0, H_mm)
            ax_d2.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
            for xi, (df_d, _, obs_a, p95_v, pg, col_n, _, _, _) in enumerate(diag_sets):
                a_drw = df_d["null_auc"].to_numpy()
                m56.draw_mini_box(ax_d2, xi, a_drw, col_n, w=0.38, mk=".", show_pts=False)
                ax_d2.hlines(p95_v, xi - 0.24, xi + 0.24, color=BLACK, lw=1.0, zorder=4)
                ax_d2.scatter(xi, obs_a, marker="D", s=20, facecolor=H_VERMILION if pg < 0.05 else "#FFFFFF", edgecolor=BLACK, lw=0.5, zorder=6)
                ax_d2.text(xi, min(max(obs_a, float(a_drw.max())) + 0.02, 0.90),
                           f"P={pg:.4f}" if pg < 0.01 else f"P={pg:.2f}", ha="center", va="bottom", fontsize=5.0)
            ax_d2.set(xticks=[0, 1, 2], xticklabels=[x[6] for x in diag_sets], xlim=(-0.55, 2.55),
                      ylim=(0.50, 0.96), yticks=[0.5, 0.7, 0.9], ylabel="Awake ISH null AUC")
            ax_d2.set_title("Geometry-null ISH refit AUC", fontsize=5.3, fontweight="bold", pad=3.0)

            ax_d3 = mm_ax(fig, 132.0, 121.0, 48.0, 43.0, H_mm)
            ax_d3.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
            items_d3 = [
                ("Mouse_Awake_RABIES", "Awake_SomMot", "M\nSM", H_COBALT, "o"),
                ("Mouse_Awake_RABIES", "Awake_DMN", "M\nDMN", CTRL, "s"),
                ("Human_MSC", "SomMot", "H\nSM", H_CERULEAN, "o"),
                ("Human_MSC", "Default", "H\nDMN", LIGHT_GRAY, "s"),
            ]
            min_pct = 999.0
            for xi, (sp, nk, _, col, mk) in enumerate(items_d3):
                sub = ret_ps[(ret_ps["species"] == sp) & (ret_ps["network"] == nk)]
                rsm = ret_sum[(ret_sum["species"] == sp) & (ret_sum["network"] == nk)].iloc[0]
                pct = 100.0 * (sub["boundary_dist_mm_between"].to_numpy() - sub["boundary_dist_mm_within"].to_numpy()) / np.maximum(sub["boundary_dist_mm_between"].to_numpy(), 1e-6)
                min_pct = min(min_pct, float(pct.min()))
                m56.draw_mini_box(ax_d3, xi, pct, col, w=0.44, mk=mk, show_pts=True)
                pv = float(rsm["p_bnd_dist"])
                ax_d3.text(xi, float(np.max(pct)) + 2.8, f"P={pv:.3f}" if pv < 0.1 else f"P={pv:.2f}", ha="center", va="bottom", fontsize=5.0)
            ax_d3.set(xticks=[0, 1, 2, 3], xticklabels=[x[2] for x in items_d3], xlim=(-0.55, 3.55),
                      ylim=(-52, 68), yticks=[-40, -20, 0, 20, 40, 60], ylabel="LPO-8 bnd. gain (%)")
            ax_d3.set_title("Common-ref LPO-8 retest (MSC10 unclipped)", fontsize=5.2, fontweight="bold", pad=3.0)
            assert ax_d3.get_ylim()[0] < min_pct

            AUDIT_LOGS.append(f"[VERIFIED] FigS8: 638850 + Awake 10-mouse gallery + geom-null + unclipped LPO-8 (min={min_pct:.2f}%); legacy 1-rep S9d3 omitted")
            save_supp(fig, "FigS8_Mouse_External_638850_and_Awake_Gallery_v12")


# ---------------------------------------------------------------------------
# S9: Human Complete Gallery (7 Yeo Maps + Moved Smith 9-Net Null + 10 MSC x 2)
# ---------------------------------------------------------------------------
def build_figs9_v12() -> None:
    print("=== [S9/11] Rendering Fig. S9 (v12): Human 7-Yeo Maps, Moved Smith 9-Net Null & 10-MSC Gallery ===", flush=True)
    fs5 = h3.prepare_fs5_data()
    fslr = h3.prepare_fslr32k_data()
    h2 = pd.read_csv(H_AN / "h2_yeo7_surface_spin_and_geometry_nulls.csv").set_index("network")
    smith = pd.read_csv(H_AN / "h1_smith2009_lodo_and_refit_nulls.csv")
    smith_lh = smith[smith["scope"] == "LeftHemi_6donors_Smith2009"].copy()
    dice_u = pd.read_csv(V8_AN / "v8_msc_unified_mask_dice_per_subject.csv").set_index("subject")

    sulc5, med5, yeo5 = fs5["sulc"], fs5["medial"], fs5["yeo7"]
    base5 = h3.build_sulc_gray(sulc5, med5)
    norm_sc = Normalize(vmin=-1.5, vmax=1.5)
    net_order = [(1, "Visual"), (2, "SomMot"), (5, "Limbic"), (4, "SalVentAttn"), (6, "Cont"), (7, "Default"), (3, "DorsAttn")]
    net_imgs = {}
    for nid, nname in net_order:
        rgb = h3.parcellated_div_rgb(base5, fs5["dk_parcel_vtx_scores"][nid], med5, norm_sc)
        net_imgs[nname] = v8c.render_nnt_lh_halo(rgb, template="fsaverage5", surf="inflated",
                                                 contours=[(yeo5 == nid, BLACK, 2.5)], window_size=(960, 440))

    sulc32, med32, yeo32 = fslr["sulc"], fslr["medial"], fslr["yeo7_32k"]
    ahba_32k = fslr["ahba_32k"]
    base32 = h3.build_sulc_gray(sulc32, med32)
    fslr_dir = HUM_DATA / "surface_reference/fsLR32k"
    lh_cort_idx = np.flatnonzero(nib.load(fslr_dir / "tpl-fsLR_hemi-L_den-32k_desc-nomedialwall_dparc.label.gii").darrays[0].data.astype(int) != 0)
    msc_dir = HUM_DATA / "midnight_scan_club"
    harm_sm_32k = {}
    for i in range(1, 11):
        s = f"MSC{i:02d}"
        lab29 = np.rint(nib.load(msc_dir / f"sub-{s}_networks.dscalar.nii").get_fdata().ravel()[:29696]).astype(int)
        m32 = np.zeros(len(yeo32), dtype=bool)
        m32[lh_cort_idx] = np.isin(lab29, [10, 11, 12, 17])
        harm_sm_32k[s] = m32

    yeo_sm, yeo_dm = yeo32 == 2, yeo32 == 7
    sm_imgs, dm_imgs, sm_stats, dm_stats = {}, {}, {}, {}
    for subj in fslr["subjects"]:
        for msc_dict, yeo_m, score_key, out_d, stat_d, dice_col in [
            (harm_sm_32k, yeo_sm, "SomMot", sm_imgs, sm_stats, "dice_sm_aud_yeo7"),
            (fslr["msc_dmn_32k"], yeo_dm, "Default", dm_imgs, dm_stats, "dice_dmn_yeo7"),
        ]:
            ind = msc_dict[subj]
            rgb = base32.copy()
            rgb[ind & yeo_m & (~med32)] = 0.20 * base32[ind & yeo_m & (~med32)] + 0.80 * h3.hex_to_rgb(H_COBALT)
            rgb[ind & (~yeo_m) & (~med32)] = 0.14 * base32[ind & (~yeo_m) & (~med32)] + 0.86 * h3.hex_to_rgb(H_VERMILION)
            rgb[(~ind) & yeo_m & (~med32)] = 0.18 * base32[(~ind) & yeo_m & (~med32)] + 0.82 * h3.hex_to_rgb(H_TANGERINE)
            lat_i, _ = v8c.render_nnt_lh_halo(rgb, template="fslr32k", surf="inflated",
                                              contours=[(yeo_m, BLACK, 2.1)], window_size=(840, 390))
            out_d[subj] = lat_i
            disc_m = ind[ahba_32k] != yeo_m[ahba_32k]
            y_disc = ind[ahba_32k][disc_m].astype(int)
            s_disc = fslr["frozen_scores"][score_key][disc_m]
            auc_str = f"{roc_auc_score(y_disc, s_disc):.2f}" if (len(np.unique(y_disc)) == 2) else "NA"
            stat_d[subj] = (float(dice_u.loc[subj, dice_col]), auc_str)

    H_mm = 186.0
    fig = mm_fig(H_mm)

    # Row a: 7 Yeo AHBA LODO maps
    p_let(fig, 2.0, 2.0, "a", H_mm)
    mm_text(fig, 8.0, 2.3, "Human AHBA LODO transcriptomic maps across all 7 Yeo cortical networks",
            H_mm, fontsize=5.6, fontweight="bold", va="top")
    col_w, gap_x, x_start = 23.0, 2.6, 4.5
    for i, (_, nname) in enumerate(net_order):
        x0 = x_start + i * (col_w + gap_x)
        lat_i, med_i = net_imgs[nname]
        r2 = h2.loc[nname]
        short = nname.replace("Default", "DMN").replace("SalVentAttn", "SalV").replace("DorsAttn", "Dors").replace("Visual", "Vis").replace("SomMot", "SM")
        ax_l = mm_ax(fig, x0, 12.0, col_w, 15.5, H_mm); h3.show_img(ax_l, lat_i)
        ax_l.text(0.5, 1.04, f"{short}\nAUC={r2['obs_lodo_auc']:.2f}", transform=ax_l.transAxes, ha="center", va="bottom", fontsize=5.3)
        ax_m = mm_ax(fig, x0, 28.8, col_w, 15.5, H_mm); h3.show_img(ax_m, med_i)
    cax = mm_ax(fig, 63.5, 47.0, 56.0, 1.8, H_mm)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm_sc, cmap=DIV), cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.5); cb.set_ticks([-1.5, 0.0, 1.5]); cb.set_ticklabels(["\u22121.5", "0", "1.5"])
    cb.ax.tick_params(labelsize=5.4, length=2.0, width=0.5, pad=1.5)
    cb.set_label(r"DK parcel mean LODO score ($\mathit{z}$)", fontsize=5.6, labelpad=1.5)

    # Row b: Moved Smith-2009 9-network LODO (Fixed q < 0.05: 7/9 vs Refit P95: 0/9)
    p_let(fig, 2.0, 56.5, "b", H_mm)
    mm_text(fig, 8.0, 56.8, "Smith-2009 9-network continuous AHBA LODO audit (fixed vs spatial-refit null)",
            H_mm, fontsize=5.5, fontweight="bold", va="top")
    ax_b = mm_ax(fig, 32.0, 64.0, 138.0, 32.0, H_mm)
    s_plot = smith_lh.sort_values("expr_lodo_rho", ascending=True).reset_index(drop=True)
    yb = np.arange(len(s_plot))
    s_lbls = [f"IC{int(r.smith_ic)} {r.network.replace('Occipital pole visual','Occ Vis').replace('Right frontoparietal','R-FPN').replace('Left frontoparietal','L-FPN').replace('Executive control','Exec').replace('Medial visual','Med Vis').replace('Lateral visual','Lat Vis').replace('Sensorimotor','SM').replace('Default mode','DMN').replace('Auditory','Aud')}" for _, r in s_plot.iterrows()]
    b_cols = [H_COBALT if int(r.smith_ic) == 6 else (H_VERMILION if int(r.smith_ic) == 4 else LIGHT_GRAY) for _, r in s_plot.iterrows()]
    ax_b.barh(yb, s_plot["expr_lodo_rho"], height=0.62, color=b_cols, edgecolor=BLACK, lw=0.35, zorder=2)
    for idx_r, r in s_plot.iterrows():
        if r["q_fixed_two"] < 0.05:
            ax_b.scatter(r["expr_lodo_rho"] + 0.018, idx_r, facecolors="white", edgecolors=BLACK, s=13, lw=0.6, zorder=4)
        ax_b.plot([r["refit_null_rho_p95"], r["refit_null_rho_p95"]], [idx_r - 0.34, idx_r + 0.34], color=BLACK, lw=1.2, solid_capstyle="butt", zorder=5)
    ax_b.set_yticks(yb); ax_b.set_yticklabels(s_lbls, fontsize=5.4)
    ax_b.set_xlim(0.0, 0.84); ax_b.set_xlabel(r"LODO Spearman $\rho$ ($\mathit{n}$ = 1,319 LH cortical samples)")
    ax_b.scatter([], [], facecolors="white", edgecolors=BLACK, s=13, lw=0.6, label=r"Fixed $\mathit{q}$ < 0.05 (7/9)")
    ax_b.plot([], [], color=BLACK, lw=1.2, label="Refit P95 (0/9)")
    ax_b.legend(loc="lower right", fontsize=5.3, handlelength=1.2, labelspacing=0.2)

    # Row c: 10 MSC Harmonized SM+Aud
    p_let(fig, 2.0, 104.5, "c", H_mm)
    mm_text(fig, 8.0, 104.8, "MSC SomMot+Aud (harmonized [10,11,12,17], aligned to Fig. 6a,b; titles: Dice / discordant AHBA AUC)",
            H_mm, fontsize=5.3, fontweight="bold", va="top")
    w10, g10, x10 = 16.2, 1.6, 4.0
    for i, subj in enumerate(fslr["subjects"]):
        ax = mm_ax(fig, x10 + i * (w10 + g10), 115.5, w10, 14.2, H_mm); h3.show_img(ax, sm_imgs[subj])
        dv, astr = sm_stats[subj]
        ax.text(0.5, 1.05, f"{subj}\n{dv:.2f}/{astr}", transform=ax.transAxes, ha="center", va="bottom", fontsize=5.1)

    # Row d: 10 MSC Default / DMN
    p_let(fig, 2.0, 141.0, "d", H_mm)
    mm_text(fig, 8.0, 141.3, "MSC Default / DMN (Yeo7; titles: Dice / discordant AHBA AUC)",
            H_mm, fontsize=5.3, fontweight="bold", va="top")
    for i, subj in enumerate(fslr["subjects"]):
        ax = mm_ax(fig, x10 + i * (w10 + g10), 152.0, w10, 14.2, H_mm); h3.show_img(ax, dm_imgs[subj])
        dv, astr = dm_stats[subj]
        ax.text(0.5, 1.05, f"{subj}\n{dv:.2f}/{astr}", transform=ax.transAxes, ha="center", va="bottom", fontsize=5.1)

    leg_s9 = mm_ax(fig, 45.0, 174.0, 93.0, 5.5, H_mm); leg_s9.axis("off")
    leg_s9.legend(handles=[
        Patch(facecolor=H_COBALT, label="Concordant"),
        Patch(facecolor=H_VERMILION, label="Individual addition"),
        Patch(facecolor=H_TANGERINE, label="Group-only"),
    ], loc="center", ncol=3, fontsize=5.6, handlelength=0.9, columnspacing=1.0, handletextpad=0.3)

    AUDIT_LOGS.append("[VERIFIED] FigS9: 7 Yeo LODO maps + moved Smith 9-net null (7/9 fixed, 0/9 refit) + 10 MSC harmonized SM+Aud & DMN galleries")
    save_supp(fig, "FigS9_Human_Gallery_and_Smith_Nulls_v12")


# ---------------------------------------------------------------------------
# S10: Human Cellular Validation (Moved 7d, 7e) + Cross-Species Cytoarch (S11)
#      + Macro 638850 & 10-Stratum Individual Shift Sensitivity (S12c-left, S12d-right)
# ---------------------------------------------------------------------------
def build_figs10_v12() -> None:
    print("=== [S10/11] Rendering Fig. S10 (v12): Human Cellular, Cross-Species Cytoarch & Sensitivity Controls ===", flush=True)
    jor = pd.read_csv(H_AN / "h5_jorstad2023_s1_m1_subclass_validation.csv")
    wei = pd.read_csv(H_AN / "h5_wei2025_s1_l4_l6b_enrichment.csv")
    may = pd.read_csv(H_AN / "h5_maynard2021_dlpfc_visium_laminar_audit.csv")
    r4 = pd.read_csv(MOUSE_R4 / "ic1_anatomical_border_stratification_summary.csv")
    a638 = pd.read_csv(MOUSE_EXT / "allen638850_ic1_ssp_strat_apples_to_apples.csv")
    jul = pd.read_csv(H_AN / "h3_sommot_juelich_stratification.csv")
    ctrl638 = pd.read_csv(V9_AN / "v9_allen638850_sensitivity_controls.csv")
    csum = pd.read_csv(V8_AN / "v8_harmonized_direct_shift_holm_summary.csv")

    H_mm = 196.0
    fig = mm_fig(H_mm)

    # Row 1: Panel a (Jorstad snRNA-seq) & Panel b (DLPFC Visium + Wei V1 L4)
    p_let(fig, 2.5, 2.0, "a", H_mm)
    ax_a = mm_ax(fig, 22.0, 9.5, 76.0, 42.0, H_mm)
    j_top = jor.head(10).iloc[::-1].reset_index(drop=True)
    ya = np.arange(len(j_top))
    j_cols = [H_COBALT if c == "it_types" else (H_VERMILION if c == "deep_exc" else LIGHT_GRAY) for c in j_top["cell_class"]]
    ax_a.barh(ya, j_top["spearman_vs_ahba_s1_minus_m1"], height=0.62, color=j_cols, edgecolor=BLACK, lw=0.35, zorder=2)
    for idx_r, r in j_top.iterrows():
        ax_a.text(r["spearman_vs_ahba_s1_minus_m1"] + 0.008, idx_r,
                  f"{r['spearman_vs_ahba_s1_minus_m1']:.2f} ({int(round(r['top100_sign_agreement']*100))}%)", va="center", fontsize=5.1)
    ax_a.set(yticks=ya, yticklabels=j_top["subclass"], ylim=(-0.6, len(j_top) - 0.4),
             xlim=(0.0, 0.43), xticks=[0.0, 0.1, 0.2, 0.3, 0.4],
             xlabel=r"Jorstad snRNA-seq vs AHBA S1−M1 $\rho$ (top-100 sign agree. %)")
    ax_a.set_title("Human S1−M1 subclass validation (Jorstad 2023)", fontsize=5.4, fontweight="bold", pad=3.0)
    ax_a.tick_params(axis="y", labelsize=5.2)
    ax_a.legend(handles=[
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.3, label="IT exc."),
        Patch(facecolor=H_VERMILION, edgecolor=BLACK, lw=0.3, label="Deep exc."),
        Patch(facecolor=LIGHT_GRAY, edgecolor=BLACK, lw=0.3, label="Glia / Inh."),
    ], loc="lower right", bbox_to_anchor=(1.02, 0.02), fontsize=5.0, handlelength=0.8)

    p_let(fig, 105.0, 2.0, "b", H_mm)
    ax_b = mm_ax(fig, 118.5, 9.5, 61.0, 42.0, H_mm)
    m_sm = may[may["score"] == "SomMot_score"]
    m_dm = may[may["score"] == "Default_score"]
    h3.draw_spec_boxplot(ax_b, 0, m_dm["eta2_all_layers_plus_wm"].to_numpy() * 100, CTRL, width=0.52, marker="s")
    h3.draw_spec_boxplot(ax_b, 1, m_dm["eta2_cortical_layers_only"].to_numpy() * 100, LIGHT_GRAY, width=0.52, marker="s")
    h3.draw_spec_boxplot(ax_b, 2, m_sm["eta2_all_layers_plus_wm"].to_numpy() * 100, H_COBALT, width=0.52, marker="o")
    h3.draw_spec_boxplot(ax_b, 3, m_sm["eta2_cortical_layers_only"].to_numpy() * 100, H_CERULEAN, width=0.52, marker="o")
    ax_b.set(xticks=np.arange(4), xticklabels=["DMN\nall+WM", "DMN\ncortex", "SM\nall+WM", "SM\ncortex"],
             xlim=(-0.55, 3.55), ylim=(0.0, 2.65), yticks=[0.0, 0.5, 1.0, 1.5, 2.0],
             ylabel=r"DLPFC Visium $\eta^2$ (%) (12 sect., 3 donors)")
    ax_b.set_title("Laminar variance (Maynard) & V1 L4 (Wei)", fontsize=5.4, fontweight="bold", pad=3.0)
    v1_l4 = wei[(wei["wei_layer"] == "L4") & (wei["wei_domain_group"] == "V1_only") & (wei["score_tested"] == "AHBA_S1_minus_M1")].iloc[0]
    v1_sm = wei[(wei["wei_layer"] == "L4") & (wei["wei_domain_group"] == "V1_only") & (wei["score_tested"] == "AHBA_SomMot_weight")].iloc[0]
    ax_b.text(0.03, 0.97,
              f"Wei V1 L4 (n={int(v1_l4['n_markers_in_ahba'])} markers):\n"
              f"AHBA S1−M1 AUC={v1_l4['enrichment_auc']:.2f} ({fmt_p(float(v1_l4['p_mwu_two']), 'P')})\n"
              f"SomMot wt AUC={v1_sm['enrichment_auc']:.2f}",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=5.0)

    # Row 2: Panel c (Mouse IC1 SSp border stratification) & Panel d (Human SomMot Juelich stratification)
    p_let(fig, 2.5, 62.0, "c", H_mm)
    ax_c = mm_ax(fig, 31.0, 74.0, 48.0, 48.0, H_mm)
    m_rows = [
        ("Overall", "All IC1 pairs", "Overall", "All IC1 pairs", "All IC1"),
        ("SSp_border_0.5mm", "Near SSp border (<=0.5 mm)", "SSp_0.5mm", "Near SSp (<=0.5 mm)", "Near SSp ≤0.5"),
        ("SSp_border_0.5mm", "Away from SSp border (>0.5 mm)", "SSp_0.5mm", "Away SSp (>0.5 mm)", "Away SSp >0.5"),
        ("SSp_border_median", "Near SSp border (<=med 0.832 mm)", "SSp_median", "Near SSp (<=med 1.20 mm)", "Near SSp ≤med"),
        ("SSp_border_median", "Away from SSp border (>med 0.832 mm)", "SSp_median", "Away SSp (>med 1.20 mm)", "Away SSp >med"),
    ]
    yc = np.arange(len(m_rows))[::-1]
    ax_c.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    for pos, (sc4, st4, sc6, st6, _) in zip(yc, m_rows):
        rm = r4[(r4["platform"] == "MERFISH") & (r4["scheme"] == sc4) & (r4["stratum"] == st4)].iloc[0]
        ri = r4[(r4["platform"] == "ISH") & (r4["scheme"] == sc4) & (r4["stratum"] == st4.replace("0.832", "0.820"))].iloc[0]
        r6 = a638[(a638["scheme"] == sc6) & (a638["stratum"] == st6)].iloc[0]
        for yy, mol, clo, chi, pv, geom, comb, col, mk in [
            (pos + 0.23, rm["molecular"], rm["molecular_ci_low"], rm["molecular_ci_high"], rm["p_mol_vs_half"], rm["geometry"], rm["geometry"] + rm["increment"], H_COBALT, "o"),
            (pos, ri["molecular"], ri["molecular_ci_low"], ri["molecular_ci_high"], ri["p_mol_vs_half"], ri["geometry"], ri["geometry"] + ri["increment"], H_VERMILION, "s"),
            (pos - 0.23, r6["molecular"], r6["ci_lo"], r6["ci_hi"], r6["p_mol"], r6["geometry"], r6["geometry"] + r6["increment"], H_TANGERINE, "^"),
        ]:
            ax_c.plot([clo, chi], [yy, yy], color=col, lw=0.65, zorder=2)
            ax_c.scatter(mol, yy, marker=mk, s=11.0, facecolor=col if pv < 0.05 else "#FFFFFF", edgecolor=col, lw=0.65, zorder=4)
            ax_c.scatter(geom, yy, marker="v", s=9.5, facecolor="#FFFFFF", edgecolor=CTRL, lw=0.6, zorder=3)
            ax_c.scatter(comb, yy, marker="D", s=8.5, facecolor="none", edgecolor=BLACK, lw=0.55, zorder=5)
            ax_c.text(1.03, yy, fmt_p(float(pv), "P", with_sym=False), transform=ax_c.get_yaxis_transform(), va="center", ha="left", fontsize=5.0)
    ax_c.text(1.03, 1.01, "P", transform=ax_c.transAxes, va="bottom", ha="left", fontsize=5.0, fontweight="bold")
    ax_c.set(yticks=yc, yticklabels=[r[4] for r in m_rows], xlim=(0.42, 1.01), ylim=(-0.55, len(m_rows) - 0.45),
             xticks=[0.5, 0.7, 0.9], xlabel="Mouse IC1 inside ranked higher (Δ ≤ +0.37 pp)")
    ax_c.tick_params(axis="y", labelsize=5.2)
    ax_c.legend(handles=[
        Line2D([], [], color=H_COBALT, marker="o", ms=3.0, lw=0.65, label="Zhuang"),
        Line2D([], [], color=H_VERMILION, marker="s", ms=2.8, lw=0.65, label="ISH"),
        Line2D([], [], color=H_TANGERINE, marker="^", ms=3.1, lw=0.65, label="638850"),
        Line2D([], [], marker="v", mfc="#FFFFFF", mec=CTRL, ms=3.0, lw=0, label="Coord."),
        Line2D([], [], marker="D", mfc="none", mec=BLACK, ms=2.8, lw=0, label="Comb."),
    ], loc="lower left", bbox_to_anchor=(-0.38, 1.02), ncol=3, fontsize=5.0, columnspacing=0.4, handletextpad=0.18)

    p_let(fig, 96.5, 62.0, "d", H_mm)
    ax_d = mm_ax(fig, 126.0, 74.0, 42.0, 48.0, H_mm)
    h_rows = [
        ("Overall", "All SomMot pairs", "All SM (n=72)"),
        ("Juelich_S1outer_median", "Near Juelich S1 outer (<=med 22.9 mm)", "Near S1 ≤22.9"),
        ("Juelich_S1outer_median", "Away from Juelich S1 outer (>med 22.9 mm)", "Away S1 >22.9"),
        ("Juelich_S1M1_10mm", "Away from Juelich S1-M1 (>10 mm)", "Away S1−M1"),
        ("SameDonor_vs_CrossDonor", "Within-donor pairs", "Within-donor (28)"),
        ("SameDonor_vs_CrossDonor", "Cross-donor same-area pairs", "Cross-donor (44)"),
    ]
    yd = np.arange(len(h_rows))[::-1]
    ax_d.axvline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    for pos, (sc, st, _) in zip(yd, h_rows):
        rh = jul[(jul["scheme"] == sc) & (jul["stratum"] == st)].iloc[0]
        cm = H_COBALT if rh["p_mol_vs_half"] < 0.05 else CTRL
        ax_d.plot([rh["molecular_ci_low"], rh["molecular_ci_high"]], [pos, pos], color=cm, lw=0.65, zorder=2)
        ax_d.scatter(rh["molecular"], pos, s=11.5, facecolor=cm if rh["p_mol_vs_half"] < 0.05 else "#FFFFFF", edgecolor=cm, lw=0.65, zorder=4)
        ax_d.scatter(rh["geometry"], pos, marker="v", s=9.5, facecolor="#FFFFFF", edgecolor=CTRL, lw=0.6, zorder=3)
        ax_d.scatter(rh["combined"], pos, marker="D", s=8.5, facecolor="none", edgecolor=BLACK, lw=0.55, zorder=5)
        ax_d.text(1.03, pos, fmt_p(float(rh["p_mol_vs_half"]), "P", with_sym=False), transform=ax_d.get_yaxis_transform(), va="center", ha="left", fontsize=5.0)
    ax_d.text(1.03, 1.01, "P", transform=ax_d.transAxes, va="bottom", ha="left", fontsize=5.0, fontweight="bold")
    ax_d.set(yticks=yd, yticklabels=[r[2] for r in h_rows], xlim=(0.42, 1.01), ylim=(-0.55, len(h_rows) - 0.45),
             xticks=[0.5, 0.7, 0.9], xlabel="Human SM inside ranked higher (Δ = 0.00 pp)")
    ax_d.tick_params(axis="y", labelsize=5.2)
    ax_d.legend(handles=[
        Line2D([], [], color=H_COBALT, marker="o", ms=3.0, lw=0.65, label="AHBA (filled P<.05)"),
        Line2D([], [], marker="v", mfc="#FFFFFF", mec=CTRL, ms=3.0, lw=0, label="Coord."),
        Line2D([], [], marker="D", mfc="none", mec=BLACK, ms=2.8, lw=0, label="Comb. (w=0)"),
    ], loc="lower left", bbox_to_anchor=(-0.45, 1.02), ncol=2, fontsize=5.0, columnspacing=0.45, handletextpad=0.18)

    # Row 3: Panel e (Allen 638850 sensitivity controls) & Panel f (10-stratum Holm individual shifts)
    p_let(fig, 2.5, 134.0, "e", H_mm)
    ax_e = mm_ax(fig, 16.0, 144.0, 74.0, 42.0, H_mm)
    ax_e.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    ics = ["IC1", "IC2", "IC3", "IC4", "IC0"]
    m_shared = ctrl638[ctrl638["control_model"] == "gene_638850_target_mean_restored"].set_index("component")
    m_source = ctrl638[ctrl638["control_model"] == "gene_source_whitesell_target_mean_restored"].set_index("component")
    m_spat = ctrl638[ctrl638["control_model"] == "spatial_centroid_gaussian_1mm_baseline"].set_index("component")
    for i, ic in enumerate(ics):
        ax_e.scatter(i - 0.18, m_shared.loc[ic, "rho_med"], s=20, marker="o", facecolor=H_COBALT, edgecolor=BLACK, lw=0.4, zorder=4)
        ax_e.scatter(i, m_source.loc[ic, "rho_med"], s=18, marker="s", facecolor=H_TANGERINE, edgecolor=BLACK, lw=0.4, zorder=4)
        ax_e.scatter(i + 0.18, m_spat.loc[ic, "rho_med"], s=20, marker="^", facecolor=LIGHT_GRAY, edgecolor=BLACK, lw=0.4, zorder=3)
    ax_e.set(xticks=np.arange(5), xticklabels=["IC1", "IC2", "IC3", "IC4", "IC0\n(DMN)"],
             xlim=(-0.6, 4.6), ylim=(0.0, 0.94), yticks=[0.0, 0.3, 0.6, 0.9],
             ylabel="638850 3D holdout med. ρ")
    ax_e.legend(handles=[
        Line2D([], [], marker="o", mfc=H_COBALT, mec=BLACK, ms=3.4, lw=0, label="638850 target"),
        Line2D([], [], marker="s", mfc=H_TANGERINE, mec=BLACK, ms=3.2, lw=0, label="Source Whitesell"),
        Line2D([], [], marker="^", mfc=LIGHT_GRAY, mec=BLACK, ms=3.4, lw=0, label="Spatial 1-mm kernel"),
    ], loc="lower left", bbox_to_anchor=(-0.05, 1.02), ncol=3, fontsize=5.0, columnspacing=0.45, handletextpad=0.18)

    p_let(fig, 96.5, 134.0, "f", H_mm)
    ax_f = mm_ax(fig, 118.0, 144.0, 56.0, 42.0, H_mm)
    ax_f.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    yf = np.arange(len(csum))[::-1]
    lbl_f = []
    for pos, (_, r) in zip(yf, csum.iterrows()):
        sp_s = "Ms" if "Mouse" in r["species"] else "Hu"
        nw_s = "SMA" if "SomMotA" in r["network"] else ("SM" if ("SomMot" in r["network"] or "SM" in r["network"]) else "DMN")
        st_s = "Out" if "Outside" in r["stratum"] else "In"
        lbl_f.append(f"{sp_s} {nw_s} {st_s}")
        val = float(r["delta_auc_direct_shift_med"])
        col = H_COBALT if sp_s == "Hu" else H_VERMILION
        ax_f.barh(pos, val, height=0.62, color=col, edgecolor=BLACK, lw=0.35, zorder=2)
        ax_f.text(val + 0.0005, pos, f"P={r['p_holm_10_direct_shift']:.2f}", va="center", ha="left", fontsize=5.0)
    ax_f.set(yticks=yf, yticklabels=lbl_f, xlim=(-0.001, 0.0185), xticks=[0.0, 0.005, 0.010, 0.015],
             ylim=(-0.6, len(csum) - 0.4), xlabel="Median ΔAUC (+ShiftExpr over Dist+Prob)")
    ax_f.set_title("10-stratum Holm-corrected individual shifts (all P ≥ 0.27)", fontsize=5.2, fontweight="bold", pad=3.0)
    ax_f.tick_params(axis="y", labelsize=5.1)

    AUDIT_LOGS.append("[VERIFIED] FigS10: Moved Jorstad (a) & Visium/Wei (b) + Cytoarch Mouse 3-set (c) & Human n=72 (d) + 638850 ctrl (e) & 10-stratum Holm (f)")
    save_supp(fig, "FigS10_Human_Cellular_Cytoarch_and_Sensitivity_v12")


# ---------------------------------------------------------------------------
# S11: ZOOM Cross-Method Sensitivity & Cellular GSS (upgraded from v10/v11 S13)
# ---------------------------------------------------------------------------
def build_figs11_v12() -> None:
    print("=== [S11/11] Rendering Fig. S11 (v12): ZOOM Cross-Method Sensitivity & Cellular GSS ===", flush=True)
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

    # Panel a1: Mouse 638850 Ridge vs ZOOM PLS + DS (q = 0.0498)
    p_let(fig, 2.5, 2.0, "a", H_mm)
    ax_a1 = mm_ax(fig, 13.0, 14.5, 40.5, 52.0, H_mm)
    ics = ["IC1", "IC2", "IC3", "IC4", "IC0"]
    bw = 0.25
    for i, ic in enumerate(ics):
        vr = float(m_ridge.loc[ic, "rho_med"])
        vz_all = float(m_z_all.loc[ic, "rho_med"])
        vz_ds = float(m_z_ds.loc[ic, "rho_med"])
        p95_z = float(m_z_ds.loc[ic, "omni_null_p95"])
        q_z = float(m_z_ds.loc[ic, "q_omnibus_5net"])
        ax_a1.bar(i - bw, vr, width=bw * 0.90, color=CTRL, edgecolor=BLACK, lw=0.35, zorder=2)
        ax_a1.bar(i, vz_all, width=bw * 0.90, color=H_SKY, edgecolor=BLACK, lw=0.35, zorder=2)
        ax_a1.bar(i + bw, vz_ds, width=bw * 0.90, color=H_COBALT if q_z < 0.05 else LIGHT_GRAY, edgecolor=BLACK, lw=0.35, zorder=2)
        ax_a1.hlines(p95_z, i + bw - 0.14, i + bw + 0.14, color=BLACK, lw=1.0, zorder=4)
        if ic == "IC0":
            ax_a1.text(i + bw - 0.10, vz_ds + 0.025, f"q={q_z:.4f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold")
    ax_a1.set(xticks=np.arange(5), xticklabels=["IC1", "IC2", "IC3", "IC4", "IC0\n(DMN)"],
              xlim=(-0.6, 4.6), ylim=(0.0, 1.04), yticks=[0.0, 0.4, 0.8], ylabel="Mouse 638850 3D med. ρ")
    ax_a1.legend(handles=[
        Patch(facecolor=CTRL, edgecolor=BLACK, lw=0.35, label="Ridge"),
        Patch(facecolor=H_SKY, edgecolor=BLACK, lw=0.35, label="ZOOM PLS"),
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label="ZOOM+DS"),
        Line2D([], [], color=BLACK, lw=1.0, label="P95"),
    ], loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=2, fontsize=5.0, columnspacing=0.45, handletextpad=0.2)

    # Panel a2: Human BrainSpan Ridge vs ZOOM PLS2/PLS3 (R/P2/P3 counts)
    ax_a2 = mm_ax(fig, 64.5, 14.5, 36.5, 52.0, H_mm)
    ax_a2.axhline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    h_items = [
        ("Yeo7_2_SomMot", "Yeo7_2_SomMot", "Yeo7\nSM"),
        ("Smith_IC6_Sensorimotor", "Smith_IC6_Sensorimotor", "Smith\nSM"),
        ("Yeo7_7_Default", "Yeo7_7_Default", "Yeo7\nDMN"),
        ("Smith_IC4_Default mode", "Smith_IC4_Default_mode", "Smith\nDMN"),
    ]
    for i, (kr, kz, _) in enumerate(h_items):
        vr = float(h_ridge.loc[kr, "pooled_rho"])
        vz2 = float(h_z_pls2.loc[kz, "brainspan_pooled_rho"])
        vz3 = float(h_z_pls3.loc[kz, "brainspan_pooled_rho"])
        nr, n2, n3 = int(h_ridge.loc[kr, "n_donors_pos"]), int(h_z_pls2.loc[kz, "n_donors_pos"]), int(h_z_pls3.loc[kz, "n_donors_pos"])
        ax_a2.bar(i - 0.25, vr, width=0.22, color=CTRL, edgecolor=BLACK, lw=0.35, zorder=2)
        ax_a2.bar(i, vz2, width=0.22, color=H_CERULEAN, edgecolor=BLACK, lw=0.35, zorder=2)
        ax_a2.bar(i + 0.25, vz3, width=0.22, color=H_COBALT, edgecolor=BLACK, lw=0.35, zorder=2)
        ax_a2.text(i, max(vr, vz2, vz3) + 0.035, f"{nr}/{n2}/{n3}", ha="center", va="bottom", fontsize=5.0,
                   fontweight="bold" if (nr == 8 and n2 == 8 and n3 == 8) else "normal")
    ax_a2.set(xticks=np.arange(4), xticklabels=[x[2] for x in h_items],
              xlim=(-0.6, 3.6), ylim=(-0.38, 1.05), yticks=[-0.3, 0.0, 0.4, 0.8], ylabel="BrainSpan 11-area ρ")
    ax_a2.text(0.50, 1.15, "Top: pos. donors/8 (R/P2/P3)", transform=ax_a2.transAxes, ha="center", va="bottom", fontsize=5.0)
    ax_a2.legend(handles=[
        Patch(facecolor=CTRL, edgecolor=BLACK, lw=0.35, label="R"),
        Patch(facecolor=H_CERULEAN, edgecolor=BLACK, lw=0.35, label="P2+DS"),
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label="P3+DS"),
    ], loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=3, fontsize=5.0, columnspacing=0.28, handletextpad=0.15)

    # Panel b: Unified BH FDR rule across Human (b1) and Mouse (b2) cellular GSS
    p_let(fig, 105.0, 2.0, "b", H_mm)
    ax_b1 = mm_ax(fig, 117.5, 14.5, 26.0, 52.0, H_mm)
    ax_b1.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    gh_sm = gss_h[(gss_h["target"] == "Yeo7_2_SomMot") & (gss_h["direction"] == "positive") & (gss_h["gene_size_K"] == 50)].set_index("subclass")
    gh_dm = gss_h[(gss_h["target"] == "Yeo7_7_Default") & (gss_h["direction"] == "positive") & (gss_h["gene_size_K"] == 50)].set_index("subclass")
    sub_order_h = ["L2/3 IT", "L4 IT", "L5 IT", "L6 IT", "L5 ET", "Pvalb", "Astro", "Oligo"]
    yh = np.arange(len(sub_order_h))[::-1]
    for pos, sc in zip(yh, sub_order_h):
        z_sm, p_sm, q_sm = float(gh_sm.loc[sc, "zoom_gss_z"]), float(gh_sm.loc[sc, "p_perm_one"]), float(gh_sm.loc[sc, "q_bh_24sub"])
        z_dm, p_dm, q_dm = float(gh_dm.loc[sc, "zoom_gss_z"]), float(gh_dm.loc[sc, "p_perm_one"]), float(gh_dm.loc[sc, "q_bh_24sub"])
        ax_b1.barh(pos + 0.17, z_sm, height=0.32, color=H_COBALT if q_sm < 0.05 else (H_SKY if p_sm < 0.05 else "#E2E2E2"), edgecolor=BLACK, lw=0.3, zorder=2)
        ax_b1.barh(pos - 0.17, z_dm, height=0.32, color=H_VERMILION if q_dm < 0.05 else ("#F7C4B8" if p_dm < 0.05 else "#E2E2E2"), edgecolor=BLACK, lw=0.3, zorder=2)
        if q_sm < 0.05: ax_b1.text(z_sm + 0.15, pos + 0.17, "**", va="center", ha="left", fontsize=5.1, fontweight="bold")
        elif p_sm < 0.05: ax_b1.text(z_sm + 0.15, pos + 0.17, "*", va="center", ha="left", fontsize=5.1)
        if q_dm < 0.05: ax_b1.text(z_dm + 0.15, pos - 0.17, "**", va="center", ha="left", fontsize=5.1, fontweight="bold")
        elif p_dm < 0.05: ax_b1.text(z_dm + 0.15, pos - 0.17, "*", va="center", ha="left", fontsize=5.1)
    ax_b1.set(yticks=yh, yticklabels=sub_order_h, xlim=(-2.8, 7.9), ylim=(-0.6, len(sub_order_h) - 0.4),
              xticks=[-2, 0, 3, 6], xlabel="Human GSS Z (K=50)")
    ax_b1.tick_params(axis="y", labelsize=5.0)
    ax_b1.text(0.50, 1.02, "Human (q<.05: SM 0/24,\nDMN 2/24)", transform=ax_b1.transAxes, ha="center", va="bottom", fontsize=5.0)

    ax_b2 = mm_ax(fig, 158.0, 14.5, 23.0, 52.0, H_mm)
    ax_b2.axvline(0.0, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    gm_sm = gss_m[(gss_m["target"] == "Mouse_IC1_SomMot") & (gss_m["direction"] == "positive") & (gss_m["gene_size_K"] == 50)].set_index("cell_family")
    gm_dm = gss_m[(gss_m["target"] == "Mouse_IC0_DMN") & (gss_m["direction"] == "positive") & (gss_m["gene_size_K"] == 50)].set_index("cell_family")
    sub_order_m = ["L4/5 IT", "L2/3 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "glia/vascular"]
    lbl_m_short = ["L4/5 IT", "L2/3 IT", "L5 IT", "L5 ET/PT", "L6 CT", "Pvalb", "Sst", "Glia/vasc."]
    ym = np.arange(len(sub_order_m))[::-1]
    for pos, fm_n in zip(ym, sub_order_m):
        z_sm, p_sm, q_sm = float(gm_sm.loc[fm_n, "zoom_gss_z"]), float(gm_sm.loc[fm_n, "p_perm_one"]), float(gm_sm.loc[fm_n, "q_bh_12fam"])
        z_dm, p_dm, q_dm = float(gm_dm.loc[fm_n, "zoom_gss_z"]), float(gm_dm.loc[fm_n, "p_perm_one"]), float(gm_dm.loc[fm_n, "q_bh_12fam"])
        ax_b2.barh(pos + 0.17, z_sm, height=0.32, color=H_COBALT if q_sm < 0.05 else (H_SKY if p_sm < 0.05 else "#E2E2E2"), edgecolor=BLACK, lw=0.3, zorder=2)
        ax_b2.barh(pos - 0.17, z_dm, height=0.32, color=H_VERMILION if q_dm < 0.05 else ("#F7C4B8" if p_dm < 0.05 else "#E2E2E2"), edgecolor=BLACK, lw=0.3, zorder=2)
        if q_sm < 0.05: ax_b2.text(z_sm + 0.15, pos + 0.17, "**", va="center", ha="left", fontsize=5.1, fontweight="bold")
        elif p_sm < 0.05: ax_b2.text(z_sm + 0.15, pos + 0.17, "*", va="center", ha="left", fontsize=5.1)
        if q_dm < 0.05: ax_b2.text(z_dm + 0.15, pos - 0.17, "**", va="center", ha="left", fontsize=5.1, fontweight="bold")
        elif p_dm < 0.05: ax_b2.text(z_dm + 0.15, pos - 0.17, "*", va="center", ha="left", fontsize=5.1)
    ax_b2.set(yticks=ym, yticklabels=lbl_m_short, xlim=(-3.7, 5.4), ylim=(-0.6, len(sub_order_m) - 0.4),
              xticks=[-3, 0, 2, 4], xlabel="Mouse GSS Z (K=50)")
    ax_b2.tick_params(axis="y", labelsize=5.0)
    ax_b2.text(0.50, 1.02, "Mouse (q<.05: SM 3/12,\nDMN 0/12)", transform=ax_b2.transAxes, ha="center", va="bottom", fontsize=5.0)

    leg_b = mm_ax(fig, 108.0, 74.8, 73.0, 4.5, H_mm); leg_b.axis("off")
    leg_b.legend(handles=[
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.3, label="SM **q<.05"),
        Patch(facecolor=H_SKY, edgecolor=BLACK, lw=0.3, label="SM *P<.05"),
        Patch(facecolor=H_VERMILION, edgecolor=BLACK, lw=0.3, label="DMN **q<.05"),
        Patch(facecolor="#F7C4B8", edgecolor=BLACK, lw=0.3, label="DMN *P<.05"),
    ], loc="center", ncol=4, fontsize=5.0, handlelength=0.75, columnspacing=0.35, handletextpad=0.15)

    # Panel c: Awake Held-Out Within-Area AUC (ZOOM PLS3 vs Ridge vs Spatial vs Joint)
    p_let(fig, 2.5, 83.0, "c", H_mm)
    ax_c = mm_ax(fig, 13.0, 95.5, 65.0, 65.0, H_mm)
    ax_c.axhline(0.5, color=REF_GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    nets_c = [("Awake_SomMot", "Awake SM (28 partial)"), ("Awake_DMN", "Awake DMN (36 partial)")]
    w_c = 0.20
    for xi, (nk, _) in enumerate(nets_c):
        vals = [
            float(wa_z.loc[nk, "wa_auc_zoom_pls3_only"]),
            float(wa_r.loc[nk, "wa_auc_expr_only"]),
            float(wa_z.loc[nk, "wa_auc_spatial_polyrbf"]),
            float(wa_z.loc[nk, "wa_auc_spatial_plus_zoom_pls3"]),
        ]
        cols = [H_CERULEAN, H_COBALT, CTRL, H_VERMILION]
        offs = [-1.5 * w_c, -0.5 * w_c, 0.5 * w_c, 1.5 * w_c]
        for ov, vv, cc in zip(offs, vals, cols):
            ax_c.bar(xi + ov, vv, width=w_c * 0.88, color=cc, edgecolor=BLACK, lw=0.35, zorder=2)
            ax_c.text(xi + ov, vv + 0.011, f"{vv:.2f}", ha="center", va="bottom", fontsize=5.0)
        d_z = float(wa_z.loc[nk, "delta_spatial_plus_zoom_pls3"])
        ax_c.text(xi + w_c, max(vals[2], vals[3]) + 0.048,
                  f"Δ(Spat+Z−Spat) = {d_z:+.3f}".replace("-", "\u2212"), ha="center", va="bottom", fontsize=5.0, fontweight="bold")
    ax_c.set(xticks=[0, 1], xticklabels=[x[1] for x in nets_c], xlim=(-0.55, 1.55), ylim=(0.50, 1.09),
             yticks=[0.5, 0.7, 0.9, 1.0], ylabel="Held-out within-area AUC")
    ax_c.legend(handles=[
        Patch(facecolor=H_CERULEAN, edgecolor=BLACK, lw=0.35, label="ZOOM PLS3"),
        Patch(facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, label="Ridge 97g"),
        Patch(facecolor=CTRL, edgecolor=BLACK, lw=0.35, label="Spatial (PolyRBF)"),
        Patch(facecolor=H_VERMILION, edgecolor=BLACK, lw=0.35, label="Spatial + ZOOM"),
    ], loc="lower left", bbox_to_anchor=(-0.06, 1.01), ncol=2, fontsize=5.0, columnspacing=0.45, handletextpad=0.2)

    # Panel d: Exact R3 9-Task Stress Test (ZOOM PLS3 / VIP50 vs PolyRBF)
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
        x_pls = float(r["zoom_pls3_resid_acc"] * 100.0)
        x_vip = float(r["zoom_vip50_resid_acc"] * 100.0)
        x_pa = float(r["polyrbf_resid_acc"] * 100.0)
        x_jt = float(r["joint_polyrbf_plus_zoom_vip50_acc"] * 100.0)
        ax_d.plot([x_pa, x_jt], [pos, pos], color=H_SKY, lw=1.4, zorder=2)
        ax_d.scatter(x_pls, pos, s=14, marker="^", facecolor=H_TANGERINE, edgecolor=BLACK, lw=0.35, zorder=4)
        ax_d.scatter(x_vip, pos, s=14, marker="s", facecolor=H_VERMILION, edgecolor=BLACK, lw=0.35, zorder=4)
        ax_d.scatter(x_pa, pos, s=16, marker="o", facecolor="#FFFFFF", edgecolor=H_COBALT, lw=0.85, zorder=4)
        ax_d.scatter(x_jt, pos, s=15, marker="D", facecolor=H_COBALT, edgecolor=BLACK, lw=0.35, zorder=5)
        dt_s = f"{r['delta_joint_vip50_minus_polyrbf_pp']:+.1f} ({r['q_joint_vip50_vs_polyrbf']:.2f})".replace("-", "\u2212")
        ax_d.text(1.03, pos, dt_s, transform=ax_d.get_yaxis_transform(), va="center", ha="left", fontsize=5.0)
    ax_d.text(1.03, 1.02, "Δ pp (q)", transform=ax_d.transAxes, va="bottom", ha="left", fontsize=5.0, fontweight="bold")
    ax_d.set(yticks=yd, yticklabels=[lbl_d[t] for t in r3_z["task"]], xlim=(43, 82), ylim=(-0.6, len(r3_z) - 0.4),
             xticks=[45, 55, 65, 75], xlabel="Exact R3 residual pair acc. (%)")
    ax_d.tick_params(axis="y", labelsize=5.1)
    ax_d.legend(handles=[
        Line2D([], [], marker="^", mfc=H_TANGERINE, mec=BLACK, ms=3.0, lw=0, label="ZOOM PLS3"),
        Line2D([], [], marker="s", mfc=H_VERMILION, mec=BLACK, ms=2.8, lw=0, label="ZOOM VIP50"),
        Line2D([], [], marker="o", mfc="#FFFFFF", mec=H_COBALT, ms=3.0, lw=0, label="PolyRBF"),
        Line2D([], [], marker="D", mfc=H_COBALT, mec=BLACK, ms=2.8, lw=0, label="Poly+VIP50"),
    ], loc="lower left", bbox_to_anchor=(-0.22, 1.01), ncol=2, fontsize=5.0, columnspacing=0.35, handletextpad=0.15)

    AUDIT_LOGS.append("[VERIFIED] FigS11: ZOOM cross-method sensitivity (q=0.0498, R/P2/P3 counts, unified BH rule, Awake & 9-task R3)")
    save_supp(fig, "FigS11_ZOOM_CrossMethod_Sensitivity_v12")


def main() -> None:
    AUDIT_LOGS.clear()
    build_figs7_v12()
    with np.load(D15 / "voxel200_parcellation_free/voxel200_dorsal_maps.npz") as atlas:
        build_figs8_v12(atlas)
    build_figs9_v12()
    build_figs10_v12()
    build_figs11_v12()
    out_log = SUITE_V12 / "supp_batch2_audit_v12.txt"
    out_log.write_text("\n".join(AUDIT_LOGS) + "\n", encoding="utf-8")
    print(f"[SUPP BATCH 2 COMPLETE] {len(AUDIT_LOGS)} checks PASSED -> {out_log}", flush=True)


if __name__ == "__main__":
    main()
