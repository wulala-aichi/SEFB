"""Stage-6 Nature Communications Submission Package Builder (v12).

Generates submission-ready deliverables directly from verified source tables,
v12 350-DPI figure assets, and verbatim English figure legends:
  1. Supplementary_Information_NatureComms.pdf (14-page A4 book: Cover + TOC,
     Supplementary Figs. S1-S11 with full English legends, and Supplementary
     Tables S1-S3 compiled directly from Reviewer-1 hardening CSVs).
  2. Source_Data_Main_Fig1to6.xlsx (multi-sheet Source Data workbook mapping
     every panel of Main Figs. 1-6 and Reviewer-1 human sensitivity/injection
     controls with a FAIR README_Index sheet).
  3. Cover_Letter_NatureComms.{md,docx,pdf} (1-page Nature Communications
     editorial cover letter with yellow author-owned metadata placeholders).
  4. Reporting_Summary_and_Data_FAIR_Checklist_NatureComms.md (Nature Portfolio
     Life Sciences Reporting Summary pre-fill + nature-data FAIR audit).
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import textwrap
import xml.etree.ElementTree as ET
import zipfile

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader

ROOT = Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve()
SUITE_V12 = ROOT / "global_nature_hansen2022_suite_v12"
SUPP_FIGS = SUITE_V12 / "supplementary_figures"
MS_DIR = SUITE_V12 / "manuscript_v12_corrected"
R1_DIR = SUITE_V12 / "reviewer1_hardening"
OUT_DIR = SUITE_V12 / "natcomms_submission_package"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for fname in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    fp = Path("C:/Windows/Fonts") / fname
    if fp.exists():
        fm.fontManager.addfont(str(fp))

mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["text.color"] = "#000000"

MANUSCRIPT_TITLE = (
    "Predicting functional network membership from static gene expression in mice and humans"
)

SUPP_STEMS = [
    ("S1", "FigS1_Mouse_QC_Consistency_and_Transfer_Sensitivity_v12.png"),
    ("S2", "FigS2_Mouse_Boundary_Microstructure_and_Nested_Weights_v12.png"),
    ("S3", "FigS3_Mouse_Voxel200_Gradients_and_ISH_Profiles_v12.png"),
    ("S4", "FigS4_Mouse_SingleCell_Subtypes_Entropy_and_Laminar_Sharpness_v12.png"),
    ("S5", "FigS5_Mouse_Depth_and_Laminar_Controls_v12.png"),
    ("S6", "FigS6_Mouse_WholeBrain_13Networks_and_Receptors_v12.png"),
    ("S7", "FigS7_Mouse_Receptor_Nulls_and_Connectome_v12.png"),
    ("S8", "FigS8_Mouse_External_638850_and_Awake_Gallery_v12.png"),
    ("S9", "FigS9_Human_Gallery_and_Smith_Nulls_v12.png"),
    ("S10", "FigS10_Human_Cellular_Cytoarch_and_Sensitivity_v12.png"),
    ("S11", "FigS11_ZOOM_CrossMethod_Sensitivity_v12.png"),
]


def parse_supp_legends(md_path: Path) -> dict[str, tuple[str, str]]:
    """Parse V12_Supplementary_Figure_Legends_S1toS11_EN.md into {S1: (title, body)}."""
    txt = md_path.read_text(encoding="utf-8")
    blocks = re.split(r"\n\s*\n", txt.strip())
    legends: dict[str, tuple[str, str]] = {}
    for blk in blocks:
        m = re.match(r"\*\*Supplementary Fig\.\s+(S\d+)\s*\|\s*(.+?)\*\*\s*\n?(.*)", blk.strip(), flags=re.S)
        if not m:
            continue
        sid = m.group(1)
        title = m.group(2).strip()
        body = m.group(3).strip().replace("\n", " ")
        # Strip only genuine markdown bold panel letters and italic variable tokens,
        # preserving literal significance markers (*, **) in legends (e.g., Figs. S7, S11).
        clean_body = re.sub(r"\*\*([a-z](?:[,\s–-]+[a-z])*)\*\*", r"\1", body)
        clean_body = re.sub(r"(?<!\*)\*([A-Za-z](?:[A-Za-z\s-]{0,12}[A-Za-z])?)\*(?!\*)", r"\1", clean_body)
        clean_body = (
            clean_body.replace("mm⁻¹", r"mm$^{-1}$")
            .replace("10⁻⁴", r"$10^{-4}$")
            .replace("⁻¹", r"$^{-1}$")
            .replace("‖∇_tang s‖", r"$||\nabla_{\mathrm{tang}}\,s||$")
        )
        legends[sid] = (title, clean_body)
    assert len(legends) == 11, f"Expected 11 supplementary legends, parsed {len(legends)}"
    return legends


def add_page_footer(fig: plt.Figure, page_num: int, total_pages: int) -> None:
    fig.text(0.06, 0.025, "Supplementary Information | Nature Communications Submission", fontsize=7.5, color="#555555", ha="left")
    fig.text(0.94, 0.025, f"Page {page_num} of {total_pages}", fontsize=7.5, color="#555555", ha="right")


def render_table_block(
    ax: plt.Axes,
    title: str,
    subtitle: str,
    df: pd.DataFrame,
    col_widths: list[float],
    fontsize: float = 6.8,
) -> None:
    ax.axis("off")
    wrapped_sub = textwrap.fill(subtitle, width=106)
    n_sub_lines = wrapped_sub.count("\n") + 1
    ax.text(0.0, 0.99, title, fontsize=8.8, fontweight="bold", va="top", ha="left")
    ax.text(0.0, 0.940, wrapped_sub, fontsize=7.0, color="#333333", va="top", ha="left", linespacing=1.25)
    tbl_top = 0.87 if n_sub_lines == 1 else max(0.80, 0.88 - 0.032 * n_sub_lines)
    cell_text = df.astype(str).values.tolist()
    col_labels = list(df.columns)
    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="upper left",
        bbox=[0.0, 0.02, 1.0, tbl_top],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        cell.set_linewidth(0.45)
        if r == 0:
            cell.set_facecolor("#EFEFEF")
            cell.set_text_props(weight="bold", color="#000000", ha="center" if c > 0 else "left")
        else:
            cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#FAFAFA")
            cell.set_text_props(color="#000000", ha="center" if c > 0 else "left")


def build_supplementary_information_pdf() -> Path:
    """Build 14-page A4 Supplementary Information PDF (Cover+TOC, Figs. S1-S11, Tables S1-S3)."""
    legends = parse_supp_legends(MS_DIR / "V12_Supplementary_Figure_Legends_S1toS11_EN.md")
    out_pdf = OUT_DIR / "Supplementary_Information_NatureComms.pdf"
    total_pages = 14
    a4 = (8.27, 11.69)

    with PdfPages(str(out_pdf)) as pdf:
        # Page 1: Cover Page & Table of Contents
        fig = plt.figure(figsize=a4)
        fig.text(0.08, 0.945, "SUPPLEMENTARY INFORMATION", fontsize=10.5, fontweight="bold", color="#444444")
        wrapped_title = "\n".join(textwrap.wrap(MANUSCRIPT_TITLE, width=54))
        fig.text(0.08, 0.915, wrapped_title, fontsize=15.0, fontweight="bold", va="top", linespacing=1.22)
        fig.text(0.08, 0.835, "[Author names and affiliations]", fontsize=9.5, style="italic", color="#990000",
                 bbox=dict(facecolor="#FFF59D", edgecolor="none", pad=2.5))
        fig.text(0.08, 0.795, "Contents", fontsize=11.5, fontweight="bold")
        fig.add_artist(plt.Line2D([0.08, 0.92], [0.786, 0.786], transform=fig.transFigure, color="#000000", lw=0.8))

        y = 0.770
        for idx, (sid, _) in enumerate(SUPP_STEMS, start=1):
            t_short = legends[sid][0]
            line = f"Supplementary Fig. {sid}. {t_short}"
            wrapped = textwrap.wrap(line, width=82)
            fig.text(0.08, y, wrapped[0], fontsize=8.0, va="top")
            fig.text(0.92, y, f"p. {idx + 1}", fontsize=8.0, va="top", ha="right")
            y -= 0.0175
            for extra in wrapped[1:]:
                fig.text(0.11, y, extra, fontsize=7.8, va="top", color="#222222")
                y -= 0.0160
            y -= 0.0085

        y -= 0.010
        fig.add_artist(plt.Line2D([0.08, 0.92], [y + 0.008, y + 0.008], transform=fig.transFigure, color="#BBBBBB", lw=0.5))
        y -= 0.006
        table_toc = [
            ("Supplementary Table S1. Human cross-boundary fusion objective and fixed-weight sensitivity (7 Yeo networks).", "p. 13"),
            ("Supplementary Table S2. Human strict leave-region-and-donor-out (LRDO) and donor-split audit.", "p. 13"),
            ("Supplementary Table S3. Human signal-injection detection floor calibration (SomMot & DMN).", "p. 14"),
        ]
        for label, pg_lbl in table_toc:
            wrapped_t = textwrap.wrap(label, width=82)
            fig.text(0.08, y, wrapped_t[0], fontsize=8.0, va="top")
            fig.text(0.92, y, pg_lbl, fontsize=8.0, va="top", ha="right")
            y -= 0.0175
            for extra in wrapped_t[1:]:
                fig.text(0.11, y, extra, fontsize=7.8, va="top", color="#222222")
                y -= 0.0160
            y -= 0.008

        assert y > 0.145, f"Cover page TOC crowded bottom note: y={y:.3f}"
        fig.text(
            0.08,
            0.105,
            "Note: All underlying numeric tables for Main Figs. 1–6 and Supplementary Tables S1–S3 are provided\n"
            "in Source_Data_Main_Fig1to6.xlsx. Analysis and figure-rendering code are archived in the accompanying\n"
            "Code Availability release package.",
            fontsize=7.8,
            color="#333333",
            linespacing=1.35,
        )
        add_page_footer(fig, 1, total_pages)
        pdf.savefig(fig, dpi=220)
        plt.close(fig)

        # Pages 2-12: Supplementary Figs. S1-S11
        for page_idx, (sid, png_name) in enumerate(SUPP_STEMS, start=2):
            png_path = SUPP_FIGS / png_name
            assert png_path.exists(), f"Missing supplementary PNG: {png_path}"
            title, body = legends[sid]
            with Image.open(png_path) as im:
                arr = np.asarray(im.convert("RGB"))
            ih, iw = arr.shape[:2]

            fig = plt.figure(figsize=a4)
            # Header label
            fig.text(0.06, 0.965, f"Supplementary Fig. {sid}", fontsize=10.5, fontweight="bold", va="top")

            # Format wrapped legend to know vertical space needed
            full_leg = f"Supplementary Fig. {sid} | {title} {body}"
            wrapped_leg = textwrap.wrap(full_leg, width=106)
            leg_lines = len(wrapped_leg)
            leg_h = min(0.28, max(0.11, leg_lines * 0.0155 + 0.02))
            img_bottom = 0.055 + leg_h + 0.015
            img_top = 0.940
            avail_h = img_top - img_bottom
            avail_w = 0.88

            # Preserve exact aspect ratio on A4 (8.27 x 11.69 in)
            img_asp = iw / float(ih)
            box_w_in = avail_w * a4[0]
            box_h_in = avail_h * a4[1]
            if box_w_in / box_h_in > img_asp:
                use_h = avail_h
                use_w = (box_h_in * img_asp) / a4[0]
            else:
                use_w = avail_w
                use_h = (box_w_in / img_asp) / a4[1]
            left = 0.5 - 0.5 * use_w
            bottom = img_bottom + 0.5 * (avail_h - use_h)

            ax_im = fig.add_axes([left, bottom, use_w, use_h])
            ax_im.imshow(arr, interpolation="lanczos")
            ax_im.axis("off")

            leg_y = 0.055 + leg_h
            fig.text(
                0.06,
                leg_y,
                "\n".join(wrapped_leg),
                fontsize=7.6 if leg_lines <= 13 else 7.0,
                va="top",
                ha="left",
                linespacing=1.28,
            )
            add_page_footer(fig, page_idx, total_pages)
            pdf.savefig(fig, dpi=220)
            plt.close(fig)

        # Page 13: Supplementary Tables S1 & S2 (directly from Codex-verified CSVs)
        df_s1 = pd.read_csv(R1_DIR / "v12_r1_human_fusion_objective_sensitivity.csv")
        s1_keep = [
            "Molecular_Only_vs_0.5",
            "Residual_Only_vs_0.5",
            "Nested_Pointwise_MSE",
            "Nested_Pairwise_RankAcc",
            "Nested_Pairwise_LogLoss",
            "Fixed_Res_w0.05",
            "Fixed_Res_w0.125",
            "Fixed_Res_w0.25",
            "Fixed_Res_w0.5",
            "Fixed_Res_w1.0",
            "Fixed_Mol_w0.125",
        ]
        s1_rows = []
        for st in s1_keep:
            sub = df_s1[df_s1["strategy"] == st]
            sm = sub[sub["network"] == "SomMot"].iloc[0]
            dm = sub[sub["network"] == "Default"].iloc[0]
            best = sub.loc[sub["q_bh_7net"].idxmin()]
            is_acc = st.endswith("_vs_0.5")
            fmt = (lambda v: f"{v*100:.1f}%") if is_acc else (lambda v: f"{v*100:+.1f} pp")
            s1_rows.append({
                "Strategy": st.replace("_vs_0.5", ""),
                "SomMot est (95% CI)": f"{fmt(sm['estimate'])} ({sm['ci_low']*100:.1f} to {sm['ci_high']*100:.1f})",
                "SomMot q": f"{sm['q_bh_7net']:.3f}",
                "DMN est (95% CI)": f"{fmt(dm['estimate'])} ({dm['ci_low']*100:.1f} to {dm['ci_high']*100:.1f})",
                "DMN q": f"{dm['q_bh_7net']:.3f}",
                "Min 7-net q (network)": f"{best['q_bh_7net']:.3f} ({best['network']})",
            })
        t1_df = pd.DataFrame(s1_rows)

        df_s2 = pd.read_csv(R1_DIR / "v12_r1_human_lrdo_and_donor_split.csv")
        key_metrics = ["Molecular_Only", "Geometry_Only", "Nested_Pairwise_LogLoss_Inc", "Fixed_Res_w0.125_Inc"]
        s2_specs = [
            ("Region_Holdout", "All_pairs", "SomMot", m) for m in key_metrics
        ] + [
            ("Region_Holdout", "All_pairs", "Default", m) for m in key_metrics
        ] + [
            ("Strict_LRDO", "All_pairs", "SomMot", m) for m in key_metrics
        ] + [
            ("Strict_LRDO", "All_pairs", "Default", m) for m in key_metrics
        ] + [
            ("Strict_LRDO", "Same_donor", "SomMot", "Molecular_Only"),
            ("Strict_LRDO", "Cross_donor", "SomMot", "Molecular_Only"),
        ]
        s2_rows = []
        for holdout_k, stratum_k, net_k, met_k in s2_specs:
            match = df_s2[
                (df_s2["holdout"] == holdout_k)
                & (df_s2["stratum"] == stratum_k)
                & (df_s2["network"] == net_k)
                & (df_s2["metric"] == met_k)
            ]
            assert len(match) == 1, f"Expected 1 row for {(holdout_k, stratum_k, net_k, met_k)}, got {len(match)}"
            r = match.iloc[0]
            is_inc = met_k.endswith("_Inc")
            est_s = f"{r['mean']*100:+.1f} pp" if is_inc else f"{r['mean']*100:.1f}%"
            ci_s = f"[{r['ci_low']*100:.1f}, {r['ci_high']*100:.1f}]"
            s2_rows.append({
                "Holdout": r["holdout"],
                "Stratum": r["stratum"],
                "Net": r["network"],
                "Metric": met_k.replace("_Inc", " Δ"),
                "n": int(r["n_pairs"]),
                "Estimate (95% CI)": f"{est_s} {ci_s}",
                "P (block)": f"{r['p_val']:.4f}",
            })
        t2_df = pd.DataFrame(s2_rows)  # 18 curated rows covering Region_Holdout + Strict_LRDO + donor splits

        fig = plt.figure(figsize=a4)
        ax1 = fig.add_axes([0.06, 0.56, 0.88, 0.38])
        render_table_block(
            ax1,
            "Supplementary Table S1 | Human local cross-boundary fusion objective and fixed-weight sensitivity.",
            "Evaluated on all 584 AHBA left-hemisphere same-Desikan-Killiany pairs (SomMot n = 72, Default/DMN n = 166; 20-mm block inference).",
            t1_df,
            col_widths=[0.22, 0.23, 0.08, 0.22, 0.08, 0.17],
            fontsize=6.4,
        )
        ax2 = fig.add_axes([0.06, 0.06, 0.88, 0.47])
        render_table_block(
            ax2,
            "Supplementary Table S2 | Region-holdout versus strict leave-region-and-donor-out (LRDO) audit.",
            "Strict LRDO excludes both the entire test region (+ 6-mm buffer) and test pair donor(s); full 102-row table in Source Data.",
            t2_df,
            col_widths=[0.14, 0.12, 0.09, 0.22, 0.06, 0.26, 0.11],
            fontsize=6.2,
        )
        add_page_footer(fig, 13, total_pages)
        pdf.savefig(fig, dpi=220)
        plt.close(fig)

        # Page 14: Supplementary Table S3 (Human Signal-Injection Calibration)
        df_s3 = pd.read_csv(R1_DIR / "v12_r1_human_signal_injection_calibration.csv")
        s3_rows = []
        for _, r in df_s3.iterrows():
            k_rep = int(r["n_replicates"])
            s3_rows.append({
                "Network": f"{r['network']} (n={int(r['n_pairs'])})",
                "Regime (K genes)": f"{'20 (0.13%)' if int(r['k_implanted_genes']) == 20 else '639 (4%)'}",
                "SNR (SD)": f"{r['implanted_snr_sd']:.2f}",
                "Resid acc": f"{r['resid_acc_mean']*100:.1f}%",
                "Resid det": f"{int(r['resid_detect_k'])}/{k_rep}",
                "w=0.125 Δpp": f"{r['fixw0125_inc_pp_mean']:+.1f}",
                "w=0.125 det (95% CI)": f"{int(r['fixw0125_detect_k'])}/{k_rep} ({r['fixw0125_ci_low']*100:.0f}–{r['fixw0125_ci_high']*100:.0f}%)",
                "w=0.25 det": f"{int(r['fixw0250_detect_k'])}/{k_rep}",
            })
        t3_df = pd.DataFrame(s3_rows)

        fig = plt.figure(figsize=a4)
        ax3 = fig.add_axes([0.06, 0.14, 0.88, 0.80])
        render_table_block(
            ax3,
            "Supplementary Table S3 | Human local cross-boundary signal-injection detection floor calibration.",
            "Exact dual-kernel Ridge (alpha = 500, verified < 1e-6 vs sklearn) across 20 replicates per nonzero amplitude; nominal two-sided block sign-flip P < 0.05 with Clopper–Pearson 95% binomial CIs.",
            t3_df,
            col_widths=[0.14, 0.13, 0.08, 0.10, 0.09, 0.11, 0.24, 0.11],
            fontsize=6.6,
        )
        add_page_footer(fig, 14, total_pages)
        pdf.savefig(fig, dpi=220)
        plt.close(fig)

    assert len(PdfReader(str(out_pdf)).pages) == total_pages
    print(f"[SI PDF OK] {out_pdf} ({total_pages} pages, {out_pdf.stat().st_size/1024/1024:.2f} MB)", flush=True)
    return out_pdf


def build_source_data_excel() -> Path:
    """Compile Source_Data_Main_Fig1to6.xlsx directly from verified source CSVs."""
    # Exact verified paths corresponding to render_v12_main_figs1to6.py & reviewer1_hardening/
    d16 = ROOT / "dmn_next_priority_analyses_outputs/P0_publication/16_falsifiable_boundary_tests"
    d17 = ROOT / "dmn_next_priority_analyses_outputs/P0_publication/17_dmn_localizability_boundary_sharpness"
    ish_dir = ROOT / "dmn_next_priority_analyses_outputs/P0_publication/09_ish_validation/allen_ish_200um_voxel_5ica"
    plan_b = ROOT / "dmn_next_priority_analyses_outputs/P0_publication/03_planB_5ica"
    v7 = ROOT / "v7_methodological_hardening"
    v8 = ROOT / "v8_final_submission_hardening"
    v9 = ROOT / "v9_submission_finalization"
    hum = ROOT / "human_imaging_extension/analysis"

    # Resolve planB directory robustly (fallback to bundle copy if needed)
    def pick_existing(*candidates: Path) -> Path:
        for c in candidates:
            if c.exists():
                return c
        raise FileNotFoundError(f"None of candidate CSVs exist: {candidates}")

    csv_map: list[tuple[str, str, str, Path]] = [
        ("Fig1c_Mouse_Macro_Refit", "Fig. 1c", "Mouse 296-region (43-block) macro Spearman rho & 2,000 refitted spatial nulls",
         pick_existing(ROOT / "dmn_boundary_scientific_review/fig1a_spatial_refit.csv")),
        ("Fig1e_R2_DonorRegion", "Fig. 1e", "837 donor-by-region observations (3 primary donors, 293 regions) R2 & family permutation",
         pick_existing(ROOT / "dmn_old_resource_reintegration_outputs/09_nature_figures/source_data/Figure2_ICA_model_performance.csv")),
        ("Fig2ab_ISH_Regional", "Fig. 2a, b", "MERFISH-to-Allen ISH regional transfer (99/121/118 shared genes) & 5,000 refit nulls",
         pick_existing(d16 / "04_fig4_refit/fig4_refit_summary.csv")),
        ("Fig2cd_ISH_Voxel200", "Fig. 2c, d", "200-um cortical voxel classification AUC (97 shared genes) & 200 geometry-matched nulls",
         pick_existing(d17 / "audits/ish_200um_geometry_matched_200null_summary.csv", ish_dir / "allen_ish_200um_voxel_5ica_summary.csv")),
        ("Fig3c_Mouse_LocalPairs", "Fig. 3c", "Mouse within-area same-layer cross-boundary pairs (MERFISH & Allen ISH, 10 tasks)",
         pick_existing(d16 / "02_local_discrimination/network_summary.csv")),
        ("Fig4b_638850_Omnibus", "Fig. 4b (left)", "Independent Allen 638850 donor 43-area omnibus specification test (477 genes, 12 settings)",
         pick_existing(v8 / "v8_allen638850_omnibus_spec_test.csv")),
        ("Fig4b_Awake_WithinArea", "Fig. 4b (right)", "Awake 10-mouse leave-region-out voxel AUC (Expr vs Spatial vs Joint & 0.4-mm null)",
         pick_existing(v9 / "v9_awake_within_area_spatial_vs_joint_auc.csv")),
        ("Fig4cd_Mouse_R3_9Tasks", "Fig. 4c, d", "Mouse strict local matching (R3) 9-task residual ranking accuracy (PolyRBF vs +Expr)",
         pick_existing(v9 / "v9_r3_joint_spatial_plus_expr_gain.csv")),
        ("Fig4cd_R3_Exact_Pairs", "Fig. 4c, d", "Mouse R3 exact depth+SDF matched local pair summary & fixed-weight increments",
         pick_existing(v7 / "v7_r3_exact_depth_sdf_and_ish43_local_pairs.csv")),
        ("Fig4f_LPO8_Retest", "Fig. 4f, 6c", "Symmetric LPO-8 split-half repeatability summary (awake mouse & human MSC)",
         pick_existing(v7 / "v7_full_symmetric_lpo8_retest_summary.csv")),
        ("Fig5c_Human_Yeo7_Nulls", "Fig. 5c", "Human AHBA LODO AUC across 7 Yeo networks with 1,000 spin & 200 geometry refit nulls",
         pick_existing(hum / "h2_yeo7_surface_spin_and_geometry_nulls.csv")),
        ("Fig5d_BrainSpan_Pooled", "Fig. 5d", "BrainSpan 11-region cross-platform transfer & within-lobe permutation summary",
         pick_existing(v9 / "v9_brainspan_donor_and_lobe_restricted_perm.csv")),
        ("Fig5d_BrainSpan_Donors", "Fig. 5d", "BrainSpan per-donor Spearman rho across all 8 adult donors (Yeo & Smith)",
         pick_existing(v9 / "v9_brainspan_per_donor_rhos.csv")),
        ("Fig5e_Human_LocalPairs", "Fig. 5e", "Human AHBA same-DK-area cross-boundary pair accuracy (7 Yeo networks, 584 pairs)",
         pick_existing(hum / "h3_human_local_discrimination_summary.csv")),
        ("TableS1_Human_Fusion", "Results / Table S1", "Human fusion-objective (MSE/RankAcc/LogLoss) & fixed-weight sensitivity (91 rows)",
         pick_existing(R1_DIR / "v12_r1_human_fusion_objective_sensitivity.csv")),
        ("TableS2_Human_LRDO", "Results / Table S2", "Human strict leave-region-and-donor-out (LRDO) & same/cross-donor split (102 rows)",
         pick_existing(R1_DIR / "v12_r1_human_lrdo_and_donor_split.csv")),
        ("Fig6b_Shifts_10Strata", "Fig. 4f, 6b, S10f", "Cross-species 10-stratum individual boundary-shift ΔAUC with exact Holm correction",
         pick_existing(v8 / "v8_harmonized_direct_shift_holm_summary.csv")),
        ("Fig6d_Mouse_Injection", "Fig. 6d", "Mouse donor 638850 IC3 (420 pairs) signal-injection detection floor & exact 95% CIs",
         pick_existing(v9 / "v9_r3_injection_exact_ci_table.csv")),
        ("TableS3_Human_Injection", "Results / Table S3", "Human SomMot (72 pairs) & DMN (166 pairs) signal-injection detection floor (24 rows)",
         pick_existing(R1_DIR / "v12_r1_human_signal_injection_calibration.csv")),
    ]

    out_xlsx = OUT_DIR / "Source_Data_Main_Fig1to6.xlsx"
    index_rows = []
    sheet_dfs: list[tuple[str, pd.DataFrame]] = []
    for sh_name, panel, desc, csv_p in csv_map:
        assert len(sh_name) <= 31, f"Excel sheet name > 31 chars: {sh_name}"
        df = pd.read_csv(csv_p)
        sheet_dfs.append((sh_name, df))
        index_rows.append({
            "Sheet": sh_name,
            "Manuscript_Panel": panel,
            "Rows": len(df),
            "Columns": len(df.columns),
            "Description": desc,
            "Source_Filename": csv_p.name,
        })
    idx_df = pd.DataFrame(index_rows)

    with pd.ExcelWriter(str(out_xlsx), engine="openpyxl") as writer:
        idx_df.to_excel(writer, sheet_name="README_Index", index=False)
        for sh_name, df in sheet_dfs:
            df.to_excel(writer, sheet_name=sh_name, index=False)
        # Clean formatting on every worksheet
        from openpyxl.styles import Font, PatternFill
        hdr_font = Font(name="Arial", size=10, bold=True)
        body_font = Font(name="Arial", size=9.5)
        hdr_fill = PatternFill(start_color="EAEAEA", end_color="EAEAEA", fill_type="solid")
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            for col_cells in ws.columns:
                max_len = 0
                col_letter = col_cells[0].column_letter
                for r_i, cell in enumerate(col_cells, start=1):
                    cell.font = hdr_font if r_i == 1 else body_font
                    if r_i == 1:
                        cell.fill = hdr_fill
                    val_len = len(str(cell.value)) if cell.value is not None else 0
                    if val_len > max_len:
                        max_len = val_len
                ws.column_dimensions[col_letter].width = min(max(max_len + 2.5, 10), 46)

    print(f"[SOURCE DATA OK] {out_xlsx} ({len(sheet_dfs) + 1} sheets, {out_xlsx.stat().st_size/1024:.1f} KB)", flush=True)
    return out_xlsx


def build_cover_letter() -> tuple[Path, Path, Path]:
    """Generate crisp 1-page Cover_Letter_NatureComms.{md,docx,pdf}."""
    paragraphs = [
        ("placeholder", "[[HL:[Date: DD Month YYYY | Corresponding author name, affiliation, email]]]"),
        ("body", "Dear Editors of *Nature Communications*,"),
        (
            "body",
            "We are pleased to submit our manuscript entitled \"Predicting functional network membership from static gene expression in mice and humans\" for consideration as an Article in *Nature Communications*.",
        ),
        (
            "body",
            "Spatial correlations between postmortem gene expression atlases and resting-state functional magnetic resonance imaging (fMRI) networks are widely interpreted as molecular signatures of brain network organization. Yet smooth cortical gradients can generate strong regional correlations without encoding sharp transcriptional borders or predicting individual network variants. Whether static expression atlases add local boundary specificity once spatial geometry is known remains an empirically unresolved question across neuroimaging and spatial omics.",
        ),
        (
            "body",
            "Integrating mouse spatial transcriptomics (Zhuang and Allen Brain Cell Atlas MERFISH), Allen in situ hybridization and anesthetized plus awake 7 T fMRI with human Allen Human Brain Atlas, BrainSpan and Midnight Scan Club precision fMRI datasets, we test static expression atlases across three scales. Regional models generalize across donors and platforms for select networks (mouse default mode network occupancy in an independent donor, median ρ = 0.751, *q* = 0.041; human somatomotor rank order positive in 8/8 BrainSpan donors without surviving within-lobe permutation). Within anatomically matched cross-boundary pairs, however, expression alone can exceed chance (65.3% across 72 human somatomotor pairs, *q* = 0.0175; 73.6% under strict simultaneous leave-region-and-donor-out holdout), yet adding expression to spatial geometry yields no corrected gain across nine strictly matched mouse tasks, seven human networks across 11 fusion objectives and fixed weights, or ten cross-species individual-deviation strata. Cross-species signal-injection calibrations quantify our linear detection floors for distributed versus sparse boundary signals.",
        ),
        (
            "body",
            "By bridging cellular-resolution rodent spatial transcriptomics and human precision neuroimaging, this work establishes a rigorous empirical standard for interpreting multi-modal brain maps. All datasets are publicly available, Source Data are included, and portable analysis and rendering code are prepared for open release. This manuscript is original, is not under consideration elsewhere, and has been approved by all authors, who declare no competing interests.",
        ),
        ("body", "Sincerely,"),
        ("placeholder", "[[HL:[Corresponding author name, title, institution, on behalf of all co-authors]]]"),
    ]

    md_lines = ["# Cover Letter — *Nature Communications*\n"]
    for _, t in paragraphs:
        md_lines.append(t.replace("[[HL:", "").replace("]]", "") + "\n")
    out_md = OUT_DIR / "Cover_Letter_NatureComms.md"
    out_md.write_text("\n".join(md_lines), encoding="utf-8")

    # Reuse the verified Word template cloner from build_corrected_manuscript.py
    import sys
    sys.path.insert(0, str(MS_DIR))
    import build_corrected_manuscript as bcm  # noqa: E402

    out_docx = OUT_DIR / "Cover_Letter_NatureComms.docx"
    out_pdf = OUT_DIR / "Cover_Letter_NatureComms.pdf"
    assert bcm.SRC_DOCX.exists(), f"Missing manuscript DOCX template for cover letter: {bcm.SRC_DOCX}"
    W_NS = bcm.W_NS
    with zipfile.ZipFile(bcm.SRC_DOCX, "r") as zin:
        orig_doc = ET.fromstring(zin.read("word/document.xml"))
        orig_body = orig_doc.find(f"./{{{W_NS}}}body")
        orig_sect = orig_body.find(f"./{{{W_NS}}}sectPr")
        sect_copy = ET.fromstring(ET.tostring(orig_sect)) if orig_sect is not None else None
        if sect_copy is not None:
            ln_el = sect_copy.find(f"./{{{W_NS}}}lnNumType")
            if ln_el is not None:
                sect_copy.remove(ln_el)
            pg_mar = sect_copy.find(f"./{{{W_NS}}}pgMar")
            if pg_mar is not None:
                pg_mar.set(f"{{{W_NS}}}top", "1080")
                pg_mar.set(f"{{{W_NS}}}bottom", "1080")
        new_doc = ET.Element(f"{{{W_NS}}}document")
        new_body = ET.SubElement(new_doc, f"{{{W_NS}}}body")
        for kind, text in paragraphs:
            p_el = bcm.make_paragraph(kind, text)
            pPr = p_el.find(f"./{{{W_NS}}}pPr")
            if pPr is None:
                pPr = ET.SubElement(p_el, f"{{{W_NS}}}pPr")
            sp = pPr.find(f"./{{{W_NS}}}spacing")
            if sp is None:
                sp = ET.SubElement(pPr, f"{{{W_NS}}}spacing")
            sp.set(f"{{{W_NS}}}line", "276")
            sp.set(f"{{{W_NS}}}lineRule", "auto")
            sp.set(f"{{{W_NS}}}after", "120")
            new_body.append(p_el)
        if sect_copy is not None:
            new_body.append(sect_copy)
        new_xml = ET.tostring(new_doc, encoding="utf-8", xml_declaration=True)
        with zipfile.ZipFile(out_docx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename == "word/document.xml":
                    zout.writestr(item, new_xml)
                else:
                    zout.writestr(item, zin.read(item.filename))

    soffice = shutil.which("soffice") or os.environ.get("LIBREOFFICE_BIN", "soffice")
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run(
            [
                soffice,
                f"-env:UserInstallation={Path(prof).as_uri()}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(out_docx.parent),
                str(out_docx),
            ],
            check=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
    assert out_pdf.exists(), f"Failed to convert {out_docx} to PDF"
    print(f"[COVER LETTER OK] {out_docx.name} -> {out_pdf.name} ({len(PdfReader(str(out_pdf)).pages)} page(s))", flush=True)
    return out_md, out_docx, out_pdf


def build_reporting_summary_and_fair_checklist() -> Path:
    """Write Nature Portfolio Reporting Summary pre-fill + nature-data FAIR audit."""
    content = """# *Nature Communications* Reporting Summary Pre-Fill & FAIR Data Availability Audit

> Prepared following the Springer Nature / Nature Portfolio Life Sciences Reporting Summary template and `nature-data` FAIR metadata checklist. All items below reflect verified workspace analyses and manuscript text; unresolved author-owned items are explicitly tagged `[AUTHOR_INPUT_NEEDED]`.

---

## Part 1: Life Sciences Reporting Summary (Ready-to-Paste Pre-Fill)

### Statistics & Study Design
- **Sample sizes**: No new animal experiments or human scans were acquired; all analyses reused the full publicly available cohorts meeting documented anatomical coverage and quality-control criteria:
  - Mouse spatial transcriptomics: 4 Zhuang ABCA MERFISH donors (3 extensively sampled primary donors `ABCA-1` to `ABCA-3` contributing 837 donor-by-region records across 293–296 regions; 1 sparsely sampled donor `ABCA-4` retained for consistency checks) and 1 independent whole-brain MERFISH donor (Allen Brain Cell Atlas C57BL/6J specimen `638850`, 43 cortical regions, 477 shared genes).
  - Mouse ISH: Allen Adult Mouse Brain ISH Atlas (39 cortical regions coronal 99 genes / all-adult 121 genes; 246 whole-brain regions 118 genes; 200 µm cortical voxel grid 97 genes).
  - Mouse resting-state fMRI: Whitesell et al. (2021) anesthetized 5-IC reference masks (`IC0`–`IC4`) and Gutierrez-Barragan et al. (2022) awake 7 T fMRI cohort (`n = 10` mice, 1,920 frames/animal, TR = 1 s; `1,189–1,734` low-motion frames retained per mouse after RABIES censoring).
  - Human expression: Allen Human Brain Atlas (`n = 6` adult donors, `1,314` left-hemisphere Yeo7-labeled cortical samples; `1,319` for Smith sensitivity) and adult BrainSpan RNA-seq (`n = 8` adult donors, `11` matched neocortical regions, `9–11` regions/donor, `13,239` shared genes).
  - Human fMRI & cellular references: Yeo 7-network parcellation, Smith continuous ICA maps, Midnight Scan Club (`n = 10` adults, multisession parcellations + 2-session seed-connectivity proxy), Jorstad et al. (2023) snRNA-seq (`24` subclasses), Maynard et al. (2021) DLPFC Visium (`12` sections, `3` donors), Wei et al. (2025) V1 markers (`287` layer IV markers), Jülich cytoarchitectonic atlas.
- **Data exclusions**: Left-hemisphere AHBA cortical analyses excluded samples >10 mm from the `fsaverage5` cortical ribbon; awake mouse fMRI discarded the initial 120 dummy/stabilization frames and high-motion frames via RABIES frame censoring; local boundary matching enforced pre-specified spatial/depth matching tolerances (`≤0.60 mm` in mice; `≤12 mm` surface SDF & `≤18 mm` 3D separation in humans).
- **Replication & out-of-sample validation**: Every primary predictive claim was evaluated out of sample using leave-donor-out (LOAO/LODO), leave-region-out with spatial buffers (`0.40 mm` mouse, `6 mm` human), 2–3D spatial block holdout, strict simultaneous leave-region-and-donor-out (LRDO), cross-donor transfer (`638850`, `BrainSpan`), or cross-platform transfer (`MERFISH -> ISH`, `AHBA -> BrainSpan`).
- **Randomization & Blinding**: Not applicable to secondary analysis of public multi-modal brain atlases; all model fitting, standardization, and hyperparameter selection were strictly confined to outer training folds.
- **Statistical tests & multiple-testing correction**:
  - Spatial autocorrelation controlled via refitted Moran/distance-matched surrogates (`2,000` mouse regional, `5,000` ISH regional), `1,000` spherical spin rotations, `200` surface/volume geometry-matched surrogates, occupancy-preserving `0.4 mm` smoothing nulls, and within-lobe regional permutations.
  - Local pair inference used spatial-block bootstrap 95% CIs (`5,000` draws) and two-sided spatial-block sign-flip permutations (`10,000` draws; `20 mm` blocks in humans).
  - Multiple-testing correction: Benjamini–Hochberg FDR (`q`) within each network/task family; exact Holm–Bonferroni correction across the 10 mouse+human individual-deviation strata; exact Clopper–Pearson 95% binomial CIs for signal-injection detection counts (`20` replicates/amplitude).

### Software & Code
- **Core environment**: Python `3.12` (`numpy`, `scipy`, `pandas`, `scikit-learn`, `nibabel`, `matplotlib`, `pyvista`, `scikit-image`, `pypdf`, `openpyxl`), RABIES rodent fMRI preprocessing pipeline (ref. 34).
- **Custom code**: All analysis, Reviewer-1 hardening, figure-rendering, and submission-packaging scripts are packaged in `natcomms_v12_code_availability_v1.0.zip` with `0` hardcoded local paths and automated smoke verification (`run_workflow_verification.py`).
- **Repository DOI**: `[AUTHOR_INPUT_NEEDED: Upload natcomms_v12_code_availability/ to GitHub, mint permanent Zenodo release DOI, and paste into Manuscript Code availability section.]`

---

## Part 2: `nature-data` FAIR Data Availability Package & Audit

### Data Availability (Ready-to-Paste Statement — Already Synced in Manuscript)
All datasets analyzed in this study are publicly available from their original repositories: the Allen Brain Cell Atlas whole-brain mouse MERFISH datasets (Zhuang donors and C57BL/6J specimen 638850) and Allen CCFv3 (https://portal.brain-map.org/atlases-and-data/bkp/abc-atlas; refs. 13, 14, 33); the Allen Mouse Brain ISH Atlas (https://mouse.brain-map.org/; ref. 15) and Allen Mouse Brain Connectivity Atlas (https://connectivity.brain-map.org/; ref. 30); Whitesell et al. anesthetized mouse fMRI component masks (https://github.com/AllenInstitute/DMN; ref. 1); Gutierrez-Barragan et al. awake mouse 7 T resting-state fMRI dataset v2 (Mendeley Data, https://doi.org/10.17632/np2fx99hn6.2; ref. 16); the Allen Human Brain Atlas (https://human.brain-map.org/; ref. 18); adult BrainSpan RNA-sequencing data (https://www.brainspan.org/static/download.html; ref. 19); Yeo seven-network and Smith continuous functional templates (https://surfer.nmr.mgh.harvard.edu/fswiki/CorticalParcellation_Yeo2011 and https://www.fmrib.ox.ac.uk/datasets/brainmap+rsns/; refs. 17, 26); the Midnight Scan Club precision fMRI dataset (OpenNeuro accession ds000224, https://openneuro.org/datasets/ds000224; ref. 8); and independent human cytoarchitectonic, single-nucleus and spatial transcriptomic reference datasets (refs. 21, 43–45). Source data are provided with this paper.

### Dataset Inventory & Access Route Classification (FAIR Audit)
| Dataset | Access Route | Repository / Stable Identifier | Supports Figures / Tables |
| :--- | :--- | :--- | :--- |
| Zhuang ABCA MERFISH + Allen 638850 + CCFv3 | Reused public source | Allen Brain Cell Atlas (`abc-atlas`), refs. 13, 14, 33 | Figs. 1–4, 6d, S1–S8, S10–S11 |
| Allen Adult Mouse ISH & Connectivity Atlas | Reused public source | `mouse.brain-map.org`, `connectivity.brain-map.org`, refs. 15, 30 | Figs. 2–4, S1–S3, S6–S8, S10 |
| Whitesell et al. Mouse fMRI 5-IC Masks | Reused public source | `github.com/AllenInstitute/DMN`, ref. 1 | Figs. 1–4, 6d, S1–S8, S10–S11 |
| Gutierrez-Barragan et al. Awake 7 T Mouse fMRI v2 | Reused public source | Mendeley Data `10.17632/np2fx99hn6.2`, ref. 16 | Figs. 4, 6e, S8, S10–S11 |
| Allen Human Brain Atlas (AHBA) | Reused public source | `human.brain-map.org`, ref. 18 | Figs. 5–6, S9–S11, Tables S1–S3 |
| Adult BrainSpan RNA-seq | Reused public source | `brainspan.org`, ref. 19 | Figs. 5d, 6e, S11 |
| Yeo7 & Smith Continuous Functional Templates | Reused public source | FreeSurfer / FMRIB, refs. 17, 26 | Figs. 5–6, S9–S11, Tables S1–S3 |
| Midnight Scan Club Precision fMRI | Reused public source | OpenNeuro `ds000224`, ref. 8 | Figs. 6a–c, S8d, S9c–d, S10f |
| Jorstad (2023), Maynard (2021), Wei (2025), Jülich | Reused public source | Published repositories, refs. 21, 43–45 | Figs. 5b, S10, S11 |
| Figure Source Data (`Source_Data_Main_Fig1to6.xlsx`) | Within paper / supplement | Submitted alongside manuscript (`20` sheets) | Main Figs. 1–6 & Tables S1–S3 |
| Custom Analysis & Rendering Code | Public repository (pending DOI) | `[AUTHOR_INPUT_NEEDED: GitHub + Zenodo DOI]` | All quantitative analyses & figures |

### Repository & Citation Actions
- Upload `natcomms_v12_code_availability/` to a public GitHub repository, create a tagged `v1.0.0` release linked to Zenodo, and insert the resulting permanent Zenodo DOI into the manuscript `Code availability` section.
- Attach `Source_Data_Main_Fig1to6.xlsx` as the *Nature Communications* Source Data file during portal submission.

### Missing Information / Risk Flags
- `[AUTHOR_INPUT_NEEDED]` Permanent GitHub repository URL and Zenodo DOI for `Code availability`.
- `[AUTHOR_INPUT_NEEDED]` Author names, affiliations, ORCIDs, corresponding author contact, funding numbers (`Acknowledgments`), CRediT `Author contributions`, and final `Competing interests` confirmation.
- No "available upon request" language is used; no restricted third-party or human-identifiable new raw data were generated.

### 中文核对（投稿前作者必查 5 项）
1. **代码仓库与 Zenodo DOI**：请将打包好的 `natcomms_v12_code_availability/` 上传至 GitHub 并关联 Zenodo 发行版，把生成的永久 DOI 填回正文 `Code availability` 黄底占位符。
2. **作者与单位信息**：补齐正文首页、Cover Letter 及 Supplementary Information 封面上的 `[Author names and affiliations]`。
3. **基金致谢与贡献分工**：补全 `Acknowledgments` 基金编号与 CRediT 角色分工（`Author contributions`）。
4. **利益冲突与推荐审稿人**：确认无利益冲突声明，并在投稿系统填写推荐/回避审稿人名单。
5. **系统上传对应表**：主稿件传 `V12_Manuscript_with_Figure_Legends_NatureComms.docx`，主图传 `main_figures/Fig1..6_*.pdf`（或 `.tif`），补充材料传 `Supplementary_Information_NatureComms.pdf`，源流传 `Source_Data_Main_Fig1to6.xlsx`，求职信传 `Cover_Letter_NatureComms.pdf`。
"""
    out_md = OUT_DIR / "Reporting_Summary_and_Data_FAIR_Checklist_NatureComms.md"
    out_md.write_text(content, encoding="utf-8")
    print(f"[REPORTING SUMMARY OK] {out_md}", flush=True)
    return out_md


def main() -> None:
    si_pdf = build_supplementary_information_pdf()
    sd_xlsx = build_source_data_excel()
    cl_md, cl_docx, cl_pdf = build_cover_letter()
    rs_md = build_reporting_summary_and_fair_checklist()
    print("\n=== STAGE-6 SUBMISSION PACKAGE COMPLETE ===")
    for p in (si_pdf, sd_xlsx, cl_md, cl_docx, cl_pdf, rs_md):
        if p.exists():
            print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
