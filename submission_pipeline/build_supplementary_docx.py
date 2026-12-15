"""Build a complete, editable Nature Communications Supplementary Information Word book (.docx).

Generates:
  global_nature_hansen2022_suite_v12/natcomms_submission_package/Supplementary_Information_NatureComms.docx

Contains (1:1 mirror of the 14-page Supplementary_Information_NatureComms.pdf):
  - Page 1: Cover page (with editable yellow [Author names and affiliations]) + Table of Contents
  - Pages 2-12: Supplementary Figs. S1-S11 (high-res 350 DPI PNGs, aspect-ratio preserved,
                1 figure per A4 page) + full formatted English legends (bold panel letters,
                italic statistical symbols, literal * / ** significance markers preserved)
  - Pages 13-14: Real editable Word tables for Supplementary Tables S1, S2, and S3
                 compiled directly from verified Reviewer-1 hardening CSVs.
"""
from __future__ import annotations

import os
from pathlib import Path
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor
import pandas as pd
from PIL import Image

ROOT = Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve()
SUITE_V12 = ROOT / "global_nature_hansen2022_suite_v12"
SUPP_FIGS = SUITE_V12 / "supplementary_figures"
MS_DIR = SUITE_V12 / "manuscript_v12_corrected"
R1_DIR = SUITE_V12 / "reviewer1_hardening"
OUT_DIR = SUITE_V12 / "natcomms_submission_package"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

# Match only genuine markdown bold panel letters (**a**, **b, c**, **d–f**) and italic variable tokens (*q*, *P*, *n*, etc.)
INLINE_TOKEN_RE = re.compile(
    r"(\*\*[a-z](?:[,\s–-]+[a-z])*\*\*|(?<!\*)\*[A-Za-z](?:[A-Za-z\s-]{0,12}[A-Za-z])?\*(?!\*))"
)


def parse_raw_supp_legends(md_path: Path) -> dict[str, tuple[str, str]]:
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
        legends[sid] = (title, body)
    assert len(legends) == 11, f"Expected 11 supplementary legends, got {len(legends)}"
    return legends


def set_run_font(run, name: str = "Arial", size_pt: float = 9.0, bold: bool = False, italic: bool = False,
                 color_rgb: tuple[int, int, int] = (0, 0, 0)) -> None:
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(*color_rgb)
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        rFonts.set(qn(f"w:{attr}"), name)


def add_formatted_legend(doc: Document, sid: str, title: str, body: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.15

    r_hdr = p.add_run(f"Supplementary Fig. {sid} | {title} ")
    set_run_font(r_hdr, size_pt=8.5, bold=True)

    for tok in INLINE_TOKEN_RE.split(body):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            set_run_font(r, size_pt=8.5, bold=True)
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            set_run_font(r, size_pt=8.5, italic=True)
        else:
            r = p.add_run(tok)
            set_run_font(r, size_pt=8.5)


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D0D0D0"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def add_word_table(doc: Document, title: str, subtitle: str, df: pd.DataFrame, font_pt: float = 7.2) -> None:
    p_t = doc.add_paragraph()
    p_t.paragraph_format.space_before = Pt(4)
    p_t.paragraph_format.space_after = Pt(2)
    p_t.paragraph_format.keep_with_next = True
    set_run_font(p_t.add_run(title), size_pt=9.5, bold=True)

    p_s = doc.add_paragraph()
    p_s.paragraph_format.space_before = Pt(0)
    p_s.paragraph_format.space_after = Pt(4)
    p_s.paragraph_format.keep_with_next = True
    set_run_font(p_s.add_run(subtitle), size_pt=8.0, color_rgb=(50, 50, 50))

    tbl = doc.add_table(rows=len(df) + 1, cols=len(df.columns))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header row
    for c_idx, col_name in enumerate(df.columns):
        cell = tbl.cell(0, c_idx)
        set_cell_shading(cell, "EFEFEF")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p.add_run(str(col_name)), size_pt=font_pt, bold=True)

    # Data rows
    for r_idx, (_, row) in enumerate(df.iterrows(), start=1):
        fill = "FFFFFF" if r_idx % 2 == 1 else "FAFAFA"
        for c_idx, val in enumerate(row.values):
            cell = tbl.cell(r_idx, c_idx)
            set_cell_shading(cell, fill)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            set_run_font(p.add_run(str(val)), size_pt=font_pt)


def build_supplementary_docx() -> Path:
    legends = parse_raw_supp_legends(MS_DIR / "V12_Supplementary_Figure_Legends_S1toS11_EN.md")
    doc = Document()

    # Configure A4 page with clean 18 mm margins
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.top_margin = Mm(16)
    sec.bottom_margin = Mm(16)
    sec.left_margin = Mm(18)
    sec.right_margin = Mm(18)

    # Subtle header/footer
    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_run_font(hdr.add_run("Supplementary Information | Nature Communications"), size_pt=7.5, color_rgb=(100, 100, 100))

    # =========================================================================
    # PAGE 1: Cover Page & Table of Contents
    # =========================================================================
    p0 = doc.add_paragraph()
    p0.paragraph_format.space_after = Pt(6)
    set_run_font(p0.add_run("SUPPLEMENTARY INFORMATION"), size_pt=10.5, bold=True, color_rgb=(70, 70, 70))

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_after = Pt(10)
    set_run_font(p_title.add_run(MANUSCRIPT_TITLE), size_pt=15.0, bold=True)

    p_auth = doc.add_paragraph()
    p_auth.paragraph_format.space_after = Pt(14)
    r_auth = p_auth.add_run("[Author names and affiliations]")
    set_run_font(r_auth, size_pt=10.0, italic=True, color_rgb=(156, 0, 6))
    r_auth.font.highlight_color = WD_COLOR_INDEX.YELLOW

    p_toc_h = doc.add_paragraph()
    p_toc_h.paragraph_format.space_after = Pt(6)
    set_run_font(p_toc_h.add_run("Contents"), size_pt=11.5, bold=True)

    for idx, (sid, _) in enumerate(SUPP_STEMS, start=1):
        p_item = doc.add_paragraph()
        p_item.paragraph_format.space_before = Pt(1)
        p_item.paragraph_format.space_after = Pt(3)
        set_run_font(p_item.add_run(f"Supplementary Fig. {sid}. "), size_pt=8.5, bold=True)
        set_run_font(p_item.add_run(f"{legends[sid][0]} (p. {idx + 1})"), size_pt=8.5)

    p_sep = doc.add_paragraph()
    p_sep.paragraph_format.space_before = Pt(4)
    p_sep.paragraph_format.space_after = Pt(4)
    set_run_font(p_sep.add_run("─" * 78), size_pt=7.5, color_rgb=(180, 180, 180))

    table_toc = [
        ("Supplementary Table S1.", "Human cross-boundary fusion objective and fixed-weight sensitivity (7 Yeo networks). (p. 13)"),
        ("Supplementary Table S2.", "Human strict leave-region-and-donor-out (LRDO) and donor-split audit. (p. 13)"),
        ("Supplementary Table S3.", "Human signal-injection detection floor calibration (SomMot & DMN). (p. 14)"),
    ]
    for bold_k, desc_k in table_toc:
        p_t = doc.add_paragraph()
        p_t.paragraph_format.space_before = Pt(1)
        p_t.paragraph_format.space_after = Pt(3)
        set_run_font(p_t.add_run(bold_k + " "), size_pt=8.5, bold=True)
        set_run_font(p_t.add_run(desc_k), size_pt=8.5)

    p_note = doc.add_paragraph()
    p_note.paragraph_format.space_before = Pt(12)
    set_run_font(
        p_note.add_run(
            "Note: All underlying numeric tables for Main Figs. 1–6 and Supplementary Tables S1–S3 are provided in "
            "Source_Data_Main_Fig1to6.xlsx. Analysis and figure-rendering code are archived in the accompanying "
            "Code Availability release package."
        ),
        size_pt=8.2,
        color_rgb=(60, 60, 60),
    )

    # =========================================================================
    # PAGES 2-12: Supplementary Figs. S1-S11 (1 figure + full legend per page)
    # =========================================================================
    max_w_in = 6.85
    max_h_in = 7.45
    for sid, png_name in SUPP_STEMS:
        doc.add_page_break()
        png_path = SUPP_FIGS / png_name
        assert png_path.exists(), f"Missing {png_path}"
        with Image.open(png_path) as im:
            iw, ih = im.size
        asp = iw / float(ih)
        if max_w_in / max_h_in > asp:
            use_h = max_h_in
            use_w = use_h * asp
        else:
            use_w = max_w_in
            use_h = use_w / asp

        p_lbl = doc.add_paragraph()
        p_lbl.paragraph_format.space_before = Pt(0)
        p_lbl.paragraph_format.space_after = Pt(4)
        set_run_font(p_lbl.add_run(f"Supplementary Fig. {sid}"), size_pt=10.5, bold=True)

        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(0)
        p_img.paragraph_format.space_after = Pt(4)
        p_img.add_run().add_picture(str(png_path), width=Inches(use_w))

        title, body = legends[sid]
        add_formatted_legend(doc, sid, title, body)

    # =========================================================================
    # PAGE 13: Supplementary Tables S1 & S2
    # =========================================================================
    doc.add_page_break()

    df_s1 = pd.read_csv(R1_DIR / "v12_r1_human_fusion_objective_sensitivity.csv")
    s1_keep = [
        "Molecular_Only_vs_0.5", "Residual_Only_vs_0.5", "Nested_Pointwise_MSE",
        "Nested_Pairwise_RankAcc", "Nested_Pairwise_LogLoss", "Fixed_Res_w0.05",
        "Fixed_Res_w0.125", "Fixed_Res_w0.25", "Fixed_Res_w0.5", "Fixed_Res_w1.0",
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
            "Min 7-net q": f"{best['q_bh_7net']:.3f} ({best['network']})",
        })
    add_word_table(
        doc,
        "Supplementary Table S1 | Human local cross-boundary fusion objective and fixed-weight sensitivity.",
        "Evaluated on all 584 AHBA left-hemisphere same-Desikan-Killiany pairs (SomMot n = 72, Default/DMN n = 166; 20-mm block inference).",
        pd.DataFrame(s1_rows),
        font_pt=7.0,
    )

    p_gap = doc.add_paragraph()
    p_gap.paragraph_format.space_before = Pt(6)
    p_gap.paragraph_format.space_after = Pt(2)

    df_s2 = pd.read_csv(R1_DIR / "v12_r1_human_lrdo_and_donor_split.csv")
    key_metrics = ["Molecular_Only", "Geometry_Only", "Nested_Pairwise_LogLoss_Inc", "Fixed_Res_w0.125_Inc"]
    s2_specs = (
        [("Region_Holdout", "All_pairs", "SomMot", m) for m in key_metrics]
        + [("Region_Holdout", "All_pairs", "Default", m) for m in key_metrics]
        + [("Strict_LRDO", "All_pairs", "SomMot", m) for m in key_metrics]
        + [("Strict_LRDO", "All_pairs", "Default", m) for m in key_metrics]
        + [
            ("Strict_LRDO", "Same_donor", "SomMot", "Molecular_Only"),
            ("Strict_LRDO", "Cross_donor", "SomMot", "Molecular_Only"),
        ]
    )
    s2_rows = []
    for holdout_k, stratum_k, net_k, met_k in s2_specs:
        r = df_s2[
            (df_s2["holdout"] == holdout_k)
            & (df_s2["stratum"] == stratum_k)
            & (df_s2["network"] == net_k)
            & (df_s2["metric"] == met_k)
        ].iloc[0]
        is_inc = met_k.endswith("_Inc")
        est_s = f"{r['mean']*100:+.1f} pp" if is_inc else f"{r['mean']*100:.1f}%"
        s2_rows.append({
            "Holdout": holdout_k,
            "Stratum": stratum_k,
            "Net": net_k,
            "Metric": met_k.replace("_Inc", " Δ"),
            "n": int(r["n_pairs"]),
            "Estimate (95% CI)": f"{est_s} [{r['ci_low']*100:.1f}, {r['ci_high']*100:.1f}]",
            "P (block)": f"{r['p_val']:.4f}",
        })
    add_word_table(
        doc,
        "Supplementary Table S2 | Region-holdout versus strict leave-region-and-donor-out (LRDO) audit.",
        "Strict LRDO excludes both the entire test region (+ 6-mm buffer) and test pair donor(s); full 102-row table in Source Data.",
        pd.DataFrame(s2_rows),
        font_pt=6.8,
    )

    # =========================================================================
    # PAGE 14: Supplementary Table S3
    # =========================================================================
    doc.add_page_break()
    df_s3 = pd.read_csv(R1_DIR / "v12_r1_human_signal_injection_calibration.csv")
    s3_rows = []
    for _, r in df_s3.iterrows():
        k_rep = int(r["n_replicates"])
        s3_rows.append({
            "Network": f"{r['network']} (n={int(r['n_pairs'])})",
            "Regime (K genes)": "20 (0.13%)" if int(r["k_implanted_genes"]) == 20 else "639 (4%)",
            "SNR (SD)": f"{r['implanted_snr_sd']:.2f}",
            "Resid acc": f"{r['resid_acc_mean']*100:.1f}%",
            "Resid det": f"{int(r['resid_detect_k'])}/{k_rep}",
            "w=0.125 Δpp": f"{r['fixw0125_inc_pp_mean']:+.1f}",
            "w=0.125 det (95% CI)": f"{int(r['fixw0125_detect_k'])}/{k_rep} ({r['fixw0125_ci_low']*100:.0f}–{r['fixw0125_ci_high']*100:.0f}%)",
            "w=0.25 det": f"{int(r['fixw0250_detect_k'])}/{k_rep}",
        })
    add_word_table(
        doc,
        "Supplementary Table S3 | Human local cross-boundary signal-injection detection floor calibration.",
        "Exact dual-kernel Ridge (alpha = 500, verified < 1e-6 vs sklearn) across 20 replicates per nonzero amplitude; nominal two-sided block sign-flip P < 0.05 with Clopper–Pearson 95% binomial CIs.",
        pd.DataFrame(s3_rows),
        font_pt=7.2,
    )

    out_docx = OUT_DIR / "Supplementary_Information_NatureComms.docx"
    doc.save(str(out_docx))
    print(f"[SI DOCX OK] {out_docx} ({out_docx.stat().st_size/1024/1024:.2f} MB, 11 figs + 3 tables)", flush=True)
    return out_docx


if __name__ == "__main__":
    build_supplementary_docx()
