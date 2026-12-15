"""Export v12 45 References to EndNote RIS, BibTeX, and EndNote-Ready Word (.docx).

Generates in global_nature_hansen2022_suite_v12/natcomms_submission_package/:
  1. v12_references_45.ris              (Standard RIS for EndNote / Zotero with DOIs)
  2. v12_references_45.bib              (Standard BibTeX backup)
  3. V12_Manuscript_EndNote_Ready.docx  (Full v12 manuscript + legends with all static
                                         superscript citations converted to EndNote
                                         temporary citations {Author, Year #N} for
                                         1-click 'Update Citations and Bibliography')
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve()
SUITE_V12 = ROOT / "global_nature_hansen2022_suite_v12"
MS_DIR = SUITE_V12 / "manuscript_v12_corrected"
OUT_DIR = SUITE_V12 / "natcomms_submission_package"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(MS_DIR))
import build_corrected_manuscript as bcm  # noqa: E402


def parse_75_references(md_path: Path) -> list[dict]:
    txt = md_path.read_text(encoding="utf-8")
    m_sec = re.search(r"## References\s*\n(.*?)\n## Figure legends", txt, flags=re.S)
    assert m_sec, "Could not locate ## References section"
    ref_block = m_sec.group(1).strip()

    refs: list[dict] = []
    for line in ref_block.splitlines():
        line = line.strip()
        if not line:
            continue
        m_num = re.match(r"^(\d+)\.\s+(.*)$", line)
        if not m_num:
            continue
        num = int(m_num.group(1))
        rest = m_num.group(2).strip()

        # Extract DOI
        m_doi = re.search(r"https?://doi\.org/(\S+)\s*$", rest)
        doi = m_doi.group(1).rstrip(".") if m_doi else ""
        before_doi = rest[: m_doi.start()].strip() if m_doi else rest

        # Extract (Year).
        m_yr = re.search(r"\((\d{4})\)\.\s*$", before_doi)
        assert m_yr, f"Missing year in ref {num}: {before_doi}"
        year = m_yr.group(1)
        before_yr = before_doi[: m_yr.start()].strip()

        # Split authors | title | journal+vol+pages
        # Strategy: find the sentence end before the journal string
        # Authors end at " et al. " or at the first ". " followed by a capitalized title word after initials
        m_etal = re.search(r"\bet al\.\s+", before_yr)
        if m_etal:
            authors_raw = before_yr[: m_etal.end()].strip()
            after_auth = before_yr[m_etal.end():].strip()
        else:
            # Two or three explicit authors: e.g. "Braga, R. M. & Buckner, R. L. Parallel ..."
            # Find last initial period followed by space + full word (>=2 lowercase letters after capital)
            m_split = re.search(r"([A-Z]\.)\s+([A-Z][a-z]{2,}\b|An\s|On\s|A\s)", before_yr)
            assert m_split, f"Could not split authors/title in ref {num}: {before_yr}"
            idx = m_split.start(2)
            authors_raw = before_yr[:idx].strip()
            after_auth = before_yr[idx:].strip()

        # Split title from journal + optional volume + pages (handles 2026 ahead-of-print journals ending with '.')
        m_jp = re.search(
            r"\.\s+([A-Za-z][A-Za-z.\s]+?)(?:\s+(\d+),\s*([A-Za-z0-9.–-]+))?\.?\s*$",
            after_auth,
        )
        assert m_jp, f"Could not parse journal/vol/pages in ref {num}: {after_auth}"
        title = after_auth[: m_jp.start()].strip().rstrip(".")
        journal = m_jp.group(1).strip().rstrip(".") if not m_jp.group(2) else m_jp.group(1).strip()
        volume = m_jp.group(2) or ""
        pages = m_jp.group(3) or ""
        if "–" in pages:
            sp, ep = pages.split("–", 1)
        elif "-" in pages:
            sp, ep = pages.split("-", 1)
        else:
            sp, ep = pages, ""

        # Parse individual authors
        has_etal = "et al." in authors_raw
        auth_clean = authors_raw.replace("et al.", "").strip().rstrip(",").strip()
        # Split by " & " or ", " before next surname
        parts = [p.strip() for p in re.split(r"\s*&\s*", auth_clean) if p.strip()]
        author_list: list[str] = []
        for p in parts:
            # Handle "Arnatkevičiūtė, A., Fulcher, B. D." -> split after initial period + comma
            sub = re.split(r"(?<=\.)\s*,\s*", p)
            for s in sub:
                s = s.strip().rstrip(",").strip()
                if s:
                    author_list.append(s)

        first_surname = author_list[0].split(",")[0].strip()
        refs.append({
            "num": num,
            "authors": author_list,
            "has_etal": has_etal,
            "first_surname": first_surname,
            "title": title,
            "journal": journal,
            "volume": volume,
            "sp": sp,
            "ep": ep,
            "pages": pages,
            "year": year,
            "doi": doi,
            "raw": line,
        })

    assert len(refs) == 75, f"Expected 75 refs, got {len(refs)}"
    assert [r["num"] for r in refs] == list(range(1, 76)), "Ref numbering not 1..75"
    return refs


def write_ris(refs: list[dict], out_path: Path) -> None:
    lines: list[str] = []
    for r in refs:
        lines.append("TY  - JOUR")
        for au in r["authors"]:
            lines.append(f"AU  - {au}")
        lines.append(f"TI  - {r['title']}")
        lines.append(f"JO  - {r['journal']}")
        lines.append(f"T2  - {r['journal']}")
        lines.append(f"PY  - {r['year']}")
        if r["volume"]:
            lines.append(f"VL  - {r['volume']}")
        if r["sp"]:
            lines.append(f"SP  - {r['sp']}")
        if r["ep"]:
            lines.append(f"EP  - {r['ep']}")
        if r["doi"]:
            lines.append(f"DO  - {r['doi']}")
            lines.append(f"UR  - https://doi.org/{r['doi']}")
        if r["has_etal"]:
            lines.append("N1  - Truncated author list from Nature style; use EndNote 'Find Reference Updates' via DOI to populate full author list.")
        lines.append(f"LB  - ref{r['num']:02d}")
        lines.append("ER  - ")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_bib(refs: list[dict], out_path: Path) -> None:
    entries: list[str] = []
    for r in refs:
        key_auth = re.sub(r"[^a-zA-Z]", "", r["first_surname"]).lower() or f"ref{r['num']}"
        key = f"{key_auth}{r['year']}_ref{r['num']:02d}"
        au_bib = " and ".join(r["authors"] + (["others"] if r["has_etal"] else []))
        fields = [
            f"  author = {{{au_bib}}}",
            f"  title = {{{{{r['title']}}}}}",
            f"  journal = {{{r['journal']}}}",
            f"  year = {{{r['year']}}}",
        ]
        if r["volume"]:
            fields.append(f"  volume = {{{r['volume']}}}")
        if r["pages"]:
            fields.append(f"  pages = {{{r['pages'].replace('–', '--')}}}")
        if r["doi"]:
            fields.append(f"  doi = {{{r['doi']}}}")
        entries.append(f"@article{{{key},\n" + ",\n".join(fields) + "\n}")
    out_path.write_text("\n\n".join(entries) + "\n", encoding="utf-8")


def convert_citations_to_endnote_temp(text: str, ref_by_num: dict[int, dict]) -> tuple[str, set[int]]:
    used: set[int] = set()

    def repl(m: re.Match) -> str:
        spec = m.group(1)
        nums: list[int] = []
        for part in spec.split(","):
            part = part.strip()
            if "–" in part:
                a, b = map(int, part.split("–"))
                nums.extend(range(a, b + 1))
            elif "-" in part:
                a, b = map(int, part.split("-"))
                nums.extend(range(a, b + 1))
            else:
                nums.append(int(part))
        items = []
        for n in nums:
            used.add(n)
            r = ref_by_num[n]
            items.append(f"{r['first_surname']}, {r['year']} #{n}")
        return " {" + "; ".join(items) + "}"

    # Replace citation markers; normalize any double space before punctuation cleanly
    out = re.sub(r"\^\{([0-9,–-]+)\}", repl, text)
    out = re.sub(r"\s+\{", " {", out)
    return out, used


def build_endnote_ready_docx(refs: list[dict], out_docx: Path) -> None:
    ref_by_num = {r["num"]: r for r in refs}
    all_used: set[int] = set()
    converted_blocks: list[tuple[str, str]] = []
    for kind, text in bcm.MANUSCRIPT_BLOCKS:
        new_text, used = convert_citations_to_endnote_temp(text, ref_by_num)
        assert "^{" not in new_text or re.search(r"\^\{[-−0-9a-zA-Z]+\}", new_text), f"Unexpected token: {new_text}"
        all_used.update(used)
        converted_blocks.append((kind, new_text))

    assert all_used == set(range(1, 76)), f"Missing refs in EndNote conversion: {set(range(1,76)) - all_used}"

    W_NS = bcm.W_NS
    with zipfile.ZipFile(bcm.SRC_DOCX, "r") as zin:
        orig_doc = ET.fromstring(zin.read("word/document.xml"))
        orig_body = orig_doc.find(f"./{{{W_NS}}}body")
        orig_sect = orig_body.find(f"./{{{W_NS}}}sectPr")

        new_doc = ET.Element(f"{{{W_NS}}}document")
        new_body = ET.SubElement(new_doc, f"{{{W_NS}}}body")
        for kind, text in converted_blocks:
            new_body.append(bcm.make_paragraph(kind, text))
        new_body.append(bcm.make_paragraph("h1", "References"))
        new_body.append(
            bcm.make_paragraph(
                "body",
                "[[HL:[EndNote will automatically populate the formatted 75-reference bibliography here after you import v12_references_75.ris into a new EndNote library and click 'Update Citations and Bibliography'.]]]",
            )
        )
        for kind, text in bcm.MAIN_FIGURE_LEGENDS:
            new_body.append(bcm.make_paragraph(kind, text))
        if orig_sect is not None:
            new_body.append(orig_sect)

        new_xml = ET.tostring(new_doc, encoding="utf-8", xml_declaration=True)
        with zipfile.ZipFile(out_docx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename == "word/document.xml":
                    zout.writestr(item, new_xml)
                else:
                    zout.writestr(item, zin.read(item.filename))


def main() -> None:
    md_src = MS_DIR / "V12_Manuscript_with_Figure_Legends_NatureComms.md"
    refs = parse_75_references(md_src)

    out_ris = OUT_DIR / "v12_references_75.ris"
    out_bib = OUT_DIR / "v12_references_75.bib"
    out_docx = OUT_DIR / "V12_Manuscript_EndNote_Ready_75refs.docx"

    write_ris(refs, out_ris)
    write_bib(refs, out_bib)
    build_endnote_ready_docx(refs, out_docx)

    # Self-audit counts
    ris_n = out_ris.read_text(encoding="utf-8").count("TY  - JOUR")
    bib_n = out_bib.read_text(encoding="utf-8").count("@article{")
    assert ris_n == 75 and bib_n == 75
    with zipfile.ZipFile(out_docx, "r") as zf:
        xml_txt = zf.read("word/document.xml").decode("utf-8")
    temp_hits = len(re.findall(r"\{[^{}]*#\d+[^{}]*\}", xml_txt))
    print(f"[ENDNOTE EXPORT OK] RIS={ris_n}, BIB={bib_n}, DOCX_TEMP_CITATIONS={temp_hits}", flush=True)
    for p in (out_ris, out_bib, out_docx):
        print(f"  -> {p.name}: {p.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main()
