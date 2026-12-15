"""Standalone zero-data verification harness for natcomms_v12_code_availability.

Checks:
  1. 100% py_compile syntax verification on every .py file in the repository.
  2. Strict case-insensitive regex audit ensuring zero personal/workspace Windows drive paths
     or local file-URI links remain across all .py and .md files (allowing only standard OS
     font/LibreOffice discovery fallbacks such as C:/Windows/Fonts and Program Files/LibreOffice).
  3. Live import smoke test from an empty temporary ALLEN_DATA_ROOT across core v12 renderers,
     Reviewer-1 human hardening module, and Stage-6 submission package builder.
"""
from __future__ import annotations

import os
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parent
DRIVE_RE = re.compile(r'(?<![A-Za-z0-9_])[A-Za-z]:[/\\]')
ALLOWED_SYSTEM_RE = re.compile(r'C:[/\\]Windows[/\\]Fonts', re.I)
FILE_URI_PREFIX = "file:" + "///"


def audit_file_paths(path: Path) -> list[str]:
    hits = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if FILE_URI_PREFIX in line.lower():
            hits.append(f"{path.relative_to(REPO)}:{lineno}: {line.strip()}")
            continue
        if DRIVE_RE.search(line) and not ALLOWED_SYSTEM_RE.search(line):
            cleaned = re.sub(r'https?://\S+', '', line)
            if DRIVE_RE.search(cleaned):
                hits.append(f"{path.relative_to(REPO)}:{lineno}: {line.strip()}")
    return hits


def main() -> None:
    py_files = sorted(REPO.rglob("*.py"))
    md_files = sorted(REPO.rglob("*.md"))
    leaks = []

    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)
        if pf.resolve() == Path(__file__).resolve():
            continue
        leaks.extend(audit_file_paths(pf))

    for mf in md_files:
        leaks.extend(audit_file_paths(mf))

    assert not leaks, "Hardcoded path leaks found:\n" + "\n".join(leaks[:20])

    with tempfile.TemporaryDirectory() as empty_root:
        env = os.environ.copy()
        env["ALLEN_DATA_ROOT"] = empty_root
        env["PYTHONPATH"] = os.pathsep.join([
            str(REPO / "lib"),
            str(REPO / "lib_render_helpers"),
            str(REPO / "figure_rendering_v12"),
            str(REPO / "scripts"),
            str(REPO / "submission_pipeline"),
        ])
        smoke = (
            "import render_v12_main_figs1to6, render_v12_supp_batch1_S1toS6, "
            "render_v12_supp_batch2_S7toS11, render_v12_graphical_abstract, "
            "run_v12_reviewer1_human_local_hardening, build_natcomms_submission_package; "
            "print('CODE_AVAILABILITY_SMOKE_PASS')"
        )
        res = subprocess.run([sys.executable, "-c", smoke], env=env, capture_output=True, text=True, check=True)
        assert "CODE_AVAILABILITY_SMOKE_PASS" in res.stdout, f"Smoke failed:\n{res.stdout}\n{res.stderr}"

    print(
        f"[VERIFICATION PASS] {len(py_files)} .py compiled, {len(md_files)} .md path-clean, "
        f"0 hardcoded drive paths, CODE_AVAILABILITY_SMOKE_PASS!"
    )


if __name__ == "__main__":
    main()
