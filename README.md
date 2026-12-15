# Predicting Functional Network Membership from Static Gene Expression in Mice and Humans

Official analysis, statistical hardening, figure-rendering, and submission-packaging code repository accompanying the manuscript:

> **Predicting functional network membership from static gene expression in mice and humans**  
> *(Target journal: Nature Communications)*

## Repository Structure

```text
natcomms_v12_code_availability/
├── README.md
├── INPUT_DATA_MANIFEST.md          # All 11 public repositories, URLs, DOIs & expected paths
├── requirements.txt                # Python 3.12 scientific stack
├── LICENSE                         # MIT License
├── CITATION.cff                    # Zenodo / GitHub citation metadata
├── run_workflow_verification.py    # Zero-data syntax, regex path-hygiene & import smoke test
├── scripts/                        # End-to-end human (H1-H5 + Reviewer-1 hardening), v7/v8/v9 mouse & ZOOM scripts
│   ├── run_h1_ahba_build_and_macro_audit.py
│   ├── run_h2_h3_human_geometry_and_local.py
│   ├── run_h4_h5_msc_and_cellular_validation.py
│   ├── run_v12_reviewer1_human_local_hardening.py
│   ├── v7_step1..4_*.py / v8_step1..3_*.py / v9_step1..2_*.py
│   └── run_zoom_p1_*.py
├── zoom_p1_sensitivity/            # ZOOM PLS + differential stability + cellular GSS sensitivity
├── lib/                            # Shared statistical and preprocessing helper modules
├── figure_rendering_v12/           # All 6 Main Figures (Fig. 1-6) & 11 Supplementary Figures (Fig. S1-S11)
├── lib_render_helpers/             # Sanitized rendering helper modules
├── submission_pipeline/            # Stage-6 SI PDF, Source Data Excel, Cover Letter & manuscript builder
└── verified_summary_tables/        # Reviewer-1 hardening CSVs for direct inspection
```

## Quick Start

1. **Install dependencies** (Python 3.12 recommended):
   ```bash
   python -m venv .venv
   pip install -r requirements.txt
   ```
2. **Run standalone zero-data code verification**:
   ```bash
   python run_workflow_verification.py
   ```
3. **Download public datasets** listed in `INPUT_DATA_MANIFEST.md` and set `ALLEN_DATA_ROOT`:
   ```bash
   export ALLEN_DATA_ROOT=/path/to/allen_data
   ```
4. **End-to-end execution order**:
   - **Stage 1 (Human pipelines & Reviewer-1 hardening)**:
     ```bash
     python scripts/run_h1_ahba_build_and_macro_audit.py
     python scripts/run_h2_h3_human_geometry_and_local.py
     python scripts/run_h4_h5_msc_and_cellular_validation.py
     python scripts/run_v12_reviewer1_human_local_hardening.py
     ```
   - **Stage 2 (Mouse hardening, omnibus nulls, exact R3, shifts & ZOOM sensitivity)**:
     Run `scripts/v7_step*.py`, `scripts/v8_step*.py`, `scripts/v9_step*.py`, and `zoom_p1_sensitivity/run_zoom_p1_*.py`.
   - **Stage 3 (Publication figures — 17 plates + unified Graphical Abstract at 350 DPI, pure-black Arial >= 5.0 pt)**:
     ```bash
     python figure_rendering_v12/render_v12_main_figs1to6.py
     python figure_rendering_v12/render_v12_supp_batch1_S1toS6.py
     python figure_rendering_v12/render_v12_supp_batch2_S7toS11.py
     python figure_rendering_v12/render_v12_graphical_abstract.py
     ```
   - **Stage 4 (Submission package — SI PDF, Source Data Excel, Cover Letter & Reporting Summary)**:
     ```bash
     python submission_pipeline/build_natcomms_submission_package.py
     ```

## License & Citation
Code is released under the MIT License (`LICENSE`). Cite via `CITATION.cff` and the permanent Zenodo DOI once minted.
