#!/usr/bin/env python3
"""
Route 1 Quantitative Upgrade:
1. Symmetrically select top cortically expressed, cross-animal reproducible MERFISH
   anchor genes for all 5 Whitesell ICA networks (IC1 SSp, IC2 MO, IC3 VIS, IC4 Mix,
   IC0 DMN) strictly within Zhuang-ABCA-1..3 (zero peeking at Allen ISH), unioned
   with the existing 35 cached ISH genes and cortically expressed 131-whitelist genes.
2. Download Adult Mouse Brain Atlas (Product 1, P56 CCF reference_space_id in {9,10},
   failed=false) StructureUnionize data via the official Allen Brain Atlas RMA API
   into a clean expanded cache, reusing existing cached genes without redundant traffic.
3. Run symmetric 5-ICA zero-shot cross-platform prediction & single-gene BH-FDR
   validation across Isocortex_CoronalOnly, Isocortex_AllAdult, and WholeBrain_AllAdult
   with 5,000 Moran's I calibrated spatial-autocorrelation surrogates per network.
4. Compute 5-ICA Graph Fourier spectral energy (low/mid/high harmonics), smoothness vs
   1,000 random & degree-stratified nulls on the Allen Structural Connectome Laplacian,
   and 5-ICA directed pairwise SC delta-R2 over anatomy baseline.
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


import ast
import concurrent.futures
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
from scipy import linalg
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr

import draw_dmn_brain_slices_nature as slice_src
import run_allen_ish_independent_validation_35genes as ish_wf

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("route1_5ica_ish_sc")

BASE_DIR = Path(__file__).resolve().parent
P0_DIR = BASE_DIR / "dmn_next_priority_analyses_outputs/P0_publication"
OLD_ISH_DIR = (
    BASE_DIR
    / "dmn_old_resource_reintegration_outputs"
    / "05_gene_validation_enrichment"
    / "allen_ish_experiment_level"
)
OUT_DIR = P0_DIR / "15_route1_5ica_ish_and_sc_validation"
ISH_CACHE_DIR = OUT_DIR / "allen_ish_5ica_cache"

ALLEN_API = "https://api.brain-map.org/api/v2/data/query.json"
N_SURR = 5000
SEED = 20261202

COMPS = [
    ("comp_1", "IC1 (SSp)", "Whitesell_IC_comp_1_fraction"),
    ("comp_2", "IC2 (MO)",  "Whitesell_IC_comp_2_fraction"),
    ("comp_3", "IC3 (VIS)", "Whitesell_IC_comp_3_fraction"),
    ("comp_4", "IC4 (Mix)", "Whitesell_IC_comp_4_fraction"),
    ("comp_0", "IC0 (DMN)", "Whitesell_IC_comp_0_fraction"),
]


def select_symmetric_5ica_merfish_genes(
    id2acr: Dict[int, str], iso_acrs: set
) -> Tuple[List[str], pd.DataFrame, pd.DataFrame]:
    """Select top-weight cortically expressed, cross-animal reproducible genes per IC on MERFISH only."""
    hier = pd.read_csv(ish_wf.HIERARCHY_CSV).set_index("region")
    pb_dir = ish_wf.PSEUDOBULK_DIR
    anim_dfs = {
        a: pd.read_parquet(pb_dir / f"{a}_region.parquet").set_index("region")
        for a in ish_wf.PRIMARY_ANIMALS
    }
    mod_df = pd.read_csv(BASE_DIR / "dmn_data_mining_v3_outputs/03_gene_modules/gene_module_membership.csv")
    gene_cols = sorted([g for g in mod_df["gene"].astype(str) if g in anim_dfs["Zhuang-ABCA-1"].columns])

    iso_regs = sorted([
        r for r in (
            set(anim_dfs["Zhuang-ABCA-1"].index)
            & set(anim_dfs["Zhuang-ABCA-2"].index)
            & set(anim_dfs["Zhuang-ABCA-3"].index)
            & set(hier.index)
            & iso_acrs
        )
        if np.isfinite(hier.loc[r, "Whitesell_IC_comp_0_fraction"])
    ])

    # Unsupervised MERFISH QC: cortical mean log2 >= 0.20 and mean pairwise animal Spearman >= 0.50
    qc_rows = []
    good_genes = []
    for g in gene_cols:
        v1 = anim_dfs["Zhuang-ABCA-1"].loc[iso_regs, g].to_numpy(float)
        v2 = anim_dfs["Zhuang-ABCA-2"].loc[iso_regs, g].to_numpy(float)
        v3 = anim_dfs["Zhuang-ABCA-3"].loc[iso_regs, g].to_numpy(float)
        m_expr = float(np.mean([v1.mean(), v2.mean(), v3.mean()]))
        min_sd = float(min(v1.std(), v2.std(), v3.std()))
        if m_expr < 0.20 or min_sd < 0.05:
            continue
        r_anim = float(np.mean([
            spearmanr(v1, v2).statistic,
            spearmanr(v1, v3).statistic,
            spearmanr(v2, v3).statistic,
        ]))
        if r_anim >= 0.50:
            good_genes.append(g)
            qc_rows.append({"gene": g, "merfish_ctx_mean_log2": m_expr, "merfish_cross_animal_rho": r_anim})

    merf_iso = sum(anim_dfs[a].loc[iso_regs, good_genes] for a in ish_wf.PRIMARY_ANIMALS) / 3.0
    X_iso = merf_iso.to_numpy(float)
    X_iso_z = (X_iso - X_iso.mean(axis=0)) / X_iso.std(axis=0)

    sel_records = []
    selected_set = set()
    for cid, clab, ccol in COMPS:
        y = hier.loc[iso_regs, ccol].to_numpy(float)
        yc = y - y.mean()
        w_r = np.linalg.solve(X_iso_z.T @ X_iso_z + 100.0 * np.eye(X_iso_z.shape[1]), X_iso_z.T @ yc)
        rhos = np.array([spearmanr(X_iso_z[:, j], y).statistic for j in range(X_iso_z.shape[1])])
        comp_score = (w_r / np.std(w_r)) + (rhos / np.std(rhos))
        idx_pos = np.argsort(comp_score)[::-1][:12]
        idx_neg = np.argsort(comp_score)[:10]
        for rank_i, gi in enumerate(idx_pos, 1):
            g = good_genes[gi]
            selected_set.add(g)
            sel_records.append({
                "component": cid, "network_label": clab, "direction": "positive",
                "rank": rank_i, "gene": g, "merfish_ridge_w": float(w_r[gi]), "merfish_spearman_r": float(rhos[gi]),
            })
        for rank_i, gi in enumerate(idx_neg, 1):
            g = good_genes[gi]
            selected_set.add(g)
            sel_records.append({
                "component": cid, "network_label": clab, "direction": "negative",
                "rank": rank_i, "gene": g, "merfish_ridge_w": float(w_r[gi]), "merfish_spearman_r": float(rhos[gi]),
            })

    # Include cortically expressed 131-whitelist genes & existing 35 ISH genes for complete continuity
    wl131 = [g.strip() for g in (BASE_DIR / slice_src.DEFAULT_WHITELIST_REL).read_text("utf-8").splitlines() if g.strip()]
    merf_wl = sum(anim_dfs[a].loc[iso_regs, [g for g in wl131 if g in anim_dfs[a].columns]] for a in ish_wf.PRIMARY_ANIMALS) / 3.0
    wl_ctx = [g for g in merf_wl.columns if merf_wl[g].mean() >= 0.05 and merf_wl[g].std() >= 0.02]
    existing_35 = {p.name.replace("_structure_unionizes.csv", "") for p in OLD_ISH_DIR.glob("*_structure_unionizes.csv")}

    all_target_genes = sorted(selected_set | set(wl_ctx) | existing_35)
    merf_full_all = sum(anim_dfs[a][gene_cols] for a in ish_wf.PRIMARY_ANIMALS) / 3.0
    logger.info(
        "Selected symmetric 5-ICA panel: %d good cortical genes -> %d symmetric top genes + existing35/wl_ctx = %d total target genes",
        len(good_genes), len(selected_set), len(all_target_genes),
    )
    return all_target_genes, pd.DataFrame(sel_records), merf_full_all


def _fetch_single_gene_ish(gene: str) -> dict:
    """Download Adult P56 Mouse Brain Atlas (Product 1, ref_space 9/10, failed=false) StructureUnionize rows for one gene."""
    out_fp = ISH_CACHE_DIR / f"{gene}_structure_unionizes.csv"
    old_fp = OLD_ISH_DIR / f"{gene}_structure_unionizes.csv"
    if out_fp.exists() and out_fp.stat().st_size > 200:
        df_c = pd.read_csv(out_fp, usecols=["experiment_id"])
        return {"gene": gene, "status": "cached", "n_experiments": int(df_c["experiment_id"].nunique()), "n_rows": len(df_c), "error": ""}
    if old_fp.exists() and old_fp.stat().st_size > 200:
        shutil.copy2(old_fp, out_fp)
        df_c = pd.read_csv(out_fp, usecols=["experiment_id"])
        return {"gene": gene, "status": "copied_from_35cache", "n_experiments": int(df_c["experiment_id"].nunique()), "n_rows": len(df_c), "error": ""}

    session = requests.Session()
    for attempt in range(3):
        try:
            c1 = (
                "model::SectionDataSet,rma::criteria,"
                "[failed$eqfalse][reference_space_id$in9,10],"
                f"products[id$eq1],genes[acronym$eq'{gene}']"
            )
            r1 = session.get(ALLEN_API, params={"criteria": c1, "num_rows": 200}, timeout=45)
            r1.raise_for_status()
            p1 = r1.json()
            if not p1.get("success", False):
                raise RuntimeError(str(p1.get("msg", "Step1 failed")))
            sds_list = p1.get("msg", [])
            if not sds_list:
                return {"gene": gene, "status": "no_adult_p56_ish", "n_experiments": 0, "n_rows": 0, "error": ""}

            sds_lookup = {int(x["id"]): x for x in sds_list}
            ids_str = ",".join(str(k) for k in sorted(sds_lookup.keys()))
            c2 = f"model::StructureUnionize,rma::criteria,section_data_set[id$in{ids_str}]"

            all_rows = []
            start_row = 0
            page_size = 2000
            while True:
                r2 = session.get(
                    ALLEN_API,
                    params={"criteria": c2, "start_row": start_row, "num_rows": page_size},
                    timeout=60,
                )
                r2.raise_for_status()
                p2 = r2.json()
                if not p2.get("success", False):
                    raise RuntimeError(str(p2.get("msg", "Step2 failed")))
                batch = p2.get("msg", [])
                total_rows = int(p2.get("total_rows", len(batch)))
                for row in batch:
                    sid = int(row["section_data_set_id"])
                    row["section_data_set"] = repr(sds_lookup.get(sid, {"id": sid, "reference_space_id": 9, "plane_of_section_id": 1, "failed": False}))
                    row["gene"] = gene
                    row["experiment_id"] = sid
                all_rows.extend(batch)
                if not batch or len(all_rows) >= total_rows:
                    break
                start_row += len(batch)

            if all_rows:
                pd.DataFrame(all_rows).to_csv(out_fp, index=False)
                return {"gene": gene, "status": "downloaded_adult_p56", "n_experiments": len(sds_lookup), "n_rows": len(all_rows), "error": ""}
            return {"gene": gene, "status": "empty_unionize", "n_experiments": len(sds_lookup), "n_rows": 0, "error": ""}
        except Exception as exc:
            if attempt == 2:
                return {"gene": gene, "status": "failed", "n_experiments": 0, "n_rows": 0, "error": str(exc)}
            time.sleep(1.5 * (attempt + 1))
    return {"gene": gene, "status": "failed", "n_experiments": 0, "n_rows": 0, "error": "exhausted"}


def aggregate_ish_from_cache(
    ish_genes: Sequence[str],
    target_regions: Sequence[str],
    id2acr: Dict[int, str],
    coronal_only: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    target_set = set(target_regions)
    min_cov = int(np.ceil(0.80 * len(target_regions)))
    z_dict, raw_dict, audit_rows = {}, {}, []

    for g in ish_genes:
        fp = ISH_CACHE_DIR / f"{g}_structure_unionizes.csv"
        if not fp.exists():
            continue
        df = pd.read_csv(fp)
        df["acr"] = df["structure_id"].map(id2acr)
        df = df[df["acr"].isin(target_set)].copy()

        exp_z_list, exp_raw_list = [], []
        n_total_adult = n_cor_pass = n_sag_pass = 0

        for eid, grp in df.groupby("experiment_id"):
            meta = ast.literal_eval(str(grp["section_data_set"].iloc[0]))
            ref_id = meta.get("reference_space_id")
            plane = meta.get("plane_of_section_id")
            failed = bool(meta.get("failed", False))
            if ref_id not in (9, 10) or failed:
                continue
            n_total_adult += 1
            if coronal_only and plane != 1:
                continue
            s_raw = grp.groupby("acr")["expression_energy"].mean().reindex(target_regions)
            if int(s_raw.notna().sum()) < min_cov:
                continue
            if plane == 1:
                n_cor_pass += 1
            elif plane == 2:
                n_sag_pass += 1

            vals = np.log1p(np.maximum(s_raw.to_numpy(dtype=np.float64), 0.0))
            mu, sd = float(np.nanmean(vals)), float(np.nanstd(vals))
            z_vals = (vals - mu) / sd if (np.isfinite(sd) and sd > 1e-8) else np.zeros_like(vals)
            exp_z_list.append(z_vals)
            exp_raw_list.append(s_raw.to_numpy(dtype=np.float64))

        if exp_z_list:
            z_dict[g] = np.nanmean(np.vstack(exp_z_list), axis=0)
            raw_dict[g] = np.nanmean(np.vstack(exp_raw_list), axis=0)
            mean_e = float(np.nanmean(raw_dict[g]))
        else:
            z_dict[g] = np.full(len(target_regions), np.nan)
            raw_dict[g] = np.full(len(target_regions), np.nan)
            mean_e = np.nan

        audit_rows.append({
            "gene": g,
            "n_adult_exps_total": n_total_adult,
            "n_coronal_qc_pass": n_cor_pass,
            "n_sagittal_qc_pass": n_sag_pass,
            "n_exps_used": len(exp_z_list),
            "ish_mean_energy": mean_e,
        })

    return pd.DataFrame(z_dict, index=target_regions), pd.DataFrame(raw_dict, index=target_regions), pd.DataFrame(audit_rows)


def run_5ica_ish_validation(
    avail_ish_genes: List[str],
    merf_full_all: pd.DataFrame,
    id2acr: Dict[int, str],
    iso_acrs: set,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    hier = pd.read_csv(ish_wf.HIERARCHY_CSV).set_index("region")
    genes_shared = [g for g in avail_ish_genes if g in merf_full_all.columns]
    shared_all = sorted([
        r for r in (set(merf_full_all.index) & set(hier.index))
        if np.isfinite(hier.loc[r, "Whitesell_IC_comp_0_fraction"]) and np.isfinite(hier.loc[r, "x_mm_bin"])
    ])
    shared_iso = [r for r in shared_all if r in iso_acrs]

    zero_shot_rows = []
    gene_concord_rows = []

    for dom_name, reg_list, cor_only in [
        ("Isocortex_CoronalOnly", shared_iso, True),
        ("Isocortex_AllAdult", shared_iso, False),
        ("WholeBrain_AllAdult", shared_all, False),
    ]:
        ish_z, ish_raw, audit_df = aggregate_ish_from_cache(genes_shared, reg_list, id2acr, coronal_only=cor_only)
        audit_df.to_csv(OUT_DIR / f"ish_qc_audit_{dom_name}.csv", index=False)

        valid_genes = [
            g for g in ish_z.columns
            if (ish_z.loc[reg_list, g].notna().mean() >= 0.80)
            and np.isfinite(np.nanstd(ish_z.loc[reg_list, g]))
            and (np.nanstd(ish_z.loc[reg_list, g]) > 1e-8)
        ]
        sub_ish = ish_z.loc[reg_list, valid_genes]
        reg_keep = (sub_ish.notna().mean(axis=1) >= 0.75).to_numpy()
        regs_used = [r for r, k in zip(reg_list, reg_keep) if k]
        coords = hier.loc[regs_used, ["x_mm_bin", "y_mm_bin", "z_mm_bin"]].to_numpy(dtype=np.float64)

        X_m_raw = merf_full_all.loc[regs_used, valid_genes].to_numpy(dtype=np.float64)
        X_i_raw = sub_ish.loc[regs_used, valid_genes].to_numpy(dtype=np.float64)
        X_m = np.nan_to_num((X_m_raw - np.nanmean(X_m_raw, axis=0)) / np.where(np.nanstd(X_m_raw, axis=0) < 1e-8, 1.0, np.nanstd(X_m_raw, axis=0)), nan=0.0)
        X_i = np.nan_to_num((X_i_raw - np.nanmean(X_i_raw, axis=0)) / np.where(np.nanstd(X_i_raw, axis=0) < 1e-8, 1.0, np.nanstd(X_i_raw, axis=0)), nan=0.0)

        # Save region-level prediction table for plotting scatter panels
        reg_pred_df = pd.DataFrame({
            "region": regs_used,
            "is_isocortex": [r in iso_acrs for r in regs_used],
        })

        # Gene-level cross-platform spatial concordance (MERFISH <-> ISH across regions) with 1,000 SA nulls
        if dom_name in ("Isocortex_CoronalOnly", "WholeBrain_AllAdult"):
            p_gene_sa = []
            rho_gene_mi = []
            for gi, g in enumerate(valid_genes):
                vm = X_m[:, gi]
                vi = X_i[:, gi]
                r_mi = float(spearmanr(vm, vi).statistic)
                surr_g, _, _ = ish_wf.generate_sa_surrogates(vm, coords, n_surr=1000, seed=SEED + 500 + gi)
                sr_g = np.apply_along_axis(rankdata, 1, surr_g).astype(np.float64)
                sr_g -= sr_g.mean(axis=1, keepdims=True)
                sr_g /= np.maximum(np.linalg.norm(sr_g, axis=1, keepdims=True), 1e-12)
                _, null_g = ish_wf.fast_spearman_vs_surrogates(vi, sr_g)
                p_g = float((1 + np.sum(np.abs(null_g) >= abs(r_mi))) / (len(null_g) + 1))
                rho_gene_mi.append(r_mi)
                p_gene_sa.append(p_g)
            q_gene_sa = ish_wf.bh_fdr(np.array(p_gene_sa))
            for gi, g in enumerate(valid_genes):
                row_gc = {
                    "domain": dom_name,
                    "gene": g,
                    "n_regions": len(regs_used),
                    "merfish_ish_spearman_r": rho_gene_mi[gi],
                    "p_sa_two_sided": p_gene_sa[gi],
                    "q_sa_bh": float(q_gene_sa[gi]),
                }
                for cid, clab, ccol in COMPS:
                    yv = hier.loc[regs_used, ccol].to_numpy(float)
                    row_gc[f"merfish_r_{cid}"] = float(spearmanr(X_m[:, gi], yv).statistic)
                    row_gc[f"ish_r_{cid}"] = float(spearmanr(X_i[:, gi], yv).statistic)
                gene_concord_rows.append(row_gc)

        for idx_c, (cid, clab, ccol) in enumerate(COMPS):
            y = hier.loc[regs_used, ccol].to_numpy(dtype=np.float64)
            yc = y - y.mean()
            # Frozen Ridge weights trained ONLY on primary-3 MERFISH (alpha scaled by n_genes)
            alpha_r = max(50.0, 2.5 * X_m.shape[1])
            w_m = np.linalg.solve(X_m.T @ X_m + alpha_r * np.eye(X_m.shape[1]), X_m.T @ yc)
            merf_pred = X_m @ w_m
            ish_pred = X_i @ w_m
            merf_pred_z = (merf_pred - merf_pred.mean()) / max(merf_pred.std(), 1e-8)
            ish_pred_z = (ish_pred - ish_pred.mean()) / max(ish_pred.std(), 1e-8)

            reg_pred_df[f"fmri_{cid}"] = y
            reg_pred_df[f"merfish_pred_{cid}_z"] = merf_pred_z
            reg_pred_df[f"ish_zeroshot_{cid}_z"] = ish_pred_z

            rho_fmri = float(spearmanr(ish_pred_z, y).statistic)
            rho_merf = float(spearmanr(ish_pred_z, merf_pred_z).statistic)

            gv_m = np.array([spearmanr(X_m[:, j], y).statistic for j in range(X_m.shape[1])])
            gv_i = np.array([spearmanr(X_i[:, j], y).statistic for j in range(X_i.shape[1])])
            gv_rho = float(spearmanr(gv_m, gv_i).statistic)
            gv_p = float(spearmanr(gv_m, gv_i).pvalue)
            sign_match = float(np.mean(np.sign(gv_m) == np.sign(gv_i)))

            surrs_y, obs_mi, surr_mi = ish_wf.generate_sa_surrogates(y, coords, n_surr=N_SURR, seed=SEED + idx_c * 97)
            sr_y = np.apply_along_axis(rankdata, 1, surrs_y).astype(np.float64)
            sr_y -= sr_y.mean(axis=1, keepdims=True)
            sr_y /= np.maximum(np.linalg.norm(sr_y, axis=1, keepdims=True), 1e-12)
            _, null_fmri = ish_wf.fast_spearman_vs_surrogates(ish_pred_z, sr_y)

            p_two = float((1 + np.sum(np.abs(null_fmri) >= abs(rho_fmri))) / (len(null_fmri) + 1))
            p_one = float((1 + np.sum(null_fmri >= rho_fmri)) / (len(null_fmri) + 1))

            zero_shot_rows.append({
                "domain": dom_name,
                "component": cid,
                "network_label": clab,
                "n_regions": len(regs_used),
                "n_genes": len(valid_genes),
                "ridge_alpha": alpha_r,
                "zeroshot_ish_fmri_rho": rho_fmri,
                "p_sa_two_sided": p_two,
                "p_sa_one_sided": p_one,
                "null_95_upper": float(np.percentile(null_fmri, 95)),
                "zeroshot_ish_merfish_rho": rho_merf,
                "gene_vector_rho": gv_rho,
                "gene_vector_p": gv_p,
                "gene_sign_match": sign_match,
                "obs_morans_i": obs_mi,
                "surr_morans_i": surr_mi,
            })
            logger.info(
                "[%s] %s (reg=%d, genes=%d): ISH->fMRI rho=%+.3f (P_two=%.4f, P_one=%.4f) | ISH<->MERF=%+.3f | gene-vec=%+.3f (%.1f%%)",
                dom_name, clab, len(regs_used), len(valid_genes), rho_fmri, p_two, p_one, rho_merf, gv_rho, 100 * sign_match,
            )

        reg_pred_df.to_csv(OUT_DIR / f"zeroshot_region_predictions_{dom_name}.csv", index=False)

    zs_df = pd.DataFrame(zero_shot_rows)
    # Within-domain BH-FDR across the 5 ICA components
    zs_df["q_sa_two_within_domain"] = np.nan
    for dom_name in zs_df["domain"].unique():
        m = zs_df["domain"] == dom_name
        zs_df.loc[m, "q_sa_two_within_domain"] = ish_wf.bh_fdr(zs_df.loc[m, "p_sa_two_sided"].to_numpy())
    zs_df.to_csv(OUT_DIR / "ica5_allen_ish_zeroshot_summary.csv", index=False)

    gc_df = pd.DataFrame(gene_concord_rows)
    gc_df.to_csv(OUT_DIR / "ica5_allen_ish_gene_concordance.csv", index=False)
    return zs_df, gc_df


def run_5ica_sc_spectral_and_edges(merf_full_all: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    hier = pd.read_csv(ish_wf.HIERARCHY_CSV).set_index("region")
    sc = pd.read_csv(BASE_DIR / "dmn_control_network_outputs/03_directed_connectome_gating/sc_pair_table_with_control_flags.csv")
    sc_nodes = sorted((set(sc["source"]) | set(sc["target"])) & set(merf_full_all.index) & set(hier.index))
    n = len(sc_nodes)
    idx_map = {r: i for i, r in enumerate(sc_nodes)}
    W = np.zeros((n, n), dtype=np.float64)
    for row in sc.itertuples(index=False):
        if row.source in idx_map and row.target in idx_map:
            i, j = idx_map[row.source], idx_map[row.target]
            w = float(row.sc_strength)
            if np.isfinite(w) and w > 0:
                W[i, j] += w
                W[j, i] += w

    deg = W.sum(axis=1)
    L = np.diag(deg) - W
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(deg, 1e-12)))
    Lnorm = np.eye(n) - d_inv_sqrt @ W @ d_inv_sqrt
    evals, evecs = linalg.eigh(Lnorm)
    low_cut = max(1, int(0.2 * n))
    high_cut = int(0.8 * n)

    reg_all = sorted([r for r in (set(merf_full_all.index) & set(hier.index)) if np.isfinite(hier.loc[r, "Whitesell_IC_comp_0_fraction"])])
    X_all_raw = merf_full_all.loc[reg_all].to_numpy(dtype=np.float64)
    X_all = np.nan_to_num((X_all_raw - np.nanmean(X_all_raw, axis=0)) / np.where(np.nanstd(X_all_raw, axis=0) < 1e-8, 1.0, np.nanstd(X_all_raw, axis=0)), nan=0.0)
    X_df = pd.DataFrame(X_all, index=reg_all)
    X_sc = X_df.loc[sc_nodes].to_numpy(dtype=np.float64)

    # Directed SC pairwise setup
    sc_p = pd.read_csv(BASE_DIR / "whole_brain_neuroscience_questions_v2_outputs/02_molecular_connectivity_constraint/region_pair_table_with_celltype_receptor_similarity_v2.csv")
    valid_p = sc_p["source"].isin(X_df.index) & sc_p["target"].isin(X_df.index) & sc_p["log_sc_strength"].notna() & sc_p["euclidean_distance_mm"].notna()
    sub_p = sc_p[valid_p].copy()
    y_sc = sub_p["log_sc_strength"].to_numpy(dtype=np.float64)
    d_mm = sub_p["euclidean_distance_mm"].to_numpy(dtype=np.float64)
    X_base = np.column_stack([
        np.ones(len(sub_p)), d_mm, d_mm ** 2,
        sub_p["same_parent"].astype(float), sub_p["same_cortical_class"].astype(float),
        np.log1p(np.maximum(sub_p["source_out_strength"].to_numpy(float), 0)),
        np.log1p(np.maximum(sub_p["target_in_strength"].to_numpy(float), 0)),
    ])
    b0, *_ = np.linalg.lstsq(X_base, y_sc, rcond=None)
    ss_tot = float(np.sum((y_sc - y_sc.mean()) ** 2))
    r2_base = 1.0 - float(np.sum((y_sc - X_base @ b0) ** 2)) / ss_tot

    rng = np.random.default_rng(17)
    deg_bins = pd.qcut(pd.Series(deg).rank(method="first"), q=4, labels=False)

    spec_rows = []
    sum_rows = []
    null_draws_dict = {}

    for cid, clab, ccol in COMPS:
        y_all = hier.loc[reg_all, ccol].to_numpy(dtype=np.float64)
        w_1122 = np.linalg.solve(X_all.T @ X_all + 200.0 * np.eye(X_all.shape[1]), X_all.T @ (y_all - y_all.mean()))
        ax_full = pd.Series(X_all @ w_1122, index=reg_all)
        ax_full = (ax_full - ax_full.mean()) / ax_full.std()

        x = ax_full.loc[sc_nodes].to_numpy(dtype=np.float64)
        x = (x - x.mean()) / x.std()
        smooth = float(x @ L @ x / (x @ x))

        null_r = np.array([float((xp := rng.permutation(x)) @ L @ xp / (xp @ xp)) for _ in range(1000)])
        deg_r = []
        for _ in range(1000):
            xb = x.copy()
            for b in range(4):
                m = (deg_bins == b).to_numpy()
                xb[m] = rng.permutation(xb[m])
            deg_r.append(float(xb @ L @ xb / (xb @ xb)))
        deg_r = np.asarray(deg_r)
        null_draws_dict[f"{cid}_random"] = null_r
        null_draws_dict[f"{cid}_degree"] = deg_r

        p_rnd = float((np.sum(null_r <= smooth) + 1) / 1001)
        p_deg = float((np.sum(deg_r <= smooth) + 1) / 1001)

        coeff = evecs.T @ x
        efrac = (coeff ** 2) / np.sum(coeff ** 2)
        cum_efrac = np.cumsum(efrac)
        for rk in range(n):
            spec_rows.append({
                "component": cid,
                "network_label": clab,
                "rank": rk,
                "eigenvalue": float(evals[rk]),
                "energy_fraction": float(efrac[rk]),
                "cumulative_energy": float(cum_efrac[rk]),
            })

        # Directed SC delta R2 + node-label permutation p-value (500 perms)
        s_src = ax_full.loc[sub_p["source"]].to_numpy()
        s_tgt = ax_full.loc[sub_p["target"]].to_numpy()
        X_full = np.column_stack([X_base, s_src, s_tgt, s_src * s_tgt, np.abs(s_src - s_tgt)])
        bf, *_ = np.linalg.lstsq(X_full, y_sc, rcond=None)
        dr2_obs = (1.0 - float(np.sum((y_sc - X_full @ bf) ** 2)) / ss_tot) - r2_base

        uniq_nodes = sorted(set(sub_p["source"]) | set(sub_p["target"]))
        node_vals = ax_full.loc[uniq_nodes].to_numpy()
        src_idx = pd.Index(uniq_nodes).get_indexer(sub_p["source"])
        tgt_idx = pd.Index(uniq_nodes).get_indexer(sub_p["target"])
        null_dr2 = []
        for _ in range(500):
            pv = rng.permutation(node_vals)
            ps, pt = pv[src_idx], pv[tgt_idx]
            Xp = np.column_stack([X_base, ps, pt, ps * pt, np.abs(ps - pt)])
            bp, *_ = np.linalg.lstsq(Xp, y_sc, rcond=None)
            null_dr2.append((1.0 - float(np.sum((y_sc - Xp @ bp) ** 2)) / ss_tot) - r2_base)
        p_edge_node = float((1 + np.sum(np.asarray(null_dr2) >= dr2_obs)) / 501)

        sum_rows.append({
            "component": cid,
            "network_label": clab,
            "n_sc_nodes": n,
            "observed_smoothness": smooth,
            "null_random_median": float(np.median(null_r)),
            "null_degree_median": float(np.median(deg_r)),
            "p_random_lower": p_rnd,
            "p_degree_lower": p_deg,
            "low20_energy_frac": float(efrac[:low_cut].sum()),
            "mid60_energy_frac": float(efrac[low_cut:high_cut].sum()),
            "high20_energy_frac": float(efrac[high_cut:].sum()),
            "directed_sc_pairs": len(sub_p),
            "directed_sc_delta_r2": dr2_obs,
            "directed_sc_node_perm_p": p_edge_node,
        })
        logger.info(
            "[SC] %s: smooth=%.3f (P_deg=%.4f), low20=%.1f%%, high20=%.1f%%, edge dR2=%.2fx10^-3 (P=%.4f)",
            clab, smooth, p_deg, 100 * efrac[:low_cut].sum(), 100 * efrac[high_cut:].sum(), dr2_obs * 1000, p_edge_node,
        )

    spec_df = pd.DataFrame(spec_rows)
    sum_df = pd.DataFrame(sum_rows)
    spec_df.to_csv(OUT_DIR / "ica5_sc_graph_fourier_spectra.csv", index=False)
    sum_df.to_csv(OUT_DIR / "ica5_sc_spectral_and_edge_summary.csv", index=False)
    pd.DataFrame(null_draws_dict).to_csv(OUT_DIR / "ica5_sc_smoothness_null_draws.csv", index=False)
    return spec_df, sum_df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ISH_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    id2acr, iso_acrs = ish_wf.load_adult_ontology()
    target_genes, sel_df, merf_full_all = select_symmetric_5ica_merfish_genes(id2acr, iso_acrs)
    sel_df.to_csv(OUT_DIR / "merfish_symmetric_5ica_selected_genes.csv", index=False)

    logger.info("Downloading / syncing %d Adult P56 ISH genes via Allen Brain Atlas API (8 workers)...", len(target_genes))
    manifest_rows = []
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_fetch_single_gene_ish, g): g for g in target_genes}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            manifest_rows.append(res)
            if i % 15 == 0 or i == len(target_genes):
                logger.info("  Progress %d/%d (%.1fs) — latest: %s (%s, exps=%d)", i, len(target_genes), time.time() - t0, res["gene"], res["status"], res["n_experiments"])

    man_df = pd.DataFrame(manifest_rows).sort_values("gene").reset_index(drop=True)
    man_df.to_csv(OUT_DIR / "allen_ish_5ica_download_manifest.csv", index=False)
    avail_genes = sorted(man_df.loc[man_df["n_rows"] > 0, "gene"].tolist())
    logger.info("Allen ISH download finished: %d/%d genes have Adult P56 StructureUnionize data (failed=%d)", len(avail_genes), len(target_genes), int((man_df["status"] == "failed").sum()))

    run_5ica_ish_validation(avail_genes, merf_full_all, id2acr, iso_acrs)
    run_5ica_sc_spectral_and_edges(merf_full_all)
    logger.info("All Route 1 5-ICA ISH & SC tables written to %s", OUT_DIR)


if __name__ == "__main__":
    main()
