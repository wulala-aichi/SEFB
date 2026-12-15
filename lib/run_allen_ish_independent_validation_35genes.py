#!/usr/bin/env python3
"""
Step B (Part 2 of Follow-up): Independent Experiment-Level Allen ISH Quantitative
Spatial Validation for the 35/37 High-Confidence Candidate Genes
================================================================================
Resolves the `0/37` independent ISH spatial validation gap using the locally
downloaded Allen Brain Atlas StructureUnionize experiment-level datasets:
  dmn_old_resource_reintegration_outputs/05_gene_validation_enrichment/allen_ish_experiment_level/

Methodological guarantees:
  1. Strict Adult P56 CCF Ontology-1 QC: maps `structure_id` via official
     `allen_structure_tree.json`, requires `reference_space_id in {9, 10}`,
     `failed == False`, and >=80% region coverage per experiment (preventing
     silent contamination from Developing Mouse E11.5-P28 datasets).
  2. Dual Spatial Domains (both reported side-by-side):
       - Isocortex major regions (shared across primary 3 MERFISH animals + ISH)
       - Whole-brain major regions (shared across primary 3 MERFISH animals + ISH)
  3. Reports both Coronal-only (n=19 genes) and All-Adult QC (n=35 genes)
     aggregates, plus raw cortical/whole-brain expression energy audit to flag
     subcortical/brainstem-specific genes with near-zero cortical expression.
  4. Spatial-autocorrelation-preserving null (5,000 draws): exponential-kernel
     Cholesky Gaussian random fields calibrated to match the exact spatial
     autocorrelation (Moran's I) of Whitesell fMRI-DMN (comp_0) across 3D
     region centroids, with rank-matching to the observed DMN distribution.
  5. Zero-shot cross-platform signature transfer: freezes 35-gene Ridge weights
     trained strictly on Zhuang-ABCA primary 3 MERFISH animals and applies them
     without refitting to the independent Allen ISH matrix.

Outputs written to:
  dmn_next_priority_analyses_outputs/P0_publication/12_allen_ish_independent_validation_35genes/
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
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("allen_ish_validation")

BASE_DIR = Path(__file__).resolve().parent
ISH_DIR = (
    BASE_DIR
    / "dmn_old_resource_reintegration_outputs"
    / "05_gene_validation_enrichment"
    / "allen_ish_experiment_level"
)
CAND37_CSV = (
    BASE_DIR
    / "dmn_next_priority_analyses_outputs"
    / "P0_publication"
    / "05_gene_validation_upgrade"
    / "high_confidence_37_gene_validation_upgraded.csv"
)
TREE_JSON = BASE_DIR / "BRAIN_P_release" / "data" / "allen_structure_tree.json"
PSEUDOBULK_DIR = (
    BASE_DIR
    / "dmn_next_priority_analyses_outputs"
    / "P0_publication"
    / "06_animal_resolved_validation"
    / "02_pseudobulk"
)
HIERARCHY_CSV = (
    BASE_DIR
    / "whole_brain_neuroscience_questions_v2_outputs"
    / "03_boundary_hierarchy_gradients"
    / "region_cortical_hierarchy_proxy_table_v2.csv"
)
OUT_DIR = (
    BASE_DIR
    / "dmn_next_priority_analyses_outputs"
    / "P0_publication"
    / "12_allen_ish_independent_validation_35genes"
)

PRIMARY_ANIMALS = ["Zhuang-ABCA-1", "Zhuang-ABCA-2", "Zhuang-ABCA-3"]
N_SURR = 5000
SEED = 2026


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    res = np.empty(m, dtype=np.float64)
    res[order] = q
    out[ok] = res
    return out


def load_adult_ontology() -> Tuple[Dict[int, str], set]:
    tree = json.loads(TREE_JSON.read_text(encoding="utf-8"))
    id2acr: Dict[int, str] = {}
    iso_acrs: set = set()

    def _walk(node, in_iso=False):
        if isinstance(node, list):
            for x in node:
                _walk(x, in_iso)
        elif isinstance(node, dict):
            acr = node.get("acronym")
            now_iso = in_iso or (acr == "Isocortex")
            if "id" in node and acr:
                id2acr[int(node["id"])] = str(acr)
                if now_iso:
                    iso_acrs.add(str(acr))
            for ch in node.get("children", []):
                _walk(ch, now_iso)

    _walk(tree["msg"])
    return id2acr, iso_acrs


def morans_i(x: np.ndarray, W: np.ndarray) -> float:
    xc = x - np.mean(x)
    denom = float(np.dot(xc, xc))
    if denom < 1e-12:
        return 0.0
    num = float(xc @ W @ xc)
    return (len(x) / float(W.sum())) * (num / denom)


def generate_sa_surrogates(
    y: np.ndarray,
    coords_mm: np.ndarray,
    n_surr: int = N_SURR,
    seed: int = SEED,
) -> Tuple[np.ndarray, float, float]:
    """
    Generate rank-matched spatially autocorrelated surrogates of `y` on 3D
    region centroids using an exponential covariance kernel K = exp(-D / tau),
    calibrating `tau` so surrogate Moran's I matches observed Moran's I of `y`.
    """
    D = cdist(coords_mm, coords_mm)
    # Inverse-distance Moran weights (with median distance scale)
    d_med = float(np.median(D[D > 0]))
    W = np.exp(-D / max(d_med, 0.5))
    np.fill_diagonal(W, 0.0)
    obs_mi = morans_i(y, W)
    y_sorted = np.sort(y)

    rng = np.random.default_rng(seed)
    cand_taus = np.geomspace(0.25, 25.0, 28)
    best_tau = 2.0
    best_err = float("inf")
    best_mi = np.nan

    for tau in cand_taus:
        K = np.exp(-D / tau) + 1e-6 * np.eye(len(y))
        L = np.linalg.cholesky(K)
        Z = L @ rng.standard_normal((len(y), 200))
        mis = []
        for j in range(Z.shape[1]):
            order = np.argsort(Z[:, j])
            surr = np.empty_like(y_sorted)
            surr[order] = y_sorted
            mis.append(morans_i(surr, W))
        mean_mi = float(np.mean(mis))
        err = abs(mean_mi - obs_mi)
        if err < best_err:
            best_err = err
            best_tau = float(tau)
            best_mi = mean_mi

    K = np.exp(-D / best_tau) + 1e-6 * np.eye(len(y))
    L = np.linalg.cholesky(K)
    Z = L @ rng.standard_normal((len(y), n_surr))
    surrs = np.empty((n_surr, len(y)), dtype=np.float64)
    for j in range(n_surr):
        order = np.argsort(Z[:, j])
        s = np.empty_like(y_sorted)
        s[order] = y_sorted
        surrs[j] = s

    logger.info(
        "SA null calibrated (n_regions=%d): obs Moran's I=%.3f, surr mean=%.3f, tau=%.2f mm",
        len(y), obs_mi, best_mi, best_tau,
    )
    return surrs, obs_mi, best_tau


def fast_spearman_vs_surrogates(x: np.ndarray, surr_ranks_z: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute Spearman correlation of vector `x` against every row of pre-ranked z-scored surrogates."""
    rx = rankdata(x).astype(np.float64)
    rx -= rx.mean()
    sd = float(np.linalg.norm(rx))
    if sd < 1e-12:
        return np.nan, np.full(surr_ranks_z.shape[0], np.nan)
    rx /= sd
    return float(rx[0]), surr_ranks_z @ rx


def load_merfish_regional_means(genes: Sequence[str]) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Load primary-3 animal regional MERFISH tables and compute cross-animal balanced mean."""
    per_anim: Dict[str, pd.DataFrame] = {}
    common_regs = None
    for a in PRIMARY_ANIMALS:
        df_a = pd.read_parquet(PSEUDOBULK_DIR / f"{a}_region.parquet")
        # Require >= 10 expression cells per region for clean regional pseudobulk
        df_a = df_a[df_a["n_expression_cells"] >= 10].copy()
        df_a = df_a.set_index("region")
        per_anim[a] = df_a[list(genes)]
        common_regs = set(df_a.index) if common_regs is None else (common_regs & set(df_a.index))

    common_regs_sorted = sorted(common_regs)
    # Standardize each gene within each animal across common regions, then average across primary 3
    z_stack = []
    raw_stack = []
    for a in PRIMARY_ANIMALS:
        sub = per_anim[a].loc[common_regs_sorted, list(genes)].to_numpy(dtype=np.float64)
        raw_stack.append(sub)
        mu = np.nanmean(sub, axis=0)
        sd = np.nanstd(sub, axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        z_stack.append((sub - mu) / sd)
    mean_z = np.nanmean(np.stack(z_stack, axis=0), axis=0)
    merfish_df = pd.DataFrame(mean_z, index=common_regs_sorted, columns=list(genes))
    return merfish_df, per_anim


def aggregate_ish_for_domain(
    ish_genes: Sequence[str],
    target_regions: Sequence[str],
    id2acr: Dict[int, str],
    coronal_only: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build gene-by-region Allen ISH matrix on `target_regions` with strict adult P56 QC:
      - `structure_id` in Adult Ontology 1 (`id2acr`)
      - `reference_space_id in {9, 10}` and `failed == False`
      - experiment covers >= 80% of `target_regions`
    Returns:
      - z_mat: regions x genes (mean z-scored log1p(expression_energy) across QC-passing exps)
      - raw_mat: regions x genes (mean raw expression_energy across QC-passing exps)
      - exp_audit: per-gene experiment QC audit table
    """
    target_set = set(target_regions)
    min_cov = int(np.ceil(0.80 * len(target_regions)))
    z_dict = {}
    raw_dict = {}
    audit_rows = []

    for g in ish_genes:
        fp = ISH_DIR / f"{g}_structure_unionizes.csv"
        df = pd.read_csv(fp)
        df["acr"] = df["structure_id"].map(id2acr)
        df = df[df["acr"].isin(target_set)].copy()

        exp_z_list = []
        exp_raw_list = []
        n_total_adult = 0
        n_cor_pass = 0
        n_sag_pass = 0

        for eid, grp in df.groupby("experiment_id"):
            meta = ast.literal_eval(grp["section_data_set"].iloc[0])
            ref_id = meta.get("reference_space_id")
            plane = meta.get("plane_of_section_id")
            failed = bool(meta.get("failed", False))
            if ref_id not in (9, 10) or failed:
                continue
            n_total_adult += 1
            if coronal_only and plane != 1:
                continue
            # Average duplicate structure_id rows if any, align to target_regions
            s_raw = grp.groupby("acr")["expression_energy"].mean().reindex(target_regions)
            n_cov = int(s_raw.notna().sum())
            if n_cov < min_cov:
                continue
            if plane == 1:
                n_cor_pass += 1
            elif plane == 2:
                n_sag_pass += 1

            vals = np.log1p(np.maximum(s_raw.to_numpy(dtype=np.float64), 0.0))
            mu = float(np.nanmean(vals))
            sd = float(np.nanstd(vals))
            z_vals = (vals - mu) / sd if (np.isfinite(sd) and sd > 1e-8) else np.zeros_like(vals)
            exp_z_list.append(z_vals)
            exp_raw_list.append(s_raw.to_numpy(dtype=np.float64))

        if exp_z_list:
            z_dict[g] = np.nanmean(np.vstack(exp_z_list), axis=0)
            raw_dict[g] = np.nanmean(np.vstack(exp_raw_list), axis=0)
            mean_e = float(np.nanmean(raw_dict[g]))
            max_e = float(np.nanmax(raw_dict[g]))
            nonzero_frac = float(np.nanmean(raw_dict[g] > 0.05))
        else:
            z_dict[g] = np.full(len(target_regions), np.nan)
            raw_dict[g] = np.full(len(target_regions), np.nan)
            mean_e = max_e = nonzero_frac = np.nan

        audit_rows.append({
            "gene": g,
            "n_adult_exps_total": n_total_adult,
            "n_coronal_qc_pass": n_cor_pass,
            "n_sagittal_qc_pass": n_sag_pass,
            "n_exps_used": len(exp_z_list),
            "ish_mean_energy": mean_e,
            "ish_max_energy": max_e,
            "ish_frac_regions_gt_0p05": nonzero_frac,
        })

    z_mat = pd.DataFrame(z_dict, index=target_regions)
    raw_mat = pd.DataFrame(raw_dict, index=target_regions)
    return z_mat, raw_mat, pd.DataFrame(audit_rows)


def evaluate_domain(
    domain_name: str,
    target_regions: Sequence[str],
    dmn_vec: np.ndarray,
    merfish_axis_vec: np.ndarray,
    coords_mm: np.ndarray,
    merfish_df: pd.DataFrame,
    per_anim_merfish: Dict[str, pd.DataFrame],
    ish_z_mat: pd.DataFrame,
    ish_audit: pd.DataFrame,
    cand37: pd.DataFrame,
    ish_genes: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    logger.info("=== Evaluating domain '%s' (%d matched regions) ===", domain_name, len(target_regions))
    surrs, obs_mi, tau = generate_sa_surrogates(dmn_vec, coords_mm, n_surr=N_SURR, seed=SEED)
    # Pre-rank and unit-normalize surrogate rows for ultra-fast vectorized Spearman
    surr_rz = np.apply_along_axis(rankdata, 1, surrs).astype(np.float64)
    surr_rz -= surr_rz.mean(axis=1, keepdims=True)
    surr_rz /= np.linalg.norm(surr_rz, axis=1, keepdims=True)

    # Also build SA surrogates for MERFISH gene profiles? Even cleaner: calibrate SA surrogates for MERFISH_DMN_axis too
    surrs_ax, _, _ = generate_sa_surrogates(merfish_axis_vec, coords_mm, n_surr=N_SURR, seed=SEED + 11)
    surr_ax_rz = np.apply_along_axis(rankdata, 1, surrs_ax).astype(np.float64)
    surr_ax_rz -= surr_ax_rz.mean(axis=1, keepdims=True)
    surr_ax_rz /= np.linalg.norm(surr_ax_rz, axis=1, keepdims=True)

    audit_map = ish_audit.set_index("gene").to_dict("index")
    cand_map = cand37.set_index("gene").to_dict("index")

    rows = []
    for g in ish_genes:
        m_vec = merfish_df.loc[target_regions, g].to_numpy(dtype=np.float64)
        i_vec = ish_z_mat.loc[target_regions, g].to_numpy(dtype=np.float64)
        ok = np.isfinite(m_vec) & np.isfinite(i_vec) & np.isfinite(dmn_vec)
        aud = audit_map[g]
        cinfo = cand_map.get(g, {})

        if ok.sum() < 15 or np.nanstd(i_vec[ok]) < 1e-8:
            rows.append({
                "domain": domain_name,
                "gene": g,
                "rank_in_37": cinfo.get("rank", np.nan),
                "n_regions": int(ok.sum()),
                **aud,
                "rho_merfish_dmn": np.nan,
                "n_animals_merfish_same_sign": 0,
                "rho_ish_dmn": np.nan,
                "direction_match": False,
                "p_sa_ish_dmn_two": np.nan,
                "p_sa_ish_dmn_dir": np.nan,
                "rho_merfish_ish": np.nan,
                "p_sa_merfish_ish_two": np.nan,
                "p_sa_merfish_ish_pos": np.nan,
            })
            continue

        rho_m_dmn = float(spearmanr(m_vec[ok], dmn_vec[ok]).statistic)
        # Per-animal MERFISH-DMN sign consistency
        anim_rhos = []
        for a in PRIMARY_ANIMALS:
            av = per_anim_merfish[a].loc[target_regions, g].to_numpy(dtype=np.float64)
            if np.isfinite(av[ok]).all() and np.std(av[ok]) > 1e-8:
                anim_rhos.append(float(spearmanr(av[ok], dmn_vec[ok]).statistic))
        n_same_sign = int(sum(np.sign(r) == np.sign(rho_m_dmn) for r in anim_rhos))

        rho_i_dmn = float(spearmanr(i_vec[ok], dmn_vec[ok]).statistic)
        dir_match = bool(np.sign(rho_i_dmn) == np.sign(rho_m_dmn)) if (rho_m_dmn != 0 and rho_i_dmn != 0) else False

        # SA-null p-values for ISH vs DMN
        if ok.all():
            _, null_rhos = fast_spearman_vs_surrogates(i_vec, surr_rz)
        else:
            sub_sr = np.apply_along_axis(rankdata, 1, surrs[:, ok]).astype(np.float64)
            sub_sr -= sub_sr.mean(axis=1, keepdims=True)
            sub_sr /= np.linalg.norm(sub_sr, axis=1, keepdims=True)
            _, null_rhos = fast_spearman_vs_surrogates(i_vec[ok], sub_sr)
        p_two_dmn = float((1 + np.sum(np.abs(null_rhos) >= abs(rho_i_dmn))) / (len(null_rhos) + 1))
        if rho_m_dmn >= 0:
            p_dir_dmn = float((1 + np.sum(null_rhos >= rho_i_dmn)) / (len(null_rhos) + 1))
        else:
            p_dir_dmn = float((1 + np.sum(null_rhos <= rho_i_dmn)) / (len(null_rhos) + 1))

        # Direct cross-platform MERFISH vs ISH concordance (with SA-preserving surrogates of m_vec)
        rho_m_i = float(spearmanr(m_vec[ok], i_vec[ok]).statistic)
        # Fast gene-specific SA null (1000 draws for individual cross-platform check using calibrated tau of dmn as conservative smoothness proxy, or exact gene-calibrated tau)
        # Use observed coordinates on `ok` with gene's own calibrated Moran's I (1000 draws) for accurate cross-platform SA p-value
        surrs_g, _, _ = generate_sa_surrogates(m_vec[ok], coords_mm[ok], n_surr=1000, seed=SEED + len(rows))
        sg_rz = np.apply_along_axis(rankdata, 1, surrs_g).astype(np.float64)
        sg_rz -= sg_rz.mean(axis=1, keepdims=True)
        sg_rz /= np.linalg.norm(sg_rz, axis=1, keepdims=True)
        _, null_mi = fast_spearman_vs_surrogates(i_vec[ok], sg_rz)
        p_two_mi = float((1 + np.sum(np.abs(null_mi) >= abs(rho_m_i))) / (len(null_mi) + 1))
        p_pos_mi = float((1 + np.sum(null_mi >= rho_m_i)) / (len(null_mi) + 1))

        rows.append({
            "domain": domain_name,
            "gene": g,
            "rank_in_37": cinfo.get("rank", np.nan),
            "n_regions": int(ok.sum()),
            **aud,
            "rho_merfish_dmn": rho_m_dmn,
            "n_animals_merfish_same_sign": n_same_sign,
            "rho_ish_dmn": rho_i_dmn,
            "direction_match": dir_match,
            "p_sa_ish_dmn_two": p_two_dmn,
            "p_sa_ish_dmn_dir": p_dir_dmn,
            "rho_merfish_ish": rho_m_i,
            "p_sa_merfish_ish_two": p_two_mi,
            "p_sa_merfish_ish_pos": p_pos_mi,
        })

    res_df = pd.DataFrame(rows)
    res_df["q_bh_ish_dmn_two"] = bh_fdr(res_df["p_sa_ish_dmn_two"].to_numpy())
    res_df["q_bh_ish_dmn_dir"] = bh_fdr(res_df["p_sa_ish_dmn_dir"].to_numpy())
    res_df["q_bh_merfish_ish_pos"] = bh_fdr(res_df["p_sa_merfish_ish_pos"].to_numpy())

    # Zero-shot Cross-Platform Signature Transfer:
    # Train Ridge strictly on MERFISH primary 3 regions -> apply frozen weights to independent ISH!
    # Keep genes with >= 80% region coverage in ISH (and non-zero variance), then use exact complete-case
    # regions (where >=80% of valid genes are observed) and mean-impute (0.0 in z-space) any rare missing cell.
    valid_genes = [
        g for g in ish_genes
        if (ish_z_mat.loc[target_regions, g].notna().mean() >= 0.80)
        and np.isfinite(np.nanstd(ish_z_mat.loc[target_regions, g]))
        and (np.nanstd(ish_z_mat.loc[target_regions, g]) > 1e-8)
    ]
    if len(valid_genes) >= 5:
        sub_ish = ish_z_mat.loc[target_regions, valid_genes]
        # Keep regions observed in at least 75% of valid genes
        reg_keep = (sub_ish.notna().mean(axis=1) >= 0.75).to_numpy()
        X_m = merfish_df.loc[target_regions, valid_genes].to_numpy(dtype=np.float64)[reg_keep]
        X_i = sub_ish.to_numpy(dtype=np.float64)[reg_keep]
        dmn_sub = dmn_vec[reg_keep]
        ax_sub = merfish_axis_vec[reg_keep]
        # Standardize each matrix internally (zero cross-platform leakage); impute rare NaNs with 0 (column mean)
        X_m = (X_m - np.nanmean(X_m, axis=0)) / np.where(np.nanstd(X_m, axis=0) < 1e-8, 1.0, np.nanstd(X_m, axis=0))
        X_m = np.nan_to_num(X_m, nan=0.0)
        X_i = (X_i - np.nanmean(X_i, axis=0)) / np.where(np.nanstd(X_i, axis=0) < 1e-8, 1.0, np.nanstd(X_i, axis=0))
        X_i = np.nan_to_num(X_i, nan=0.0)

        y_c = dmn_sub - dmn_sub.mean()
        alpha = 50.0
        w_m = np.linalg.solve(X_m.T @ X_m + alpha * np.eye(X_m.shape[1]), X_m.T @ y_c)
        ish_pred_dmn = X_i @ w_m

        rho_transfer_dmn = float(spearmanr(ish_pred_dmn, dmn_sub).statistic)
        rho_transfer_ax = float(spearmanr(ish_pred_dmn, ax_sub).statistic)
        if reg_keep.all():
            _, null_tr_dmn = fast_spearman_vs_surrogates(ish_pred_dmn, surr_rz)
            _, null_tr_ax = fast_spearman_vs_surrogates(ish_pred_dmn, surr_ax_rz)
        else:
            sr_d = np.apply_along_axis(rankdata, 1, surrs[:, reg_keep]).astype(np.float64)
            sr_d -= sr_d.mean(axis=1, keepdims=True)
            sr_d /= np.linalg.norm(sr_d, axis=1, keepdims=True)
            _, null_tr_dmn = fast_spearman_vs_surrogates(ish_pred_dmn, sr_d)

            sr_a = np.apply_along_axis(rankdata, 1, surrs_ax[:, reg_keep]).astype(np.float64)
            sr_a -= sr_a.mean(axis=1, keepdims=True)
            sr_a /= np.linalg.norm(sr_a, axis=1, keepdims=True)
            _, null_tr_ax = fast_spearman_vs_surrogates(ish_pred_dmn, sr_a)

        p_tr_dmn_two = float((1 + np.sum(np.abs(null_tr_dmn) >= abs(rho_transfer_dmn))) / (len(null_tr_dmn) + 1))
        p_tr_dmn_pos = float((1 + np.sum(null_tr_dmn >= rho_transfer_dmn)) / (len(null_tr_dmn) + 1))
        p_tr_ax_two = float((1 + np.sum(np.abs(null_tr_ax) >= abs(rho_transfer_ax))) / (len(null_tr_ax) + 1))
        p_tr_ax_pos = float((1 + np.sum(null_tr_ax >= rho_transfer_ax)) / (len(null_tr_ax) + 1))
        n_tr_regs = int(reg_keep.sum())
    else:
        rho_transfer_dmn = rho_transfer_ax = p_tr_dmn_two = p_tr_dmn_pos = p_tr_ax_two = p_tr_ax_pos = np.nan
        n_tr_regs = 0

    # Also test correlation of gene-level effect vector (rho_merfish_dmn vs rho_ish_dmn across the 35 genes)
    ok_g = res_df["rho_merfish_dmn"].notna() & res_df["rho_ish_dmn"].notna()
    gene_vec_rho = float(spearmanr(res_df.loc[ok_g, "rho_merfish_dmn"], res_df.loc[ok_g, "rho_ish_dmn"]).statistic)
    gene_vec_p = float(spearmanr(res_df.loc[ok_g, "rho_merfish_dmn"], res_df.loc[ok_g, "rho_ish_dmn"]).pvalue)

    # Also filter to cortically/domain expressed genes (ish_mean_energy >= 0.05)
    expr_ok = ok_g & (res_df["ish_mean_energy"] >= 0.05)
    summary = {
        "domain": domain_name,
        "n_regions": int(len(target_regions)),
        "dmn_morans_i": float(obs_mi),
        "sa_null_tau_mm": float(tau),
        "n_genes_evaluated": int(ok_g.sum()),
        "n_genes_expressed_gt_0p05": int(expr_ok.sum()),
        "n_direction_match": int(res_df.loc[ok_g, "direction_match"].sum()),
        "frac_direction_match": float(res_df.loc[ok_g, "direction_match"].mean()),
        "n_direction_match_expressed": int(res_df.loc[expr_ok, "direction_match"].sum()) if expr_ok.sum() else 0,
        "frac_direction_match_expressed": float(res_df.loc[expr_ok, "direction_match"].mean()) if expr_ok.sum() else np.nan,
        "n_ish_dmn_p_sa_dir_lt_0p05": int((res_df.loc[ok_g, "p_sa_ish_dmn_dir"] < 0.05).sum()),
        "n_ish_dmn_q_bh_dir_lt_0p05": int((res_df.loc[ok_g, "q_bh_ish_dmn_dir"] < 0.05).sum()),
        "n_merfish_ish_pos_p_sa_lt_0p05": int((res_df.loc[ok_g, "p_sa_merfish_ish_pos"] < 0.05).sum()),
        "n_merfish_ish_pos_q_bh_lt_0p05": int((res_df.loc[ok_g, "q_bh_merfish_ish_pos"] < 0.05).sum()),
        "median_rho_merfish_ish": float(res_df.loc[ok_g, "rho_merfish_ish"].median()),
        "median_rho_merfish_ish_expressed": float(res_df.loc[expr_ok, "rho_merfish_ish"].median()) if expr_ok.sum() else np.nan,
        "gene_effect_vector_spearman_rho": gene_vec_rho,
        "gene_effect_vector_p": gene_vec_p,
        "zero_shot_n_genes": int(len(valid_genes)),
        "zero_shot_n_regions": int(n_tr_regs),
        "zero_shot_ish_to_fmri_dmn_rho": rho_transfer_dmn,
        "zero_shot_ish_to_fmri_dmn_p_sa_two": p_tr_dmn_two,
        "zero_shot_ish_to_fmri_dmn_p_sa_pos": p_tr_dmn_pos,
        "zero_shot_ish_to_merfish_axis_rho": rho_transfer_ax,
        "zero_shot_ish_to_merfish_axis_p_sa_two": p_tr_ax_two,
        "zero_shot_ish_to_merfish_axis_p_sa_pos": p_tr_ax_pos,
    }
    return res_df, summary


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    id2acr, iso_acrs = load_adult_ontology()
    cand37 = pd.read_csv(CAND37_CSV)
    ish_genes = sorted([f.name.replace("_structure_unionizes.csv", "") for f in ISH_DIR.glob("*_structure_unionizes.csv")])
    logger.info("Found %d experiment-level Allen ISH gene files (out of %d high-confidence candidates)", len(ish_genes), len(cand37))

    merfish_df, per_anim_merfish = load_merfish_regional_means(ish_genes)
    hier = pd.read_csv(HIERARCHY_CSV).set_index("region")

    # Shared regions present in MERFISH primary-3 AND hierarchy table (with Whitesell comp_0 & 3D coords)
    shared_all = sorted(set(merfish_df.index) & set(hier.index))
    shared_all = [r for r in shared_all if np.isfinite(hier.loc[r, "Whitesell_IC_comp_0_fraction"]) and np.isfinite(hier.loc[r, "x_mm_bin"])]
    shared_iso = [r for r in shared_all if r in iso_acrs]
    logger.info("Shared regions with MERFISH primary-3 + Whitesell comp_0 + coords: Whole-Brain=%d, Isocortex=%d", len(shared_all), len(shared_iso))

    # Build ISH matrices & evaluate BOTH domains (All-Adult QC + Coronal-only sensitivity on Isocortex)
    all_summaries = []
    for dom_name, reg_list, cor_only in (
        ("Isocortex_AllAdult", shared_iso, False),
        ("Isocortex_CoronalOnly", shared_iso, True),
        ("WholeBrain_AllAdult", shared_all, False),
    ):
        ish_z, ish_raw, ish_aud = aggregate_ish_for_domain(ish_genes, reg_list, id2acr, coronal_only=cor_only)
        dmn_v = hier.loc[reg_list, "Whitesell_IC_comp_0_fraction"].to_numpy(dtype=np.float64)
        ax_v = hier.loc[reg_list, "dmn_molecular_axis"].to_numpy(dtype=np.float64)
        coords = hier.loc[reg_list, ["x_mm_bin", "y_mm_bin", "z_mm_bin"]].to_numpy(dtype=np.float64)

        res_df, summ = evaluate_domain(
            dom_name, reg_list, dmn_v, ax_v, coords,
            merfish_df, per_anim_merfish, ish_z, ish_aud, cand37, ish_genes,
        )
        res_df = res_df.sort_values(["p_sa_merfish_ish_pos", "p_sa_ish_dmn_dir"], ascending=[True, True])
        res_df.to_csv(OUT_DIR / f"allen_ish_validation_{dom_name}.csv", index=False)
        ish_raw.to_csv(OUT_DIR / f"allen_ish_raw_energy_{dom_name}.csv")
        all_summaries.append(summ)

    sum_df = pd.DataFrame(all_summaries)
    sum_df.to_csv(OUT_DIR / "allen_ish_validation_domain_summary.csv", index=False)
    (OUT_DIR / "allen_ish_validation_summary.json").write_text(
        json.dumps({"elapsed_sec": round(time.time() - t0, 2), "domains": all_summaries}, indent=2),
        encoding="utf-8",
    )
    logger.info("Allen ISH independent validation completed in %.1f s!", time.time() - t0)
    print(sum_df.T.to_string())


if __name__ == "__main__":
    main()
