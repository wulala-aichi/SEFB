#!/usr/bin/env python3
"""
Pre-specified Phase B Discriminator Analyses (IC1 vs IC0):
  1. Direct IC1 - IC0 localization contrasts across regional ISH (same-region &
     2-mm block-holdout), 200-um ISH voxel ROC-AUC, and locally matched pair
     concordance (MERFISH & ISH) via shared spatial-block bootstrap.
  2. Plateau amplitude vs. physical transition width decoupling on Allen ISH
     (full-mask EDT & Isocortex-clipped EDT) and MERFISH primary-3 donors,
     both model-free (A_core, S_lin, S_norm, W_eff) and 4-parameter tanh fit.
  3. Geometry-matched bilateral-symmetric 3D surrogate null (200 draws each for
     IC1 and IC0) simultaneously matching cortical volume (+-2 voxels), exact
     bilateral mirror symmetry (symDice = 1.000), single-seed connectedness per
     hemisphere, and intracortical 6-connected boundary interface area (+-12%).

Outputs written to:
  dmn_next_priority_analyses_outputs/P0_publication/
    17_dmn_localizability_boundary_sharpness/audits/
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


import heapq
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "dmn_boundary_scientific_review"))

import fig2_regional_holdout as fig2_ho  # noqa: E402
import run_allen_ish_200um_voxel_5ica_validation as ish  # noqa: E402
import run_dmn_confirmatory_sharpness_columns as sc  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("phaseB_ic1_ic0")

P0_DIR = BASE_DIR / "dmn_next_priority_analyses_outputs/P0_publication"
DIR_06 = P0_DIR / "06_animal_resolved_validation"
DIR_15 = P0_DIR / "15_route1_5ica_ish_and_sc_validation"
DIR_16 = P0_DIR / "16_falsifiable_boundary_tests"
OUT_AUDITS = P0_DIR / "17_dmn_localizability_boundary_sharpness/audits"
ISH_VOX_DIR = DIR_15 / "allen_ish_200um_voxel_validation"
WB_HIER_CSV = BASE_DIR / "whole_brain_neuroscience_questions_v2_outputs/03_boundary_hierarchy_gradients/region_cortical_hierarchy_proxy_table_v2.csv"
REGION_BIN_CSV = BASE_DIR / "mouse_fmri_network_nt_joint_outputs/01_network_inventory/bin200_network_membership_descriptive.csv"
STRUCT_TREE = BASE_DIR / "BRAIN_P_release/data/allen_structure_tree.json"

SEED = 20261202
N_BOOT_CONTRAST = 5000
N_BOOT_WIDTH = 2000
N_GEOM_NULL = 200


def _paired_block_bootstrap(
    diff_fn,
    block_ids: np.ndarray,
    n_boot: int,
    seed: int,
) -> Tuple[float, float, float, float]:
    """Generic paired spatial-block bootstrap returning (obs, lo95, hi95, p_two)."""
    uniq = np.unique(block_ids)
    groups = [np.flatnonzero(block_ids == u) for u in uniq]
    obs = float(diff_fn(np.arange(len(block_ids))))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    n_b = len(groups)
    for b in range(n_boot):
        chosen = rng.integers(0, n_b, size=n_b)
        idx = np.concatenate([groups[c] for c in chosen])
        draws[b] = diff_fn(idx)
    lo, hi = np.quantile(draws[np.isfinite(draws)], [0.025, 0.975])
    # Center bootstrap distribution for H0=0 two-sided test
    centered = draws[np.isfinite(draws)] - np.nanmean(draws)
    p_two = float((1 + np.sum(np.abs(centered) >= abs(obs) - 1e-12)) / (len(centered) + 1))
    return obs, float(lo), float(hi), p_two


def _fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Fast vectorized ROC-AUC from binary y and continuous score s."""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_localization_contrasts(
    vi_ish: pd.DataFrame, masks_200: Dict[str, np.ndarray]
) -> pd.DataFrame:
    """Part 1: Direct IC1 - IC0 localization contrasts across scales and platforms."""
    rows = []

    # 1A. Regional ISH transfer (Coronal & AllAdult; same-region and leave-one-2mm-cube-out)
    structure_ids, cortex = fig2_ho.ish.load_adult_ontology()
    atlas = pd.read_csv(fig2_ho.ish.HIERARCHY_CSV).set_index("region")
    candidates = pd.read_csv(fig2_ho.route.OUT_DIR / "ish_qc_audit_Isocortex_CoronalOnly.csv").gene.tolist()
    donors = [
        pd.read_parquet(fig2_ho.ish.PSEUDOBULK_DIR / f"{donor}_region.parquet").set_index("region")[candidates]
        for donor in fig2_ho.ish.PRIMARY_ANIMALS
    ]
    merfish = sum(donors) / len(donors)
    eligible = sorted(
        r
        for r in merfish.index.intersection(atlas.index)
        if r in cortex
        and np.isfinite(atlas.loc[r, "Whitesell_IC_comp_0_fraction"])
        and np.isfinite(atlas.loc[r, "x_mm_bin"])
    )
    for dom_idx, (domain, coronal) in enumerate([("Isocortex_CoronalOnly", True), ("Isocortex_AllAdult", False)]):
        expr, _, _ = fig2_ho.route.aggregate_ish_from_cache(candidates, eligible, structure_ids, coronal_only=coronal)
        genes = [g for g in expr if expr[g].notna().mean() >= 0.80 and np.nanstd(expr[g]) > 1e-8]
        regions = expr.index[expr[genes].notna().mean(axis=1) >= 0.75]
        coords = atlas.loc[regions, ["x_mm_bin", "y_mm_bin", "z_mm_bin"]].to_numpy(dtype=float)
        _, blk_ids = np.unique(np.floor(coords / 2.0).astype(int), axis=0, return_inverse=True)
        src = merfish.loc[regions, genes].to_numpy(dtype=float)
        tgt = expr.loc[regions, genes].to_numpy(dtype=float)
        alpha = max(50.0, 2.5 * len(genes))
        y1 = atlas.loc[regions, "Whitesell_IC_comp_1_fraction"].to_numpy(dtype=float)
        y0 = atlas.loc[regions, "Whitesell_IC_comp_0_fraction"].to_numpy(dtype=float)

        for d_idx, (design, folds) in enumerate([("same_regions_original", None), ("leave_one_2mm_cube_out", blk_ids)]):
            op = fig2_ho.transfer_matrix(src, tgt, folds, alpha)
            p1, p0 = op @ y1, op @ y0
            r1 = float(spearmanr(p1, y1).statistic)
            r0 = float(spearmanr(p0, y0).statistic)
            obs, lo, hi, p_two = _paired_block_bootstrap(
                lambda idx: float(spearmanr(p1[idx], y1[idx]).statistic - spearmanr(p0[idx], y0[idx]).statistic),
                blk_ids,
                N_BOOT_CONTRAST,
                SEED + dom_idx * 100 + d_idx,
            )
            rows.append({
                "domain_or_platform": domain,
                "endpoint": f"regional_spearman_rho ({design})",
                "n_units": len(regions),
                "n_blocks": int(len(np.unique(blk_ids))),
                "ic1_estimate": r1,
                "ic0_estimate": r0,
                "ic1_minus_ic0": obs,
                "ci95_low": lo,
                "ci95_high": hi,
                "p_two": p_two,
            })

    # 1B. ISH 200-um Voxel ROC-AUC (15,380 voxels, 1-mm folded blocks)
    vox_ijk = np.rint(vi_ish[["x_mm", "y_mm", "z_mm"]].to_numpy() / 0.2).astype(int)
    idx_t = tuple(vox_ijk.T)
    y_v1 = masks_200["comp_1"][idx_t].astype(np.int8)
    y_v0 = masks_200["comp_0"][idx_t].astype(np.int8)
    s_v1 = vi_ish["s1"].to_numpy(dtype=np.float64)
    s_v0 = vi_ish["s0"].to_numpy(dtype=np.float64)
    blk_vox = sc.block_labels(vi_ish, 1.0)
    auc1 = _fast_auc(y_v1, s_v1)
    auc0 = _fast_auc(y_v0, s_v0)
    obs_a, lo_a, hi_a, p_a = _paired_block_bootstrap(
        lambda idx: _fast_auc(y_v1[idx], s_v1[idx]) - _fast_auc(y_v0[idx], s_v0[idx]),
        blk_vox,
        N_BOOT_CONTRAST,
        SEED + 300,
    )
    rows.append({
        "domain_or_platform": "Allen_ISH_200um",
        "endpoint": "voxel_roc_auc",
        "n_units": len(vi_ish),
        "n_blocks": int(len(np.unique(blk_vox))),
        "ic1_estimate": auc1,
        "ic0_estimate": auc0,
        "ic1_minus_ic0": obs_a,
        "ci95_low": lo_a,
        "ci95_high": hi_a,
        "p_two": p_a,
    })

    # 1C. Local matched-pair concordance (MERFISH donor-averaged & ISH; shared 2-mm union blocks)
    lp = pd.read_csv(DIR_16 / "02_local_discrimination/local_pairs.csv")
    for p_idx, plat in enumerate(["MERFISH", "ISH"]):
        sub = lp.loc[lp["platform"].eq(plat) & lp["component"].isin(["comp_1", "comp_0"])].copy()
        uniq_b = sorted(sub["block"].unique())
        # Pre-split indices per block & (component, donor) so bootstrap is ~0.2s
        donors_list = sorted(sub["donor"].unique())
        blk_arr_c1 = []
        blk_arr_c0 = []
        for b in uniq_b:
            sb = sub[sub["block"].eq(b)]
            d1 = {d: sb.loc[sb["component"].eq("comp_1") & sb["donor"].eq(d), "molecular"].to_numpy(float) for d in donors_list}
            d0 = {d: sb.loc[sb["component"].eq("comp_0") & sb["donor"].eq(d), "molecular"].to_numpy(float) for d in donors_list}
            blk_arr_c1.append(d1)
            blk_arr_c0.append(d0)

        def _conc_diff(sel_idx):
            c1_vals, c0_vals = [], []
            for d in donors_list:
                v1 = np.concatenate([blk_arr_c1[k][d] for k in sel_idx if len(blk_arr_c1[k][d])])
                v0 = np.concatenate([blk_arr_c0[k][d] for k in sel_idx if len(blk_arr_c0[k][d])])
                c1_vals.append(np.mean(v1) if len(v1) else np.nan)
                c0_vals.append(np.mean(v0) if len(v0) else np.nan)
            return float(np.nanmean(c1_vals) - np.nanmean(c0_vals))

        # Exact donor means on all blocks
        all_idx = np.arange(len(uniq_b))
        m1 = float(np.nanmean([np.mean(np.concatenate([blk_arr_c1[k][d] for k in all_idx if len(blk_arr_c1[k][d])])) for d in donors_list]))
        m0 = float(np.nanmean([np.mean(np.concatenate([blk_arr_c0[k][d] for k in all_idx if len(blk_arr_c0[k][d])])) for d in donors_list]))
        obs_c, lo_c, hi_c, p_c = _paired_block_bootstrap(
            _conc_diff, np.arange(len(uniq_b)), N_BOOT_CONTRAST, SEED + 400 + p_idx
        )
        rows.append({
            "domain_or_platform": plat,
            "endpoint": "local_pair_concordance_molecular",
            "n_units": int(len(sub)),
            "n_blocks": int(len(uniq_b)),
            "ic1_estimate": m1,
            "ic0_estimate": m0,
            "ic1_minus_ic0": obs_c,
            "ci95_low": lo_c,
            "ci95_high": hi_c,
            "p_two": p_c,
        })

    return pd.DataFrame(rows)


def _fit_tanh_4p(d: np.ndarray, y: np.ndarray, w: np.ndarray) -> Tuple[float, float, float, float]:
    """Fit s(d) = m - (A/2)*tanh((d - d0)/(width/2)), returning (A, width, d0, r2)."""
    sqw = np.sqrt(w)

    def resid(p):
        m, amp, width, d0 = p
        pred = m - 0.5 * amp * np.tanh((d - d0) / (0.5 * width))
        return sqw * (pred - y)

    p0 = np.array([float(np.average(y, weights=w)), 0.5, 0.8, 0.0])
    bounds = ([-5.0, 1e-4, 0.05, -0.5], [5.0, 6.0, 4.0, 0.5])
    res = least_squares(resid, p0, bounds=bounds, max_nfev=400)
    m, amp, width, d0 = [float(v) for v in res.x]
    pred = m - 0.5 * amp * np.tanh((d - d0) / (0.5 * width))
    y_bar = float(np.average(y, weights=w))
    ss_tot = float(np.sum(w * (y - y_bar) ** 2))
    ss_res = float(np.sum(w * (y - pred) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return amp, width, d0, r2


def _extract_metrics_one(
    df: pd.DataFrame, comp_idx: int, platform: str, idx_subset: np.ndarray | None = None
) -> Dict[str, float]:
    """Compute amplitude, local slope (raw & adjusted), normalized sharpness, width & tanh on df[idx_subset]."""
    sub = df if idx_subset is None else df.iloc[idx_subset]
    d = sub[f"d{comp_idx}"].to_numpy(dtype=np.float64)
    s = sub[f"s{comp_idx}"].to_numpy(dtype=np.float64)
    in_win_1mm = np.isfinite(d) & np.isfinite(s) & (np.abs(d) <= 1.0)
    d1, s1 = d[in_win_1mm], s[in_win_1mm]
    if platform == "MERFISH":
        w_all = np.ones(len(sub), dtype=np.float64)
        # Equal donor weight within block sample
        don = sub["animal_id"].to_numpy()
        for a in np.unique(don):
            m = don == a
            w_all[m] = 1.0 / max(m.sum(), 1)
        w1 = w_all[in_win_1mm]
    else:
        w1 = np.ones(len(d1), dtype=np.float64)

    core_in = (d1 <= -0.4) & (d1 >= -1.0)
    core_out = (d1 >= 0.4) & (d1 <= 1.0)
    mean_in = float(np.average(s1[core_in], weights=w1[core_in])) if core_in.any() else np.nan
    mean_out = float(np.average(s1[core_out], weights=w1[core_out])) if core_out.any() else np.nan
    a_core = mean_in - mean_out

    # Raw linear slope within |d| <= 0.6 mm
    w06 = (np.abs(d1) <= 0.6)
    d06, s06, wt06 = d1[w06], s1[w06], w1[w06]
    dbar = np.average(d06, weights=wt06)
    sbar = np.average(s06, weights=wt06)
    s_lin_raw = float(-np.sum(wt06 * (d06 - dbar) * (s06 - sbar)) / max(np.sum(wt06 * (d06 - dbar) ** 2), 1e-12))

    # Covariate-adjusted local slope using sc.sharpness_fit (full dataframe for stability on full, or exact point)
    amp_t, width_t, d0_t, r2_t = _fit_tanh_4p(d1, s1, w1)
    s_norm_raw = s_lin_raw / a_core if abs(a_core) > 1e-6 else np.nan
    w_eff_raw = a_core / s_lin_raw if abs(s_lin_raw) > 1e-6 else np.nan
    return {
        "a_core": a_core,
        "s_lin_raw": s_lin_raw,
        "s_norm_raw": s_norm_raw,
        "w_eff_raw": w_eff_raw,
        "a_tanh": amp_t,
        "w_tanh": width_t,
        "w_iqr_tanh": float(width_t * np.log(3.0)),
        "slope_tanh": float(amp_t / width_t),
        "d0_tanh": d0_t,
        "r2_tanh": r2_t,
    }


def compute_amplitude_vs_width(
    vi_full: pd.DataFrame, vi_clip: pd.DataFrame, mer_df: pd.DataFrame
) -> pd.DataFrame:
    """Part 2: Decouple plateau amplitude vs physical transition width for IC1 & IC0."""
    rows = []
    configs = [
        ("Allen_ISH_full_mask", "ISH", vi_full),
        ("Allen_ISH_isocortex_clipped", "ISH", vi_clip),
        ("MERFISH_primary3_pooled", "MERFISH", mer_df),
    ]
    for cfg_idx, (cfg_name, plat, frame) in enumerate(configs):
        # Adjusted S_lin point estimate via exact sc.sharpness_fit
        adj_fits = {}
        for cidx in (1, 0):
            if plat == "ISH":
                fit = sc.sharpness_fit(frame, cidx, "ISH", 1.0)
                adj_fits[cidx] = fit["sharpness"]
            else:
                donor_slopes = []
                for _, df_d in frame.groupby("animal_id"):
                    donor_slopes.append(sc.sharpness_fit(df_d, cidx, "MERFISH", 1.0)["sharpness"])
                adj_fits[cidx] = float(np.mean(donor_slopes))

        m1 = _extract_metrics_one(frame, 1, plat)
        m0 = _extract_metrics_one(frame, 0, plat)
        m1["s_lin_adj"] = adj_fits[1]
        m0["s_lin_adj"] = adj_fits[0]
        m1["s_norm_adj"] = adj_fits[1] / m1["a_core"]
        m0["s_norm_adj"] = adj_fits[0] / m0["a_core"]
        m1["w_eff_adj"] = m1["a_core"] / adj_fits[1]
        m0["w_eff_adj"] = m0["a_core"] / adj_fits[0]

        # Shared 1-mm folded block bootstrap over raw amplitude, raw slope, w_eff_raw, a_tanh, w_tanh
        # (Use union |d1|<=1 or |d0|<=1 rows so block count is cleanly shared)
        sub_b = frame.loc[(frame["d1"].abs() <= 1.0) | (frame["d0"].abs() <= 1.0)].reset_index(drop=True)
        blk = sc.block_labels(sub_b, 1.0)
        uniq = np.unique(blk)
        groups = [np.flatnonzero(blk == u) for u in uniq]
        rng = np.random.default_rng(SEED + 600 + cfg_idx)
        boot_keys = ["a_core", "s_lin_raw", "s_norm_raw", "w_eff_raw", "a_tanh", "w_tanh"]
        boot_diffs = {k: [] for k in boot_keys}
        n_b = len(groups)
        for _ in range(N_BOOT_WIDTH):
            sel = rng.integers(0, n_b, size=n_b)
            idx = np.concatenate([groups[s] for s in sel])
            b1 = _extract_metrics_one(sub_b, 1, plat, idx)
            b0 = _extract_metrics_one(sub_b, 0, plat, idx)
            for k in boot_keys:
                boot_diffs[k].append(b0[k] - b1[k])

        for metric in ["a_core", "s_lin_raw", "s_norm_raw", "w_eff_raw", "a_tanh", "w_tanh", "w_iqr_tanh", "slope_tanh", "r2_tanh", "s_lin_adj", "s_norm_adj", "w_eff_adj"]:
            diff = m0[metric] - m1[metric]
            lo, hi, p_two = np.nan, np.nan, np.nan
            if metric in boot_diffs:
                arr = np.asarray(boot_diffs[metric], dtype=np.float64)
                arr = arr[np.isfinite(arr)]
                if len(arr) >= 50:
                    lo, hi = [float(v) for v in np.quantile(arr, [0.025, 0.975])]
                    centered = arr - np.mean(arr)
                    p_two = float((1 + np.sum(np.abs(centered) >= abs(diff) - 1e-12)) / (len(centered) + 1))
            rows.append({
                "dataset": cfg_name,
                "metric": metric,
                "ic1_value": m1[metric],
                "ic0_value": m0[metric],
                "ic0_minus_ic1": diff,
                "ci95_low": lo,
                "ci95_high": hi,
                "p_two_boot": p_two,
                "n_blocks": int(len(uniq)),
            })
        logger.info(
            "[Amp-Width %s] A_core: IC1=%.3f IC0=%.3f | S_raw: IC1=%.3f IC0=%.3f | S_adj: IC1=%.3f IC0=%.3f | w_tanh: IC1=%.3f IC0=%.3f",
            cfg_name, m1["a_core"], m0["a_core"], m1["s_lin_raw"], m0["s_lin_raw"],
            m1["s_lin_adj"], m0["s_lin_adj"], m1["w_tanh"], m0["w_tanh"],
        )

    return pd.DataFrame(rows)


def _count_faces(mask200: np.ndarray, iso200: np.ndarray) -> int:
    faces = 0
    for ax in range(3):
        s1 = [slice(None)] * 3
        s2 = [slice(None)] * 3
        s1[ax] = slice(None, -1)
        s2[ax] = slice(1, None)
        faces += int(((iso200[tuple(s1)] & iso200[tuple(s2)]) & (mask200[tuple(s1)] != mask200[tuple(s2)])).sum())
    return faces


def _generate_geometry_matched_surrogate_100um(
    iso200: np.ndarray,
    both_iso200: np.ndarray,
    iso100: np.ndarray,
    seeds: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    target_vol: int,
    target_faces: int,
    face_tol_frac: float,
    require_midline: bool,
    target_midline_vox: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, int, float, int, int]:
    """Generate a bilateral-symmetric, single-seed connected, interface-area-matched 3D cortical mask on unified 200/100-um grid."""
    shape = iso200.shape
    mid = shape[2] // 2
    max_nz = mid if require_midline else (mid - 1)
    for _ in range(500):
        sig = float(rng.uniform(3.8, 7.5))
        amp = float(rng.uniform(0.6, 3.8))
        f = ndi.gaussian_filter(rng.standard_normal(shape), sigma=sig)
        f = 0.5 * (f + f[:, :, ::-1])
        f /= max(float(f[iso200].std()), 1e-8)
        sx, sy, sz = seeds[int(rng.integers(len(seeds)))]
        dist = np.sqrt((gx - sx) ** 2 + (gy - sy) ** 2 + (gz - sz) ** 2)
        score = dist + amp * f
        vis = np.zeros(shape, dtype=bool)
        mask200 = np.zeros(shape, dtype=bool)
        pq = [(float(score[sx, sy, sz]), int(sx), int(sy), int(sz))]
        vis[sx, sy, sz] = True
        cnt = 0
        while pq and cnt < target_vol:
            _, x, y, z = heapq.heappop(pq)
            mz = shape[2] - 1 - z
            if not mask200[x, y, z] and iso200[x, y, z]:
                mask200[x, y, z] = True
                cnt += 1
            if mz != z and cnt < target_vol and not mask200[x, y, mz] and iso200[x, y, mz]:
                mask200[x, y, mz] = True
                cnt += 1
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nx, ny, nz = x + dx, y + dy, z + dz
                if 0 <= nx < shape[0] and 0 <= ny < shape[1] and 0 <= nz <= max_nz and both_iso200[nx, ny, nz] and not vis[nx, ny, nz]:
                    vis[nx, ny, nz] = True
                    heapq.heappush(pq, (float(score[nx, ny, nz]), int(nx), int(ny), int(nz)))
        if abs(cnt - target_vol) > 2:
            continue
        midline_vox = int(mask200[:, :, mid].sum())
        if require_midline:
            if not (int(0.75 * target_midline_vox) <= midline_vox <= int(1.25 * target_midline_vox)):
                continue
        else:
            if midline_vox != 0:
                continue
        faces = _count_faces(mask200, iso200)
        if abs(faces - target_faces) > face_tol_frac * target_faces:
            continue
        _, nl = ndi.label(mask200[:, :, :mid])
        _, n_all = ndi.label(mask200)
        if require_midline:
            if n_all != 1:
                continue
        else:
            if nl != 1 or n_all != 2:
                continue
        mA, mB = mask200[both_iso200], mask200[:, :, ::-1][both_iso200]
        sdice = float(2.0 * np.sum(mA & mB) / max(np.sum(mA) + np.sum(mB), 1))
        if sdice < 0.995:
            continue
        # Unified-grid exact upsampling so 200-um evaluation and 100-um training masks match with zero voxel discrepancy
        mask100 = np.repeat(np.repeat(np.repeat(mask200, 2, axis=0), 2, axis=1), 2, axis=2) & iso100
        assert np.array_equal(mask100[::2, ::2, ::2], mask200)
        return mask200, mask100, faces, sdice, midline_vox, n_all
    raise RuntimeError(f"Failed to sample geometry-matched surrogate for target_vol={target_vol}, faces={target_faces}")


def run_geometry_matched_null(
    ccf: dict,
    X_ish: np.ndarray,
    X_m_reg: np.ndarray,
    bin_indices100: tuple,
    region_codes: np.ndarray,
    region_counts: np.ndarray,
    ap_i: np.ndarray,
    dv_i: np.ndarray,
    ml_i: np.ndarray,
    xyz_mm: np.ndarray,
    ann_vox: np.ndarray,
    vi_full: pd.DataFrame,
    alpha_r: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Part 3: Geometry-matched (volume + bilateral symmetry + connectedness/midline + interface area) 200-null for IC1 and IC0."""
    iso200 = ccf["iso200"]
    iso100 = ccf["iso100"]
    both_iso200 = iso200 & iso200[:, :, ::-1]
    shape = iso200.shape
    mid = shape[2] // 2
    seeds_L = np.argwhere(both_iso200[:, :, :mid])
    seeds_mid = np.argwhere(both_iso200[:, :, : mid + 1] & (np.arange(mid + 1)[None, None, :] >= mid - 2))
    gx, gy, gz = np.ogrid[: shape[0], : shape[1], : shape[2]]
    rng = np.random.default_rng(SEED + 900)

    summary_rows = []
    draw_rows = []
    comp_map = {c[0]: c for c in ish.COMPS}
    for cid, cidx, req_mid in [("comp_1", 1, False), ("comp_0", 0, True)]:
        _, clab, _, _, _ = comp_map[cid]
        m_obs200 = ccf["masks_200"][cid] & iso200
        target_vol = int(m_obs200.sum())
        obs_faces = _count_faces(m_obs200, iso200)
        obs_midline_vox = int(m_obs200[:, :, mid].sum())
        lbl_obs, n_obs_all = ndi.label(m_obs200)
        obs_n_comp_major = int(sum(int((lbl_obs == k).sum()) >= 10 for k in range(1, n_obs_all + 1)))
        mA, mB = m_obs200[both_iso200], m_obs200[:, :, ::-1][both_iso200]
        obs_sym_dice = float(2.0 * np.sum(mA & mB) / max(np.sum(mA) + np.sum(mB), 1))

        y_obs_vox = ccf["masks_200"][cid][ap_i, dv_i, ml_i].astype(int)
        obs_auc = float(roc_auc_score(y_obs_vox, vi_full[f"s{cidx}"]))
        obs_m = _extract_metrics_one(vi_full, cidx, "ISH")
        obs_fit = sc.sharpness_fit(vi_full, cidx, "ISH", 1.0)
        obs_sharp = float(obs_fit["sharpness"])

        t0 = time.time()
        n_aucs, n_sharps, n_amps, n_widths, n_faces, n_dices, n_mids, n_comps, n_disagrees = [], [], [], [], [], [], [], [], []
        seeds = seeds_mid if req_mid else seeds_L
        for ni in range(N_GEOM_NULL):
            sm200, sm100, fc, sdice, mvox, nall = _generate_geometry_matched_surrogate_100um(
                iso200, both_iso200, iso100, seeds, gx, gy, gz,
                target_vol, obs_faces, 0.12, req_mid, obs_midline_vox, rng
            )
            disagree = int(np.sum((sm100[::2, ::2, ::2] & iso200) != sm200))
            ys = ish.region_fraction_targets(sm100, bin_indices100, region_codes, region_counts)
            sp_z = ish.regional_ridge_ish_score(X_m_reg, ys, X_ish, alpha_r)
            ssdf = ish.slice_src.compute_sdf(sm100)[::2, ::2, ::2][ap_i, dv_i, ml_i]
            n_auc = float(roc_auc_score(sm200[ap_i, dv_i, ml_i].astype(int), sp_z))

            tmp = pd.DataFrame({"x_mm": xyz_mm[:, 0], "y_mm": xyz_mm[:, 1], "z_mm": xyz_mm[:, 2], "ann": ann_vox,
                                f"s{cidx}": sp_z, f"d{cidx}": ssdf})
            n_fit = sc.sharpness_fit(tmp, cidx, "ISH", 1.0)
            n_sharp = float(n_fit["sharpness"]) if n_fit is not None else np.nan
            nm = _extract_metrics_one(tmp, cidx, "ISH")
            n_amp = nm["a_core"]
            n_width = n_amp / n_sharp if (np.isfinite(n_sharp) and abs(n_sharp) > 1e-6) else np.nan

            n_aucs.append(n_auc)
            n_sharps.append(n_sharp)
            n_amps.append(n_amp)
            n_widths.append(n_width)
            n_faces.append(fc)
            n_dices.append(sdice)
            n_mids.append(mvox)
            n_comps.append(nall)
            n_disagrees.append(disagree)
            draw_rows.append({
                "component": cid, "network_label": clab, "null_id": ni,
                "surr_vol": int(sm200.sum()), "surr_faces": fc, "surr_sym_dice": sdice,
                "surr_midline_vox": mvox, "surr_n_comp": nall, "grid_disagree_vox": disagree,
                "null_auc": n_auc, "null_sharpness_negbeta": n_sharp,
                "null_a_core": n_amp, "null_w_eff_adj": n_width,
            })

        arr_auc = np.asarray(n_aucs)
        arr_sh = np.asarray(n_sharps)
        arr_sh_v = arr_sh[np.isfinite(arr_sh)]
        p_auc = float((1 + np.sum(arr_auc >= obs_auc - 1e-12)) / (len(arr_auc) + 1))
        p_sh_two = float((1 + np.sum(np.abs(arr_sh_v) >= abs(obs_sharp) - 1e-12)) / (len(arr_sh_v) + 1))
        p_sh_one = float((1 + np.sum(arr_sh_v >= obs_sharp - 1e-12)) / (len(arr_sh_v) + 1))
        summary_rows.append({
            "component": cid,
            "network_label": clab,
            "n_surrogates": N_GEOM_NULL,
            "obs_vol": target_vol,
            "obs_faces": obs_faces,
            "surr_faces_min": int(min(n_faces)),
            "surr_faces_median": float(np.median(n_faces)),
            "surr_faces_max": int(max(n_faces)),
            "obs_sym_dice": obs_sym_dice,
            "surr_sym_dice_median": float(np.median(n_dices)),
            "obs_midline_vox": obs_midline_vox,
            "surr_midline_vox_median": float(np.median(n_mids)),
            "obs_n_comp_major": obs_n_comp_major,
            "surr_n_comp_median": float(np.median(n_comps)),
            "unified_grid_disagreed_voxels": int(max(n_disagrees)),
            "obs_voxel_roc_auc": obs_auc,
            "geom_null_auc_median": float(np.median(arr_auc)),
            "geom_null_auc_p95": float(np.quantile(arr_auc, 0.95)),
            "p_auc_geom_one": p_auc,
            "obs_sharpness_negbeta": obs_sharp,
            "geom_null_sharpness_median": float(np.median(arr_sh_v)),
            "geom_null_sharpness_p95": float(np.quantile(arr_sh_v, 0.95)),
            "p_sharpness_geom_two": p_sh_two,
            "p_sharpness_geom_one": p_sh_one,
            "obs_a_core": obs_m["a_core"],
            "geom_null_a_core_p95": float(np.nanquantile(n_amps, 0.95)),
        })
        logger.info(
            "[GeomNull-200 %s, %.1fs] mid=%d (med=%.0f) ncomp=%d faces=%d (med=%.0f) disagree=%d | symDice=%.3f | AUC=%.3f (med=%.3f, P95=%.3f, P=%.4f) | -beta=%.3f (med=%.3f, P95=%.3f, P2=%.4f)",
            clab, time.time() - t0, obs_midline_vox, np.median(n_mids), int(np.median(n_comps)),
            obs_faces, np.median(n_faces), int(max(n_disagrees)), np.median(n_dices),
            obs_auc, np.median(arr_auc), np.quantile(arr_auc, 0.95), p_auc,
            obs_sharp, np.median(arr_sh_v), np.quantile(arr_sh_v, 0.95), p_sh_two,
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(draw_rows)


def main() -> None:
    OUT_AUDITS.mkdir(parents=True, exist_ok=True)
    ccf = ish.load_ccf_and_whitesell_200um()
    iso200 = ccf["iso200"]
    iso100 = ccf["iso100"]
    ann200 = ccf["ann200"]

    vi_full = pd.read_parquet(DIR_16 / "01_sharpness_columns/ish_voxel_fields.parquet")
    mer_df = pd.read_parquet(DIR_16 / "01_sharpness_columns/merfish_animal_voxel_fields.parquet")

    # Part 1: Direct IC1 vs IC0 localization contrasts
    loc_df = compute_localization_contrasts(vi_full, ccf["masks_200"])
    loc_df.to_csv(OUT_AUDITS / "ic1_vs_ic0_localization_contrasts.csv", index=False)
    logger.info("Localization contrasts:\n%s", loc_df.to_string(index=False))

    # Build shared MERFISH-to-ISH training matrices (same 43 regions, 97 QC genes) for clipped EDT & geometry null
    dl_df = pd.read_csv(ISH_VOX_DIR / "allen_ish_200um_download_audit.csv")
    X_ish, qc_genes, vox_coords, _ = ish.build_ish_200um_cortical_matrix(dl_df, iso200)
    ap_i, dv_i, ml_i = vox_coords[:, 0], vox_coords[:, 1], vox_coords[:, 2]
    xyz_mm = vox_coords.astype(np.float64) * 0.20
    ann_vox = ann200[ap_i, dv_i, ml_i]

    reg_dfs = [pd.read_parquet(DIR_06 / f"02_pseudobulk/{a}_region.parquet").set_index("region") for a in ish.PRIMARY_ANIMALS]
    merf_reg = pd.concat([d[qc_genes] for d in reg_dfs], axis=0).groupby(level=0).mean()
    hier = pd.read_csv(WB_HIER_CSV).set_index("region")
    tree = json.loads(STRUCT_TREE.read_text(encoding="utf-8"))
    nodes = tree["msg"] if isinstance(tree, dict) and "msg" in tree else tree
    iso_acrs = set()

    def _walk(n: dict, in_iso: bool = False) -> None:
        a = n.get("acronym", "")
        now = in_iso or (a == "Isocortex")
        if now and a:
            iso_acrs.add(a)
        for ch in n.get("children", []) or []:
            _walk(ch, now)

    for rt in (nodes if isinstance(nodes, list) else [nodes]):
        _walk(rt, False)

    shared_iso_regs = sorted(
        r for r in (set(merf_reg.index) & set(hier.index) & iso_acrs)
        if np.isfinite(hier.loc[r, "Whitesell_IC_comp_0_fraction"])
    )
    X_m_raw = merf_reg.loc[shared_iso_regs, qc_genes].to_numpy(dtype=np.float64)
    X_m_reg = np.nan_to_num(
        (X_m_raw - np.nanmean(X_m_raw, axis=0)) / np.where(np.nanstd(X_m_raw, axis=0) < 1e-8, 1.0, np.nanstd(X_m_raw, axis=0)),
        nan=0.0,
    )
    reg_bins = pd.read_csv(REGION_BIN_CSV, usecols=["region", "x_mm", "y_mm", "z_mm"])
    reg_bins = reg_bins.loc[reg_bins["region"].isin(shared_iso_regs)]
    region_codes = pd.Index(shared_iso_regs).get_indexer(reg_bins["region"])
    region_counts = np.bincount(region_codes, minlength=len(shared_iso_regs))
    bin_coords100 = np.rint(reg_bins[["x_mm", "y_mm", "z_mm"]].to_numpy() / 0.1).astype(int)
    bin_indices100 = tuple(np.clip(bin_coords100, 0, np.array(iso100.shape) - 1).T)
    alpha_r = max(50.0, 2.5 * len(qc_genes))

    # Build Isocortex-clipped vi_clip for IC1 and IC0
    vi_clip = vi_full[["x_mm", "y_mm", "z_mm", "ann"]].copy()
    for cid, cidx in [("comp_1", 1), ("comp_0", 0)]:
        m_clip_100 = ccf["masks_100"][cid] & iso100
        y_clip_reg = ish.region_fraction_targets(m_clip_100, bin_indices100, region_codes, region_counts)
        vi_clip[f"s{cidx}"] = ish.regional_ridge_ish_score(X_m_reg, y_clip_reg, X_ish, alpha_r)
        vi_clip[f"d{cidx}"] = ish.slice_src.compute_sdf(m_clip_100)[::2, ::2, ::2][ap_i, dv_i, ml_i]

    # Part 2: Amplitude vs. width decoupling
    aw_df = compute_amplitude_vs_width(vi_full, vi_clip, mer_df)
    aw_df.to_csv(OUT_AUDITS / "ic1_vs_ic0_amplitude_vs_width.csv", index=False)

    # Part 3: Geometry-matched 200-null for IC1 and IC0
    geom_sum, geom_draws = run_geometry_matched_null(
        ccf, X_ish, X_m_reg, bin_indices100, region_codes, region_counts,
        ap_i, dv_i, ml_i, xyz_mm, ann_vox, vi_full, alpha_r
    )
    geom_sum.to_csv(OUT_AUDITS / "ish_200um_geometry_matched_200null_summary.csv", index=False)
    geom_draws.to_csv(OUT_AUDITS / "ish_200um_geometry_matched_200null_draws.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
