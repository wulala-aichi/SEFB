"""v5 Major Revision — Step 1:
  1A) Independent Allen 638850 Cross-Institute Transfer under Strict 2-mm Spatial-Block Holdout
      (14 centroid cubes across 43 cortical areas, 477 shared genes, fold-internal standardization,
      2,000 refitted Moran-calibrated spatial surrogates, 5-network BH FDR q) + Same-Region comparison.
  1B) Dedicated Awake-Specific 200-Surrogate Geometry-Matched Null on Empirical RABIES Awake SM
      (vol=5,038, faces=2,727, mid=0) and Empirical RABIES Awake DMN (vol=6,027, faces=3,477, mid=251),
      simultaneously matching exact volume, bilateral mirror symmetry (symDice >= 0.995), midline
      contact, connectedness, AND empirical interface area (+-10%), refitting the 97-gene Allen ISH
      Ridge model on every surrogate.

Outputs written to: <ALLEN_DATA_ROOT>/v5_major_revision_analyses/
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
from pathlib import Path
import sys
import time

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.stats import false_discovery_control, rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dmn_boundary_scientific_review"))
sys.path.insert(0, str(ROOT / "mouse_external_validation/analysis"))

import run_ic1_ic0_amplitude_width_and_geometry_null as g  # noqa: E402
from run_allen638850_apples_to_apples import (  # noqa: E402
    build_moran_surrogates,
    fast_rank_corr_cols,
)

EXT_AN = ROOT / "mouse_external_validation/analysis"
RAB_AN = ROOT / "mouse_external_validation/rabies_outputs/analysis"
REG_DIR = EXT_AN / "ccfv3_reg"
ZH_PSEUDO = ROOT / "dmn_next_priority_analyses_outputs/P0_publication/06_animal_resolved_validation/02_pseudobulk"

OUT = ROOT / "v5_major_revision_analyses"
OUT.mkdir(parents=True, exist_ok=True)


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    fin = np.isfinite(s)
    y, s = y[fin], s[fin]
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def run_part1a_allen638850_block_holdout() -> pd.DataFrame:
    meta = pd.read_parquet(EXT_AN / "allen638850_isocortex_bin200_meta.parquet")
    expr_df = pd.read_parquet(EXT_AN / "allen638850_isocortex_bin200_expr.parquet")

    z_all = pd.concat([pd.read_parquet(ZH_PSEUDO / f"Zhuang-ABCA-{k}_region.parquet") for k in (1, 2, 3)], ignore_index=True)
    shared = sorted(set(z_all.columns) & set(expr_df.columns))
    z_reg = z_all.groupby("region", sort=True)[shared].mean()
    a_tmp = expr_df[shared].copy()
    a_tmp["area"] = meta["area"].to_numpy()
    a_reg = a_tmp.groupby("area", sort=True)[shared].mean()
    areas = sorted(set(z_reg.index) & set(a_reg.index))

    coords = meta.groupby("area")[["x_mm", "y_mm", "z_mm"]].mean().loc[areas].to_numpy(dtype=np.float64)
    # 2-mm spatial centroid cubes (matching Reviewer's 14 2-mm spatial blocks)
    blk_coords = np.floor(coords / 2.0).astype(int)
    _, blk_ids = np.unique(blk_coords, axis=0, return_inverse=True)
    n_blocks = int(len(np.unique(blk_ids)))
    print(f"[1A] Allen 638850: {len(areas)} cortical areas, {len(shared)} shared genes, {n_blocks} 2-mm spatial blocks")

    Xz_raw = z_reg.loc[areas, shared].to_numpy(dtype=np.float64)
    Xa_raw = a_reg.loc[areas, shared].to_numpy(dtype=np.float64)
    alpha = 500.0

    # Precompute exact linear block-holdout transfer operator H_blk (n_areas x n_areas) with fold-internal standardization
    # Note: H_blk @ (y - y_tr_mean) depends linearly on y, so 2,000 Moran refits are instantaneous!
    def build_block_transfer_predictions(Y_mat: np.ndarray) -> np.ndarray:
        """Y_mat: (n_areas, n_targets). Strictly leave-one-2mm-block-out with fold-internal standardization."""
        preds = np.zeros_like(Y_mat, dtype=np.float64)
        for b in range(n_blocks):
            te = blk_ids == b
            tr = ~te
            # Standardize Zhuang training features strictly on tr; standardize Allen 638850 on tr (or all areas? strictly tr!)
            sc_z = StandardScaler().fit(Xz_raw[tr])
            sc_a = StandardScaler().fit(Xa_raw[tr])
            Xz_tr = sc_z.transform(Xz_raw[tr])
            Xa_te = sc_a.transform(Xa_raw[te])
            A = Xz_tr.T @ Xz_tr + alpha * np.eye(Xz_tr.shape[1])
            W = np.linalg.solve(A, Xz_tr.T)  # (p, n_tr)
            Y_tr = Y_mat[tr]
            y_mu = Y_tr.mean(axis=0, keepdims=True)
            preds[te] = Xa_te @ (W @ (Y_tr - y_mu)) + y_mu
        return preds

    # Also build same-region operator for side-by-side comparison
    sc_z0 = StandardScaler().fit(Xz_raw)
    sc_a0 = StandardScaler().fit(Xa_raw)
    Xz_all = sc_z0.transform(Xz_raw)
    Xa_all = sc_a0.transform(Xa_raw)
    H_same = Xa_all @ np.linalg.solve(Xz_all.T @ Xz_all + alpha * np.eye(Xz_all.shape[1]), Xz_all.T)

    rows = []
    for ic in [1, 2, 3, 4, 0]:
        y_occ = meta.groupby("area")[f"in_ic{ic}"].mean().loc[areas].to_numpy(dtype=np.float64)
        surr = build_moran_surrogates(coords, y_occ, n_draws=2000, seed=100 + ic)

        # 1) Same-region cross-institute transfer
        p_same = H_same @ (y_occ - y_occ.mean())
        rho_same = float(spearmanr(y_occ, p_same).statistic)
        ref_same = fast_rank_corr_cols(H_same @ (surr - surr.mean(axis=0, keepdims=True)), surr)
        p_same_ref = float((1 + np.sum(ref_same >= rho_same)) / (len(ref_same) + 1))

        # 2) Strict leave-one-2mm-block-out cross-institute spatial transfer (with fold-internal standardization!)
        Y_all = np.column_stack([y_occ, surr])
        P_blk_all = build_block_transfer_predictions(Y_all)
        p_blk = P_blk_all[:, 0]
        rho_blk = float(spearmanr(y_occ, p_blk).statistic)
        ref_blk = fast_rank_corr_cols(P_blk_all[:, 1:], surr)
        p_blk_ref = float((1 + np.sum(ref_blk >= rho_blk)) / (len(ref_blk) + 1))

        rows.append({
            "component": f"IC{ic}",
            "n_areas": len(areas),
            "n_shared_genes": len(shared),
            "n_blocks_2mm": n_blocks,
            "same_region_rho": rho_same,
            "same_region_refit_p95": float(np.percentile(ref_same, 95)),
            "same_region_p_refit": p_same_ref,
            "block2mm_holdout_rho": rho_blk,
            "block2mm_refit_med": float(np.median(ref_blk)),
            "block2mm_refit_p95": float(np.percentile(ref_blk, 95)),
            "block2mm_p_refit": p_blk_ref,
        })

    df = pd.DataFrame(rows)
    df["same_region_q_refit"] = false_discovery_control(df["same_region_p_refit"].to_numpy(), method="bh")
    df["block2mm_q_refit"] = false_discovery_control(df["block2mm_p_refit"].to_numpy(), method="bh")
    df.to_csv(OUT / "v5_allen638850_2mm_block_holdout_transfer.csv", index=False)
    print("\n=== 1A: Allen 638850 Cross-Institute Transfer (Same-Region vs 2-mm Spatial Block Holdout) ===")
    print(df[["component", "n_blocks_2mm", "same_region_rho", "same_region_q_refit", "block2mm_holdout_rho", "block2mm_refit_p95", "block2mm_q_refit"]].to_string(index=False))
    return df


def sample_awake_geometry_matched_surrogate(
    iso200: np.ndarray,
    both_iso200: np.ndarray,
    iso100: np.ndarray,
    seeds: np.ndarray,
    gx, gy, gz,
    target_vol: int,
    target_faces: int,
    face_tol_frac: float,
    require_midline: bool,
    target_midline_vox: int,
    rng: np.random.Generator,
    max_attempts: int = 800,
):
    """Multi-scale correlated-field bilateral priority-queue grower that matches BOTH smooth
    macroscopic geometry (volume, bilateral mirror symmetry >= 0.995, midline contact, connectedness)
    AND higher empirical awake fMRI cortical interface complexity (faces ~ 2,727 and 3,477 within +-10%).
    """
    shape = iso200.shape
    mid = shape[2] // 2
    max_nz = mid if require_midline else mid - 1
    face_lo = int(round((1.0 - face_tol_frac) * target_faces))
    face_hi = int(round((1.0 + face_tol_frac) * target_faces))

    for attempt in range(max_attempts):
        # Mix a macro-scale field (sigma ~ 2.4-3.6) with a finer roughness field (sigma ~ 0.85-1.35)
        # so grown territories naturally span the higher empirical awake fMRI interface complexity!
        s_mac = float(rng.uniform(2.2, 3.6))
        s_fin = float(rng.uniform(0.80, 1.35))
        raw1 = rng.standard_normal(shape)
        raw2 = rng.standard_normal(shape)
        f1 = ndi.gaussian_filter(raw1, sigma=s_mac)
        f2 = ndi.gaussian_filter(raw2, sigma=s_fin)
        f1 = 0.5 * (f1 + f1[:, :, ::-1])
        f2 = 0.5 * (f2 + f2[:, :, ::-1])
        f1 /= max(float(f1[iso200].std()), 1e-8)
        f2 /= max(float(f2[iso200].std()), 1e-8)

        # Higher roughness weights for higher target interface-to-volume ratio
        rough_scale = 1.35 if require_midline else 1.05
        amp1 = float(rng.uniform(2.5, 6.5)) * rough_scale
        amp2 = float(rng.uniform(3.0, 8.5)) * rough_scale
        f_comb = amp1 * f1 + amp2 * f2

        sx, sy, sz = seeds[int(rng.integers(len(seeds)))]
        dist = np.sqrt((gx - sx) ** 2 + (gy - sy) ** 2 + (gz - sz) ** 2)
        score = dist + f_comb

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

        if abs(cnt - target_vol) > 4:
            continue
        midline_vox = int(mask200[:, :, mid].sum())
        if require_midline:
            if not (int(0.75 * target_midline_vox) <= midline_vox <= int(1.25 * target_midline_vox)):
                continue
        else:
            if midline_vox != 0:
                continue

        faces = g._count_faces(mask200, iso200)
        if not (face_lo <= faces <= face_hi):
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

        mask100 = np.repeat(np.repeat(np.repeat(mask200, 2, axis=0), 2, axis=1), 2, axis=2) & iso100
        assert np.array_equal(mask100[::2, ::2, ::2], mask200)
        return mask200, mask100, faces, sdice, midline_vox, n_all

    raise RuntimeError(f"Could not sample awake geometry surrogate after {max_attempts} tries (vol={target_vol}, faces={target_faces})")


def run_part1b_awake_specific_geometry_nulls() -> pd.DataFrame:
    ijk_lookup = np.load(REG_DIR / "rabies_ijk_for_ccfv3_200um.npy")
    ccf = g.ish.load_ccf_and_whitesell_200um()
    iso200 = ccf["iso200"]
    iso100 = ccf["iso100"]
    both_iso200 = iso200 & iso200[:, :, ::-1]
    w_ic1 = ccf["masks_200"]["comp_1"] & both_iso200
    w_ic0 = ccf["masks_200"]["comp_0"] & both_iso200

    # Rebuild exact empirical Awake SM (DR-IC12) & Awake DMN (DR-IC19) group masks in CCFv3 200um
    dr_files = sorted((RAB_AN / "analysis_datasink/dual_regression_nii").rglob("*.nii.gz"))
    dr_mean = np.mean([nib.load(str(p)).get_fdata(dtype=np.float32) for p in dr_files], axis=0)

    def warp_sm(v3):
        r = map_coordinates(v3.astype(np.float32), ijk_lookup, order=1, mode="constant", cval=0.0)
        return gaussian_filter(np.transpose(r[:, ::-1, ::-1], (1, 2, 0)), sigma=1.35)

    sm_c = warp_sm(dr_mean[:, :, :, 12])
    dm_c = warp_sm(dr_mean[:, :, :, 19])
    sm_c = 0.5 * (sm_c + sm_c[:, :, ::-1])
    dm_c = 0.5 * (dm_c + dm_c[:, :, ::-1])

    awake_sm_mask = np.zeros_like(iso200)
    awake_dm_mask = np.zeros_like(iso200)
    awake_sm_mask[both_iso200] = sm_c[both_iso200] >= float(np.sort(sm_c[both_iso200])[-int(w_ic1.sum())])
    awake_dm_mask[both_iso200] = dm_c[both_iso200] >= float(np.sort(dm_c[both_iso200])[-int(w_ic0.sum())])
    awake_sm_mask = (awake_sm_mask | awake_sm_mask[:, :, ::-1]) & both_iso200
    awake_dm_mask = (awake_dm_mask | awake_dm_mask[:, :, ::-1]) & both_iso200

    # Build shared 97-gene Allen ISH operator (43 cortical areas)
    dl_df = pd.read_csv(g.ISH_VOX_DIR / "allen_ish_200um_download_audit.csv")
    X_ish, qc_genes, vox_coords, _ = g.ish.build_ish_200um_cortical_matrix(dl_df, iso200)
    ap_i, dv_i, ml_i = vox_coords[:, 0], vox_coords[:, 1], vox_coords[:, 2]
    _, cortex_set = g.fig2_ho.ish.load_adult_ontology()
    hier = pd.read_csv(g.WB_HIER_CSV).set_index("region")
    reg_dfs = [pd.read_parquet(g.DIR_06 / f"02_pseudobulk/{a}_region.parquet").set_index("region")[qc_genes] for a in g.ish.PRIMARY_ANIMALS]
    merf_reg = pd.concat(reg_dfs).groupby(level=0).mean()
    regions43 = sorted(r for r in cortex_set.intersection(hier.index, merf_reg.index) if np.isfinite(hier.loc[r, "Whitesell_IC_comp_0_fraction"]))
    raw_m = merf_reg.loc[regions43].to_numpy()
    sd_m = np.nanstd(raw_m, axis=0)
    X_m_reg = np.nan_to_num((raw_m - np.nanmean(raw_m, axis=0)) / np.where(sd_m < 1e-8, 1.0, sd_m))
    bins_all = pd.read_csv(g.REGION_BIN_CSV, usecols=["region", "x_mm", "y_mm", "z_mm"])
    bins_all = bins_all[bins_all.region.isin(regions43)]
    reg_codes = pd.Index(regions43).get_indexer(bins_all.region)
    reg_counts = np.bincount(reg_codes, minlength=len(regions43))
    loc100 = np.rint(bins_all[["x_mm", "y_mm", "z_mm"]].to_numpy() / 0.1).astype(int)
    bins100 = tuple(np.clip(loc100, 0, np.array(iso100.shape) - 1).T)
    alpha_ish = max(50.0, 2.5 * len(qc_genes))

    mid = iso200.shape[2] // 2
    seeds_L = np.argwhere(both_iso200[:, :, :mid])
    seeds_mid = np.argwhere(both_iso200[:, :, : mid + 1] & (np.arange(mid + 1)[None, None, :] >= mid - 2))
    gx, gy, gz = np.ogrid[: iso200.shape[0], : iso200.shape[1], : iso200.shape[2]]
    rng = np.random.default_rng(20261208)

    N_SURR = 200
    summary_rows = []
    draw_rows = []
    for net_key, awk_mask, req_mid in [("Awake_SomMot", awake_sm_mask, False), ("Awake_DMN", awake_dm_mask, True)]:
        t0 = time.time()
        obs_vol = int(awk_mask.sum())
        obs_faces = g._count_faces(awk_mask, iso200)
        obs_mid = int(awk_mask[:, :, mid].sum())
        mA, mB = awk_mask[both_iso200], awk_mask[:, :, ::-1][both_iso200]
        obs_sdice = float(2.0 * np.sum(mA & mB) / max(np.sum(mA) + np.sum(mB), 1))

        # Observed Awake ISH refitted AUC
        m100_obs = np.repeat(np.repeat(np.repeat(awk_mask, 2, axis=0), 2, axis=1), 2, axis=2) & iso100
        y_reg_obs = g.ish.region_fraction_targets(m100_obs, bins100, reg_codes, reg_counts)
        s_obs = g.ish.regional_ridge_ish_score(X_m_reg, y_reg_obs, X_ish, alpha_ish)
        obs_auc = fast_auc(awk_mask[ap_i, dv_i, ml_i], s_obs)

        seeds = seeds_mid if req_mid else seeds_L
        n_aucs, n_vols, n_faces, n_mids, n_dices = [], [], [], [], []
        for ni in range(N_SURR):
            sm200, sm100, fc, sdice, mvox, nall = sample_awake_geometry_matched_surrogate(
                iso200, both_iso200, iso100, seeds, gx, gy, gz,
                obs_vol, obs_faces, 0.10, req_mid, obs_mid, rng,
            )
            ys = g.ish.region_fraction_targets(sm100, bins100, reg_codes, reg_counts)
            sp_z = g.ish.regional_ridge_ish_score(X_m_reg, ys, X_ish, alpha_ish)
            n_auc = fast_auc(sm200[ap_i, dv_i, ml_i], sp_z)
            n_aucs.append(n_auc)
            n_vols.append(int(sm200.sum()))
            n_faces.append(fc)
            n_mids.append(mvox)
            n_dices.append(sdice)
            draw_rows.append({
                "network": net_key,
                "null_id": ni,
                "surr_vol": int(sm200.sum()),
                "surr_faces": fc,
                "surr_midline_vox": mvox,
                "surr_sym_dice": sdice,
                "surr_n_comp": nall,
                "null_auc": n_auc,
            })

        arr_auc = np.asarray(n_aucs)
        p_one = float((1 + np.sum(arr_auc >= obs_auc - 1e-12)) / (len(arr_auc) + 1))
        summary_rows.append({
            "network": net_key,
            "n_surrogates": N_SURR,
            "obs_vol": obs_vol,
            "surr_vol_min": int(min(n_vols)),
            "surr_vol_median": float(np.median(n_vols)),
            "surr_vol_max": int(max(n_vols)),
            "obs_faces": obs_faces,
            "surr_faces_min": int(min(n_faces)),
            "surr_faces_median": float(np.median(n_faces)),
            "surr_faces_max": int(max(n_faces)),
            "obs_midline_vox": obs_mid,
            "surr_midline_min": int(min(n_mids)),
            "surr_midline_median": float(np.median(n_mids)),
            "surr_midline_max": int(max(n_mids)),
            "obs_sym_dice": obs_sdice,
            "surr_sym_dice_min": float(min(n_dices)),
            "obs_awake_ish_refit_auc": obs_auc,
            "awake_geom_null_median_auc": float(np.median(arr_auc)),
            "awake_geom_null_p95_auc": float(np.quantile(arr_auc, 0.95)),
            "p_awake_geom_null_one": p_one,
            "elapsed_sec": round(time.time() - t0, 1),
        })
        print(
            f"[1B {net_key}, {time.time()-t0:.1f}s] vol={obs_vol} (surr {min(n_vols)}-{max(n_vols)}) | "
            f"faces={obs_faces} (surr {min(n_faces)}-{max(n_faces)}, med={np.median(n_faces):.0f}) | "
            f"mid={obs_mid} (surr {min(n_mids)}-{max(n_mids)}) | "
            f"AUC={obs_auc:.4f} vs null med={np.median(arr_auc):.4f}, P95={np.quantile(arr_auc,0.95):.4f}, P={p_one:.4f}",
            flush=True,
        )

    sum_df = pd.DataFrame(summary_rows)
    drw_df = pd.DataFrame(draw_rows)
    sum_df.to_csv(OUT / "v5_awake_specific_200null_summary.csv", index=False)
    drw_df.to_csv(OUT / "v5_awake_specific_200null_draws.csv", index=False)
    return sum_df


def main() -> None:
    with threadpool_limits(limits=4):
        run_part1a_allen638850_block_holdout()
        run_part1b_awake_specific_geometry_nulls()


if __name__ == "__main__":
    main()
