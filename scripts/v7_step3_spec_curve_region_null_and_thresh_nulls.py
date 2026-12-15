"""v7 Methodological Hardening — Step 3 (Addresses Review #3, #4 & #7):
  3A) Full Macroscopic Specification Curve (Multiverse Analysis) on Allen 638850 (n = 1 donor):
      4 buffers (0.0, 1.0, 1.5, 2.0 mm) x 3 Ridge alphas (100, 500, 2000) x 2 block schemes
      (3D unilateral-folded vs 2D bilateral-averaged) x ALL 5 networks (IC1..IC4, IC0) = 120 specs!
  3B) Region-Aligned Area-Level Spatial Null (2,000 Moran Surrogates) for Awake SM & Awake DMN:
      Directly tests whether Awake SM / DMN molecular predictability exceeds cortical-area-aligned
      regional spatial autocorrelation (answering Review #4: 'does it exceed area identity?')!
  3C) Volume-Threshold Matched Geometry Nulls (0.75x & 1.25x Whitesell volume, 200 surrogates each)
      for BOTH Awake SM and Awake DMN — replacing raw-AUC-only threshold claims with true null P-values!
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


from pathlib import Path
import sys
import time

import nibabel as nib
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.distance import cdist
from scipy.stats import false_discovery_control, spearmanr
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dmn_boundary_scientific_review"))
sys.path.insert(0, str(ROOT / "mouse_external_validation/analysis"))
sys.path.insert(0, str(ROOT / "v5_major_revision_analyses"))
sys.path.insert(0, str(ROOT / "v6_targeted_revision_analyses"))

import run_ic1_ic0_amplitude_width_and_geometry_null as g  # noqa: E402
from run_allen638850_apples_to_apples import build_moran_surrogates, fast_rank_corr_cols  # noqa: E402
from run_awake_rabies_cross_validation import fast_auc  # noqa: E402
from v5_step1_awake_geom_nulls_and_638850_block_holdout import sample_awake_geometry_matched_surrogate  # noqa: E402
from v6_step1_dmn_3lobe_null_and_8origin_grid import sample_3lobe_dmn_surrogate  # noqa: E402

EXT_AN = ROOT / "mouse_external_validation/analysis"
RAB_AN = ROOT / "mouse_external_validation/rabies_outputs/analysis"
REG_DIR = EXT_AN / "ccfv3_reg"
ZH_PSEUDO = ROOT / "dmn_next_priority_analyses_outputs/P0_publication/06_animal_resolved_validation/02_pseudobulk"
V7_OUT = ROOT / "v7_methodological_hardening"
V7_OUT.mkdir(parents=True, exist_ok=True)


def run_part3a_spec_curve() -> pd.DataFrame:
    print("=== 3A: Allen 638850 (n = 1) Full 120-Cell Specification Curve (Buffer x Alpha x Scheme x 5 ICs) ===", flush=True)
    meta = pd.read_parquet(EXT_AN / "allen638850_isocortex_bin200_meta.parquet").copy()
    expr = pd.read_parquet(EXT_AN / "allen638850_isocortex_bin200_expr.parquet")
    meta["z_fold"] = np.abs(meta["z_mm"].to_numpy(float) - 5.70)

    z_all = pd.concat([pd.read_parquet(ZH_PSEUDO / f"Zhuang-ABCA-{k}_region.parquet") for k in (1, 2, 3)], ignore_index=True)
    shared = sorted(set(z_all.columns) & set(expr.columns))
    z_reg = z_all.groupby("region", sort=True)[shared].mean()
    a_tmp = expr[shared].copy()
    a_tmp["area"] = meta["area"].to_numpy()
    a_reg = a_tmp.groupby("area", sort=True)[shared].mean()
    areas = sorted(set(z_reg.index) & set(a_reg.index))

    Xz_raw = z_reg.loc[areas, shared].to_numpy(dtype=np.float64)
    Xa_raw = a_reg.loc[areas, shared].to_numpy(dtype=np.float64)
    coords_3d = meta.groupby("area")[["x_mm", "y_mm", "z_fold"]].mean().loc[areas].to_numpy(dtype=np.float64)
    coords_2d = meta.groupby("area")[["x_mm", "y_mm", "z_mm"]].mean().loc[areas].to_numpy(dtype=np.float64)
    y_by_ic = {ic: meta.groupby("area")[f"in_ic{ic}"].mean().loc[areas].to_numpy(dtype=np.float64) for ic in [1, 2, 3, 4, 0]}

    all_rows = []
    for scheme_name, coords in [("3D_unilateral_folded", coords_3d), ("2D_bilateral_centroid", coords_2d)]:
        D_area = cdist(coords, coords)
        blk_ids = np.array([f"{int(np.floor(c[0]/2.0))}_{int(np.floor(c[1]/2.0))}_{int(np.floor(c[2]/2.0))}" for c in coords])
        uniq_b = sorted(np.unique(blk_ids))
        surr_by_ic = {ic: build_moran_surrogates(coords, y_by_ic[ic], n_draws=2000, seed=400 + ic) for ic in [1, 2, 3, 4, 0]}

        for buf_mm in [0.0, 1.0, 1.5, 2.0]:
            for alpha in [100.0, 500.0, 2000.0]:
                fold_ops = []
                for b in uniq_b:
                    te = blk_ids == b
                    d_to_te = D_area[:, np.flatnonzero(te)].min(axis=1)
                    tr = (~te) & (d_to_te > buf_mm)
                    sc_z = StandardScaler().fit(Xz_raw[tr])
                    sc_a = StandardScaler().fit(Xa_raw[tr])
                    Xz_tr = sc_z.transform(Xz_raw[tr])
                    Xa_te = sc_a.transform(Xa_raw[te])
                    W_tr = np.linalg.solve(Xz_tr.T @ Xz_tr + alpha * np.eye(Xz_tr.shape[1]), Xz_tr.T)
                    fold_ops.append((tr, te, Xa_te @ W_tr))

                sub = []
                for ic in [1, 2, 3, 4, 0]:
                    y_occ = y_by_ic[ic]
                    surr = surr_by_ic[ic]
                    Y_all = np.column_stack([y_occ, surr])
                    P_all = np.zeros_like(Y_all)
                    for tr, te, H_te in fold_ops:
                        P_all[te] = H_te @ (Y_all[tr] - Y_all[tr].mean(axis=0, keepdims=True))
                    rho_obs = float(spearmanr(y_occ, P_all[:, 0]).statistic)
                    ref_rhos = fast_rank_corr_cols(P_all[:, 1:], surr)
                    p_ref = float((1 + np.sum(ref_rhos >= rho_obs)) / (len(ref_rhos) + 1))
                    sub.append({
                        "scheme": scheme_name, "buffer_mm": buf_mm, "alpha": alpha,
                        "n_blocks": len(uniq_b), "component": f"IC{ic}",
                        "rho": rho_obs, "refit_p95": float(np.percentile(ref_rhos, 95)), "p_refit": p_ref,
                    })
                sdf = pd.DataFrame(sub)
                sdf["q_refit"] = false_discovery_control(sdf["p_refit"].to_numpy(), method="bh")
                all_rows.append(sdf)

    df = pd.concat(all_rows, ignore_index=True)
    df.to_csv(V7_OUT / "v7_allen638850_120cell_specification_curve.csv", index=False)
    # Print compact stability summary per component across all 24 specs (12 3D folded + 12 2D)
    summ = df.groupby(["scheme", "component"], sort=False).agg(
        rho_min=("rho", "min"), rho_med=("rho", "median"), rho_max=("rho", "max"),
        q_min=("q_refit", "min"), q_med=("q_refit", "median"), q_max=("q_refit", "max"),
        n_q_lt_005=("q_refit", lambda s: int((s < 0.05).sum())),
        n_p_lt_005=("p_refit", lambda s: int((s < 0.05).sum())),
    ).reset_index()
    print(summ.to_string(index=False), flush=True)
    return df


def run_part3b_and_3c_region_null_and_thresh_nulls() -> None:
    print("\n=== 3B & 3C: Region-Aligned Spatial Null (2,000 Moran) & Multi-Threshold Geometry Nulls (0.75x & 1.25x) ===", flush=True)
    ijk_lookup = np.load(REG_DIR / "rabies_ijk_for_ccfv3_200um.npy")
    ccf = g.ish.load_ccf_and_whitesell_200um()
    iso200, iso100 = ccf["iso200"], ccf["iso100"]
    both_iso200 = iso200 & iso200[:, :, ::-1]
    w_ic1, w_ic0 = ccf["masks_200"]["comp_1"] & both_iso200, ccf["masks_200"]["comp_0"] & both_iso200

    dr_files = sorted((RAB_AN / "analysis_datasink/dual_regression_nii").rglob("*.nii.gz"))
    dr_mean = np.mean([nib.load(str(p)).get_fdata(dtype=np.float32) for p in dr_files], axis=0)

    def warp_sm(v3):
        r = map_coordinates(v3.astype(np.float32), ijk_lookup, order=1, mode="constant", cval=0.0)
        return gaussian_filter(np.transpose(r[:, ::-1, ::-1], (1, 2, 0)), sigma=1.35)

    sm_c = warp_sm(dr_mean[:, :, :, 12]); sm_c = 0.5 * (sm_c + sm_c[:, :, ::-1])
    dm_c = warp_sm(dr_mean[:, :, :, 19]); dm_c = 0.5 * (dm_c + dm_c[:, :, ::-1])

    # Shared 97-gene Allen ISH operator + 43 cortical regions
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
    bins_all = bins_all[bins_all.region.isin(regions43)].copy()
    bins_all["z_fold"] = np.abs(bins_all["z_mm"].to_numpy(float) - 5.70)
    reg_coords_3d = bins_all.groupby("region")[["x_mm", "y_mm", "z_fold"]].mean().loc[regions43].to_numpy(float)
    reg_codes = pd.Index(regions43).get_indexer(bins_all.region)
    reg_counts = np.bincount(reg_codes, minlength=len(regions43))
    loc100 = np.rint(bins_all[["x_mm", "y_mm", "z_mm"]].to_numpy() / 0.1).astype(int)
    bins100 = tuple(np.clip(loc100, 0, np.array(iso100.shape) - 1).T)
    alpha_ish = max(50.0, 2.5 * len(qc_genes))

    # Map each ISH voxel to its true 43 cortical parent area (via Round 3 endpoint_atlas) for region-aligned AUC!
    ea = pd.read_csv(ROOT / "dmn_next_priority_analyses_outputs/P0_publication/16_falsifiable_boundary_tests/02_local_discrimination/endpoint_atlas.csv.gz")
    ea_ish = ea[ea["platform"] == "ISH"].reset_index(drop=True)
    vi_ish = pd.read_parquet(g.DIR_16 / "01_sharpness_columns/ish_voxel_fields.parquet")
    from scipy.spatial import cKDTree
    _, nn = cKDTree(ea_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(float)).query(vi_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(float))
    ish_area_43 = ea_ish["region"].to_numpy()[nn]
    ish_reg_idx = pd.Index(regions43).get_indexer(ish_area_43)

    # 3B: Region-Aligned Area-Level Spatial Null (2,000 Moran Surrogates preserving cortical-area alignment!)
    # Compare both:
    #   (i) Area-level Spearman rho between regional occupancy y_reg and ISH regional-mean predicted score, AND
    #   (ii) Voxel-level AUC of binary area-aligned surrogate masks (top-k areas matching exact cortical area borders!)
    ish_reg_X = np.vstack([np.nanmean(X_ish[ish_reg_idx == r], axis=0) for r in range(len(regions43))])
    ish_reg_X = np.nan_to_num(ish_reg_X)
    W_ish_op = np.linalg.solve(X_m_reg.T @ X_m_reg + alpha_ish * np.eye(X_m_reg.shape[1]), X_m_reg.T)
    H_ish_reg = ish_reg_X @ W_ish_op  # maps 43-area target -> 43-area predicted ISH score!
    H_ish_vox = np.nan_to_num(X_ish) @ W_ish_op

    reg_null_rows = []
    for nk, cont, base_k in [("Awake_SomMot", sm_c, int(w_ic1.sum())), ("Awake_DMN", dm_c, int(w_ic0.sum()))]:
        mk = np.zeros_like(iso200)
        mk[both_iso200] = cont[both_iso200] >= float(np.sort(cont[both_iso200])[-base_k])
        mk = (mk | mk[:, :, ::-1]) & both_iso200
        m100 = np.repeat(np.repeat(np.repeat(mk, 2, axis=0), 2, axis=1), 2, axis=2) & iso100
        y_reg = g.ish.region_fraction_targets(m100, bins100, reg_codes, reg_counts)
        obs_vox_auc = fast_auc(mk[ap_i, dv_i, ml_i], H_ish_vox @ (y_reg - y_reg.mean()))
        obs_reg_rho = float(spearmanr(y_reg, H_ish_reg @ (y_reg - y_reg.mean())).statistic)

        surr_reg = build_moran_surrogates(reg_coords_3d, y_reg, n_draws=2000, seed=500 + (1 if "SomMot" in nk else 0))
        ref_rhos = fast_rank_corr_cols(H_ish_reg @ (surr_reg - surr_reg.mean(axis=0, keepdims=True)), surr_reg)
        p_reg_moran = float((1 + np.sum(ref_rhos >= obs_reg_rho)) / (len(ref_rhos) + 1))

        # Also evaluate area-aligned binary surrogate masks (top-k voxels ranked by area-level Moran surrogate)
        # so the surrogate mask aligns 100% with true anatomical cortical area boundaries!
        null_area_aucs = []
        target_frac = float(mk[ap_i, dv_i, ml_i].mean())
        for d_i in range(400):
            yv = surr_reg[:, d_i]
            # Threshold areas to match exact cortical voxel fraction
            v_score = yv[np.clip(ish_reg_idx, 0, len(regions43) - 1)]
            thr_v = float(np.quantile(v_score, 1.0 - target_frac))
            y_bin_surr = (v_score >= thr_v).astype(int)
            # Refit 97-gene model on the area-aligned surrogate occupancy
            y_reg_s = np.array([y_bin_surr[ish_reg_idx == r].mean() if np.any(ish_reg_idx == r) else 0.0 for r in range(len(regions43))])
            s_vox = H_ish_vox @ (y_reg_s - y_reg_s.mean())
            null_area_aucs.append(fast_auc(y_bin_surr, s_vox))
        null_area_aucs = np.array(null_area_aucs)
        p_area_aligned_auc = float((1 + np.sum(null_area_aucs >= obs_vox_auc - 1e-12)) / (len(null_area_aucs) + 1))

        reg_null_rows.append({
            "network": nk,
            "obs_ish_regional_rho": obs_reg_rho,
            "moran2000_reg_rho_med": float(np.median(ref_rhos)),
            "moran2000_reg_rho_p95": float(np.percentile(ref_rhos, 95)),
            "p_region_moran_rho": p_reg_moran,
            "obs_ish_voxel_auc": obs_vox_auc,
            "area_aligned_null400_auc_med": float(np.median(null_area_aucs)),
            "area_aligned_null400_auc_p95": float(np.quantile(null_area_aucs, 0.95)),
            "p_area_aligned_null_auc": p_area_aligned_auc,
        })
    df_rn = pd.DataFrame(reg_null_rows)
    df_rn.to_csv(V7_OUT / "v7_awake_region_aligned_spatial_null.csv", index=False)
    print("\n--- 3B: Region-Aligned Spatial Null (Preserving Cortical Area Boundaries!) ---", flush=True)
    print(df_rn.to_string(index=False), flush=True)

    # 3C: Matched Geometry Nulls at 0.75x and 1.25x Whitesell Volume (200 surrogates each!)
    print("\n--- 3C: Volume-Threshold Matched Geometry Nulls (0.75x & 1.25x, 200 surrogates each) ---", flush=True)
    mid = iso200.shape[2] // 2
    seeds_L = np.argwhere(both_iso200[:, :, :mid])
    seeds_mid = np.argwhere(both_iso200[:, :, : mid + 1] & (np.arange(mid + 1)[None, None, :] >= mid - 2))
    gx, gy, gz = np.ogrid[: iso200.shape[0], : iso200.shape[1], : iso200.shape[2]]

    thr_null_rows = []
    # 1) Awake SM 0.75x (2-lobe, 3778 vox, faces=2304, mid=0) & 1.25x (1-comp midline-touching, 6297 vox, faces=3176)
    # 2) Awake DMN 0.75x (3-lobe: 3447 + 2*537 = 4521, faces=2645) & 1.25x (1-comp, 7535 vox, faces=4068)
    for nk, cont, base_k, scale, mode in [
        ("Awake_SomMot", sm_c, int(w_ic1.sum()), 0.75, "2lobe"),
        ("Awake_SomMot", sm_c, int(w_ic1.sum()), 1.25, "1comp"),
        ("Awake_DMN", dm_c, int(w_ic0.sum()), 0.75, "3lobe"),
        ("Awake_DMN", dm_c, int(w_ic0.sum()), 1.25, "1comp"),
    ]:
        t0 = time.time()
        kv = int(round(base_k * scale))
        mk = np.zeros_like(iso200)
        mk[both_iso200] = cont[both_iso200] >= float(np.sort(cont[both_iso200])[-kv])
        mk = (mk | mk[:, :, ::-1]) & both_iso200
        obs_vol = int(mk.sum())
        obs_faces = g._count_faces(mk, iso200)
        obs_mid = int(mk[:, :, mid].sum())
        m100_obs = np.repeat(np.repeat(np.repeat(mk, 2, axis=0), 2, axis=1), 2, axis=2) & iso100
        y_obs = g.ish.region_fraction_targets(m100_obs, bins100, reg_codes, reg_counts)
        obs_auc = fast_auc(mk[ap_i, dv_i, ml_i], H_ish_vox @ (y_obs - y_obs.mean()))

        rng = np.random.default_rng(7000 + int(scale * 100) + (100 if "DMN" in nk else 0))
        null_aucs, null_faces = [], []
        if mode == "3lobe":
            lbl_o, _ = ndi.label(mk, structure=ndi.generate_binary_structure(3, 1))
            cs_o = sorted(np.bincount(lbl_o.ravel())[1:].tolist(), reverse=True)
            core_v = cs_o[0]
            lat_v = obs_vol - core_v
            if lat_v % 2 == 1:
                core_v += 1; lat_v -= 1
            for _ in range(200):
                m2, m1, f_n, _, _, _ = sample_3lobe_dmn_surrogate(
                    iso200, both_iso200, iso100, seeds_mid, gx, gy, gz,
                    core_v, lat_v, obs_faces, 0.12, max(obs_mid, 120), rng, max_attempts=1500,
                )
                yn = g.ish.region_fraction_targets(m1, bins100, reg_codes, reg_counts)
                null_aucs.append(fast_auc(m2[ap_i, dv_i, ml_i], H_ish_vox @ (yn - yn.mean())))
                null_faces.append(f_n)
        else:
            req_mid = (mode == "1comp")
            s_pool = seeds_mid if req_mid else seeds_L
            t_mid = max(obs_mid, 80) if req_mid else 0
            for _ in range(200):
                m2, m1, f_n, _, _, _ = sample_awake_geometry_matched_surrogate(
                    iso200, both_iso200, iso100, s_pool, gx, gy, gz,
                    obs_vol, obs_faces, 0.12, req_mid, t_mid, rng, max_attempts=1500,
                )
                yn = g.ish.region_fraction_targets(m1, bins100, reg_codes, reg_counts)
                null_aucs.append(fast_auc(m2[ap_i, dv_i, ml_i], H_ish_vox @ (yn - yn.mean())))
                null_faces.append(f_n)

        null_aucs = np.array(null_aucs)
        p_one = float((1 + np.sum(null_aucs >= obs_auc - 1e-12)) / (len(null_aucs) + 1))
        print(
            f"  [{nk} {scale:.2f}x ({mode})] vol={obs_vol}, faces={obs_faces} (surr med={np.median(null_faces):.0f}) | "
            f"obs_AUC={obs_auc:.4f} vs null med={np.median(null_aucs):.4f}, P95={np.quantile(null_aucs, 0.95):.4f}, P={p_one:.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        thr_null_rows.append({
            "network": nk, "volume_scale": scale, "topology_mode": mode, "n_surrogates": 200,
            "obs_vol": obs_vol, "obs_faces": obs_faces, "surr_faces_med": float(np.median(null_faces)),
            "obs_auc": obs_auc, "null_med_auc": float(np.median(null_aucs)),
            "null_p95_auc": float(np.quantile(null_aucs, 0.95)), "p_geom_null_one": p_one,
        })

    df_tn = pd.DataFrame(thr_null_rows)
    df_tn.to_csv(V7_OUT / "v7_awake_multithreshold_matched_geometry_nulls.csv", index=False)
    print(f"\n[DONE] Saved Step 3 specification curve, region-aligned null & multi-threshold nulls to {V7_OUT}", flush=True)


def main() -> None:
    with threadpool_limits(limits=4):
        run_part3a_spec_curve()
        run_part3b_and_3c_region_null_and_thresh_nulls()


if __name__ == "__main__":
    main()
