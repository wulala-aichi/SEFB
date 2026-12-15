"""v8 Final Submission Hardening — Step 1 (Addresses Review #1):
  1A) Allen 638850 (n = 1) 120-Cell Specification Curve:
      - Side-by-side comparison of BOTH out-of-fold prediction implementations:
          (i) centered_oof (v7 original: omits training-fold mean offset), AND
          (ii) mean_restored_oof (adds back each training fold's mean y_tr.mean()).
      - Exact Simonsohn-style OMNIBUS permutation test on the 12-spec median rho within each
        blocking scheme (using identical 2,000 Moran surrogates), with BH FDR across
        2 schemes x 5 networks = 10 tests (and 5 tests within scheme).
  1B) Awake 97-gene ISH 43-Region Analysis:
      - Explicitly contrasts:
          (i) Fixed-43-region in-sample cross-platform reconstruction (refit vs 2,000 Moran), vs
          (ii) 2-mm 3D spatial-block holdout (0.0 mm and 1.0 mm buffer, fold-internal StandardScaler,
               both mean_restored and centered, refit on the exact same 2,000 Moran surrogates)
        for BOTH Awake_SomMot and Awake_DMN!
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

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import false_discovery_control, spearmanr
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dmn_boundary_scientific_review"))
sys.path.insert(0, str(ROOT / "mouse_external_validation/analysis"))

import run_ic1_ic0_amplitude_width_and_geometry_null as g  # noqa: E402
from run_allen638850_apples_to_apples import build_moran_surrogates, fast_rank_corr_cols  # noqa: E402

EXT_AN = ROOT / "mouse_external_validation/analysis"
RAB_AN = ROOT / "mouse_external_validation/rabies_outputs/analysis"
REG_DIR = EXT_AN / "ccfv3_reg"
ZH_PSEUDO = ROOT / "dmn_next_priority_analyses_outputs/P0_publication/06_animal_resolved_validation/02_pseudobulk"
V8_OUT = ROOT / "v8_final_submission_hardening"
V8_OUT.mkdir(parents=True, exist_ok=True)


def run_1a_allen638850_omnibus() -> None:
    print("=== 1A: Allen 638850 (n = 1) 120-Cell Spec Curve (Centered vs Mean-Restored) + Omnibus Permutation ===", flush=True)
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

    cell_rows = []
    omni_rows = []

    for scheme_name, coords in [("3D_unilateral_folded", coords_3d), ("2D_bilateral_centroid", coords_2d)]:
        D_area = cdist(coords, coords)
        blk_ids = np.array([f"{int(np.floor(c[0]/2.0))}_{int(np.floor(c[1]/2.0))}_{int(np.floor(c[2]/2.0))}" for c in coords])
        uniq_b = sorted(np.unique(blk_ids))
        surr_by_ic = {ic: build_moran_surrogates(coords, y_by_ic[ic], n_draws=2000, seed=400 + ic) for ic in [1, 2, 3, 4, 0]}

        # Store 12-spec matrices (12 x 2001) per (method, ic) for exact omnibus permutation!
        spec_obs = {(m, ic): [] for m in ("centered_oof", "mean_restored_oof") for ic in [1, 2, 3, 4, 0]}
        spec_surr = {(m, ic): [] for m in ("centered_oof", "mean_restored_oof") for ic in [1, 2, 3, 4, 0]}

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

                for method in ("centered_oof", "mean_restored_oof"):
                    sub = []
                    for ic in [1, 2, 3, 4, 0]:
                        y_occ = y_by_ic[ic]
                        surr = surr_by_ic[ic]
                        Y_all = np.column_stack([y_occ, surr])
                        P_all = np.zeros_like(Y_all)
                        for tr, te, H_te in fold_ops:
                            mu_tr = Y_all[tr].mean(axis=0, keepdims=True)
                            pred_te = H_te @ (Y_all[tr] - mu_tr)
                            if method == "mean_restored_oof":
                                pred_te = pred_te + mu_tr
                            P_all[te] = pred_te
                        rho_obs = float(spearmanr(y_occ, P_all[:, 0]).statistic)
                        ref_rhos = fast_rank_corr_cols(P_all[:, 1:], surr)
                        p_ref = float((1 + np.sum(ref_rhos >= rho_obs)) / (len(ref_rhos) + 1))
                        spec_obs[(method, ic)].append(rho_obs)
                        spec_surr[(method, ic)].append(ref_rhos)
                        sub.append({
                            "prediction_method": method, "scheme": scheme_name,
                            "buffer_mm": buf_mm, "alpha": alpha, "n_blocks": len(uniq_b),
                            "component": f"IC{ic}", "rho": rho_obs,
                            "refit_p95": float(np.percentile(ref_rhos, 95)), "p_refit": p_ref,
                        })
                    sdf = pd.DataFrame(sub)
                    sdf["q_refit"] = false_discovery_control(sdf["p_refit"].to_numpy(), method="bh")
                    cell_rows.append(sdf)

        # Omnibus test per (method, scheme, ic): median rho across the 12 specs for obs and each of 2,000 surrogates
        for method in ("centered_oof", "mean_restored_oof"):
            for ic in [1, 2, 3, 4, 0]:
                obs_vec = np.array(spec_obs[(method, ic)])
                surr_mat = np.vstack(spec_surr[(method, ic)])  # (12, 2000)
                obs_med = float(np.median(obs_vec))
                surr_meds = np.median(surr_mat, axis=0)
                p_omni = float((1 + np.sum(surr_meds >= obs_med)) / (len(surr_meds) + 1))
                omni_rows.append({
                    "prediction_method": method, "scheme": scheme_name, "component": f"IC{ic}",
                    "n_specs": len(obs_vec), "rho_min": float(obs_vec.min()),
                    "rho_med": obs_med, "rho_max": float(obs_vec.max()),
                    "omni_null_med": float(np.median(surr_meds)),
                    "omni_null_p95": float(np.percentile(surr_meds, 95)),
                    "p_omnibus": p_omni,
                })

    df_cells = pd.concat(cell_rows, ignore_index=True)
    df_cells.to_csv(V8_OUT / "v8_allen638850_120cell_both_implementations.csv", index=False)

    df_omni = pd.DataFrame(omni_rows)
    # Count per-cell FDR passes & compute 5-net (within scheme) and 10-test (2 schemes x 5 nets) BH FDR
    fdr_counts = df_cells.groupby(["prediction_method", "scheme", "component"], sort=False)["q_refit"].agg(
        n_q_lt_005=lambda s: int((s < 0.05).sum()),
        q_cell_med="median",
    ).reset_index()
    df_omni = df_omni.merge(fdr_counts, on=["prediction_method", "scheme", "component"], how="left")
    df_omni["q_omnibus_5net"] = np.nan
    df_omni["q_omnibus_10test"] = np.nan
    for method in ("centered_oof", "mean_restored_oof"):
        m_idx = df_omni["prediction_method"] == method
        df_omni.loc[m_idx, "q_omnibus_10test"] = false_discovery_control(df_omni.loc[m_idx, "p_omnibus"].to_numpy(), method="bh")
        for sc in ("3D_unilateral_folded", "2D_bilateral_centroid"):
            s_idx = m_idx & (df_omni["scheme"] == sc)
            df_omni.loc[s_idx, "q_omnibus_5net"] = false_discovery_control(df_omni.loc[s_idx, "p_omnibus"].to_numpy(), method="bh")
    df_omni.to_csv(V8_OUT / "v8_allen638850_omnibus_spec_test.csv", index=False)
    print(df_omni.to_string(index=False), flush=True)


def run_1b_awake_ish_fixed43_vs_holdout() -> None:
    print("\n=== 1B: Awake 97-Gene ISH 43-Region Fixed-43 Reconstruction vs Spatial-Block Holdout ===", flush=True)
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

    dl_df = pd.read_csv(g.ISH_VOX_DIR / "allen_ish_200um_download_audit.csv")
    X_ish, qc_genes, _, _ = g.ish.build_ish_200um_cortical_matrix(dl_df, iso200)
    _, cortex_set = g.fig2_ho.ish.load_adult_ontology()
    hier = pd.read_csv(g.WB_HIER_CSV).set_index("region")
    reg_dfs = [pd.read_parquet(g.DIR_06 / f"02_pseudobulk/{a}_region.parquet").set_index("region")[qc_genes] for a in g.ish.PRIMARY_ANIMALS]
    merf_reg = pd.concat(reg_dfs).groupby(level=0).mean()
    regions43 = sorted(r for r in cortex_set.intersection(hier.index, merf_reg.index) if np.isfinite(hier.loc[r, "Whitesell_IC_comp_0_fraction"]))
    X_m_raw = merf_reg.loc[regions43].to_numpy(dtype=np.float64)

    ea = pd.read_csv(ROOT / "dmn_next_priority_analyses_outputs/P0_publication/16_falsifiable_boundary_tests/02_local_discrimination/endpoint_atlas.csv.gz")
    ea_ish = ea[ea["platform"] == "ISH"].reset_index(drop=True)
    vi_ish = pd.read_parquet(g.DIR_16 / "01_sharpness_columns/ish_voxel_fields.parquet")
    _, nn = cKDTree(ea_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(float)).query(vi_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(float))
    ish_area_43 = ea_ish["region"].to_numpy()[nn]
    ish_reg_idx = pd.Index(regions43).get_indexer(ish_area_43)
    X_i_raw = np.nan_to_num(np.vstack([np.nanmean(X_ish[ish_reg_idx == r], axis=0) for r in range(len(regions43))]))

    bins_all = pd.read_csv(g.REGION_BIN_CSV, usecols=["region", "x_mm", "y_mm", "z_mm"])
    bins_all = bins_all[bins_all.region.isin(regions43)].copy()
    bins_all["z_fold"] = np.abs(bins_all["z_mm"].to_numpy(float) - 5.70)
    reg_coords_3d = bins_all.groupby("region")[["x_mm", "y_mm", "z_fold"]].mean().loc[regions43].to_numpy(float)
    reg_codes = pd.Index(regions43).get_indexer(bins_all.region)
    reg_counts = np.bincount(reg_codes, minlength=len(regions43))
    loc100 = np.rint(bins_all[["x_mm", "y_mm", "z_mm"]].to_numpy() / 0.1).astype(int)
    bins100 = tuple(np.clip(loc100, 0, np.array(iso100.shape) - 1).T)
    alpha_ish = max(50.0, 2.5 * len(qc_genes))

    D_reg = cdist(reg_coords_3d, reg_coords_3d)
    blk_ids = np.array([f"{int(np.floor(c[0]/2.0))}_{int(np.floor(c[1]/2.0))}_{int(np.floor(c[2]/2.0))}" for c in reg_coords_3d])
    uniq_b = sorted(np.unique(blk_ids))

    rows = []
    for nk, cont, base_k in [("Awake_SomMot", sm_c, int(w_ic1.sum())), ("Awake_DMN", dm_c, int(w_ic0.sum()))]:
        mk = np.zeros_like(iso200)
        mk[both_iso200] = cont[both_iso200] >= float(np.sort(cont[both_iso200])[-base_k])
        mk = (mk | mk[:, :, ::-1]) & both_iso200
        m100 = np.repeat(np.repeat(np.repeat(mk, 2, axis=0), 2, axis=1), 2, axis=2) & iso100
        y_reg = g.ish.region_fraction_targets(m100, bins100, reg_codes, reg_counts)
        surr_reg = build_moran_surrogates(reg_coords_3d, y_reg, n_draws=2000, seed=500 + (1 if "SomMot" in nk else 0))
        Y_all = np.column_stack([y_reg, surr_reg])

        # (1) Fixed-43-region cross-platform in-sample reconstruction (exact match to v7 3B)
        sc_m_all = StandardScaler().fit(X_m_raw)
        X_m_all = np.nan_to_num(sc_m_all.transform(X_m_raw))
        W_all = np.linalg.solve(X_m_all.T @ X_m_all + alpha_ish * np.eye(X_m_all.shape[1]), X_m_all.T)
        P_in = X_i_raw @ W_all @ (Y_all - Y_all.mean(axis=0, keepdims=True))
        rho_in = float(spearmanr(y_reg, P_in[:, 0]).statistic)
        ref_in = fast_rank_corr_cols(P_in[:, 1:], surr_reg)
        rows.append({
            "network": nk, "evaluation_mode": "fixed_43_regions_cross_platform",
            "buffer_mm": np.nan, "prediction_method": "in_sample_refit",
            "n_blocks": 1, "rho": rho_in,
            "moran_med": float(np.median(ref_in)), "moran_p95": float(np.percentile(ref_in, 95)),
            "p_moran": float((1 + np.sum(ref_in >= rho_in)) / (len(ref_in) + 1)),
        })

        # (2) 18-block 2-mm 3D spatial-block holdout (0 mm and 1.0 mm buffers; fold-internal standardization)
        for buf_mm in [0.0, 1.0]:
            fold_ops = []
            for b in uniq_b:
                te = blk_ids == b
                d_to_te = D_reg[:, np.flatnonzero(te)].min(axis=1)
                tr = (~te) & (d_to_te > buf_mm)
                sc_m = StandardScaler().fit(X_m_raw[tr])
                sc_i = StandardScaler().fit(X_i_raw[tr])
                Xm_tr = np.nan_to_num(sc_m.transform(X_m_raw[tr]))
                Xi_te = np.nan_to_num(sc_i.transform(X_i_raw[te]))
                W_tr = np.linalg.solve(Xm_tr.T @ Xm_tr + alpha_ish * np.eye(Xm_tr.shape[1]), Xm_tr.T)
                fold_ops.append((tr, te, Xi_te @ W_tr))

            for method in ("mean_restored_oof", "centered_oof"):
                P_ho = np.zeros_like(Y_all)
                for tr, te, H_te in fold_ops:
                    mu_tr = Y_all[tr].mean(axis=0, keepdims=True)
                    p_te = H_te @ (Y_all[tr] - mu_tr)
                    if method == "mean_restored_oof":
                        p_te = p_te + mu_tr
                    P_ho[te] = p_te
                rho_ho = float(spearmanr(y_reg, P_ho[:, 0]).statistic)
                ref_ho = fast_rank_corr_cols(P_ho[:, 1:], surr_reg)
                rows.append({
                    "network": nk, "evaluation_mode": "spatial_block_holdout_2mm",
                    "buffer_mm": buf_mm, "prediction_method": method,
                    "n_blocks": len(uniq_b), "rho": rho_ho,
                    "moran_med": float(np.median(ref_ho)), "moran_p95": float(np.percentile(ref_ho, 95)),
                    "p_moran": float((1 + np.sum(ref_ho >= rho_ho)) / (len(ref_ho) + 1)),
                })

    df_aw = pd.DataFrame(rows)
    df_aw.to_csv(V8_OUT / "v8_awake_ish_fixed43_vs_spatial_holdout.csv", index=False)
    print(df_aw.to_string(index=False), flush=True)


def main() -> None:
    with threadpool_limits(limits=4):
        run_1a_allen638850_omnibus()
        run_1b_awake_ish_fixed43_vs_holdout()


if __name__ == "__main__":
    main()
