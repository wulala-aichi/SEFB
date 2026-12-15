"""P1 Methodological Sensitivity Control — ZOOM (Nie et al., Nature Methods 2026) Mouse & Fine-Boundary Suite:
  2A) Mouse Macroscopic Allen 638850 (n = 1) 3D Spatial-Block Holdout:
      ZOOM Stage-1 PLS (n_comp = 2, 3, 5; all 477 shared genes & DS > 0.10) vs v8/v9 Ridge
      under identical 2-mm 3D folded blocks, 4 buffers, mean_restored_oof, and 2,000 Moran surrogates.
  2B) Mouse Stage-2 Cellular Decoding (ZOOM GSS on Zhuang ABCA MERFISH 12 Cortical Cell Families):
      Computes 3-donor mouse Differential Stability (DS), extracts ZOOM VIP x DS top-K (30/50/100)
      positive genes for IC1 (SM) & IC0 (DMN), and runs 2,000 matched-expression gene-set permutations.
  2C) DECISIVE FINE-SCALE BOUNDARY STRESS TEST (Does ZOOM unlock gain beyond Spatial Geometry?):
      - Held-out within-area voxel AUC (Awake SM & DMN): ZOOM-PLS vs Spatial (PolyRBF) vs Spatial + ZOOM-PLS
      - Exact R3 Local Boundary Pairs (All 9 Mouse Tasks): fold-internal ZOOM-PLS2/3, ZOOM-VIP-50,
        and Joint (PolyRBF + ZOOM-VIP-50) vs PolyRBF alone (2-mm block sign-flip P & 9-task BH FDR q).
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _Path
_CODE_ROOT = _Path(__file__).resolve().parents[1]
for _d in (_CODE_ROOT / 'lib', _CODE_ROOT / 'scripts'):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
_PORTABLE_DATA_ROOT = _os.environ.get('ALLEN_DATA_ROOT', str(_CODE_ROOT))


import os
from pathlib import Path
import sys
import time

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import false_discovery_control, spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mouse_external_validation/analysis"))
sys.path.insert(0, str(ROOT / "v5_major_revision_analyses"))
sys.path.insert(0, str(ROOT / "v7_methodological_hardening"))
sys.path.insert(0, str(ROOT / "v8_final_submission_hardening"))
sys.path.insert(0, str(ROOT / "zoom_sensitivity_test"))

import run_ic1_ic0_amplitude_width_and_geometry_null as g  # noqa: E402
from run_allen638850_apples_to_apples import build_moran_surrogates, fast_rank_corr_cols  # noqa: E402
from run_awake_rabies_cross_validation import (  # noqa: E402
    build_round3_geometry_features,
    warp_rabies_3d_to_ccf_ap_dv_ml,
)
from v5_step2_strictly_nested_local_pairs import (  # noqa: E402
    block_bootstrap_and_signflip,
    make_folded_2mm_blocks,
)
from v7_step2_r3_depth_sdf_ish_fix_and_jitter_ceiling import (  # noqa: E402
    build_exact_r3_pairs,
    compute_3d_abs_sdf_mm,
)
from v8_step2_within_area_fixed_occ_and_r3_spatial_proxy import (  # noqa: E402
    build_highorder_spatial_proxy,
    pair_weighted_within_area_auc,
)
from run_zoom_p1_human_ahba_brainspan_jorstad import compute_pls_vip  # noqa: E402

EXT_AN = ROOT / "mouse_external_validation/analysis"
RAB_AN = ROOT / "mouse_external_validation/rabies_outputs/analysis"
REG_DIR = EXT_AN / "ccfv3_reg"
ZH_PSEUDO = ROOT / "dmn_next_priority_analyses_outputs/P0_publication/06_animal_resolved_validation/02_pseudobulk"
OUT = ROOT / "zoom_sensitivity_test"
OUT.mkdir(parents=True, exist_ok=True)


def compute_mouse_ds(z_dfs: list[pd.DataFrame], areas: list[str], genes: list[str]) -> pd.Series:
    """Mean pairwise Spearman correlation across the 3 Zhuang-ABCA donors over the 43 cortical areas."""
    pair_corrs = []
    for i in range(len(z_dfs)):
        for j in range(i + 1, len(z_dfs)):
            A = z_dfs[i].loc[areas, genes].to_numpy(dtype=np.float64)
            B = z_dfs[j].loc[areas, genes].to_numpy(dtype=np.float64)
            rA = np.apply_along_axis(lambda v: pd.Series(v).rank().to_numpy(), 0, A)
            rB = np.apply_along_axis(lambda v: pd.Series(v).rank().to_numpy(), 0, B)
            rA -= rA.mean(axis=0, keepdims=True)
            rB -= rB.mean(axis=0, keepdims=True)
            num = np.sum(rA * rB, axis=0)
            den = np.sqrt(np.sum(rA * rA, axis=0) * np.sum(rB * rB, axis=0))
            pair_corrs.append(np.where(den > 1e-12, num / np.maximum(den, 1e-12), np.nan))
    return pd.Series(np.nanmean(np.vstack(pair_corrs), axis=0), index=genes, name="DS")


def run_2a_and_2b_mouse_macro_and_cellular() -> None:
    print("=== 2A: Mouse Macroscopic Allen 638850 (n=1) 3D Holdout — ZOOM PLS vs Ridge ===", flush=True)
    meta = pd.read_parquet(EXT_AN / "allen638850_isocortex_bin200_meta.parquet").copy()
    expr = pd.read_parquet(EXT_AN / "allen638850_isocortex_bin200_expr.parquet")
    meta["z_fold"] = np.abs(meta["z_mm"].to_numpy(float) - 5.70)

    z_dfs = [pd.read_parquet(ZH_PSEUDO / f"Zhuang-ABCA-{k}_region.parquet").set_index("region") for k in (1, 2, 3)]
    shared = sorted(set(z_dfs[0].columns) & set(expr.columns))
    z_reg = pd.concat(z_dfs).groupby(level=0)[shared].mean()
    a_tmp = expr[shared].copy()
    a_tmp["area"] = meta["area"].to_numpy()
    a_reg = a_tmp.groupby("area", sort=True)[shared].mean()
    areas = sorted(set(z_reg.index) & set(a_reg.index))

    ds_ser = compute_mouse_ds(z_dfs, areas, shared)
    ds_mask = (ds_ser > 0.10).to_numpy()
    print(f"  Mouse 3-donor DS median = {ds_ser.median():.3f}; DS > 0.10 keeps {int(ds_mask.sum())}/{len(shared)} genes.", flush=True)

    Xz_raw = z_reg.loc[areas, shared].to_numpy(dtype=np.float64)
    Xa_raw = a_reg.loc[areas, shared].to_numpy(dtype=np.float64)
    coords_3d = meta.groupby("area")[["x_mm", "y_mm", "z_fold"]].mean().loc[areas].to_numpy(dtype=np.float64)
    D_area = cdist(coords_3d, coords_3d)
    blk_ids = np.array([f"{int(np.floor(c[0]/2.0))}_{int(np.floor(c[1]/2.0))}_{int(np.floor(c[2]/2.0))}" for c in coords_3d])
    uniq_b = sorted(np.unique(blk_ids))
    y_by_ic = {ic: meta.groupby("area")[f"in_ic{ic}"].mean().loc[areas].to_numpy(dtype=np.float64) for ic in [1, 2, 3, 4, 0]}
    surr_by_ic = {ic: build_moran_surrogates(coords_3d, y_by_ic[ic], n_draws=2000, seed=400 + ic) for ic in [1, 2, 3, 4, 0]}

    # Note: exact PLS2/3/5 linear prediction for 2001 response columns simultaneously via fast NIPALS per target?
    # Better: PLS1 on each column takes ~1ms -> 2001 cols x 17 folds x 4 bufs would be slow; use exact 200 Moran
    # refits (standard fast refit precision P_min = 0.005) for PLS2/3/5 omnibus across 4 buffers (12 specs)!
    N_NULL_PLS = 200
    rows_2a = []
    for mode_name, g_mask in [("ZOOM_PLS_All477", np.ones(len(shared), dtype=bool)), ("ZOOM_PLS_DSgt01", ds_mask)]:
        Xz_use = Xz_raw[:, g_mask]
        Xa_use = Xa_raw[:, g_mask]
        sub_rows = []
        for ic in [1, 2, 3, 4, 0]:
            y_occ = y_by_ic[ic]
            surr = surr_by_ic[ic][:, :N_NULL_PLS]
            Y_all = np.column_stack([y_occ, surr])
            obs_specs = []
            surr_specs = []
            for buf_mm in [0.0, 1.0, 1.5, 2.0]:
                # Precompute standardized fold matrices once per buffer
                fold_data = []
                for b in uniq_b:
                    te = blk_ids == b
                    d_to_te = D_area[:, np.flatnonzero(te)].min(axis=1)
                    tr = (~te) & (d_to_te > buf_mm)
                    sc_z = StandardScaler().fit(Xz_use[tr])
                    sc_a = StandardScaler().fit(Xa_use[tr])
                    fold_data.append((tr, te, sc_z.transform(Xz_use[tr]), sc_a.transform(Xa_use[te])))
                for n_comp in [2, 3, 5]:
                    P_all = np.zeros_like(Y_all)
                    for tr, te, Xtr, Xte in fold_data:
                        # Fit PLS independently for obs & each Moran surrogate (fast 1-y PLS!)
                        for col_i in range(Y_all.shape[1]):
                            ytr = Y_all[tr, col_i]
                            mu = float(ytr.mean())
                            pls = PLSRegression(n_components=min(n_comp, Xtr.shape[0] - 2), scale=False).fit(Xtr, ytr - mu)
                            P_all[te, col_i] = pls.predict(Xte).ravel() + mu
                    rho_obs = float(spearmanr(y_occ, P_all[:, 0]).statistic)
                    ref_rhos = fast_rank_corr_cols(P_all[:, 1:], surr)
                    obs_specs.append(rho_obs)
                    surr_specs.append(ref_rhos)
            obs_vec = np.array(obs_specs)
            surr_mat = np.vstack(surr_specs)
            obs_med = float(np.median(obs_vec))
            surr_meds = np.median(surr_mat, axis=0)
            p_omni = float((1 + np.sum(surr_meds >= obs_med)) / (len(surr_meds) + 1))
            sub_rows.append({
                "zoom_mode": mode_name, "n_genes": int(g_mask.sum()), "component": f"IC{ic}",
                "n_specs": len(obs_vec), "rho_min": float(obs_vec.min()), "rho_med": obs_med, "rho_max": float(obs_vec.max()),
                "omni_null_p95": float(np.percentile(surr_meds, 95)), "p_omnibus_200null": p_omni,
            })
        sdf = pd.DataFrame(sub_rows)
        sdf["q_omnibus_5net"] = false_discovery_control(sdf["p_omnibus_200null"].to_numpy(), method="bh")
        rows_2a.append(sdf)

    df_2a = pd.concat(rows_2a, ignore_index=True)
    df_2a.to_csv(OUT / "zoom_p1_mouse_638850_macro_pls_omnibus.csv", index=False)
    print(df_2a.to_string(index=False), flush=True)

    # 2B: Mouse Stage-2 Cellular Decoding (ZOOM GSS across Zhuang ABCA MERFISH 12 Cell Families)
    print("\n=== 2B: Mouse Stage-2 ZOOM Cellular GSS on Zhuang ABCA MERFISH (12 Cortical Cell Families) ===", flush=True)
    cf_all = pd.concat([pd.read_parquet(ZH_PSEUDO / f"Zhuang-ABCA-{k}_region_cell_family.parquet") for k in (1, 2, 3)], ignore_index=True)
    cf_cort = cf_all[cf_all["region"].isin(areas)].copy()
    gene_cols_cf = sorted(set(shared) & set(cf_cort.columns))
    cf_mat = cf_cort.groupby("cell_family")[gene_cols_cf].mean()
    # Keep all 12 cell families; z-score each gene across the 12 cell families for specificity (ZOOM GSS!)
    X_cf = np.log2(1.0 + np.maximum(cf_mat.to_numpy(dtype=np.float64), 0.0))
    sd_cf = X_cf.std(axis=0)
    ok_cf = sd_cf > 1e-6
    cf_genes = np.array(gene_cols_cf)[ok_cf]
    cf_z = (X_cf[:, ok_cf] - X_cf[:, ok_cf].mean(axis=0, keepdims=True)) / sd_cf[None, ok_cf]
    g_mean_cf = X_cf[:, ok_cf].mean(axis=0)
    bins_cf = pd.qcut(g_mean_cf, q=8, labels=False, duplicates="drop")
    bin_map_cf = {b: np.flatnonzero(bins_cf == b) for b in np.unique(bins_cf)}
    fams = list(cf_mat.index)

    # Fit full 43-area ZOOM PLS2 (DS > 0.10) on Zhuang-ABCA for IC1 (SM) & IC0 (DMN)
    Xz_std = StandardScaler().fit_transform(z_reg.loc[areas, cf_genes].to_numpy(dtype=np.float64))
    ds_cf = ds_ser.loc[cf_genes].to_numpy()
    rng_m = np.random.default_rng(20261211)
    N_PERM = 2000
    gss_m_rows = []
    for ic, ic_lbl in [(1, "Mouse_IC1_SomMot"), (0, "Mouse_IC0_DMN")]:
        y_ic = y_by_ic[ic]
        pls = PLSRegression(n_components=2, scale=False).fit(Xz_std, y_ic - y_ic.mean())
        vip = compute_pls_vip(pls)
        rc = pls.coef_.ravel()
        gdf = pd.DataFrame({
            "gene": cf_genes, "VIP": vip, "RC": rc, "DS": ds_cf,
            "VIP_x_DS": vip * np.maximum(ds_cf, 0.0),
            "direction": np.where(rc >= 0, "positive", "negative"),
        })
        for direction in ("positive", "negative"):
            sub_d = gdf[gdf["direction"] == direction].sort_values("VIP_x_DS", ascending=False)
            for K in (30, 50, 100):
                top = sub_d.head(K)
                g_idx = pd.Index(cf_genes).get_indexer(top["gene"].to_numpy())
                w = top["VIP"].to_numpy(dtype=np.float64)
                w = w / w.sum()
                obs_gss = cf_z[:, g_idx] @ w
                t_bins = bins_cf[g_idx]
                null_gss = np.zeros((len(fams), N_PERM), dtype=np.float64)
                for pi in range(N_PERM):
                    r_idx = np.array([rng_m.choice(bin_map_cf[b]) for b in t_bins])
                    null_gss[:, pi] = cf_z[:, r_idx] @ w
                p_one = (1.0 + np.sum(null_gss >= obs_gss[:, None] - 1e-12, axis=1)) / (N_PERM + 1.0)
                q_bh = false_discovery_control(p_one, method="bh")
                z_emp = (obs_gss - null_gss.mean(axis=1)) / np.maximum(null_gss.std(axis=1), 1e-9)
                for fi, fm in enumerate(fams):
                    gss_m_rows.append({
                        "target": ic_lbl, "direction": direction, "gene_size_K": K,
                        "cell_family": fm, "zoom_gss_score": float(obs_gss[fi]),
                        "zoom_gss_z": float(z_emp[fi]), "p_perm_one": float(p_one[fi]), "q_bh_12fam": float(q_bh[fi]),
                    })

    df_gss_m = pd.DataFrame(gss_m_rows)
    df_gss_m.to_csv(OUT / "zoom_p1_mouse_merfish12_gss_enrichment.csv", index=False)
    for lbl in ("Mouse_IC1_SomMot", "Mouse_IC0_DMN"):
        sub = df_gss_m[(df_gss_m["target"] == lbl) & (df_gss_m["direction"] == "positive") & (df_gss_m["gene_size_K"] == 50)].sort_values("zoom_gss_z", ascending=False).head(5)
        print(f"\n[{lbl} | K=50 positive]")
        print(sub[["cell_family", "zoom_gss_score", "zoom_gss_z", "p_perm_one", "q_bh_12fam"]].to_string(index=False), flush=True)


def run_2c_fine_scale_boundary_stress_test() -> None:
    print("\n=== 2C: DECISIVE FINE-SCALE BOUNDARY STRESS TEST — ZOOM PLS & VIP-50 vs PolyRBF ===", flush=True)
    # Part 1: Awake Held-Out Within-Area Voxel AUC (97 ISH genes: ZOOM-PLS vs Spatial vs Spatial + ZOOM-PLS)
    ccf = g.ish.load_ccf_and_whitesell_200um()
    iso200 = ccf["iso200"]
    both_iso200 = iso200 & iso200[:, :, ::-1]
    w_ic1 = ccf["masks_200"]["comp_1"] & both_iso200
    w_ic0 = ccf["masks_200"]["comp_0"] & both_iso200
    ijk_lookup = np.load(REG_DIR / "rabies_ijk_for_ccfv3_200um.npy")
    dr_files = sorted((RAB_AN / "analysis_datasink/dual_regression_nii").rglob("*.nii.gz"))
    dr_mean = np.mean([nib.load(str(p)).get_fdata(dtype=np.float32) for p in dr_files], axis=0)
    sm_c = warp_rabies_3d_to_ccf_ap_dv_ml(dr_mean[:, :, :, 12], ijk_lookup, smooth_sigma=1.35); sm_c = 0.5 * (sm_c + sm_c[:, :, ::-1])
    dm_c = warp_rabies_3d_to_ccf_ap_dv_ml(dr_mean[:, :, :, 19], ijk_lookup, smooth_sigma=1.35); dm_c = 0.5 * (dm_c + dm_c[:, :, ::-1])

    dl_df = pd.read_csv(g.ISH_VOX_DIR / "allen_ish_200um_download_audit.csv")
    X_ish, qc_genes, vox_coords, _ = g.ish.build_ish_200um_cortical_matrix(dl_df, iso200)
    X_ish = np.nan_to_num(X_ish)
    ap_i, dv_i, ml_i = vox_coords[:, 0], vox_coords[:, 1], vox_coords[:, 2]

    _, cortex_set = g.fig2_ho.ish.load_adult_ontology()
    hier = pd.read_csv(g.WB_HIER_CSV).set_index("region")
    reg_dfs = [pd.read_parquet(g.DIR_06 / f"02_pseudobulk/{a}_region.parquet").set_index("region")[qc_genes] for a in g.ish.PRIMARY_ANIMALS]
    merf_reg = pd.concat(reg_dfs).groupby(level=0).mean()
    regions43 = sorted(r for r in cortex_set.intersection(hier.index, merf_reg.index) if np.isfinite(hier.loc[r, "Whitesell_IC_comp_0_fraction"]))

    ea = pd.read_csv(ROOT / "dmn_next_priority_analyses_outputs/P0_publication/16_falsifiable_boundary_tests/02_local_discrimination/endpoint_atlas.csv.gz")
    ea_ish = ea[ea["platform"] == "ISH"].reset_index(drop=True)
    vi_ish = pd.read_parquet(g.DIR_16 / "01_sharpness_columns/ish_voxel_fields.parquet")
    xyz_ish = vi_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    _, nn = cKDTree(ea_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(float)).query(xyz_ish)
    ish_area_43 = ea_ish["region"].to_numpy()[nn]
    ish_depth = ea_ish["depth"].to_numpy(float)[nn]
    ish_reg_idx = pd.Index(regions43).get_indexer(ish_area_43)
    X_sp = build_highorder_spatial_proxy(xyz_ish, ish_depth, seed=88)

    wa_rows = []
    for nk, cont, base_k in [("Awake_SomMot", sm_c, int(w_ic1.sum())), ("Awake_DMN", dm_c, int(w_ic0.sum()))]:
        mk = np.zeros_like(iso200)
        mk[both_iso200] = cont[both_iso200] >= float(np.sort(cont[both_iso200])[-base_k])
        mk = (mk | mk[:, :, ::-1]) & both_iso200
        y_obs = mk[ap_i, dv_i, ml_i].astype(int)

        s_pls = np.zeros(len(y_obs))
        s_sp = np.zeros(len(y_obs))
        s_sp_plus_pls = np.zeros(len(y_obs))
        for r in range(len(regions43)):
            te = ish_reg_idx == r
            if not np.any(te):
                continue
            tr = ~te
            sc_e = StandardScaler().fit(X_ish[tr])
            Xe_tr, Xe_te = sc_e.transform(X_ish[tr]), sc_e.transform(X_ish[te])
            sc_s = StandardScaler().fit(X_sp[tr])
            Xs_tr, Xs_te = sc_s.transform(X_sp[tr]), sc_s.transform(X_sp[te])
            ytr = y_obs[tr].astype(float)
            mu = float(ytr.mean())

            # ZOOM PLS3 on 97 ISH genes
            pls = PLSRegression(n_components=3, scale=False).fit(Xe_tr, ytr - mu)
            s_pls[te] = pls.predict(Xe_te).ravel()
            # Spatial PolyRBF
            ms = Ridge(alpha=20.0).fit(Xs_tr, ytr - mu)
            s_sp[te] = ms.predict(Xs_te)
            # Joint: Spatial PolyRBF + 3 ZOOM-PLS latent scores
            T_tr = pls.transform(Xe_tr)
            T_te = pls.transform(Xe_te)
            sc_t = StandardScaler().fit(T_tr)
            Xj_tr = np.hstack([Xs_tr, sc_t.transform(T_tr)])
            Xj_te = np.hstack([Xs_te, sc_t.transform(T_te)])
            mj = Ridge(alpha=20.0).fit(Xj_tr, ytr - mu)
            s_sp_plus_pls[te] = mj.predict(Xj_te)

        wa_pls, _, n_p = pair_weighted_within_area_auc(y_obs, s_pls, ish_reg_idx, len(regions43))
        wa_sp, _, _ = pair_weighted_within_area_auc(y_obs, s_sp, ish_reg_idx, len(regions43))
        wa_jt, _, _ = pair_weighted_within_area_auc(y_obs, s_sp_plus_pls, ish_reg_idx, len(regions43))
        wa_rows.append({
            "network": nk, "n_partial_areas": n_p,
            "wa_auc_zoom_pls3_only": wa_pls, "wa_auc_spatial_polyrbf": wa_sp,
            "wa_auc_spatial_plus_zoom_pls3": wa_jt, "delta_spatial_plus_zoom_pls3": wa_jt - wa_sp,
        })
    df_wa_z = pd.DataFrame(wa_rows)
    df_wa_z.to_csv(OUT / "zoom_p1_awake_within_area_pls_vs_spatial.csv", index=False)
    print("\n--- 2C-1: Awake Within-Area LOAO AUC (ZOOM PLS3 vs Spatial PolyRBF vs Joint) ---", flush=True)
    print(df_wa_z.to_string(index=False), flush=True)

    # Part 2: Exact R3 Local Boundary Pairs (ALL 9 Mouse Tasks: Fold-Internal ZOOM-PLS3 & ZOOM-VIP-50 vs PolyRBF!)
    ea_tree = cKDTree(ea_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(float))
    meta638 = pd.read_parquet(EXT_AN / "allen638850_isocortex_bin200_meta.parquet")
    expr638 = pd.read_parquet(EXT_AN / "allen638850_isocortex_bin200_expr.parquet")
    X638 = expr638.to_numpy(dtype=np.float64)
    xyz638 = meta638[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    d_ea, nn_ea = ea_tree.query(xyz638)
    depth638 = np.where(d_ea <= 0.35, ea_ish["depth"].to_numpy(float)[nn_ea], np.nan)
    areas638, layers638, hemis638 = meta638["area"].to_numpy(), meta638["layer"].to_numpy(), meta638["hemi"].to_numpy()
    a638_ijk = tuple(np.clip(np.floor(xyz638 / 0.20).astype(int), 0, np.array(iso200.shape) - 1).T)

    w_masks = {f"IC{ic}": (ccf["masks_200"][f"comp_{ic}"] & both_iso200) for ic in [1, 2, 3, 4, 0]}
    awake_masks = {}
    for nk, cont, base_k in [("Awake_SomMot", sm_c, int(w_ic1.sum())), ("Awake_DMN", dm_c, int(w_ic0.sum()))]:
        mk = np.zeros_like(iso200)
        mk[both_iso200] = cont[both_iso200] >= float(np.sort(cont[both_iso200])[-base_k])
        awake_masks[nk] = (mk | mk[:, :, ::-1]) & both_iso200

    d_ish, nn_ish = ea_tree.query(xyz_ish)
    keep_ish = d_ish <= 0.15
    X_ish_ok = np.nan_to_num(X_ish[keep_ish])
    xyz_ish_ok = xyz_ish[keep_ish]
    areas_ish_ok = ea_ish["region"].to_numpy()[nn_ish[keep_ish]]
    layers_ish_ok = ea_ish["layer"].to_numpy()[nn_ish[keep_ish]]
    depths_ish_ok = ea_ish["depth"].to_numpy(float)[nn_ish[keep_ish]]
    hemis_ish_ok = ea_ish["hemi"].to_numpy()[nn_ish[keep_ish]]
    ish_ijk = (ap_i[keep_ish], dv_i[keep_ish], ml_i[keep_ish])

    def eval_r3_zoom_task(xyz, areas, layers, hemis, depths, abs_sdf, X_expr, y_bin, alpha_mol, seed_base, label):
        t0 = time.time()
        p_fold, G_base = build_round3_geometry_features(xyz)
        G_feat = np.column_stack([G_base, np.nan_to_num(depths, nan=0.5)])
        G_proxyA = build_highorder_spatial_proxy(xyz, depths, seed=seed_base + 500)
        pair_df = build_exact_r3_pairs(xyz, areas, layers, hemis, depths, abs_sdf, y_bin)
        p_in, p_out = pair_df["in_idx"].to_numpy(), pair_df["out_idx"].to_numpy()
        n_pairs = len(pair_df)

        uniq_areas = sorted(pd.unique(areas))
        area_ap = {a: float(xyz[areas == a, 0].mean()) for a in uniq_areas}
        ap_sorted = sorted(uniq_areas, key=lambda a: area_ap[a])
        area_to_gfold = {a: (i * 5) // len(ap_sorted) for i, a in enumerate(ap_sorted)}
        gfolds = np.array([area_to_gfold[a] for a in areas], dtype=int)

        p_sp = G_proxyA.shape[1]
        k_vip = min(50, X_expr.shape[1])
        pen_joint_vip = np.diag(np.concatenate([np.full(p_sp, 20.0), np.full(k_vip, alpha_mol * (k_vip / X_expr.shape[1]))]))

        sr_pa = np.zeros(n_pairs)
        sr_pls3 = np.zeros(n_pairs)
        sr_vip50 = np.zeros(n_pairs)
        sr_joint_vip50 = np.zeros(n_pairs)

        for area_name, sub_p in pair_df.groupby("area", sort=True):
            rows_k = sub_p.index.to_numpy()
            te_vtx = np.unique(np.concatenate([p_in[rows_k], p_out[rows_k]]))
            outer_tr = (areas != area_name) & (cKDTree(p_fold[te_vtx]).query(p_fold)[0] > 0.40)

            sc_g = StandardScaler().fit(G_feat[outer_tr])
            Gtr, ytr = sc_g.transform(G_feat[outer_tr]), y_bin[outer_tr].astype(float)
            pf_tr, gf_tr = p_fold[outer_tr], gfolds[outer_tr]
            oof = np.zeros(len(ytr))
            for gf in range(5):
                vm = gf_tr == gf
                if not np.any(vm):
                    continue
                fm = (~vm) & (cKDTree(pf_tr[vm]).query(pf_tr)[0] > 0.40)
                if fm.sum() < 20:
                    fm = ~vm
                oof[vm] = ytr[vm] - Ridge(alpha=5.0).fit(Gtr[fm], ytr[fm]).predict(Gtr[vm])

            # PolyRBF
            sc_pa = StandardScaler().fit(G_proxyA[outer_tr])
            Xs_tr = sc_pa.transform(G_proxyA[outer_tr])
            dXs = sc_pa.transform(G_proxyA[p_in[rows_k]]) - sc_pa.transform(G_proxyA[p_out[rows_k]])
            w_s = np.linalg.solve(Xs_tr.T @ Xs_tr + 20.0 * np.eye(p_sp), Xs_tr.T @ oof)
            sr_pa[rows_k] = dXs @ w_s

            # Fold-internal ZOOM Stage-1 PLS3 + VIP top-50 (zero leakage!)
            sc_x = StandardScaler().fit(X_expr[outer_tr])
            Xe_tr = sc_x.transform(X_expr[outer_tr])
            dXe = sc_x.transform(X_expr[p_in[rows_k]]) - sc_x.transform(X_expr[p_out[rows_k]])
            pls_m = PLSRegression(n_components=3, scale=False).fit(Xe_tr, oof)
            sr_pls3[rows_k] = (dXe @ pls_m.coef_.ravel())

            # Select top-50 VIP genes strictly inside training fold!
            vip_tr = compute_pls_vip(pls_m)
            top_idx = np.argsort(vip_tr)[-k_vip:]
            Xe_v = Xe_tr[:, top_idx]
            dXe_v = dXe[:, top_idx]
            a_v = alpha_mol * (k_vip / X_expr.shape[1])
            w_v = np.linalg.solve(Xe_v.T @ Xe_v + a_v * np.eye(k_vip), Xe_v.T @ oof)
            sr_vip50[rows_k] = dXe_v @ w_v

            # Joint [PolyRBF, ZOOM-VIP-50]
            Xj_tr = np.hstack([Xs_tr, Xe_v])
            dXj = np.hstack([dXs, dXe_v])
            w_j = np.linalg.solve(Xj_tr.T @ Xj_tr + pen_joint_vip, Xj_tr.T @ oof)
            sr_joint_vip50[rows_k] = dXj @ w_j

        pa_ok = (sr_pa > 0).astype(float) + 0.5 * (sr_pa == 0).astype(float)
        pls_ok = (sr_pls3 > 0).astype(float) + 0.5 * (sr_pls3 == 0).astype(float)
        vip_ok = (sr_vip50 > 0).astype(float) + 0.5 * (sr_vip50 == 0).astype(float)
        jt_ok = (sr_joint_vip50 > 0).astype(float) + 0.5 * (sr_joint_vip50 == 0).astype(float)

        p_blks = make_folded_2mm_blocks(0.5 * (xyz[p_in] + xyz[p_out]))
        d_jt, d_lo, d_hi, p_jt = block_bootstrap_and_signflip(jt_ok - pa_ok, p_blks, null_center=0.0, seed=seed_base + 91)
        print(
            f"  [R3 ZOOM | {label}] n={n_pairs} | ZOOM-PLS3={pls_ok.mean()*100:.1f}% | ZOOM-VIP50={vip_ok.mean()*100:.1f}% | "
            f"PolyRBF={pa_ok.mean()*100:.1f}% -> Joint(+VIP50)={jt_ok.mean()*100:.1f}% "
            f"(delta={d_jt*100:+.2f}pp, P={p_jt:.4f}) ({time.time()-t0:.1f}s)",
            flush=True,
        )
        return {
            "task": label, "n_pairs": n_pairs,
            "zoom_pls3_resid_acc": float(pls_ok.mean()),
            "zoom_vip50_resid_acc": float(vip_ok.mean()),
            "polyrbf_resid_acc": float(pa_ok.mean()),
            "joint_polyrbf_plus_zoom_vip50_acc": float(jt_ok.mean()),
            "delta_joint_vip50_minus_polyrbf_pp": float(d_jt * 100.0),
            "delta_ci_lo_pp": float(d_lo * 100.0), "delta_ci_hi_pp": float(d_hi * 100.0),
            "p_joint_vip50_vs_polyrbf": float(p_jt),
        }

    r3_rows = []
    for i_ic, ic_name in enumerate(["IC1", "IC2", "IC3", "IC4", "IC0"]):
        m3d = w_masks[ic_name]
        sdf_3d = compute_3d_abs_sdf_mm(m3d, iso200)
        r3_rows.append(eval_r3_zoom_task(
            xyz638, areas638, layers638, hemis638, depth638, sdf_3d[a638_ijk],
            X638, m3d[a638_ijk].astype(int), 500.0, 9500 + i_ic * 50, f"638850_{ic_name}"
        ))
    for i_aw, nk in enumerate(["Awake_SomMot", "Awake_DMN"]):
        m3d = awake_masks[nk]
        sdf_3d = compute_3d_abs_sdf_mm(m3d, iso200)
        r3_rows.append(eval_r3_zoom_task(
            xyz638, areas638, layers638, hemis638, depth638, sdf_3d[a638_ijk],
            X638, m3d[a638_ijk].astype(int), 500.0, 9800 + i_aw * 50, f"638850_{nk}"
        ))
        r3_rows.append(eval_r3_zoom_task(
            xyz_ish_ok, areas_ish_ok, layers_ish_ok, hemis_ish_ok, depths_ish_ok, sdf_3d[ish_ijk],
            X_ish_ok, m3d[ish_ijk].astype(int), 250.0, 9900 + i_aw * 50, f"ISH_{nk}_43area"
        ))

    df_r3z = pd.DataFrame(r3_rows)
    df_r3z["q_joint_vip50_vs_polyrbf"] = false_discovery_control(df_r3z["p_joint_vip50_vs_polyrbf"].to_numpy(), method="bh")
    df_r3z.to_csv(OUT / "zoom_p1_r3_9tasks_pls_vip50_vs_polyrbf.csv", index=False)
    print("\n--- 2C-2: Summary of All 9 R3 Tasks (ZOOM VIP-50 + PolyRBF vs PolyRBF) ---", flush=True)
    print(df_r3z[["task", "zoom_pls3_resid_acc", "zoom_vip50_resid_acc", "polyrbf_resid_acc", "joint_polyrbf_plus_zoom_vip50_acc", "delta_joint_vip50_minus_polyrbf_pp", "p_joint_vip50_vs_polyrbf", "q_joint_vip50_vs_polyrbf"]].to_string(index=False), flush=True)


def main() -> None:
    with threadpool_limits(limits=4):
        run_2a_and_2b_mouse_macro_and_cellular()
        run_2c_fine_scale_boundary_stress_test()


if __name__ == "__main__":
    main()
