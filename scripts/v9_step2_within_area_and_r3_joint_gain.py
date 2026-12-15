"""v9 Submission Finalization — Step 2:
  2A) Awake Within-Area Leave-One-Area-Out Voxel AUC:
      Direct side-by-side comparison on identical held-out areas & labels:
        - 97-gene expression only
        - Spatial coordinates + depth + nonlinear spatial basis (PolyRBF) only
        - Spatial basis + 97-gene expression joint model (and exact Joint - Spatial delta)
  2B) Exact R3 Local Pairs (All 9 Tasks):
      Direct incremental comparison of:
        - PolyRBF (higher-order spatial basis) vs
        - Joint PolyRBF + Real Gene Expression (block-regularized Ridge on OOF residuals)
      with 2-mm spatial-block bootstrap/sign-flip P and 9-task BH-FDR q!
  2C) Spatial Smoothness Diagnostic & Exact Injection-Simulation Binomial CIs:
      - Empirical adjacent-neighbor (~0.2 mm) spatial correlation of real genes vs SmoothRand fields
      - Exact k/20 detection counts, Clopper-Pearson 95% CIs, actual inside node prevalence, and
        prevalence-corrected per-gene variance explained for the Supplementary injection table.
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
from scipy.stats import binomtest, false_discovery_control, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score as roc_auc_binary
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dmn_boundary_scientific_review"))
sys.path.insert(0, str(ROOT / "mouse_external_validation/analysis"))
sys.path.insert(0, str(ROOT / "v5_major_revision_analyses"))
sys.path.insert(0, str(ROOT / "v7_methodological_hardening"))
sys.path.insert(0, str(ROOT / "v8_final_submission_hardening"))

import run_ic1_ic0_amplitude_width_and_geometry_null as g  # noqa: E402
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
    make_smooth_random_spatial_fields,
    pair_weighted_within_area_auc,
)

EXT_AN = ROOT / "mouse_external_validation/analysis"
RAB_AN = ROOT / "mouse_external_validation/rabies_outputs/analysis"
REG_DIR = EXT_AN / "ccfv3_reg"
V8_OUT = ROOT / "v8_final_submission_hardening"
V9_OUT = ROOT / "v9_submission_finalization"
V9_OUT.mkdir(parents=True, exist_ok=True)


def run_2a_within_area_spatial_vs_joint() -> None:
    print("=== 2A: Awake Within-Area Leave-One-Area-Out Voxel AUC (Expr vs Spatial vs Spatial+Expr) ===", flush=True)
    ccf = g.ish.load_ccf_and_whitesell_200um()
    iso200 = ccf["iso200"]
    both_iso200 = iso200 & iso200[:, :, ::-1]
    w_ic1 = ccf["masks_200"]["comp_1"] & both_iso200
    w_ic0 = ccf["masks_200"]["comp_0"] & both_iso200

    ijk_lookup = np.load(REG_DIR / "rabies_ijk_for_ccfv3_200um.npy")
    dr_files = sorted((RAB_AN / "analysis_datasink/dual_regression_nii").rglob("*.nii.gz"))
    dr_mean = np.mean([nib.load(str(p)).get_fdata(dtype=np.float32) for p in dr_files], axis=0)
    sm_c = warp_rabies_3d_to_ccf_ap_dv_ml(dr_mean[:, :, :, 12], ijk_lookup, smooth_sigma=1.35)
    sm_c = 0.5 * (sm_c + sm_c[:, :, ::-1])
    dm_c = warp_rabies_3d_to_ccf_ap_dv_ml(dr_mean[:, :, :, 19], ijk_lookup, smooth_sigma=1.35)
    dm_c = 0.5 * (dm_c + dm_c[:, :, ::-1])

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

    # Spatial feature matrix: folded coords + depth + cubic poly + multi-scale 3D RBFs (exact v8 proxyA!)
    X_sp = build_highorder_spatial_proxy(xyz_ish, ish_depth, seed=88)
    p_sp = X_sp.shape[1]
    p_ex = X_ish.shape[1]
    alpha_sp = 20.0
    alpha_ex = 2000.0
    pen_joint = np.diag(np.concatenate([np.full(p_sp, alpha_sp), np.full(p_ex, alpha_ex)]))

    # Precompute LOO-area Ridge linear operators for Expr, Spatial, and Joint!
    ops_expr, ops_sp, ops_joint = {}, {}, {}
    for r in range(len(regions43)):
        te = ish_reg_idx == r
        if not np.any(te):
            continue
        tr = ~te
        sc_e = StandardScaler().fit(X_ish[tr])
        Xe_tr, Xe_te = sc_e.transform(X_ish[tr]), sc_e.transform(X_ish[te])
        ops_expr[r] = (tr, te, Xe_te @ np.linalg.inv(Xe_tr.T @ Xe_tr + alpha_ex * np.eye(p_ex)), Xe_tr)

        sc_s = StandardScaler().fit(X_sp[tr])
        Xs_tr, Xs_te = sc_s.transform(X_sp[tr]), sc_s.transform(X_sp[te])
        ops_sp[r] = (tr, te, Xs_te @ np.linalg.inv(Xs_tr.T @ Xs_tr + alpha_sp * np.eye(p_sp)), Xs_tr)

        Xj_tr = np.hstack([Xs_tr, Xe_tr])
        Xj_te = np.hstack([Xs_te, Xe_te])
        ops_joint[r] = (tr, te, Xj_te @ np.linalg.inv(Xj_tr.T @ Xj_tr + pen_joint), Xj_tr)

    def predict_loo(ops_dict: dict, y_vec: np.ndarray) -> np.ndarray:
        s_out = np.zeros(len(y_vec), dtype=np.float64)
        for tr, te, Xte_Ainv, Xtr in ops_dict.values():
            ytr = y_vec[tr] - y_vec[tr].mean()
            s_out[te] = Xte_Ainv @ (Xtr.T @ ytr)
        return s_out

    rows = []
    area_rows = []
    for nk, cont, base_k in [("Awake_SomMot", sm_c, int(w_ic1.sum())), ("Awake_DMN", dm_c, int(w_ic0.sum()))]:
        mk = np.zeros_like(iso200)
        mk[both_iso200] = cont[both_iso200] >= float(np.sort(cont[both_iso200])[-base_k])
        mk = (mk | mk[:, :, ::-1]) & both_iso200
        y_obs = mk[ap_i, dv_i, ml_i].astype(int)

        s_ex = predict_loo(ops_expr, y_obs.astype(float))
        s_sp = predict_loo(ops_sp, y_obs.astype(float))
        s_jt = predict_loo(ops_joint, y_obs.astype(float))

        wa_ex, mac_ex, n_part = pair_weighted_within_area_auc(y_obs, s_ex, ish_reg_idx, len(regions43))
        wa_sp, mac_sp, _ = pair_weighted_within_area_auc(y_obs, s_sp, ish_reg_idx, len(regions43))
        wa_jt, mac_jt, _ = pair_weighted_within_area_auc(y_obs, s_jt, ish_reg_idx, len(regions43))

        # Per-area paired AUC comparison across all partial areas
        diffs_a = []
        for r in range(len(regions43)):
            m = ish_reg_idx == r
            yr = y_obs[m]
            n1 = int(yr.sum())
            n0 = len(yr) - n1
            if n1 == 0 or n0 == 0:
                continue
            a_ex = roc_auc_binary(yr, s_ex[m])
            a_sp = roc_auc_binary(yr, s_sp[m])
            a_jt = roc_auc_binary(yr, s_jt[m])
            diffs_a.append(a_jt - a_sp)
            area_rows.append({
                "network": nk, "region": regions43[r], "n_in": n1, "n_out": n0,
                "auc_expr": a_ex, "auc_spatial": a_sp, "auc_joint": a_jt,
                "delta_joint_minus_spatial": a_jt - a_sp,
            })
        p_wilc = float(wilcoxon(diffs_a).pvalue) if len(diffs_a) >= 5 else np.nan

        rows.append({
            "network": nk, "n_partial_areas": n_part,
            "wa_auc_expr_only": wa_ex, "wa_auc_spatial_only": wa_sp, "wa_auc_spatial_plus_expr": wa_jt,
            "delta_wa_auc_joint_minus_spatial": wa_jt - wa_sp,
            "macro_auc_expr_only": mac_ex, "macro_auc_spatial_only": mac_sp, "macro_auc_spatial_plus_expr": mac_jt,
            "area_med_delta_joint_minus_spatial": float(np.median(diffs_a)),
            "n_areas_joint_gt_spatial": int(np.sum(np.array(diffs_a) > 0)),
            "p_wilcoxon_areas_two": p_wilc,
        })

    df_wa = pd.DataFrame(rows)
    df_wa.to_csv(V9_OUT / "v9_awake_within_area_spatial_vs_joint_auc.csv", index=False)
    pd.DataFrame(area_rows).to_csv(V9_OUT / "v9_awake_within_area_per_area_auc.csv", index=False)
    print(df_wa.to_string(index=False), flush=True)


def eval_r3_joint_spatial_plus_expr(
    xyz: np.ndarray,
    areas: np.ndarray,
    layers: np.ndarray,
    hemis: np.ndarray,
    depths: np.ndarray,
    abs_sdf: np.ndarray,
    X_expr: np.ndarray,
    y_bin: np.ndarray,
    alpha_mol: float,
    seed_base: int,
    label: str,
) -> dict:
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
    p_ex = X_expr.shape[1]
    alpha_sp = 20.0
    pen_joint = np.diag(np.concatenate([np.full(p_sp, alpha_sp), np.full(p_ex, alpha_mol)]))

    sg_diff = np.zeros(n_pairs)
    sr_real = np.zeros(n_pairs)
    sr_pa = np.zeros(n_pairs)
    sr_joint = np.zeros(n_pairs)

    for area_name, sub_p in pair_df.groupby("area", sort=True):
        rows_k = sub_p.index.to_numpy()
        te_vtx = np.unique(np.concatenate([p_in[rows_k], p_out[rows_k]]))
        outer_tr = (areas != area_name) & (cKDTree(p_fold[te_vtx]).query(p_fold)[0] > 0.40)

        sc_g = StandardScaler().fit(G_feat[outer_tr])
        Gtr, ytr = sc_g.transform(G_feat[outer_tr]), y_bin[outer_tr].astype(float)
        pf_tr, gf_tr = p_fold[outer_tr], gfolds[outer_tr]
        mg = Ridge(alpha=5.0).fit(Gtr, ytr)
        oof = np.zeros(len(ytr))
        for gf in range(5):
            vm = gf_tr == gf
            if not np.any(vm):
                continue
            fm = (~vm) & (cKDTree(pf_tr[vm]).query(pf_tr)[0] > 0.40)
            if fm.sum() < 20:
                fm = ~vm
            oof[vm] = ytr[vm] - Ridge(alpha=5.0).fit(Gtr[fm], ytr[fm]).predict(Gtr[vm])
        sg_diff[rows_k] = mg.predict(sc_g.transform(G_feat[p_in[rows_k]])) - mg.predict(sc_g.transform(G_feat[p_out[rows_k]]))

        sc_x = StandardScaler().fit(X_expr[outer_tr])
        Xe_tr = sc_x.transform(X_expr[outer_tr])
        dXe = sc_x.transform(X_expr[p_in[rows_k]]) - sc_x.transform(X_expr[p_out[rows_k]])
        w_e = np.linalg.solve(Xe_tr.T @ Xe_tr + alpha_mol * np.eye(p_ex), Xe_tr.T @ oof)
        sr_real[rows_k] = dXe @ w_e

        sc_pa = StandardScaler().fit(G_proxyA[outer_tr])
        Xs_tr = sc_pa.transform(G_proxyA[outer_tr])
        dXs = sc_pa.transform(G_proxyA[p_in[rows_k]]) - sc_pa.transform(G_proxyA[p_out[rows_k]])
        w_s = np.linalg.solve(Xs_tr.T @ Xs_tr + alpha_sp * np.eye(p_sp), Xs_tr.T @ oof)
        sr_pa[rows_k] = dXs @ w_s

        # Joint block-regularized Ridge: [PolyRBF, Real Expression] on OOF residuals
        Xj_tr = np.hstack([Xs_tr, Xe_tr])
        dXj = np.hstack([dXs, dXe])
        w_j = np.linalg.solve(Xj_tr.T @ Xj_tr + pen_joint, Xj_tr.T @ oof)
        sr_joint[rows_k] = dXj @ w_j

    geo_ok = (sg_diff > 0).astype(float) + 0.5 * (sg_diff == 0).astype(float)
    real_res = (sr_real > 0).astype(float) + 0.5 * (sr_real == 0).astype(float)
    pa_res = (sr_pa > 0).astype(float) + 0.5 * (sr_pa == 0).astype(float)
    jt_res = (sr_joint > 0).astype(float) + 0.5 * (sr_joint == 0).astype(float)

    # Also test direct FixW (w=0.125) on top of Geo for PolyRBF vs Joint
    fw_pa = ((sg_diff + 0.125 * sr_pa) > 0).astype(float) + 0.5 * ((sg_diff + 0.125 * sr_pa) == 0).astype(float)
    fw_jt = ((sg_diff + 0.125 * sr_joint) > 0).astype(float) + 0.5 * ((sg_diff + 0.125 * sr_joint) == 0).astype(float)
    fw_real = ((sg_diff + 0.125 * sr_real) > 0).astype(float) + 0.5 * ((sg_diff + 0.125 * sr_real) == 0).astype(float)

    p_blks = make_folded_2mm_blocks(0.5 * (xyz[p_in] + xyz[p_out]))
    d_jt_pa, d_lo, d_hi, p_jt_pa = block_bootstrap_and_signflip(jt_res - pa_res, p_blks, null_center=0.0, seed=seed_base + 77)
    d_fw_jt_pa, fw_lo, fw_hi, p_fw_jt_pa = block_bootstrap_and_signflip(fw_jt - fw_pa, p_blks, null_center=0.0, seed=seed_base + 88)

    print(
        f"  [R3 Joint | {label}] n={n_pairs} | PolyRBF={pa_res.mean()*100:.2f}% -> Joint={jt_res.mean()*100:.2f}% "
        f"(delta={d_jt_pa*100:+.2f}pp [{d_lo*100:+.2f},{d_hi*100:+.2f}], P={p_jt_pa:.4f}) | "
        f"FixW(Joint-PolyRBF)={d_fw_jt_pa*100:+.2f}pp (P={p_fw_jt_pa:.4f}) ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "task": label, "n_pairs": n_pairs, "inside_prevalence_pct": float(y_bin.mean() * 100.0),
        "geometry_acc": float(geo_ok.mean()),
        "real_resid_acc": float(real_res.mean()),
        "poly_rbf_resid_acc": float(pa_res.mean()),
        "joint_poly_rbf_plus_expr_resid_acc": float(jt_res.mean()),
        "delta_joint_minus_polyrbf_resid_pp": float(d_jt_pa * 100.0),
        "delta_joint_minus_polyrbf_ci_lo_pp": float(d_lo * 100.0),
        "delta_joint_minus_polyrbf_ci_hi_pp": float(d_hi * 100.0),
        "p_joint_vs_polyrbf_resid": float(p_jt_pa),
        "real_fixw_vs_geo_pp": float((fw_real - geo_ok).mean() * 100.0),
        "polyrbf_fixw_vs_geo_pp": float((fw_pa - geo_ok).mean() * 100.0),
        "joint_fixw_vs_geo_pp": float((fw_jt - geo_ok).mean() * 100.0),
        "delta_fixw_joint_minus_polyrbf_pp": float(d_fw_jt_pa * 100.0),
        "p_fixw_joint_vs_polyrbf": float(p_fw_jt_pa),
    }


def run_2b_and_2c() -> None:
    print("\n=== 2B: R3 Local Pairs — Direct Joint (PolyRBF + Real Expr) vs PolyRBF Gain Across All 9 Tasks ===", flush=True)
    ea = pd.read_csv(ROOT / "dmn_next_priority_analyses_outputs/P0_publication/16_falsifiable_boundary_tests/02_local_discrimination/endpoint_atlas.csv.gz")
    ea_ish = ea[ea["platform"] == "ISH"].reset_index(drop=True)
    ea_tree = cKDTree(ea_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(float))

    meta638 = pd.read_parquet(EXT_AN / "allen638850_isocortex_bin200_meta.parquet")
    expr638 = pd.read_parquet(EXT_AN / "allen638850_isocortex_bin200_expr.parquet")
    X638 = expr638.to_numpy(dtype=np.float64)
    xyz638 = meta638[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    d_ea, nn_ea = ea_tree.query(xyz638)
    depth638 = np.where(d_ea <= 0.35, ea_ish["depth"].to_numpy(float)[nn_ea], np.nan)
    areas638, layers638, hemis638 = meta638["area"].to_numpy(), meta638["layer"].to_numpy(), meta638["hemi"].to_numpy()

    ccf = g.ish.load_ccf_and_whitesell_200um()
    iso200 = ccf["iso200"]
    both_iso200 = iso200 & iso200[:, :, ::-1]
    ijk_lookup = np.load(REG_DIR / "rabies_ijk_for_ccfv3_200um.npy")
    dr_files = sorted((RAB_AN / "analysis_datasink/dual_regression_nii").rglob("*.nii.gz"))
    dr_group = np.mean([nib.load(str(p)).get_fdata(dtype=np.float32) for p in dr_files], axis=0)

    w_masks = {f"IC{ic}": (ccf["masks_200"][f"comp_{ic}"] & both_iso200) for ic in [1, 2, 3, 4, 0]}
    awake_masks = {}
    for nk, idx_c, base_k in [("Awake_SomMot", 12, int(w_masks["IC1"].sum())), ("Awake_DMN", 19, int(w_masks["IC0"].sum()))]:
        v = warp_rabies_3d_to_ccf_ap_dv_ml(dr_group[:, :, :, idx_c], ijk_lookup, smooth_sigma=1.35)
        v = 0.5 * (v + v[:, :, ::-1])
        mk = np.zeros_like(iso200)
        mk[both_iso200] = v[both_iso200] >= float(np.sort(v[both_iso200])[-base_k])
        awake_masks[nk] = (mk | mk[:, :, ::-1]) & both_iso200

    a638_ijk = tuple(np.clip(np.floor(xyz638 / 0.20).astype(int), 0, np.array(iso200.shape) - 1).T)

    dl_df = pd.read_csv(g.ISH_VOX_DIR / "allen_ish_200um_download_audit.csv")
    X_ish, _, vox_coords, _ = g.ish.build_ish_200um_cortical_matrix(dl_df, iso200)
    ap_i, dv_i, ml_i = vox_coords[:, 0], vox_coords[:, 1], vox_coords[:, 2]
    vi_ish = pd.read_parquet(g.DIR_16 / "01_sharpness_columns/ish_voxel_fields.parquet")
    xyz_ish = vi_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    d_ish, nn_ish = ea_tree.query(xyz_ish)
    keep_ish = d_ish <= 0.15
    X_ish_ok = np.nan_to_num(X_ish[keep_ish])
    xyz_ish_ok = xyz_ish[keep_ish]
    areas_ish_ok = ea_ish["region"].to_numpy()[nn_ish[keep_ish]]
    layers_ish_ok = ea_ish["layer"].to_numpy()[nn_ish[keep_ish]]
    depths_ish_ok = ea_ish["depth"].to_numpy(float)[nn_ish[keep_ish]]
    hemis_ish_ok = ea_ish["hemi"].to_numpy()[nn_ish[keep_ish]]
    ish_ijk = (ap_i[keep_ish], dv_i[keep_ish], ml_i[keep_ish])

    rows = []
    prev_map = {}
    for i_ic, ic_name in enumerate(["IC1", "IC2", "IC3", "IC4", "IC0"]):
        m3d = w_masks[ic_name]
        sdf_3d = compute_3d_abs_sdf_mm(m3d, iso200)
        y_b = m3d[a638_ijk].astype(int)
        prev_map[f"638850_{ic_name}"] = float(y_b.mean())
        rows.append(eval_r3_joint_spatial_plus_expr(
            xyz638, areas638, layers638, hemis638, depth638, sdf_3d[a638_ijk],
            X638, y_b, 500.0, 8300 + i_ic * 50, f"638850_{ic_name}"
        ))
    for i_aw, nk in enumerate(["Awake_SomMot", "Awake_DMN"]):
        m3d = awake_masks[nk]
        sdf_3d = compute_3d_abs_sdf_mm(m3d, iso200)
        y_b = m3d[a638_ijk].astype(int)
        prev_map[f"638850_{nk}"] = float(y_b.mean())
        rows.append(eval_r3_joint_spatial_plus_expr(
            xyz638, areas638, layers638, hemis638, depth638, sdf_3d[a638_ijk],
            X638, y_b, 500.0, 8600 + i_aw * 50, f"638850_{nk}"
        ))
        y_i = m3d[ish_ijk].astype(int)
        prev_map[f"ISH_{nk}_43area"] = float(y_i.mean())
        rows.append(eval_r3_joint_spatial_plus_expr(
            xyz_ish_ok, areas_ish_ok, layers_ish_ok, hemis_ish_ok, depths_ish_ok, sdf_3d[ish_ijk],
            X_ish_ok, y_i, 250.0, 8750 + i_aw * 50, f"ISH_{nk}_43area"
        ))

    df_jt = pd.DataFrame(rows)
    df_jt["q_joint_vs_polyrbf_resid"] = false_discovery_control(df_jt["p_joint_vs_polyrbf_resid"].to_numpy(), method="bh")
    df_jt["q_fixw_joint_vs_polyrbf"] = false_discovery_control(df_jt["p_fixw_joint_vs_polyrbf"].to_numpy(), method="bh")
    df_jt.to_csv(V9_OUT / "v9_r3_joint_spatial_plus_expr_gain.csv", index=False)

    # 2C-1: Spatial smoothness diagnostic at ~0.2 mm adjacent bins (real 638850 genes vs SmoothRand sigma=0.60 mm)
    print("\n=== 2C: Spatial Smoothness Diagnostic (~0.2 mm neighbor corr) & Exact Injection Clopper-Pearson CIs ===", flush=True)
    tree_xyz = cKDTree(xyz638)
    d_nn, idx_nn = tree_xyz.query(xyz638, k=2)
    nbr_dist = d_nn[:, 1]
    nbr_j = idx_nn[:, 1]
    ok_nbr = nbr_dist <= 0.28

    def col_neighbor_corr_median(mat: np.ndarray) -> tuple[float, float, float]:
        a = mat[ok_nbr]
        b = mat[nbr_j[ok_nbr]]
        a = a - a.mean(axis=0, keepdims=True)
        b = b - b.mean(axis=0, keepdims=True)
        num = np.sum(a * b, axis=0)
        den = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
        r = num / np.maximum(den, 1e-12)
        return float(np.median(r)), float(np.percentile(r, 25)), float(np.percentile(r, 75))

    sm_rows = []
    med_r, q25_r, q75_r = col_neighbor_corr_median(X638)
    sm_rows.append({"feature_set": "Real_638850_genes (n=500)", "n_pairs_adj": int(ok_nbr.sum()), "adj_dist_med_mm": float(np.median(nbr_dist[ok_nbr])), "neighbor_r_med": med_r, "neighbor_r_q25": q25_r, "neighbor_r_q75": q75_r})
    for rep in range(3):
        Xb = make_smooth_random_spatial_fields(xyz638, X638.shape[1], sigma_mm=0.60, seed=9300 + rep)
        mr, q25, q75 = col_neighbor_corr_median(Xb)
        sm_rows.append({"feature_set": f"SmoothRand_sigma0.6mm_rep{rep+1}", "n_pairs_adj": int(ok_nbr.sum()), "adj_dist_med_mm": float(np.median(nbr_dist[ok_nbr])), "neighbor_r_med": mr, "neighbor_r_q25": q25, "neighbor_r_q75": q75})
    df_sm = pd.DataFrame(sm_rows)
    df_sm.to_csv(V9_OUT / "v9_spatial_smoothness_diagnostic.csv", index=False)
    print(df_sm.to_string(index=False), flush=True)

    # 2C-2: Exact k/20 Clopper-Pearson 95% CIs + prevalence-corrected per-gene variance for injection simulations
    inj = pd.read_csv(V8_OUT / "v8_r3_multirep_power_mde_curve.csv").copy()
    inj["inside_prevalence"] = inj["task"].map(prev_map)
    inj["k_resid_detect"] = np.rint(inj["power_resid_p05"] * inj["n_replicates"]).astype(int)
    inj["k_fixw_detect"] = np.rint(inj["power_fixw_p05"] * inj["n_replicates"]).astype(int)

    ci_r_lo, ci_r_hi, ci_f_lo, ci_f_hi, r2_prev_pct = [], [], [], [], []
    for _, row in inj.iterrows():
        n_rep = int(row["n_replicates"])
        kr = int(row["k_resid_detect"])
        kf = int(row["k_fixw_detect"])
        cr = binomtest(kr, n_rep).proportion_ci(confidence_level=0.95, method="exact")
        cf = binomtest(kf, n_rep).proportion_ci(confidence_level=0.95, method="exact")
        ci_r_lo.append(float(cr.low * 100.0))
        ci_r_hi.append(float(cr.high * 100.0))
        ci_f_lo.append(float(cf.low * 100.0))
        ci_f_hi.append(float(cf.high * 100.0))
        # Exact variance of binary signed signal y_signed = 2*y - 1 is 4*p*(1-p)
        p_in = float(row["inside_prevalence"])
        snr = float(row["implanted_snr_sd"])
        v_sig = 4.0 * p_in * (1.0 - p_in) * (snr ** 2)
        r2_prev_pct.append(100.0 * v_sig / (1.0 + v_sig))

    inj["resid_detect_ci95_lo_pct"] = ci_r_lo
    inj["resid_detect_ci95_hi_pct"] = ci_r_hi
    inj["fixw_detect_ci95_lo_pct"] = ci_f_lo
    inj["fixw_detect_ci95_hi_pct"] = ci_f_hi
    inj["prevalence_adjusted_gene_r2_pct"] = r2_prev_pct
    inj.to_csv(V9_OUT / "v9_r3_injection_exact_ci_table.csv", index=False)
    print("\n--- Injection Simulation (Exact k/20 + Clopper-Pearson 95% CI + Prevalence-Adjusted R2) ---", flush=True)
    cols_show = ["task", "inside_prevalence", "implanted_snr_sd", "prevalence_adjusted_gene_r2_pct", "k_fixw_detect", "n_replicates", "fixw_detect_ci95_lo_pct", "fixw_detect_ci95_hi_pct"]
    print(inj[cols_show].to_string(index=False), flush=True)


def main() -> None:
    with threadpool_limits(limits=4):
        run_2a_within_area_spatial_vs_joint()
        run_2b_and_2c()


if __name__ == "__main__":
    main()
