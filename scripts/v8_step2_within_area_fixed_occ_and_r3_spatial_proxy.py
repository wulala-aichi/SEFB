"""v8 Final Submission Hardening — Step 2 (Addresses Review #2):
  2A) Fixed-Area-Occupancy Within-Area Spatially Structured Null (Awake_SomMot & Awake_DMN):
      - Computes exact observed pair-weighted within-area AUC (pairing in-network vs out-of-network
        voxels inside each of the partially occupied cortical areas, weighted by n_in * n_out).
      - Generates 400 bilaterally symmetric smooth 3D spatial fields (sigma = 0.4 mm & 0.7 mm)
        thresholded INDEPENDENTLY inside each of the 43 cortical areas to match EVERY area's exact
        observed positive voxel count k_a (100% exact area-occupancy preservation + within-area
        spatial autocorrelation!).
      - Evaluates BOTH:
          (i) Regional-trained 97-gene ISH score evaluated within partial areas, AND
          (ii) Cross-area leave-one-area-out (LOO) voxel-level 97-gene expression refit on EVERY
               surrogate (precomputed per-area Ridge hat matrices for exact refit!).
  2B) Molecular-Specificity Control on Exact R3 Local Pairs (All 9 Mouse Tasks):
      - Directly compares Real Gene Expression against TWO spatial proxies on the EXACT same
        held-out areas, exact same R3 pairs, and exact same base-geometry training residuals `oof`:
          (i) Spatial Proxy A: Higher-order nonlinear spatial basis (cubic coords + depth + 120 dense RBFs),
          (ii) Spatial Proxy B: 20 replicates of matched-dimension spatially smooth 3D random fields
               (sigma = 0.6 mm) pushed through the identical Ridge pipeline.
      - Reports paired Real - ProxyA difference (block-bootstrap 95% CI & sign-flip P) on BOTH
        residual ranking accuracy and fixed-w=0.125 gain, plus Real vs Smooth-Field ProxyB!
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
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.stats import false_discovery_control
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dmn_boundary_scientific_review"))
sys.path.insert(0, str(ROOT / "mouse_external_validation/analysis"))
sys.path.insert(0, str(ROOT / "v5_major_revision_analyses"))
sys.path.insert(0, str(ROOT / "v7_methodological_hardening"))

import run_ic1_ic0_amplitude_width_and_geometry_null as g  # noqa: E402
from run_awake_rabies_cross_validation import (  # noqa: E402
    build_round3_geometry_features,
    fast_auc,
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

EXT_AN = ROOT / "mouse_external_validation/analysis"
RAB_AN = ROOT / "mouse_external_validation/rabies_outputs/analysis"
REG_DIR = EXT_AN / "ccfv3_reg"
V8_OUT = ROOT / "v8_final_submission_hardening"
V8_OUT.mkdir(parents=True, exist_ok=True)


def pair_weighted_within_area_auc(y_bin: np.ndarray, score: np.ndarray, reg_idx: np.ndarray, n_reg: int) -> tuple[float, float, int]:
    """Pair-weighted and macro-averaged within-area AUC across partially occupied cortical areas."""
    w_sum, w_auc_sum = 0.0, 0.0
    area_aucs = []
    for r in range(n_reg):
        m = reg_idx == r
        yr = y_bin[m]
        n1 = int(np.sum(yr == 1))
        n0 = int(len(yr) - n1)
        if n1 == 0 or n0 == 0:
            continue
        a = fast_auc(yr, score[m])
        w = float(n1 * n0)
        w_sum += w
        w_auc_sum += w * a
        area_aucs.append(a)
    return float(w_auc_sum / max(w_sum, 1.0)), float(np.mean(area_aucs)), len(area_aucs)


def run_2a_within_area_fixed_occupancy_null() -> None:
    print("=== 2A: Fixed-Area-Occupancy Within-Area Spatially Smooth Null (Awake SM & DMN) ===", flush=True)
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
    X_ish, qc_genes, vox_coords, _ = g.ish.build_ish_200um_cortical_matrix(dl_df, iso200)
    X_ish = np.nan_to_num(X_ish)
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
    reg_codes = pd.Index(regions43).get_indexer(bins_all.region)
    reg_counts = np.bincount(reg_codes, minlength=len(regions43))
    loc100 = np.rint(bins_all[["x_mm", "y_mm", "z_mm"]].to_numpy() / 0.1).astype(int)
    bins100 = tuple(np.clip(loc100, 0, np.array(iso100.shape) - 1).T)
    alpha_ish = max(50.0, 2.5 * len(qc_genes))

    ea = pd.read_csv(ROOT / "dmn_next_priority_analyses_outputs/P0_publication/16_falsifiable_boundary_tests/02_local_discrimination/endpoint_atlas.csv.gz")
    ea_ish = ea[ea["platform"] == "ISH"].reset_index(drop=True)
    vi_ish = pd.read_parquet(g.DIR_16 / "01_sharpness_columns/ish_voxel_fields.parquet")
    _, nn = cKDTree(ea_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(float)).query(vi_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(float))
    ish_area_43 = ea_ish["region"].to_numpy()[nn]
    ish_reg_idx = pd.Index(regions43).get_indexer(ish_area_43)

    W_reg_op = np.linalg.solve(X_m_reg.T @ X_m_reg + alpha_ish * np.eye(X_m_reg.shape[1]), X_m_reg.T)
    H_ish_vox = X_ish @ W_reg_op

    # Precompute cross-area LOO voxel-level Ridge operators (train on other 42 areas, predict inside held-out area!)
    # Using X_ish standardized per held-out area's training set (alpha = 2000 for ~15k voxels x 97 genes)
    alpha_vox = 2000.0
    loo_ops = {}
    for r in range(len(regions43)):
        te = ish_reg_idx == r
        if not np.any(te):
            continue
        tr = ~te
        sc = StandardScaler().fit(X_ish[tr])
        Xtr = sc.transform(X_ish[tr])
        Xte = sc.transform(X_ish[te])
        # (Xtr^T Xtr + alpha I)^-1 Xtr^T has shape (97, n_tr); multiply on left by Xte -> (n_te, n_tr)
        # Better: store A_inv = (Xtr^T Xtr + alpha I)^-1 (97x97), Xtr (n_tr x 97), Xte (n_te x 97) -> super fast matmul!
        A_inv = np.linalg.inv(Xtr.T @ Xtr + alpha_vox * np.eye(Xtr.shape[1]))
        loo_ops[r] = (tr, te, Xte @ A_inv, Xtr)

    def predict_loo_voxel_scores(Y_mat: np.ndarray) -> np.ndarray:
        # Y_mat: (N_vox, M_cols) -> returns S_mat: (N_vox, M_cols)
        S = np.zeros_like(Y_mat, dtype=np.float64)
        for r, (tr, te, Xte_Ainv, Xtr) in loo_ops.items():
            Ytr = Y_mat[tr] - Y_mat[tr].mean(axis=0, keepdims=True)
            S[te] = Xte_Ainv @ (Xtr.T @ Ytr)
        return S

    iso_f = iso200.astype(np.float32)
    N_SURR = 400
    rows = []

    for sigma_vox in [2.0, 3.5]:  # 0.4 mm and 0.7 mm smoothing scales
        # Pre-generate 400 bilaterally symmetric smooth cortical fields (reused cleanly for SM & DMN)
        rng = np.random.default_rng(8200 + int(sigma_vox * 10))
        norm_mask = np.maximum(gaussian_filter(iso_f, sigma=sigma_vox), 1e-6)
        fields_vox = np.empty((len(ap_i), N_SURR), dtype=np.float32)
        for d in range(N_SURR):
            z = rng.standard_normal(iso200.shape).astype(np.float32) * iso_f
            z = 0.5 * (z + z[:, :, ::-1])
            sm = gaussian_filter(z, sigma=sigma_vox) / norm_mask
            fields_vox[:, d] = sm[ap_i, dv_i, ml_i]

        for nk, cont, base_k in [("Awake_SomMot", sm_c, int(w_ic1.sum())), ("Awake_DMN", dm_c, int(w_ic0.sum()))]:
            mk = np.zeros_like(iso200)
            mk[both_iso200] = cont[both_iso200] >= float(np.sort(cont[both_iso200])[-base_k])
            mk = (mk | mk[:, :, ::-1]) & both_iso200
            y_obs = mk[ap_i, dv_i, ml_i].astype(int)
            m100 = np.repeat(np.repeat(np.repeat(mk, 2, axis=0), 2, axis=1), 2, axis=2) & iso100
            y_reg = g.ish.region_fraction_targets(m100, bins100, reg_codes, reg_counts)

            # Regional-trained score
            s_reg = H_ish_vox @ (y_reg - y_reg.mean())
            obs_wa_reg, obs_macro_reg, n_partial = pair_weighted_within_area_auc(y_obs, s_reg, ish_reg_idx, len(regions43))

            # Build 400 fixed-area-occupancy binary surrogate masks (EXACT k_a positive voxels per area!)
            Y_surr = np.zeros((len(y_obs), N_SURR), dtype=np.int8)
            for r in range(len(regions43)):
                idx_r = np.flatnonzero(ish_reg_idx == r)
                if len(idx_r) == 0:
                    continue
                k_r = int(y_obs[idx_r].sum())
                if k_r == 0:
                    continue
                if k_r == len(idx_r):
                    Y_surr[idx_r, :] = 1
                    continue
                # Select top k_r voxels inside area r for each surrogate column!
                sub_f = fields_vox[idx_r, :]  # (n_r, N_SURR)
                part_idx = np.argpartition(sub_f, len(idx_r) - k_r, axis=0)[len(idx_r) - k_r :, :]
                for d in range(N_SURR):
                    Y_surr[idx_r[part_idx[:, d]], d] = 1

            # Sanity assertion: EVERY surrogate matches EVERY area's exact observed positive count!
            for r in range(len(regions43)):
                idx_r = np.flatnonzero(ish_reg_idx == r)
                if len(idx_r) > 0:
                    assert np.all(Y_surr[idx_r, :].sum(axis=0) == y_obs[idx_r].sum())

            # (1) Test regional-trained score s_reg within partial areas against 400 fixed-occupancy smooth surrogates
            null_wa_reg = np.array([pair_weighted_within_area_auc(Y_surr[:, d], s_reg, ish_reg_idx, len(regions43))[0] for d in range(N_SURR)])
            p_one_reg = float((1 + np.sum(null_wa_reg >= obs_wa_reg - 1e-12)) / (N_SURR + 1))
            p_two_reg = float(min(1.0, 2.0 * min(p_one_reg, (1 + np.sum(null_wa_reg <= obs_wa_reg + 1e-12)) / (N_SURR + 1))))

            # (2) Test cross-area LOO voxel-level 97-gene model (REFIT on every surrogate!)
            Y_all = np.column_stack([y_obs.astype(np.float64), Y_surr.astype(np.float64)])
            S_loo = predict_loo_voxel_scores(Y_all)
            obs_wa_loo, obs_macro_loo, _ = pair_weighted_within_area_auc(y_obs, S_loo[:, 0], ish_reg_idx, len(regions43))
            null_wa_loo = np.array([pair_weighted_within_area_auc(Y_surr[:, d], S_loo[:, d + 1], ish_reg_idx, len(regions43))[0] for d in range(N_SURR)])
            p_one_loo = float((1 + np.sum(null_wa_loo >= obs_wa_loo - 1e-12)) / (N_SURR + 1))
            p_two_loo = float(min(1.0, 2.0 * min(p_one_loo, (1 + np.sum(null_wa_loo <= obs_wa_loo + 1e-12)) / (N_SURR + 1))))

            rows.append({
                "network": nk, "smooth_sigma_mm": round(sigma_vox * 0.2, 2), "n_partial_areas": n_partial,
                "obs_within_area_auc_regscore": obs_wa_reg, "obs_macro_wa_auc_regscore": obs_macro_reg,
                "null_wa_reg_med": float(np.median(null_wa_reg)), "null_wa_reg_p95": float(np.percentile(null_wa_reg, 95)),
                "p_one_wa_reg": p_one_reg, "p_two_wa_reg": p_two_reg,
                "obs_within_area_auc_loo_vox": obs_wa_loo, "obs_macro_wa_auc_loo_vox": obs_macro_loo,
                "null_wa_loo_med": float(np.median(null_wa_loo)), "null_wa_loo_p95": float(np.percentile(null_wa_loo, 95)),
                "p_one_wa_loo": p_one_loo, "p_two_wa_loo": p_two_loo,
            })

    df = pd.DataFrame(rows)
    df.to_csv(V8_OUT / "v8_awake_within_area_fixed_occupancy_null.csv", index=False)
    print(df.to_string(index=False), flush=True)


def build_highorder_spatial_proxy(xyz: np.ndarray, depths: np.ndarray, seed: int = 88) -> np.ndarray:
    """Spatial Proxy A: cubic polynomials of folded XYZ + depth + 120 dense multi-scale 3D RBFs."""
    p_fold = np.column_stack([xyz[:, 0], xyz[:, 1], np.abs(xyz[:, 2] - 5.70)])
    d_col = np.nan_to_num(depths, nan=0.5).reshape(-1, 1)
    base4 = np.hstack([p_fold, d_col])
    poly = PolynomialFeatures(degree=3, include_bias=False).fit_transform(StandardScaler().fit_transform(base4))
    rng = np.random.default_rng(seed)
    idx_c = rng.choice(len(p_fold), size=min(60, len(p_fold)), replace=False)
    centers = p_fold[idx_c]
    dist2 = np.sum((p_fold[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
    rbf_narrow = np.exp(-dist2 / (2.0 * 0.75 ** 2))
    rbf_mid = np.exp(-dist2 / (2.0 * 1.50 ** 2))
    return np.hstack([poly, rbf_narrow, rbf_mid])


def make_smooth_random_spatial_fields(xyz: np.ndarray, n_cols: int, sigma_mm: float, seed: int) -> np.ndarray:
    """Spatial Proxy B: smooth 3D random Gaussian fields on cortical coordinates via Fourier random features."""
    # Random Fourier features with isotropic Gaussian kernel lengthscale sigma_mm give exact smooth 3D fields!
    rng = np.random.default_rng(seed)
    n_freq = 240
    W_freq = rng.normal(0.0, 1.0 / sigma_mm, size=(3, n_freq))
    b_phase = rng.uniform(0.0, 2.0 * np.pi, size=(1, n_freq))
    p_fold = np.column_stack([xyz[:, 0], xyz[:, 1], np.abs(xyz[:, 2] - 5.70)])
    Phi = np.sqrt(2.0 / n_freq) * np.cos(p_fold @ W_freq + b_phase)  # (N, n_freq)
    G_mix = rng.standard_normal(size=(n_freq, n_cols))
    return Phi @ G_mix


def eval_r3_real_vs_spatial_proxies(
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

    # Pre-generate 20 smooth random spatial field replicates (sigma = 0.6 mm, same ncol as X_expr)
    N_REP = 20
    proxyB_list = [make_smooth_random_spatial_fields(xyz, X_expr.shape[1], sigma_mm=0.60, seed=seed_base + 1000 + r) for r in range(N_REP)]

    uniq_areas = sorted(pd.unique(areas))
    area_ap = {a: float(xyz[areas == a, 0].mean()) for a in uniq_areas}
    ap_sorted = sorted(uniq_areas, key=lambda a: area_ap[a])
    area_to_gfold = {a: (i * 5) // len(ap_sorted) for i, a in enumerate(ap_sorted)}
    gfolds = np.array([area_to_gfold[a] for a in areas], dtype=int)

    sg_diff = np.zeros(n_pairs)
    sr_real = np.zeros(n_pairs)
    sr_proxA = np.zeros(n_pairs)
    sr_proxB = np.zeros((n_pairs, N_REP))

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

        # Real Expr
        sc_x = StandardScaler().fit(X_expr[outer_tr])
        mr = Ridge(alpha=alpha_mol).fit(sc_x.transform(X_expr[outer_tr]), oof)
        sr_real[rows_k] = mr.predict(sc_x.transform(X_expr[p_in[rows_k]])) - mr.predict(sc_x.transform(X_expr[p_out[rows_k]]))

        # Proxy A (higher-order nonlinear spatial basis)
        sc_pa = StandardScaler().fit(G_proxyA[outer_tr])
        mpa = Ridge(alpha=20.0).fit(sc_pa.transform(G_proxyA[outer_tr]), oof)
        sr_proxA[rows_k] = mpa.predict(sc_pa.transform(G_proxyA[p_in[rows_k]])) - mpa.predict(sc_pa.transform(G_proxyA[p_out[rows_k]]))

        # Proxy B (20 smooth random spatial fields — fast direct NumPy Ridge solve!)
        n_pb = X_expr.shape[1]
        I_pb = alpha_mol * np.eye(n_pb)
        for rep in range(N_REP):
            Xb = proxyB_list[rep]
            Xb_tr = Xb[outer_tr]
            mu_b = Xb_tr.mean(axis=0)
            sd_b = Xb_tr.std(axis=0)
            sd_b = np.where(sd_b < 1e-8, 1.0, sd_b)
            Xb_s = (Xb_tr - mu_b) / sd_b
            wb = np.linalg.solve(Xb_s.T @ Xb_s + I_pb, Xb_s.T @ oof)
            sr_proxB[rows_k, rep] = ((Xb[p_in[rows_k]] - Xb[p_out[rows_k]]) / sd_b) @ wb

    geo_ok = (sg_diff > 0).astype(float) + 0.5 * (sg_diff == 0).astype(float)
    real_res = (sr_real > 0).astype(float) + 0.5 * (sr_real == 0).astype(float)
    pa_res = (sr_proxA > 0).astype(float) + 0.5 * (sr_proxA == 0).astype(float)
    pb_res = (sr_proxB > 0).astype(float) + 0.5 * (sr_proxB == 0).astype(float)

    real_fix = ((sg_diff + 0.125 * sr_real) > 0).astype(float) + 0.5 * ((sg_diff + 0.125 * sr_real) == 0).astype(float) - geo_ok
    pa_fix = ((sg_diff + 0.125 * sr_proxA) > 0).astype(float) + 0.5 * ((sg_diff + 0.125 * sr_proxA) == 0).astype(float) - geo_ok
    pb_fix = ((sg_diff[:, None] + 0.125 * sr_proxB) > 0).astype(float) + 0.5 * ((sg_diff[:, None] + 0.125 * sr_proxB) == 0).astype(float) - geo_ok[:, None]

    p_blks = make_folded_2mm_blocks(0.5 * (xyz[p_in] + xyz[p_out]))
    r_acc, _, _, p_r = block_bootstrap_and_signflip(real_res, p_blks, null_center=0.5, seed=seed_base + 1)
    pa_acc, _, _, p_pa = block_bootstrap_and_signflip(pa_res, p_blks, null_center=0.5, seed=seed_base + 2)
    d_res_pa, d_res_lo, d_res_hi, p_d_res = block_bootstrap_and_signflip(real_res - pa_res, p_blks, null_center=0.0, seed=seed_base + 3)
    d_fix_pa, d_fix_lo, d_fix_hi, p_d_fix = block_bootstrap_and_signflip(real_fix - pa_fix, p_blks, null_center=0.0, seed=seed_base + 4)

    pb_res_means = pb_res.mean(axis=0)
    pb_fix_means = pb_fix.mean(axis=0) * 100.0
    p_vs_pb_res = float((1 + np.sum(pb_res_means >= r_acc - 1e-12)) / (N_REP + 1))
    p_vs_pb_fix = float((1 + np.sum(pb_fix_means >= real_fix.mean() * 100.0 - 1e-12)) / (N_REP + 1))

    print(
        f"  [R3 Mol vs Proxy | {label}] n={n_pairs} | Real={r_acc*100:.1f}% vs PolyRBF={pa_acc*100:.1f}% "
        f"(diff={d_res_pa*100:+.1f}pp, P={p_d_res:.4f}) vs SmoothRand={pb_res_means.mean()*100:.1f}% "
        f"(max={pb_res_means.max()*100:.1f}%, P_emp={p_vs_pb_res:.3f}) | "
        f"FixW Real={real_fix.mean()*100:+.2f}pp vs PolyRBF={pa_fix.mean()*100:+.2f}pp (P={p_d_fix:.4f}) ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "task": label, "n_pairs": n_pairs, "geometry_acc": float(geo_ok.mean()),
        "real_resid_acc": r_acc, "p_real_resid": p_r,
        "proxyA_poly_rbf_resid_acc": pa_acc, "p_proxyA_resid": p_pa,
        "diff_real_minus_proxyA_resid_pp": d_res_pa * 100.0,
        "diff_real_minus_proxyA_resid_lo": d_res_lo * 100.0,
        "diff_real_minus_proxyA_resid_hi": d_res_hi * 100.0,
        "p_real_vs_proxyA_resid": p_d_res,
        "proxyB_smooth_rand_resid_mean": float(pb_res_means.mean()),
        "proxyB_smooth_rand_resid_max": float(pb_res_means.max()),
        "p_emp_real_vs_proxyB_resid": p_vs_pb_res,
        "real_fixw_pp": float(real_fix.mean() * 100.0),
        "proxyA_fixw_pp": float(pa_fix.mean() * 100.0),
        "diff_real_minus_proxyA_fixw_pp": d_fix_pa * 100.0,
        "diff_real_minus_proxyA_fixw_lo": d_fix_lo * 100.0,
        "diff_real_minus_proxyA_fixw_hi": d_fix_hi * 100.0,
        "p_real_vs_proxyA_fixw": p_d_fix,
        "proxyB_fixw_mean_pp": float(pb_fix_means.mean()),
        "p_emp_real_vs_proxyB_fixw": p_vs_pb_fix,
    }


def run_2b_r3_molecular_vs_spatial_proxy() -> None:
    print("\n=== 2B: R3 Local Pairs Molecular-Specificity Control (Real Gene Expr vs Spatial Proxies) ===", flush=True)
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

    # EXACT match to v7_step2 indexing: floor(xyz638 / 0.20) & d_ish <= 0.15 with ish_ijk!
    a638_ijk = tuple(np.clip(np.floor(xyz638 / 0.20).astype(int), 0, np.array(iso200.shape) - 1).T)

    # ISH true 43-area/6-layer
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
    for i_ic, ic_name in enumerate(["IC1", "IC2", "IC3", "IC4", "IC0"]):
        m3d = w_masks[ic_name]
        sdf_3d = compute_3d_abs_sdf_mm(m3d, iso200)
        rows.append(eval_r3_real_vs_spatial_proxies(
            xyz638, areas638, layers638, hemis638, depth638, sdf_3d[a638_ijk],
            X638, m3d[a638_ijk].astype(int), 500.0, 8300 + i_ic * 50, f"638850_{ic_name}"
        ))
    for i_aw, nk in enumerate(["Awake_SomMot", "Awake_DMN"]):
        m3d = awake_masks[nk]
        sdf_3d = compute_3d_abs_sdf_mm(m3d, iso200)
        rows.append(eval_r3_real_vs_spatial_proxies(
            xyz638, areas638, layers638, hemis638, depth638, sdf_3d[a638_ijk],
            X638, m3d[a638_ijk].astype(int), 500.0, 8600 + i_aw * 50, f"638850_{nk}"
        ))
        rows.append(eval_r3_real_vs_spatial_proxies(
            xyz_ish_ok, areas_ish_ok, layers_ish_ok, hemis_ish_ok, depths_ish_ok, sdf_3d[ish_ijk],
            X_ish_ok, m3d[ish_ijk].astype(int), 250.0, 8750 + i_aw * 50, f"ISH_{nk}_43area"
        ))

    df = pd.DataFrame(rows)
    df["q_real_vs_proxyA_resid"] = false_discovery_control(df["p_real_vs_proxyA_resid"].to_numpy(), method="bh")
    df["q_real_vs_proxyA_fixw"] = false_discovery_control(df["p_real_vs_proxyA_fixw"].to_numpy(), method="bh")
    df.to_csv(V8_OUT / "v8_r3_molecular_vs_spatial_proxy_control.csv", index=False)
    print("\n--- Saved v8_r3_molecular_vs_spatial_proxy_control.csv ---", flush=True)


def main() -> None:
    with threadpool_limits(limits=4):
        if not (V8_OUT / "v8_awake_within_area_fixed_occupancy_null.csv").exists():
            run_2a_within_area_fixed_occupancy_null()
        run_2b_r3_molecular_vs_spatial_proxy()


if __name__ == "__main__":
    main()
