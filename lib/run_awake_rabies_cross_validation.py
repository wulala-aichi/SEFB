"""Complete Cross-Validation of Official RABIES 0.5.2 Awake Mouse 7T rs-fMRI Outputs
(n = 10 Awake Mice, Gutierrez-Barragan et al., Current Biology 2022) Against Static Mouse
Spatial Transcriptomics Across Three Independent Atlases:
  1) Zhuang-ABCA MERFISH (3 primary donors, 1,122 genes)
  2) Independent Allen 638850 MERFISH (933,835 cortical cells, 13,774 200-µm bins, 477 shared genes)
  3) Independent Allen ISH 200-µm Atlas (15,380 cortical voxels, 97 QC genes)

Uses RABIES 0.5.2 official pre-specified cortical Dual Regression networks (--DR_ICA,
Desrosiers-Gregoire et al., Nature Communications 2024; --prior_bold_idx 12 [Canonical
Somatosensory] & 19 [Canonical Default Mode Network]), plus data-driven Awake Group ICA (dim=20)
concordance and split-half (First 15 min vs Second 15 min) individual functional reliability.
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
from scipy.stats import false_discovery_control, rankdata, spearmanr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dmn_boundary_scientific_review"))

import run_ic1_ic0_amplitude_width_and_geometry_null as g  # noqa: E402
from run_allen638850_apples_to_apples import (  # noqa: E402
    WEIGHTS,
    block_bootstrap,
    build_moran_surrogates,
    fast_rank_corr_cols,
)

EXT_DIR = ROOT / "mouse_external_validation"
RAB_PRE = EXT_DIR / "rabies_outputs/preprocess"
RAB_CC = EXT_DIR / "rabies_outputs/confound_correction"
RAB_AN = EXT_DIR / "rabies_outputs/analysis"
OUT = EXT_DIR / "analysis"
REG_DIR = OUT / "ccfv3_reg"

# Official RABIES pre-specified cortical BOLD indices (--prior_bold_idx [5, 12, 19])
RABIES_PRIOR_SM_IDX = 12   # Canonical Somatosensory cortical network
RABIES_PRIOR_DMN_IDX = 19  # Canonical Default Mode (ACA / RSP midline) cortical network


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    fin = np.isfinite(s)
    y, s = y[fin], s[fin]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def warp_rabies_3d_to_ccf_ap_dv_ml(vol_rabies: np.ndarray, ijk_lookup: np.ndarray, smooth_sigma: float = 1.1) -> np.ndarray:
    """Warp RABIES commonspace (62, 95, 48) -> CCFv3 200um (AP=66, DV=40, ML=57).
    Light 1.1-voxel (0.22 mm) Gaussian smoothing removes 0.60-mm native EPI slice-staircase aliasing.
    """
    ras_200 = map_coordinates(np.asarray(vol_rabies, dtype=np.float32), ijk_lookup, order=1, mode="constant", cval=0.0)
    ap_dv_ml = np.transpose(ras_200[:, ::-1, ::-1], (1, 2, 0))
    if smooth_sigma > 0:
        ap_dv_ml = gaussian_filter(ap_dv_ml, sigma=smooth_sigma)
    return ap_dv_ml


def dual_regression_maps(ts_2d: np.ndarray, S_spatial: np.ndarray) -> np.ndarray:
    S_dm = S_spatial - S_spatial.mean(axis=0, keepdims=True)
    Y_dm_space = ts_2d - ts_2d.mean(axis=1, keepdims=True)
    pinv_S = np.linalg.pinv(S_dm)
    T_tc = Y_dm_space @ pinv_S.T
    T_tc = T_tc - T_tc.mean(axis=0, keepdims=True)
    T_norm = T_tc / np.maximum(T_tc.std(axis=0, keepdims=True), 1e-8)
    Y_dm_time = ts_2d - ts_2d.mean(axis=0, keepdims=True)
    B = np.linalg.pinv(T_norm.T @ T_norm) @ (T_norm.T @ Y_dm_time)
    B_z = (B - B.mean(axis=1, keepdims=True)) / np.maximum(B.std(axis=1, keepdims=True), 1e-8)
    return B_z.T


def build_round3_geometry_features(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Round 3 methods.md geometry baseline:
    Folded CCFv3 coordinates (x_mm, y_mm, |z_mm - 5.70|) + 3D Gaussian RBFs
    on a fixed 2.0-mm grid with 1.2-mm bandwidth.
    """
    p_fold = np.column_stack([xyz[:, 0], xyz[:, 1], np.abs(xyz[:, 2] - 5.70)])
    gx = np.arange(2.0, 10.5, 2.0)
    gy = np.arange(0.5, 6.0, 2.0)
    gz = np.arange(0.5, 5.6, 2.0)
    centers = np.array(np.meshgrid(gx, gy, gz, indexing="ij")).reshape(3, -1).T  # (45, 3)
    d2 = np.sum((p_fold[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
    rbf = np.exp(-d2 / (2.0 * (1.2 ** 2)))
    return p_fold, np.hstack([p_fold, rbf])


def evaluate_local_pairs(
    xyz: np.ndarray,
    areas: np.ndarray,
    layers: np.ndarray,
    hemis: np.ndarray,
    blocks: np.ndarray,
    X_expr: np.ndarray,
    y_bin: np.ndarray,
    alpha_mol: float,
    seed_base: int,
) -> dict:
    p_fold, G_feat = build_round3_geometry_features(xyz)

    strata = pd.Series(areas).astype(str) + "|" + pd.Series(layers).astype(str) + "|" + pd.Series(hemis).astype(str)
    pairs = []
    for _, grp_idx in strata.groupby(strata).groups.items():
        idx_arr = np.asarray(grp_idx, dtype=int)
        in_i = idx_arr[y_bin[idx_arr] == 1]
        out_i = idx_arr[y_bin[idx_arr] == 0]
        if len(in_i) == 0 or len(out_i) == 0:
            continue
        dmat = np.linalg.norm(xyz[in_i, None, :] - xyz[None, out_i, :], axis=-1)
        cand = np.argwhere(dmat <= 0.60)
        if len(cand) == 0:
            continue
        order = np.argsort(dmat[cand[:, 0], cand[:, 1]])
        ui, uo = set(), set()
        for o in order:
            ak, bk = int(cand[o, 0]), int(cand[o, 1])
            if ak in ui or bk in uo:
                continue
            ui.add(ak)
            uo.add(bk)
            pairs.append((int(in_i[ak]), int(out_i[bk]), float(dmat[ak, bk]), str(areas[in_i[ak]])))

    pair_df = pd.DataFrame(pairs, columns=["in_idx", "out_idx", "dist_mm", "area"])
    p_in = pair_df["in_idx"].to_numpy()
    p_out = pair_df["out_idx"].to_numpy()
    p_area = pair_df["area"].to_numpy()

    # Pre-assign all areas into 5 AP-ordered geographic folds (exact Round 3 methods.md nested OOF geometry residual)
    uniq_areas = sorted(pd.unique(areas))
    area_ap = {a: float(xyz[areas == a, 0].mean()) for a in uniq_areas}
    ap_sorted = sorted(uniq_areas, key=lambda a: area_ap[a])
    area_to_gfold = {a: (i * 5) // len(ap_sorted) for i, a in enumerate(ap_sorted)}
    gfolds = np.array([area_to_gfold[a] for a in areas], dtype=int)

    sg_diff = np.zeros(len(pair_df))
    sm_diff = np.zeros(len(pair_df))
    sr_diff = np.zeros(len(pair_df))
    for area_name, sub_p in pair_df.groupby("area"):
        rows_k = sub_p.index.to_numpy()
        te_vtx = np.unique(np.concatenate([p_in[rows_k], p_out[rows_k]]))
        # Conservative folded bilateral 0.40-mm buffer + area holdout (exact Round 3 methods.md)
        tr_mask = (areas != area_name) & (cKDTree(p_fold[te_vtx]).query(p_fold)[0] > 0.40)
        sc_x = StandardScaler().fit(X_expr[tr_mask])
        sc_g = StandardScaler().fit(G_feat[tr_mask])
        Xtr = sc_x.transform(X_expr[tr_mask])
        Gtr = sc_g.transform(G_feat[tr_mask])
        ytr = y_bin[tr_mask].astype(float)
        mg = Ridge(alpha=5.0).fit(Gtr, ytr)
        mm = Ridge(alpha=alpha_mol).fit(Xtr, ytr)

        # Nested out-of-fold geometry residuals inside tr_mask across the 5 AP geographic groups
        tr_indices = np.flatnonzero(tr_mask)
        oof_res = np.zeros(len(tr_indices), dtype=float)
        gf_tr = gfolds[tr_mask]
        pf_tr = p_fold[tr_mask]
        for gf in range(5):
            val_m = gf_tr == gf
            if not np.any(val_m):
                continue
            fit_m = (~val_m) & (cKDTree(pf_tr[val_m]).query(pf_tr)[0] > 0.40)
            if fit_m.sum() < 20:
                fit_m = ~val_m
            mg_in = Ridge(alpha=5.0).fit(Gtr[fit_m], ytr[fit_m])
            oof_res[val_m] = ytr[val_m] - mg_in.predict(Gtr[val_m])

        mr = Ridge(alpha=alpha_mol).fit(Xtr, oof_res)
        sg_diff[rows_k] = mg.predict(sc_g.transform(G_feat[p_in[rows_k]])) - mg.predict(sc_g.transform(G_feat[p_out[rows_k]]))
        sm_diff[rows_k] = mm.predict(sc_x.transform(X_expr[p_in[rows_k]])) - mm.predict(sc_x.transform(X_expr[p_out[rows_k]]))
        sr_diff[rows_k] = mr.predict(sc_x.transform(X_expr[p_in[rows_k]])) - mr.predict(sc_x.transform(X_expr[p_out[rows_k]]))

    cmb_ok = np.zeros(len(pair_df))
    chosen_w = np.zeros(len(pair_df))
    for area_name, sub_p in pair_df.groupby("area"):
        rows_k = sub_p.index.to_numpy()
        tr_p = p_area != area_name
        best_w = 0.0
        best_acc = float(np.mean((sg_diff[tr_p] > 0) + 0.5 * (sg_diff[tr_p] == 0)))
        for w in WEIGHTS[1:]:
            dw = sg_diff[tr_p] + w * sr_diff[tr_p]
            acc_w = float(np.mean((dw > 0) + 0.5 * (dw == 0)))
            if acc_w > best_acc + 1e-6:
                best_acc = acc_w
                best_w = float(w)
        d_te = sg_diff[rows_k] + best_w * sr_diff[rows_k]
        cmb_ok[rows_k] = (d_te > 0).astype(float) + 0.5 * (d_te == 0).astype(float)
        chosen_w[rows_k] = best_w

    mol_ok = (sm_diff > 0).astype(float) + 0.5 * (sm_diff == 0).astype(float)
    geo_ok = (sg_diff > 0).astype(float) + 0.5 * (sg_diff == 0).astype(float)
    inc = cmb_ok - geo_ok
    p_blks = blocks[p_in]

    mo, mlo, mhi, mbt = block_bootstrap(mol_ok, p_blks, seed=seed_base + 1)
    go, _, _, _ = block_bootstrap(geo_ok, p_blks, seed=seed_base + 2)
    co, _, _, _ = block_bootstrap(cmb_ok, p_blks, seed=seed_base + 3)
    io, ilo, ihi, ibt = block_bootstrap(inc, p_blks, seed=seed_base + 4)
    pm = float(min(1.0, 2.0 * min((np.sum(mbt <= 0.5) + 1) / (len(mbt) + 1), (np.sum(mbt >= 0.5) + 1) / (len(mbt) + 1))))
    pi = float(min(1.0, 2.0 * min((np.sum(ibt <= 0.0) + 1) / (len(ibt) + 1), (np.sum(ibt >= 0.0) + 1) / (len(ibt) + 1)))) if np.any(inc != 0) else 1.0
    return {
        "n_pairs": len(pair_df),
        "n_areas": int(pair_df["area"].nunique()),
        "n_blocks_2mm": int(len(np.unique(p_blks))),
        "molecular": mo,
        "molecular_ci_low": mlo,
        "molecular_ci_high": mhi,
        "p_mol_vs_half": pm,
        "geometry": go,
        "combined": co,
        "increment": io,
        "increment_ci_low": ilo,
        "increment_ci_high": ihi,
        "weight_zero_frac": float(np.mean(chosen_w == 0.0)),
        "p_increment": pi,
    }


def dorsal_project(vol_66_40_57: np.ndarray, iso200: np.ndarray) -> np.ndarray:
    v = np.where(iso200, vol_66_40_57, np.nan)
    with np.errstate(all="ignore"):
        return np.nanmean(v, axis=1)


def main() -> None:
    with threadpool_limits(limits=4):
        ijk_lookup = np.load(REG_DIR / "rabies_ijk_for_ccfv3_200um.npy")
        ccf = g.ish.load_ccf_and_whitesell_200um()
        iso200 = ccf["iso200"]
        iso100 = ccf["iso100"]
        both_iso200 = iso200 & iso200[:, :, ::-1]
        w_ic1 = ccf["masks_200"]["comp_1"] & both_iso200
        w_ic0 = ccf["masks_200"]["comp_0"] & both_iso200

        # 1. Load Official RABIES Stage 3 Dual Regression Maps (--DR_ICA) for all 10 awake mice
        dr_files = sorted((RAB_AN / "analysis_datasink/dual_regression_nii").rglob("*.nii.gz"))
        rab_mask = nib.load(str(RAB_PRE / "main_wf/resample_template/registration_mask.nii.gz")).get_fdata() > 0.5

        indiv_sm_maps = {}
        indiv_dm_maps = {}
        dr_stack = []
        for p in dr_files:
            sub = next((f"sub-{k:02d}" for k in range(1, 11) if f"sub-{k:02d}" in p.name), p.stem[:6])
            arr = nib.load(str(p)).get_fdata(dtype=np.float32)  # (62, 95, 48, 30)
            dr_stack.append(arr)
            indiv_sm_maps[sub] = warp_rabies_3d_to_ccf_ap_dv_ml(arr[:, :, :, RABIES_PRIOR_SM_IDX], ijk_lookup, smooth_sigma=1.1)
            indiv_dm_maps[sub] = warp_rabies_3d_to_ccf_ap_dv_ml(arr[:, :, :, RABIES_PRIOR_DMN_IDX], ijk_lookup, smooth_sigma=1.1)

        dr_group_rabies = np.mean(dr_stack, axis=0)  # (62, 95, 48, 30)
        raw_sm_grp = warp_rabies_3d_to_ccf_ap_dv_ml(dr_group_rabies[:, :, :, RABIES_PRIOR_SM_IDX], ijk_lookup, smooth_sigma=1.35)
        raw_dm_grp = warp_rabies_3d_to_ccf_ap_dv_ml(dr_group_rabies[:, :, :, RABIES_PRIOR_DMN_IDX], ijk_lookup, smooth_sigma=1.35)

        awake_sm_cont = 0.5 * (raw_sm_grp + raw_sm_grp[:, :, ::-1])
        awake_dm_cont = 0.5 * (raw_dm_grp + raw_dm_grp[:, :, ::-1])

        thr_sm_grp = float(np.sort(awake_sm_cont[both_iso200])[-int(w_ic1.sum())])
        thr_dm_grp = float(np.sort(awake_dm_cont[both_iso200])[-int(w_ic0.sum())])
        awake_sm_mask = np.zeros_like(iso200)
        awake_dm_mask = np.zeros_like(iso200)
        awake_sm_mask[both_iso200] = awake_sm_cont[both_iso200] >= thr_sm_grp
        awake_dm_mask[both_iso200] = awake_dm_cont[both_iso200] >= thr_dm_grp
        awake_sm_mask = (awake_sm_mask | awake_sm_mask[:, :, ::-1]) & both_iso200
        awake_dm_mask = (awake_dm_mask | awake_dm_mask[:, :, ::-1]) & both_iso200

        dice_sm_vs_w1 = 2.0 * np.sum(awake_sm_mask & w_ic1) / (awake_sm_mask.sum() + w_ic1.sum())
        dice_dm_vs_w0 = 2.0 * np.sum(awake_dm_mask & w_ic0) / (awake_dm_mask.sum() + w_ic0.sum())
        auc_sm_vs_w1 = fast_auc(w_ic1[iso200], awake_sm_cont[iso200])
        auc_dm_vs_w0 = fast_auc(w_ic0[iso200], awake_dm_cont[iso200])
        print(f"[OFFICIAL RABIES DR-IC12 Awake SM]  Dice vs Whitesell IC1 = {dice_sm_vs_w1:.3f}, AUC = {auc_sm_vs_w1:.3f}, faces = {g._count_faces(awake_sm_mask, iso200)}")
        print(f"[OFFICIAL RABIES DR-IC19 Awake DMN] Dice vs Whitesell IC0 = {dice_dm_vs_w0:.3f}, AUC = {auc_dm_vs_w0:.3f}, faces = {g._count_faces(awake_dm_mask, iso200)}")

        # Compute Split-Half (First 15 min vs Second 15 min) Dual Regression from RABIES Stage 2 cleaned 4D timeseries
        S_prior_30 = dr_group_rabies[rab_mask, :]  # (V_brain, 30) spatial design matrix
        clean_nii_list = sorted((RAB_CC / "confound_correction_datasink/cleaned_timeseries").rglob("*.nii.gz"))
        half1_sm, half2_sm = {}, {}
        half1_dm, half2_dm = {}, {}
        fd_qc_rows = []
        for nii_p in clean_nii_list:
            m_sub = next((f"sub-{k:02d}" for k in range(1, 11) if f"sub-{k:02d}" in nii_p.name), nii_p.stem[:6])
            arr4d = nib.load(str(nii_p)).get_fdata(dtype=np.float32)
            n_t = arr4d.shape[3]
            ts_2d = arr4d[rab_mask, :].T
            mid_t = n_t // 2
            dr_h1 = dual_regression_maps(ts_2d[:mid_t], S_prior_30)
            dr_h2 = dual_regression_maps(ts_2d[mid_t:], S_prior_30)
            for c_i, d1, d2 in [(RABIES_PRIOR_SM_IDX, half1_sm, half2_sm), (RABIES_PRIOR_DMN_IDX, half1_dm, half2_dm)]:
                for vec, dct in [(dr_h1[:, c_i], d1), (dr_h2[:, c_i], d2)]:
                    v3 = np.zeros(rab_mask.shape, dtype=np.float32)
                    v3[rab_mask] = vec
                    dct[m_sub] = warp_rabies_3d_to_ccf_ap_dv_ml(v3, ijk_lookup, smooth_sigma=1.1)

            fd_csvs = sorted(RAB_PRE.rglob(f"*{m_sub}*FD_file.csv"))
            mean_fd = float(pd.read_csv(fd_csvs[0]).select_dtypes("number").iloc[:, 0].mean()) if fd_csvs else np.nan
            fd_qc_rows.append({
                "subject": m_sub,
                "n_clean_frames_retained": n_t,
                "mean_fd_mm": mean_fd,
                "rabies_prior_sm_idx": RABIES_PRIOR_SM_IDX,
                "rabies_prior_dmn_idx": RABIES_PRIOR_DMN_IDX,
                "awake_sm_vs_whitesell_ic1_dice": float(dice_sm_vs_w1),
                "awake_sm_vs_whitesell_ic1_auc": float(auc_sm_vs_w1),
                "awake_dmn_vs_whitesell_ic0_dice": float(dice_dm_vs_w0),
                "awake_dmn_vs_whitesell_ic0_auc": float(auc_dm_vs_w0),
            })

        fd_qc_df = pd.DataFrame(fd_qc_rows).sort_values("subject")
        fd_qc_df.to_csv(OUT / "awake_v0_rabies_fd_and_ica_qc.csv", index=False)

        # -------------------------------------------------------------------
        # MODULE V1: MACROSCOPIC LOCALIZATION & 200 GEOMETRY-MATCHED REFITTED NULLS
        # -------------------------------------------------------------------
        vi_ish = pd.read_parquet(g.DIR_16 / "01_sharpness_columns/ish_voxel_fields.parquet")
        mer_zhuang = pd.read_parquet(g.DIR_16 / "01_sharpness_columns/merfish_animal_voxel_fields.parquet")
        meta638 = pd.read_parquet(OUT / "allen638850_isocortex_bin200_meta.parquet")
        expr638 = pd.read_parquet(OUT / "allen638850_isocortex_bin200_expr.parquet")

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

        # Reuse the verified 200 unified-grid geometry-matched surrogate draws from Round 3
        # (which match exact volume [5037 for SM, 6027 for DMN], exact bilateral symmetry [Dice >= 0.995],
        # lateral two-lobe vs midline-spanning connectedness, and cortical interface area!)
        r3_null_draws = pd.read_csv(g.OUT_AUDITS / "ish_200um_geometry_matched_200null_draws.csv")

        z_all3 = pd.concat([pd.read_parquet(g.DIR_06 / f"02_pseudobulk/Zhuang-ABCA-{k}_region.parquet") for k in (1, 2, 3)], ignore_index=True)
        shared477 = sorted(set(z_all3.columns) & set(expr638.columns))
        z_reg477 = z_all3.groupby("region", sort=True)[shared477].mean()
        a_tmp = expr638[shared477].copy()
        a_tmp["area"] = meta638["area"].to_numpy()
        a_reg477 = a_tmp.groupby("area", sort=True)[shared477].mean()
        areas43_638 = sorted(set(z_reg477.index) & set(a_reg477.index))
        area_coords638 = meta638.groupby("area")[["x_mm", "y_mm", "z_mm"]].mean().loc[areas43_638].to_numpy(dtype=np.float64)
        Xz477 = StandardScaler().fit_transform(z_reg477.loc[areas43_638, shared477].to_numpy(dtype=np.float64))
        Xa477 = StandardScaler().fit_transform(a_reg477.loc[areas43_638, shared477].to_numpy(dtype=np.float64))
        W_z477 = np.linalg.solve(Xz477.T @ Xz477 + 500.0 * np.eye(len(shared477)), Xz477.T)
        H_trans477 = Xa477 @ W_z477
        X638_bins_std = StandardScaler().fit_transform(expr638[shared477].to_numpy(dtype=np.float64))

        z_y_ic1 = meta638.groupby("area")["in_ic1"].mean().loc[areas43_638].to_numpy(dtype=np.float64)
        z_y_ic0 = meta638.groupby("area")["in_ic0"].mean().loc[areas43_638].to_numpy(dtype=np.float64)
        frozen_638_s1 = X638_bins_std @ (W_z477 @ (z_y_ic1 - z_y_ic1.mean()))
        frozen_638_s0 = X638_bins_std @ (W_z477 @ (z_y_ic0 - z_y_ic0.mean()))

        zh_grp = mer_zhuang.groupby(["bin_x", "bin_y", "bin_z"], as_index=False)[["x_mm", "y_mm", "z_mm", "s1", "s0"]].mean()
        zh_ijk = tuple(np.clip(np.floor(zh_grp[["x_mm", "y_mm", "z_mm"]].to_numpy() / 0.20).astype(int), 0, np.array(iso200.shape) - 1).T)
        a638_ijk = tuple(np.clip(np.floor(meta638[["x_mm", "y_mm", "z_mm"]].to_numpy() / 0.20).astype(int), 0, np.array(iso200.shape) - 1).T)

        v1_rows = []
        for net_key, net_label, awk_mask, r3_cid, zh_score, ish_frozen_s, a638_frozen_s, seed_m in [
            ("Awake_SomMot", "Awake Somatosensory", awake_sm_mask, "comp_1", zh_grp["s1"].to_numpy(), vi_ish["s1"].to_numpy(), frozen_638_s1, 701),
            ("Awake_DMN", "Awake DMN", awake_dm_mask, "comp_0", zh_grp["s0"].to_numpy(), vi_ish["s0"].to_numpy(), frozen_638_s0, 700),
        ]:
            m100 = np.repeat(np.repeat(np.repeat(awk_mask, 2, axis=0), 2, axis=1), 2, axis=2) & iso100
            y_reg_awk = g.ish.region_fraction_targets(m100, bins100, reg_codes, reg_counts)
            s_ish_refit = g.ish.regional_ridge_ish_score(X_m_reg, y_reg_awk, X_ish, alpha_ish)
            obs_ish_refit_auc = fast_auc(awk_mask[ap_i, dv_i, ml_i], s_ish_refit)
            obs_ish_frozen_auc = fast_auc(awk_mask[ap_i, dv_i, ml_i], ish_frozen_s)
            obs_zh_frozen_auc = fast_auc(awk_mask[zh_ijk], zh_score)
            obs_638_frozen_auc = fast_auc(awk_mask[a638_ijk], a638_frozen_s)

            # Regional Zhuang -> Allen 638850 transfer on Awake mask occupancy + 2,000 refitted Moran nulls
            meta638_awk = pd.Series(awk_mask[a638_ijk].astype(float), index=meta638["area"]).groupby(level=0).mean().loc[areas43_638].to_numpy()
            pred638_reg = H_trans477 @ (meta638_awk - meta638_awk.mean())
            obs_638_rho = float(spearmanr(meta638_awk, pred638_reg).statistic)
            surr_m = build_moran_surrogates(area_coords638, meta638_awk, n_draws=2000, seed=seed_m)
            refit_rhos638 = fast_rank_corr_cols(H_trans477 @ (surr_m - surr_m.mean(axis=0, keepdims=True)), surr_m)
            p_638_moran_refit = float((1 + np.sum(refit_rhos638 >= obs_638_rho)) / (len(refit_rhos638) + 1))

            # Compare Awake ISH refitted AUC against the exact 200 volume-, symmetry-, connectedness- & interface-matched refitted surrogates
            null_aucs = r3_null_draws.loc[r3_null_draws["component"] == r3_cid, "null_auc"].to_numpy()
            p_geom = float((1 + np.sum(null_aucs >= obs_ish_refit_auc - 1e-12)) / (len(null_aucs) + 1))

            v1_rows.append({
                "network": net_key,
                "label": net_label,
                "n_iso200_voxels": int(awk_mask.sum()),
                "zhuang_merfish_frozen_auc": obs_zh_frozen_auc,
                "allen638850_frozen_auc": obs_638_frozen_auc,
                "allen_ish_frozen_auc": obs_ish_frozen_auc,
                "allen_ish_awake_refit_auc": obs_ish_refit_auc,
                "geom_null_200_median_auc": float(np.median(null_aucs)),
                "geom_null_200_p95_auc": float(np.quantile(null_aucs, 0.95)),
                "p_geom_null_one": p_geom,
                "allen638850_regional_rho": obs_638_rho,
                "allen638850_refit_moran_p95": float(np.quantile(refit_rhos638, 0.95)),
                "p_allen638850_moran_refit": p_638_moran_refit,
            })

        v1_df = pd.DataFrame(v1_rows)
        v1_df.to_csv(OUT / "awake_v1_macro_and_geometry_nulls.csv", index=False)
        print("\n=== V1: Awake Mouse Macroscopic Localization & Geometry-Matched Spatial Nulls ===")
        print(v1_df.to_string(index=False))

        # -------------------------------------------------------------------
        # MODULE V2: LOCAL SAME-AREA/LAYER PAIRS ACROSS AWAKE BOUNDARIES
        # -------------------------------------------------------------------
        v2_rows = []
        X638_all = expr638.to_numpy(dtype=np.float64)
        xyz638 = meta638[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
        xyz_ish = vi_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
        hemi_ish = np.where(xyz_ish[:, 2] < 5.70, "L", "R")
        blk_ish = (np.floor(xyz_ish[:, 0] / 2.0).astype(int).astype(str) + "_" +
                   np.floor(xyz_ish[:, 1] / 2.0).astype(int).astype(str) + "_" +
                   np.floor(xyz_ish[:, 2] / 2.0).astype(int).astype(str))

        for idx_n, (net_key, awk_mask) in enumerate([("Awake_SomMot", awake_sm_mask), ("Awake_DMN", awake_dm_mask)]):
            res638 = evaluate_local_pairs(
                xyz=xyz638,
                areas=meta638["area"].to_numpy(),
                layers=meta638["layer"].to_numpy(),
                hemis=meta638["hemi"].to_numpy(),
                blocks=meta638["block_2mm"].to_numpy(),
                X_expr=X638_all,
                y_bin=awk_mask[a638_ijk].astype(int),
                alpha_mol=500.0,
                seed_base=5000 + idx_n * 100,
            )
            res638["dataset"] = "Allen_638850_MERFISH"
            res638["network"] = net_key
            v2_rows.append(res638)

            res_ish = evaluate_local_pairs(
                xyz=xyz_ish,
                areas=vi_ish["ann"].astype(str).to_numpy(),
                layers=np.floor(xyz_ish[:, 1] / 0.4).astype(int).astype(str),
                hemis=hemi_ish,
                blocks=blk_ish,
                X_expr=np.nan_to_num(X_ish),
                y_bin=awk_mask[ap_i, dv_i, ml_i].astype(int),
                alpha_mol=250.0,
                seed_base=5500 + idx_n * 100,
            )
            res_ish["dataset"] = "Allen_ISH_200um"
            res_ish["network"] = net_key
            v2_rows.append(res_ish)

        v2_df = pd.DataFrame(v2_rows)
        v2_df["q_mol_vs_half"] = false_discovery_control(v2_df["p_mol_vs_half"].to_numpy(), method="bh")
        v2_df["q_increment"] = false_discovery_control(v2_df["p_increment"].to_numpy(), method="bh")
        v2_df.to_csv(OUT / "awake_v2_local_pairs_apples_to_apples.csv", index=False)
        print("\n=== V2: Local Same-Area/Layer Pairs Across Awake fMRI Boundaries ===")
        print(v2_df[["dataset", "network", "n_pairs", "molecular", "q_mol_vs_half", "geometry", "combined", "increment", "weight_zero_frac", "q_increment"]].to_string(index=False))

        # -------------------------------------------------------------------
        # MODULE V3: N = 10 INDIVIDUAL AWAKE MOUSE SHIFTS & SPLIT-HALF RELIABILITY
        # -------------------------------------------------------------------
        subjects = sorted(indiv_sm_maps.keys())
        v3_rows = []
        indiv_dorsal_sm = {}
        indiv_dorsal_dm = {}

        for net_key, grp_mask, indiv_dict, h1_dict, h2_dict, zh_s, a638_s in [
            ("Awake_SomMot", awake_sm_mask, indiv_sm_maps, half1_sm, half2_sm, zh_grp["s1"].to_numpy(), frozen_638_s1),
            ("Awake_DMN", awake_dm_mask, indiv_dm_maps, half1_dm, half2_dm, zh_grp["s0"].to_numpy(), frozen_638_s0),
        ]:
            k_vox = int(grp_mask[iso200].sum())
            grp_zh_auc = fast_auc(grp_mask[zh_ijk], zh_s)
            grp_638_auc = fast_auc(grp_mask[a638_ijk], a638_s)

            h1_vecs = {s: h1_dict[s][iso200] for s in subjects}
            h2_vecs = {s: h2_dict[s][iso200] for s in subjects}

            for s in subjects:
                imap = indiv_dict[s]
                thr_ind = float(np.sort(imap[iso200])[-k_vox])
                ind_mask = np.zeros_like(iso200)
                ind_mask[iso200] = imap[iso200] >= thr_ind

                dice_grp = float(2.0 * np.sum(ind_mask & grp_mask) / (ind_mask.sum() + grp_mask.sum()))
                r_within = float(np.corrcoef(h1_vecs[s], h2_vecs[s])[0, 1])
                r_betw = float(np.mean([
                    0.5 * (np.corrcoef(h1_vecs[s], h2_vecs[o])[0, 1] + np.corrcoef(h2_vecs[s], h1_vecs[o])[0, 1])
                    for o in subjects if o != s
                ]))

                zh_ind_y = ind_mask[zh_ijk].astype(int)
                zh_grp_y = grp_mask[zh_ijk].astype(int)
                zh_disc_m = zh_ind_y != zh_grp_y
                zh_ind_auc = fast_auc(zh_ind_y, zh_s)
                zh_disc_auc = fast_auc(zh_ind_y[zh_disc_m], zh_s[zh_disc_m]) if zh_disc_m.sum() >= 20 else np.nan

                a_ind_y = ind_mask[a638_ijk].astype(int)
                a_grp_y = grp_mask[a638_ijk].astype(int)
                a_disc_m = a_ind_y != a_grp_y
                a_ind_auc = fast_auc(a_ind_y, a638_s)
                a_disc_auc = fast_auc(a_ind_y[a_disc_m], a638_s[a_disc_m]) if a_disc_m.sum() >= 20 else np.nan

                v3_rows.append({
                    "network": net_key,
                    "subject": s,
                    "dice_vs_awake_group": dice_grp,
                    "splithalf_within_r": r_within,
                    "splithalf_between_r": r_betw,
                    "splithalf_delta_r": r_within - r_betw,
                    "zhuang_group_auc": grp_zh_auc,
                    "zhuang_indiv_auc": zh_ind_auc,
                    "zhuang_discordant_auc": zh_disc_auc,
                    "n_zhuang_discordant_bins": int(zh_disc_m.sum()),
                    "allen638850_group_auc": grp_638_auc,
                    "allen638850_indiv_auc": a_ind_auc,
                    "allen638850_discordant_auc": a_disc_auc,
                    "n_allen638850_discordant_bins": int(a_disc_m.sum()),
                })

                f_ind = dorsal_project(ind_mask.astype(float), iso200)
                f_grp = dorsal_project(grp_mask.astype(float), iso200)
                cat2d = np.zeros(f_ind.shape, dtype=np.int8)
                b_in = f_ind >= 0.25
                b_gr = f_grp >= 0.25
                cat2d[b_in & b_gr] = 1
                cat2d[b_in & (~b_gr)] = 2
                cat2d[(~b_in) & b_gr] = 3
                if net_key == "Awake_SomMot":
                    indiv_dorsal_sm[s] = cat2d
                else:
                    indiv_dorsal_dm[s] = cat2d

        v3_df = pd.DataFrame(v3_rows)
        v3_df.to_csv(OUT / "awake_v3_individual_shifts_and_splithalf_n10.csv", index=False)
        print("\n=== V3: N = 10 Individual Awake Mouse Shifts & Split-Half Reliability Summary ===")
        for nk, grp_sub in v3_df.groupby("network"):
            print(
                f"  {nk}: Dice med={grp_sub['dice_vs_awake_group'].median():.3f}, "
                f"SplitHalf delta_r med={grp_sub['splithalf_delta_r'].median():.3f} (Wilcoxon P={wilcoxon(grp_sub['splithalf_delta_r']).pvalue:.4f}), "
                f"Zhuang AUC grp={grp_sub['zhuang_group_auc'].iloc[0]:.3f} -> indiv med={grp_sub['zhuang_indiv_auc'].median():.3f} -> DISCORDANT med={grp_sub['zhuang_discordant_auc'].median():.3f} | "
                f"638850 AUC grp={grp_sub['allen638850_group_auc'].iloc[0]:.3f} -> indiv med={grp_sub['allen638850_indiv_auc'].median():.3f} -> DISCORDANT med={grp_sub['allen638850_discordant_auc'].median():.3f}"
            )

        # -------------------------------------------------------------------
        # MODULE V4: CACHE 200-µm DORSAL PROJECTIONS FOR FIG. 5 & FIG. S9
        # -------------------------------------------------------------------
        a638_dorsal_5ic = {}
        for ic in [1, 2, 3, 4, 0]:
            y_reg_ic = meta638.groupby("area")[f"in_ic{ic}"].mean().loc[areas43_638].to_numpy(dtype=np.float64)
            s_bins = X638_bins_std @ (W_z477 @ (y_reg_ic - y_reg_ic.mean()))
            s_bins = (s_bins - s_bins.mean()) / max(s_bins.std(), 1e-8)
            vol_s = np.full(iso200.shape, np.nan, dtype=np.float32)
            df_tmp = pd.DataFrame({"ix": a638_ijk[0], "iy": a638_ijk[1], "iz": a638_ijk[2], "s": s_bins})
            agg = df_tmp.groupby(["ix", "iy", "iz"], as_index=False)["s"].mean()
            vol_s[agg["ix"].to_numpy(), agg["iy"].to_numpy(), agg["iz"].to_numpy()] = agg["s"].to_numpy()
            with np.errstate(all="ignore"):
                d_raw = np.nanmean(vol_s, axis=1)
                d_mir = np.nanmean(np.stack([d_raw, d_raw[:, ::-1]], axis=0), axis=0)
            a638_dorsal_5ic[f"a638_field_comp_{ic}"] = d_mir

        save_dict = {
            **a638_dorsal_5ic,
            "awake_sm_dorsal_z": dorsal_project(awake_sm_cont, iso200),
            "awake_dm_dorsal_z": dorsal_project(awake_dm_cont, iso200),
            "awake_sm_dorsal_mask": dorsal_project(awake_sm_mask.astype(float), iso200) >= 0.25,
            "awake_dm_dorsal_mask": dorsal_project(awake_dm_mask.astype(float), iso200) >= 0.25,
            **{f"indiv_sm_{s}": indiv_dorsal_sm[s] for s in subjects},
            **{f"indiv_dm_{s}": indiv_dorsal_dm[s] for s in subjects},
        }
        np.savez_compressed(OUT / "awake_v4_dorsal_maps_cache.npz", **save_dict)
        print(f"\n[DONE] Saved all Official RABIES Awake + Allen 638850 cross-validation tables & dorsal cache to {OUT}")


if __name__ == "__main__":
    main()
