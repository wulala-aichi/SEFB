"""v7 Methodological Hardening — Step 2 (Addresses Review #2):
  2A) Restores the EXACT Round 3 Local-Pair Protocol across BOTH Allen 638850 AND Allen ISH:
      - Fixes the ISH area/layer bug: replaces 235 leaf CCF structure IDs & DV-slicing `y/0.4`
        with the EXACT 43 parent cortical areas, 6 histological layers (L1..L6b), and harmonic
        cortical depth [0, 1] from Round 3 `endpoint_atlas.csv.gz`!
      - Transfers harmonic cortical depth to Allen 638850 bins via nearest CCFv3 cortical voxel.
      - Enforces ALL Round 3 endpoint constraints: same area, same histological layer, same hemi,
        both endpoints within 0.60 mm of 3D boundary (|SDF| <= 0.60 mm), Euclidean dist <= 0.60 mm,
        |depth_in - depth_out| <= 0.15, and |abs(SDF_in) - abs(SDF_out)| <= 0.20 mm, greedy matched
        by normalized sum of (dist, depth_diff, sdf_diff)!
      - Reports non-degenerate Residual-Only Expr accuracy [95% CI], Fixed-w=0.125 increment [95% CI],
        post-hoc one-sided upper-bound P (< +2 pp), and Nested increment + w=0 fraction.
  2B) Boundary-Jitter & Split-Half Label-Precision Noise Ceiling Analysis:
      - Directly quantifies how much EPI resolution / registration jitter (random 3D boundary shifts
        of 0.20 mm and 0.40 mm = 1-2 voxels, 50 Monte Carlo draws) AND Awake Half-1 vs Half-2
        split-half boundary noise degrade local-pair concordance!
      - Compares observed coordinate accuracy & residual expression accuracy directly against the
        empirical label-precision noise ceiling!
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
from scipy.ndimage import distance_transform_edt, gaussian_filter, shift
from scipy.spatial import cKDTree
from scipy.stats import false_discovery_control
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dmn_boundary_scientific_review"))
sys.path.insert(0, str(ROOT / "mouse_external_validation/analysis"))
sys.path.insert(0, str(ROOT / "v5_major_revision_analyses"))
sys.path.insert(0, str(ROOT / "v6_targeted_revision_analyses"))

import run_ic1_ic0_amplitude_width_and_geometry_null as g  # noqa: E402
from run_awake_rabies_cross_validation import (  # noqa: E402
    RABIES_PRIOR_DMN_IDX,
    RABIES_PRIOR_SM_IDX,
    build_round3_geometry_features,
    dual_regression_maps,
    warp_rabies_3d_to_ccf_ap_dv_ml,
)
from v5_step2_strictly_nested_local_pairs import (  # noqa: E402
    WEIGHTS,
    block_bootstrap_and_signflip,
    make_folded_2mm_blocks,
)
from v6_step3_local_pairs_resid_posctrl_tost import block_bootstrap_ci_and_tost  # noqa: E402

EXT_DIR = ROOT / "mouse_external_validation"
EXT_OUT = EXT_DIR / "analysis"
RAB_PRE = EXT_DIR / "rabies_outputs/preprocess"
RAB_CC = EXT_DIR / "rabies_outputs/confound_correction"
RAB_AN = EXT_DIR / "rabies_outputs/analysis"
REG_DIR = EXT_OUT / "ccfv3_reg"
V7_OUT = ROOT / "v7_methodological_hardening"
V7_OUT.mkdir(parents=True, exist_ok=True)


def compute_3d_abs_sdf_mm(mask_3d: np.ndarray, iso200: np.ndarray) -> np.ndarray:
    """Unsigned 3D Euclidean distance (mm) to the cortical boundary of mask_3d."""
    d_out = distance_transform_edt(~mask_3d) * 0.20
    d_in = distance_transform_edt(mask_3d | (~iso200)) * 0.20
    return np.where(mask_3d, d_in, d_out)


def build_exact_r3_pairs(
    xyz: np.ndarray,
    areas: np.ndarray,
    layers: np.ndarray,
    hemis: np.ndarray,
    depths: np.ndarray,
    abs_sdf: np.ndarray,
    y_bin: np.ndarray,
) -> pd.DataFrame:
    """Exact Round 3 methods.md local-pair matcher:
    same area, same histological layer, same hemisphere; both endpoints |SDF| <= 0.60 mm;
    Euclidean dist <= 0.60 mm; |depth_in - depth_out| <= 0.15; |abs_sdf_in - abs_sdf_out| <= 0.20 mm;
    greedy matching minimizing normalized sum (dist/0.60 + d_depth/0.15 + d_sdf/0.20).
    """
    near_bnd = np.isfinite(depths) & np.isfinite(abs_sdf) & (abs_sdf <= 0.60)
    strata = pd.Series(areas).astype(str) + "|" + pd.Series(layers).astype(str) + "|" + pd.Series(hemis).astype(str)
    pairs = []
    for _, grp_idx in strata.groupby(strata).groups.items():
        idx_arr = np.asarray(grp_idx, dtype=int)
        idx_arr = idx_arr[near_bnd[idx_arr]]
        in_i = idx_arr[y_bin[idx_arr] == 1]
        out_i = idx_arr[y_bin[idx_arr] == 0]
        if len(in_i) == 0 or len(out_i) == 0:
            continue
        dmat = np.linalg.norm(xyz[in_i, None, :] - xyz[None, out_i, :], axis=-1)
        dd = np.abs(depths[in_i, None] - depths[None, out_i])
        ds = np.abs(abs_sdf[in_i, None] - abs_sdf[None, out_i])
        ok = (dmat <= 0.60) & (dd <= 0.15) & (ds <= 0.20)
        cand = np.argwhere(ok)
        if len(cand) == 0:
            continue
        cost = dmat[cand[:, 0], cand[:, 1]] / 0.60 + dd[cand[:, 0], cand[:, 1]] / 0.15 + ds[cand[:, 0], cand[:, 1]] / 0.20
        order = np.lexsort((cand[:, 1], cand[:, 0], cost))
        ui, uo = set(), set()
        for o in order:
            ak, bk = int(cand[o, 0]), int(cand[o, 1])
            if ak in ui or bk in uo:
                continue
            ui.add(ak)
            uo.add(bk)
            pairs.append((int(in_i[ak]), int(out_i[bk]), float(dmat[ak, bk]), float(dd[ak, bk]), float(ds[ak, bk]), str(areas[in_i[ak]])))
    return pd.DataFrame(pairs, columns=["in_idx", "out_idx", "dist_mm", "depth_diff", "sdf_diff_mm", "area"])


def eval_r3_strictly_nested(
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
) -> tuple[dict, pd.DataFrame]:
    t0 = time.time()
    p_fold, G_base = build_round3_geometry_features(xyz)
    # Exact Round 3 methods.md geometry baseline includes cortical depth alongside folded XYZ + 45 RBFs!
    G_feat = np.column_stack([G_base, np.nan_to_num(depths, nan=0.5)])
    pair_df = build_exact_r3_pairs(xyz, areas, layers, hemis, depths, abs_sdf, y_bin)
    p_in = pair_df["in_idx"].to_numpy()
    p_out = pair_df["out_idx"].to_numpy()
    p_area = pair_df["area"].to_numpy()

    uniq_areas = sorted(pd.unique(areas))
    area_ap = {a: float(xyz[areas == a, 0].mean()) for a in uniq_areas}
    ap_sorted = sorted(uniq_areas, key=lambda a: area_ap[a])
    area_to_gfold = {a: (i * 5) // len(ap_sorted) for i, a in enumerate(ap_sorted)}
    gfolds = np.array([area_to_gfold[a] for a in areas], dtype=int)

    n_pairs = len(pair_df)
    sg_diff = np.zeros(n_pairs, dtype=float)
    sm_diff = np.zeros(n_pairs, dtype=float)
    sr_diff = np.zeros(n_pairs, dtype=float)
    chosen_w = np.zeros(n_pairs, dtype=float)

    for area_name, sub_p in pair_df.groupby("area", sort=True):
        rows_k = sub_p.index.to_numpy()
        te_vtx = np.unique(np.concatenate([p_in[rows_k], p_out[rows_k]]))
        outer_tr_mask = (areas != area_name) & (cKDTree(p_fold[te_vtx]).query(p_fold)[0] > 0.40)

        # Strictly nested inner-CV weight selection inside outer_tr_mask ONLY
        inner_pair_rows = np.flatnonzero(outer_tr_mask[p_in] & outer_tr_mask[p_out])
        val_sg_list, val_sr_list = [], []
        n_valid_folds, n_valid_areas = 0, set()
        if len(inner_pair_rows) >= 10:
            inner_pair_gf = gfolds[p_in[inner_pair_rows]]
            for gf_val in range(5):
                vp_sel = inner_pair_rows[inner_pair_gf == gf_val]
                if len(vp_sel) == 0:
                    continue
                val_vtx = np.unique(np.concatenate([p_in[vp_sel], p_out[vp_sel]]))
                inner_tr_mask = outer_tr_mask & (gfolds != gf_val) & (cKDTree(p_fold[val_vtx]).query(p_fold)[0] > 0.40)
                if inner_tr_mask.sum() < 50:
                    continue
                sc_x_in = StandardScaler().fit(X_expr[inner_tr_mask])
                sc_g_in = StandardScaler().fit(G_feat[inner_tr_mask])
                X_in, G_in, y_in = sc_x_in.transform(X_expr[inner_tr_mask]), sc_g_in.transform(G_feat[inner_tr_mask]), y_bin[inner_tr_mask].astype(float)
                pf_in, gf_in = p_fold[inner_tr_mask], gfolds[inner_tr_mask]
                mg_in = Ridge(alpha=5.0).fit(G_in, y_in)
                oof_in = np.zeros(len(y_in), dtype=float)
                for gf_sub in range(5):
                    if gf_sub == gf_val:
                        continue
                    sv = gf_in == gf_sub
                    if not np.any(sv):
                        continue
                    sf = (~sv) & (cKDTree(pf_in[sv]).query(pf_in)[0] > 0.40)
                    if sf.sum() < 20:
                        sf = ~sv
                    oof_in[sv] = y_in[sv] - Ridge(alpha=5.0).fit(G_in[sf], y_in[sf]).predict(G_in[sv])
                mr_in = Ridge(alpha=alpha_mol).fit(X_in, oof_in)
                val_sg_list.append(mg_in.predict(sc_g_in.transform(G_feat[p_in[vp_sel]])) - mg_in.predict(sc_g_in.transform(G_feat[p_out[vp_sel]])))
                val_sr_list.append(mr_in.predict(sc_x_in.transform(X_expr[p_in[vp_sel]])) - mr_in.predict(sc_x_in.transform(X_expr[p_out[vp_sel]])))
                n_valid_folds += 1
                n_valid_areas.update(p_area[vp_sel].tolist())

        best_w = 0.0
        if n_valid_folds >= 2 and len(n_valid_areas) >= 2 and sum(len(v) for v in val_sg_list) >= 10:
            v_sg, v_sr = np.concatenate(val_sg_list), np.concatenate(val_sr_list)
            best_acc = float(np.mean((v_sg > 0) + 0.5 * (v_sg == 0)))
            for w in WEIGHTS[1:]:
                dw = v_sg + w * v_sr
                acc_w = float(np.mean((dw > 0) + 0.5 * (dw == 0)))
                if acc_w > best_acc + 1e-12:
                    best_acc, best_w = acc_w, float(w)

        sc_x = StandardScaler().fit(X_expr[outer_tr_mask])
        sc_g = StandardScaler().fit(G_feat[outer_tr_mask])
        Xtr, Gtr, ytr = sc_x.transform(X_expr[outer_tr_mask]), sc_g.transform(G_feat[outer_tr_mask]), y_bin[outer_tr_mask].astype(float)
        pf_tr, gf_tr = p_fold[outer_tr_mask], gfolds[outer_tr_mask]
        mg = Ridge(alpha=5.0).fit(Gtr, ytr)
        mm = Ridge(alpha=alpha_mol).fit(Xtr, ytr)
        oof = np.zeros(len(ytr), dtype=float)
        for gf in range(5):
            vm = gf_tr == gf
            if not np.any(vm):
                continue
            fm = (~vm) & (cKDTree(pf_tr[vm]).query(pf_tr)[0] > 0.40)
            if fm.sum() < 20:
                fm = ~vm
            oof[vm] = ytr[vm] - Ridge(alpha=5.0).fit(Gtr[fm], ytr[fm]).predict(Gtr[vm])
        mr = Ridge(alpha=alpha_mol).fit(Xtr, oof)

        sg_diff[rows_k] = mg.predict(sc_g.transform(G_feat[p_in[rows_k]])) - mg.predict(sc_g.transform(G_feat[p_out[rows_k]]))
        sm_diff[rows_k] = mm.predict(sc_x.transform(X_expr[p_in[rows_k]])) - mm.predict(sc_x.transform(X_expr[p_out[rows_k]]))
        sr_diff[rows_k] = mr.predict(sc_x.transform(X_expr[p_in[rows_k]])) - mr.predict(sc_x.transform(X_expr[p_out[rows_k]]))
        chosen_w[rows_k] = best_w

    mol_ok = (sm_diff > 0).astype(float) + 0.5 * (sm_diff == 0).astype(float)
    geo_ok = (sg_diff > 0).astype(float) + 0.5 * (sg_diff == 0).astype(float)
    res_ok = (sr_diff > 0).astype(float) + 0.5 * (sr_diff == 0).astype(float)
    cmb_nest = ((sg_diff + chosen_w * sr_diff) > 0).astype(float) + 0.5 * ((sg_diff + chosen_w * sr_diff) == 0).astype(float)
    cmb_fix = ((sg_diff + 0.125 * sr_diff) > 0).astype(float) + 0.5 * ((sg_diff + 0.125 * sr_diff) == 0).astype(float)
    inc_nest = cmb_nest - geo_ok
    inc_fix = cmb_fix - geo_ok

    p_blks = make_folded_2mm_blocks(0.5 * (xyz[p_in] + xyz[p_out]))
    mo, mlo, mhi, pm = block_bootstrap_and_signflip(mol_ok, p_blks, null_center=0.5, seed=seed_base + 1)
    go, _, _, _ = block_bootstrap_and_signflip(geo_ok, p_blks, null_center=0.5, seed=seed_base + 2)
    ro, rlo, rhi, pr = block_bootstrap_and_signflip(res_ok, p_blks, null_center=0.5, seed=seed_base + 3)
    in_o, in_lo, in_hi, p_in_v = block_bootstrap_and_signflip(inc_nest, p_blks, null_center=0.0, seed=seed_base + 4)
    if_o, if_lo, if_hi, p_if_v = block_bootstrap_and_signflip(inc_fix, p_blks, null_center=0.0, seed=seed_base + 5)
    _, _, _, p_noninf_2pp = block_bootstrap_ci_and_tost(inc_fix, p_blks, upper_bound=0.02, seed=seed_base + 6)

    print(
        f"  [R3-Exact {label}] n={n_pairs} ({int(pair_df['area'].nunique())} parent areas, {len(np.unique(p_blks))} blks) | "
        f"Mol={mo*100:.1f}% | Geo={go*100:.1f}% | Resid={ro*100:.1f}% [{rlo*100:.1f},{rhi*100:.1f}] P={pr:.4f} | "
        f"FixW(0.125)={if_o*100:+.2f}pp [{if_lo*100:+.2f},{if_hi*100:+.2f}] (NonInf<+2pp P={p_noninf_2pp:.4f}) | "
        f"Nest={in_o*100:+.2f}pp (w=0:{np.mean(chosen_w==0)*100:.0f}%) ({time.time()-t0:.1f}s)",
        flush=True,
    )
    res = {
        "task": label, "n_pairs": int(n_pairs), "n_parent_areas": int(pair_df["area"].nunique()),
        "n_folded_blocks_2mm": int(len(np.unique(p_blks))),
        "med_dist_mm": float(pair_df["dist_mm"].median()), "med_depth_diff": float(pair_df["depth_diff"].median()),
        "med_sdf_diff_mm": float(pair_df["sdf_diff_mm"].median()),
        "molecular": mo, "mol_ci_lo": mlo, "mol_ci_hi": mhi, "p_mol_vs_half": pm,
        "geometry": go, "resid_only_acc": ro, "resid_ci_lo": rlo, "resid_ci_hi": rhi, "p_resid_vs_half": pr,
        "fixed_w_inc_pp": if_o * 100.0, "fixed_w_ci_lo_pp": if_lo * 100.0, "fixed_w_ci_hi_pp": if_hi * 100.0,
        "p_fixed_w_vs_0": p_if_v, "p_noninf_lt_2pp": p_noninf_2pp,
        "nested_inc_pp": in_o * 100.0, "nested_ci_lo_pp": in_lo * 100.0, "nested_ci_hi_pp": in_hi * 100.0,
        "p_nested_vs_0": p_in_v, "weight_zero_frac": float(np.mean(chosen_w == 0.0)),
    }
    return res, pair_df


def main() -> None:
    with threadpool_limits(limits=4):
        print("=== v7 Step 2: Exact Round 3 Depth+SDF Matching, True 43-Area/6-Layer ISH Fix & Jitter Noise Ceiling ===", flush=True)
        # Load Round 3 endpoint_atlas (true 43 cortical parent areas, 6 histological layers, harmonic depth [0,1])
        ea = pd.read_csv(ROOT / "dmn_next_priority_analyses_outputs/P0_publication/16_falsifiable_boundary_tests/02_local_discrimination/endpoint_atlas.csv.gz")
        ea_ish = ea[ea["platform"] == "ISH"].reset_index(drop=True)
        ea_tree = cKDTree(ea_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(float))

        # Load Allen 638850 & transfer harmonic depth from Round 3 cortical atlas
        meta638 = pd.read_parquet(EXT_OUT / "allen638850_isocortex_bin200_meta.parquet")
        expr638 = pd.read_parquet(EXT_OUT / "allen638850_isocortex_bin200_expr.parquet")
        X638 = expr638.to_numpy(dtype=np.float64)
        xyz638 = meta638[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
        d_ea, nn_ea = ea_tree.query(xyz638)
        depth638 = np.where(d_ea <= 0.35, ea_ish["depth"].to_numpy(float)[nn_ea], np.nan)
        areas638, layers638, hemis638 = meta638["area"].to_numpy(), meta638["layer"].to_numpy(), meta638["hemi"].to_numpy()

        # Load CCFv3 200-um & Whitesell + Awake masks
        ccf = g.ish.load_ccf_and_whitesell_200um()
        iso200 = ccf["iso200"]
        both_iso200 = iso200 & iso200[:, :, ::-1]
        ijk_lookup = np.load(REG_DIR / "rabies_ijk_for_ccfv3_200um.npy")
        dr_files = sorted((RAB_AN / "analysis_datasink/dual_regression_nii").rglob("*.nii.gz"))
        dr_group = np.mean([nib.load(str(p)).get_fdata(dtype=np.float32) for p in dr_files], axis=0)

        w_masks = {f"IC{ic}": (ccf["masks_200"][f"comp_{ic}"] & both_iso200) for ic in [1, 2, 3, 4, 0]}
        awake_masks = {}
        awake_cont = {}
        for nk, ci, wkey in [("Awake_SomMot", RABIES_PRIOR_SM_IDX, "IC1"), ("Awake_DMN", RABIES_PRIOR_DMN_IDX, "IC0")]:
            raw = warp_rabies_3d_to_ccf_ap_dv_ml(dr_group[:, :, :, ci], ijk_lookup, smooth_sigma=1.35)
            cont = 0.5 * (raw + raw[:, :, ::-1])
            awake_cont[nk] = cont
            mk = np.zeros_like(iso200)
            mk[both_iso200] = cont[both_iso200] >= float(np.sort(cont[both_iso200])[-int(w_masks[wkey].sum())])
            awake_masks[nk] = (mk | mk[:, :, ::-1]) & both_iso200

        a638_ijk = tuple(np.clip(np.floor(xyz638 / 0.20).astype(int), 0, np.array(iso200.shape) - 1).T)

        # Load Allen ISH 200-um & align cleanly to Round 3 true 43 parent areas + 6 histological layers + harmonic depth!
        vi_ish = pd.read_parquet(g.DIR_16 / "01_sharpness_columns/ish_voxel_fields.parquet")
        dl_df = pd.read_csv(g.ISH_VOX_DIR / "allen_ish_200um_download_audit.csv")
        X_ish_all, _, vox_coords, _ = g.ish.build_ish_200um_cortical_matrix(dl_df, iso200)
        ap_i, dv_i, ml_i = vox_coords[:, 0], vox_coords[:, 1], vox_coords[:, 2]
        xyz_ish_all = vi_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
        d_ish, nn_ish = ea_tree.query(xyz_ish_all)
        ok_ish = d_ish <= 0.15  # exact 200-um voxel match to Round 3 endpoint_atlas!
        print(f"  Aligned ISH to true 43-area / 6-layer Round 3 endpoint_atlas: {ok_ish.sum()}/{len(ok_ish)} voxels ({ea_ish['region'].nunique()} parent areas, {ea_ish['layer'].nunique()} layers)", flush=True)

        xyz_ish = xyz_ish_all[ok_ish]
        X_ish = np.nan_to_num(X_ish_all[ok_ish])
        areas_ish = ea_ish["region"].to_numpy()[nn_ish[ok_ish]]
        layers_ish = ea_ish["layer"].to_numpy()[nn_ish[ok_ish]]
        hemis_ish = ea_ish["hemi"].to_numpy()[nn_ish[ok_ish]]
        depths_ish = ea_ish["depth"].to_numpy(float)[nn_ish[ok_ish]]
        ish_ijk = (ap_i[ok_ish], dv_i[ok_ish], ml_i[ok_ish])

        # --- PART 2A: EXACT ROUND 3 MATCHED STRICTLY NESTED LOCAL PAIRS ---
        r3_rows = []
        saved_pairs = {}
        for ic in [1, 2, 3, 4, 0]:
            mk = w_masks[f"IC{ic}"]
            sdf_3d = compute_3d_abs_sdf_mm(mk, iso200)
            res, pdf = eval_r3_strictly_nested(
                xyz638, areas638, layers638, hemis638, depth638, sdf_3d[a638_ijk],
                X638, mk[a638_ijk].astype(int), 500.0, 12100 + ic * 50, f"638850_IC{ic}",
            )
            r3_rows.append(res)
            saved_pairs[f"638850_IC{ic}"] = (pdf, mk, a638_ijk)

        for idx_n, nk in enumerate(["Awake_SomMot", "Awake_DMN"]):
            mk = awake_masks[nk]
            sdf_3d = compute_3d_abs_sdf_mm(mk, iso200)
            res6, pdf6 = eval_r3_strictly_nested(
                xyz638, areas638, layers638, hemis638, depth638, sdf_3d[a638_ijk],
                X638, mk[a638_ijk].astype(int), 500.0, 12500 + idx_n * 50, f"638850_{nk}",
            )
            r3_rows.append(res6)
            saved_pairs[f"638850_{nk}"] = (pdf6, mk, a638_ijk)

            resi, pdfi = eval_r3_strictly_nested(
                xyz_ish, areas_ish, layers_ish, hemis_ish, depths_ish, sdf_3d[ish_ijk],
                X_ish, mk[ish_ijk].astype(int), 250.0, 12700 + idx_n * 50, f"ISH_{nk}_43area",
            )
            r3_rows.append(resi)
            saved_pairs[f"ISH_{nk}_43area"] = (pdfi, mk, ish_ijk)

        df_r3 = pd.DataFrame(r3_rows)
        df_r3["q_resid_vs_half"] = false_discovery_control(df_r3["p_resid_vs_half"].to_numpy(), method="bh")
        df_r3["q_fixed_w_vs_0"] = false_discovery_control(df_r3["p_fixed_w_vs_0"].to_numpy(), method="bh")
        df_r3.to_csv(V7_OUT / "v7_r3_exact_depth_sdf_and_ish43_local_pairs.csv", index=False)

        # --- PART 2B: BOUNDARY-JITTER & SPLIT-HALF LABEL-PRECISION NOISE CEILING ---
        print("\n--- Part 2B: Boundary-Jitter (0.20 mm & 0.40 mm) & Split-Half Label-Precision Noise Ceiling ---", flush=True)
        # Also build Awake Half-1 vs Half-2 group masks to measure empirical split-half label concordance on the exact same pairs!
        rab_mask = nib.load(str(RAB_PRE / "main_wf/resample_template/registration_mask.nii.gz")).get_fdata() > 0.5
        clean_files = sorted((RAB_CC / "confound_correction_datasink/cleaned_timeseries").rglob("*.nii.gz"))
        S_prior_30 = dr_group[rab_mask, :]
        h1_sm_list, h2_sm_list, h1_dm_list, h2_dm_list = [], [], [], []
        for p in clean_files:
            ts = nib.load(str(p)).get_fdata(dtype=np.float32)[rab_mask, :].T
            mid_t = len(ts) // 2
            d1, d2 = dual_regression_maps(ts[:mid_t], S_prior_30), dual_regression_maps(ts[mid_t:], S_prior_30)
            for ci, l1, l2 in [(RABIES_PRIOR_SM_IDX, h1_sm_list, h2_sm_list), (RABIES_PRIOR_DMN_IDX, h1_dm_list, h2_dm_list)]:
                for vec, lst in [(d1[:, ci], l1), (d2[:, ci], l2)]:
                    v3 = np.zeros(rab_mask.shape, dtype=np.float32); v3[rab_mask] = vec
                    lst.append(warp_rabies_3d_to_ccf_ap_dv_ml(v3, ijk_lookup, smooth_sigma=1.35))

        sh_cont = {
            "Awake_SomMot": (0.5 * (np.mean(h1_sm_list, axis=0) + np.mean(h1_sm_list, axis=0)[:, :, ::-1]),
                             0.5 * (np.mean(h2_sm_list, axis=0) + np.mean(h2_sm_list, axis=0)[:, :, ::-1])),
            "Awake_DMN": (0.5 * (np.mean(h1_dm_list, axis=0) + np.mean(h1_dm_list, axis=0)[:, :, ::-1]),
                          0.5 * (np.mean(h2_dm_list, axis=0) + np.mean(h2_dm_list, axis=0)[:, :, ::-1])),
        }

        rng = np.random.default_rng(20260702)
        jit_rows = []
        for tname in ["638850_IC1", "638850_IC0", "638850_IC3", "638850_Awake_SomMot", "638850_Awake_DMN", "ISH_Awake_SomMot_43area", "ISH_Awake_DMN_43area"]:
            pdf, mk, ijk_pts = saved_pairs[tname]
            p_in, p_out = pdf["in_idx"].to_numpy(), pdf["out_idx"].to_numpy()
            mk_f = mk.astype(float)

            # 1) Monte Carlo 3D registration-jitter simulation (50 random 3D shifts of 0.20 mm = 1 vox & 0.40 mm = 2 vox)
            row_j = {"task": tname, "n_pairs": len(pdf)}
            for j_mm in [0.20, 0.40]:
                j_vox = j_mm / 0.20
                accs = []
                for _ in range(50):
                    # Random unit vector in 3D scaled to exact j_vox displacement
                    vec = rng.standard_normal(3)
                    vec = vec / max(np.linalg.norm(vec), 1e-8) * j_vox
                    shifted = shift(mk_f, shift=vec, order=1, mode="nearest")
                    s_in = shifted[ijk_pts][p_in]
                    s_out = shifted[ijk_pts][p_out]
                    accs.append(float(np.mean((s_in > s_out) + 0.5 * (s_in == s_out))))
                row_j[f"jitter_{int(j_mm*1000)}um_ceiling_med"] = float(np.median(accs))
                row_j[f"jitter_{int(j_mm*1000)}um_ceiling_p05"] = float(np.percentile(accs, 5))

            # 2) Empirical Split-Half Group Map Concordance on the exact same pairs (Awake networks)
            nk_match = "Awake_SomMot" if "Awake_SomMot" in tname else ("Awake_DMN" if "Awake_DMN" in tname else None)
            if nk_match is not None:
                c1, c2 = sh_cont[nk_match]
                acc1 = float(np.mean((c1[ijk_pts][p_in] > c1[ijk_pts][p_out]) + 0.5 * (c1[ijk_pts][p_in] == c1[ijk_pts][p_out])))
                acc2 = float(np.mean((c2[ijk_pts][p_in] > c2[ijk_pts][p_out]) + 0.5 * (c2[ijk_pts][p_in] == c2[ijk_pts][p_out])))
                row_j["splithalf_group_ceiling_acc"] = 0.5 * (acc1 + acc2)
            else:
                row_j["splithalf_group_ceiling_acc"] = np.nan

            # Attach observed geometry & residual accuracy from df_r3
            r_obs = df_r3[df_r3["task"] == tname].iloc[0]
            row_j["obs_geometry_acc"] = float(r_obs["geometry"])
            row_j["obs_resid_expr_acc"] = float(r_obs["resid_only_acc"])
            jit_rows.append(row_j)

        df_jit = pd.DataFrame(jit_rows)
        df_jit.to_csv(V7_OUT / "v7_boundary_jitter_and_splithalf_noise_ceiling.csv", index=False)
        print(df_jit.to_string(index=False), flush=True)
        print(f"\n[DONE] Saved Step 2 exact R3 local-pair & noise-ceiling tables to {V7_OUT}", flush=True)


if __name__ == "__main__":
    main()
