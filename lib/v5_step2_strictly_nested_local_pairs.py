"""v5 Major Revision Step 2:
Strictly Nested Inner-CV Local Same-Area/Layer Boundary Tests (Zero Leakage)
+ Exact Round 3 Folded XYZ + 2.0-mm Gaussian RBF Geometry Baseline (bandwidth 1.2 mm)
+ 5,000-draw 2-mm Spatial-Block Bootstrap 95% CIs & 10,000-draw Block Sign-Flip P-values.

Evaluates:
  1) Independent Allen 638850 MERFISH across all 5 Whitesell networks (IC1, IC2, IC3, IC4, IC0)
     + IC1 SSp anatomical-border stratification.
  2) Official RABIES Awake SM (DR-IC12) & Awake DMN (DR-IC19) boundaries on BOTH:
     - Allen 638850 MERFISH (477 shared genes / 500-gene panel)
     - Allen ISH 200-um Atlas (97 QC genes)

CRITICAL FIX OVER v4 (Reviewer Comment #2):
  In v4, fusion weight w was chosen using other areas' outer-fold predictions whose training
  sets included the held-out test_area. Here, for every outer held-out test_area, the entire
  weight-selection inner CV (5 AP-ordered geographic folds inside outer_tr_mask, each with
  folded 0.40-mm buffer AND innermost 4-fold OOF geometry residuals) runs STRICTLY inside
  outer_tr_mask with ZERO access to test_area or its 0.40-mm folded buffer.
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
from scipy.spatial import cKDTree
from scipy.stats import false_discovery_control
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dmn_boundary_scientific_review"))
sys.path.insert(0, str(ROOT / "mouse_external_validation/analysis"))

import run_ic1_ic0_amplitude_width_and_geometry_null as g  # noqa: E402
from run_awake_rabies_cross_validation import (  # noqa: E402
    RABIES_PRIOR_DMN_IDX,
    RABIES_PRIOR_SM_IDX,
    build_round3_geometry_features,
    warp_rabies_3d_to_ccf_ap_dv_ml,
)

EXT_OUT = ROOT / "mouse_external_validation/analysis"
RAB_AN = ROOT / "mouse_external_validation/rabies_outputs/analysis"
REG_DIR = EXT_OUT / "ccfv3_reg"
V5_OUT = ROOT / "v5_major_revision_analyses"
V5_OUT.mkdir(parents=True, exist_ok=True)

WEIGHTS = np.array([0.0, 0.125, 0.25, 0.5, 1.0, 2.0], dtype=float)


def block_bootstrap_and_signflip(
    vals: np.ndarray,
    blocks: np.ndarray,
    null_center: float = 0.0,
    n_boot: int = 5000,
    n_perm: int = 10000,
    seed: int = 2026,
) -> tuple[float, float, float, float]:
    """Exact Round 3 methods.md 2-mm spatial-block bootstrap 95% CI + block sign-flip two-sided P."""
    rng = np.random.default_rng(seed)
    uniq_b = np.unique(blocks)
    m = len(uniq_b)
    b_sums = np.array([vals[blocks == b].sum() for b in uniq_b], dtype=np.float64)
    b_cnts = np.array([(blocks == b).sum() for b in uniq_b], dtype=np.float64)
    obs = float(vals.mean())

    # 5,000-draw block bootstrap
    draws = rng.integers(0, m, size=(n_boot, m))
    boot = b_sums[draws].sum(axis=1) / np.maximum(b_cnts[draws].sum(axis=1), 1.0)
    ci_lo = float(np.percentile(boot, 2.5))
    ci_hi = float(np.percentile(boot, 97.5))

    # 10,000-draw two-sided block sign-flip permutation test around null_center
    centered_sums = b_sums - null_center * b_cnts
    obs_stat = abs(float(centered_sums.sum()) / max(float(b_cnts.sum()), 1.0))
    if np.all(np.abs(centered_sums) < 1e-12):
        p_val = 1.0
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_perm, m))
        perm_stats = np.abs(signs @ centered_sums) / max(float(b_cnts.sum()), 1.0)
        p_val = float((1 + np.sum(perm_stats >= obs_stat - 1e-12)) / (n_perm + 1))

    return obs, ci_lo, ci_hi, p_val


def make_folded_2mm_blocks(xyz: np.ndarray) -> np.ndarray:
    """Folded bilateral 2-mm spatial blocks (matching Round 3 methods.md so homologous L/R blocks share weights)."""
    z_fold = np.abs(xyz[:, 2] - 5.70)
    return (
        np.floor(xyz[:, 0] / 2.0).astype(int).astype(str)
        + "_"
        + np.floor(xyz[:, 1] / 2.0).astype(int).astype(str)
        + "_"
        + np.floor(z_fold / 2.0).astype(int).astype(str)
    )


def build_local_pairs(
    xyz: np.ndarray,
    areas: np.ndarray,
    layers: np.ndarray,
    hemis: np.ndarray,
    y_bin: np.ndarray,
    max_dist_mm: float = 0.60,
) -> pd.DataFrame:
    strata = pd.Series(areas).astype(str) + "|" + pd.Series(layers).astype(str) + "|" + pd.Series(hemis).astype(str)
    pairs = []
    for _, grp_idx in strata.groupby(strata).groups.items():
        idx_arr = np.asarray(grp_idx, dtype=int)
        in_i = idx_arr[y_bin[idx_arr] == 1]
        out_i = idx_arr[y_bin[idx_arr] == 0]
        if len(in_i) == 0 or len(out_i) == 0:
            continue
        dmat = np.linalg.norm(xyz[in_i, None, :] - xyz[None, out_i, :], axis=-1)
        cand = np.argwhere(dmat <= max_dist_mm)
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
    return pd.DataFrame(pairs, columns=["in_idx", "out_idx", "dist_mm", "area"])


def evaluate_strictly_nested_local_pairs(
    xyz: np.ndarray,
    areas: np.ndarray,
    layers: np.ndarray,
    hemis: np.ndarray,
    X_expr: np.ndarray,
    y_bin: np.ndarray,
    alpha_mol: float,
    seed_base: int,
    label: str = "",
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """100% strictly nested local-pair evaluation with zero leakage of test_area or its 0.40-mm folded buffer."""
    t0 = time.time()
    p_fold, G_feat = build_round3_geometry_features(xyz)
    pair_df = build_local_pairs(xyz, areas, layers, hemis, y_bin, max_dist_mm=0.60)
    p_in = pair_df["in_idx"].to_numpy()
    p_out = pair_df["out_idx"].to_numpy()
    p_area = pair_df["area"].to_numpy()

    # Deterministic 5 AP-ordered geographic groups across all areas (does not inspect network/molecular labels)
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
    audit_rows = []

    for area_name, sub_p in pair_df.groupby("area", sort=True):
        rows_k = sub_p.index.to_numpy()
        te_vtx = np.unique(np.concatenate([p_in[rows_k], p_out[rows_k]]))

        # Outer training mask: exclude test_area AND any point within 0.40 mm (folded bilaterally) of test endpoints
        d_to_te = cKDTree(p_fold[te_vtx]).query(p_fold)[0]
        outer_tr_mask = (areas != area_name) & (d_to_te > 0.40)
        min_buf_mm = float(d_to_te[outer_tr_mask].min()) if np.any(outer_tr_mask) else np.nan
        n_leak_area = int(np.sum(outer_tr_mask & (areas == area_name)))
        assert n_leak_area == 0 and min_buf_mm > 0.40 - 1e-9, "Outer isolation check failed!"

        # ------------------------------------------------------------------
        # STRICTLY NESTED INNER-CV WEIGHT SELECTION INSIDE outer_tr_mask ONLY
        # ------------------------------------------------------------------
        inner_pair_ok = outer_tr_mask[p_in] & outer_tr_mask[p_out]
        inner_pair_rows = np.flatnonzero(inner_pair_ok)

        val_sg_list, val_sr_list = [], []
        n_valid_inner_folds = 0
        n_valid_inner_areas = set()

        if len(inner_pair_rows) >= 10:
            inner_pair_gf = gfolds[p_in[inner_pair_rows]]
            for gf_val in range(5):
                vp_sel = inner_pair_rows[inner_pair_gf == gf_val]
                if len(vp_sel) == 0:
                    continue
                val_vtx = np.unique(np.concatenate([p_in[vp_sel], p_out[vp_sel]]))
                d_to_val = cKDTree(p_fold[val_vtx]).query(p_fold)[0]
                inner_tr_mask = outer_tr_mask & (gfolds != gf_val) & (d_to_val > 0.40)
                if inner_tr_mask.sum() < 50:
                    continue

                # Standardize strictly inside inner_tr_mask
                sc_x_in = StandardScaler().fit(X_expr[inner_tr_mask])
                sc_g_in = StandardScaler().fit(G_feat[inner_tr_mask])
                X_in = sc_x_in.transform(X_expr[inner_tr_mask])
                G_in = sc_g_in.transform(G_feat[inner_tr_mask])
                y_in = y_bin[inner_tr_mask].astype(float)
                pf_in = p_fold[inner_tr_mask]
                gf_in = gfolds[inner_tr_mask]

                mg_in = Ridge(alpha=5.0).fit(G_in, y_in)

                # Innermost OOF geometry residuals inside inner_tr_mask across remaining 4 geographic folds
                oof_res_in = np.zeros(len(y_in), dtype=float)
                for gf_sub in range(5):
                    if gf_sub == gf_val:
                        continue
                    sub_val = gf_in == gf_sub
                    if not np.any(sub_val):
                        continue
                    sub_fit = (~sub_val) & (cKDTree(pf_in[sub_val]).query(pf_in)[0] > 0.40)
                    if sub_fit.sum() < 20:
                        sub_fit = ~sub_val
                    mg_sub = Ridge(alpha=5.0).fit(G_in[sub_fit], y_in[sub_fit])
                    oof_res_in[sub_val] = y_in[sub_val] - mg_sub.predict(G_in[sub_val])

                mr_in = Ridge(alpha=alpha_mol).fit(X_in, oof_res_in)

                sg_v = mg_in.predict(sc_g_in.transform(G_feat[p_in[vp_sel]])) - mg_in.predict(sc_g_in.transform(G_feat[p_out[vp_sel]]))
                sr_v = mr_in.predict(sc_x_in.transform(X_expr[p_in[vp_sel]])) - mr_in.predict(sc_x_in.transform(X_expr[p_out[vp_sel]]))
                val_sg_list.append(sg_v)
                val_sr_list.append(sr_v)
                n_valid_inner_folds += 1
                n_valid_inner_areas.update(p_area[vp_sel].tolist())

        best_w = 0.0
        n_inner_pairs_used = int(sum(len(v) for v in val_sg_list))
        if n_valid_inner_folds >= 2 and len(n_valid_inner_areas) >= 2 and n_inner_pairs_used >= 10:
            v_sg = np.concatenate(val_sg_list)
            v_sr = np.concatenate(val_sr_list)
            best_acc = float(np.mean((v_sg > 0) + 0.5 * (v_sg == 0)))
            for w in WEIGHTS[1:]:
                dw = v_sg + w * v_sr
                acc_w = float(np.mean((dw > 0) + 0.5 * (dw == 0)))
                if acc_w > best_acc + 1e-12:
                    best_acc = acc_w
                    best_w = float(w)

        # ------------------------------------------------------------------
        # OUTER FIT ON outer_tr_mask & EVALUATION ON HELD-OUT test_area
        # ------------------------------------------------------------------
        sc_x = StandardScaler().fit(X_expr[outer_tr_mask])
        sc_g = StandardScaler().fit(G_feat[outer_tr_mask])
        Xtr = sc_x.transform(X_expr[outer_tr_mask])
        Gtr = sc_g.transform(G_feat[outer_tr_mask])
        ytr = y_bin[outer_tr_mask].astype(float)
        pf_tr = p_fold[outer_tr_mask]
        gf_tr = gfolds[outer_tr_mask]

        mg = Ridge(alpha=5.0).fit(Gtr, ytr)
        mm = Ridge(alpha=alpha_mol).fit(Xtr, ytr)

        oof_res = np.zeros(len(ytr), dtype=float)
        for gf in range(5):
            val_m = gf_tr == gf
            if not np.any(val_m):
                continue
            fit_m = (~val_m) & (cKDTree(pf_tr[val_m]).query(pf_tr)[0] > 0.40)
            if fit_m.sum() < 20:
                fit_m = ~val_m
            mg_oof = Ridge(alpha=5.0).fit(Gtr[fit_m], ytr[fit_m])
            oof_res[val_m] = ytr[val_m] - mg_oof.predict(Gtr[val_m])

        mr = Ridge(alpha=alpha_mol).fit(Xtr, oof_res)

        sg_diff[rows_k] = mg.predict(sc_g.transform(G_feat[p_in[rows_k]])) - mg.predict(sc_g.transform(G_feat[p_out[rows_k]]))
        sm_diff[rows_k] = mm.predict(sc_x.transform(X_expr[p_in[rows_k]])) - mm.predict(sc_x.transform(X_expr[p_out[rows_k]]))
        sr_diff[rows_k] = mr.predict(sc_x.transform(X_expr[p_in[rows_k]])) - mr.predict(sc_x.transform(X_expr[p_out[rows_k]]))
        chosen_w[rows_k] = best_w

        audit_rows.append({
            "label": label,
            "test_area": area_name,
            "n_test_pairs": int(len(rows_k)),
            "n_outer_train_pts": int(outer_tr_mask.sum()),
            "min_outer_buffer_mm": round(min_buf_mm, 4),
            "n_inner_pairs_used": n_inner_pairs_used,
            "n_inner_folds_used": n_valid_inner_folds,
            "chosen_w": best_w,
        })

    comb_diff = sg_diff + chosen_w * sr_diff
    mol_ok = (sm_diff > 0).astype(float) + 0.5 * (sm_diff == 0).astype(float)
    geo_ok = (sg_diff > 0).astype(float) + 0.5 * (sg_diff == 0).astype(float)
    cmb_ok = (comb_diff > 0).astype(float) + 0.5 * (comb_diff == 0).astype(float)
    inc = cmb_ok - geo_ok

    mid_xyz = 0.5 * (xyz[p_in] + xyz[p_out])
    p_blks = make_folded_2mm_blocks(mid_xyz)

    mo, mlo, mhi, pm = block_bootstrap_and_signflip(mol_ok, p_blks, null_center=0.5, seed=seed_base + 1)
    go, glo, ghi, _ = block_bootstrap_and_signflip(geo_ok, p_blks, null_center=0.5, seed=seed_base + 2)
    co, clo, chi, _ = block_bootstrap_and_signflip(cmb_ok, p_blks, null_center=0.5, seed=seed_base + 3)
    io, ilo, ihi, pi = block_bootstrap_and_signflip(inc, p_blks, null_center=0.0, seed=seed_base + 4)

    pair_df["mol_ok"] = mol_ok
    pair_df["geo_ok"] = geo_ok
    pair_df["cmb_ok"] = cmb_ok
    pair_df["inc"] = inc
    pair_df["chosen_w"] = chosen_w
    pair_df["folded_block_2mm"] = p_blks

    dt = time.time() - t0
    print(
        f"  [{label}] n_pairs={n_pairs} ({int(pair_df['area'].nunique())} areas, {int(len(np.unique(p_blks)))} folded 2-mm blks): "
        f"Mol={mo*100:.1f}% [{mlo*100:.1f}, {mhi*100:.1f}] P={pm:.4f} | "
        f"Geo={go*100:.1f}% -> Cmb={co*100:.1f}% | "
        f"Delta={io*100:+.2f} pp [{ilo*100:+.2f}, {ihi*100:+.2f}] P={pi:.4f} | w=0: {np.mean(chosen_w==0)*100:.0f}% ({dt:.1f}s)",
        flush=True,
    )

    summary = {
        "n_pairs": int(n_pairs),
        "n_areas": int(pair_df["area"].nunique()),
        "n_folded_blocks_2mm": int(len(np.unique(p_blks))),
        "molecular": mo,
        "molecular_ci_low": mlo,
        "molecular_ci_high": mhi,
        "p_mol_vs_half": pm,
        "geometry": go,
        "geometry_ci_low": glo,
        "geometry_ci_high": ghi,
        "combined": co,
        "combined_ci_low": clo,
        "combined_ci_high": chi,
        "increment": io,
        "increment_ci_low": ilo,
        "increment_ci_high": ihi,
        "increment_pp": io * 100.0,
        "increment_ci_low_pp": ilo * 100.0,
        "increment_ci_high_pp": ihi * 100.0,
        "weight_zero_frac": float(np.mean(chosen_w == 0.0)),
        "p_increment": pi,
    }
    return summary, pair_df, pd.DataFrame(audit_rows)


def main() -> None:
    with threadpool_limits(limits=4):
        print("=== v5 Step 2: Strictly Nested Local-Pair Boundary Tests (Zero Leakage) ===", flush=True)
        meta638 = pd.read_parquet(EXT_OUT / "allen638850_isocortex_bin200_meta.parquet")
        expr638 = pd.read_parquet(EXT_OUT / "allen638850_isocortex_bin200_expr.parquet")
        X638 = expr638.to_numpy(dtype=np.float64)
        xyz638 = meta638[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
        areas638 = meta638["area"].to_numpy()
        layers638 = meta638["layer"].to_numpy()
        hemis638 = meta638["hemi"].to_numpy()
        d_ssp638 = meta638["dist_ssp_border_mm"].to_numpy()

        # ------------------------------------------------------------------
        # PART 2A: ALLEN 638850 MERFISH ACROSS ALL 5 WHITESELL NETWORKS
        # ------------------------------------------------------------------
        print("\n--- Part 2A: Allen 638850 MERFISH (Whitesell IC1, IC2, IC3, IC4, IC0) ---", flush=True)
        a638_rows = []
        a638_audits = []
        ic1_strat_rows = []

        for ic in [1, 2, 3, 4, 0]:
            y = meta638[f"in_ic{ic}"].to_numpy(dtype=int)
            res, pdf, adf = evaluate_strictly_nested_local_pairs(
                xyz=xyz638,
                areas=areas638,
                layers=layers638,
                hemis=hemis638,
                X_expr=X638,
                y_bin=y,
                alpha_mol=500.0,
                seed_base=6100 + ic * 50,
                label=f"638850_IC{ic}",
            )
            res["component"] = f"IC{ic}"
            a638_rows.append(res)
            a638_audits.append(adf)

            if ic == 1:
                md = 0.5 * (d_ssp638[pdf["in_idx"].to_numpy()] + d_ssp638[pdf["out_idx"].to_numpy()])
                med = float(np.median(md))
                blks = pdf["folded_block_2mm"].to_numpy()
                for sc, items in [
                    ("Overall", [("All IC1 pairs", np.ones(len(pdf), dtype=bool))]),
                    ("SSp_0.5mm", [("Near SSp (<=0.5 mm)", md <= 0.5), ("Away SSp (>0.5 mm)", md > 0.5)]),
                    ("SSp_median", [(f"Near SSp (<=med {med:.2f} mm)", md <= med), (f"Away SSp (>med {med:.2f} mm)", md > med)]),
                ]:
                    for lbl, msk in items:
                        mo2, mlo2, mhi2, pm2 = block_bootstrap_and_signflip(pdf["mol_ok"].to_numpy()[msk], blks[msk], null_center=0.5, seed=6500)
                        go2, _, _, _ = block_bootstrap_and_signflip(pdf["geo_ok"].to_numpy()[msk], blks[msk], null_center=0.5, seed=6501)
                        io2, ilo2, ihi2, pi2 = block_bootstrap_and_signflip(pdf["inc"].to_numpy()[msk], blks[msk], null_center=0.0, seed=6502)
                        ic1_strat_rows.append({
                            "scheme": sc,
                            "stratum": lbl,
                            "n_pairs": int(msk.sum()),
                            "n_folded_blocks": int(len(np.unique(blks[msk]))),
                            "molecular": mo2,
                            "ci_lo": mlo2,
                            "ci_hi": mhi2,
                            "p_mol": pm2,
                            "geometry": go2,
                            "increment": io2,
                            "inc_lo": ilo2,
                            "inc_hi": ihi2,
                            "p_inc": pi2,
                        })

        df_a638 = pd.DataFrame(a638_rows)
        df_a638["q_mol_vs_half"] = false_discovery_control(df_a638["p_mol_vs_half"].to_numpy(), method="bh")
        df_a638["q_increment"] = false_discovery_control(df_a638["p_increment"].to_numpy(), method="bh")
        df_a638.to_csv(V5_OUT / "v5_allen638850_strictly_nested_local_pairs.csv", index=False)
        pd.concat(a638_audits, ignore_index=True).to_csv(V5_OUT / "v5_allen638850_strictly_nested_audit.csv", index=False)
        pd.DataFrame(ic1_strat_rows).to_csv(V5_OUT / "v5_allen638850_ic1_ssp_strat_strictly_nested.csv", index=False)

        # ------------------------------------------------------------------
        # PART 2B: AWAKE RABIES SM & DMN BOUNDARIES ON ALLEN 638850 & ALLEN ISH
        # ------------------------------------------------------------------
        print("\n--- Part 2B: Official RABIES Awake SM & DMN Boundaries (Allen 638850 & Allen ISH) ---", flush=True)
        ijk_lookup = np.load(REG_DIR / "rabies_ijk_for_ccfv3_200um.npy")
        ccf = g.ish.load_ccf_and_whitesell_200um()
        iso200 = ccf["iso200"]
        both_iso200 = iso200 & iso200[:, :, ::-1]
        w_ic1 = ccf["masks_200"]["comp_1"] & both_iso200
        w_ic0 = ccf["masks_200"]["comp_0"] & both_iso200

        dr_files = sorted((RAB_AN / "analysis_datasink/dual_regression_nii").rglob("*.nii.gz"))
        dr_group = np.mean([nib.load(str(p)).get_fdata(dtype=np.float32) for p in dr_files], axis=0)
        raw_sm = warp_rabies_3d_to_ccf_ap_dv_ml(dr_group[:, :, :, RABIES_PRIOR_SM_IDX], ijk_lookup, smooth_sigma=1.35)
        raw_dm = warp_rabies_3d_to_ccf_ap_dv_ml(dr_group[:, :, :, RABIES_PRIOR_DMN_IDX], ijk_lookup, smooth_sigma=1.35)
        sm_cont = 0.5 * (raw_sm + raw_sm[:, :, ::-1])
        dm_cont = 0.5 * (raw_dm + raw_dm[:, :, ::-1])
        awake_sm_mask = np.zeros_like(iso200)
        awake_dm_mask = np.zeros_like(iso200)
        awake_sm_mask[both_iso200] = sm_cont[both_iso200] >= float(np.sort(sm_cont[both_iso200])[-int(w_ic1.sum())])
        awake_dm_mask[both_iso200] = dm_cont[both_iso200] >= float(np.sort(dm_cont[both_iso200])[-int(w_ic0.sum())])
        awake_sm_mask = (awake_sm_mask | awake_sm_mask[:, :, ::-1]) & both_iso200
        awake_dm_mask = (awake_dm_mask | awake_dm_mask[:, :, ::-1]) & both_iso200

        a638_ijk = tuple(np.clip(np.floor(xyz638 / 0.20).astype(int), 0, np.array(iso200.shape) - 1).T)

        vi_ish = pd.read_parquet(g.DIR_16 / "01_sharpness_columns/ish_voxel_fields.parquet")
        dl_df = pd.read_csv(g.ISH_VOX_DIR / "allen_ish_200um_download_audit.csv")
        X_ish, _, vox_coords, _ = g.ish.build_ish_200um_cortical_matrix(dl_df, iso200)
        ap_i, dv_i, ml_i = vox_coords[:, 0], vox_coords[:, 1], vox_coords[:, 2]
        xyz_ish = vi_ish[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
        hemi_ish = np.where(xyz_ish[:, 2] < 5.70, "L", "R")
        layers_ish = np.floor(xyz_ish[:, 1] / 0.4).astype(int).astype(str)
        areas_ish = vi_ish["ann"].astype(str).to_numpy()

        awk_rows = []
        awk_audits = []
        for idx_n, (net_key, awk_mask) in enumerate([("Awake_SomMot", awake_sm_mask), ("Awake_DMN", awake_dm_mask)]):
            r638, _, adf638 = evaluate_strictly_nested_local_pairs(
                xyz=xyz638,
                areas=areas638,
                layers=layers638,
                hemis=hemis638,
                X_expr=X638,
                y_bin=awk_mask[a638_ijk].astype(int),
                alpha_mol=500.0,
                seed_base=7100 + idx_n * 100,
                label=f"638850_{net_key}",
            )
            r638["dataset"] = "Allen_638850_MERFISH"
            r638["network"] = net_key
            awk_rows.append(r638)
            awk_audits.append(adf638)

            rish, _, adfish = evaluate_strictly_nested_local_pairs(
                xyz=xyz_ish,
                areas=areas_ish,
                layers=layers_ish,
                hemis=hemi_ish,
                X_expr=np.nan_to_num(X_ish),
                y_bin=awk_mask[ap_i, dv_i, ml_i].astype(int),
                alpha_mol=250.0,
                seed_base=7500 + idx_n * 100,
                label=f"ISH_{net_key}",
            )
            rish["dataset"] = "Allen_ISH_200um"
            rish["network"] = net_key
            awk_rows.append(rish)
            awk_audits.append(adfish)

        df_awk = pd.DataFrame(awk_rows)
        df_awk["q_mol_vs_half"] = false_discovery_control(df_awk["p_mol_vs_half"].to_numpy(), method="bh")
        df_awk["q_increment"] = false_discovery_control(df_awk["p_increment"].to_numpy(), method="bh")
        df_awk.to_csv(V5_OUT / "v5_awake_strictly_nested_local_pairs.csv", index=False)
        pd.concat(awk_audits, ignore_index=True).to_csv(V5_OUT / "v5_awake_strictly_nested_audit.csv", index=False)

        print("\n=== SUMMARY: Allen 638850 Strictly Nested Local Pairs ===", flush=True)
        print(df_a638[["component", "n_pairs", "n_folded_blocks_2mm", "molecular", "q_mol_vs_half", "geometry", "combined", "increment_pp", "increment_ci_low_pp", "increment_ci_high_pp", "weight_zero_frac", "q_increment"]].to_string(index=False), flush=True)
        print("\n=== SUMMARY: Awake Strictly Nested Local Pairs ===", flush=True)
        print(df_awk[["dataset", "network", "n_pairs", "n_folded_blocks_2mm", "molecular", "q_mol_vs_half", "geometry", "combined", "increment_pp", "increment_ci_low_pp", "increment_ci_high_pp", "weight_zero_frac", "q_increment"]].to_string(index=False), flush=True)
        print(f"\n[DONE] Saved Step 2 strictly nested tables to {V5_OUT}", flush=True)


if __name__ == "__main__":
    main()
