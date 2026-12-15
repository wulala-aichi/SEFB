"""v8 Final Submission Hardening — Step 3 (Addresses Review #2 & #3):
  3A) Exact R3-Protocol Multi-Replicate Power Curve (n_rep = 20 random gene-subset realizations/SNR):
      - Evaluated on exact Round 3 depth+SDF local pairs across 3 representative baselines:
          (i) 638850_IC3 (weak geometry 61.2%, n = 420),
          (ii) 638850_Awake_SomMot (strong geometry 86.4%, n = 936),
          (iii) 638850_IC0 (strong geometry 88.3%, n = 1,006).
      - Reports empirical detection power (% of 20 reps with block sign-flip P < 0.05) for
        BOTH Residual accuracy and Fixed-w=0.125 gain, enabling true 80%-power MDE estimation,
        alongside incremental accuracy above SNR = 0 and interpretable per-gene variance explained R^2!
  3B) Complete 10-Stratum Holm-Bonferroni Audit + Unified MSC msc_valid Dice + BrainSpan Yeo7 vs Smith Table:
      - Computes exact 10-test Holm-adjusted P values on `Expr_Shift` & `Frozen` delta-AUC.
      - Verifies exact MSC harmonized Dice on the unified `msc_valid` cortical mask (eliminating
        the 0.773 vs 0.754 mismatch between text and Fig. 7c).
      - Exports clean BrainSpan network-definition sensitivity table (Yeo7 vs Smith ICA).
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
import scipy.io as sio
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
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
    warp_rabies_3d_to_ccf_ap_dv_ml,
)
from v5_step2_strictly_nested_local_pairs import make_folded_2mm_blocks  # noqa: E402
from v7_step2_r3_depth_sdf_ish_fix_and_jitter_ceiling import (  # noqa: E402
    build_exact_r3_pairs,
    compute_3d_abs_sdf_mm,
)

EXT_AN = ROOT / "mouse_external_validation/analysis"
RAB_AN = ROOT / "mouse_external_validation/rabies_outputs/analysis"
REG_DIR = EXT_AN / "ccfv3_reg"
HUM_DATA = ROOT / "human_imaging_extension/data"
HUM_AN = ROOT / "human_imaging_extension/analysis"
V7_OUT = ROOT / "v7_methodological_hardening"
V8_OUT = ROOT / "v8_final_submission_hardening"
V8_OUT.mkdir(parents=True, exist_ok=True)


def fast_block_signflip_p(vals: np.ndarray, blocks: np.ndarray, null_center: float, n_perm: int = 1000, seed: int = 42) -> float:
    """Fast vectorized two-sided cluster sign-flip permutation P (exact same cluster logic as v5/v7)."""
    uniq_b, inv = np.unique(blocks, return_inverse=True)
    n_b = len(uniq_b)
    centered = vals - null_center
    b_sums = np.bincount(inv, weights=centered, minlength=n_b)
    obs = abs(float(b_sums.sum()))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n_b))
    null_abs = np.abs(signs @ b_sums)
    return float((1 + np.sum(null_abs >= obs - 1e-12)) / (n_perm + 1))


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def run_3a_r3_multirep_power() -> None:
    print("=== 3A: Exact R3-Protocol Multi-Replicate Power Curve (20 seeds/SNR, 3 Tasks) ===", flush=True)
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
    p_fold, G_base = build_round3_geometry_features(xyz638)
    G_feat = np.column_stack([G_base, np.nan_to_num(depth638, nan=0.5)])

    ccf = g.ish.load_ccf_and_whitesell_200um()
    iso200 = ccf["iso200"]
    both_iso200 = iso200 & iso200[:, :, ::-1]
    ijk_lookup = np.load(REG_DIR / "rabies_ijk_for_ccfv3_200um.npy")
    dr_files = sorted((RAB_AN / "analysis_datasink/dual_regression_nii").rglob("*.nii.gz"))
    dr_group = np.mean([nib.load(str(p)).get_fdata(dtype=np.float32) for p in dr_files], axis=0)

    w_ic3 = ccf["masks_200"]["comp_3"] & both_iso200
    w_ic0 = ccf["masks_200"]["comp_0"] & both_iso200
    w_ic1 = ccf["masks_200"]["comp_1"] & both_iso200
    v_sm = warp_rabies_3d_to_ccf_ap_dv_ml(dr_group[:, :, :, 12], ijk_lookup, smooth_sigma=1.35)
    v_sm = 0.5 * (v_sm + v_sm[:, :, ::-1])
    aw_sm = np.zeros_like(iso200)
    aw_sm[both_iso200] = v_sm[both_iso200] >= float(np.sort(v_sm[both_iso200])[-int(w_ic1.sum())])
    aw_sm = (aw_sm | aw_sm[:, :, ::-1]) & both_iso200

    uniq_areas = sorted(pd.unique(areas638))
    area_ap = {a: float(xyz638[areas638 == a, 0].mean()) for a in uniq_areas}
    ap_sorted = sorted(uniq_areas, key=lambda a: area_ap[a])
    area_to_gfold = {a: (i * 5) // len(ap_sorted) for i, a in enumerate(ap_sorted)}
    gfolds = np.array([area_to_gfold[a] for a in areas638], dtype=int)

    # Pre-standardize gene matrix globally once so implanted SNR is exact in SD units per gene
    X_std = StandardScaler().fit_transform(X638)
    n_genes = X_std.shape[1]
    alpha_mol = 500.0
    K_IMP = 20
    N_REP = 20
    SNRS = [0.00, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25]

    rows = []
    for task_idx, (tname, m3d) in enumerate([
        ("638850_IC3", w_ic3),
        ("638850_Awake_SomMot", aw_sm),
        ("638850_IC0", w_ic0),
    ]):
        t0 = time.time()
        ijk = np.clip(np.floor(xyz638 / 0.20).astype(int), 0, np.array(m3d.shape) - 1)
        y_bin = m3d[ijk[:, 0], ijk[:, 1], ijk[:, 2]].astype(int)
        abs_sdf = compute_3d_abs_sdf_mm(m3d, iso200)[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        pair_df = build_exact_r3_pairs(xyz638, areas638, layers638, hemis638, depth638, abs_sdf, y_bin)
        p_in, p_out = pair_df["in_idx"].to_numpy(), pair_df["out_idx"].to_numpy()
        p_blks = make_folded_2mm_blocks(0.5 * (xyz638[p_in] + xyz638[p_out]))
        n_pairs = len(pair_df)

        # Precompute exact geometry scores & OOF training residuals per held-out area ONCE!
        sg_diff = np.zeros(n_pairs)
        fold_cache = []
        for area_name, sub_p in pair_df.groupby("area", sort=True):
            rows_k = sub_p.index.to_numpy()
            te_vtx = np.unique(np.concatenate([p_in[rows_k], p_out[rows_k]]))
            outer_tr = (areas638 != area_name) & (cKDTree(p_fold[te_vtx]).query(p_fold)[0] > 0.40)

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
            fold_cache.append((rows_k, outer_tr, oof))

        geo_ok = (sg_diff > 0).astype(float) + 0.5 * (sg_diff == 0).astype(float)
        geo_acc = float(geo_ok.mean())
        y_signed = (2.0 * y_bin - 1.0)

        snr0_resid = None
        snr0_fixw = None

        for snr in SNRS:
            reps = 1 if snr == 0.0 else N_REP
            rep_res_acc, rep_res_p = [], []
            rep_fw_pp, rep_fw_p = [], []
            for r_i in range(reps):
                if snr == 0.0:
                    X_mod = X_std
                else:
                    rng = np.random.default_rng(90000 + task_idx * 10000 + int(round(snr * 1000)) * 100 + r_i)
                    imp_g = rng.choice(n_genes, size=K_IMP, replace=False)
                    imp_sgn = rng.choice([-1.0, 1.0], size=K_IMP)
                    X_mod = X_std.copy()
                    X_mod[:, imp_g] += y_signed[:, None] * (snr * imp_sgn[None, :])

                sr_diff = np.zeros(n_pairs)
                for rows_k, outer_tr, oof in fold_cache:
                    Xtr = X_mod[outer_tr]
                    # Center/scale training fold
                    mu = Xtr.mean(axis=0)
                    sd = Xtr.std(axis=0)
                    sd = np.where(sd < 1e-8, 1.0, sd)
                    Xtr_s = (Xtr - mu) / sd
                    w = np.linalg.solve(Xtr_s.T @ Xtr_s + alpha_mol * np.eye(n_genes), Xtr_s.T @ oof)
                    dX_te = (X_mod[p_in[rows_k]] - X_mod[p_out[rows_k]]) / sd
                    sr_diff[rows_k] = dX_te @ w

                res_ok = (sr_diff > 0).astype(float) + 0.5 * (sr_diff == 0).astype(float)
                fw_inc = ((sg_diff + 0.125 * sr_diff) > 0).astype(float) + 0.5 * ((sg_diff + 0.125 * sr_diff) == 0).astype(float) - geo_ok
                r_acc = float(res_ok.mean())
                fw_pp = float(fw_inc.mean() * 100.0)
                p_r = fast_block_signflip_p(res_ok, p_blks, 0.5, n_perm=1000, seed=700 + r_i)
                p_f = fast_block_signflip_p(fw_inc, p_blks, 0.0, n_perm=1000, seed=1700 + r_i)
                rep_res_acc.append(r_acc)
                rep_res_p.append(p_r)
                rep_fw_pp.append(fw_pp)
                rep_fw_p.append(p_f)

            m_res = float(np.mean(rep_res_acc))
            m_fw = float(np.mean(rep_fw_pp))
            if snr == 0.0:
                snr0_resid, snr0_fixw = m_res, m_fw
            r2_gene_pct = 100.0 * (snr ** 2) / (1.0 + snr ** 2)
            rows.append({
                "task": tname, "n_pairs": n_pairs, "geometry_acc": geo_acc,
                "implanted_snr_sd": snr, "per_implanted_gene_r2_pct": r2_gene_pct,
                "n_replicates": reps,
                "resid_acc_mean": m_res, "resid_acc_sd": float(np.std(rep_res_acc)),
                "delta_resid_vs_snr0_pp": (m_res - snr0_resid) * 100.0,
                "power_resid_p05": float(np.mean(np.array(rep_res_p) < 0.05)),
                "fixw_inc_pp_mean": m_fw, "fixw_inc_pp_sd": float(np.std(rep_fw_pp)),
                "delta_fixw_vs_snr0_pp": m_fw - snr0_fixw,
                "power_fixw_p05": float(np.mean(np.array(rep_fw_p) < 0.05)),
            })
        print(f"  [R3 Power Done] {tname} (n={n_pairs}, Geo={geo_acc*100:.1f}%) in {time.time()-t0:.1f}s", flush=True)

    df_p = pd.DataFrame(rows)
    df_p.to_csv(V8_OUT / "v8_r3_multirep_power_mde_curve.csv", index=False)
    print(df_p.to_string(index=False), flush=True)


def run_3b_holm_dice_and_brainspan_audit() -> None:
    print("\n=== 3B: 10-Stratum Holm Audit, Unified MSC Dice Verification & BrainSpan Sensitivity ===", flush=True)
    cs = pd.read_csv(V7_OUT / "v7_harmonized_direct_shift_expr_summary.csv").copy()
    cs["p_holm_10_frozen"] = holm_adjust(cs["p_delta_frozen"].to_numpy())
    cs["p_holm_10_direct_shift"] = holm_adjust(cs["p_delta_direct_shift"].to_numpy())
    cs.to_csv(V8_OUT / "v8_harmonized_direct_shift_holm_summary.csv", index=False)
    print("--- 10-Stratum Direct Shift-Expr with Exact 10-Test Holm P ---")
    print(cs[["species", "network", "stratum", "n_valid", "auc_frozen_expr_med", "auc_direct_shift_expr_med",
              "auc_dist_prob_med", "delta_auc_direct_shift_med", "p_delta_direct_shift", "p_holm_10_direct_shift"]].to_string(index=False))

    # Exact unified MSC msc_valid Dice audit
    msc_dir = HUM_DATA / "midnight_scan_club"
    fslr_dir = HUM_DATA / "surface_reference/fsLR32k"
    lh_cort_idx = np.flatnonzero(nib.load(fslr_dir / "tpl-fsLR_hemi-L_den-32k_desc-nomedialwall_dparc.label.gii").darrays[0].data.astype(int) != 0)
    yeo7_29k = sio.loadmat(HUM_DATA / "functional_templates/yeo2011/fsLR32k/TY7.mat", squeeze_me=True)["lh_labels"][lh_cort_idx].astype(int)
    yeo17_29k = sio.loadmat(HUM_DATA / "functional_templates/yeo2011/fsLR32k/TY17.mat", squeeze_me=True)["lh_labels"][lh_cort_idx].astype(int)
    subjects = [f"MSC{i:02d}" for i in range(1, 11)]
    msc_raw = {}
    msc_valid = (yeo7_29k > 0) & (yeo17_29k > 0)
    for s in subjects:
        lab = np.rint(nib.load(msc_dir / f"sub-{s}_networks.dscalar.nii").get_fdata().ravel()[:29696]).astype(int)
        msc_raw[s] = lab
        msc_valid &= lab > 0

    def dice(a, b):
        return float(2.0 * np.sum(a & b) / max(np.sum(a) + np.sum(b), 1))

    d_sm_aud = [dice(np.isin(msc_raw[s], [10, 11, 12, 17])[msc_valid], (yeo7_29k == 2)[msc_valid]) for s in subjects]
    d_sm_a = [dice(np.isin(msc_raw[s], [10, 11, 17])[msc_valid], (yeo17_29k == 3)[msc_valid]) for s in subjects]
    d_dmn = [dice((msc_raw[s] == 1)[msc_valid], (yeo7_29k == 7)[msc_valid]) for s in subjects]
    dice_df = pd.DataFrame({"subject": subjects, "dice_sm_aud_yeo7": d_sm_aud, "dice_sma_yeo17": d_sm_a, "dice_dmn_yeo7": d_dmn})
    dice_df.to_csv(V8_OUT / "v8_msc_unified_mask_dice_per_subject.csv", index=False)
    print(f"\n--- Unified LH msc_valid (n_vtx={int(msc_valid.sum())}) Dice (n=10) ---")
    print(f"  SM+Aud vs Yeo7: med={np.median(d_sm_aud):.4f} (range {min(d_sm_aud):.3f}-{max(d_sm_aud):.3f})")
    print(f"  SM-A vs Yeo17:  med={np.median(d_sm_a):.4f} (range {min(d_sm_a):.3f}-{max(d_sm_a):.3f})")
    print(f"  DMN vs Yeo7:    med={np.median(d_dmn):.4f} (range {min(d_dmn):.3f}-{max(d_dmn):.3f})")
    print(f"  Wilcoxon SM+Aud vs DMN: P = {wilcoxon(d_sm_aud, d_dmn).pvalue:.4f}")

    # BrainSpan definition sensitivity table
    bs = pd.read_csv(HUM_AN / "h1_brainspan_independent_transfer.csv")
    bs_key = bs[bs["target"].isin(["Yeo7_2_SomMot", "Yeo7_7_Default", "Smith_IC6_Sensorimotor", "Smith_IC4_Default mode"])].copy()
    bs_key.to_csv(V8_OUT / "v8_brainspan_definition_sensitivity.csv", index=False)
    print("\n--- BrainSpan Network-Definition Sensitivity (11 Cortical Regions) ---")
    print(bs_key[["family", "target", "n_regions", "brainspan_transfer_rho", "p_perm_two", "q_perm_two"]].to_string(index=False))


def main() -> None:
    with threadpool_limits(limits=4):
        run_3a_r3_multirep_power()
        run_3b_holm_dice_and_brainspan_audit()


if __name__ == "__main__":
    main()
