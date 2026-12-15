"""v7 Methodological Hardening — Step 4 (Addresses Review #5 & #6):
  4A) Harmonized Human MSC & Yeo SomMot Definitions:
      - Fixes the Yeo7-vs-MSC Auditory mismatch:
          (i)  Primary Harmonized Yeo7 SomMot+Aud: Yeo7==2 vs MSC labels [10, 11, 12, 17] (Hand+Face+Auditory+Foot!)
          (ii) Pure Somatomotor Sensitivity:       Yeo17==3 (SomMotA) vs MSC labels [10, 11, 17] (Hand+Face+Foot!)
          (iii) Default Mode Network:              Yeo7==7 vs MSC label [1]
      - Also reports exact Dice vs Yeo before & after harmonization (eliminating artificial temporal-lobe "Group-only"!).
  4B) Equal-Capacity Direct Shift-Label Expression Model (`Expr_Shift`) Across BOTH Human & Mouse:
      - Directly answers Review #5 ('comparator asymmetry'): instead of ONLY using a frozen group-template
        expression score (collinear with boundary distance), fits a dedicated LPO-8 Ridge gene-expression
        model DIRECTLY on the other 9 individuals' conditional shift labels (Add vs Stay-out outside group;
        Retain vs Drop inside group), evaluated strictly out-of-sample on held-out individual s!
      - Reports BOTH Frozen Group Expr AND Direct Shift-Label Expr (`Expr_Shift`), alone and added to
        zero-leakage `Dist + Prob`!
  4C) TRULY SYMMETRIC Pairwise LPO-8 Priors & Seeds Retest (BOTH Human MSC & Awake Mouse):
      - Fixes the estimation asymmetry caught in Review #6: for EVERY unordered pair (i, j) (45 pairs),
        builds ONE shared 8-individual spatial prior S_{-i,-j} (Mouse) or ONE shared 8-individual
        consensus core seed seed_{-i,-j} (Human) AND ONE shared 8-individual reference template G_{-i,-j},
        re-estimates BOTH i's and j's split-half / session maps strictly from that EXACT SAME shared
        prior/seed, and evaluates Within(i) vs Between(i, j) with 100% estimation symmetry!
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
import warnings

import nibabel as nib
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.ndimage import binary_dilation, distance_transform_edt, generate_binary_structure
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dmn_boundary_scientific_review"))
sys.path.insert(0, str(ROOT / "mouse_external_validation/analysis"))
sys.path.insert(0, str(ROOT / "human_imaging_extension/analysis"))

import run_ic1_ic0_amplitude_width_and_geometry_null as g  # noqa: E402
from run_awake_rabies_cross_validation import (  # noqa: E402
    RABIES_PRIOR_DMN_IDX,
    RABIES_PRIOR_SM_IDX,
    dual_regression_maps,
    warp_rabies_3d_to_ccf_ap_dv_ml,
)
from run_h4_h5_msc_and_cellular_validation import dice, load_cifti1_lh_bold  # noqa: E402

EXT_DIR = ROOT / "mouse_external_validation"
RAB_PRE = EXT_DIR / "rabies_outputs/preprocess"
RAB_CC = EXT_DIR / "rabies_outputs/confound_correction"
RAB_AN = EXT_DIR / "rabies_outputs/analysis"
EXT_OUT = EXT_DIR / "analysis"
REG_DIR = EXT_OUT / "ccfv3_reg"

HUM_DATA = ROOT / "human_imaging_extension/data"
HUM_CACHE = ROOT / "human_imaging_extension/analysis/cache"
V7_OUT = ROOT / "v7_methodological_hardening"
V7_OUT.mkdir(parents=True, exist_ok=True)


def safe_wilcoxon(vals: np.ndarray) -> float:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 4 or np.all(np.abs(v) < 1e-12):
        return np.nan
    try:
        return float(wilcoxon(v, alternative="two-sided").pvalue)
    except Exception:
        return np.nan


def fit_eval_logistic(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, Yte: np.ndarray) -> float:
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(Xtr), Ytr)
    return float(roc_auc_score(Yte, clf.predict_proba(sc.transform(Xte))[:, 1]))


def sym_bnd_dist_mm(ca: np.ndarray, cb: np.ndarray) -> float:
    if len(ca) == 0 or len(cb) == 0:
        return np.nan
    return float(0.5 * (np.mean(cKDTree(cb).query(ca)[0]) + np.mean(cKDTree(ca).query(cb)[0])))


# ---------------------------------------------------------------------------
# HUMAN MSC: HARMONIZED SOMMOT + DIRECT SHIFT-LABEL EXPR + SYMMETRIC LPO-8 SEEDS
# ---------------------------------------------------------------------------
def run_human_v7() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=== 4A-C (Human MSC): Harmonized SomMot+Aud, Direct Shift-Label Expr & Symmetric LPO-8 Seed Retest ===", flush=True)
    cx_lh = pd.read_csv(HUM_CACHE / "ahba_lh_fs5_mapped.csv")
    cx_all = pd.read_csv(HUM_CACHE / "ahba_cortical_samples_annotated.csv")
    expr_all = pd.read_parquet(HUM_CACHE / "ahba_cortical_expression_srs.parquet")
    well_to_row = pd.Series(np.arange(len(cx_all)), index=cx_all["well_id"].to_numpy())
    X_lh = expr_all.iloc[well_to_row.loc[cx_lh["well_id"].to_numpy()].to_numpy(int)].to_numpy(dtype=np.float64)

    msc_dir = HUM_DATA / "midnight_scan_club"
    fslr_dir = HUM_DATA / "surface_reference/fsLR32k"
    surf_gii = nib.load(fslr_dir / "tpl-fsLR_den-32k_hemi-L_midthickness.surf.gii")
    lh_mid, lh_faces = surf_gii.darrays[0].data.astype(np.float64), surf_gii.darrays[1].data.astype(int)
    lh_cort_idx = np.flatnonzero(nib.load(fslr_dir / "tpl-fsLR_hemi-L_den-32k_desc-nomedialwall_dparc.label.gii").darrays[0].data.astype(int) != 0)
    coords_29k = lh_mid[lh_cort_idx]

    full_to_29k = np.full(len(lh_mid), -1, dtype=int)
    full_to_29k[lh_cort_idx] = np.arange(29696)
    f29 = full_to_29k[lh_faces]
    f29 = f29[np.all(f29 >= 0, axis=1)]
    edges_u = np.concatenate([f29[:, 0], f29[:, 1], f29[:, 2], f29[:, 1], f29[:, 2], f29[:, 0]])
    edges_v = np.concatenate([f29[:, 1], f29[:, 2], f29[:, 0], f29[:, 0], f29[:, 1], f29[:, 2]])

    yeo7_29k = sio.loadmat(HUM_DATA / "functional_templates/yeo2011/fsLR32k/TY7.mat", squeeze_me=True)["lh_labels"][lh_cort_idx].astype(int)
    yeo17_29k = sio.loadmat(HUM_DATA / "functional_templates/yeo2011/fsLR32k/TY17.mat", squeeze_me=True)["lh_labels"][lh_cort_idx].astype(int)

    subjects = [f"MSC{i:02d}" for i in range(1, 11)]
    msc_raw = {}
    msc_valid = (yeo7_29k > 0) & (yeo17_29k > 0)
    for s in subjects:
        lab = np.rint(nib.load(msc_dir / f"sub-{s}_networks.dscalar.nii").get_fdata().ravel()[:29696]).astype(int)
        msc_raw[s] = lab
        msc_valid &= lab > 0

    e_ok = msc_valid[edges_u] & msc_valid[edges_v]
    eu, ev = edges_u[e_ok], edges_v[e_ok]

    def surf_bnd(m29: np.ndarray) -> np.ndarray:
        return coords_29k[np.unique(eu[m29[eu] & (~m29[ev])])]

    # Three harmonized network definitions:
    #   1) SomMot_Harmonized_Yeo7: Yeo7==2 vs MSC [10, 11, 12, 17] (Hand+Face+Auditory+Foot!)
    #   2) SomMotA_Pure_Yeo17:     Yeo17==3 vs MSC [10, 11, 17]    (Pure motor/somatosensory without Auditory!)
    #   3) Default_Yeo7:           Yeo7==7 vs MSC [1]
    net_defs = [
        ("SomMot_Harmonized_Yeo7", yeo7_29k == 2, {s: np.isin(msc_raw[s], [10, 11, 12, 17]) for s in subjects}),
        ("SomMotA_Pure_Yeo17", yeo17_29k == 3, {s: np.isin(msc_raw[s], [10, 11, 17]) for s in subjects}),
        ("Default_Yeo7", yeo7_29k == 7, {s: msc_raw[s] == 1 for s in subjects}),
    ]

    for nname, ym, mdict in net_defs:
        dices = [dice(mdict[s][msc_valid], ym[msc_valid]) for s in subjects]
        print(f"  [Harmonization Check] {nname}: median Indiv vs Yeo Dice = {np.median(dices):.3f} (range {min(dices):.3f}-{max(dices):.3f})", flush=True)

    # Map LH AHBA samples (<= 10 mm)
    xyz_lh = cx_lh[["alleninf_mni_x", "alleninf_mni_y", "alleninf_mni_z"]].to_numpy(float)
    valid_29k_pos = np.flatnonzero(msc_valid)
    d_fslr, nn = cKDTree(coords_29k[valid_29k_pos]).query(xyz_lh)
    keep = d_fslr <= 10.0
    ahba_29k = valid_29k_pos[nn[keep]]
    sub_cx = cx_lh.loc[keep].reset_index(drop=True)
    sub_X = X_lh[keep]
    donors = sub_cx["donor"].to_numpy()
    uniq_donors = np.unique(donors)

    # 1) Direct Shift-Label Expression Model (`Expr_Shift`) + Frozen Group Expr on Harmonized Definitions!
    cond_rows = []
    for net_name, yeo_m, mdict in net_defs:
        y_yeo_a = yeo_m[ahba_29k]
        # Frozen LODO group-template score
        frozen_s = np.zeros(len(y_yeo_a))
        for d in uniq_donors:
            te = donors == d; tr = ~te
            sc = StandardScaler().fit(sub_X[tr])
            frozen_s[te] = Ridge(alpha=500.0).fit(sc.transform(sub_X[tr]), y_yeo_a[tr].astype(float)).predict(sc.transform(sub_X[te]))

        d_to_in = cKDTree(coords_29k[yeo_m & msc_valid]).query(coords_29k[ahba_29k])[0]
        d_to_out = cKDTree(coords_29k[(~yeo_m) & msc_valid]).query(coords_29k[ahba_29k])[0]
        y_ind_all = {s: mdict[s][ahba_29k].astype(int) for s in subjects}

        for stratum_name, s_mask, d_signed in [
            ("Outside_Group_Add_vs_StayOut", ~y_yeo_a, -d_to_in),
            ("Inside_Group_Retain_vs_Drop", y_yeo_a, +d_to_out),
        ]:
            ds_m = d_signed[s_mask]
            es_froz_m = frozen_s[s_mask]
            X_st = sub_X[s_mask]
            dn_st = donors[s_mask]

            # Helper: LODO Ridge expression predictor trained DIRECTLY on target probability vector `target_prob` inside stratum!
            def lodo_direct_shift_expr(target_prob: np.ndarray) -> np.ndarray:
                pred = np.zeros(len(target_prob))
                for d in uniq_donors:
                    te = dn_st == d; tr = ~te
                    if np.sum(tr) < 20:
                        continue
                    sc = StandardScaler().fit(X_st[tr])
                    pred[te] = Ridge(alpha=500.0).fit(sc.transform(X_st[tr]), target_prob[tr]).predict(sc.transform(X_st[te]))
                return pred

            for s in subjects:
                ys = y_ind_all[s][s_mask]
                n_pos, n_neg = int((ys == 1).sum()), int((ys == 0).sum())
                if n_pos < 5 or n_neg < 5:
                    cond_rows.append({
                        "species": "Human_MSC", "atlas": "AHBA_LODO", "network": net_name, "stratum": stratum_name,
                        "subject": s, "valid": False, "n_pos": n_pos, "n_neg": n_neg,
                        "auc_frozen_expr": np.nan, "auc_direct_shift_expr": np.nan, "auc_dist": np.nan, "auc_dist_prob": np.nan,
                        "delta_auc_frozen": np.nan, "delta_auc_direct_shift_expr": np.nan,
                    })
                    continue

                others = [o for o in subjects if o != s]
                # Test prob strictly from the 9 training subjects
                ps_te = np.mean([y_ind_all[o][s_mask] for o in others], axis=0)
                # Direct Shift-Label Expression model trained strictly on the 9 training subjects' shift-label frequency!
                es_shift_te = lodo_direct_shift_expr(ps_te)

                # Zero-leakage LPO-8 training features (each training subject o uses rem8 excluding BOTH s and o!)
                tr_y, tr_d, tr_p, tr_ef, tr_es = [], [], [], [], []
                for o in others:
                    rem8 = [k for k in others if k != o]
                    po_8 = np.mean([y_ind_all[k][s_mask] for k in rem8], axis=0)
                    es_shift_o = lodo_direct_shift_expr(po_8)
                    tr_y.append(y_ind_all[o][s_mask]); tr_d.append(ds_m); tr_p.append(po_8)
                    tr_ef.append(es_froz_m); tr_es.append(es_shift_o)

                Ytr, Dtr, Ptr = np.concatenate(tr_y), np.concatenate(tr_d), np.concatenate(tr_p)
                Ef_tr, Es_tr = np.concatenate(tr_ef), np.concatenate(tr_es)

                auc_dp = fit_eval_logistic(np.column_stack([Dtr, Dtr ** 2, Ptr]), Ytr, np.column_stack([ds_m, ds_m ** 2, ps_te]), ys)
                auc_dp_f = fit_eval_logistic(np.column_stack([Dtr, Dtr ** 2, Ptr, Ef_tr]), Ytr, np.column_stack([ds_m, ds_m ** 2, ps_te, es_froz_m]), ys)
                auc_dp_s = fit_eval_logistic(np.column_stack([Dtr, Dtr ** 2, Ptr, Es_tr]), Ytr, np.column_stack([ds_m, ds_m ** 2, ps_te, es_shift_te]), ys)

                cond_rows.append({
                    "species": "Human_MSC", "atlas": "AHBA_LODO", "network": net_name, "stratum": stratum_name,
                    "subject": s, "valid": True, "n_pos": n_pos, "n_neg": n_neg,
                    "auc_frozen_expr": float(roc_auc_score(ys, es_froz_m)),
                    "auc_direct_shift_expr": float(roc_auc_score(ys, es_shift_te)),
                    "auc_dist": float(roc_auc_score(ys, ds_m)),
                    "auc_dist_prob": auc_dp,
                    "delta_auc_frozen": auc_dp_f - auc_dp,
                    "delta_auc_direct_shift_expr": auc_dp_s - auc_dp,
                })

            v = pd.DataFrame([r for r in cond_rows if r["network"] == net_name and r["stratum"] == stratum_name and r["valid"]])
            print(
                f"  [Human {net_name} | {stratum_name}] n={len(v)}/10 (med_pos={v['n_pos'].median():.0f}) | "
                f"FrozenExpr={v['auc_frozen_expr'].median():.3f} | DirectShiftExpr={v['auc_direct_shift_expr'].median():.3f} | "
                f"Dist={v['auc_dist'].median():.3f} | D+Prob={v['auc_dist_prob'].median():.3f} | "
                f"dAUC_Frozen={v['delta_auc_frozen'].median():+.4f} (P={safe_wilcoxon(v['delta_auc_frozen']):.3f}) | "
                f"dAUC_DirectShift={v['delta_auc_direct_shift_expr'].median():+.4f} (P={safe_wilcoxon(v['delta_auc_direct_shift_expr']):.3f})",
                flush=True,
            )

    # 2) TRULY SYMMETRIC PAIRWISE LPO-8 SEED & TEMPLATE RETEST (Human MSC, ses-func01 vs ses-func02)
    print("  Computing TRULY SYMMETRIC Pairwise LPO-8 Seed + Template Retest (Human MSC)...", flush=True)
    bold_cache = {}
    for s in subjects:
        for ses in (1, 2):
            base_s = msc_dir / f"rest_repeats/sub-{s}/ses-func0{ses}"
            bold_cache[(s, ses)] = load_cifti1_lh_bold(
                base_s / f"sub-{s}_ses-func0{ses}_task-rest_bold_32k_fsLR.dtseries.nii",
                base_s / f"sub-{s}_ses-func0{ses}_task-rest_bold_32k_fsLR_tmask.txt",
            )

    retest_rows = []
    for net_name, yeo_m, mdict in [net_defs[0], net_defs[2]]:  # Harmonized SomMot_Yeo7 & Default_Yeo7
        ym_v = yeo_m & msc_valid
        k_yeo = int(ym_v.sum())

        # For EVERY unordered pair (si, sj), build ONE shared seed_{-i,-j} AND ONE shared template G_{-i,-j}
        # strictly from rem8, and compute BOTH si's and sj's ses1/ses2 maps from THAT EXACT SAME seed!
        pair_metrics = {s: {"add_w": [], "add_b": [], "drp_w": [], "drp_b": [], "shf_w": [], "shf_b": [], "bd_w": [], "bd_b": []} for s in subjects}

        for idx_i, si in enumerate(subjects):
            for idx_j in range(idx_i + 1, len(subjects)):
                sj = subjects[idx_j]
                rem8 = [k for k in subjects if k not in (si, sj)]
                f8 = np.mean([mdict[k] for k in rem8], axis=0)
                seed8 = (f8 >= (6.0 / 8.0 - 1e-9)) & ym_v
                if seed8.sum() < 20:
                    seed8 = (f8 >= (4.0 / 8.0 - 1e-9)) & ym_v
                thr8 = float(np.sort(f8[msc_valid])[-k_yeo])
                g8 = (f8 >= thr8) & msc_valid

                def get_ses_mask(subj: str, ses: int) -> tuple[np.ndarray, np.ndarray]:
                    bold, n_ret, _ = bold_cache[(subj, ses)]
                    ts = bold[seed8].mean(axis=0)
                    ts = (ts - ts.mean()) / max(ts.std(), 1e-6)
                    fc = (bold @ ts) / float(n_ret)
                    mk = (fc >= float(np.sort(fc[msc_valid])[-k_yeo])) & msc_valid
                    return mk, surf_bnd(mk)

                m1i, b1i = get_ses_mask(si, 1); m2i, b2i = get_ses_mask(si, 2)
                m1j, b1j = get_ses_mask(sj, 1); m2j, b2j = get_ses_mask(sj, 2)

                a1i, a2i = m1i & (~g8) & msc_valid, m2i & (~g8) & msc_valid
                a1j, a2j = m1j & (~g8) & msc_valid, m2j & (~g8) & msc_valid
                d1i, d2i = (~m1i) & g8 & msc_valid, (~m2i) & g8 & msc_valid
                d1j, d2j = (~m1j) & g8 & msc_valid, (~m2j) & g8 & msc_valid
                s1i, s2i, s1j, s2j = a1i | d1i, a2i | d2i, a1j | d1j, a2j | d2j

                add_b = 0.5 * (dice(a1i, a2j) + dice(a2i, a1j))
                drp_b = 0.5 * (dice(d1i, d2j) + dice(d2i, d1j))
                shf_b = 0.5 * (dice(s1i, s2j) + dice(s2i, s1j))
                bd_b = 0.5 * (sym_bnd_dist_mm(b1i, b2j) + sym_bnd_dist_mm(b2i, b1j))

                for sub_k, ak1, ak2, dk1, dk2, sk1, sk2, bk1, bk2 in [
                    (si, a1i, a2i, d1i, d2i, s1i, s2i, b1i, b2i),
                    (sj, a1j, a2j, d1j, d2j, s1j, s2j, b1j, b2j),
                ]:
                    pm = pair_metrics[sub_k]
                    pm["add_w"].append(dice(ak1, ak2)); pm["add_b"].append(add_b)
                    pm["drp_w"].append(dice(dk1, dk2)); pm["drp_b"].append(drp_b)
                    pm["shf_w"].append(dice(sk1, sk2)); pm["shf_b"].append(shf_b)
                    pm["bd_w"].append(sym_bnd_dist_mm(bk1, bk2)); pm["bd_b"].append(bd_b)

        for s in subjects:
            pm = pair_metrics[s]
            retest_rows.append({
                "species": "Human_MSC", "network": net_name, "subject": s,
                "add_w": float(np.nanmean(pm["add_w"])), "add_b": float(np.nanmean(pm["add_b"])),
                "add_delta": float(np.nanmean(pm["add_w"]) - np.nanmean(pm["add_b"])),
                "drop_w": float(np.nanmean(pm["drp_w"])), "drop_b": float(np.nanmean(pm["drp_b"])),
                "drop_delta": float(np.nanmean(pm["drp_w"]) - np.nanmean(pm["drp_b"])),
                "shift_w": float(np.nanmean(pm["shf_w"])), "shift_b": float(np.nanmean(pm["shf_b"])),
                "shift_delta": float(np.nanmean(pm["shf_w"]) - np.nanmean(pm["shf_b"])),
                "bnd_w_mm": float(np.nanmean(pm["bd_w"])), "bnd_b_mm": float(np.nanmean(pm["bd_b"])),
                "bnd_delta_mm": float(np.nanmean(pm["bd_b"]) - np.nanmean(pm["bd_w"])),
            })

        sr = pd.DataFrame([r for r in retest_rows if r["network"] == net_name])
        print(
            f"  [Human {net_name} FULL-SYMMETRIC LPO-8 Retest] "
            f"Add W={sr['add_w'].median():.3f} vs B={sr['add_b'].median():.3f} (P={safe_wilcoxon(sr['add_delta']):.4f}) | "
            f"Drop W={sr['drop_w'].median():.3f} vs B={sr['drop_b'].median():.3f} (P={safe_wilcoxon(sr['drop_delta']):.4f}) | "
            f"BndDist W={sr['bnd_w_mm'].median():.2f} vs B={sr['bnd_b_mm'].median():.2f} mm (P={safe_wilcoxon(sr['bnd_delta_mm']):.4f})",
            flush=True,
        )

    return pd.DataFrame(cond_rows), pd.DataFrame(retest_rows)


# ---------------------------------------------------------------------------
# AWAKE MOUSE: DIRECT SHIFT-LABEL EXPR + TRULY SYMMETRIC PAIRWISE LPO-8 PRIORS
# ---------------------------------------------------------------------------
def run_mouse_v7() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== 4B-C (Awake Mouse): Direct Shift-Label Expr & Truly Symmetric Pairwise LPO-8 Prior Retest ===", flush=True)
    ijk_lookup = np.load(REG_DIR / "rabies_ijk_for_ccfv3_200um.npy")
    ccf = g.ish.load_ccf_and_whitesell_200um()
    iso200 = ccf["iso200"]
    both_iso200 = iso200 & iso200[:, :, ::-1]
    k_target = {"Awake_SomMot": int((ccf["masks_200"]["comp_1"] & both_iso200).sum()),
                "Awake_DMN": int((ccf["masks_200"]["comp_0"] & both_iso200).sum())}

    rab_mask = nib.load(str(RAB_PRE / "main_wf/resample_template/registration_mask.nii.gz")).get_fdata() > 0.5
    dr_files = sorted((RAB_AN / "analysis_datasink/dual_regression_nii").rglob("*.nii.gz"))
    clean_files = sorted((RAB_CC / "confound_correction_datasink/cleaned_timeseries").rglob("*.nii.gz"))
    sub_dr = {next((f"sub-{k:02d}" for k in range(1, 11) if f"sub-{k:02d}" in p.name), p.stem[:6]): nib.load(str(p)).get_fdata(dtype=np.float32) for p in dr_files}
    subjects = sorted(sub_dr.keys())
    sub_ts = {next((f"sub-{k:02d}" for k in range(1, 11) if f"sub-{k:02d}" in p.name), p.stem[:6]): nib.load(str(p)).get_fdata(dtype=np.float32)[rab_mask, :].T for p in clean_files}

    # Load Allen 638850 (full 500-gene expression matrix) for Direct Shift-Label Expression Model!
    meta638 = pd.read_parquet(EXT_OUT / "allen638850_isocortex_bin200_meta.parquet")
    expr638 = pd.read_parquet(EXT_OUT / "allen638850_isocortex_bin200_expr.parquet")
    X638 = expr638.to_numpy(dtype=np.float64)
    a638_ijk = tuple(np.clip(np.floor(meta638[["x_mm", "y_mm", "z_mm"]].to_numpy() / 0.20).astype(int), 0, np.array(iso200.shape) - 1).T)
    areas638 = meta638["area"].to_numpy()
    uniq_a = sorted(pd.unique(areas638))
    area_ap = {a: float(meta638.loc[meta638["area"] == a, "x_mm"].mean()) for a in uniq_a}
    ap_sorted = sorted(uniq_a, key=lambda a: area_ap[a])
    gfolds638 = np.array([{(a): (i * 5) // len(ap_sorted) for i, a in enumerate(ap_sorted)}[a] for a in areas638], dtype=int)

    # Frozen 638850 group scores (exact match to v6)
    z_all3 = pd.concat([pd.read_parquet(g.DIR_06 / f"02_pseudobulk/Zhuang-ABCA-{k}_region.parquet") for k in (1, 2, 3)], ignore_index=True)
    shared477 = sorted(set(z_all3.columns) & set(expr638.columns))
    z_reg477 = z_all3.groupby("region", sort=True)[shared477].mean()
    areas43 = sorted(set(z_reg477.index) & set(meta638["area"].unique()))
    Xz477 = StandardScaler().fit_transform(z_reg477.loc[areas43, shared477].to_numpy(dtype=np.float64))
    W_z477 = np.linalg.solve(Xz477.T @ Xz477 + 500.0 * np.eye(len(shared477)), Xz477.T)
    X638_std = StandardScaler().fit_transform(expr638[shared477].to_numpy(dtype=np.float64))
    frozen_638 = {
        "Awake_SomMot": X638_std @ (W_z477 @ (meta638.groupby("area")["in_ic1"].mean().loc[areas43].to_numpy() - meta638.groupby("area")["in_ic1"].mean().loc[areas43].mean())),
        "Awake_DMN": X638_std @ (W_z477 @ (meta638.groupby("area")["in_ic0"].mean().loc[areas43].to_numpy() - meta638.groupby("area")["in_ic0"].mean().loc[areas43].mean())),
    }

    struct6 = generate_binary_structure(3, 1)

    def make_grp(dr4d: np.ndarray, ci: int, kv: int) -> np.ndarray:
        raw_g = warp_rabies_3d_to_ccf_ap_dv_ml(dr4d[:, :, :, ci], ijk_lookup, smooth_sigma=1.35)
        cont_g = 0.5 * (raw_g + raw_g[:, :, ::-1])
        gm = np.zeros_like(iso200)
        gm[both_iso200] = cont_g[both_iso200] >= float(np.sort(cont_g[both_iso200])[-kv])
        return (gm | gm[:, :, ::-1]) & both_iso200

    def dr_mask(vec: np.ndarray, k_iso: int) -> np.ndarray:
        v3 = np.zeros(rab_mask.shape, dtype=np.float32); v3[rab_mask] = vec
        cv = warp_rabies_3d_to_ccf_ap_dv_ml(v3, ijk_lookup, smooth_sigma=1.1)
        im = np.zeros_like(iso200)
        im[iso200] = cv[iso200] >= float(np.sort(cv[iso200])[-k_iso])
        return im

    def vox_bnd(m3d: np.ndarray) -> np.ndarray:
        return np.argwhere(m3d & binary_dilation((~m3d) & iso200, structure=struct6)).astype(float) * 0.20

    # 1) TRULY SYMMETRIC PAIRWISE LPO-8 PRIOR + TEMPLATE HALF-1 vs HALF-2 RETEST (45 pairs!)
    #    Also caches LPO-8 full-run masks & group templates for zero-leakage Direct Shift-Label Expr!
    lpo8_grp = {"Awake_SomMot": {}, "Awake_DMN": {}}
    lpo8_full = {"Awake_SomMot": {}, "Awake_DMN": {}}
    lpo8_din = {"Awake_SomMot": {}, "Awake_DMN": {}}
    lpo8_dout = {"Awake_SomMot": {}, "Awake_DMN": {}}
    pair_metrics = {nk: {s: {"add_w": [], "add_b": [], "drp_w": [], "drp_b": [], "shf_w": [], "shf_b": [], "bd_w": [], "bd_b": []} for s in subjects}
                    for nk in ["Awake_SomMot", "Awake_DMN"]}

    print("  Running ALL 45 Truly Symmetric Pairwise LPO-8 Dual Regressions (Full + H1 + H2)...", flush=True)
    for idx_i, si in enumerate(subjects):
        for idx_j in range(idx_i + 1, len(subjects)):
            sj = subjects[idx_j]
            rem8 = [k for k in subjects if k not in (si, sj)]
            dr_8 = np.mean([sub_dr[k] for k in rem8], axis=0)
            S_8 = dr_8[rab_mask, :]  # SHARED 8-mouse spatial prior excluding BOTH si & sj!

            tsi, tsj = sub_ts[si], sub_ts[sj]
            mi, mj = len(tsi) // 2, len(tsj) // 2
            # Re-estimate BOTH si and sj (Full, H1, H2) strictly against the EXACT SAME S_8!
            fi_8, h1i_8, h2i_8 = dual_regression_maps(tsi, S_8), dual_regression_maps(tsi[:mi], S_8), dual_regression_maps(tsi[mi:], S_8)
            fj_8, h1j_8, h2j_8 = dual_regression_maps(tsj, S_8), dual_regression_maps(tsj[:mj], S_8), dual_regression_maps(tsj[mj:], S_8)

            for nk, ci in [("Awake_SomMot", RABIES_PRIOR_SM_IDX), ("Awake_DMN", RABIES_PRIOR_DMN_IDX)]:
                gm8 = make_grp(dr_8, ci, k_target[nk])
                k_iso = int(gm8[iso200].sum())
                lpo8_grp[nk][(si, sj)] = gm8; lpo8_grp[nk][(sj, si)] = gm8
                d_in = distance_transform_edt(~gm8) * 0.20
                d_out = distance_transform_edt(gm8 | (~iso200)) * 0.20
                lpo8_din[nk][(si, sj)] = d_in; lpo8_din[nk][(sj, si)] = d_in
                lpo8_dout[nk][(si, sj)] = d_out; lpo8_dout[nk][(sj, si)] = d_out
                lpo8_full[nk][(si, sj)] = dr_mask(fj_8[:, ci], k_iso)
                lpo8_full[nk][(sj, si)] = dr_mask(fi_8[:, ci], k_iso)

                m1i, m2i = dr_mask(h1i_8[:, ci], k_iso), dr_mask(h2i_8[:, ci], k_iso)
                m1j, m2j = dr_mask(h1j_8[:, ci], k_iso), dr_mask(h2j_8[:, ci], k_iso)
                b1i, b2i, b1j, b2j = vox_bnd(m1i), vox_bnd(m2i), vox_bnd(m1j), vox_bnd(m2j)

                a1i, a2i = m1i & (~gm8) & iso200, m2i & (~gm8) & iso200
                a1j, a2j = m1j & (~gm8) & iso200, m2j & (~gm8) & iso200
                d1i, d2i = (~m1i) & gm8 & iso200, (~m2i) & gm8 & iso200
                d1j, d2j = (~m1j) & gm8 & iso200, (~m2j) & gm8 & iso200
                s1i, s2i, s1j, s2j = a1i | d1i, a2i | d2i, a1j | d1j, a2j | d2j

                add_b = 0.5 * (dice(a1i, a2j) + dice(a2i, a1j))
                drp_b = 0.5 * (dice(d1i, d2j) + dice(d2i, d1j))
                shf_b = 0.5 * (dice(s1i, s2j) + dice(s2i, s1j))
                bd_b = 0.5 * (sym_bnd_dist_mm(b1i, b2j) + sym_bnd_dist_mm(b2i, b1j))

                for sub_k, ak1, ak2, dk1, dk2, sk1, sk2, bk1, bk2 in [
                    (si, a1i, a2i, d1i, d2i, s1i, s2i, b1i, b2i),
                    (sj, a1j, a2j, d1j, d2j, s1j, s2j, b1j, b2j),
                ]:
                    pm = pair_metrics[nk][sub_k]
                    pm["add_w"].append(dice(ak1, ak2)); pm["add_b"].append(add_b)
                    pm["drp_w"].append(dice(dk1, dk2)); pm["drp_b"].append(drp_b)
                    pm["shf_w"].append(dice(sk1, sk2)); pm["shf_b"].append(shf_b)
                    pm["bd_w"].append(sym_bnd_dist_mm(bk1, bk2)); pm["bd_b"].append(bd_b)

    retest_rows = []
    for nk in ["Awake_SomMot", "Awake_DMN"]:
        for s in subjects:
            pm = pair_metrics[nk][s]
            retest_rows.append({
                "species": "Mouse_Awake_RABIES", "network": nk, "subject": s,
                "add_w": float(np.nanmean(pm["add_w"])), "add_b": float(np.nanmean(pm["add_b"])),
                "add_delta": float(np.nanmean(pm["add_w"]) - np.nanmean(pm["add_b"])),
                "drop_w": float(np.nanmean(pm["drp_w"])), "drop_b": float(np.nanmean(pm["drp_b"])),
                "drop_delta": float(np.nanmean(pm["drp_w"]) - np.nanmean(pm["drp_b"])),
                "shift_w": float(np.nanmean(pm["shf_w"])), "shift_b": float(np.nanmean(pm["shf_b"])),
                "shift_delta": float(np.nanmean(pm["shf_w"]) - np.nanmean(pm["shf_b"])),
                "bnd_w_mm": float(np.nanmean(pm["bd_w"])), "bnd_b_mm": float(np.nanmean(pm["bd_b"])),
                "bnd_delta_mm": float(np.nanmean(pm["bd_b"]) - np.nanmean(pm["bd_w"])),
            })
        sr = pd.DataFrame([r for r in retest_rows if r["network"] == nk])
        print(
            f"  [Mouse {nk} FULL-SYMMETRIC LPO-8 Retest] "
            f"Add W={sr['add_w'].median():.3f} vs B={sr['add_b'].median():.3f} (P={safe_wilcoxon(sr['add_delta']):.4f}) | "
            f"Drop W={sr['drop_w'].median():.3f} vs B={sr['drop_b'].median():.3f} (P={safe_wilcoxon(sr['drop_delta']):.4f}) | "
            f"Shift W={sr['shift_w'].median():.3f} vs B={sr['shift_b'].median():.3f} (P={safe_wilcoxon(sr['shift_delta']):.4f}) | "
            f"BndDist W={sr['bnd_w_mm'].median():.2f} vs B={sr['bnd_b_mm'].median():.2f} mm (P={safe_wilcoxon(sr['bnd_delta_mm']):.4f})",
            flush=True,
        )

    # 2) Direct Shift-Label Expression Model (`Expr_Shift`) on Allen 638850 (5-fold AP-block spatial OOF inside stratum!)
    grp_l9 = {"Awake_SomMot": {}, "Awake_DMN": {}}
    full_l9 = {"Awake_SomMot": {}, "Awake_DMN": {}}
    for s in subjects:
        others = [o for o in subjects if o != s]
        dr_9 = np.mean([sub_dr[o] for o in others], axis=0)
        df9 = dual_regression_maps(sub_ts[s], dr_9[rab_mask, :])
        for nk, ci in [("Awake_SomMot", RABIES_PRIOR_SM_IDX), ("Awake_DMN", RABIES_PRIOR_DMN_IDX)]:
            gm9 = make_grp(dr_9, ci, k_target[nk])
            grp_l9[nk][s] = gm9
            full_l9[nk][s] = dr_mask(df9[:, ci], int(gm9[iso200].sum()))

    def ap_oof_direct_shift_expr(X_st: np.ndarray, gf_st: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
        pred = np.zeros(len(y_prob))
        for gf in range(5):
            te = gf_st == gf; tr = ~te
            if np.sum(te) == 0 or np.sum(tr) < 50:
                continue
            sc = StandardScaler().fit(X_st[tr])
            pred[te] = Ridge(alpha=500.0).fit(sc.transform(X_st[tr]), y_prob[tr]).predict(sc.transform(X_st[te]))
        return pred

    cond_rows = []
    for nk in ["Awake_SomMot", "Awake_DMN"]:
        d_in_9 = {s: distance_transform_edt(~grp_l9[nk][s]) * 0.20 for s in subjects}
        d_out_9 = {s: distance_transform_edt(grp_l9[nk][s] | (~iso200)) * 0.20 for s in subjects}
        f_score = frozen_638[nk]
        for stratum_name, is_inside in [("Outside_Group_Add_vs_StayOut", False), ("Inside_Group_Retain_vs_Drop", True)]:
            for s in subjects:
                others = [o for o in subjects if o != s]
                gm_te = grp_l9[nk][s][a638_ijk].astype(bool)
                m_te = gm_te if is_inside else (~gm_te)
                ys = full_l9[nk][s][a638_ijk][m_te].astype(int)
                ds_te = +d_out_9[s][a638_ijk][m_te] if is_inside else -d_in_9[s][a638_ijk][m_te]
                ef_te = f_score[m_te]

                tr_masks_no_s = {o: lpo8_full[nk][(s, o)][a638_ijk].astype(int) for o in others}
                ps_te = np.mean([tr_masks_no_s[o] for o in others], axis=0)[m_te]
                es_te = ap_oof_direct_shift_expr(X638[m_te], gfolds638[m_te], ps_te)

                tr_y, tr_d, tr_p, tr_ef, tr_es = [], [], [], [], []
                for o in others:
                    gm_o = lpo8_grp[nk][(s, o)][a638_ijk].astype(bool)
                    m_o = gm_o if is_inside else (~gm_o)
                    yo = tr_masks_no_s[o][m_o]
                    do = +lpo8_dout[nk][(s, o)][a638_ijk][m_o] if is_inside else -lpo8_din[nk][(s, o)][a638_ijk][m_o]
                    rem8 = [k for k in others if k != o]
                    po = np.mean([tr_masks_no_s[k] for k in rem8], axis=0)[m_o]
                    eo_s = ap_oof_direct_shift_expr(X638[m_o], gfolds638[m_o], po)
                    tr_y.append(yo); tr_d.append(do); tr_p.append(po); tr_ef.append(f_score[m_o]); tr_es.append(eo_s)

                Ytr, Dtr, Ptr = np.concatenate(tr_y), np.concatenate(tr_d), np.concatenate(tr_p)
                Ef_tr, Es_tr = np.concatenate(tr_ef), np.concatenate(tr_es)

                auc_dp = fit_eval_logistic(np.column_stack([Dtr, Dtr ** 2, Ptr]), Ytr, np.column_stack([ds_te, ds_te ** 2, ps_te]), ys)
                auc_dp_f = fit_eval_logistic(np.column_stack([Dtr, Dtr ** 2, Ptr, Ef_tr]), Ytr, np.column_stack([ds_te, ds_te ** 2, ps_te, ef_te]), ys)
                auc_dp_s = fit_eval_logistic(np.column_stack([Dtr, Dtr ** 2, Ptr, Es_tr]), Ytr, np.column_stack([ds_te, ds_te ** 2, ps_te, es_te]), ys)

                cond_rows.append({
                    "species": "Mouse_Awake_RABIES", "atlas": "Allen_638850", "network": nk, "stratum": stratum_name,
                    "subject": s, "valid": True, "n_pos": int((ys == 1).sum()), "n_neg": int((ys == 0).sum()),
                    "auc_frozen_expr": float(roc_auc_score(ys, ef_te)),
                    "auc_direct_shift_expr": float(roc_auc_score(ys, es_te)),
                    "auc_dist": float(roc_auc_score(ys, ds_te)),
                    "auc_dist_prob": auc_dp,
                    "delta_auc_frozen": auc_dp_f - auc_dp,
                    "delta_auc_direct_shift_expr": auc_dp_s - auc_dp,
                })

            v = pd.DataFrame([r for r in cond_rows if r["network"] == nk and r["stratum"] == stratum_name])
            print(
                f"  [Mouse 638850 {nk} | {stratum_name}] n=10/10 | "
                f"FrozenExpr={v['auc_frozen_expr'].median():.3f} | DirectShiftExpr={v['auc_direct_shift_expr'].median():.3f} | "
                f"Dist={v['auc_dist'].median():.3f} | D+Prob={v['auc_dist_prob'].median():.3f} | "
                f"dAUC_Frozen={v['delta_auc_frozen'].median():+.4f} (P={safe_wilcoxon(v['delta_auc_frozen']):.3f}) | "
                f"dAUC_DirectShift={v['delta_auc_direct_shift_expr'].median():+.4f} (P={safe_wilcoxon(v['delta_auc_direct_shift_expr']):.3f})",
                flush=True,
            )

    return pd.DataFrame(cond_rows), pd.DataFrame(retest_rows)


def main() -> None:
    with threadpool_limits(limits=4):
        hc, hr = run_human_v7()
        mc, mr = run_mouse_v7()
        cond = pd.concat([hc, mc], ignore_index=True)
        ret = pd.concat([hr, mr], ignore_index=True)
        cond.to_csv(V7_OUT / "v7_harmonized_direct_shift_expr_per_subject.csv", index=False)
        ret.to_csv(V7_OUT / "v7_full_symmetric_lpo8_retest_per_subject.csv", index=False)

        c_sum = []
        for (sp, atl, net, st), sub in cond.groupby(["species", "atlas", "network", "stratum"], sort=False):
            v = sub[sub["valid"]]
            c_sum.append({
                "species": sp, "atlas": atl, "network": net, "stratum": st,
                "n_valid": int(len(v)), "pos_med": float(sub["n_pos"].median()),
                "auc_frozen_expr_med": float(v["auc_frozen_expr"].median()),
                "auc_direct_shift_expr_med": float(v["auc_direct_shift_expr"].median()),
                "auc_dist_med": float(v["auc_dist"].median()),
                "auc_dist_prob_med": float(v["auc_dist_prob"].median()),
                "delta_auc_frozen_med": float(v["delta_auc_frozen"].median()),
                "p_delta_frozen": safe_wilcoxon(v["delta_auc_frozen"].to_numpy()),
                "delta_auc_direct_shift_med": float(v["delta_auc_direct_shift_expr"].median()),
                "p_delta_direct_shift": safe_wilcoxon(v["delta_auc_direct_shift_expr"].to_numpy()),
            })
        pd.DataFrame(c_sum).to_csv(V7_OUT / "v7_harmonized_direct_shift_expr_summary.csv", index=False)

        r_sum = []
        for (sp, net), sub in ret.groupby(["species", "network"], sort=False):
            r_sum.append({
                "species": sp, "network": net, "n_subjects": int(len(sub)),
                "add_w_med": float(sub["add_w"].median()), "add_b_med": float(sub["add_b"].median()),
                "p_add": safe_wilcoxon(sub["add_delta"].to_numpy()),
                "drop_w_med": float(sub["drop_w"].median()), "drop_b_med": float(sub["drop_b"].median()),
                "p_drop": safe_wilcoxon(sub["drop_delta"].to_numpy()),
                "shift_w_med": float(sub["shift_w"].median()), "shift_b_med": float(sub["shift_b"].median()),
                "p_shift": safe_wilcoxon(sub["shift_delta"].to_numpy()),
                "bnd_w_mm_med": float(sub["bnd_w_mm"].median()), "bnd_b_mm_med": float(sub["bnd_b_mm"].median()),
                "p_bnd": safe_wilcoxon(sub["bnd_delta_mm"].to_numpy()),
            })
        pd.DataFrame(r_sum).to_csv(V7_OUT / "v7_full_symmetric_lpo8_retest_summary.csv", index=False)
        print(f"\n[DONE] Saved Step 4 harmonized direct-shift & full-symmetric LPO-8 tables to {V7_OUT}", flush=True)


if __name__ == "__main__":
    main()
