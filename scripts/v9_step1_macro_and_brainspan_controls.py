"""v9 Submission Finalization — Step 1:
  1A) Allen 638850 (n = 1) Macro Sensitivity Controls (3D unilateral folded 2-mm spatial blocks):
      - (i) Shared 638850-sampled Whitesell target (v8 mean_restored_oof baseline)
      - (ii) Source-side Whitesell area-fraction target (region_cortical_hierarchy_proxy_table_v2.csv),
             trained on source-side fractions and evaluated on 638850
      - (iii) Pure spatial centroid interpolation baseline (1.0 mm Gaussian kernel on training-area
              centroids under identical 3D folds & buffers; zero gene expression!)
  1B) BrainSpan Independent Adult RNA-seq (8 zero-overlap donors, 11 neocortical areas):
      - Per-donor Spearman rho consistency for all 8 independent donors individually
      - Exact within-lobe restricted permutation test (5! x 2! x 3! x 1! = 1,440 exact permutations
        within Frontal, Parietal, Temporal, Occipital lobes) alongside unconstrained permutation.
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _Path
_CODE_ROOT = _Path(__file__).resolve().parents[1]
for _d in (_CODE_ROOT / 'lib', _CODE_ROOT / 'scripts'):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
_PORTABLE_DATA_ROOT = _os.environ.get('ALLEN_DATA_ROOT', str(_CODE_ROOT))


from itertools import permutations, product
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import false_discovery_control, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mouse_external_validation/analysis"))
sys.path.insert(0, str(ROOT / "human_imaging_extension/analysis"))

from run_allen638850_apples_to_apples import build_moran_surrogates, fast_rank_corr_cols  # noqa: E402
import run_h1_ahba_build_and_macro_audit as h1  # noqa: E402

EXT_AN = ROOT / "mouse_external_validation/analysis"
ZH_PSEUDO = ROOT / "dmn_next_priority_analyses_outputs/P0_publication/06_animal_resolved_validation/02_pseudobulk"
HIER_CSV = ROOT / "whole_brain_neuroscience_questions_v2_outputs/03_boundary_hierarchy_gradients/region_cortical_hierarchy_proxy_table_v2.csv"
V9_OUT = ROOT / "v9_submission_finalization"
V9_OUT.mkdir(parents=True, exist_ok=True)


def run_1a_allen638850_controls() -> None:
    print("=== 1A: Allen 638850 Macro Sensitivity Controls (Source-Side Target & 1-mm Spatial Centroid Interp) ===", flush=True)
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

    hier = pd.read_csv(HIER_CSV).set_index("region")
    Xz_raw = z_reg.loc[areas, shared].to_numpy(dtype=np.float64)
    Xa_raw = a_reg.loc[areas, shared].to_numpy(dtype=np.float64)
    coords_3d = meta.groupby("area")[["x_mm", "y_mm", "z_fold"]].mean().loc[areas].to_numpy(dtype=np.float64)
    D_area = cdist(coords_3d, coords_3d)
    blk_ids = np.array([f"{int(np.floor(c[0]/2.0))}_{int(np.floor(c[1]/2.0))}_{int(np.floor(c[2]/2.0))}" for c in coords_3d])
    uniq_b = sorted(np.unique(blk_ids))

    y_638 = {ic: meta.groupby("area")[f"in_ic{ic}"].mean().loc[areas].to_numpy(dtype=np.float64) for ic in [1, 2, 3, 4, 0]}
    y_src = {ic: hier.loc[areas, f"Whitesell_IC_comp_{ic}_fraction"].to_numpy(dtype=np.float64) for ic in [1, 2, 3, 4, 0]}

    # Same Moran surrogates on 638850 target AND source target
    surr_638 = {ic: build_moran_surrogates(coords_3d, y_638[ic], n_draws=2000, seed=400 + ic) for ic in [1, 2, 3, 4, 0]}
    surr_src = {ic: build_moran_surrogates(coords_3d, y_src[ic], n_draws=2000, seed=400 + ic) for ic in [1, 2, 3, 4, 0]}

    rows_summary = []

    # (1) Gene model: shared 638850 target vs source-side Whitesell target (both evaluated on 638850!)
    for ctrl_name, y_train_dict, surr_train_dict in [
        ("gene_638850_target_mean_restored", y_638, surr_638),
        ("gene_source_whitesell_target_mean_restored", y_src, surr_src),
    ]:
        spec_obs = {ic: [] for ic in [1, 2, 3, 4, 0]}
        spec_surr = {ic: [] for ic in [1, 2, 3, 4, 0]}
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
                for ic in [1, 2, 3, 4, 0]:
                    Y_tr_all = np.column_stack([y_train_dict[ic], surr_train_dict[ic]])
                    Y_ev_all = np.column_stack([y_638[ic], surr_638[ic]])
                    P_all = np.zeros_like(Y_tr_all)
                    for tr, te, H_te in fold_ops:
                        mu_tr = Y_tr_all[tr].mean(axis=0, keepdims=True)
                        P_all[te] = H_te @ (Y_tr_all[tr] - mu_tr) + mu_tr
                    rho_obs = float(spearmanr(Y_ev_all[:, 0], P_all[:, 0]).statistic)
                    ref_rhos = fast_rank_corr_cols(P_all[:, 1:], Y_ev_all[:, 1:])
                    spec_obs[ic].append(rho_obs)
                    spec_surr[ic].append(ref_rhos)

        sub = []
        for ic in [1, 2, 3, 4, 0]:
            obs_vec = np.array(spec_obs[ic])
            surr_mat = np.vstack(spec_surr[ic])
            obs_med = float(np.median(obs_vec))
            surr_meds = np.median(surr_mat, axis=0)
            p_omni = float((1 + np.sum(surr_meds >= obs_med)) / (len(surr_meds) + 1))
            sub.append({
                "control_model": ctrl_name, "scheme": "3D_unilateral_folded", "component": f"IC{ic}",
                "n_specs": len(obs_vec), "rho_min": float(obs_vec.min()), "rho_med": obs_med, "rho_max": float(obs_vec.max()),
                "omni_null_p95": float(np.percentile(surr_meds, 95)), "p_omnibus_5net": p_omni,
            })
        sdf = pd.DataFrame(sub)
        sdf["q_omnibus_5net"] = false_discovery_control(sdf["p_omnibus_5net"].to_numpy(), method="bh")
        rows_summary.append(sdf)

    # (2) Pure Spatial Centroid 1-mm Gaussian Kernel Interpolation Baseline (zero gene expression!)
    sub_sp = []
    for ic in [1, 2, 3, 4, 0]:
        sp_obs_vec = []
        sp_surr_list = []
        Y_all = np.column_stack([y_638[ic], surr_638[ic]])
        for buf_mm in [0.0, 1.0, 1.5, 2.0]:
            P_sp = np.zeros_like(Y_all)
            for b in uniq_b:
                te = blk_ids == b
                d_to_te = D_area[:, np.flatnonzero(te)].min(axis=1)
                tr = (~te) & (d_to_te > buf_mm)
                D_te_tr = D_area[np.ix_(te, tr)]
                K = np.exp(-0.5 * (D_te_tr / 1.0) ** 2)
                K = K / np.maximum(K.sum(axis=1, keepdims=True), 1e-12)
                P_sp[te] = K @ Y_all[tr]
            rho_obs = float(spearmanr(Y_all[:, 0], P_sp[:, 0]).statistic)
            ref_rhos = fast_rank_corr_cols(P_sp[:, 1:], Y_all[:, 1:])
            sp_obs_vec.append(rho_obs)
            sp_surr_list.append(ref_rhos)
        obs_vec = np.array(sp_obs_vec)
        surr_mat = np.vstack(sp_surr_list)
        obs_med = float(np.median(obs_vec))
        surr_meds = np.median(surr_mat, axis=0)
        p_omni = float((1 + np.sum(surr_meds >= obs_med)) / (len(surr_meds) + 1))
        sub_sp.append({
            "control_model": "spatial_centroid_gaussian_1mm_baseline", "scheme": "3D_unilateral_folded",
            "component": f"IC{ic}", "n_specs": len(obs_vec),
            "rho_min": float(obs_vec.min()), "rho_med": obs_med, "rho_max": float(obs_vec.max()),
            "omni_null_p95": float(np.percentile(surr_meds, 95)), "p_omnibus_5net": p_omni,
        })
    sdf_sp = pd.DataFrame(sub_sp)
    sdf_sp["q_omnibus_5net"] = false_discovery_control(sdf_sp["p_omnibus_5net"].to_numpy(), method="bh")
    rows_summary.append(sdf_sp)

    out_df = pd.concat(rows_summary, ignore_index=True)
    out_df.to_csv(V9_OUT / "v9_allen638850_sensitivity_controls.csv", index=False)
    print(out_df.to_string(index=False), flush=True)


def run_1b_brainspan_donor_and_lobe_perm() -> None:
    print("\n=== 1B: BrainSpan Per-Donor Consistency (n = 8) & Exact Within-Lobe Permutation (1,440 perms) ===", flush=True)
    cx, expr_srs, _, _ = h1.build_ahba_cortical_cache()
    bs_samp = pd.read_csv(h1.DATA / "brainspan_rnaseq/adult_18plus_samples.tsv", sep="\t")
    bs_expr = pd.read_csv(h1.DATA / "brainspan_rnaseq/adult_18plus_gene_RPKM.tsv.gz", sep="\t")
    neo_regs = sorted(h1.BRAINSPAN_TO_AHBA_PATTERNS.keys())
    bs_samp = bs_samp[bs_samp["structure_acronym"].isin(neo_regs)].copy()

    sname = cx["structure_name"].astype(str).str.lower()
    ahba_bs_reg = pd.Series("", index=cx.index)
    for breg, pats in h1.BRAINSPAN_TO_AHBA_PATTERNS.items():
        m = np.zeros(len(cx), dtype=bool)
        for p in pats:
            m |= sname.str.contains(p, regex=False).to_numpy()
        ahba_bs_reg.loc[m & (ahba_bs_reg == "")] = breg
    cx_mapped = cx.assign(brainspan_region=ahba_bs_reg)

    bs_expr = bs_expr[bs_expr["gene_symbol"].notna()].copy()
    sample_cols = [f"BS_col_{int(c)}" for c in bs_samp["column_num"]]
    bs_mat = np.log2(1.0 + bs_expr[sample_cols].to_numpy(dtype=np.float64))
    bs_gene_sample = pd.DataFrame(bs_mat, index=bs_expr["gene_symbol"].astype(str), columns=bs_samp["column_num"].to_numpy()).groupby(level=0).mean()

    # Mean across all 8 donors per region (exact match to H1b!)
    bs_reg_cols = bs_samp["structure_acronym"].to_numpy()
    bs_gene_reg = pd.DataFrame(bs_gene_sample.to_numpy(), index=bs_gene_sample.index, columns=bs_reg_cols).T.groupby(level=0).mean().loc[neo_regs]

    shared_genes = sorted(set(expr_srs.columns) & set(bs_gene_reg.columns))
    bs_sub = bs_gene_reg[shared_genes].to_numpy(dtype=np.float64)
    good_g = (np.nanstd(bs_sub, axis=0) > 1e-6) & (np.nanmean(bs_sub, axis=0) > 0.1)
    shared_genes = [g for g, ok in zip(shared_genes, good_g) if ok]
    bs_z = StandardScaler().fit_transform(bs_gene_reg[shared_genes].to_numpy(dtype=np.float64))

    lh_mask = (cx["hemisphere_ontology"] == "L").to_numpy()
    X_ahba_lh = StandardScaler().fit_transform(expr_srs.loc[lh_mask, shared_genes].to_numpy(dtype=np.float64))

    # Build exact 1,440 within-lobe permutations across the 4 anatomical lobes
    lobe_groups = {
        "Frontal": ["DFC", "M1C", "MFC", "OFC", "VFC"],
        "Parietal": ["IPC", "S1C"],
        "Temporal": ["A1C", "ITC", "STC"],
        "Occipital": ["V1C"],
    }
    reg_to_idx = {r: i for i, r in enumerate(neo_regs)}
    lobe_idx_lists = [[reg_to_idx[r] for r in regs] for regs in lobe_groups.values()]
    lobe_perms = []
    for combo in product(*[list(permutations(idxs)) for idxs in lobe_idx_lists]):
        perm = np.arange(len(neo_regs), dtype=int)
        for orig_idxs, new_idxs in zip(lobe_idx_lists, combo):
            for o, n in zip(orig_idxs, new_idxs):
                perm[o] = n
        lobe_perms.append(perm)
    lobe_perms = np.asarray(lobe_perms, dtype=int)
    assert len(lobe_perms) == 1440, f"Expected 1440 exact within-lobe perms, got {len(lobe_perms)}"

    # Per-donor regional matrices (8 independent adult donors)
    donors = sorted(bs_samp["donor_id"].unique())
    donor_mats = {}
    for d in donors:
        ds = bs_samp[bs_samp["donor_id"] == d]
        d_regs = sorted(ds["structure_acronym"].unique())
        d_df = pd.DataFrame(
            bs_gene_sample.loc[shared_genes, ds["column_num"].to_numpy()].to_numpy(),
            index=shared_genes,
            columns=ds["structure_acronym"].to_numpy(),
        ).T.groupby(level=0).mean().loc[d_regs]
        # Z-score per gene across each donor's available neocortical areas (handling zero-sd genes safely)
        arr = d_df.to_numpy(dtype=np.float64)
        sd = arr.std(axis=0)
        arr_z = np.where(sd > 1e-8, (arr - arr.mean(axis=0)) / np.where(sd > 1e-8, sd, 1.0), 0.0)
        donor_mats[int(d)] = (d_regs, arr_z)

    # Targets: Yeo7 + Smith2009
    targets = []
    for net_id in range(1, 8):
        y_s = (cx.loc[lh_mask, "yeo7_fs164k"].to_numpy() == net_id).astype(float)
        y_reg = np.array([
            float(np.mean(cx_mapped.loc[(cx_mapped["brainspan_region"] == r) & (cx_mapped["yeo7_fs164k"] > 0), "yeo7_fs164k"] == net_id))
            for r in neo_regs
        ])
        targets.append(("Yeo7_fs164k", f"Yeo7_{net_id}_{h1.YEO7_NAMES[net_id]}", y_s, cx.loc[lh_mask, "yeo7_fs164k"].to_numpy() > 0, y_reg))

    comps = pd.read_csv(h1.DATA / "smith2009/components.tsv", sep="\t")
    for _, crow in comps.iterrows():
        ic_num = int(crow["paper_map_1based"])
        if ic_num == 5:
            continue
        col = f"smith_ic{ic_num}"
        y_s = cx.loc[lh_mask, col].to_numpy(float)
        y_reg = np.array([float(cx_mapped.loc[cx_mapped["brainspan_region"] == r, col].mean()) for r in neo_regs])
        targets.append(("Smith2009_ICA", f"Smith_IC{ic_num}_{crow['network']}", y_s, np.isfinite(y_s), y_reg))

    rng = np.random.default_rng(20261207)
    unres_perms = np.array([rng.permutation(len(neo_regs)) for _ in range(10000)])

    sum_rows = []
    donor_rows = []
    for family, name, y_s, valid_s, y_reg in targets:
        if np.std(y_reg) < 1e-8:
            continue
        model = Ridge(alpha=500.0).fit(X_ahba_lh[valid_s], y_s[valid_s])
        pred_bs = model.predict(bs_z)
        obs_rho = float(spearmanr(pred_bs, y_reg).statistic)

        # Unconstrained permutation (two-sided, exact H1b replication)
        null_unres = h1.fast_rank_corr_cols(pred_bs, y_reg[unres_perms].T)
        p_unres_two = float((1 + np.sum(np.abs(null_unres) >= abs(obs_rho) - 1e-12)) / (len(null_unres) + 1))

        # Exact 1,440 within-lobe permutation (exact two-sided & one-sided positive)
        null_lobe = h1.fast_rank_corr_cols(pred_bs, y_reg[lobe_perms].T)
        p_lobe_two = float(np.mean(np.abs(null_lobe) >= abs(obs_rho) - 1e-12))
        p_lobe_one = float(np.mean(null_lobe >= obs_rho - 1e-12))

        # Per-donor Spearman rho across the 8 independent BrainSpan donors
        d_rhos = []
        for d, (d_regs, d_z) in donor_mats.items():
            d_idx = [reg_to_idx[r] for r in d_regs]
            y_d = y_reg[d_idx]
            if np.std(y_d) < 1e-8 or len(d_regs) < 4:
                continue
            pred_d = model.predict(d_z)
            r_d = float(spearmanr(pred_d, y_d).statistic)
            d_rhos.append(r_d)
            donor_rows.append({"family": family, "target": name, "donor_id": d, "n_regions": len(d_regs), "donor_rho": r_d})

        d_arr = np.asarray(d_rhos, dtype=float)
        sum_rows.append({
            "family": family, "target": name, "n_regions": len(neo_regs), "n_shared_genes": len(shared_genes),
            "pooled_rho": obs_rho, "p_unres_two": p_unres_two,
            "n_lobe_perms": len(lobe_perms), "p_lobe_two": p_lobe_two, "p_lobe_one_pos": p_lobe_one,
            "n_donors": len(d_arr), "n_donors_pos": int(np.sum(d_arr > 0)),
            "donor_rho_min": float(d_arr.min()), "donor_rho_med": float(np.median(d_arr)), "donor_rho_max": float(d_arr.max()),
        })

    df_sum = pd.DataFrame(sum_rows)
    for fam in df_sum["family"].unique():
        m = df_sum["family"] == fam
        df_sum.loc[m, "q_unres_two"] = false_discovery_control(df_sum.loc[m, "p_unres_two"].to_numpy(), method="bh")
        df_sum.loc[m, "q_lobe_two"] = false_discovery_control(df_sum.loc[m, "p_lobe_two"].to_numpy(), method="bh")
        df_sum.loc[m, "q_lobe_one_pos"] = false_discovery_control(df_sum.loc[m, "p_lobe_one_pos"].to_numpy(), method="bh")
    df_sum.to_csv(V9_OUT / "v9_brainspan_donor_and_lobe_restricted_perm.csv", index=False)
    pd.DataFrame(donor_rows).to_csv(V9_OUT / "v9_brainspan_per_donor_rhos.csv", index=False)
    print(df_sum.to_string(index=False), flush=True)


def main() -> None:
    with threadpool_limits(limits=1):
        if not (V9_OUT / "v9_allen638850_sensitivity_controls.csv").exists():
            run_1a_allen638850_controls()
        run_1b_brainspan_donor_and_lobe_perm()


if __name__ == "__main__":
    main()
