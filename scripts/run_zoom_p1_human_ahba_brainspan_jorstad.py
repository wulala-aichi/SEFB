"""P1 Methodological Sensitivity Control — ZOOM (Nie et al., Nature Methods 2026) Human Pipeline:
  Implements the published ZOOM two-stage framework (PLS + VIP + Differential Stability DS +
  Spatial/Lobe-Restricted Permutations + Stage-2 Cellular Gene-Set Specificity Scoring GSS) on:
    1A) AHBA Left-Hemisphere Macroscopic Decoding (PLS vs Ridge LODO) & Independent BrainSpan
        Adult RNA-seq Transfer (8 zero-overlap donors, 11 neocortical areas, 8/8 per-donor rho,
        unconstrained & exact 1,440 within-lobe permutations).
    1B) Stage-2 Cellular Decoding on Jorstad 2023 Human Cortical snRNA-seq Subclasses (24 subclasses,
        6,423 genes): computes ZOOM VIP x DS top-K (K = 30, 50, 100) positive/negative directional
        Gene Set Specificity Scores (GSS) with 2,000 matched-expression gene-set permutations + BH FDR.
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
from scipy.stats import false_discovery_control, spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT / "human_imaging_extension/analysis"))
import run_h1_ahba_build_and_macro_audit as h1  # noqa: E402

OUT = ROOT / "zoom_sensitivity_test"
OUT.mkdir(parents=True, exist_ok=True)


def compute_pls_vip(pls: PLSRegression) -> np.ndarray:
    """Exact Variable Importance in Projection (VIP) used by ZOOM (Nie et al., Nat. Methods 2026)."""
    T = pls.x_scores_          # (n_samples, A)
    W = pls.x_weights_         # (p_genes, A)
    Q = pls.y_loadings_        # (1, A)
    p, A = W.shape
    ssy = np.sum(T ** 2, axis=0) * np.sum(Q ** 2, axis=0)  # (A,)
    total_ssy = max(float(np.sum(ssy)), 1e-12)
    w_norm2 = np.sum(W ** 2, axis=0)
    w_unit2 = (W ** 2) / np.maximum(w_norm2[None, :], 1e-12)
    vip = np.sqrt(p * (w_unit2 @ ssy) / total_ssy)
    return vip


def compute_ahba_differential_stability(cx: pd.DataFrame, expr_srs: pd.DataFrame, genes: list[str]) -> pd.Series:
    """Compute gene-level Differential Stability (DS) across the 6 AHBA donors over Desikan-Killiany areas."""
    lh = (cx["hemisphere_ontology"] == "L").to_numpy()
    sub_cx = cx.loc[lh].copy()
    sub_X = expr_srs.loc[lh, genes].copy()
    # Group by (donor, dk_region) — fall back to structure_acronym if dk_region missing
    reg_col = "dk_region" if "dk_region" in sub_cx.columns else "structure_acronym"
    sub_X["donor"] = sub_cx["donor"].to_numpy()
    sub_X["reg"] = sub_cx[reg_col].astype(str).to_numpy()
    donors = sorted(sub_X["donor"].unique())
    donor_tables = {}
    for d in donors:
        dt = sub_X[sub_X["donor"] == d].drop(columns=["donor"]).groupby("reg").mean()
        donor_tables[d] = dt

    pair_corrs = []
    for i in range(len(donors)):
        for j in range(i + 1, len(donors)):
            d1, d2 = donor_tables[donors[i]], donor_tables[donors[j]]
            common = sorted(set(d1.index) & set(d2.index))
            if len(common) < 10:
                continue
            A = d1.loc[common, genes].to_numpy(dtype=np.float64)
            B = d2.loc[common, genes].to_numpy(dtype=np.float64)
            # Fast rank correlation across genes simultaneously
            rA = np.apply_along_axis(lambda v: pd.Series(v).rank().to_numpy(), 0, A)
            rB = np.apply_along_axis(lambda v: pd.Series(v).rank().to_numpy(), 0, B)
            rA -= rA.mean(axis=0, keepdims=True)
            rB -= rB.mean(axis=0, keepdims=True)
            num = np.sum(rA * rB, axis=0)
            den = np.sqrt(np.sum(rA * rA, axis=0) * np.sum(rB * rB, axis=0))
            pair_corrs.append(np.where(den > 1e-12, num / np.maximum(den, 1e-12), np.nan))
    ds_vals = np.nanmean(np.vstack(pair_corrs), axis=0)
    return pd.Series(ds_vals, index=genes, name="DS")


def run_human_zoom_suite() -> None:
    print("=== ZOOM P1 Human Sensitivity Suite (AHBA PLS+VIP+DS -> BrainSpan & Jorstad 2023) ===", flush=True)
    cx, expr_srs, _, _ = h1.build_ahba_cortical_cache()
    lh_mask = (cx["hemisphere_ontology"] == "L").to_numpy()
    donors_lh = cx.loc[lh_mask, "donor"].to_numpy()
    uniq_donors = sorted(np.unique(donors_lh))

    # Load BrainSpan adult 8 donors x 11 neocortical regions (exact match to H1b / v9_step1)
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
    bs_gene_reg = pd.DataFrame(bs_gene_sample.to_numpy(), index=bs_gene_sample.index, columns=bs_samp["structure_acronym"].to_numpy()).T.groupby(level=0).mean().loc[neo_regs]

    shared_genes = sorted(set(expr_srs.columns) & set(bs_gene_reg.columns))
    bs_sub = bs_gene_reg[shared_genes].to_numpy(dtype=np.float64)
    good_g = (np.nanstd(bs_sub, axis=0) > 1e-6) & (np.nanmean(bs_sub, axis=0) > 0.1)
    shared_genes = [g for g, ok in zip(shared_genes, good_g) if ok]

    print(f"Computing AHBA 6-donor Differential Stability (DS) across {len(shared_genes)} shared genes...", flush=True)
    ds_ser = compute_ahba_differential_stability(cx, expr_srs, shared_genes)
    ds_mask = (ds_ser > 0.10).to_numpy()
    print(f"  AHBA DS median = {ds_ser.median():.3f}; DS > 0.10 keeps {int(ds_mask.sum())}/{len(shared_genes)} genes.", flush=True)

    # Exact 1,440 within-lobe permutations for BrainSpan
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

    rng = np.random.default_rng(20261209)
    unres_perms = np.array([rng.permutation(len(neo_regs)) for _ in range(10000)])

    # Per-donor BrainSpan standardized matrices
    bs_donors = sorted(bs_samp["donor_id"].unique())
    bs_donor_mats = {}
    for d in bs_donors:
        ds_sub = bs_samp[bs_samp["donor_id"] == d]
        d_regs = sorted(ds_sub["structure_acronym"].unique())
        d_df = pd.DataFrame(
            bs_gene_sample.loc[shared_genes, ds_sub["column_num"].to_numpy()].to_numpy(),
            index=shared_genes, columns=ds_sub["structure_acronym"].to_numpy(),
        ).T.groupby(level=0).mean().loc[d_regs]
        arr = d_df.to_numpy(dtype=np.float64)
        sd = arr.std(axis=0)
        arr_z = np.where(sd > 1e-8, (arr - arr.mean(axis=0)) / np.where(sd > 1e-8, sd, 1.0), 0.0)
        bs_donor_mats[int(d)] = (d_regs, arr_z)

    X_ahba_all = StandardScaler().fit_transform(expr_srs.loc[lh_mask, shared_genes].to_numpy(dtype=np.float64))
    bs_z_all = StandardScaler().fit_transform(bs_gene_reg[shared_genes].to_numpy(dtype=np.float64))

    # Build targets: Yeo7 (all 7) + Smith IC4 (DMN) & IC6 (SM)
    targets = []
    for net_id in range(1, 8):
        y_s = (cx.loc[lh_mask, "yeo7_fs164k"].to_numpy() == net_id).astype(float)
        valid_s = cx.loc[lh_mask, "yeo7_fs164k"].to_numpy() > 0
        y_reg = np.array([
            float(np.mean(cx_mapped.loc[(cx_mapped["brainspan_region"] == r) & (cx_mapped["yeo7_fs164k"] > 0), "yeo7_fs164k"] == net_id))
            for r in neo_regs
        ])
        targets.append(("Yeo7_fs164k", f"Yeo7_{net_id}_{h1.YEO7_NAMES[net_id]}", y_s, valid_s, y_reg, True))

    for ic_num, lbl_ic in [(4, "Smith_IC4_Default_mode"), (6, "Smith_IC6_Sensorimotor")]:
        col = f"smith_ic{ic_num}"
        y_s = cx.loc[lh_mask, col].to_numpy(float)
        valid_s = np.isfinite(y_s)
        y_reg = np.array([float(cx_mapped.loc[cx_mapped["brainspan_region"] == r, col].mean()) for r in neo_regs])
        targets.append(("Smith2009_ICA", lbl_ic, y_s, valid_s, y_reg, False))

    # 1A: Compare ZOOM Stage-1 PLS (n_comp=2, 3; all genes vs DS>0.10) on AHBA LODO + BrainSpan Transfer
    macro_rows = []
    zoom_gene_tables = {}  # store VIP + RC + DS for SomMot & DMN targets for Stage 2!

    for family, tname, y_s, valid_s, y_reg, is_bin in targets:
        for mode_name, g_mask, n_comp in [
            ("ZOOM_PLS2_DSgt01", ds_mask, 2),
            ("ZOOM_PLS3_DSgt01", ds_mask, 3),
            ("ZOOM_PLS2_AllGenes", np.ones(len(shared_genes), dtype=bool), 2),
        ]:
            Xv = X_ahba_all[valid_s][:, g_mask]
            yv = y_s[valid_s]
            dv = donors_lh[valid_s]

            # LODO cross-validation on AHBA
            oof_pred = np.zeros(len(yv), dtype=np.float64)
            for d in uniq_donors:
                te = dv == d
                tr = ~te
                if not np.any(te):
                    continue
                pls_cv = PLSRegression(n_components=n_comp, scale=False).fit(Xv[tr], yv[tr])
                oof_pred[te] = pls_cv.predict(Xv[te]).ravel()
            lodo_metric = float(roc_auc_score(yv, oof_pred)) if is_bin else float(spearmanr(yv, oof_pred).statistic)

            # Fit full LH ZOOM PLS model -> transfer to independent BrainSpan (pooled & 8 individual donors)
            pls_full = PLSRegression(n_components=n_comp, scale=False).fit(Xv, yv)
            pred_bs = pls_full.predict(bs_z_all[:, g_mask]).ravel()
            obs_rho = float(spearmanr(pred_bs, y_reg).statistic)
            null_unres = h1.fast_rank_corr_cols(pred_bs, y_reg[unres_perms].T)
            p_unres = float((1 + np.sum(np.abs(null_unres) >= abs(obs_rho) - 1e-12)) / (len(null_unres) + 1))
            null_lobe = h1.fast_rank_corr_cols(pred_bs, y_reg[lobe_perms].T)
            p_lobe = float(np.mean(np.abs(null_lobe) >= abs(obs_rho) - 1e-12))

            d_rhos = []
            for d_id, (d_regs, d_z) in bs_donor_mats.items():
                d_idx = [reg_to_idx[r] for r in d_regs]
                pred_d = pls_full.predict(d_z[:, g_mask]).ravel()
                d_rhos.append(float(spearmanr(pred_d, y_reg[d_idx]).statistic))
            d_arr = np.asarray(d_rhos)

            macro_rows.append({
                "family": family, "target": tname, "zoom_mode": mode_name, "n_genes_used": int(g_mask.sum()),
                "ahba_lodo_auc_or_rho": lodo_metric, "brainspan_pooled_rho": obs_rho,
                "p_unres_two": p_unres, "p_lobe_two": p_lobe,
                "n_donors_pos": int(np.sum(d_arr > 0)), "donor_rho_min": float(d_arr.min()),
                "donor_rho_med": float(np.median(d_arr)), "donor_rho_max": float(d_arr.max()),
            })

            # Save gene VIP + RC + DS table for ZOOM_PLS2_DSgt01 on key networks
            if mode_name == "ZOOM_PLS2_DSgt01" and tname in ("Yeo7_2_SomMot", "Yeo7_7_Default", "Smith_IC4_Default_mode", "Smith_IC6_Sensorimotor"):
                vip = compute_pls_vip(pls_full)
                rc = pls_full.coef_.ravel()
                g_names_used = [g for g, keep in zip(shared_genes, g_mask) if keep]
                gdf = pd.DataFrame({
                    "gene": g_names_used,
                    "VIP": vip,
                    "RC": rc,
                    "DS": ds_ser.loc[g_names_used].to_numpy(),
                    "VIP_x_DS": vip * np.maximum(ds_ser.loc[g_names_used].to_numpy(), 0.0),
                    "direction": np.where(rc >= 0, "positive", "negative"),
                }).sort_values("VIP", ascending=False).reset_index(drop=True)
                zoom_gene_tables[tname] = gdf

    df_mac = pd.DataFrame(macro_rows)
    for (fam, mode), grp in df_mac.groupby(["family", "zoom_mode"]):
        if fam == "Yeo7_fs164k":
            idx = grp.index
            df_mac.loc[idx, "q_unres_two"] = false_discovery_control(grp["p_unres_two"].to_numpy(), method="bh")
            df_mac.loc[idx, "q_lobe_two"] = false_discovery_control(grp["p_lobe_two"].to_numpy(), method="bh")
    df_mac.to_csv(OUT / "zoom_p1_human_macro_pls_vs_brainspan.csv", index=False)
    print("\n--- 1A: Human ZOOM PLS vs BrainSpan (Yeo7 SomMot, DMN & Smith IC4/IC6) ---", flush=True)
    show_m = df_mac[df_mac["target"].isin(["Yeo7_2_SomMot", "Yeo7_7_Default", "Smith_IC4_Default_mode", "Smith_IC6_Sensorimotor"])]
    print(show_m[["target", "zoom_mode", "ahba_lodo_auc_or_rho", "brainspan_pooled_rho", "q_unres_two", "p_lobe_two", "q_lobe_two", "n_donors_pos", "donor_rho_min", "donor_rho_max"]].to_string(index=False), flush=True)

    # 1B: ZOOM Stage-2 Cellular Decoding (GSS across Jorstad 2023 24 Human Cortical Subclasses)
    print("\n=== 1B: ZOOM Stage-2 Cellular GSS Decoding on Jorstad 2023 (24 Human Cortical Subclasses) ===", flush=True)
    jor = pd.read_csv(ROOT / "human_imaging_extension/data/spatial_validation/Jorstad2023_nonspatial_regional_means/S1_M1_subclass_mean_expression.tsv.gz", sep="\t")
    # Build subclass x gene matrix (averaged across S1 & M1 for general cortical subclass specificity) + S1-M1 contrast matrix!
    j_mean = jor.groupby(["subclass", "gene"])["mean_expression"].mean().unstack(fill_value=0.0)
    j_s1 = jor[jor["area"] == "S1"].groupby(["subclass", "gene"])["mean_expression"].mean().unstack(fill_value=0.0)
    j_m1 = jor[jor["area"] == "M1"].groupby(["subclass", "gene"])["mean_expression"].mean().unstack(fill_value=0.0)
    j_diff = j_s1.reindex(index=j_mean.index, columns=j_mean.columns, fill_value=0.0) - j_m1.reindex(index=j_mean.index, columns=j_mean.columns, fill_value=0.0)

    # Gene-wise specificity across the 24 subclasses (z-score per gene across subclasses, ZOOM GSS core!)
    j_log = np.log2(1.0 + j_mean.to_numpy(dtype=np.float64))
    j_sd = j_log.std(axis=0)
    ok_j = j_sd > 1e-6
    j_genes = j_mean.columns[ok_j].to_numpy()
    j_z = (j_log[:, ok_j] - j_log[:, ok_j].mean(axis=0, keepdims=True)) / j_sd[None, ok_j]
    j_z_df = pd.DataFrame(j_z, index=j_mean.index, columns=j_genes)
    # Expression mean bins (10 deciles) for matched-expression gene-set permutation (scDRS / ZOOM style)
    g_mean_expr = j_log[:, ok_j].mean(axis=0)
    expr_bins = pd.qcut(g_mean_expr, q=10, labels=False, duplicates="drop")
    bin_to_idxs = {b: np.flatnonzero(expr_bins == b) for b in np.unique(expr_bins)}
    subclasses = list(j_z_df.index)
    subclass_group = jor.groupby("subclass")["group"].first().to_dict()

    gss_rows = []
    N_PERM = 2000
    rng_g = np.random.default_rng(20261210)
    for tname in ("Yeo7_2_SomMot", "Yeo7_7_Default", "Smith_IC4_Default_mode"):
        gdf = zoom_gene_tables[tname]
        gdf_in = gdf[gdf["gene"].isin(j_genes)].copy()
        for direction in ("positive", "negative"):
            sub_dir = gdf_in[gdf_in["direction"] == direction].sort_values("VIP_x_DS", ascending=False)
            for K in (30, 50, 100):
                top_df = sub_dir.head(K)
                top_g = top_df["gene"].to_numpy()
                w = top_df["VIP"].to_numpy(dtype=np.float64)
                w = w / w.sum()
                g_idx = pd.Index(j_genes).get_indexer(top_g)
                # Observed weighted GSS per subclass (24,)
                obs_gss = j_z[:, g_idx] @ w

                # Matched-expression-decile 2,000 null gene-set draws
                t_bins = expr_bins[g_idx]
                null_gss = np.zeros((len(subclasses), N_PERM), dtype=np.float64)
                for p_i in range(N_PERM):
                    rand_idx = np.array([rng_g.choice(bin_to_idxs[b]) for b in t_bins])
                    null_gss[:, p_i] = j_z[:, rand_idx] @ w

                p_one = (1.0 + np.sum(null_gss >= obs_gss[:, None] - 1e-12, axis=1)) / (N_PERM + 1.0)
                q_bh = false_discovery_control(p_one, method="bh")
                z_emp = (obs_gss - null_gss.mean(axis=1)) / np.maximum(null_gss.std(axis=1), 1e-9)

                for si, sc_name in enumerate(subclasses):
                    gss_rows.append({
                        "target": tname, "direction": direction, "gene_size_K": K,
                        "subclass": sc_name, "cell_class": subclass_group.get(sc_name, "other"),
                        "zoom_gss_score": float(obs_gss[si]), "zoom_gss_z": float(z_emp[si]),
                        "p_perm_one": float(p_one[si]), "q_bh_24sub": float(q_bh[si]),
                    })

    df_gss = pd.DataFrame(gss_rows)
    df_gss.to_csv(OUT / "zoom_p1_human_jorstad24_gss_enrichment.csv", index=False)

    print("\n--- Top Enriched Jorstad 2023 Human Subclasses (ZOOM K=50 positive genes, q < 0.05) ---", flush=True)
    for tname in ("Yeo7_2_SomMot", "Yeo7_7_Default", "Smith_IC4_Default_mode"):
        sub = df_gss[(df_gss["target"] == tname) & (df_gss["direction"] == "positive") & (df_gss["gene_size_K"] == 50)].sort_values("zoom_gss_z", ascending=False).head(6)
        print(f"\n[{tname} | K=50 positive]")
        print(sub[["subclass", "cell_class", "zoom_gss_score", "zoom_gss_z", "p_perm_one", "q_bh_24sub"]].to_string(index=False), flush=True)


def main() -> None:
    with threadpool_limits(limits=4):
        run_human_zoom_suite()


if __name__ == "__main__":
    main()
