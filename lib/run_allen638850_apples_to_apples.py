"""Apples-to-apples Allen 638850 External MERFISH Replication (matching Zhuang-ABCA
Fig. 2a-b regional refitted nulls, depth-averaged cortical column localization, and
exact local-pair inner-CV fusion selector from Fig. 3d & Human H3).
Uses the already-cached `allen638850_isocortex_bin200_{meta,expr}.parquet` (< 20 s).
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

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import false_discovery_control, rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

WORKSPACE = Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve()
ZH_PSEUDO = WORKSPACE / "dmn_next_priority_analyses_outputs/P0_publication/06_animal_resolved_validation/02_pseudobulk"
OUT = WORKSPACE / "mouse_external_validation/analysis"
WEIGHTS = np.array([0.0, 0.125, 0.25, 0.5, 1.0, 2.0])


def fast_rank_corr_cols(pred: np.ndarray, targets: np.ndarray) -> np.ndarray:
    rx = np.apply_along_axis(rankdata, 0, pred)
    ry = np.apply_along_axis(rankdata, 0, targets)
    rx -= rx.mean(axis=0, keepdims=True)
    ry -= ry.mean(axis=0, keepdims=True)
    return np.sum(rx * ry, axis=0) / np.maximum(np.linalg.norm(rx, axis=0) * np.linalg.norm(ry, axis=0), 1e-12)


def build_moran_surrogates(coords: np.ndarray, y: np.ndarray, n_draws: int = 2000, seed: int = 2026) -> np.ndarray:
    """Spectral Moran-matched spatial autocorrelation surrogates (exact match to H1 / Fig. 2)."""
    rng = np.random.default_rng(seed)
    D = cdist(coords, coords)
    med_d = float(np.median(D[D > 0]))
    W = np.exp(-D / med_d)
    np.fill_diagonal(W, 0.0)
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    W = 0.5 * (W + W.T)
    evals, evecs = np.linalg.eigh(W)
    yc = y - y.mean()
    # Keep exact spatial power spectrum of y on the graph Laplacian eigenbasis (phase randomization)
    coeffs = evecs.T @ yc
    signs = rng.choice([-1.0, 1.0], size=(len(y), n_draws))
    # Preserve DC mode sign
    signs[-1, :] = 1.0
    surr = evecs @ (coeffs[:, None] * signs)
    return surr


def block_bootstrap(vals: np.ndarray, blocks: np.ndarray, n_boot: int = 4000, seed: int = 2026):
    rng = np.random.default_rng(seed)
    uniq_b = np.unique(blocks)
    b_sums = np.array([vals[blocks == b].sum() for b in uniq_b], dtype=np.float64)
    b_cnts = np.array([(blocks == b).sum() for b in uniq_b], dtype=np.float64)
    m = len(uniq_b)
    draws = rng.integers(0, m, size=(n_boot, m))
    boot = b_sums[draws].sum(axis=1) / np.maximum(b_cnts[draws].sum(axis=1), 1.0)
    return float(vals.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), boot


def main():
    with threadpool_limits(limits=4):
        meta = pd.read_parquet(OUT / "allen638850_isocortex_bin200_meta.parquet")
        expr_df = pd.read_parquet(OUT / "allen638850_isocortex_bin200_expr.parquet")
        gene_syms = expr_df.columns.tolist()
        X_bins = expr_df.to_numpy(dtype=np.float64)

        # --- 1) Regional-scale (43 cortical areas) Zhuang-ABCA -> Allen 638850 Transfer + 2,000 Refitted Spatial Nulls ---
        z_all = pd.concat([pd.read_parquet(ZH_PSEUDO / f"Zhuang-ABCA-{k}_region.parquet") for k in (1, 2, 3)], ignore_index=True)
        shared_genes = sorted(set(z_all.columns) & set(gene_syms))
        z_reg = z_all.groupby("region", sort=True)[shared_genes].mean()
        a_df = expr_df[shared_genes].copy()
        a_df["area"] = meta["area"].to_numpy()
        a_reg = a_df.groupby("area", sort=True)[shared_genes].mean()
        areas43 = sorted(set(z_reg.index) & set(a_reg.index))

        area_coords = meta.groupby("area")[["x_mm", "y_mm", "z_mm"]].mean().loc[areas43].to_numpy(dtype=np.float64)
        Xz = StandardScaler().fit_transform(z_reg.loc[areas43, shared_genes].to_numpy(dtype=np.float64))
        Xa = StandardScaler().fit_transform(a_reg.loc[areas43, shared_genes].to_numpy(dtype=np.float64))
        A_mat = Xz.T @ Xz + 500.0 * np.eye(Xz.shape[1])
        H_trans = Xa @ np.linalg.solve(A_mat, Xz.T)  # zero-shot regional transfer operator

        reg_rows = []
        for ic in [1, 2, 3, 4, 0]:
            y_occ = meta.groupby("area")[f"in_ic{ic}"].mean().loc[areas43].to_numpy(dtype=np.float64)
            pred_obs = H_trans @ (y_occ - y_occ.mean())
            obs_rho = float(spearmanr(y_occ, pred_obs).statistic)
            surr = build_moran_surrogates(area_coords, y_occ, n_draws=2000, seed=100 + ic)
            fixed_rhos = fast_rank_corr_cols(np.repeat(pred_obs[:, None], surr.shape[1], axis=1), surr)
            refit_preds = H_trans @ (surr - surr.mean(axis=0, keepdims=True))
            refit_rhos = fast_rank_corr_cols(refit_preds, surr)
            p_fix = float((1 + np.sum(np.abs(fixed_rhos) >= abs(obs_rho))) / (len(fixed_rhos) + 1))
            p_ref = float((1 + np.sum(refit_rhos >= obs_rho)) / (len(refit_rhos) + 1))
            reg_rows.append({
                "component": f"IC{ic}", "n_areas": len(areas43), "n_shared_genes": len(shared_genes),
                "zhuang_to_638850_rho": obs_rho, "p_fixed_two": p_fix,
                "refit_null_rho_med": float(np.median(refit_rhos)),
                "refit_null_rho_p95": float(np.percentile(refit_rhos, 95)),
                "p_refit_one": p_ref,
            })
        reg_df = pd.DataFrame(reg_rows)
        reg_df["q_fixed_two"] = false_discovery_control(reg_df["p_fixed_two"].to_numpy(), method="bh")
        reg_df["q_refit_one"] = false_discovery_control(reg_df["p_refit_one"].to_numpy(), method="bh")
        reg_df.to_csv(OUT / "allen638850_regional_zhuang_transfer_refit_nulls.csv", index=False)
        print("=== 1) Regional Transfer (43 areas, 477 shared genes; 2,000 refitted Moran nulls) ===", flush=True)
        print(reg_df.to_string(index=False), flush=True)

        # --- 2) Depth-averaged dorsal cortical columns (x_bin, z_bin) -> eliminates radial layer noise! ---
        col_key = np.floor(meta["x_mm"] / 0.2).astype(int).astype(str) + "_" + np.floor(meta["z_mm"] / 0.2).astype(int).astype(str)
        meta_c = meta.copy(); meta_c["col_key"] = col_key
        c_grp = meta_c.groupby("col_key", sort=True)
        c_meta = pd.DataFrame({
            "col_key": list(c_grp.groups.keys()),
            "x_mm": c_grp["x_mm"].mean().to_numpy(),
            "z_mm": c_grp["z_mm"].mean().to_numpy(),
            "n_bins": c_grp.size().to_numpy(),
        })
        c_meta["block_2mm"] = np.floor(c_meta["x_mm"] / 2.0).astype(int).astype(str) + "_" + np.floor(c_meta["z_mm"] / 2.0).astype(int).astype(str)
        X_col = expr_df.groupby(col_key, sort=True).mean().to_numpy(dtype=np.float64)
        # 2-mm spatial-block CV on depth-averaged columns
        c_blocks = c_meta["block_2mm"].to_numpy()
        col_rows = []
        for ic in [1, 2, 3, 4, 0]:
            y_col = (c_grp[f"in_ic{ic}"].mean().to_numpy() >= 0.5).astype(int)
            pred_c = np.zeros(len(y_col))
            for b in np.unique(c_blocks):
                te = c_blocks == b; tr = ~te
                sc = StandardScaler().fit(X_col[tr])
                pred_c[te] = Ridge(alpha=500.0).fit(sc.transform(X_col[tr]), y_col[tr]).predict(sc.transform(X_col[te]))
            col_rows.append({
                "component": f"IC{ic}", "n_dorsal_columns": len(y_col),
                "n_pos_cols": int(y_col.sum()), "depth_avg_column_oof_auc": float(roc_auc_score(y_col, pred_c)),
            })
        col_df = pd.DataFrame(col_rows)
        col_df.to_csv(OUT / "allen638850_depth_averaged_column_auc.csv", index=False)
        print("\n=== 2) Depth-Averaged Dorsal Column OOF AUC (removes radial layer variance) ===", flush=True)
        print(col_df.to_string(index=False), flush=True)

        # --- 3) Apples-to-apples Local Same-Area Pair Evaluation (inner-CV selects w on TRAINING LOCAL PAIRS!) ---
        xyz = meta[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
        areas = meta["area"].to_numpy()
        blocks = meta["block_2mm"].to_numpy()
        d_ssp = meta["dist_ssp_border_mm"].to_numpy()
        xc = (xyz[:, 0] - xyz[:, 0].mean()) / xyz[:, 0].std()
        yc = (xyz[:, 1] - xyz[:, 1].mean()) / xyz[:, 1].std()
        zc = (xyz[:, 2] - xyz[:, 2].mean()) / xyz[:, 2].std()
        G_feat = np.column_stack([xc, yc, zc, xc**2, yc**2, zc**2, xc*yc, xc*zc, yc*zc])

        loc_rows = []
        ic1_strat = []
        for ic in [1, 2, 3, 4, 0]:
            y = meta[f"in_ic{ic}"].to_numpy(dtype=int)
            pairs = []
            strata = meta["area"] + "|" + meta["layer"] + "|" + meta["hemi"]
            for _, grp_idx in meta.groupby(strata).groups.items():
                idx_arr = np.asarray(grp_idx, dtype=int)
                in_i = idx_arr[y[idx_arr] == 1]; out_i = idx_arr[y[idx_arr] == 0]
                if len(in_i) == 0 or len(out_i) == 0:
                    continue
                dmat = np.linalg.norm(xyz[in_i, None, :] - xyz[None, out_i, :], axis=-1)
                cand = np.argwhere(dmat <= 0.60)
                if len(cand) == 0:
                    continue
                order = np.argsort(dmat[cand[:, 0], cand[:, 1]])
                ui, uo = set(), set()
                for o in order:
                    a_k, b_k = int(cand[o, 0]), int(cand[o, 1])
                    if a_k in ui or b_k in uo:
                        continue
                    ui.add(a_k); uo.add(b_k)
                    pairs.append((int(in_i[a_k]), int(out_i[b_k]), float(dmat[a_k, b_k]), str(areas[in_i[a_k]])))

            pair_df = pd.DataFrame(pairs, columns=["in_idx", "out_idx", "dist_mm", "area"])
            p_in = pair_df["in_idx"].to_numpy(); p_out = pair_df["out_idx"].to_numpy()
            p_area = pair_df["area"].to_numpy()

            # Precompute out-of-area geometry & residual scores for every pair (1 fit per area)
            sg_diff = np.zeros(len(pair_df)); sm_diff = np.zeros(len(pair_df)); sr_diff = np.zeros(len(pair_df))
            for area_name, sub_p in pair_df.groupby("area"):
                rows_k = sub_p.index.to_numpy()
                te_vtx = np.unique(np.concatenate([p_in[rows_k], p_out[rows_k]]))
                tr_mask = (areas != area_name) & (cKDTree(xyz[te_vtx]).query(xyz)[0] > 0.40)
                sc_x = StandardScaler().fit(X_bins[tr_mask]); sc_g = StandardScaler().fit(G_feat[tr_mask])
                Xtr = sc_x.transform(X_bins[tr_mask]); Gtr = sc_g.transform(G_feat[tr_mask]); ytr = y[tr_mask].astype(float)
                mg = Ridge(alpha=5.0).fit(Gtr, ytr)
                mm = Ridge(alpha=500.0).fit(Xtr, ytr)
                mr = Ridge(alpha=500.0).fit(Xtr, ytr - mg.predict(Gtr))
                sg_diff[rows_k] = mg.predict(sc_g.transform(G_feat[p_in[rows_k]])) - mg.predict(sc_g.transform(G_feat[p_out[rows_k]]))
                sm_diff[rows_k] = mm.predict(sc_x.transform(X_bins[p_in[rows_k]])) - mm.predict(sc_x.transform(X_bins[p_out[rows_k]]))
                sr_diff[rows_k] = mr.predict(sc_x.transform(X_bins[p_in[rows_k]])) - mr.predict(sc_x.transform(X_bins[p_out[rows_k]]))

            # Exact apples-to-apples leave-one-area-out inner selector: choose w maximizing TRAINING PAIR concordance!
            cmb_ok = np.zeros(len(pair_df)); chosen_w = np.zeros(len(pair_df))
            for area_name, sub_p in pair_df.groupby("area"):
                rows_k = sub_p.index.to_numpy()
                tr_p = p_area != area_name
                best_w = 0.0
                best_acc = float(np.mean((sg_diff[tr_p] > 0) + 0.5 * (sg_diff[tr_p] == 0)))
                for w in WEIGHTS[1:]:
                    d_w = sg_diff[tr_p] + w * sr_diff[tr_p]
                    acc_w = float(np.mean((d_w > 0) + 0.5 * (d_w == 0)))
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

            mo, mlo, mhi, mbt = block_bootstrap(mol_ok, p_blks, seed=2100 + ic)
            go, _, _, _ = block_bootstrap(geo_ok, p_blks, seed=2200 + ic)
            co, _, _, _ = block_bootstrap(cmb_ok, p_blks, seed=2300 + ic)
            io, ilo, ihi, ibt = block_bootstrap(inc, p_blks, seed=2400 + ic)
            pm = float(min(1.0, 2.0 * min((np.sum(mbt <= 0.5) + 1) / (len(mbt) + 1), (np.sum(mbt >= 0.5) + 1) / (len(mbt) + 1))))
            pi = float(min(1.0, 2.0 * min((np.sum(ibt <= 0.0) + 1) / (len(ibt) + 1), (np.sum(ibt >= 0.0) + 1) / (len(ibt) + 1)))) if np.any(inc != 0) else 1.0
            loc_rows.append({
                "component": f"IC{ic}", "n_pairs": len(pair_df), "n_areas": int(pair_df["area"].nunique()),
                "n_blocks_2mm": int(len(np.unique(p_blks))),
                "molecular": mo, "molecular_ci_low": mlo, "molecular_ci_high": mhi, "p_mol_vs_half": pm,
                "geometry": go, "combined": co, "increment": io, "increment_ci_low": ilo, "increment_ci_high": ihi,
                "weight_zero_frac": float(np.mean(chosen_w == 0.0)), "p_increment": pi,
            })

            if ic == 1:
                md = 0.5 * (d_ssp[p_in] + d_ssp[p_out]); med = float(np.median(md))
                for sc, items in [
                    ("Overall", [("All IC1 pairs", np.ones(len(pair_df), dtype=bool))]),
                    ("SSp_0.5mm", [("Near SSp (<=0.5 mm)", md <= 0.5), ("Away SSp (>0.5 mm)", md > 0.5)]),
                    ("SSp_median", [(f"Near SSp (<=med {med:.2f} mm)", md <= med), (f"Away SSp (>med {med:.2f} mm)", md > med)]),
                ]:
                    for lbl, msk in items:
                        mo2, mlo2, mhi2, mbt2 = block_bootstrap(mol_ok[msk], p_blks[msk], seed=2500)
                        go2, _, _, _ = block_bootstrap(geo_ok[msk], p_blks[msk], seed=2501)
                        io2, ilo2, ihi2, _ = block_bootstrap(inc[msk], p_blks[msk], seed=2502)
                        pm2 = float(min(1.0, 2.0 * min((np.sum(mbt2 <= 0.5) + 1) / (len(mbt2) + 1), (np.sum(mbt2 >= 0.5) + 1) / (len(mbt2) + 1))))
                        ic1_strat.append({"scheme": sc, "stratum": lbl, "n_pairs": int(msk.sum()), "n_blocks": int(len(np.unique(p_blks[msk]))), "molecular": mo2, "ci_lo": mlo2, "ci_hi": mhi2, "p_mol": pm2, "geometry": go2, "increment": io2, "inc_lo": ilo2, "inc_hi": ihi2})

        loc_df = pd.DataFrame(loc_rows)
        loc_df["q_mol_vs_half"] = false_discovery_control(loc_df["p_mol_vs_half"].to_numpy(), method="bh")
        loc_df["q_increment"] = false_discovery_control(loc_df["p_increment"].to_numpy(), method="bh")
        loc_df.to_csv(OUT / "allen638850_local_pairs_apples_to_apples.csv", index=False)
        strat_df = pd.DataFrame(ic1_strat)
        strat_df.to_csv(OUT / "allen638850_ic1_ssp_strat_apples_to_apples.csv", index=False)
        print("\n=== 3) Apples-to-Apples Local Same-Area Pairs (inner-CV on training pairs!) ===", flush=True)
        print(loc_df[["component", "n_pairs", "n_blocks_2mm", "molecular", "q_mol_vs_half", "geometry", "combined", "increment", "weight_zero_frac", "q_increment"]].to_string(index=False), flush=True)
        print("\n=== 4) IC1 SSp Anatomical-Border Stratification (Allen 638850) ===", flush=True)
        print(strat_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
