"""V12 Reviewer-1 Technical Hardening Audit for Human Local Cross-Boundary Discrimination:
1. Objective & Fixed-Weight Grid Sensitivity (all 7 Yeo networks, exact 584 pairs):
   - Reproduces original pointwise-MSE nested fusion (sanity-checked against h3_human_local_pairs.csv).
   - Tests training-region pairwise ranking-accuracy selection, smooth pairwise logistic-loss
     selection, fixed residual-expression weights (w = 0.05, 0.125, 0.25, 0.50, 1.00),
     fixed raw-expression weights (w = 0.125, 0.25), and residual-only ranking accuracy.
2. Donor-Leakage Control (Same-Donor vs Cross-Donor split + Strict Leave-Region-AND-Donor-Out LRDO):
   - Excludes BOTH test DK region (+ 6-mm buffer) AND test pair donor(s) from training.
3. Human Signal-Injection Detection Floor Calibration (SomMot 72 pairs & Default/DMN 166 pairs):
   - Mirrors mouse IC3 injection calibration using exact dual-kernel Ridge (verified against
     sklearn Ridge(alpha=500.0) to < 1e-6), evaluated under both K = 20 genes (matched count)
     and K = 4% of transcriptome (matched fraction to mouse 20/500 = 4%), 20 replicates/SNR,
     with exact Clopper-Pearson 95% binomial CIs.
"""
from __future__ import annotations
import os

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import beta as beta_dist
from scipy.stats import false_discovery_control
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import run_h2_h3_human_geometry_and_local as h23  # noqa: E402

CACHE = THIS_DIR / "cache"
OUT_DIR = Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve() / "global_nature_hansen2022_suite_v12" / "reviewer1_hardening"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W_GRID = np.array([0.0, 0.05, 0.125, 0.25, 0.5, 1.0, 2.0])
W_DENSE = np.linspace(0.0, 2.0, 41)
FIXED_WS = [0.05, 0.125, 0.25, 0.5, 1.0]
ALPHA_GEO = 5.0
ALPHA_MOL = 500.0
BUFFER_MM = 6.0
MAX_DIST = 18.0
MAX_SDF = 12.0


def dual_ridge_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = ALPHA_MOL) -> np.ndarray:
    """Algebraically exact dual-kernel equivalent of StandardScaler + Ridge(alpha, fit_intercept=True)."""
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xtr_s = (X_tr - mu) / sd
    Xte_s = (X_te - mu) / sd
    y_mean = float(y_tr.mean())
    y_c = y_tr - y_mean
    G = Xtr_s @ Xtr_s.T
    G[np.diag_indices_from(G)] += alpha
    a = np.linalg.solve(G, y_c)
    return y_mean + (Xte_s @ Xtr_s.T) @ a


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def block_signflip_p(vals: np.ndarray, blocks: np.ndarray, null_center: float, n_perm: int = 10000, seed: int = 42) -> float:
    uniq_b, inv = np.unique(blocks, return_inverse=True)
    n_b = len(uniq_b)
    if n_b < 2:
        return float("nan")
    b_sums = np.bincount(inv, weights=(vals - null_center), minlength=n_b)
    obs = abs(float(b_sums.sum()))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n_b))
    null_abs = np.abs(signs @ b_sums)
    return float((1 + np.sum(null_abs >= obs - 1e-12)) / (n_perm + 1))


def summarize_metric_blocks(
    vals: np.ndarray,
    blocks: np.ndarray,
    dk_areas: np.ndarray,
    null_center: float,
    seed: int,
    n_boot: int = 5000,
    n_perm: int = 10000,
) -> dict:
    n = len(vals)
    if n == 0:
        return dict(n_pairs=0, n_areas=0, n_blocks=0, mean=np.nan, ci_low=np.nan, ci_high=np.nan, p_val=np.nan)
    uniq_b, inv = np.unique(blocks, return_inverse=True)
    B = len(uniq_b)
    counts = np.bincount(inv, minlength=B).astype(float)
    totals = np.bincount(inv, weights=vals, minlength=B).astype(float)
    est = float(totals.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    if B >= 2:
        w = rng.multinomial(B, np.full(B, 1.0 / B), size=n_boot)
        nb = w @ counts
        ok = nb > 0
        boot = (w[ok] @ totals) / nb[ok]
        ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
        signs = rng.choice([-1.0, 1.0], size=(n_perm, B))
        null_diff = (signs @ (totals - null_center * counts)) / counts.sum()
        p_val = float((1 + np.count_nonzero(np.abs(null_diff) >= abs(est - null_center) - 1e-12)) / (n_perm + 1))
    else:
        ci_lo, ci_hi, p_val = np.nan, np.nan, np.nan
    return dict(
        n_pairs=int(n),
        n_areas=int(len(np.unique(dk_areas))),
        n_blocks=int(B),
        mean=est,
        ci_low=ci_lo,
        ci_high=ci_hi,
        p_val=p_val,
    )


def build_pairs_subset(
    idx_pool: np.ndarray,
    dk_area: np.ndarray,
    sdf: np.ndarray,
    y_net: np.ndarray,
    xyz: np.ndarray,
    donors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy 1-to-1 same-DK-area opposite-side pairs restricted strictly to idx_pool (exact H3 rule)."""
    cands = []
    pool_areas = np.unique(dk_area[idx_pool])
    for area in pool_areas:
        if area in ("", "unknown", "corpuscallosum"):
            continue
        sub = idx_pool[(dk_area[idx_pool] == area) & (np.abs(sdf[idx_pool]) <= MAX_SDF)]
        pos = sub[y_net[sub] == 1]
        neg = sub[y_net[sub] == 0]
        if not len(pos) or not len(neg):
            continue
        dmat = cdist(xyz[pos], xyz[neg])
        ii, jj = np.where(dmat <= MAX_DIST)
        for a, b in zip(ii, jj):
            i, j = int(pos[a]), int(neg[b])
            same_d = int(donors[i] == donors[j])
            cost = dmat[a, b] / MAX_DIST + abs(abs(sdf[i]) - abs(sdf[j])) / MAX_SDF - 0.15 * same_d
            cands.append((cost, i, j))
    used = set()
    p_in, p_out = [], []
    for _, i, j in sorted(cands):
        if i in used or j in used:
            continue
        used.update([i, j])
        p_in.append(i)
        p_out.append(j)
    return np.array(p_in, dtype=int), np.array(p_out, dtype=int)


def select_weight_pairwise(
    d_geo: np.ndarray,
    d_res: np.ndarray,
    w_grid: np.ndarray,
) -> tuple[float, float]:
    """Select nonnegative w maximizing training cross-boundary pair accuracy, and w minimizing smooth pairwise log-loss."""
    if len(d_geo) < 10:
        return 0.0, 0.0
    scale = 1.0 / max(float(np.std(d_geo)), 1e-6)
    accs = []
    losses = []
    for w in w_grid:
        m = d_geo + w * d_res
        acc = float(np.mean((m > 0).astype(float) + 0.5 * (m == 0)))
        z = np.clip(-scale * m, -30.0, 30.0)
        loss = float(np.mean(np.log1p(np.exp(z))))
        accs.append(acc)
        losses.append(loss)
    accs_arr = np.array(accs)
    losses_arr = np.array(losses)
    # For accuracy selection: maximize acc; break ties using lowest pairwise log-loss (then smallest w)
    best_acc = np.max(accs_arr)
    tie_idx = np.flatnonzero(accs_arr >= best_acc - 1e-12)
    best_acc_j = int(tie_idx[np.argmin(losses_arr[tie_idx])])
    w_acc = float(w_grid[best_acc_j])

    best_loss = np.min(losses_arr)
    best_loss_j = int(np.flatnonzero(losses_arr <= best_loss + 1e-12)[0])
    w_log = float(w_grid[best_loss_j])
    return w_acc, w_log


def load_human_lh_data() -> dict:
    cx = pd.read_csv(CACHE / "ahba_cortical_samples_annotated.csv")
    expr_srs = pd.read_parquet(CACHE / "ahba_cortical_expression_srs.parquet")
    fs5 = h23.load_fs5_left()

    lh_mask = (cx["hemisphere_ontology"] == "L").to_numpy()
    cx_lh = cx.loc[lh_mask].copy().reset_index(drop=True)
    X_lh = expr_srs.loc[lh_mask].to_numpy(dtype=np.float64)

    valid_idx = np.flatnonzero(fs5["valid_cortex"])
    tree_mid = cKDTree(fs5["mid"][valid_idx])
    xyz_lh = cx_lh[["alleninf_mni_x", "alleninf_mni_y", "alleninf_mni_z"]].to_numpy(float)
    d_fs5, nn = tree_mid.query(xyz_lh)
    cx_lh["fs5_vtx"] = valid_idx[nn]
    cx_lh["fs5_dist_mm"] = d_fs5
    cx_lh["fs5_yeo7"] = fs5["yeo7"][cx_lh["fs5_vtx"].to_numpy()]
    cx_lh["dk_id"] = fs5["dk"][cx_lh["fs5_vtx"].to_numpy()]
    cx_lh["dk_area"] = cx_lh["dk_id"].map(fs5["dk_map"]).fillna("")

    keep = cx_lh["fs5_dist_mm"] <= 10.0
    cx_lh = cx_lh.loc[keep].reset_index(drop=True)
    X_lh = X_lh[keep.to_numpy()]

    fs5_vtx = cx_lh["fs5_vtx"].to_numpy(int)
    xyz = cx_lh[["alleninf_mni_x", "alleninf_mni_y", "alleninf_mni_z"]].to_numpy(float)
    sph = fs5["sphere_unit"][fs5_vtx]
    dk_area = cx_lh["dk_area"].to_numpy()
    donors = cx_lh["donor"].to_numpy()

    centers = np.array(
        np.meshgrid(np.arange(-60, 1, 20), np.arange(-100, 71, 20), np.arange(-50, 71, 20), indexing="ij")
    ).reshape(3, -1).T
    G_all = np.column_stack([xyz / 50.0, sph, np.exp(-cdist(xyz, centers, "sqeuclidean") / (2 * 18.0 ** 2))])

    # Exact geodesic SDF per Yeo7 network
    valid = fs5["valid_cortex"]
    adj_bin = fs5["adj_bin"]
    adj_geo = fs5["adj_geo"]
    rows_e, cols_e = adj_geo.nonzero()
    keep_e = valid[rows_e] & valid[cols_e]
    adj_geo_cort = csr_matrix(
        (np.asarray(adj_geo[rows_e[keep_e], cols_e[keep_e]]).ravel(), (rows_e[keep_e], cols_e[keep_e])),
        shape=adj_geo.shape,
    )
    sdf_map = {}
    for net_id in range(1, 8):
        m = fs5["yeo7"] == net_id
        opp = np.asarray(adj_bin @ ((~m) & valid).astype(np.int8)).ravel() > 0
        opp_out = np.asarray(adj_bin @ m.astype(np.int8)).ravel() > 0
        b_in = m & opp
        b_out = ((~m) & valid) & opp_out
        d_to_b = dijkstra(adj_geo_cort, directed=False, indices=np.flatnonzero(b_in | b_out), min_only=True)
        sdf_map[net_id] = np.where(m, -d_to_b, d_to_b)[fs5_vtx]

    area_centers = cx_lh.groupby("dk_area")["alleninf_mni_y"].mean().sort_values()
    geo_folds = [list(g) for g in np.array_split(area_centers.index.to_numpy(), 5)]

    return dict(
        cx_lh=cx_lh,
        X_lh=X_lh,
        fs5=fs5,
        fs5_vtx=fs5_vtx,
        xyz=xyz,
        dk_area=dk_area,
        donors=donors,
        G_all=G_all,
        sdf_map=sdf_map,
        geo_folds=geo_folds,
    )


def fit_inner_oof_and_outer(
    train_mask: np.ndarray,
    test_pts_idx: np.ndarray,
    X_lh: np.ndarray,
    G_all: np.ndarray,
    y_net: np.ndarray,
    xyz: np.ndarray,
    dk_area: np.ndarray,
    donors: np.ndarray,
    sdf: np.ndarray,
    geo_folds: list[list[str]],
) -> dict:
    tr_idx = np.flatnonzero(train_mask)
    resid_oof = np.full(len(tr_idx), np.nan)
    geo_oof = np.full(len(tr_idx), np.nan)
    for fg in geo_folds:
        val_m = np.isin(dk_area[tr_idx], fg)
        if not val_m.any():
            continue
        d_val = cKDTree(xyz[tr_idx[val_m]]).query(xyz[tr_idx])[0]
        in_tr = (~val_m) & (d_val > BUFFER_MM)
        if in_tr.sum() < 50:
            continue
        g_mod = Ridge(alpha=ALPHA_GEO).fit(G_all[tr_idx[in_tr]], y_net[tr_idx[in_tr]])
        gp = g_mod.predict(G_all[tr_idx[val_m]])
        geo_oof[val_m] = gp
        resid_oof[val_m] = y_net[tr_idx[val_m]] - gp

    ok_oof = np.isfinite(resid_oof)
    w_mse = 0.0
    w_pair_acc = 0.0
    w_pair_log = 0.0
    w_pair_log_dense = 0.0
    n_tr_pairs = 0

    if ok_oof.sum() >= 100:
        pred_res_oof = np.full(len(tr_idx), np.nan)
        for fg in geo_folds:
            val_m = ok_oof & np.isin(dk_area[tr_idx], fg)
            if not val_m.any():
                continue
            d_val = cKDTree(xyz[tr_idx[val_m]]).query(xyz[tr_idx])[0]
            in_tr = ok_oof & (~val_m) & (d_val > BUFFER_MM)
            if in_tr.sum() < 50:
                continue
            pred_res_oof[val_m] = dual_ridge_predict(X_lh[tr_idx[in_tr]], resid_oof[in_tr], X_lh[tr_idx[val_m]], alpha=ALPHA_MOL)

        ok_w = np.isfinite(pred_res_oof) & np.isfinite(geo_oof)
        if ok_w.sum() >= 50:
            # 1) Original pointwise MSE
            orig_ws = h23.WEIGHTS
            mse_losses = [
                float(np.mean((geo_oof[ok_w] + w * pred_res_oof[ok_w] - y_net[tr_idx[ok_w]]) ** 2))
                for w in orig_ws
            ]
            w_mse = float(orig_ws[int(np.flatnonzero(np.array(mse_losses) <= np.min(mse_losses) + 1e-12)[0])])

            # 2) Training cross-boundary pair ranking objective (strictly within tr_idx[ok_w])
            valid_global_idx = tr_idx[ok_w]
            g_to_loc = {int(g_i): l_i for l_i, g_i in enumerate(tr_idx)}
            tp_in, tp_out = build_pairs_subset(valid_global_idx, dk_area, sdf, y_net, xyz, donors)
            n_tr_pairs = len(tp_in)
            if n_tr_pairs >= 10:
                loc_in = np.array([g_to_loc[int(i)] for i in tp_in])
                loc_out = np.array([g_to_loc[int(i)] for i in tp_out])
                d_geo_tr = geo_oof[loc_in] - geo_oof[loc_out]
                d_res_tr = pred_res_oof[loc_in] - pred_res_oof[loc_out]
                w_pair_acc, w_pair_log = select_weight_pairwise(d_geo_tr, d_res_tr, W_GRID)
                _, w_pair_log_dense = select_weight_pairwise(d_geo_tr, d_res_tr, W_DENSE)

    # Outer models (ALWAYS fit r_outer when ok_oof >= 50 so fixed-weight & residual-only are evaluated!)
    g_outer = Ridge(alpha=ALPHA_GEO).fit(G_all[train_mask], y_net[train_mask])
    m_pred = dual_ridge_predict(X_lh[train_mask], y_net[train_mask], X_lh[test_pts_idx], alpha=ALPHA_MOL)
    if ok_oof.sum() >= 50:
        r_pred = dual_ridge_predict(X_lh[tr_idx[ok_oof]], resid_oof[ok_oof], X_lh[test_pts_idx], alpha=ALPHA_MOL)
    else:
        r_pred = np.zeros(len(test_pts_idx))

    g_pred = g_outer.predict(G_all[test_pts_idx])

    return dict(
        g_pred=g_pred,
        m_pred=m_pred,
        r_pred=r_pred,
        w_mse=w_mse,
        w_pair_acc=w_pair_acc,
        w_pair_log=w_pair_log,
        w_pair_log_dense=w_pair_log_dense,
        n_tr_pairs=n_tr_pairs,
        tr_idx=tr_idx,
        ok_oof=ok_oof,
        resid_oof=resid_oof,
    )


def score_pair_accuracy(diff: np.ndarray) -> np.ndarray:
    return (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)


def run_part1_and_part2(data: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    print("=== Part 1: Human Fusion Objective & Fixed-Weight Grid Sensitivity (All 7 Yeo Networks) ===", flush=True)
    orig_pairs = pd.read_csv(THIS_DIR / "h3_human_local_pairs.csv")
    X_lh, G_all, xyz, dk_area, donors = data["X_lh"], data["G_all"], data["xyz"], data["dk_area"], data["donors"]
    fs5, fs5_vtx, sdf_map, geo_folds = data["fs5"], data["fs5_vtx"], data["sdf_map"], data["geo_folds"]

    pair_records = []
    injection_fold_cache = {}  # net_name -> list of (pair_rows, tr_ok_idx, resid_ok, p_in, p_out, g_diff)

    for net_id in range(1, 8):
        net_name = h23.YEO7_NAMES[net_id]
        y_net = (fs5["yeo7"][fs5_vtx] == net_id).astype(float)
        sdf = sdf_map[net_id]
        sub_net = orig_pairs[orig_pairs["net_id"] == net_id].copy().reset_index(drop=True)
        if net_name in ("SomMot", "Default"):
            injection_fold_cache[net_name] = dict(sub_net=sub_net, y_net=y_net, folds=[])

        for area, sub_p in sub_net.groupby("dk_area", sort=True):
            test_pts_idx = np.unique(np.r_[sub_p["inside"].to_numpy(), sub_p["outside"].to_numpy()])
            test_mask = dk_area == area
            d_to_te = cKDTree(xyz[test_mask]).query(xyz)[0]
            train_mask = (~test_mask) & (d_to_te > BUFFER_MM)
            if train_mask.sum() < 100 or y_net[train_mask].sum() < 10:
                continue

            res = fit_inner_oof_and_outer(
                train_mask, test_pts_idx, X_lh, G_all, y_net, xyz, dk_area, donors, sdf, geo_folds
            )
            lut = pd.Index(test_pts_idx)
            p_in = lut.get_indexer(sub_p["inside"])
            p_out = lut.get_indexer(sub_p["outside"])

            dg = res["g_pred"][p_in] - res["g_pred"][p_out]
            dm = res["m_pred"][p_in] - res["m_pred"][p_out]
            dr = res["r_pred"][p_in] - res["r_pred"][p_out]

            # Exact parity check against published h3_human_local_pairs.csv
            assert np.allclose(dg, sub_p["geometry_margin"].to_numpy(), atol=1e-6), f"Geo mismatch in {net_name}/{area}"
            assert np.allclose(dm, sub_p["molecular_margin"].to_numpy(), atol=1e-6), f"Mol mismatch in {net_name}/{area}"
            assert np.allclose(res["w_mse"], sub_p["fusion_weight"].to_numpy(), atol=1e-9), f"Weight mismatch in {net_name}/{area}"

            if net_name in ("SomMot", "Default"):
                tr_ok = res["tr_idx"][res["ok_oof"]]
                resid_ok = res["resid_oof"][res["ok_oof"]]
                injection_fold_cache[net_name]["folds"].append(
                    (sub_p.index.to_numpy(), tr_ok, resid_ok, sub_p["inside"].to_numpy(), sub_p["outside"].to_numpy(), dg)
                )

            sp = sub_p[["net_id", "network", "dk_area", "inside", "outside", "donor_in", "donor_out", "same_donor", "pair_dist_mm", "block"]].copy()
            sp["geo_acc"] = score_pair_accuracy(dg)
            sp["mol_acc"] = score_pair_accuracy(dm)
            sp["res_only_acc"] = score_pair_accuracy(dr)
            sp["w_mse"] = res["w_mse"]
            sp["w_pair_acc"] = res["w_pair_acc"]
            sp["w_pair_log"] = res["w_pair_log"]
            sp["w_pair_log_dense"] = res["w_pair_log_dense"]
            sp["n_tr_pairs"] = res["n_tr_pairs"]

            sp["inc_nested_mse"] = score_pair_accuracy(dg + res["w_mse"] * dr) - sp["geo_acc"]
            sp["inc_nested_pair_acc"] = score_pair_accuracy(dg + res["w_pair_acc"] * dr) - sp["geo_acc"]
            sp["inc_nested_pair_log"] = score_pair_accuracy(dg + res["w_pair_log"] * dr) - sp["geo_acc"]
            sp["inc_nested_pair_log_dense"] = score_pair_accuracy(dg + res["w_pair_log_dense"] * dr) - sp["geo_acc"]
            for w in FIXED_WS:
                sp[f"inc_fix_res_w{w}"] = score_pair_accuracy(dg + w * dr) - sp["geo_acc"]
            for w in (0.125, 0.25):
                sp[f"inc_fix_mol_w{w}"] = score_pair_accuracy(dg + w * dm) - sp["geo_acc"]
            pair_records.append(sp)

    p1_df = pd.concat(pair_records, ignore_index=True)
    assert len(p1_df) == len(orig_pairs), f"Expected {len(orig_pairs)} pairs, got {len(p1_df)}"
    print(f"  [Parity PASS] Reproduced all {len(p1_df)}/584 human pairs (geometry, molecular, MSE weight) to < 1e-6!", flush=True)

    # Summarize every strategy across all 7 Yeo networks
    strategies = [
        ("Molecular_Only_vs_0.5", "mol_acc", 0.5, None),
        ("Residual_Only_vs_0.5", "res_only_acc", 0.5, None),
        ("Nested_Pointwise_MSE", "inc_nested_mse", 0.0, "w_mse"),
        ("Nested_Pairwise_RankAcc", "inc_nested_pair_acc", 0.0, "w_pair_acc"),
        ("Nested_Pairwise_LogLoss", "inc_nested_pair_log", 0.0, "w_pair_log"),
        ("Nested_Pairwise_LogLoss_Dense", "inc_nested_pair_log_dense", 0.0, "w_pair_log_dense"),
        ("Fixed_Res_w0.05", "inc_fix_res_w0.05", 0.0, None),
        ("Fixed_Res_w0.125", "inc_fix_res_w0.125", 0.0, None),
        ("Fixed_Res_w0.25", "inc_fix_res_w0.25", 0.0, None),
        ("Fixed_Res_w0.5", "inc_fix_res_w0.5", 0.0, None),
        ("Fixed_Res_w1.0", "inc_fix_res_w1.0", 0.0, None),
        ("Fixed_Mol_w0.125", "inc_fix_mol_w0.125", 0.0, None),
        ("Fixed_Mol_w0.25", "inc_fix_mol_w0.25", 0.0, None),
    ]
    sum_rows = []
    for s_idx, (sname, col, null_c, w_col) in enumerate(strategies):
        sub_rows = []
        for net_id in range(1, 8):
            sub = p1_df[p1_df["net_id"] == net_id]
            st = summarize_metric_blocks(
                sub[col].to_numpy(float),
                sub["block"].to_numpy(),
                sub["dk_area"].to_numpy(),
                null_c,
                seed=310000 + s_idx * 100 + net_id,
            )
            geo_mean = float(sub["geo_acc"].mean())
            w_mean = float(sub[w_col].mean()) if w_col else np.nan
            w_pos_frac = float((sub[w_col] > 0).mean()) if w_col else np.nan
            sub_rows.append(
                dict(
                    strategy=sname,
                    net_id=net_id,
                    network=h23.YEO7_NAMES[net_id],
                    geometry_acc=geo_mean,
                    estimate=st["mean"],
                    ci_low=st["ci_low"],
                    ci_high=st["ci_high"],
                    p_two_sided=st["p_val"],
                    n_pairs=st["n_pairs"],
                    n_areas=st["n_areas"],
                    n_blocks=st["n_blocks"],
                    mean_selected_w=w_mean,
                    frac_selected_w_gt0=w_pos_frac,
                )
            )
        sdf_s = pd.DataFrame(sub_rows)
        sdf_s["q_bh_7net"] = false_discovery_control(sdf_s["p_two_sided"])
        sum_rows.append(sdf_s)
    part1_summary = pd.concat(sum_rows, ignore_index=True)

    # Part 2: Same-Donor vs Cross-Donor split AND Strict Leave-Region-AND-Donor-Out (LRDO)
    print("\n=== Part 2: Strict Leave-Region-AND-Donor-Out (LRDO) & Same- vs Cross-Donor Split ===", flush=True)
    lrdo_records = []
    for net_id in range(1, 8):
        net_name = h23.YEO7_NAMES[net_id]
        y_net = (fs5["yeo7"][fs5_vtx] == net_id).astype(float)
        sdf = sdf_map[net_id]
        sub_net = orig_pairs[orig_pairs["net_id"] == net_id].copy().reset_index(drop=True)
        # Group by (dk_area, excluded donor tuple)
        sub_net["excl_donors"] = [tuple(sorted({a, b})) for a, b in zip(sub_net["donor_in"], sub_net["donor_out"])]
        for (area, excl_d), sub_p in sub_net.groupby(["dk_area", "excl_donors"], sort=True):
            test_pts_idx = np.unique(np.r_[sub_p["inside"].to_numpy(), sub_p["outside"].to_numpy()])
            test_mask = dk_area == area
            d_to_te = cKDTree(xyz[test_mask]).query(xyz)[0]
            donor_excl_mask = np.isin(donors, list(excl_d))
            train_mask = (~test_mask) & (d_to_te > BUFFER_MM) & (~donor_excl_mask)
            if train_mask.sum() < 100 or y_net[train_mask].sum() < 10:
                continue
            res = fit_inner_oof_and_outer(
                train_mask, test_pts_idx, X_lh, G_all, y_net, xyz, dk_area, donors, sdf, geo_folds
            )
            lut = pd.Index(test_pts_idx)
            p_in = lut.get_indexer(sub_p["inside"])
            p_out = lut.get_indexer(sub_p["outside"])
            dg = res["g_pred"][p_in] - res["g_pred"][p_out]
            dm = res["m_pred"][p_in] - res["m_pred"][p_out]
            dr = res["r_pred"][p_in] - res["r_pred"][p_out]

            sp = sub_p[["net_id", "network", "dk_area", "same_donor", "block"]].copy()
            sp["geo_acc"] = score_pair_accuracy(dg)
            sp["mol_acc"] = score_pair_accuracy(dm)
            sp["res_only_acc"] = score_pair_accuracy(dr)
            sp["w_pair_log"] = res["w_pair_log"]
            sp["inc_nested_pair_log"] = score_pair_accuracy(dg + res["w_pair_log"] * dr) - sp["geo_acc"]
            sp["inc_fix_res_w0.125"] = score_pair_accuracy(dg + 0.125 * dr) - sp["geo_acc"]
            sp["inc_fix_res_w0.25"] = score_pair_accuracy(dg + 0.25 * dr) - sp["geo_acc"]
            lrdo_records.append(sp)

    lrdo_pairs = pd.concat(lrdo_records, ignore_index=True)

    # Build clean Part 2 summary: (A) Original Region-Holdout SomMot/Default Same vs Cross donor; (B) Strict LRDO all 7 nets + SomMot split
    p2_rows = []
    for holdout_name, df_src in [("Region_Holdout", p1_df), ("Strict_LRDO", lrdo_pairs)]:
        for net_id in range(1, 8):
            net_name = h23.YEO7_NAMES[net_id]
            sub = df_src[df_src["net_id"] == net_id]
            for metric_label, col, null_c in [
                ("Molecular_Only", "mol_acc", 0.5),
                ("Geometry_Only", "geo_acc", 0.5),
                ("Nested_Pairwise_LogLoss_Inc", "inc_nested_pair_log", 0.0),
                ("Fixed_Res_w0.125_Inc", "inc_fix_res_w0.125", 0.0),
                ("Fixed_Res_w0.25_Inc", "inc_fix_res_w0.25", 0.0),
            ]:
                st = summarize_metric_blocks(sub[col].to_numpy(float), sub["block"].to_numpy(), sub["dk_area"].to_numpy(), null_c, seed=410000 + net_id)
                p2_rows.append(
                    dict(
                        holdout=holdout_name,
                        stratum="All_pairs",
                        network=net_name,
                        metric=metric_label,
                        **st,
                    )
                )
        # SomMot & Default same-donor vs cross-donor breakdown
        for net_name in ("SomMot", "Default"):
            for sd_val, sd_label in [(1, "Same_donor"), (0, "Cross_donor")]:
                sub = df_src[(df_src["network"] == net_name) & (df_src["same_donor"] == sd_val)]
                for metric_label, col, null_c in [
                    ("Molecular_Only", "mol_acc", 0.5),
                    ("Geometry_Only", "geo_acc", 0.5),
                    ("Nested_Pairwise_LogLoss_Inc", "inc_nested_pair_log", 0.0),
                    ("Fixed_Res_w0.125_Inc", "inc_fix_res_w0.125", 0.0),
                ]:
                    st = summarize_metric_blocks(sub[col].to_numpy(float), sub["block"].to_numpy(), sub["dk_area"].to_numpy(), null_c, seed=420000 + sd_val)
                    p2_rows.append(
                        dict(
                            holdout=holdout_name,
                            stratum=sd_label,
                            network=net_name,
                            metric=metric_label,
                            **st,
                        )
                    )
    part2_summary = pd.DataFrame(p2_rows)
    return p1_df, part1_summary, part2_summary, injection_fold_cache


def run_part3_human_signal_injection(data: dict, injection_fold_cache: dict) -> pd.DataFrame:
    print("\n=== Part 3: Human Signal-Injection Detection Floor Calibration (SomMot 72 pairs & Default 166 pairs) ===", flush=True)
    X_std = StandardScaler().fit_transform(data["X_lh"])
    n_samples, n_genes = X_std.shape
    k_frac4 = int(round(0.04 * n_genes))  # Exact 4% transcriptome fraction matching mouse 20/500
    print(f"  AHBA LH matrix: {n_samples} samples x {n_genes} genes (K_20=20, K_4pct={k_frac4})", flush=True)

    # Pre-verify exact algebraic equivalence of dual-kernel Ridge vs sklearn Ridge(alpha=500.0)
    first_fold = injection_fold_cache["SomMot"]["folds"][0]
    _, tr_ok0, resid_ok0, p_in0, p_out0, _ = first_fold
    sc0 = StandardScaler().fit(X_std[tr_ok0])
    Xtr0 = sc0.transform(X_std[tr_ok0])
    sk_mod = Ridge(alpha=ALPHA_MOL).fit(Xtr0, resid_ok0)
    sk_diff = sk_mod.predict(sc0.transform(X_std[p_in0])) - sk_mod.predict(sc0.transform(X_std[p_out0]))

    # Dual kernel solve (exact with centered training y; intercept cancels in in-out pair diff)
    y_c0 = resid_ok0 - resid_ok0.mean()
    G0 = Xtr0 @ Xtr0.T
    alpha_vec0 = np.linalg.solve(G0 + ALPHA_MOL * np.eye(len(tr_ok0)), y_c0)
    dX0 = sc0.transform(X_std[p_in0]) - sc0.transform(X_std[p_out0])
    dual_diff = (dX0 @ Xtr0.T) @ alpha_vec0
    max_err = float(np.max(np.abs(sk_diff - dual_diff)))
    assert max_err < 1e-6, f"Dual Ridge mismatch: {max_err}"
    print(f"  [Dual-Kernel Ridge Verification PASS] max |sklearn - dual| = {max_err:.2e}", flush=True)

    regimes = [
        ("K20_MatchedCount", 20, [0.00, 0.12, 0.25, 0.50, 1.00, 1.50]),
        ("K4pct_MatchedFraction", k_frac4, [0.00, 0.05, 0.08, 0.12, 0.18, 0.25]),
    ]
    N_REP = 20
    rows = []

    for net_idx, net_name in enumerate(["SomMot", "Default"]):
        t0 = time.time()
        cache_n = injection_fold_cache[net_name]
        sub_net = cache_n["sub_net"]
        y_net = cache_n["y_net"]
        y_signed = 2.0 * y_net - 1.0
        n_pairs = len(sub_net)
        blocks = sub_net["block"].to_numpy()

        # Precompute per-fold base standardized matrices & base Gram/cross matrices ONCE!
        pre_folds = []
        sg_diff = np.zeros(n_pairs)
        for row_idx, tr_ok, resid_ok, p_in, p_out, dg in cache_n["folds"]:
            sg_diff[row_idx] = dg
            Xtr_raw = X_std[tr_ok]
            mu = Xtr_raw.mean(axis=0)
            sd = Xtr_raw.std(axis=0)
            sd = np.where(sd < 1e-8, 1.0, sd)
            Xtr_s = (Xtr_raw - mu) / sd
            dX_te_s = (X_std[p_in] - X_std[p_out]) / sd
            G_base = Xtr_s @ Xtr_s.T
            C_base = dX_te_s @ Xtr_s.T
            y_c = resid_ok - resid_ok.mean()
            pre_folds.append((row_idx, tr_ok, p_in, p_out, Xtr_s, dX_te_s, G_base, C_base, y_c))

        geo_ok = score_pair_accuracy(sg_diff)
        geo_acc = float(geo_ok.mean())

        for reg_idx, (reg_name, k_imp, snrs) in enumerate(regimes):
            for snr in snrs:
                reps = 1 if snr == 0.0 else N_REP
                res_accs, res_ps = [], []
                fw125_pps, fw125_ps = [], []
                fw250_pps, fw250_ps = [], []

                for r_i in range(reps):
                    if snr == 0.0:
                        imp_g = None
                        imp_sgn = None
                    else:
                        rng = np.random.default_rng(700000 + net_idx * 100000 + reg_idx * 10000 + int(round(snr * 1000)) * 100 + r_i)
                        imp_g = rng.choice(n_genes, size=k_imp, replace=False)
                        imp_sgn = rng.choice([-1.0, 1.0], size=k_imp)

                    sr_diff = np.zeros(n_pairs)
                    for row_idx, tr_ok, p_in, p_out, Xtr_s, dX_te_s, G_base, C_base, y_c in pre_folds:
                        if snr == 0.0:
                            G_mod = G_base
                            C_mod = C_base
                        else:
                            # Only the k_imp columns change under column-wise standardization!
                            Xtr_sub_new = X_std[np.ix_(tr_ok, imp_g)] + y_signed[tr_ok, None] * (snr * imp_sgn[None, :])
                            mu_sub = Xtr_sub_new.mean(axis=0)
                            sd_sub = Xtr_sub_new.std(axis=0)
                            sd_sub = np.where(sd_sub < 1e-8, 1.0, sd_sub)
                            Xtr_sub_s = (Xtr_sub_new - mu_sub) / sd_sub

                            X_in_new = X_std[np.ix_(p_in, imp_g)] + y_signed[p_in, None] * (snr * imp_sgn[None, :])
                            X_out_new = X_std[np.ix_(p_out, imp_g)] + y_signed[p_out, None] * (snr * imp_sgn[None, :])
                            dX_sub_s = (X_in_new - X_out_new) / sd_sub

                            Xtr_sub_old = Xtr_s[:, imp_g]
                            dX_sub_old = dX_te_s[:, imp_g]
                            G_mod = G_base - (Xtr_sub_old @ Xtr_sub_old.T) + (Xtr_sub_s @ Xtr_sub_s.T)
                            C_mod = C_base - (dX_sub_old @ Xtr_sub_old.T) + (dX_sub_s @ Xtr_sub_s.T)

                        alpha_v = np.linalg.solve(G_mod + ALPHA_MOL * np.eye(len(tr_ok)), y_c)
                        sr_diff[row_idx] = C_mod @ alpha_v

                    res_ok = score_pair_accuracy(sr_diff)
                    fw125_inc = score_pair_accuracy(sg_diff + 0.125 * sr_diff) - geo_ok
                    fw250_inc = score_pair_accuracy(sg_diff + 0.25 * sr_diff) - geo_ok

                    res_accs.append(float(res_ok.mean()))
                    fw125_pps.append(float(fw125_inc.mean() * 100.0))
                    fw250_pps.append(float(fw250_inc.mean() * 100.0))

                    res_ps.append(block_signflip_p(res_ok, blocks, 0.5, n_perm=2000, seed=8100 + r_i))
                    fw125_ps.append(block_signflip_p(fw125_inc, blocks, 0.0, n_perm=2000, seed=9100 + r_i))
                    fw250_ps.append(block_signflip_p(fw250_inc, blocks, 0.0, n_perm=2000, seed=10100 + r_i))

                k_res = int(np.sum(np.array(res_ps) < 0.05))
                k_125 = int(np.sum(np.array(fw125_ps) < 0.05))
                k_250 = int(np.sum(np.array(fw250_ps) < 0.05))
                ci_res = clopper_pearson_ci(k_res, reps)
                ci_125 = clopper_pearson_ci(k_125, reps)
                ci_250 = clopper_pearson_ci(k_250, reps)

                rows.append(
                    dict(
                        network=net_name,
                        n_pairs=n_pairs,
                        n_blocks=int(len(np.unique(blocks))),
                        geometry_acc=geo_acc,
                        regime=reg_name,
                        k_implanted_genes=k_imp,
                        implanted_snr_sd=snr,
                        n_replicates=reps,
                        resid_acc_mean=float(np.mean(res_accs)),
                        resid_detect_k=k_res,
                        resid_detect_rate=k_res / reps,
                        resid_ci_low=ci_res[0],
                        resid_ci_high=ci_res[1],
                        fixw0125_inc_pp_mean=float(np.mean(fw125_pps)),
                        fixw0125_detect_k=k_125,
                        fixw0125_detect_rate=k_125 / reps,
                        fixw0125_ci_low=ci_125[0],
                        fixw0125_ci_high=ci_125[1],
                        fixw0250_inc_pp_mean=float(np.mean(fw250_pps)),
                        fixw0250_detect_k=k_250,
                        fixw0250_detect_rate=k_250 / reps,
                        fixw0250_ci_low=ci_250[0],
                        fixw0250_ci_high=ci_250[1],
                    )
                )
        print(f"  [Human Injection Done] {net_name} (n={n_pairs}, Geo={geo_acc*100:.1f}%) in {time.time()-t0:.1f}s", flush=True)

    return pd.DataFrame(rows)


def main() -> None:
    t_start = time.time()
    data = load_human_lh_data()
    p1_pairs, part1_sum, part2_sum, inj_cache = run_part1_and_part2(data)
    part3_inj = run_part3_human_signal_injection(data, inj_cache)

    p1_pairs.to_csv(OUT_DIR / "v12_r1_human_local_pairs_extended.csv", index=False)
    part1_sum.to_csv(OUT_DIR / "v12_r1_human_fusion_objective_sensitivity.csv", index=False)
    part2_sum.to_csv(OUT_DIR / "v12_r1_human_lrdo_and_donor_split.csv", index=False)
    part3_inj.to_csv(OUT_DIR / "v12_r1_human_signal_injection_calibration.csv", index=False)

    print("\n--- SUMMARY 1: SomMot & Default Fusion Objective / Fixed-Weight Sensitivity ---")
    cols1 = ["strategy", "network", "geometry_acc", "estimate", "ci_low", "ci_high", "p_two_sided", "q_bh_7net", "mean_selected_w", "frac_selected_w_gt0"]
    print(part1_sum[part1_sum["network"].isin(["SomMot", "Default"])][cols1].round(4).to_string(index=False))

    print("\n--- SUMMARY 1B: Best q_bh_7net Across ALL 7 Yeo Networks per Strategy ---")
    for st_name, grp in part1_sum.groupby("strategy", sort=False):
        best = grp.loc[grp["q_bh_7net"].idxmin()]
        print(f"  {st_name:30s}: min q={best['q_bh_7net']:.4f} ({best['network']}, est={best['estimate']:+.4f}, P={best['p_two_sided']:.4f})")

    print("\n--- SUMMARY 2: Region Holdout vs Strict LRDO (SomMot & Default) ---")
    print(part2_sum[part2_sum["network"].isin(["SomMot", "Default"])][["holdout", "stratum", "network", "metric", "n_pairs", "mean", "ci_low", "ci_high", "p_val"]].round(4).to_string(index=False))

    print("\n--- SUMMARY 3: Human Signal-Injection Detection Floor ---")
    cols3 = ["network", "regime", "implanted_snr_sd", "resid_acc_mean", "resid_detect_k", "fixw0125_inc_pp_mean", "fixw0125_detect_k", "fixw0250_inc_pp_mean", "fixw0250_detect_k"]
    print(part3_inj[cols3].round(4).to_string(index=False))
    print(f"\nALL DONE in {time.time() - t_start:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
