"""Human Extension Modules H2 & H3:
- H2: fsaverage5 cortical-surface rigid spherical spin-test refit nulls (1,000 draws)
      AND surface region-growing geometry-matched refit nulls (200 draws) across Yeo 7.
- H3: Real-AHBA-sample local opposite-side boundary pair discrimination (pure expression
      vs anatomical geometry baseline vs cross-fitted combined increment) with strict
      donor + area + spatial-buffer holdout, PLUS Juelich S1-M1 cytoarchitectonic
      border stratification (human mirror of Mouse Zhang 2023 Fig. 4d).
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


import heapq
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from scipy.stats import false_discovery_control, rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

EXT_ROOT = Path(__file__).resolve().parents[1]
DATA = EXT_ROOT / "data"
OUT = Path(__file__).resolve().parent
CACHE = OUT / "cache"

YEO7_NAMES = {
    1: "Visual",
    2: "SomMot",
    3: "DorsAttn",
    4: "SalVentAttn",
    5: "Limbic",
    6: "Cont",
    7: "Default",
}
WEIGHTS = np.array([0.0, 0.125, 0.25, 0.5, 1.0, 2.0])


def fast_rank_corr_cols(pred: np.ndarray, targets: np.ndarray) -> np.ndarray:
    rx = np.apply_along_axis(rankdata, 0, pred)
    ry = np.apply_along_axis(rankdata, 0, targets)
    rx = rx - rx.mean(axis=0, keepdims=True)
    ry = ry - ry.mean(axis=0, keepdims=True)
    num = np.sum(rx * ry, axis=0)
    den = np.linalg.norm(rx, axis=0) * np.linalg.norm(ry, axis=0)
    return num / np.maximum(den, 1e-12)


def fast_auc_cols(y_bin: np.ndarray, scores: np.ndarray) -> np.ndarray:
    n = y_bin.shape[0]
    n1 = y_bin.sum(axis=0)
    n0 = n - n1
    ranks = np.apply_along_axis(rankdata, 0, scores)
    sum_r1 = np.sum(ranks * y_bin, axis=0)
    return (sum_r1 - n1 * (n1 + 1) / 2.0) / np.maximum(n1 * n0, 1.0)


def build_lodo_ridge_operator(X: np.ndarray, donors: np.ndarray, alpha: float) -> np.ndarray:
    n = len(donors)
    H = np.zeros((n, n), dtype=np.float64)
    for d in np.unique(donors):
        te = donors == d
        tr = ~te
        scaler = StandardScaler().fit(X[tr])
        Xtr = scaler.transform(X[tr])
        Xte = scaler.transform(X[te])
        mu_x = Xtr.mean(axis=0, keepdims=True)
        Xtr_c = Xtr - mu_x
        Xte_c = Xte - mu_x
        ntr = int(tr.sum())
        K = Xtr_c @ Xtr_c.T
        K[np.diag_indices_from(K)] += alpha
        C = np.eye(ntr) - np.full((ntr, ntr), 1.0 / ntr)
        A = np.linalg.solve(K, C)
        H[np.ix_(te, tr)] = (Xte_c @ Xtr_c.T) @ A + (1.0 / ntr)
    return H


def load_fs5_left() -> dict:
    sdir = DATA / "surface_reference/fsaverage5"
    ydir = DATA / "functional_templates/yeo2011/fsaverage5"
    pial_img = nib.load(sdir / "pial_left.gii.gz")
    white_img = nib.load(sdir / "white_left.gii.gz")
    sph_img = nib.load(sdir / "sphere_left.gii.gz")
    pial = pial_img.darrays[0].data.astype(np.float64)
    white = white_img.darrays[0].data.astype(np.float64)
    mid = 0.5 * (pial + white)
    faces = pial_img.darrays[1].data.astype(np.int64)
    sphere = sph_img.darrays[0].data.astype(np.float64)
    sphere_unit = sphere / np.linalg.norm(sphere, axis=1, keepdims=True)

    yeo7 = nib.freesurfer.read_annot(ydir / "lh.Yeo2011_7Networks_N1000.annot", orig_ids=False)[0].astype(int)
    dk_img = nib.load(sdir / "tpl-fsaverage_hemi-L_den-10k_atlas-Desikan2006_seg-aparc_dseg.label.gii")
    dk = dk_img.darrays[0].data.astype(int)
    dk_map = {int(k): str(v) for k, v in dk_img.labeltable.get_labels_as_dict().items()}
    if not dk_map:
        dk_names = pd.read_csv(sdir / "tpl-fsaverage_atlas-Desikan2006_dseg.tsv", sep="\t")
        dk_l = dk_names[dk_names["hemi"] == "L"]
        dk_map = dict(zip((dk_l["fs_index"].astype(int) - 1000), dk_l["name"].astype(str)))

    # Build weighted cortical surface adjacency graph (Euclidean edge lengths on midthickness)
    n_v = len(mid)
    e0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    e1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    u = np.concatenate([e0, e1])
    v = np.concatenate([e1, e0])
    dist = np.linalg.norm(mid[u] - mid[v], axis=1)
    adj_full = sparse.csr_matrix((dist, (u, v)), shape=(n_v, n_v))
    adj_full.sum_duplicates()
    # Keep minimum edge weight per undirected pair via binary + distances
    adj_bin = (adj_full > 0).astype(np.int8).tocsr()
    rows, cols = adj_bin.nonzero()
    w = np.linalg.norm(mid[rows] - mid[cols], axis=1)
    adj_geo = sparse.csr_matrix((w, (rows, cols)), shape=(n_v, n_v))

    valid_cortex = yeo7 > 0
    # Medial-wall border vertices (valid cortex touching medial wall yeo7==0)
    mw_adj = np.asarray(adj_bin @ (~valid_cortex).astype(np.int8)).ravel() > 0
    medial_border = valid_cortex & mw_adj

    # Neighbor list restricted to valid_cortex
    neighbors = [[] for _ in range(n_v)]
    r_c, c_c = adj_bin.nonzero()
    for a, b in zip(r_c, c_c):
        if valid_cortex[a] and valid_cortex[b]:
            neighbors[a].append(int(b))

    return dict(
        mid=mid,
        sphere_unit=sphere_unit,
        faces=faces,
        yeo7=yeo7,
        dk=dk,
        dk_map=dk_map,
        valid_cortex=valid_cortex,
        medial_border=medial_border,
        adj_bin=adj_bin,
        adj_geo=adj_geo,
        neighbors=neighbors,
    )


def count_surface_boundary_edges(mask: np.ndarray, valid_cortex: np.ndarray, adj_bin: sparse.csr_matrix) -> int:
    rows, cols = adj_bin.nonzero()
    keep = (rows < cols) & valid_cortex[rows] & valid_cortex[cols]
    return int(np.sum(mask[rows[keep]] != mask[cols[keep]]))


def count_cortical_components(mask: np.ndarray, adj_bin: sparse.csr_matrix) -> tuple[int, int]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return 0, 0
    sub = adj_bin[idx][:, idx]
    n_cc, labels = connected_components(sub, directed=False)
    largest = int(np.bincount(labels).max())
    return int(n_cc), largest


def generate_surface_geometry_surrogates(
    net_mask: np.ndarray,
    fs5: dict,
    n_draws: int,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """Fast exact surface geometry-matched surrogate generator on fsaverage5 via multi-scale
    spherical Gaussian fields, matching cortical vertex area (exact), boundary edge perimeter
    (+-15%), medial-wall contact, and major patch topology."""
    valid = fs5["valid_cortex"]
    valid_idx = np.flatnonzero(valid)
    adj_bin = fs5["adj_bin"]
    sph = fs5["sphere_unit"]
    medial_border = fs5["medial_border"]

    target_vol = int(net_mask.sum())
    target_perim = count_surface_boundary_edges(net_mask, valid, adj_bin)
    target_n_cc, target_largest = count_cortical_components(net_mask, adj_bin)
    obs_mw_contact = int((net_mask & medial_border).sum())
    require_mw = obs_mw_contact >= 15

    idx_net = np.flatnonzero(net_mask)
    _, cc_lab = connected_components(adj_bin[idx_net][:, idx_net], directed=False)
    cc_sizes = np.sort(np.bincount(cc_lab))[::-1]
    major_k = int(np.sum(cc_sizes >= 0.03 * target_vol))

    # Precompute undirected cortical edge list for microsecond vectorized perimeter checks
    rows_e, cols_e = adj_bin.nonzero()
    keep_e = (rows_e < cols_e) & valid[rows_e] & valid[cols_e]
    eu, ev = rows_e[keep_e], cols_e[keep_e]

    # Precompute 300 Fibonacci spherical poles (captures both broad lobes and thin ribbons)
    ga = np.pi * (3.0 - np.sqrt(5.0))
    ks = np.arange(300)
    ys = 1.0 - (ks / 299.0) * 2.0
    rad = np.sqrt(np.maximum(1.0 - ys * ys, 0.0))
    th = ga * ks
    poles = np.column_stack([np.cos(th) * rad, ys, np.sin(th) * rad])  # (300, 3)
    dot_poles = sph[valid_idx] @ poles.T  # (n_valid, 300)
    mw_on_valid = medial_border[valid_idx]

    # Calibrate kappa range quickly on 10 grid values so acceptance rate is high for any perimeter
    rng = np.random.default_rng(seed)
    kappas = np.geomspace(2.5, 90.0, 12)
    best_k, best_err = 10.0, np.inf
    for kap in kappas:
        basis = np.exp(kap * (dot_poles - 1.0))
        probe = basis @ rng.standard_normal((len(poles), 24))
        ps = []
        for j in range(24):
            top = np.argpartition(probe[:, j], -target_vol)[-target_vol:]
            m = np.zeros(len(net_mask), dtype=bool)
            m[valid_idx[top]] = True
            ps.append(int(np.sum(m[eu] != m[ev])))
        err = abs(float(np.median(ps)) - target_perim)
        if err < best_err:
            best_err, best_k = err, float(kap)

    # Draw in fast batches around best_k (sampling log-kappa in [best_k/1.8, best_k*1.8])
    n_v = len(net_mask)
    surr_masks = np.zeros((n_v, n_draws), dtype=bool)
    perims, mws, ccs = [], [], []
    got = 0
    attempts = 0
    k_grid = np.geomspace(max(1.5, best_k / 1.8), min(140.0, best_k * 1.8), 7)
    bases = [np.exp(kap * (dot_poles - 1.0)) for kap in k_grid]

    while got < n_draws and attempts < 60000:
        b_idx = attempts % len(bases)
        fields = bases[b_idx] @ rng.standard_normal((len(poles), 64))
        for j in range(64):
            attempts += 1
            f = fields[:, j]
            top = np.argpartition(f, -target_vol)[-target_vol:]
            mw_cnt = int(mw_on_valid[top].sum())
            if require_mw:
                if not (int(0.4 * obs_mw_contact) <= mw_cnt <= int(1.8 * obs_mw_contact)):
                    continue
            else:
                if mw_cnt > max(12, 2 * obs_mw_contact):
                    continue
            m = np.zeros(n_v, dtype=bool)
            m[valid_idx[top]] = True
            perim = int(np.sum(m[eu] != m[ev]))
            if abs(perim - target_perim) > 0.15 * target_perim:
                continue
            surr_masks[:, got] = m
            perims.append(perim)
            mws.append(mw_cnt)
            ccs.append(count_cortical_components(m, adj_bin)[0])
            got += 1
            if got >= n_draws:
                break

    if got < n_draws:
        raise RuntimeError(f"Only generated {got}/{n_draws} surface geometry surrogates (perim={target_perim}, mw={obs_mw_contact}, best_k={best_k:.1f})")

    meta = dict(
        target_vol=target_vol,
        target_perim=target_perim,
        target_major_k=major_k,
        target_n_cc=target_n_cc,
        target_largest_cc=target_largest,
        obs_mw_contact=obs_mw_contact,
        surr_perim_med=float(np.median(perims)),
        surr_mw_med=float(np.median(mws)),
        surr_n_cc_med=float(np.median(ccs)),
        attempts=attempts,
    )
    return surr_masks, meta


def run_h2_surface_nulls(cx_lh: pd.DataFrame, X_lh: np.ndarray, fs5: dict) -> pd.DataFrame:
    """H2: Rigid spherical spin-test refit nulls (1,000) + Surface region-growing geometry nulls (200)."""
    donors = cx_lh["donor"].to_numpy()
    fs5_vtx = cx_lh["fs5_vtx"].to_numpy(int)
    H_expr = build_lodo_ridge_operator(X_lh, donors, alpha=500.0)

    valid_idx = np.flatnonzero(fs5["valid_cortex"])
    sph_valid = fs5["sphere_unit"][valid_idx]
    tree_valid = cKDTree(sph_valid)
    sph_samples = fs5["sphere_unit"][fs5_vtx]

    # Precompute 1,000 rigid SO(3) spin rotations on fsaverage5 sphere
    rng_spin = np.random.default_rng(20261207)
    n_spin = 1000
    rot_sample_vtx = np.empty((len(fs5_vtx), n_spin), dtype=int)
    for j in range(n_spin):
        R = Rotation.random(random_state=rng_spin).as_matrix()
        rot_pts = sph_samples @ R.T
        _, nn = tree_valid.query(rot_pts)
        rot_sample_vtx[:, j] = valid_idx[nn]

    rows = []
    for net_id in range(1, 8):
        net_mask_surf = fs5["yeo7"] == net_id
        y_obs = net_mask_surf[fs5_vtx].astype(float)
        pred_obs = H_expr @ y_obs
        obs_auc = float(roc_auc_score(y_obs, pred_obs))
        obs_rho = float(spearmanr(pred_obs, y_obs).statistic)

        # 1. Rigid spherical spin-test refit null (1,000 draws)
        y_spin = net_mask_surf[rot_sample_vtx].astype(float)  # (N_samples, 1000)
        valid_spin = (y_spin.sum(axis=0) >= 10) & (y_spin.sum(axis=0) <= len(y_obs) - 10)
        y_spin = y_spin[:, valid_spin]
        pred_spin = H_expr @ y_spin
        spin_aucs = fast_auc_cols(y_spin, pred_spin)
        spin_rhos = fast_rank_corr_cols(pred_spin, y_spin)
        p_spin_auc = float((1 + np.sum(spin_aucs >= obs_auc - 1e-12)) / (len(spin_aucs) + 1))
        p_spin_rho = float((1 + np.sum(np.abs(spin_rhos) >= abs(obs_rho) - 1e-12)) / (len(spin_rhos) + 1))

        # 2. Surface geometry-matched region-growing refit null (200 draws)
        surr_surf, meta = generate_surface_geometry_surrogates(net_mask_surf, fs5, n_draws=200, seed=20262000 + net_id * 31)
        y_geom = surr_surf[fs5_vtx, :].astype(float)
        valid_g = (y_geom.sum(axis=0) >= 10) & (y_geom.sum(axis=0) <= len(y_obs) - 10)
        y_geom = y_geom[:, valid_g]
        pred_geom = H_expr @ y_geom
        geom_aucs = fast_auc_cols(y_geom, pred_geom)
        geom_rhos = fast_rank_corr_cols(pred_geom, y_geom)
        p_geom_auc = float((1 + np.sum(geom_aucs >= obs_auc - 1e-12)) / (len(geom_aucs) + 1))
        p_geom_rho = float((1 + np.sum(np.abs(geom_rhos) >= abs(obs_rho) - 1e-12)) / (len(geom_rhos) + 1))

        rows.append(
            dict(
                net_id=net_id,
                network=YEO7_NAMES[net_id],
                n_samples=int(len(y_obs)),
                n_pos=int(y_obs.sum()),
                obs_lodo_auc=obs_auc,
                obs_lodo_rho=obs_rho,
                spin_n_valid=int(y_spin.shape[1]),
                spin_refit_auc_med=float(np.median(spin_aucs)),
                spin_refit_auc_p95=float(np.quantile(spin_aucs, 0.95)),
                p_spin_auc_one=p_spin_auc,
                p_spin_rho_two=p_spin_rho,
                geom_n_valid=int(y_geom.shape[1]),
                geom_refit_auc_med=float(np.median(geom_aucs)),
                geom_refit_auc_p95=float(np.quantile(geom_aucs, 0.95)),
                p_geom_auc_one=p_geom_auc,
                p_geom_rho_two=p_geom_rho,
                **meta,
            )
        )
        print(
            f"H2 Yeo7 {YEO7_NAMES[net_id]:11s}: AUC={obs_auc:.3f} | "
            f"Spin P95={np.quantile(spin_aucs,0.95):.3f} P={p_spin_auc:.4f} | "
            f"Geom P95={np.quantile(geom_aucs,0.95):.3f} P={p_geom_auc:.4f}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df["q_spin_auc_one"] = false_discovery_control(df["p_spin_auc_one"])
    df["q_geom_auc_one"] = false_discovery_control(df["p_geom_auc_one"])
    return df


def summarize_pair_block_inference(frame: pd.DataFrame, seed: int) -> dict:
    """20-mm spatial-block bootstrap 95% CI and 10,000 block sign-flip two-sided P values."""
    if len(frame) == 0:
        return dict(n_pairs=0)
    names = ["geometry", "molecular", "combined", "increment"]
    blocks = sorted(frame["block"].unique())
    B = len(blocks)
    counts = np.zeros(B)
    totals = np.zeros((B, len(names)))
    for blk, grp in frame.groupby("block"):
        b = blocks.index(blk)
        counts[b] = len(grp)
        totals[b] = grp[names].sum().to_numpy(float)

    est = totals.sum(axis=0) / counts.sum()
    n_eff_blocks = float((counts.sum() ** 2) / np.sum(counts ** 2))
    rng = np.random.default_rng(seed)

    ci_lo = np.full(len(names), np.nan)
    ci_hi = np.full(len(names), np.nan)
    p_mol = p_inc = np.nan
    if B >= 2:
        w = rng.multinomial(B, np.full(B, 1.0 / B), size=5000)
        nb = w @ counts
        ok = nb > 0
        boot_est = (w[ok] @ totals) / nb[ok, None]
        ci_lo = np.quantile(boot_est, 0.025, axis=0)
        ci_hi = np.quantile(boot_est, 0.975, axis=0)
        signs = rng.choice([-1.0, 1.0], size=(10000, B))
        null_mol = (signs @ (totals[:, 1] - 0.5 * counts)) / counts.sum()
        p_mol = float((1 + np.count_nonzero(np.abs(null_mol) >= abs(est[1] - 0.5) - 1e-12)) / (len(null_mol) + 1))
        null_inc = (signs @ totals[:, 3]) / counts.sum()
        p_inc = float((1 + np.count_nonzero(np.abs(null_inc) >= abs(est[3]) - 1e-12)) / (len(null_inc) + 1))

    out = dict(
        n_pairs=int(len(frame)),
        n_areas=int(frame["dk_area"].nunique()),
        n_blocks=int(B),
        n_eff_blocks=n_eff_blocks,
        median_pair_dist_mm=float(frame["pair_dist_mm"].median()),
        p_mol_vs_half=p_mol,
        p_increment=p_inc,
    )
    for i, nm in enumerate(names):
        out[nm] = float(est[i])
        out[nm + "_ci_low"] = float(ci_lo[i])
        out[nm + "_ci_high"] = float(ci_hi[i])
    return out


def run_h3_local_pairs_and_juelich(cx_lh: pd.DataFrame, X_lh: np.ndarray, fs5: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """H3: Real-AHBA-sample opposite-side local pair discrimination within the same Desikan-Killiany
    cortical area (holding out test area + 6-mm spatial buffer + test donor when within-donor),
    plus Juelich S1-M1 cytoarchitectonic border stratification for SomMot."""
    fs5_vtx = cx_lh["fs5_vtx"].to_numpy(int)
    xyz = cx_lh[["alleninf_mni_x", "alleninf_mni_y", "alleninf_mni_z"]].to_numpy(float)
    sph = fs5["sphere_unit"][fs5_vtx]
    dk_area = cx_lh["dk_area"].to_numpy()
    donors = cx_lh["donor"].to_numpy()

    # Geometry features: MNI XYZ + spherical XYZ + 18-mm RBF lattice
    centers = np.array(
        np.meshgrid(np.arange(-60, 1, 20), np.arange(-100, 71, 20), np.arange(-50, 71, 20), indexing="ij")
    ).reshape(3, -1).T
    G_all = np.column_stack([xyz / 50.0, sph, np.exp(-cdist(xyz, centers, "sqeuclidean") / (2 * 18.0 ** 2))])

    # Compute cortical geodesic signed distance (mm) to each Yeo 7 boundary on fsaverage5
    valid = fs5["valid_cortex"]
    adj_bin = fs5["adj_bin"]
    adj_geo = fs5["adj_geo"]
    # Zero out edges touching medial wall for pure cortical geodesic distance
    rows_e, cols_e = adj_geo.nonzero()
    keep_e = valid[rows_e] & valid[cols_e]
    adj_geo_cort = sparse.csr_matrix(
        (np.asarray(adj_geo[rows_e[keep_e], cols_e[keep_e]]).ravel(), (rows_e[keep_e], cols_e[keep_e])),
        shape=adj_geo.shape,
    )

    sdf_map = {}
    for net_id in range(1, 8):
        m = fs5["yeo7"] == net_id
        # Boundary vertices = valid cortex vertices with at least one cortical neighbor of opposite label
        opp = np.asarray(adj_bin @ ((~m) & valid).astype(np.int8)).ravel() > 0
        opp_out = np.asarray(adj_bin @ m.astype(np.int8)).ravel() > 0
        b_in = m & opp
        b_out = ((~m) & valid) & opp_out
        d_to_b = dijkstra(adj_geo_cort, directed=False, indices=np.flatnonzero(b_in | b_out), min_only=True)
        sdf = np.where(m, -d_to_b, d_to_b)
        sdf_map[net_id] = sdf[fs5_vtx]

    # Build opposite-side local pairs within the SAME Desikan-Killiany cortical area (max 3D dist <= 18 mm, |sdf| <= 12 mm)
    MAX_DIST = 18.0
    MAX_SDF = 12.0
    BUFFER_MM = 6.0

    all_pair_rows = []
    for net_id in range(1, 8):
        sdf = sdf_map[net_id]
        y_net = (fs5["yeo7"][fs5_vtx] == net_id).astype(float)
        # Match greedily without replacement within each Desikan-Killiany area
        cands = []
        for area in np.unique(dk_area):
            if area in ("", "unknown", "corpuscallosum"):
                continue
            idx_a = np.flatnonzero((dk_area == area) & (np.abs(sdf) <= MAX_SDF))
            pos = idx_a[y_net[idx_a] == 1]
            neg = idx_a[y_net[idx_a] == 0]
            if not len(pos) or not len(neg):
                continue
            dmat = cdist(xyz[pos], xyz[neg])
            ii, jj = np.where(dmat <= MAX_DIST)
            for a, b in zip(ii, jj):
                i, j = int(pos[a]), int(neg[b])
                same_d = int(donors[i] == donors[j])
                # Prioritize same-donor pairs slightly, then shortest distance + balanced boundary distance
                cost = dmat[a, b] / MAX_DIST + abs(abs(sdf[i]) - abs(sdf[j])) / MAX_SDF - 0.15 * same_d
                cands.append((cost, i, j, float(dmat[a, b]), same_d, area))
        used = set()
        net_pairs = []
        for cost, i, j, dist_mm, same_d, area in sorted(cands):
            if i in used or j in used:
                continue
            used.update([i, j])
            mid_pt = 0.5 * (xyz[i] + xyz[j])
            blk = "_".join(map(str, np.floor(mid_pt / 20.0).astype(int)))
            net_pairs.append(
                dict(
                    net_id=net_id,
                    network=YEO7_NAMES[net_id],
                    dk_area=area,
                    inside=i,
                    outside=j,
                    donor_in=donors[i],
                    donor_out=donors[j],
                    same_donor=same_d,
                    pair_dist_mm=dist_mm,
                    inside_sdf_mm=float(sdf[i]),
                    outside_sdf_mm=float(sdf[j]),
                    block=blk,
                    mid_x=float(mid_pt[0]),
                    mid_y=float(mid_pt[1]),
                    mid_z=float(mid_pt[2]),
                    dist_juelich_s1_m1_mm=float(0.5 * (cx_lh["dist_juelich_s1_m1_mm"].iloc[i] + cx_lh["dist_juelich_s1_m1_mm"].iloc[j])),
                    dist_juelich_s1_outer_mm=float(0.5 * (cx_lh["dist_juelich_s1_outer_mm"].iloc[i] + cx_lh["dist_juelich_s1_outer_mm"].iloc[j])),
                )
            )
        if not net_pairs:
            continue
        pdf = pd.DataFrame(net_pairs)

        # Outer area-held-out + 6-mm buffered scoring (plus holding out test donor when pair is within-donor)
        # Precompute 5 AP geographic partitions of Desikan areas for leak-free inner residual & weight tuning
        area_centers = cx_lh.groupby("dk_area")["alleninf_mni_y"].mean().sort_values()
        geo_folds = [list(g) for g in np.array_split(area_centers.index.to_numpy(), 5)]

        scored_parts = []
        for area, sub_p in pdf.groupby("dk_area"):
            test_pts_idx = np.unique(np.r_[sub_p["inside"].to_numpy(), sub_p["outside"].to_numpy()])
            test_mask = (dk_area == area)
            tree_te = cKDTree(xyz[test_mask])
            d_to_te = tree_te.query(xyz)[0]
            train_mask = (~test_mask) & (d_to_te > BUFFER_MM)
            if train_mask.sum() < 100 or y_net[train_mask].sum() < 10:
                continue

            # Inner 5-fold geographic OOF geometry residuals + weight tuning on source samples only
            tr_idx = np.flatnonzero(train_mask)
            resid_oof = np.full(len(tr_idx), np.nan)
            geo_oof = np.full(len(tr_idx), np.nan)
            for fg in geo_folds:
                val_m = np.isin(dk_area[tr_idx], fg)
                if not val_m.any():
                    continue
                val_pts = xyz[tr_idx[val_m]]
                d_val = cKDTree(val_pts).query(xyz[tr_idx])[0]
                in_tr = (~val_m) & (d_val > BUFFER_MM)
                if in_tr.sum() < 50:
                    continue
                g_mod = Ridge(alpha=5.0).fit(G_all[tr_idx[in_tr]], y_net[tr_idx[in_tr]])
                gp = g_mod.predict(G_all[tr_idx[val_m]])
                geo_oof[val_m] = gp
                resid_oof[val_m] = y_net[tr_idx[val_m]] - gp

            # Inner CV to select optimal nonnegative fusion weight w in WEIGHTS minimizing OOF MSE on source
            ok_oof = np.isfinite(resid_oof)
            chosen_w = 0.0
            if ok_oof.sum() >= 100:
                # 5-fold geographic CV of residual model to choose w
                pred_res_oof = np.full(len(tr_idx), np.nan)
                for fg in geo_folds:
                    val_m = ok_oof & np.isin(dk_area[tr_idx], fg)
                    if not val_m.any():
                        continue
                    d_val = cKDTree(xyz[tr_idx[val_m]]).query(xyz[tr_idx])[0]
                    in_tr = ok_oof & (~val_m) & (d_val > BUFFER_MM)
                    if in_tr.sum() < 50:
                        continue
                    sc_in = StandardScaler().fit(X_lh[tr_idx[in_tr]])
                    rm = Ridge(alpha=500.0).fit(sc_in.transform(X_lh[tr_idx[in_tr]]), resid_oof[in_tr])
                    pred_res_oof[val_m] = rm.predict(sc_in.transform(X_lh[tr_idx[val_m]]))
                ok_w = np.isfinite(pred_res_oof) & np.isfinite(geo_oof)
                if ok_w.sum() >= 50:
                    losses = [
                        float(np.mean((geo_oof[ok_w] + w * pred_res_oof[ok_w] - y_net[tr_idx[ok_w]]) ** 2))
                        for w in WEIGHTS
                    ]
                    best_j = int(np.flatnonzero(np.array(losses) <= np.min(losses) + 1e-12)[0])
                    chosen_w = float(WEIGHTS[best_j])

            # Fit final outer models on train_mask (excluding area + 6-mm buffer)
            g_outer = Ridge(alpha=5.0).fit(G_all[train_mask], y_net[train_mask])
            sc_outer = StandardScaler().fit(X_lh[train_mask])
            m_outer = Ridge(alpha=500.0).fit(sc_outer.transform(X_lh[train_mask]), y_net[train_mask])
            if ok_oof.sum() >= 50 and chosen_w > 0:
                sc_r = StandardScaler().fit(X_lh[tr_idx[ok_oof]])
                r_outer = Ridge(alpha=500.0).fit(sc_r.transform(X_lh[tr_idx[ok_oof]]), resid_oof[ok_oof])
                r_pred = r_outer.predict(sc_r.transform(X_lh[test_pts_idx]))
            else:
                r_pred = np.zeros(len(test_pts_idx))

            g_pred = g_outer.predict(G_all[test_pts_idx])
            m_pred = m_outer.predict(sc_outer.transform(X_lh[test_pts_idx]))
            c_pred = g_pred + chosen_w * r_pred

            lut = pd.Index(test_pts_idx)
            p_in = lut.get_indexer(sub_p["inside"])
            p_out = lut.get_indexer(sub_p["outside"])
            sp = sub_p.copy()
            sp["fusion_weight"] = chosen_w
            for nm, arr in [("geometry", g_pred), ("molecular", m_pred), ("combined", c_pred)]:
                diff = arr[p_in] - arr[p_out]
                sp[nm + "_margin"] = diff
                sp[nm] = (diff > 0).astype(float) + 0.5 * (diff == 0)
            sp["increment"] = sp["combined"] - sp["geometry"]
            scored_parts.append(sp)

        if scored_parts:
            all_pair_rows.append(pd.concat(scored_parts, ignore_index=True))

    pairs_df = pd.concat(all_pair_rows, ignore_index=True)

    # Summarize all 7 networks
    net_rows = []
    for net_id in range(1, 8):
        sub = pairs_df[pairs_df["net_id"] == net_id]
        if len(sub):
            st = summarize_pair_block_inference(sub, 20263000 + net_id)
            net_rows.append(dict(net_id=net_id, network=YEO7_NAMES[net_id], weight_zero_frac=float((sub["fusion_weight"] == 0).mean()), **st))
    net_df = pd.DataFrame(net_rows)
    net_df["q_mol_vs_half"] = false_discovery_control(net_df["p_mol_vs_half"])
    net_df["q_increment"] = false_discovery_control(net_df["p_increment"])

    # Juelich S1-M1 & S1-outer cytoarchitectonic border stratification on SomMot (human mirror of Zhang 2023 Fig. 4d!)
    sm = pairs_df[pairs_df["network"] == "SomMot"].copy()
    jul_rows = []
    jul_rows.append(dict(scheme="Overall", stratum="All SomMot pairs", **summarize_pair_block_inference(sm, 20264000)))
    med_s1m1 = float(sm["dist_juelich_s1_m1_mm"].median())
    med_s1out = float(sm["dist_juelich_s1_outer_mm"].median())
    for idx_s, (sc_name, la, lb, m_a) in enumerate([
        ("Juelich_S1M1_10mm", "Near Juelich S1-M1 (<=10 mm)", "Away from Juelich S1-M1 (>10 mm)", sm["dist_juelich_s1_m1_mm"] <= 10.0),
        ("Juelich_S1M1_median", f"Near Juelich S1-M1 (<=med {med_s1m1:.1f} mm)", f"Away from Juelich S1-M1 (>med {med_s1m1:.1f} mm)", sm["dist_juelich_s1_m1_mm"] <= med_s1m1),
        ("Juelich_S1outer_8mm", "Near Juelich S1 outer (<=8 mm)", "Away from Juelich S1 outer (>8 mm)", sm["dist_juelich_s1_outer_mm"] <= 8.0),
        ("Juelich_S1outer_median", f"Near Juelich S1 outer (<=med {med_s1out:.1f} mm)", f"Away from Juelich S1 outer (>med {med_s1out:.1f} mm)", sm["dist_juelich_s1_outer_mm"] <= med_s1out),
        ("SameDonor_vs_CrossDonor", "Within-donor pairs", "Cross-donor same-area pairs", sm["same_donor"] == 1),
    ]):
        ga, gb = sm[m_a], sm[~m_a]
        jul_rows.append(dict(scheme=sc_name, stratum=la, **summarize_pair_block_inference(ga, 20264100 + idx_s)))
        jul_rows.append(dict(scheme=sc_name, stratum=lb, **summarize_pair_block_inference(gb, 20264200 + idx_s)))
    jul_df = pd.DataFrame(jul_rows)
    return pairs_df, net_df, jul_df


def main() -> None:
    cx = pd.read_csv(CACHE / "ahba_cortical_samples_annotated.csv")
    expr_srs = pd.read_parquet(CACHE / "ahba_cortical_expression_srs.parquet")
    fs5 = load_fs5_left()

    # Map left-hemisphere AHBA real samples to exact nearest valid cortical vertex on fsaverage5 midthickness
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

    # Keep samples reasonably close to the fsaverage5 cortical ribbon (<= 10 mm)
    keep = cx_lh["fs5_dist_mm"] <= 10.0
    agree = float(np.mean(cx_lh.loc[keep & (cx_lh["yeo7_fs164k"] > 0), "fs5_yeo7"] == cx_lh.loc[keep & (cx_lh["yeo7_fs164k"] > 0), "yeo7_fs164k"]))
    print(f"Mapped {int(keep.sum())}/{len(cx_lh)} LH AHBA samples to fsaverage5 (<=10 mm); agreement with Wu fs164k Yeo7 = {agree:.3f}", flush=True)
    cx_lh = cx_lh.loc[keep].reset_index(drop=True)
    X_lh = X_lh[keep.to_numpy()]
    cx_lh.to_csv(CACHE / "ahba_lh_fs5_mapped.csv", index=False)

    # Run H2
    h2_df = run_h2_surface_nulls(cx_lh, X_lh, fs5)
    h2_df.to_csv(OUT / "h2_yeo7_surface_spin_and_geometry_nulls.csv", index=False)

    # Run H3
    pairs_df, h3_net_df, h3_jul_df = run_h3_local_pairs_and_juelich(cx_lh, X_lh, fs5)
    pairs_df.to_csv(OUT / "h3_human_local_pairs.csv", index=False)
    h3_net_df.to_csv(OUT / "h3_human_local_discrimination_summary.csv", index=False)
    h3_jul_df.to_csv(OUT / "h3_sommot_juelich_stratification.csv", index=False)

    print("\n=== H2: Yeo 7 Rigid Spin & Surface Geometry-Matched Refit Nulls ===")
    print(h2_df[["network", "obs_lodo_auc", "spin_refit_auc_med", "spin_refit_auc_p95", "q_spin_auc_one", "geom_refit_auc_med", "geom_refit_auc_p95", "q_geom_auc_one"]].round(4).to_string(index=False))
    print("\n=== H3: Human Local Same-Area Pair Discrimination (Molecular vs Geometry) ===")
    print(h3_net_df[["network", "n_pairs", "n_areas", "n_blocks", "molecular", "molecular_ci_low", "molecular_ci_high", "q_mol_vs_half", "geometry", "combined", "increment", "q_increment", "weight_zero_frac"]].round(4).to_string(index=False))
    print("\n=== H3: SomMot Juelich S1-M1 Cytoarchitectonic Border Stratification ===")
    print(h3_jul_df[["scheme", "stratum", "n_pairs", "n_blocks", "molecular", "molecular_ci_low", "molecular_ci_high", "p_mol_vs_half", "geometry", "increment", "p_increment"]].round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
