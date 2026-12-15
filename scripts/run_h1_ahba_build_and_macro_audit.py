"""Human Extension Module H1: Audited AHBA cortical extraction, multi-atlas alignment,
macroscopic LODO refit-per-surrogate spatial nulls (Yeo 7 & Smith 2009), and
frozen cross-platform/cross-donor transfer to independent BrainSpan adult RNA-seq.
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


import json
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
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

# Transparent anatomical mapping from BrainSpan adult neocortical acronyms to AHBA ontology parent acronyms/names
BRAINSPAN_TO_AHBA_PATTERNS = {
    "S1C": ["postcentral gyrus"],
    "M1C": ["precentral gyrus"],
    "V1C": ["striate cortex", "cuneus", "lingual gyrus"],
    "A1C": ["heschl's gyrus", "transverse temporal"],
    "STC": ["superior temporal gyrus"],
    "ITC": ["inferior temporal gyrus", "middle temporal gyrus"],
    "IPC": ["supramarginal gyrus", "angular gyrus", "inferior parietal"],
    "DFC": ["middle frontal gyrus", "superior frontal gyrus"],
    "VFC": ["inferior frontal gyrus"],
    "OFC": ["orbital gyri", "gyrus rectus", "orbital gyrus"],
    "MFC": ["cingulate gyrus, frontal", "anterior cingulate", "paracingulate"],
}


def scaled_robust_sigmoid(mat: np.ndarray) -> np.ndarray:
    """Abagen-standard within-donor scaled robust sigmoid across samples (rows=samples, cols=genes)."""
    med = np.nanmedian(mat, axis=0, keepdims=True)
    q75 = np.nanpercentile(mat, 75, axis=0, keepdims=True)
    q25 = np.nanpercentile(mat, 25, axis=0, keepdims=True)
    iqr = (q75 - q25) / 1.3489795003921634
    iqr = np.where(iqr < 1e-8, np.nanstd(mat, axis=0, keepdims=True), iqr)
    iqr = np.where(iqr < 1e-8, 1.0, iqr)
    z = np.clip((mat - med) / iqr, -20.0, 20.0)
    sig = 1.0 / (1.0 + np.exp(-z))
    lo = np.nanmin(sig, axis=0, keepdims=True)
    hi = np.nanmax(sig, axis=0, keepdims=True)
    span = np.where((hi - lo) < 1e-8, 1.0, hi - lo)
    return (sig - lo) / span


def fast_rank_corr_cols(pred: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Vectorized Spearman correlation between 1D or 2D pred (N, M) and 2D targets (N, M)."""
    if pred.ndim == 1:
        rx = rankdata(pred)
        rx = rx - rx.mean()
        nx = np.linalg.norm(rx)
        ry = np.apply_along_axis(rankdata, 0, targets)
        ry = ry - ry.mean(axis=0, keepdims=True)
        ny = np.linalg.norm(ry, axis=0)
        return (rx @ ry) / np.maximum(nx * ny, 1e-12)
    rx = np.apply_along_axis(rankdata, 0, pred)
    ry = np.apply_along_axis(rankdata, 0, targets)
    rx = rx - rx.mean(axis=0, keepdims=True)
    ry = ry - ry.mean(axis=0, keepdims=True)
    num = np.sum(rx * ry, axis=0)
    den = np.linalg.norm(rx, axis=0) * np.linalg.norm(ry, axis=0)
    return num / np.maximum(den, 1e-12)


def fast_auc_cols(y_bin: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Vectorized ROC-AUC for binary 2D y_bin (N, M) and 2D scores (N, M) via rank sum."""
    n = y_bin.shape[0]
    n1 = y_bin.sum(axis=0)
    n0 = n - n1
    ranks = np.apply_along_axis(rankdata, 0, scores)
    sum_r1 = np.sum(ranks * y_bin, axis=0)
    return (sum_r1 - n1 * (n1 + 1) / 2.0) / np.maximum(n1 * n0, 1.0)


def compute_moran_i(y: np.ndarray, W: np.ndarray) -> float:
    yc = y - y.mean()
    den = float(yc @ yc)
    if den < 1e-12:
        return 0.0
    return float((len(y) / W.sum()) * ((yc @ (W @ yc)) / den))


def generate_moran_surrogates(
    y: np.ndarray,
    dist_mat: np.ndarray,
    n_draws: int,
    seed: int,
) -> tuple[np.ndarray, float, float]:
    """Calibrate exponential Gaussian covariance to match observed Moran's I, then rank-match draws."""
    W = np.exp(-dist_mat / 15.0)
    np.fill_diagonal(W, 0.0)
    obs_I = compute_moran_i(y, W)

    rng = np.random.default_rng(seed)
    n = len(y)
    y_sorted = np.sort(y)
    # 28 log-spaced correlation lengths from 2 mm to 120 mm
    lengths = np.geomspace(2.0, 120.0, 28)
    best_L, best_err, best_mean_I = lengths[0], np.inf, 0.0
    probe_z = rng.standard_normal((n, 200))

    for L in lengths:
        cov = np.exp(-dist_mat / L) + 1e-6 * np.eye(n)
        try:
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            continue
        draws = chol @ probe_z
        # Rank-match probe draws
        rm = np.empty_like(draws)
        for j in range(draws.shape[1]):
            rm[np.argsort(draws[:, j]), j] = y_sorted
        mI = float(np.mean([compute_moran_i(rm[:, j], W) for j in range(rm.shape[1])]))
        err = abs(mI - obs_I)
        if err < best_err:
            best_err, best_L, best_mean_I = err, float(L), mI

    cov = np.exp(-dist_mat / best_L) + 1e-6 * np.eye(n)
    chol = np.linalg.cholesky(cov)
    z = rng.standard_normal((n, n_draws))
    raw = chol @ z
    surr = np.empty_like(raw)
    for j in range(n_draws):
        surr[np.argsort(raw[:, j]), j] = y_sorted
    return surr, obs_I, best_mean_I


def build_lodo_ridge_operator(X: np.ndarray, donors: np.ndarray, alpha: float) -> np.ndarray:
    """Build exact N x N linear operator H such that H @ y equals LODO Ridge(alpha) OOF predictions."""
    n = len(donors)
    H = np.zeros((n, n), dtype=np.float64)
    for d in np.unique(donors):
        te = donors == d
        tr = ~te
        scaler = StandardScaler().fit(X[tr])
        Xtr = scaler.transform(X[tr])
        Xte = scaler.transform(X[te])
        # Include intercept via centering y_tr -> y_hat = mean(y_tr) + Xte_c @ w
        mu_x = Xtr.mean(axis=0, keepdims=True)
        Xtr_c = Xtr - mu_x
        Xte_c = Xte - mu_x
        ntr = int(tr.sum())
        K = Xtr_c @ Xtr_c.T
        K[np.diag_indices_from(K)] += alpha
        # Solve (K + alpha I) A = (I - 11^T / ntr)
        C = np.eye(ntr) - np.full((ntr, ntr), 1.0 / ntr)
        A = np.linalg.solve(K, C)
        H_block = (Xte_c @ Xtr_c.T) @ A + (1.0 / ntr)
        H[np.ix_(te, tr)] = H_block
    return H


def interface_midpoints_2mm(mask_a: np.ndarray, mask_b: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Physical RAS mm coordinates of 6-connected face midpoints between mask_a and mask_b."""
    pts = []
    for ax in range(3):
        s1 = [slice(None)] * 3
        s2 = [slice(None)] * 3
        s1[ax] = slice(None, -1)
        s2[ax] = slice(1, None)
        cross = (mask_a[tuple(s1)] & mask_b[tuple(s2)]) | (mask_b[tuple(s1)] & mask_a[tuple(s2)])
        ijk = np.argwhere(cross).astype(float)
        if len(ijk):
            ijk[:, ax] += 0.5
            hom = np.column_stack([ijk, np.ones(len(ijk))])
            pts.append((hom @ affine.T)[:, :3])
    return np.vstack(pts)


def sample_nifti_nn(img: nib.Nifti1Image, xyz_mm: np.ndarray) -> np.ndarray:
    data = img.get_fdata()
    inv_aff = np.linalg.inv(img.affine)
    hom = np.column_stack([xyz_mm, np.ones(len(xyz_mm))])
    ijk = np.rint((hom @ inv_aff.T)[:, :3]).astype(int)
    in_bounds = np.all((ijk >= 0) & (ijk < np.array(data.shape[:3])), axis=1)
    if data.ndim == 3:
        out = np.zeros(len(xyz_mm), dtype=float)
        out[in_bounds] = data[tuple(ijk[in_bounds].T)]
    else:
        out = np.full((len(xyz_mm), data.shape[3]), np.nan, dtype=float)
        out[in_bounds] = data[tuple(ijk[in_bounds].T)]
    return out


def map_wu_fsaverage164k(xyz_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Wu RF-ANTs MNI152 -> fsaverage 164k vertex lookup and Yeo 7/17 surface labels."""
    sp = DATA / "surface_reference/space_mapping"
    mat = sio.loadmat(sp / "allSub_fsaverage_to_FSL_MNI152_FS4.5.0_RF_ANTs_avgMapping.vertex.mat")
    lh_v, rh_v = mat["lh_vertex"], mat["rh_vertex"]
    mask_img = nib.load(sp / "FSL_MNI152_FS4.5.0_cortex_estimate.nii.gz")
    mask = mask_img.get_fdata()
    inv_aff = np.linalg.inv(mask_img.affine)

    # Assert documented reference test points
    t_ijk = np.rint(inv_aff @ np.array([60.0, 0.0, 10.0, 1.0]))[:3].astype(int)
    assert mask[tuple(t_ijk)] != 0 and int(rh_v[t_ijk[1], t_ijk[0], t_ijk[2]]) == 9092
    t0_ijk = np.rint(inv_aff @ np.array([0.0, 0.0, 0.0, 1.0]))[:3].astype(int)
    assert mask[tuple(t0_ijk)] == 0

    lh_y7 = nib.load(sp / "tpl-fsaverage_hemi-L_den-164k_atlas-Yeo2011_seg-7n_dseg.label.gii").darrays[0].data
    rh_y7 = nib.load(sp / "tpl-fsaverage_hemi-R_den-164k_atlas-Yeo2011_seg-7n_dseg.label.gii").darrays[0].data
    lh_y17 = nib.load(sp / "tpl-fsaverage_hemi-L_den-164k_atlas-Yeo2011_seg-17n_dseg.label.gii").darrays[0].data
    rh_y17 = nib.load(sp / "tpl-fsaverage_hemi-R_den-164k_atlas-Yeo2011_seg-17n_dseg.label.gii").darrays[0].data

    hom = np.column_stack([xyz_mm, np.ones(len(xyz_mm))])
    ijk = np.rint((hom @ inv_aff.T)[:, :3]).astype(int)
    n = len(xyz_mm)
    wu_hemi = np.full(n, "", dtype=object)
    wu_vtx = np.full(n, -1, dtype=int)
    y7 = np.zeros(n, dtype=int)
    y17 = np.zeros(n, dtype=int)

    for idx in range(n):
        i, j, k = ijk[idx]
        if not (0 <= i < mask.shape[0] and 0 <= j < mask.shape[1] and 0 <= k < mask.shape[2]):
            continue
        if mask[i, j, k] == 0:
            continue
        lv = int(lh_v[j, i, k])
        rv = int(rh_v[j, i, k])
        if lv > 0:
            wu_hemi[idx] = "L"
            wu_vtx[idx] = lv - 1
            y7[idx] = int(lh_y7[lv - 1])
            y17[idx] = int(lh_y17[lv - 1])
        elif rv > 0:
            wu_hemi[idx] = "R"
            wu_vtx[idx] = rv - 1
            y7[idx] = int(rh_y7[rv - 1])
            y17[idx] = int(rh_y17[rv - 1])
    return wu_hemi, wu_vtx, y7, y17


def build_ahba_cortical_cache() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Extract, QC, re-annotate, and multi-atlas annotate AHBA cortical samples."""
    CACHE.mkdir(parents=True, exist_ok=True)
    samples = pd.read_csv(DATA / "ahba/AHBA_samples_MNI.tsv", sep="\t")
    reann = pd.read_csv(DATA / "ahba/abagen_0.1.3_probe_reannotation.csv.gz")
    reann = reann[reann["gene_symbol"].notna() & (reann["gene_symbol"].astype(str).str.strip() != "")].copy()
    probe_to_gene = dict(zip(reann["probe_name"].astype(str), reann["gene_symbol"].astype(str)))

    # Read ontology from first donor ZIP to filter strictly to neocortex + cingulate + parahippocampal (excluding HiF=4249, Pir=10142)
    with zipfile.ZipFile(DATA / "ahba/H0351.1009.zip") as zf:
        ont = pd.read_csv(zf.open("Ontology.csv"))
        probes_ref = pd.read_csv(zf.open("Probes.csv"))
    path_map = dict(zip(ont["id"].astype(int), ont["structure_id_path"].astype(str)))

    def is_cortex_id(sid: int) -> bool:
        p = path_map.get(int(sid), "")
        return ("/4008/" in p) and ("/4249/" not in p) and ("/10142/" not in p)

    samples["is_cortex_ontology"] = samples["structure_id"].map(is_cortex_id)
    cx = samples[(samples["slab_type"] == "CX") & samples["is_cortex_ontology"]].copy().reset_index(drop=True)
    print(
        f"Filtered AHBA cortical samples: {len(cx)}/{len(samples)} "
        f"(L={(cx.hemisphere_ontology=='L').sum()} across {cx.loc[cx.hemisphere_ontology=='L','donor'].nunique()} donors; "
        f"R={(cx.hemisphere_ontology=='R').sum()} across {cx.loc[cx.hemisphere_ontology=='R','donor'].nunique()} donors)",
        flush=True,
    )

    # Probe mask for valid re-annotated genes
    probe_names = probes_ref["probe_name"].astype(str).to_numpy()
    probe_ids_ref = probes_ref["probe_id"].to_numpy()
    mapped_genes = np.array([probe_to_gene.get(pn, "") for pn in probe_names], dtype=object)
    valid_probe_mask = mapped_genes != ""
    valid_probe_idx = np.flatnonzero(valid_probe_mask)
    valid_genes_per_probe = mapped_genes[valid_probe_idx]
    print(f"Re-annotated probes: {len(valid_probe_idx)}/{len(probe_names)} covering {len(set(valid_genes_per_probe))} unique genes.", flush=True)

    # Load cortical expression & PACall across all 6 donors
    donor_expr_list = []
    donor_pa_list = []
    donor_order = sorted(cx["donor"].unique())
    cx_ordered_parts = []
    for dn in donor_order:
        sub = cx[cx["donor"] == dn].copy()
        cols_0based = sub["sample_index_1based"].to_numpy(int)  # col 0 in CSV is probe_id; sample col is sample_index_1based
        with zipfile.ZipFile(DATA / f"ahba/{dn}.zip") as zf:
            usecols = [0] + cols_0based.tolist()
            expr_df = pd.read_csv(zf.open("MicroarrayExpression.csv"), header=None, usecols=usecols)
            pa_df = pd.read_csv(zf.open("PACall.csv"), header=None, usecols=usecols)
        assert np.array_equal(expr_df.iloc[:, 0].to_numpy(), probe_ids_ref)
        assert np.array_equal(pa_df.iloc[:, 0].to_numpy(), probe_ids_ref)
        # Reorder columns to exact order in sub (pandas usecols sorts column order!)
        col_pos = {c: idx + 1 for idx, c in enumerate(sorted(cols_0based.tolist()))}
        ordered_idx = [col_pos[c] for c in cols_0based]
        e_mat = expr_df.iloc[valid_probe_idx, ordered_idx].to_numpy(dtype=np.float32).T  # (n_samples, n_valid_probes)
        p_mat = pa_df.iloc[valid_probe_idx, ordered_idx].to_numpy(dtype=np.float32).T
        donor_expr_list.append(e_mat)
        donor_pa_list.append(p_mat)
        cx_ordered_parts.append(sub)
        print(f"  Loaded {dn}: {e_mat.shape[0]} cortical samples", flush=True)

    cx = pd.concat(cx_ordered_parts, ignore_index=True)
    all_expr = np.vstack(donor_expr_list)
    all_pa = np.vstack(donor_pa_list)

    # Intensity-based filtering (PACall >= 0.50 across cortical samples)
    pa_rate = all_pa.mean(axis=0)
    keep_pa = pa_rate >= 0.50
    all_expr = all_expr[:, keep_pa]
    kept_genes = valid_genes_per_probe[keep_pa]
    print(f"After PACall >= 0.50: {all_expr.shape[1]} probes covering {len(set(kept_genes))} genes.", flush=True)

    # Select one representative probe per gene by Differential Stability (DS) across donors on shared structure_ids
    # Compute donor x structure mean expression for multi-probe genes efficiently
    gene_to_cols: dict[str, list[int]] = {}
    for col_i, g in enumerate(kept_genes):
        gene_to_cols.setdefault(str(g), []).append(col_i)

    # Precompute donor structure means for DS selection
    struct_by_donor = {}
    for dn in donor_order:
        m = (cx["donor"] == dn).to_numpy()
        sids = cx.loc[m, "structure_id"].to_numpy()
        struct_by_donor[dn] = (m, sids)

    # Build donor-level structure mean frames only on multi-probe indices
    multi_cols = sorted([c for cols in gene_to_cols.values() if len(cols) > 1 for c in cols])
    multi_pos = {c: i for i, c in enumerate(multi_cols)}
    donor_struct_means: dict[str, pd.DataFrame] = {}
    for dn in donor_order:
        m, sids = struct_by_donor[dn]
        df_tmp = pd.DataFrame(all_expr[m][:, multi_cols], index=sids)
        donor_struct_means[dn] = df_tmp.groupby(level=0).mean()

    # Precompute pairwise donor shared structures and rank matrices for ultra-fast DS
    ds_scores = np.zeros(len(multi_cols), dtype=np.float64)
    pair_count = 0
    for i1 in range(len(donor_order)):
        for i2 in range(i1 + 1, len(donor_order)):
            d1, d2 = donor_order[i1], donor_order[i2]
            shared = donor_struct_means[d1].index.intersection(donor_struct_means[d2].index)
            if len(shared) < 10:
                continue
            m1 = donor_struct_means[d1].loc[shared].to_numpy(dtype=np.float64)
            m2 = donor_struct_means[d2].loc[shared].to_numpy(dtype=np.float64)
            ds_scores += fast_rank_corr_cols(m1, m2)
            pair_count += 1
    ds_scores /= max(pair_count, 1)

    selected_genes = sorted(gene_to_cols.keys())
    selected_cols = []
    for g in selected_genes:
        cols = gene_to_cols[g]
        if len(cols) == 1:
            selected_cols.append(cols[0])
        else:
            best_c = max(cols, key=lambda c: ds_scores[multi_pos[c]])
            selected_cols.append(best_c)

    raw_gene_mat = all_expr[:, selected_cols].astype(np.float32)
    # Within-donor scaled robust sigmoid (SRS)
    srs_mat = np.zeros_like(raw_gene_mat, dtype=np.float32)
    for dn in donor_order:
        m = (cx["donor"] == dn).to_numpy()
        srs_mat[m] = scaled_robust_sigmoid(raw_gene_mat[m].astype(np.float64)).astype(np.float32)
    assert np.isfinite(srs_mat).all()
    print(f"Final AHBA cortical gene matrix: {srs_mat.shape} (samples x genes), zero NaNs.", flush=True)

    # Multi-atlas spatial annotation on alleninf_mni (primary) & original mni (sensitivity)
    xyz_ai = cx[["alleninf_mni_x", "alleninf_mni_y", "alleninf_mni_z"]].to_numpy(float)
    xyz_orig = cx[["mni_x", "mni_y", "mni_z"]].to_numpy(float)

    yeo_dir = DATA / "functional_templates/yeo2011/mni152"
    img_y7_s = nib.load(yeo_dir / "Yeo2011_7Networks_MNI152_FreeSurferConformed1mm.nii.gz")
    img_y7_l = nib.load(yeo_dir / "Yeo2011_7Networks_MNI152_FreeSurferConformed1mm_LiberalMask.nii.gz")
    img_y17_s = nib.load(yeo_dir / "Yeo2011_17Networks_MNI152_FreeSurferConformed1mm.nii.gz")
    img_y17_l = nib.load(yeo_dir / "Yeo2011_17Networks_MNI152_FreeSurferConformed1mm_LiberalMask.nii.gz")

    cx["yeo7_strict"] = np.rint(sample_nifti_nn(img_y7_s, xyz_ai)).astype(int)
    cx["yeo7_liberal"] = np.rint(sample_nifti_nn(img_y7_l, xyz_ai)).astype(int)
    cx["yeo17_strict"] = np.rint(sample_nifti_nn(img_y17_s, xyz_ai)).astype(int)
    cx["yeo17_liberal"] = np.rint(sample_nifti_nn(img_y17_l, xyz_ai)).astype(int)
    cx["yeo7_liberal_orig_mni"] = np.rint(sample_nifti_nn(img_y7_l, xyz_orig)).astype(int)

    wu_h, wu_v, y7_fs, y17_fs = map_wu_fsaverage164k(xyz_ai)
    cx["wu_hemi"] = wu_h
    cx["wu_vertex_0based"] = wu_v
    cx["yeo7_fs164k"] = y7_fs
    cx["yeo17_fs164k"] = y17_fs

    # Smith 2009 10 continuous ICA volumes (2 mm MNI)
    smith_img = nib.load(DATA / "smith2009/PNAS_Smith09_rsn10.nii.gz")
    smith_vals = sample_nifti_nn(smith_img, xyz_ai)
    for k in range(10):
        cx[f"smith_ic{k+1}"] = smith_vals[:, k]

    # Juelich 2mm cytoarchitecture (exact same 2mm affine as Smith 2009)
    jul_prob_img = nib.load(DATA / "juelich_histology/Juelich-prob-2mm.nii.gz")
    jul_max_img = nib.load(DATA / "juelich_histology/Juelich-maxprob-thr25-2mm.nii.gz")
    assert np.allclose(smith_img.affine, jul_max_img.affine)
    jul_prob = sample_nifti_nn(jul_prob_img, xyz_ai)
    cx["juelich_maxprob_label"] = np.rint(sample_nifti_nn(jul_max_img, xyz_ai)).astype(int)
    # M1 = channels 46..49 (BA4a/4p L/R); S1 = channels 50..57 (BA1/2/3a/3b L/R)
    cx["juelich_m1_prob"] = np.nanmax(jul_prob[:, 46:50], axis=1)
    cx["juelich_s1_prob"] = np.nanmax(jul_prob[:, 50:58], axis=1)

    jul_max_vol = np.rint(jul_max_img.get_fdata()).astype(int)
    s1_mask = np.isin(jul_max_vol, list(range(51, 59)))
    m1_mask = np.isin(jul_max_vol, list(range(47, 51)))
    any_gm_non_s1 = (jul_max_vol > 0) & ~s1_mask
    pts_s1_m1 = interface_midpoints_2mm(s1_mask, m1_mask, jul_max_img.affine)
    pts_s1_out = interface_midpoints_2mm(s1_mask, any_gm_non_s1, jul_max_img.affine)
    cx["dist_juelich_s1_m1_mm"] = cKDTree(pts_s1_m1).query(xyz_ai)[0]
    cx["dist_juelich_s1_outer_mm"] = cKDTree(pts_s1_out).query(xyz_ai)[0]

    # Save cache
    expr_srs_df = pd.DataFrame(srs_mat, columns=selected_genes)
    expr_raw_df = pd.DataFrame(raw_gene_mat, columns=selected_genes)
    cx.to_csv(CACHE / "ahba_cortical_samples_annotated.csv", index=False)
    expr_srs_df.to_parquet(CACHE / "ahba_cortical_expression_srs.parquet", index=False)
    expr_raw_df.to_parquet(CACHE / "ahba_cortical_expression_raw.parquet", index=False)

    audit = dict(
        n_total_ahba_samples=int(len(samples)),
        n_cortical_samples=int(len(cx)),
        n_cortical_left=int((cx["hemisphere_ontology"] == "L").sum()),
        n_cortical_right=int((cx["hemisphere_ontology"] == "R").sum()),
        n_donors_left=int(cx.loc[cx["hemisphere_ontology"] == "L", "donor"].nunique()),
        n_donors_right=int(cx.loc[cx["hemisphere_ontology"] == "R", "donor"].nunique()),
        n_genes_retained=int(len(selected_genes)),
        n_yeo7_fs164k_labeled=int((cx["yeo7_fs164k"] > 0).sum()),
        n_yeo7_liberal_labeled=int((cx["yeo7_liberal"] > 0).sum()),
        n_yeo7_strict_labeled=int((cx["yeo7_strict"] > 0).sum()),
        wu_test_60_0_10_rh_vertex_1based=9092,
        juelich_smith_affine_identical=True,
    )
    (CACHE / "h1_data_audit_summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return cx, expr_srs_df, expr_raw_df, audit


def run_yeo7_lodo_and_nulls(cx: pd.DataFrame, expr_srs: pd.DataFrame) -> pd.DataFrame:
    """H1a (Yeo 7): LODO Ridge vs Coordinate baseline + 2,000 Fixed vs Refit-per-surrogate spatial nulls."""
    rows = []
    X_all = expr_srs.to_numpy(dtype=np.float64)
    for label_col, scope_name, hemi_filter in [
        ("yeo7_fs164k", "LeftHemi_6donors_fs164k", "L"),
        ("yeo7_fs164k", "Bilateral_fs164k", None),
        ("yeo7_liberal", "LeftHemi_6donors_MNIliberal", "L"),
        ("yeo7_strict", "LeftHemi_6donors_MNIstrict", "L"),
    ]:
        mask = cx[label_col].to_numpy() > 0
        if hemi_filter is not None:
            mask &= (cx["hemisphere_ontology"] == hemi_filter).to_numpy()
        sub = cx.loc[mask].reset_index(drop=True)
        X = X_all[mask]
        donors = sub["donor"].to_numpy()
        xyz = sub[["alleninf_mni_x", "alleninf_mni_y", "alleninf_mni_z"]].to_numpy(float)
        # Fold ML coordinate for bilateral geometric baseline consistency
        xyz_geo = xyz.copy()
        if hemi_filter is None:
            xyz_geo[:, 0] = np.abs(xyz_geo[:, 0])
        centers = np.array(
            np.meshgrid(np.arange(-60, 61, 20), np.arange(-100, 71, 20), np.arange(-50, 71, 20), indexing="ij")
        ).reshape(3, -1).T
        if hemi_filter is None:
            centers = centers[centers[:, 0] >= 0]
        rbf = np.exp(-cdist(xyz_geo, centers, "sqeuclidean") / (2 * 18.0 ** 2))
        G = np.column_stack([xyz_geo / 50.0, rbf])

        H_expr = build_lodo_ridge_operator(X, donors, alpha=500.0)
        H_geo = build_lodo_ridge_operator(G, donors, alpha=5.0)
        H_comb = build_lodo_ridge_operator(np.column_stack([X, G * 10.0]), donors, alpha=500.0)
        dist_mat = cdist(xyz, xyz)

        # Verify exact operator against explicit sklearn Ridge on Default network (label 7)
        y_chk = (sub[label_col].to_numpy() == 7).astype(float)
        pred_op = H_expr @ y_chk
        pred_sk = np.zeros_like(y_chk)
        for d in np.unique(donors):
            te = donors == d
            tr = ~te
            sc = StandardScaler().fit(X[tr])
            pred_sk[te] = Ridge(alpha=500.0).fit(sc.transform(X[tr]), y_chk[tr]).predict(sc.transform(X[te]))
        np.testing.assert_allclose(pred_op, pred_sk, atol=1e-8)

        scope_rows = []
        for net_id in range(1, 8):
            y = (sub[label_col].to_numpy() == net_id).astype(float)
            pred_e = H_expr @ y
            pred_g = H_geo @ y
            pred_c = H_comb @ y

            obs_rho = float(spearmanr(pred_e, y).statistic)
            obs_auc = float(roc_auc_score(y, pred_e))
            geo_auc = float(roc_auc_score(y, pred_g))
            comb_auc = float(roc_auc_score(y, pred_c))
            donor_aucs = [
                float(roc_auc_score(y[donors == d], pred_e[donors == d]))
                for d in np.unique(donors)
                if 0 < y[donors == d].sum() < (donors == d).sum()
            ]
            donor_geo_aucs = [
                float(roc_auc_score(y[donors == d], pred_g[donors == d]))
                for d in np.unique(donors)
                if 0 < y[donors == d].sum() < (donors == d).sum()
            ]

            surr, obs_I, surr_I = generate_moran_surrogates(y, dist_mat, n_draws=2000, seed=20261207 + net_id * 17)
            fixed_rhos = fast_rank_corr_cols(pred_e, surr)
            refit_preds = H_expr @ surr
            refit_rhos = fast_rank_corr_cols(refit_preds, surr)
            refit_aucs = fast_auc_cols(surr, refit_preds)

            p_fixed = float((1 + np.sum(np.abs(fixed_rhos) >= abs(obs_rho) - 1e-12)) / (len(fixed_rhos) + 1))
            p_refit_rho = float((1 + np.sum(np.abs(refit_rhos) >= abs(obs_rho) - 1e-12)) / (len(refit_rhos) + 1))
            p_refit_auc = float((1 + np.sum(refit_aucs >= obs_auc - 1e-12)) / (len(refit_aucs) + 1))

            scope_rows.append(
                dict(
                    scope=scope_name,
                    label_col=label_col,
                    net_id=net_id,
                    network=YEO7_NAMES[net_id],
                    n_samples=int(len(sub)),
                    n_pos=int(y.sum()),
                    n_donors=int(len(np.unique(donors))),
                    obs_moran_I=obs_I,
                    surr_moran_I=surr_I,
                    expr_lodo_rho=obs_rho,
                    expr_lodo_auc=obs_auc,
                    expr_donor_mean_auc=float(np.mean(donor_aucs)),
                    geo_lodo_auc=geo_auc,
                    geo_donor_mean_auc=float(np.mean(donor_geo_aucs)),
                    comb_lodo_auc=comb_auc,
                    delta_auc_comb_minus_geo=comb_auc - geo_auc,
                    fixed_null_rho_p95=float(np.quantile(np.abs(fixed_rhos), 0.95)),
                    p_fixed_two=p_fixed,
                    refit_null_rho_med=float(np.median(refit_rhos)),
                    refit_null_rho_p95=float(np.quantile(refit_rhos, 0.95)),
                    p_refit_rho_two=p_refit_rho,
                    refit_null_auc_med=float(np.median(refit_aucs)),
                    refit_null_auc_p95=float(np.quantile(refit_aucs, 0.95)),
                    p_refit_auc_one=p_refit_auc,
                )
            )
        sdf = pd.DataFrame(scope_rows)
        sdf["q_fixed_two"] = false_discovery_control(sdf["p_fixed_two"])
        sdf["q_refit_rho_two"] = false_discovery_control(sdf["p_refit_rho_two"])
        sdf["q_refit_auc_one"] = false_discovery_control(sdf["p_refit_auc_one"])
        rows.append(sdf)
        print(f"Completed Yeo 7 scope: {scope_name} (n={len(sub)})", flush=True)
    return pd.concat(rows, ignore_index=True)


def run_smith2009_lodo_and_nulls(cx: pd.DataFrame, expr_srs: pd.DataFrame) -> pd.DataFrame:
    """H1a (Smith 2009): 9 cortical continuous ICA maps LODO + 2,000 Fixed vs Refit spatial nulls."""
    comps = pd.read_csv(DATA / "smith2009/components.tsv", sep="\t")
    X_all = expr_srs.to_numpy(dtype=np.float64)
    rows = []
    for scope_name, hemi_filter in [("LeftHemi_6donors_Smith2009", "L"), ("Bilateral_Smith2009", None)]:
        mask = np.isfinite(cx["smith_ic4"].to_numpy())
        if hemi_filter is not None:
            mask &= (cx["hemisphere_ontology"] == hemi_filter).to_numpy()
        sub = cx.loc[mask].reset_index(drop=True)
        X = X_all[mask]
        donors = sub["donor"].to_numpy()
        xyz = sub[["alleninf_mni_x", "alleninf_mni_y", "alleninf_mni_z"]].to_numpy(float)
        xyz_geo = xyz.copy()
        if hemi_filter is None:
            xyz_geo[:, 0] = np.abs(xyz_geo[:, 0])
        centers = np.array(
            np.meshgrid(np.arange(-60, 61, 20), np.arange(-100, 71, 20), np.arange(-50, 71, 20), indexing="ij")
        ).reshape(3, -1).T
        if hemi_filter is None:
            centers = centers[centers[:, 0] >= 0]
        G = np.column_stack([xyz_geo / 50.0, np.exp(-cdist(xyz_geo, centers, "sqeuclidean") / (2 * 18.0 ** 2))])

        H_expr = build_lodo_ridge_operator(X, donors, alpha=500.0)
        H_geo = build_lodo_ridge_operator(G, donors, alpha=5.0)
        dist_mat = cdist(xyz, xyz)

        scope_rows = []
        for _, crow in comps.iterrows():
            ic_num = int(crow["paper_map_1based"])
            if ic_num == 5:  # Cerebellum excluded from cortical evaluation
                continue
            y = sub[f"smith_ic{ic_num}"].to_numpy(float)
            pred_e = H_expr @ y
            pred_g = H_geo @ y
            obs_rho = float(spearmanr(pred_e, y).statistic)
            geo_rho = float(spearmanr(pred_g, y).statistic)
            y_bin = (y > 3.0).astype(float)
            auc_z3 = float(roc_auc_score(y_bin, pred_e)) if 0 < y_bin.sum() < len(y_bin) else np.nan
            geo_auc_z3 = float(roc_auc_score(y_bin, pred_g)) if 0 < y_bin.sum() < len(y_bin) else np.nan

            surr, obs_I, surr_I = generate_moran_surrogates(y, dist_mat, n_draws=2000, seed=20261300 + ic_num * 13)
            fixed_rhos = fast_rank_corr_cols(pred_e, surr)
            refit_preds = H_expr @ surr
            refit_rhos = fast_rank_corr_cols(refit_preds, surr)

            p_fixed = float((1 + np.sum(np.abs(fixed_rhos) >= abs(obs_rho) - 1e-12)) / (len(fixed_rhos) + 1))
            p_refit = float((1 + np.sum(np.abs(refit_rhos) >= abs(obs_rho) - 1e-12)) / (len(refit_rhos) + 1))

            scope_rows.append(
                dict(
                    scope=scope_name,
                    smith_ic=ic_num,
                    network=str(crow["network"]),
                    n_samples=int(len(sub)),
                    n_z_gt3=int(y_bin.sum()),
                    obs_moran_I=obs_I,
                    surr_moran_I=surr_I,
                    expr_lodo_rho=obs_rho,
                    geo_lodo_rho=geo_rho,
                    expr_auc_zgt3=auc_z3,
                    geo_auc_zgt3=geo_auc_z3,
                    fixed_null_rho_p95=float(np.quantile(np.abs(fixed_rhos), 0.95)),
                    p_fixed_two=p_fixed,
                    refit_null_rho_med=float(np.median(refit_rhos)),
                    refit_null_rho_p95=float(np.quantile(refit_rhos, 0.95)),
                    p_refit_two=p_refit,
                )
            )
        sdf = pd.DataFrame(scope_rows)
        sdf["q_fixed_two"] = false_discovery_control(sdf["p_fixed_two"])
        sdf["q_refit_two"] = false_discovery_control(sdf["p_refit_two"])
        rows.append(sdf)
        print(f"Completed Smith 2009 scope: {scope_name} (n={len(sub)})", flush=True)
    return pd.concat(rows, ignore_index=True)


def run_brainspan_independent_transfer(cx: pd.DataFrame, expr_srs: pd.DataFrame) -> pd.DataFrame:
    """H1b: Frozen AHBA ridge weights transferred to independent BrainSpan adult RNA-seq (8 zero-overlap donors, 11 neocortical regions)."""
    bs_samp = pd.read_csv(DATA / "brainspan_rnaseq/adult_18plus_samples.tsv", sep="\t")
    bs_expr = pd.read_csv(DATA / "brainspan_rnaseq/adult_18plus_gene_RPKM.tsv.gz", sep="\t")
    neo_regs = sorted(BRAINSPAN_TO_AHBA_PATTERNS.keys())
    bs_samp = bs_samp[bs_samp["structure_acronym"].isin(neo_regs)].copy()

    # Map AHBA cortical samples to the 11 BrainSpan neocortical regions transparently
    sname = cx["structure_name"].astype(str).str.lower()
    ahba_bs_reg = pd.Series("", index=cx.index)
    for breg, pats in BRAINSPAN_TO_AHBA_PATTERNS.items():
        m = np.zeros(len(cx), dtype=bool)
        for p in pats:
            m |= sname.str.contains(p, regex=False).to_numpy()
        ahba_bs_reg.loc[m & (ahba_bs_reg == "")] = breg

    # Save exact mapping audit
    map_audit = (
        cx.assign(brainspan_region=ahba_bs_reg)
        .query("brainspan_region != ''")
        .groupby("brainspan_region")
        .agg(
            n_ahba_samples=("well_id", "count"),
            n_ahba_donors=("donor", "nunique"),
            yeo7_sommot_frac=("yeo7_fs164k", lambda s: float(np.mean(s[s > 0] == 2)) if (s > 0).any() else np.nan),
            yeo7_default_frac=("yeo7_fs164k", lambda s: float(np.mean(s[s > 0] == 7)) if (s > 0).any() else np.nan),
            smith_ic6_sommot=("smith_ic6", "mean"),
            smith_ic4_dmn=("smith_ic4", "mean"),
        )
        .reset_index()
    )
    map_audit.to_csv(CACHE / "brainspan_11region_ahba_mapping_audit.csv", index=False)

    # Collapse BrainSpan genes (drop duplicate symbols by mean) and compute log2(1 + RPKM) regional means across the 8 independent donors
    bs_expr = bs_expr[bs_expr["gene_symbol"].notna()].copy()
    sample_cols = [f"BS_col_{int(c)}" for c in bs_samp["column_num"]]
    bs_mat = np.log2(1.0 + bs_expr[sample_cols].to_numpy(dtype=np.float64))
    bs_df = pd.DataFrame(bs_mat, index=bs_expr["gene_symbol"].astype(str), columns=bs_samp["structure_acronym"].to_numpy())
    bs_gene_reg = bs_df.groupby(level=0).mean().T.groupby(level=0).mean().loc[neo_regs]  # (11 regions x genes)

    # Shared genes with non-zero variance in BrainSpan 11 regions
    shared_genes = sorted(set(expr_srs.columns) & set(bs_gene_reg.columns))
    bs_sub = bs_gene_reg[shared_genes].to_numpy(dtype=np.float64)
    good_g = (np.nanstd(bs_sub, axis=0) > 1e-6) & (np.nanmean(bs_sub, axis=0) > 0.1)
    shared_genes = [g for g, ok in zip(shared_genes, good_g) if ok]
    bs_sub = bs_gene_reg[shared_genes].to_numpy(dtype=np.float64)
    bs_z = StandardScaler().fit_transform(bs_sub)  # standardized across the 11 independent BrainSpan regions

    # Also compute AHBA 11-region mean expression on the same shared genes for gene-level concordance
    cx_mapped = cx.assign(brainspan_region=ahba_bs_reg)
    valid_m = cx_mapped["brainspan_region"].isin(neo_regs).to_numpy()
    ahba_reg_expr = (
        expr_srs.loc[valid_m, shared_genes]
        .assign(brainspan_region=cx_mapped.loc[valid_m, "brainspan_region"].to_numpy())
        .groupby("brainspan_region")
        .mean()
        .loc[neo_regs]
        .to_numpy(dtype=np.float64)
    )
    ahba_reg_z = StandardScaler().fit_transform(ahba_reg_expr)

    # Train frozen ridge weights on ALL AHBA left-hemisphere cortical samples (6 donors) -> apply directly to BrainSpan 11 regions
    lh_mask = (cx["hemisphere_ontology"] == "L").to_numpy()
    X_ahba_lh = StandardScaler().fit_transform(expr_srs.loc[lh_mask, shared_genes].to_numpy(dtype=np.float64))

    rng = np.random.default_rng(20261207)
    perms = np.array([rng.permutation(len(neo_regs)) for _ in range(10000)])

    rows = []
    # Evaluate Yeo 7 networks & Smith 2009 cortical ICs (especially SomMot & DMN)
    targets = []
    for net_id in range(1, 8):
        y_sample = (cx.loc[lh_mask, "yeo7_fs164k"].to_numpy() == net_id).astype(float)
        # Regional target over the 11 BrainSpan regions from AHBA sample Yeo7 occupancy
        y_reg = np.array([
            float(np.mean(cx_mapped.loc[(cx_mapped["brainspan_region"] == r) & (cx_mapped["yeo7_fs164k"] > 0), "yeo7_fs164k"] == net_id))
            for r in neo_regs
        ])
        targets.append(("Yeo7_fs164k", f"Yeo7_{net_id}_{YEO7_NAMES[net_id]}", y_sample, cx.loc[lh_mask, "yeo7_fs164k"].to_numpy() > 0, y_reg))

    comps = pd.read_csv(DATA / "smith2009/components.tsv", sep="\t")
    for _, crow in comps.iterrows():
        ic_num = int(crow["paper_map_1based"])
        if ic_num == 5:
            continue
        col = f"smith_ic{ic_num}"
        y_sample = cx.loc[lh_mask, col].to_numpy(float)
        y_reg = np.array([float(cx_mapped.loc[cx_mapped["brainspan_region"] == r, col].mean()) for r in neo_regs])
        targets.append(("Smith2009_ICA", f"Smith_IC{ic_num}_{crow['network']}", y_sample, np.isfinite(y_sample), y_reg))

    for family, name, y_s, valid_s, y_reg in targets:
        if np.std(y_reg) < 1e-8:
            continue
        Xtr = X_ahba_lh[valid_s]
        ytr = y_s[valid_s]
        # Dual ridge on shared genes (alpha=500)
        model = Ridge(alpha=500.0).fit(Xtr, ytr)
        pred_bs = model.predict(bs_z)
        obs_rho = float(spearmanr(pred_bs, y_reg).statistic)
        # Exact/Monte-Carlo permutation across 11 regions
        null_rhos = fast_rank_corr_cols(pred_bs, y_reg[perms].T)
        p_perm = float((1 + np.sum(np.abs(null_rhos) >= abs(obs_rho) - 1e-12)) / (len(null_rhos) + 1))

        # Gene-level cross-platform effect vector correlation across all shared genes
        g_ahba = fast_rank_corr_cols(y_reg, ahba_reg_z)
        g_bs = fast_rank_corr_cols(y_reg, bs_z)
        ok_g = np.isfinite(g_ahba) & np.isfinite(g_bs)
        gene_vec_rho = float(spearmanr(g_ahba[ok_g], g_bs[ok_g]).statistic)
        sign_agree = float(np.mean(np.sign(g_ahba[ok_g]) == np.sign(g_bs[ok_g])))

        rows.append(
            dict(
                family=family,
                target=name,
                n_regions=len(neo_regs),
                n_shared_genes=len(shared_genes),
                brainspan_transfer_rho=obs_rho,
                p_perm_two=p_perm,
                gene_effect_vec_rho=gene_vec_rho,
                gene_sign_agreement=sign_agree,
            )
        )
    out = pd.DataFrame(rows)
    for fam in out["family"].unique():
        m = out["family"] == fam
        out.loc[m, "q_perm_two"] = false_discovery_control(out.loc[m, "p_perm_two"])
    return out


def main() -> None:
    cx, expr_srs, _, audit = build_ahba_cortical_cache()
    print("Audit summary:", json.dumps(audit), flush=True)

    yeo_df = run_yeo7_lodo_and_nulls(cx, expr_srs)
    yeo_df.to_csv(OUT / "h1_yeo7_lodo_and_refit_nulls.csv", index=False)

    smith_df = run_smith2009_lodo_and_nulls(cx, expr_srs)
    smith_df.to_csv(OUT / "h1_smith2009_lodo_and_refit_nulls.csv", index=False)

    bs_df = run_brainspan_independent_transfer(cx, expr_srs)
    bs_df.to_csv(OUT / "h1_brainspan_independent_transfer.csv", index=False)

    print("\n=== H1a: Yeo 7 Left-Hemisphere (6 donors, fsaverage164k) ===")
    y_lh = yeo_df[yeo_df["scope"] == "LeftHemi_6donors_fs164k"]
    print(
        y_lh[
            ["network", "n_pos", "expr_lodo_auc", "geo_lodo_auc", "comb_lodo_auc", "delta_auc_comb_minus_geo",
             "q_fixed_two", "refit_null_auc_med", "refit_null_auc_p95", "q_refit_auc_one", "q_refit_rho_two"]
        ].round(4).to_string(index=False)
    )

    print("\n=== H1a: Smith 2009 Left-Hemisphere (6 donors, continuous ICA) ===")
    s_lh = smith_df[smith_df["scope"] == "LeftHemi_6donors_Smith2009"]
    print(
        s_lh[
            ["smith_ic", "network", "expr_lodo_rho", "geo_lodo_rho", "expr_auc_zgt3", "geo_auc_zgt3",
             "q_fixed_two", "refit_null_rho_med", "refit_null_rho_p95", "q_refit_two"]
        ].round(4).to_string(index=False)
    )

    print("\n=== H1b: Frozen AHBA -> Independent BrainSpan Adult 11-Region Transfer ===")
    print(bs_df.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
