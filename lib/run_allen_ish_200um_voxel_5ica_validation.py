#!/usr/bin/env python3
"""
Independent Adult P56 Mouse Allen ISH 200-um 3D Voxel Validation across 5-ICA
=============================================================================
Steps implemented:
  1. Parse pure-coronal Adult P56 mouse (Product 1, plane_of_section_id == 1,
     reference_space_id in {9, 10}, failed == False) section_data_set_ids from
     the cached 123-gene 5-ICA Allen ISH metadata (99 pure-coronal genes).
  2. Multi-threaded download & local caching of 200-um 3D `energy.raw` volumes
     (67 x 41 x 58 float32, Fortran order -> (AP, DV, ML)) via Allen Grid API.
  3. 3D coordinate calibration against CCFv3 100-um downsampled to 200-um
     (66 x 40 x 57), missing-value masking (val < 0 -> NaN), gene/voxel >= 80%
     isocortical coverage QC, and log1p + z-score standardization.
  4. Zero-shot 200-um voxel transfer (MERFISH -> Allen ISH -> Whitesell fMRI):
       - Primary (all QC-passing coronal genes): frozen Ridge weights trained ONLY
         on Zhuang-ABCA primary-3 cortical MERFISH applied zero-shot to every
         independent Allen ISH 200-um cortical voxel.
       - Sensitivity (~40 shared bin200 pure genes): frozen Ridge weights
         trained directly on primary-3 MERFISH 200-um cortical voxels.
     Evaluated via voxel-level ROC-AUC, PR-AUC, MERFISH<->ISH voxel Spearman
     rho, and the upper tail of the 200 refitted surrogate-mask AUCs.
     The 2,000 block-order permutations are retained as an auxiliary analysis.
  5. Independent Allen ISH 200-um 3D boundary sharpness (Global XYZ & Local
     XYZ within +-0.6 mm of Whitesell 5-ICA 3D EDTs), tangential gradient
     enrichment (boundary |d|<=0.3 mm vs non-boundary |d|>0.6 mm), 1D boundary
     decay profiles, and 200 matched spatially autocorrelated surrogate-boundary
     null models refitted on the same regional MERFISH design as the observed model.
  6. Exports traceable CSVs + 600 DPI publication-style validation figure:
     `AllenISH_200um_Voxel_5ICA_Validation.{pdf,svg,tif,png}`.

Run with:
  py -3.12 <ALLEN_DATA_ROOT>/run_allen_ish_200um_voxel_5ica_validation.py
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


import ast
import concurrent.futures
import io
import json
import logging
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd
from PIL import Image
import requests
from scipy import ndimage as ndi
from scipy.stats import rankdata, spearmanr
from skimage.measure import find_contours
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score

import draw_dmn_brain_slices_nature as slice_src
import plot_ica5_hierarchy_and_ish_validation_natneuro as ref_plot

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ish_voxel200")

BASE_DIR = Path(__file__).resolve().parent
P0_DIR = BASE_DIR / "dmn_next_priority_analyses_outputs/P0_publication"
DIR_06 = P0_DIR / "06_animal_resolved_validation"
DIR_15 = P0_DIR / "15_route1_5ica_ish_and_sc_validation"
ISH_META_CACHE = DIR_15 / "allen_ish_5ica_cache"
OUT_DIR = DIR_15 / "allen_ish_200um_voxel_validation"
GRID_CACHE = OUT_DIR / "energy_raw_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GRID_CACHE.mkdir(parents=True, exist_ok=True)

WB_HIER_CSV = BASE_DIR / "whole_brain_neuroscience_questions_v2_outputs/03_boundary_hierarchy_gradients/region_cortical_hierarchy_proxy_table_v2.csv"
REGION_BIN_CSV = BASE_DIR / "mouse_fmri_network_nt_joint_outputs/01_network_inventory/bin200_network_membership_descriptive.csv"
STRUCT_TREE = BASE_DIR / "BRAIN_P_release/data/allen_structure_tree.json"

PRIMARY_ANIMALS = ["Zhuang-ABCA-1", "Zhuang-ABCA-2", "Zhuang-ABCA-3"]
COMPS = [
    ("comp_1", "IC1 (SSp)", 1, "Whitesell_IC_comp_1_fraction", "#2B5C8F"),
    ("comp_2", "IC2 (MO)",  2, "Whitesell_IC_comp_2_fraction", "#C7512C"),
    ("comp_3", "IC3 (VIS)", 3, "Whitesell_IC_comp_3_fraction", "#E39744"),
    ("comp_4", "IC4 (Mix)", 4, "Whitesell_IC_comp_4_fraction", "#9EC4E2"),
    ("comp_0", "IC0 (DMN)", 0, "Whitesell_IC_comp_0_fraction", "#6A7682"),
]

GRID_SHAPE_RAW = (67, 41, 58)   # Allen 200-um grid: (AP, DV, ML) in Fortran order
GRID_SHAPE_CCF = (66, 40, 57)   # CCFv3 100-um downsampled by 2x
MAX_WORKERS = 8
N_BLOCK_PERM = 2000
N_SURR_BOUNDARY = 200
WINDOW_MM = 0.60
SEED = 20261202

CMAP_DIV = LinearSegmentedColormap.from_list(
    "hansen_div", ["#2B5C8F", "#6CA1CC", "#F7F7F7", "#E9A55C", "#C7512C"],
)


# =============================================================================
# STEP 1: Collect Pure-Coronal Adult P56 Mouse Experiment IDs & Download 3D Grids
# =============================================================================
def collect_coronal_experiment_ids() -> Dict[str, List[int]]:
    cor_map: Dict[str, List[int]] = {}
    for p in sorted(ISH_META_CACHE.glob("*_structure_unionizes.csv")):
        gene = p.name.replace("_structure_unionizes.csv", "")
        df = pd.read_csv(p, usecols=["section_data_set_id", "section_data_set"]).drop_duplicates("section_data_set_id")
        for _, r in df.iterrows():
            try:
                meta = ast.literal_eval(str(r["section_data_set"]))
            except Exception:
                continue
            if (
                meta.get("plane_of_section_id") == 1
                and meta.get("reference_space_id") in (9, 10)
                and not meta.get("failed", False)
            ):
                cor_map.setdefault(gene, []).append(int(r["section_data_set_id"]))
    logger.info("Found %d pure-coronal adult P56 mouse genes in metadata cache.", len(cor_map))
    return cor_map


def download_single_grid(gene: str, sid: int, retries: int = 3) -> Tuple[str, int, bool, str]:
    out_npy = GRID_CACHE / f"{gene}_{sid}_energy200.npy"
    if out_npy.exists():
        return gene, sid, True, "cached"
    url = f"http://api.brain-map.org/grid_data/download/{sid}?include=energy"
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200 and len(resp.content) > 1000:
                zf = zipfile.ZipFile(io.BytesIO(resp.content))
                raw = np.frombuffer(zf.read("energy.raw"), dtype="<f4")
                if raw.size != int(np.prod(GRID_SHAPE_RAW)):
                    return gene, sid, False, f"unexpected_size_{raw.size}"
                vol = raw.reshape(GRID_SHAPE_RAW, order="F")[:66, :40, :57].astype(np.float32)
                np.save(out_npy, vol)
                return gene, sid, True, "downloaded"
        except Exception as exc:
            if attempt == retries - 1:
                return gene, sid, False, str(exc)
            time.sleep(1.0 + attempt)
    return gene, sid, False, "failed_after_retries"


def download_all_coronal_grids(cor_map: Dict[str, List[int]]) -> pd.DataFrame:
    tasks = [(g, sid) for g, sids in cor_map.items() for sid in sids]
    logger.info("Downloading/loading %d adult P56 coronal 200-um 3D energy.raw volumes (%d threads)...",
                len(tasks), MAX_WORKERS)
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(download_single_grid, g, sid) for g, sid in tasks]
        for fut in concurrent.futures.as_completed(futs):
            g, sid, ok, status = fut.result()
            rows.append({"gene": g, "section_data_set_id": sid, "ok": ok, "status": status})
    dl_df = pd.DataFrame(rows).sort_values(["gene", "section_data_set_id"]).reset_index(drop=True)
    dl_df.to_csv(OUT_DIR / "allen_ish_200um_download_audit.csv", index=False)
    logger.info("Grid download complete: %d/%d succeeded.", int(dl_df["ok"].sum()), len(dl_df))
    return dl_df


# =============================================================================
# STEP 2: 3D Alignment, Cortical Masking, QC & Standardization
# =============================================================================
def load_ccf_and_whitesell_200um() -> Dict[str, object]:
    ccf_dir = next(p for p in slice_src.DEFAULT_CCF_DIR_CANDIDATES if p.exists())
    mask_dir = next(p for p in slice_src.DEFAULT_MASK_DIR_CANDIDATES if p.exists())
    ann100 = slice_src.read_nrrd_fortran(ccf_dir / "annotation_100.nrrd")
    iso_ids = slice_src.cortex_labels(STRUCT_TREE)
    iso100 = np.isin(ann100, list(iso_ids))

    # Downsample to exact 200-um (66, 40, 57)
    ann200 = ann100[::2, ::2, ::2]
    iso200 = iso100[::2, ::2, ::2]
    dorsal_iso_200 = iso200.any(axis=1)

    masks_100, masks_200, sdfs_200, dorsal_masks_100 = {}, {}, {}, {}
    for cid, _, cidx, _, _ in COMPS:
        m100 = slice_src.read_nrrd_fortran(slice_src.locate_comp_nrrd(mask_dir, cidx)) > 0
        sdf100 = slice_src.compute_sdf(m100)  # in mm (negative inside, positive outside)
        masks_100[cid] = m100
        masks_200[cid] = m100[::2, ::2, ::2]
        sdfs_200[cid] = sdf100[::2, ::2, ::2]
        dorsal_masks_100[cid] = (m100 & iso100).any(axis=1).astype(np.float64)

    return {
        "ann100": ann100, "iso100": iso100,
        "ann200": ann200, "iso200": iso200,
        "dorsal_iso_200": dorsal_iso_200,
        "masks_100": masks_100, "masks_200": masks_200, "sdfs_200": sdfs_200,
        "dorsal_masks_100": dorsal_masks_100,
    }


def build_ish_200um_cortical_matrix(
    dl_df: pd.DataFrame,
    iso200: np.ndarray,
    min_gene_cov: float = 0.80,
    min_voxel_cov: float = 0.80,
) -> Tuple[np.ndarray, List[str], np.ndarray, pd.DataFrame]:
    """Build (n_valid_cortical_voxels, n_qc_genes) log1p+z matrix + 3D voxel indices."""
    iso_coords = np.argwhere(iso200)  # (N_iso, 3) -> (ap, dv, ml)
    n_iso = len(iso_coords)
    ap_i, dv_i, ml_i = iso_coords[:, 0], iso_coords[:, 1], iso_coords[:, 2]

    ok_df = dl_df[dl_df["ok"]].copy()
    gene_vecs: Dict[str, np.ndarray] = {}
    qc_rows = []
    for gene, grp in ok_df.groupby("gene"):
        vols = []
        for sid in grp["section_data_set_id"].tolist():
            arr = np.load(GRID_CACHE / f"{gene}_{sid}_energy200.npy")
            v = arr[ap_i, dv_i, ml_i].astype(np.float64)
            v[v < 0.0] = np.nan
            vols.append(v)
        # Equal-weight mean across coronal replicates per gene
        with np.errstate(invalid="ignore"):
            vec = np.nanmean(np.vstack(vols), axis=0) if len(vols) > 1 else vols[0]
        cov = float(np.isfinite(vec).mean())
        sd = float(np.nanstd(vec)) if cov > 0 else 0.0
        # Midline symmetry sanity check on full 3D grid (first replicate)
        arr0 = np.load(GRID_CACHE / f"{gene}_{int(grp['section_data_set_id'].iloc[0])}_energy200.npy")
        L_half = np.where(arr0[:, :, :28] >= 0, arr0[:, :, :28], np.nan)
        R_half = np.where(arr0[:, :, 56:28:-1] >= 0, arr0[:, :, 56:28:-1], np.nan)
        both = np.isfinite(L_half) & np.isfinite(R_half)
        sym_r = float(np.corrcoef(L_half[both], R_half[both])[0, 1]) if both.sum() > 100 else np.nan

        passed = (cov >= min_gene_cov) and np.isfinite(sd) and (sd > 1e-6)
        qc_rows.append({
            "gene": gene, "n_coronal_exps": len(vols),
            "iso_voxel_coverage": cov, "iso_sd": sd,
            "hemisphere_sym_r": sym_r, "passed_qc": passed,
        })
        if passed:
            gene_vecs[gene] = np.log1p(np.maximum(vec, 0.0))

    qc_df = pd.DataFrame(qc_rows).sort_values("gene").reset_index(drop=True)
    qc_df.to_csv(OUT_DIR / "allen_ish_200um_gene_qc_audit.csv", index=False)

    qc_genes = sorted(gene_vecs.keys())
    mat_raw = np.column_stack([gene_vecs[g] for g in qc_genes])  # (N_iso, G)
    vox_keep = np.isfinite(mat_raw).mean(axis=1) >= min_voxel_cov
    mat_sub = mat_raw[vox_keep]
    coords_kept = iso_coords[vox_keep]

    # Column-wise z-score across kept cortical voxels, impute residual NaN to 0
    mu = np.nanmean(mat_sub, axis=0)
    sd = np.where(np.nanstd(mat_sub, axis=0) < 1e-8, 1.0, np.nanstd(mat_sub, axis=0))
    mat_z = np.nan_to_num((mat_sub - mu) / sd, nan=0.0)

    logger.info(
        "Allen ISH 200-um cortical matrix ready: %d/%d QC genes x %d/%d cortical voxels (median hem-sym r = %.3f).",
        len(qc_genes), len(qc_df), len(coords_kept), n_iso, float(qc_df.loc[qc_df["passed_qc"], "hemisphere_sym_r"].median()),
    )
    return mat_z, qc_genes, coords_kept, qc_df


# =============================================================================
# STEP 3–5: Zero-Shot Voxel Transfer, Block Permutations, Boundaries & 200 Nulls
# =============================================================================
def block_perm_spearman_or_auc(
    score: np.ndarray,
    target: np.ndarray,
    block_ids: np.ndarray,
    metric: str = "auc",
    n_perm: int = N_BLOCK_PERM,
    seed: int = SEED,
) -> Tuple[float, float]:
    if metric == "auc":
        obs = float(roc_auc_score(target, score))
    else:
        obs = float(spearmanr(score, target).statistic)
        rx = rankdata(score).astype(np.float64)
        rx -= rx.mean()
        rx /= max(np.linalg.norm(rx), 1e-12)
        ry = rankdata(target).astype(np.float64)
        ry -= ry.mean()
        ry /= max(np.linalg.norm(ry), 1e-12)

    uniq_b, inv_b = np.unique(block_ids, return_inverse=True)
    groups = [np.where(inv_b == i)[0] for i in range(len(uniq_b))]
    order = np.concatenate(groups)
    score_ord = score[order]
    if metric == "auc":
        assert abs(float(roc_auc_score(target[order], score_ord)) - obs) < 1e-10
    else:
        rx_ord = rx[order]
        assert abs(float(np.dot(rx_ord, ry[order])) - obs) < 1e-10
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm_g = rng.permutation(len(groups))
        idx = np.concatenate([groups[g] for g in perm_g])
        if metric == "auc":
            val = float(roc_auc_score(target[idx], score_ord))
            if val >= obs - 1e-12:
                ge += 1
        else:
            val = float(np.dot(rx_ord, ry[idx]))
            if abs(val) >= abs(obs) - 1e-12:
                ge += 1
    return obs, float((ge + 1) / (n_perm + 1))


def fit_boundary_slope_ols(
    score_z: np.ndarray,
    sdf_mm: np.ndarray,
    xyz_mm: np.ndarray,
    ann_ids: np.ndarray,
    window_mm: float = WINDOW_MM,
    local_region_fe: bool = True,
) -> float:
    """Compute standardized boundary slope (SD/mm) controlling for 3D coords (+ optional region FE & local XYZ)."""
    m = np.isfinite(score_z) & np.isfinite(sdf_mm) & (np.abs(sdf_mm) <= window_mm)
    if m.sum() < 40:
        return np.nan
    y = score_z[m]
    d = sdf_mm[m]
    xyz = xyz_mm[m]
    xyz = (xyz - xyz.mean(axis=0)) / np.maximum(xyz.std(axis=0), 1e-8)

    if not local_region_fe:
        X = np.column_stack([np.ones(len(y)), d, xyz])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return float(beta[1])

    # Demean within each anatomical region (fixed effect) + include region-specific linear XYZ slopes
    regs = ann_ids[m]
    uniq_r, counts = np.unique(regs, return_counts=True)
    keep_r = set(uniq_r[counts >= 10])
    km = np.isin(regs, list(keep_r))
    if km.sum() < 40:
        return np.nan
    y, d, xyz, regs = y[km], d[km], xyz[km], regs[km]
    # Residualize y and d within each region against [1, x, y, z]
    y_res = np.zeros_like(y)
    d_res = np.zeros_like(d)
    for r_id in np.unique(regs):
        rm = regs == r_id
        Xr = np.column_stack([np.ones(rm.sum()), xyz[rm]])
        by, *_ = np.linalg.lstsq(Xr, y[rm], rcond=None)
        bd, *_ = np.linalg.lstsq(Xr, d[rm], rcond=None)
        y_res[rm] = y[rm] - Xr @ by
        d_res[rm] = d[rm] - Xr @ bd
    denom = float(np.dot(d_res, d_res))
    if denom < 1e-8:
        return np.nan
    return float(np.dot(d_res, y_res) / denom)


def generate_volume_matched_surrogate_100um(
    iso200: np.ndarray,
    iso100: np.ndarray,
    target_n_voxels: int,
    rng: np.random.Generator,
    sigma_vox: float = 3.5,
) -> np.ndarray:
    """Match cortical volume on the 200-µm evaluation lattice and retain native-grid boundaries."""
    noise = rng.standard_normal(iso200.shape)
    field = ndi.gaussian_filter(noise, sigma=sigma_vox)
    vals = field[iso200]
    thr = float(np.partition(vals, max(0, len(vals) - target_n_voxels))[max(0, len(vals) - target_n_voxels)])
    # Grid origins coincide: native index 2*i maps to index i of the 200-µm field.
    field100 = ndi.affine_transform(
        field, np.eye(3) * 0.5, output_shape=iso100.shape, order=1, mode="nearest", prefilter=False
    )
    return (field100 >= thr) & iso100


def region_fraction_targets(mask100, bin_indices100, region_codes, region_counts):
    """Equal-bin membership fractions in the original MERFISH regional training order."""
    positive_counts = np.bincount(
        region_codes, weights=mask100[bin_indices100], minlength=len(region_counts)
    )
    return positive_counts / region_counts


def regional_ridge_ish_score(X_m_reg, regional_target, X_ish, alpha):
    """Fit in MERFISH regions, transfer the frozen weights, and standardize across ISH voxels."""
    weights = Ridge(alpha=alpha).fit(X_m_reg, regional_target - regional_target.mean()).coef_
    prediction = X_ish @ weights
    return (prediction - prediction.mean()) / max(prediction.std(), 1e-8)


def main() -> None:
    # Step 1: Collect & download pure-coronal 200-um 3D energy.raw grids
    cor_map = collect_coronal_experiment_ids()
    dl_df = download_all_coronal_grids(cor_map)

    # Step 2: Load CCFv3 + Whitesell 200-um masks & build QC-passing Allen ISH cortical voxel matrix
    ccf = load_ccf_and_whitesell_200um()
    iso200 = ccf["iso200"]
    ann200 = ccf["ann200"]
    dorsal_iso_200 = ccf["dorsal_iso_200"]
    X_ish, qc_genes, vox_coords, _ = build_ish_200um_cortical_matrix(dl_df, iso200)

    ap_i, dv_i, ml_i = vox_coords[:, 0], vox_coords[:, 1], vox_coords[:, 2]
    xyz_mm = vox_coords.astype(np.float64) * 0.20
    ann_vox = ann200[ap_i, dv_i, ml_i]
    # 1-mm 3D spatial block IDs for permutation testing (5 x 5 x 5 voxels)
    block1mm = (ap_i // 5) * 10000 + (dv_i // 5) * 100 + (ml_i // 5)

    # Load primary-3 MERFISH cortical region expression for the QC-passing genes.
    reg_dfs = [pd.read_parquet(DIR_06 / f"02_pseudobulk/{a}_region.parquet").set_index("region") for a in PRIMARY_ANIMALS]
    merf_reg = pd.concat([d[qc_genes] for d in reg_dfs], axis=0).groupby(level=0).mean()
    hier = pd.read_csv(WB_HIER_CSV).set_index("region")
    # Load isocortex acronyms
    tree = json.loads(STRUCT_TREE.read_text(encoding="utf-8"))
    nodes = tree["msg"] if isinstance(tree, dict) and "msg" in tree else tree
    iso_acrs = set()

    def _walk(n: dict, in_iso: bool = False) -> None:
        a = n.get("acronym", "")
        now = in_iso or (a == "Isocortex")
        if now and a:
            iso_acrs.add(a)
        for ch in n.get("children", []) or []:
            _walk(ch, now)

    for rt in (nodes if isinstance(nodes, list) else [nodes]):
        _walk(rt, False)

    shared_iso_regs = sorted([r for r in (set(merf_reg.index) & set(hier.index) & iso_acrs) if np.isfinite(hier.loc[r, "Whitesell_IC_comp_0_fraction"])])
    X_m_reg_raw = merf_reg.loc[shared_iso_regs, qc_genes].to_numpy(dtype=np.float64)
    X_m_reg = np.nan_to_num((X_m_reg_raw - np.nanmean(X_m_reg_raw, axis=0)) / np.where(np.nanstd(X_m_reg_raw, axis=0) < 1e-8, 1.0, np.nanstd(X_m_reg_raw, axis=0)), nan=0.0)

    # Reuse the MERFISH bins, region assignments, equal-bin denominator, and
    # 100-µm coordinate rounding that produced the published Whitesell fractions.
    reg_bins = pd.read_csv(REGION_BIN_CSV, usecols=["region", "x_mm", "y_mm", "z_mm"])
    reg_bins = reg_bins.loc[reg_bins["region"].isin(shared_iso_regs)]
    region_codes = pd.Index(shared_iso_regs).get_indexer(reg_bins["region"])
    region_counts = np.bincount(region_codes, minlength=len(shared_iso_regs))
    np.testing.assert_array_equal(region_counts, hier.loc[shared_iso_regs, "n_bins_from_bin_table"])
    bin_coords100 = np.rint(reg_bins[["x_mm", "y_mm", "z_mm"]].to_numpy() / 0.1).astype(int)
    bin_indices100 = tuple(np.clip(bin_coords100, 0, np.array(ccf["iso100"].shape) - 1).T)
    alpha_r = max(50.0, 2.5 * len(qc_genes))

    # MERFISH LOAO scores were z-scored within animal, mirrored across ML,
    # smoothed in 3D (sigma 0.22 mm), then averaged along DV by the source workflow.
    merf_vox_npz = DIR_15 / "voxel200_parcellation_free/voxel200_dorsal_maps.npz"
    with np.load(merf_vox_npz) as maps:
        if not np.array_equal(maps["dorsal_iso_200"], dorsal_iso_200):
            raise ValueError("MERFISH and Allen ISH dorsal cortex grids do not match.")
        merf_dorsal = {cid: maps[f"field_{cid}"] for cid, *_ in COMPS}

    # Sensitivity: direct 200-um MERFISH bin-trained weights on shared bin200 genes
    b_dfs = [pd.read_parquet(DIR_06 / f"02_pseudobulk/{a}_bin200_selected_genes.parquet") for a in PRIMARY_ANIMALS]
    b_all = pd.concat(b_dfs, axis=0, ignore_index=True)
    shared_bin_genes = sorted([g for g in qc_genes if g in b_all.columns])
    bin_gene_idx = [qc_genes.index(g) for g in shared_bin_genes]
    logger.info("Training domains: %d cortical regions (%d QC genes) | bin200 sensitivity: %d shared pure genes.",
                len(shared_iso_regs), len(qc_genes), len(shared_bin_genes))

    # Pre-filter MERFISH bin200 voxels inside isocortex
    b_ap = np.clip(np.round(b_all["x_mm"].to_numpy(float) / 0.20).astype(int), 0, 65)
    b_dv = np.clip(np.round(b_all["y_mm"].to_numpy(float) / 0.20).astype(int), 0, 39)
    b_ml = np.clip(np.round(b_all["z_mm"].to_numpy(float) / 0.20).astype(int), 0, 56)
    b_in_iso = iso200[b_ap, b_dv, b_ml]
    b_iso = b_all.loc[b_in_iso].reset_index(drop=True)
    b_ap, b_dv, b_ml = b_ap[b_in_iso], b_dv[b_in_iso], b_ml[b_in_iso]
    X_m_bin_raw = b_iso[shared_bin_genes].to_numpy(dtype=np.float64)
    X_m_bin = np.nan_to_num((X_m_bin_raw - np.nanmean(X_m_bin_raw, axis=0)) / np.where(np.nanstd(X_m_bin_raw, axis=0) < 1e-8, 1.0, np.nanstd(X_m_bin_raw, axis=0)), nan=0.0)

    summary_rows = []
    curve_rows = []
    null_rows = []
    ish_dorsal_fields: Dict[str, np.ndarray] = {}

    rng_null = np.random.default_rng(SEED)

    for idx_c, (cid, clab, cidx, ccol, ccol_hex) in enumerate(COMPS):
        # Primary frozen Ridge weights trained ONLY on primary-3 MERFISH (zero ISH refitting)
        y_m_reg = region_fraction_targets(ccf["masks_100"][cid], bin_indices100, region_codes, region_counts)
        np.testing.assert_allclose(y_m_reg, hier.loc[shared_iso_regs, ccol], atol=1e-12, rtol=0)
        ish_pred_z = regional_ridge_ish_score(X_m_reg, y_m_reg, X_ish, alpha_r)

        # Sensitivity frozen Ridge weights trained directly on MERFISH 200-um voxels (shared_bin_genes)
        y_m_bin = ccf["masks_200"][cid][b_ap, b_dv, b_ml].astype(float)
        w_bin = Ridge(alpha=500.0).fit(X_m_bin, y_m_bin - y_m_bin.mean()).coef_
        ish_pred_bin = X_ish[:, bin_gene_idx] @ w_bin
        ish_pred_bin_z = (ish_pred_bin - ish_pred_bin.mean()) / max(ish_pred_bin.std(), 1e-8)

        # Ground-truth Whitesell 200-um binary mask & 3D EDT on kept cortical voxels
        y_vox = ccf["masks_200"][cid][ap_i, dv_i, ml_i].astype(int)
        sdf_vox = ccf["sdfs_200"][cid][ap_i, dv_i, ml_i].astype(np.float64)

        auc_obs, p_auc_blk = block_perm_spearman_or_auc(ish_pred_z, y_vox, block1mm, metric="auc", n_perm=N_BLOCK_PERM, seed=SEED + idx_c * 17)
        pr_obs = float(average_precision_score(y_vox, ish_pred_z))
        auc_bin_sens = float(roc_auc_score(y_vox, ish_pred_bin_z))

        # Reconstruct 3D (66, 40, 57) Allen ISH prediction volume & dorsal projection
        vol_ish = np.full(GRID_SHAPE_CCF, np.nan, dtype=np.float64)
        vol_ish[ap_i, dv_i, ml_i] = ish_pred_z
        n_depth = np.isfinite(vol_ish).sum(axis=1)
        d2_ish = np.divide(np.nansum(vol_ish, axis=1), n_depth,
                           out=np.full(n_depth.shape, np.nan), where=n_depth > 0)
        ish_dorsal_fields[cid] = d2_ish

        # Direct dorsal 200-um voxel-to-voxel correlation with MERFISH 200-um LOAO dorsal field
        merf_ish_dorsal_rho = np.nan
        mf = merf_dorsal[cid]
        both_d = np.isfinite(mf) & np.isfinite(d2_ish) & dorsal_iso_200
        if both_d.sum() > 50:
            merf_ish_dorsal_rho = float(spearmanr(mf[both_d], d2_ish[both_d]).statistic)

        # Pure cortical-surface tangential gradient ||grad_tang s||
        g_ap = np.full_like(d2_ish, np.nan)
        g_ml = np.full_like(d2_ish, np.nan)
        g_ap[1:-1, :] = (d2_ish[2:, :] - d2_ish[:-2, :]) / 0.40
        g_ml[:, 1:-1] = (d2_ish[:, 2:] - d2_ish[:, :-2]) / 0.40
        d2_grad = np.where(np.isfinite(g_ap) & np.isfinite(g_ml) & dorsal_iso_200, np.sqrt(g_ap ** 2 + g_ml ** 2), np.nan)

        g_at_vox = d2_grad[ap_i, ml_i]
        m_bnd = np.isfinite(g_at_vox) & (np.abs(sdf_vox) <= 0.30)
        m_far = np.isfinite(g_at_vox) & (np.abs(sdf_vox) > 0.60)
        grad_ratio = float(np.nanmean(g_at_vox[m_bnd]) / max(np.nanmean(g_at_vox[m_far]), 1e-8))

        # 3D boundary slopes on independent Allen ISH 200-um voxels
        slope_glob = fit_boundary_slope_ols(ish_pred_z, sdf_vox, xyz_mm, ann_vox, WINDOW_MM, local_region_fe=False)
        slope_loc = fit_boundary_slope_ols(ish_pred_z, sdf_vox, xyz_mm, ann_vox, WINDOW_MM, local_region_fe=True)

        # 200 volume-matched smooth spatial-null surrogate boundaries (retraining frozen MERFISH weights per surrogate)
        n_pos_iso = int((ccf["masks_200"][cid] & iso200).sum())
        null_slopes_loc = []
        auc_exceedances = 0
        for ni in range(N_SURR_BOUNDARY):
            smask100 = generate_volume_matched_surrogate_100um(iso200, ccf["iso100"], n_pos_iso, rng_null)
            smask = smask100[::2, ::2, ::2]
            if smask.sum() != n_pos_iso:
                raise ValueError(f"{cid} draw {ni}: surrogate cortical voxel count differs from observed")
            y_s_reg = region_fraction_targets(smask100, bin_indices100, region_codes, region_counts)
            spred_z = regional_ridge_ish_score(X_m_reg, y_s_reg, X_ish, alpha_r)
            # Observed and surrogate boundaries both use native 100-µm signed EDTs
            # sampled on the identical set of QC-passing 200-µm ISH cortical voxels.
            ssdf = slice_src.compute_sdf(smask100)[::2, ::2, ::2]
            y_s_vox = smask[ap_i, dv_i, ml_i].astype(int)
            ssdf_vox = ssdf[ap_i, dv_i, ml_i]
            n_auc = float(roc_auc_score(y_s_vox, spred_z)) if len(np.unique(y_s_vox)) == 2 else np.nan
            n_slp = fit_boundary_slope_ols(spred_z, ssdf_vox, xyz_mm, ann_vox, WINDOW_MM, local_region_fe=True)
            if not (np.isfinite(n_slp) and np.isfinite(n_auc)):
                raise ValueError(f"{cid} draw {ni}: undefined matched-null statistic")
            auc_exceedances += int(n_auc >= auc_obs)
            null_slopes_loc.append(n_slp)
            null_rows.append({"component": cid, "null_id": ni, "null_auc": n_auc, "null_slope_local": n_slp,
                              "n_qc_genes": len(qc_genes), "n_training_regions": len(shared_iso_regs),
                              "ridge_alpha": alpha_r, "n_mask_cortical_voxels": n_pos_iso})

        n_slp_arr = np.asarray(null_slopes_loc)
        p_auc_matched = (1 + auc_exceedances) / (1 + len(n_slp_arr))
        p_slope_two = float((1 + np.sum(np.abs(n_slp_arr) >= abs(slope_loc))) / (len(n_slp_arr) + 1)) if len(n_slp_arr) else np.nan
        p_slope_one = float((1 + np.sum(n_slp_arr <= slope_loc)) / (len(n_slp_arr) + 1)) if len(n_slp_arr) else np.nan

        # 1D continuous boundary-distance decay curve ([-1.0, +1.0] mm, 0.1 mm bins)
        edges = np.linspace(-1.0, 1.0, 21)
        ctrs = 0.5 * (edges[:-1] + edges[1:])
        for e0, e1, cc in zip(edges[:-1], edges[1:], ctrs):
            mb = (sdf_vox >= e0) & (sdf_vox < e1)
            if mb.sum() >= 10:
                vals_b = ish_pred_z[mb]
                curve_rows.append({
                    "component": cid, "network_label": clab, "dist_mm": float(cc),
                    "mean_ish_z": float(np.mean(vals_b)),
                    "sem_ish_z": float(np.std(vals_b, ddof=1) / np.sqrt(len(vals_b))),
                    "n_voxels": int(mb.sum()),
                })

        summary_rows.append({
            "component": cid, "network_label": clab,
            "n_qc_genes": len(qc_genes), "n_cortical_voxels": len(vox_coords),
            "n_training_regions": len(shared_iso_regs), "n_training_region_bins": int(region_counts.sum()),
            "region_ridge_alpha": alpha_r, "n_bin200_genes": len(shared_bin_genes),
            "n_matched_nulls": len(n_slp_arr), "matched_null_sharpness_p95": float(np.quantile(-n_slp_arr, 0.95)),
            "zeroshot_voxel_roc_auc": auc_obs,
            "zeroshot_voxel_pr_auc": pr_obs,
            "p_auc_block1mm": p_auc_blk,
            "n_null_auc_ge_observed": auc_exceedances,
            "p_auc_200null_one": p_auc_matched,
            "bin200_voxel_roc_auc": auc_bin_sens,
            "bin200_40gene_voxel_roc_auc": auc_bin_sens,  # legacy column for existing consumers
            "merfish_ish_dorsal_voxel_rho": merf_ish_dorsal_rho,
            "ish_boundary_slope_global": slope_glob,
            "ish_boundary_slope_local": slope_loc,
            "p_slope_local_200null_two": p_slope_two,
            "p_slope_local_200null_one": p_slope_one,
            "tang_grad_boundary_ratio": grad_ratio,
        })
        logger.info(
            "[ISH-Voxel200 %s] ROC-AUC=%.3f (P_matched=%.4f; bin%d=%.3f) | MERF<->ISH dorsal rho=%.3f | Local slope=%.3f (P_null2=%.3f) | Tang grad ratio=%.2fx",
            clab, auc_obs, p_auc_matched, len(shared_bin_genes), auc_bin_sens, merf_ish_dorsal_rho, slope_loc, p_slope_two, grad_ratio,
        )

    sum_df = pd.DataFrame(summary_rows)
    curve_df = pd.DataFrame(curve_rows)
    null_df = pd.DataFrame(null_rows)
    sum_df.to_csv(OUT_DIR / "allen_ish_200um_voxel_5ica_summary.csv", index=False)
    curve_df.to_csv(OUT_DIR / "allen_ish_200um_voxel_boundary_curves.csv", index=False)
    null_df.to_csv(OUT_DIR / "allen_ish_200um_voxel_200null_draws.csv", index=False)

    # =========================================================================
    # STEP 6: Render 600 DPI Publication Validation Figure
    # =========================================================================
    ref_plot.set_natneuro_rcparams()
    fig = plt.figure(figsize=(183 / 25.4, 174 / 25.4), facecolor="white")
    outer = gridspec.GridSpec(
        3, 1, height_ratios=[1.36, 0.88, 0.90], hspace=0.34,
        left=0.068, right=0.975, top=0.960, bottom=0.058,
    )

    # Panels a and b show depth means of standardized scores on the same CCF grid.
    top_gs = gridspec.GridSpecFromSubplotSpec(
        2, 6, subplot_spec=outer[0],
        width_ratios=[1, 1, 1, 1, 1, 0.22], wspace=0.08, hspace=0.14,
    )
    shell_hi = ccf["iso100"].any(axis=1)
    ys_s, xs_s = np.where(shell_hi)
    r0, r1 = max(0, int(ys_s.min()) - 4), min(shell_hi.shape[0], int(ys_s.max()) + 5)
    c0, c1 = max(0, int(xs_s.min()) - 4), min(shell_hi.shape[1], int(xs_s.max()) + 5)
    shell_crop = shell_hi[r0:r1, c0:c1]
    field_norm = Normalize(vmin=-1.8, vmax=1.8, clip=True)

    def _draw_dorsal(ax: plt.Axes, g2d: np.ndarray, cid_k: str) -> None:
        vm = np.isfinite(g2d) & dorsal_iso_200
        n2 = ndi.zoom(np.where(vm, g2d, 0.0), 2, order=1)
        d2 = ndi.zoom(vm.astype(np.float64), 2, order=1)
        hi = np.where((d2 > 0.35) & shell_hi, n2 / np.maximum(d2, 1e-6), np.nan)[r0:r1, c0:c1]
        bg = np.ones((shell_crop.shape[0], shell_crop.shape[1], 3), dtype=np.float64)
        bg[shell_crop] = [0.90, 0.90, 0.91]
        rgba = CMAP_DIV(field_norm(hi))
        vis = np.isfinite(hi)
        rgb = bg.copy()
        rgb[vis] = rgba[vis, :3]
        ax.imshow(rgb, origin="upper", interpolation="bilinear")
        for path in find_contours(shell_crop.astype(float), 0.5):
            ax.plot(path[:, 1], path[:, 0], color="#6E7680", lw=0.55, zorder=3)
        cm = (ccf["dorsal_masks_100"][cid_k][r0:r1, c0:c1] > 0.15) & shell_crop
        cs = ndi.gaussian_filter(cm.astype(np.float64), sigma=1.1)
        for path in find_contours(cs, 0.45):
            ax.plot(path[:, 1], path[:, 0], color="#15191F", lw=1.05, ls=(0, (2.6, 1.5)), dash_capstyle="round", zorder=4)
        ax.set_aspect("equal")
        ax.axis("off")

    for j, (cid, clab, _, _, chex) in enumerate(COMPS):
        ax1 = fig.add_subplot(top_gs[0, j])
        _draw_dorsal(ax1, merf_dorsal[cid], cid)
        ax1.text(0.5, 1.04, clab, transform=ax1.transAxes, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=chex)
        if j == 0:
            ax1.text(-0.22, 1.06, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold", color="#222222")
            ax1.text(-0.06, 0.50, "MERFISH\n200 μm · LOAO", transform=ax1.transAxes, ha="right", va="center", fontsize=5.8, color="#222222", rotation=90)

        ax2 = fig.add_subplot(top_gs[1, j])
        _draw_dorsal(ax2, ish_dorsal_fields[cid], cid)
        if j == 0:
            ax2.text(-0.22, 1.04, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold", color="#222222")
            ax2.text(-0.06, 0.50, "Allen ISH\n200 μm · zero-shot", transform=ax2.transAxes, ha="right", va="center", fontsize=5.8, color="#222222", rotation=90)

    cax = fig.add_subplot(top_gs[:, 5])
    cax.axis("off")
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=field_norm, cmap=CMAP_DIV),
                      cax=cax.inset_axes([0.08, 0.19, 0.36, 0.62]), extend="both")
    cb.set_ticks([field_norm.vmin, 0, field_norm.vmax])
    cb.ax.tick_params(labelsize=5.2, length=1.8)
    cb.set_label("Depth-mean score (z)", fontsize=5.8)
    cb.outline.set_linewidth(0.5)

    # Row 3 (Panel c): 1D Continuous Boundary Decay Profiles across all 5 Networks on Independent Allen ISH Voxels
    ax_c = fig.add_subplot(outer[1])
    ax_c.text(-0.08, 1.06, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold", color="#222222")
    ax_c.axvline(0.0, color="#222222", linestyle="--", linewidth=0.8, zorder=1)
    ax_c.axhline(0.0, color="#DCDCDC", linestyle=":", linewidth=0.65, zorder=0)
    lstyles = ["-", "-", "--", ":", "-."]
    for (cid, clab, _, _, chex), ls_i in zip(COMPS, lstyles):
        sc_df = curve_df[curve_df["component"] == cid].sort_values("dist_mm")
        xd = sc_df["dist_mm"].to_numpy()
        ym = sc_df["mean_ish_z"].to_numpy()
        ys = sc_df["sem_ish_z"].to_numpy()
        ax_c.fill_between(xd, ym - ys, ym + ys, color=chex, alpha=0.14, edgecolor="none", zorder=2)
        ax_c.plot(xd, ym, color=chex, linestyle=ls_i, linewidth=1.45, label=clab, zorder=3)
    ax_c.set_xlim(-1.0, 1.0)
    ax_c.set_xlabel("3D signed distance to Whitesell fMRI boundary (mm)", fontsize=6.2)
    ax_c.set_ylabel("Independent Allen ISH 200-μm score (z)", fontsize=6.0)
    ref_plot.clean_axes(ax_c)
    ax_c.legend(loc="upper right", ncol=5, frameon=False, fontsize=5.3, handlelength=1.4, columnspacing=0.9)

    # Row 4 (Panels d, e, f): Voxel Zero-Shot ROC-AUC, MERFISH<->ISH Voxel Rho, and Local Boundary Sharpness vs 200 Nulls
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], width_ratios=[1.08, 1.04, 1.08], wspace=0.40)
    ica_ord = [c[0] for c in COMPS]
    ica_short = ["IC1", "IC2", "IC3", "IC4", "IC0"]
    net_cols = [c[4] for c in COMPS]
    s_idx = sum_df.set_index("component")

    # Panel d: Zero-shot Allen ISH ROC-AUC for region-trained and bin200 models
    ax_d = fig.add_subplot(bot_gs[0])
    ax_d.text(-0.20, 1.06, "d", transform=ax_d.transAxes, fontsize=10.5, fontweight="bold", color="#222222")
    xd = np.arange(len(ica_ord))
    w_d, off_d = 0.30, 0.18
    v1 = [float(s_idx.loc[c, "zeroshot_voxel_roc_auc"]) for c in ica_ord]
    v2 = [float(s_idx.loc[c, "bin200_voxel_roc_auc"]) for c in ica_ord]
    p1 = [float(s_idx.loc[c, "p_auc_200null_one"]) for c in ica_ord]
    ax_d.axhline(0.5, color="#888888", linestyle=":", linewidth=0.65)
    ax_d.bar(xd - off_d, v1, width=w_d, color="#2B5C8F", edgecolor="#222222", linewidth=0.45, label=f"{len(qc_genes)}-gene ISH")
    ax_d.bar(xd + off_d, v2, width=w_d, color="#E39744", edgecolor="#222222", linewidth=0.45, label=f"{len(shared_bin_genes)}-gene bin200")
    for xi, a1, a2, pv in zip(xd, v1, v2, p1):
        st = "*" if pv < 0.05 else ""
        ax_d.text(xi - off_d - 0.02, a1 + 0.015, f"{a1:.2f}{st}", ha="center", va="bottom", fontsize=4.6, fontweight="bold", color="#2B5C8F")
        ax_d.text(xi + off_d + 0.02, a2 + 0.015, f"{a2:.2f}", ha="center", va="bottom", fontsize=4.6, color="#222222")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(ica_short, fontsize=6.0)
    ax_d.set_ylim(0.45, 1.08)
    ax_d.set_ylabel("ISH 200-μm voxel ROC-AUC", fontsize=5.9)
    ref_plot.clean_axes(ax_d)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.50, 1.04), ncol=2, frameon=False, fontsize=4.8, handlelength=0.9)

    # Panel e: Direct MERFISH <-> Allen ISH 200-um Dorsal Voxel Field Concordance (rho)
    ax_e = fig.add_subplot(bot_gs[1])
    ax_e.text(-0.20, 1.06, "e", transform=ax_e.transAxes, fontsize=10.5, fontweight="bold", color="#222222")
    xe = np.arange(len(ica_ord))
    rhos_e = [float(s_idx.loc[c, "merfish_ish_dorsal_voxel_rho"]) for c in ica_ord]
    ax_e.bar(xe, rhos_e, width=0.56, color=net_cols, edgecolor="#222222", linewidth=0.45)
    for xi, rv in zip(xe, rhos_e):
        if np.isfinite(rv):
            ax_e.text(xi, rv + 0.02, f"{rv:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color="#222222")
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(ica_short, fontsize=6.0)
    ax_e.set_ylim(0.0, 1.02)
    ax_e.set_ylabel(r"MERFISH–ISH dorsal map ($\rho$)", fontsize=5.9)
    ref_plot.clean_axes(ax_e)

    # Panel f: Independent Allen ISH 200-um Local Boundary Sharpness (-beta) vs 200 Spatial Nulls
    ax_f = fig.add_subplot(bot_gs[2])
    ax_f.text(-0.20, 1.06, "f", transform=ax_f.transAxes, fontsize=10.5, fontweight="bold", color="#222222")
    xf = np.arange(len(ica_ord))
    ax_f.axhline(0.0, color="#5C5C5C", linestyle="--", linewidth=0.6)
    bdata = [-null_df[null_df["component"] == c]["null_slope_local"].dropna().to_numpy() for c in ica_ord]
    ax_f.boxplot(
        bdata, positions=xf, widths=0.42, patch_artist=True, showfliers=False, whis=[5, 95],
        medianprops=dict(color="#5C5C5C", linewidth=0.8),
        boxprops=dict(facecolor="#EFEFEF", edgecolor="#A6A6A6", linewidth=0.6),
        whiskerprops=dict(color="#A6A6A6", linewidth=0.6),
        capprops=dict(color="#A6A6A6", linewidth=0.6),
        zorder=2,
    )
    starred_observations = []
    for xi, c, ocol in zip(xf, ica_ord, net_cols):
        ov = -float(s_idx.loc[c, "ish_boundary_slope_local"])
        pv = float(s_idx.loc[c, "p_slope_local_200null_two"])
        is_sig = np.isfinite(pv) and (pv < 0.05)
        ax_f.scatter([xi], [ov], s=32 if is_sig else 22, color=ocol if is_sig else "white", edgecolor=ocol, linewidth=1.35, zorder=5)
        if is_sig:
            starred_observations.append(ov)
            ax_f.annotate("*", (xi, ov), xytext=(0, 4.5), textcoords="offset points",
                          ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=ocol)
    if starred_observations:
        bottom, top = ax_f.get_ylim()
        ax_f.set_ylim(bottom, max(top, max(starred_observations) + 0.20 * (top - bottom)))
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(ica_short, fontsize=6.0)
    ax_f.set_ylabel(r"ISH boundary sharpness ($-\beta$)", fontsize=5.8)
    ref_plot.clean_axes(ax_f)

    stem = OUT_DIR / "AllenISH_200um_Voxel_5ICA_Validation"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.05)
    with Image.open(f"{stem}.png") as im:
        im.convert("RGB").save(f"{stem}.tif", compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    logger.info("Saved %s.{pdf,svg,tif,png}", stem)


if __name__ == "__main__":
    main()
