#!/usr/bin/env python3
"""
Follow-up analysis: Animal-centroid NRRD EDT resampling, within-region local
coordinate control, cross-ICA standardized gradient benchmark, and matched-
retraining spatially autocorrelated boundary null model.

Key methodological guarantees:
1. Uses the verified 131-gene whitelist (`gene_whitelist_131.txt`) directly.
2. Reads Whitesell 2021 ICA masks directly from NRRD files in Fortran order
   `(132, 80, 114) = (AP, DV, ML)` at explicit 0.1 mm voxel spacing, avoiding
   NIfTI axis/header pitfalls, and verifies concordance against `comp_0_center`.
3. Computes exact 3D signed EDT (inside < 0, outside > 0) and samples continuous
   `animal_signed_distance_to_boundary_mm` at each animal's own `(x_mm, y_mm, z_mm)`
   via trilinear interpolation (`scipy.ndimage.map_coordinates`, order=1).
4. Tests both global `(x, y, z)` coordinate control and within-region local
   coordinate slope control (`major_region x (x_mm, y_mm, z_mm)`).
5. Evaluates all 5 ICA components (`comp_0..comp_4`) with each component's own
   strict LOAO 131-gene Ridge score, comparing standardized slopes (`SD/mm`) and
   partial correlations (`partial_r`) alongside coverage metrics.
6. Runs a matched-retraining spatial null model: each spatially autocorrelated
   bilaterally symmetric surrogate boundary matches real `comp_0` cortical volume
   and edge geometry, recomputes 3D EDT + animal-centroid interpolation, and
   RE-TRAINS the exact same LOAO 131-gene Ridge score on the surrogate's own
   labels before estimating the near-boundary gradient and RDD step.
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


import argparse
import gzip
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, map_coordinates

# ---------------------------------------------------------------------------
# Default paths & constants
# ---------------------------------------------------------------------------
DEFAULT_BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PSEUDOBULK_REL = Path(
    r"dmn_next_priority_analyses_outputs\P0_publication\06_animal_resolved_validation\02_pseudobulk"
)
DEFAULT_CELL_INDEX_REL = Path(
    r"dmn_next_priority_analyses_outputs\P0_publication\06_animal_resolved_validation\01_cell_index_and_bins"
)
DEFAULT_UNIFIED_CSV_REL = Path(
    r"dmn_next_priority_analyses_outputs\P0_publication\01_effective_sample_audit\unified_bin_cell_table_35557.csv"
)
DEFAULT_WHITELIST_REL = Path(
    r"dmn_next_priority_analyses_outputs\P0_publication\07_boundary_pair_and_gradient_test_gene_columns_only\gene_whitelist_131.txt"
)
DEFAULT_MASK_DIR_CANDIDATES = [
    DEFAULT_BASE_DIR / "external_mouse_rsfmri/whitesell_2021_fmri_masks_ccfv3",
    Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve() / "external_mouse_rsfmri/whitesell_2021_fmri_masks_ccfv3",
]
DEFAULT_OUTPUT_REL = Path(
    r"dmn_next_priority_analyses_outputs\P0_publication\08_centroid_edt_and_spatial_null"
)

ALL_ANIMALS = [
    "Zhuang-ABCA-1",
    "Zhuang-ABCA-2",
    "Zhuang-ABCA-3",
    "Zhuang-ABCA-4",
]
PRIMARY_ANIMALS = [
    "Zhuang-ABCA-1",
    "Zhuang-ABCA-2",
    "Zhuang-ABCA-3",
]
ICA_COMPONENTS = [f"comp_{i}" for i in range(5)]
EXPECTED_CCF_SHAPE = (132, 80, 114)  # (AP, DV, ML) at 100 um

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("dmn_centroid_null")


# ---------------------------------------------------------------------------
# Pure-Python + pynrrd NRRD reader (Fortran order -> (132, 80, 114))
# ---------------------------------------------------------------------------
_NRRD_DTYPE_MAP = {
    "signed char": "i1",
    "int8": "i1",
    "int8_t": "i1",
    "uchar": "u1",
    "unsigned char": "u1",
    "uint8": "u1",
    "uint8_t": "u1",
    "short": "i2",
    "short int": "i2",
    "signed short": "i2",
    "int16": "i2",
    "int16_t": "i2",
    "ushort": "u2",
    "unsigned short": "u2",
    "uint16": "u2",
    "uint16_t": "u2",
    "int": "i4",
    "signed int": "i4",
    "int32": "i4",
    "int32_t": "i4",
    "uint": "u4",
    "unsigned int": "u4",
    "uint32": "u4",
    "uint32_t": "u4",
    "longlong": "i8",
    "int64": "i8",
    "int64_t": "i8",
    "ulonglong": "u8",
    "uint64": "u8",
    "uint64_t": "u8",
    "float": "f4",
    "double": "f8",
}


def read_nrrd_fortran(path: Path) -> np.ndarray:
    """
    Read an NRRD volume in Fortran order (matching pynrrd & Allen CCF convention).
    Uses `pynrrd` if installed; otherwise parses standard raw/gzip NRRD directly.
    """
    try:
        import nrrd  # type: ignore

        data, _ = nrrd.read(str(path))
        return np.asarray(data)
    except ImportError:
        pass

    raw = path.read_bytes()
    sep_idx = raw.find(b"\n\n")
    sep_len = 2
    if sep_idx == -1:
        sep_idx = raw.find(b"\r\n\r\n")
        sep_len = 4
    if sep_idx == -1:
        raise ValueError(f"Could not find NRRD header terminator in {path}")

    header_text = raw[:sep_idx].decode("ascii", errors="ignore")
    payload = raw[sep_idx + sep_len :]
    header: Dict[str, str] = {}
    for line in header_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("NRRD"):
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            header[k.strip().lower()] = v.strip()

    type_str = header.get("type", "").lower()
    if type_str not in _NRRD_DTYPE_MAP:
        raise ValueError(f"Unsupported NRRD type '{type_str}' in {path}")
    dtype_code = _NRRD_DTYPE_MAP[type_str]
    endian = header.get("endian", "little").lower()
    prefix = ">" if endian == "big" else "<"
    dtype = np.dtype(prefix + dtype_code) if dtype_code not in ("i1", "u1") else np.dtype(dtype_code)

    sizes = tuple(int(s) for s in header["sizes"].split())
    encoding = header.get("encoding", "raw").lower()
    if encoding in ("gzip", "gz"):
        payload = gzip.decompress(payload)
    elif encoding != "raw":
        raise ValueError(f"Unsupported NRRD encoding '{encoding}' in {path} (install pynrrd)")

    arr = np.frombuffer(payload, dtype=dtype)
    expected_n = int(np.prod(sizes))
    if arr.size != expected_n:
        raise ValueError(f"NRRD payload size mismatch in {path}: {arr.size} != {expected_n}")
    return arr.reshape(sizes, order="F")


def locate_component_nrrds(mask_dir: Path) -> Dict[str, Path]:
    """Find NRRD files for comp_0 .. comp_4 inside `mask_dir`."""
    nrrds = sorted(mask_dir.glob("*.nrrd"))
    if not nrrds:
        raise FileNotFoundError(f"No .nrrd files found in {mask_dir}")

    mapping: Dict[str, Path] = {}
    for comp_idx in range(5):
        comp_name = f"comp_{comp_idx}"
        patterns = [
            rf"(?i)comp[_-]?0*{comp_idx}(?!\d)",
            rf"(?i)ic[_-]?0*{comp_idx}(?!\d)",
            rf"(?i)component[_-]?0*{comp_idx}(?!\d)",
        ]
        matched = None
        for pat in patterns:
            hits = [p for p in nrrds if re.search(pat, p.stem)]
            if hits:
                matched = hits[0]
                break
        if matched is not None:
            mapping[comp_name] = matched

    # Fallback if 1-indexed naming (IC1..IC5) is used and comp_0 wasn't matched
    if "comp_0" not in mapping and len(nrrds) >= 5:
        for comp_idx in range(5):
            pat = rf"(?i)(?:comp|ic|component)[_-]?0*{comp_idx + 1}(?!\d)"
            hits = [p for p in nrrds if re.search(pat, p.stem)]
            if hits:
                mapping[f"comp_{comp_idx}"] = hits[0]

    if "comp_0" not in mapping:
        raise FileNotFoundError(
            f"Could not uniquely match comp_0..comp_4 NRRDs in {mask_dir}. Found: {[p.name for p in nrrds]}"
        )
    return mapping


def compute_signed_edt_and_sample(
    mask_ap_dv_ml: np.ndarray,
    xyz_mm: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute 3D signed EDT (inside < 0, outside > 0) at 0.1 mm spacing and sample
    continuous signed distance via trilinear interpolation at `xyz_mm` (N, 3).
    """
    mask_bool = mask_ap_dv_ml > 0
    sdf = distance_transform_edt(~mask_bool, sampling=(0.1, 0.1, 0.1))
    sdf -= distance_transform_edt(mask_bool, sampling=(0.1, 0.1, 0.1))
    ijk = xyz_mm.T / 0.1
    sampled = map_coordinates(sdf, ijk, order=1, mode="constant", cval=np.nan, prefilter=False)
    return sdf, sampled


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_gene_whitelist(whitelist_path: Path) -> List[str]:
    if not whitelist_path.exists():
        raise FileNotFoundError(f"Missing gene whitelist: {whitelist_path}")
    genes = [line.strip() for line in whitelist_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(genes) == 0:
        raise ValueError(f"Gene whitelist is empty: {whitelist_path}")
    return genes


def load_merged_animal_data(
    pseudobulk_dir: Path,
    cell_index_dir: Path,
    unified_csv: Path,
    gene_cols: Sequence[str],
    animals: Sequence[str],
    midline_ml_mm: float = 5.7,
) -> pd.DataFrame:
    pb_frames: List[pd.DataFrame] = []
    for animal in animals:
        fp = pseudobulk_dir / f"{animal}_bin200_selected_genes.parquet"
        if not fp.exists():
            raise FileNotFoundError(f"Missing pseudobulk Parquet: {fp}")
        df_a = pd.read_parquet(fp)
        missing_g = [g for g in gene_cols if g not in df_a.columns]
        if missing_g:
            raise ValueError(f"{animal} missing {len(missing_g)} whitelist genes: {missing_g[:5]}")
        if df_a.duplicated(subset=["animal_id", "bin_x", "bin_y", "bin_z"]).any():
            raise ValueError(f"Duplicate keys in {fp}")
        pb_frames.append(df_a)
        logger.info("Loaded %s: %d rows", animal, len(df_a))

    df = pd.concat(pb_frames, ignore_index=True)
    for k in ("bin_x", "bin_y", "bin_z"):
        df[k] = df[k].astype(np.int64)
    for ax in ("x", "y", "z"):
        bcol = f"block_{ax}"
        if bcol not in df.columns or df[bcol].isna().any():
            df[bcol] = df[f"bin_{ax}"] // 5
        else:
            df[bcol] = df[bcol].astype(np.int64)

    df["block_key"] = (
        df["animal_id"].astype(str)
        + "|"
        + df["block_x"].astype(str)
        + "_"
        + df["block_y"].astype(str)
        + "_"
        + df["block_z"].astype(str)
    )
    df["hemi"] = np.where(df["z_mm"] < midline_ml_mm, "L", "R")

    # Left-join ONLY comp_* columns from unified CSV (preserve NaN)
    header_cols = pd.read_csv(unified_csv, nrows=0).columns.tolist()
    comp_cols = [c for c in header_cols if c.startswith("comp_")]
    unified = pd.read_csv(unified_csv, usecols=["bin_x", "bin_y", "bin_z"] + comp_cols)
    for k in ("bin_x", "bin_y", "bin_z"):
        unified[k] = unified[k].astype(np.int64)
    existing_comp = [c for c in comp_cols if c in df.columns]
    if existing_comp:
        df = df.drop(columns=existing_comp)
    df = df.merge(unified, on=["bin_x", "bin_y", "bin_z"], how="left", validate="many_to_one")

    # Join Isocortex fraction & real section counts from 01_cell_index_and_bins
    ci_frames: List[pd.DataFrame] = []
    req_cols = ["animal_id", "bin_x", "bin_y", "bin_z", "division", "brain_section_label"]
    for animal in animals:
        fp = cell_index_dir / f"{animal}_cell_index.parquet"
        if not fp.exists():
            raise FileNotFoundError(f"Missing cell index Parquet: {fp}")
        sub = pd.read_parquet(fp, columns=req_cols)
        sub["is_isocortex"] = (sub["division"].astype(str) == "Isocortex").astype(np.float64)
        agg = (
            sub.groupby(["animal_id", "bin_x", "bin_y", "bin_z"], sort=False, observed=True)
            .agg(
                isocortex_fraction=("is_isocortex", "mean"),
                n_real_sections=("brain_section_label", "nunique"),
            )
            .reset_index()
        )
        ci_frames.append(agg)
    ci_all = pd.concat(ci_frames, ignore_index=True)
    for k in ("bin_x", "bin_y", "bin_z"):
        ci_all[k] = ci_all[k].astype(np.int64)
    df = df.merge(ci_all, on=["animal_id", "bin_x", "bin_y", "bin_z"], how="left", validate="one_to_one")
    return df


# ---------------------------------------------------------------------------
# Fast exact LOAO Ridge Cache (enables matched-retraining spatial null!)
# ---------------------------------------------------------------------------
class FastLOAORidgeScorer:
    """
    Precomputes per-fold standardized training gene matrices and regularized
    Gram inverses on the exact cortical eligible pool so re-training strict
    leave-one-animal-out (LOAO) 131-gene Ridge scores for any real ICA mask or
    spatial null surrogate takes milliseconds with zero cross-animal leakage.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        gene_cols: Sequence[str],
        eligible_mask: np.ndarray,
        ridge_alpha: float = 100.0,
    ) -> None:
        self.n_rows = len(df)
        self.ridge_alpha = ridge_alpha
        X_all = df[list(gene_cols)].to_numpy(dtype=np.float64)
        finite_x = np.all(np.isfinite(X_all), axis=1)
        animals_arr = df["animal_id"].to_numpy()
        self.folds: Dict[str, Dict[str, np.ndarray]] = {}

        for test_animal in df["animal_id"].unique():
            train_animals = (
                [a for a in PRIMARY_ANIMALS if a != test_animal]
                if test_animal in PRIMARY_ANIMALS
                else list(PRIMARY_ANIMALS)
            )
            tr_idx = np.where(eligible_mask & finite_x & np.isin(animals_arr, train_animals))[0]
            te_idx = np.where((animals_arr == test_animal) & finite_x)[0]
            te_elig_in_te = eligible_mask[te_idx]

            X_tr = X_all[tr_idx]
            mu = X_tr.mean(axis=0)
            sd = X_tr.std(axis=0)
            sd = np.where(sd < 1e-8, 1.0, sd)
            X_tr_z = (X_tr - mu) / sd
            X_te_z = (X_all[te_idx] - mu) / sd

            p = X_tr_z.shape[1]
            gram_inv = np.linalg.inv(X_tr_z.T @ X_tr_z + ridge_alpha * np.eye(p))
            # Precompute solver projection matrix P = (X^T X + alpha I)^-1 X^T
            proj = gram_inv @ X_tr_z.T  # shape (p, n_tr)

            self.folds[str(test_animal)] = {
                "tr_idx": tr_idx,
                "te_idx": te_idx,
                "te_elig_in_te": te_elig_in_te,
                "X_tr_z": X_tr_z,
                "X_te_z": X_te_z,
                "proj": proj,
                "gram_inv": gram_inv,
            }

    def fit_predict_loao(self, binary_labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit strict LOAO Ridge score on `binary_labels` (float array, NaN allowed)
        and return:
          - raw_score: unit-norm-weight projection per row
          - std_score: within-animal cortical-SD standardized score (comparable across masks)
        """
        raw_score = np.full(self.n_rows, np.nan, dtype=np.float64)
        std_score = np.full(self.n_rows, np.nan, dtype=np.float64)

        for animal, f in self.folds.items():
            tr_idx = f["tr_idx"]
            y_tr = binary_labels[tr_idx]
            valid_y = np.isfinite(y_tr)
            if valid_y.sum() < 50:
                continue

            if valid_y.all():
                y_c = y_tr - y_tr.mean()
                w = f["proj"] @ y_c
            else:
                X_sub = f["X_tr_z"][valid_y]
                y_sub = y_tr[valid_y]
                y_c = y_sub - y_sub.mean()
                p = X_sub.shape[1]
                w = np.linalg.solve(X_sub.T @ X_sub + self.ridge_alpha * np.eye(p), X_sub.T @ y_c)

            w_norm = float(np.linalg.norm(w))
            if w_norm < 1e-12:
                continue
            w /= w_norm

            preds = f["X_te_z"] @ w
            te_idx = f["te_idx"]
            raw_score[te_idx] = preds

            # Standardize within the held-out animal's eligible cortical bins
            elig_preds = preds[f["te_elig_in_te"]]
            sd_te = float(np.nanstd(elig_preds))
            mu_te = float(np.nanmean(elig_preds))
            if np.isfinite(sd_te) and sd_te > 1e-8:
                std_score[te_idx] = (preds - mu_te) / sd_te

        return raw_score, std_score


# ---------------------------------------------------------------------------
# Fixed-effects OLS (global xyz & within-region local xyz) + partial_r
# ---------------------------------------------------------------------------
def build_design_and_fit_fe_ols(
    y: np.ndarray,
    signed_d: np.ndarray,
    strata: np.ndarray,
    regions: np.ndarray,
    coords: np.ndarray,
    purity_covs: np.ndarray,
    spec: str,
    weights: Optional[np.ndarray] = None,
    min_bins_local_xyz: int = 10,
) -> Dict[str, float]:
    """
    Fit exact within-(region x layer x hemi) fixed-effects OLS for:
      - spec == 'global_xyz': signed_d + global (x, y, z) + purity_covs
      - spec == 'region_local_xyz': signed_d + global (x, y, z) + per-region (x, y, z)
        slopes (for regions with >= min_bins_local_xyz bins) + purity_covs
      - spec == 'rdd_region_local_xyz': I(signed_d < 0) + signed_d + I(signed_d < 0)*signed_d
        + region_local_xyz covariates
    Also returns partial_r for the primary term (index 0) on unweighted fits.
    """
    n = len(y)
    w = np.ones(n, dtype=np.float64) if weights is None else weights.astype(np.float64)

    # Assemble covariates
    cov_blocks = [coords, purity_covs]
    if spec in ("region_local_xyz", "rdd_region_local_xyz"):
        uniq_r, r_counts = np.unique(regions, return_counts=True)
        local_cols = []
        # Skip first large region as reference since global coords are already included
        eligible_regs = [r for r, c in zip(uniq_r, r_counts) if c >= min_bins_local_xyz]
        for r in eligible_regs[1:]:
            ind = (regions == r).astype(np.float64)[:, None]
            local_cols.append(ind * coords)
        if local_cols:
            cov_blocks.append(np.hstack(local_cols))

    C = np.hstack(cov_blocks)
    if spec == "rdd_region_local_xyz":
        is_in = (signed_d < 0.0).astype(np.float64)
        X = np.column_stack([is_in, signed_d, is_in * signed_d, C])
    else:
        X = np.column_stack([signed_d, C])

    p = X.shape[1]
    # Exact within-stratum demeaning
    uniq_s, inv = np.unique(strata, return_inverse=True)
    n_s = len(uniq_s)
    w_sum = np.bincount(inv, weights=w, minlength=n_s)
    valid_s = w_sum > 0

    y_mean = np.zeros(n_s, dtype=np.float64)
    y_mean[valid_s] = np.bincount(inv, weights=w * y, minlength=n_s)[valid_s] / w_sum[valid_s]
    y_dm = y - y_mean[inv]

    X_dm = X.copy()
    for j in range(p):
        xm = np.zeros(n_s, dtype=np.float64)
        xm[valid_s] = np.bincount(inv, weights=w * X[:, j], minlength=n_s)[valid_s] / w_sum[valid_s]
        X_dm[:, j] -= xm[inv]

    sw = np.sqrt(w)
    Xw = X_dm * sw[:, None]
    yw = y_dm * sw

    # Tiny ridge jitter only on covariates (not on primary target columns)
    pen = np.full(p, 1e-8, dtype=np.float64)
    pen[0] = 1e-12
    beta = np.linalg.solve(Xw.T @ Xw + np.diag(pen), Xw.T @ yw)

    out = {"primary_coef": float(beta[0])}
    if spec == "rdd_region_local_xyz":
        out["outside_slope"] = float(beta[1])

    # Partial correlation of X[:, 0] with y controlling for strata + X[:, 1:]
    if weights is None and p >= 2:
        X_other = Xw[:, 1:]
        pen_o = np.full(p - 1, 1e-8, dtype=np.float64)
        G_o = X_other.T @ X_other + np.diag(pen_o)
        r_y = yw - X_other @ np.linalg.solve(G_o, X_other.T @ yw)
        r_x = Xw[:, 0] - X_other @ np.linalg.solve(G_o, X_other.T @ Xw[:, 0])
        denom = float(np.linalg.norm(r_y) * np.linalg.norm(r_x))
        out["partial_r"] = float(np.dot(r_y, r_x) / denom) if denom > 1e-12 else np.nan
    else:
        out["partial_r"] = np.nan

    return out


def evaluate_gradient_with_block_bootstrap(
    sub: pd.DataFrame,
    y_raw: np.ndarray,
    y_std: np.ndarray,
    signed_d: np.ndarray,
    spec: str,
    n_boot: int,
    seed: int,
) -> Dict[str, float]:
    """Run FE-OLS + spatial-block bootstrap on both raw and standardized outcomes."""
    valid = np.isfinite(y_raw) & np.isfinite(y_std) & np.isfinite(signed_d)
    if valid.sum() < 30:
        return {}

    sub_v = sub.loc[valid]
    strata = sub_v["_stratum"].to_numpy()
    # Keep strata with >= 2 rows
    st_cnt = pd.Series(strata).value_counts()
    keep_st = st_cnt[st_cnt >= 2].index.to_numpy()
    m_st = np.isin(strata, keep_st)
    if m_st.sum() < 30:
        return {}

    sub_v = sub_v.iloc[m_st]
    y_r = y_raw[valid][m_st]
    y_s = y_std[valid][m_st]
    sd_v = signed_d[valid][m_st]
    strata_v = strata[m_st]
    regions_v = sub_v["major_region"].astype(str).to_numpy()
    coords_v = sub_v[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    purity_v = np.column_stack(
        [
            sub_v["major_region_fraction"].to_numpy(dtype=np.float64),
            sub_v["major_layer_fraction"].to_numpy(dtype=np.float64),
            np.log1p(sub_v["n_cells"].to_numpy(dtype=np.float64)),
        ]
    )

    blocks = sub_v["block_key"].to_numpy()
    uniq_b, blk_inv = np.unique(blocks, return_inverse=True)
    n_blocks = len(uniq_b)
    if n_blocks < 5:
        return {}

    fit_raw = build_design_and_fit_fe_ols(y_r, sd_v, strata_v, regions_v, coords_v, purity_v, spec=spec)
    fit_std = build_design_and_fit_fe_ols(y_s, sd_v, strata_v, regions_v, coords_v, purity_v, spec=spec)

    if n_boot > 0:
        rng = np.random.default_rng(seed)
        blk_counts = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=n_boot).astype(
            np.float64
        )
        boot_raw = np.empty(n_boot, dtype=np.float64)
        boot_std = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            w_obs = blk_counts[b, blk_inv]
            boot_raw[b] = build_design_and_fit_fe_ols(
                y_r, sd_v, strata_v, regions_v, coords_v, purity_v, spec=spec, weights=w_obs
            )["primary_coef"]
            boot_std[b] = build_design_and_fit_fe_ols(
                y_s, sd_v, strata_v, regions_v, coords_v, purity_v, spec=spec, weights=w_obs
            )["primary_coef"]
        ci_raw_lo, ci_raw_hi = np.percentile(boot_raw, [2.5, 97.5])
        ci_std_lo, ci_std_hi = np.percentile(boot_std, [2.5, 97.5])
        p_two = min(
            1.0,
            2.0 * min(float(np.mean(boot_std <= 0.0)), float(np.mean(boot_std >= 0.0))),
        )
    else:
        ci_raw_lo = ci_raw_hi = ci_std_lo = ci_std_hi = p_two = np.nan

    return {
        "n_bins": int(len(y_r)),
        "n_strata": int(len(np.unique(strata_v))),
        "n_regions": int(len(np.unique(regions_v))),
        "n_blocks": int(n_blocks),
        "raw_estimate": fit_raw["primary_coef"],
        "raw_ci_low": float(ci_raw_lo),
        "raw_ci_high": float(ci_raw_hi),
        "std_estimate": fit_std["primary_coef"],
        "std_ci_low": float(ci_std_lo),
        "std_ci_high": float(ci_std_hi),
        "partial_r": fit_std["partial_r"],
        "p_boot_two_sided": float(p_two),
    }


# ---------------------------------------------------------------------------
# Spatially autocorrelated bilateral cortical surrogate generator
# ---------------------------------------------------------------------------
def build_cortical_shell_mask(df: pd.DataFrame, eligible_mask: np.ndarray, shape: Tuple[int, int, int]) -> np.ndarray:
    """Build a smooth 100 um cortical domain mask from observed eligible Isocortex bins."""
    pts = df.loc[eligible_mask, ["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    ijk = np.rint(pts / 0.1).astype(np.int64)
    for ax in range(3):
        ijk[:, ax] = np.clip(ijk[:, ax], 0, shape[ax] - 1)
    shell = np.zeros(shape, dtype=bool)
    shell[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    # Symmetrize and dilate by 2 voxels (200 um) so 200 um bins form a contiguous cortical volume
    shell = shell | shell[:, :, ::-1]
    shell = binary_dilation(shell, iterations=2)
    return shell


def calibrate_surrogate_sigma(
    real_mask: np.ndarray,
    cortical_shell: np.ndarray,
    target_edge_frac: float,
    candidate_sigmas: Sequence[float] = (3.0, 4.5, 6.0, 8.0, 10.0, 13.0),
    seed: int = 101,
) -> Tuple[float, float]:
    """
    Calibrate 3D Gaussian filter sigma (in 100 um voxels) so bilaterally symmetric
    surrogate masks match both:
      1. Exact cortical volume fraction of real `comp_0`
      2. Approximate fraction of cortical voxels within +-0.6 mm of the boundary
    """
    rng = np.random.default_rng(seed)
    target_vol_frac = float(np.mean(real_mask[cortical_shell]))
    best_sigma = float(candidate_sigmas[0])
    best_err = float("inf")

    for sig in candidate_sigmas:
        edge_fracs = []
        for _ in range(5):
            noise = rng.standard_normal(cortical_shell.shape)
            field = gaussian_filter(noise, sigma=sig)
            field = 0.5 * (field + field[:, :, ::-1])
            thresh = float(np.quantile(field[cortical_shell], 1.0 - target_vol_frac))
            surr = (field >= thresh) & cortical_shell
            sdf = distance_transform_edt(~surr, sampling=(0.1, 0.1, 0.1))
            sdf -= distance_transform_edt(surr, sampling=(0.1, 0.1, 0.1))
            edge_fracs.append(float(np.mean(np.abs(sdf[cortical_shell]) <= 0.6)))
        mean_ef = float(np.mean(edge_fracs))
        err = abs(mean_ef - target_edge_frac)
        logger.info(
            "Surrogate calibration sigma=%.1f vox -> edge_frac=%.3f (target=%.3f)",
            sig,
            mean_ef,
            target_edge_frac,
        )
        if err < best_err:
            best_err = err
            best_sigma = float(sig)

    return best_sigma, target_vol_frac


def run_matched_retraining_spatial_null(
    df: pd.DataFrame,
    eligible_mask: np.ndarray,
    scorer: FastLOAORidgeScorer,
    real_comp0_mask: np.ndarray,
    real_obs_by_spec: Dict[str, Dict[str, float]],
    window_mm: float = 0.6,
    n_null: int = 200,
    seed: int = 2026,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate `n_null` bilaterally symmetric spatially autocorrelated cortical
    surrogate masks, compute 3D EDT + trilinear animal-centroid interpolation,
    RE-TRAIN the exact LOAO 131-gene Ridge score on each surrogate's labels,
    and fit both `global_xyz` and `region_local_xyz` (+ RDD step) models.
    """
    cortical_shell = build_cortical_shell_mask(df, eligible_mask, real_comp0_mask.shape)
    real_sdf_vol = distance_transform_edt(~real_comp0_mask, sampling=(0.1, 0.1, 0.1))
    real_sdf_vol -= distance_transform_edt(real_comp0_mask, sampling=(0.1, 0.1, 0.1))
    target_edge_frac = float(np.mean(np.abs(real_sdf_vol[cortical_shell]) <= window_mm))

    sigma_vox, target_vol_frac = calibrate_surrogate_sigma(
        real_mask=real_comp0_mask,
        cortical_shell=cortical_shell,
        target_edge_frac=target_edge_frac,
        seed=seed,
    )
    logger.info(
        "Running %d matched-retraining spatial null surrogates (sigma=%.1f vox, vol_frac=%.3f)...",
        n_null,
        sigma_vox,
        target_vol_frac,
    )

    xyz_all = df[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)

    # Pre-split eligible primary animals for fast per-null evaluation
    anim_indices = {
        a: np.where(eligible_mask & (df["animal_id"].to_numpy() == a))[0]
        for a in PRIMARY_ANIMALS
    }

    draw_rows: List[Dict[str, object]] = []
    specs = ["global_xyz", "region_local_xyz", "rdd_region_local_xyz"]

    for m in range(n_null):
        noise = rng.standard_normal(cortical_shell.shape)
        field = gaussian_filter(noise, sigma=sigma_vox)
        field = 0.5 * (field + field[:, :, ::-1])
        thresh = float(np.quantile(field[cortical_shell], 1.0 - target_vol_frac))
        surr_mask = (field >= thresh) & cortical_shell

        _, surr_sdf = compute_signed_edt_and_sample(surr_mask, xyz_all)
        surr_labels = np.where(np.isfinite(surr_sdf), (surr_sdf < 0.0).astype(np.float64), np.nan)

        # CRITICAL: re-train strict LOAO 131-gene Ridge score on THIS surrogate's labels!
        raw_sc, std_sc = scorer.fit_predict_loao(surr_labels)

        for spec in specs:
            anim_std_ests = []
            anim_part_rs = []
            for a in PRIMARY_ANIMALS:
                idx_a = anim_indices[a]
                sdf_a = surr_sdf[idx_a]
                in_win = np.isfinite(sdf_a) & (np.abs(sdf_a) <= window_mm)
                if in_win.sum() < 30:
                    continue
                sel = idx_a[in_win]
                res = evaluate_gradient_with_block_bootstrap(
                    sub=df.iloc[sel],
                    y_raw=raw_sc[sel],
                    y_std=std_sc[sel],
                    signed_d=surr_sdf[sel],
                    spec=spec,
                    n_boot=0,
                    seed=seed,
                )
                if res:
                    anim_std_ests.append(res["std_estimate"])
                    anim_part_rs.append(res["partial_r"])

            if len(anim_std_ests) == len(PRIMARY_ANIMALS):
                draw_rows.append(
                    {
                        "null_id": m,
                        "spec": spec,
                        "window_mm": window_mm,
                        "sigma_vox": sigma_vox,
                        "primary3_mean_std_estimate": float(np.mean(anim_std_ests)),
                        "primary3_mean_partial_r": float(np.mean(anim_part_rs)),
                        "n_animals_negative": int(sum(v < 0 for v in anim_std_ests)),
                    }
                )

        if (m + 1) % 25 == 0 or (m + 1) == n_null:
            logger.info("Completed %d / %d spatial null surrogates", m + 1, n_null)

    draws_df = pd.DataFrame(draw_rows)
    summary_rows: List[Dict[str, object]] = []
    for spec in specs:
        sub_d = draws_df[draws_df["spec"] == spec]
        obs = real_obs_by_spec.get(spec, {})
        obs_std = obs.get("primary3_mean_std_estimate", np.nan)
        obs_pr = obs.get("primary3_mean_partial_r", np.nan)
        if len(sub_d) == 0 or not np.isfinite(obs_std):
            continue

        null_std = sub_d["primary3_mean_std_estimate"].to_numpy(dtype=np.float64)
        null_pr = sub_d["primary3_mean_partial_r"].to_numpy(dtype=np.float64)
        p_two_std = float((1 + np.sum(np.abs(null_std) >= abs(obs_std))) / (len(null_std) + 1))
        p_one_neg_std = float((1 + np.sum(null_std <= obs_std)) / (len(null_std) + 1))
        p_two_pr = float((1 + np.sum(np.abs(null_pr) >= abs(obs_pr))) / (len(null_pr) + 1))

        summary_rows.append(
            {
                "spec": spec,
                "window_mm": window_mm,
                "n_valid_nulls": int(len(null_std)),
                "sigma_vox": sigma_vox,
                "obs_primary3_mean_std_estimate": obs_std,
                "null_mean_std_estimate": float(np.mean(null_std)),
                "null_sd_std_estimate": float(np.std(null_std)),
                "null_q025_std_estimate": float(np.percentile(null_std, 2.5)),
                "null_q975_std_estimate": float(np.percentile(null_std, 97.5)),
                "p_emp_two_sided_std_estimate": p_two_std,
                "p_emp_one_sided_neg_std_estimate": p_one_neg_std,
                "obs_primary3_mean_partial_r": obs_pr,
                "null_mean_partial_r": float(np.mean(null_pr)),
                "p_emp_two_sided_partial_r": p_two_pr,
            }
        )

    return draws_df, pd.DataFrame(summary_rows)


# ---------------------------------------------------------------------------
# CLI & Main Orchestration
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Animal-centroid NRRD EDT gradient, local coordinate control, ICA-5 benchmark, and matched-retraining spatial null."
    )
    p.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    p.add_argument("--pseudobulk-dir", type=Path, default=None)
    p.add_argument("--cell-index-dir", type=Path, default=None)
    p.add_argument("--unified-csv", type=Path, default=None)
    p.add_argument("--gene-whitelist", type=Path, default=None)
    p.add_argument("--mask-dir", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)

    p.add_argument("--min-isocortex-frac", type=float, default=0.80)
    p.add_argument("--min-region-frac", type=float, default=0.80)
    p.add_argument("--min-layer-frac", type=float, default=0.70)
    p.add_argument("--min-cells", type=int, default=5)
    p.add_argument("--midline-ml-mm", type=float, default=5.7)
    p.add_argument("--ridge-alpha", type=float, default=100.0)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--n-null", type=int, default=200)
    p.add_argument("--null-window-mm", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def resolve_mask_dir(cli_mask_dir: Optional[Path], base_dir: Path) -> Path:
    if cli_mask_dir is not None:
        return cli_mask_dir
    for cand in [base_dir / r"external_mouse_rsfmri\whitesell_2021_fmri_masks_ccfv3"] + DEFAULT_MASK_DIR_CANDIDATES:
        if cand.exists():
            return cand
    return DEFAULT_MASK_DIR_CANDIDATES[0]


def main() -> None:
    args = parse_args()
    base = args.base_dir
    pseudobulk_dir = args.pseudobulk_dir or (base / DEFAULT_PSEUDOBULK_REL)
    cell_index_dir = args.cell_index_dir or (base / DEFAULT_CELL_INDEX_REL)
    unified_csv = args.unified_csv or (base / DEFAULT_UNIFIED_CSV_REL)
    whitelist_path = args.gene_whitelist or (base / DEFAULT_WHITELIST_REL)
    mask_dir = resolve_mask_dir(args.mask_dir, base)
    output_dir = args.output_dir or (base / DEFAULT_OUTPUT_REL)
    output_dir.mkdir(parents=True, exist_ok=True)

    gene_cols = load_gene_whitelist(whitelist_path)
    logger.info("Loaded verified gene whitelist: %d genes from %s", len(gene_cols), whitelist_path)

    df = load_merged_animal_data(
        pseudobulk_dir=pseudobulk_dir,
        cell_index_dir=cell_index_dir,
        unified_csv=unified_csv,
        gene_cols=gene_cols,
        animals=ALL_ANIMALS,
        midline_ml_mm=args.midline_ml_mm,
    )

    df["_stratum"] = (
        df["major_region"].astype(str)
        + "|"
        + df["major_layer"].astype(str)
        + "|"
        + df["hemi"].astype(str)
    )
    eligible_mask = (
        (df["isocortex_fraction"] >= args.min_isocortex_frac)
        & (df["major_region_fraction"] >= args.min_region_frac)
        & (df["major_layer_fraction"] >= args.min_layer_frac)
        & (df["major_layer"].astype(str) != "nonlaminar")
        & (df["n_cells"] >= args.min_cells)
    ).to_numpy()

    # 1. Load NRRD masks, verify orientation, and compute animal-centroid EDT for comp_0..comp_4
    nrrd_map = locate_component_nrrds(mask_dir)
    xyz_all = df[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    nrrd_meta: Dict[str, object] = {"mask_dir": str(mask_dir), "components": {}}
    comp_masks: Dict[str, np.ndarray] = {}

    for comp, fp in nrrd_map.items():
        vol = read_nrrd_fortran(fp)
        if vol.shape != EXPECTED_CCF_SHAPE:
            raise ValueError(f"Unexpected NRRD shape for {comp} ({fp}): {vol.shape} != {EXPECTED_CCF_SHAPE}")
        mask_bool = vol > 0
        comp_masks[comp] = mask_bool

        # Verify against shared comp_k_center using exact bin-center coordinates
        ccol = f"{comp}_center"
        concordance = np.nan
        if ccol in df.columns:
            bin_xyz = np.column_stack(
                [
                    (df["bin_x"].to_numpy(dtype=np.float64) + 0.5) * 0.2,
                    (df["bin_y"].to_numpy(dtype=np.float64) + 0.5) * 0.2,
                    (df["bin_z"].to_numpy(dtype=np.float64) + 0.5) * 0.2,
                ]
            )
            ijk_c = np.rint(bin_xyz / 0.1).astype(np.int64)
            for ax in range(3):
                ijk_c[:, ax] = np.clip(ijk_c[:, ax], 0, EXPECTED_CCF_SHAPE[ax] - 1)
            sampled_c = mask_bool[ijk_c[:, 0], ijk_c[:, 1], ijk_c[:, 2]].astype(np.int64)
            valid_ref = df[ccol].notna().to_numpy()
            if valid_ref.any():
                concordance = float(
                    np.mean(sampled_c[valid_ref] == (df.loc[valid_ref, ccol].to_numpy() > 0).astype(np.int64))
                )

        _, anim_sdf = compute_signed_edt_and_sample(mask_bool, xyz_all)
        df[f"animal_sdf_{comp}_mm"] = anim_sdf
        nrrd_meta["components"][comp] = {
            "file": fp.name,
            "shape": list(vol.shape),
            "n_positive_voxels": int(mask_bool.sum()),
            "bin_center_concordance": concordance,
        }
        logger.info("Loaded %s (%s): concordance with %s = %.5f", comp, fp.name, ccol, concordance)

    (output_dir / "01_nrrd_verification.json").write_text(
        json.dumps(nrrd_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Precompute fast LOAO Ridge solver on the verified 131 genes
    scorer = FastLOAORidgeScorer(
        df=df,
        gene_cols=gene_cols,
        eligible_mask=eligible_mask,
        ridge_alpha=args.ridge_alpha,
    )

    # 2. Module 2: comp_0 shared_sdf vs animal_centroid_sdf across 3 windows & 3 specs
    logger.info("Running Module 2: comp_0 shared vs animal-centroid EDT & local xyz control...")
    comp0_shared_lbl = np.where(
        df["comp_0_center"].notna(), (df["comp_0_center"] > 0).astype(np.float64), np.nan
    )
    comp0_anim_lbl = np.where(
        df["animal_sdf_comp_0_mm"].notna(),
        (df["animal_sdf_comp_0_mm"] < 0.0).astype(np.float64),
        np.nan,
    )
    raw_shared, std_shared = scorer.fit_predict_loao(comp0_shared_lbl)
    raw_anim, std_anim = scorer.fit_predict_loao(comp0_anim_lbl)

    m2_rows: List[Dict[str, object]] = []
    sdf_sources = [
        ("shared_atlas_sdf", df["fmri_signed_distance_to_boundary_mm"].to_numpy(dtype=np.float64), raw_shared, std_shared),
        ("animal_centroid_sdf", df["animal_sdf_comp_0_mm"].to_numpy(dtype=np.float64), raw_anim, std_anim),
    ]
    specs = ["global_xyz", "region_local_xyz", "rdd_region_local_xyz"]

    for sdf_name, sdf_arr, y_r_all, y_s_all in sdf_sources:
        for animal in ALL_ANIMALS:
            is_prim = animal in PRIMARY_ANIMALS
            idx_a = np.where(eligible_mask & (df["animal_id"].to_numpy() == animal))[0]
            for win in (0.4, 0.6, 1.0):
                in_win = np.isfinite(sdf_arr[idx_a]) & (np.abs(sdf_arr[idx_a]) <= win)
                sel = idx_a[in_win]
                if len(sel) < 30:
                    continue
                for spec in specs:
                    res = evaluate_gradient_with_block_bootstrap(
                        sub=df.iloc[sel],
                        y_raw=y_r_all[sel],
                        y_std=y_s_all[sel],
                        signed_d=sdf_arr[sel],
                        spec=spec,
                        n_boot=args.n_boot,
                        seed=args.seed + int(win * 100),
                    )
                    if res:
                        m2_rows.append(
                            {
                                "animal_id": animal,
                                "is_primary_animal": is_prim,
                                "sdf_source": sdf_name,
                                "window_mm": win,
                                "spec": spec,
                                **res,
                            }
                        )

    m2_df = pd.DataFrame(m2_rows)
    m2_df.to_csv(output_dir / "02_centroid_edt_gradient_by_animal.csv", index=False)

    m2_prim = m2_df[m2_df["is_primary_animal"]].copy()
    m2_summary = (
        m2_prim.groupby(["sdf_source", "window_mm", "spec"], sort=True)
        .agg(
            n_primary_animals=("animal_id", "nunique"),
            mean_raw_estimate=("raw_estimate", "mean"),
            mean_std_estimate=("std_estimate", "mean"),
            min_std_estimate=("std_estimate", "min"),
            max_std_estimate=("std_estimate", "max"),
            mean_partial_r=("partial_r", "mean"),
            n_animals_negative=("std_estimate", lambda s: int((s < 0).sum())),
            n_animals_ci_excludes_0=(
                "std_ci_low",
                lambda s: int(((s > 0) | (m2_prim.loc[s.index, "std_ci_high"] < 0)).sum()),
            ),
            total_bins=("n_bins", "sum"),
        )
        .reset_index()
    )
    m2_summary.to_csv(output_dir / "02_centroid_edt_gradient_primary3_summary.csv", index=False)

    # Extract observed primary-3 metrics for spatial null comparison (animal_centroid_sdf at null_window_mm)
    real_obs_by_spec: Dict[str, Dict[str, float]] = {}
    obs_sub = m2_summary[
        (m2_summary["sdf_source"] == "animal_centroid_sdf")
        & (np.isclose(m2_summary["window_mm"], args.null_window_mm))
    ]
    for _, row in obs_sub.iterrows():
        real_obs_by_spec[str(row["spec"])] = {
            "primary3_mean_std_estimate": float(row["mean_std_estimate"]),
            "primary3_mean_partial_r": float(row["mean_partial_r"]),
        }

    # 3. Module 3: Cross-ICA (comp_0..comp_4) standardized gradient benchmark at null_window_mm
    logger.info("Running Module 3: Cross-ICA (comp_0..comp_4) standardized gradient benchmark...")
    m3_rows: List[Dict[str, object]] = []
    for comp in sorted(comp_masks.keys()):
        sdf_c = df[f"animal_sdf_{comp}_mm"].to_numpy(dtype=np.float64)
        lbl_c = np.where(np.isfinite(sdf_c), (sdf_c < 0.0).astype(np.float64), np.nan)
        raw_c, std_c = scorer.fit_predict_loao(lbl_c)
        for animal in ALL_ANIMALS:
            is_prim = animal in PRIMARY_ANIMALS
            idx_a = np.where(eligible_mask & (df["animal_id"].to_numpy() == animal))[0]
            in_win = np.isfinite(sdf_c[idx_a]) & (np.abs(sdf_c[idx_a]) <= args.null_window_mm)
            sel = idx_a[in_win]
            if len(sel) < 30:
                continue
            for spec in ("global_xyz", "region_local_xyz"):
                res = evaluate_gradient_with_block_bootstrap(
                    sub=df.iloc[sel],
                    y_raw=raw_c[sel],
                    y_std=std_c[sel],
                    signed_d=sdf_c[sel],
                    spec=spec,
                    n_boot=args.n_boot,
                    seed=args.seed,
                )
                if res:
                    m3_rows.append(
                        {
                            "component": comp,
                            "animal_id": animal,
                            "is_primary_animal": is_prim,
                            "window_mm": args.null_window_mm,
                            "spec": spec,
                            **res,
                        }
                    )

    m3_df = pd.DataFrame(m3_rows)
    m3_df.to_csv(output_dir / "03_ica5_standardized_gradient_by_animal.csv", index=False)
    m3_prim = m3_df[m3_df["is_primary_animal"]].copy()
    m3_summary = (
        m3_prim.groupby(["component", "window_mm", "spec"], sort=True)
        .agg(
            n_primary_animals=("animal_id", "nunique"),
            mean_std_estimate=("std_estimate", "mean"),
            min_std_estimate=("std_estimate", "min"),
            max_std_estimate=("std_estimate", "max"),
            mean_partial_r=("partial_r", "mean"),
            n_animals_negative=("std_estimate", lambda s: int((s < 0).sum())),
            n_animals_ci_excludes_0=(
                "std_ci_low",
                lambda s: int(((s > 0) | (m3_prim.loc[s.index, "std_ci_high"] < 0)).sum()),
            ),
            mean_n_bins=("n_bins", "mean"),
            mean_n_strata=("n_strata", "mean"),
            mean_n_blocks=("n_blocks", "mean"),
        )
        .reset_index()
    )
    m3_summary.to_csv(output_dir / "03_ica5_standardized_gradient_primary3_summary.csv", index=False)

    # 4. Module 4: Matched-retraining spatially autocorrelated boundary null model
    logger.info("Running Module 4: Matched-retraining spatial null model (n_null=%d)...", args.n_null)
    draws_df, null_summary_df = run_matched_retraining_spatial_null(
        df=df,
        eligible_mask=eligible_mask,
        scorer=scorer,
        real_comp0_mask=comp_masks["comp_0"],
        real_obs_by_spec=real_obs_by_spec,
        window_mm=args.null_window_mm,
        n_null=args.n_null,
        seed=args.seed + 1000,
    )
    draws_df.to_csv(output_dir / "04_spatial_null_draws.csv", index=False)
    null_summary_df.to_csv(output_dir / "04_spatial_null_summary.csv", index=False)

    logger.info("All analyses completed cleanly. Outputs saved to %s", output_dir)


if __name__ == "__main__":
    main()