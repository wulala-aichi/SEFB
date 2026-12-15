#!/usr/bin/env python3
"""
DMN Boundary Microstructure Deconstruction (Steps 1-4)
======================================================
Executes the 4-step biological deconstruction of mouse DMN boundaries using the
verified P0 publication cohort, 131 pure gene whitelist, animal-centroid NRRD
EDT resampling, 1 mm spatial-block bootstrap, and matched-retraining 200-draw
spatially autocorrelated cortical surrogate null model.

Steps:
  Step 1: Boundary anatomy audit, 4-way a priori interface split, and
          region-balanced (equal-region-weight) boundary gradient test.
  Step 2: Laminar boundary deconstruction (L1, L2/3, L4, L5, L6 slopes,
          matched-column L2/3 vs L5/L6 interaction, normalized midpoint shift
          Delta-d_laminar, and cell-type composition boundary gradients).
  Step 3: Second-order boundary ecotone / gating-interface test (per-bin cell
          subclass Shannon entropy, neuronal & inhibitory entropy, cellular
          fractions, and 131-gene quadratic d^2 + band I(|d|<=0.25) screening
          with BH-FDR and 200-surrogate spatial null).
  Step 4: Cross-network 5-ICA boundary sharpness & microstructure hierarchy
          benchmark (comp_0..comp_4 annotated with anatomy & cortical hierarchy
          proxy).

Outputs are written to:
  dmn_next_priority_analyses_outputs/P0_publication/11_boundary_microstructure_deconstruction/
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
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.stats import spearmanr

import run_dmn_centroid_edt_and_spatial_null as wf
import run_dmn_centroid_edt_cached as cached_wf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("boundary_microstructure")

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = (
    BASE_DIR
    / "dmn_next_priority_analyses_outputs"
    / "P0_publication"
    / "11_boundary_microstructure_deconstruction"
)
HIERARCHY_CSV = (
    BASE_DIR
    / "whole_brain_neuroscience_questions_v2_outputs"
    / "03_boundary_hierarchy_gradients"
    / "region_cortical_hierarchy_proxy_table_v2.csv"
)

PRIMARY_ANIMALS = list(wf.PRIMARY_ANIMALS)
ALL_ANIMALS = list(wf.ALL_ANIMALS)
WINDOW_MM = 0.6
N_BOOT = 2000
N_NULL = 200
SEED = 2026

# A priori Allen CCF anatomical interface classification (strictly ontology-based)
MIDLINE_DMN_CORE = {
    "ACAd", "ACAv", "PL", "ILA", "ORBl", "ORBm", "ORBvl", "FRP",
    "RSPagl", "RSPd", "RSPv",
}
MOTOR_REGIONS = {"MOp", "MOs"}
PRIMARY_SENSORY_PREFIXES = ("SSp", "VISp", "AUDp")


def classify_interface(region: str) -> str:
    r = str(region)
    if r in MIDLINE_DMN_CORE:
        return "Midline_DMN_Core"
    if r in MOTOR_REGIONS:
        return "Motor_MOs_MOp"
    if r.startswith(PRIMARY_SENSORY_PREFIXES):
        return "Primary_Sensory"
    return "Lateral_Control_HigherAssoc"


def map_layer_group(layer: str) -> str:
    s = str(layer)
    if s in ("6a", "6b", "6"):
        return "L6"
    if s == "2/3":
        return "L2/3"
    if s in ("1", "4", "5"):
        return f"L{s}"
    return "other"


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    res = np.empty(m, dtype=np.float64)
    res[order] = q
    out[ok] = res
    return out


# ---------------------------------------------------------------------------
# Data loading + single-cell entropy computation
# ---------------------------------------------------------------------------
def compute_bin_cell_entropies(cell_index_dir: Path, animals: Sequence[str]) -> pd.DataFrame:
    """Compute per-bin subclass Shannon entropy (total, neuronal, inhibitory) + Miller-Madow correction."""
    frames: List[pd.DataFrame] = []
    req_cols = ["animal_id", "bin_x", "bin_y", "bin_z", "subclass", "is_exc", "is_inh"]
    for animal in animals:
        fp = cell_index_dir / f"{animal}_cell_index.parquet"
        sub = pd.read_parquet(fp, columns=req_cols)
        for k in ("bin_x", "bin_y", "bin_z"):
            sub[k] = sub[k].astype(np.int64)
        sub["is_neuronal"] = (sub["is_exc"].astype(bool) | sub["is_inh"].astype(bool))
        sub["is_inh_b"] = sub["is_inh"].astype(bool)

        def _entropy_agg(df_in: pd.DataFrame, prefix: str) -> pd.DataFrame:
            if len(df_in) == 0:
                return pd.DataFrame(columns=["animal_id", "bin_x", "bin_y", "bin_z", f"{prefix}_n", f"{prefix}_k", f"{prefix}_H", f"{prefix}_H_mm"])
            cnt = (
                df_in.groupby(["animal_id", "bin_x", "bin_y", "bin_z", "subclass"], sort=False, observed=True)
                .size()
                .rename("c")
                .reset_index()
            )
            tot = cnt.groupby(["animal_id", "bin_x", "bin_y", "bin_z"], sort=False)["c"].transform("sum")
            p = cnt["c"].to_numpy(dtype=np.float64) / tot.to_numpy(dtype=np.float64)
            cnt["plogp"] = -p * np.log(np.maximum(p, 1e-15))
            agg = (
                cnt.groupby(["animal_id", "bin_x", "bin_y", "bin_z"], sort=False)
                .agg(
                    n=("c", "sum"),
                    k=("c", "size"),
                    H=("plogp", "sum"),
                )
                .reset_index()
            )
            agg["H_mm"] = agg["H"] + (agg["k"] - 1.0) / (2.0 * np.maximum(agg["n"], 1.0))
            agg = agg.rename(columns={
                "n": f"{prefix}_n",
                "k": f"{prefix}_k",
                "H": f"{prefix}_H",
                "H_mm": f"{prefix}_H_mm",
            })
            return agg

        e_all = _entropy_agg(sub, "sub_all")
        e_neu = _entropy_agg(sub.loc[sub["is_neuronal"]], "sub_neu")
        e_inh = _entropy_agg(sub.loc[sub["is_inh_b"]], "sub_inh")
        merged = e_all.merge(e_neu, on=["animal_id", "bin_x", "bin_y", "bin_z"], how="left")
        merged = merged.merge(e_inh, on=["animal_id", "bin_x", "bin_y", "bin_z"], how="left")
        frames.append(merged)
        logger.info("Computed subclass entropies for %s: %d bins", animal, len(merged))

    return pd.concat(frames, ignore_index=True)


def load_full_dataset() -> Tuple[pd.DataFrame, List[str], np.ndarray, Dict[str, np.ndarray]]:
    genes = wf.load_gene_whitelist(BASE_DIR / wf.DEFAULT_WHITELIST_REL)
    df = wf.load_merged_animal_data(
        pseudobulk_dir=BASE_DIR / wf.DEFAULT_PSEUDOBULK_REL,
        cell_index_dir=BASE_DIR / wf.DEFAULT_CELL_INDEX_REL,
        unified_csv=BASE_DIR / wf.DEFAULT_UNIFIED_CSV_REL,
        gene_cols=genes,
        animals=ALL_ANIMALS,
    )

    # Merge bin200_composition cellular fractions
    comp_cols_keep = [
        "animal_id", "bin_x", "bin_y", "bin_z",
        "is_exc_fraction", "is_inh_fraction", "is_non_neuronal_fraction",
        "is_l23_it_fraction", "is_l45_it_fraction", "is_l5_it_fraction",
        "is_l5_et_pt_fraction", "is_l6_ct_fraction",
        "is_pvalb_fraction", "is_sst_fraction", "is_vip_lamp5_fraction",
        "E_fraction_neuronal", "I_fraction_neuronal", "EI_cell_ratio",
    ]
    comp_frames = []
    for animal in ALL_ANIMALS:
        fp = BASE_DIR / wf.DEFAULT_CELL_INDEX_REL / f"{animal}_bin200_composition.parquet"
        c_df = pd.read_parquet(fp, columns=comp_cols_keep)
        for k in ("bin_x", "bin_y", "bin_z"):
            c_df[k] = c_df[k].astype(np.int64)
        comp_frames.append(c_df)
    comp_all = pd.concat(comp_frames, ignore_index=True)
    drop_existing = [c for c in comp_cols_keep[4:] if c in df.columns]
    if drop_existing:
        df = df.drop(columns=drop_existing)
    df = df.merge(comp_all, on=["animal_id", "bin_x", "bin_y", "bin_z"], how="left", validate="one_to_one")

    # Merge per-bin cell subclass entropies
    ent_df = compute_bin_cell_entropies(BASE_DIR / wf.DEFAULT_CELL_INDEX_REL, ALL_ANIMALS)
    df = df.merge(ent_df, on=["animal_id", "bin_x", "bin_y", "bin_z"], how="left", validate="one_to_one")

    df["_stratum"] = df[["major_region", "major_layer", "hemi"]].astype(str).agg("|".join, axis=1)
    df["col_stratum"] = df[["major_region", "hemi"]].astype(str).agg("|".join, axis=1)
    df["layer_grp"] = df["major_layer"].astype(str).map(map_layer_group)
    df["interface_grp"] = df["major_region"].astype(str).map(classify_interface)

    eligible = (
        (df["isocortex_fraction"] >= 0.80)
        & (df["major_region_fraction"] >= 0.80)
        & (df["major_layer_fraction"] >= 0.70)
        & (df["major_layer"].astype(str) != "nonlaminar")
        & (df["n_cells"] >= 5)
    ).to_numpy()

    # Load all 5 Whitesell ICA masks & compute animal-centroid signed EDT
    mask_dir = wf.resolve_mask_dir(None, BASE_DIR)
    nrrd_map = wf.locate_component_nrrds(mask_dir)
    masks: Dict[str, np.ndarray] = {}
    xyz_all = df[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    for comp in wf.ICA_COMPONENTS:
        arr = wf.read_nrrd_fortran(nrrd_map[comp])
        mask_bool = arr > 0
        masks[comp] = mask_bool
        _, sdf = wf.compute_signed_edt_and_sample(mask_bool, xyz_all)
        df[f"{comp}_edt_mm"] = sdf
        df[f"{comp}_inside"] = np.where(np.isfinite(sdf), (sdf < 0.0).astype(np.float64), np.nan)

    return df, genes, eligible, masks


# ---------------------------------------------------------------------------
# Generic fast weighted FE-OLS + block bootstrap
# ---------------------------------------------------------------------------
def fit_fe_ols_general(
    design: np.ndarray,
    y: np.ndarray,
    stratum_ids: np.ndarray,
    block_ids: np.ndarray,
    obs_weights: Optional[np.ndarray] = None,
    n_boot: int = 0,
    seed: int = 42,
    n_target_cols: int = 1,
) -> Dict[str, float]:
    """
    Exact within-stratum FE-OLS for leading column(s) of `design` with optional
    observation weights (e.g. inverse region size) and fast spatial-block bootstrap.
    """
    n, p = design.shape
    w0 = np.ones(n, dtype=np.float64) if obs_weights is None else obs_weights.astype(np.float64)
    n_strata = int(stratum_ids.max()) + 1
    n_blocks = int(block_ids.max()) + 1
    if n < p + 5 or n_blocks < 5:
        return {}

    # Point estimate via exact weighted demeaning
    w_sum = np.bincount(stratum_ids, weights=w0, minlength=n_strata)
    valid_s = w_sum > 0
    y_mean = np.zeros(n_strata)
    y_mean[valid_s] = np.bincount(stratum_ids, weights=w0 * y, minlength=n_strata)[valid_s] / w_sum[valid_s]
    y_dm = y - y_mean[stratum_ids]

    X_dm = design.copy()
    for j in range(p):
        xm = np.zeros(n_strata)
        xm[valid_s] = np.bincount(stratum_ids, weights=w0 * design[:, j], minlength=n_strata)[valid_s] / w_sum[valid_s]
        X_dm[:, j] -= xm[stratum_ids]

    sw = np.sqrt(w0)
    Xw = X_dm * sw[:, None]
    yw = y_dm * sw
    pen = np.full(p, 1e-8)
    pen[:n_target_cols] = 1e-12
    beta = np.linalg.solve(Xw.T @ Xw + np.diag(pen), Xw.T @ yw)

    # Partial r of col 0
    if p >= 2:
        Xo = Xw[:, 1:]
        Go = Xo.T @ Xo + np.diag(np.full(p - 1, 1e-8))
        ry = yw - Xo @ np.linalg.solve(Go, Xo.T @ yw)
        rx = Xw[:, 0] - Xo @ np.linalg.solve(Go, Xo.T @ Xw[:, 0])
        denom = float(np.linalg.norm(ry) * np.linalg.norm(rx))
        partial_r = float(np.dot(ry, rx) / denom) if denom > 1e-12 else np.nan
    else:
        partial_r = np.nan

    out = {
        "n_bins": int(n),
        "n_strata": int(n_strata),
        "n_blocks": int(n_blocks),
        "coef": float(beta[0]),
        "partial_r": partial_r,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "p_boot_two_sided": np.nan,
    }
    if n_boot <= 0:
        return out

    # Fast exact block-bootstrap using pre-aggregated weighted block outer products
    # Pre-center augmented matrix with base weights w0 for numerical stability
    aug = np.column_stack((X_dm, y_dm))
    k = aug.shape[1]
    outer = np.zeros((n_blocks, k, k), dtype=np.float64)
    sums = np.zeros((n_blocks, n_strata, k + 1), dtype=np.float64)
    np.add.at(sums[:, :, 0], (block_ids, stratum_ids), w0)
    np.add.at(sums[:, :, 1:], (block_ids, stratum_ids), aug * w0[:, None])

    order = np.argsort(block_ids, kind="stable")
    split = np.r_[0, np.cumsum(np.bincount(block_ids, minlength=n_blocks))]
    for b in range(n_blocks):
        idx = order[split[b] : split[b + 1]]
        part = aug[idx]
        wb = w0[idx]
        outer[b] = (part * wb[:, None]).T @ part

    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=n_boot).astype(np.float64)
    samples = np.empty(n_boot, dtype=np.float64)
    diag = np.arange(p)
    for start in range(0, n_boot, 64):
        stop = min(start + 64, n_boot)
        wb_mat = counts[start:stop]
        totals = (wb_mat @ sums.reshape(n_blocks, -1)).reshape(-1, n_strata, k + 1)
        tot_w = totals[:, :, :1]
        centered = totals[:, :, 1:] / np.sqrt(np.maximum(tot_w, 1e-12))
        cross = (wb_mat @ outer.reshape(n_blocks, -1)).reshape(-1, k, k)
        within = cross - centered.transpose(0, 2, 1) @ centered
        gram = within[:, :p, :p]
        gram[:, diag, diag] += pen
        rhs = within[:, :p, p : p + 1]
        sol = np.linalg.solve(gram, rhs)[:, 0, 0]
        samples[start:stop] = sol

    ci_lo, ci_hi = np.percentile(samples, [2.5, 97.5])
    p_two = min(1.0, 2.0 * min(float(np.mean(samples <= 0.0)), float(np.mean(samples >= 0.0))))
    out["ci_low"] = float(ci_lo)
    out["ci_high"] = float(ci_hi)
    out["p_boot_two_sided"] = float(p_two)
    return out


def build_cov_matrix(
    sub: pd.DataFrame,
    spec: str,
    extra_covs: Optional[List[np.ndarray]] = None,
    min_bins_local_xyz: int = 10,
) -> np.ndarray:
    xyz = sub[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    purity = np.column_stack([
        sub["major_region_fraction"].to_numpy(dtype=np.float64),
        sub["major_layer_fraction"].to_numpy(dtype=np.float64),
        np.log1p(sub["n_cells"].to_numpy(dtype=np.float64)),
    ])
    blocks = [xyz, purity]
    if extra_covs:
        blocks.extend(extra_covs)
    if spec == "region_local_xyz":
        regs = sub["major_region"].astype(str).to_numpy()
        uniq_r, cnts = np.unique(regs, return_counts=True)
        elig = [r for r, c in zip(uniq_r, cnts) if c >= min_bins_local_xyz]
        for r in elig[1:]:
            blocks.append((regs == r).astype(np.float64)[:, None] * xyz)
    return np.hstack(blocks)


def prep_stratum_subset(
    sub: pd.DataFrame,
    y: np.ndarray,
    d: np.ndarray,
    stratum_col: str,
) -> Optional[Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    valid = np.isfinite(y) & np.isfinite(d)
    if valid.sum() < 25:
        return None
    sub_v = sub.loc[valid]
    y_v = y[valid]
    d_v = d[valid]
    st = sub_v[stratum_col].astype(str).to_numpy()
    vc = pd.Series(st).value_counts()
    keep = vc[vc >= 2].index.to_numpy()
    m = np.isin(st, keep)
    if m.sum() < 25:
        return None
    sub_v = sub_v.iloc[m]
    _, s_ids = np.unique(st[m], return_inverse=True)
    _, b_ids = np.unique(sub_v["block_key"].to_numpy(), return_inverse=True)
    if int(b_ids.max()) + 1 < 5:
        return None
    return sub_v, y_v[m], d_v[m], s_ids, b_ids


# ---------------------------------------------------------------------------
# STEP 1: Anatomy Audit + Interface Split + Region-Balanced Slope
# ---------------------------------------------------------------------------
def run_step1(
    df: pd.DataFrame,
    eligible: np.ndarray,
    y_std_comp0: np.ndarray,
) -> Dict[str, pd.DataFrame]:
    logger.info("=== Running Step 1: Anatomy audit, interface split & region-balanced slope ===")
    sdf = df["comp_0_edt_mm"].to_numpy(dtype=np.float64)
    in_win = eligible & np.isfinite(sdf) & (np.abs(sdf) <= WINDOW_MM) & np.isfinite(y_std_comp0)
    sub_all = df.loc[in_win].copy()
    sub_all["y_std"] = y_std_comp0[in_win]
    sub_all["d"] = sdf[in_win]

    # 1a. Boundary anatomy audit by animal & region
    audit_rows = []
    for animal in ALL_ANIMALS:
        sa = sub_all[sub_all["animal_id"] == animal]
        tot_a = max(len(sa), 1)
        for reg, g in sa.groupby("major_region"):
            lset = sorted(g["layer_grp"].unique().tolist())
            audit_rows.append({
                "animal_id": animal,
                "is_primary": animal in PRIMARY_ANIMALS,
                "major_region": reg,
                "interface_grp": classify_interface(reg),
                "n_bins": len(g),
                "frac_of_animal_boundary_bins": len(g) / tot_a,
                "n_inside": int((g["d"] < 0).sum()),
                "n_outside": int((g["d"] >= 0).sum()),
                "n_blocks": int(g["block_key"].nunique()),
                "has_L23": "L2/3" in lset,
                "has_L4": "L4" in lset,
                "has_L5": "L5" in lset,
                "has_L6": "L6" in lset,
                "layers_present": ",".join(lset),
            })
    audit_df = pd.DataFrame(audit_rows).sort_values(["animal_id", "n_bins"], ascending=[True, False])

    # 1b. Interface-group share summary (primary 3)
    share_df = (
        audit_df[audit_df["is_primary"]]
        .groupby(["animal_id", "interface_grp"])
        .agg(
            n_regions=("major_region", "nunique"),
            n_bins=("n_bins", "sum"),
            frac_bins=("frac_of_animal_boundary_bins", "sum"),
            n_inside=("n_inside", "sum"),
            n_outside=("n_outside", "sum"),
        )
        .reset_index()
    )

    # 1c. Slopes: Standard bin-weighted vs Region-balanced vs 4 Interface groups
    by_animal_rows = []
    groups = ["ALL_bin_weighted", "ALL_region_balanced", "ALL_excluding_Motor"] + [
        "Midline_DMN_Core", "Lateral_Control_HigherAssoc", "Primary_Sensory", "Motor_MOs_MOp"
    ]
    for animal in ALL_ANIMALS:
        sa = sub_all[sub_all["animal_id"] == animal]
        for grp in groups:
            if grp in ("ALL_bin_weighted", "ALL_region_balanced"):
                sg = sa
            elif grp == "ALL_excluding_Motor":
                sg = sa[sa["interface_grp"] != "Motor_MOs_MOp"]
            else:
                sg = sa[sa["interface_grp"] == grp]

            for spec in ("global_xyz", "region_local_xyz"):
                prepped = prep_stratum_subset(sg, sg["y_std"].to_numpy(), sg["d"].to_numpy(), "_stratum")
                if prepped is None:
                    continue
                sub_v, y_v, d_v, s_ids, b_ids = prepped
                covs = build_cov_matrix(sub_v, spec)
                design = np.column_stack([d_v, covs])
                if grp == "ALL_region_balanced":
                    rcnt = sub_v.groupby("major_region")["major_region"].transform("size").to_numpy(dtype=np.float64)
                    w = 1.0 / rcnt
                    w = w * (len(w) / np.sum(w))
                else:
                    w = None
                res = fit_fe_ols_general(design, y_v, s_ids, b_ids, obs_weights=w, n_boot=N_BOOT, seed=SEED)
                if not res:
                    continue
                by_animal_rows.append({
                    "animal_id": animal,
                    "is_primary": animal in PRIMARY_ANIMALS,
                    "group": grp,
                    "spec": spec,
                    "n_regions": int(sub_v["major_region"].nunique()),
                    **res,
                })
    by_anim_df = pd.DataFrame(by_animal_rows)

    # Summarize primary 3
    prim = by_anim_df[by_anim_df["is_primary"]]
    sum_rows = []
    for (grp, spec), g in prim.groupby(["group", "spec"], sort=False):
        sum_rows.append({
            "group": grp,
            "spec": spec,
            "n_primary_animals": len(g),
            "mean_slope_sd_per_mm": float(g["coef"].mean()),
            "min_slope": float(g["coef"].min()),
            "max_slope": float(g["coef"].max()),
            "mean_partial_r": float(g["partial_r"].mean()),
            "n_animals_negative": int((g["coef"] < 0).sum()),
            "n_animals_ci_lt0": int((g["ci_high"] < 0).sum()),
            "mean_n_bins": float(g["n_bins"].mean()),
            "mean_n_regions": float(g["n_regions"].mean()),
            "mean_n_blocks": float(g["n_blocks"].mean()),
        })
    sum_df = pd.DataFrame(sum_rows)
    return {
        "audit": audit_df,
        "interface_shares": share_df,
        "by_animal": by_anim_df,
        "primary3_summary": sum_df,
    }


# ---------------------------------------------------------------------------
# STEP 2: Laminar Boundary Deconstruction & Cell-Type Composition Gradients
# ---------------------------------------------------------------------------
def compute_laminar_metrics_for_mask(
    df: pd.DataFrame,
    eligible: np.ndarray,
    sdf: np.ndarray,
    y_std: np.ndarray,
    animals: Sequence[str],
    n_boot: int = 0,
    seed: int = SEED,
) -> Dict[str, List[Dict[str, object]]]:
    """
    Compute:
      1. Per-layer slopes (L1, L2/3, L4, L5, L6)
      2. Matched-column interaction Delta-beta (L2/3 - L5, L2/3 - L6, L5 - L6)
      3. Matched-column normalized boundary retention Delta-u0 & 0.5-crossing midpoint shift Delta-d05
    """
    in_win = eligible & np.isfinite(sdf) & (np.abs(sdf) <= WINDOW_MM) & np.isfinite(y_std)
    sub_all = df.loc[in_win].copy()
    sub_all["y_std"] = y_std[in_win]
    sub_all["d"] = sdf[in_win]

    per_layer_rows: List[Dict[str, object]] = []
    inter_rows: List[Dict[str, object]] = []
    shift_rows: List[Dict[str, object]] = []

    for animal in animals:
        sa = sub_all[sub_all["animal_id"] == animal]
        # 2a. Per-layer slopes
        for lg in ("L1", "L2/3", "L4", "L5", "L6"):
            sl = sa[sa["layer_grp"] == lg]
            for spec in ("global_xyz", "region_local_xyz"):
                prepped = prep_stratum_subset(sl, sl["y_std"].to_numpy(), sl["d"].to_numpy(), "_stratum")
                if prepped is None:
                    continue
                sub_v, y_v, d_v, s_ids, b_ids = prepped
                covs = build_cov_matrix(sub_v, spec)
                design = np.column_stack([d_v, covs])
                res = fit_fe_ols_general(design, y_v, s_ids, b_ids, n_boot=n_boot, seed=seed)
                if res:
                    per_layer_rows.append({
                        "animal_id": animal,
                        "is_primary": animal in PRIMARY_ANIMALS,
                        "layer_grp": lg,
                        "spec": spec,
                        "n_regions": int(sub_v["major_region"].nunique()),
                        **res,
                    })

        # 2b. Matched-column interaction (L2/3 vs L5, L2/3 vs L6, L5 vs L6)
        for la, lb in (("L2/3", "L5"), ("L2/3", "L6"), ("L5", "L6")):
            pair_df = sa[sa["layer_grp"].isin([la, lb])].copy()
            # Restrict strictly to region|hemi columns containing >=3 bins of BOTH layers
            cnt_tbl = pair_df.groupby(["col_stratum", "layer_grp"]).size().unstack(fill_value=0)
            if la not in cnt_tbl.columns or lb not in cnt_tbl.columns:
                continue
            matched_cols = cnt_tbl[(cnt_tbl[la] >= 3) & (cnt_tbl[lb] >= 3)].index.to_numpy()
            pm = pair_df[pair_df["col_stratum"].isin(matched_cols)].copy()
            if len(pm) < 50:
                continue

            for spec in ("global_xyz", "region_local_xyz"):
                # Use _stratum = region|layer|hemi so each layer-in-column has its own baseline intercept!
                prepped = prep_stratum_subset(pm, pm["y_std"].to_numpy(), pm["d"].to_numpy(), "_stratum")
                if prepped is None:
                    continue
                sub_v, y_v, d_v, s_ids, b_ids = prepped
                is_la = (sub_v["layer_grp"].to_numpy() == la).astype(np.float64)
                inter_term = d_v * is_la
                covs = build_cov_matrix(sub_v, spec)
                # Leading col = interaction d * I(layer == la) = slope(la) - slope(lb)
                design = np.column_stack([inter_term, d_v, covs])
                res = fit_fe_ols_general(design, y_v, s_ids, b_ids, n_boot=n_boot, seed=seed, n_target_cols=2)
                if res:
                    inter_rows.append({
                        "animal_id": animal,
                        "is_primary": animal in PRIMARY_ANIMALS,
                        "contrast": f"{la}_minus_{lb}",
                        "spec": spec,
                        "n_matched_columns": int(len(matched_cols)),
                        "delta_slope": res["coef"],
                        "ci_low": res["ci_low"],
                        "ci_high": res["ci_high"],
                        "p_boot_two_sided": res["p_boot_two_sided"],
                        "partial_r": res["partial_r"],
                        "n_bins": res["n_bins"],
                        "n_blocks": res["n_blocks"],
                    })

            # 2c. Matched-column normalized boundary retention u0 & 0.5-crossing shift
            # Only columns that span both deep-inside (d <= -0.25) and deep-outside (d >= 0.25)
            def _layer_curve(df_l: pd.DataFrame) -> Optional[Dict[str, float]]:
                y_in = df_l.loc[df_l["d"] <= -0.30, "y_std"]
                y_out = df_l.loc[df_l["d"] >= 0.30, "y_std"]
                y_mid = df_l.loc[df_l["d"].abs() <= 0.15, "y_std"]
                if len(y_in) < 10 or len(y_out) < 10 or len(y_mid) < 10:
                    return None
                m_in = float(y_in.mean())
                m_out = float(y_out.mean())
                amp = m_in - m_out
                if amp < 0.15:
                    return None
                u0 = (float(y_mid.mean()) - m_out) / amp
                # 0.1 mm binned profile for 0.5-crossing
                edges = np.linspace(-0.6, 0.6, 13)
                centers = 0.5 * (edges[:-1] + edges[1:])
                b_idx = np.digitize(df_l["d"].to_numpy(), edges) - 1
                vals = []
                cs = []
                for bi in range(len(centers)):
                    m_b = b_idx == bi
                    if m_b.sum() >= 5:
                        vals.append((float(df_l["y_std"].to_numpy()[m_b].mean()) - m_out) / amp)
                        cs.append(centers[bi])
                d05 = np.nan
                if len(vals) >= 4:
                    # Find crossing of 0.5 nearest to d=0
                    best_d = np.nan
                    best_abs = 999.0
                    for j in range(len(vals) - 1):
                        v1, v2 = vals[j], vals[j + 1]
                        if (v1 >= 0.5 >= v2) or (v1 <= 0.5 <= v2):
                            frac = (0.5 - v1) / (v2 - v1) if abs(v2 - v1) > 1e-9 else 0.5
                            cand = cs[j] + frac * (cs[j + 1] - cs[j])
                            if abs(cand) < best_abs:
                                best_abs = abs(cand)
                                best_d = float(cand)
                    d05 = best_d
                return {"m_in": m_in, "m_out": m_out, "amp": amp, "u0": float(u0), "d05": float(d05)}

            # Within-column demeaned by column mean (pooled across both layers) removes cross-region imbalance while preserving within-column layer curve shape
            ca = _layer_curve(pm[pm["layer_grp"] == la])
            cb = _layer_curve(pm[pm["layer_grp"] == lb])
            if ca is not None and cb is not None:
                shift_rows.append({
                    "animal_id": animal,
                    "is_primary": animal in PRIMARY_ANIMALS,
                    "contrast": f"{la}_minus_{lb}",
                    "n_matched_columns": int(len(matched_cols)),
                    f"amp_{la}": ca["amp"],
                    f"amp_{lb}": cb["amp"],
                    f"u0_{la}": ca["u0"],
                    f"u0_{lb}": cb["u0"],
                    "delta_u0": ca["u0"] - cb["u0"],
                    f"d05_{la}": ca["d05"],
                    f"d05_{lb}": cb["d05"],
                    "delta_d05_mm": (ca["d05"] - cb["d05"]) if (np.isfinite(ca["d05"]) and np.isfinite(cb["d05"])) else np.nan,
                })

    return {
        "per_layer": per_layer_rows,
        "interaction": inter_rows,
        "shift": shift_rows,
    }


def run_step2(
    df: pd.DataFrame,
    eligible: np.ndarray,
    y_std_comp0: np.ndarray,
) -> Dict[str, pd.DataFrame]:
    logger.info("=== Running Step 2: Laminar boundary staggering & cellular composition gradients ===")
    sdf = df["comp_0_edt_mm"].to_numpy(dtype=np.float64)
    lam = compute_laminar_metrics_for_mask(df, eligible, sdf, y_std_comp0, ALL_ANIMALS, n_boot=N_BOOT, seed=SEED)
    per_layer_df = pd.DataFrame(lam["per_layer"])
    inter_df = pd.DataFrame(lam["interaction"])
    shift_df = pd.DataFrame(lam["shift"])

    # Summarize primary 3 for per_layer
    pl_sum = (
        per_layer_df[per_layer_df["is_primary"]]
        .groupby(["layer_grp", "spec"], sort=False)
        .agg(
            n_primary_animals=("animal_id", "nunique"),
            mean_slope=("coef", "mean"),
            min_slope=("coef", "min"),
            max_slope=("coef", "max"),
            mean_partial_r=("partial_r", "mean"),
            n_animals_negative=("coef", lambda s: int((s < 0).sum())),
            n_animals_ci_lt0=("ci_high", lambda s: int((s < 0).sum())),
            mean_n_bins=("n_bins", "mean"),
            mean_n_blocks=("n_blocks", "mean"),
        )
        .reset_index()
    )

    inter_sum = (
        inter_df[inter_df["is_primary"]]
        .groupby(["contrast", "spec"], sort=False)
        .agg(
            n_primary_animals=("animal_id", "nunique"),
            mean_delta_slope=("delta_slope", "mean"),
            min_delta_slope=("delta_slope", "min"),
            max_delta_slope=("delta_slope", "max"),
            n_animals_neg=("delta_slope", lambda s: int((s < 0).sum())),
            n_animals_pos=("delta_slope", lambda s: int((s > 0).sum())),
            n_animals_ci_excl0=("p_boot_two_sided", lambda s: int((s < 0.05).sum())),
            mean_n_matched_cols=("n_matched_columns", "mean"),
        )
        .reset_index()
    )

    shift_sum = (
        shift_df[shift_df["is_primary"]]
        .groupby("contrast", sort=False)
        .agg(
            n_primary_animals=("animal_id", "nunique"),
            mean_delta_u0=("delta_u0", "mean"),
            min_delta_u0=("delta_u0", "min"),
            max_delta_u0=("delta_u0", "max"),
            mean_delta_d05_mm=("delta_d05_mm", "mean"),
            min_delta_d05_mm=("delta_d05_mm", "min"),
            max_delta_d05_mm=("delta_d05_mm", "max"),
            n_animals_d05_pos=("delta_d05_mm", lambda s: int((s > 0).sum())),
        )
        .reset_index()
    )

    # 2d. Cellular composition boundary gradients across primary 3 (within region x layer x hemi)
    cell_cols = [
        "is_l23_it_fraction", "is_l45_it_fraction", "is_l5_it_fraction",
        "is_l5_et_pt_fraction", "is_l6_ct_fraction",
        "is_pvalb_fraction", "is_sst_fraction", "is_vip_lamp5_fraction",
        "E_fraction_neuronal", "I_fraction_neuronal", "is_non_neuronal_fraction",
    ]
    in_win = eligible & np.isfinite(sdf) & (np.abs(sdf) <= WINDOW_MM)
    sub_all = df.loc[in_win].copy()
    sub_all["d"] = sdf[in_win]
    cell_rows = []
    for animal in PRIMARY_ANIMALS:
        sa = sub_all[sub_all["animal_id"] == animal]
        for col in cell_cols:
            y_raw = sa[col].to_numpy(dtype=np.float64)
            sd_a = float(np.nanstd(df.loc[eligible & (df["animal_id"] == animal), col]))
            if not np.isfinite(sd_a) or sd_a < 1e-8:
                continue
            y_z = (y_raw - np.nanmean(y_raw)) / sd_a
            for spec in ("global_xyz", "region_local_xyz"):
                prepped = prep_stratum_subset(sa, y_z, sa["d"].to_numpy(), "_stratum")
                if prepped is None:
                    continue
                sub_v, y_v, d_v, s_ids, b_ids = prepped
                covs = build_cov_matrix(sub_v, spec)
                design = np.column_stack([d_v, covs])
                res = fit_fe_ols_general(design, y_v, s_ids, b_ids, n_boot=N_BOOT, seed=SEED)
                if res:
                    cell_rows.append({
                        "animal_id": animal,
                        "feature": col,
                        "spec": spec,
                        **res,
                    })
    cell_df = pd.DataFrame(cell_rows)
    cell_sum = (
        cell_df.groupby(["feature", "spec"], sort=False)
        .agg(
            mean_slope_sd_per_mm=("coef", "mean"),
            min_slope=("coef", "min"),
            max_slope=("coef", "max"),
            mean_partial_r=("partial_r", "mean"),
            n_neg=("coef", lambda s: int((s < 0).sum())),
            n_pos=("coef", lambda s: int((s > 0).sum())),
            n_ci_excl0=("p_boot_two_sided", lambda s: int((s < 0.05).sum())),
        )
        .reset_index()
    )

    return {
        "per_layer_by_animal": per_layer_df,
        "per_layer_summary": pl_sum,
        "interaction_by_animal": inter_df,
        "interaction_summary": inter_sum,
        "shift_by_animal": shift_df,
        "shift_summary": shift_sum,
        "cell_grad_by_animal": cell_df,
        "cell_grad_summary": cell_sum,
    }


# ---------------------------------------------------------------------------
# STEP 3: Second-Order Ecotone / Gating Interface (Entropy + Quadratic + Band)
# ---------------------------------------------------------------------------
def evaluate_ecotone_feature(
    sub_animal: pd.DataFrame,
    y_z: np.ndarray,
    d: np.ndarray,
    spec: str,
    extra_covs: Optional[List[np.ndarray]] = None,
    n_boot: int = 0,
    seed: int = SEED,
) -> Dict[str, float]:
    """Fit both Quadratic (y ~ d^2 + d + covs) and Band (y ~ I(|d|<=0.25) + d + covs)."""
    prepped = prep_stratum_subset(sub_animal, y_z, d, "_stratum")
    if prepped is None:
        return {}
    sub_v, y_v, d_v, s_ids, b_ids = prepped
    extra_v = None
    if extra_covs is not None:
        # Align extra_covs using the same index of sub_v inside sub_animal
        pos = sub_animal.index.get_indexer(sub_v.index)
        extra_v = [ec[pos] for ec in extra_covs]
    covs = build_cov_matrix(sub_v, spec, extra_covs=extra_v)

    # Quadratic model: leading col is d^2 (negative = inverted-U peak at boundary d=0!)
    design_q = np.column_stack([d_v ** 2, d_v, covs])
    res_q = fit_fe_ols_general(design_q, y_v, s_ids, b_ids, n_boot=n_boot, seed=seed, n_target_cols=2)

    # Band model: leading col is I(|d| <= 0.25) (positive = enriched at boundary band vs flanks!)
    band = (np.abs(d_v) <= 0.25).astype(np.float64)
    design_b = np.column_stack([band, d_v, covs])
    res_b = fit_fe_ols_general(design_b, y_v, s_ids, b_ids, n_boot=n_boot, seed=seed + 1, n_target_cols=2)
    if not res_q or not res_b:
        return {}
    return {
        "n_bins": res_q["n_bins"],
        "n_blocks": res_q["n_blocks"],
        "quad_d2_coef": res_q["coef"],
        "quad_d2_ci_low": res_q["ci_low"],
        "quad_d2_ci_high": res_q["ci_high"],
        "quad_d2_p_boot": res_q["p_boot_two_sided"],
        "quad_d2_partial_r": res_q["partial_r"],
        "band_coef": res_b["coef"],
        "band_ci_low": res_b["ci_low"],
        "band_ci_high": res_b["ci_high"],
        "band_p_boot": res_b["p_boot_two_sided"],
        "band_partial_r": res_b["partial_r"],
    }


def run_step3(
    df: pd.DataFrame,
    eligible: np.ndarray,
    genes: Sequence[str],
) -> Dict[str, pd.DataFrame]:
    logger.info("=== Running Step 3: Boundary ecotone entropy & 131-gene non-monotonic peaking ===")
    sdf = df["comp_0_edt_mm"].to_numpy(dtype=np.float64)
    in_win = eligible & np.isfinite(sdf) & (np.abs(sdf) <= WINDOW_MM)
    sub_all = df.loc[in_win].copy()
    sub_all["d"] = sdf[in_win]

    # 3a. Entropy & cellular ecotone features (with N_BOOT=2000)
    ecotone_feats = [
        ("sub_all_H_mm", None),
        ("sub_neu_H_mm", "sub_neu_n"),
        ("sub_inh_H_mm", "sub_inh_n"),
        ("is_pvalb_fraction", None),
        ("is_sst_fraction", None),
        ("is_vip_lamp5_fraction", None),
        ("I_fraction_neuronal", None),
        ("is_non_neuronal_fraction", None),
    ]
    eco_rows = []
    for animal in ALL_ANIMALS:
        sa = sub_all[sub_all["animal_id"] == animal]
        elig_a = eligible & (df["animal_id"] == animal)
        for feat, count_col in ecotone_feats:
            sd_a = float(np.nanstd(df.loc[elig_a, feat]))
            if not np.isfinite(sd_a) or sd_a < 1e-8:
                continue
            y_z = (sa[feat].to_numpy(dtype=np.float64) - float(np.nanmean(df.loc[elig_a, feat]))) / sd_a
            extra = [np.log1p(np.nan_to_num(sa[count_col].to_numpy(dtype=np.float64), nan=0.0))[:, None]] if count_col else None
            for spec in ("global_xyz", "region_local_xyz"):
                res = evaluate_ecotone_feature(sa, y_z, sa["d"].to_numpy(), spec, extra_covs=extra, n_boot=N_BOOT, seed=SEED)
                if res:
                    eco_rows.append({
                        "animal_id": animal,
                        "is_primary": animal in PRIMARY_ANIMALS,
                        "feature": feat,
                        "spec": spec,
                        **res,
                    })
    eco_df = pd.DataFrame(eco_rows)
    eco_sum = (
        eco_df[eco_df["is_primary"]]
        .groupby(["feature", "spec"], sort=False)
        .agg(
            mean_quad_d2=("quad_d2_coef", "mean"),
            n_quad_neg_peaking=("quad_d2_coef", lambda s: int((s < 0).sum())),
            n_quad_ci_lt0=("quad_d2_ci_high", lambda s: int((s < 0).sum())),
            mean_band_coef=("band_coef", "mean"),
            n_band_pos=("band_coef", lambda s: int((s > 0).sum())),
            n_band_ci_gt0=("band_ci_low", lambda s: int((s > 0).sum())),
            mean_band_partial_r=("band_partial_r", "mean"),
        )
        .reset_index()
    )

    # 3b. Screen all 131 pure genes for non-monotonic boundary peaking (inverted-U: d^2 < 0 and band > 0)
    # Use B=500 for fast screening across 131 genes x 3 animals, then report BH-FDR on primary-3 consistent hits
    gene_rows = []
    for animal in PRIMARY_ANIMALS:
        sa = sub_all[sub_all["animal_id"] == animal]
        elig_a = eligible & (df["animal_id"] == animal)
        # Precompute design matrices ONCE per animal for region_local_xyz (massive speedup!)
        d_raw = sa["d"].to_numpy(dtype=np.float64)
        st_arr = sa["_stratum"].astype(str).to_numpy()
        vc = pd.Series(st_arr).value_counts()
        keep_m = np.isin(st_arr, vc[vc >= 2].index.to_numpy())
        sa_v = sa.iloc[keep_m]
        d_v = d_raw[keep_m]
        _, s_ids = np.unique(st_arr[keep_m], return_inverse=True)
        _, b_ids = np.unique(sa_v["block_key"].to_numpy(), return_inverse=True)
        covs_loc = build_cov_matrix(sa_v, "region_local_xyz")
        design_q = np.column_stack([d_v ** 2, d_v, covs_loc])
        band = (np.abs(d_v) <= 0.25).astype(np.float64)
        design_b = np.column_stack([band, d_v, covs_loc])

        # Vectorized point estimates + B=400 block bootstrap for all 131 genes at once!
        n_s = int(s_ids.max()) + 1
        n_b = int(b_ids.max()) + 1
        G = sa_v[list(genes)].to_numpy(dtype=np.float64)
        mu_g = np.nanmean(df.loc[elig_a, list(genes)].to_numpy(dtype=np.float64), axis=0)
        sd_g = np.nanstd(df.loc[elig_a, list(genes)].to_numpy(dtype=np.float64), axis=0)
        sd_g = np.where(sd_g < 1e-8, 1.0, sd_g)
        G_z = (G - mu_g) / sd_g

        def _multi_outcome_boot(des: np.ndarray, Y_mat: np.ndarray, B: int, sd_seed: int):
            p = des.shape[1]
            # Demean
            rows_s = np.bincount(s_ids, minlength=n_s)
            X_dm = des.copy()
            for j in range(p):
                X_dm[:, j] -= (np.bincount(s_ids, weights=des[:, j], minlength=n_s) / rows_s)[s_ids]
            Y_dm = Y_mat.copy()
            for j in range(Y_mat.shape[1]):
                Y_dm[:, j] -= (np.bincount(s_ids, weights=Y_mat[:, j], minlength=n_s) / rows_s)[s_ids]
            pen = np.full(p, 1e-8)
            pen[:2] = 1e-12
            beta_pt = np.linalg.solve(X_dm.T @ X_dm + np.diag(pen), X_dm.T @ Y_dm)[0, :]

            # Fast block bootstrap via block sums
            rng = np.random.default_rng(sd_seed)
            counts = rng.multinomial(n_b, np.full(n_b, 1.0 / n_b), size=B).astype(np.float64)
            # Precompute per-block X_dm^T X_dm, X_dm^T Y_dm, and stratum sums
            XtX_b = np.zeros((n_b, p, p))
            XtY_b = np.zeros((n_b, p, Y_mat.shape[1]))
            S_n = np.zeros((n_b, n_s))
            S_X = np.zeros((n_b, n_s, p))
            S_Y = np.zeros((n_b, n_s, Y_mat.shape[1]))
            np.add.at(S_n, (b_ids, s_ids), 1.0)
            np.add.at(S_X, (b_ids, s_ids), X_dm)
            np.add.at(S_Y, (b_ids, s_ids), Y_dm)
            order = np.argsort(b_ids, kind="stable")
            split = np.r_[0, np.cumsum(np.bincount(b_ids, minlength=n_b))]
            for b in range(n_b):
                idx = order[split[b] : split[b + 1]]
                xb = X_dm[idx]
                yb = Y_dm[idx]
                XtX_b[b] = xb.T @ xb
                XtY_b[b] = xb.T @ yb

            boot_coefs = np.empty((B, Y_mat.shape[1]))
            diag = np.arange(p)
            for start in range(0, B, 32):
                stop = min(start + 32, B)
                wb = counts[start:stop]
                tot_n = np.maximum(wb @ S_n, 1.0)  # (bs, n_s)
                inv_n = 1.0 / tot_n
                tot_X = (wb @ S_X.reshape(n_b, -1)).reshape(-1, n_s, p)
                tot_Y = (wb @ S_Y.reshape(n_b, -1)).reshape(-1, n_s, Y_mat.shape[1])
                cX = tot_X * np.sqrt(inv_n)[:, :, None]
                cY = tot_Y * np.sqrt(inv_n)[:, :, None]
                gram = (wb @ XtX_b.reshape(n_b, -1)).reshape(-1, p, p) - np.einsum("bsi,bsj->bij", cX, cX)
                rhs = (wb @ XtY_b.reshape(n_b, -1)).reshape(-1, p, Y_mat.shape[1]) - np.einsum("bsi,bsg->big", cX, cY)
                gram[:, diag, diag] += pen
                boot_coefs[start:stop] = np.linalg.solve(gram, rhs)[:, 0, :]

            ci_lo, ci_hi = np.percentile(boot_coefs, [2.5, 97.5], axis=0)
            p_two = np.minimum(1.0, 2.0 * np.minimum(np.mean(boot_coefs <= 0.0, axis=0), np.mean(boot_coefs >= 0.0, axis=0)))
            return beta_pt, ci_lo, ci_hi, p_two

        q_pt, q_lo, q_hi, q_p = _multi_outcome_boot(design_q, G_z, 500, SEED)
        b_pt, b_lo, b_hi, b_p = _multi_outcome_boot(design_b, G_z, 500, SEED + 7)
        for gi, gname in enumerate(genes):
            gene_rows.append({
                "animal_id": animal,
                "gene": gname,
                "quad_d2": float(q_pt[gi]),
                "quad_ci_low": float(q_lo[gi]),
                "quad_ci_high": float(q_hi[gi]),
                "quad_p_boot": float(q_p[gi]),
                "band_coef": float(b_pt[gi]),
                "band_ci_low": float(b_lo[gi]),
                "band_ci_high": float(b_hi[gi]),
                "band_p_boot": float(b_p[gi]),
            })
        logger.info("Screened 131 genes for ecotone peaking in %s", animal)

    gene_df = pd.DataFrame(gene_rows)
    gene_sum = (
        gene_df.groupby("gene", sort=False)
        .agg(
            mean_quad_d2=("quad_d2", "mean"),
            n_quad_neg=("quad_d2", lambda s: int((s < 0).sum())),
            n_quad_ci_lt0=("quad_ci_high", lambda s: int((s < 0).sum())),
            max_quad_p=("quad_p_boot", "max"),
            mean_band_coef=("band_coef", "mean"),
            n_band_pos=("band_coef", lambda s: int((s > 0).sum())),
            n_band_ci_gt0=("band_ci_low", lambda s: int((s > 0).sum())),
            max_band_p=("band_p_boot", "max"),
        )
        .reset_index()
    )
    # Conservative conjunction p-value across 3 animals (max p across primary 3) + BH-FDR
    gene_sum["q_conj_quad"] = bh_fdr(gene_sum["max_quad_p"].to_numpy())
    gene_sum["q_conj_band"] = bh_fdr(gene_sum["max_band_p"].to_numpy())
    gene_sum = gene_sum.sort_values(["n_band_ci_gt0", "mean_band_coef"], ascending=[False, False])

    return {
        "ecotone_by_animal": eco_df,
        "ecotone_summary": eco_sum,
        "gene_peaking_by_animal": gene_df,
        "gene_peaking_summary": gene_sum,
    }


# ---------------------------------------------------------------------------
# STEP 4: 5-ICA Boundary Sharpness & Microstructure Hierarchy
# ---------------------------------------------------------------------------
def run_step4(
    df: pd.DataFrame,
    eligible: np.ndarray,
    scorer: wf.FastLOAORidgeScorer,
) -> Dict[str, pd.DataFrame]:
    logger.info("=== Running Step 4: Cross-network 5-ICA boundary hierarchy benchmark ===")
    hier_tbl = pd.read_csv(HIERARCHY_CSV)
    hier_map = hier_tbl.set_index("region")["cortical_hierarchy_proxy"].to_dict() if "cortical_hierarchy_proxy" in hier_tbl.columns else {}
    sens_map = hier_tbl.set_index("region")["sensory_network_fraction_mean"].to_dict() if "sensory_network_fraction_mean" in hier_tbl.columns else {}
    assoc_map = hier_tbl.set_index("region")["association_control_fraction_mean"].to_dict() if "association_control_fraction_mean" in hier_tbl.columns else {}

    comp_rows = []
    comp_laminar_rows = []
    for comp in wf.ICA_COMPONENTS:
        sdf = df[f"{comp}_edt_mm"].to_numpy(dtype=np.float64)
        labels = df[f"{comp}_inside"].to_numpy(dtype=np.float64)
        _, std_sc = scorer.fit_predict_loao(labels)

        # Anatomical & hierarchy profile of inside cortical bins (primary 3)
        in_mask = eligible & df["animal_id"].isin(PRIMARY_ANIMALS).to_numpy() & np.isfinite(sdf) & (sdf < 0.0)
        sub_in = df.loc[in_mask]
        top_regs = sub_in["major_region"].value_counts(normalize=True).head(6)
        top_str = "; ".join([f"{r}({v*100:.1f}%)" for r, v in top_regs.items()])
        h_vals = sub_in["major_region"].map(hier_map)
        s_vals = sub_in["major_region"].map(sens_map)
        a_vals = sub_in["major_region"].map(assoc_map)
        l4_frac = float((sub_in["layer_grp"] == "L4").mean())
        midline_frac = float(sub_in["major_region"].isin(MIDLINE_DMN_CORE).mean())
        primary_sens_frac = float(sub_in["major_region"].astype(str).str.startswith(PRIMARY_SENSORY_PREFIXES).mean())

        # Standard vs Region-balanced slope (global_xyz & region_local_xyz)
        in_win = eligible & np.isfinite(sdf) & (np.abs(sdf) <= WINDOW_MM) & np.isfinite(std_sc)
        sw = df.loc[in_win].copy()
        sw["y_std"] = std_sc[in_win]
        sw["d"] = sdf[in_win]

        slopes_std_loc, slopes_bal_loc, slopes_std_glob, slopes_bal_glob = [], [], [], []
        ent_quad_loc, ent_band_loc = [], []
        for animal in PRIMARY_ANIMALS:
            sa = sw[sw["animal_id"] == animal]
            for spec, store_std, store_bal in (
                ("global_xyz", slopes_std_glob, slopes_bal_glob),
                ("region_local_xyz", slopes_std_loc, slopes_bal_loc),
            ):
                prepped = prep_stratum_subset(sa, sa["y_std"].to_numpy(), sa["d"].to_numpy(), "_stratum")
                if prepped is None:
                    continue
                sub_v, y_v, d_v, s_ids, b_ids = prepped
                covs = build_cov_matrix(sub_v, spec)
                des = np.column_stack([d_v, covs])
                r_std = fit_fe_ols_general(des, y_v, s_ids, b_ids, n_boot=0)
                rcnt = sub_v.groupby("major_region")["major_region"].transform("size").to_numpy(dtype=np.float64)
                w = (1.0 / rcnt) * (len(rcnt) / np.sum(1.0 / rcnt))
                r_bal = fit_fe_ols_general(des, y_v, s_ids, b_ids, obs_weights=w, n_boot=0)
                if r_std:
                    store_std.append(r_std["coef"])
                if r_bal:
                    store_bal.append(r_bal["coef"])

            # Neuronal entropy peaking for this ICA component
            elig_a = eligible & (df["animal_id"] == animal)
            sd_h = float(np.nanstd(df.loc[elig_a, "sub_neu_H_mm"]))
            if np.isfinite(sd_h) and sd_h > 1e-8:
                hz = (sa["sub_neu_H_mm"].to_numpy(dtype=np.float64) - float(np.nanmean(df.loc[elig_a, "sub_neu_H_mm"]))) / sd_h
                extra = [np.log1p(np.nan_to_num(sa["sub_neu_n"].to_numpy(dtype=np.float64), nan=0.0))[:, None]]
                er = evaluate_ecotone_feature(sa, hz, sa["d"].to_numpy(), "region_local_xyz", extra_covs=extra, n_boot=0)
                if er:
                    ent_quad_loc.append(er["quad_d2_coef"])
                    ent_band_loc.append(er["band_coef"])

        # Laminar metrics for this ICA component
        lam = compute_laminar_metrics_for_mask(df, eligible, sdf, std_sc, PRIMARY_ANIMALS, n_boot=0)
        pl_df = pd.DataFrame(lam["per_layer"])
        int_df = pd.DataFrame(lam["interaction"])
        sh_df = pd.DataFrame(lam["shift"])

        l23_loc = pl_df[(pl_df["layer_grp"] == "L2/3") & (pl_df["spec"] == "region_local_xyz")]["coef"].mean() if len(pl_df) else np.nan
        l5_loc = pl_df[(pl_df["layer_grp"] == "L5") & (pl_df["spec"] == "region_local_xyz")]["coef"].mean() if len(pl_df) else np.nan
        l6_loc = pl_df[(pl_df["layer_grp"] == "L6") & (pl_df["spec"] == "region_local_xyz")]["coef"].mean() if len(pl_df) else np.nan
        dbeta_23_5 = int_df[(int_df["contrast"] == "L2/3_minus_L5") & (int_df["spec"] == "region_local_xyz")]["delta_slope"].mean() if len(int_df) else np.nan
        du0_23_5 = sh_df[sh_df["contrast"] == "L2/3_minus_L5"]["delta_u0"].mean() if len(sh_df) else np.nan
        dd05_23_5 = sh_df[sh_df["contrast"] == "L2/3_minus_L5"]["delta_d05_mm"].mean() if len(sh_df) else np.nan

        if len(pl_df):
            pl_df["component"] = comp
            comp_laminar_rows.append(pl_df)

        comp_rows.append({
            "component": comp,
            "n_inside_bins_primary3": int(in_mask.sum()),
            "top_regions": top_str,
            "mean_hierarchy_proxy": float(h_vals.mean()),
            "mean_sensory_frac": float(s_vals.mean()),
            "mean_assoc_ctrl_frac": float(a_vals.mean()),
            "L4_granular_frac": l4_frac,
            "midline_DMN_core_frac": midline_frac,
            "primary_sensory_frac": primary_sens_frac,
            "slope_std_global": float(np.mean(slopes_std_glob)) if slopes_std_glob else np.nan,
            "slope_bal_global": float(np.mean(slopes_bal_glob)) if slopes_bal_glob else np.nan,
            "slope_std_local": float(np.mean(slopes_std_loc)) if slopes_std_loc else np.nan,
            "slope_bal_local": float(np.mean(slopes_bal_loc)) if slopes_bal_loc else np.nan,
            "L23_slope_local": float(l23_loc),
            "L5_slope_local": float(l5_loc),
            "L6_slope_local": float(l6_loc),
            "delta_beta_L23_minus_L5_local": float(dbeta_23_5),
            "delta_u0_L23_minus_L5": float(du0_23_5),
            "delta_d05_L23_minus_L5_mm": float(dd05_23_5),
            "neu_entropy_quad_d2_local": float(np.mean(ent_quad_loc)) if ent_quad_loc else np.nan,
            "neu_entropy_band_local": float(np.mean(ent_band_loc)) if ent_band_loc else np.nan,
        })

    comp_df = pd.DataFrame(comp_rows)
    comp_lam_df = pd.concat(comp_laminar_rows, ignore_index=True) if comp_laminar_rows else pd.DataFrame()
    return {
        "ica5_summary": comp_df,
        "ica5_per_layer": comp_lam_df,
    }


# ---------------------------------------------------------------------------
# Matched-Retraining 200-Surrogate Spatial Null for Steps 1, 2, 3
# ---------------------------------------------------------------------------
def run_microstructure_spatial_null(
    df: pd.DataFrame,
    eligible: np.ndarray,
    scorer: wf.FastLOAORidgeScorer,
    real_comp0_mask: np.ndarray,
    obs_metrics: Dict[str, float],
    n_null: int = N_NULL,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("=== Running %d matched-retraining spatial null surrogates for Steps 1-3 ===", n_null)
    cortical_shell = wf.build_cortical_shell_mask(df, eligible, real_comp0_mask.shape)
    real_sdf_vol = distance_transform_edt(~real_comp0_mask, sampling=(0.1, 0.1, 0.1))
    real_sdf_vol -= distance_transform_edt(real_comp0_mask, sampling=(0.1, 0.1, 0.1))
    target_edge_frac = float(np.mean(np.abs(real_sdf_vol[cortical_shell]) <= WINDOW_MM))
    sigma_vox, target_vol_frac = wf.calibrate_surrogate_sigma(
        real_mask=real_comp0_mask,
        cortical_shell=cortical_shell,
        target_edge_frac=target_edge_frac,
        seed=seed,
    )

    xyz_all = df[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    anim_idx = {a: np.where(eligible & (df["animal_id"].to_numpy() == a))[0] for a in PRIMARY_ANIMALS}

    # Pre-standardize neuronal & total entropy per animal
    ent_all_z = np.full(len(df), np.nan)
    ent_neu_z = np.full(len(df), np.nan)
    for a in PRIMARY_ANIMALS:
        idx = anim_idx[a]
        for col, arr in (("sub_all_H_mm", ent_all_z), ("sub_neu_H_mm", ent_neu_z)):
            vals = df.iloc[idx][col].to_numpy(dtype=np.float64)
            sd = float(np.nanstd(vals))
            if np.isfinite(sd) and sd > 1e-8:
                arr[idx] = (vals - float(np.nanmean(vals))) / sd

    draw_rows = []
    for m in range(n_null):
        noise = rng.standard_normal(cortical_shell.shape)
        field = gaussian_filter(noise, sigma=sigma_vox)
        field = 0.5 * (field + field[:, :, ::-1])
        thresh = float(np.quantile(field[cortical_shell], 1.0 - target_vol_frac))
        surr_mask = (field >= thresh) & cortical_shell

        _, surr_sdf = wf.compute_signed_edt_and_sample(surr_mask, xyz_all)
        surr_labels = np.where(np.isfinite(surr_sdf), (surr_sdf < 0.0).astype(np.float64), np.nan)
        _, std_sc = scorer.fit_predict_loao(surr_labels)

        # Evaluate Step 1 (region_balanced local/global, midline core local, excluding motor local),
        # Step 2 (L2/3 slope, L5 slope, L2/3-L5 delta_slope local, delta_u0),
        # Step 3 (all & neuronal entropy quad_d2 and band local)
        m_vals: Dict[str, List[float]] = {k: [] for k in obs_metrics.keys()}

        for a in PRIMARY_ANIMALS:
            idx = anim_idx[a]
            sdf_a = surr_sdf[idx]
            in_w = np.isfinite(sdf_a) & (np.abs(sdf_a) <= WINDOW_MM) & np.isfinite(std_sc[idx])
            if in_w.sum() < 40:
                continue
            sel = idx[in_w]
            sa = df.iloc[sel]
            y_a = std_sc[sel]
            d_a = surr_sdf[sel]

            # Step 1: region_balanced (global & local) and Midline_DMN_Core (local) and Excl_Motor (local)
            prepped = prep_stratum_subset(sa, y_a, d_a, "_stratum")
            if prepped is not None:
                sub_v, y_v, d_v, s_ids, b_ids = prepped
                rcnt = sub_v.groupby("major_region")["major_region"].transform("size").to_numpy(dtype=np.float64)
                w_bal = (1.0 / rcnt) * (len(rcnt) / np.sum(1.0 / rcnt))
                for sp, k_bal in (("global_xyz", "step1_region_balanced_global"), ("region_local_xyz", "step1_region_balanced_local")):
                    des = np.column_stack([d_v, build_cov_matrix(sub_v, sp)])
                    r = fit_fe_ols_general(des, y_v, s_ids, b_ids, obs_weights=w_bal, n_boot=0)
                    if r:
                        m_vals[k_bal].append(r["coef"])

            # Excl motor local
            sm = sa["interface_grp"].to_numpy() != "Motor_MOs_MOp"
            if sm.sum() >= 30:
                p_ex = prep_stratum_subset(sa.iloc[sm], y_a[sm], d_a[sm], "_stratum")
                if p_ex is not None:
                    sv, yv, dv, si, bi = p_ex
                    r = fit_fe_ols_general(np.column_stack([dv, build_cov_matrix(sv, "region_local_xyz")]), yv, si, bi, n_boot=0)
                    if r:
                        m_vals["step1_excl_motor_local"].append(r["coef"])

            # Midline core local
            mc = sa["interface_grp"].to_numpy() == "Midline_DMN_Core"
            if mc.sum() >= 30:
                p_mc = prep_stratum_subset(sa.iloc[mc], y_a[mc], d_a[mc], "_stratum")
                if p_mc is not None:
                    sv, yv, dv, si, bi = p_mc
                    r = fit_fe_ols_general(np.column_stack([dv, build_cov_matrix(sv, "region_local_xyz")]), yv, si, bi, n_boot=0)
                    if r:
                        m_vals["step1_midline_core_local"].append(r["coef"])

            # Step 3: entropy peaking (all & neuronal, region_local_xyz)
            ea = evaluate_ecotone_feature(sa, ent_all_z[sel], d_a, "region_local_xyz", n_boot=0)
            if ea:
                m_vals["step3_all_entropy_quad_d2_local"].append(ea["quad_d2_coef"])
                m_vals["step3_all_entropy_band_local"].append(ea["band_coef"])
            extra_n = [np.log1p(np.nan_to_num(sa["sub_neu_n"].to_numpy(dtype=np.float64), nan=0.0))[:, None]]
            en = evaluate_ecotone_feature(sa, ent_neu_z[sel], d_a, "region_local_xyz", extra_covs=extra_n, n_boot=0)
            if en:
                m_vals["step3_neu_entropy_quad_d2_local"].append(en["quad_d2_coef"])
                m_vals["step3_neu_entropy_band_local"].append(en["band_coef"])

        # Step 2 laminar metrics on this surrogate
        lam = compute_laminar_metrics_for_mask(df, eligible, surr_sdf, std_sc, PRIMARY_ANIMALS, n_boot=0)
        pl_df = pd.DataFrame(lam["per_layer"])
        int_df = pd.DataFrame(lam["interaction"])
        sh_df = pd.DataFrame(lam["shift"])
        if len(pl_df):
            for lg, key in (("L2/3", "step2_L23_slope_local"), ("L5", "step2_L5_slope_local"), ("L6", "step2_L6_slope_local")):
                vals = pl_df[(pl_df["layer_grp"] == lg) & (pl_df["spec"] == "region_local_xyz")]["coef"].tolist()
                m_vals[key].extend(vals)
        if len(int_df):
            for ct, key in (("L2/3_minus_L5", "step2_delta_beta_L23_minus_L5_local"), ("L2/3_minus_L6", "step2_delta_beta_L23_minus_L6_local")):
                vals = int_df[(int_df["contrast"] == ct) & (int_df["spec"] == "region_local_xyz")]["delta_slope"].tolist()
                m_vals[key].extend(vals)
        if len(sh_df):
            vals = sh_df[sh_df["contrast"] == "L2/3_minus_L5"]["delta_u0"].dropna().tolist()
            m_vals["step2_delta_u0_L23_minus_L5"].extend(vals)

        row = {"null_id": m, "sigma_vox": sigma_vox}
        for k, vlist in m_vals.items():
            # Require at least 2 of 3 primary animals for interface/shift metrics, 3 for global
            req = 2 if ("midline" in k or "delta_u0" in k) else 3
            row[k] = float(np.mean(vlist)) if len(vlist) >= req else np.nan
        draw_rows.append(row)

        if (m + 1) % 25 == 0 or (m + 1) == n_null:
            logger.info("Completed %d / %d microstructure spatial nulls", m + 1, n_null)

    draws_df = pd.DataFrame(draw_rows)
    sum_rows = []
    for k, obs in obs_metrics.items():
        nv = draws_df[k].dropna().to_numpy(dtype=np.float64)
        if len(nv) == 0 or not np.isfinite(obs):
            continue
        p_two = float((1 + np.sum(np.abs(nv) >= abs(obs))) / (len(nv) + 1))
        p_neg = float((1 + np.sum(nv <= obs)) / (len(nv) + 1))
        p_pos = float((1 + np.sum(nv >= obs)) / (len(nv) + 1))
        sum_rows.append({
            "metric": k,
            "n_valid_nulls": int(len(nv)),
            "sigma_vox": sigma_vox,
            "obs_primary3_mean": float(obs),
            "null_mean": float(np.mean(nv)),
            "null_sd": float(np.std(nv)),
            "null_q025": float(np.percentile(nv, 2.5)),
            "null_q975": float(np.percentile(nv, 97.5)),
            "p_emp_two_sided": p_two,
            "p_emp_one_sided_neg": p_neg,
            "p_emp_one_sided_pos": p_pos,
        })
    return draws_df, pd.DataFrame(sum_rows)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, genes, eligible, masks = load_full_dataset()
    scorer = wf.FastLOAORidgeScorer(df, genes, eligible, ridge_alpha=100.0)
    _, y_std_comp0 = scorer.fit_predict_loao(df["comp_0_inside"].to_numpy(dtype=np.float64))

    # Step 1
    s1 = run_step1(df, eligible, y_std_comp0)
    s1["audit"].to_csv(OUT_DIR / "step1_01_boundary_anatomy_audit.csv", index=False)
    s1["interface_shares"].to_csv(OUT_DIR / "step1_02_interface_shares_primary3.csv", index=False)
    s1["by_animal"].to_csv(OUT_DIR / "step1_03_interface_and_balanced_slopes_by_animal.csv", index=False)
    s1["primary3_summary"].to_csv(OUT_DIR / "step1_04_interface_and_balanced_slopes_summary.csv", index=False)

    # Step 2
    s2 = run_step2(df, eligible, y_std_comp0)
    s2["per_layer_by_animal"].to_csv(OUT_DIR / "step2_01_laminar_slopes_by_animal.csv", index=False)
    s2["per_layer_summary"].to_csv(OUT_DIR / "step2_02_laminar_slopes_summary.csv", index=False)
    s2["interaction_by_animal"].to_csv(OUT_DIR / "step2_03_laminar_interaction_by_animal.csv", index=False)
    s2["interaction_summary"].to_csv(OUT_DIR / "step2_04_laminar_interaction_summary.csv", index=False)
    s2["shift_by_animal"].to_csv(OUT_DIR / "step2_05_laminar_shift_by_animal.csv", index=False)
    s2["shift_summary"].to_csv(OUT_DIR / "step2_06_laminar_shift_summary.csv", index=False)
    s2["cell_grad_by_animal"].to_csv(OUT_DIR / "step2_07_cell_composition_gradients_by_animal.csv", index=False)
    s2["cell_grad_summary"].to_csv(OUT_DIR / "step2_08_cell_composition_gradients_summary.csv", index=False)

    # Step 3
    s3 = run_step3(df, eligible, genes)
    s3["ecotone_by_animal"].to_csv(OUT_DIR / "step3_01_ecotone_entropy_by_animal.csv", index=False)
    s3["ecotone_summary"].to_csv(OUT_DIR / "step3_02_ecotone_entropy_summary.csv", index=False)
    s3["gene_peaking_by_animal"].to_csv(OUT_DIR / "step3_03_gene131_peaking_by_animal.csv", index=False)
    s3["gene_peaking_summary"].to_csv(OUT_DIR / "step3_04_gene131_peaking_summary.csv", index=False)

    # Step 4
    s4 = run_step4(df, eligible, scorer)
    s4["ica5_summary"].to_csv(OUT_DIR / "step4_01_ica5_boundary_hierarchy_summary.csv", index=False)
    s4["ica5_per_layer"].to_csv(OUT_DIR / "step4_02_ica5_per_layer_slopes.csv", index=False)

    # Gather observed primary-3 means for 200-surrogate spatial null test
    def _get(df_in, cond, col):
        sub = df_in.loc[cond, col]
        return float(sub.iloc[0]) if len(sub) else np.nan

    s1s = s1["primary3_summary"]
    s2p = s2["per_layer_summary"]
    s2i = s2["interaction_summary"]
    s2sh = s2["shift_summary"]
    s3e = s3["ecotone_summary"]

    obs_metrics = {
        "step1_region_balanced_global": _get(s1s, (s1s["group"] == "ALL_region_balanced") & (s1s["spec"] == "global_xyz"), "mean_slope_sd_per_mm"),
        "step1_region_balanced_local": _get(s1s, (s1s["group"] == "ALL_region_balanced") & (s1s["spec"] == "region_local_xyz"), "mean_slope_sd_per_mm"),
        "step1_excl_motor_local": _get(s1s, (s1s["group"] == "ALL_excluding_Motor") & (s1s["spec"] == "region_local_xyz"), "mean_slope_sd_per_mm"),
        "step1_midline_core_local": _get(s1s, (s1s["group"] == "Midline_DMN_Core") & (s1s["spec"] == "region_local_xyz"), "mean_slope_sd_per_mm"),
        "step2_L23_slope_local": _get(s2p, (s2p["layer_grp"] == "L2/3") & (s2p["spec"] == "region_local_xyz"), "mean_slope"),
        "step2_L5_slope_local": _get(s2p, (s2p["layer_grp"] == "L5") & (s2p["spec"] == "region_local_xyz"), "mean_slope"),
        "step2_L6_slope_local": _get(s2p, (s2p["layer_grp"] == "L6") & (s2p["spec"] == "region_local_xyz"), "mean_slope"),
        "step2_delta_beta_L23_minus_L5_local": _get(s2i, (s2i["contrast"] == "L2/3_minus_L5") & (s2i["spec"] == "region_local_xyz"), "mean_delta_slope"),
        "step2_delta_beta_L23_minus_L6_local": _get(s2i, (s2i["contrast"] == "L2/3_minus_L6") & (s2i["spec"] == "region_local_xyz"), "mean_delta_slope"),
        "step2_delta_u0_L23_minus_L5": _get(s2sh, s2sh["contrast"] == "L2/3_minus_L5", "mean_delta_u0"),
        "step3_all_entropy_quad_d2_local": _get(s3e, (s3e["feature"] == "sub_all_H_mm") & (s3e["spec"] == "region_local_xyz"), "mean_quad_d2"),
        "step3_all_entropy_band_local": _get(s3e, (s3e["feature"] == "sub_all_H_mm") & (s3e["spec"] == "region_local_xyz"), "mean_band_coef"),
        "step3_neu_entropy_quad_d2_local": _get(s3e, (s3e["feature"] == "sub_neu_H_mm") & (s3e["spec"] == "region_local_xyz"), "mean_quad_d2"),
        "step3_neu_entropy_band_local": _get(s3e, (s3e["feature"] == "sub_neu_H_mm") & (s3e["spec"] == "region_local_xyz"), "mean_band_coef"),
    }

    draws_df, null_sum_df = run_microstructure_spatial_null(
        df=df,
        eligible=eligible,
        scorer=scorer,
        real_comp0_mask=masks["comp_0"],
        obs_metrics=obs_metrics,
        n_null=N_NULL,
        seed=SEED,
    )
    draws_df.to_csv(OUT_DIR / "step1to3_spatial_null_draws_200.csv", index=False)
    null_sum_df.to_csv(OUT_DIR / "step1to3_spatial_null_summary_200.csv", index=False)

    meta = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_boot": N_BOOT,
        "n_null": N_NULL,
        "window_mm": WINDOW_MM,
        "seed": SEED,
        "output_dir": str(OUT_DIR),
    }
    (OUT_DIR / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("ALL STEPS 1-4 COMPLETE in %.1f s! Outputs in %s", time.time() - t0, OUT_DIR)


if __name__ == "__main__":
    main()
