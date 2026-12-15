import os
"""Run the user's EDT workflow with equivalent cached block-bootstrap algebra."""

import os as _os, sys as _sys
from pathlib import Path as _Path
_CODE_ROOT = _Path(__file__).resolve().parents[1]
for _d in (_CODE_ROOT / 'lib', _CODE_ROOT / 'scripts'):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
_PORTABLE_DATA_ROOT = _os.environ.get('ALLEN_DATA_ROOT', str(_CODE_ROOT))


import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import run_dmn_centroid_edt_and_spatial_null as workflow


original_evaluate = workflow.evaluate_gradient_with_block_bootstrap


def bootstrap_primary(design, outcomes, stratum_ids, block_ids, counts):
    """Weighted within-stratum cross-products from pre-aggregated block sums."""
    n_strata = int(stratum_ids.max()) + 1
    n_blocks = counts.shape[1]
    p = design.shape[1]
    rows_per_stratum = np.bincount(stratum_ids)
    augmented = np.column_stack((design, outcomes))
    # Center first to avoid subtracting large raw-coordinate cross-products.
    for col in range(augmented.shape[1]):
        means = np.bincount(stratum_ids, weights=augmented[:, col]) / rows_per_stratum
        augmented[:, col] -= means[stratum_ids]
    k = augmented.shape[1]
    outer = np.zeros((n_blocks, k, k), dtype=np.float64)
    sums = np.zeros((n_blocks, n_strata, k + 1), dtype=np.float64)
    np.add.at(sums[:, :, 0], (block_ids, stratum_ids), 1.0)
    np.add.at(sums[:, :, 1:], (block_ids, stratum_ids), augmented)
    block_order = np.argsort(block_ids, kind="stable")
    split = np.r_[0, np.cumsum(np.bincount(block_ids, minlength=n_blocks))]
    for b in range(n_blocks):
        part = augmented[block_order[split[b] : split[b + 1]]]
        outer[b] = part.T @ part
    leading = np.empty((len(counts), outcomes.shape[1]))
    penalty = np.full(p, 1e-8)
    penalty[0] = 1e-12
    for start in range(0, len(counts), 32):
        stop = min(start + 32, len(counts))
        weights = counts[start:stop]
        totals = (weights @ sums.reshape(n_blocks, -1)).reshape(-1, n_strata, k + 1)
        totals_n = totals[:, :, :1]
        centered = totals[:, :, 1:] / np.sqrt(np.maximum(totals_n, 1.0))
        cross = (weights @ outer.reshape(n_blocks, -1)).reshape(-1, k, k)
        within = cross - centered.transpose(0, 2, 1) @ centered
        gram = within[:, :p, :p]
        diag = np.arange(p)
        gram[:, diag, diag] += penalty
        leading[start:stop] = np.linalg.solve(gram, within[:, :p, p:])[:, 0, :]
    return leading


def evaluate_cached(sub, y_raw, y_std, signed_d, spec, n_boot, seed):
    point = original_evaluate(sub, y_raw, y_std, signed_d, spec, n_boot=0, seed=seed)
    if not point or not n_boot:
        return point
    valid = np.isfinite(y_raw) & np.isfinite(y_std) & np.isfinite(signed_d)
    selection = np.flatnonzero(valid)
    strata = sub.iloc[selection]["_stratum"]
    selection = selection[strata.isin(strata.value_counts().loc[lambda n: n >= 2].index).to_numpy()]
    frame = sub.iloc[selection]
    dist = signed_d[selection]
    xyz = frame[["x_mm", "y_mm", "z_mm"]].to_numpy(float)
    purity = frame[["major_region_fraction", "major_layer_fraction"]].to_numpy(float)
    columns = [dist, xyz, purity, np.log1p(frame["n_cells"].to_numpy(float))]
    if spec != "global_xyz":
        regions = frame["major_region"].astype(str).to_numpy()
        names, sizes = np.unique(regions, return_counts=True)
        columns.extend((regions == r)[:, None] * xyz for r in names[sizes >= 10][1:])
    if spec == "rdd_region_local_xyz":
        inside = (dist < 0).astype(float)
        columns[:1] = [inside, dist, inside * dist]
    design = np.column_stack(columns)
    _, stratum_ids = np.unique(frame["_stratum"].to_numpy(), return_inverse=True)
    blocks, block_ids = np.unique(frame["block_key"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=n_boot).astype(float)
    samples = bootstrap_primary(design, np.column_stack((y_raw[selection], y_std[selection])), stratum_ids, block_ids, counts)
    (raw_lo, std_lo), (raw_hi, std_hi) = np.percentile(samples, [2.5, 97.5], axis=0)
    point.update(raw_ci_low=float(raw_lo), raw_ci_high=float(raw_hi), std_ci_low=float(std_lo), std_ci_high=float(std_hi),
                 p_boot_two_sided=min(1.0, 2.0 * min(float(np.mean(samples[:, 1] <= 0)), float(np.mean(samples[:, 1] >= 0)))))
    return point


def check_against_original(root: Path) -> None:
    genes = workflow.load_gene_whitelist(root / workflow.DEFAULT_WHITELIST_REL)
    data = workflow.load_merged_animal_data(root / workflow.DEFAULT_PSEUDOBULK_REL, root / workflow.DEFAULT_CELL_INDEX_REL,
                                          root / workflow.DEFAULT_UNIFIED_CSV_REL, genes, workflow.ALL_ANIMALS)
    data["_stratum"] = data[["major_region", "major_layer", "hemi"]].astype(str).agg("|".join, axis=1)
    valid = (data.isocortex_fraction >= .8) & (data.major_region_fraction >= .8) & (data.major_layer_fraction >= .7) & (data.major_layer != "nonlaminar") & (data.n_cells >= 5)
    worst = 0.0
    checked = 0
    for animal in workflow.ALL_ANIMALS:
        keep = valid & data.animal_id.eq(animal) & data.fmri_signed_distance_to_boundary_mm.abs().le(.6)
        sub = data.loc[keep]
        if len(sub) < 30:
            continue
        dist = sub.fmri_signed_distance_to_boundary_mm.to_numpy(float)
        y = sub.dmn_molecular_axis.to_numpy(float)
        z = (y - np.mean(y)) / np.std(y)
        for spec in ("global_xyz", "region_local_xyz", "rdd_region_local_xyz"):
            a = original_evaluate(sub, y, z, dist, spec, 72, 42)
            b = evaluate_cached(sub, y, z, dist, spec, 72, 42)
            assert a.keys() == b.keys()
            if a:
                for key in a:
                    np.testing.assert_allclose(a[key], b[key], rtol=1e-6, atol=1e-7, err_msg=f"{animal} {spec} {key}")
                    if np.isfinite(a[key]):
                        worst = max(worst, abs(a[key] - b[key]))
                checked += 1
    if checked < 9:
        raise RuntimeError("Too few original/cached comparisons")
    print(f"Verified {checked} original/cached comparisons (B=72), maximum difference {worst:.3g}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    check_against_original(root)
    if args.validate_only:
        return
    output = root / workflow.DEFAULT_OUTPUT_REL.with_name("08_centroid_edt_and_spatial_null_cached")
    if output.exists():
        raise FileExistsError(output)
    workflow.evaluate_gradient_with_block_bootstrap = evaluate_cached
    sys.argv = [sys.argv[0], "--base-dir", str(root), "--output-dir", str(output)]
    workflow.main()


if __name__ == "__main__":
    main()
