import os
"""Reproduce Fig. 2 regional transfer and test prediction in unseen cortical regions.

Run with the project's Python 3.12 environment from any working directory.
Inputs are the same cached regional tables as run_dmn_confirmatory_fig4_refit.py.
Both cortical ISH domains use the same 39 regions. The observed MERFISH gene
selection and full-domain expression-coverage filters are fixed for every fit.

Leave-one-block-out folds hold out whole 2 mm centroid cubes (CCF origin zero,
no buffer). Each fold uses its training regions to scale each assay separately
and estimate the intercept. Validation covers every region exactly once. The
surrogate maps are refitted within each fold. Two-sided plus-one probabilities
are BH-adjusted over the five components within each domain and design.
"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_CODE_ROOT = _Path(__file__).resolve().parents[1]
for _d in (_CODE_ROOT / 'lib', _CODE_ROOT / 'scripts'):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
_PORTABLE_DATA_ROOT = _os.environ.get('ALLEN_DATA_ROOT', str(_CODE_ROOT))


from pathlib import Path
import logging
import sys
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_dmn_confirmatory_fig4_refit as original

route = original.route
ish = original.ish


def standardized(values, training_rows):
    mean = np.nanmean(values[training_rows], axis=0)
    sd = np.nanstd(values[training_rows], axis=0)
    return np.nan_to_num((values - mean) / np.where(sd >= 1e-8, sd, 1.0))


def transfer_matrix(source, target, folds, alpha):
    """Map MERFISH training labels to ISH predictions, including each fold's intercept."""
    n_regions, n_genes = source.shape
    operator = np.zeros((n_regions, n_regions))
    all_rows = np.ones(n_regions, dtype=bool)
    splits = [(all_rows, all_rows)] if folds is None else [
        (folds != fold, folds == fold) for fold in np.unique(folds)
    ]
    for train, test in splits:
        xm = standardized(source, train)[train]
        xi = standardized(target, train)[test]
        weights = xi @ np.linalg.solve(xm.T @ xm + alpha * np.eye(n_genes), xm.T)
        # Center each training target then restore its training mean. This
        # linear operator also refits all of the alternative target maps.
        operator[np.ix_(test, train)] = weights + (1 - weights.sum(axis=1, keepdims=True)) / train.sum()
    return operator


def main():
    structure_ids, cortex = ish.load_adult_ontology()
    atlas = pd.read_csv(ish.HIERARCHY_CSV).set_index("region")
    candidates = pd.read_csv(route.OUT_DIR / "ish_qc_audit_Isocortex_CoronalOnly.csv").gene.tolist()
    donors = [pd.read_parquet(ish.PSEUDOBULK_DIR / f"{donor}_region.parquet")
              .set_index("region")[candidates] for donor in ish.PRIMARY_ANIMALS]
    merfish = sum(donors) / len(donors)
    eligible = sorted(region for region in merfish.index.intersection(atlas.index)
                      if region in cortex and np.isfinite(atlas.loc[region, "Whitesell_IC_comp_0_fraction"])
                      and np.isfinite(atlas.loc[region, "x_mm_bin"]))
    rows = []
    for domain, coronal in [("Isocortex_CoronalOnly", True), ("Isocortex_AllAdult", False)]:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
            expr, _, _ = route.aggregate_ish_from_cache(candidates, eligible, structure_ids, coronal_only=coronal)
        genes = [g for g in expr if expr[g].notna().mean() >= 0.80 and np.nanstd(expr[g]) > 1e-8]
        regions = expr.index[expr[genes].notna().mean(axis=1) >= 0.75]
        coords = atlas.loc[regions, ["x_mm_bin", "y_mm_bin", "z_mm_bin"]].to_numpy(dtype=float)
        cubes = np.floor(coords / 2).astype(int)
        _, block_labels, counts = np.unique(cubes, axis=0, return_inverse=True, return_counts=True)
        n_regions = len(regions)
        assert n_regions == 39 and len(counts) == 17
        source = merfish.loc[regions, genes].to_numpy(dtype=float)
        target = expr.loc[regions, genes].to_numpy(dtype=float)
        alpha = max(50.0, 2.5 * len(genes))
        designs = [
            ("same_regions_original", None, n_regions, n_regions, 1),
            ("leave_one_region_out", np.arange(n_regions), 1, 1, n_regions),
            ("leave_one_2mm_cube_out", block_labels, counts.min(), counts.max(), len(counts)),
        ]
        operators = {name: transfer_matrix(source, target, labels, alpha)
                     for name, labels, _, _, _ in designs}
        for i, (component, _, label) in enumerate(route.COMPS):
            y = atlas.loc[regions, label].to_numpy(dtype=float)
            seed = route.SEED + 97 * i
            surrogates, _, _ = ish.generate_sa_surrogates(y, coords, n_surr=route.N_SURR, seed=seed)
            target_rank = original.unit_ranks(y[None, :])
            surrogate_ranks = original.unit_ranks(surrogates)
            for name, _, n_min, n_max, n_folds in designs:
                operator = operators[name]
                rho = float((original.unit_ranks((operator @ y)[None, :]) * target_rank).sum())
                null = (original.unit_ranks(surrogates @ operator.T) * surrogate_ranks).sum(axis=1)
                assert np.isfinite(null).all()
                p = (1 + (np.abs(null) >= abs(rho) - 1e-12).sum()) / (len(null) + 1)
                rows.append(dict(domain=domain, design=name, component=component, n_regions=n_regions,
                                 n_genes=len(genes), alpha=alpha, n_folds=n_folds,
                                 min_test_regions=n_min, max_test_regions=n_max, n_2mm_cubes=len(counts),
                                 buffer_mm=0, fixed_original_gene_panel=True, n_surrogates=len(null),
                                 seed=seed, rho=rho, refit_p=p))
    result = pd.DataFrame(rows)
    result["refit_q"] = result.groupby(["domain", "design"]).refit_p.transform(
        lambda values: ish.bh_fdr(values.to_numpy()))
    published = pd.read_csv(original.OUT / "fig4_refit_summary.csv").set_index(["domain", "component"])
    baseline = result[result.design.eq("same_regions_original")].set_index(["domain", "component"])
    columns = ["n_regions", "n_genes", "alpha", "seed", "rho", "refit_p", "refit_q"]
    np.testing.assert_allclose(baseline[columns], published.loc[baseline.index, columns], rtol=0, atol=1e-10)
    result.to_csv(HERE / "fig2_regional_holdout.csv", index=False)
    print(result[result.component.eq("comp_1")][["domain", "design", "rho", "refit_p", "refit_q"]]
          .to_string(index=False))


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    with threadpool_limits(limits=1):
        main()
