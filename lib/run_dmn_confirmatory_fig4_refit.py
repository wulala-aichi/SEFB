import os
"""Refit the regional MERFISH-to-ISH transfer model on each Fig. 4 spatial surrogate.

Run from the project with Python 3.12. Uses cached ISH data only. The gene
panel, regional support and ridge penalty are conditional on the original
analysis. The genetic panel is not reselected for each surrogate target.
"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_CODE_ROOT = _Path(__file__).resolve().parents[1]
for _d in (_CODE_ROOT / 'lib', _CODE_ROOT / 'scripts'):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
_PORTABLE_DATA_ROOT = _os.environ.get('ALLEN_DATA_ROOT', str(_CODE_ROOT))


import logging
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

import run_5ica_allen_ish_and_sc_route1 as route
import run_allen_ish_independent_validation_35genes as ish


OUT = route.P0_DIR / "16_falsifiable_boundary_tests" / "04_fig4_refit"


def expression_matrix(table):
    values = table.to_numpy(dtype=float)
    sd = np.nanstd(values, axis=0)
    return np.nan_to_num((values - np.nanmean(values, axis=0)) / np.where(sd < 1e-8, 1.0, sd))


def unit_ranks(rows):
    ranks = rankdata(rows, axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    return ranks / np.linalg.norm(ranks, axis=1, keepdims=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids, cortex = ish.load_adult_ontology()
    atlas = pd.read_csv(ish.HIERARCHY_CSV).set_index("region")
    ref = pd.read_csv(route.OUT_DIR / "ica5_allen_ish_zeroshot_summary.csv").set_index(["domain", "component"])
    targets = pd.read_csv(route.OUT_DIR / "ish_qc_audit_Isocortex_CoronalOnly.csv").gene.tolist()
    donors = [pd.read_parquet(ish.PSEUDOBULK_DIR / f"{a}_region.parquet").set_index("region")[targets]
              for a in ish.PRIMARY_ANIMALS]
    merfish = sum(donors) / len(donors)
    shared = sorted(r for r in merfish.index.intersection(atlas.index)
                    if np.isfinite(atlas.loc[r, "Whitesell_IC_comp_0_fraction"])
                    and np.isfinite(atlas.loc[r, "x_mm_bin"]))
    cortical = [r for r in shared if r in cortex]
    domains = [("Isocortex_CoronalOnly", cortical, True), ("Isocortex_AllAdult", cortical, False),
               ("WholeBrain_AllAdult", shared, False)]
    results, draws = [], []
    for domain, regions, coronal in domains:
        # Some region/replicate combinations have no measurement. The source
        # aggregator leaves these as NaN and the coverage filters below use them.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
            expr, _, _ = route.aggregate_ish_from_cache(targets, regions, ids, coronal_only=coronal)
        genes = [g for g in expr if expr[g].notna().mean() >= 0.80 and np.nanstd(expr[g]) > 1e-8]
        regions = expr.index[expr[genes].notna().mean(axis=1) >= 0.75]
        xm = expression_matrix(merfish.loc[regions, genes])
        xi = expression_matrix(expr.loc[regions, genes])
        coords = atlas.loc[regions, ["x_mm_bin", "y_mm_bin", "z_mm_bin"]].to_numpy(dtype=float)
        alpha = max(50.0, 2.5 * len(genes))
        # For a centered target y, T @ y equals fitting Ridge in MERFISH
        # and applying those coefficients to ISH. Reuse the design solve.
        transfer = xi @ np.linalg.solve(xm.T @ xm + alpha * np.eye(len(genes)), xm.T)
        for idx, (cid, _, label_col) in enumerate(route.COMPS):
            target = atlas.loc[regions, label_col].to_numpy(dtype=float)
            seed = route.SEED + 97 * idx
            surrogates, moran, tau = ish.generate_sa_surrogates(target, coords, n_surr=route.N_SURR, seed=seed)
            real_pred = unit_ranks((transfer @ (target - target.mean()))[None, :])[0]
            obs = float(real_pred @ unit_ranks(target[None, :])[0])
            target_ranks = unit_ranks(surrogates)
            fixed = target_ranks @ real_pred
            surrogate_preds = (surrogates - surrogates.mean(axis=1, keepdims=True)) @ transfer.T
            refitted = (unit_ranks(surrogate_preds) * target_ranks).sum(axis=1)
            if not np.isfinite(refitted).all():
                raise ValueError(f"{domain}/{cid}: undefined surrogate correlation")
            n = len(refitted)
            fixed_p = (1 + (np.abs(fixed) >= abs(obs)).sum()) / (n + 1)
            # Equal Spearman coefficients can differ in their last floating-point
            # bit depending on the summation order. Count ties as extreme.
            refit_p = (1 + (np.abs(refitted) >= abs(obs) - 1e-12).sum()) / (n + 1)
            old = ref.loc[(domain, cid)]
            np.testing.assert_allclose([len(regions), len(genes), obs, fixed_p],
                                       [old.n_regions, old.n_genes, old.zeroshot_ish_fmri_rho, old.p_sa_two_sided],
                                       rtol=0, atol=1e-10)
            results.append(dict(domain=domain, component=cid, n_regions=len(regions), n_genes=len(genes),
                                alpha=alpha, n_null=n, seed=seed, rho=obs, fixed_p=fixed_p,
                                fixed_q=old.q_sa_two_within_domain, refit_p=refit_p,
                                refit_null_median=np.median(refitted), refit_null_p95=np.quantile(refitted, .95),
                                target_morans_i=moran, fitted_covariance_length_mm=tau))
            draws.append(pd.DataFrame(dict(domain=domain, component=cid, draw=np.arange(1, n + 1),
                                           fixed_rho=fixed, refit_rho=refitted)))
    result = pd.DataFrame(results)
    result["refit_q"] = result.groupby("domain", sort=False).refit_p.transform(lambda p: ish.bh_fdr(p.to_numpy()))
    pd.concat(draws, ignore_index=True).to_csv(OUT / "fig4_fixed_and_refit_draws.csv.gz", index=False)
    result.to_csv(OUT / "fig4_refit_summary.csv", index=False)
    print(result[["domain", "component", "rho", "fixed_p", "refit_p", "refit_q"]].to_string(index=False))


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    with threadpool_limits(limits=2):
        main()
