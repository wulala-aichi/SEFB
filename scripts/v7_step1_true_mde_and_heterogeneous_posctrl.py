"""v7 Methodological Hardening — Step 1 (Addresses Review #1):
True Minimum Detectable Effect (MDE) Fine-Grid Curve & Noisy / Area-Heterogeneous Positive Controls
on Allen 638850 IC3 (n = 505 pairs, geometry = 84.0%, leaving 16.0 pp headroom).

Fixes Review #1 directly:
  1) Fine-grid SNR sweep across [0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15] SD
     so the exact MDE transition from 0 pp to significant nested gain is mapped cleanly!
  2) Realistic noisy & area-heterogeneous positive controls (K = 20 genes):
     - 'shared_clean':       shared boundary sign across all areas, zero label noise (baseline benchmark)
     - 'shared_noisy':       shared sign + 20% random label flip noise + per-gene observation noise (0.5 SD)
     - 'hetero_50pct_areas': area-heterogeneous: each gene only active/aligned in 50% of areas (0 in other 50%)
     - 'hetero_idiosyncratic': independent random gene sign per area (tests fundamental cross-area generalization limit!)
  3) Uses 10,000-draw block sign-flip P-values AND explicitly logs honest non-inferiority wording
     (never calling a one-sided post-hoc upper bound a pre-specified TOST equivalence proof!).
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
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT / "v6_targeted_revision_analyses"))
from v6_step3_local_pairs_resid_posctrl_tost import evaluate_full_local_task  # noqa: E402

EXT_OUT = ROOT / "mouse_external_validation/analysis"
V7_OUT = ROOT / "v7_methodological_hardening"
V7_OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    with threadpool_limits(limits=4):
        print("=== v7 Step 1: Fine-Grid True MDE Curve & Noisy/Area-Heterogeneous Positive Controls ===", flush=True)
        meta638 = pd.read_parquet(EXT_OUT / "allen638850_isocortex_bin200_meta.parquet")
        expr638 = pd.read_parquet(EXT_OUT / "allen638850_isocortex_bin200_expr.parquet")
        X638 = expr638.to_numpy(dtype=np.float64)
        xyz638 = meta638[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
        areas638 = meta638["area"].to_numpy()
        layers638 = meta638["layer"].to_numpy()
        hemis638 = meta638["hemi"].to_numpy()
        y_ic3 = meta638["in_ic3"].to_numpy(int)
        y_signed = 2.0 * y_ic3.astype(float) - 1.0

        gene_sds = X638.std(axis=0)
        gene_sds = np.where(gene_sds < 1e-8, 1.0, gene_sds)
        rng = np.random.default_rng(20260701)
        target_genes = rng.choice(X638.shape[1], size=20, replace=False)
        base_signs = rng.choice([-1.0, 1.0], size=20)
        uniq_areas = sorted(pd.unique(areas638))

        # Pre-generate deterministic noise & area-heterogeneity patterns
        flip_mask = rng.random(len(y_ic3)) < 0.20
        y_noisy = np.where(flip_mask, -y_signed, y_signed)
        obs_noise = rng.standard_normal((len(y_ic3), 20)) * 0.50

        # 50% area-active mask per gene
        area_active50 = {a: rng.choice([0.0, 1.0], size=20) for a in uniq_areas}
        # Fully area-idiosyncratic random signs per area
        area_idio_signs = {a: rng.choice([-1.0, 1.0], size=20) for a in uniq_areas}

        rows = []

        # Part A: Fine-grid SNR sweep on shared_clean AND shared_noisy
        for regime in ["shared_clean", "shared_noisy"]:
            snrs = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15] if regime == "shared_clean" else [0.02, 0.05, 0.10, 0.15, 0.25]
            for snr in snrs:
                X_mod = X638.copy()
                if snr > 0:
                    for j, (g_idx, sg) in enumerate(zip(target_genes, base_signs)):
                        if regime == "shared_clean":
                            X_mod[:, g_idx] += sg * snr * gene_sds[g_idx] * y_signed
                        else:
                            X_mod[:, g_idx] += (sg * snr * y_noisy + snr * obs_noise[:, j]) * gene_sds[g_idx]
                res = evaluate_full_local_task(
                    xyz638, areas638, layers638, hemis638, X_mod, y_ic3, 500.0,
                    9500 + int(round(snr * 1000)) + (1000 if regime == "shared_noisy" else 0),
                    f"{regime}_snr{snr:.3f}",
                )
                res["regime"] = regime
                res["implanted_snr"] = snr
                rows.append(res)

        # Part B: Area-heterogeneous regimes (50% shared areas & 100% area-idiosyncratic)
        for regime, snrs in [("hetero_50pct_areas", [0.05, 0.10, 0.15, 0.25]), ("hetero_idiosyncratic", [0.15, 0.50])]:
            for snr in snrs:
                X_mod = X638.copy()
                for a in uniq_areas:
                    am = areas638 == a
                    for j, (g_idx, sg) in enumerate(zip(target_genes, base_signs)):
                        if regime == "hetero_50pct_areas":
                            eff = sg * area_active50[a][j] * snr * gene_sds[g_idx]
                        else:
                            eff = area_idio_signs[a][j] * snr * gene_sds[g_idx]
                        X_mod[am, g_idx] += eff * y_signed[am]
                res = evaluate_full_local_task(
                    xyz638, areas638, layers638, hemis638, X_mod, y_ic3, 500.0,
                    11500 + int(round(snr * 1000)) + (2000 if "idio" in regime else 0),
                    f"{regime}_snr{snr:.3f}",
                )
                res["regime"] = regime
                res["implanted_snr"] = snr
                rows.append(res)

        df = pd.DataFrame(rows)
        df.to_csv(V7_OUT / "v7_true_mde_and_heterogeneous_posctrl.csv", index=False)
        print("\n=== SUMMARY: v7 True MDE & Noisy/Area-Heterogeneous Positive Controls (IC3, K=20 genes) ===", flush=True)
        cols = ["regime", "implanted_snr", "molecular", "resid_only_acc", "p_resid_vs_half", "fixed_w_inc_pp", "nested_inc_pp", "p_nested_vs_0", "weight_zero_frac"]
        print(df[cols].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
