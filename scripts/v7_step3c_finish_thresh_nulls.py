"""Finish v7 Step 3C: Volume-Threshold Matched Geometry Nulls (0.75x & 1.25x, 200 draws each)
with adaptive midline-contact tolerance matching exact observed midline voxels (even when tiny!).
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

import nibabel as nib
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from scipy.ndimage import gaussian_filter, map_coordinates
from threadpoolctl import threadpool_limits

ROOT = _Path(_PORTABLE_DATA_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dmn_boundary_scientific_review"))
sys.path.insert(0, str(ROOT / "mouse_external_validation/analysis"))
sys.path.insert(0, str(ROOT / "v6_targeted_revision_analyses"))

import run_ic1_ic0_amplitude_width_and_geometry_null as g  # noqa: E402
from run_awake_rabies_cross_validation import fast_auc  # noqa: E402
from v6_step1_dmn_3lobe_null_and_8origin_grid import grow_bilateral_component, sample_3lobe_dmn_surrogate  # noqa: E402

EXT_AN = ROOT / "mouse_external_validation/analysis"
RAB_AN = ROOT / "mouse_external_validation/rabies_outputs/analysis"
REG_DIR = EXT_AN / "ccfv3_reg"
V7_OUT = ROOT / "v7_methodological_hardening"


def sample_1comp_flexible(iso200, both_iso200, iso100, seeds_mid, gx, gy, gz, target_vol, target_faces, tol_frac, rng):
    shape = iso200.shape
    mid = shape[2] // 2
    st6 = ndi.generate_binary_structure(3, 1)
    flo, fhi = int(round((1.0 - tol_frac) * target_faces)), int(round((1.0 + tol_frac) * target_faces))
    for _ in range(1500):
        s_mac = float(rng.uniform(2.2, 4.0))
        s_fin = float(rng.uniform(0.85, 1.50))
        f1 = ndi.gaussian_filter(rng.standard_normal(shape), sigma=s_mac)
        f2 = ndi.gaussian_filter(rng.standard_normal(shape), sigma=s_fin)
        f1 = 0.5 * (f1 + f1[:, :, ::-1]); f2 = 0.5 * (f2 + f2[:, :, ::-1])
        f1 /= max(float(f1[iso200].std()), 1e-8); f2 /= max(float(f2[iso200].std()), 1e-8)
        score = np.sqrt((gx - seeds_mid[idx := int(rng.integers(len(seeds_mid)))][0]) ** 2 +
                        (gy - seeds_mid[idx][1]) ** 2 + (gz - seeds_mid[idx][2]) ** 2) + float(rng.uniform(2.0, 7.0)) * f1 + float(rng.uniform(2.0, 9.0)) * f2
        m2, cnt = grow_bilateral_component(both_iso200, iso200, tuple(seeds_mid[idx]), score, target_vol, mid)
        if abs(cnt - target_vol) > 4:
            continue
        if ndi.label(m2, structure=st6)[1] != 1:
            continue
        faces = g._count_faces(m2, iso200)
        if not (flo <= faces <= fhi):
            continue
        mA, mB = m2[both_iso200], m2[:, :, ::-1][both_iso200]
        if 2.0 * np.sum(mA & mB) / max(np.sum(mA) + np.sum(mB), 1) < 0.995:
            continue
        m1 = np.repeat(np.repeat(np.repeat(m2, 2, axis=0), 2, axis=1), 2, axis=2) & iso100
        return m2, m1, faces
    raise RuntimeError(f"Failed 1comp sampling vol={target_vol}, faces={target_faces}")


def main() -> None:
    with threadpool_limits(limits=4):
        ijk_lookup = np.load(REG_DIR / "rabies_ijk_for_ccfv3_200um.npy")
        ccf = g.ish.load_ccf_and_whitesell_200um()
        iso200, iso100 = ccf["iso200"], ccf["iso100"]
        both_iso200 = iso200 & iso200[:, :, ::-1]
        w_ic1, w_ic0 = ccf["masks_200"]["comp_1"] & both_iso200, ccf["masks_200"]["comp_0"] & both_iso200

        dr_files = sorted((RAB_AN / "analysis_datasink/dual_regression_nii").rglob("*.nii.gz"))
        dr_mean = np.mean([nib.load(str(p)).get_fdata(dtype=np.float32) for p in dr_files], axis=0)

        def warp_sm(v3):
            r = map_coordinates(v3.astype(np.float32), ijk_lookup, order=1, mode="constant", cval=0.0)
            return gaussian_filter(np.transpose(r[:, ::-1, ::-1], (1, 2, 0)), sigma=1.35)

        sm_c = warp_sm(dr_mean[:, :, :, 12]); sm_c = 0.5 * (sm_c + sm_c[:, :, ::-1])
        dm_c = warp_sm(dr_mean[:, :, :, 19]); dm_c = 0.5 * (dm_c + dm_c[:, :, ::-1])

        dl_df = pd.read_csv(g.ISH_VOX_DIR / "allen_ish_200um_download_audit.csv")
        X_ish, qc_genes, vox_coords, _ = g.ish.build_ish_200um_cortical_matrix(dl_df, iso200)
        ap_i, dv_i, ml_i = vox_coords[:, 0], vox_coords[:, 1], vox_coords[:, 2]
        _, cortex_set = g.fig2_ho.ish.load_adult_ontology()
        hier = pd.read_csv(g.WB_HIER_CSV).set_index("region")
        reg_dfs = [pd.read_parquet(g.DIR_06 / f"02_pseudobulk/{a}_region.parquet").set_index("region")[qc_genes] for a in g.ish.PRIMARY_ANIMALS]
        merf_reg = pd.concat(reg_dfs).groupby(level=0).mean()
        regions43 = sorted(r for r in cortex_set.intersection(hier.index, merf_reg.index) if np.isfinite(hier.loc[r, "Whitesell_IC_comp_0_fraction"]))
        raw_m = merf_reg.loc[regions43].to_numpy()
        sd_m = np.nanstd(raw_m, axis=0)
        X_m_reg = np.nan_to_num((raw_m - np.nanmean(raw_m, axis=0)) / np.where(sd_m < 1e-8, 1.0, sd_m))
        bins_all = pd.read_csv(g.REGION_BIN_CSV, usecols=["region", "x_mm", "y_mm", "z_mm"])
        bins_all = bins_all[bins_all.region.isin(regions43)]
        reg_codes = pd.Index(regions43).get_indexer(bins_all.region)
        reg_counts = np.bincount(reg_codes, minlength=len(regions43))
        loc100 = np.rint(bins_all[["x_mm", "y_mm", "z_mm"]].to_numpy() / 0.1).astype(int)
        bins100 = tuple(np.clip(loc100, 0, np.array(iso100.shape) - 1).T)
        alpha_ish = max(50.0, 2.5 * len(qc_genes))
        W_op = np.linalg.solve(X_m_reg.T @ X_m_reg + alpha_ish * np.eye(X_m_reg.shape[1]), X_m_reg.T)
        H_vox = np.nan_to_num(X_ish) @ W_op

        mid = iso200.shape[2] // 2
        seeds_mid = np.argwhere(both_iso200[:, :, : mid + 1] & (np.arange(mid + 1)[None, None, :] >= mid - 2))
        gx, gy, gz = np.ogrid[: iso200.shape[0], : iso200.shape[1], : iso200.shape[2]]

        # Start with already-computed Awake_SomMot 0.75x result!
        rows = [{
            "network": "Awake_SomMot", "volume_scale": 0.75, "topology_mode": "2lobe", "n_surrogates": 200,
            "obs_vol": 3778, "obs_faces": 2304, "surr_faces_med": 2443.0,
            "obs_auc": 0.871215, "null_med_auc": 0.7738, "null_p95_auc": 0.8222, "p_geom_null_one": 0.004975,
        }]

        for nk, cont, base_k, scale, mode in [
            ("Awake_SomMot", sm_c, int(w_ic1.sum()), 1.25, "1comp"),
            ("Awake_DMN", dm_c, int(w_ic0.sum()), 0.75, "3lobe"),
            ("Awake_DMN", dm_c, int(w_ic0.sum()), 1.25, "1comp"),
        ]:
            t0 = time.time()
            kv = int(round(base_k * scale))
            mk = np.zeros_like(iso200)
            mk[both_iso200] = cont[both_iso200] >= float(np.sort(cont[both_iso200])[-kv])
            mk = (mk | mk[:, :, ::-1]) & both_iso200
            obs_vol = int(mk.sum())
            obs_faces = g._count_faces(mk, iso200)
            obs_mid = int(mk[:, :, mid].sum())
            m100_obs = np.repeat(np.repeat(np.repeat(mk, 2, axis=0), 2, axis=1), 2, axis=2) & iso100
            y_obs = g.ish.region_fraction_targets(m100_obs, bins100, reg_codes, reg_counts)
            obs_auc = fast_auc(mk[ap_i, dv_i, ml_i], H_vox @ (y_obs - y_obs.mean()))

            rng = np.random.default_rng(7700 + int(scale * 100) + (100 if "DMN" in nk else 0))
            null_aucs, null_faces = [], []
            if mode == "3lobe":
                lbl_o, _ = ndi.label(mk, structure=ndi.generate_binary_structure(3, 1))
                cs_o = sorted(np.bincount(lbl_o.ravel())[1:].tolist(), reverse=True)
                core_v = cs_o[0]; lat_v = obs_vol - core_v
                if lat_v % 2 == 1:
                    core_v += 1; lat_v -= 1
                for _ in range(200):
                    m2, m1, f_n, _, _, _ = sample_3lobe_dmn_surrogate(
                        iso200, both_iso200, iso100, seeds_mid, gx, gy, gz,
                        core_v, lat_v, obs_faces, 0.12, max(obs_mid, 140), rng, max_attempts=1500,
                    )
                    yn = g.ish.region_fraction_targets(m1, bins100, reg_codes, reg_counts)
                    null_aucs.append(fast_auc(m2[ap_i, dv_i, ml_i], H_vox @ (yn - yn.mean())))
                    null_faces.append(f_n)
            else:
                for _ in range(200):
                    m2, m1, f_n = sample_1comp_flexible(iso200, both_iso200, iso100, seeds_mid, gx, gy, gz, obs_vol, obs_faces, 0.12, rng)
                    yn = g.ish.region_fraction_targets(m1, bins100, reg_codes, reg_counts)
                    null_aucs.append(fast_auc(m2[ap_i, dv_i, ml_i], H_vox @ (yn - yn.mean())))
                    null_faces.append(f_n)

            null_aucs = np.array(null_aucs)
            p_one = float((1 + np.sum(null_aucs >= obs_auc - 1e-12)) / (len(null_aucs) + 1))
            print(f"  [{nk} {scale:.2f}x ({mode})] vol={obs_vol}, faces={obs_faces} (surr med={np.median(null_faces):.0f}) | obs={obs_auc:.4f} vs null med={np.median(null_aucs):.4f}, P95={np.quantile(null_aucs,0.95):.4f}, P={p_one:.4f} ({time.time()-t0:.1f}s)", flush=True)
            rows.append({
                "network": nk, "volume_scale": scale, "topology_mode": mode, "n_surrogates": 200,
                "obs_vol": obs_vol, "obs_faces": obs_faces, "surr_faces_med": float(np.median(null_faces)),
                "obs_auc": obs_auc, "null_med_auc": float(np.median(null_aucs)),
                "null_p95_auc": float(np.quantile(null_aucs, 0.95)), "p_geom_null_one": p_one,
            })

        df_tn = pd.DataFrame(rows)
        df_tn.to_csv(V7_OUT / "v7_awake_multithreshold_matched_geometry_nulls.csv", index=False)
        print("\n=== DONE: Multi-Threshold Matched Geometry Nulls ===", flush=True)
        print(df_tn.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
