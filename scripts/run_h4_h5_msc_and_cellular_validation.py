"""Human Extension Modules H4 & H5:
- H4: Midnight Scan Club (N=10 individuals + ses-func01/02 repeats on fsLR32k):
      individual vs group Yeo7 boundary divergence, within- vs between-subject
      test-retest reliability, and frozen AHBA molecular prediction of individual
      vs group boundaries (including discordant individual-deviation vertices).
- H5: Cellular-subclass & laminar biological validation using Jorstad 2023 (S1 vs M1
      across 24 subclasses), Wei 2025 (S1 L4 & L6b markers), and Maynard 2021
      (12 DLPFC Visium sections, laminar + WM variance decomposition).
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

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

EXT_ROOT = Path(__file__).resolve().parents[1]
DATA = EXT_ROOT / "data"
OUT = Path(__file__).resolve().parent
CACHE = OUT / "cache"


def load_cifti1_lh_bold(dt_path: Path, tmask_path: Path) -> tuple[np.ndarray, int, int]:
    """Read CIFTI-1 dtseries.nii left-cortex (29,696 vertices x retained frames) via Nifti2Image."""
    img = nib.Nifti2Image.from_filename(dt_path)
    arr = np.asarray(img.dataobj, dtype=np.float32).squeeze()  # (65890, 818)
    tmask = np.loadtxt(tmask_path).astype(bool)
    n_tot = int(len(tmask))
    n_ret = int(tmask.sum())
    lh = arr[:29696, tmask]  # verified IndexOffset=0, IndexCount=29696
    # Z-score each vertex across retained frames
    mu = lh.mean(axis=1, keepdims=True)
    sd = lh.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (lh - mu) / sd, n_ret, n_tot


def dice(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = int(a.sum()), int(b.sum())
    if sa + sb == 0:
        return np.nan
    return float(2.0 * np.sum(a & b) / (sa + sb))


def run_h4_msc(cx_lh: pd.DataFrame, X_lh: np.ndarray, gene_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """H4: MSC N=10 individual networks + ses-func01/02 repeats + frozen AHBA individualization audit."""
    msc_dir = DATA / "midnight_scan_club"
    fslr_dir = DATA / "surface_reference/fsLR32k"

    lh_mid = nib.load(fslr_dir / "tpl-fsLR_den-32k_hemi-L_midthickness.surf.gii").darrays[0].data.astype(np.float64)
    lh_nmw = nib.load(fslr_dir / "tpl-fsLR_hemi-L_den-32k_desc-nomedialwall_dparc.label.gii").darrays[0].data.astype(int)
    lh_cort_idx = np.flatnonzero(lh_nmw != 0)
    assert len(lh_cort_idx) == 29696

    ty7 = sio.loadmat(DATA / "functional_templates/yeo2011/fsLR32k/TY7.mat", squeeze_me=True)
    yeo7_lh_29k = ty7["lh_labels"][lh_cort_idx].astype(int)
    yeo_sm = yeo7_lh_29k == 2
    yeo_dmn = yeo7_lh_29k == 7

    subjects = [f"MSC{i:02d}" for i in range(1, 11)]
    msc_sm = {}
    msc_dmn = {}
    msc_valid = yeo7_lh_29k > 0
    for s in subjects:
        img = nib.load(msc_dir / f"sub-{s}_networks.dscalar.nii")
        lab = np.rint(img.get_fdata().ravel()[:29696]).astype(int)
        msc_sm[s] = np.isin(lab, [10, 11, 17])  # Hand, Face, Foot SM
        msc_dmn[s] = lab == 1  # Default mode
        msc_valid &= lab > 0

    # Map real LH AHBA samples to nearest valid fsLR32k LH midthickness vertex (<= 10 mm)
    xyz_lh = cx_lh[["alleninf_mni_x", "alleninf_mni_y", "alleninf_mni_z"]].to_numpy(float)
    valid_29k_pos = np.flatnonzero(msc_valid)
    tree_fslr = cKDTree(lh_mid[lh_cort_idx[valid_29k_pos]])
    d_fslr, nn = tree_fslr.query(xyz_lh)
    keep = d_fslr <= 10.0
    ahba_29k = valid_29k_pos[nn[keep]]
    sub_cx = cx_lh.loc[keep].reset_index(drop=True)
    sub_X = X_lh[keep]
    donors = sub_cx["donor"].to_numpy()

    # Compute FROZEN LODO AHBA scores trained ONLY on the Yeo7 group template (SomMot & Default)
    frozen_scores = {}
    for net_name, yeo_mask in [("SomMot", yeo_sm), ("Default", yeo_dmn)]:
        y_yeo = yeo_mask[ahba_29k].astype(float)
        pred_lodo = np.zeros(len(y_yeo))
        for d in np.unique(donors):
            te = donors == d
            tr = ~te
            sc = StandardScaler().fit(sub_X[tr])
            pred_lodo[te] = Ridge(alpha=500.0).fit(sc.transform(sub_X[tr]), y_yeo[tr]).predict(sc.transform(sub_X[te]))
        frozen_scores[net_name] = pred_lodo

    # Evaluate individual Dice vs Yeo, pairwise inter-individual Dice, and frozen AHBA prediction of individual vs discordant vertices
    indiv_rows = []
    for net_name, yeo_mask, msc_dict in [("SomMot", yeo_sm, msc_sm), ("Default", yeo_dmn, msc_dmn)]:
        y_yeo_ahba = yeo_mask[ahba_29k]
        score = frozen_scores[net_name]
        yeo_auc = float(roc_auc_score(y_yeo_ahba, score))
        for s in subjects:
            m_ind = msc_dict[s]
            d_vs_yeo = dice(m_ind[msc_valid], yeo_mask[msc_valid])
            y_ind_ahba = m_ind[ahba_29k]
            ind_auc = float(roc_auc_score(y_ind_ahba, score))
            # Discordant real AHBA vertices where individual MSC_i disagrees with Yeo group mask
            disc = y_ind_ahba != y_yeo_ahba
            n_disc = int(disc.sum())
            n_disc_in = int((disc & y_ind_ahba).sum())
            n_disc_out = int((disc & (~y_ind_ahba)).sum())
            disc_auc = float(roc_auc_score(y_ind_ahba[disc], score[disc])) if (n_disc_in >= 5 and n_disc_out >= 5) else np.nan
            # Conditional check inside Yeo=0 (false-negative individual additions) and inside Yeo=1 (individual exclusions)
            out_yeo = ~y_yeo_ahba
            in_yeo = y_yeo_ahba
            auc_add_outside_yeo = (
                float(roc_auc_score(y_ind_ahba[out_yeo], score[out_yeo]))
                if (y_ind_ahba[out_yeo].sum() >= 5 and (~y_ind_ahba[out_yeo]).sum() >= 5)
                else np.nan
            )
            auc_keep_inside_yeo = (
                float(roc_auc_score(y_ind_ahba[in_yeo], score[in_yeo]))
                if (y_ind_ahba[in_yeo].sum() >= 5 and (~y_ind_ahba[in_yeo]).sum() >= 5)
                else np.nan
            )
            indiv_rows.append(
                dict(
                    network=net_name,
                    subject=s,
                    dice_vs_yeo_group=d_vs_yeo,
                    n_ahba_samples=int(len(y_ind_ahba)),
                    frozen_ahba_auc_yeo_group=yeo_auc,
                    frozen_ahba_auc_individual=ind_auc,
                    delta_auc_ind_minus_yeo=ind_auc - yeo_auc,
                    n_discordant_ahba=n_disc,
                    n_disc_ind_in=n_disc_in,
                    n_disc_ind_out=n_disc_out,
                    frozen_ahba_auc_discordant=disc_auc,
                    frozen_ahba_auc_indiv_additions_outside_yeo=auc_add_outside_yeo,
                    frozen_ahba_auc_indiv_retention_inside_yeo=auc_keep_inside_yeo,
                )
            )

    indiv_df = pd.DataFrame(indiv_rows)

    # Session 1 vs Session 2 independent test-retest topography ceiling (seed FC maps from consensus Yeo cores)
    # Using Yeo consensus core seeds (vertices agreed by >=8/10 MSC subjects AND Yeo) avoids circularity with single-subject labels
    sm_cons = np.mean([msc_sm[s] for s in subjects], axis=0) >= 0.8
    dmn_cons = np.mean([msc_dmn[s] for s in subjects], axis=0) >= 0.8
    seed_sm = sm_cons & yeo_sm & msc_valid
    seed_dmn = dmn_cons & yeo_dmn & msc_valid

    ses_maps = {("SomMot", 1): {}, ("SomMot", 2): {}, ("Default", 1): {}, ("Default", 2): {}}
    qc_rows = []
    for s in subjects:
        for ses in (1, 2):
            base_s = msc_dir / f"rest_repeats/sub-{s}/ses-func0{ses}"
            dt_p = base_s / f"sub-{s}_ses-func0{ses}_task-rest_bold_32k_fsLR.dtseries.nii"
            tm_p = base_s / f"sub-{s}_ses-func0{ses}_task-rest_bold_32k_fsLR_tmask.txt"
            bold, n_ret, n_tot = load_cifti1_lh_bold(dt_p, tm_p)
            for net_name, smask in [("SomMot", seed_sm), ("Default", seed_dmn)]:
                ts_seed = bold[smask].mean(axis=0)
                ts_seed = (ts_seed - ts_seed.mean()) / max(ts_seed.std(), 1e-6)
                fc_map = (bold @ ts_seed) / float(n_ret)
                ses_maps[(net_name, ses)][s] = fc_map[msc_valid]
            qc_rows.append(dict(subject=s, session=f"ses-func0{ses}", retained_frames=n_ret, total_frames=n_tot, retained_minutes=round(n_ret * 2.2 / 60.0, 2)))
        print(f"Processed MSC repeats: {s}", flush=True)

    # Compute within-subject test-retest r vs between-subject r + inter-individual network Dice
    tr_rows = []
    for net_name, msc_dict in [("SomMot", msc_sm), ("Default", msc_dmn)]:
        pair_dices = [dice(msc_dict[subjects[i]][msc_valid], msc_dict[subjects[j]][msc_valid]) for i in range(10) for j in range(i + 1, 10)]
        for s in subjects:
            m1 = ses_maps[(net_name, 1)][s]
            m2 = ses_maps[(net_name, 2)][s]
            r_within = float(np.corrcoef(m1, m2)[0, 1])
            r_between = float(np.mean([np.corrcoef(m1, ses_maps[(net_name, 2)][o])[0, 1] for o in subjects if o != s]))
            # Also check correlation between individual deviation from group FC mean and frozen AHBA score on AHBA vertices
            tr_rows.append(
                dict(
                    network=net_name,
                    subject=s,
                    fc_test_retest_within_r=r_within,
                    fc_test_retest_between_r=r_between,
                    fc_individual_specificity_delta_r=r_within - r_between,
                    mean_pairwise_indiv_dice=float(np.mean(pair_dices)),
                )
            )
    tr_df = pd.DataFrame(tr_rows).merge(pd.DataFrame(qc_rows).pivot(index="subject", columns="session", values="retained_frames").reset_index(), on="subject")
    indiv_df = indiv_df.merge(tr_df, on=["network", "subject"], how="left")

    # Summary stats
    summary = {}
    for net_name in ["SomMot", "Default"]:
        sub = indiv_df[indiv_df["network"] == net_name]
        summary[net_name] = dict(
            mean_dice_vs_yeo=float(sub["dice_vs_yeo_group"].mean()),
            mean_pairwise_indiv_dice=float(sub["mean_pairwise_indiv_dice"].iloc[0]),
            mean_within_subject_fc_r=float(sub["fc_test_retest_within_r"].mean()),
            mean_between_subject_fc_r=float(sub["fc_test_retest_between_r"].mean()),
            frozen_ahba_auc_yeo_group=float(sub["frozen_ahba_auc_yeo_group"].iloc[0]),
            mean_frozen_ahba_auc_indiv=float(sub["frozen_ahba_auc_individual"].mean()),
            mean_frozen_ahba_auc_discordant=float(sub["frozen_ahba_auc_discordant"].mean()),
            mean_frozen_ahba_auc_additions_outside_yeo=float(sub["frozen_ahba_auc_indiv_additions_outside_yeo"].mean()),
            mean_frozen_ahba_auc_retention_inside_yeo=float(sub["frozen_ahba_auc_indiv_retention_inside_yeo"].mean()),
        )
    return indiv_df, pd.DataFrame(qc_rows), summary


def run_h5_cellular_and_laminar(cx_lh: pd.DataFrame, X_lh: np.ndarray, gene_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """H5: Jorstad 2023 (S1 vs M1 across 24 subclasses), Wei 2025 (S1 L4/L6b markers),
    and Maynard 2021 (12 DLPFC Visium sections, laminar + WM variance of AHBA scores)."""
    # Fit frozen LH AHBA Ridge weights for Yeo7 SomMot, Default, and direct S1 (postcentral) vs M1 (precentral)
    y_sm = (cx_lh["fs5_yeo7"].to_numpy() == 2).astype(float)
    y_dmn = (cx_lh["fs5_yeo7"].to_numpy() == 7).astype(float)
    sc = StandardScaler().fit(X_lh)
    Xz = sc.transform(X_lh)
    w_sm = pd.Series(Ridge(alpha=500.0).fit(Xz, y_sm).coef_, index=gene_names)
    w_dmn = pd.Series(Ridge(alpha=500.0).fit(Xz, y_dmn).coef_, index=gene_names)

    # Also compute direct AHBA S1 (postcentral gyrus) minus M1 (precentral gyrus) mean SRS difference
    sn = cx_lh["structure_name"].astype(str).str.lower()
    m_s1 = sn.str.contains("postcentral gyrus", regex=False).to_numpy()
    m_m1 = sn.str.contains("precentral gyrus", regex=False).to_numpy()
    ahba_s1_minus_m1 = pd.Series(X_lh[m_s1].mean(axis=0) - X_lh[m_m1].mean(axis=0), index=gene_names)

    # 1. Jorstad 2023 S1 vs M1 across 24 subclasses
    jor = pd.read_csv(DATA / "spatial_validation/Jorstad2023_nonspatial_regional_means/S1_M1_subclass_mean_expression.tsv.gz", sep="\t")
    piv = jor.pivot_table(index=["group", "subclass", "gene"], columns="area", values="mean_expression").dropna()
    piv["s1_minus_m1"] = piv["S1"] - piv["M1"]
    piv = piv.reset_index()

    jor_rows = []
    for (grp, subc), df_s in piv.groupby(["group", "subclass"]):
        shared = sorted(set(df_s["gene"]) & set(w_sm.index))
        if len(shared) < 50:
            continue
        s_vec = df_s.set_index("gene").loc[shared, "s1_minus_m1"].to_numpy(float)
        r_s1m1, p_s1m1 = spearmanr(s_vec, ahba_s1_minus_m1.loc[shared].to_numpy(float))
        r_sm, p_sm = spearmanr(s_vec, w_sm.loc[shared].to_numpy(float))
        # Sign agreement among top 100 |AHBA S1-M1| genes
        top100 = ahba_s1_minus_m1.loc[shared].abs().nlargest(100).index
        sign_top100 = float(np.mean(np.sign(df_s.set_index("gene").loc[top100, "s1_minus_m1"]) == np.sign(ahba_s1_minus_m1.loc[top100])))
        jor_rows.append(
            dict(
                cell_class=grp,
                subclass=subc,
                n_shared_genes=len(shared),
                spearman_vs_ahba_s1_minus_m1=float(r_s1m1),
                p_vs_ahba_s1_minus_m1=float(p_s1m1),
                spearman_vs_ahba_sommot_w=float(r_sm),
                p_vs_ahba_sommot_w=float(p_sm),
                top100_sign_agreement=sign_top100,
            )
        )
    jor_df = pd.DataFrame(jor_rows).sort_values("spearman_vs_ahba_s1_minus_m1", ascending=False)

    # 2. Wei 2025 L4 & L6b regional marker enrichment across S1/PoCG/M1/V1/ACC
    w4_path = DATA / "spatial_validation/Wei2025_published_cortical_tables/Supplementary_Dataset_4_L4_L6b_regional_markers.xlsx"
    wei_rows = []
    for sheet_name, layer_tag in [("L4 regional markers", "L4"), ("L6b regional markers", "L6b")]:
        df_w = pd.read_excel(w4_path, sheet_name=sheet_name)
        for grp_label, dom_list in [
            ("S1_PoCG_combined", ["S1", "S1E", "PoCG"]),
            ("PoCG_only", ["PoCG"]),
            ("M1_only", ["M1"]),
            ("V1_only", ["V1"]),
            ("ACC_only", ["ACC"]),
        ]:
            markers = sorted(
                set(
                    df_w.loc[
                        df_w["domain"].astype(str).isin(dom_list) & (df_w["avg_log2FC"] > 0) & (df_w["p_val_adj"] < 0.05),
                        "gene",
                    ].astype(str)
                )
                & set(w_sm.index)
            )
            if len(markers) < 10:
                continue
            bg = sorted(set(w_sm.index) - set(markers))
            for score_name, s_ser in [("AHBA_SomMot_weight", w_sm), ("AHBA_S1_minus_M1", ahba_s1_minus_m1), ("AHBA_Default_weight", w_dmn)]:
                a_vals = s_ser.loc[markers].to_numpy(float)
                b_vals = s_ser.loc[bg].to_numpy(float)
                stat, pval = mannwhitneyu(a_vals, b_vals, alternative="two-sided")
                auc_enr = float(stat / (len(a_vals) * len(b_vals)))
                wei_rows.append(
                    dict(
                        wei_layer=layer_tag,
                        wei_domain_group=grp_label,
                        score_tested=score_name,
                        n_markers_in_ahba=len(markers),
                        marker_mean=float(a_vals.mean()),
                        background_mean=float(b_vals.mean()),
                        enrichment_auc=auc_enr,
                        p_mwu_two=float(pval),
                    )
                )
    wei_df = pd.DataFrame(wei_rows)

    # 3. Maynard 2021 DLPFC 12 Visium sections: laminar + WM variance of frozen AHBA SomMot & Default scores
    may_dir = DATA / "spatial_validation/Maynard2021_DLPFC"
    sections = pd.read_csv(may_dir / "sections.tsv", sep="\t")
    lay_tab = pd.read_csv(may_dir / "layer_guess_tab.tsv", sep="\t")
    lay_tab["sample_name"] = lay_tab["sample_name"].astype(str)

    may_rows = []
    for _, srow in sections.iterrows():
        sec = str(srow["section"])
        dn = str(srow["donor"])
        h5p = may_dir / sec / "filtered_feature_bc_matrix.h5"
        with h5py.File(h5p, "r") as f:
            barcodes = np.array([x.decode() for x in f["matrix/barcodes"][:]])
            genes_h5 = np.array([x.decode() for x in f["matrix/features/name"][:]])
            data_v = f["matrix/data"][:]
            indices_v = f["matrix/indices"][:]
            indptr_v = f["matrix/indptr"][:]
            shape_v = tuple(f["matrix/shape"][:])
        mat = sparse.csc_matrix((data_v, indices_v, indptr_v), shape=shape_v).T.tocsr()  # (spots, genes)
        # Library-size normalize to CP10K + log1p
        lib = np.asarray(mat.sum(axis=1)).ravel()
        scale = np.where(lib > 0, 1e4 / lib, 0.0)
        mat_norm = sparse.diags(scale) @ mat
        mat_norm.data = np.log1p(mat_norm.data)

        # Intersect with AHBA gene weights (unique symbols)
        g_idx = {}
        for idx_g, g in enumerate(genes_h5):
            if g not in g_idx and g in w_sm.index:
                g_idx[g] = idx_g
        sh_g = sorted(g_idx.keys())
        cols_h5 = np.array([g_idx[g] for g in sh_g], dtype=int)
        sub_m = mat_norm[:, cols_h5].toarray().astype(np.float64)
        # Z-score each non-constant gene within section
        sd = sub_m.std(axis=0)
        keep_g = sd > 1e-6
        sh_g = [g for g, ok in zip(sh_g, keep_g) if ok]
        sub_z = (sub_m[:, keep_g] - sub_m[:, keep_g].mean(axis=0)) / sd[keep_g]

        # Score spots with frozen AHBA SomMot & Default ridge weights
        sc_sm = sub_z @ w_sm.loc[sh_g].to_numpy(float)
        sc_dmn = sub_z @ w_dmn.loc[sh_g].to_numpy(float)
        sc_sm = (sc_sm - sc_sm.mean()) / sc_sm.std()
        sc_dmn = (sc_dmn - sc_dmn.mean()) / sc_dmn.std()

        lt = lay_tab[lay_tab["sample_name"] == sec].set_index("spot_name")["layer"]
        layers = pd.Series(barcodes).map(lt).fillna("NA").to_numpy()
        valid_l = layers != "NA"
        cort_l = np.isin(layers, ["Layer 1", "Layer 2", "Layer 2/3", "Layer 3", "Layer 4", "Layer 5", "Layer 6"])
        wm_l = layers == "WM"
        sup_l = np.isin(layers, ["Layer 2", "Layer 2/3", "Layer 3"])
        deep_l = np.isin(layers, ["Layer 5", "Layer 6"])

        def eta2(vals: np.ndarray, grp: np.ndarray) -> float:
            if len(vals) == 0:
                return np.nan
            mu = vals.mean()
            ss_tot = float(np.sum((vals - mu) ** 2))
            ss_btw = sum(float(np.sum(grp == g) * (vals[grp == g].mean() - mu) ** 2) for g in np.unique(grp))
            return ss_btw / max(ss_tot, 1e-12)

        for nm, sc_v in [("Default_score", sc_dmn), ("SomMot_score", sc_sm)]:
            may_rows.append(
                dict(
                    section=sec,
                    donor=dn,
                    score=nm,
                    n_spots_labeled=int(valid_l.sum()),
                    n_spots_cortical=int(cort_l.sum()),
                    n_spots_wm=int(wm_l.sum()),
                    eta2_all_layers_plus_wm=eta2(sc_v[valid_l], layers[valid_l]),
                    eta2_cortical_layers_only=eta2(sc_v[cort_l], layers[cort_l]),
                    mean_l23_minus_l56=float(sc_v[sup_l].mean() - sc_v[deep_l].mean()) if (sup_l.any() and deep_l.any()) else np.nan,
                    mean_wm_minus_cortex=float(sc_v[wm_l].mean() - sc_v[cort_l].mean()) if (wm_l.any() and cort_l.any()) else np.nan,
                )
            )
    may_df = pd.DataFrame(may_rows)
    return jor_df, wei_df, may_df


def main() -> None:
    cx_lh = pd.read_csv(CACHE / "ahba_lh_fs5_mapped.csv")
    cx_all = pd.read_csv(CACHE / "ahba_cortical_samples_annotated.csv")
    expr_all = pd.read_parquet(CACHE / "ahba_cortical_expression_srs.parquet")
    # Match rows of cx_lh back to expr_all via well_id
    well_to_row = pd.Series(np.arange(len(cx_all)), index=cx_all["well_id"].to_numpy())
    row_idx = well_to_row.loc[cx_lh["well_id"].to_numpy()].to_numpy(int)
    X_lh = expr_all.iloc[row_idx].to_numpy(dtype=np.float64)
    gene_names = list(expr_all.columns)

    indiv_df, qc_df, h4_sum = run_h4_msc(cx_lh, X_lh, gene_names)
    indiv_df.to_csv(OUT / "h4_msc_individual_and_retest_audit.csv", index=False)
    qc_df.to_csv(OUT / "h4_msc_session_qc_audit.csv", index=False)

    jor_df, wei_df, may_df = run_h5_cellular_and_laminar(cx_lh, X_lh, gene_names)
    jor_df.to_csv(OUT / "h5_jorstad2023_s1_m1_subclass_validation.csv", index=False)
    wei_df.to_csv(OUT / "h5_wei2025_s1_l4_l6b_enrichment.csv", index=False)
    may_df.to_csv(OUT / "h5_maynard2021_dlpfc_visium_laminar_audit.csv", index=False)

    print("\n=== H4: MSC Individual vs Group Yeo7 & Test-Retest Summary ===")
    for k, v in h4_sum.items():
        print(k, {kk: round(vv, 4) for kk, vv in v.items()})
    print("\n=== H5a: Jorstad 2023 S1 vs M1 Subclass Validation (Top 8 & Bottom 4) ===")
    print(jor_df.head(8).round(4).to_string(index=False))
    print("\n=== H5b: Wei 2025 S1 L4 & L6b Marker Enrichment ===")
    print(wei_df.round(4).to_string(index=False))
    print("\n=== H5c: Maynard 2021 DLPFC Visium Laminar & WM Variance (Mean across 12 sections) ===")
    print(may_df.groupby("score")[["eta2_all_layers_plus_wm", "eta2_cortical_layers_only", "mean_l23_minus_l56", "mean_wm_minus_cortex"]].mean().round(4).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
