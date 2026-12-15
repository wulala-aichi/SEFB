"""Paired spatial uncertainty for molecular boundary sharpness and radial patch interactions."""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _Path
_CODE_ROOT = _Path(__file__).resolve().parents[1]
for _d in (_CODE_ROOT / 'lib', _CODE_ROOT / 'scripts'):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
_PORTABLE_DATA_ROOT = _os.environ.get('ALLEN_DATA_ROOT', str(_CODE_ROOT))


import argparse
import hashlib
import json
import os
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import h5py
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t
from itertools import combinations, product
from threadpoolctl import threadpool_limits

import run_allen_ish_200um_voxel_5ica_validation as ish
import run_dmn_boundary_microstructure_steps1to4 as ms
import run_dmn_centroid_edt_and_spatial_null as edt

BASE = Path(__file__).resolve().parent
OUT = BASE / "dmn_next_priority_analyses_outputs/P0_publication/16_falsifiable_boundary_tests/01_sharpness_columns"
SOURCE = OUT / "reference/closest_surface_voxel_lookup.h5"
SOURCE_URL = ("https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/"
              "cortical_coordinates/ccf_2017/ccf_streamlines_assets/streamlines/closest_surface_voxel_lookup.h5")
XYZ = ["x_mm", "y_mm", "z_mm"]
NETWORKS = (0, 1, 2, 3, 4)
PAIR = [(0, 1), (2, 1)]
WINDOW = 0.6
SEED = 20261202
REPS = 9999
ATLAS_SHAPE = (1320, 800, 1140)


def data_frames():
    """Retain only the existing observed fits' inputs; use cached downloads without re-fetching."""
    print("Building observed fields", flush=True)
    ccf = ish.load_ccf_and_whitesell_200um()
    audit = pd.read_csv(ish.OUT_DIR / "allen_ish_200um_download_audit.csv")
    old_output = ish.OUT_DIR
    try:
        ish.OUT_DIR = OUT  # the legacy matrix helper writes its QC table
        matrix, genes, coord, _ = ish.build_ish_200um_cortical_matrix(audit, ccf["iso200"])
    finally:
        ish.OUT_DIR = old_output
    vi = pd.DataFrame(coord * 0.2, columns=XYZ)
    vi["ann"] = ccf["ann200"][tuple(coord.T)]
    region_expr = [pd.read_parquet(ish.DIR_06 / f"02_pseudobulk/{a}_region.parquet").set_index("region")[genes]
                   for a in ish.PRIMARY_ANIMALS]
    reg_expr = pd.concat(region_expr).groupby(level=0).mean()
    hierarchy = pd.read_csv(ish.WB_HIER_CSV).set_index("region")
    tree = json.loads(ish.STRUCT_TREE.read_text("utf-8"))
    def descendants(n, inside=False):
        inside = inside or n["acronym"] == "Isocortex"
        if inside:
            yield n["acronym"]
        for child in n.get("children", []):
            yield from descendants(child, inside)
    valid_areas = {a for root in tree["msg"] for a in descendants(root)}
    regions = sorted(valid_areas & set(reg_expr.index) & set(hierarchy.dropna(subset=["Whitesell_IC_comp_0_fraction"]).index))
    x = reg_expr.loc[regions].to_numpy()
    x = np.nan_to_num((x - np.nanmean(x, axis=0)) / np.maximum(np.nanstd(x, axis=0), 1e-8))
    for n in NETWORKS:
        cid = f"comp_{n}"
        target = hierarchy.loc[regions, f"Whitesell_IC_{cid}_fraction"].to_numpy()
        vi[f"s{n}"] = ish.regional_ridge_ish_score(x, target, matrix, max(50, 2.5 * len(genes)))
        vi[f"d{n}"] = ccf["sdfs_200"][cid][tuple(coord.T)]
    vi.to_parquet(OUT / "ish_voxel_fields.parquet", index=False)
    print("Computing MERFISH leave-one-animal-out fields", flush=True)
    df, genes, eligible, _ = ms.load_full_dataset()
    scorer = edt.FastLOAORidgeScorer(df, genes, eligible, ridge_alpha=100)
    keep = eligible & df["animal_id"].isin(ms.PRIMARY_ANIMALS).to_numpy()
    fields = df.loc[keep, XYZ + ["animal_id", "major_layer", "major_region", "hemi", "layer_grp", "_stratum", "block_key",
                                  "major_region_fraction", "major_layer_fraction", "n_cells", "isocortex_fraction",
                                  "bin_x", "bin_y", "bin_z"]].copy()
    for n in NETWORKS:
        _, z = scorer.fit_predict_loao(df[f"comp_{n}_inside"].to_numpy(dtype=float))
        fields[f"s{n}"] = z[keep]
        fields[f"d{n}"] = df.loc[keep, f"comp_{n}_edt_mm"].to_numpy()
    fields.to_parquet(OUT / "merfish_animal_voxel_fields.parquet", index=False)
    return vi, fields


def block_labels(df, side_mm):
    # Use the same Rademacher multiplier for homologous blocks in both hemispheres.
    xyz = df[XYZ].to_numpy().copy()
    xyz[:, 2] = np.minimum(xyz[:, 2], 11.4 - xyz[:, 2])
    ix = np.floor(xyz / side_mm + 1e-9).astype(int)
    return ix[:, 0] * 10000 + ix[:, 1] * 100 + ix[:, 2]


def within(x, group, weights):
    arr = np.asarray(x, dtype=float).copy()
    arr = arr.reshape(len(group), -1)
    den = np.bincount(group, weights)
    for k in range(arr.shape[1]):
        arr[:, k] -= (np.bincount(group, arr[:, k] * weights) / den)[group]
    return arr


def sharpness_fit(frame, n, platform, block_mm, column=False):
    """Frisch-Waugh-Lovell slope and its cluster influence, conditional on fitted score and geometry."""
    df = frame.loc[np.isfinite(frame[f"s{n}"]) & (frame[f"d{n}"].abs() <= WINDOW)].copy()
    if column:
        df = df[df.groupby("patch")["patch"].transform("size") >= 2]
    elif platform == "ISH":
        df = df[df.groupby("ann")["ann"].transform("size") >= 10]
    else:
        df = df[df.groupby("_stratum")["_stratum"].transform("size") >= 2]
    if len(df) < 6:
        return None
    d = df[f"d{n}"].to_numpy()
    y = df[f"s{n}"].to_numpy()
    xyz = df[XYZ].to_numpy()
    weights = np.ones(len(df))
    if column:
        _, groups = np.unique(df.patch, return_inverse=True)
        # Within-patch slopes adjusted for shared XYZ trend to avoid mistaking a coarse gradient for a boundary.
        nuisance = xyz
    elif platform == "MERFISH":
        _, groups = np.unique(df["_stratum"], return_inverse=True)
        weights = 1 / df.groupby("major_region")["major_region"].transform("size").to_numpy()
        weights /= weights.mean()
        nuisance = ms.build_cov_matrix(df, "region_local_xyz")
    else:
        _, groups = np.unique(df.ann, return_inverse=True)
        # Region-specific xyz coefficients match the old external ISH endpoint exactly.
        xyz = (xyz - xyz.mean(axis=0)) / np.maximum(xyz.std(axis=0), 1e-8)
        nuisance = None
    dy = within(np.column_stack([d, y]), groups, weights)
    if nuisance is None:
        for g in np.unique(groups):
            use = groups == g
            basis = xyz[use] - xyz[use].mean(axis=0)
            dy[use] -= basis @ np.linalg.lstsq(basis, dy[use], rcond=1e-9)[0]
    else:
        basis = within(nuisance, groups, weights)
        sw = np.sqrt(weights)
        dy -= basis @ np.linalg.lstsq(basis * sw[:, None], dy * sw[:, None], rcond=1e-9)[0]
    dres, yres = dy.T
    info = np.dot(weights, dres ** 2)
    if info < 1e-8:
        return None
    beta = np.dot(weights * dres, yres) / info
    block = block_labels(df, block_mm)
    influence = pd.Series(-weights * dres * (yres - beta * dres) / info).groupby(block).sum()
    return dict(sharpness=-beta, influence=influence, n=len(df), blocks=len(influence), groups=len(np.unique(groups)))


def uncertainty(point, influence):
    """Common cluster multipliers give paired, fixed-score, conditional spatial uncertainty."""
    influence = influence[influence.abs() > 1e-14]
    if len(influence) < 8:
        return {"estimate": point, "lo95": np.nan, "hi95": np.nan, "p_two": np.nan, "n_blocks": len(influence),
                "effective_blocks": np.nan, "status": "fewer_than_8_informative_blocks"}
    h = influence.to_numpy()
    h *= np.sqrt(len(h) / (len(h) - 1))
    rng = np.random.default_rng(SEED)
    multiplier = rng.integers(0, 2, (REPS, len(h)), dtype=np.int8) * 2 - 1
    perturb = multiplier @ h
    lo, hi = np.quantile(perturb, [.025, .975])
    effective = float(np.sum(h**2)**2 / np.sum(h**4))
    return dict(estimate=point, lo95=point+lo, hi95=point+hi, n_blocks=len(h), effective_blocks=effective,
                p_two=(1 + np.sum(np.abs(perturb) >= abs(point))) / (1 + REPS),
                status="low_effective_blocks" if effective < 8 else "estimated")


def combine(fits, coeffs):
    return (sum(c*f["sharpness"] for c, f in zip(coeffs, fits)),
            pd.concat([c*f["influence"] for c, f in zip(coeffs, fits)], axis=1).fillna(0).sum(axis=1))


def fdr(table, groups):
    table["q_bh"] = np.nan
    for _, sub in table.groupby(groups, dropna=False):
        idx = sub.index[sub.p_two.notna()]
        if len(idx):
            table.loc[idx, "q_bh"] = false_discovery_control(table.loc[idx, "p_two"].to_numpy())
    return table


def run_sharpness(vi, mer):
    rows, point_rows = [], []
    for side in (1., 2.):
        for platform, donor_frames in [("ISH", [("Allen ISH atlas", vi)]), ("MERFISH", list(mer.groupby("animal_id")))]:
            donors = {}
            for donor, frame in donor_frames:
                fits = {n: sharpness_fit(frame, n, platform, side) for n in {0,1,2}}
                donors[donor] = {}
                for n, fit in fits.items():
                    point_rows.append({"platform":platform, "donor":donor, "component":n, "block_mm":side,
                                       **{k:v for k,v in fit.items() if k!="influence"}})
                for a,b in PAIR:
                    point, infl = combine([fits[a], fits[b]], [1,-1])
                    donors[donor][a,b] = (point, infl)
                    rows.append(dict(platform=platform, donor=donor, contrast=f"IC{a}-IC{b}", block_mm=side,
                                     **uncertainty(point, infl)))
            if platform=="MERFISH":
                for a,b in PAIR:
                    vals=[result[a,b] for result in donors.values()]
                    p=np.mean([el[0] for el in vals])
                    h=pd.concat([el[1] for el in vals],axis=1).fillna(0).sum(axis=1)/len(vals)
                    rows.append(dict(platform=platform,donor="fixed primary-3 mean",contrast=f"IC{a}-IC{b}",
                                     block_mm=side, **uncertainty(p,h)))
    fdr(pd.DataFrame(rows), ["platform","donor","block_mm"]).to_csv(OUT/"paired_sharpness_contrasts.csv",index=False)
    estimates=pd.DataFrame(point_rows)
    estimates.to_csv(OUT/"sharpness_points.csv",index=False)
    old_i=pd.read_csv(ish.OUT_DIR/"allen_ish_200um_voxel_5ica_summary.csv").set_index("component")
    old_m=pd.read_csv(ms.OUT_DIR/"step4_04_ica5_complete_200null_master.csv").set_index("component")
    for (platform,n),group in estimates[estimates.block_mm==1.].groupby(["platform","component"]):
        prev = -float((old_i if platform=="ISH" else old_m).loc[f"comp_{n}", "ish_boundary_slope_local" if platform=="ISH" else "slope_bal_local"])
        np.testing.assert_allclose(group.sharpness.mean(),prev,atol=2e-5)
    print("Validated sharpness against both published point estimates",flush=True)


def lookup_surface(xyz_mm, lookup=SOURCE):
    """Allen 10-µm CCF voxel -> official left-hemisphere streamline surface voxel; -1 for missing."""
    xyz_um = np.asarray(xyz_mm, dtype=float) * 1000
    xyz_um = xyz_um.copy()
    right = xyz_um[:,2] > 5700.
    xyz_um[right,2] = 11400. - xyz_um[right,2]
    ijk = np.floor(xyz_um / 10.).astype(int)
    valid = np.all((ijk>=0) & (ijk<ATLAS_SHAPE),axis=1)
    target = np.ravel_multi_index(ijk[valid].T, ATLAS_SHAPE)
    keys, inverse = np.unique(target,return_inverse=True)
    surface = np.full(len(keys),-1,dtype=np.int64)
    with h5py.File(lookup,"r") as h5:
        ds = h5["closest surface voxel"]
        for start in range(0,len(ds),1_000_000):
            pairs = ds[start:start+1_000_000]
            loc = np.searchsorted(keys,pairs[:,0])
            loc = np.minimum(loc,len(keys)-1)
            match = keys[loc] == pairs[:,0]
            surface[loc[match]] = pairs[match,1]
    result = np.full(len(valid),-1,dtype=np.int64)
    result[valid] = surface[inverse]
    return result


def column_fit(frame, n, layer, side_mm, controls):
    """Layer-by-distance coefficients in a single-network fit with physical patch fixed effects."""
    grp = frame["patch"].astype(str)
    z = (frame.layer_grp == layer).to_numpy(dtype=float)
    if controls=="patch_by_layer_FE":
        grp = grp + "|" + frame.layer_grp.astype(str)
    _, group = np.unique(grp,return_inverse=True)
    y=frame[f"s{n}"].to_numpy()
    d=frame[f"d{n}"].to_numpy()
    xyz=frame[XYZ].to_numpy()
    D=np.column_stack([d*z,d,z,xyz])
    DM=within(np.column_stack([D,y]),group,np.ones(len(frame)))
    basis = DM[:,1:-1]
    residual = DM[:,[0,-1]]-basis @ np.linalg.lstsq(basis,DM[:,[0,-1]],rcond=1e-9)[0]
    dj,yj = residual.T
    info=dj@dj
    if info<1e-7 or info/max(DM[:,0]@DM[:,0],1e-12)<1e-5:
        return None
    b=dj@yj/info
    labels=block_labels(frame,side_mm)
    infl=pd.Series(-dj*(yj-b*dj)/info).groupby(labels).sum()
    return {"sharpness":-b,"influence":infl}


def donor_inference(rows, by):
    from_df = rows[rows.donor.isin(ms.PRIMARY_ANIMALS)].copy()
    results=[]
    for keys, g in from_df.groupby(by,dropna=False):
        keys=keys if isinstance(keys,tuple) else (keys,)
        x=g.loc[g.estimate.notna(),"estimate"].to_numpy()
        info=dict(zip(by,keys))
        info.update(n_donors=len(x),mean=np.mean(x) if len(x) else np.nan)
        if len(x)==3:
            delta=t.ppf(.975,2)*np.std(x,ddof=1)/np.sqrt(3)
            means=np.asarray(list(product((-1,1),repeat=3)))@x/3.
            info.update(lo95_donor_t=info["mean"]-delta,hi95_donor_t=info["mean"]+delta,
                        p_donor_signflip=float(np.mean(np.abs(means)>=abs(x.mean())-1e-12)),
                        n_positive=int((x>0).sum()))
        results.append(info)
    result = pd.DataFrame(results)
    result["q_bh_donor_signflip"] = np.nan
    if "patch_um" not in result:
        result["q_bh_donor_signflip"] = false_discovery_control(result.p_donor_signflip.fillna(1))
    else:
        family = result.network_contrast.isin(["IC0-IC1","IC2-IC1"])
        for _, subset in result.groupby([result.patch_um,result.model,family]):
            corrected=false_discovery_control(subset.p_donor_signflip.fillna(1))
            result.loc[subset.index,"q_bh_donor_signflip"]=np.where(subset.p_donor_signflip.notna(),corrected,np.nan)
    return result


def column_interactions(mer,vi):
    if not SOURCE.exists():
        from urllib.request import urlretrieve
        SOURCE.parent.mkdir(parents=True,exist_ok=True)
        partial=SOURCE.with_suffix(".part")
        urlretrieve(SOURCE_URL,partial)
        with h5py.File(partial) as h5:
            assert "closest surface voxel" in h5
        partial.replace(SOURCE)
    all_xyz = pd.concat([mer[XYZ],vi[XYZ]],ignore_index=True)
    surface=lookup_surface(all_xyz.to_numpy())
    metadata={}
    with SOURCE.open("rb") as stream:
        metadata["sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
    metadata.update(url=SOURCE_URL, shape_ap_dv_ml=ATLAS_SHAPE, coordinate_unit="10 µm per voxel, input millimetres",
                    template="Allen CCF 2017",source_bytes=SOURCE.stat().st_size)
    summaries=[]
    for name,frame,sf in [("MERFISH",mer,surface[:len(mer)]),("ISH",vi,surface[len(mer):])]:
        frame["surface_index_left"]=sf
        anchors=np.full((len(frame),3),-1,dtype=np.int64)
        good=sf>=0
        anchors[good]=np.array(np.unravel_index(sf[good],ATLAS_SHAPE)).T
        frame[["surf_ap_10um","surf_dv_10um","surf_ml_left_10um"]]=anchors
        ids=frame["animal_id"] if name=="MERFISH" else pd.Series("Allen ISH atlas",index=frame.index)
        for donor, idx in ids.groupby(ids).groups.items():
            subset=frame.loc[idx,"surface_index_left"]
            summaries.append(dict(platform=name,donor=donor,n_eligible=len(subset),n_lookup=int((subset>=0).sum()),
                                  hit_fraction=float((subset>=0).mean())))
        columns=XYZ+["surface_index_left","surf_ap_10um","surf_dv_10um","surf_ml_left_10um"]
        if name=="MERFISH":
            columns=["animal_id","major_region","layer_grp"]+columns
            left_xyz = frame.loc[good,XYZ].to_numpy(copy=True)
            left_xyz[:,2] = np.minimum(left_xyz[:,2],11.4-left_xyz[:,2])
            disp = np.linalg.norm(left_xyz-(anchors[good]+.5)*.01,axis=1)
            check=frame.loc[good,["animal_id","layer_grp"]].copy()
            check["euclidean_displacement_to_streamline_anchor_mm"]=disp
            check.groupby(["animal_id","layer_grp"]).euclidean_displacement_to_streamline_anchor_mm.agg(
                ["size","median","mean","max"]).reset_index().to_csv(OUT/"anchor_displacement_by_layer.csv",index=False)
            med=check.groupby("layer_grp").euclidean_displacement_to_streamline_anchor_mm.median()
            if np.mean(good)<.70 or med["L6"]<=med["L2/3"]:
                raise ValueError(f"Atlas QC failed: hit rate {np.mean(good):.3f}, layer medians {med.to_dict()}")
        frame[columns].to_parquet(OUT/f"{name.lower()}_streamline_anchors.parquet",index=False)
    pd.DataFrame(summaries).to_csv(OUT/"streamline_coverage.csv",index=False)
    (OUT/"atlas_source.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")

    rows=[]
    # Primary 400-um surface tiles, two within-network slope differences on common support.
    # Exact 10-um streamline and 200-/800-um surface neighborhoods quantify resolution sensitivity.
    for width in (10,200,400,800):
        for donor,group in mer[mer.surface_index_left>=0].groupby("animal_id"):
            all_df=group.copy()
            surface_xyz=group[["surf_ap_10um","surf_dv_10um","surf_ml_left_10um"]].to_numpy()
            tiled=surface_xyz//(width//10)
            tile_key=(tiled[:,0]*1000+tiled[:,1])*1000+tiled[:,2]
            all_df["patch"]=all_df.major_region.astype(str)+"|"+all_df.hemi.astype(str)+"|"+pd.Series(tile_key,index=all_df.index).astype(str)
            pairs=[*PAIR,(3,2)]
            pairs.extend((a,b) for a,b in combinations(NETWORKS,2) if (a,b) not in pairs and (b,a) not in pairs)
            for a,b in pairs:
                joint=all_df[(all_df[f"d{a}"].abs()<=WINDOW)&(all_df[f"d{b}"].abs()<=WINDOW)&
                             all_df[[f"s{a}",f"s{b}"]].notna().all(axis=1)]
                for deep in ("L5","L6"):
                    layer="L2/3"
                    pool=joint[joint.layer_grp.isin([layer,deep])].copy()
                    counts=pool.groupby(["patch","layer_grp"]).size().unstack(fill_value=0).reindex(columns=[layer,deep],fill_value=0)
                    for controls,minimum in [("patch_FE",1),("patch_by_layer_FE",2)]:
                        keep=counts.index[(counts>=minimum).all(axis=1)]
                        sub=pool[pool.patch.isin(keep)]
                        info=dict(donor=donor,network_contrast=f"IC{a}-IC{b}",layer_contrast=f"{layer}-{deep}",patch_um=width,
                                  hypothesis_family="requested_pairs" if (a,b) in PAIR else "other_pairs",
                                  model=controls,n_joint_window_layer_bins=len(pool),n_bins=len(sub),n_patches=len(keep),
                                  n_superficial=int((sub.layer_grp==layer).sum()),n_deep=int((sub.layer_grp==deep).sum()),
                                  n_spatial_blocks=len(np.unique(block_labels(sub,1.))) if len(sub) else 0)
                        # Suppress extrapolated boundary slopes when either layer lacks either side in either network.
                        crosses=all(sub.loc[sub.layer_grp==g,f"d{k}"].min()<0<sub.loc[sub.layer_grp==g,f"d{k}"].max()
                                    for g in (layer,deep) for k in (a,b))
                        fail=""
                        if len(sub)<12 or len(keep)<3:
                            fail="insufficient_shared_patch_support"
                        elif not crosses:
                            fail="no_two_sided_support_in_at_least_one_network_layer"
                        if fail:
                            rows.append(dict(**info,estimate=np.nan,p_two=np.nan,status=fail))
                            continue
                        fa=column_fit(sub,a,layer,1.,controls)
                        fb=column_fit(sub,b,layer,1.,controls)
                        if fa is None or fb is None:
                            rows.append(dict(**info,estimate=np.nan,p_two=np.nan,status="distance_interaction_not_identifiable"))
                            continue
                        val,infl=combine([fa,fb],[1,-1])
                        rows.append(dict(**info,sharpness_layer_delta_a=fa["sharpness"],sharpness_layer_delta_b=fb["sharpness"],
                                         **uncertainty(val,infl)))
    result=pd.DataFrame(rows)
    # A non-estimable planned test consumes one place in the multiplicity family.
    result["q_bh"]=np.nan
    for _,group in result.groupby(["donor","patch_um","model","hypothesis_family"]):
        q=false_discovery_control(group.p_two.fillna(1).to_numpy())
        result.loc[group.index,"q_bh"]=np.where(group.p_two.notna(),q,np.nan)
    result.to_csv(OUT/"network_layer_distance_interactions.csv",index=False)
    donor_inference(result,["network_contrast","layer_contrast","patch_um","model"]).to_csv(OUT/"interaction_donor_sensitivity.csv",index=False)
    print("Completed spatial column interactions",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-fields",action="store_true",help="Use already-produced observed score and EDT source tables")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.reuse_fields:
        vi=pd.read_parquet(OUT/"ish_voxel_fields.parquet")
        mer=pd.read_parquet(OUT/"merfish_animal_voxel_fields.parquet")
    else:
        vi,mer=data_frames()
    run_sharpness(vi,mer)
    donor_inference(pd.read_csv(OUT/"paired_sharpness_contrasts.csv").query("block_mm == 1"),["contrast"]).to_csv(
        OUT/"sharpness_donor_sensitivity.csv",index=False)
    column_interactions(mer,vi)
    (OUT/"methods.md").write_text("""# 跨网络锐度与 CCF 流线皮层柱邻域检验

首次运行使用 Python 3.12 执行项目根目录的 `run_dmn_confirmatory_sharpness_columns.py`。`--reuse-fields` 可重复使用导出的体素分数与距离。源表每行为真实测量的原始体素或动物体素，无可估计结果留空。表中距离为 mm，锐度为分子分数 SD/mm。

## 跨网络锐度

两项检验分别为 IC0−IC1、IC2−IC1，正值表示第一网络的向外下降更陡。ISH 在 ±0.6 mm 内，按 Allen 注释 ID 去除截距与局部 XYZ 线性趋势。MERFISH 在每只供体内使用原分析的脑区等权、脑区×层×半球截距、局部 XYZ、区域/层纯度和细胞数。每个网络使用其自有边界窗口和原始冻结或 LOAO 分数。代码将平台点估计与原输出逐一核验。

固定分数、训练样本和网络掩膜后，按同一空间块聚合各网络梯度回归的影响量，用相同 Rademacher 乘数计算配对空间不确定度，共 9,999 次，原假设为差值为零。1-mm 晶格为主要结果，2-mm 为阻隔尺度敏感性，左右同源块及三只固定动物的同坐标块使用同一乘数。两项锐度对比在每一供体/平台/尺度内作 BH 校正。此方法是固定模型的一阶空间近似，无法覆盖重训、ISH 基因间供体差异或同一 CCF 以外的动物变异。有效块数为各聚类影响量平方权重的逆集中度，低于 8 的区间标记低支持；少于 8 个有贡献块时保留点估计、关闭空间推断。各组固定 3 只供体均值与逐动物区间见 `paired_sharpness_contrasts.csv`。ISH 是一套汇总图谱，无独立动物层估计。

三只动物的生物重复敏感性单列。按动物等权，给出 df=2 的 t 区间和 8 种符号翻转的双侧 P。共享训练集和模板意味着这些依赖于对称、可交换的动物误差假设。最小可达双侧 P 为 .25，不能将大量空间块当成增加了动物样本量。

## 空间皮层柱

官方 Allen CCF 2017 十微米最近皮层表面体素查表给出各位置对应流线的表面锚点。[Allen 几何数据说明](https://ccf-streamlines.readthedocs.io/en/stable/data_files.html) 和 [坐标投影实现](https://github.com/AllenInstitute/ccf_streamlines/blob/main/src/ccf_streamlines/projection.py)。原始 HDF5 及 SHA-256、下载 URL、字节数已存于本目录。CCF 原点为图谱索引 (0,0,0)，顺序 AP、DV、ML，与亚毫米分析的 CCF 体素轴一致。原始 mm 乘 1,000 转 µm，右半球 z>5700 µm 时按官方坐标镜像 z'=11400−z，再向下取整为 10 µm 体素并按 C 顺序展平。在左侧表面查找后，仍按原半球分析。未命中的点不做相邻补值。覆盖率和按解剖层到表面锚点的距离另表列出。此处的位移用于校验，不参与拟合。

10 µm 列为同一官方流线锚点。400 µm 为主要空间邻域，200/800 µm 为尺度敏感性。依据曲线投影后的三维表面锚点在同一立方网格、同侧同脑区分组，400 µm 是格子的边长。这个空间位置代表 CCF 估计的径向组织，不可对应为某只实验动物组织学证实的同一微柱。

逐动物使用两个网络均在 ±0.6 mm 的同一批体素。在含浅、深层的同一组表面邻域中分别拟合两个网络的 score ~ distance × layer + XYZ + patch 固定效应。结果为 (第一网络浅层锐度−深层锐度)−(第二网络浅层锐度−深层锐度)，即 network×layer×distance 交互。patch_FE 拟合每个邻域自己的截距，一个邻域内每层至少有一个观测。`patch_by_layer_FE` 要求每个层在同一邻域至少有两个观测并分层设截距，使层差在各层各自的邻域内估计。要求共同窗口内两种层、两个网络都跨过零距离，至少 3 个邻域和 12 个体素，残差化后距离交互需有非零可辨识方差。列出每只动物全部十组网络对×两种层对，包括估计失败的情形。逐动物空间区间与全层分析一致，使用 1-mm 块。每一动物、模型和粒度内，对两项指定网络对×两种层对构成的四项检验作 BH 校正，其他八组网络对×两种层对构成独立的探索家族。不可估计的检验在多重比较分母中保留。两网络的区间使用同一位置的空间随机扰动。

ISH 体素表和 MERFISH 的逐动物体素表含 s0 至 s4 预测分数及 d0 至 d4 距离。对应的锚点表按同一顺序，同时保留三维坐标。交互逐动物表、层内支持量和三动物敏感性见 `network_layer_distance_interactions.csv` 与 `interaction_donor_sensitivity.csv`。
""",encoding="utf-8")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
