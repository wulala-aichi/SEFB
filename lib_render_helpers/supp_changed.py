"""Reassemble S2/S4/S5 from original vector artwork and frozen result tables."""
from __future__ import annotations

import copy
import io
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from lxml import etree as ET
import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject


OUT = Path(__file__).resolve().parent.parent
PUB = OUT.parent
OLD = PUB / "14_unified_dmn_boundary_validation_synthesis" / "figures"
TESTS = PUB / "16_falsifiable_boundary_tests"
PUBLISH = OUT / "figures"
LOCAL = TESTS / "02_local_discrimination"
RADIAL = TESTS / "01_sharpness_columns/single_cell_radial"
SRC = set()
BLUE, RUST, DARK = "#366e91", "#b25936", "#243844"
SVG = "http://www.w3.org/2000/svg"
plt.rcParams.update({"font.family": "Arial", "font.size": 7.2, "axes.labelsize": 7.1,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .55,
                     "axes.labelcolor": DARK, "text.color": DARK, "xtick.color": DARK, "ytick.color": DARK,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
                     "svg.fonttype": "none", "svg.hashsalt": "dmn-supplements-v1"})


def table(path):
    SRC.add(path)
    return pd.read_csv(path)


@dataclass
class Placement:
    stem: str | Path
    # Cropping coordinates use the SVG viewBox with origin in the upper left.
    crop: tuple
    left: float
    top: float
    scale: float
    # Small white masks remove superseded single-letter panel labels.
    letters: tuple = ()


def native_asset(stem, extension):
    if isinstance(stem, Path):
        path = stem.with_suffix("." + extension)
    else:
        path, = OLD.glob(stem+"_*."+extension)
    SRC.add(path)
    return path


def add_svg_container(base, source, rect, destination, scale, prefix):
    old = ET.parse(str(source)).getroot()
    x,y,x2,y2 = rect
    wrapper = ET.Element(f"{{{SVG}}}svg",x=str(destination[0]),y=str(destination[1]),
                         width=str((x2-x)*scale),height=str((y2-y)*scale),
                         viewBox=f"{x} {y} {x2-x} {y2-y}",overflow="hidden")
    ids = {n.get("id"):prefix+n.get("id") for n in old.iter() if n.get("id")}
    for child in old:
        if isinstance(child.tag,str) and ET.QName(child).localname in {"defs","g"}:
            c = copy.deepcopy(child)
            for node in c.iter():
                if node.get("id"): node.set("id",ids[node.get("id")])
                for key,value in list(node.attrib.items()):
                    if value.startswith("#") and value[1:] in ids: node.set(key,"#"+ids[value[1:]])
                    elif "url(#" in value:
                        node.set(key,re.sub(r"url\(#([^)]+)\)",lambda m:"url(#"+ids.get(m[1],m[1])+")",value))
            wrapper.append(c)
    base.append(wrapper)


class Plate:
    def __init__(self,width,height):
        self.width,self.height=width,height
        self.fig=plt.figure(figsize=(width/72,height/72),facecolor="none")
        self.blocks=[]
    def label(self,x,y,letter,title):
        self.fig.text(x/self.width,1-y/self.height,letter,fontsize=10.3,fontweight="bold",va="baseline")
        self.fig.text((x+13)/self.width,1-y/self.height,title,fontsize=8.15,fontweight="bold",va="baseline")
    def text(self,x,y,s,**kwargs):
        self.fig.text(x/self.width,1-y/self.height,s,fontsize=kwargs.pop("fontsize",7),va="baseline",**kwargs)
    def ax(self,x,y,w,h):
        return self.fig.add_axes([x/self.width,1-(y+h)/self.height,w/self.width,h/self.height])
    def place(self,stem,crop,left,top,scale,masks=()):
        self.blocks.append(Placement(stem,crop,left,top,scale,masks))
        for x,y,w,h in masks:
            tx,ty=left+(x-crop[0])*scale,top+(y-crop[1])*scale
            self.fig.add_artist(Rectangle((tx/self.width,1-(ty+h*scale)/self.height),w*scale/self.width,
                                h*scale/self.height,facecolor="white",edgecolor="none",transform=self.fig.transFigure,zorder=1))
    def save(self,name):
        PUBLISH.mkdir(parents=True,exist_ok=True)
        pdfbuf,svgbuf=io.BytesIO(),io.BytesIO()
        self.fig.savefig(pdfbuf,format="pdf",transparent=True)
        self.fig.savefig(svgbuf,format="svg",transparent=True)
        plt.close(self.fig)
        writer=PdfWriter()
        page=writer.add_blank_page(width=self.width,height=self.height)
        front=ET.fromstring(svgbuf.getvalue())
        base=ET.Element(f"{{{SVG}}}svg",nsmap={None:SVG,"xlink":"http://www.w3.org/1999/xlink"},
                        width=f"{self.width}pt",height=f"{self.height}pt",viewBox=f"0 0 {self.width} {self.height}")
        ET.SubElement(base,f"{{{SVG}}}rect",x="0",y="0",width="100%",height="100%",fill="white")
        for i,b in enumerate(self.blocks):
            svgpath=native_asset(b.stem,"svg")
            pdfpage=PdfReader(native_asset(b.stem,"pdf")).pages[0]
            sw,sh=map(float,ET.parse(str(svgpath)).getroot().get("viewBox").split()[2:])
            pw,ph=float(pdfpage.mediabox.width),float(pdfpage.mediabox.height)
            x,y,x2,y2=b.crop
            rx,ry=pw/sw,ph/sh
            pdfpage.cropbox=RectangleObject([x*rx,(sh-y2)*ry,x2*rx,(sh-y)*ry])
            trs=Transformation(ctm=(b.scale/rx,0,0,b.scale/ry,b.left-x*b.scale,
                                    self.height-b.top-(sh-y)*b.scale))
            page.merge_transformed_page(pdfpage,trs,over=True)
            add_svg_container(base,svgpath,b.crop,(b.left,b.top),b.scale,f"part{i}_")
        page.merge_page(PdfReader(pdfbuf).pages[0])
        pdf=PUBLISH/(name+".pdf")
        writer.write(pdf)
        for node in front:
            if isinstance(node.tag,str) and ET.QName(node).localname in {"defs","g"}: base.append(node)
        ET.ElementTree(base).write(str(PUBLISH/(name+".svg")),encoding="utf-8",xml_declaration=True)
        executable=shutil.which("pdftoppm")
        if not executable: raise RuntimeError("The 600-dpi raster export requires Poppler pdftoppm.")
        prefix=PUBLISH/name
        subprocess.run([executable,"-singlefile","-png","-r","600",str(pdf),str(prefix)],check=True)
        with Image.open(prefix.with_suffix(".png")) as im:
            im.save(prefix.with_suffix(".tif"),compression="tiff_lzw",dpi=(600,600))


def whole_brain_gene_effects(plate):
    source = PUB / "15_route1_5ica_ish_and_sc_validation/ica5_allen_ish_gene_concordance.csv"
    data = table(source).query("domain == 'WholeBrain_AllAdult'").set_index("gene")
    assert len(data) == 118 and data.index.is_unique
    # Same plotting rectangle and z-order as original Fig. 4d, in plate points.
    ax = plate.ax(42.09, 476.28, 125.96, 158.58)
    ax.set(xlim=(-.68, .77), ylim=(-.65, .78),
           xticks=[-.50, -.25, 0., .25, .50, .75],
           yticks=np.arange(-.6, .61, .2))
    ax.set_xlabel("MERFISH gene–network ($ρ$)", fontsize=7.1)
    ax.set_ylabel("Allen ISH gene–network ($ρ$)", fontsize=7.1)
    ax.tick_params(labelsize=6.5, width=.65, length=2.4, pad=2.1, colors="#222222")
    for edge in ("bottom","left"):
        ax.spines[edge].set_linewidth(.65)
        ax.spines[edge].set_color("#222222")
    ax.axhline(0., color="#DCDCDC", lw=.6, ls="--", zorder=0)
    ax.axvline(0., color="#DCDCDC", lw=.6, ls="--", zorder=0)
    line_x = np.linspace(-.58, .62, 80)
    networks = [
        (1, "IC1 (SSp)", "o", 15, "#4E89B8", "#2B5C8F", "-", .82, 4,
         {"Lamp5": (8,-9), "Itih3": (8,-8)}),
        (0, "IC0 (DMN)", "^", 14, "#F4C98E", "#C7512C", "--", .80, 3,
         {"Nptx2": (-28,7), "Ptk2b": (1,11), "Sncg": (12,-8)}),
    ]
    for component,label,marker,size,face,edge,style,alpha,z,offsets in networks:
        x = data[f"merfish_r_comp_{component}"]
        y = data[f"ish_r_comp_{component}"]
        slope, intercept = np.polyfit(x, y, 1)
        rho = x.corr(y, method="spearman")
        ax.plot(line_x, slope*line_x+intercept, color=edge, ls=style,
                lw=1.25 if component else 1.2, zorder=z-1)
        ax.scatter(x, y, s=size, marker=marker, facecolors=face, edgecolors=edge,
                   linewidths=.45, alpha=alpha, zorder=z,
                   label=f"{label[:-1]}, $ρ={rho:.2f}^{{***}}$)")
        for gene,offset in offsets.items():
            leader = dict(arrowstyle="-", color=edge, lw=.45, shrinkA=0, shrinkB=2.5)
            if gene == "Ptk2b":
                # Lead around the adjacent Nptx2 triangle from the outside of the label.
                leader.update(relpos=(.9, 0.), connectionstyle="arc3,rad=-.25")
            ax.annotate(gene, (x[gene], y[gene]), xytext=offset, textcoords="offset points",
                        fontsize=5, weight="bold", color=edge, zorder=5,
                        arrowprops=leader)
    ax.legend(loc="upper left", frameon=False, fontsize=4.9, handletextpad=.2)


def genes():
    plate=Plate(530,683)
    plate.place("FigS2",(0,0,512.29,431.94),8,5,1)
    x,y,scale=7,456,1.008
    # Keep the original vector artwork for f/g; draw e from the original gene table.
    left_fg=170.
    plate.place("Fig4",(left_fg,211,512.54,414.88),x+left_fg*scale,y,scale,
                [(178,214,11,12),(363,214,11,12)])
    whole_brain_gene_effects(plate)
    plate.label(13,452,"e","Whole-brain gene effects")
    plate.label(185,452,"f","Unique anchor genes")
    plate.label(367,452,"g","Cross-domain concordance")
    plate.text(360,675,"Bar stars show fixed-prediction nominal P.",fontsize=6.4)
    return plate


def geometry():
    plate=Plate(544,663)
    ish_stem = PUB / "15_route1_5ica_ish_and_sc_validation/allen_ish_200um_voxel_validation/AllenISH_200um_Voxel_5ICA_Validation"
    plate.place(ish_stem,(0,0,529.93,474.21),7,3,1)
    plate.label(10,498,"g","Gain over atlas geometry")
    plate.label(257,498,"h","Fusion weights selected within training folds")
    t=table(LOCAL/"network_summary.csv")
    ax=plate.ax(40,519,171,107)
    for r in t.itertuples():
        k=int(r.component.split("_")[1]); mer=r.platform=="MERFISH"
        y=4-k+(.17 if mer else -.17); col=BLUE if mer else RUST
        ax.hlines(y,100*r.increment_ci_low,100*r.increment_ci_high,color=col,lw=1.15)
        ax.plot(100*r.increment,y,marker="o" if mer else "s",color=col,ls="",ms=3.7)
    ax.axvline(0,color="#777777",lw=.6,ls="--")
    ax.set(yticks=range(5),yticklabels=[f"IC{4-i}" for i in range(5)],ylim=(-.6,4.6),
           xlabel="Combined − geometry (percentage points)")
    ax.spines["left"].set_visible(False);ax.tick_params(axis="y",length=0)
    plate.text(31,511,"MERFISH ●",color=BLUE);plate.text(94,511,"Allen ISH ■",color=RUST)
    ax2=plate.ax(315,522,181,112)
    w=table(LOCAL/"inner_weight_grid.csv")
    pair=table(LOCAL/"local_pairs.csv")
    key=["platform","donor","region","component"]
    evaluable=pair.groupby(key,as_index=False).agg(deployed=("fusion_weight","first"),
                                                    n_weights=("fusion_weight","nunique"))
    assert evaluable.n_weights.eq(1).all()
    selected=w.loc[w.selected].merge(evaluable,on=key,validate="one_to_one",how="inner")
    assert len(selected)==len(evaluable) and np.allclose(selected.deployed,selected.chosen_w) and selected.tuning_supported.all()
    weights=sorted(w.candidate_w.unique())
    keys=[(platform,f"comp_{i}") for platform in ["MERFISH","ISH"] for i in range(5)]
    counts=pd.crosstab([selected.platform,selected.component],selected.chosen_w).reindex(index=keys,columns=weights,fill_value=0)
    frac=counts.div(counts.sum(axis=1),axis=0)
    ax2.imshow(frac,vmin=0,vmax=1,cmap="Blues",aspect="auto",interpolation="nearest")
    for i,row in enumerate(counts.to_numpy()):
        for j,val in enumerate(row):
            ax2.text(j,i,str(val),va="center",ha="center",fontsize=6.5,color="white" if frac.iloc[i,j]>.57 else DARK)
        ax2.text(5.83,i,str(sum(row)),fontsize=6.3,va="center",ha="center")
    ax2.text(5.83,-.9,"n",ha="center",fontsize=6.3)
    ax2.set(xticks=range(len(weights)),xticklabels=[f"{w:g}" for w in weights],
            yticks=range(10),yticklabels=[f"IC{k}" for _ in range(2) for k in range(5)],
            xlim=(-.5,6.15),ylim=(9.5,-.5),xlabel="Nonnegative molecular residual weight")
    for spine in ax2.spines.values():spine.set_visible(False)
    ax2.tick_params(length=0,pad=2)
    ax2.axhline(4.5,color="white",lw=1.5)
    for yc,txt in [(2,"MERFISH"),(7,"ISH")]: ax2.text(-1.9,yc,txt,rotation=90,fontsize=6.6,ha="center",va="center")
    plate.text(271,511,"Cells show counts of evaluated outer folds; shading shows row fractions.",fontsize=6.8)
    return plate


def contrast_panel(plate,x,title,letter,rad,models,xlab):
    plate.label(x,435,letter,title)
    plate.text(x+13,449,"Cubic depth",color=BLUE,fontsize=6.7)
    plate.text(x+78,449,"Natural spline",color=RUST,fontsize=6.7)
    ax=plate.ax(x+64,461,178,112)
    order=[(na,nb,lay) for lay in ["L2/3-L5","L2/3-L6"] for na,nb in [(0,1),(2,1),(3,2)]]
    for j,(label,color,marker) in enumerate(zip(models,[BLUE,RUST],["o","s"])):
        vals=rad[rad.model.eq(label)].set_index(["network_a","network_b","layers"])
        for i,k in enumerate(order):
            r=vals.loc[k]; y=5-i+(.16 if j==0 else -.16)
            ax.hlines(y,r.strict_1mm_ci_low,r.strict_1mm_ci_high,color=color,lw=1)
            ax.plot(r.estimate,y,marker=marker,ms=3.4,markeredgecolor=color,
                    markerfacecolor=color if r.strict_1mm_q_planned_six<.05 else "white",ls="")
    ax.set(yticks=range(6),yticklabels=[f"IC{a}−IC{b}   L{lay[-1]}" for a,b,lay in reversed(order)],
           ylim=(-.55,5.55),xlabel=xlab)
    ax.axvline(0,color="#777777",lw=.65,ls="--")
    ax.spines["left"].set_visible(False);ax.tick_params(axis="y",length=0,pad=3)


def depth():
    plate=Plate(540,617)
    plate.label(9,14,"a","Coordinate-adjusted 3D slopes")
    plate.label(192,14,"b","Network hierarchy and sharpness")
    plate.label(380,14,"c","Layer-resolved sharpness")
    plate.place("Fig2",(174,288,347,476.07),4,22,.96,[(183,289,11,13)])
    plate.place("Fig3",(9,0,169,190),182,24,.95,[(21,8,10,13)])
    plate.text(245,213,"Boundary sharpness (−β, SD/mm)",fontsize=6.3)
    plate.place("Fig3",(380,0,542.80,205),378,24,.965,[(389,1,11,13)])
    plate.label(9,237,"d","Area-by-hemisphere retention")
    plate.place("Fig3",(0,212,164,409.10),7,243,.89,[(2,213,12,13)])
    plate.label(194,237,"e","Depth-only synthetic score at the IC3 boundary")
    plate.text(207,252,"ABCA-1, L2/3−L5. Both scores depend on cortical depth alone.")
    audit=table(RADIAL/"historical_patch_estimand/pure_depth_synthetic_control.csv")
    exact=table(RADIAL/"historical_patch_estimand/fixed_depth_synthetic_recovery.csv")
    old=audit[audit.support.eq("within_layer_span")].set_index("width_um")
    assert set(old.index)=={0,100,200} and len(exact)==1
    ax=plate.ax(315,269,181,102)
    effects=[old.loc[w,"old_sharpness_sup_minus_deep"] for w in [0,100,200]]+[exact.synthetic_slope.iloc[0]]
    texts=["Original, 0 μm","Original, 100 μm","Original, 200 μm","Matched-column model"]
    ax.barh([3,2,1,0],effects,height=.39,color=["#9DAAB1"]*3+[BLUE])
    for k,val in enumerate(effects):
        ax.plot(val,3-k,"o",color=BLUE if k==3 else DARK,ms=3)
        ax.text(max(val,0)+.04,3-k,"≈0" if abs(val)<1e-12 else f"{val:.3f}",va="center",fontsize=7)
    ax.axvline(0,color=DARK,lw=.6)
    ax.set(yticks=[3,2,1,0],yticklabels=texts,xlim=(-.03,1.30),ylim=(-.5,3.5),
           xlabel="Shallow–deep difference (synthetic units/mm)")
    ax.spines["left"].set_visible(False);ax.tick_params(axis="y",length=0)
    plate.text(198,404,"At 0 μm, the original span criterion retained 22 shared columns (137 cells).",fontsize=6.9)
    rad=table(RADIAL/"three_animal_contrast_overview.csv")
    contrast_panel(plate,9,"Observed scores on matched columns","f",rad,["tangent_primary","tangent_natural_depth_spline"],
                   "Network difference in layer contrast (SD/mm)")
    contrast_panel(plate,278,"Nonlinear depth-only control","g",rad,["synthetic_depth_only","synthetic_natural_depth_spline"],
                   "Network difference (synthetic units/mm)")
    plate.text(13,610,"f–g  L5 and L6 denote L2/3−L5 and L2/3−L6. Lines show 1-mm sensitivity intervals; filled points indicate six-test BH q < 0.05.",fontsize=6.65)
    return plate


def main():
    for func,stem in [(genes,"FigS2_Gene_Validation"),(geometry,"FigS4_ISH_and_Geometry"),(depth,"FigS5_Depth_and_Laminar_Controls")]:
        func().save(stem)
    dest=OUT/"scripts/sources_supp_changed.txt"
    src=sorted(p.relative_to(PUB.parent.parent).as_posix() for p in SRC)
    dest.write_text("\n".join(src)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

