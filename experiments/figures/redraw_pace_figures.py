"""Rebuild the final-project figure set from frozen PACE data.

Run: .venv/bin/python experiments/figures/redraw_pace_figures.py
All maps use EPSG:6538; incoming annotation and Place Pulse points are
transformed from WGS84 before plotting. Output is PNG and editable SVG.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon as MplPolygon
import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.ops import transform

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures"
OUT.mkdir(exist_ok=True)
TO_M = Transformer.from_crs(4326, 6538, always_xy=True).transform

BG = "#F5F8FC"
WHITE = "#FFFFFF"
INK = "#172338"
MUTED = "#5F7088"
LINE = "#D8E1ED"
BLUE = "#386FD1"
PALE = "#DDEBFF"
TEAL = "#29A9A1"
TEAL_PALE = "#DDF5F1"
SLATE = "#7C8EA8"
SLATE_PALE = "#E7ECF3"
CORAL = "#D87868"
CORAL_PALE = "#FCE9E5"
HEAT = LinearSegmentedColormap.from_list("pace", ["#E8F1FB", "#A5C7EE", BLUE, "#143A78"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": LINE, "figure.facecolor": BG,
    "savefig.facecolor": BG, "svg.fonttype": "none",
    "axes.unicode_minus": False,
})


def data(path):
    return json.loads((ROOT / path).read_bytes())


def canvas(code, title, subtitle, source=""):
    fig = plt.figure(figsize=(13.33, 7.5), facecolor=BG)
    fig.text(.045, .94, f"PACE   /   {code}", fontsize=10, weight="bold", color=BLUE)
    fig.text(.045, .885, title, fontsize=24, weight="bold", color=INK)
    fig.text(.045, .842, subtitle, fontsize=11, color=MUTED)
    fig.add_artist(plt.Line2D([.045, .955], [.816, .816], transform=fig.transFigure, color=LINE, lw=1))
    if source:
        fig.text(.045, .028, source, fontsize=8.6, color=MUTED)
    return fig


def axes_card(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_facecolor(WHITE)
    for spine in ax.spines.values(): spine.set_visible(False)
    return ax


def card(ax, xy, wh, fill=WHITE, edge=LINE, radius=.025, linewidth=1.1, dashed=False):
    patch = FancyBboxPatch(xy, *wh, boxstyle=f"round,pad=0.012,rounding_size={radius}",
                           facecolor=fill, edgecolor=edge, lw=linewidth,
                           linestyle=(0,(5,4)) if dashed else "solid", transform=ax.transAxes)
    ax.add_patch(patch)
    return patch


def text(ax, x, y, s, size=12, weight="normal", color=INK, va="center", ha="left"):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=size, fontweight=weight,
            color=color, va=va, ha=ha)


def arrow(ax, a, b, color=SLATE, lw=1.8):
    ax.add_patch(FancyArrowPatch(a, b, transform=ax.transAxes, arrowstyle="-|>",
                                 mutation_scale=13, lw=lw, color=color,
                                 connectionstyle="arc3,rad=0"))


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=190, facecolor=BG)
    plt.close(fig)
    print("saved", name, flush=True)


def clean_axes(ax, grid=True):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(length=0, labelsize=9, pad=7)
    if grid:
        ax.grid(axis="y", color=LINE, lw=.8, zorder=0)
        ax.set_axisbelow(True)


def polys(ax, geom, face, edge="none", lw=.5, alpha=1, z=1):
    parts = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    for p in parts:
        ax.add_patch(MplPolygon(np.asarray(p.exterior.coords), closed=True,
                                facecolor=face, edgecolor=edge, lw=lw, alpha=alpha, zorder=z))


def map_axis(ax, bounds, pad=.04):
    x0,y0,x1,y1=bounds;dx=x1-x0;dy=y1-y0
    ax.set_xlim(x0-dx*pad,x1+dx*pad);ax.set_ylim(y0-dy*pad,y1+dy*pad)
    ax.set_aspect("equal");ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)


def projected_blocks(area):
    rows=data(f"data/processed/nyc-2026-11-09-block-inputs/{area}/blocks.geojson")["features"]
    return {f["properties"]["block_id"]:transform(TO_M,shape(f["geometry"])) for f in rows}


def labeled_blocks():
    d=data("data/annotations/demo_stroll_exam_merged_v1.json")
    return {(b["area"],b["block"]):b["consensus"] for b in d["blocks"] if b["consensus"]}


def map_land():
    return shape(data("outputs/pace_manhattan/city.json")["land"])


def figure_a1():
    fig=canvas("A1 / OVERVIEW", "From city data to a walkable area",
               "One scoring slot, three method candidates, one shared area-growth engine.",
               "Inputs: OSM POIs / buildings / hours; NYCWalks network; independent human-labeled exam.")
    ax=axes_card(fig,[.045,.10,.91,.68]);ax.axis("off")
    inputs=[("POIs", "theme + mix"),("Walk network", "reachability"),("Building blocks", "spatial units"),("Opening hours", "availability")]
    for i,(head,detail) in enumerate(inputs):
        x=.035+i*.242
        card(ax,(x,.81),(.215,.13),fill=BG,edge=LINE)
        text(ax,x+.018,.895,head,12,"bold");text(ax,x+.018,.84,detail,9,color=MUTED)
        arrow(ax,(x+.108,.80),(x+.108,.725))
    card(ax,(.085,.585),(.83,.12),fill=WHITE,edge=BLUE,linewidth=1.5)
    text(ax,.11,.66,"01",11,"bold",BLUE);text(ax,.17,.66,"Create street-bounded cells",15,"bold")
    text(ax,.17,.61,"Assign POIs and access points to each cell",10,color=MUTED)
    arrow(ax,(.5,.58),(.5,.525))
    card(ax,(.085,.405),(.83,.105),fill=PALE,edge=BLUE,linewidth=1.5)
    text(ax,.11,.465,"02",11,"bold",BLUE);text(ax,.17,.465,"Score candidate cells",15,"bold")
    text(ax,.17,.415,"Statistical recipe",10,"bold",BLUE)
    text(ax,.49,.415,"GCN",10,"bold",SLATE)
    text(ax,.70,.415,"BID fence",10,"bold",SLATE)
    arrow(ax,(.5,.40),(.5,.345))
    card(ax,(.085,.235),(.83,.095),fill=WHITE,edge=TEAL,linewidth=1.5)
    text(ax,.11,.285,"03",11,"bold",TEAL);text(ax,.17,.285,"Grow a connected area under the walking budget",14,"bold")
    arrow(ax,(.5,.23),(.5,.175))
    card(ax,(.085,.045),(.83,.115),fill=TEAL_PALE,edge=TEAL,linewidth=1.5)
    text(ax,.11,.105,"04",11,"bold",TEAL);text(ax,.17,.105,"Return an irregular area + highlighted places",14,"bold")
    text(ax,.17,.055,"Validate against independent human judgments",10,color=MUTED)
    save(fig,"A1_overview_flow")


def figure_a2():
    fig=canvas("A2 / OPTIMIZER", "How the area grows",
               "At each step, compare the next adjacent cells; keep the best feasible area seen so far.",
               "Illustrative growth snapshot. Registered failure: relative scoring can still force a weak area in a negative window.")
    left=axes_card(fig,[.045,.13,.53,.64]);left.axis("off")
    steps=[("01  Snap origin", "Attach the query to a walkable segment."),
           ("02  Enumerate frontier", "Try adjacent cells and shortest connectors."),
           ("03  Compare gain / cost", "Score gain + new uses per added walk distance."),
           ("04  Check feasibility", "Connected; theme present; ≥3 other uses; within time."),
           ("05  Store best", "Repeat until no feasible expansion remains.")]
    for i,(head,detail) in enumerate(steps):
        y=.83-i*.18
        card(left,(.03,y),(.92,.125),fill=PALE if i==2 else WHITE,edge=BLUE if i==2 else LINE)
        text(left,.06,y+.082,head,13,"bold",BLUE if i==2 else INK)
        text(left,.06,y+.035,detail,9.8,color=MUTED)
        if i<4:arrow(left,(.49,y-.008),(.49,y-.047),BLUE)
    right=axes_card(fig,[.60,.30,.34,.47]);right.axis("off")
    right.set_xlim(0,6);right.set_ylim(0,6);right.set_aspect("equal")
    selected={(2,1),(2,2),(3,2),(3,3),(4,3),(4,4)}
    frontier={(1,1),(1,2),(2,3),(3,4),(4,2),(5,4)}
    for x in range(6):
        for y in range(6):
            c=BLUE if (x,y) in selected else TEAL_PALE if (x,y) in frontier else SLATE_PALE
            right.add_patch(FancyBboxPatch((x+.07,y+.07),.86,.86,boxstyle="round,pad=0,rounding_size=.08",
                                           fc=c,ec=WHITE,lw=1.2))
    right.plot(2.5,1.5,"o",ms=10,mfc=WHITE,mec=INK,mew=2)
    fig.text(.61,.255,"Selected cell",color=BLUE,fontsize=10,weight="bold")
    fig.text(.75,.255,"Frontier",color=TEAL,fontsize=10,weight="bold")
    fig.text(.61,.16,"REGISTERED DEFECT",fontsize=10,color=CORAL,weight="bold")
    fig.text(.61,.125,"0 refusals in the negative exam window.",fontsize=11,color=INK)
    fig.text(.61,.09,"Next step: an absolute quality threshold.",fontsize=10,color=MUTED)
    save(fig,"A2_growth_detail")


def figure_b1():
    fig=canvas("B1 / DATA", "Street-view camera locations",
               "Three annotation rounds cover distinct Manhattan windows; symbol size separates the rounds.",
               "Whole-window sampling. Flushing is excluded because it lies outside Manhattan.")
    ax=axes_card(fig,[.18,.12,.50,.64]);land=map_land();polys(ax,land,SLATE_PALE,LINE,.45)
    groups=[("Research set", "nyc_streetview_v1",["soho","hudson_yards","nomad"],SLATE,8),
            ("Positive exam", "demo_stroll_eval_v1",["upper_west","east_village"],BLUE,15),
            ("Negative exam", "demo_stroll_neg_v1",["carnegie_hill"],CORAL,27)]
    counts=[]
    for name,folder,areas,color,size in groups:
        pts=[]
        for area in areas:
            features=data(f"data/annotations/{folder}/points/{area}_points.geojson")["features"]
            pts += [TO_M(*f["geometry"]["coordinates"]) for f in features]
        counts.append((name,len(pts),color))
        if pts:ax.scatter(*np.asarray(pts).T,s=size,color=color,alpha=.65,edgecolor=WHITE,lw=.3,zorder=3)
    map_axis(ax,land.bounds,.04)
    side=axes_card(fig,[.72,.18,.23,.54]);side.axis("off")
    text(side,.02,.93,"ANNOTATION ROUNDS",10,"bold",MUTED)
    for i,(name,n,color) in enumerate(counts):
        y=.76-i*.27
        side.scatter([.06],[y],s=130,c=color,transform=side.transAxes)
        text(side,.18,y+.04,name,11,"bold")
        text(side,.18,y-.055,f"{n:,} camera positions",10,color=MUTED)
    save(fig,"B1_camera_points")


def figure_b2():
    fig=canvas("B2 / DATA", "Place Pulse: external human judgments",
               "Observed Street View positions used for perception modeling, independent of the stroll exam.",
               "Source: Place Pulse 2.0; six perception dimensions have different available vote counts.")
    ax=axes_card(fig,[.18,.12,.50,.64]);land=map_land();polys(ax,land,SLATE_PALE,LINE,.45)
    points=data("data/raw/manhattan-demo/placepulse_points.json")["points"]
    coords=np.asarray([TO_M(*p["coords"]) for p in points])
    ax.scatter(coords[:,0],coords[:,1],s=17,color=BLUE,alpha=.75,edgecolor=WHITE,lw=.4,zorder=3)
    map_axis(ax,land.bounds,.04)
    side=axes_card(fig,[.72,.18,.23,.54]);side.axis("off")
    text(side,.03,.85,f"{len(points):,}",33,"bold",BLUE)
    text(side,.03,.72,"judged locations",11,color=MUTED)
    text(side,.03,.52,"6 perception dimensions",13,"bold")
    text(side,.03,.43,"421–444 positions per dimension",10,color=MUTED)
    text(side,.03,.22,"External source",11,"bold",TEAL)
    text(side,.03,.13,"No stroll labels used here",10,color=MUTED)
    save(fig,"B2_placepulse_points")


def figure_b3():
    fig=canvas("B3 / DATA", "Human-label exam: composition and quality",
               "Five-category consensus, inter-rater agreement, and hidden repeat-question checks.",
               "Consensus blocks: 122. Extreme classes (stroll / noncommercial) define the primary precision measure.")
    merged=data("data/annotations/demo_stroll_exam_merged_v1.json")
    dist=Counter(b["consensus"] for b in merged["blocks"] if b["consensus"])
    rounds=[data("data/annotations/demo_stroll_eval_v1/stroll_consensus_v1.json"),
            data("data/annotations/demo_stroll_neg_v1/stroll_consensus_v1.json")]
    a=axes_card(fig,[.055,.18,.28,.53]);b=axes_card(fig,[.37,.18,.27,.53]);c=axes_card(fig,[.68,.18,.27,.53])
    for ax in (a,b,c):clean_axes(ax)
    keys=["A","C","B","D","E"];names=["Stroll","Mixed","Destination","Service","Noncommercial"]
    vals=[dist[k] for k in keys];bars=a.barh(np.arange(5),vals,color=[BLUE,"#8DB8EA",SLATE,"#AAB7C8",INK],height=.58)
    a.set_yticks(range(5),names);a.invert_yaxis();a.set_xlim(0,max(vals)*1.2);a.grid(axis="x",color=LINE,lw=.8);a.grid(axis="y",visible=False)
    for bar,n in zip(bars,vals):a.text(n+1,bar.get_y()+bar.get_height()/2,str(n),va="center",fontsize=9)
    a.set_title("CLASS MIX",loc="left",fontsize=11,weight="bold",pad=15)
    metrics=["Raw agreement","Cohen's κ","Extreme-class"]
    x=np.arange(3);w=.32
    for j,r in enumerate(rounds):
        z=r["agreement"];v=[z["raw_agreement"],z["cohens_kappa"],z["two_pole_agreement"]]
        b.bar(x+(j-.5)*w,v,w,color=BLUE if j==0 else SLATE,label="Positive" if j==0 else "Negative")
    b.set_xticks(x,["Raw","Kappa","Extremes"]);b.set_ylim(0,1.12);b.legend(frameon=False,fontsize=8,loc="upper left")
    b.set_title("TWO RATERS",loc="left",fontsize=11,weight="bold",pad=15)
    repeat=[]
    for r in rounds:
        repeat.extend(t["agree"]/t["total"] for t in r["repeat_self_consistency"])
    c.bar(range(len(repeat)),repeat,color=[BLUE,BLUE,SLATE,SLATE],width=.58)
    c.set_xticks(range(len(repeat)),["P1-1","P1-2","N1-1","N1-2"]);c.set_ylim(0,1.12)
    c.axhline(np.mean(repeat),color=CORAL,lw=1.5,ls="--")
    c.set_title(f"HIDDEN REPEATS  /  mean {np.mean(repeat):.0%}",loc="left",fontsize=11,weight="bold",pad=15)
    save(fig,"B3_label_quality")


def figure_c1():
    fig=canvas("C1 / METHODS", "Three candidate scoring heads",
               "All methods are judged under the same walking budget and area-growth procedure.",
               "BID is an administrative fence, not a learned score; no BID polygons cover the two positive exam windows.")
    ax=axes_card(fig,[.045,.12,.91,.65]);ax.axis("off")
    columns=[(.02,BLUE,PALE,"STATISTICAL RECIPE","Winning deployable head",
              ["Theme count + density","Use diversity + compactness","No training labels required"],"73.2% mean precision"),
             (.355,SLATE,SLATE_PALE,"GCN SCORE","Learned but unstable",
              ["104 POI classes + geometry","Multi-hop graph smoothing","Ordinal ridge score"],"AUC 0.61; no gain"),
             (.69,SLATE,WHITE,"BID FENCE","Not a viable local baseline",
              ["Official commercial boundary","No time-budget awareness","No polygons in exam windows"],"0 eligible polygons")]
    for x,color,fill,title,sub,bullets,result in columns:
        card(ax,(x,.08),(.29,.84),fill=fill,edge=color,linewidth=1.5,dashed=title=="BID FENCE")
        text(ax,x+.025,.855,title,13,"bold",color)
        text(ax,x+.025,.795,sub,10,color=MUTED)
        for i,s in enumerate(bullets):
            text(ax,x+.025,.67-i*.105,"•  "+s,10.5)
        ax.plot([x+.025,x+.265],[.28,.28],transform=ax.transAxes,color=LINE,lw=1)
        text(ax,x+.025,.19,result,12,"bold",color)
    save(fig,"C1_three_methods")


EXAM=data("outputs/demo_stroll_exam_balanced_v1/results.json")
ROWS=[r for r in EXAM["queries"] if r["status"]=="ok"]


def figure_c3():
    # GCN arm lives in the poibuf run — same 122-query grid, demo/matched/circle
    # reproduce the balanced run exactly (verified); join it in by query key.
    gcn_exam = data("outputs/demo_stroll_exam_poibuf_v1/results.json")
    gcn_rows = {(r["area"], r["origin_block"], r["theme"]): r.get("precision_gcn")
                for r in gcn_exam["queries"] if r["status"] == "ok"}
    demo=np.array([r["precision_demo"] for r in ROWS if r.get("precision_demo") is not None])
    gcn=np.array([gcn_rows.get((r["area"], r["origin_block"], r["theme"]))
                  for r in ROWS if gcn_rows.get((r["area"], r["origin_block"], r["theme"])) is not None])
    circ=np.array([r["precision_matched"] for r in ROWS if r.get("precision_matched") is not None])
    n_ok=sum(1 for r in EXAM["queries"] if r["status"]=="ok")
    fig=canvas("C3 / EVALUATION", f"Mean precision per method — {n_ok} valid queries",
               "Each dot is one query's two-pole precision (browse vs non-commercial blocks); diamonds mark means.",
               "All three medians sit at 100% — the separation lives in how far the imperfect queries fall. "
               "The dashed line is the 66.1% random-placement base rate.")
    ax=axes_card(fig,[.075,.16,.62,.58]);clean_axes(ax,grid=False)
    arms=[("Statistical recipe",demo,BLUE),("GCN scorer",gcn,SLATE),("Matched circle",circ,LINE)]
    for i,(name,values,color) in enumerate(arms):
        rng=np.random.default_rng(7+i)
        y=numpy_row=len(arms)-1-i
        ax.scatter(values,y+rng.uniform(-.16,.16,len(values)),s=17,color=color,alpha=.38,
                   edgecolor="none",zorder=3)
        ax.scatter([values.mean()],[y],marker="D",s=150,color=color,edgecolor=WHITE,lw=1.4,zorder=5)
        ax.text(values.mean(),y+.30,f"{values.mean():.1%}",ha="center",va="bottom",
                fontsize=13,fontweight="bold",color=color,zorder=6)
        ax.hlines(y,-.02,1.02,color=LINE,lw=.9,zorder=1)
    ax.axvline(.661,color=CORAL,lw=1.5,ls="--",zorder=2)
    ax.text(.661,-.62,"66.1% base rate",color=CORAL,fontsize=10,ha="center",va="top")
    ax.set_xlim(-.03,1.05);ax.set_ylim(-.75,len(arms)-.3)
    ax.set_yticks(range(len(arms)),[a[0] for a in arms][::-1])
    ax.set_xticks(np.linspace(0,1,6),[f"{v:.0%}" for v in np.linspace(0,1,6)])
    ax.grid(axis="x",color=LINE,lw=.8,zorder=0);ax.set_axisbelow(True)
    side=axes_card(fig,[.75,.16,.20,.58]);side.axis("off")
    for i,(name,values,color) in enumerate(arms):
        y=.87-i*.33
        text(side,.04,y,f"{values.mean():.1%}",28,"bold",color)
        text(side,.04,y-.105,f"{name}  ·  n={len(values)}",9,color=MUTED)
    text(side,.04,.08,"means over per-query precision",9,color=MUTED)
    save(fig,"C3_precision_distribution")


def figure_d1():
    fig=canvas("D1 / DIAGNOSTICS", "Where the win holds — and where it fails",
               "Area, theme and refusal behavior expose the limits hidden by an overall mean.",
               "Negative-window precision is 0%, and the method refuses 0 requests there: a registered defect.")
    aa=axes_card(fig,[.055,.18,.27,.53]);ab=axes_card(fig,[.37,.18,.28,.53]);ac=axes_card(fig,[.70,.18,.25,.53])
    for ax in (aa,ab,ac):clean_axes(ax)
    areas=["upper_west","east_village","carnegie_hill"]
    per=[np.mean([r["precision_demo"] for r in ROWS if r["area"]==area and r.get("precision_demo") is not None] or [0]) for area in areas]
    aa.bar(range(3),per,color=[BLUE,"#8DB8EA",CORAL_PALE],edgecolor=[BLUE,BLUE,CORAL],width=.55)
    aa.set_xticks(range(3),["Upper West","East Village","Carnegie Hill"],rotation=14,ha="right")
    aa.set_ylim(0,1.03);aa.set_yticks([0,.5,1],["0%","50%","100%"]);aa.axhline(.661,color=CORAL,ls="--",lw=1)
    for i,v in enumerate(per):aa.text(i,v+.035,f"{v:.0%}",ha="center",weight="bold",fontsize=11,color=CORAL if i==2 else INK)
    aa.set_title("BY WINDOW",loc="left",fontsize=11,weight="bold",pad=15)
    themes=["shopping","food","coffee","dessert","art","books"]
    demo=[np.mean([r["precision_demo"] for r in ROWS if r["theme"]==t and r.get("precision_demo") is not None] or [0]) for t in themes]
    circ=[np.mean([r["precision_matched"] for r in ROWS if r["theme"]==t and r.get("precision_matched") is not None] or [0]) for t in themes]
    y=np.arange(6);ab.barh(y+.18,demo,.34,color=BLUE,label="Recipe");ab.barh(y-.18,circ,.34,color=SLATE,label="Circle")
    ab.set_yticks(y,[t.title() for t in themes]);ab.invert_yaxis();ab.set_xlim(0,1.05)
    ab.grid(axis="x",color=LINE,lw=.8);ab.grid(axis="y",visible=False)
    ab.legend(frameon=False,fontsize=8,loc="lower right");ab.set_title("BY THEME",loc="left",fontsize=11,weight="bold",pad=15)
    book_delta=demo[-1]-circ[-1]
    ab.text(.04,5.6,f"Books  {book_delta:+.0%} vs circle",fontsize=10,color=BLUE,weight="bold")
    counts=[sum(r["area"]==a for r in EXAM["queries"]) for a in areas]
    refused=[sum(r["area"]==a and r["status"]!="ok" for r in EXAM["queries"]) for a in areas]
    ac.bar(range(3),np.array(counts)-refused,color=SLATE,width=.54)
    ac.bar(range(3),refused,bottom=np.array(counts)-refused,color=CORAL,width=.54)
    ac.set_xticks(range(3),["Upper West","East Village","Carnegie Hill"],rotation=14,ha="right")
    ac.set_ylim(0,max(counts)*1.12)
    for i,(n,r) in enumerate(zip(counts,refused)):
        ac.text(i,n+1,f"{r}/{n} refused",ha="center",fontsize=9,color=CORAL if i==2 else MUTED)
    ac.set_title("REFUSAL BEHAVIOR",loc="left",fontsize=11,weight="bold",pad=15)
    save(fig,"D1_multidimension")


def figure_d2():
    pairs=np.asarray([(r["footprint_m2"]/10000,r["precision_demo"]) for r in ROWS
                      if r.get("footprint_m2") and r.get("precision_demo") is not None])
    from scipy.stats import spearmanr
    rho,pvalue=spearmanr(pairs[:,0],pairs[:,1])
    fig=canvas("D2 / DIAGNOSTICS", "Precision is not bought by a smaller footprint",
               f"Each point is one recommendation; Spearman rho = {rho:+.2f} (p = {pvalue:.2f}).",
               f"n = {len(pairs)} queries; area shown in hectares (10,000 m²). Matched-circle comparison controls footprint size in C3.")
    ax=axes_card(fig,[.10,.18,.78,.56]);clean_axes(ax)
    ax.scatter(pairs[:,0],pairs[:,1],s=30,color=BLUE,alpha=.54,edgecolor=WHITE,lw=.5)
    ax.set_xscale("log");ax.set_ylim(-.05,1.05)
    ax.set_yticks(np.linspace(0,1,6),[f"{v:.0%}" for v in np.linspace(0,1,6)])
    ax.set_xlabel("Recommended footprint (hectares)",labelpad=10)
    ax.set_ylabel("Precision",labelpad=10)
    ax.axhline(.732,color=BLUE,lw=1.6)
    ax.axhline(.661,color=CORAL,ls="--",lw=1.2)
    ax.text(pairs[:,0].max()*1.05,.745,"73.2% mean",color=BLUE,fontsize=10)
    ax.text(pairs[:,0].max()*1.05,.675,"66.1% base",color=CORAL,fontsize=10)
    save(fig,"D2_precision_footprint")


def soho_consensus():
    votes=defaultdict(dict)
    for a in ("001","002"):
        path=ROOT/f"data/annotations/nyc_streetview_v1/responses/{a}.jsonl"
        for line in path.read_text().splitlines():
            if not line.strip():continue
            r=json.loads(line)
            if r.get("area")=="soho" and r.get("field")=="stroll" and r.get("kind")=="rating":
                votes[r["block"]][r["annotator"]]=r["value"]
    return {b:v["001"] for b,v in votes.items() if v.get("001")==v.get("002") and v.get("001")!="X"}


def figure_e1():
    for part in ("demo","demo/engine","demo/data_prep"):
        sys.path.insert(0,str(ROOT/part))
    from area_engine import AreaEngine
    engine=AreaEngine()
    result=engine.recommend(299966.21,61822.91,"shopping",30,depart_at="2026-12-01T14:00",enrich=False)
    area=shape(result["geometry"])
    blocks=projected_blocks("soho");labels=soho_consensus()
    fig=canvas("E1 / VISUAL EVIDENCE", "SoHo: recommended area vs human labels",
               "The boundary captures stroll-worthy blocks while excluding noncommercial blocks.",
               "SoHo research set: strict two-rater consensus; unlabeled or middle-category blocks are neutral.")
    ax=axes_card(fig,[.08,.13,.66,.64])
    counts=Counter()
    for bid,g in blocks.items():
        label=labels.get(bid);inside=area.covers(g.representative_point())
        color=TEAL if label=="A" else CORAL if label=="E" else SLATE_PALE
        polys(ax,g,color,WHITE,.7,alpha=.78 if label in ("A","E") else 1)
        if label in ("A","E") and inside:counts[label]+=1
    polys(ax,area,"none",BLUE,2.8,z=5)
    ax.scatter(*result["origin"],marker="o",s=100,c=BLUE,edgecolor=WHITE,lw=2,zorder=7)
    bounds=np.asarray([g.bounds for g in blocks.values()]);b=(bounds[:,0].min(),bounds[:,1].min(),bounds[:,2].max(),bounds[:,3].max())
    map_axis(ax,b,.05)
    side=axes_card(fig,[.77,.22,.18,.49]);side.axis("off")
    for i,(head,num,color,detail) in enumerate([("Stroll",counts["A"],TEAL,"inside area"),
                                                  ("Noncommercial",counts["E"],CORAL,"inside area")]):
        y=.82-i*.36;text(side,.02,y,head,11,"bold",color)
        text(side,.02,y-.13,str(num),31,"bold",color);text(side,.25,y-.13,detail,9,color=MUTED)
    text(side,.02,.11,f"{len(result['cells'])} area cells",10,"bold",BLUE)
    save(fig,"E1_soho_recommend_vs_labels")


def three_window_maps(code,title,subtitle,values,filename,source,notes,missing_areas=()):
    fig=canvas(code,title,subtitle,source)
    labels=labeled_blocks()
    windows=[("Upper West Side","upper_west"),("East Village","east_village"),("Carnegie Hill","carnegie_hill")]
    for i,(name,area) in enumerate(windows):
        ax=axes_card(fig,[.05+i*.305,.19,.27,.52]);blocks=projected_blocks(area)
        for bid,g in blocks.items():
            v=values(area,bid,labels)
            polys(ax,g,HEAT(v) if v is not None else SLATE_PALE,WHITE,.6,z=2)
        bb=np.asarray([g.bounds for g in blocks.values()]);b=(bb[:,0].min(),bb[:,1].min(),bb[:,2].max(),bb[:,3].max())
        map_axis(ax,b,.06)
        if area in missing_areas:
            ax.text(.5,.5,"NO MODEL SCORE",transform=ax.transAxes,ha="center",va="center",
                    fontsize=12,weight="bold",color=MUTED,
                    bbox=dict(boxstyle="round,pad=.5",facecolor=WHITE,edgecolor=LINE))
        fig.text(.05+i*.305,.735,name,fontsize=13,weight="bold",color=INK)
        fig.text(.05+i*.305,.14,notes[i],fontsize=10,color=CORAL if i==2 else MUTED)
    cb_ax=fig.add_axes([.69,.10,.25,.022])
    cb=plt.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap=HEAT),cax=cb_ax,orientation="horizontal")
    cb.set_ticks([0,.5,1]);cb.set_ticklabels(["0 / low","0.5","1 / high"]);cb.ax.tick_params(labelsize=9,length=0)
    save(fig,filename)


def figure_e2():
    ladder={"A":1.,"C":.75,"B":.5,"D":.25,"E":0.}
    three_window_maps("E2 / HUMAN LANDSCAPE", "The stroll-worthiness landscape",
                      "122 consensus labels mapped from five classes to a continuous 0–1 score.",
                      lambda area,bid,labels:ladder.get(labels.get((area,bid))),
                      "E2_stroll_heat_surface",
                      "A = 1.0, C = 0.75, B = 0.5, D = 0.25, E = 0.0. Pale negative window is the intended test contrast.",
                      ["Positive exam window","Positive exam window","Negative window: mostly low"])


def figure_f1():
    city=data("outputs/pace_manhattan/city.json")
    pred=data("outputs/pace_manhattan/perception.json")["predictions"]
    segments=city["segments"]
    lines=[np.asarray(s["coords"]) for s in segments]
    dims=[("lively","Liveliness"),("boring","Boredom"),("depressing","Oppression"),
          ("safety","Perceived safety"),("beautiful","Beauty"),("wealthy","Wealth")]
    fig=canvas("F1 / PERCEPTION", "Six inferred street-perception layers",
               "Model predictions on Manhattan walking segments, with a shared 0–1 scale.",
               "Two-hop graph ridge trained on Place Pulse. Beauty is a constant-degenerate dimension, not spatial evidence.")
    land=map_land()
    for i,(dim,label) in enumerate(dims):
        ax=axes_card(fig,[.05+(i%3)*.305,.47-(i//3)*.32,.26,.28])
        v=np.asarray(pred[dim],float)
        collection=LineCollection(lines,cmap=HEAT,norm=Normalize(0,1),linewidths=.6,alpha=.92)
        collection.set_array(v);collection.set_rasterized(True);ax.add_collection(collection)
        map_axis(ax,land.bounds,.02)
        ax.set_title(label+("  /  constant" if np.nanmax(v)-np.nanmin(v)<1e-6 else ""),loc="left",fontsize=11,weight="bold",color=CORAL if dim=="beautiful" else INK,pad=8)
    cb_ax=fig.add_axes([.69,.10,.25,.022])
    cb=plt.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap=HEAT),cax=cb_ax,orientation="horizontal")
    cb.set_ticks([0,.5,1]);cb.ax.tick_params(labelsize=9,length=0)
    save(fig,"F1_six_dimension_heatmap")


def figure_f2():
    gcn=data("outputs/gcn_stroll_ordinal_v1/results.json")
    scores=gcn["runs"]["ladder"]["exam_block_scores"]
    three_window_maps("F2 / NEGATIVE RESULT", "GCN scores do not transfer reliably",
                      "East Village retains a weak signal; Upper West Side nearly collapses. Carnegie Hill was not scored.",
                      lambda area,bid,_:scores.get(area,{}).get(bid),
                      "F2_gcn_scores_heatmap",
                      "Frozen GCN ordinal run includes only two positive exam windows. The negative-window claim is not supported by this artifact.",
                      ["Near-zero separation","Residual signal","Outside frozen GCN exam"],
                      missing_areas=("carnegie_hill",))


def main():
    for fn in [figure_a1,figure_a2,figure_b1,figure_b2,figure_b3,figure_c1,
               figure_c3,figure_d1,figure_d2,figure_e1,figure_e2,figure_f1,figure_f2]:
        fn()


if __name__=="__main__":main()
