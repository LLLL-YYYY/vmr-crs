"""Generate vector editorial figures from fixed results; no experiment is rerun."""
from pathlib import Path
import csv, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"paper"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"axes.labelcolor":"#25374a","text.color":"#233449","axes.edgecolor":"#a4b0bd","xtick.color":"#475569","ytick.color":"#475569"})
blue="#247a9a"; teal="#168778"; orange="#be6c37"; dark="#273c52"
def save(fig,name):
    fig.savefig(OUT/name,bbox_inches="tight",pad_inches=.09)
    plt.close(fig)
def csvrows(name):
    with (ROOT/"results"/name).open() as f: return list(csv.DictReader(f))
# Workflow: vector schematic, not a measured example.
fig,ax=plt.subplots(figsize=(10.3,3.15)); ax.set(xlim=(0,10.3),ylim=(0,3.15)); ax.axis("off")
def box(x,y,w,h,title,detail,color="#eaf3f5",edge=blue):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.04,rounding_size=.10",facecolor=color,edgecolor=edge,linewidth=1.1))
    ax.text(x+w/2,y+h*.66,title,ha="center",va="center",fontsize=9.3,fontweight="bold")
    ax.text(x+w/2,y+h*.30,detail,ha="center",va="center",fontsize=8.1,linespacing=1.15)
def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=12,color="#52677b",linewidth=1.1))
box(.12,1.01,1.36,1.37,"Training fold","Aligned views\n+ label matrix")
box(1.75,1.01,1.45,1.37,"Standardize","Column statistics\nfit on train only")
for y,v in [(1.92,"View 1"),(.60,"View V")]:
    box(3.51,y,1.61,.86,v+" graph","10 nearest rows", "#edf2fa","#6082ad")
    box(5.40,y,1.57,.86,"Relevance","Hit–miss contrast\n+ score z-transform","#edf2fa","#6082ad")
    arrow(5.12,y+.43,5.40,y+.43)
ax.text(4.31,1.70,"⋮",ha="center",fontsize=12)
ax.text(6.18,1.70,"⋮",ha="center",fontsize=12)
arrow(1.48,1.70,1.75,1.70)
for y in [2.35,1.03]: arrow(3.20,1.70,3.51,y); arrow(6.97,y,7.26,1.70)
box(7.26,1.01,1.40,1.37,"Stable order","Pearson gate\nkept, then rejected","#fff3e5",orange)
box(8.94,1.01,1.23,1.37,"Select","First b indices\n→ ML-kNN","#e7f5ef",teal)
arrow(8.66,1.70,8.94,1.70)
ax.text(.12,2.99,"A  TRAIN-ONLY FEATURE SELECTION",fontsize=10,fontweight="bold",color=dark)
ax.text(.12,.27,"B  EVALUATION",fontsize=9,fontweight="bold",color=dark)
ax.text(1.75,.27,"Held-out rows → training standardization → selected coordinates → ML-kNN scores",fontsize=9,color="#475569")
save(fig,"workflow.pdf")
# Historical oriented changes.
s=(OUT/"archive_table.tex").read_text()
names=[]; arr=[]
for line in s.splitlines():
    if re.search(r"\d+\.\d+ /",line):
        parts=line.split(" & "); names.append(parts[0]); pairs=[tuple(map(float,re.findall(r"\d+\.\d+",p))) for p in parts[1:]]
        arr.append([(a-b)*(1 if j==0 else -1) for j,(a,b) in enumerate(pairs)])
a=np.array(arr); norms=np.max(abs(a),axis=0)
cmap=LinearSegmentedColormap.from_list("balance",["#c97c62","#fbfbf9","#3f9f99"])
fig,ax=plt.subplots(figsize=(7.1,3.9))
ax.imshow(a/norms,cmap=cmap,vmin=-1,vmax=1,aspect="auto")
for i in range(len(names)):
    for j in range(4):
        ax.text(j,i,f"{a[i,j]:+.4f}",ha="center",va="center",fontsize=9,fontweight="medium",color="#172b3c")
ax.set_xticks(range(4),["AP ↑","Coverage ↓","HL ↓","RL ↓"]); ax.xaxis.tick_top()
ax.set_yticks(range(len(names)),names); ax.tick_params(length=0,pad=7)
ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,len(names),1),minor=True)
ax.grid(which="minor",color="white",lw=1.4);ax.tick_params(which="minor",bottom=False,left=False)
for spine in ax.spines.values(): spine.set_visible(False)
fig.text(.16,.015,"Teal: favorable   •   Rust: unfavorable   •   * different label counts",fontsize=8.2)
fig.subplots_adjust(bottom=.10)
save(fig,"historical_gains.pdf")
# AP corrected intervals, direct raw CSV.
r=[x for x in csvrows("matched_corrected_tests.csv") if x["metric"]=="AP"]
base=["Flat Relief","No gate","Marginal","Ridge rank","Singleton projection"]
fig,axs=plt.subplots(1,2,figsize=(8.4,3.2),sharey=True,sharex=True)
for ax,ds in zip(axs,["EMOTIONS","YEAST"]):
    ax.axvline(0,ls="--",color="#8594a1",lw=1)
    for i,b in enumerate(base):
        x=next(t for t in r if t["dataset"]==ds and t["baseline"]==b)
        d,lo,hi,p=[float(x[k]) for k in ("difference","ci_low","ci_high","holm_p")]
        ax.errorbar(d,i,xerr=[[d-lo],[hi-d]],fmt="o",ms=5.5,color=orange if p<.05 else blue,capsize=3,lw=1.4)
        if p<.05: ax.annotate("*",(d,i),xytext=(6,4),textcoords="offset points",color=orange,fontsize=11)
    ax.set_title(ds,loc="left",fontweight="bold");ax.set_xlabel("AP gain of VMR-CRS");ax.grid(axis="x",alpha=.17)
axs[0].set_yticks(range(len(base)),base);axs[0].invert_yaxis();fig.tight_layout()
save(fig,"paired_ap.pdf")
# Gaussian expectation and observed training frequencies.
g=csvrows("geometry_summary.csv"); h=csvrows("gaussian_check.csv")
fig,ax=plt.subplots(figsize=(7.2,3.15))
x=np.arange(len(g)); pred=[float(next(y for y in h if y["case"]==t["dataset"] and y["removed_view"]==t["view"])["expected_flip"]) for t in g]
emp=[float(t["flip"]) for t in g]
ax.bar(x-.18,pred,.34,color="#a9bfd7",label="Isotropic Gaussian (exact)")
ax.bar(x+.18,emp,.34,color=teal,label="Public data (training folds)")
for i,(p,e) in enumerate(zip(pred,emp)):
    for xx,v in [(i-.18,p),(i+.18,e)]: ax.text(xx,v+.008,f"{v:.3f}",ha="center",fontsize=8)
ax.set_xticks(x,[f'{t["dataset"]}\nview {int(t["view"])+1} ({t["dimension"]} dims)' for t in g])
ax.set_ylabel("Pairwise reversal probability");ax.set_ylim(0,.51);ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
ax.legend(loc="upper left",ncol=2,frameon=False,fontsize=8.1)
fig.tight_layout();save(fig,"geometry.pdf")

# Deterministic typographic normalization of original table fragments.
p=OUT/"ablation_table.tex"
p.write_text(p.read_text().replace("lrrrrr","llrrrr",1).replace("-0.0000","0.0000").replace("+0.0000","0.0000"))
p=OUT/"confirmation_table.tex"
p.write_text(p.read_text().replace("lrrrrrr","llrrrrr",1).replace("AP & Cov & HL & RL",r"AP $\uparrow$ & Cov $\downarrow$ & HL $\downarrow$ & RL $\downarrow$"))
