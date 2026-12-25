#!/usr/bin/env python3
"""Rebuild the tables and figures of the manuscript from the Zenodo record.

Usage
  tar -xzf teknofest_stroke_leakage_data_v1.tar.gz -C ZENODO_DIR      # from https://doi.org/10.5281/zenodo.25516678
  python code/make_tables_figures.py --zenodo ZENODO_DIR --out paper  [--xai-npz ornekler.npz]

ZENODO_DIR is the folder the data archive was extracted into (it contains sonuclar/, veri/ and kod/).
Outputs: <out>/tables/*.tex, <out>/tables/supp/*.tex, <out>/figures/*.png (600 dpi) and
<out>/xai_summary/xai_{istatistik,akil_sagligi}.csv (attribution statistics, recomputed here).
Figure 8 shows CT slices and needs --xai-npz, which is not distributed (images are not redistributed);
without it Figure 8 is skipped.

The code is the cell sequence that produced the published tables and figures (notebook cells are marked below);
the plotting helpers used interactively are replaced by plain matplotlib settings.
"""
import argparse, glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--zenodo", required=True, help="folder with the extracted Zenodo data archive")
ap.add_argument("--out", default="paper"); ap.add_argument("--xai-npz", default=None, help="optional, Figure 8 only")
_a = ap.parse_args()
VERI = _a.zenodo.rstrip("/")
BOLME = os.path.join(VERI, "kod", "bolme.csv")
XAI_DIR = os.path.join(VERI, "sonuclar", "xai", "G1_png_gri_224_wce_dis2")
KATLAR_G1 = os.path.join(VERI, "veri", "bolumler_v3", "teknofest", "katlar_G1.csv")
XAI_NPZ = _a.xai_npz
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_TAB = os.path.join(_a.out, "tables"); OUT_SUPP = os.path.join(OUT_TAB, "supp"); FIG = os.path.join(_a.out, "figures")
XAI_RES = os.path.join(_a.out, "xai_summary")
for d in (OUT_TAB, OUT_SUPP, FIG, XAI_RES): os.makedirs(d, exist_ok=True)
for p in (BOLME, XAI_DIR, KATLAR_G1, os.path.join(VERI, "sonuclar", "analiz")):
    if not os.path.exists(p): raise SystemExit(f"not found: {p} (is --zenodo the folder the archive was extracted into?)")

# ---- plain-matplotlib stand-ins for the interactive figure helpers
def apply_figure_style(sizes=(9, 8, 7), **k):
    b, m, s = sizes
    plt.rcParams.update({"font.size": b, "axes.labelsize": b, "axes.titlesize": b, "legend.fontsize": m,
                         "xtick.labelsize": s, "ytick.labelsize": s, "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
                         "axes.titleweight": "regular", "axes.titlelocation": "left",
                         "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})
def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    ax.text(dx, dy, letter.lower() if case == "lower" else letter.upper(), transform=ax.transAxes,
            fontweight="bold", fontsize=fontsize or plt.rcParams["font.size"] + 1, va="bottom", ha="left")
def goodness_arrow(ax, text="higher = better", loc="upper left", axis="y", fontsize=None, arrow=None):
    a = arrow or ({"y": "\u2193" if text.startswith("lower") else "\u2191", "x": "\u2190" if text.startswith("lower") else "\u2192"}[axis])
    x, ha = (0.02, "left") if "left" in loc else (0.98, "right"); y, va = (0.98, "top") if "upper" in loc else (0.02, "bottom")
    ax.text(x, y, f"{a} {text}", transform=ax.transAxes, ha=ha, va=va, color="#6B6B6B", fontsize=fontsize or plt.rcParams["legend.fontsize"])
def check_figure(*a, **k): return None

# ---------------------------------------------------------------- notebook cell 102
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
apply_figure_style(sizes=(8, 7.5, 7))
plt.rcParams["font.family"] = "DejaVu Sans"

C = dict(data="#CFE2F3", ext="#F4CCCC", pre="#D9EAD3", split="#FFF2CC",
         train="#E1D5E7", abl="#EDE7F6", ev="#FCE5CD", edge="#6B6B6B")
W, H = 7.2, 6.4
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

def box(x, y, w, h, color, title, body, tsize=8, bsize=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=color, ec=C["edge"], lw=0.6))
    ax.text(x + w/2, y + h - 1.6, title, ha="center", va="top", fontsize=tsize, weight="bold")
    ax.text(x + w/2, y + h - 5.0, body, ha="center", va="top", fontsize=bsize, linespacing=1.25)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                 lw=0.7, color="#555555"))

def label(y, txt):
    ax.text(1.0, y, txt, rotation=90, ha="center", va="center", fontsize=7, color="#555555")

# tier 1: data
box(4, 84, 29, 14, C["data"], "TEKNOFEST-2021 training",
    "6,630 slices\nno stroke 4,426 · ischaemia 1,130\nhaemorrhage 1,074")
box(36, 84, 24, 14, C["data"], "Official test",
    "295 slices\n(298 minus 3 slices excluded\nin the competition)")
box(63, 84, 34, 14, C["ext"], "External test sets",
    "León NCCT 7,309 (3-class)\nRSNA ICH 3,846 (haemorrhage)\nAISD 10,710 (ischaemia); blank slices removed")
label(91, "Data")

# tier 2: preprocessing
box(4, 67, 56, 12.5, C["pre"], "Input representations",
    "hu3: three HU windows (centre/width 40/80, 40/40, 80/200) → 224 px\n"
    "grey PNG: official export (fitted window 38.5/104 HU, R² = 0.88)")
box(63, 67, 34, 12.5, C["ext"], "External checks",
    "near-duplicate search vs. TEKNOFEST\nhead-scale and intensity harmonisation")
label(73, "Preprocessing")

# tier 3: splitting
box(4, 48, 93, 14.5, C["split"], "Grouping levels for 5-fold stratified group cross-validation (inner split for early stopping)",
    "G0: random slices    |    G1: near-duplicate groups (cosine ≥ 0.95, 5,643 groups)    |    G1old: earlier grouping\n"
    "Gdevice: DICOM device signature (401 groups)    |    L: literature protocol with overlay copies")
label(55, "Splitting")

# tier 4: training + ablations
box(4, 27, 56, 16.5, C["train"], "Training (165 runs per configuration)",
    "11 ImageNet-pretrained models × 5 folds × 3 seeds\n"
    "CNN (3) · hybrid (4) · transformer (4)\n"
    "AdamW, weight decay 0.05, batch 32, ≤ 100 epochs\n"
    "patience 15 · temperature scaling on inner split")
box(63, 27, 34, 16.5, C["abl"], "Ablations",
    "A1 leakage ladder (G0, L, Gdevice, G1old)\nA3 input (hu3 vs. grey PNG)\nA4 resolution (224 vs. 384 px)\n"
    "A5 pretraining (DINOv3, RadImageNet,\nlinear probe) · A6 loss function")
label(35, "Models")

# tier 5: evaluation
ev = [("Cross-validation", "corrected t-test\nBayesian ROPE ±0.01\nFriedman / Nemenyi\nHolm correction"),
      ("Official test", "seed-wise\n5-fold ensembles\nbootstrap 95% CI\n295 / 298 slices"),
      ("External validity", "clustered bootstrap\nECE before/after T\nharmonised copies\nKendall τ of ranks"),
      ("Explainability", "Grad-CAM, rollout,\nChefer relevance\noverlap · deletion/insertion\nweight randomisation")]
xs = [4, 28, 52, 76]
for (t, b), x in zip(ev, xs):
    box(x, 3, 21, 19, C["ev"], t, b)
label(12.5, "Evaluation")

# arrows
for x in (18.5, 48):
    arrow(x, 84, x, 79.9)
arrow(80, 84, 80, 79.9)
arrow(32, 67, 32, 62.9)
arrow(80, 67, 80, 62.9)
arrow(32, 48, 32, 43.9)
arrow(80, 48, 80, 43.9)
for x in xs:
    arrow(32 if x < 52 else 80, 27, x + 10.5, 22.4)

fig.savefig(os.path.join(FIG,"fig1_protocol.png"), dpi=600)
print(check_figure(fig, os.path.join(FIG,"fig1_protocol.png"), final_width_in=7.2, min_pt=7))
plt.close(fig)
# ---------------------------------------------------------------- notebook cell 113
import pandas as pd, numpy as np, os, re, ast
R=VERI+"/sonuclar/analiz"; T=R+"/teknofest/"; D=R+"/dis/G1_png_gri_224_wce_dis/"
OUT=OUT_TAB; os.makedirs(OUT, exist_ok=True)
NAME={"resnet50":"ResNet-50","effnetv2_s":"EfficientNetV2-S","convnextv2_t":"ConvNeXtV2-T","coatnet_0":"CoAtNet-0",
      "maxvit_t":"MaxViT-T","caformer_s18":"CAFormer-S18","mambavision_t":"MambaVision-T","vit_s":"ViT-S/16",
      "deit3_s":"DeiT~III-S","swin_t":"Swin-T","dinov2_s":"DINOv2-S/14","dinov3_s":"DINOv3-S/16"}
FAM={"CNN":"CNN","Hibrit":"Hybrid","Donusturucu":"Transformer"}
def pm(m,s,d=3): return f"{m:.{d}f} $\\pm$ {s:.{d}f}"
def write(name, cap, label, colspec, header, rows, note=None, wide=False):
    L=["\\begin{table}[H]"]
    if wide: L.append("\\begin{adjustwidth}{-\\extralength}{0cm}")
    L+= [f"\\caption{{{cap}\\label{{{label}}}}}", "\\small", f"\\begin{{tabularx}}{{\\{'fulllength' if wide else 'textwidth'}}}{{{colspec}}}",
        "\\toprule", header+" \\\\", "\\midrule"] + [r+" \\\\" for r in rows] + ["\\bottomrule","\\end{tabularx}"]
    if wide: L.append("\\end{adjustwidth}")
    if note: L.append(f"\\noindent{{\\footnotesize{{{note}}}}}")
    L.append("\\end{table}")
    open(f"{OUT}/{name}.tex","w").write("\n".join(L)+"\n")

# ---- T2 dataset
t=pd.read_csv(T+"G1_hu3_224_wce/test.csv")
cnt={a: ast.literal_eval(t[t.alt_kume==a].sinif_sayisi.iloc[0]) for a in ["tum","tum_resmi"]}
kl=pd.read_csv(D+"karisiklik_leon.csv"); print(kl)
top=pd.read_csv(D+"topluluk.csv")
bos=pd.read_csv(D+"bos_kesit.csv").set_index("kume")
rs=top[(top.kume=="rsna_dis")&(top.bos=="haric")].iloc[0]; ai=top[(top.kume=="aisd")&(top.bos=="haric")].iloc[0]
print(rs[["n_poz","n_neg"]].to_dict(), ai[["n_poz","n_neg"]].to_dict())
print(bos)
# ---------------------------------------------------------------- notebook cell 115
r=kl.iloc[0]
tot={c:sum(r[f"{c}->{p}"] for p in ["InmeYok","Iskemi","Kanama"]) for c in ["InmeYok","Iskemi","Kanama"]}

g=pd.read_csv(D+"aisd_gorunmez.csv"); print(g.head(3).to_string()); print(g.columns.tolist(), len(g))

# ---------------------------------------------------------------- notebook cell 117
a,b=cnt["tum_resmi"],cnt["tum"]
rows=[f"TEKNOFEST-2021 training & development (5-fold CV) & 6630 & 4426 & 1130 & 1074",
      f"TEKNOFEST-2021 official test & main analysis & {sum(a)} & {a[0]} & {a[1]} & {a[2]}",
      f"TEKNOFEST-2021 official test & incl. 3 competition-excluded slices & {sum(b)} & {b[0]} & {b[1]} & {b[2]}",
      f"León NCCT & external, 3-class & {sum(tot.values())} & {tot['InmeYok']} & {tot['Iskemi']} & {tot['Kanama']}",
      f"RSNA ICH (external subset) & external, haemorrhage vs. none & {int(rs.n_poz+rs.n_neg)} & {int(rs.n_neg)} & -- & {int(rs.n_poz)}",
      f"AISD & external, ischaemia vs. none & {int(ai.n_poz+ai.n_neg)} & {int(ai.n_neg)} & {int(ai.n_poz)} & --"]
write("T2_dataset","Slice counts per dataset and class after exclusions. External counts exclude near-empty slices (head content $<$5\\% of the image: León 561, RSNA 154, AISD 100); AISD additionally excludes 329 lesion slices without a CT-visible infarct, which are analysed separately.",
      "tab:data","lXrrrr","Dataset & Role & $n$ & No stroke & Ischaemia & Haemorrhage", rows)

# ---- T3 models
src=open(os.path.join(CODE_DIR, "ayarlar.py")).read()
mm=dict(re.findall(r'"(\w+)":\s*dict\((.*?)\),?\n', src))
ana=["resnet50","effnetv2_s","convnextv2_t","coatnet_0","maxvit_t","caformer_s18","mambavision_t","vit_s","deit3_s","swin_t","dinov2_s"]
rows=[]
for k in ana:
    s=mm[k]; tag=re.search(r'(?:timm|hf)="([^"]+)"',s).group(1); fam=re.search(r'aile="(\w+)"',s).group(1); lr=re.search(r'lr=([\de\-\.]+)',s).group(1)
    rows.append(f"{NAME[k]} & {FAM[fam]} & \\texttt{{{tag.replace('_','\\_')}}} & {lr.replace('e-0','e$-$').replace('e-','e$-$')}")
write("T3_models","Architectures, pretrained checkpoints (timm or Hugging Face identifiers) and base learning rates.","tab:models","llXl","Model & Family & Checkpoint & LR",rows)

# ---- T4 main CV
m=pd.read_csv(T+"G1_hu3_224_wce/model_ozet.csv")
rows=[f"{NAME[r.model]} & {FAM[r.aile]} & {pm(r.makro_f1_mean,r.makro_f1_std)} & {pm(r.dengeli_dogruluk_mean,r.dengeli_dogruluk_std)} & {pm(r.auroc_mean,r.auroc_std)} & {pm(r.mcc_mean,r.mcc_std)} & {r.ece15_mean:.3f} & {r.T_ece15_mean:.3f}" for r in m.itertuples()]
write("T4_cv","Grouped cross-validation on TEKNOFEST-2021 (G1 grouping, hu3 input, 224~px, weighted cross-entropy). Values are mean $\\pm$ SD over 15 runs (5 outer folds $\\times$ 3 seeds); ECE (15 bins) before and after temperature scaling (T).",
      "tab:cv","llcccccc","Model & Family & Macro-F1 & Bal. acc. & AUROC & MCC & ECE & ECE (T)",rows, wide=True)

# ---- T5 leakage
def lv(f, flip):
    d=pd.read_csv(T+f); d["d"]=-d.fark if flip else d.fark
    d["lo"]=np.where(flip,-d.ga_ust,d.ga_alt); d["hi"]=np.where(flip,-d.ga_alt,d.ga_ust); return d
levels=[("G0: random slice split","G1_hu3_224_wce/A1_G0_hu3_224_wce_vs_G1_hu3_224_wce.csv",False),
        ("L: overlay copies, all test slices","G1_hu3_224_wce/A1_L_hu3_224_wce_vs_G1_hu3_224_wce.csv",False),
        ("L: original slices, copy in training","L_hu3_224_wce__ozgun_kopya_egitimde/A1_G1_hu3_224_wce_vs_L_hu3_224_wce.csv",True),
        ("L: original slices, copy not in training","L_hu3_224_wce__ozgun_kopya_egitimde_degil/A1_G1_hu3_224_wce_vs_L_hu3_224_wce.csv",True),
        ("Gdevice: device-signature groups","G1_hu3_224_wce/A1_Gcihaz_hu3_224_wce_vs_G1_hu3_224_wce.csv",False),
        ("G1old: earlier, coarser grouping","G1_hu3_224_wce/A1_G1eski_hu3_224_wce_vs_G1_hu3_224_wce.csv",False)]
rows=[]; LEAK={}
for nm,f,fl in levels:
    d=lv(f,fl); LEAK[nm]=d
    rows.append(f"{nm} & {len(d)} & {d.d.mean():+.3f} & {d.d.min():+.3f} to {d.d.max():+.3f} & {(d.p_nb<0.05).sum()}/{len(d)}")
write("T5_leakage","Change in cross-validated macro-F1 relative to the G1 protocol ($\\Delta$ = protocol $-$ G1). Significance: Nadeau--Bengio corrected resampled $t$-test over 15 paired runs, $p<0.05$.",
      "tab:leak","Xcccc","Protocol & Models & Mean $\\Delta$ & Range of $\\Delta$ & $p<0.05$",rows)
print(LEAK["G0: random slice split"][["model","d","p_nb"]].round(3).to_string())
for nm in LEAK: print(nm, LEAK[nm].model.tolist())

# ---- T6 official test
t=pd.read_csv(T+"G1_hu3_224_wce/test.csv")
g=t.groupby(["model","alt_kume"]).makro_f1.agg(["mean","min","max"]).unstack()
e=t[t.alt_kume=="tum_resmi"].groupby("model").ece15.mean()
order=m.model.tolist(); rows=[]
for k in order:
    rows.append(f"{NAME[k]} & {g.loc[k,('mean','tum_resmi')]:.3f} ({g.loc[k,('min','tum_resmi')]:.3f}--{g.loc[k,('max','tum_resmi')]:.3f}) & {g.loc[k,('mean','temiz_resmi')]:.3f} & {g.loc[k,('mean','tum')]:.3f} & {e[k]:.3f}")
write("T6_test","Official TEKNOFEST-2021 test set. Each seed contributes one 5-fold ensemble; values are the mean over three seeds (range in parentheses). Main analysis: 295 slices; the clean subset (185 slices) excludes slices with overlays; 298 adds the three slices excluded in the competition.",
      "tab:test","lcccc","Model & Macro-F1 (295) & Macro-F1 (clean, 185) & Macro-F1 (298) & ECE (295)",rows)
TEST=g

# ---- T7 external
L_=pd.read_csv(D+"ozet_leon.csv").set_index("model"); Rs=pd.read_csv(D+"ozet_rsna_dis.csv").set_index("model"); A_=pd.read_csv(D+"ozet_aisd.csv").set_index("model")
rows=[]
for k in order:
    rows.append(f"{NAME[k]} & {L_.loc[k,'makro_f1_mean']:.3f} & {L_.loc[k,'auroc_mean']:.3f} & {L_.loc[k,'ece_mean']:.3f} & {Rs.loc[k,'auroc_mean']:.3f} & {Rs.loc[k,'duyarlilik_mean']:.3f} & {Rs.loc[k,'ece_mean']:.3f} & {A_.loc[k,'auroc_mean']:.3f} & {A_.loc[k,'duyarlilik_mean']:.3f} & {A_.loc[k,'ece_mean']:.3f}")
write("T7_external","External validation (grey PNG input; mean over 15 runs, temperature-scaled; near-empty slices excluded). Internal inner-split ECE was 0.011--0.018 for all models. Sens.: sensitivity for the target class.",
      "tab:ext","lccccccccc","& \\multicolumn{3}{c}{León (3-class)} & \\multicolumn{3}{c}{RSNA (haemorrhage)} & \\multicolumn{3}{c}{AISD (ischaemia)} \\\\ \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10} Model & Macro-F1 & AUROC & ECE & AUROC & Sens. & ECE & AUROC & Sens. & ECE",rows, wide=True)
ic=pd.concat([L_.ic_ece_mean,Rs.ic_ece_mean,A_.ic_ece_mean]); print("inner ECE range", ic.min().round(3), ic.max().round(3))
print(os.listdir(OUT))
# ---------------------------------------------------------------- notebook cell 119
import os
import matplotlib.pyplot as plt, numpy as np, pandas as pd
apply_figure_style(sizes=(8, 7.5, 7))
FC={"CNN":("#AFCBEA","#3B6EA5","o"),"Hybrid":("#B9DFB0","#3F7F3A","s"),"Transformer":("#D6C3E6","#6A4C93","^")}
k=pd.read_csv(T+"G1_hu3_224_wce/kosu_metrikleri.csv")
fam={r.model:FAM[r.aile] for r in m.itertuples()}
order=m.model.tolist()  # sorted by CV mean macro-F1
rng=np.random.default_rng(0)

# ---------- Figure 3
fig,axs=plt.subplots(1,3,figsize=(7.2,3.0),gridspec_kw=dict(width_ratios=[1.25,1.0,1.0],wspace=0.55))
ax=axs[0]
for i,mo in enumerate(order):
    f=fam[mo]; v=k[k.model==mo].makro_f1.values
    ax.scatter(v, np.full(len(v),i)+rng.uniform(-.18,.18,len(v)), s=9, c=FC[f][0], edgecolors=FC[f][1], linewidths=.4, marker=FC[f][2], zorder=2)
    ax.plot([np.median(v)]*2,[i-.3,i+.3],c="k",lw=1.2,zorder=3)
ax.set_yticks(range(len(order))); ax.set_yticklabels([NAME[o].replace("~"," ") for o in order]); ax.invert_yaxis()
ax.set_xlabel("Macro-F1 (grouped CV, 15 runs)"); ax.set_title("Cross-validation", loc="left")
ax=axs[1]
tt=t[t.alt_kume=="tum_resmi"]
for i,mo in enumerate(order):
    f=fam[mo]; v=tt[tt.model==mo].makro_f1.values
    ax.scatter(v,[i]*len(v),s=14,c=FC[f][0],edgecolors=FC[f][1],linewidths=.5,marker=FC[f][2],zorder=2)
    ax.plot([v.mean()]*2,[i-.3,i+.3],c="k",lw=1.2)
ax.set_yticks(range(len(order))); ax.set_yticklabels([]); ax.invert_yaxis()
ax.set_xlabel("Macro-F1 (official test, 295)"); ax.set_title("Official test, 3 seeds", loc="left")
ax=axs[2]
ranks={"maxvit_t":1.8,"convnextv2_t":3.6,"swin_t":4.0,"vit_s":4.6,"coatnet_0":4.8,"caformer_s18":5.4,"deit3_s":6.0,"effnetv2_s":7.4,"mambavision_t":8.6,"dinov2_s":9.4,"resnet50":10.4}
CD=6.752
for i,mo in enumerate(order):
    f=fam[mo]; ax.scatter(ranks[mo],i,s=22,c=FC[f][0],edgecolors=FC[f][1],marker=FC[f][2],zorder=3)
best=min(ranks.values())
ax.axvspan(best,best+CD,color="#EEEEEE",zorder=0)
ax.annotate("",xy=(best+CD,len(order)-.2),xytext=(best,len(order)-.2),arrowprops=dict(arrowstyle="<->",lw=.7))
ax.text(best+CD/2,len(order)+.35,f"Nemenyi CD = {CD:.2f}",ha="center",va="top",fontsize=7)
ax.set_yticks(range(len(order))); ax.set_yticklabels([]); ax.set_ylim(len(order)+.6,-.6)
ax.set_xlabel("Mean Friedman rank (lower = better)"); ax.set_title("Ranks over 5 folds", loc="left")
for a,l in zip(axs,"abc"): panel_letter(a,l,dx=-0.1 if l!="a" else -0.5)
from matplotlib.lines import Line2D
h=[Line2D([],[],ls="",marker=FC[f][2],mfc=FC[f][0],mec=FC[f][1],label=f) for f in FC]
fig.legend(handles=h,loc="lower center",ncol=3,bbox_to_anchor=(0.55,-0.06),frameon=False)
# Methods:
# 1. Macro-F1 of every G1 / hu3 / 224 px run (11 models x 5 outer folds x 3 seeds) is read from kosu_metrikleri.csv; black tick = median.
# 2. Official-test macro-F1 (295 slices) of each seed's 5-fold ensemble is read from test.csv (alt_kume = tum_resmi); black tick = mean of 3 seeds.
# 3. Mean Friedman ranks over 5 seed-averaged folds and the Nemenyi critical difference (alpha 0.05) are copied from friedman.txt.
# 4. Models are ordered by mean cross-validated macro-F1; colour and marker give the architecture family.
fig.savefig(os.path.join(FIG,"fig3_models.png"),dpi=600)
check_figure(fig,os.path.join(FIG,"fig3_models.png"),final_width_in=7.2,min_pt=7)
plt.close(fig)
# ---------------------------------------------------------------- notebook cell 123
def fig3():
    fig,axs=plt.subplots(1,3,figsize=(7.2,3.2),gridspec_kw=dict(width_ratios=[1.25,1.0,1.0],wspace=0.55))
    ax=axs[0]; rng=np.random.default_rng(0)
    for i,mo in enumerate(order):
        f=fam[mo]; v=k[k.model==mo].makro_f1.values
        ax.scatter(v, np.full(len(v),i)+rng.uniform(-.18,.18,len(v)), s=9, c=FC[f][0], edgecolors=FC[f][1], linewidths=.4, marker=FC[f][2], zorder=2)
        ax.plot([np.median(v)]*2,[i-.3,i+.3],c="k",lw=1.2,zorder=3)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NAME[o].replace("~"," ") for o in order]); ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 (grouped CV, 15 runs)"); ax.set_title("Cross-validation", loc="left")
    ax=axs[1]
    for i,mo in enumerate(order):
        f=fam[mo]; v=tt[tt.model==mo].makro_f1.values
        ax.scatter(v,[i]*len(v),s=14,c=FC[f][0],edgecolors=FC[f][1],linewidths=.5,marker=FC[f][2],zorder=2)
        ax.plot([v.mean()]*2,[i-.3,i+.3],c="k",lw=1.2)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([]); ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 (official test, 295)"); ax.set_title("Official test, 3 seeds", loc="left")
    ax=axs[2]
    for i,mo in enumerate(order):
        f=fam[mo]; ax.scatter(ranks[mo],i,s=22,c=FC[f][0],edgecolors=FC[f][1],marker=FC[f][2],zorder=3)
    ax.axvspan(best,best+CD,color="#EEEEEE",zorder=0)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([]); ax.set_ylim(len(order)-.4,-1.6)
    ax.annotate("",xy=(best+CD,-1.0),xytext=(best,-1.0),arrowprops=dict(arrowstyle="<->",lw=.7))
    ax.text(best+CD+0.3,-1.0,f"CD = {CD:.2f}",ha="left",va="center",fontsize=7)
    ax.set_xlim(0.5,11.5); ax.set_xlabel("Mean Friedman rank (lower = better)"); ax.set_title("Ranks over 5 folds", loc="left")
    for a,l in zip(axs,"abc"): panel_letter(a,l,dx=-0.1 if l!="a" else -0.5)
    h=[Line2D([],[],ls="",marker=FC[f][2],mfc=FC[f][0],mec=FC[f][1],label=f) for f in FC]
    fig.legend(handles=h,loc="upper center",ncol=3,bbox_to_anchor=(0.55,1.06),frameon=False)
    # Methods: fig3_models.png
    # 1. Macro-F1 of every G1 / hu3 / 224 px run (11 models x 5 outer folds x 3 seeds) is read from kosu_metrikleri.csv; black tick = median.
    # 2. Official-test macro-F1 (295 slices) of each seed's 5-fold ensemble is read from test.csv (alt_kume = tum_resmi); black tick = mean of 3 seeds.
    # 3. Mean Friedman ranks over 5 seed-averaged folds and the Nemenyi critical difference (alpha 0.05) are copied from friedman.txt; grey band spans the best rank plus CD.
    # 4. Models are ordered by mean cross-validated macro-F1; colour and marker give the architecture family.
    fig.savefig(os.path.join(FIG,"fig3_models.png"),dpi=600); check_figure(fig,os.path.join(FIG,"fig3_models.png"),final_width_in=7.2,min_pt=7,pictures=False); plt.close(fig)
fig3()

# ---------- Figure 4: leakage ladder
labs=list(LEAK)
fig,ax=plt.subplots(figsize=(7.2,3.1))
off={}
for j,nm in enumerate(labs):
    d=LEAK[nm].reset_index(drop=True); n=len(d)
    for i,r in d.iterrows():
        y=j+(i-(n-1)/2)*(0.07 if n>3 else 0.18)
        f=fam[r.model]
        ax.plot([r.lo,r.hi],[y,y],c=FC[f][1],lw=.7,alpha=.8)
        ax.scatter(r.d,y,s=16,c=FC[f][0],edgecolors=FC[f][1],marker=FC[f][2],zorder=3,linewidths=.5)
    ax.text(0.103,j,f"mean {d.d.mean():+.3f}",va="center",fontsize=7)
ax.axvline(0,c="#6B6B6B",lw=.8,ls="--")
ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs); ax.invert_yaxis()
ax.set_xlim(-0.13,0.125)
ax.set_xlabel("Δ macro-F1 versus G1 grouping (95% CI, corrected t)")
ax.set_title("Optimism and pessimism of alternative split protocols", loc="left")
h=[Line2D([],[],ls="",marker=FC[f][2],mfc=FC[f][0],mec=FC[f][1],label=f) for f in FC]
ax.legend(handles=h,loc="lower left",frameon=False)
# Methods: fig4_leakage.png
# 1. For each protocol, paired differences in cross-validated macro-F1 against the G1 protocol over 15 matched runs (5 folds x 3 seeds) are read from the A1_*.csv comparison files.
# 2. Differences are oriented as protocol minus G1; 95% intervals come from the Nadeau-Bengio corrected resampled t-test stored in the same files.
# 3. G0 covers all 11 models; the other protocols were run for ConvNeXtV2-T, DeiT III-S and MambaVision-T.
# 4. 'Original slices' rows score only non-overlay slices, split by whether the slice's overlay copy was in the training fold.
fig.savefig(os.path.join(FIG,"fig4_leakage.png"),dpi=600)
check_figure(fig,os.path.join(FIG,"fig4_leakage.png"),final_width_in=7.2,min_pt=7)
plt.close(fig)
# ---------------------------------------------------------------- notebook cell 125
short={"G0: random slice split":"G0: random slices","L: overlay copies, all test slices":"L: all slices (with overlays)",
       "L: original slices, copy in training":"L: originals, copy in training","L: original slices, copy not in training":"L: originals, copy not in training",
       "Gdevice: device-signature groups":"Gdevice: device groups","G1old: earlier, coarser grouping":"G1old: earlier grouping"}
fig,ax=plt.subplots(figsize=(6.4,3.0))
for j,nm in enumerate(labs):
    d=LEAK[nm].reset_index(drop=True); n=len(d)
    for i,r in d.iterrows():
        y=j+(i-(n-1)/2)*(0.07 if n>3 else 0.18); f=fam[r.model]
        ax.plot([r.lo,r.hi],[y,y],c=FC[f][1],lw=.7,alpha=.8)
        ax.scatter(r.d,y,s=16,c=FC[f][0],edgecolors=FC[f][1],marker=FC[f][2],zorder=3,linewidths=.5)
    ax.text(0.128,j,f"{d.d.mean():+.3f}",va="center",ha="right",fontsize=7)
ax.text(0.128,-0.75,"mean Δ",ha="right",va="center",fontsize=7,weight="bold")
ax.axvline(0,c="#6B6B6B",lw=.8,ls="--")
ax.set_yticks(range(len(labs))); ax.set_yticklabels([short[l] for l in labs]); ax.set_ylim(len(labs)-.5,-1.1)
ax.set_xlim(-0.14,0.132)
ax.set_xlabel("Δ macro-F1 vs. G1 (95% CI, corrected t-test)")
h=[Line2D([],[],ls="",marker=FC[f][2],mfc=FC[f][0],mec=FC[f][1],label=f) for f in FC]
ax.legend(handles=h,loc="lower right",bbox_to_anchor=(0.92,0.0),frameon=False)
# Methods: fig4_leakage.png
# 1. For each protocol, paired differences in cross-validated macro-F1 against the G1 protocol over 15 matched runs (5 folds x 3 seeds) are read from the A1_*.csv comparison files.
# 2. Differences are oriented as protocol minus G1; 95% intervals come from the Nadeau-Bengio corrected resampled t-test stored in the same files.
# 3. G0 covers all 11 models; the other protocols were run for ConvNeXtV2-T, DeiT III-S and MambaVision-T.
# 4. 'Originals' rows score only non-overlay slices, split by whether the slice's overlay copy was in the training fold.
fig.savefig(os.path.join(FIG,"fig4_leakage.png"),dpi=600)
check_figure(fig,os.path.join(FIG,"fig4_leakage.png"),final_width_in=7.2,min_pt=7)
plt.close(fig)
# ---------------------------------------------------------------- notebook cell 127
kd=pd.read_csv(D+"kosu.csv"); kd=kd[kd.bos=="haric"]
inner=kd[kd.olcek=="T"].groupby("model").ic_ece.mean()
ece=kd.groupby(["kume","olcek","model"]).ece.mean()
sets=[("leon","León"),("rsna_dis","RSNA ICH"),("aisd","AISD")]
fig,ax=plt.subplots(figsize=(6.6,3.0))
xs={"Internal\n(inner split)":0}; 
for i,(s,l) in enumerate(sets): xs[l]=i+1
for mo in order:
    f=fam[mo]
    yT=[inner[mo]]+[ece[(s,"T",mo)] for s,_ in sets]
    yR=[ece[(s,"ham_",mo)] for s,_ in sets]
    ax.plot(range(4),yT,c=FC[f][1],lw=.5,alpha=.5,zorder=1)
    ax.scatter(range(4),yT,s=14,c=FC[f][0],edgecolors=FC[f][1],marker=FC[f][2],linewidths=.5,zorder=3)
    ax.scatter(np.arange(1,4)+0.22,yR,s=12,facecolors="none",edgecolors=FC[f][1],marker=FC[f][2],linewidths=.5,zorder=2)
med=[inner.median()]+[ece.loc[(s,"T")].median() for s,_ in sets]
for x,v in enumerate(med): ax.plot([x-.25,x+.25],[v,v],c="k",lw=1.3,zorder=4)
ax.set_yscale("log"); ax.set_yticks([0.01,0.02,0.05,0.1,0.2,0.3]); ax.set_yticklabels(["0.01","0.02","0.05","0.10","0.20","0.30"])
ax.set_xticks(range(4)); ax.set_xticklabels(list(xs)); ax.set_xlim(-.5,3.5)
ax.set_ylabel("ECE (15 bins, log scale)")
goodness_arrow(ax,"lower = better",loc="upper left")
h=[Line2D([],[],ls="",marker=FC[f][2],mfc=FC[f][0],mec=FC[f][1],label=f) for f in FC]+\
  [Line2D([],[],ls="",marker="o",mfc="none",mec="#6B6B6B",label="before T (external)"),Line2D([],[],c="k",lw=1.3,label="median after T")]
ax.legend(handles=h,loc="center left",bbox_to_anchor=(1.0,0.5),frameon=False)
# Methods: fig5_calibration.png
# 1. Runs of the external-validation experiment (grey PNG input, G1 grouping, 11 models x 5 folds x 3 seeds) are read from kosu.csv, near-empty slices excluded.
# 2. Internal ECE is the inner validation split after temperature scaling; external ECE uses the same per-run temperature (filled) or no scaling (open, shifted right).
# 3. Each marker is one model's mean over 15 runs; black bars are the median across models after temperature scaling.
fig.savefig(os.path.join(FIG,"fig5_calibration.png"),dpi=600); check_figure(fig,os.path.join(FIG,"fig5_calibration.png"),final_width_in=7.2,min_pt=7); plt.close(fig)
print(inner.round(3).min(), inner.round(3).max()); print(ece.loc[:, "T"].groupby("kume").agg(["min","max"]).round(3)); print(ece.loc[:, "ham_"].groupby("kume").agg(["min","max"]).round(3))

# ---------- Figure 6
sr=pd.read_csv(D+"siralama.csv")
cv=m.set_index("model").makro_f1_mean
ext=[("leon","makro_f1","León: macro-F1",L_),("rsna_dis","auroc","RSNA ICH: AUROC",Rs),("aisd","auroc","AISD: AUROC",A_)]
fig,axs=plt.subplots(1,3,figsize=(7.2,2.6),gridspec_kw=dict(wspace=0.45))
for ax,(s,met,lab,df),l in zip(axs,ext,"abc"):
    for mo in order:
        f=fam[mo]; ax.scatter(cv[mo],df.loc[mo,met+"_mean"],s=20,c=FC[f][0],edgecolors=FC[f][1],marker=FC[f][2],linewidths=.5,zorder=3)
    top=df[met+"_mean"].idxmax(); bot=df[met+"_mean"].idxmin(); bestcv=cv.idxmax()
    for mo in {top,bot,bestcv}:
        ax.annotate(NAME[mo].replace("~"," "),(cv[mo],df.loc[mo,met+"_mean"]),xytext=(4,3),textcoords="offset points",fontsize=7)
    r=sr[(sr.kume==s)&(sr.referans=="cv_hu3")].iloc[0]
    ax.set_title(f"{lab}\nKendall τ = {r.tau:.2f}, p = {r.p:.2f}",loc="left")
    ax.set_xlabel("CV macro-F1 (TEKNOFEST)"); ax.margins(0.12); panel_letter(ax,l,dx=-0.28)
axs[0].set_ylabel("External performance")
# Methods: fig6_external.png
# 1. x: mean grouped-CV macro-F1 of each model on TEKNOFEST (G1, hu3, 224 px; model_ozet.csv).
# 2. y: mean external performance over 15 runs (temperature-scaled, near-empty slices excluded; ozet_leon/rsna_dis/aisd.csv).
# 3. Kendall tau and p for agreement between CV and external model rankings are copied from siralama.csv (reference cv_hu3, 11 models).
# 4. Labels mark the best CV model and the best and worst external model.
fig.savefig(os.path.join(FIG,"fig6_external.png"),dpi=600); check_figure(fig,os.path.join(FIG,"fig6_external.png"),final_width_in=7.2,min_pt=7); plt.close(fig)
# ---------------------------------------------------------------- notebook cell 131
fig,axs=plt.subplots(1,3,figsize=(7.2,2.7),gridspec_kw=dict(wspace=0.45))
for ax,(s,met,lab,df),l in zip(axs,ext,"abc"):
    y=df[met+"_mean"]; span=y.max()-y.min()
    for mo in order:
        f=fam[mo]; ax.scatter(cv[mo],y[mo],s=20,c=FC[f][0],edgecolors=FC[f][1],marker=FC[f][2],linewidths=.5,zorder=3)
    for mo in {y.idxmax(),y.idxmin(),cv.idxmax()}:
        if mo==cv.idxmax() and mo not in (y.idxmax(),y.idxmin()):
            xt=(cv[mo]-0.004, y[mo]-0.28*span); ha="center"
        elif mo==y.idxmin(): xt=(cv[mo]+0.002, y[mo]-0.12*span); ha="left"
        else: xt=(cv[mo]+0.002, y[mo]+0.08*span); ha="left"
        ax.annotate(NAME[mo].replace("~"," "),(cv[mo],y[mo]),xytext=xt,fontsize=7,ha=ha,va="center",
                    arrowprops=dict(arrowstyle="-",lw=.5,color="#6B6B6B",shrinkA=0,shrinkB=3))
    r=sr[(sr.kume==s)&(sr.referans=="cv_hu3")].iloc[0]
    ax.set_title(f"{lab}\nKendall τ = {r.tau:.2f}, p = {r.p:.2f}",loc="left")
    ax.set_xlabel("CV macro-F1 (TEKNOFEST)"); ax.margins(x=0.12,y=0.22); panel_letter(ax,l,dx=-0.28)
axs[0].set_ylabel("External performance")
# Methods: fig6_external.png
# 1. x: mean grouped-CV macro-F1 of each model on TEKNOFEST (G1, hu3, 224 px; model_ozet.csv).
# 2. y: mean external performance over 15 runs (temperature-scaled, near-empty slices excluded; ozet_leon/rsna_dis/aisd.csv).
# 3. Kendall tau and p for agreement between CV and external model rankings are copied from siralama.csv (reference cv_hu3, 11 models).
# 4. Labels mark the best CV model and the best and worst external model.
fig.savefig(os.path.join(FIG,"fig6_external.png"),dpi=600); check_figure(fig,os.path.join(FIG,"fig6_external.png"),final_width_in=7.2,min_pt=7); plt.close(fig)
# ---------------------------------------------------------------- notebook cell 96 (attribution statistics)
import os, glob, numpy as np, pandas as pd
from scipy import stats
D = XAI_DIR
oku = lambda ad: pd.concat([pd.read_csv(f, dtype={"id": str}).assign(model=os.path.basename(os.path.dirname(f))) for f in glob.glob(f"{D}/*/{ad}.csv")])
MT, MA, EG, AK = oku("maske_teknofest"), oku("maske_aisd"), oku("egri"), oku("akil")
K = pd.read_csv(KATLAR_G1, dtype={"id": str})
grup = dict(zip(K.id, K.grup.astype(str)))
MT = MT[MT.alan > 0].assign(kume_=lambda d: d.id.map(grup))
MA = MA[MA.alan > 0].assign(kume_=lambda d: d.id.str.split("_").str[0])
EG = EG.assign(kume_=EG.id.map(grup)); AK = AK.assign(kume_=AK.id.map(grup))

RNG = np.random.default_rng(2026); NB = 2000

def kbs(d, c):
    """Kümeli bootstrap: ortalama ve %95 GA (kümeler yeniden örneklenir)."""
    d = np.asarray(d, float); c = np.asarray(c); ok = ~np.isnan(d); d, c = d[ok], c[ok]
    u, inv = np.unique(c, return_inverse=True); s = np.bincount(inv, d); n = np.bincount(inv)
    W = RNG.multinomial(len(u), np.full(len(u), 1 / len(u)), size=NB)
    b = (W @ s) / (W @ n)
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), p, len(d), len(u)

satir = []
def ekle(analiz, kume, karsilastirma, model, sonuc, olcut="auprc"):
    m, lo, hi, p, n, nk = sonuc
    satir.append(dict(analiz=analiz, kume=kume, olcut=olcut, model=model, karsilastirma=karsilastirma,
                      fark=m, ga_alt=lo, ga_ust=hi, p_boot=p, n_kesit=n, n_kume=nk))

# 1) ViT ailesinde yöntem karşılaştırması (eşli, aynı kesitler)
for ad, M in [("teknofest", MT), ("aisd", MA)]:
    for m in ["vit_s", "deit3_s", "dinov2_s"]:
        P = M[M.model == m].pivot_table(index=["id", "kume_"], columns="yontem", values="auprc").reset_index()
        for a, b in [("chefer", "gradcam"), ("chefer", "rollout"), ("rollout", "gradcam")]:
            ekle("1_yontem", ad, f"{a} − {b}", m, kbs(P[a] - P[b], P.kume_))

# 2) Model karşılaştırması: Grad-CAM (CNN/hibrit), her model aynı kesitleri açıklıyor
G = MT[MT.yontem == "gradcam"].pivot_table(index=["id", "kume_"], columns="model", values="auprc").dropna()
fr = stats.friedmanchisquare(*[G[c].values for c in G.columns])

en = G.mean().idxmax()
for c in G.columns:
    if c != en: ekle("2_model_gradcam", "teknofest", f"{c} − {en}", c, kbs(G[c] - G[en], G.index.get_level_values("kume_")))
# en iyi model-yöntem çifti (DINOv2 Chefer) ile ConvNeXtV2 Grad-CAM
for ad, M in [("teknofest", MT), ("aisd", MA)]:
    a = M[(M.model == "dinov2_s") & (M.yontem == "chefer")].set_index("id").auprc
    b = M[(M.model == "convnextv2_t") & (M.yontem == "gradcam")].set_index(["id"])[["auprc", "kume_"]]
    J = b.join(a.rename("a"), how="inner")
    ekle("2_en_iyi", ad, "DINOv2 Chefer − ConvNeXtV2 Grad-CAM", "—", kbs(J.a - J.auprc, J.kume_))

# 3) Doğru ↔ yanlış tahmin (TEKNOFEST): model başına ve havuzlanmış, Grad-CAM (ViT'de Chefer)
def dogru_fark(M):
    a = M[M.dogru].groupby("kume_").auprc; b = M[~M.dogru].groupby("kume_").auprc
    # kümeli bootstrap: iki grubun ortalama farkı
    d1, c1 = M[M.dogru].auprc.values, M[M.dogru].kume_.values
    d0, c0 = M[~M.dogru].auprc.values, M[~M.dogru].kume_.values
    u = np.unique(M.kume_.values); idx = {k: i for i, k in enumerate(u)}
    i1 = np.array([idx[k] for k in c1]); i0 = np.array([idx[k] for k in c0])
    s1, n1 = np.bincount(i1, d1, len(u)), np.bincount(i1, minlength=len(u)); s0, n0 = np.bincount(i0, d0, len(u)), np.bincount(i0, minlength=len(u))
    W = RNG.multinomial(len(u), np.full(len(u), 1 / len(u)), size=NB)
    b_ = (W @ s1) / (W @ n1) - (W @ s0) / np.maximum(W @ n0, 1e-9)
    return d1.mean() - d0.mean(), np.percentile(b_, 2.5), np.percentile(b_, 97.5), min(1, 2 * min((b_ <= 0).mean(), (b_ >= 0).mean())), len(M), len(u)
for m in sorted(MT.model.unique()):
    yn = "chefer" if m in {"vit_s", "deit3_s", "dinov2_s"} else "gradcam"
    for s in ["Iskemi", "Kanama"]:
        M = MT[(MT.model == m) & (MT.yontem == yn) & (MT.sinif == s)]
        ekle("3_dogru_yanlis", "teknofest", f"doğru − yanlış ({s}, {yn})", m, dogru_fark(M))

# 4) Sadakat: yöntem − rastgele (doku dolgusu), model başına
for dol in ["doku", "bulanik"]:
    E = EG[EG.dolgu == dol].pivot_table(index=["model", "id", "kume_"], columns="yontem", values=["silme_auc", "ekleme_auc"])
    for m in sorted(EG.model.unique()):
        e = E.xs(m, level="model")
        for yn in ["gradcam", "chefer", "rollout"]:
            if ("silme_auc", yn) not in e or e[("silme_auc", yn)].isna().all(): continue
            c = e.index.get_level_values("kume_")
            ekle(f"4_sadakat_{dol}", "teknofest", f"{yn}: rastgele − yöntem (silme)", m, kbs(e[("silme_auc", "rastgele")] - e[("silme_auc", yn)], c), "silme_auc")
            ekle(f"4_sadakat_{dol}", "teknofest", f"{yn}: yöntem − rastgele (ekleme)", m, kbs(e[("ekleme_auc", yn)] - e[("ekleme_auc", "rastgele")], c), "ekleme_auc")

R = pd.DataFrame(satir)
R["p_holm"] = np.nan
for a, g in R.groupby("analiz"):
    R.loc[g.index, "p_holm"] = np.minimum(1, np.maximum.accumulate((len(g) - np.arange(len(g))) * np.sort(g.p_boot.values))[np.argsort(np.argsort(g.p_boot.values))])

# 5) Akıl sağlığı: %50 rastgeleleştirmede ρ ≥ 0,5 kalan kesit payı (yüksek = testi geçemiyor)
AK["grup"] = np.where(AK.yontem == "gradcam", np.where(AK.model.isin(["vit_s", "deit3_s", "dinov2_s"]), "Grad-CAM (ViT)", "Grad-CAM (CNN/hibrit)"),
                      AK.yontem.map({"chefer": "Chefer", "rollout": "Rollout"}))
A5 = AK[AK.oran == 0.5]
akil = []
for g, H in A5.groupby("grup"):
    v = (H.spearman >= 0.5).astype(float); na = H.spearman.isna()
    b = [v.sample(frac=1, replace=True, random_state=i).mean() for i in range(1000)]
    akil.append(dict(grup=g, n=len(H), pay_rho_0_5_ustu=v.mean(), ga_alt=np.percentile(b, 2.5), ga_ust=np.percentile(b, 97.5), nan_pay=na.mean(),
                     rho_medyan=H.spearman.median()))
AKL = pd.DataFrame(akil)
od = XAI_RES
R.round(4).to_csv(os.path.join(XAI_RES, "xai_istatistik.csv"), index=False); AKL.round(3).to_csv(os.path.join(XAI_RES, "xai_akil_sagligi.csv"), index=False)

# ---------------------------------------------------------------- notebook cell 138
import os
import glob, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, FixedLocator
D = XAI_DIR
oku = lambda ad: pd.concat([pd.read_csv(f).assign(model=os.path.basename(os.path.dirname(f))) for f in glob.glob(f"{D}/*/{ad}.csv")])
MT, MA, EG, AK = oku("maske_teknofest"), oku("maske_aisd"), oku("egri"), oku("akil")
AD = {"resnet50": "ResNet-50", "effnetv2_s": "EfficientNetV2-S", "convnextv2_t": "ConvNeXtV2-T", "coatnet_0": "CoAtNet-0",
      "maxvit_t": "MaxViT-T", "caformer_s18": "CAFormer-S18", "mambavision_t": "MambaVision-T", "vit_s": "ViT-S/16",
      "deit3_s": "DeiT III-S", "swin_t": "Swin-T", "dinov2_s": "DINOv2-S/14"}
VIT = {"vit_s", "deit3_s", "dinov2_s"}
# name, edge (lines/text), marker, pastel fill
YN = {"gradcam": ("Grad-CAM", "#3B6EA5", "o", "#AFCBEA"), "chefer": ("Chefer", "#B85C1E", "s", "#F7C9A3"), "rollout": ("Attention rollout", "#6B6B6B", "^", "#D4D4D4")}

apply_figure_style(sizes=(9, 8, 7))
fig = plt.figure(figsize=(6.95, 4.0))
gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1], wspace=0.78, left=0.18, right=0.985, bottom=0.30, top=0.91)
axa, axb, axc = [fig.add_subplot(gs[i]) for i in range(3)]
def ort(M):
    M = M[M.alan > 0]; return M.groupby(["model", "yontem"]).auprc.mean()
t, s = ort(MT), ort(MA)
sira = t.groupby("model").max().sort_values().index
yk = {m: i for i, m in enumerate(sira)}
off = {"gradcam": 0.0, "chefer": 0.22, "rollout": -0.22}
for (m, yn), v in t.items():
    if yn == "rastgele": continue
    ad, c, mk, fc = YN[yn]; y = yk[m] + off[yn]
    axa.plot([s[(m, yn)], v], [y, y], color=c, lw=0.8, alpha=0.6, zorder=1)
    axa.scatter(v, y, s=24, facecolor=fc, edgecolor=c, lw=0.7, marker=mk, zorder=3)
    axa.scatter(s[(m, yn)], y, s=22, facecolor="white", edgecolor=c, marker=mk, lw=0.9, zorder=3)
sans = MT[(MT.alan > 0)].alan.mean()
axa.axvline(sans, color="#6B6B6B", lw=0.8, ls="--", zorder=0)
axa.text(sans * 1.08, -0.55, "chance", color="#6B6B6B", fontsize=7, va="bottom")
axa.set_xscale("log"); axa.set_xlim(0.01, 0.7)
axa.xaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3])); axa.set_xticklabels(["0.01", "0.03", "0.1", "0.3"])
axa.xaxis.set_minor_formatter(NullFormatter())
axa.set_yticks(range(len(sira))); axa.set_yticklabels([AD[m] for m in sira])
axa.set_ylim(-0.7, len(sira) - 0.4)
axa.set_xlabel("Map–lesion AUPRC"); axa.set_title("Maps hit lesions above chance", loc="left")

E2 = EG[EG.dolgu == "doku"].pivot_table(index=["model", "id", "kat"], columns="yontem", values=["silme_auc", "ekleme_auc"])
pts = []
for m in E2.index.get_level_values("model").unique():
    e = E2.xs(m, level="model")
    for yn in ["gradcam", "chefer", "rollout"]:
        if ("silme_auc", yn) not in e or e[("silme_auc", yn)].isna().all(): continue
        dg = (e[("silme_auc", "rastgele")] - e[("silme_auc", yn)]).mean()
        ig = (e[("ekleme_auc", yn)] - e[("ekleme_auc", "rastgele")]).mean()
        pts.append((m, yn, ig, dg))
        axb.scatter(ig, dg, s=24, facecolor=YN[yn][3], edgecolor=YN[yn][1], lw=0.7, marker=YN[yn][2], zorder=3)
P = pd.DataFrame(pts, columns=["model", "yontem", "ins", "dele"])
axb.axhline(0, color="#6B6B6B", lw=0.8, ls="--", zorder=0)
for m, xy in [("resnet50", (0.40, 0.035)), ("vit_s", (0.215, 0.02)), ("mambavision_t", (0.18, 0.145))]:
    r = P[(P.yontem == "gradcam") & (P.model == m)].iloc[0]
    axb.annotate(AD[m], (r.ins, r.dele), xytext=xy, textcoords="data", fontsize=7,
                 arrowprops=dict(arrowstyle="-", lw=0.5, color="#6B6B6B", shrinkA=0, shrinkB=2.5))
axb.set_xlabel("Insertion AUC gain\nover random map"); axb.set_ylabel("Deletion AUC drop\nvs random map")
axb.set_title("Maps beat random maps", loc="left"); axb.margins(0.12)
goodness_arrow(axb, "higher = better", loc="upper left")

AK["grup"] = np.where(AK.yontem == "gradcam", np.where(AK.model.isin(VIT), "gradcam_vit", "gradcam_cnn"), AK.yontem)
G = AK.groupby(["grup", "model", "oran"]).spearman.mean().reset_index()
GS = {"gradcam_cnn": ("Grad-CAM (CNN/hybrid)", YN["gradcam"][1], "-"), "gradcam_vit": ("Grad-CAM (ViT)", YN["gradcam"][1], ":"),
      "chefer": ("Chefer", YN["chefer"][1], "-"), "rollout": ("Attention rollout", YN["rollout"][1], "-")}
for g, (ad, c, ls) in GS.items():
    H = G[G.grup == g]
    for m, Hm in H.groupby("model"):
        axc.plot([0] + list(Hm.oran), [1] + list(Hm.spearman), color=c, lw=0.6, alpha=0.25, ls=ls)
    mm = H.groupby("oran").spearman.mean()
    axc.plot([0] + list(mm.index), [1] + list(mm.values), color=c, lw=1.8, ls=ls, marker="o", ms=3)
axc.axhline(0, color="#6B6B6B", lw=0.8, ls="--", zorder=0)
axc.set_xticks([0, 0.25, 0.5, 0.75, 1]); axc.set_xticklabels(["0", "25", "50", "75", "100"])
axc.set_xlabel("Parameters randomised,\ntop-down (%)"); axc.set_ylabel("Spearman ρ with original map")
axc.set_title("Rollout ignores weights", loc="left")
axc.set_ylim(-0.75, 1.15); axc.set_xlim(-0.05, 1.05)
goodness_arrow(axc, "lower = passes", loc="upper right")
for ax, L in zip([axa, axb, axc], "abc"): panel_letter(ax, L)
el = [Line2D([], [], marker=YN[k][2], mfc=YN[k][3], mec=YN[k][1], ls="", ms=5, label=YN[k][0]) for k in YN] + \
     [Line2D([], [], marker="o", mfc="#9A9A9A", mec="#333333", ls="", ms=5, label="TEKNOFEST, held-out fold"),
      Line2D([], [], marker="o", mfc="white", mec="#333333", ls="", ms=5, label="AISD, external")]
fig.legend(handles=el, loc="lower left", bbox_to_anchor=(0.005, 0.0), ncol=2, fontsize=7, handletextpad=0.2, columnspacing=0.8)
el2 = [Line2D([], [], color=c, ls=ls, lw=1.8, label=ad) for ad, c, ls in GS.values()]
fig.legend(handles=el2, loc="lower right", bbox_to_anchor=(0.995, 0.0), ncol=2, fontsize=7, handlelength=1.8, columnspacing=0.8)
# Methods: fig7_xai_summary.png
# 1. Per-slice XAI metrics from 11 models, seed 42, 5 CV folds (G1, gray PNG, 224 px); each fold model explains only its held-out fold.
# 2. a: mean map–mask AUPRC over lesion slices with non-empty masks: TEKNOFEST held-out ischaemia/haemorrhage slices, AISD 1,000 sampled ischaemia slices; chance = mean mask area fraction.
# 3. b: deletion/insertion curves (20 steps, tissue-grey fill, temperature-scaled target-class probability), method AUC minus random-map AUC, averaged over 640 slices per model.
# 4. c: cascading randomisation of parameter tensors from the output side; Spearman ρ between original and randomised maps (56×56) on 32 fold-0 slices; thin lines = individual models, thick = group mean; NaN (all-zero maps) left out.
fig.savefig(os.path.join(FIG,"fig7_xai_summary.png"), dpi=600)
check_figure(fig, os.path.join(FIG,"fig7_xai_summary.png"), final_width_in=7.2, min_pt=7)
plt.close(fig)
# ---------------------------------------------------------------- notebook cell 140 (Figure 8, optional)
if XAI_NPZ and os.path.exists(XAI_NPZ):
    import numpy as np, matplotlib.pyplot as plt
    from PIL import Image
    Z = np.load(XAI_NPZ)
    apply_figure_style(sizes=(9, 8, 7))
    ust = ["Ischaemia\ncorrect", "Ischaemia\ncorrect", "Ischaemia\nmisclassified", "Haemorrhage\ncorrect", "Haemorrhage\ncorrect",
           "Haemorrhage\nmisclassified", "Ischaemia\ncorrect", "Ischaemia\ncorrect"]
    satir = [("CT + mask", None), ("ConvNeXtV2-T\nGrad-CAM", "convnextv2_t__gradcam"), ("DINOv2-S/14\nGrad-CAM", "dinov2_s__gradcam"),
             ("DINOv2-S/14\nChefer", "dinov2_s__chefer"), ("DINOv2-S/14\nrollout", "dinov2_s__rollout")]
    n = len(Z["id"])
    fig, axs = plt.subplots(len(satir), n, figsize=(7.2, 5.0), gridspec_kw=dict(wspace=0.03, hspace=0.03, left=0.13, right=0.99, top=0.90, bottom=0.01))
    for j in range(n):
        x = Z["x"][j]; m = Z["maske"][j]
        for i, (ad, k) in enumerate(satir):
            ax = axs[i, j]; ax.imshow(x, cmap="gray", vmin=0, vmax=255)
            if k is not None:
                h = np.asarray(Image.fromarray(Z[k][j]).resize((224, 224), Image.BILINEAR)) / 255.0
                ax.imshow(np.ma.masked_less(h, 0.15), cmap="inferno", vmin=0, vmax=1, alpha=0.6)
            ax.contour(m, levels=[0.5], colors="#00D5FF", linewidths=0.7)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
            if j == 0: ax.set_ylabel(ad, rotation=0, ha="right", va="center", fontsize=7, labelpad=4)
        axs[0, j].set_title(ust[j], fontsize=7, pad=3)
    fig.text(0.13 + (0.99 - 0.13) * 6 / 8, 0.965, "External (AISD)", ha="left", fontsize=8)
    fig.text(0.13, 0.965, "TEKNOFEST held-out fold", ha="left", fontsize=8)
    # Methods: fig8_xai_examples.png
    # 1. Eight slices chosen by a fixed rule (not by eye): per class, TEKNOFEST held-out slices whose ConvNeXtV2-T Grad-CAM AUPRC lies closest to the group median (2 correct, 1 misclassified), plus 2 correctly classified AISD ischaemia slices.
    # 2. Maps from seed-42 fold models applied to their own held-out fold (TEKNOFEST) or to AISD; target class = true class.
    # 3. Maps stored at 64x64, bilinearly upsampled to 224x224, scaled to [0, 1] per slice; values below 0.15 left transparent.
    # 4. Cyan contour = expert lesion mask (TEKNOFEST overlay-derived; AISD DWI-derived).
    fig.savefig(os.path.join(FIG,"fig8_xai_examples.png"), dpi=600)
    check_figure(fig, os.path.join(FIG,"fig8_xai_examples.png"), final_width_in=7.2, min_pt=7, pictures=False)
    plt.close(fig)
else:
    print('Figure 8 skipped: --xai-npz not given (CT images are not redistributed)')

# ---------------------------------------------------------------- notebook cell 142
import pandas as pd
s=pd.read_csv(os.path.join(XAI_RES, "xai_istatistik.csv")); a=pd.read_csv(os.path.join(XAI_RES, "xai_akil_sagligi.csv"))



# ---------------------------------------------------------------- notebook cell 144

f=s[s.karsilastirma.str.contains("rastgele")]

f=f.assign(yon=f.karsilastirma.str.split(":").str[0], tip=np.where(f.karsilastirma.str.contains("silme"),"del","ins"))
f["grp"]=np.where(f.yon=="gradcam", np.where(f.model.isin(VIT),"gradcam_vit","gradcam_cnn"), f.yon)

# ---------------------------------------------------------------- notebook cell 146
f=f.assign(fill=np.where(f.analiz.str.contains("doku"),"tissue","blur"))
ok=lambda d: f"{((d.p_holm<0.05)&(d.fark>0)).sum()}/{len(d)}"
C=f.groupby(["grp","fill"]).apply(ok).unstack(); print(C)
print("all tissue", ok(f[f.fill=="tissue"]), "all blur", ok(f[f.fill=="blur"]))
GRP={"gradcam_cnn":"Grad-CAM, CNN/hybrid (8)","gradcam_vit":"Grad-CAM, ViT (3)","chefer":"Chefer relevance (3)","rollout":"Attention rollout (3)"}
def g_of(m,yn): return ("gradcam_vit" if m in VIT else "gradcam_cnn") if yn=="gradcam" else yn
tv=t.reset_index(); tv=tv[tv.yontem!="rastgele"]; tv["grp"]=[g_of(m,y) for m,y in zip(tv.model,tv.yontem)]
sv=s_=None
sv=s.reset_index() if False else None
sa=ort(MA).reset_index(); sa=sa[sa.yontem!="rastgele"]; sa["grp"]=[g_of(m,y) for m,y in zip(sa.model,sa.yontem)]
AKS=a.set_index("grup"); amap={"gradcam_cnn":"Grad-CAM (CNN/hibrit)","gradcam_vit":"Grad-CAM (ViT)","chefer":"Chefer","rollout":"Rollout"}
rows=[]
for g,lab in GRP.items():
    A=tv[tv.grp==g].auprc; B=sa[sa.grp==g].auprc; r=AKS.loc[amap[g]]
    rows.append(f"{lab} & {A.mean():.2f} ({A.min():.2f}--{A.max():.2f}) & {B.mean():.2f} ({B.min():.2f}--{B.max():.2f}) & {C.loc[g,'tissue']} & {C.loc[g,'blur']} & {r.pay_rho_0_5_ustu*100:.0f} ({r.ga_alt*100:.0f}--{r.ga_ust*100:.0f})")
print("\n".join(rows)); print("chance", round(sans,3))
import sys; sys.path.insert(0,"")
OUT=OUT_TAB
L=["\\begin{table}[H]","\\begin{adjustwidth}{-\\extralength}{0cm}",
   f"\\caption{{Quantitative evaluation of attribution maps (11 models, seed 42, held-out folds). AUPRC: map--lesion overlap on lesion slices (chance = mean mask area, {sans:.3f}); mean over models (range). Faithfulness: models whose deletion and insertion AUCs both beat a random map are counted per comparison (clustered bootstrap, Holm-adjusted $p<0.05$). Randomisation: share of maps keeping Spearman $\\rho\\geq0.5$ with the original map after 50\\% top-down parameter randomisation (95\\% CI); a high share means the method fails the sanity check.\\label{{tab:xai}}}}",
   "\\small","\\begin{tabularx}{\\fulllength}{Xccccc}","\\toprule",
   "& \\multicolumn{2}{c}{AUPRC} & \\multicolumn{2}{c}{Faithful vs. random} & Randomisation \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
   "Method (models) & TEKNOFEST & AISD & Tissue fill & Blur fill & $\\rho\\geq0.5$ (\\%) \\\\","\\midrule"]+[r+" \\\\" for r in rows]+["\\bottomrule","\\end{tabularx}","\\end{adjustwidth}","\\end{table}"]
open(OUT+"/T8_xai.tex","w").write("\n".join(L)+"\n")
# ---------------------------------------------------------------- notebook cell 179
import pandas as pd, json, os, glob
V=VERI; R=V+"/sonuclar/analiz"; T=R+"/teknofest/"; D=R+"/dis/G1_png_gri_224_wce_dis/"; D2=R+"/dis/G1_png_gri_224_wce_dis2/"
for f in ["G1_hu3_224_wce/ikili_testler.csv","G1_hu3_224_wce/secim_epoch.csv","G1_hu3_224_wce/secim_kazanan.csv","G1_hu3_224_wce__a5/model_ozet.csv","G1_hu3_224_wce_lp/model_ozet.csv","G1_hu3_384_wce/A1_G1_hu3_224_wce_vs_G1_hu3_384_wce.csv","G1_png_gri_224_wce/A1_G1_hu3_224_wce_vs_G1_png_gri_224_wce.csv"]:
    d=pd.read_csv(T+f); print("==",f,d.shape); print(d.head(3).to_string()[:900])
for f in glob.glob(V+"/onisleme/*"): print(f, os.path.getsize(f))


# ---------------------------------------------------------------- notebook cell 183
R=V+"/sonuclar/analiz"
for f in glob.glob(R+"/rsna_sim/*/A1_*.csv"): print(f.split("rsna_sim/")[1]); print(pd.read_csv(f).round(3).to_string())

u=pd.read_csv(D2:=R+"/dis/G1_png_gri_224_wce_dis2/uyum_farki.csv"); print(u.groupby(["ozgun","uyumlu","olcut"]).size())
import os
eg=pd.read_csv(os.path.join(XAI_DIR, "resnet50", "egri.csv")); print(eg.columns.tolist()[:30])
for f in ["G1_hu3_224_ce","G1_hu3_224_wce_ls"]: print(pd.read_csv(f"{R}/teknofest/{f}/A1_G1_hu3_224_wce_vs_{f}.csv").round(3).to_string())



# ---------------------------------------------------------------- notebook cell 185
import numpy as np, ast, re, os
T=R+"/teknofest/"; D=R+"/dis/G1_png_gri_224_wce_dis/"; D2=R+"/dis/G1_png_gri_224_wce_dis2/"
OUT=OUT_SUPP; os.makedirs(OUT,exist_ok=True)
NAME={"resnet50":"ResNet-50","effnetv2_s":"EfficientNetV2-S","convnextv2_t":"ConvNeXtV2-T","coatnet_0":"CoAtNet-0","maxvit_t":"MaxViT-T","caformer_s18":"CAFormer-S18","mambavision_t":"MambaVision-T","vit_s":"ViT-S/16","deit3_s":"DeiT~III-S","swin_t":"Swin-T","dinov2_s":"DINOv2-S/14","dinov3_s":"DINOv3-S/16","radimagenet_r50":"RadImageNet ResNet-50"}
def tab(name,cap,label,spec,head,rows,long=False,size="\\footnotesize"):
    if long:
        L=[size,f"\\begin{{longtable}}{{{spec}}}",f"\\caption{{{cap}\\label{{{label}}}}}\\\\","\\toprule",head+" \\\\","\\midrule","\\endfirsthead","\\toprule",head+" \\\\","\\midrule","\\endhead","\\bottomrule","\\endlastfoot"]+[r+" \\\\" for r in rows]+["\\end{longtable}","\\normalsize"]
    else:
        L=["\\begin{table}[H]",f"\\caption{{{cap}\\label{{{label}}}}}",size,f"\\begin{{tabularx}}{{\\textwidth}}{{{spec}}}","\\toprule",head+" \\\\","\\midrule"]+[r+" \\\\" for r in rows]+["\\bottomrule","\\end{tabularx}","\\end{table}"]
    open(f"{OUT}/{name}.tex","w").write("\n".join(L)+"\n")
b=pd.read_csv(BOLME)
t2=b[b.split=="test2"].label3.value_counts()
tab("S1_test2","Test2 labels derived from the lesion-outline colours of the released overlay images (blue = ischaemia, green = haemorrhage) and the distribution planned by the data set authors~\\cite{koc2022teknofest}. Mixed slices were excluded; three slices were not scored in the competition.","tab:s_test2","Xccc",
    "Source & Ischaemia & Haemorrhage & Mixed / other",
    [f"Mask-derived (this study) & {t2.get('Iskemi',0)} & {t2.get('Kanama',0)} & {t2.get('Kanama+Iskemi',0)}","Planned (Koç et al.) & 48 & 47 & 5"])
t=pd.read_csv(T+"G1_hu3_224_wce/test.csv"); m=pd.read_csv(T+"G1_hu3_224_wce/model_ozet.csv"); order=m.model.tolist()
g=t.groupby(["model","alt_kume"]).agg(f1=("makro_f1","mean"),lo=("ga_alt","mean"),hi=("ga_ust","mean"),ece=("ece15","mean"))
rows=[]
for k in order:
    r=lambda a: f"{g.loc[(k,a),'f1']:.3f} [{g.loc[(k,a),'lo']:.3f}, {g.loc[(k,a),'hi']:.3f}]"
    rows.append(f"{NAME[k]} & {r('tum')} & {r('tum_resmi')} & {r('temiz')} & {r('temiz_resmi')}")
tab("S2_test298","Official test macro-F1 for all subsets (mean over three seed-wise 5-fold ensembles; bracket: mean of the per-seed bootstrap 95\\% CI bounds). Clean = test slices without a near-duplicate in the training set.","tab:s_test","lcccc",
    "Model & All (298) & All scored (295) & Clean (188) & Clean scored (185)",rows)
o=pd.read_csv(V+"/veri/dis/onisleme/ozet.csv").set_index("kume")
nm={"teknofest":"TEKNOFEST","leon":"León","rsna_dis":"RSNA ICH","aisd":"AISD"}
rows=[f"{nm[k]} & {int(r.n)} & {int(r.n_bos)} & {r.icerik_q50:.2f} & {r.kafa_en_q50:.2f} [{r.kafa_en_q10:.2f}, {r.kafa_en_q90:.2f}] & {r.kemik_q50:.3f} & {r.doku_medyan_q50:.0f} [{r.doku_medyan_q10:.0f}, {r.doku_medyan_q90:.0f}] & {r.doku_iqr_q50:.0f}" for k,r in o.iterrows()]
tab("S3_preproc","Image statistics after preprocessing to grey PNG (median [10th, 90th percentile] over slices). Content: fraction of non-background pixels; head width: fraction of image width; bone: fraction of bone pixels; tissue: median grey level of brain tissue and its interquartile range (IQR).","tab:s_pre","lccccccc",
    "Set & $n$ & Near-empty & Content & Head width & Bone & Tissue grey & Tissue IQR",rows,size="\\scriptsize")
kp=json.load(open(V+"/veri/dis/kopya/ozet.json"))
rows=[f"{nm[k]} & {v['n']} & {v['q50']:.3f} & {v['q99']:.3f} & {v['maks']:.3f} & {v['aday_kosinus']}" for k,v in kp["kumeler"].items()]
tab("S4_dup","Duplicate check of external slices against all 6928 TEKNOFEST slices: nearest-neighbour cosine similarity of DINOv2 embeddings and number of slices above the duplicate threshold.","tab:s_dup","lccccc",
    "Set & $n$ & Median & 99th pct. & Maximum & Candidates",rows)
it=pd.read_csv(T+"G1_hu3_224_wce/ikili_testler.csv")
rows=[f"{NAME[r.model_a]} vs. {NAME[r.model_b]} & {r.fark:+.3f} & [{r.ga_alt:+.3f}, {r.ga_ust:+.3f}] & {r.p_nb:.3f} & {r.p_holm:.3f} & {r.P_a_iyi:.2f} & {r.P_rope:.2f} & {r.P_b_iyi:.2f}" for r in it.itertuples()]
tab("S5_pairwise","All pairwise comparisons of cross-validated macro-F1 (G1, hu3; 15 paired runs). $\\Delta$ = A $-$ B with Nadeau--Bengio corrected 95\\% CI and $p$ (raw, Holm); Bayesian correlated $t$-test posterior probabilities that A is better, that the difference lies in the ROPE ($\\pm$0.01), and that B is better.","tab:s_pair","lccccccc",
    "A vs. B & $\\Delta$ & 95\\% CI & $p$ & $p_{\\mathrm{Holm}}$ & $P$(A) & $P$(ROPE) & $P$(B)",rows,long=True,size="\\scriptsize")
fr=open(T+"G1_hu3_224_wce/friedman.txt").read()
chi=re.search(r"chi2=([\d.]+), p=([\d.e-]+)",fr); cd=re.search(r"fark.*?: ([\d.]+)",fr)
rk=dict(re.findall(r"\n(\w+)\s+([\d.]+)",fr.split("sıralar:")[1]))
rows=[f"{NAME[k]} & {float(v):.1f}" for k,v in rk.items()]
tab("S6_friedman",f"Friedman test over five seed-averaged folds (11 models): $\\chi^2$ = {float(chi.group(1)):.2f}, $p$ = {float(chi.group(2)):.4f}; Nemenyi critical difference (\\(\\alpha\\) = 0.05) = {float(cd.group(1)):.2f}. Five blocks give the test low power.","tab:s_fried","Xc","Model & Mean rank",rows)
se=pd.read_csv(T+"G1_hu3_224_wce/secim_epoch.csv"); sk=pd.read_csv(T+"G1_hu3_224_wce/secim_kazanan.csv")
rows=[f"{NAME[r.model]} & {r.mean:+.3f} $\\pm$ {r.std:.3f}" for r in se.itertuples()]
tab("S7a_epoch","Epoch-selection optimism (A2): macro-F1 on the outer fold at the best epoch chosen on that fold minus macro-F1 at the epoch chosen on the inner split (mean $\\pm$ SD over 15 runs).","tab:s_epoch","Xc","Model & Optimism",rows)
rows=[f"{r.tohum} & {NAME[r.secilen_model]} & {r.yanli_skor:.3f} & {r.durust_skor:.3f} & {r.kazananin_laneti:+.3f}" for r in sk.itertuples()]
tab("S7b_winner","Model-selection optimism: the model with the best cross-validated score in each seed, its score on the folds used for selection (biased) and on held-out folds (honest).","tab:s_win","cXccc","Seed & Selected model & Biased & Honest & Difference",rows)
def a1(f,flip=False,lab=""):
    d=pd.read_csv(T+f); s=-1 if flip else 1
    return [f"{lab} & {NAME[r.model]} & {r.f1_karsilastirilan:.3f} & {r.f1_deney:.3f} & {s*(r.f1_deney-r.f1_karsilastirilan):+.3f} & [{min(-s*r.ga_alt,-s*r.ga_ust):+.3f}, {max(-s*r.ga_alt,-s*r.ga_ust):+.3f}] & {r.p_nb:.3f}" for r in d.itertuples()]
rows=a1("G1_png_gri_224_wce/A1_G1_hu3_224_wce_vs_G1_png_gri_224_wce.csv",lab="A3 grey PNG")+a1("G1_hu3_384_wce/A1_G1_hu3_224_wce_vs_G1_hu3_384_wce.csv",lab="A4 384 px")+\
     a1("G1_hu3_224_wce_ls/A1_G1_hu3_224_wce_vs_G1_hu3_224_wce_ls.csv",lab="A6 wCE + LS")+a1("G1_hu3_224_ce/A1_G1_hu3_224_wce_vs_G1_hu3_224_ce.csv",lab="A6 plain CE")
tab("S8_ablation","Ablations relative to the reference configuration (hu3 input, 224 px, weighted cross-entropy): cross-validated macro-F1 of the reference and the variant, difference (variant $-$ reference) with corrected 95\\% CI and $p$.","tab:s_abl","llccccc",
    "Ablation & Model & Reference & Variant & $\\Delta$ & 95\\% CI & $p$",rows,size="\\scriptsize")
a5=pd.read_csv(T+"G1_hu3_224_wce__a5/model_ozet.csv").set_index("model"); lp=pd.read_csv(T+"G1_hu3_224_wce_lp/model_ozet.csv").set_index("model")
rows=[f"{NAME[k]} & {a5.loc[k,'makro_f1_mean']:.3f} $\\pm$ {a5.loc[k,'makro_f1_std']:.3f} & {a5.loc[k,'T_ece15_mean']:.3f} & {lp.loc[k,'makro_f1_mean']:.3f} $\\pm$ {lp.loc[k,'makro_f1_std']:.3f}" for k in a5.index]
tab("S9_pretrain","Pretraining (A5): fine-tuning and linear probing of ImageNet-supervised, self-supervised (DINOv2, DINOv3) and radiology (RadImageNet) backbones (G1, hu3, 15 runs).","tab:s_pre5","Xccc","Backbone & Fine-tune macro-F1 & ECE (T) & Linear-probe macro-F1",rows)
rs=R+"/rsna_sim/"
rows=[]
for f,lab,fl in [("G1_hu3_224_wce/A1_G0_hu3_224_wce_vs_G1_hu3_224_wce.csv","G0 vs. G1",False),("Ghasta_hu3_224_wce/A1_G0_hu3_224_wce_vs_Ghasta_hu3_224_wce.csv","G0 vs. patient",False),("Ghasta_hu3_224_wce/A1_G1_hu3_224_wce_vs_Ghasta_hu3_224_wce.csv","G1 vs. patient",False)]:
    d=pd.read_csv(rs+f)
    rows+= [f"{lab} & {NAME[r.model]} & {r.f1_karsilastirilan:.3f} & {r.f1_deney:.3f} & {r.fark:+.3f} & [{r.ga_alt:+.3f}, {r.ga_ust:+.3f}] & {r.p_nb:.3f}" for r in d.itertuples()]
tab("S10_rsnasim","Simulation on RSNA ICH slices with true patient identifiers: cross-validated macro-F1 under random slices (G0), near-duplicate groups (G1) and patient grouping; $\\Delta$ = first $-$ second protocol.","tab:s_rsna","llccccc",
    "Comparison & Model & First & Second & $\\Delta$ & 95\\% CI & $p$",rows,size="\\scriptsize")
L_=pd.read_csv(D+"ozet_leon.csv").set_index("model"); Rs=pd.read_csv(D+"ozet_rsna_dis.csv").set_index("model"); A_=pd.read_csv(D+"ozet_aisd.csv").set_index("model")
print(L_.columns.tolist()); print(Rs.columns.tolist())
# ---------------------------------------------------------------- notebook cell 187
k=pd.read_csv(T+"G1_hu3_224_wce/kosu_metrikleri.csv")
chk=(k.dis_f1_kehanet-k.makro_f1).groupby(k.model).agg(["mean","std"]).round(6); print(chk.head(3)); print(se.head(3))
rows=[f"{NAME[x]} & {L_.loc[x,'dengeli_mean']:.3f} & {L_.loc[x,'duy_Iskemi_mean']:.3f} & {L_.loc[x,'duy_Kanama_mean']:.3f} & {L_.loc[x,'h_makro_f1_mean']:.3f} & {Rs.loc[x,'ozgulluk_mean']:.3f} & {Rs.loc[x,'diger_sinif_alarm_mean']:.3f} & {Rs.loc[x,'h_auroc_mean']:.3f} & {A_.loc[x,'ozgulluk_mean']:.3f} & {A_.loc[x,'diger_sinif_alarm_mean']:.3f} & {A_.loc[x,'h_duyarlilik_mean']:.3f}" for x in order]
L=["\\begin{table}[H]","\\caption{Additional external metrics (mean of 15 runs, temperature-scaled). León: balanced accuracy, sensitivity for ischaemia and haemorrhage, patient-level macro-F1. RSNA and AISD: specificity, rate of predicting the class that the set does not contain (other-class alarm), and patient-level AUROC or sensitivity.\\label{tab:s_ext}}","\\scriptsize","\\begin{tabularx}{\\textwidth}{Xcccccccccc}","\\toprule",
   "& \\multicolumn{4}{c}{León} & \\multicolumn{3}{c}{RSNA ICH} & \\multicolumn{3}{c}{AISD} \\\\ \\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}",
   "Model & Bal. acc. & Sens. isch. & Sens. haem. & Patient F1 & Spec. & Alarm & Patient AUROC & Spec. & Alarm & Patient sens. \\\\","\\midrule"]+[r+" \\\\" for r in rows]+["\\bottomrule","\\end{tabularx}","\\end{table}"]
open(OUT+"/S11_external.tex","w").write("\n".join(L)+"\n")
u=pd.read_csv(D2+"uyum_farki.csv")
lab={("leon","leon_u"):"León: scale",("aisd","aisd_u"):"AISD: scale",("aisd","aisd_uy"):"AISD: scale + intensity",("aisd_u","aisd_uy"):"AISD: intensity only"}
rows=[f"{lab[(r.ozgun,r.uyumlu)]} & {NAME[r.model]} & {r.topluluk_o:.3f} & {r.topluluk_u:.3f} & {r.fark:+.3f} & [{r.ga_alt:+.3f}, {r.ga_ust:+.3f}] & {r.p_iki_yonlu:.3f}" for r in u.itertuples()]
tab("S12_harmon","Harmonisation of external images (second external run). Head-scale harmonisation rescales each patient's head to the TEKNOFEST 90th-percentile head width (0.817 of the image); intensity harmonisation shifts AISD by 5.7 HU. Metric: León macro-F1, AISD AUROC of the seed ensemble; $\\Delta$ = harmonised $-$ original with patient-clustered bootstrap 95\\% CI.","tab:s_harm","llccccc",
    "Harmonisation & Model & Original & Harmonised & $\\Delta$ & 95\\% CI & $p$",rows,long=True,size="\\scriptsize")
print({kk:((u[(u.ozgun==a)&(u.uyumlu==b_)].fark>0).sum(), ((u[(u.ozgun==a)&(u.uyumlu==b_)].fark>0)&(u[(u.ozgun==a)&(u.uyumlu==b_)].p_iki_yonlu<0.05)).sum()) for kk,(a,b_) in zip(lab.values(),lab.keys())})
rows=[]; diffs=[]
for s,met in [("leon","makro_f1"),("rsna_dis","auroc"),("aisd","auroc")]:
    a=pd.read_csv(D+f"ozet_{s}.csv").set_index("model")[met+"_mean"]; b2=pd.read_csv(D2+f"ozet_{s}.csv").set_index("model")[met+"_mean"]
    d=(b2-a).abs(); diffs.append(d)
    rows.append(f"{nm[s]} ({'macro-F1' if met=='makro_f1' else 'AUROC'}) & {d.mean():.4f} & {d.max():.4f} & {np.corrcoef(a.loc[order],b2.loc[order])[0,1]:.3f}")
tab("S13_repro","Reproducibility of two independent external-validation runs with identical settings (11 models, 15 runs each): absolute difference of mean external performance between runs and Pearson correlation of the model means.","tab:s_rep","Xccc","Set & Mean $|\\Delta|$ & Max $|\\Delta|$ & $r$",rows)
c1=pd.read_csv(T+"G1_png_gri_224_wce_dis2/kosu_metrikleri.csv")
print("dis2 CV run count", len(c1))
xs=pd.read_csv(os.path.join(XAI_RES, "xai_istatistik.csv"))
tr={"rastgele − yöntem (silme)":"random $-$ method (deletion)","yöntem − rastgele (ekleme)":"method $-$ random (insertion)","doğru − yanlış":"correct $-$ wrong","Iskemi":"ischaemia","Kanama":"haemorrhage"}
def trs(x):
    for a_,b_ in tr.items(): x=x.replace(a_,b_)
    for kk,v in NAME.items(): x=x.replace(kk,v)
    return x.replace("−","$-$")
an={"1_yontem":"Method","2_en_iyi":"Best pair","2_model_gradcam":"Model (Grad-CAM)","3_dogru_yanlis":"Correct vs. wrong","4_sadakat_bulanik":"Faithfulness, blur","4_sadakat_doku":"Faithfulness, tissue"}
rows=[f"{an[r.analiz]} & {r.kume.replace('teknofest','TEKNOFEST').replace('aisd','AISD')} & {r.olcut.replace('auprc','AUPRC').replace('silme_auc','deletion AUC').replace('ekleme_auc','insertion AUC')} & {NAME.get(r.model,r.model) if isinstance(r.model,str) else '--'} & {trs(r.karsilastirma)} & {r.fark:+.3f} & [{r.ga_alt:+.3f}, {r.ga_ust:+.3f}] & {r.p_holm:.3f}" for r in xs.itertuples()]
tab("S14_xai","All XAI comparisons (patient- or group-clustered bootstrap, Holm-adjusted $p$ within each analysis family).","tab:s_xai","llllp{4.2cm}ccc",
    "Analysis & Set & Metric & Model & Comparison & $\\Delta$ & 95\\% CI & $p_{\\mathrm{Holm}}$",rows,long=True,size="\\tiny")
print(sorted(os.listdir(OUT)))
# ---------------------------------------------------------------- notebook cell 189
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
apply_figure_style(sizes=(8,7.5,7))
SC={"teknofest":("#3B6EA5","-"),"leon":("#B85C1E","--"),"rsna_dis":("#3F7F3A","-."),"aisd":("#6A4C93",":")}
# S1 histograms
h=pd.read_csv(V+"/veri/dis/onisleme/doku_histogram.csv")
fig,ax=plt.subplots(figsize=(4.5,2.8))
for kk,(c,ls) in SC.items():
    ax.plot(h.gri,h[kk],color=c,ls=ls,lw=1.3,label=f"{nm[kk]} (median {o.loc[kk,'doku_medyan_q50']:.0f})")
ax.set_xlim(60,170); ax.set_xlabel("Grey level of brain tissue (PNG)"); ax.set_ylabel("Fraction of tissue pixels")
ax.legend(frameon=False,loc="upper right")
# Methods: figS1_tissue.png
# 1. Normalised histograms of brain-tissue grey levels per data set are read from doku_histogram.csv (grey PNG after the common preprocessing).
# 2. Legend values are the median over slices of the per-slice tissue median (onisleme/ozet.csv).
fig.savefig(os.path.join(FIG,"figS1_tissue.png"),dpi=600); check_figure(fig,os.path.join(FIG,"figS1_tissue.png"),final_width_in=3.5,min_pt=7,pictures=False); plt.close(fig)
# S2 harmonisation forest
FAMC={"CNN":("#AFCBEA","#3B6EA5","o"),"Hybrid":("#B9DFB0","#3F7F3A","s"),"Transformer":("#D6C3E6","#6A4C93","^")}
fam={r.model:{"CNN":"CNN","Hibrit":"Hybrid","Donusturucu":"Transformer"}[r.aile] for r in m.itertuples()}
keys=list(lab.items())
fig,axs=plt.subplots(1,4,figsize=(7.2,3.0),sharey=True,gridspec_kw=dict(wspace=0.12))
for ax,((a,b_),ttl),L in zip(axs,keys,"abcd"):
    d=u[(u.ozgun==a)&(u.uyumlu==b_)].set_index("model").loc[order[::-1]]
    for i,(mo,r) in enumerate(d.iterrows()):
        f=fam[mo]; ax.plot([r.ga_alt,r.ga_ust],[i,i],c=FAMC[f][1],lw=.7)
        ax.scatter(r.fark,i,s=16,c=FAMC[f][0],edgecolors=FAMC[f][1],marker=FAMC[f][2],zorder=3,linewidths=.5)
    ax.axvline(0,c="#6B6B6B",ls="--",lw=.8); ax.set_title(ttl,loc="left"); panel_letter(ax,L,dx=-0.08 if L!="a" else -0.75)
    ax.set_xlabel("Δ macro-F1" if a=="leon" else "Δ AUROC"); ax.margins(x=0.15)
axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels([NAME[x].replace("~"," ") for x in order[::-1]])
# Methods: figS2_harmonisation.png
# 1. Differences between harmonised and original external sets for each model's seed ensemble are read from uyum_farki.csv (second external run).
# 2. Error bars: patient-clustered bootstrap 95% CI; León metric is macro-F1, AISD metric is AUROC.
fig.savefig(os.path.join(FIG,"figS2_harmonisation.png"),dpi=600); check_figure(fig,os.path.join(FIG,"figS2_harmonisation.png"),final_width_in=7.2,min_pt=7,pictures=False); plt.close(fig)
# S3 León confusion
kl=pd.read_csv(D+"karisiklik_leon.csv").set_index("Unnamed: 0")
cls=["InmeYok","Iskemi","Kanama"]; cn=["No stroke","Ischaemia","Haemorrhage"]
def cm(r): M=np.array([[r[f"{a}->{p}"] for p in cls] for a in cls],float); return M/M.sum(1,keepdims=True)
best=L_["makro_f1_mean"].idxmax()
fig,axs=plt.subplots(1,2,figsize=(5.6,2.6),gridspec_kw=dict(wspace=0.55))
for ax,(M,ttl),L in zip(axs,[(cm(kl.loc[best]),f"{NAME[best]} (best)"),(np.mean([cm(kl.loc[x]) for x in kl.index],0),"Mean of 11 models")],"ab"):
    ax.imshow(M,cmap="Blues",vmin=0,vmax=1)
    for i in range(3):
        for j in range(3): ax.text(j,i,f"{M[i,j]:.2f}",ha="center",va="center",fontsize=7,color="white" if M[i,j]>0.55 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels(cn,rotation=30,ha="right"); ax.set_yticks(range(3)); ax.set_yticklabels(cn)
    ax.set_xlabel("Predicted"); ax.set_title(ttl,loc="left"); panel_letter(ax,L,dx=-0.6)
axs[0].set_ylabel("True (León)")
# Methods: figS3_leon_confusion.png
# 1. Confusion counts on León (near-empty slices excluded, seed ensembles summed over seeds) are read from karisiklik_leon.csv and row-normalised.
# 2. a: model with the highest mean León macro-F1; b: element-wise mean of the 11 row-normalised matrices.
fig.savefig(os.path.join(FIG,"figS3_leon_confusion.png"),dpi=600); check_figure(fig,os.path.join(FIG,"figS3_leon_confusion.png"),final_width_in=5.6,min_pt=7,pictures=False); plt.close(fig)
# S4 AISD thickness
ka=pd.read_csv(D+"aisd_kalinlik.csv"); ka=ka[ka.n_hasta>=10]
fig,axs=plt.subplots(1,2,figsize=(6.0,2.6),gridspec_kw=dict(wspace=0.4))
for ax,met,yl,L in zip(axs,["auroc","duyarlilik"],["AUROC","Sensitivity (ischaemia)"],"ab"):
    for mo,dd in ka.groupby("model"):
        f=fam[mo]; ax.plot(dd.kalinlik,dd[met],c=FAMC[f][1],lw=.5,alpha=.5)
        ax.scatter(dd.kalinlik,dd[met],s=10,c=FAMC[f][0],edgecolors=FAMC[f][1],marker=FAMC[f][2],linewidths=.4,zorder=3)
    mm=ka.groupby("kalinlik")[met].median(); ax.plot(mm.index,mm.values,c="k",lw=1.5)
    ax.set_xlabel("Slice thickness (mm)"); ax.set_ylabel(yl); panel_letter(ax,L)
    ax.set_xticks(sorted(ka.kalinlik.unique()))
nk=ka.drop_duplicates("kalinlik").set_index("kalinlik")[["n_hasta","n_kesit"]]
axs[1].legend(handles=[Line2D([],[],ls="",marker=FAMC[f][2],mfc=FAMC[f][0],mec=FAMC[f][1],label=f) for f in FAMC]+[Line2D([],[],c="k",lw=1.5,label="median")],frameon=False,loc="upper right",fontsize=7)
# Methods: figS4_aisd_thickness.png
# 1. AISD performance per reconstructed slice thickness (near-empty slices excluded, CT-invisible lesions excluded) is read from aisd_kalinlik.csv.
# 2. Thickness groups with fewer than 10 patients are left out; thin lines join one model's values, black line = median over models.
fig.savefig(os.path.join(FIG,"figS4_aisd_thickness.png"),dpi=600); check_figure(fig,os.path.join(FIG,"figS4_aisd_thickness.png"),final_width_in=6.0,min_pt=7); plt.close(fig)
print(nk)
# ---------------------------------------------------------------- notebook cell 191
fig,ax=plt.subplots(figsize=(5.0,2.6))
for kk,(c,ls) in SC.items():
    ax.plot(h.gri,h[kk],color=c,ls=ls,lw=1.3,label=f"{nm[kk]} (median {o.loc[kk,'doku_medyan_q50']:.0f})")
ax.set_xlim(60,170); ax.set_xlabel("Grey level of brain tissue (PNG)"); ax.set_ylabel("Fraction of tissue pixels")
ax.margins(y=0.05); ax.set_ylim(bottom=0)
ax.legend(frameon=False,loc="center left",bbox_to_anchor=(1.0,0.5))
# Methods: figS1_tissue.png
# 1. Normalised histograms of brain-tissue grey levels per data set are read from doku_histogram.csv (grey PNG after the common preprocessing).
# 2. Legend values are the median over slices of the per-slice tissue median (onisleme/ozet.csv).
fig.savefig(os.path.join(FIG,"figS1_tissue.png"),dpi=600); check_figure(fig,os.path.join(FIG,"figS1_tissue.png"),final_width_in=6.0,min_pt=7,pictures=False); plt.close(fig)

fig,axs=plt.subplots(1,4,figsize=(7.2,3.0),sharey=True,gridspec_kw=dict(wspace=0.15))
for ax,((a,b_),ttl),L in zip(axs,keys,"abcd"):
    d=u[(u.ozgun==a)&(u.uyumlu==b_)].set_index("model").loc[order[::-1]]
    for i,(mo,r) in enumerate(d.iterrows()):
        f=fam[mo]; ax.plot([r.ga_alt,r.ga_ust],[i,i],c=FAMC[f][1],lw=.7)
        ax.scatter(r.fark,i,s=16,c=FAMC[f][0],edgecolors=FAMC[f][1],marker=FAMC[f][2],zorder=3,linewidths=.5)
    ax.axvline(0,c="#6B6B6B",ls="--",lw=.8); ax.set_title(f"({L}) {ttl}",loc="left",fontsize=7.5)
    ax.set_xlabel("Δ macro-F1" if a=="leon" else "Δ AUROC"); ax.margins(x=0.15)
axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels([NAME[x].replace("~"," ") for x in order[::-1]])
# Methods: figS2_harmonisation.png
# 1. Differences between harmonised and original external sets for each model's seed ensemble are read from uyum_farki.csv (second external run).
# 2. Error bars: patient-clustered bootstrap 95% CI; León metric is macro-F1, AISD metric is AUROC.
fig.savefig(os.path.join(FIG,"figS2_harmonisation.png"),dpi=600); check_figure(fig,os.path.join(FIG,"figS2_harmonisation.png"),final_width_in=7.2,min_pt=7,pictures=False); plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(6.0,2.9),gridspec_kw=dict(wspace=0.4,bottom=0.3))
for ax,met,yl,L in zip(axs,["auroc","duyarlilik"],["AUROC","Sensitivity (ischaemia)"],"ab"):
    for mo,dd in ka.groupby("model"):
        f=fam[mo]; ax.plot(dd.kalinlik,dd[met],c=FAMC[f][1],lw=.5,alpha=.5)
        ax.scatter(dd.kalinlik,dd[met],s=10,c=FAMC[f][0],edgecolors=FAMC[f][1],marker=FAMC[f][2],linewidths=.4,zorder=3)
    mm=ka.groupby("kalinlik")[met].median(); ax.plot(mm.index,mm.values,c="k",lw=1.5)
    ax.set_xlabel("Slice thickness (mm)"); ax.set_ylabel(yl); panel_letter(ax,L); ax.set_xticks(sorted(ka.kalinlik.unique()))
fig.legend(handles=[Line2D([],[],ls="",marker=FAMC[f][2],mfc=FAMC[f][0],mec=FAMC[f][1],label=f) for f in FAMC]+[Line2D([],[],c="k",lw=1.5,label="median over models")],frameon=False,loc="lower center",ncol=4)
# Methods: figS4_aisd_thickness.png
# 1. AISD performance per reconstructed slice thickness (near-empty slices excluded, CT-invisible lesions excluded) is read from aisd_kalinlik.csv.
# 2. Thickness groups with fewer than 10 patients are left out; thin lines join one model's values, black line = median over models.
fig.savefig(os.path.join(FIG,"figS4_aisd_thickness.png"),dpi=600); check_figure(fig,os.path.join(FIG,"figS4_aisd_thickness.png"),final_width_in=6.0,min_pt=7); plt.close(fig)
# ---------------------------------------------------------------- notebook cell 203
import pandas as pd, glob, os
oku=lambda ad: pd.concat([pd.read_csv(f).assign(model=os.path.basename(os.path.dirname(f))) for f in glob.glob(f"{XAI_DIR}/*/{ad}.csv")])
MT=oku("maske_teknofest"); print(MT.columns.tolist())
M=MT[(MT.alan>0)&(MT.yontem!="rastgele")]
cols=[c for c in M.columns if c in ("isabet","pointing","enerji","energy","nokta")]

# ---------------------------------------------------------------- notebook cell 205
MA=oku("maske_aisd")
VIT={"vit_s","deit3_s","dinov2_s"}
def summ(D,kume):
    D=D[(D.alan>0)&(D.yontem!="rastgele")].copy()
    D["grp"]=[("Grad-CAM, ViT (3)" if m in VIT else "Grad-CAM, CNN/hybrid (8)") if y=="gradcam" else {"chefer":"Chefer relevance (3)","rollout":"Attention rollout (3)"}[y] for m,y in zip(D.model,D.yontem)]
    g=D.groupby(["grp","model"])[["isaret","enerji","auprc"]].mean().groupby("grp").agg(["mean","min","max"])
    g["kume"]=kume; return g
R=pd.concat([summ(MT,"TEKNOFEST"),summ(MA,"AISD")]); print(R.round(3).to_string())
rnd=MT[(MT.alan>0)&(MT.yontem=="rastgele")][["isaret","enerji","auprc"]].mean().round(3); print("random",rnd.to_dict())
rnda=MA[(MA.alan>0)&(MA.yontem=="rastgele")][["isaret","enerji","auprc"]].mean().round(3); print("random aisd",rnda.to_dict())
# ---------------------------------------------------------------- notebook cell 207
rows=[]
for kume in ["TEKNOFEST","AISD"]:
    g=R[R.kume==kume]
    for grp in ["Grad-CAM, CNN/hybrid (8)","Grad-CAM, ViT (3)","Chefer relevance (3)","Attention rollout (3)"]:
        r=g.loc[grp]
        f=lambda c: f"{r[(c,'mean')]:.2f} ({r[(c,'min')]:.2f}--{r[(c,'max')]:.2f})"
        rows.append(f"{kume} & {grp} & {f('isaret')} & {f('enerji')} & {f('auprc')}")
    rr=rnd if kume=="TEKNOFEST" else rnda
    rows.append(f"{kume} & Random map & {rr['isaret']:.2f} & {rr['enerji']:.3f} & {rr['auprc']:.3f}")
L=["\\begin{table}[H]","\\caption{Localisation metrics of attribution maps on lesion slices: pointing-game hit rate (maximum of the map inside the mask), share of map energy inside the mask and map--mask AUPRC; mean over models (range).\\label{tab:s_point}}","\\scriptsize","\\begin{tabularx}{\\textwidth}{llXXX}","\\toprule","Set & Method (models) & Pointing game & Energy in mask & AUPRC \\\\","\\midrule"]+[x+" \\\\" for x in rows]+["\\bottomrule","\\end{tabularx}","\\end{table}"]
open(os.path.join(OUT_SUPP,"S16_pointing.tex"),"w").write("\n".join(L)+"\n"); print("\n".join(rows))
# ---------------------------------------------------------------- notebook cell 210
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
apply_figure_style(sizes=(8, 7.5, 7)); plt.rcParams["font.family"]="DejaVu Sans"
fig=plt.figure(figsize=(7.2,4.3)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis("off")
def B(x,y,w,h,fc,txt,bold=None):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.35,rounding_size=1",fc=fc,ec="#6B6B6B",lw=0.6))
    if bold: ax.text(x+w/2,y+h-1.3,bold,ha="center",va="top",fontsize=7.5,weight="bold")
    ax.text(x+w/2,y+h-(5.2 if bold else h/2),txt,ha="center",va="top" if bold else "center",fontsize=7,linespacing=1.25)
def A(x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=8,lw=0.7,color="#555555"))
def X(x,y,w,h,txt): B(x,y,w,h,"#F4F4F4",txt)
bl,ex,gr="#CFE2F3","#F4CCCC","#D9EAD3"
B(2,82,28,14,bl,"6,650 slices","TEKNOFEST training set")
ax.plot([16,16],[82,60.6],c="#555555",lw=0.7); A(16,60.8,16,60.6)
A(16,68.5,19,68.5); X(19.5,64,16.5,9,"Exact duplicates\n(MD5): 20\n(1 no stroke, 19 haem.)")
B(38,82,26,14,bl,"Test1 200 (130 / 35 / 35)\nTest2 100 (lesion masks)","TEKNOFEST official test"); A(51,82,51,60.6)
B(2,48,28,12,gr,"6,630 slices\n4,426 / 1,130 / 1,074","Training / CV")
A(51,70,54,70); X(54.5,66,14,8,"Mixed haemorrhage +\nischaemia: 2")
B(38,48,26,12,gr,"298 slices\n130 / 86 / 82","Supplementary analysis"); A(51,48,51,28.6)
A(51,34.5,54,34.5); X(54.5,30,14,9,"Not scored in the\ncompetition (non-\nstandard matrix): 3")
B(38,16,26,12,gr,"295 slices\n130 / 84 / 81","Main test analysis")
B(72,82,26,14,ex,"León 7,870 · RSNA 4,000\nAISD 10,810","External sets"); A(85,82,85,60.6)
A(85,70,87.5,70); X(88,66,11,8,"Near-empty:\n561 · 154 · 100")
B(72,48,26,12,gr,"León 7,309 (5,818 / 1,052 / 439)\nRSNA 3,846 (1,846 / 2,000)","Evaluated"); A(85,48,85,28.6)
A(85,34.5,87.5,34.5); X(88,30,11,9,"AISD lesion\nnot visible\non CT: 329")
B(72,16,26,12,gr,"AISD 10,381\n(6,591 / 3,790)","Evaluated")
ax.text(2,6,"Class counts: no stroke / ischaemia / haemorrhage (RSNA: no haemorrhage / haemorrhage; AISD: no infarct / infarct).\nCT-invisible AISD lesions are analysed separately.",fontsize=7,color="#444444",va="center")
# Methods: fig2_dataflow.png
# 1. TEKNOFEST counts are tabulated from bolme.csv (split, kullan, label3); the 20 excluded training slices are byte-identical (MD5) copies: 19 within-training duplicates and one copy of a Test1 slice (12002 = 15325).
# 2. The 3 competition-excluded slices are the TEST2_DISLANAN ids in degerlendir.py; official-test class counts come from test.csv (sinif_sayisi for alt_kume tum and tum_resmi).
# 3. External counts: bos_kesit.csv (near-empty slices, head content < 5%), karisiklik_leon.csv (León classes), topluluk.csv n_pos/n_neg (RSNA, AISD), aisd_gorunmez.csv (329 CT-invisible lesions).
fig.savefig(os.path.join(FIG,"fig2_dataflow.png"),dpi=600); check_figure(fig,os.path.join(FIG,"fig2_dataflow.png"),final_width_in=7.2,min_pt=7); plt.close(fig)

# ---------------------------------------------------------------- wording edits made by hand after generation
# The numbers above are unchanged; these lines record caption and label wording revised in the manuscript later.
HAND_EDITS = [
 [
  "T2_dataset.tex",
  "\\caption{Slice counts per dataset and class after exclusions. External counts exclude near-empty slices (head content $<$5\\% of the image: León 561, RSNA 154, AISD 100); AISD additionally excludes 329 lesion slices without a CT-visible infarct, which are analysed separately.\\label{tab:data}}",
  "\\caption{Slice counts per dataset (TEKNOFEST-2021; RSNA ICH external subset) and class after exclusions. External counts exclude near-empty slices (head content $<$5\\% of the image: León 561, RSNA 154, AISD 100); AISD additionally excludes 329 lesion slices without a CT-visible infarct, which are analysed separately.\\label{tab:data}}"
 ],
 [
  "T2_dataset.tex",
  "\\begin{tabularx}{\\textwidth}{lXrrrr}",
  "\\begin{tabularx}{\\textwidth}{Xlrrrr}"
 ],
 [
  "T2_dataset.tex",
  "TEKNOFEST-2021 training & development (5-fold CV) & 6630 & 4426 & 1130 & 1074 \\\\",
  "TEKNOFEST train & CV development & 6630 & 4426 & 1130 & 1074 \\\\"
 ],
 [
  "T2_dataset.tex",
  "TEKNOFEST-2021 official test & main analysis & 295 & 130 & 84 & 81 \\\\",
  "TEKNOFEST test & test, main & 295 & 130 & 84 & 81 \\\\"
 ],
 [
  "T2_dataset.tex",
  "TEKNOFEST-2021 official test & incl. 3 competition-excluded slices & 298 & 130 & 86 & 82 \\\\",
  "TEKNOFEST test & test, all 298 & 298 & 130 & 86 & 82 \\\\"
 ],
 [
  "T2_dataset.tex",
  "León NCCT & external, 3-class & 7309 & 5818 & 1052 & 439 \\\\",
  "León NCCT & external & 7309 & 5818 & 1052 & 439 \\\\"
 ],
 [
  "T2_dataset.tex",
  "RSNA ICH (external subset) & external, haemorrhage vs. none & 3846 & 1846 & -- & 2000 \\\\",
  "RSNA ICH & external, binary & 3846 & 1846 & -- & 2000 \\\\"
 ],
 [
  "T2_dataset.tex",
  "AISD & external, ischaemia vs. none & 10381 & 6591 & 3790 & -- \\\\",
  "AISD & external, binary & 10381 & 6591 & 3790 & -- \\\\"
 ],
 [
  "T3_models.tex",
  "\\small",
  "\\footnotesize"
 ],
 [
  "T6_test.tex",
  "\\caption{Official TEKNOFEST-2021 test set. Each seed contributes one 5-fold ensemble; values are the mean over three seeds (range in parentheses). Main analysis: 295 slices; the clean subset (185 slices) excludes slices with overlays; 298 adds the three slices excluded in the competition.\\label{tab:test}}",
  "\\caption{Official TEKNOFEST-2021 test set. Each seed contributes one ensemble (mean of the temperature-scaled probabilities of its five fold models); values are the mean over three seeds (range in parentheses). Main analysis: 295 slices; the clean subset (185 slices) keeps only test slices without a near-duplicate in the training set; 298 adds the three slices excluded in the competition.\\label{tab:test}}"
 ],
 [
  "T8_xai.tex",
  "\\caption{Quantitative evaluation of attribution maps (11 models, seed 42, held-out folds). AUPRC: map--lesion overlap on lesion slices (chance = mean mask area, 0.016); mean over models (range). Faithfulness: models whose deletion and insertion AUCs both beat a random map are counted per comparison (clustered bootstrap, Holm-adjusted $p<0.05$). Randomisation: share of maps keeping Spearman $\\rho\\geq0.5$ with the original map after 50\\% top-down parameter randomisation (95\\% CI); a high share means the method fails the sanity check.\\label{tab:xai}}",
  "\\caption{Quantitative evaluation of attribution maps (11 models, seed 42, held-out folds). AUPRC: map--lesion overlap on lesion slices (chance = mean mask area, 0.016); mean over models (range). Faithfulness: number of comparisons (one deletion and one insertion per model) in which the method beats a random map (clustered bootstrap, Holm-adjusted $p<0.05$). Randomisation: share of maps keeping Spearman $\\rho\\geq0.5$ with the original map after 50\\% top-down parameter randomisation (95\\% CI); a high share means the method fails the sanity check.\\label{tab:xai}}"
 ],
 [
  "supp/S1_test2.tex",
  "\\caption{Test2 labels derived from the lesion-outline colours of the released overlay images (blue = ischaemia, green = haemorrhage) and the distribution planned by the data set authors~\\cite{koc2022teknofest}. Mixed slices were excluded; three slices were not scored in the competition.\\label{tab:s_test2}}",
  "\\caption{Test2 labels derived from the lesion-outline colours of the released overlay images (blue = ischaemia, green = haemorrhage) and the distribution planned by the data set authors (Koç et al., 2022). Mixed slices were excluded; three slices were not scored in the competition.\\label{tab:s_test2}}"
 ]
]
for _f, _old, _new in HAND_EDITS:
    _p = os.path.join(OUT_TAB, _f); _t = open(_p, encoding="utf-8").read()
    assert _old in _t, (_f, _old[:60]); open(_p, "w", encoding="utf-8").write(_t.replace(_old, _new, 1))
print("done")
