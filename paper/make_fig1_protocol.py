"""Figure 1: experimental protocol diagram (600 dpi, pastel palette).

All counts are copied from the analysis logs:
  - training slices / class counts, G1 groups (cos >= 0.95), Gdevice groups: veri/bolumler_v3/teknofest/rapor.txt
  - external slice counts: bos_kesit.csv (blank slices), karisiklik_leon.csv (León classes), topluluk.csv n_poz/n_neg (RSNA, AISD; AISD excludes 329 CT-invisible lesions)
  - PNG window fit: onisleme/pencere.json ; HU windows, seeds, models: kod/ayarlar.py
  - optimiser settings: kod/egitim.py defaults
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).with_name("figures") / "fig1_protocol.png"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
C = dict(data="#CFE2F3", ext="#F4CCCC", pre="#D9EAD3", split="#FFF2CC",
         train="#E1D5E7", abl="#EDE7F6", ev="#FCE5CD", edge="#6B6B6B")

fig = plt.figure(figsize=(7.2, 6.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


def box(x, y, w, h, color, title, body):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=color, ec=C["edge"], lw=0.6))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=8, weight="bold")
    ax.text(x + w / 2, y + h - 5.0, body, ha="center", va="top", fontsize=7, linespacing=1.25)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                 lw=0.7, color="#555555"))


def label(y, txt):
    ax.text(1.0, y, txt, rotation=90, ha="center", va="center", fontsize=7, color="#555555")


box(4, 84, 29, 14, C["data"], "TEKNOFEST-2021 training",
    "6,630 slices\nno stroke 4,426 · ischaemia 1,130\nhaemorrhage 1,074")
box(36, 84, 24, 14, C["data"], "Official test",
    "295 slices\n(298 minus 3 slices excluded\nin the competition)")
box(63, 84, 34, 14, C["ext"], "External test sets",
    "León NCCT 7,309 (3-class)\nRSNA ICH 3,846 (haemorrhage)\nAISD 10,381 (ischaemia); blank slices removed")
label(91, "Data")
box(4, 67, 56, 12.5, C["pre"], "Input representations",
    "hu3: three HU windows (centre/width 40/80, 40/40, 80/200) → 224 px\n"
    "grey PNG: official export (fitted window 38.5/104 HU, R² = 0.88)")
box(63, 67, 34, 12.5, C["ext"], "External checks",
    "near-duplicate search vs. TEKNOFEST\nhead-scale and intensity harmonisation")
label(73, "Preprocessing")
box(4, 48, 93, 14.5, C["split"],
    "Grouping levels for 5-fold stratified group cross-validation (inner split for early stopping)",
    "G0: random slices    |    G1: near-duplicate groups (cosine ≥ 0.95, 5,643 groups)    |    G1old: earlier grouping\n"
    "Gdevice: DICOM device signature (401 groups)    |    L: literature protocol with overlay copies")
label(55, "Splitting")
box(4, 27, 56, 16.5, C["train"], "Training (165 runs per configuration)",
    "11 ImageNet-pretrained models × 5 folds × 3 seeds\nCNN (3) · hybrid (4) · transformer (4)\n"
    "AdamW, weight decay 0.05, batch 32, ≤ 100 epochs\npatience 15 · temperature scaling on inner split")
box(63, 27, 34, 16.5, C["abl"], "Ablations",
    "A1 leakage ladder (G0, L, Gdevice, G1old)\nA3 input (hu3 vs. grey PNG)\nA4 resolution (224 vs. 384 px)\n"
    "A5 pretraining (DINOv3, RadImageNet,\nlinear probe) · A6 loss function")
label(35, "Models")
ev = [("Cross-validation", "corrected t-test\nBayesian ROPE ±0.01\nFriedman / Nemenyi\nHolm correction"),
      ("Official test", "seed-wise\n5-fold ensembles\nbootstrap 95% CI\n295 / 298 slices"),
      ("External validity", "clustered bootstrap\nECE before/after T\nharmonised copies\nKendall τ of ranks"),
      ("Explainability", "Grad-CAM, rollout,\nChefer relevance\noverlap · deletion/insertion\nweight randomisation")]
xs = [4, 28, 52, 76]
for (t, b), x in zip(ev, xs):
    box(x, 3, 21, 19, C["ev"], t, b)
label(12.5, "Evaluation")
for x in (18.5, 48, 80):
    arrow(x, 84, x, 79.9)
for x in (32, 80):
    arrow(x, 67, x, 62.9)
    arrow(x, 48, x, 43.9)
for x in xs:
    arrow(32 if x < 52 else 80, 27, x + 10.5, 22.4)

OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=600, bbox_inches="tight")
plt.close(fig)
