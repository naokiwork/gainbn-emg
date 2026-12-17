import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
P = Path(__file__).resolve().parent.parent / "paper"
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(9, 2.9)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2); ax.axis("off")
def box(x, y, w, h, t, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=c, ec="#3c4043", lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.5)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#3c4043", lw=1))
ax.text(0.05, 3.0, "Training (labeled source subjects)", fontsize=9.5, weight="bold")
box(0.05, 1.85, 1.9, 0.85, "8-ch armband EMG\n250 ms windows", "#e8eaed")
box(2.4, 1.85, 2.1, 0.85, "Per-channel gain\njitter  $g_c\\sim U(0.7,1.3)$", "#d2e3fc")
box(4.95, 1.85, 2.3, 0.85, "1D-CNN with BN\n(input BN + 3 conv-BN blocks)", "#e8eaed")
arr(1.95, 2.27, 2.4, 2.27); arr(4.5, 2.27, 4.95, 2.27)
ax.text(0.05, 1.3, "Deployment (new subject, no labels, no calibration gestures)", fontsize=9.5, weight="bold")
box(0.05, 0.15, 1.9, 0.85, "Unlabeled windows\nof the new subject", "#e8eaed")
box(2.4, 0.15, 2.1, 0.85, "AdaBN: re-estimate\nBN mean/var per subject", "#d2e3fc")
box(4.95, 0.15, 2.3, 0.85, "Same weights,\nsubject-specific BN stats", "#e8eaed")
box(7.7, 0.15, 2.2, 0.85, "Gesture\n(6 classes)", "#ceead6")
arr(1.95, 0.57, 2.4, 0.57); arr(4.5, 0.57, 4.95, 0.57); arr(7.25, 0.57, 7.7, 0.57)
arr(6.1, 1.85, 6.1, 1.0)
ax.text(6.2, 1.4, "frozen weights", fontsize=7.5, color="#5f6368")
box(7.7, 1.85, 2.2, 0.85, "Gain jitter covers\namplitude shift; AdaBN\ncorrects the rest", "#fef7e0")
plt.tight_layout(); plt.savefig(P / "hero.pdf"); plt.savefig(P / "hero.png", dpi=160)
