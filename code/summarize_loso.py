"""LOSO results -> comparison table against published numbers + per-subject figure."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parent.parent / "results"
P = Path(__file__).resolve().parent.parent / "paper"
df = pd.read_csv(R / "runs_loso.csv")
# per subject: mean over seeds; per seed: mean over subjects (LOSO convention = unweighted subject mean)
subj = df.groupby(["method", "subject"])[["acc", "macro_f1"]].mean()
seed = df.groupby(["method", "seed"])[["acc", "macro_f1"]].mean()
S = {}
for m in ["TD+LDA", "CNN", "CNN+AdaBN", "CNN+Gain", "CNN+Gain+AdaBN"]:
    a = subj.loc[m].acc * 100; f = subj.loc[m].macro_f1 * 100; sa = seed.loc[m].acc * 100
    S[m] = dict(acc=a.mean(), sd_subj=a.std(ddof=1), sd_seed=sa.std(ddof=1) if len(sa) > 1 else 0.0,
                f1=f.mean(), mn=a.min(), mx=a.max())
    print(f"{m:16s} acc {a.mean():.2f} (subj sd {a.std(ddof=1):.2f}, seed sd {S[m]['sd_seed']:.2f}) "
          f"F1 {f.mean():.2f} min {a.min():.1f} max {a.max():.1f}")
p = subj.loc["CNN+Gain+AdaBN"].acc; q = subj.loc["CNN"].acc
print("per-subject wins vs CNN:", int((p > q).sum()), "/", len(p), "Wilcoxon p =", f"{wilcoxon(p, q).pvalue:.1e}")
r = subj.loc["CNN+AdaBN"].acc
print("ours vs CNN+AdaBN: diff", f"{100*(p-r).mean():.2f}", "p =", f"{wilcoxon(p, r).pvalue:.1e}")

NAMES = {"TD+LDA": "TD features + LDA (ours, re-run)", "CNN": "1D-CNN (ours, re-run)", "CNN+AdaBN": "1D-CNN + AdaBN~\\cite{li2016adabn}",
         "CNN+Gain": "1D-CNN + gain aug.", "CNN+Gain+AdaBN": "\\textbf{GainBN (ours)}"}
L = ["\\begin{table}[t]\\centering\\small",
     "\\caption{Comparison with published results on the UCI EMG gestures dataset under leave-one-subject-out evaluation "
     "(6 gestures, 250\\,ms windows, 50\\,ms step). Our rows: mean over 36 subjects, $\\pm$ std across subjects; 3 seeds. "
     "Published numbers are copied from the cited papers; their preprocessing may differ in details not reported.}\\label{tab:loso}",
     "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lccc}\\toprule", "Method & Acc. (\\%) & Macro-F1 (\\%) & Worst subj. (\\%)\\\\\\midrule",
     "EMGBench, EfficientNet (STFT)~\\cite{yang2024emgbench} & 78.2 & -- & -- \\\\",
     "CSIN~\\cite{rafiei2026csin} & 84.48 $\\pm$ 15.74 & -- & 22.36 \\\\\\midrule"]
for m in ["TD+LDA", "CNN", "CNN+Gain", "CNN+AdaBN", "CNN+Gain+AdaBN"]:
    s = S[m]
    L.append(f"{NAMES[m]} & {s['acc']:.2f} $\\pm$ {s['sd_subj']:.2f} & {s['f1']:.2f} & {s['mn']:.2f}\\\\")
L += ["\\bottomrule\\end{tabular}}\\end{table}"]
(P / "table_loso.tex").write_text("\n".join(L))
mac = {"losoOurs": S["CNN+Gain+AdaBN"]["acc"], "losoCNN": S["CNN"]["acc"], "losoAdaBN": S["CNN+AdaBN"]["acc"],
       "losoLDA": S["TD+LDA"]["acc"], "losoWorst": S["CNN+Gain+AdaBN"]["mn"], "losoCNNWorst": S["CNN"]["mn"],
       "losoWins": float((p > q).sum())}
(P / "loso.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v:.2f}}}" if k != "losoWins" else f"\\newcommand{{\\{k}}}{{{int(v)}}}" for k, v in mac.items()))

fig, ax = plt.subplots(figsize=(9, 2.8))
order = q.sort_values().index
x = np.arange(len(order))
ax.vlines(x, 100 * q[order], 100 * p[order], color="#b0b8c4", lw=1)
ax.scatter(x, 100 * q[order], s=14, color="#9aa0a6", label="1D-CNN")
ax.scatter(x, 100 * p[order], s=14, color="#1a73e8", label="GainBN (ours)")
ax.set_xticks(x, order, fontsize=6); ax.set_xlabel("Held-out subject (sorted by baseline accuracy)")
ax.set_ylabel("Accuracy (%)"); ax.legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(P / "loso_subjects.pdf"); plt.savefig(P / "loso_subjects.png", dpi=160)
