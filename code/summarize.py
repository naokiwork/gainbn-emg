"""Turn results/runs.csv into tables (LaTeX + Markdown) and figures."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parent.parent / "results"
P = Path(__file__).resolve().parent.parent / "paper"
P.mkdir(exist_ok=True)
df = pd.read_csv(R / "runs.csv")

# fold-level -> seed-level mean (weighted by n_test), then mean ± std over seeds
def seed_scores(d):
    g = d.groupby("seed").apply(lambda x: pd.Series({
        "acc": np.average(x.acc, weights=x.n_test), "f1": np.average(x.macro_f1, weights=x.n_test)}),
        include_groups=False)
    return g

rows = []
for (proto, meth), d in df.groupby(["protocol", "method"], sort=False):
    s = seed_scores(d)
    rows.append(dict(protocol=proto, method=meth, acc_m=100 * s.acc.mean(), acc_s=100 * s.acc.std(ddof=1) if len(s) > 1 else 0.0,
                     f1_m=100 * s.f1.mean(), f1_s=100 * s.f1.std(ddof=1) if len(s) > 1 else 0.0, n_seeds=len(s)))
T = pd.DataFrame(rows)
T.to_csv(R / "summary.csv", index=False)
print(T.round(2).to_string(index=False))

# paired test across folds x seeds: proposed vs CNN
c = df[df.protocol == "cross"].pivot_table(index=["fold", "seed"], columns="method", values="acc")
for other in ["CNN", "CNN+AdaBN", "CNN+Gain", "TD+RF"]:
    a, b = c["CNN+Gain+AdaBN"], c[other]
    ok = a.notna() & b.notna()
    st = wilcoxon(a[ok], b[ok])
    print(f"CNN+Gain+AdaBN vs {other}: mean diff {100*(a[ok]-b[ok]).mean():.2f} pp, Wilcoxon p={st.pvalue:.2e}, n={ok.sum()}")

NAMES = {"TD+LDA": "TD features + LDA", "TD+RF": "TD features + RF", "CNN": "1D-CNN",
         "CNN+AdaBN": "1D-CNN + AdaBN", "CNN+Gain": "1D-CNN + gain aug.", "CNN+Rot": "1D-CNN + rotation aug.",
         "CNN+Rot+AdaBN": "1D-CNN + rotation aug. + AdaBN", "CNN+Rot+Gain": "1D-CNN + rot. + gain aug.",
         "CNN+Rot+Gain+AdaBN": "1D-CNN + rot. + gain aug. + AdaBN", "CNN+Gain+AdaBN": "\\textbf{GainBN (ours): gain aug. + AdaBN}"}

def tex(order, path, caption, label):
    sub = T[T.protocol == "cross"].set_index("method").loc[order]
    lines = ["\\begin{table}[t]\\centering\\small", f"\\caption{{{caption}}}\\label{{{label}}}",
             "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lcc}\\toprule", "Method & Accuracy (\\%) & Macro-F1 (\\%)\\\\\\midrule"]
    for m, r in sub.iterrows():
        lines.append(f"{NAMES[m]} & {r.acc_m:.2f} $\\pm$ {r.acc_s:.2f} & {r.f1_m:.2f} $\\pm$ {r.f1_s:.2f}\\\\")
    lines += ["\\bottomrule\\end{tabular}}\\end{table}"]
    (P / path).write_text("\n".join(lines))

tex(["TD+LDA", "TD+RF", "CNN", "CNN+AdaBN", "CNN+Gain", "CNN+Gain+AdaBN"], "table_main.tex",
    "Cross-subject gesture recognition on the UCI EMG gestures dataset (36 subjects, 6 gestures, subject-grouped 6-fold CV; test subjects unseen in training). Mean $\\pm$ std over 5 seeds.", "tab:main")
tex(["CNN+Gain+AdaBN", "CNN+Gain", "CNN+AdaBN", "CNN", "CNN+Rot+Gain+AdaBN", "CNN+Rot+AdaBN"], "table_ablation.tex",
    "Ablation. Removing either component of GainBN lowers accuracy; adding circular electrode-shift augmentation hurts.", "tab:ablation")

w = T[T.protocol == "within"].set_index("method")
(P / "within.tex").write_text("\n".join(f"\\newcommand{{\\within{k}}}{{{w.loc[m].acc_m:.2f}}}" for k, m in [("LDA", "TD+LDA"), ("RF", "TD+RF")]))

# Figure: overall bars + per-fold scatter, CNN vs ours (seed-averaged)
cr = df[df.protocol == "cross"]
fold = cr.groupby(["method", "fold"]).acc.mean().unstack(0)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
order = ["TD+LDA", "TD+RF", "CNN", "CNN+AdaBN", "CNN+Gain", "CNN+Gain+AdaBN"]
sub = T[T.protocol == "cross"].set_index("method").loc[order]
cols = ["#9aa0a6"] * 2 + ["#7baaf7"] * 3 + ["#1a73e8"]
ax[0].barh(range(len(order)), sub.acc_m, xerr=sub.acc_s, color=cols)
ax[0].set_yticks(range(len(order)), ["TD+LDA", "TD+RF", "CNN", "+AdaBN", "+Gain aug.", "GainBN (ours)"])
ax[0].set_xlim(sub.acc_m.min() - 5, 100); ax[0].set_xlabel("Cross-subject accuracy (%)"); ax[0].invert_yaxis()
for i, v in enumerate(sub.acc_m): ax[0].text(v + 0.3, i, f"{v:.1f}", va="center", fontsize=8)
ax[1].scatter(100 * fold["CNN"], 100 * fold["CNN+Gain+AdaBN"], color="#1a73e8")
lo = 100 * min(fold["CNN"].min(), fold["CNN+Gain+AdaBN"].min()) - 2
ax[1].plot([lo, 100], [lo, 100], "k--", lw=0.8)
ax[1].set_xlabel("1D-CNN accuracy per fold (%)"); ax[1].set_ylabel("GainBN accuracy (%)")
ax[1].set_title("Every point above the line = gain", fontsize=9)
plt.tight_layout(); plt.savefig(P / "results.pdf"); plt.savefig(P / "results.png", dpi=160)
print("wrote", P)
