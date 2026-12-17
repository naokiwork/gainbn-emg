"""results/runs_fixed.csv -> paper/table_fixed.tex and paper/fixed.tex (macros)."""
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parent.parent
d = pd.read_csv(R / "results/runs_fixed.csv")
g = d.groupby("method")[["acc", "macro_f1"]].agg(["mean", "std"]).mul(100)
N = {"TD+LDA": "TD features + LDA", "CNN": "1D-CNN", "CNN+Gain": "1D-CNN + gain aug.", "CNN+AdaBN": "1D-CNN + AdaBN",
     "CNN+Gain+AdaBN": "\\textbf{GainBN (ours)}"}
def cell(m, k):
    mu, sd = g.loc[m, (k, "mean")], g.loc[m, (k, "std")]
    return f"{mu:.2f}" if pd.isna(sd) else f"{mu:.2f} $\\pm$ {sd:.2f}"
L = ["\\begin{table}[t]\\centering\\small",
     "\\caption{Fixed subject split of~\\cite{fasulo2026tinymyo}: train on subjects 1--24, test on 31--36 (subjects 11 and 30 excluded). "
     "Our rows: 250\\,ms windows, mean $\\pm$ std over 5 seeds (LDA is deterministic). The TinyMyo row is copied from~\\cite{fasulo2026tinymyo} and uses 5\\,s windows "
     "and self-supervised pre-training on external EMG data.}\\label{tab:fixed}",
     "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lccc}\\toprule", "Method & Window & Acc. (\\%) & Macro-F1 (\\%)\\\\\\midrule",
     "TinyMyo (TinyissimoMyo)~\\cite{fasulo2026tinymyo} & 5\\,s & 97.1 $\\pm$ 0.27 & 97.08 $\\pm$ 0.28\\\\\\midrule"]
for m in ["TD+LDA", "CNN", "CNN+Gain", "CNN+AdaBN", "CNN+Gain+AdaBN"]:
    L.append(f"{N[m]} & 250\\,ms & {cell(m, 'acc')} & {cell(m, 'macro_f1')}\\\\")
L += ["\\bottomrule\\end{tabular}}\\end{table}"]
(R / "paper/table_fixed.tex").write_text("\n".join(L))
(R / "paper/fixed.tex").write_text(
    f"\\newcommand{{\\fixedOurs}}{{{g.loc['CNN+Gain+AdaBN', ('acc', 'mean')]:.2f}}}\n"
    f"\\newcommand{{\\fixedCNN}}{{{g.loc['CNN', ('acc', 'mean')]:.2f}}}\n")
print(g.round(2))
