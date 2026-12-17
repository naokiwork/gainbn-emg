"""Fixed subject split used by TinyMyo (Fasulo et al., 2025) on UCI-EMG:
train subjects 1-24, test 31-36 (validation 25-30 unused here); subjects 11 and 30 excluded.
250 ms windows, 50 ms step. Writes results/runs_fixed.csv."""
import csv, time, datetime
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from data import load
from run import classical, train_cnn, predict_per_subject, predict, OUT

X, y, subj, _ = load(250, 50)
tr = (subj <= 24) & (subj != 11)
te = (subj >= 31)
f = open(OUT / "runs_fixed.csv", "w", newline=""); w = csv.writer(f)
w.writerow(["timestamp", "protocol", "method", "seed", "acc", "macro_f1", "n_train", "n_test", "seconds"])
def log(m, seed, yp, t0):
    r = [datetime.datetime.now().isoformat(timespec="seconds"), "fixed_1-24_vs_31-36", m, seed,
         round(accuracy_score(y[te], yp), 4), round(f1_score(y[te], yp, average="macro"), 4), int(tr.sum()), int(te.sum()), round(time.time() - t0, 1)]
    w.writerow(r); f.flush(); print(*r, flush=True)
t0 = time.time(); log("TD+LDA", 0, classical("TD+LDA", X[tr], y[tr], X[te], 0), t0)
for seed in range(5):
    for name, gain in [("CNN", False), ("CNN+Gain", True)]:
        t0 = time.time(); m = train_cnn(X[tr], y[tr], seed, 15, False, gain)
        log(name, seed, predict(m, X[te], False), t0)
        t0 = time.time(); log(name + "+AdaBN", seed, predict_per_subject(m, X[te], subj[te], True), t0)
