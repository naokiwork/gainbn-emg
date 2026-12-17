"""Leave-one-subject-out protocol matched to EMGBench / CSIN: 250 ms windows, 50 ms step, 6 gestures.
Writes results/runs_loso.csv (one row per subject x method x seed)."""
import csv, time, datetime, argparse
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from data import load
from run import classical, train_cnn, predict, OUT

ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=15)
a = ap.parse_args()
X, y, subj, _ = load(250, 50)
print(X.shape, flush=True)
f = open(OUT / "runs_loso.csv", "w", newline=""); w = csv.writer(f)
w.writerow(["timestamp", "protocol", "method", "subject", "seed", "acc", "macro_f1", "n_test", "seconds"])
def log(meth, s, seed, yt, yp, t0):
    r = [datetime.datetime.now().isoformat(timespec="seconds"), "loso", meth, s, seed, round(accuracy_score(yt, yp), 4),
         round(f1_score(yt, yp, average="macro"), 4), len(yt), round(time.time() - t0, 1)]
    w.writerow(r); f.flush(); print(*r, flush=True)
for s in np.unique(subj):
    te = subj == s; tr = ~te
    t0 = time.time(); log("TD+LDA", s, 0, y[te], classical("TD+LDA", X[tr], y[tr], X[te], 0), t0)
    for seed in range(a.seeds):
        for name, gain in [("CNN", False), ("CNN+Gain", True)]:
            t0 = time.time(); m = train_cnn(X[tr], y[tr], seed, a.epochs, False, gain)
            log(name, s, seed, y[te], predict(m, X[te], False), t0)
            t0 = time.time(); log(name + "+AdaBN", s, seed, y[te], predict(m, X[te], True), t0)
