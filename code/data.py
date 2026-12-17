"""Load the UCI 'EMG data for gestures' dataset (Lobov et al., 2018) into windows.

Gestures 1-6 are used (gesture 7 was not performed by all subjects); class 0
(unmarked) is dropped. Windows of WIN rows with stride STRIDE; only windows whose
rows all share one label are kept.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "data/raw/EMG_data_for_gestures-master"
DATA = Path(__file__).resolve().parent.parent / "data"
WIN, STRIDE = 200, 50
CLASSES = [1, 2, 3, 4, 5, 6]


def build(WIN=WIN, STRIDE=STRIDE, cache=None):
    X, y, subj, sess = [], [], [], []
    for sdir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        s = int(sdir.name)
        for k, f in enumerate(sorted(sdir.glob("*.txt"))):
            df = pd.read_csv(f, sep="\t")
            sig = df[[f"channel{i}" for i in range(1, 9)]].to_numpy(np.float32) * 1e4
            lab = df["class"].to_numpy()
            for st in range(0, len(lab) - WIN, STRIDE):
                l = lab[st:st + WIN]
                if l[0] in CLASSES and (l == l[0]).all():
                    X.append(sig[st:st + WIN].T)
                    y.append(CLASSES.index(l[0]))
                    subj.append(s)
                    sess.append(k)
    X = np.stack(X)
    np.savez_compressed(cache, X=X, y=np.array(y), subj=np.array(subj), sess=np.array(sess))


def load(win=WIN, stride=STRIDE):
    # rows are ~1 kHz, so win rows ~= win ms
    cache = DATA / ("windows.npz" if (win, stride) == (WIN, STRIDE) else f"windows_{win}_{stride}.npz")
    if not cache.exists():
        build(win, stride, cache)
    d = np.load(cache)
    return d["X"], d["y"], d["subj"], d["sess"]


if __name__ == "__main__":
    X, y, s, k = load()
    print(X.shape, np.bincount(y), len(np.unique(s)))
