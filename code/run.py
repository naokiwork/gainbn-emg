"""All experiments. Usage: python run.py [--seeds 5] [--epochs 15] [--quick]

Writes one row per (protocol, method, fold, seed) to results/runs.csv.
"""
import argparse, csv, time, datetime
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from data import load

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------- classical baseline: Hudgins time-domain features ----------
def td_features(X, thr=0.01):
    mav = np.abs(X).mean(-1)
    wl = np.abs(np.diff(X, axis=-1)).sum(-1)
    d = np.diff(X, axis=-1)
    zc = ((X[..., :-1] * X[..., 1:] < 0) & (np.abs(X[..., :-1] - X[..., 1:]) > thr)).sum(-1)
    ssc = ((d[..., :-1] * d[..., 1:] < 0) & ((np.abs(d[..., :-1]) > thr) | (np.abs(d[..., 1:]) > thr))).sum(-1)
    rms = np.sqrt((X ** 2).mean(-1))
    return np.concatenate([mav, wl, zc, ssc, np.log(rms + 1e-6)], 1)


def classical(name, Xtr, ytr, Xte, seed):
    Ftr, Fte = td_features(Xtr), td_features(Xte)
    sc = StandardScaler().fit(Ftr)
    clf = LinearDiscriminantAnalysis() if name == "TD+LDA" else RandomForestClassifier(300, n_jobs=-1, random_state=seed)
    clf.fit(sc.transform(Ftr), ytr)
    return clf.predict(sc.transform(Fte))


# ---------- CNN ----------
class CNN(nn.Module):
    def __init__(self, n_cls=6):
        super().__init__()
        self.inp = nn.BatchNorm1d(8)  # input BN: lets AdaBN re-estimate per-subject channel scale
        def blk(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 7, padding=3), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
        self.f = nn.Sequential(blk(8, 32), blk(32, 64), blk(64, 64))
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(64, n_cls)

    def forward(self, x):
        h = self.f(self.inp(x)).mean(-1)
        return self.fc(self.drop(h))


def augment(x, rot, gain):
    if rot:  # electrode-shift augmentation: MYO is a ring of 8 sensors -> circular roll
        shifts = torch.randint(-1, 2, (x.shape[0],), device=x.device)
        idx = (torch.arange(8, device=x.device)[None, :] - shifts[:, None]) % 8
        x = torch.gather(x, 1, idx[:, :, None].expand_as(x))
    if gain:  # per-channel amplitude jitter (skin impedance / contact variation)
        x = x * torch.empty(x.shape[0], 8, 1, device=x.device).uniform_(0.7, 1.3)
    return x


def train_cnn(Xtr, ytr, seed, epochs, rot, gain):
    torch.manual_seed(seed); np.random.seed(seed)
    m = CNN().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, yt = torch.tensor(Xtr, device=DEV), torch.tensor(ytr, device=DEV)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt), generator=g).to(DEV)
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]
            loss = F.cross_entropy(m(augment(Xt[b], rot, gain)), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return m


@torch.no_grad()
def predict(m, X, adabn):
    import copy
    m = copy.deepcopy(m)
    Xt = torch.tensor(X, device=DEV)
    if adabn:  # AdaBN (Li et al., 2016): re-estimate BN statistics on unlabeled target data
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm1d):
                mod.reset_running_stats(); mod.momentum = None
        m.train()
        for i in range(0, len(Xt), 512):
            m.f(m.inp(Xt[i:i + 512]))
    m.eval()
    return torch.cat([m(Xt[i:i + 1024]).argmax(1) for i in range(0, len(Xt), 1024)]).cpu().numpy()


def predict_per_subject(m, X, subj, adabn):
    pred = np.empty(len(X), int)
    for s in np.unique(subj):
        k = subj == s
        pred[k] = predict(m, X[k], adabn)
    return pred


CNN_VARIANTS = {  # name: (rot, gain)
    "CNN": (False, False),
    "CNN+Rot": (True, False),
    "CNN+Gain": (False, True),
    "CNN+Rot+Gain": (True, True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    X, y, subj, sess = load()
    subjects = np.unique(subj)
    rng = np.random.RandomState(0)
    order = rng.permutation(subjects)
    folds = np.array_split(order, a.folds)
    if a.quick:
        folds, a.seeds = folds[:1], 1

    f = open(OUT / ("runs_quick.csv" if a.quick else "runs.csv"), "w", newline="")
    w = csv.writer(f)
    w.writerow(["timestamp", "protocol", "method", "fold", "seed", "acc", "macro_f1", "n_test", "seconds"])

    def log(proto, meth, fold, seed, yt, yp, t0):
        row = [datetime.datetime.now().isoformat(timespec="seconds"), proto, meth, fold, seed,
               round(accuracy_score(yt, yp), 4), round(f1_score(yt, yp, average="macro"), 4), len(yt), round(time.time() - t0, 1)]
        w.writerow(row); f.flush(); print(*row, flush=True)

    # Protocol 1: within-subject (session 1 -> session 2), reproduces the Lobov et al. setting
    for seed in range(a.seeds if not a.quick else 1):
        for meth in ["TD+LDA", "TD+RF"]:
            if meth == "TD+LDA" and seed > 0:
                continue  # deterministic
            t0 = time.time(); yp_all, yt_all = [], []
            for s in subjects:
                tr, te = (subj == s) & (sess == 0), (subj == s) & (sess == 1)
                yp_all.append(classical(meth, X[tr], y[tr], X[te], seed)); yt_all.append(y[te])
            log("within", meth, -1, seed, np.concatenate(yt_all), np.concatenate(yp_all), t0)

    # Protocol 2: cross-subject (subject-grouped k-fold; test subjects never seen)
    for fi, test_s in enumerate(folds):
        te = np.isin(subj, test_s); tr = ~te
        for seed in range(a.seeds):
            for meth in ["TD+LDA", "TD+RF"]:
                if meth == "TD+LDA" and seed > 0:
                    continue
                t0 = time.time()
                log("cross", meth, fi, seed, y[te], classical(meth, X[tr], y[tr], X[te], seed), t0)
            for name, (rot, gain) in CNN_VARIANTS.items():
                t0 = time.time()
                m = train_cnn(X[tr], y[tr], seed, a.epochs, rot, gain)
                log("cross", name, fi, seed, y[te], predict(m, X[te], False), t0)
                t0 = time.time()
                log("cross", name + "+AdaBN", fi, seed, y[te], predict_per_subject(m, X[te], subj[te], True), t0)


if __name__ == "__main__":
    main()
