"""E8: data-level evidence on a second benchmark with real attacks - BATADAL (C-Town water network, hourly SCADA).

Data (from batadal.net, put in data/batadal/): BATADAL_dataset03.csv (1 year, no attacks), BATADAL_dataset04.csv
(attacks 1-7) and BATADAL_test_dataset.csv (attacks 8-14). Attack windows are those published in
Taormina et al., J. Water Resour. Plann. Manage. 144(8), 2018 (the files label only part of them).
dataset03 is stored with more decimals than the attack files, so it is rounded to their 2-decimal precision
(otherwise near-exact relations such as F_PU1 = F_PU2 break on rounding alone). The evidence models are fitted on the first 75% of dataset03 and calibrated on the remaining 25%; nothing from
the attack files is used for fitting or calibration. Detectors and alpha are those of E1.
Metrics per evaluation file: point TPR/FPR/F1, attacks detected (>= 2 consecutive alarms inside the window),
time to detection (hours), and the BATADAL score S = 0.5 S_TTD + 0.5 S_CLF, with S_TTD = 1 - mean(TTD/duration)
and S_CLF = (TPR + TNR) / 2. Writes results/e8_batadal.json.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from fidelitrust.core import ROOT, build_evidence_model, evidence, gaussian_flag

OUT = os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(ROOT, "batadal")
ALPHA = 0.05
SEEDS = [0, 1, 2, 3, 4]                         # Isolation Forest only (other detectors are deterministic)

# (start, end) inclusive, dd/mm/yy HH, as published by Taormina et al. (2018)
ATTACKS = {
    "BATADAL_dataset04.csv": [("13/09/16 23", "16/09/16 00", 50), ("26/09/16 11", "27/09/16 10", 24),
                              ("09/10/16 09", "11/10/16 20", 60), ("29/10/16 19", "02/11/16 16", 94),
                              ("26/11/16 17", "29/11/16 04", 60), ("06/12/16 07", "10/12/16 04", 94),
                              ("14/12/16 15", "19/12/16 04", 110)],
    "BATADAL_test_dataset.csv": [("16/01/17 09", "19/01/17 06", 70), ("30/01/17 08", "02/02/17 00", 65),
                                 ("09/02/17 03", "10/02/17 09", 31), ("12/02/17 01", "13/02/17 07", 31),
                                 ("24/02/17 05", "28/02/17 08", 100), ("10/03/17 14", "13/03/17 21", 80),
                                 ("25/03/17 20", "27/03/17 01", 30)],
}


def load(name):
    d = pd.read_csv(os.path.join(DATA, name), skipinitialspace=True)
    d.columns = [c.strip() for c in d.columns]
    t = pd.to_datetime(d["DATETIME"].str.strip(), format="%d/%m/%y %H")
    return d, t


normal_df, _ = load("BATADAL_dataset03.csv")
cols = [c for c in normal_df.columns if c not in ("DATETIME", "ATT_FLAG")]
X_all = normal_df[cols].to_numpy(float).round(2)  # same 2-decimal precision as the attack files
keep = X_all.std(0) > 1e-6                        # drop signals that never change in normal operation
cols = [c for c, k in zip(cols, keep) if k]
X_all = X_all[:, keep]
n_tr = int(0.75 * len(X_all))
train, calib = X_all[:n_tr], X_all[n_tr:]
em = build_evidence_model(train, calib)
mu, sd = train.mean(0), train.std(0) + 1e-9
pca = PCA(n_components=0.95, svd_solver="full").fit((train - mu) / sd)


def pca_scores(X):
    Z = (X - mu) / sd; S = pca.transform(Z)
    return (S ** 2 / pca.explained_variance_).sum(1), ((Z - pca.inverse_transform(S)) ** 2).sum(1)


t2c, spec = pca_scores(calib)


def detectors(X, seed):
    ev = evidence(em, X)
    out = {"Ours (conformal D+F+replay)": (np.minimum(ev["pD"], ev["pF"]) <= ALPHA / 2) | ev["replay"],
           "Ours w/o replay check": np.minimum(ev["pD"], ev["pF"]) <= ALPHA / 2,
           "Fixed 3-sigma on D,F": gaussian_flag(em.cal_d, ev["d"]) | gaussian_flag(em.cal_f, ev["f"])}
    t2, spe = pca_scores(X)
    out["PCA T2+SPE"] = (t2 > np.quantile(t2c, 1 - ALPHA / 2)) | (spe > np.quantile(spec, 1 - ALPHA / 2))
    iso = IsolationForest(n_estimators=200, random_state=seed).fit((train - mu) / sd)
    sc_c = -iso.score_samples((calib - mu) / sd)
    out["Isolation Forest"] = -iso.score_samples((X - mu) / sd) > np.quantile(sc_c, 1 - ALPHA)
    return out, ev


def first_alarm(al, s, e, k=2):
    run = 0
    for t in range(s, e + 1):
        run = run + 1 if al[t] else 0
        if run >= k:
            return t - k + 1 - s
    return None


res = {"signals": cols, "n_train": n_tr, "n_calib": len(calib), "alpha": ALPHA, "files": {}}
# false-alarm check on the held-out calibration part itself is trivially ~alpha; report the gate's raw rate
for fname, attacks in ATTACKS.items():
    df, t = load(fname)
    X = df[cols].to_numpy(float)
    lab = np.zeros(len(X), bool); wins = []
    for s_, e_, dur in attacks:
        s = int(np.where(t == pd.to_datetime(s_, format="%d/%m/%y %H"))[0][0])
        e = int(np.where(t == pd.to_datetime(e_, format="%d/%m/%y %H"))[0][0])
        assert e - s + 1 == dur, (fname, s_, e_, e - s + 1, dur)
        lab[s:e + 1] = True; wins.append((s, e))
    if "ATT_FLAG" in df:                          # every labelled row must lie inside a published window
        assert not ((df["ATT_FLAG"].to_numpy() == 1) & ~lab).any()
    per = {}
    for seed in SEEDS:
        al, ev = detectors(X, seed)
        for m, a in al.items():
            if m != "Isolation Forest" and seed > 0:
                continue
            tp, fp = (a & lab).sum(), (a & ~lab).sum()
            tpr, fpr = tp / lab.sum(), fp / (~lab).sum()
            prec = tp / max(1, tp + fp)
            ttd = [first_alarm(a, s, e) for s, e in wins]
            ratio = [(d if d is not None else e - s + 1) / (e - s + 1) for d, (s, e) in zip(ttd, wins)]
            s_ttd, s_clf = 1 - float(np.mean(ratio)), (tpr + 1 - fpr) / 2
            r = dict(TPR=float(tpr), FPR=float(fpr), F1=float(2 * prec * tpr / max(1e-12, prec + tpr)),
                     detected=int(sum(d is not None for d in ttd)), n_attacks=len(wins),
                     TTD_h=[d for d in ttd], S_TTD=s_ttd, S_CLF=float(s_clf), S=0.5 * s_ttd + 0.5 * float(s_clf),
                     per_attack_recall=[float(a[s:e + 1].mean()) for s, e in wins])
            per.setdefault(m, []).append(r)
    summ = {}
    for m, rs in per.items():
        summ[m] = {k: (float(np.mean([r[k] for r in rs])) if isinstance(rs[0][k], (int, float)) else rs[0][k])
                   for k in rs[0]}
    res["files"][fname] = {"attack_hours": int(lab.sum()), "hours": len(X), "detectors": summ}
    print(f"== {fname}: {len(X)} h, {lab.sum()} attack h, {len(wins)} attacks")
    for m, v in summ.items():
        print(f"  {m:28s} TPR {v['TPR']:.3f} FPR {v['FPR']:.3f} F1 {v['F1']:.3f} det {v['detected']:.1f}/{v['n_attacks']} "
              f"S_TTD {v['S_TTD']:.3f} S_CLF {v['S_CLF']:.3f} S {v['S']:.3f}  TTD {v['TTD_h']}")
json.dump(res, open(os.path.join(OUT, "e8_batadal.json"), "w"), indent=1)
