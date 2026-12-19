"""E1: data-level evidence on TEP - real faults, injected data attacks (FDI, drift, replay), calibration."""
import json, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from fidelitrust.core import *

OUT = os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(OUT, exist_ok=True)
ALPHA = 0.05
SEEDS = [0, 1, 2, 3, 4]
HARD = {3, 9, 15}   # faults widely reported as unobservable in TEP

train, normal, faults = load_tep()
calib, clean_test = normal[:400], normal[400:]
em = build_evidence_model(train, calib)

# ---- baselines fitted on the same train/calibration split
mu, sd = train.mean(0), train.std(0) + 1e-9
pca = PCA(n_components=0.95, svd_solver="full").fit((train - mu) / sd)
def pca_scores(X):
    Z = (X - mu) / sd; S = pca.transform(Z)
    t2 = (S ** 2 / pca.explained_variance_).sum(1)
    spe = ((Z - pca.inverse_transform(S)) ** 2).sum(1)
    return t2, spe
t2c, spec = pca_scores(calib)

def detectors(X, seed):
    ev = evidence(em, X)
    out = {}
    out["Ours (conformal D+F+replay)"] = (np.minimum(ev["pD"], ev["pF"]) <= ALPHA / 2) | ev["replay"]
    out["Ours w/o replay check"] = np.minimum(ev["pD"], ev["pF"]) <= ALPHA / 2
    out["Fixed 3-sigma on D,F"] = gaussian_flag(em.cal_d, ev["d"]) | gaussian_flag(em.cal_f, ev["f"])
    t2, spe = pca_scores(X)
    out["PCA T2+SPE"] = (t2 > np.quantile(t2c, 1 - ALPHA / 2)) | (spe > np.quantile(spec, 1 - ALPHA / 2))
    iso = IsolationForest(n_estimators=200, random_state=seed).fit((train - mu) / sd)
    sc_c = -iso.score_samples((calib - mu) / sd)
    out["Isolation Forest"] = -iso.score_samples((X - mu) / sd) > np.quantile(sc_c, 1 - ALPHA)
    return out

def first_run(al, start, k=3):
    run = 0
    for t in range(start, len(al)):
        run = run + 1 if al[t] else 0
        if run >= k:
            return t - k + 1 - start
    return None

res = {"faults": {}, "attacks": {}, "calibration": {}}
# ---------------- E1a real faults (deterministic detectors except IF -> seed 0)
fa = {}
for s in faults:
    k = int(s.name[-2:])
    al = detectors(s.X, 0)
    for m, a in al.items():
        r = fa.setdefault(m, {"det": [], "far": [], "delay": [], "det_all": []})
        dr = float(a[160:].mean())
        r["det_all"].append(dr)
        if k not in HARD:
            r["det"].append(dr)
            d = first_run(a, 160); r["delay"].append(d if d is not None else 800)
        r["far"].append(float(a[10:160].mean()))
for m, r in fa.items():
    res["faults"][m] = dict(FDR_mean_excl_3_9_15=np.mean(r["det"]), FDR_all=np.mean(r["det_all"]),
                           FAR_prefix=np.mean(r["far"]), delay_median=float(np.median(r["delay"])),
                           per_fault=r["det_all"])

# ---------------- E1b injected data attacks in normal operation
# Streams: clean test (560) + the 160-sample normal prefix of each fault run, one attack of each kind per stream set.
rows = {}
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    streams = [Stream("normal-test", clean_test, np.zeros(len(clean_test), int))]
    streams += [Stream(s.name + "-prefix", s.X[:160], np.zeros(160, int)) for s in faults]
    for st in streams:
        T = len(st.X)
        if T >= 400:
            plans = random_attack_plans(rng, T, 20, 52, n_per_kind=2, length=40, gap=30)
        else:
            kind = ["fdi", "drift", "replay"][int(rng.integers(0, 3))]
            a = int(rng.integers(30, 80))
            plans = [AttackPlan(kind, a, 40, list(rng.choice(52, 1 if kind == "drift" else int(rng.integers(1, 3)), replace=False)),
                                3.0 * (1.3 if kind == "drift" else 1.0), 0)]
        # replay sources: earlier anchored history (calibration data), as an attacker would record it
        for p in plans:
            if p.kind == "replay":
                p.src = int(rng.integers(0, len(calib) - p.length))
        base = Stream(st.name, st.X, st.fault)
        att = inject(Stream(st.name, np.vstack([calib, st.X]), np.zeros(len(calib) + T, int)),
                     [AttackPlan(p.kind, p.start + len(calib), p.length, p.sensors, p.magnitude, p.src) for p in plans], sd)
        Xa = att.X[len(calib):]; atk = att.attack[len(calib):]; typ = att.attack_type[len(calib):]
        al = detectors(Xa, seed)
        for m, a in al.items():
            r = rows.setdefault(m, {k: {"seg_det": [], "delay": [], "pt_rec": []} for k in ("fdi", "drift", "replay")} | {"far": []})
            r["far"].append(float(a[(atk == 0)][10:].mean()))
            for p in plans:
                seg = a[p.start:p.start + p.length]
                r[p.kind]["seg_det"].append(float(seg.any()))
                r[p.kind]["pt_rec"].append(float(seg.mean()))
                idx = np.where(seg)[0]
                r[p.kind]["delay"].append(int(idx[0]) if len(idx) else p.length)
for m, r in rows.items():
    res["attacks"][m] = {k: dict(segment_detection=np.mean(r[k]["seg_det"]), point_recall=np.mean(r[k]["pt_rec"]),
                                 mean_delay=np.mean(r[k]["delay"]), n=len(r[k]["seg_det"]))
                         for k in ("fdi", "drift", "replay")}
    res["attacks"][m]["FAR_clean"] = np.mean(r["far"])

# ---------------- E1c calibration: empirical false-alarm rate on clean normal data vs nominal alpha
ev = evidence(em, clean_test)
cal = {}
for a in (0.01, 0.05, 0.10):
    cal[str(a)] = dict(F=float((ev["pF"][10:] <= a).mean()), D=float((ev["pD"][10:] <= a).mean()),
                       combined=float((np.minimum(ev["pF"], ev["pD"])[10:] <= a / 2).mean()))
cal["fixed3sigma"] = dict(F=float(gaussian_flag(em.cal_f, ev["f"])[10:].mean()), D=float(gaussian_flag(em.cal_d, ev["d"])[10:].mean()))
# prefixes of the 21 fault runs are additional clean data
pre = [evidence(em, s.X[:160]) for s in faults]
for a in (0.01, 0.05, 0.10):
    cal[str(a)]["combined_prefixes"] = float(np.mean([(np.minimum(e["pF"], e["pD"])[10:] <= a / 2).mean() for e in pre]))
res["calibration"]["TEP"] = cal

# ---------------- SKAB robustness: static vs trailing-window calibration on the anomaly-free run
X = load_skab_free()
tw = DigitalTwin(5, 1.0).fit(X[:4700])
_, R = tw.predict(X); f = fidelity_score(R, 1)
dX = np.vstack([np.zeros((1, X.shape[1])), np.diff(X, axis=0)])
csd = CrossSensor(1.0).fit(dX[1:4700]); d = consistency_score(csd.residual(dX), 3)
csl = CrossSensor(1.0).fit(X[:4700]); dl = consistency_score(csl.residual(X), 3)
def rolling(scores, start, N=1000, delay=20):
    p = np.ones(len(scores))
    for t in range(start, len(scores)):
        p[t] = conformal_p(scores[max(0, t - delay - N):t - delay], [scores[t]])[0]
    return p
sk = {}
for name, s in (("F", f), ("D_levels", dl), ("D_differences", d)):
    ps = conformal_p(s[4700:6600], s[6600:]); pr = rolling(s, 6600)[6600:]
    sk[name] = {str(a): dict(static=float((ps <= a).mean()), trailing=float((pr <= a).mean())) for a in (0.01, 0.05, 0.10)}
res["calibration"]["SKAB_anomaly_free"] = sk

json.dump(res, open(os.path.join(OUT, "e1.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k != "faults"}, indent=1, default=lambda x: round(float(x), 3)))
for m, v in res["faults"].items():
    print(m, {k: (round(x, 3) if not isinstance(x, list) else None) for k, x in v.items()})
