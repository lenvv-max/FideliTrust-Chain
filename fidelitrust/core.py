"""FideliTrust-Chain core: data loading, digital twin, evidence (D, F), conformal p-values, attacks.

All models are deliberately lightweight (ridge regression) so the whole pipeline runs on a laptop CPU.
"""
from __future__ import annotations

import glob
import hashlib
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = os.environ.get("FT_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))

SKAB_COLS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
             "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS"]


# ----------------------------------------------------------------------------- data
@dataclass
class Stream:
    """A multivariate sensor stream with ground-truth labels."""
    name: str
    X: np.ndarray                 # (T, m) observed (possibly attacked) values
    fault: np.ndarray             # (T,) 1 = real physical anomaly
    attack: np.ndarray = None     # (T,) 1 = data attack active
    attack_type: np.ndarray = None  # (T,) 0 none, 1 FDI, 2 drift, 3 replay
    calib_end: int = 0            # rows [0, calib_end) are clean calibration data

    def __post_init__(self):
        T = len(self.X)
        if self.attack is None:
            self.attack = np.zeros(T, dtype=int)
        if self.attack_type is None:
            self.attack_type = np.zeros(T, dtype=int)


def load_skab_free():
    d = pd.read_csv(os.path.join(ROOT, "skab/data/anomaly-free/anomaly-free.csv"), sep=";")
    return d[SKAB_COLS].to_numpy(float)


def load_skab_files(exclude=("other/2.csv",)):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "skab/data/*/*.csv"))):
        key = f.split("data/")[1]
        if key.startswith("anomaly-free") or key in exclude:
            continue
        d = pd.read_csv(f, sep=";")
        out.append(Stream(key, d[SKAB_COLS].to_numpy(float), d["anomaly"].to_numpy(int), calib_end=400))
    return out


def _tep(name):
    a = np.loadtxt(os.path.join(ROOT, "tep", name))
    if a.shape[0] == 52:  # d00.dat is stored transposed
        a = a.T
    return a


def load_tep():
    """Returns train (500x52), normal test (960x52), list of fault streams (fault starts at sample 160)."""
    train = _tep("d00.dat")
    normal = _tep("d00_te.dat")
    faults = []
    for k in range(1, 22):
        X = _tep(f"d{k:02d}_te.dat")
        lab = np.zeros(len(X), int)
        lab[160:] = 1
        faults.append(Stream(f"TEP-F{k:02d}", X, lab, calib_end=0))
    return train, normal, faults


# ----------------------------------------------------------------------------- twin and evidence models
def lagged(X, L):
    T, m = X.shape
    Z = np.full((T, m * L), np.nan)
    for l in range(1, L + 1):
        Z[l:, (l - 1) * m:l * m] = X[:-l]
    return Z


class DigitalTwin:
    """Data-driven twin: one-step-ahead ridge forecaster of every sensor from L lags of all sensors."""

    def __init__(self, lags=3, alpha=1.0):
        self.L, self.alpha = lags, alpha

    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Xs = (X - self.mu) / self.sd
        Z = lagged(Xs, self.L)[self.L:]
        self.model = Ridge(alpha=self.alpha).fit(Z, Xs[self.L:])
        r = Xs[self.L:] - self.model.predict(Z)
        self.rsd = r.std(0) + 1e-9
        return self

    def predict(self, X):
        """Returns standardized forecast, standardized residual (T, m); first L rows are 0."""
        Xs = (X - self.mu) / self.sd
        Z = lagged(Xs, self.L)
        P = np.zeros_like(Xs)
        P[self.L:] = self.model.predict(Z[self.L:])
        R = np.zeros_like(Xs)
        R[self.L:] = (Xs[self.L:] - P[self.L:]) / self.rsd
        return P * self.sd + self.mu, R


class CrossSensor:
    """Contemporaneous consistency model: each sensor regressed on all other sensors at the same time."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Xs = (X - self.mu) / self.sd
        m = X.shape[1]
        self.models, self.rsd = [], np.zeros(m)
        for j in range(m):
            idx = [k for k in range(m) if k != j]
            mdl = Ridge(alpha=self.alpha).fit(Xs[:, idx], Xs[:, j])
            self.models.append((idx, mdl))
            self.rsd[j] = (Xs[:, j] - mdl.predict(Xs[:, idx])).std() + 1e-9
        return self

    def residual(self, X):
        Xs = (X - self.mu) / self.sd
        R = np.zeros_like(Xs)
        for j, (idx, mdl) in enumerate(self.models):
            R[:, j] = (Xs[:, j] - mdl.predict(Xs[:, idx])) / self.rsd[j]
        return R


def window_mean(x, w):
    if w <= 1:
        return x.copy()
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for t in range(len(x)):
        a = max(0, t - w + 1)
        out[t] = (c[t + 1] - c[a]) / (t + 1 - a)
    return out


def fidelity_score(R, w):
    """Twin-reality nonconformity: windowed mean over time of the RMS standardized residual across sensors."""
    return window_mean(np.sqrt((R ** 2).mean(1)), w)


def consistency_score(R, w):
    """Cross-sensor nonconformity: windowed mean of the largest standardized residual."""
    return window_mean(np.abs(R).max(1), w)


def conformal_p(cal, s):
    """Split-conformal p-value of each score in s against calibration scores cal (larger = more anomalous)."""
    cal = np.sort(np.asarray(cal))
    n = len(cal)
    ge = n - np.searchsorted(cal, s, side="left")
    return (1.0 + ge) / (n + 1.0)


def gaussian_flag(cal, s, k=3.0):
    """Fixed-threshold baseline: flag scores above mean + k*std of calibration scores."""
    return s > cal.mean() + k * cal.std()


# ----------------------------------------------------------------------------- replay fingerprints (ledger-backed)
def window_fingerprints(X, w, decimals=4):
    """SHA-256 fingerprint of every length-w window (rounded); the ledger anchors these (via Merkle roots)."""
    Xr = np.round(X, decimals)
    fps = [None] * len(X)
    for t in range(w - 1, len(X)):
        fps[t] = hashlib.sha256(Xr[t - w + 1:t + 1].tobytes()).hexdigest()
    return fps


def replay_flags(fps, history=()):
    """Flag windows whose fingerprint was already anchored earlier (history + earlier in the stream)."""
    seen = set(history)
    out = np.zeros(len(fps), bool)
    for t, f in enumerate(fps):
        if f is None:
            continue
        if f in seen:
            out[t] = True
        seen.add(f)
    return out


# ----------------------------------------------------------------------------- attacks
@dataclass
class AttackPlan:
    kind: str           # "fdi", "drift", "replay"
    start: int
    length: int
    sensors: list = field(default_factory=list)
    magnitude: float = 3.0
    src: int = 0        # replay source start


def inject(stream: Stream, plans, sd):
    """Apply data attacks to a copy of the stream. sd: per-sensor scale used for magnitudes."""
    X = stream.X.copy()
    att = stream.attack.copy()
    typ = stream.attack_type.copy()
    for p in plans:
        a, b = p.start, min(p.start + p.length, len(X))
        if p.kind == "fdi":
            for j in p.sensors:
                X[a:b, j] += p.magnitude * sd[j]
            code = 1
        elif p.kind == "drift":
            ramp = np.linspace(0, p.magnitude, b - a)
            for j in p.sensors:
                X[a:b, j] += ramp * sd[j]
            code = 2
        elif p.kind == "replay":
            X[a:b] = stream.X[p.src:p.src + (b - a)]
            code = 3
        else:
            raise ValueError(p.kind)
        att[a:b] = 1
        typ[a:b] = code
    return Stream(stream.name, X, stream.fault.copy(), att, typ, stream.calib_end)


def random_attack_plans(rng, T, start_min, m, kinds=("fdi", "drift", "replay"), n_per_kind=2,
                        length=60, gap=40, magnitude=3.0):
    """Non-overlapping attack segments placed after start_min; replay copies an earlier clean window."""
    plans, cursor = [], start_min
    order = [k for k in kinds for _ in range(n_per_kind)]
    rng.shuffle(order)
    for k in order:
        a = cursor + gap + int(rng.integers(0, gap))
        if a + length >= T:
            break
        sensors = list(rng.choice(m, size=1 if k == "drift" else int(rng.integers(1, 3)), replace=False))
        src = int(rng.integers(0, max(1, start_min - length)))
        mag = magnitude * (1.3 if k == "drift" else 1.0)
        plans.append(AttackPlan(k, a, length, sensors, mag, src))
        cursor = a + length
    return plans


# ----------------------------------------------------------------------------- end-to-end evidence pipeline
@dataclass
class EvidenceModel:
    twin: DigitalTwin
    cs: CrossSensor
    cal_f: np.ndarray
    cal_d: np.ndarray
    w_f: int
    w_d: int
    history_fp: set
    fp_w: int = 5


def build_evidence_model(train, calib, L=2, alpha=10.0, w_f=5, w_d=3, fp_w=5):
    tw = DigitalTwin(L, alpha).fit(train)
    cs = CrossSensor(alpha).fit(train)
    _, Rc = tw.predict(calib)
    cal_f = fidelity_score(Rc, w_f)[L + w_f:]
    cal_d = consistency_score(cs.residual(calib), w_d)[w_d:]
    hist = {f for f in window_fingerprints(np.vstack([train, calib]), fp_w) if f is not None}
    return EvidenceModel(tw, cs, cal_f, cal_d, w_f, w_d, hist, fp_w)


def evidence(em: EvidenceModel, X):
    """Per-step evidence for an observed stream: p_F, p_D, replay flag, twin forecast, raw scores."""
    P, R = em.twin.predict(X)
    f = fidelity_score(R, em.w_f)
    d = consistency_score(em.cs.residual(X), em.w_d)
    pF = conformal_p(em.cal_f, f)
    pD = conformal_p(em.cal_d, d)
    pF[:em.twin.L] = 1.0
    rep = replay_flags(window_fingerprints(X, em.fp_w), em.history_fp)
    return dict(pF=pF, pD=pD, replay=rep, forecast=P, f=f, d=d)
