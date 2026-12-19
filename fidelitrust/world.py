"""Shared experimental world for E2/E3: TEP runs, attack injection, evidence, service outputs, ratings."""
import numpy as np
from .core import *
from .services import *

HARD = {3, 9, 15}
train, normal, faults = load_tep()
calib = normal[:400]
em = build_evidence_model(train, calib)
sd = train.std(0) + 1e-9
fsd = em.twin.rsd * em.twin.sd
runs = [s for s in faults if int(s.name[-2:]) not in HARD]
R, T = len(runs), len(runs[0].X)
Xclean = np.stack([s.X for s in runs]); fault = np.stack([s.fault for s in runs])


def make_world(seed, scen):
    rng = np.random.default_rng(seed)
    Xobs = Xclean.copy(); attack = np.zeros((R, T), int)
    if scen.data_attacks:
        for r in range(R):
            kind = ["fdi", "drift"][int(rng.integers(0, 2))]
            a = int(rng.integers(40, 100)); L = 40
            js = rng.choice(52, 1 if kind == "drift" else int(rng.integers(1, 3)), replace=False)
            for j in js:
                Xobs[r, a:a + L, j] += (3.0 if kind == "fdi" else np.linspace(0, 3.9, L)) * sd[j]
            attack[r, a:a + L] = 1 if kind == "fdi" else 2
            # replay of recorded normal data at fault onset, to mask the fault (Stuxnet-style)
            src = int(rng.integers(0, len(calib) - 40))
            Xobs[r, 160:200] = calib[src:src + 40]
            attack[r, 160:200] = 3
    evs = [evidence(em, Xobs[r]) for r in range(R)]
    ev = {k: np.stack([e[k] for e in evs]) for k in ("pF", "pD", "replay", "forecast", "f", "d")}
    ev["Xobs"] = Xobs
    ev["flag3s"] = np.stack([gaussian_flag(em.cal_d, e["d"]) | gaussian_flag(em.cal_f, e["f"]) for e in evs])
    out = generate_outputs(rng, ev, Xclean, fault, sd, fsd, scen)
    rt = generate_ratings(rng, out, scen)
    return ev, out, rt, attack


