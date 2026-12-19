"""E2: trust-gated autonomy for DT services on TEP fault runs (scenarios S0-S5, baselines B0-B3, ablations)."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dataclasses import replace
from fidelitrust.core import *
from fidelitrust.services import *

OUT = os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
CAL_SEEDS = [100, 101, 102]
ALPHA = 0.05
HARD = {3, 9, 15}

from fidelitrust.world import *

def calibrate_theta(cfg, alpha=ALPHA):
    """theta = alpha-quantile of honest services' trust under clean operation (S0, calibration seeds)."""
    vals = []
    for s in CAL_SEEDS:
        ev, out, rt, attack = make_world(s, SCENARIOS[0])
        _, info = run_ours(ev, out, rt, replace(cfg, theta=0.0), return_T=True)
        Tm = info["T"][:, 50:160, :N_HONEST]          # clean normal period, after warm-up
        vals.append(Tm.ravel())
    return float(np.quantile(np.concatenate(vals), alpha))


VARIANTS = {
    "Ours (FideliTrust-Chain)": OursConfig(),
    "w/o verifier S": OursConfig(use_S=False),
    "w/o ratings H": OursConfig(use_H=False),
    "w/o rater credibility": OursConfig(credibility=False),
    "w/o asset gate (D,F)": OursConfig(use_gate=False),
    "w/o replay check": OursConfig(use_replay=False),
    "w/o trust attribution": OursConfig(attribute=False),
    "symmetric update": OursConfig(lam_down=0.9, lam_up=0.9),
    "fixed theta=0.8": OursConfig(theta=0.8),
}

t0 = time.time()
thetas = {}
for name, cfg in VARIANTS.items():
    if cfg.theta is None:
        thetas[name] = calibrate_theta(cfg)
        VARIANTS[name] = replace(cfg, theta=thetas[name])
    else:
        thetas[name] = cfg.theta
print("thetas", {k: round(v, 3) for k, v in thetas.items()}, round(time.time() - t0, 1), "s")

BASE = {"B0 no trust": run_b0, "B1 beta reputation": run_b1, "B2 admission only": run_b2,
        "B3 fixed per-action gating": run_b3}

results = {"thetas": thetas, "scenarios": {}, "events": {}, "sweep": {}}
for scen in SCENARIOS:
    acc = {}
    ev_counts = []
    for seed in SEEDS:
        ev, out, rt, attack = make_world(seed, scen)
        for name, fn in BASE.items():
            e, _ = fn(ev, out, rt)
            acc.setdefault(name, []).append(metrics(e, out, fault, attack))
        for name, cfg in VARIANTS.items():
            e, info = run_ours(ev, out, rt, cfg)
            acc.setdefault(name, []).append(metrics(e, out, fault, attack))
            if name.startswith("Ours"):
                ev_counts.append(dict(outputs=int(R * T * K), asset_records=int(R * T),
                                      transitions=info["transitions"], gate_changes=info["gate_changes"]))
    results["scenarios"][scen.name] = {
        n: {k: (float(np.mean([v[k] for v in vals])), float(np.std([v[k] for v in vals]))) for k in vals[0]}
        for n, vals in acc.items()}
    results["events"][scen.name] = {k: float(np.mean([c[k] for c in ev_counts])) for k in ev_counts[0]}
    print(scen.name, round(time.time() - t0, 1), "s")
    for n, v in results["scenarios"][scen.name].items():
        print(f"  {n:28s} UER {v['UER'][0]:.3f}  ATK {v['ATK_exec'][0]:.3f}  BEN {v['BENIGN_exec'][0]:.3f}  LHR {v['LHR'][0]:.3f}  MAL {v['MAL_exec'][0]:.3f}  DATA {v['DATA_exec'][0]:.3f}")

# operating curve on the compound scenario: vary the calibration level alpha
for a in (0.01, 0.02, 0.05, 0.1, 0.2):
    cfg = replace(OursConfig(), theta=calibrate_theta(OursConfig(), a))
    vals = []
    for seed in SEEDS:
        ev, out, rt, attack = make_world(seed, SCENARIOS[5])
        e, _ = run_ours(ev, out, rt, cfg)
        vals.append(metrics(e, out, fault, attack))
    results["sweep"][str(a)] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]} | {"theta": cfg.theta}
    print("sweep", a, results["sweep"][str(a)])

# B3 operating curve (threshold sweep) on S4 and S5 for a matched comparison
results["sweep_b3"] = {}
for si in (4, 5):
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        vals = []
        for seed in SEEDS:
            ev, out, rt, attack = make_world(seed, SCENARIOS[si])
            e, _ = run_b3(ev, out, rt, thr=thr)
            vals.append(metrics(e, out, fault, attack))
        results["sweep_b3"][f"{SCENARIOS[si].name}|{thr}"] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
for si in (4,):
    for a in (0.01, 0.02, 0.05, 0.1, 0.2):
        cfg = replace(OursConfig(), theta=calibrate_theta(OursConfig(), a))
        vals = []
        for seed in SEEDS:
            ev, out, rt, attack = make_world(seed, SCENARIOS[si])
            e, _ = run_ours(ev, out, rt, cfg)
            vals.append(metrics(e, out, fault, attack))
        results["sweep"][f"{SCENARIOS[si].name}|{a}"] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]} | {"theta": cfg.theta}
json.dump(results, open(os.path.join(OUT, "e2.json"), "w"), indent=1)
print("done", round(time.time() - t0, 1), "s")
