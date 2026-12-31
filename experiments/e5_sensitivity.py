"""E5: one-factor-at-a-time sensitivity of FideliTrust-Chain (defaults in OursConfig / services).

Factors: lambda_down, lambda_up, w_S (w_H = 1 - w_S), alpha_g, share of colluding raters, number of insiders
(total population kept at 12 services). theta is recalibrated for every configuration (alpha = 0.05).
Reported on S5 (compound attack: ATK, UER) and S0 (clean: LHR); B1 and B3 are reported for the factors that
also change their inputs (collusion, insiders). Writes results/e5_sensitivity.json.
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dataclasses import replace

from fidelitrust import services as S
from fidelitrust.extend import fault, cached_world, calibrate_theta, run_counts, pooled, cluster_bootstrap_ci

OUT = os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(OUT, exist_ok=True)
QUICK = "--quick" in sys.argv
SEEDS = [0, 1] if QUICK else [0, 1, 2, 3, 4]
S0, S5 = S.SCENARIOS[0], S.SCENARIOS[5]
t0 = time.time()


def evaluate(cfg, scen_attack=S5, with_baselines=False):
    cfg = replace(cfg, theta=calibrate_theta(cfg))
    res = {"theta": cfg.theta}
    methods = {"Ours": lambda ev, out, rt: S.run_ours(ev, out, rt, cfg)[0]}
    if with_baselines:
        methods["B1"] = lambda ev, out, rt: S.run_b1(ev, out, rt)[0]
        methods["B3"] = lambda ev, out, rt: S.run_b3(ev, out, rt)[0]
    for mname, fn in methods.items():
        acc = {"ATK": [[], []], "UER": [[], []], "LHR": [[], []]}
        for seed in SEEDS:
            for scen, keys in ((scen_attack, ("ATK", "UER")), (S0, ("LHR",))):
                ev, out, rt, attack = cached_world(seed, scen)
                c = run_counts(fn(ev, out, rt), out, fault, attack)
                for k in keys:
                    acc[k][0].append(c[k][0]); acc[k][1].append(c[k][1])
        res[mname] = {}
        for k, (nums, dens) in acc.items():
            num, den = np.concatenate(nums), np.concatenate(dens)
            res[mname][k] = dict(rate=pooled(num, den), ci95=cluster_bootstrap_ci(num, den))
    return res


base = S.OursConfig()
SWEEPS = {
    "lam_down": [0.3, 0.5, 0.7, 0.9],
    "lam_up": [0.8, 0.9, 0.95, 0.98],
    "w_S": [0.2, 0.4, 0.6, 0.8],
    "gate_alpha": [0.001, 0.005, 0.01, 0.02, 0.05],
}
if QUICK:
    SWEEPS = {k: v[:2] + v[-1:] for k, v in SWEEPS.items()}
results = {"seeds": SEEDS, "defaults": {k: getattr(base, k) for k in SWEEPS}, "sweeps": {}}

for factor, values in SWEEPS.items():
    results["sweeps"][factor] = {}
    for v in values:
        cfg = replace(base, **({factor: v, "w_H": round(1 - v, 3)} if factor == "w_S" else {factor: v}))
        r = evaluate(cfg)
        results["sweeps"][factor][str(v)] = r
        print(f"{factor}={v}: ATK {r['Ours']['ATK']['rate']:.3f} UER {r['Ours']['UER']['rate']:.3f} "
              f"LHR {r['Ours']['LHR']['rate']:.3f}  ({time.time() - t0:.0f}s)")

# share of colluding raters (changes the ratings, so baselines are re-evaluated too)
results["sweeps"]["colluders"] = {}
for c in ([0.0, 0.3, 0.5] if QUICK else [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]):
    scen = replace(S5, name=f"S5-coll{c}", colluders=c)
    r = evaluate(base, scen_attack=scen, with_baselines=True)
    results["sweeps"]["colluders"][str(c)] = r
    print(f"colluders={c}: " + " | ".join(f"{m} ATK {r[m]['ATK']['rate']:.3f}" for m in ("Ours", "B1", "B3")))

# number of insiders out of 11 credentialed services (+1 outsider)
results["sweeps"]["insiders"] = {}
for n_mal in ([1, 3, 6] if QUICK else [1, 2, 3, 4, 5, 6]):
    S.set_population(11 - n_mal, n_mal, 1)
    r = evaluate(base, with_baselines=True)
    results["sweeps"]["insiders"][str(n_mal)] = r
    print(f"insiders={n_mal}: " + " | ".join(f"{m} ATK {r[m]['ATK']['rate']:.3f}" for m in ("Ours", "B1", "B3")))
S.set_population()

json.dump(results, open(os.path.join(OUT, "e5_sensitivity.json"), "w"), indent=1)
print("done", round(time.time() - t0, 1), "s")
