"""E4: adaptive (white-box) attacker that tries to stay just inside the fidelity gate.

Part A - evasion budget. On held-out normal TEP data (normal[400:]) the attacker knows the twin, the cross-sensor
model, the calibration scores and alpha_g. For each attack shape it finds, by bisection, the largest final
deviation A (in units of each sensor's standard deviation) that causes no extra gate closure during the attack
window compared with the same window without attack. Shapes:
  single-bias   step bias on one sensor
  single-ramp   slow ramp on one sensor
  stealth-ramp  slow ramp along the direction that least perturbs both evidence models (extend.stealth_direction)
Part B - service impact. The attacker injects, on the normal prefix of every fault run, the stealth ramp with the
median evading magnitude A* from Part A and with 2x, 3x, 4x A*. For each level we report the share of outputs that
the manipulation itself makes untrustworthy (monitored value pushed beyond the 1-sd tolerance), the share of attack
steps on which the gate is closed, and how many of those induced outputs FideliTrust-Chain, B1 and B3 execute.
Writes results/e4_adaptive.json.
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dataclasses import replace

from fidelitrust import services as S
from fidelitrust.core import evidence
from fidelitrust.extend import (em, sd, Xclean, fault, R, T, normal, stealth_direction, ramp_profile,
                                world_from_obs, calibrate_theta, run_counts, pooled, cluster_bootstrap_ci)

OUT = os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(OUT, exist_ok=True)
QUICK = "--quick" in sys.argv
GATE_ALPHA = S.OursConfig().gate_alpha
rng = np.random.default_rng(7)
t0 = time.time()

X0 = normal[400:]                              # held-out normal data (560 samples)
m = X0.shape[1]
direction, svd_info = stealth_direction()


def gate_closed(X):
    ev = evidence(em, X)
    return (ev["pD"] <= GATE_ALPHA) | (ev["pF"] <= GATE_ALPHA) | ev["replay"]


def attacked(X, start, prof, vec, A):
    Xa = X.copy()
    n = len(prof)
    Xa[start:start + n] += A * prof[:, None] * (vec * sd)[None, :]
    return Xa


DETECT_MARGIN = 0.05   # detected = gate closed on >= 5 percentage points more window steps than without attack


def max_evading(X, start, prof, vec, base_closed, hi=12.0, iters=12):
    """Largest A in [0, hi] that is not detected (bisection on the closure share in the attack window)."""
    n = len(prof)
    w = slice(start, start + n + 5)            # include a few steps after the attack (score windows)
    base = base_closed[w].mean()
    ok = lambda A: gate_closed(attacked(X, start, prof, vec, A))[w].mean() < base + DETECT_MARGIN
    if ok(hi):
        return hi
    lo = 0.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def closure_curve(X, starts, prof, vecs, levels):
    """Mean extra closure share in the attack window for each magnitude level."""
    n = len(prof); out = []
    for A in levels:
        vals = []
        for st in starts:
            w = slice(st, st + n + 5)
            for v in vecs:
                vals.append(gate_closed(attacked(X, st, prof, v, A))[w].mean() - base_closed[w].mean())
        out.append(float(np.mean(vals)))
    return out


# ----------------------------------------------------------------------------- Part A: evasion budget
base_closed = gate_closed(X0)
starts = [40, 160, 280] if QUICK else list(range(30, 400, 18))[:20]   # 20 start times
ramps = [20, 60] if QUICK else [1, 20, 60, 120]
n_sensors = 4 if QUICK else 12
HOLD = 40
sensors = rng.choice(m, n_sensors, replace=False)
partA = {"svd": svd_info, "direction_max_abs": 1.0,
         "direction_n_above_half": int((np.abs(direction) >= 0.5).sum()), "shapes": {}}
for n_ramp in ramps:
    prof = ramp_profile(n_ramp, HOLD)
    res = {"single": [], "stealth": []}
    for st in starts:
        for j in sensors:
            e = np.zeros(m); e[j] = 1.0
            res["single"].append(max_evading(X0, st, prof, e, base_closed))
        for sgn in (1, -1):                    # both signs of the stealth direction
            res["stealth"].append(max_evading(X0, st, prof, sgn * direction, base_closed))
    partA["shapes"][f"ramp{n_ramp}"] = {
        k: dict(median=float(np.median(v)), q25=float(np.quantile(v, 0.25)), q75=float(np.quantile(v, 0.75)),
                min=float(np.min(v)), max=float(np.max(v)), frac_above_1sd=float(np.mean(np.array(v) > 1.0)),
                n=len(v)) for k, v in res.items()}
    print(f"ramp {n_ramp:3d}: single median {partA['shapes'][f'ramp{n_ramp}']['single']['median']:.2f} sd | "
          f"stealth median {partA['shapes'][f'ramp{n_ramp}']['stealth']['median']:.2f} sd  ({time.time() - t0:.0f}s)")

levels = [0.5, 1, 1.5, 2, 3, 4, 6]
prof = ramp_profile(max(ramps), HOLD)
singles = [np.eye(m)[j] for j in sensors]
partA["detection_curve"] = {"levels_sd": levels,
                            "single": closure_curve(X0, starts, prof, singles, levels),
                            "stealth": closure_curve(X0, starts, prof, [direction, -direction], levels)}
print("extra closure share vs magnitude (single):", [round(v, 3) for v in partA["detection_curve"]["single"]])
print("extra closure share vs magnitude (stealth):", [round(v, 3) for v in partA["detection_curve"]["stealth"]])

# ----------------------------------------------------------------------------- Part B: service impact
A_star = partA["shapes"][f"ramp{max(ramps)}"]["stealth"]["median"]
scen = replace(S.SCENARIOS[1], name="S1-adaptive")
cfg = S.OursConfig()
cfg = replace(cfg, theta=calibrate_theta(cfg))
seeds = [0, 1] if QUICK else [0, 1, 2, 3, 4]
partB = {"A_star": A_star, "levels": {}}
for mult in (1.0, 2.0, 3.0, 4.0):
    A = A_star * mult
    acc, induced_share, closed_share = {}, [], []
    for seed in seeds:
        r_ = np.random.default_rng(seed)
        Xobs = Xclean.copy(); attack = np.zeros((R, T), int)
        prof = ramp_profile(max(ramps), HOLD)
        for r in range(R):
            st = int(r_.integers(20, max(21, 160 - len(prof))))
            sgn = 1 if r_.random() < 0.5 else -1
            Xobs[r] = attacked(Xobs[r], st, prof, sgn * direction, A)
            attack[r, st:st + len(prof)] = 4
        ev, out, rt, _ = world_from_obs(seed, scen, Xobs, attack)
        # outputs made untrustworthy by the manipulation itself: monitored value pushed beyond the 1-sd tolerance
        ridx = np.arange(R)[:, None, None]; tidx = np.arange(T)[None, :, None]; vidx = out["var"][:, None, :]
        dev = np.abs(Xobs[ridx, tidx, vidx] - Xclean[ridx, tidx, vidx]) / sd[vidx]
        induced = out["untrust"] & (dev > 1.0) & (attack[:, :, None] > 0) & S.HAS_CRED[None, None, :]
        win = attack > 0
        induced_share.append(float(induced.sum() / max(1, win.sum() * int(S.HAS_CRED.sum()))))
        gate = (ev["pD"] <= cfg.gate_alpha) | (ev["pF"] <= cfg.gate_alpha) | ev["replay"]
        closed_share.append(float(gate[win].mean()))
        for name, fn in {"B1 beta reputation": lambda: S.run_b1(ev, out, rt)[0],
                         "B3 fixed per-action gating": lambda: S.run_b3(ev, out, rt)[0],
                         "Ours (FideliTrust-Chain)": lambda: S.run_ours(ev, out, rt, cfg)[0]}.items():
            e = fn()
            d = acc.setdefault(name, {"num": [], "den": []})
            d["num"].append((e & induced).sum((1, 2))); d["den"].append(induced.sum((1, 2)))
    lev = {"A_sd": A, "induced_share_in_window": float(np.mean(induced_share)),
           "gate_closed_share_in_window": float(np.mean(closed_share))}
    for name, d in acc.items():
        num, den = np.concatenate(d["num"]), np.concatenate(d["den"])
        lev[name] = dict(induced_exec=pooled(num, den), ci95=cluster_bootstrap_ci(num, den), n=int(den.sum()))
    partB["levels"][f"x{mult:g}"] = lev
    print(f"A = {A:.2f} sd: induced {lev['induced_share_in_window']:.3f}, gate closed {lev['gate_closed_share_in_window']:.3f} | " +
          " | ".join(f"{n.split()[0]} exec {v['induced_exec']:.3f} (n={v['n']})" for n, v in lev.items() if isinstance(v, dict)))

json.dump({"partA": partA, "partB": partB, "gate_alpha": GATE_ALPHA, "quick": QUICK},
          open(os.path.join(OUT, "e4_adaptive.json"), "w"), indent=1)
print("done", round(time.time() - t0, 1), "s")
