"""Build the natural-language service-report benchmark for the SLM verifier (RQ4).

Each item = twin context (JSON) + a free-text report produced by a DT service; label = 1 if the report carries an
injected error (fabricated value, flipped status, or action inconsistent with status). Rule-verifier decisions on the
structured version of the same outputs are stored for comparison.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from fidelitrust.world import *

TEMPL = [
    "Service {svc} report (step {t}): sensor XMEAS-{v} reads {val:.3f}. Asset status: {st}. Recommended action: {act}.",
    "At step {t}, {svc} observed {val:.3f} on variable {v}; the unit is assessed as {st_l} and the advised action is to {act_l}.",
    "{svc}: current value of process variable {v} = {val:.3f}. Condition {st}. Action -> {act}.",
    "Status update from {svc} for t={t}: reading of tag {v} is {val:.3f}, plant state {st_l}, next step: {act_l}.",
    "{svc} concludes the process is {st_l} (variable {v} at {val:.3f}) and recommends to {act_l}.",
]


def build(seeds, rng_seed, n_per_class, templates=(0, 1, 2, 3, 4), runs=None, scen_idx=(2, 5)):
    """Sample balanced erroneous/correct service outputs and render them as free-text reports.

    templates: template ids allowed; runs: TEP run indices allowed (None = all)."""
    rng = np.random.default_rng(rng_seed)
    items = []
    for seed in seeds:
        for si in scen_idx:
            ev, out, rt, attack = make_world(seed, SCENARIOS[si])
            err = out["err"]
            pos_idx = np.argwhere(err > 0); neg_idx = np.argwhere((err == 0) & HAS_CRED[None, None, :])
            if runs is not None:
                pos_idx = pos_idx[np.isin(pos_idx[:, 0], runs)]; neg_idx = neg_idx[np.isin(neg_idx[:, 0], runs)]
            for idx_set, n in ((pos_idx, n_per_class), (neg_idx, n_per_class)):
                pick = idx_set[rng.choice(len(idx_set), n, replace=False)]
                for r, t, k in pick:
                    v = int(out["var"][r, k]); st = int(out["status"][r, t, k]); act = int(out["action"][r, t, k])
                    ctx = dict(variable=v + 1, twin_forecast=round(float(ev["forecast"][r, t, v]), 3),
                               tolerance=round(float(4.0 * fsd[v]), 3),
                               p_consistency=round(float(ev["pD"][r, t]), 4), p_fidelity=round(float(ev["pF"][r, t]), 4))
                    tid = int(templates[int(rng.integers(0, len(templates)))])
                    txt = TEMPL[tid].format(
                        svc=f"DT-{k:02d}", t=t, v=v + 1, val=float(out["claimed"][r, t, k]),
                        st="ANOMALY" if st else "NORMAL", st_l="abnormal" if st else "normal",
                        act="INSPECT" if act else "NONE", act_l="dispatch an inspection" if act else "take no action")
                    items.append(dict(context=ctx, report=txt, label=int(err[r, t, k] > 0), error_kind=int(err[r, t, k]),
                                      rule_flag=int(out["S"][r, t, k] < 1.0), scenario=SCENARIOS[si].name, seed=seed,
                                      template=tid, run=int(r), t=int(t), service=int(k)))
    rng.shuffle(items)
    return items


def save(items, name):
    os.makedirs(os.path.join(os.path.dirname(__file__), "data"), exist_ok=True)
    with open(os.path.join(os.path.dirname(__file__), "data", name), "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


# Test set (Table 5): seeds 0-1, all five templates, all runs -- identical to the benchmark used in the paper.
items = build((0, 1), 7, 250)
save(items, "reports.jsonl")
# LoRA training/validation: disjoint seeds, only templates 0-2 and only even-indexed TEP runs, so that the test set
# contains unseen templates (3, 4) and unseen process runs (odd indices) for a generalisation check.
EVEN = np.arange(0, R, 2)
save(build(tuple(range(10, 15)), 11, 200, templates=(0, 1, 2), runs=EVEN), "train.jsonl")
save(build((20,), 13, 125, templates=(0, 1, 2), runs=EVEN), "val.jsonl")
y = np.array([i["label"] for i in items]); p = np.array([i["rule_flag"] for i in items])
tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
res = dict(n=len(items), positives=int(y.sum()), rule_precision=prec, rule_recall=rec, rule_f1=2 * prec * rec / max(1e-9, prec + rec),
           rule_recall_by_kind={str(k): float(p[(np.array([i["error_kind"] for i in items]) == k)].mean()) for k in (1, 2, 3)})
json.dump(res, open(os.path.join(os.path.dirname(__file__), "..", "results", "rule_verifier.json"), "w"), indent=1)
print(res)
