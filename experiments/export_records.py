"""Export a real evidence window (S5, seed 0, run 0, steps 0-59) for on-chain anchoring/verification tests."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from fidelitrust.world import *
ev, out, rt, attack = make_world(0, SCENARIOS[5])
recs = []
r = 0
pos = np.zeros(K); neg = np.zeros(K)
for t in range(60):
    rated, rating = rt["rated"][r, t], rt["rating"][r, t]
    pos = 0.98 * pos + rated * rating; neg = 0.98 * neg + rated * (1 - rating)
    H = (pos + 1) / (pos + neg + 2)
    for k in range(K):
        recs.append(dict(id=k, t=t, s=int(round(out["S"][r, t, k] * 1e4)), h=int(round(H[k] * 1e4)),
                         pD=int(round(ev["pD"][r, t] * 1e4)), pF=int(round(ev["pF"][r, t] * 1e4)),
                         status=int(out["status"][r, t, k]), value=int(round(out["claimed"][r, t, k] * 1e4))))
json.dump(recs, open(os.path.join(os.path.dirname(__file__), "..", "results", "sample_records.json"), "w"))
print(len(recs))
