"""E7: scalability in the number of services K (simulation part; Fabric throughput is measured by fabric/).

The population keeps the 8:3:1 ratio of honest services, insiders and outsiders, K in {12, 48, 96, 192, 480}.
For each K: trust-oracle CPU time per service-step, autonomy transitions and gate changes, on-chain transactions
and gas per 1,000 records with the gas measured in E3 (results/e3_gas.json), Merkle proof depth, and the
security metrics on S5 (ATK, UER) and S0 (LHR). Writes results/e7_scale.json.
"""
import json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dataclasses import replace

from fidelitrust import services as S
from fidelitrust import extend
from fidelitrust.extend import fault, R, T, cached_world, calibrate_theta, run_counts, pooled, cluster_bootstrap_ci

D = os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(D, exist_ok=True)
QUICK = "--quick" in sys.argv
g = json.load(open(os.path.join(D, "e3_gas.json")))
W = 60                                          # anchoring window (steps)
KS = [12, 48, 96] if QUICK else [12, 48, 96, 192, 480]
SEEDS = [0] if QUICK else [0, 1, 2]
S0, S5 = S.SCENARIOS[0], S.SCENARIOS[5]
t_start = time.time()
res = {"W": W, "seeds": SEEDS, "K": {}}
for K in KS:
    extend._CACHE.clear()                       # worlds of the previous K are no longer needed
    f = K // 12
    S.set_population(8 * f, 3 * f, f)
    cfg = replace(S.OursConfig(), theta=calibrate_theta(S.OursConfig()))
    acc = {"ATK": [[], []], "UER": [[], []], "LHR": [[], []]}
    cpu, trans, gates = [], [], []
    for seed in SEEDS:
        for scen, keys in ((S5, ("ATK", "UER")), (S0, ("LHR",))):
            ev, out, rt, attack = cached_world(seed, scen)
            t0 = time.perf_counter()
            e, info = S.run_ours(ev, out, rt, cfg)
            dt = time.perf_counter() - t0
            if scen is S5:
                cpu.append(dt / (R * T * K)); trans.append(info["transitions"]); gates.append(info["gate_changes"])
            c = run_counts(e, out, fault, attack)
            for k in keys:
                acc[k][0].append(c[k][0]); acc[k][1].append(c[k][1])
    records = R * T * (K + 1)
    batches = R * T / W
    tr, gc = float(np.mean(trans)), float(np.mean(gates))
    gas_sel = batches * g["anchorBatch"] + tr * g["updateTrustState"] + gc * g["setAssetGate"] + K * R * g["registerService"]
    row = dict(
        records=records, leaves_per_batch=W * (K + 1), proof_depth=math.ceil(math.log2(W * (K + 1))),
        theta=cfg.theta, cpu_us_per_service_step=1e6 * float(np.mean(cpu)),
        cpu_ms_per_step_all_services=1e3 * float(np.mean(cpu)) * K,
        transitions=tr, gate_changes=gc, onchain_tx=batches + tr + gc,
        onchain_tx_per_1k_records=(batches + tr + gc) / records * 1000,
        gas_per_1k_selective=gas_sel / records * 1000, gas_per_1k_full_event=g["logEvent"] * 1000,
        reduction_vs_event=1 - gas_sel / (records * g["logEvent"]),
    )
    for k, (nums, dens) in acc.items():
        num, den = np.concatenate(nums), np.concatenate(dens)
        row[k] = dict(rate=pooled(num, den), ci95=cluster_bootstrap_ci(num, den))
    res["K"][str(K)] = row
    print(f"K={K:4d}: cpu {row['cpu_us_per_service_step']:.2f} us/service-step ({row['cpu_ms_per_step_all_services']:.3f} ms/step), "
          f"tx/1k {row['onchain_tx_per_1k_records']:.2f}, gas/1k {row['gas_per_1k_selective']:.0f}, red {row['reduction_vs_event']:.4f}, "
          f"depth {row['proof_depth']}, ATK {row['ATK']['rate']:.4f} UER {row['UER']['rate']:.4f} LHR {row['LHR']['rate']:.3f}"
          f"  ({time.time() - t_start:.0f}s)")
S.set_population()
json.dump(res, open(os.path.join(D, "e7_scale.json"), "w"), indent=1)
print("done", round(time.time() - t_start, 1), "s")
