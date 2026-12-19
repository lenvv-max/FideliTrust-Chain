"""Summarise the Fabric benchmark for the paper and project the S5 workload (full logging vs selective anchoring)."""
import json, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
b = json.load(open(os.path.join(D, "fabric_bench.json")))
e3 = json.load(open(os.path.join(D, "e3_cost.json")))["S5-compound"]
rounds = b["rounds"]
def pick(op, mode):
    rs = [r for r in rounds if r["op"] == op]
    return max(rs, key=lambda r: r["concurrency"]) if mode == "bulk" else min(rs, key=lambda r: r["concurrency"])
summary = {"peer_image": b.get("peer_image"), "audit": b.get("audit"), "ops": {}}
for op in ("register", "update", "anchor", "gate", "log", "verify", "canexec"):
    if not any(r["op"] == op for r in rounds):
        continue
    bulk, single = pick(op, "bulk"), pick(op, "single")
    summary["ops"][op] = dict(tps_bulk=bulk["tps"], conc_bulk=bulk["concurrency"], mean_ms_bulk=bulk["mean_ms"], p95_ms_bulk=bulk["p95_ms"],
                              mean_ms_single=single["mean_ms"], p95_ms_single=single["p95_ms"],
                              kib_per_tx=(bulk["ledger_bytes_per_tx"] / 1024) if bulk.get("ledger_bytes_per_tx") else None,
                              errors=sum(sum(r["errors"].values()) for r in rounds if r["op"] == op))
o = summary["ops"]
sel = {"anchor": e3["batches"], "update": e3["transitions"], "gate": e3["gate_changes"]}
full = {"log": e3["records"]}
def proj(work):
    secs = sum(n / o[op]["tps_bulk"] for op, n in work.items())
    kib = sum(n * (o[op]["kib_per_tx"] or 0) for op, n in work.items())
    return dict(transactions=sum(work.values()), commit_time_s=secs, ledger_mib=kib / 1024)
summary["projection_S5_one_seed"] = dict(selective=proj(sel), full_logging=proj(full))
json.dump(summary, open(os.path.join(D, "fabric_summary.json"), "w"), indent=1)
for op, v in o.items():
    print(f"{op:9s} TPS {v['tps_bulk']:8.1f} (conc {v['conc_bulk']})  mean {v['mean_ms_bulk']:7.0f} ms  p95 {v['p95_ms_bulk']:7.0f} ms  "
          f"single mean {v['mean_ms_single']:6.0f} ms  {'' if v['kib_per_tx'] is None else format(v['kib_per_tx'], '.2f') + ' KiB/tx'}  errors {v['errors']}")
print(json.dumps(summary["projection_S5_one_seed"], indent=1))
