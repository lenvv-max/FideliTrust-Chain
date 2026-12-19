"""E3: on-chain cost of full logging vs FideliTrust selective anchoring, using measured gas and E2 workloads."""
import json, os
D = os.path.join(os.path.dirname(__file__), "..", "results")
g = json.load(open(os.path.join(D, "e3_gas.json")))
e2 = json.load(open(os.path.join(D, "e2.json")))
W, K = 60, 12
out = {}
for scen, ev in e2["events"].items():
    records = ev["outputs"] + ev["asset_records"]
    R_T = ev["asset_records"]                  # runs x steps
    batches = R_T / W
    sel = batches * g["anchorBatch"] + ev["transitions"] * g["updateTrustState"] + ev["gate_changes"] * g["setAssetGate"] + K * 18 * g["registerService"]
    full_ev = records * g["logEvent"]; full_st = records * g["logStored"]
    out[scen] = dict(records=records, batches=batches, transitions=ev["transitions"], gate_changes=ev["gate_changes"],
                     gas_selective=sel, gas_full_event=full_ev, gas_full_stored=full_st,
                     per1k_selective=sel / records * 1000, per1k_full_event=full_ev / records * 1000, per1k_full_stored=full_st / records * 1000,
                     reduction_vs_event=1 - sel / full_ev, reduction_vs_stored=1 - sel / full_st,
                     onchain_tx_selective=batches + ev["transitions"] + ev["gate_changes"], onchain_tx_full=records)
json.dump(out, open(os.path.join(D, "e3_cost.json"), "w"), indent=1)
for s, v in out.items():
    print(f"{s:20s} rec {v['records']:.0f} tx_sel {v['onchain_tx_selective']:.0f} trans {v['transitions']:.0f} gate {v['gate_changes']:.0f} "
          f"gas/1k sel {v['per1k_selective']:.0f} ev {v['per1k_full_event']:.0f} st {v['per1k_full_stored']:.0f} red_ev {v['reduction_vs_event']:.3f} red_st {v['reduction_vs_stored']:.3f}")
