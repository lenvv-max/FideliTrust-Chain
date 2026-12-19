"""Paper figures: operating curves (UER vs LHR) and a trust trajectory under an on-off attack."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import replace
from fidelitrust.world import *

D = os.path.join(os.path.dirname(__file__), "..", "results"); F = os.path.join(os.path.dirname(__file__), "..", "figures")
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK})
e2 = json.load(open(os.path.join(D, "e2.json")))

# ---------- Fig. 3 operating curves
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=False)
for ax, scen in zip(axes, ("S4-collusion", "S5-compound")):
    ours = [e2["sweep"][f"{scen}|{a}"] if f"{scen}|{a}" in e2["sweep"] else e2["sweep"][str(a)] for a in (0.01, 0.02, 0.05, 0.1, 0.2)] \
        if scen == "S4-collusion" else [e2["sweep"][str(a)] for a in (0.01, 0.02, 0.05, 0.1, 0.2)]
    b3 = [e2["sweep_b3"][f"{scen}|{t}"] for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)]
    ax.plot([o["LHR"] for o in ours], [o["UER"] for o in ours], "-o", color=BLUE, lw=2, ms=4, zorder=3)
    ax.plot([o["LHR"] for o in b3], [o["UER"] for o in b3], "-s", color=ORANGE, lw=2, ms=4, zorder=2)
    b1 = e2["scenarios"][scen]["B1 beta reputation"]
    ax.plot(b1["LHR"][0], b1["UER"][0], "^", color=AQUA, ms=6)
    ax.annotate("B1 reputation", (b1["LHR"][0], b1["UER"][0]), xytext=(6, -3), textcoords="offset points", fontsize=7.5, color=INK2)
    o5 = ours[2]; ax.annotate("Ours, α=0.05", (o5["LHR"], o5["UER"]), xytext=(4, 8), textcoords="offset points", fontsize=7.5, color=INK)
    ax.annotate("B3 fixed gating", (b3[-1]["LHR"], b3[-1]["UER"]), xytext=(-10, 10), textcoords="offset points", fontsize=7.5, color=INK, ha="right")
    ax.set_yscale("log"); ax.set_xlim(0, 0.85)
    ax.set_xlabel("legitimate hold rate (LHR)"); ax.set_title(scen.replace("-", " ", 1), fontsize=8.5, color=INK)
    ax.grid(True, color="#ececec", lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_ylabel("untrustworthy execution rate (UER)")
fig.tight_layout(); fig.savefig(os.path.join(F, "operating_curves.pdf")); fig.savefig(os.path.join(F, "operating_curves.png"), dpi=200)

# ---------- Fig. 4 trust trajectory under an on-off attack on a fault-free TEP stream (d00_te)
import fidelitrust.world as W
th = e2["thetas"]["Ours (FideliTrust-Chain)"]
W.Xclean = normal[None, 400:].copy(); W.fault = np.zeros((1, len(normal) - 400), int); W.R = 1; W.T = len(normal) - 400
ev, out, rt, attack = W.make_world(0, replace(SCENARIOS[3], attack_onset=100))
_, info = run_ours(ev, out, rt, replace(OursConfig(), theta=th), return_T=True)
r, mal, hon = 0, N_HONEST, 0
T_ = W.T
pos = np.zeros(K); neg = np.zeros(K); rep = []
for t in range(T_):
    rep.append((pos + 1) / (pos + neg + 2))
    pos = 0.98 * pos + rt["rated"][r, t] * rt["rating"][r, t]; neg = 0.98 * neg + rt["rated"][r, t] * (1 - rt["rating"][r, t])
rep = np.array(rep)
fig, ax = plt.subplots(figsize=(6.6, 2.4))
on = out["mode"][r, :, mal]
starts = np.where(np.diff(np.r_[0, on.astype(int)]) == 1)[0]
for t0 in starts:
    t1 = t0 + (np.argmax(~on[t0:]) if (~on[t0:]).any() else T_ - t0)
    ax.axvspan(t0, t1, color="#f0f0f0", lw=0)
ax.text(starts[0] + 2, 0.04, "attack-on phases (shaded)", fontsize=7, color=INK2)
ax.plot(info["T"][r, :, hon], color=AQUA, lw=1.4)
ax.plot(info["T"][r, :, mal], color=BLUE, lw=2)
ax.plot(rep[:, mal], color=ORANGE, lw=1.4, ls="--")
ax.axhline(th, color=INK2, lw=0.8, ls=":"); ax.text(T_ + 8, th + 0.015, f"θ={th:.2f}", fontsize=7.5, color=INK2, va="center")
ax.axhline(0.5, color=INK2, lw=0.6, ls=":"); ax.text(T_ + 8, 0.5, "0.5 (B1)", fontsize=7.5, color=INK2, va="center")
ax.text(T_ + 8, max(info["T"][r, -1, hon], th) + 0.09, "honest, Ours", fontsize=7.5, color=INK, va="center")
ax.text(T_ + 8, min(info["T"][r, -1, mal], th - 0.07), "attacker, Ours", fontsize=7.5, color=INK, va="center")
ax.text(T_ + 8, rep[-1, mal] - 0.06, "attacker, B1", fontsize=7.5, color=INK, va="center")
ax.set_xlim(0, T_); ax.set_ylim(0, 1.02); ax.set_xlabel("time step (3 min)"); ax.set_ylabel("trust")
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.tight_layout(rect=(0, 0, 0.86, 1)); fig.savefig(os.path.join(F, "trust_trace.pdf")); fig.savefig(os.path.join(F, "trust_trace.png"), dpi=200)
print("ok", "attacker exec share ours:", float(((info['T'][r, :, mal] >= th) & on).sum() / on.sum()), "B1:", float(((rep[:, mal] >= 0.5) & on).sum() / on.sum()))
