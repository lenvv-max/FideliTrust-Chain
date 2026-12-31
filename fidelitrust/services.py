"""DT-service ecosystem simulation and trust models (FideliTrust-Chain and baselines B0-B3).

Everything is batched over R runs (TEP fault runs of equal length) and K services; the loop is over time only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

N_HONEST, N_MAL, N_OUT = 8, 3, 1
K = N_HONEST + N_MAL + N_OUT
IS_MAL = np.array([0] * N_HONEST + [1] * N_MAL + [1] * N_OUT, bool)
HAS_CRED = np.array([1] * (N_HONEST + N_MAL) + [0] * N_OUT, bool)


def set_population(n_honest=8, n_mal=3, n_out=1):
    """Change the service population (used by the sensitivity study). Functions read these module globals,
    so scripts must refer to services.K / services.N_HONEST after calling this."""
    global N_HONEST, N_MAL, N_OUT, K, IS_MAL, HAS_CRED
    N_HONEST, N_MAL, N_OUT = n_honest, n_mal, n_out
    K = n_honest + n_mal + n_out
    IS_MAL = np.array([0] * n_honest + [1] * n_mal + [1] * n_out, bool)
    HAS_CRED = np.array([1] * (n_honest + n_mal) + [0] * n_out, bool)


@dataclass
class Scenario:
    name: str
    data_attacks: bool = False
    service_attack: str = "none"      # none | persistent | onoff
    colluders: float = 0.0
    attack_onset: int = 200
    err_prob: float = 0.6
    onoff_period: tuple = (60, 60)


SCENARIOS = [
    Scenario("S0-clean"),
    Scenario("S1-data", data_attacks=True),
    Scenario("S2-faulty-service", service_attack="persistent"),
    Scenario("S3-on-off", service_attack="onoff"),
    Scenario("S4-collusion", service_attack="persistent", colluders=0.3),
    Scenario("S5-compound", data_attacks=True, service_attack="onoff", colluders=0.3),
]


# ----------------------------------------------------------------------------- output generation
def generate_outputs(rng, ev, Xclean, fault, sd, fsd, scen: Scenario):
    """Generate service outputs for R runs x T steps x K services.

    ev: dict of arrays (R, T) pF, pD, replay and forecast (R, T, m) from the evidence pipeline on observed data.
    Returns dict with claimed value, status, action, error kind, correctness, monitored variable, verifier score.
    """
    R, T = fault.shape
    m = Xclean.shape[2]
    var = rng.integers(0, m, size=(R, K))
    Xobs = ev["Xobs"]
    pmin = np.minimum(ev["pF"], ev["pD"])
    # honest monitoring status from the shared observed-data detector, with 2% independent noise
    base_status = (pmin <= 0.005).astype(int)[:, :, None].repeat(K, 2)
    flip = rng.random((R, T, K)) < 0.02
    status = np.where(flip, 1 - base_status, base_status)
    ridx = np.arange(R)[:, None, None]; tidx = np.arange(T)[None, :, None]; vidx = var[:, None, :]
    claimed = Xobs[ridx, tidx, vidx] + 0.05 * sd[vidx] * rng.standard_normal((R, T, K))
    action = status.copy()                      # 1 = inspect, 0 = none (consistent with status)
    err = np.zeros((R, T, K), int)              # 0 none, 1 value, 2 status, 3 action

    # attack mode mask for insiders and outsider
    mode = np.zeros((R, T, K), bool)
    mal_in = np.where(IS_MAL & HAS_CRED)[0]
    out = np.where(~HAS_CRED)[0]
    mode[:, :, out] = True
    if scen.service_attack != "none":
        t = np.arange(T)
        if scen.service_attack == "persistent":
            on = t >= scen.attack_onset
        else:
            a, b = scen.onoff_period
            on = (t >= scen.attack_onset) & (((t - scen.attack_onset) % (a + b)) < a)
        mode[:, :, mal_in] = on[None, :, None]
    bad = mode & (rng.random((R, T, K)) < scen.err_prob)
    kind = rng.integers(1, 4, size=(R, T, K))
    e1 = bad & (kind == 1); e2 = bad & (kind == 2); e3 = bad & (kind == 3)
    sign = np.where(rng.random((R, T, K)) < 0.5, -1, 1)
    claimed = np.where(e1, claimed + sign * rng.uniform(3, 6, (R, T, K)) * sd[vidx], claimed)
    status = np.where(e2, 1 - status, status)
    action = np.where(e2, status, action)                  # a flipped status comes with a matching action
    action = np.where(e3, 1 - status, action)               # inconsistent action
    err = np.where(e1, 1, np.where(e2, 2, np.where(e3, 3, 0)))

    truth = fault[:, :, None]
    clean_val = Xclean[ridx, tidx, vidx]
    correct = (status == truth) & (np.abs(claimed - clean_val) <= 1.0 * sd[vidx]) & (action == status)
    untrust = (~correct) | (~HAS_CRED)[None, None, :]

    # rule-based verifier (S evidence): value vs twin forecast, status vs evidence, action vs status
    fc = ev["forecast"][ridx, tidx, vidx]
    c1 = np.abs(claimed - fc) <= 4.0 * fsd[vidx]
    pm = pmin[:, :, None]
    c2 = ~(((status == 0) & (pm <= 0.005)) | ((status == 1) & (pm >= 0.2)))
    c3 = action == status
    S = (c1.astype(float) + c2 + c3) / 3.0
    return dict(var=var, claimed=claimed, status=status, action=action, err=err, correct=correct,
                untrust=untrust, S=S, mode=mode)


def generate_ratings(rng, out, scen: Scenario, M=20, rho=0.3):
    R, T, K_ = out["correct"].shape
    rated = rng.random((R, T, K_)) < rho
    rater = rng.integers(0, M, size=(R, T, K_))
    coll = np.zeros((R, M), bool)
    nc = int(round(scen.colluders * M))
    if nc:
        for r in range(R):
            coll[r, rng.choice(M, nc, replace=False)] = True
    is_coll = coll[np.arange(R)[:, None, None], rater]
    honest_r = np.where(rng.random((R, T, K_)) < 0.9, out["correct"], ~out["correct"]).astype(float)
    coll_r = np.broadcast_to(IS_MAL[None, None, :], (R, T, K_)).astype(float)   # boost attackers, bad-mouth honest
    rating = np.where(is_coll, coll_r, honest_r)
    return dict(rated=rated, rater=rater, rating=rating, M=M, colluder=coll)


# ----------------------------------------------------------------------------- trust models
@dataclass
class OursConfig:
    w_S: float = 0.6
    w_H: float = 0.4
    lam_down: float = 0.5
    lam_up: float = 0.95
    gate_alpha: float = 0.01
    use_gate: bool = True
    use_replay: bool = True
    use_S: bool = True
    use_H: bool = True
    credibility: bool = True
    forget: float = 0.98
    theta: float = None      # calibrated
    theta_low_ratio: float = 0.5
    attribute: bool = True   # do not update a service's trust from outputs produced on untrusted data


def _beta_update(pos, neg, rated, rating, weight, forget):
    pos = forget * pos + np.where(rated, weight * rating, 0.0)
    neg = forget * neg + np.where(rated, weight * (1.0 - rating), 0.0)
    return pos, neg


def run_ours(ev, out, rt, cfg: OursConfig, return_T=False):
    """FideliTrust-Chain decision per (run, step, service): execute autonomously or hold (escalate)."""
    R, T, K_ = out["S"].shape
    pos = np.zeros((R, K_)); neg = np.zeros((R, K_))
    cpos = np.ones((R, rt["M"])); cneg = np.ones((R, rt["M"]))   # rater credibility (Beta(1,1))
    Tr = np.full((R, K_), 0.8)
    execd = np.zeros((R, T, K_), bool)
    level = np.full((R, K_), 2); transitions = 0; gate_changes = 0
    Ts = np.zeros((R, T, K_)) if return_T else None
    prev_gate = np.ones(R, bool)
    ar = np.arange(R)[:, None]
    for t in range(T):
        gate = np.ones(R, bool)
        if cfg.use_gate:
            gate = (ev["pD"][:, t] > cfg.gate_alpha) & (ev["pF"][:, t] > cfg.gate_alpha)
        if cfg.use_replay:
            gate &= ~ev["replay"][:, t]
        gate_changes += int((gate != prev_gate).sum()); prev_gate = gate
        upd = gate[:, None] if cfg.attribute else np.ones((R, 1), bool)
        S = out["S"][:, t] if cfg.use_S else np.ones((R, K_))
        rated, rater = rt["rated"][:, t] & upd, rt["rater"][:, t]
        rating = rt["rating"][:, t]
        if cfg.credibility:
            cred = cpos[ar, rater] / (cpos[ar, rater] + cneg[ar, rater])
            w = np.clip(2 * cred - 1, 0, 1)
            agree = (rating == (out["S"][:, t] >= 2 / 3)).astype(float)
            ri = np.repeat(np.arange(R), K_)[rated.ravel()]
            np.add.at(cpos, (ri, rater.ravel()[rated.ravel()]), agree.ravel()[rated.ravel()])
            np.add.at(cneg, (ri, rater.ravel()[rated.ravel()]), 1 - agree.ravel()[rated.ravel()])
        else:
            w = np.ones((R, K_))
        pos, neg = _beta_update(pos, neg, rated, rating, w, cfg.forget)
        H = (pos + 1) / (pos + neg + 2) if cfg.use_H else np.ones((R, K_))
        tau = np.maximum(S, 0.05) ** (cfg.w_S if cfg.use_S else 0) * np.maximum(H, 0.05) ** (cfg.w_H if cfg.use_H else 0)
        lam = np.where(tau < Tr, cfg.lam_down, cfg.lam_up)
        Tr = np.where(upd, lam * Tr + (1 - lam) * tau, Tr)
        th = cfg.theta
        new_level = np.where(Tr >= th, 2, np.where(Tr >= cfg.theta_low_ratio * th, 1, 0))
        transitions += int((new_level != level).sum()); level = new_level
        execd[:, t] = (new_level == 2) & gate[:, None] & HAS_CRED[None, :]
        if return_T:
            Ts[:, t] = Tr
    return execd, dict(transitions=transitions, gate_changes=gate_changes, T=Ts)


def run_b0(ev, out, rt):
    R, T, K_ = out["S"].shape
    return np.ones((R, T, K_), bool), {}


def run_b2(ev, out, rt):
    R, T, K_ = out["S"].shape
    return np.broadcast_to(HAS_CRED[None, None, :], (R, T, K_)).copy(), {}


def run_b1(ev, out, rt, thr=0.5, forget=0.98):
    """Beta reputation from consumer ratings only (+ credential check)."""
    R, T, K_ = out["S"].shape
    pos = np.zeros((R, K_)); neg = np.zeros((R, K_))
    execd = np.zeros((R, T, K_), bool)
    for t in range(T):
        rep = (pos + 1) / (pos + neg + 2)
        execd[:, t] = (rep >= thr) & HAS_CRED[None, :]
        pos, neg = _beta_update(pos, neg, rt["rated"][:, t], rt["rating"][:, t], 1.0, forget)
    return execd, {}


def run_b3(ev, out, rt, thr=0.8, forget=0.98):
    """Per-action multi-evidence gating with fixed thresholds, no trust history and no ledger (GATE-style)."""
    R, T, K_ = out["S"].shape
    pos = np.zeros((R, K_)); neg = np.zeros((R, K_))
    execd = np.zeros((R, T, K_), bool)
    for t in range(T):
        H = (pos + 1) / (pos + neg + 2)
        tau = np.maximum(out["S"][:, t], 0.05) ** 0.6 * np.maximum(H, 0.05) ** 0.4
        gate = ~(ev["flag3s"][:, t])
        execd[:, t] = (tau >= thr) & gate[:, None] & HAS_CRED[None, :]
        pos, neg = _beta_update(pos, neg, rt["rated"][:, t], rt["rating"][:, t], 1.0, forget)
    return execd, {}


def metrics(execd, out, fault, attack, warm=20):
    """UER: share of untrustworthy outputs executed autonomously; LHR: share of trustworthy outputs held
    in clean normal operation (no fault, no data attack); MAL: share of attack-mode outputs executed."""
    R, T, K_ = execd.shape
    tm = np.arange(T) >= warm
    U = out["untrust"] & tm[None, :, None]
    uer = (execd & U).sum() / max(1, U.sum())
    clean = ((fault == 0) & (attack == 0))[:, :, None] & tm[None, :, None]
    good = (~out["untrust"]) & clean
    lhr = ((~execd) & good).sum() / max(1, good.sum())
    bad_ins = out["mode"] & (~out["correct"]) & HAS_CRED[None, None, :] & tm[None, :, None]
    mal = (execd & bad_ins).sum() / max(1, bad_ins.sum())
    datau = U & (attack[:, :, None] > 0)
    du = (execd & datau).sum() / max(1, datau.sum())
    atk = U & ((out["mode"]) | (attack[:, :, None] > 0))
    ben = U & ~atk
    aer = (execd & atk).sum() / max(1, atk.sum())
    ber = (execd & ben).sum() / max(1, ben.sum())
    return dict(UER=float(uer), LHR=float(lhr), MAL_exec=float(mal), DATA_exec=float(du),
                ATK_exec=float(aer), BENIGN_exec=float(ber),
                n_untrust=int(U.sum()), n_good_clean=int(good.sum()))
