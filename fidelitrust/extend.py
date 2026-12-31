"""Helpers for the journal-version experiments (E4 adaptive attacker, E5 sensitivity, E6 statistics).

Shares the TEP world of fidelitrust.world; adds custom attack injection, cached worlds, theta calibration
for any population, per-run counts (for bootstrap CIs and paired tests) and the stealth attack direction.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import services as S
from .core import evidence, gaussian_flag
from .world import em, sd, fsd, Xclean, fault, R, T, calib, normal, make_world

CAL_SEEDS = (100, 101, 102)
_CACHE: dict = {}


def pop_key():
    return (S.N_HONEST, S.N_MAL, S.N_OUT)


def cached_world(seed, scen):
    """make_world() is independent of the trust configuration, so it is cached per (seed, scenario, population)."""
    key = (seed, repr(scen), pop_key())
    if key not in _CACHE:
        _CACHE[key] = make_world(seed, scen)
    return _CACHE[key]


def world_from_obs(seed, scen, Xobs, attack):
    """Same tail as make_world(), for an externally attacked observation array Xobs (R, T, m)."""
    rng = np.random.default_rng(10_000 + seed)
    evs = [evidence(em, Xobs[r]) for r in range(len(Xobs))]
    ev = {k: np.stack([e[k] for e in evs]) for k in ("pF", "pD", "replay", "forecast", "f", "d")}
    ev["Xobs"] = Xobs
    ev["flag3s"] = np.stack([gaussian_flag(em.cal_d, e["d"]) | gaussian_flag(em.cal_f, e["f"]) for e in evs])
    out = S.generate_outputs(rng, ev, Xclean, fault, sd, fsd, scen)
    rt = S.generate_ratings(rng, out, scen)
    return ev, out, rt, attack


def calibrate_theta(cfg, alpha=0.05, scen0=None):
    """theta = alpha-quantile of honest services' trust in clean operation (S0, calibration seeds)."""
    scen0 = scen0 or S.SCENARIOS[0]
    vals = []
    for s in CAL_SEEDS:
        ev, out, rt, _ = cached_world(s, scen0)
        _, info = S.run_ours(ev, out, rt, replace(cfg, theta=0.0), return_T=True)
        vals.append(info["T"][:, 50:160, :S.N_HONEST].ravel())
    return float(np.quantile(np.concatenate(vals), alpha))


def run_counts(execd, out, fault_, attack, warm=20):
    """Per-run numerators/denominators of UER, ATK, DATA and LHR (arrays of shape (R,))."""
    Rn, Tn, _ = execd.shape
    tm = (np.arange(Tn) >= warm)[None, :, None]
    U = out["untrust"] & tm
    clean = ((fault_ == 0) & (attack == 0))[:, :, None] & tm
    good = (~out["untrust"]) & clean
    atk = U & (out["mode"] | (attack[:, :, None] > 0))
    datau = U & (attack[:, :, None] > 0)
    ax = (1, 2)
    return dict(
        UER=((execd & U).sum(ax), U.sum(ax)),
        ATK=((execd & atk).sum(ax), atk.sum(ax)),
        DATA=((execd & datau).sum(ax), datau.sum(ax)),
        LHR=(((~execd) & good).sum(ax), good.sum(ax)),
    )


def pooled(num, den):
    return float(num.sum() / max(1, den.sum()))


def cluster_bootstrap_ci(num, den, B=2000, level=0.95, seed=0):
    """95% CI of a pooled ratio sum(num)/sum(den), resampling runs (clusters) with replacement."""
    rng = np.random.default_rng(seed)
    n = len(num)
    idx = rng.integers(0, n, size=(B, n))
    est = num[idx].sum(1) / np.maximum(1, den[idx].sum(1))
    lo, hi = np.quantile(est, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


# ----------------------------------------------------------------------------- stealth direction (E4)
def stealth_direction():
    """Unit attack direction (standardized units, max |delta_j| = 1) that least perturbs both evidence models.

    Cross-sensor model: e = D_cs^{-1} (I - B) z, with B the ridge coefficients of each sensor on the others.
    Twin: a sustained shift delta changes the one-step residual by D_tw^{-1} (I - sum_l W_l) delta.
    The direction is the right singular vector of the stacked matrix with the smallest singular value.
    """
    m = Xclean.shape[2]
    B = np.zeros((m, m))
    for j, (idx, mdl) in enumerate(em.cs.models):
        B[j, idx] = mdl.coef_
    A_cs = (np.eye(m) - B) / em.cs.rsd[:, None]
    W = em.twin.model.coef_                       # (m, m*L): lag-1 block first
    L = em.twin.L
    Wsum = sum(W[:, l * m:(l + 1) * m] for l in range(L))
    A_tw = (np.eye(m) - Wsum) / em.twin.rsd[:, None]
    A = np.vstack([A_cs, A_tw])
    _, s, Vt = np.linalg.svd(A)
    d = Vt[-1]
    d = d / np.abs(d).max()
    return d, dict(sigma_min=float(s[-1]), sigma_max=float(s[0]),
                   single_sensor_min=float(np.linalg.norm(A, axis=0).min()))


def ramp_profile(n_ramp, n_hold):
    """Attack profile: 0 -> 1 over n_ramp steps, then held at 1 for n_hold steps."""
    up = np.linspace(1.0 / max(1, n_ramp), 1.0, max(1, n_ramp))
    return np.concatenate([up, np.ones(n_hold)])
