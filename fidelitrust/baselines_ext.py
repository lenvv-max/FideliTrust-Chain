"""Two further baselines re-implemented from the published descriptions of recent blockchain trust schemes.

B4 "BC-Trust-style" (after Kouicem et al., IEEE TDSC 19(2), 2022): the trust value is a weighted combination of
the previous trust value, a direct observation (mean cumulative satisfaction) and a recommendation value
aggregated from other parties' ratings, weighted by each recommender's own trustworthiness after removing
statistical outliers. Here the evaluator's satisfaction is the output verifier S (the same evidence our scheme
uses), and recommendations are consumer ratings.
B5 "PoA authentication counter" (after Sasikumar et al., FGCS 141, 2023 and its follow-up): registered nodes start
at 0.5 and outsiders at 0; each output validated by the authority (verifier S = 1) adds 1, each output found
forged (S < 2/3) subtracts 1.
Neither scheme checks the asset data (no fidelity gate, no replay check) or attributes trust updates. Weights
and filters not given in those descriptions are set here (see the constants) and the execution threshold of
both is calibrated exactly like ours (alpha-quantile of honest services' trust in clean operation), so that all
three run at a comparable hold rate. These are re-implementations, not the authors' code.
"""
from __future__ import annotations

import numpy as np

from . import services as S

B4_BETA, B4_GAMMA = 0.5, 0.5        # previous-trust weight; direct-observation vs recommendation weight
B4_MIN_RATER_TRUST = 0.5            # recommenders below this trust are filtered out as outliers


def run_b4(ev, out, rt, thr, return_T=False):
    R, T, K_ = out["S"].shape
    M = rt["M"]
    ar = np.arange(R)[:, None]
    sat_sum = np.zeros((R, K_)); n_obs = 0
    rec_num = np.zeros((R, K_)); rec_den = np.zeros((R, K_))
    r_agree = np.ones((R, M)); r_tot = np.full((R, M), 2.0)       # recommender trust (Laplace-smoothed)
    Tr = np.full((R, K_), 0.5)
    execd = np.zeros((R, T, K_), bool)
    Ts = np.zeros((R, T, K_)) if return_T else None
    for t in range(T):
        execd[:, t] = (Tr >= thr) & S.HAS_CRED[None, :]
        Sv = out["S"][:, t]
        sat_sum += Sv; n_obs += 1
        DO = sat_sum / n_obs                                          # mean cumulative satisfaction
        rated, rater, rating = rt["rated"][:, t], rt["rater"][:, t], rt["rating"][:, t]
        rtrust = r_agree[ar, rater] / r_tot[ar, rater]
        use = rated & (rtrust >= B4_MIN_RATER_TRUST)
        rec_num += np.where(use, rtrust * rating, 0.0); rec_den += np.where(use, rtrust, 0.0)
        REC = np.where(rec_den > 0, rec_num / np.maximum(rec_den, 1e-12), DO)
        Tr = B4_BETA * Tr + (1 - B4_BETA) * (B4_GAMMA * DO + (1 - B4_GAMMA) * REC)
        agree = (rating == (Sv >= 2 / 3)).astype(float)               # recommender vs own observation
        ri = np.repeat(np.arange(R), K_)[rated.ravel()]
        np.add.at(r_agree, (ri, rater.ravel()[rated.ravel()]), agree.ravel()[rated.ravel()])
        np.add.at(r_tot, (ri, rater.ravel()[rated.ravel()]), 1.0)
        if return_T:
            Ts[:, t] = Tr
    return execd, dict(T=Ts)


def run_b5(ev, out, rt, thr, return_T=False):
    R, T, K_ = out["S"].shape
    tr = np.where(S.HAS_CRED, 0.5, 0.0)[None, :].repeat(R, 0).astype(float)
    execd = np.zeros((R, T, K_), bool)
    Ts = np.zeros((R, T, K_)) if return_T else None
    for t in range(T):
        execd[:, t] = (tr >= thr) & S.HAS_CRED[None, :]
        Sv = out["S"][:, t]
        tr = tr + (Sv >= 1.0) - (Sv < 2 / 3)
        if return_T:
            Ts[:, t] = tr
    return execd, dict(T=Ts)


def calibrate(run_fn, worlds, alpha=0.05):
    """alpha-quantile of honest services' trust in clean operation (steps 50-160), as for FideliTrust-Chain."""
    vals = []
    for ev, out, rt, _ in worlds:
        _, info = run_fn(ev, out, rt, thr=-np.inf, return_T=True)
        vals.append(info["T"][:, 50:160, :S.N_HONEST].ravel())
    return float(np.quantile(np.concatenate(vals), alpha))
