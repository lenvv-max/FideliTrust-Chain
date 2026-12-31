"""BC-Trust (Kouicem et al., IEEE TDSC 19(2):1292-1306, 2022) re-implemented as baseline B4.

Mapping onto our setting (one service type, the operator is the trustor that decides execution):
  Eq. (1)  T(t) = a*T(t-dt) + b*D(t) + g*R(dt) if the trustor has interacted before, else T = R;  a = b = g = 1/3
  Eq. (3)  D = mean of the trustor's satisfaction levels; the operator's satisfaction is the verifier score S
  Eqs.(4-5) R = mean of the trust values reported by recommenders during the last dt steps (all recommenders are
           service requesters here, so sp = 0); with no report in the window R = (1 - Pnl) * last report, Pnl = 0.05,
           or 0.5 if the service was never recommended
  Alg. 3   countermeasure: if max - min of the window's reports exceeds THR, recommenders that reported in more
           than 80% of the last N_HIST windows are discarded
Recommenders are the consumers (raters). An honest consumer runs the same Eq. (1) with its own satisfaction (its
rating, 1 = satisfied) and reports its trust value; colluding consumers report 1 for attackers and 0 for honest
services (ballot-stuffing / bad-mouthing). BC-Trust does not check asset data (no fidelity gate, replay check or
attribution). THR and N_HIST are not given numerically in the paper and are set here; the execution threshold
is calibrated like ours (alpha-quantile of honest services' trust in clean operation).
"""
from __future__ import annotations

import numpy as np

from . import services as S

A_W, B_W, G_W = 1 / 3, 1 / 3, 1 / 3      # paper default (Table 3)
PNL = 0.05                               # penalty on an old recommendation (Sec. 7.2.5)
DT = 10                                  # recommendation window (steps)
THR, N_HIST, FREQ = 0.5, 5, 0.8          # Alg. 3: spread threshold, history windows, frequency cut-off


def run_b4(ev, out, rt, thr, return_T=False):
    R, T, K_ = out["S"].shape
    M = rt["M"]
    rr = np.arange(R)
    # operator (trustor)
    T_op = np.full((R, K_), 0.5); D_sum = np.zeros((R, K_)); n_op = 0
    # consumers (recommenders): own trust and satisfaction per service
    T_u = np.full((R, M, K_), 0.5); Du_sum = np.zeros((R, M, K_)); Du_n = np.zeros((R, M, K_))
    last_val = np.full((R, M, K_), np.nan); last_t = np.full((R, M, K_), -10 ** 9)
    last_any = np.full((R, K_), np.nan)                      # most recent report of any recommender
    win_hist = np.zeros((R, M, K_, N_HIST), bool)            # did u report on k in each of the last windows
    R_k = np.full((R, K_), 0.5)
    coll = rt.get("colluder")                                # (R, M) bool if present
    execd = np.zeros((R, T, K_), bool)
    Ts = np.zeros((R, T, K_)) if return_T else None
    for t in range(T):
        # ---- fog node: recommendation from the reports of the last DT steps (Eqs. 4-5, Alg. 2-3)
        inwin = last_t >= t - DT
        vals = np.where(inwin, last_val, np.nan)
        vmax = np.where(inwin, last_val, -np.inf).max(1); vmin = np.where(inwin, last_val, np.inf).min(1)
        spread = np.where(np.isfinite(vmax) & np.isfinite(vmin), vmax - vmin, 0.0)
        suspicious = spread > THR
        frequent = win_hist.mean(3) > FREQ                    # (R, M, K)
        keep = inwin & ~(suspicious[:, None, :] & frequent)
        cnt = keep.sum(1)
        mean_rep = np.where(cnt > 0, np.nansum(np.where(keep, last_val, 0.0), 1) / np.maximum(cnt, 1), np.nan)
        R_k = np.where(cnt > 0, mean_rep, np.where(np.isnan(last_any), 0.5, (1 - PNL) * last_any))
        # ---- operator decision (Alg. 1, lines 5-12), then its own observation of the output
        if n_op == 0:
            T_op = R_k.copy()
        execd[:, t] = (T_op >= thr) & S.HAS_CRED[None, :]
        D_sum += out["S"][:, t]; n_op += 1
        T_op = A_W * T_op + B_W * (D_sum / n_op) + G_W * R_k
        if return_T:
            Ts[:, t] = T_op
        # ---- consumers rate this step's outputs and report their trust values (Sec. 7.2.2)
        rated, rater, rating = rt["rated"][:, t], rt["rater"][:, t], rt["rating"][:, t]
        r_idx, k_idx = np.nonzero(rated)
        if len(r_idx):
            u_idx = rater[r_idx, k_idx]; y = rating[r_idx, k_idx].astype(float)
            prior = Du_n[r_idx, u_idx, k_idx] > 0
            Du_sum[r_idx, u_idx, k_idx] += y; Du_n[r_idx, u_idx, k_idx] += 1
            D_u = Du_sum[r_idx, u_idx, k_idx] / Du_n[r_idx, u_idx, k_idx]
            newT = np.where(prior, A_W * T_u[r_idx, u_idx, k_idx] + B_W * D_u + G_W * R_k[r_idx, k_idx],
                            R_k[r_idx, k_idx])
            T_u[r_idx, u_idx, k_idx] = newT
            rep = newT
            if coll is not None:                               # colluders report attacker-friendly values
                c = coll[r_idx, u_idx]
                rep = np.where(c, S.IS_MAL[k_idx].astype(float), newT)
            last_val[r_idx, u_idx, k_idx] = rep; last_t[r_idx, u_idx, k_idx] = t
            last_any[r_idx, k_idx] = rep
            win_hist[r_idx, u_idx, k_idx, 0] = True
        if (t + 1) % DT == 0:                                  # roll the window history
            win_hist = np.roll(win_hist, 1, axis=3); win_hist[..., 0] = False
    return execd, dict(T=Ts)


def calibrate(run_fn, worlds, alpha=0.05):
    """alpha-quantile of honest services' trust in clean operation (steps 50-160), as for FideliTrust-Chain."""
    vals = []
    for ev, out, rt, _ in worlds:
        _, info = run_fn(ev, out, rt, thr=-np.inf, return_T=True)
        vals.append(info["T"][:, 50:160, :S.N_HONEST].ravel())
    return float(np.quantile(np.concatenate(vals), alpha))
