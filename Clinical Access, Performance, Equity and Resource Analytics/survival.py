"""
Time-to-event methods, implemented from scratch.

Why survival analysis for *operations*? Because "days from referral to first
treatment" is censored: on the data-cut date many recent referrals haven't
started treatment yet, and some patients leave the system. Dropping them
(taking the median of completed waits only) makes recent months look faster
than they are, a classic dashboard bias. Kaplan-Meier and Cox handle
censoring correctly.

Contents
    kaplan_meier      product-limit estimator + Greenwood log-log CI
    km_median         median time with CI
    logrank_test      k-group log-rank chi-square test
    CoxPH             proportional hazards via Newton-Raphson, Breslow ties
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------
# Kaplan-Meier
# --------------------------------------------------------------------------
@dataclass
class KMResult:
    times: np.ndarray          # distinct event times
    survival: np.ndarray       # S(t) right after each time
    lower: np.ndarray
    upper: np.ndarray
    at_risk: np.ndarray
    events: np.ndarray
    n: int

    def at(self, t: float) -> float:
        """S(t) - the probability of still waiting at time t."""
        idx = np.searchsorted(self.times, t, side="right") - 1
        return 1.0 if idx < 0 else float(self.survival[idx])

    def cumulative_incidence(self, t: float) -> float:
        """Share started (treated) by time t = 1 - S(t)."""
        return 1.0 - self.at(t)


def kaplan_meier(durations: Sequence[float], events: Sequence[int], alpha: float = 0.05) -> KMResult:
    d = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    if len(d) == 0:
        raise ValueError("no observations")
    order = np.argsort(d, kind="mergesort")
    d, e = d[order], e[order]
    times = np.unique(d[e == 1])
    n_risk = np.array([np.sum(d >= t) for t in times], dtype=float)
    n_event = np.array([np.sum((d == t) & (e == 1)) for t in times], dtype=float)

    surv = np.cumprod(1.0 - n_event / n_risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        green = np.cumsum(n_event / (n_risk * (n_risk - n_event)))
        # log(-log S) transformed interval keeps bounds inside (0, 1)
        z = stats.norm.ppf(1 - alpha / 2)
        theta = np.log(-np.log(surv))
        se = np.sqrt(green) / np.abs(np.log(surv))
        lower = np.exp(-np.exp(theta + z * se))
        upper = np.exp(-np.exp(theta - z * se))
    lower = np.where(np.isfinite(lower), lower, 0.0)
    upper = np.where(np.isfinite(upper), upper, 1.0)
    return KMResult(times, surv, lower, upper, n_risk, n_event, len(d))


def km_median(km: KMResult) -> Dict[str, float]:
    """Median and CI: first time S (or its CI bounds) drops to 0.5 or below."""
    def first_below(s):
        idx = np.flatnonzero(s <= 0.5)
        return float(km.times[idx[0]]) if idx.size else float("nan")
    return {"median": first_below(km.survival), "lower": first_below(km.lower),
            "upper": first_below(km.upper)}


# --------------------------------------------------------------------------
# Log-rank
# --------------------------------------------------------------------------
def logrank_test(durations, events, groups) -> Dict[str, float]:
    d = np.asarray(durations, float)
    e = np.asarray(events, int)
    g = np.asarray(groups)
    levels = np.unique(g)
    k = len(levels)
    if k < 2:
        raise ValueError("need at least two groups")
    times = np.unique(d[e == 1])
    O = np.zeros(k)
    E = np.zeros(k)
    V = np.zeros((k, k))
    for t in times:
        at_risk = d >= t
        n = at_risk.sum()
        dt = np.sum((d == t) & (e == 1))
        if n < 2:
            continue
        n_j = np.array([np.sum(at_risk & (g == lv)) for lv in levels], float)
        d_j = np.array([np.sum((d == t) & (e == 1) & (g == lv)) for lv in levels], float)
        O += d_j
        E += dt * n_j / n
        factor = dt * (n - dt) / (n * n * (n - 1))
        V += factor * (np.diag(n_j * n) - np.outer(n_j, n_j))
    # drop one group to make V invertible
    diff = (O - E)[:-1]
    chi2 = float(diff @ np.linalg.solve(V[:-1, :-1], diff))
    return {"chi2": chi2, "df": k - 1, "p_value": float(stats.chi2.sf(chi2, k - 1)),
            "observed": dict(zip(levels, O)), "expected": dict(zip(levels, np.round(E, 1)))}


# --------------------------------------------------------------------------
# Cox proportional hazards
# --------------------------------------------------------------------------
class CoxPH:
    """Cox model with Breslow handling of ties, fit by Newton-Raphson.

    For time-to-treatment the "event" is starting treatment, so a hazard
    ratio < 1 means a group starts treatment *more slowly*.
    """

    def __init__(self, l2: float = 0.0, max_iter: int = 50, tol: float = 1e-9):
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X: np.ndarray, durations, events, names: Optional[List[str]] = None) -> "CoxPH":
        X = np.asarray(X, float)
        d = np.asarray(durations, float)
        e = np.asarray(events, int)
        order = np.argsort(-d, kind="mergesort")             # descending time -> cumulative sums = risk sets
        X, d, e = X[order], d[order], e[order]
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        p = X.shape[1]
        beta = np.zeros(p)

        # unique event times, and for each the index range of the risk set
        uniq, first_idx = np.unique(-d, return_index=True)   # -d ascending => d descending
        last_of_time = np.r_[first_idx[1:], len(d)] - 1        # risk set at time t = rows [0, last]

        for it in range(self.max_iter):
            eta = Xc @ beta
            w = np.exp(eta - eta.max())
            S0 = np.cumsum(w)
            S1 = np.cumsum(w[:, None] * Xc, axis=0)
            S2 = np.cumsum(w[:, None, None] * Xc[:, :, None] * Xc[:, None, :], axis=0)

            ll, grad, hess = 0.0, np.zeros(p), np.zeros((p, p))
            for start, last in zip(first_idx, last_of_time):
                ev = np.flatnonzero(e[start:last + 1]) + start
                k = len(ev)
                if k == 0:
                    continue
                s0, s1, s2 = S0[last], S1[last], S2[last]
                xbar = s1 / s0
                ll += eta[ev].sum() - k * (np.log(s0) + eta.max())
                grad += Xc[ev].sum(axis=0) - k * xbar
                hess -= k * (s2 / s0 - np.outer(xbar, xbar))
            ll -= 0.5 * self.l2 * beta @ beta
            grad -= self.l2 * beta
            hess -= self.l2 * np.eye(p)

            step = np.linalg.solve(-hess, grad)
            beta += step
            if np.max(np.abs(step)) < self.tol:
                break

        self.coef_ = beta
        self.cov_ = np.linalg.inv(-hess)
        self.se_ = np.sqrt(np.diag(self.cov_))
        self.loglik_ = ll
        self.n_iter_ = it + 1
        self.names_ = names or [f"x{i}" for i in range(p)]
        self.n_, self.n_events_ = len(d), int(e.sum())
        return self

    def summary(self, alpha: float = 0.05) -> pd.DataFrame:
        z = stats.norm.ppf(1 - alpha / 2)
        zstat = self.coef_ / self.se_
        return pd.DataFrame({
            "covariate": self.names_,
            "coef": self.coef_,
            "hazard_ratio": np.exp(self.coef_),
            "hr_lower": np.exp(self.coef_ - z * self.se_),
            "hr_upper": np.exp(self.coef_ + z * self.se_),
            "z": zstat,
            "p_value": 2 * stats.norm.sf(np.abs(zstat)),
        })

    def concordance(self, X, durations, events, max_pairs: int = 400_000, seed: int = 0) -> float:
        """Harrell's C on a random sample of comparable pairs.

        Higher risk score should mean an *earlier* event.
        """
        rng = np.random.default_rng(seed)
        risk = (np.asarray(X, float) - self.mean_) @ self.coef_
        d = np.asarray(durations, float)
        e = np.asarray(events, int)
        n = len(d)
        i = rng.integers(0, n, max_pairs)
        j = rng.integers(0, n, max_pairs)
        comparable = (d[i] < d[j]) & (e[i] == 1)
        i, j = i[comparable], j[comparable]
        conc = np.sum(risk[i] > risk[j]) + 0.5 * np.sum(risk[i] == risk[j])
        return float(conc / max(len(i), 1))


def design_matrix(df: pd.DataFrame, categorical: Dict[str, str], numeric: Sequence[str] = ()):
    """One-hot with explicit reference levels -> (X, names)."""
    cols, names = [], []
    for col, ref in categorical.items():
        for lvl in sorted(df[col].dropna().unique()):
            if lvl == ref:
                continue
            cols.append((df[col] == lvl).astype(float).to_numpy())
            names.append(f"{col}: {lvl} (vs {ref})")
    for col in numeric:
        v = df[col].astype(float)
        cols.append(v.fillna(v.median()).to_numpy())
        names.append(col)
    return np.column_stack(cols), names
