"""
Forecasting new-patient referrals and watching them for surprises.

* `HoltWinters` - additive trend + additive seasonality (e.g. day-of-week on a
  working-day series), with smoothing parameters chosen by grid search on
  one-step-ahead error and prediction intervals from simulated residual paths.
* `rolling_origin_backtest` - honest accuracy estimate against a seasonal-naive
  baseline ("same day last week").
* `ewma_control` / `cusum` - statistical process control to flag shifts such
  as a referral surge or a rise in no-shows, before they show up in monthly reports.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class HWFit:
    alpha: float
    beta: float
    gamma: float
    level: float
    trend: float
    season: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    sse: float


class HoltWinters:
    def __init__(self, season_length: int, damped: float = 0.98,
                 grid: Optional[Dict[str, List[float]]] = None):
        self.m = season_length
        self.phi = damped
        self.grid = grid or {"alpha": [0.05, 0.1, 0.2, 0.3, 0.5],
                             "beta": [0.0, 0.01, 0.05, 0.1],
                             "gamma": [0.05, 0.1, 0.2, 0.3]}
        self.fit_: Optional[HWFit] = None

    # ------------------------------------------------------------------ core
    # `idx[t]` is the season position of observation t (e.g. the weekday), so
    # closed days can be left as NaN without shifting the seasonal pattern.
    def _run(self, y: np.ndarray, idx: np.ndarray, a: float, b: float, g: float) -> HWFit:
        m, phi = self.m, self.phi
        obs = ~np.isnan(y)
        first = np.flatnonzero(obs)[: 2 * m]
        level = float(np.nanmean(y[first[:m]]))
        season = np.zeros(m)
        for j in range(m):
            sel = [t for t in first if idx[t] == j]
            season[j] = (np.mean(y[sel]) - np.nanmean(y[first])) if sel else 0.0
        trend = 0.0
        start = int(first[-1]) + 1
        fitted = np.full(len(y), np.nan)
        for t in range(start, len(y)):
            s = season[idx[t]]
            fitted[t] = level + phi * trend + s
            if not obs[t]:                     # closed day: just roll the state forward
                level, trend = level + phi * trend, phi * trend
                continue
            new_level = a * (y[t] - s) + (1 - a) * (level + phi * trend)
            trend = b * (new_level - level) + (1 - b) * phi * trend
            season[idx[t]] = g * (y[t] - new_level) + (1 - g) * s
            level = new_level
        resid = y - fitted
        sse = float(np.nansum(resid ** 2))
        return HWFit(a, b, g, level, trend, season.copy(), fitted, resid, sse)

    def fit(self, y, season_index=None) -> "HoltWinters":
        y = np.asarray(y, float)
        if np.sum(~np.isnan(y)) < 3 * self.m:
            raise ValueError("series too short for seasonal model")
        idx = (np.arange(len(y)) % self.m) if season_index is None else np.asarray(season_index, int)
        best = None
        for a, b, g in itertools.product(self.grid["alpha"], self.grid["beta"], self.grid["gamma"]):
            f = self._run(y, idx, a, b, g)
            if best is None or f.sse < best.sse:
                best = f
        self.fit_ = best
        self.last_idx_ = int(idx[-1])
        return self

    def forecast(self, h: int, n_paths: int = 1000, interval: float = 0.8, seed: int = 0,
                 future_index=None) -> pd.DataFrame:
        f = self.fit_
        m, phi = self.m, self.phi
        fidx = ((self.last_idx_ + 1 + np.arange(h)) % m) if future_index is None else np.asarray(future_index, int)
        mean = np.empty(h)
        damp = 0.0
        for k in range(1, h + 1):
            damp += phi ** k
            mean[k - 1] = f.level + damp * f.trend + f.season[fidx[k - 1]]
        # bootstrap residuals through the recursion for honest, widening intervals
        rng = np.random.default_rng(seed)
        res = f.residuals[~np.isnan(f.residuals)]
        paths = np.empty((n_paths, h))
        for p in range(n_paths):
            level, trend, season = f.level, f.trend, f.season.copy()
            for k in range(h):
                j = fidx[k]
                s = season[j]
                y = level + phi * trend + s + rng.choice(res)
                new_level = f.alpha * (y - s) + (1 - f.alpha) * (level + phi * trend)
                trend = f.beta * (new_level - level) + (1 - f.beta) * phi * trend
                season[j] = f.gamma * (y - new_level) + (1 - f.gamma) * s
                level = new_level
                paths[p, k] = y
        lo_q, hi_q = (1 - interval) / 2, 1 - (1 - interval) / 2
        return pd.DataFrame({"step": np.arange(1, h + 1), "mean": mean,
                             "lower": np.quantile(paths, lo_q, axis=0),
                             "upper": np.quantile(paths, hi_q, axis=0)})


def mape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    mask = (y != 0) & ~np.isnan(y)
    return float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100)


def mase(y, yhat, y_train, m: int) -> float:
    yt = np.asarray(y_train, float)
    scale = np.nanmean(np.abs(yt[m:] - yt[:-m]))
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    mask = ~np.isnan(y)
    return float(np.mean(np.abs(y[mask] - yhat[mask])) / scale)


def rolling_origin_backtest(y, season_length: int, horizon: int, n_origins: int = 6,
                            season_index=None, **hw_kwargs) -> pd.DataFrame:
    """Refit at several cut-off points and score the next `horizon` steps.

    The baseline is seasonal-naive: each day is predicted by the same weekday
    of the last complete week before the cut-off.
    """
    y = np.asarray(y, float)
    idx = (np.arange(len(y)) % season_length) if season_index is None else np.asarray(season_index, int)
    rows = []
    for k in range(n_origins, 0, -1):
        cut = len(y) - k * horizon
        train, test = y[:cut], y[cut:cut + horizon]
        if np.sum(~np.isnan(train)) < 4 * season_length or len(test) == 0:
            continue
        hw = HoltWinters(season_length, **hw_kwargs).fit(train, idx[:cut])
        fc = hw.forecast(len(test), n_paths=100, future_index=idx[cut:cut + len(test)])["mean"].to_numpy()
        last = {}
        for t in range(cut - 1, -1, -1):
            if idx[t] not in last and not np.isnan(train[t]):
                last[idx[t]] = train[t]
            if len(last) == season_length:
                break
        naive = np.array([last.get(j, np.nanmean(train)) for j in idx[cut:cut + len(test)]])
        rows.append({"origin": cut, "MAPE_holt_winters": mape(test, fc), "MAPE_seasonal_naive": mape(test, naive),
                     "MASE_holt_winters": mase(test, fc, train, season_length),
                     "MASE_seasonal_naive": mase(test, naive, train, season_length)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Statistical process control
# --------------------------------------------------------------------------
def ewma_control(x: pd.Series, lam: float = 0.25, L: float = 3.0, baseline: int = 26) -> pd.DataFrame:
    """EWMA chart; limits estimated from the first `baseline` points."""
    v = x.to_numpy(float)
    mu, sd = np.mean(v[:baseline]), np.std(v[:baseline], ddof=1)
    z = np.empty_like(v)
    z[0] = mu
    for t in range(1, len(v)):
        z[t] = lam * v[t] + (1 - lam) * z[t - 1]
    k = np.arange(1, len(v) + 1)
    width = L * sd * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * k)))
    out = pd.DataFrame({"period": x.index, "value": v, "ewma": z, "center": mu,
                        "ucl": mu + width, "lcl": mu - width})
    out["signal"] = (out["ewma"] > out["ucl"]) | (out["ewma"] < out["lcl"])
    return out


def cusum(x: pd.Series, k: float = 0.5, h: float = 5.0, baseline: int = 26) -> pd.DataFrame:
    """Tabular CUSUM in standardised units; flags upward and downward shifts."""
    v = x.to_numpy(float)
    mu, sd = np.mean(v[:baseline]), np.std(v[:baseline], ddof=1)
    zt = (v - mu) / sd
    hi = np.zeros_like(zt)
    lo = np.zeros_like(zt)
    for t in range(1, len(zt)):
        hi[t] = max(0.0, hi[t - 1] + zt[t] - k)
        lo[t] = max(0.0, lo[t - 1] - zt[t] - k)
    return pd.DataFrame({"period": x.index, "value": v, "cusum_up": hi, "cusum_down": lo,
                         "signal_up": hi > h, "signal_down": lo > h})
