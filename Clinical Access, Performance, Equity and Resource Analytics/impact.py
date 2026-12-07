"""
Did the nurse-navigator programme work?

Two complementary designs:

1. **Interrupted time series (ITS)** on the monthly median time-to-treatment
   of navigated sites, by segmented regression:

       y_t = b0 + b1*time + b2*post + b3*time_since_launch + e_t

   b2 = immediate level change, b3 = change in slope. Monthly data are
   autocorrelated, so standard errors use Newey-West (HAC) with a Bartlett kernel.

2. **Difference-in-differences (DiD)** at the patient level, using
   non-navigated disease sites as the comparison group:

       y_i = a + g*navigated_site + d*post + tau*(navigated_site x post) + site FE + e_i

   tau is the effect estimate. Its standard errors are clustered by month of referral.

Both are implemented with plain linear algebra (no statsmodels).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class OLSResult:
    names: List[str]
    coef: np.ndarray
    se: np.ndarray
    n: int
    r2: float
    se_type: str

    def table(self) -> pd.DataFrame:
        t = self.coef / self.se
        dof = max(self.n - len(self.coef), 1)
        p = 2 * stats.t.sf(np.abs(t), dof)
        crit = stats.t.ppf(0.975, dof)
        return pd.DataFrame({"term": self.names, "estimate": self.coef, "std_error": self.se,
                             "ci_low": self.coef - crit * self.se, "ci_high": self.coef + crit * self.se,
                             "t": t, "p_value": p})

    def get(self, name: str) -> Dict[str, float]:
        row = self.table().set_index("term").loc[name]
        return row.to_dict()


def ols(X: np.ndarray, y: np.ndarray, names: List[str], se_type: str = "classic",
        maxlags: int = 3, clusters: Optional[np.ndarray] = None) -> OLSResult:
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    r2 = 1 - (u @ u) / np.sum((y - y.mean()) ** 2)

    if se_type == "classic":
        cov = XtX_inv * (u @ u) / max(n - k, 1)
    elif se_type == "hac":
        # Newey-West with Bartlett weights
        Xu = X * u[:, None]
        S = Xu.T @ Xu
        for lag in range(1, maxlags + 1):
            w = 1 - lag / (maxlags + 1)
            G = Xu[lag:].T @ Xu[:-lag]
            S += w * (G + G.T)
        cov = XtX_inv @ S @ XtX_inv
    elif se_type == "cluster":
        if clusters is None:
            raise ValueError("clusters required")
        meat = np.zeros((k, k))
        groups = pd.Series(np.arange(n)).groupby(np.asarray(clusters)).indices
        for idx in groups.values():
            s = X[idx].T @ u[idx]
            meat += np.outer(s, s)
        G = len(groups)
        adj = G / (G - 1) * (n - 1) / (n - k)
        cov = adj * XtX_inv @ meat @ XtX_inv
    else:
        raise ValueError(se_type)
    return OLSResult(names, beta, np.sqrt(np.diag(cov)), n, float(r2), se_type)


def monthly_series(df: pd.DataFrame, value: str, date_col: str = "referral_date",
                   stat: str = "median") -> pd.Series:
    g = df.groupby(df[date_col].dt.to_period("M"))[value]
    return getattr(g, stat)()


def interrupted_time_series(series: pd.Series, launch: pd.Period, maxlags: int = 3) -> Dict:
    y = series.to_numpy(float)
    periods = series.index
    time = np.arange(len(y), dtype=float)
    post = np.array([p >= launch for p in periods], dtype=float)
    first_post = int(np.argmax(post)) if post.any() else len(y)
    since = np.where(post == 1, time - first_post, 0.0)
    X = np.column_stack([np.ones_like(time), time, post, since])
    res = ols(X, y, ["intercept", "pre_trend", "level_change", "slope_change"], "hac", maxlags)

    # counterfactual: extend the pre-launch line
    cf = res.coef[0] + res.coef[1] * time
    fitted = X @ res.coef
    return {"result": res, "periods": periods, "observed": y, "fitted": fitted, "counterfactual": cf,
            "post": post.astype(bool)}


def diff_in_diff(df: pd.DataFrame, outcome: str, treated_col: str, post_col: str,
                 fe_col: Optional[str] = None, cluster_col: Optional[str] = None) -> OLSResult:
    d = df.dropna(subset=[outcome]).copy()
    cols = [np.ones(len(d)), d[treated_col].to_numpy(float), d[post_col].to_numpy(float),
            (d[treated_col] * d[post_col]).to_numpy(float)]
    names = ["intercept", "treated_group", "post_period", "DiD_effect"]
    if fe_col:
        levels = sorted(d[fe_col].unique())
        # drop one level per treatment arm to avoid collinearity with treated_group
        drop = {d.loc[d[treated_col] == 1, fe_col].iloc[0], d.loc[d[treated_col] == 0, fe_col].iloc[0]}
        for lv in levels:
            if lv in drop:
                continue
            cols.append((d[fe_col] == lv).to_numpy(float))
            names.append(f"FE[{lv}]")
    X = np.column_stack(cols)
    clusters = d[cluster_col].astype(str).to_numpy() if cluster_col else None
    return ols(X, d[outcome].to_numpy(float), names, "cluster" if cluster_col else "classic",
               clusters=clusters)
