"""Charts for the CareAccess Analytics dashboard. Every function returns a matplotlib Figure."""

from __future__ import annotations

from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .survival import KMResult

INK, MUTED, GRID = "#14213d", "#6c757d", "#e9ecef"
NAVY, ORANGE, TEAL, ROSE, SAND = "#1d3557", "#f77f00", "#2a9d8f", "#e63946", "#e9c46a"
SERIES = ["#1d3557", "#2a9d8f", "#f77f00", "#e63946", "#8338ec", "#e9c46a", "#457b9d", "#6a994e"]


def _style(ax, title=None, note=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#adb5bd")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=16 if note else 6)
    if note:
        ax.text(0, 1.015, note, transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")


def km_curves(curves: Dict[str, KMResult], title: str, note: str = "", horizon: int = 120):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for (name, km), color in zip(curves.items(), SERIES):
        t = np.r_[0, km.times]
        inc = 100 * (1 - np.r_[1, km.survival])
        lo = 100 * (1 - np.r_[1, km.upper])
        hi = 100 * (1 - np.r_[1, km.lower])
        ax.step(t, inc, where="post", color=color, lw=1.8, label=f"{name} (n={km.n:,})")
        ax.fill_between(t, lo, hi, step="post", color=color, alpha=0.12)
    ax.axhline(50, color=MUTED, lw=0.7, ls=":")
    ax.set_xlim(0, horizon), ax.set_ylim(0, 100)
    ax.set_xlabel("Days since referral"), ax.set_ylabel("% started treatment")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax, title, note)
    return fig


def volume_and_forecast(history: pd.Series, fc: pd.DataFrame, fc_index, title: str):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    h = history.iloc[-130:]
    ax.plot(h.index, h.values, color=NAVY, lw=1.1, label="daily referrals")
    ax.plot(h.index, h.rolling(5).mean(), color=NAVY, lw=2.2, alpha=0.35, label="5-day mean")
    ax.plot(fc_index, fc["mean"], color=ORANGE, lw=2, label="forecast")
    ax.fill_between(fc_index, fc["lower"], fc["upper"], color=ORANGE, alpha=0.2, label="80 % interval")
    ax.axvline(h.index[-1], color=MUTED, lw=0.8, ls="--")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    ax.set_ylabel("New referrals / day")
    _style(ax, title, "Holt-Winters, additive day-of-week seasonality, damped trend")
    return fig


def control_chart(ctrl: pd.DataFrame, title: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(10, 3.4))
    x = ctrl["period"]
    ax.plot(x, ctrl["value"], color="#adb5bd", lw=1, marker="o", ms=2.5, label="weekly value")
    ax.plot(x, ctrl["ewma"], color=NAVY, lw=2, label="EWMA")
    ax.plot(x, ctrl["ucl"], color=ROSE, lw=1, ls="--", label="control limits")
    ax.plot(x, ctrl["lcl"], color=ROSE, lw=1, ls="--")
    sig = ctrl[ctrl["signal"]]
    ax.scatter(sig["period"], sig["ewma"], color=ROSE, s=28, zorder=5, label="signal")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    ax.set_ylabel(ylabel)
    _style(ax, title)
    return fig


def its_plot(its: Dict, title: str, launch_label: str):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = its["periods"].to_timestamp()
    post = its["post"]
    ax.scatter(x, its["observed"], color=NAVY, s=18, zorder=3, label="monthly median")
    ax.plot(x[~post], its["fitted"][~post], color=NAVY, lw=2)
    ax.plot(x[post], its["fitted"][post], color=TEAL, lw=2.4, label="fitted after launch")
    ax.plot(x[post], its["counterfactual"][post], color=ORANGE, lw=2, ls="--",
            label="counterfactual (pre-trend continued)")
    ax.fill_between(x[post], its["fitted"][post], its["counterfactual"][post], color=TEAL, alpha=0.12)
    ax.axvline(x[post][0], color=MUTED, ls=":", lw=1)
    ax.text(x[post][0], ax.get_ylim()[1], f"  {launch_label}", fontsize=8, color=MUTED, va="top")
    ax.set_ylabel("Days, referral → treatment")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _style(ax, title, "segmented regression with Newey-West standard errors")
    return fig


def site_bars(site_df: pd.DataFrame):
    d = site_df.sort_values("median_ref_to_tx_km")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(d))
    ax.barh(y, d["median_ref_to_tx_km"], color=TEAL, alpha=0.85)
    ax.errorbar(d["median_ref_to_tx_km"], y,
                xerr=[d["median_ref_to_tx_km"] - d["ci_low"], d["ci_high"] - d["median_ref_to_tx_km"]],
                fmt="none", ecolor=INK, lw=1, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(d["disease_site"])
    for yi, v in zip(y, d["median_ref_to_tx_km"]):
        ax.text(v + 1.5, yi, f"{v:.0f} d", va="center", fontsize=8, color=INK)
    ax.set_xlabel("Median days, referral → first treatment (Kaplan-Meier)")
    _style(ax, "Access by disease site")
    return fig


def equity_forest(gaps: pd.DataFrame, label_col: str, title: str):
    d = gaps.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(d) + 1.2))
    y = np.arange(len(d))[::-1]
    ax.axvline(0, color=MUTED, lw=1)
    colors = [ROSE if (lo > 0) else (TEAL if hi < 0 else NAVY) for lo, hi in zip(d["gap_ci_low"], d["gap_ci_high"])]
    ax.hlines(y, d["gap_ci_low"], d["gap_ci_high"], color=colors, lw=2.5)
    ax.scatter(d["gap_vs_ref"], y, color=colors, s=50, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{g}  (n={n:,})" for g, n in zip(d[label_col], d["n"])], fontsize=8)
    ax.set_xlabel("Difference in median days, first visit → treatment")
    _style(ax, title, "95 % bootstrap CI vs. reference group")
    return fig


def no_show_bars(perf: pd.DataFrame):
    d = perf.sort_values("no_show_pct")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(d["clinic"], d["no_show_pct"], color=NAVY, label="no-show")
    ax.barh(d["clinic"], d["late_cancel_pct"], left=d["no_show_pct"], color=SAND, label="late cancel")
    ax.set_xlabel("% of follow-up appointments")
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    _style(ax, "Missed appointments by clinic")
    return fig
