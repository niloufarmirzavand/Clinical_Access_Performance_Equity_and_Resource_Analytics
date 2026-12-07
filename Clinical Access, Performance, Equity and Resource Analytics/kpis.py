"""
Operational KPIs and two decision tools built on top of them.

KPIs
    * access: referral -> first visit, referral -> treatment (KM-based, censoring-aware)
    * throughput: monthly new patients and treatment starts by disease site
    * clinic performance: no-show and late-cancel rates, slot utilisation

Decision tools
    * `equity_gaps`     - wait-time gaps by payer and travel distance, with
                          bootstrap confidence intervals
    * `overbooking_plan` - how many extra slots per clinic session maximise
                          expected patients seen once no-shows are allowed for,
                          with a penalty for overtime
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .survival import kaplan_meier, km_median

TARGET_DAYS = 30           # access goal: first treatment within 30 days of the first visit


def add_intervals(ref: pd.DataFrame, data_cut: pd.Timestamp) -> pd.DataFrame:
    """Durations (days) and event flags for each step of the journey."""
    d = ref.copy()
    d["days_to_visit"] = (d["first_visit_date"] - d["referral_date"]).dt.days
    d["visit_to_treatment"] = (d["treatment_start_date"] - d["first_visit_date"]).dt.days
    end = d["treatment_start_date"].fillna(d["last_contact_date"]).fillna(data_cut)
    d["tt_duration"] = (end - d["referral_date"]).dt.days.clip(lower=0)
    d["tt_event"] = d["treatment_start_date"].notna().astype(int)
    d["ref_month"] = d["referral_date"].dt.to_period("M")
    d["distance_band"] = pd.cut(d["distance_miles"], [0, 25, 75, 150, np.inf],
                                labels=["<25 mi", "25-75 mi", "75-150 mi", "150+ mi"])
    return d


def headline(ref: pd.DataFrame, appts: pd.DataFrame) -> Dict[str, float]:
    km = kaplan_meier(ref["tt_duration"], ref["tt_event"])
    med = km_median(km)
    started = ref[ref["tt_event"] == 1]
    within = (started["visit_to_treatment"] <= TARGET_DAYS).mean()
    fu = appts[appts["appointment_type"] == "Follow-up"]
    return {
        "patients": int(len(ref)),
        "treatment_starts": int(ref["tt_event"].sum()),
        "median_days_referral_to_visit": float(ref["days_to_visit"].median()),
        "median_days_referral_to_treatment_km": med["median"],
        "pct_treated_within_30d_of_visit": float(100 * within),
        "pct_started_by_day_60_km": float(100 * km.cumulative_incidence(60)),
        "followup_no_show_pct": float(100 * (fu["status"] == "No-show").mean()),
        "late_cancel_pct": float(100 * (fu["status"] == "Late cancel").mean()),
    }


def by_site(ref: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for site, g in ref.groupby("disease_site"):
        km = kaplan_meier(g["tt_duration"], g["tt_event"])
        med = km_median(km)
        st = g[g["tt_event"] == 1]
        rows.append({"disease_site": site, "patients": len(g),
                     "median_ref_to_visit": g["days_to_visit"].median(),
                     "median_ref_to_tx_km": med["median"],
                     "ci_low": med["lower"], "ci_high": med["upper"],
                     "pct_within_30d_visit_to_tx": 100 * (st["visit_to_treatment"] <= TARGET_DAYS).mean(),
                     "pct_started_by_60d": 100 * km.cumulative_incidence(60)})
    return pd.DataFrame(rows).sort_values("median_ref_to_tx_km", ascending=False).reset_index(drop=True)


def monthly_volume(ref: pd.DataFrame) -> pd.DataFrame:
    v = ref.groupby(["ref_month", "disease_site"]).size().unstack(fill_value=0)
    v.index = v.index.to_timestamp()
    return v


def clinic_performance(appts: pd.DataFrame, clinics: pd.DataFrame) -> pd.DataFrame:
    a = appts.copy()
    days = a.groupby("clinic")["appointment_date"].nunique()
    agg = a.groupby("clinic").agg(
        appointments=("appointment_id", "size"),
        completed=("status", lambda s: (s == "Completed").sum()),
    )
    # miss rates on follow-ups only: new-patient visits in this extract are completed by construction
    fu = a[a["appointment_type"] == "Follow-up"].groupby("clinic")["status"]
    agg["no_show_pct"] = fu.apply(lambda s: 100 * (s == "No-show").mean())
    agg["late_cancel_pct"] = fu.apply(lambda s: 100 * (s == "Late cancel").mean())
    agg = agg.join(clinics.set_index("clinic")[["daily_total_slots"]])
    agg["clinic_days"] = days
    agg["booked_per_day"] = agg["appointments"] / agg["clinic_days"]
    agg["seen_per_day"] = agg["completed"] / agg["clinic_days"]
    agg["slot_fill_pct"] = 100 * agg["booked_per_day"] / agg["daily_total_slots"]
    agg["seen_vs_capacity_pct"] = 100 * agg["seen_per_day"] / agg["daily_total_slots"]
    return agg.reset_index().sort_values("no_show_pct", ascending=False)


# --------------------------------------------------------------------------
# Equity
# --------------------------------------------------------------------------
def _boot_median_diff(a: np.ndarray, b: np.ndarray, n_boot: int, rng) -> tuple:
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b)))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def equity_gaps(ref: pd.DataFrame, column: str, reference: str, value: str = "visit_to_treatment",
                n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Median wait per group vs. a reference group with 95 % bootstrap CIs,
    plus a Mann-Whitney test. Restricted to patients who started treatment."""
    rng = np.random.default_rng(seed)
    d = ref[ref["tt_event"] == 1].dropna(subset=[value, column])
    ref_vals = d.loc[d[column] == reference, value].to_numpy(float)
    rows = []
    for grp, g in d.groupby(column, observed=True):
        vals = g[value].to_numpy(float)
        lo, hi = _boot_median_diff(vals, ref_vals, n_boot, rng) if grp != reference else (0.0, 0.0)
        p = stats.mannwhitneyu(vals, ref_vals).pvalue if grp != reference else np.nan
        rows.append({column: grp, "n": len(vals), "median_days": float(np.median(vals)),
                     "gap_vs_ref": float(np.median(vals) - np.median(ref_vals)),
                     "gap_ci_low": lo, "gap_ci_high": hi, "p_value": p,
                     "pct_within_target": 100 * float(np.mean(vals <= TARGET_DAYS))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Overbooking
# --------------------------------------------------------------------------
def overbooking_plan(appts: pd.DataFrame, clinics: pd.DataFrame, overtime_cost: float = 1.5,
                     idle_cost: float = 1.0, max_extra: int = 8) -> pd.DataFrame:
    """Choose extra bookings per clinic day.

    With N slots, b extra bookings and show probability p, arrivals are
    Binomial(N + b, p). The expected cost is

        idle_cost * E[(N - A)+]  +  overtime_cost * E[(A - N)+]

    and we pick the b that minimises it. It's a newsvendor-style trade-off:
    an empty slot wastes a scarce oncology visit, and an extra patient means overtime.
    """
    fu = appts[appts["appointment_type"] == "Follow-up"]
    show = fu.groupby("clinic")["status"].apply(lambda s: (s == "Completed").mean())
    rows = []
    for _, c in clinics.iterrows():
        N = int(c["daily_total_slots"])
        p = float(show.get(c["clinic"], 0.9))
        best = None
        for b in range(0, max_extra + 1):
            k = np.arange(0, N + b + 1)
            pmf = stats.binom.pmf(k, N + b, p)
            idle = np.sum(pmf * np.maximum(N - k, 0))
            over = np.sum(pmf * np.maximum(k - N, 0))
            cost = idle_cost * idle + overtime_cost * over
            if best is None or cost < best[0]:
                best = (cost, b, idle, over)
        base_idle = np.sum(stats.binom.pmf(np.arange(N + 1), N, p) * (N - np.arange(N + 1)))
        rows.append({"clinic": c["clinic"], "slots": N, "show_rate": round(p, 3),
                     "recommended_extra": best[1], "expected_idle_slots": round(best[2], 2),
                     "expected_overtime_patients": round(best[3], 2),
                     "idle_slots_without_overbooking": round(base_idle, 2),
                     "extra_visits_per_year": round((base_idle - best[2]) * 250, 0)})
    return pd.DataFrame(rows).sort_values("extra_visits_per_year", ascending=False).reset_index(drop=True)
