"""
Data-quality checks that run before any metric is computed.



"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Tuple

import pandas as pd


@dataclass
class Rule:
    name: str
    severity: str
    description: str
    check: Callable[[pd.DataFrame], pd.Series]    # returns a boolean mask of *bad* rows


@dataclass
class RuleResult:
    rule: Rule
    n_bad: int
    pct_bad: float
    examples: List[str] = field(default_factory=list)


def _before(a: str, b: str) -> Callable[[pd.DataFrame], pd.Series]:
    """Row is bad when both dates exist and b is earlier than a."""
    return lambda df: df[a].notna() & df[b].notna() & (df[b] < df[a])


REFERRAL_RULES: List[Rule] = [
    Rule("required_fields", "ERROR", "patient_id, referral_date and disease_site must be present",
         lambda df: df[["patient_id", "referral_date", "disease_site"]].isna().any(axis=1)),
    Rule("duplicate_rows", "ERROR", "exact duplicate records (double interface feed)",
         lambda df: df.duplicated(keep="first")),
    Rule("duplicate_patient_id", "WARN", "patient_id appears on more than one distinct referral",
         lambda df: df.drop_duplicates().duplicated("patient_id", keep=False).reindex(df.index, fill_value=False)
         & ~df.duplicated(keep="first")),
    Rule("visit_before_referral", "ERROR", "first visit dated before the referral",
         _before("referral_date", "first_visit_date")),
    Rule("board_before_visit", "WARN", "tumor board dated before the first visit",
         _before("first_visit_date", "tumor_board_date")),
    Rule("treatment_before_visit", "ERROR", "treatment start before the first visit",
         _before("first_visit_date", "treatment_start_date")),
    Rule("implausible_age", "ERROR", "age outside 0-110",
         lambda df: df["age"].notna() & ~df["age"].between(0, 110)),
    Rule("missing_distance", "INFO", "travel distance not geocoded",
         lambda df: df["distance_miles"].isna()),
    Rule("very_long_wait", "WARN", "more than 180 days from referral to treatment",
         lambda df: (df["treatment_start_date"] - df["referral_date"]).dt.days > 180),
]

APPOINTMENT_RULES: List[Rule] = [
    Rule("unknown_status", "ERROR", "status not in Completed / No-show / Late cancel",
         lambda df: ~df["status"].isin(["Completed", "No-show", "Late cancel"])),
    Rule("weekend_appointment", "WARN", "clinic appointment on a weekend",
         lambda df: df["appointment_date"].dt.weekday >= 5),
    Rule("negative_lead_time", "ERROR", "lead time below zero",
         lambda df: df["lead_time_days"] < 0),
]


def run_rules(df: pd.DataFrame, rules: List[Rule], id_col: str) -> List[RuleResult]:
    out = []
    for r in rules:
        mask = r.check(df).fillna(False).astype(bool)
        bad = df.loc[mask, id_col].astype(str).head(5).tolist()
        out.append(RuleResult(r, int(mask.sum()), 100.0 * float(mask.mean()) if len(df) else 0.0, bad))
    return out


def clean(df: pd.DataFrame, rules: List[Rule]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Drop rows that fail any ERROR rule. Returns (clean, rejected)."""
    bad = pd.Series(False, index=df.index)
    for r in rules:
        if r.severity == "ERROR":
            bad |= r.check(df).fillna(False).astype(bool)
    return df.loc[~bad].copy(), df.loc[bad].copy()


def report_table(results: List[RuleResult]) -> pd.DataFrame:
    return pd.DataFrame([{
        "rule": r.rule.name, "severity": r.rule.severity, "rows_flagged": r.n_bad,
        "pct": round(r.pct_bad, 2), "description": r.rule.description,
        "examples": ", ".join(r.examples),
    } for r in results])


def completeness(df: pd.DataFrame) -> pd.DataFrame:
    return (df.notna().mean() * 100).round(1).rename("pct_complete").reset_index().rename(
        columns={"index": "column"})
