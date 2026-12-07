"""
Synthetic cancer-center operations data.

Three tables, shaped like a typical EHR / scheduling extract:

    referrals.csv     one row per new patient: referral -> first visit ->
                      tumor board -> first treatment (or censoring)
    appointments.csv  every clinic appointment with its outcome
    clinics.csv       clinic capacity

Signals deliberately planted so the analytics have something real to find:

* Payer and distance effects on time-to-treatment and on no-shows.
* A nurse-navigator programme launched on 2025-04-01 for GI and thoracic
  patients, shortening the referral->visit and workup steps by ~30 %.
  Other disease sites act as a natural comparison group.
* Weekly seasonality in referrals (Mondays busiest), a holiday dip, a breast
  awareness bump every October and slow growth over time.
* A short referral surge in early 2026 (a community practice closes), which
  the anomaly detector should catch.
* Messy-data artefacts for the quality module: a few duplicated rows, a few
  impossible date orders, and missing values.

Everything is simulated. No real patients, clinics or institutions are represented.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, Tuple

import numpy as np
import pandas as pd

START = date(2024, 1, 1)
DATA_CUT = date(2026, 6, 30)
NAVIGATOR_LAUNCH = date(2025, 4, 1)
NAVIGATED_SITES = {"GI", "Thoracic"}

SITES = {
    #             share  consult  workup  to_tx  clinic                   slots/day
    "Breast":    (0.24,  6.0,     7.0,    9.0,   "Breast Center",          46),
    "GI":        (0.16,  9.0,     11.0,   12.0,  "GI Oncology",            34),
    "Thoracic":  (0.11,  8.0,     12.0,   12.0,  "Thoracic Center",        24),
    "GU":        (0.14,  8.0,     9.0,    14.0,  "Genitourinary Center",   30),
    "Head&Neck": (0.07,  9.0,     10.0,   14.0,  "Head & Neck Center",     16),
    "Heme":      (0.12,  4.0,     6.0,    5.0,   "Hematology Clinic",      30),
    "Gyn":       (0.09,  7.0,     8.0,    11.0,  "Gynecologic Oncology",   20),
    "Melanoma":  (0.07,  7.0,     6.0,    10.0,  "Melanoma & Skin Center", 14),
}
PAYERS = {"Commercial": 0.48, "Medicare": 0.34, "Medicaid": 0.12, "Uninsured": 0.06}
PAYER_DELAY = {"Commercial": 0.0, "Medicare": 1.0, "Medicaid": 5.0, "Uninsured": 8.0}
MODALITY = {
    "Breast": [("Surgery", 0.55), ("Chemotherapy", 0.35), ("Radiation", 0.10)],
    "GI": [("Surgery", 0.40), ("Chemotherapy", 0.50), ("Radiation", 0.10)],
    "Thoracic": [("Surgery", 0.30), ("Chemotherapy", 0.25), ("Immunotherapy", 0.25), ("Radiation", 0.20)],
    "GU": [("Surgery", 0.55), ("Radiation", 0.30), ("Systemic", 0.15)],
    "Head&Neck": [("Surgery", 0.45), ("Radiation", 0.45), ("Chemotherapy", 0.10)],
    "Heme": [("Chemotherapy", 0.85), ("Immunotherapy", 0.15)],
    "Gyn": [("Surgery", 0.65), ("Chemotherapy", 0.25), ("Radiation", 0.10)],
    "Melanoma": [("Surgery", 0.60), ("Immunotherapy", 0.40)],
}
MODALITY_DELAY = {"Surgery": 6.0, "Radiation": 5.0, "Chemotherapy": 0.0, "Immunotherapy": 1.0, "Systemic": 0.0}
DOW_FACTOR = np.array([1.30, 1.05, 1.00, 0.95, 0.70])          # Mon..Fri


def _holidays(year: int):
    return {date(year, 1, 1), date(year, 7, 4), date(year, 12, 25), date(year, 12, 24),
            date(year, 11, 27) if year == 2025 else date(year, 11, 28), date(year, 5, 27)}


HOLIDAYS = set().union(*[_holidays(y) for y in (2024, 2025, 2026)])


def _add_workdays(d: date, n: float) -> date:
    """Move forward ~n working days (fractional n rounds)."""
    n = int(round(max(n, 0)))
    while n > 0:
        d += timedelta(days=1)
        if d.weekday() < 5 and d not in HOLIDAYS:
            n -= 1
    return d


def daily_referral_rate(d: date) -> float:
    if d.weekday() >= 5 or d in HOLIDAYS:
        return 0.0
    years = (d - START).days / 365.25
    rate = 13.0 * (1.06 ** years) * DOW_FACTOR[d.weekday()]
    if d.month == 12 and d.day >= 18:
        rate *= 0.6
    if date(2026, 2, 2) <= d <= date(2026, 2, 27):        # community practice closure
        rate *= 1.45
    return rate


def generate(seed: int = 2024) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    site_names = list(SITES)
    site_p = np.array([SITES[s][0] for s in site_names])
    payer_names = list(PAYERS)
    payer_p = np.array(list(PAYERS.values()))

    ref_rows = []
    pid = 0
    d = START
    while d <= DATA_CUT:
        lam = daily_referral_rate(d)
        for _ in range(rng.poisson(lam) if lam > 0 else 0):
            pid += 1
            p = site_p.copy()
            if d.month == 10:                               # awareness month
                p[site_names.index("Breast")] *= 1.35
            site = site_names[rng.choice(len(site_names), p=p / p.sum())]
            ref_rows.append(_patient(rng, pid, d, site, payer_names, payer_p))
        d += timedelta(days=1)
    referrals = pd.DataFrame(ref_rows)
    appointments = _appointments(rng, referrals)
    clinics = _clinic_capacity(appointments)
    for c in ("referral_date", "first_visit_date", "tumor_board_date", "treatment_start_date",
              "last_contact_date"):
        referrals[c] = pd.to_datetime(referrals[c])
    appointments["appointment_date"] = pd.to_datetime(appointments["appointment_date"])
    referrals = _inject_quality_issues(rng, referrals)
    return referrals, appointments, clinics


def _patient(rng, pid, ref_date, site, payer_names, payer_p) -> Dict:
    share, consult, workup, to_tx, clinic, _ = SITES[site]
    age = int(np.clip(rng.normal(62 if site not in ("Breast", "Heme") else 57, 13), 18, 95))
    payer = payer_names[rng.choice(len(payer_names), p=payer_p)]
    if age >= 66 and rng.random() < 0.75:
        payer = "Medicare"
    distance = float(np.clip(rng.lognormal(np.log(32), 0.85), 1, 600))
    source = rng.choice(["Internal", "Community physician", "Self-referral"], p=[0.25, 0.62, 0.13])

    navigated = site in NAVIGATED_SITES and ref_date >= NAVIGATOR_LAUNCH
    nav_factor = 0.68 if navigated else 1.0
    dist_delay = 0.025 * min(distance, 300)

    lag1 = rng.gamma(2.2, (consult + PAYER_DELAY[payer] + dist_delay) / 2.2) * nav_factor
    lag2 = rng.gamma(2.5, (workup + 0.4 * PAYER_DELAY[payer]) / 2.5) * (0.75 if navigated else 1.0)
    mod_opts = MODALITY[site]
    modality = mod_opts[rng.choice(len(mod_opts), p=[m[1] for m in mod_opts])][0]
    lag3 = rng.gamma(2.0, (to_tx + MODALITY_DELAY[modality]) / 2.0)

    first_visit = _add_workdays(ref_date, 1 + lag1)
    board = _add_workdays(first_visit, 1 + lag2)
    tx = _add_workdays(board, 1 + lag3)

    # some patients go elsewhere, choose surveillance or hospice -> censored
    leaves = rng.random() < 0.06 + 0.04 * (payer == "Uninsured") + 0.03 * (distance > 150)
    row = {
        "patient_id": f"P{pid:06d}",
        "referral_date": ref_date,
        "disease_site": site,
        "clinic": clinic,
        "age": age,
        "sex": "F" if site in ("Breast", "Gyn") or (site != "GU" and rng.random() < 0.48) else "M",
        "payer": payer,
        "distance_miles": round(distance, 1),
        "referral_source": source,
        "navigator_enrolled": int(navigated and rng.random() < 0.9),
        "first_visit_date": first_visit,
        "tumor_board_date": board if rng.random() > 0.12 or site == "Heme" else pd.NaT,
        "treatment_start_date": tx,
        "first_modality": modality,
        "last_contact_date": tx,
    }
    if leaves:
        cut = _add_workdays(first_visit, rng.integers(0, 15))
        row["treatment_start_date"] = pd.NaT
        row["first_modality"] = None
        row["last_contact_date"] = cut
    for k in ("first_visit_date", "tumor_board_date", "treatment_start_date", "last_contact_date"):
        v = row[k]
        if isinstance(v, date) and not pd.isna(v) and v > DATA_CUT:
            row[k] = pd.NaT
            if k == "treatment_start_date":
                row["first_modality"] = None
    if pd.isna(row["last_contact_date"]):
        row["last_contact_date"] = DATA_CUT
    return row


def _appointments(rng, referrals: pd.DataFrame) -> pd.DataFrame:
    rows = []
    aid = 0
    for r in referrals.itertuples(index=False):
        if pd.isna(r.first_visit_date):
            continue
        n_follow = int(rng.integers(1, 6))
        visits = [(r.first_visit_date, "New patient", (r.first_visit_date - r.referral_date).days)]
        d = r.first_visit_date
        for _ in range(n_follow):
            gap = int(rng.integers(7, 35))
            d = d + timedelta(days=gap)
            while d.weekday() >= 5 or d in HOLIDAYS:
                d += timedelta(days=1)
            if d > DATA_CUT:
                break
            visits.append((d, "Follow-up", gap))
        for vd, vtype, lead in visits:
            aid += 1
            z = (-3.1 + 0.55 * (r.payer == "Medicaid") + 0.9 * (r.payer == "Uninsured")
                 + 0.004 * min(r.distance_miles, 300) + 0.025 * lead
                 + (0.35 if vtype == "Follow-up" else -0.6) + 0.25 * (vd.weekday() == 0)
                 + 0.3 * (vd.month in (12, 1)) - 0.012 * (r.age - 60))
            p_ns = 1 / (1 + np.exp(-z))
            u = rng.random()
            status = "No-show" if u < p_ns else ("Late cancel" if u < p_ns + 0.04 else "Completed")
            if vtype == "New patient":
                status = "Completed"   # the first-visit date in referrals is the completed visit
            rows.append({"appointment_id": f"A{aid:07d}", "patient_id": r.patient_id, "clinic": r.clinic,
                         "appointment_date": vd, "appointment_type": vtype, "lead_time_days": int(lead),
                         "status": status})
    return pd.DataFrame(rows)


def _clinic_capacity(appts: pd.DataFrame) -> pd.DataFrame:
    """Template capacity per clinic: roughly the average day's bookings, the way
    clinic templates usually end up after a few rounds of adjustment."""
    rows = []
    site_of = {v[4]: k for k, v in SITES.items()}
    daily = appts.groupby(["clinic", "appointment_date"]).size()
    for clinic, counts in daily.groupby(level=0):
        total = int(round(counts.mean() * 1.02))
        rows.append({"clinic": clinic, "disease_site": site_of[clinic],
                     "sessions_per_week": 10, "daily_total_slots": total})
    return pd.DataFrame(rows)


def _inject_quality_issues(rng, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    # 1) exact duplicate rows from a double interface feed
    dup = df.sample(12, random_state=int(rng.integers(1e9)))
    # 2) a handful of first visits keyed before the referral date
    bad = rng.choice(n, 7, replace=False)
    df.loc[bad, "first_visit_date"] = df.loc[bad, "referral_date"] - pd.to_timedelta(3, unit="D")
    # 3) missing distance / implausible age
    df.loc[rng.choice(n, 40, replace=False), "distance_miles"] = np.nan
    df.loc[rng.choice(n, 3, replace=False), "age"] = 142
    df = pd.concat([df, dup], ignore_index=True)
    return df.sort_values(["referral_date", "patient_id"]).reset_index(drop=True)
