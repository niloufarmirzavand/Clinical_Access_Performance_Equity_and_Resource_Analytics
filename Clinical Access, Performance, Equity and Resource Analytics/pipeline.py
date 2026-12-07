"""
End-to-end analysis: load -> validate -> clean -> analyse -> results dict.

Kept separate from the CLI and the HTML renderer so it can be called from a
notebook or a scheduled job and the results inspected directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import kpis, plots, quality
from .forecast import HoltWinters, cusum, ewma_control, rolling_origin_backtest
from .impact import diff_in_diff, interrupted_time_series, monthly_series
from .survival import CoxPH, design_matrix, kaplan_meier, km_median, logrank_test

DATE_COLS = ["referral_date", "first_visit_date", "tumor_board_date", "treatment_start_date",
             "last_contact_date"]


@dataclass
class Results:
    data_cut: pd.Timestamp
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    numbers: Dict[str, float] = field(default_factory=dict)
    figures: Dict[str, object] = field(default_factory=dict)
    text: Dict[str, str] = field(default_factory=dict)


def load(data_dir) -> Dict[str, pd.DataFrame]:
    d = Path(data_dir)
    ref = pd.read_csv(d / "referrals.csv", parse_dates=DATE_COLS)
    appts = pd.read_csv(d / "appointments.csv", parse_dates=["appointment_date"])
    clinics = pd.read_csv(d / "clinics.csv")
    return {"referrals": ref, "appointments": appts, "clinics": clinics}


def run(data_dir, data_cut: Optional[str] = None, launch: str = "2025-04",
        navigated_sites=("GI", "Thoracic"), verbose: bool = True) -> Results:
    raw = load(data_dir)
    cut = pd.Timestamp(data_cut) if data_cut else raw["referrals"]["referral_date"].max()
    R = Results(cut)
    log = print if verbose else (lambda *a, **k: None)

    # ---------------------------------------------------------- data quality
    rq = quality.run_rules(raw["referrals"], quality.REFERRAL_RULES, "patient_id")
    aq = quality.run_rules(raw["appointments"], quality.APPOINTMENT_RULES, "appointment_id")
    R.tables["quality"] = pd.concat([quality.report_table(rq).assign(table="referrals"),
                                     quality.report_table(aq).assign(table="appointments")])
    ref, rejected = quality.clean(raw["referrals"], quality.REFERRAL_RULES)
    appts, _ = quality.clean(raw["appointments"], quality.APPOINTMENT_RULES)
    R.numbers["rows_raw"] = len(raw["referrals"])
    R.numbers["rows_rejected"] = len(rejected)
    log(f"  data quality: {len(rejected)} of {len(raw['referrals']):,} referral rows rejected")

    ref = kpis.add_intervals(ref, cut)
    appts = appts[appts["patient_id"].isin(ref["patient_id"])]

    # --------------------------------------------------------------- KPIs
    R.numbers.update(kpis.headline(ref, appts))
    R.tables["by_site"] = kpis.by_site(ref)
    R.tables["clinics"] = kpis.clinic_performance(appts, raw["clinics"])
    R.figures["site_bars"] = plots.site_bars(R.tables["by_site"])
    R.figures["no_show"] = plots.no_show_bars(R.tables["clinics"])
    log("  KPIs computed")

    # ---------------------------------------------------- survival analysis
    curves = {p: kaplan_meier(g["tt_duration"], g["tt_event"]) for p, g in ref.groupby("payer")}
    R.figures["km_payer"] = plots.km_curves(curves, "Time to first treatment by payer",
                                            "Kaplan-Meier, censoring-aware; shaded = 95 % CI")
    lr = logrank_test(ref["tt_duration"], ref["tt_event"], ref["payer"])
    R.numbers["logrank_payer_chi2"] = lr["chi2"]
    R.numbers["logrank_payer_p"] = lr["p_value"]
    R.tables["km_payer"] = pd.DataFrame([{"payer": k, **km_median(v), "started_by_60d_pct":
                                          100 * v.cumulative_incidence(60)} for k, v in curves.items()])

    cox_df = ref.copy()
    cox_df["age_per_10y"] = cox_df["age"] / 10
    cox_df["distance_per_50mi"] = cox_df["distance_miles"] / 50
    X, names = design_matrix(cox_df, {"payer": "Commercial", "disease_site": "Breast",
                                      "referral_source": "Community physician"},
                             ["age_per_10y", "distance_per_50mi"])
    cox = CoxPH(l2=1e-4).fit(X, cox_df["tt_duration"], cox_df["tt_event"], names)
    R.tables["cox"] = cox.summary()
    R.numbers["cox_concordance"] = cox.concordance(X, cox_df["tt_duration"], cox_df["tt_event"])
    log(f"  survival: log-rank p={lr['p_value']:.2e}, Cox C-index={R.numbers['cox_concordance']:.3f}")

    # ------------------------------------------------------------ equity
    R.tables["equity_payer"] = kpis.equity_gaps(ref, "payer", "Commercial")
    R.tables["equity_distance"] = kpis.equity_gaps(ref, "distance_band", "<25 mi")
    R.figures["equity_payer"] = plots.equity_forest(R.tables["equity_payer"], "payer", "Wait gap by payer")
    R.figures["equity_distance"] = plots.equity_forest(R.tables["equity_distance"], "distance_band",
                                                       "Wait gap by travel distance")

    # ---------------------------------------------- programme evaluation
    mature = ref[ref["referral_date"] <= cut - pd.Timedelta(days=150)].copy()
    nav = mature[mature["disease_site"].isin(navigated_sites) & (mature["tt_event"] == 1)]
    series = monthly_series(nav, "tt_duration")
    its = interrupted_time_series(series, pd.Period(launch, "M"))
    R.tables["its"] = its["result"].table()
    R.figures["its"] = plots.its_plot(its, "Nurse-navigator programme: interrupted time series "
                                      f"({' + '.join(navigated_sites)})", f"launch {launch}")
    post = its["post"]
    R.numbers["its_avg_days_saved"] = float(np.mean(its["counterfactual"][post] - its["fitted"][post]))

    did_df = mature[mature["tt_event"] == 1].copy()
    did_df["treated"] = did_df["disease_site"].isin(navigated_sites).astype(int)
    did_df["post"] = (did_df["ref_month"] >= pd.Period(launch, "M")).astype(int)
    did = diff_in_diff(did_df, "tt_duration", "treated", "post", fe_col="disease_site", cluster_col="ref_month")
    R.tables["did"] = did.table()
    eff = did.get("DiD_effect")
    R.numbers.update({"did_effect_days": eff["estimate"], "did_ci_low": eff["ci_low"],
                      "did_ci_high": eff["ci_high"], "did_p": eff["p_value"]})
    nav_all = mature[mature["disease_site"].isin(navigated_sites)]
    is_post = nav_all["ref_month"] >= pd.Period(launch, "M")
    nav_km = {"Navigated sites, before launch": kaplan_meier(nav_all.loc[~is_post, "tt_duration"],
                                                             nav_all.loc[~is_post, "tt_event"]),
              "Navigated sites, after launch": kaplan_meier(nav_all.loc[is_post, "tt_duration"],
                                                            nav_all.loc[is_post, "tt_event"])}
    R.figures["km_navigator"] = plots.km_curves(nav_km, "Navigated sites: before vs. after launch",
                                                "share of patients who have started treatment")
    log(f"  impact: DiD {eff['estimate']:+.1f} days (95% CI {eff['ci_low']:+.1f} to {eff['ci_high']:+.1f})")

    # ------------------------------------------------- forecasting + SPC
    daily = ref.groupby("referral_date").size()
    workdays = pd.bdate_range(daily.index.min(), cut)
    daily = daily.reindex(workdays, fill_value=0).astype(float)
    daily[daily == 0] = np.nan                        # holidays: clinic closed, not "zero demand"
    weekday = daily.index.weekday.to_numpy()
    hw = HoltWinters(season_length=5).fit(daily.to_numpy(), weekday)
    h = 40
    fc_index = pd.bdate_range(cut + pd.Timedelta(days=1), periods=h)
    fc = hw.forecast(h, n_paths=600, future_index=fc_index.weekday.to_numpy())
    fc["date"] = fc_index
    R.tables["forecast"] = fc
    R.figures["forecast"] = plots.volume_and_forecast(daily, fc, fc_index,
                                                      "New-patient referrals: next 8 weeks")
    bt = rolling_origin_backtest(daily.to_numpy(), 5, 20, n_origins=8, season_index=weekday)
    R.tables["backtest"] = bt
    R.numbers["hw_mape"] = float(bt["MAPE_holt_winters"].mean())
    R.numbers["naive_mape"] = float(bt["MAPE_seasonal_naive"].mean())
    R.numbers["hw_params"] = f"α={hw.fit_.alpha}, β={hw.fit_.beta}, γ={hw.fit_.gamma}"
    R.numbers["forecast_next_4w"] = float(fc["mean"].iloc[:20].sum())

    weekly = ref.set_index("referral_date").resample("W-FRI").size()
    weekly = weekly[weekly.index <= cut]
    ctrl = ewma_control(weekly.iloc[1:], baseline=40)
    R.tables["referral_ewma"] = ctrl
    R.figures["referral_spc"] = plots.control_chart(ctrl, "Weekly referrals: EWMA control chart",
                                                    "referrals / week")
    sig = ctrl[ctrl["signal"]]
    R.text["spc_signals"] = ", ".join(pd.to_datetime(sig["period"]).dt.strftime("%Y-%m-%d").tolist()[:12])
    cs = cusum(weekly.iloc[1:], baseline=40)
    R.tables["referral_cusum"] = cs
    log(f"  forecast: HW MAPE {R.numbers['hw_mape']:.1f}% vs seasonal-naive {R.numbers['naive_mape']:.1f}%; "
        f"{int(ctrl['signal'].sum())} EWMA signal weeks")

    # --------------------------------------------------------- overbooking
    R.tables["overbooking"] = kpis.overbooking_plan(appts, raw["clinics"])
    R.numbers["overbooking_extra_visits"] = float(R.tables["overbooking"]["extra_visits_per_year"].sum())
    return R
