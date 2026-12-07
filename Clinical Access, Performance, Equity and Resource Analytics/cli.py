"""
CareAccess Analytics command line.

    python -m careaccess generate --out data
    python -m careaccess validate --data data
    python -m careaccess analyze  --data data --out outputs
    python -m careaccess demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

from . import __version__, quality
from .pipeline import load, run
from .report import render



def _rule(t=""):
    print(f"\n── {t} " + "─" * max(0, 70 - len(t)))


def cmd_generate(args) -> int:
    from .synth import generate
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref, appts, clinics = generate(seed=args.seed)
    ref.to_csv(out / "referrals.csv", index=False, date_format="%Y-%m-%d")
    appts.to_csv(out / "appointments.csv", index=False, date_format="%Y-%m-%d")
    clinics.to_csv(out / "clinics.csv", index=False)
    print(f"wrote {len(ref):,} referrals, {len(appts):,} appointments, {len(clinics)} clinics to {out}/")
    return 0


def cmd_validate(args) -> int:
    raw = load(args.data)
    _rule("Referral rules")
    t = quality.report_table(quality.run_rules(raw["referrals"], quality.REFERRAL_RULES, "patient_id"))
    print(t[["severity", "rule", "rows_flagged", "pct", "examples"]].to_string(index=False))
    _rule("Appointment rules")
    t2 = quality.report_table(quality.run_rules(raw["appointments"], quality.APPOINTMENT_RULES, "appointment_id"))
    print(t2[["severity", "rule", "rows_flagged", "pct"]].to_string(index=False))
    _rule("Completeness (referrals)")
    print(quality.completeness(raw["referrals"]).to_string(index=False))
    errors = int(t.loc[t.severity == "ERROR", "rows_flagged"].sum())
    print(f"\n{errors} referral rows will be excluded by ERROR rules.")
    return 0


def cmd_analyze(args) -> int:
    out = Path(args.out)
    _rule("Running analysis")
    R = run(args.data, data_cut=args.cut, launch=args.launch)
    n = R.numbers

    _rule("Headline")
    rows = [("New patients", f"{int(n['patients']):,}"),
            ("Median days referral → first visit", f"{n['median_days_referral_to_visit']:.0f}"),
            ("Median days referral → treatment (KM)", f"{n['median_days_referral_to_treatment_km']:.0f}"),
            ("Treated within 30 d of first visit", f"{n['pct_treated_within_30d_of_visit']:.1f} %"),
            ("Follow-up no-show rate", f"{n['followup_no_show_pct']:.1f} %"),
            ("Navigator effect (DiD)", f"{n['did_effect_days']:+.1f} d  [{n['did_ci_low']:+.1f}, {n['did_ci_high']:+.1f}]"),
            ("Referrals forecast, next 4 weeks", f"{n['forecast_next_4w']:,.0f}"),
            ("Backtest MAPE  HW / seasonal-naive", f"{n['hw_mape']:.1f} % / {n['naive_mape']:.1f} %"),
            ("Extra visits/yr from overbooking", f"{n['overbooking_extra_visits']:,.0f}")]
    for k, v in rows:
        print(f"  {k:<40} {v}")

    _rule("Access by disease site")
    print(R.tables["by_site"].round(1).to_string(index=False))
    _rule("Cox model: hazard of starting treatment")
    print(R.tables["cox"][["covariate", "hazard_ratio", "hr_lower", "hr_upper", "p_value"]]
          .round(3).to_string(index=False))
    _rule("Equity: first visit → treatment, by payer")
    print(R.tables["equity_payer"].round(2).to_string(index=False))
    _rule("Interrupted time series (navigated sites)")
    print(R.tables["its"].round(3).to_string(index=False))
    _rule("Overbooking recommendation")
    print(R.tables["overbooking"].to_string(index=False))

    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name, df in R.tables.items():
        df.to_csv(tables / f"{name}.csv", index=False)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for name, fig in list(R.figures.items()):
        fig.savefig(figs / f"{name}.png", dpi=140, bbox_inches="tight", facecolor="white")
    path = render(R, out / "careaccess_report.html")
    _rule("Done")
    print(f"HTML dashboard: {path}\nTables: {tables}/\nFigures: {figs}/")
    return 0


def cmd_demo(args) -> int:
    print(BANNER.format(v=__version__))
    if not (Path(args.data) / "referrals.csv").exists():
        cmd_generate(argparse.Namespace(out=args.data, seed=2024))
    return cmd_analyze(argparse.Namespace(data=args.data, out=args.out, cut="2026-06-30", launch="2025-04"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="careaccess", description="Cancer-center operations analytics.")
    p.add_argument("--version", action="version", version=f"careaccess {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("generate", help="create synthetic sample data")
    sp.add_argument("--out", default="data")
    sp.add_argument("--seed", type=int, default=2024)
    sp.set_defaults(func=cmd_generate)

    sp = sub.add_parser("validate", help="run data-quality rules only")
    sp.add_argument("--data", default="data")
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser("analyze", help="full analysis + HTML dashboard")
    sp.add_argument("--data", default="data")
    sp.add_argument("--out", default="outputs")
    sp.add_argument("--cut", default=None, help="data-cut date, default = last referral date")
    sp.add_argument("--launch", default="2025-04", help="programme launch month (YYYY-MM)")
    sp.set_defaults(func=cmd_analyze)

    sp = sub.add_parser("demo", help="generate data if needed, then analyze")
    sp.add_argument("--data", default="data")
    sp.add_argument("--out", default="outputs")
    sp.set_defaults(func=cmd_demo)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    pd.set_option("display.width", 160)
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
