import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from careaccess import kpis, quality
from careaccess.forecast import HoltWinters, cusum, ewma_control, mape
from careaccess.impact import diff_in_diff, interrupted_time_series, ols
from careaccess.survival import CoxPH, kaplan_meier, km_median, logrank_test

DATA = Path(__file__).resolve().parents[1] / "data"


class TestKaplanMeier(unittest.TestCase):
    def test_textbook_example(self):
        # durations with censoring at 3 and 5
        t = [1, 2, 3, 4, 5, 6]
        e = [1, 1, 0, 1, 0, 1]
        km = kaplan_meier(t, e)
        expected = [5 / 6, 5 / 6 * 4 / 5, 5 / 6 * 4 / 5 * 2 / 3, 0.0]
        np.testing.assert_allclose(km.survival, expected)
        self.assertEqual(list(km.times), [1, 2, 4, 6])
        self.assertTrue(np.all(km.lower <= km.survival + 1e-12))

    def test_no_censoring_matches_empirical(self):
        rng = np.random.default_rng(0)
        d = rng.exponential(10, 500).round(1)
        km = kaplan_meier(d, np.ones(500, int))
        self.assertAlmostEqual(km.at(10.0), np.mean(d > 10.0), places=10)
        self.assertAlmostEqual(km_median(km)["median"], np.sort(d)[249], delta=0.2)


class TestLogRank(unittest.TestCase):
    def test_detects_difference(self):
        rng = np.random.default_rng(1)
        a, b = rng.exponential(10, 300), rng.exponential(20, 300)
        res = logrank_test(np.r_[a, b], np.ones(600, int), ["a"] * 300 + ["b"] * 300)
        self.assertLess(res["p_value"], 1e-6)

    def test_null_is_not_significant(self):
        rng = np.random.default_rng(2)
        d = rng.exponential(10, 600)
        res = logrank_test(d, np.ones(600, int), rng.choice(["x", "y", "z"], 600))
        self.assertGreater(res["p_value"], 0.01)


class TestCox(unittest.TestCase):
    def test_recovers_hazard_ratio(self):
        rng = np.random.default_rng(3)
        n = 4000
        x = rng.integers(0, 2, n).astype(float)
        z = rng.normal(0, 1, n)
        true = np.array([np.log(2.0), -0.5])
        lam = 0.05 * np.exp(true[0] * x + true[1] * z)
        t = rng.exponential(1 / lam)
        c = rng.exponential(40, n)
        dur, ev = np.minimum(t, c), (t <= c).astype(int)
        m = CoxPH().fit(np.column_stack([x, z]), dur, ev, ["x", "z"])
        np.testing.assert_allclose(m.coef_, true, atol=0.08)
        self.assertGreater(m.concordance(np.column_stack([x, z]), dur, ev), 0.6)


class TestForecast(unittest.TestCase):
    def test_holt_winters_learns_weekly_pattern(self):
        rng = np.random.default_rng(4)
        n = 300
        idx = np.arange(n) % 5
        y = 20 + np.array([6, 2, 0, -2, -6])[idx] + 0.02 * np.arange(n) + rng.normal(0, 1, n)
        hw = HoltWinters(5).fit(y, idx)
        fc = hw.forecast(10, n_paths=200, future_index=(np.arange(n, n + 10) % 5))
        truth = 20 + np.array([6, 2, 0, -2, -6])[np.arange(n, n + 10) % 5] + 0.02 * np.arange(n, n + 10)
        self.assertLess(mape(truth, fc["mean"]), 8.0)
        self.assertTrue((fc["lower"] <= fc["upper"]).all())

    def test_missing_days_do_not_shift_season(self):
        rng = np.random.default_rng(5)
        idx = np.arange(200) % 5
        y = 10 + np.array([5, 0, 0, 0, -5])[idx] + rng.normal(0, 0.5, 200)
        y[[37, 88, 141]] = np.nan
        hw = HoltWinters(5).fit(y, idx)
        self.assertGreater(hw.fit_.season[0], hw.fit_.season[4] + 7)

    def test_spc_flags_a_shift(self):
        rng = np.random.default_rng(6)
        x = pd.Series(np.r_[rng.normal(100, 5, 40), rng.normal(115, 5, 10)])
        self.assertTrue(ewma_control(x, baseline=40)["signal"].iloc[40:].any())
        self.assertFalse(ewma_control(x, baseline=40)["signal"].iloc[:30].any())
        self.assertTrue(cusum(x, baseline=40)["signal_up"].iloc[40:].any())


class TestImpact(unittest.TestCase):
    def test_ols_matches_lstsq(self):
        rng = np.random.default_rng(7)
        X = np.column_stack([np.ones(100), rng.normal(size=(100, 2))])
        y = X @ [1.0, 2.0, -1.0] + rng.normal(0, 0.1, 100)
        res = ols(X, y, ["a", "b", "c"])
        np.testing.assert_allclose(res.coef, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-10)

    def test_its_finds_level_change(self):
        idx = pd.period_range("2023-01", periods=36, freq="M")
        estimates, pvals = [], []
        for seed in range(30):
            rng = np.random.default_rng(seed)
            y = 50 + 0.1 * np.arange(36) + np.where(np.arange(36) >= 18, -8, 0) + rng.normal(0, 1, 36)
            est = interrupted_time_series(pd.Series(y, index=idx), pd.Period("2024-07", "M"))["result"]
            r = est.get("level_change")
            estimates.append(r["estimate"])
            pvals.append(r["p_value"])
        # unbiased on average; (HAC intervals under-cover a little with only 36 months)
        self.assertAlmostEqual(np.mean(estimates), -8, delta=0.5)
        self.assertTrue(np.all(np.array(pvals) < 1e-3))

    def test_did_recovers_effect(self):
        rng = np.random.default_rng(9)
        n = 4000
        treated = rng.integers(0, 2, n)
        post = rng.integers(0, 2, n)
        y = 40 + 3 * treated + 2 * post - 6 * treated * post + rng.normal(0, 5, n)
        df = pd.DataFrame({"y": y, "t": treated, "p": post, "m": rng.integers(0, 24, n)})
        est = diff_in_diff(df, "y", "t", "p", cluster_col="m").get("DiD_effect")
        self.assertAlmostEqual(est["estimate"], -6, delta=1.0)


class TestOnSampleData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (DATA / "referrals.csv").exists():
            raise unittest.SkipTest("run `python -m careaccess generate` first")
        from careaccess.pipeline import load
        cls.raw = load(DATA)

    def test_quality_rules_catch_planted_issues(self):
        t = quality.report_table(quality.run_rules(self.raw["referrals"], quality.REFERRAL_RULES, "patient_id"))
        t = t.set_index("rule")
        self.assertGreater(t.loc["duplicate_rows", "rows_flagged"], 0)
        self.assertGreater(t.loc["visit_before_referral", "rows_flagged"], 0)
        self.assertGreater(t.loc["implausible_age", "rows_flagged"], 0)
        clean, rejected = quality.clean(self.raw["referrals"], quality.REFERRAL_RULES)
        self.assertEqual(len(clean) + len(rejected), len(self.raw["referrals"]))
        self.assertFalse(clean.duplicated().any())

    def test_overbooking_never_negative(self):
        plan = kpis.overbooking_plan(self.raw["appointments"], self.raw["clinics"])
        self.assertTrue((plan["recommended_extra"] >= 0).all())
        self.assertTrue((plan["expected_idle_slots"] <= plan["idle_slots_without_overbooking"] + 1e-9).all())


if __name__ == "__main__":
    unittest.main()
