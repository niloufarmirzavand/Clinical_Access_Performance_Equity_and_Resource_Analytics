# Clinical Access, Performance, Equity and Resource Analytics: methodology notes

## Journey intervals and censoring

For each patient:

```
tt_duration = (treatment_start_date  or  last_contact_date  or  data_cut) − referral_date
tt_event    = 1 if treatment started, else 0 (censored)
```

Patients who leave care (second opinion elsewhere, hospice, surveillance) are censored at their last contact. Patients still in work-up on the data-cut date are censored at the cut. **Every access metric that mixes recent and old referrals uses Kaplan-Meier.** Medians of completed waits are only used inside the *mature* cohort (referred ≥ 150 days before the cut), where almost every patient has finished the pathway.

## Survival methods

* **Kaplan-Meier:** `S(t) = Π (1 − dᵢ/nᵢ)`. The Greenwood variance is used on the log(−log S) scale so confidence bounds stay inside (0, 1).
* **Log-rank:** for k groups, `χ² = (O − E)ᵀ V⁻¹ (O − E)` on k − 1 degrees of freedom, with the hypergeometric covariance summed over event times.
* **Cox PH:** rows are sorted by descending time, so each risk set is a prefix and `S0, S1, S2` are cumulative sums. Ties use the Breslow approximation. Newton-Raphson usually converges in 4–6 iterations. In this setting the "event" is *starting treatment*, so HR < 1 means slower access. Proportional hazards is assumed and not formally tested yet; a Schoenfeld-residual check is on the roadmap.

## Programme evaluation

**ITS:** `y_t = β0 + β1·t + β2·post_t + β3·(t − t0)·post_t`, fitted to the monthly median wait of navigated sites in the mature cohort. The standard errors are Newey-West with 3 lags. A simulation in the tests shows the level-change estimator is unbiased, but with only 36 monthly points the 95 % HAC interval covers about 82 % of the time. Read the ITS interval as somewhat optimistic, and lean on the DiD for inference.

**DiD:** patient-level OLS with an indicator for navigated sites, a post-launch indicator, their interaction (the estimate), and disease-site fixed effects. Standard errors are clustered by referral month (G ≈ 24 clusters), with the usual small-sample correction `G/(G−1)·(n−1)/(n−k)`. The key assumption is parallel trends, and the dashboard reports the comparison sites' own pre/post change as a sanity check.

## Forecasting

Additive Holt-Winters with a damped trend (φ = 0.98) on *working-day* referral counts:

```
ŷ_t      = ℓ + φ b + s[w_t]                         w_t = weekday of t
ℓ_new    = α (y_t − s[w_t]) + (1 − α)(ℓ + φ b)
b_new    = β (ℓ_new − ℓ) + (1 − β) φ b
s[w_t]   = γ (y_t − ℓ_new) + (1 − γ) s[w_t]
```

Holidays are stored as NaN. On those days the state rolls forward without an update, and the seasonal index stays tied to the weekday. α, β and γ are chosen by grid search on in-sample one-step SSE. Prediction intervals come from 600 simulated paths that resample residuals through the recursion, so they widen with the horizon. Accuracy is checked with a rolling-origin backtest against seasonal-naive (8 origins × 20 working days).

## Statistical process control

* **EWMA:** `z_t = λx_t + (1 − λ)z_{t−1}` with λ = 0.25, and limits `μ ± 3σ √(λ/(2−λ)·(1 − (1−λ)^{2t}))` estimated from a 40-week baseline.
* **CUSUM:** standardised, with k = 0.5 and h = 5, run in both directions.

Sustained signals after a stable period mean the process has shifted. When that shift is legitimate, such as service growth, re-estimate the baseline.

## Overbooking

For a clinic with `N` slots, `b` extra bookings and show probability `p`, arrivals are `A ~ Binomial(N + b, p)`:

```
cost(b) = c_idle · E[(N − A)⁺] + c_over · E[(A − N)⁺]          c_idle = 1, c_over = 1.5
```

The model picks `b* = argmin cost(b)` for b = 0…8. The show rate is estimated per clinic from follow-up visits. Limitations: show probability is treated as equal for every patient (a patient-level no-show model would allow targeted overbooking), and session-level time-of-day effects are ignored.

## Data-quality rules

Each rule is a named function `DataFrame → boolean mask` with a severity. ERROR rows are removed before analysis, WARN rows are kept and listed, and INFO is descriptive. New rules are a one-line addition to `REFERRAL_RULES` or `APPOINTMENT_RULES`.
