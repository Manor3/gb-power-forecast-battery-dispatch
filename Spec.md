# Spec: probabilistic day-ahead demand forecast

Dec 1, 2026 · @Norman Barth

This spec fixes the probabilistic demand contest before any data is seen: approve the eleven decisions below to pre-register it. The interview answers behind it are on the study card: Say it out loud

## Decisions to approve

Eleven choices fix the contest before any data is seen. Mark each one Approved or Change; once all eleven are approved, this spec is committed to the repo as the pre-registration.

| # | Decision | Recommended | Why | Status |
| --- | --- | --- | --- | --- |
| 1 | Test period | Full 2026, scored from 8 January 2027 | Keeps December, v1's worst month in 2025 | Approved |
| 2 | Quantile grid | 19 levels: 0.05 to 0.95 in steps of 0.05 | Every member shares the grid's error, and it costs a fifth of 99 levels | Approved |
| 3 | Symbol for levels | u, as in Q(u) | τ is issue time, and calibration then reads P(Y ≤ Q(u)) = u | Approved |
| 4 | Dressing pool | Errors at the same clock time ±1 hour, last 56 graded days | 280 errors per set, short enough to follow a bias flip | Approved |
| 5 | Linear contestant | QRA on v1, per 4-hour block | It frees the one thing dressing fixes: the slope | Approved |
| 6 | Tree contestant | LightGBM quantile loss, v1's features and settings | One change from v1 at a time | Approved |
| 7 | Conformal contestant | CQR on the LightGBM quantiles, with ACI at γ = 0.005 | Widths that adapt, plus a correction for drift | Approved |
| 8 | Kill rule | Beat dressed v1 on daily CRPS: DM test, Holm-adjusted 5% across the three contestants | The null is the cheapest probabilistic upgrade of v1 | Approved |
| 9 | Calibration gate | 50% and 90% coverage within ±2 points overall, ±5 in every month | No accuracy claim without calibration | Approved |
| 10 | Trial budget | At most 3 named validation attempts per contestant | The number of tries is part of the result | Approved |
| 11 | Support check | k-NN distance on temperature, irradiance and wind | Flags days unlike anything in training | Approved |

## 1. Target and information set

The forecast is 19 quantiles of INDO for every settlement period of day D, issued at 09:30 UK time on D−1.

- **Target:** INDO, the initial national demand outturn in MW, for all 46, 48 or 50 periods of D.
- **Issue time τ:** 09:30 UK time on D−1, every day. v1's point-in-time rules apply unchanged (`pit.py`): an input counts only if it was published by τ, so outturn is known up to D−2.
- **Output:** 19 values per period at u = 0.05, 0.10, …, 0.95, never falling as u rises. Each row is sorted before it is stored, and the share of rows that needed sorting is logged.
- **Out of scope:** price (its own spec, later) and joint scenarios across periods.

## 2. Periods and protocol

2025 is the validation year and 2026 is the test, scored once from 8 January 2027.

1. **Commit this spec** to the repo before the first validation run. The commit date is the pre-registration timestamp.
2. **Register** the contest in `contest.py` with this grid and these periods.
3. **Reproduce v1 first.** `v1_point`'s validation run re-runs v1 on 2025 under the code fingerprint. It must reproduce MAE 1,049 MW to within 1 MW; if it doesn't, find out why before anything else.
4. **Validate** the other members on 2025. Each attempt runs once under its own name, within the trial budget (section 6). Training history starts on 1 January 2022, as for v1.
5. **Freeze** the nine members of section 5. No validation attempts after this.
6. **Test** on 1 January to 31 December 2026: every member in one transaction, once. Rerun `audit_test_period.py` just before and keep its output.

- **Quarantine until the freeze:** no 2026 demand or NESO data, and no 2026 demand-versus-forecast charts.

## 3. Scores

Every member is scored by CRPS on the 19-level grid, averaged over each day's periods.

Notation: y is the outturn, q a forecast quantile, e = y − q (the repo's convention, actual minus forecast), u the level and F the forecast distribution.

**Pinball loss.** Under-forecasting costs u per MW and over-forecasting costs 1 − u. At u = 0.5 it is half the absolute error.

```latex
L_u(q, y) = \max\big(u\,e,\ (u-1)\,e\big), \qquad e = y - q
```

**Why it targets the quantile.** The expected loss slopes at F(q) − u, which is zero exactly at the u-quantile. The loss is convex, so that point is the minimum.

```latex
\frac{\partial}{\partial q}\,\mathbb{E}\big[L_u(q, Y)\big] = F(q) - u = 0 \iff q = F^{-1}(u)
```

**CRPS, two equivalent forms.** The squared gap between the forecast CDF and the outturn's step, integrated; or twice the pinball loss averaged over all levels. The factor 2 matters: without it every CRPS halves.

```latex
\mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty} \big(F(x) - \mathbf{1}\{x \ge y\}\big)^2\,dx = 2\int_0^1 L_u\big(F^{-1}(u), y\big)\,du
```

- **A point forecast** x has CRPS |y − x|, its absolute error, so CRPS and MAE share units and scale.

**On the grid, which is what gets computed.** The levels are evenly spaced, so they take equal weights.

```latex
\mathrm{CRPS}_{19}(q, y) = \frac{2}{19} \sum_{k=1}^{19} L_{u_k}(q_k, y), \qquad u_k = 0.05\,k
```

- **Its error leans against spread forecasts:** 4–5% above the continuous CRPS for a spread forecast, and exact for a point forecast.
- **Proper:** a score is proper when reporting your true belief minimises its expected value, so it can't be gamed. CRPS is strictly proper; pinball is proper for the u-quantile.
- **Daily loss:** each member's mean CRPS₁₉ over the day's periods. Every test in section 6 runs on these daily losses.

## 4. Calibration and sharpness

A member is calibrated when outturns fall at or below its u-quantile a share u of the time, at every level. Only then is it judged on how narrow it is.

| Check | Definition | Calibrated when |
| --- | --- | --- |
| Reliability | Share of outturns at or below q\_u, for each of the 19 levels | The share is close to u |
| PIT histogram | Rank of y among its 19 quantiles, giving 20 bins | Each bin holds 5% |
| 50% interval | \[q\_0.25, q\_0.75\] | It covers 50% |
| 80% interval | \[q\_0.10, q\_0.90\] | It covers 80% |
| 90% interval | \[q\_0.05, q\_0.95\] | It covers 90% |
| Sharpness | Mean width of the 50% and 90% intervals, in MW | Narrower is better, once calibrated |

- **Rule:** sharpness subject to calibration. A wide enough interval is always calibrated.
- **Breakdowns:** every check by half-hour of the day, by month, and by day type (weekday, weekend, bank holiday, Christmas period).
- **Bands:** a moving-block bootstrap over days, with 7-day blocks and 2,000 resamples. A day's 48 periods share their weather, so days, not periods, are the units.
- **Naming:** PIT here means the probability integral transform. It lives in `calibration.py`, because `pit.py` already means point-in-time.

## 5. Members

Nine members enter the contest: two point references, four benchmarks rising in difficulty, and three contestants.

| Role | Member | Quantile at level u |
| --- | --- | --- |
| Reference | `neso_point` | NESO's latest forecast at τ, the same value at every level |
| Reference | `v1_point` | v1, the same value at every level |
| Sanity | `clim` | Empirical u-quantile of INDO at the same period and day type, over the last 56 graded days |
| Floor | `dressed_naive` | Seasonal naive plus the u-quantile of its errors in the pool |
| Null | `dressed_v1` | v1 plus the u-quantile of its out-of-sample errors in the pool |
| Bar | `dressed_neso` | NESO plus the u-quantile of its errors in the pool |
| Contestant | `qra_v1` | Quantile regression on v1 |
| Contestant | `qgbm_v1` | LightGBM with quantile loss |
| Contestant | `cqr_v1` | CQR with ACI, on top of `qgbm_v1` |

**The pool, for all three dressed members.** Errors y minus the point forecast, at the same local clock time ±1 hour (five half-hours), over the last 56 days graded by τ (D−57 to D−2): 280 errors per set. Out-of-sample only. In early 2025, v1's pool draws on its stored 2024 forecasts.

**`qra_v1`.** Linear quantile regression of y on v1's forecast, one fit per level and per 4-hour block b of the day. It is a linear programme, solved with HiGHS through scikit-learn's `QuantileRegressor` with no penalty, on the last 365 days of v1's out-of-sample forecasts graded by τ, refitted monthly. Dressing is the special case β₁ = 1.

```latex
q_u = \beta_0(u, b) + \beta_1(u, b)\,\hat{y}_{\mathrm{v1}}
```

**`qgbm_v1`.** One LightGBM model per level, with objective "quantile". It keeps v1's 18 features, v1's target (y minus the naive) and v1's settings: learning rate 0.05, 600 trees, 31 leaves and at least 100 rows per leaf. Refitted monthly on the expanding window from 2022.

**`cqr_v1`.** For each pair (u, 1 − u) with u ≤ 0.45, the conformity score s = max(q\_u − y, y − q₁₋ᵤ) is computed on every period of the last 56 graded days. Both ends move by the ⌈(n + 1)(1 − α\_t)⌉-th smallest of the n scores, and the median stays put. ACI then nudges each pair's miscoverage α\_t towards its target α = 2u as days are graded:

```latex
\alpha_{t+1} = \alpha_t + \gamma\,(\alpha - \mathrm{err}_t), \qquad \gamma = 0.005
```

- **err\_t** is the day's share of periods outside the interval, used once the day is graded, two days later. If α\_t falls to 0 or below, the largest score is used.
- **New dependency:** scikit-learn, pinned in `requirements.txt` and added to the fingerprinted packages.

## 6. Inference and the kill rule

A contestant wins only by beating `dressed_v1` on daily CRPS after a Holm correction while passing the calibration gate; otherwise the null is published.

1. **Primary test:** each contestant against `dressed_v1` on daily loss, with the Diebold–Mariano test in `score.dm_test` (Newey–West variance, 5 lags for a year).
2. **Multiple testing:** Holm-adjust the three p-values to a 5% family-wise level.
3. **A win needs all three:** a lower mean daily CRPS, an adjusted p below 0.05, and the calibration gate passed.
4. **Calibration gate:** coverage of the 50% and 90% intervals within ±2 points of nominal over 2026, and within ±5 points in every month.
5. **No winner:** publish the null, "modelling the quantiles added nothing beyond dressing v1 with its own past errors".

- **Secondary, reported without correction:** every member against `dressed_neso` (the bar), `dressed_naive` and `clim`, and the point references' CRPS against the 2025 MAE table.
- **Where it breaks:** months, half-hours and day types outside ±5 points, and the out-of-support periods, each reported separately.
- **Trial budget:** at most 3 named validation attempts per contestant. The benchmarks get one each, because this spec fixes their settings. The writeup reports the attempts used.

## 7. Support check

Test periods whose weather sits outside the training data are flagged and scored separately.

- **Distance:** the k-nearest-neighbour distance (k = 10) from each test period's forecast temperature, irradiance and wind, standardised on the training window, to the training rows. This uses the `common-support` package.
- **Out of support:** beyond the 99th percentile of the training rows' own leave-one-out distances.
- **Report:** CRPS and coverage, in support and out of it.
- **Three drivers, not 18 features:** in 18 dimensions distances lose contrast, so the check would say little.

## 8. What I knew about 2026 before testing

- **Dated 1/12/2026**: I haven't looked at 2026 demand figures, NESO's 2026 forecasts or their errors. audit_test_period.py: CLEAN.

## 9. Clarifications

Approved 1 December 2026, before the members they affect ran.

| # | Point | Rule |
| --- | --- | --- |
| 1 | "Same period" | The same local half-hour (clock time), as the naive matches it |
| 2 | Day types for `clim` | Bank holidays and the Christmas period count as weekends |
| 3 | Empirical quantile | numpy's default linear interpolation (Hyndman–Fan type 7), for `clim` and every pool |
| 4 | Smallest set | No forecast for a period whose pool holds fewer than 100 errors (10 values for `clim`); each gap is logged |
| 5 | ±1 hour at midnight | The window wraps round: 23:30's pool includes 00:00 and 00:30 |
| 6 | History before 2025 | Early-2025 pools draw on Session 2's stored 2024 forecasts, for NESO as well as v1 |

Clarifications 7 to 9, approved 1 December 2026, before the members they affect ran.

| # | Point | Rule |
| --- | --- | --- |
| 7 | `cqr_v1`'s base, warm-up and start | **Base:** every `cqr` attempt is built on the `qgbm` attempt that clarification 9 selects from those stored when `cqr`'s first attempt runs, and its config names it. No `qgbm` attempts run after that. **Input:** the base's quantiles as stored, already sorted. `cqr`'s output is sorted again before storing, and its crossing rate is logged. **Warm-up:** 1 January 2025's pool needs base forecasts from 5 November 2024 (D−57). The run backtests the base on November and December 2024, with the base's code and config, and uses those rows only as pool; they are not stored. Within 2025 it reads the base's stored rows. **ACI on validation:** α\_t starts at the nominal α = 2u on 1 January 2025, and moves once that day is graded. **ACI on the test:** no restart. Before any 2026 data is fetched, the test run replays the frozen `cqr` attempt's 2025 run, warm-up included, from nominal α on 1 January 2025, using the base's stored rows and the stored outturns. The replayed 2025 quantiles must equal that attempt's stored rows exactly, or the test stops there. 2026 then starts from 2025's final α\_t for each pair. Reason: at γ = 0.005, a 3-point miss moves α\_t by about 0.0045 a month, so a reset would discard most of a year's correction |
| 8 | Pools and training windows, validation and test | A window reaching back before the run's first day draws on stored out-of-sample forecasts. Within the run, it draws on the run's own forecasts once graded by τ. **Validation:** before 2025, as clarification 6, plus the warm-up of 7. Within 2025, v1 as `v1_point`, NESO's last vintage at τ, and the base's stored rows. **Test:** before 2026, this contest's 2025 validation rows of `v1_point`, `neso_point` and the base. Within 2026, the same forecasts from the test run itself. The naive and `clim` are computed from outturn. The rule covers the dressing pools, `qra_v1`'s 365-day training window and `cqr_v1`'s 56-day score pool. v1 and `qgbm_v1` keep refitting monthly on the expanding window from 2022, which in 2026 includes 2026 outturn graded by τ |
| 9 | Which attempt enters the freeze | Per contestant family, the stored attempt with the lowest 2025 mean daily CRPS among those that pass the calibration gate on 2025 (`calibration.gate`: 50% and 90% coverage, ±2 points overall, ±5 in every month). If none passes, the attempt with the smallest worst miss, meaning the largest distance in points outside its band across the gate's checks. Ties go to the lower CRPS, then to the earlier attempt. The member keeps its attempt name (e.g. `qgbm_v1b`), and the primary test uses those names |

Clarification 10, approved 2 December 2026, before the member it affects ran.

| # | Point | Rule |
| --- | --- | --- |
| 10 | `qra_v1`'s window before March 2024 | The 365-day window is a span of days, not a count of forecasts. Where v1 has no forecast inside it (1 January to 6 March 2024, Session 2's weather-archive gap), the fit uses the days that exist: 299 at the January 2025 refit, 330 in February, 358 in March. The window isn't extended and nothing is filled. Each refit logs its row and day counts |

Clarifications 11 and 12, approved 2 December 2026, before `qgbm_v1` and `cqr_v1` ran and before any further attempt in any family.

| # | Point | Rule |
| --- | --- | --- |
| 11 | `cqr_v1`'s edge cases | **(a) Rank out of range:** with k = ⌈(n + 1)(1 − α\_t)⌉, k > n (which includes α\_t ≤ 0) uses the largest score, and k < 1 (α\_t ≥ 1) uses the smallest. α\_t itself is never clipped. **(b) Smallest pool:** fewer than 100 scores in a pair's pool means no forecast for that day, logged, since a stored row needs every level. **(c) err\_t:** the share outside the interval among the day's periods that have both a `cqr` interval and an outturn published by the τ at which it is used. A day with no such period leaves α\_t unchanged |
| 12 | What a further attempt may be | For `qra_v1`, `qgbm_v1` and `cqr_v1`, an attempt b or c is allowed only to fix a named bug in a stored attempt, shown by a test that fails on the old code. The fix must change no decision or clarification in this spec. The spec leaves these contestants nothing to tune, so the budget of decision 10 is for mistakes, not for searching. The writeup lists every attempt with its reason |

Clarification 13, approved 3 December 2026, before `cqr_v1` ran.

| # | Point | Rule |
| --- | --- | --- |
| 13 | `cqr_v1`'s ACI: what err\_t grades, and α\_t across the year end | **(a) The graded interval:** err\_t is computed on the row `cqr` returned, after sorting, with the ends counting as inside: y is inside when q\_u ≤ y ≤ q\_{1−u}, as `calibration.covered` counts it. **(b) No break at the year end:** ACI runs without a break from 1 January 2025 through 2026. The last two days of 2025 are graded at τ on 1 and 2 January 2026, as on any other day. The test run first replays 2025 alone and checks it against the stored rows (clarification 7), then runs the continuous stretch |

Clarifications 14 to 16, approved 4 December 2026, before the freeze and the test.

| # | Point | Rule |
| --- | --- | --- |
| 14 | Month checks against chance | **Secondary, never deciding a win:** the gate of decision 9 and section 6 stands as registered. **Checks:** for every member, coverage of the 50% and 90% intervals in each month: 24 checks a year. **Band:** nominal ± 1.96 standard errors. Coverage on an end counts as inside. **Noise, fixed now:** the standard error of the whole period's coverage comes from section 4's moving-block bootstrap over all its days, with 7-day blocks, 2,000 resamples and seed 0, run separately for each interval. A month's is that times √(days in the period ÷ days in the month). The period measures the noise because one month holds about four blocks, too few to measure its own when misses come in spells. **Report:** per member, the number of month checks outside their bands against the number expected by chance (5% of the checks: 1.2 of 24), with the binomial probability of at least that many. That probability is approximate, since a month's two checks share their days. The two overall checks are shown beside the count, with bands made the same way, but not counted. **Zero width:** an interval with zero width in every period has no coverage to check, so its checks show n/a and aren't counted: `v1_point` and `neso_point` show n/a, not 24 of 24. **Periods:** 2026, and 2025 marked as computed after 2025 was seen. A month far off widens every band, so the count errs towards too few |
| 15 | The support check's rows, scale and threshold | **Package:** `common-support`, pinned in `requirements.txt` to commit `87d6525510fdfc10b472fc8f3bd7c15509b3ffdc`. **Training rows:** at each of v1's monthly refits, the rows v1 is fitted on, with the reanalysis `temp`, `ghi` and `wind` it is fitted with, weighted across sites as v1's features are. **Test rows:** that month's test periods, with the forecast values of the same three that v1 used at τ. A row missing any of the three, training or test, is left out and logged. **Scale:** each driver standardised by the training rows' mean and standard deviation (scikit-learn's `StandardScaler`), again at each refit. **Distance:** Euclidean, to the 10th-nearest training row. **Threshold:** the 99th percentile (numpy's linear) of the training rows' leave-one-out 10th-neighbour distances: `common_support.support_radius` with k = 11, since it counts each row as its own nearest neighbour. **Out of support:** a distance above the threshold. **Report, descriptive:** CRPS and 50%, 80% and 90% coverage in and out of support for every member, with the periods and days out of support, and their share against the 1% expected if the test weather were like the training weather |
| 16 | The test's windows before 2025, and a test run that stops | **(a) Before 2025:** a test window reaching back before 2025 draws on Session 2's stored out-of-sample forecasts, as validation's did (clarification 6). Only `qra_v1`'s January fit reaches that far: its 365-day window starts on 31 December 2024. **(b) A run that stops:** a test run that stops before its transaction stores and scores nothing, and isn't the one test of section 2. **Nothing seen before the save:** a test run computes and shows no score, error or coverage for 2026 before its save, so a stopped run can't have looked at anything. The members' own rules still use 2026's graded errors to forecast, as on validation (the dressing pools, `qra_v1`'s fits, ACI's err\_t): none is shown, and the log lines that follow from them (ACI's α, `qra_v1`'s slopes) are held back until the save. Each stopped run's log and console record are checked for that, and any line the check can't vouch for is read by hand. **Running again:** unchanged after an outside failure, such as a download. After a bug or a failed check, such as clarification 7's replay, only after a fix in the style of clarification 12. A fix can't touch a frozen member's locked code: the test refuses it. Every run's log is kept under its own number, and the writeup lists each stopped run with its reason |