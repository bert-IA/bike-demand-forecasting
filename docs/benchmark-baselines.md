# Preliminary Benchmark — Baseline Models

## Objective and protocol

Compare point forecasts from three models on daily bike counts:

- last observed value;
- weekly seasonal naive;
- additive seasonal exponential smoothing with a seven-day cycle and no trend.

The backtest uses 13 validation cutoffs, from March 23 to September 7, 2026,
with a 14-day forecast horizon. The last validation window ends on
September 21, 2026. The final test period is excluded from these backtests,
but part of it was previously examined during EDA and is not fully blind.

The evaluated observations and seasonal references were verified to be
identical across the three models. Each series-cutoff pair has equal weight
in the averages below.

## Validation results

| Model | Mean MASE | Median MASE |
|---|---:|---:|
| Additive exponential smoothing | 1.094 | 0.891 |
| Seasonal naive | 1.210 | 1.045 |
| Last value | 1.339 | 1.284 |

MASE was calculable for all 1,305 series-cutoff pairs; 1,186 had all
14 forecast days available for evaluation. On these complete horizons,
mean MASE was 1.128, 1.259 and 1.407 respectively: the ranking was unchanged.

The mean MASE of exponential smoothing was lower than that of seasonal naive
on 10 of the 13 cutoffs. In pairwise comparisons, exponential smoothing
performed better on 862 pairs, seasonal naive on 441, with 2 ties.

On the last cutoff, mean MASE was 0.439 for exponential smoothing, 0.515
for seasonal naive and 0.993 for last value, across 104 pairs with
14 evaluable days.

## Limitations and next steps

- These results are preliminary: performance varies across periods and
  series-cutoff pairs are not independent.
- Exponential smoothing produced 36 negative forecasts out of 18,270,
  across 9 series-cutoff pairs. The raw forecasts were retained in the scores.
- Smoothing parameters were estimated automatically. Grid search may be
  explored later using an appropriate time-based tuning protocol.
- Prediction intervals, execution costs and the final test period remain
  to be evaluated. No champion has been selected at this stage.
- This summary reports an interactive exploration. The current benchmark
  script saves results and metadata, but this alone does not establish that
  these earlier results can be reproduced.

## Exploratory Holt-Winters run

A fourth model was evaluated with an additive damped trend and a
seven-day additive seasonal cycle. Its optimizer allows up to 60,000
function evaluations; a convergence warning still stops the benchmark.

On the validation period, its mean MASE was 1.0948, compared with
1.0935 for seasonal exponential smoothing without trend. These
preliminary results do not designate a champion.

## Exploratory SARIMA run

SARIMA(1,0,0)(1,0,0,7) with a constant was evaluated without
external variables. The optimizer allows up to 200 iterations;
a convergence warning stops the benchmark.

Mean MASE was 1.1317, compared with 1.0935 for seasonal exponential
smoothing. Mean WAPE was 0.2702. These results are preliminary:
the model configuration has not been tuned and no champion is selected.

## Exploratory SARIMA with holidays

In the December 4 benchmark, SARIMA(1,0,0)(1,1,1,7) was evaluated
with and without a French public-holiday indicator. Both variants used
normalization and the Powell optimizer. On the same 1,305 series-cutoff
pairs, MASE was lower with holidays on 968 pairs and lower without holidays
on 337. The mean paired difference (with holidays minus without) was
-0.0687.

These are exploratory results, not independent observations or proof of a
general improvement. The recorded Git state was dirty, so the exact code
used is not fully captured. This run uses a different SARIMA configuration
from the earlier SARIMA result above.

## Exploratory global LightGBM runs

Two script runs compared the direct global LightGBM with and without the
weekday of the forecast date. Both used 200 estimators, 15 leaves and a
minimum of 20 observations per leaf. The weekday was supplied as a known
future dynamic feature.

| LightGBM configuration | Mean MASE | Mean WAPE |
|---|---:|---:|
| Without weekday | 1.3850 | 0.2752 |
| With weekday | 1.1450 | 0.2184 |

Both runs used the validation protocol above. Their evaluated observations
and seasonal references were verified to be identical. Their recorded data
and lockfile SHA-256 hashes also match. Each mean gives equal weight to each
valid series-cutoff score: MASE was available for 1,305 pairs and WAPE for
1,304. The mean WAPE is not a WAPE calculated over all observations.

With weekday, LightGBM had a lower MASE on 911 of the 1,305 pairs, against
394 without weekday. In the weekday run, seasonal exponential smoothing
had a mean MASE of 1.0935 and a mean WAPE of 0.2314. It had a lower MASE
than LightGBM on 749 pairs, against 556 for LightGBM.

These are exploratory comparisons: LightGBM parameters were selected on the
validation cutoffs, and series-cutoff pairs are not independent. Both runs
recorded `git_dirty=true`, so their metadata do not establish that weekday
was the only code difference. A clean, reproducible comparison is still
needed. The final test period remains excluded from the benchmark, but part
of it was previously examined during EDA and is therefore not fully blind.

## Exploratory weather run

On the 13 validation cutoffs, mean MASE was:

- LightGBM without weather: 1.1450;
- with temperature: 1.5577;
- with temperature, wind and precipitation: 1.5905;
- with a daily rain indicator: 1.1852;
- with daytime precipitation above 3 mm per hour: 1.1379.

The final gain is below the 0.02 materiality threshold in ADR-0002.
The threshold was explored on these same validation cutoffs.

Among 168 days with comparable weather observations, none of the seven
observed threshold exceedances was forecast; two were forecast but not
observed. The sources represent different locations.

These results remain exploratory. Weather availability at the decision
time is not confirmed, and part of the final test period was previously
examined during EDA. The snapshot was captured with uncommitted changes.

## Exploratory N-HiTS and LSTM runs

N-HiTS and LSTM were explored with 28 days of input and a 14-day horizon.
Both were tested on the validation cutoffs with 100 fixed training steps
and with an internal early-stopping selection followed by retraining.
The documented experiments used one random seed and CPU.

For N-HiTS, on 1,185 comparable series-cutoff pairs with complete horizons
and calculable WAPE, the mean WAPE was 23.05% for 100 fixed steps, 24.93%
for early stopping followed by retraining, and 23.20% for seasonal naive.
These are means of per-series-cutoff scores, not global WAPEs. Incomplete
horizons are excluded from this comparison. The internal validation loss
also includes imputed values, which are estimates rather than observations.

For LSTM, on 1,185 complete, comparable pairs across the ten models in the
saved comparison, mean WAPE was 32.63% with 100 fixed steps and 31.22% with
early stopping and retraining, versus 22.17% for LightGBM. A recursive LSTM
was also tried on one cutoff only. These experiments do not establish that
other configurations would perform similarly.

All these findings are exploratory: the validation cutoffs were used during
development, the series-cutoff pairs are not independent, and no champion
has been selected. The [benchmark analysis](../notebooks/04_benchmark_analysis.ipynb)
and [N-HiTS/LSTM](../notebooks/05_nhits.ipynb) notebooks document the
explorations. Their local snapshots under `data/results/` are ignored by Git
and are not available in a clone.
For the N-HiTS and LSTM snapshots, metadata were captured when saving, not
necessarily when training; model weights and the complete original training
environment were not saved. These snapshots do not prove reproducibility.
