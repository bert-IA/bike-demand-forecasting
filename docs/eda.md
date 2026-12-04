# Exploratory Data Analysis — Paris Bike Counts

## Purpose

The dataset spans approximately 13 months. This window comes from the source,
not from the ingestion code: the current Paris Open Data dataset is a sliding
window of about 13 months, and no date filter is applied. Yearly archives
(2016-2025) are published separately and can extend the history in a later
phase, after checking schema and counter-identifier consistency. Counter
coverage also varies across dates.

The detailed analysis is available in
[`notebooks/01_eda_bike_counts.ipynb`](../notebooks/01_eda_bike_counts.ipynb).

## Dataset

The source is the Paris Open Data bike-counter export. Hourly Parquet records
were converted to daily counts in the `Europe/Paris` timezone.

- Daily observations: **43,338**
- Counters: **113**
- Date range: **2025-09-25 to 2026-10-24**
- Observed days per counter: median **391**, mean **383.5**, range **147–392**

The number of observed days varies across counters. A shorter series may reflect
a later start, missing dates, or both.

## Data quality and coverage

The raw hourly dataset contains **1,389 null values out of 1,037,729 rows**
(**0.134%**). No `NaN` values were found. Nulls represent missing values and
must not be treated as observed zero counts.

Three counters with long zero-count periods were inspected:

- `100003098-101003098` has 321 observed daily rows, all with a daily count of
  zero, from 2025-09-26 to 2026-08-12. The hourly records inspected contain
  recorded zeros rather than nulls, although some dates have incomplete or
  missing hourly timestamps. This is evidence of a prolonged zero-count
  period, not proof of a counter failure.
- `300030116-353354957` has 180 consecutive zero-count days before positive
  counts appear. Three calendar dates are absent within its overall observed
  period.
- `300030921-353361113` has 54 consecutive zero-count days before positive
  counts appear. Three calendar dates are absent within its overall observed
  period.

These cases are targeted findings, not a general exclusion rule for all
counters. Missing dates, missing hourly timestamps, null values, and observed
zeros are distinct situations.

### Abrupt count drop at 243 boulevard Saint-Germain

The counter `100050132-101050132` (`243 boulevard Saint Germain NO-SE`) shows
a sharp change near the end of the validation period. Its daily count falls
from **1,812 on August 30, 2026** to **217 on August 31**, then to **10 on
September 1**. The hourly source contains 24 distinct hourly records on each
day from August 24 through September 21. On August 31, the drop begins at
09:00 local time; the hourly values from 11:00 onward are mostly zero.

This indicates a real change in the recorded series, rather than a missing
day or an incomplete day in the downloaded hourly file. It does **not**
establish why the change happened. A counter or site issue, a traffic change,
or another cause cannot be distinguished from these data alone.

At the September 7 validation cutoff, the next 14 days had **183 observed
counts** in total. The forecasts summed to approximately **15,069** for
SARIMA, **13,579** for SARIMA with French holidays, and **566** for LightGBM.
This illustrates how a persistent level shift can make a model trained on the
previous level substantially overforecast. There were no French public
holidays in this forecast horizon. These predictions are from the exploratory
run `run-20261204_100122-xnt9278z`; the final test period, starting September
22, was not used for this analysis.

#### Exploratory causal alert

As a diagnostic only, compare the mean of the last seven observed days up to
and including a cutoff with the mean of the preceding 28 calendar days. In
this exploratory check, a ratio below **0.20** was treated as a possible
abrupt drop; the older window had to contain at least 26 observed days, and
the recent window had to contain all seven. At the September 7 cutoff, this
counter had a recent mean of **17.7** and a preceding-window mean of
**1,686.6** (ratio **0.0105**), so it would be flagged.

The threshold is not calibrated or validated. In the 1,305 eligible
series-cutoff pairs from the benchmark, the check could be computed for
1,198 and flagged four; three of those four had a recent mean of zero. This
is evidence that the rule needs further evaluation, not that it reliably
identifies counter failures. A future implementation should use it as an
investigation signal only: do not automatically remove observations, exclude
a counter, or change a forecast based on this flag.

## Distribution and counter scales

The distribution of mean daily counts is right-skewed: most counters have
lower average counts, while a smaller number have substantially higher
averages. Counters therefore operate at different traffic scales.

High daily counts are candidates for investigation, not automatically errors.
No observations were removed solely because they were large. The daily sum
across counters is also affected by changing counter coverage and is used only
as an exploratory visualization, not as a fixed-network demand series.

## Temporal patterns

### Weekly profile

After normalizing each counter by its own mean, the median relative profile
across 112 counters is:

| Day | Median relative count |
|---|---:|
| Monday | 1.083 |
| Tuesday | 1.170 |
| Wednesday | 1.114 |
| Thursday | 1.148 |
| Friday | 1.005 |
| Saturday | 0.785 |
| Sunday | 0.674 |

The observed profile is lower on weekends, especially Sunday. This is a
descriptive pattern in the observed counter network; it does not establish a
cause or imply that every counter has the same pattern.

### Monthly profile and annual seasonality

The monthly profile varies, with higher relative counts observed in September
and lower values in January and December. These results are exploratory:
approximately 13 months of data provide only one annual cycle, and most months
are represented in only one year. Annual seasonality cannot be validated from
this dataset alone. Weather, holidays, trend, and year effects cannot be
separated using these counts alone.

## Implications for the forecasting POC

- Include a **weekly seasonal baseline** in the model comparison.
- Evaluate models with time-ordered backtesting; the descriptive EDA is not a
  substitute for out-of-sample evaluation.
- Do not replace missing observations with zero by default.
- Do not remove high counts automatically.
- Treat the all-zero counter as a candidate for exclusion from the forecasting
  benchmark because it has no observed variation over its recorded period;
  document this as a POC scope decision, not as a confirmed diagnosis of
  equipment failure.
- Treat annual seasonality as unvalidated until a longer, comparable history
  is available.

## Limitations

The dataset spans approximately 13 months, and counter coverage varies across
dates. The analysis is descriptive and does not establish causal effects of
weather, holidays, commuting, or leisure activity. The results describe
observations at the included counters, not a complete measure of all cycling
activity in Paris.

## Reproducibility

The EDA notebook contains the code and detailed outputs. Key charts are
available in [`figures/`](figures/). The notebook should run from top to bottom
with the project environment before the report is updated.
