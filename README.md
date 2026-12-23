# outbreak-backtest

Forecasting models for COVID-19, influenza and RSV, tested the hard way. Every forecast is made with
only the data that had been published on that day, then scored against the official CDC ensemble on
the same places and dates.

I started from a review of the [PanDict paper](https://doi.org/10.2478/ijanmc-2023-0065) (Liu 2023),
which forecast the first US Omicron wave from a single starting date. The question I kept coming back
to was whether a model like that still works across many waves, when it cannot see the future.

## What I found

![Error relative to the CDC ensemble](docs/img/headline.png)

Error is the weighted interval score, over all states, on dates the models were never tuned on.
Lines are 95% intervals from a bootstrap over blocks of weeks.

<!-- RESULTS -->
| Target | Test dates | Error vs CDC ensemble | Error vs CDC baseline | 95% interval coverage |
|---|---|---|---|---|
| Influenza hospital admissions | 37 | **1.22** (0.94 to 1.49) | 0.78 | 95% |
| COVID-19 hospital admissions | 59 | **1.03** (0.98 to 1.08) | 0.74 | 95% |
| RSV hospital admissions | 40 | **0.98** (0.84 to 1.16) | 0.79 | 94% |
| COVID-19 deaths, 2020 to 2023 | 87 | **1.09** (1.05 to 1.13) | 0.69 | 94% |
| COVID-19 hospital admissions, 2020 to 2022 | 70 | no weekly hub forecast | 0.77 (own flat baseline) | 94% |
<!-- /RESULTS -->

- **It beats the official baselines by 21% to 31%.** It is level with the CDC ensemble on recent
  COVID-19 and RSV seasons.
- **On pandemic deaths it lost to the CDC ensemble by 9%.** That is a small gap but a clear one, across
  87 weeks from July 2021 to February 2023. It was closest while deaths were rising (2% worse) and
  furthest behind while they fell (16% worse).
- **Hospital admissions are the signal that made deaths predictable.** Adding them cut the renewal
  model's error by 28% on the development dates. Nothing else I tried came close.
- **It does not beat CDC on flu, and the way it failed is instructive.** On the development seasons it
  looked 10% better than CDC. On the next season it was 22% worse. I kept both numbers because the gap
  between them is the best argument I have for locking a test set.
- **The failure is all about the peak.** The mechanistic half kept climbing after flu turned in early
  January 2026. While flu was rising the model was 9% better than CDC, and while it was falling it was
  65% worse.
- **The boosted trees alone matched CDC on flu (0.99).** I only know that after looking at the test
  set, so I am not promoting them to the headline.
- **Fancy weighting made almost no difference.** Weights that follow recent performance moved development
  scores by about 1% either way, so the ensemble is a plain average.

![US flu forecasts](docs/img/fan_flu.png)

![US COVID-19 forecasts](docs/img/fan_covid.png)

## Delta and Omicron

![US COVID-19 death forecasts](docs/img/fan_covid-deaths.png)

These use the pandemic archive, rebuilt week by week as it looked at the time. My national intervals are
much wider than CDC's, which you can see above. The tables only score states, so they don't show it. On the national total alone my error on deaths was 15% higher than CDC's.

![US COVID-19 admission forecasts, 2021 to 2022](docs/img/fan_covid-admissions.png)

No weekly CDC ensemble exists for admissions in the form I needed, so the only yardstick here is my own
flat baseline. Beating it by 23% is a much lower bar than the rows above. The Omicron peak in January
2022 is the worst miss. The forecast called for four more weeks of growth just as admissions peaked,
which is close to the mistake I made on flu.

## The Omicron paper, rerun

![Omicron replication](docs/img/omicron.png)

The paper's forecast replicates, and it even called the peak height weeks early. Its R0 of about 19
does not hold up. The model assumes a single first case, which forces very fast growth. Starting from
10,000 cases fits the same data better and drops R from 21 to 8. The full review is in
[docs/PAPER_REVIEW.md](docs/PAPER_REVIEW.md).

## How it works

| Piece | What it does |
|---|---|
| [Versioned data](src/outbreak/data.py) | Rebuilds what was public on each date, from CDC hub vintages |
| [Backfill correction](src/outbreak/backfill.py) | National totals get revised up by 6% to 12% on average after first release, so it learns the usual revision and adjusts |
| [Renewal model](src/outbreak/models/renewal.py) | Tracks the growth rate with a particle filter, with seasonality and depletion |
| [Boosted trees](src/outbreak/models/gbqr.py) | Learns from every state and all three viruses at once |
| [Ensemble](src/outbreak/ensemble.py) | Averages the two and adjusts interval width using past coverage |
| [EPSEIRV](src/outbreak/models/epseirv.py) | The paper's model, with its assumptions exposed as settings |

## Try it

```bash
git clone https://github.com/Edwardliubohan/outbreak-backtest
cd outbreak-backtest
pip install -e ".[dev]"

pytest                                    # offline, a few seconds
outbreak forecast flu 2026-12-19          # one date, every state
outbreak run --split test --arena rsv     # rerun one backtest
python scripts/omicron_replication.py     # rerun the paper
python scripts/make_report.py             # rebuild tables and figures
```

The pandemic archive is already in `data/pandemic_vintages.parquet`, and
`scripts/build_pandemic_vintages.py` rebuilds it. The first run downloads the rest from the CDC hubs. The commits are pinned, so you should get the same
numbers I did.

## Keeping it honest

- **No peeking.** A test replaces every later data release with garbage and checks that forecasts do
  not change by a single digit. I also compared our starting values with the ones CDC's own baseline
  used, and they agree on nearly every date for all three viruses. For pandemic deaths I checked three dates, and
  98% to 100% of states matched.
- **Tuned once, tested once.** All settings live in [config.py](src/outbreak/config.py). The commit that
  froze them comes before the commit with the test results.
- **One rerun, disclosed.** After the pandemic test I found that national totals were being summed from
  whichever states had reported. I fixed it and ran again with the same settings. Deaths stayed at 1.09
  and admissions went from 0.766 to 0.768. The first run is still in the git history.
- **Same questions for everyone.** Models are only compared on tasks both of them answered.

## What I am unsure about

- These are retrospective runs. Live submission to the CDC hubs is harder, and I have not done it.
- I had read CDC's own evaluation of the 2025-26 season before freezing the models. No setting was tuned
  on it, but I can't claim I was blind to how that season went.
- One flu season and part of a second is a small test. The flu interval runs from 0.94 to 1.49.
- The last few weeks of 2026 will still be revised.
- Pandemic admissions were tuned on only 11 dates, because the archive ran a week late from late February
  to mid August 2021. I left those weeks out instead of guessing.

Please do not use this for medical or public health decisions.

## Read more

- [Review of the paper](docs/PAPER_REVIEW.md)
- [What the field looks like at the end of 2026](docs/LITERATURE.md)
- [Ideas to improve these models, in math and in CS](docs/IDEAS.md)

## Data and credit

Admissions data and official forecasts come from the
[FluSight](https://github.com/cdcepi/FluSight-forecast-hub),
[COVID-19](https://github.com/CDCgov/covid19-forecast-hub) and
[RSV](https://github.com/CDCgov/rsv-forecast-hub) forecast hubs. Pandemic deaths are from
[JHU CSSE](https://github.com/CSSEGISandData/COVID-19) (CC BY 4.0) and pandemic admissions from HHS, both
through the [Delphi Epidata API](https://cmu-delphi.github.io/delphi-epidata/). Official death forecasts
come from the [COVID-19 Forecast Hub](https://github.com/reichlab/covid19-forecast-hub). The boosted model borrows its main idea
from [Flusion](https://arxiv.org/abs/2407.19054). The code is under the MIT license.
