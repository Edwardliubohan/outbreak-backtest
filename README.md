# PanDict, rebuilt

This repo rebuilds and extends the [PanDict paper](https://doi.org/10.2478/ijanmc-2023-0065) (Liu 2023).
The paper wanted one system that forecasts an epidemic and then tells hospitals what to do about it.
It proved the first half on one wave and only sketched the second. Here both halves run, and both are
tested.

![The planner on January 6, 2022](docs/img/dashboard.png)

That is the paper's own demo date and area. The plan uses only the weeks reported by then.

## What changed from the paper

| The paper | This repo |
|---|---|
| One national forecast, from one starting date | 306 hospital regions, replayed over 79 weeks of Delta and Omicron |
| Beds by state, with the bed equation misprinted | ICU and ward beds for each of about 5,000 hospitals |
| Every infected patient adds a bed | Learned from data. One more COVID-19 patient adds only about half a bed, because hospitals postpone other care |
| Shows who is short | Suggests who should help, with transfers, lent nurses, and beds to open |
| No way to load hospital data | Reads CDC's FHIR format for the weekly hospital report, or a spreadsheet |
| No error bars and no baseline | Ranges on everything, tuned on earlier waves and tested once on later ones |

My notes on the original are in [docs/PAPER_REVIEW.md](docs/PAPER_REVIEW.md). Its Omicron forecast
replicates. Its R0 near 19 does not hold up.

## Does it work

![Patients above the safe level, with and without the plan](docs/img/engine.png)

All of this comes from July 2021 to January 2023, which the engine was never tuned on.

- **Regional forecasts beat state ones, by a little.** Error on new COVID-19 patients is 6% lower than
  splitting a state forecast by each region's share (interval 4% to 8%), and 23% lower than assuming
  nothing changes (12% to 35%).
- **The plan removes more than half of the ward overload.** On an average day 4,596 ward patients were
  above 95% of staffed beds. With the plan it would have been 1,931, with 3,607 patients cared for elsewhere.
- **ICUs are harder.** Overload falls by a third, from 452 to 305. Perfect hindsight would have reached 65.
- **The epidemic forecast did not improve the transfers.** This surprised me most. A planner that ignores
  the epidemic and only looks at how full hospitals are does just as well two weeks out (57.6% against
  58.0% on wards, 33% each on ICUs). Most beds hold patients without COVID-19, and that part dominates.
- **The forecast helps with regional totals.** It is 20% better than "nothing changes" on COVID-19
  patients in hospital, and 4% better on ICU patients.

These savings are simulated. No patient was moved, and real transfers fail for reasons the data can't show.

## Try it

```bash
git clone https://github.com/Edwardliubohan/outbreak-backtest
cd outbreak-backtest
pip install -e ".[dev]"

outbreak serve            # the map, at localhost:8000
outbreak today            # beds each state may need in two weeks, from CDC's newest data
pytest                    # offline, under a minute
```

The replay works offline. The view of this week downloads public CDC data and takes about a minute the
first time.

## Connect a hospital

Set a token, start the server, and send counts. Pick whichever of these is easiest.

```bash
export OUTBREAK_TOKEN=$(openssl rand -hex 32)
outbreak serve

# 1. A report in CDC's FHIR format
curl -X POST localhost:8000/api/reports -H "Authorization: Bearer $OUTBREAK_TOKEN" \
     -H "Content-Type: application/fhir+json" --data-binary @report.json

# 2. A spreadsheet, one row per hospital per day or week
outbreak hospitals template > counts.csv      # prints the header to fill in
outbreak hospitals add counts.csv

# 3. Read straight from a hospital's FHIR server
FHIR_TOKEN=... outbreak hospitals pull https://fhir.example.org/r4

outbreak hospitals plan                       # one joint plan for everyone connected
```

The FHIR format is CDC's [SAFR hospital respiratory report](https://www.cdc.gov/nhsn/fhirportal/safr/ig/1.0.1/).
The plan is also on the map under "My hospitals".

- **Counts only.** A bundle holding any patient level record is refused whole.
- **It stays on your machine.** Reports go into one local SQLite file that git ignores.
- **Closed by default.** Without a token the hospital routes are shut, and the server listens on
  localhost only. Put it behind HTTPS before opening it to a network.
- **Quiet hospitals are left out.** After three weeks without a report a hospital is dropped from the
  plan and named, since its old numbers could send patients to a full building.

I have tested this with CDC's published example report and made-up hospitals. No real hospital has been
connected yet. That takes their credentials and a data agreement.

## How the engine works

| Step | What it does |
|---|---|
| [Connect](src/outbreak/engine/connect.py) | Reads FHIR, spreadsheets and CDC's public file into one table |
| [Regional forecast](src/outbreak/engine/regional.py) | New patients per region for four weeks. Growth in nearby regions counts as an early sign |
| [Bed demand](src/outbreak/engine/demand.py) | Turns new patients into full beds, using each hospital's own history |
| [Plan](src/outbreak/engine/plan.py) | A linear program that picks moves before demand is known, up to 100 miles, without overfilling the helpers |
| [Replay](src/outbreak/engine/replay.py) | Runs all of it week by week through the pandemic and scores it |
| [Server](src/outbreak/engine/server.py) | The map, the plan and hospital intake |

Live plans use state forecasts, because CDC's current public file stops at the state level.
Regional forecasts come back once enough hospitals in a region are connected, and I have not built that
switch yet.

## Are the virus forecasts any good

Error is the weighted interval score, so lower is better and 1.00 is a tie.

<!-- RESULTS -->
| Target | Test dates | Error vs CDC ensemble | Error vs CDC baseline | 95% interval coverage |
|---|---|---|---|---|
| Influenza hospital admissions | 37 | **1.22** (0.94 to 1.49) | 0.78 | 95% |
| COVID-19 hospital admissions | 59 | **1.03** (0.98 to 1.08) | 0.74 | 95% |
| RSV hospital admissions | 40 | **0.98** (0.84 to 1.16) | 0.79 | 94% |
| COVID-19 deaths, 2020 to 2023 | 87 | **1.09** (1.05 to 1.13) | 0.69 | 94% |
| COVID-19 hospital admissions, 2020 to 2022 | 70 | no weekly hub forecast | 0.77 (own flat baseline) | 94% |
<!-- /RESULTS -->

They beat CDC's baselines by 21% to 31%. They tie the CDC ensemble on recent COVID-19 and RSV, and lose
on pandemic deaths by 9%. Flu looks worse than CDC too, though its range still includes a tie. The
charts, the failures and the checks against peeking are in [docs/BACKTESTS.md](docs/BACKTESTS.md).

```bash
outbreak forecast flu 2026-12-19          # one date, every state
outbreak run --split test --arena rsv     # rerun one backtest
python scripts/replay_pandemic.py test    # rerun the hospital replay
python scripts/omicron_replication.py     # rerun the paper
python scripts/make_report.py             # rebuild tables and figures
```

## What I am unsure about

- **The replay uses final hospital numbers.** Weekly files weren't archived for every hospital. In the
  New England releases that were, first reports differed from final ones by 0.4% on admissions and
  under 0.1% on beds, so I expect little change.
- **95% of staffed beds is my line.** Another safe level would give other totals.
- **A bed is not just a bed.** The planner knows nothing about specialties, insurance, ambulances or what
  a patient wants. Treat its output as a list of calls to make.
- **Lent nurses are untested.** The replay only moves patients, so I can't say how well staff sharing
  works.

Please do not use this for medical or public health decisions.

## Read more

- [Review of the paper](docs/PAPER_REVIEW.md)
- [Backtests of the virus forecasts](docs/BACKTESTS.md)
- [What the field looks like at the end of 2026](docs/LITERATURE.md)
- [Ideas to improve these models, in math and in CS](docs/IDEAS.md)

## Data and credit

Hospital reports are from HHS, through the [Delphi Epidata API](https://cmu-delphi.github.io/delphi-epidata/).
Hospital regions are from the [Dartmouth Atlas](https://www.dartmouthatlas.org/), and the map outlines from
[us-atlas](https://github.com/topojson/us-atlas), built on Census shapes. Current bed counts are from
[CDC NHSN](https://data.cdc.gov/d/ua7e-t2fy).

Admissions data and official forecasts come from the
[FluSight](https://github.com/cdcepi/FluSight-forecast-hub),
[COVID-19](https://github.com/CDCgov/covid19-forecast-hub) and
[RSV](https://github.com/CDCgov/rsv-forecast-hub) forecast hubs. Pandemic deaths are from
[JHU CSSE](https://github.com/CSSEGISandData/COVID-19) (CC BY 4.0), also through Delphi, and official death
forecasts from the [COVID-19 Forecast Hub](https://github.com/reichlab/covid19-forecast-hub). The boosted
model borrows its main idea from [Flusion](https://arxiv.org/abs/2407.19054). The code is under the MIT
license.
