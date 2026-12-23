# Review of Liu (2023), the PanDict paper

Bohan Liu, "Application of PanDict System Based on EPSEIRV and SI3R Models in Epidemic Forecasting
and Healthcare Resource Planning", IJANMC 8(3), 46 to 56.
[doi.org/10.2478/ijanmc-2023-0065](https://doi.org/10.2478/ijanmc-2023-0065).

I read the full text and reran the public notebook behind it
([123Bohan/LBH](https://github.com/123Bohan/LBH)). Everything quoted below comes from
[`scripts/omicron_replication.py`](../scripts/omicron_replication.py) and lands in
`results/omicron_*.csv`.

## The short version

The Omicron forecast holds up better than I expected. The R0 estimate does not hold up, and the
reason is fixable. The biggest gap is evidence, because one wave in one country cannot show that a
model forecasts well.

## What works

- **The forecast replicates.** Fitting the first 44 days gives a peak of 26.2% against an observed
  27.3%, with an error of about 3 percentage points over the following weeks.
- **It would have worked earlier too.** I refit it on each earlier day. By 14 December it already
  put the peak at 26.7%, though about eleven days too soon. It beat "tomorrow looks like today" on
  most of the dates I tried, but not on 1 or 4 January, right around the peak.
- **The question is a good one.** Linking transmission, variants and beds in one system is how
  public health teams think about the problem.

## What needs fixing

### 1. R0 near 18.8 comes from an assumption, not from the data

The model starts with exactly one exposed person on 22 November. One person has to become tens of
millions by early January, so the fit is forced into very fast growth. Omicron really arrived many
times over. I kept everything else the same and only changed the number of starting cases.

| People exposed on day 0 | Early reproduction number | Error on the fitted days |
|---|---|---|
| 1 (as published) | 20.9 | 0.0175 |
| 100 | 13.6 | 0.0143 |
| 10,000 | 8.0 | **0.0113** |
| 100,000 | 5.8 | 0.0159 |

The data prefer about 10,000 seeds, and the reproduction number falls by more than half. The
infectious period matters as well. The paper uses 11 days, while the Omicron generation interval is
about 3 days ([Park et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10235974)). The growth
rate in the positivity data from 17 to 28 December gives a reproduction number of 3.7 even with the
paper's own 3 and 11 day periods. For comparison, a review of early studies found a mean R0 of 9.5
and a mean effective R of 3.4
([Liu and Rocklöv 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8992231/)).

The text also gives more than one value for the headline number (18.9 and 18.8), and the notebook's
saved output shows 20.3.

### 2. Density and contact time do not add information

The new infection term is `mu * (1 - exp(-p * pi * r^2 * D * I / N))`. When infections are rare this
is just `beta * I / N` with `beta = mu * p * pi * r^2 * D`. Those four quantities only appear as one
product, so data from one place cannot separate them. It is standard SEIRV in new clothes until
prevalence gets high.

What is really new is the ceiling. Daily risk can never exceed `mu`, and that ceiling sets the
height of the peak. It is an interesting idea. It deserves to be estimated and tested openly,
because the result depends on it a lot.

| Ceiling `mu` | Predicted peak |
|---|---|
| Half the notebook value | 16.8% |
| Notebook value, 0.045 per day | 26.2% |
| Value in the paper text, 2.97 / 24 | 42.1% |
| No ceiling | 62.3% |

### 3. The paper and the code disagree

- The paper sets `mu` to 2.97 / 24. The notebook uses 2.96 divided by the area of a circle with
  radius 4.56. With the published value the forecast misses badly (42% against 27%).
- Population density never appears in the notebook.
- The paper says Delta was removed by running the model on Delta. The notebook subtracts a straight
  line that falls by 0.1 points a day.
- The paper says the fit minimizes root mean square error. The notebook minimizes absolute error.
- Equation 18, meant to be the hospital bed formula, is a copy of equation 17.
- The hospital bed code is not in the public repository, so I could not rerun that half.

I can't tell from the notebook when the ceiling value was chosen. A dated commit made before the peak
would settle whether the forecast was truly blind.

### 4. Test positivity is not prevalence

The model matches the share of people infected to the share of tests that are positive. People who
get tested are mostly people who feel sick, and home tests were spreading in that same month. Hospital
admissions or wastewater are safer targets, and an observation model should sit between infections
and data.

### 5. The variant conclusion is built into the assumptions

SI3R assumes recovery from one strain protects fully against the other, and that nobody is
reinfected. A mutant then has nobody to infect, so it always dies out. The paper concludes that a new
variant must escape immunity, which is correct, but the simulation could not have said anything
else. BA.4 and BA.5 later spread by escaping immunity. Partial cross-immunity and waning would turn this
into a real test.

### 6. There is no baseline, no uncertainty and one test case

There is a single forecast from a single date with no error figure in the text. The only comparison
is SEIRV with its exponent locked at 1.2. The claim that the model would "greatly reduce excess
deaths" has nothing behind it yet.

### 7. The hospital half stops too early

This is the part I found most worth building. The paper compares expected patients with free beds, state
by state, for New England. Three things keep it from being a plan.

- **A state is too big.** One hospital can be full while another twenty miles away has room, and a state
  total hides both.
- **It counts every infected patient as an extra bed.** In the pandemic records one more COVID-19 patient
  added only about half a bed, since hospitals put off other care. When I first copied the one to one rule,
  my plans got worse than a planner with no forecast at all.
- **It says who is short and leaves it there.** The useful answer is who should help.

## What I would do with it

1. Reframe the contribution as a saturating force of infection, and compare it with the usual
   alternatives across many waves.
2. Estimate the seeding, the ceiling and the reporting rate together, and give intervals.
3. Fix the generation interval from published studies, since growth data alone cannot identify it.
4. Fit admissions rather than positivity, using only data that existed on the forecast date.
5. Add waning and cross-immunity to SI3R, and drive it with sequence counts.
6. Score everything against a flat baseline and the CDC ensemble.
7. Forecast by hospital region, plan by hospital, and test the plan on waves it never saw.

This repo does 4, 6 and 7. The rest is still open, and [IDEAS.md](IDEAS.md) says where I would start.
