# The virus forecasts, tested the hard way

This page covers the state and national forecasts that feed the bed planner. Every forecast is made
with only the data that had been published on that day, then scored against the official CDC ensemble
on the same places and dates.

![Error relative to the CDC ensemble](img/headline.png)

Error is the weighted interval score, over all states, on dates the models were never tuned on.
Lines are 95% intervals from a bootstrap over blocks of weeks. The full table is in the
[README](../README.md#are-the-virus-forecasts-any-good).

## What I found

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

![US flu forecasts](img/fan_flu.png)

![US COVID-19 forecasts](img/fan_covid.png)

## Delta and Omicron

![US COVID-19 death forecasts](img/fan_covid-deaths.png)

These use the pandemic archive, rebuilt week by week as it looked at the time. My national intervals are
much wider than CDC's, which you can see above. The tables only score states, so they don't show it. On the national total alone my error on deaths was 15% higher than CDC's.

![US COVID-19 admission forecasts, 2021 to 2022](img/fan_covid-admissions.png)

No weekly CDC ensemble exists for admissions in the form I needed, so the only yardstick here is my own
flat baseline. Beating it by 23% is a much lower bar than the rows above. The Omicron peak in January
2022 is the worst miss. The forecast called for four more weeks of growth just as admissions peaked,
which is close to the mistake I made on flu.

## Keeping it honest

- **No peeking.** A test replaces every later data release with garbage and checks that forecasts do
  not change by a single digit. I also compared our starting values with the ones CDC's own baseline
  used, and they agree on nearly every date for all three viruses. For pandemic deaths I checked three dates, and
  98% to 100% of states matched.
- **Tuned once, tested once.** All settings live in [config.py](../src/outbreak/config.py). The commit that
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
