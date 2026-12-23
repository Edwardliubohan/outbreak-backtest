# Ways to make these models better

Ordered by how much I think each would help for the effort. The first group is already in this repo.

## Already here

| Idea | Side | Where |
|---|---|---|
| Backtest on data as it looked that day | CS | `data.py` |
| Correct for reports that arrive late | Math | `backfill.py` |
| Growth-rate renewal model with a particle filter | Math | `models/renewal.py` |
| Boosted quantile trees pooled over places and diseases | CS | `models/gbqr.py` |
| Equal average with adaptive conformal interval widths | Math | `ensemble.py` |
| Depletion term that slows growth late in a season | Math | `models/renewal.py` |
| Regional forecasts that watch growth next door | Math | `engine/regional.py` |
| Bed demand with a learned crowding effect | Math | `engine/demand.py` |
| Two-stage linear program for transfers and lent nurses | CS | `engine/plan.py` |
| One reader for FHIR, spreadsheets and CDC's public file | CS | `engine/connect.py` |

Five things surprised me on the way.

- Hospital admissions cut the renewal model's error on COVID-19 deaths by 28% on the development
  dates. A good leading signal beat every modelling trick I tried.
- Depletion cut the renewal model's flu error by about 15% on the development seasons, and it was still
  not enough at the January 2026 peak. A linear pull is too gentle for a sharp turn.
- The epidemic forecast added nothing to two week transfer plans. Knowing how full each hospital is today
  did all the work.
- Weights that follow recent performance made almost no difference against a plain average.
- Smaller, smoother trees beat bigger ones on flu and RSV, and lost slightly on COVID-19.

## The bed planner

1. **Forecast the ordinary patients.** Most beds hold people without a respiratory virus, and I think that is
   where most of the gap to perfect hindsight comes from. Holidays, weekdays and surgery schedules are the obvious
   signals. I would do this before anything else on this page.
2. **Report daily.** Weekly averages hide the bad Tuesday. The connector already takes daily counts.
3. **Plan further ahead for staff.** Hiring and training take longer than two weeks, and that is where the
   epidemic forecast should finally earn its keep. This is a guess I have not tested.
4. **Add what a transfer center knows.** Specialty, ambulance time and willingness to accept. This needs a
   real hospital partner.
5. **Switch live plans to regions** once enough hospitals in a region are connected.

## Math

1. **Predict the turn, not just the level.** This is where my own model lost to CDC. Give the model two
   regimes, rising and falling, with a weekly chance of switching that depends on how long growth has
   lasted and how much of the season is used up. I would try this first.
2. **Full joint inference.** Estimate seeding, reporting rate, generation interval and transmission
   together in PyRenew or Stan, with priors from published studies. This directly fixes the R0
   problem in the paper review.
3. **Let neighbors talk properly.** The regional model already takes a hint from growth nearby, which cut its
   error from 0.87 to 0.82 of the flat baseline on development dates. A full spatial covariance is next.
4. **Waning and strains.** Track immunity by strain with partial cross-protection, and feed in
   variant shares from multinomial logistic regression.
5. **Coherent totals.** Reconcile state and national forecasts so they add up.
6. **Score what matters.** Use WIS on both raw and log scales, plus an outbreak-weighted score that
   counts turning points more.

## CS

1. **Pretrain on simulated epidemics.** Mantis and Influpaint both show this pays. Generate a few
   hundred thousand SEIR and renewal epidemics with realistic reporting noise, pretrain, then
   fine-tune on real seasons. A mix of real and simulated data beat either one alone.
2. **Add a zero-shot foundation model to the ensemble.** TabPFN-TS did well with no training, so it
   is cheap diversity.
3. **Neural transmission inside a mechanistic model.** Keep the known equations and let a small
   bounded network drive only the transmission rate. Compare it with the particle filter before
   believing it.
4. **More signals.** Emergency visits are already in the hub files, and wastewater is public. Test
   each one with and without, since extra signals sometimes hurt.
5. **Automated model search.** Let an agent propose model code and score it on the dev split. The
   danger is overfitting the benchmark, so the test split has to stay locked.
6. **Submit live.** Real-time submission to the CDC hubs is the only test nobody can argue with.
