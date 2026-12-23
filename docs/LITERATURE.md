# What the field looks like at the end of 2026

I focused on work from 2025 and 2026, plus the older papers those keep building on. The last column
says how much I actually read, since a summary of an abstract deserves less trust than a full read.

## The main things I took away

1. **Ensembles are still the safest bet, but single models now beat them.** Google's entry ranked
   first of 39 in CDC's 2025-26 flu evaluation and the FluSight ensemble came seventh.
2. **Everyone misses turning points.** CDC reports that ensemble interval coverage fell sharply
   around the December 2025 peak. This is the most valuable open problem.
3. **Borrowing data beats fancier architecture.** Flusion won 2023-24 by training on several
   surveillance signals at once. Simulated epidemics are now used the same way.
4. **Physics-informed networks have not earned their reputation yet.** In a November 2026 comparison
   on real London data, neither the network nor the mechanistic model beat a last-value baseline.
5. **Calibration gets skipped.** Influpaint ranked first on error in 2024-25 while its 50% intervals
   covered only 15% of outcomes.
6. **Wastewater helps less than people hope for admissions.** CDC's own test found about the same
   accuracy with and without it.

## Forecast evaluation

| Work | What it shows | Read |
|---|---|---|
| [CDC FluSight 2025-26 evaluation](https://www.cdc.gov/flu-forecasting/evaluation/2025-2026-report.html) (Sept 2026) | 33 of 39 eligible models beat the baseline. The ensemble placed 7th. Coverage collapsed near the peak. | Full |
| [A Decade of CDC FluSight](https://www.medrxiv.org/content/10.64898/2026.06.05.26354941v1.full), Hines et al. (June 2026) | No model type wins consistently on hospital targets. Ensembles were top five in 8 of 9 seasons. Teams with past experience beat the baseline 79% of the time, new teams 47%. | Full, without tables |
| [Quantifying advances in forecast skill](https://sciety.org/articles/activity/10.64898/2026.09.29.26364307) (Sept 2026) | Flu forecasts have steadily improved over ten years. COVID-19 results are mixed. | Abstract |
| [From naive to foundation](https://www.medrxiv.org/content/10.64898/2026.05.11.26352889v1.full), Wang, Li and Perra (May 2026) | Zero-shot TabPFN-TS was the best single model across nine European countries. The RespiCast ensemble was strongest at longer horizons. | Results section |
| [IDOBE](https://arxiv.org/abs/2604.18521), Adiga et al. (April 2026) | Benchmark of over 10,000 outbreaks across 13 diseases. Simple networks were most robust, and statistical models had a slight edge before the peak. | Partial |
| [Evaluation on synthetic outbreaks](https://arxiv.org/abs/2503.22494), Bechade, Lundh and Gerlee | Skill depends heavily on the epidemic's stage, and an adaptive ensemble beats fixed ones. | Search summary |
| [Cramer et al. 2022](https://doi.org/10.1073/pnas.2113561119) | The COVID-19 mortality ensemble was the most consistent of all models. The reference point for the pandemic years. | Abstract |

## Machine learning and foundation models

| Work | What it shows | Read |
|---|---|---|
| [Mantis](https://arxiv.org/abs/2508.12260), Dudley et al. | A foundation model trained only on simulations. On state COVID-19 deaths it scored a relative WIS of 0.63, against 0.61 for the CDC ensemble. | Partial |
| [Influpaint](https://arxiv.org/abs/2604.24913), Lemaitre and Lessler (2026) | Diffusion model that treats an epidemic season as an image. A mix of 30% real and 70% simulated data worked best. Badly overconfident in real time. | Partial |
| [AI-written forecasting software](https://arxiv.org/abs/2509.06503) (Google, 2025) and its [prospective follow-up](https://research.google/pubs/prospective-multi-pathogen-disease-forecasting-using-autonomous-llm-guided-tree-search/) | A language model searches over forecasting code. It matched or beat the hub ensembles for flu, COVID-19 and RSV, according to its authors. | Search summary |
| [Flusion](https://arxiv.org/abs/2407.19054), Ray et al. (2025) | Boosted trees plus a Bayesian autoregression, trained across signals. Best FluSight model of 2023-24. The boosted model here follows its idea. | Search summary |
| [Graph neural networks in epidemic modeling](https://arxiv.org/abs/2403.19852) (2024) | Survey of spatial deep learning for epidemics. | Search summary |
| [LLMs for spreading dynamics](https://arxiv.org/abs/2602.08085) (2026) | Survey of language models in epidemic modeling, surveillance and management. | Search summary |

## Mechanistic and hybrid models

| Work | What it shows | Read |
|---|---|---|
| [Physics-informed networks against mechanistic models](https://arxiv.org/abs/2611.18389), Rama et al. (Nov 2026) | Mechanistic wins on simulated data, the network wins on London deaths, and both lose to the baseline there. The network's 90% intervals covered 32% to 55% on simulated waves. | Partial |
| [How (Not) to Hybridize](https://arxiv.org/abs/2602.06323) (Feb 2026) | Plain neural ODEs fail when only some compartments are observed. Modeling changing transmission explicitly cut long-horizon error by 15% to 35%. | Search summary |
| [Universal differential equations for hospital demand](https://arxiv.org/abs/2602.21588) (Feb 2026) | A bounded neural contact rate inside an SEIR model, trained on agent-based simulations. | Search summary |
| [Wastewater-informed renewal model](https://www.medrxiv.org/content/10.64898/2026.02.23.26346887v1.full), Johnson et al. (Feb 2026) | Accuracy was similar with and without wastewater across 52 jurisdictions. | Partial |
| [PyRenew](https://github.com/CDCgov/PyRenew) (CDC) | Open library for renewal models with several signals. A strong base for a full Bayesian version of the model here. | Docs summary |

## Hospital planning

I read these only as abstracts or search summaries, so take the numbers as the authors' claims.

| Work | What it shows | Read |
|---|---|---|
| [Interhospital transfers in Ontario](https://doi.org/10.1287/msom.2025.0497) (2025) | A queueing network of transfers cut patients above 95% occupancy by up to 48% on wards and 26% in ICUs. My replay found 58% and 33% on US data, with a different setup, so the two are not directly comparable. | Search summary |
| [Robust surge transfers](https://arxiv.org/abs/2403.15738) (2024) | Mixed integer program for moving patients when demand is uncertain. | Search summary |
| [Optimal resource and demand redistribution](https://arxiv.org/abs/2011.03528), Parker et al. (2020) | Linear programs that move COVID-19 patients and staff between hospitals. The planner here follows the same idea. | Search summary |
| [Bed scheduling](https://pmc.ncbi.nlm.nih.gov/articles/PMC12469283/), Shams Eddin and El Hajj (2025) | Optimization of beds inside a hospital, one level below this engine. | Search summary |
| [CDC SAFR guide](https://www.cdc.gov/nhsn/fhirportal/safr/ig/1.0.1/) | The FHIR format for the hospital respiratory report. The connector reads it. | Partial |

## Variants

| Work | What it shows | Read |
|---|---|---|
| [Fitness models for variant frequency](https://pmc.ncbi.nlm.nih.gov/articles/PMC11410224/), Abousamra, Figgins and Bedford (2024) | Multinomial logistic regression forecasts variant shares 30 days ahead with a mean error of 6% to 12%. About 1,000 sequences a week is enough. | Most |
| [CoVFit](https://www.nature.com/articles/s41467-025-59422-w) (May 2025) | A protein language model that predicts variant fitness from the spike sequence. I found no direct comparison with the regression approach, which looks like an open gap. | Search summary |

## Omicron parameters used in the paper review

| Work | Value | Read |
|---|---|---|
| [Park et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10235974) | Mean Omicron generation interval of 3.0 days (2.7 to 3.2) | Search summary |
| [Liu and Rocklöv 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8992231/) | Mean R0 of 9.5 and mean effective R of 3.4 in the table. The abstract gives 8.2 and 3.6. | Most |
