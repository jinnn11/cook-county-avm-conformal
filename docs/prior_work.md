# Prior work, novelty search and source checks

Searches run on 2026-12-09. They are not exhaustive: Google Scholar and paywalled journals were not
searched directly, the arXiv API matches titles, abstracts and metadata rather than full text, and
GitHub search sees only public repositories and their descriptions. The repo therefore never
claims to be the first to do anything; it states what this search found.

## 1. Novelty search

### Queries

| Where | Query | What came back |
|---|---|---|
| arXiv API (`all:` fields) | conformal AND "automated valuation" | Only Hjort et al. (arXiv:2312.06531) |
| arXiv API | conformal AND "house price" | Hjort et al.; GeoConformal prediction (arXiv:2412.08661); GeoUniCP (arXiv:2612.12519) |
| arXiv API | conformal AND "property tax" | nothing |
| arXiv API | conformal AND "Cook County" | nothing |
| arXiv API | conformal AND assessor | unrelated papers (software requirements, AI standards, data sharing) |
| arXiv API | conformal AND "real estate" | method papers that use real-estate data as one example (arXiv:2510.16224, arXiv:2609.23350); no assessment or price-tier audit |
| arXiv API | "equalized coverage" AND housing | nothing |
| arXiv API | mondrian AND conformal AND house | nothing |
| GitHub repositories | conformal + "cook county" | nothing |
| GitHub repositories | conformal + assessor; conformal + "property tax" | one unrelated hit each |
| GitHub repositories | conformal + AVM / "automated valuation" / house price / housing prices; mondrian conformal house | conformal house-price projects on teaching datasets (Ames, California, King County, Melbourne) and a few AVM demos; Hjort's code for conformal AVMs (`adhjort/ConformalPrediction`); none uses Cook County assessor data or audits coverage by price tier year by year |
| GitHub issues, `org:ccao-data` | interval; uncertainty; conformal; "prediction interval"; confidence interval | no issue mentions conformal prediction or prediction intervals; see below |
| Web search | conformal prediction with Cook County / assessor / AVM / house prices; "equalized coverage" with real estate; Mondrian conformal with house prices | the housing papers in the next table |

### Closest prior work found

| Work | What it does | Difference here |
|---|---|---|
| Hjort, Hermansen, Pensar & Williams, "Uncertainty quantification in automated valuation models with spatially weighted conformal prediction", arXiv:2312.06531 (v2, 30 Jan 2025) | Spatially weighted conformal prediction for an Oslo AVM. Full text checked: a random split of 2016-2017 sales (time order ignored); coverage audited across 15 city districts and a spatial grid; no coverage by price level; no sale-validation or repeat-sale analysis | Price tiers; time-forward test years across a rate shock; validated-vs-all evaluation sample; repeat-sale effect; a production assessor's data and model class |
| Hjort, "House Price Prediction with Confidence: Empirical Results from the Norwegian Market", COPA 2022, PMLR 179:313-315 | Split conformal, CQR and Mondrian CQR around a random-forest price model on 2018-2019 Oslo sales; the author's poster reports Mondrian CQR giving more even coverage across city districts | Groups here are predicted-price deciles (plus townships and income groups), evaluated time-forward |
| Hjort, Williams & Pensar, "Clustered Conformal Prediction for the Housing Market", COPA 2024, PMLR 230:366-386 | Clusters sparse Norwegian municipalities to calibrate conformal intervals per cluster | Same contrast: geography-based groups, not price tiers under time shift |
| Bellotti, "Reliable region predictions for automated valuation models", *Annals of Mathematics and Artificial Intelligence* 81(1-2):71-84, 2017 | Conformal nearest-neighbour region predictions for individual properties and market segments | Modern gradient-boosted AVM, tier-wise coverage audit, time-forward evaluation |
| Bastos & Paquette, "On the uncertainty of real estate price predictions", *Journal of Property Research* 42(1):1-19, 2025 (doi:10.1080/09599916.2024.2403998) | Conformalized quantile regression on San Francisco Bay Area prices reaches the target coverage, while plain quantile regression under-covers | Per-tier and per-year coverage, the sale-validation sample, the cost in width of tier-aware calibration |
| Lou, Luo & Meng, "GeoConformal prediction", arXiv:2412.08661; Luo, "GeoUniCP", arXiv:2612.12519 (8 Dec 2026) | Geographically weighted conformal prediction, with house prices as one application; GeoUniCP ties validity to the observation design | General spatial-uncertainty methods; no price tiers, assessment data or time-forward audit |
| Acevedo Villena, Lu, Wagner & Sparer, "Fair Property Tax: Reducing Regressivity in Machine-Learning Valuation", arXiv:2611.27009 (v1, 20 Nov 2026), with the CCAO | Training penalties that cut point-estimate regressivity (PRB) by roughly 39-49% in the CCAO workflow; the abstract says the Direct method is now in the CCAO's public residential valuation software | Uncertainty, not point bias; complementary. Optional stretch: re-run H1 with that penalty |
| Romano, Barber, Sabatti & Candès (2020), *Harvard Data Science Review*; Barber, Candès, Ramdas & Tibshirani (2021), *Information and Inference* | Equalized coverage across groups, and the impossibility of exact conditional coverage without assumptions | The fairness frame applied to price tiers, townships and income groups under time shift |
| Avenancio-León & Howard (2022), *Quarterly Journal of Economics* | The assessment gap: higher effective tax rates for Black and Hispanic homeowners | Public-interest context for the tract-income audit (cited, not re-run) |

### The CCAO's own work on intervals

- The model-res-avm README describes LightGBM with COD, PRD, PRB and MKI and says nothing about
  prediction intervals (re-checked 2026-12-09).
- In the ccao-data organization, no issue or pull request mentions conformal prediction or
  prediction intervals. The closest is model-res-avm pull request 436, "Test quantile objective
  function" (opened 4 Feb 2026, closed 24 Mar 2026). It was closed because the regressivity
  penalty served its purpose better, and a maintainer noted that the quantile functions could help
  build uncertainty bounds as a separate piece of work.
- assessr issue 31, "Add Vertical Equity Indicator" (opened 9 Nov 2026, open), tracks the IAAO's
  new vertical-equity measure (section 2).

### What this project adds, as far as this search found

No public work found audits conformal price-interval coverage **by predicted-price tier,
time-forward across several years** on a **production assessor's training data**, separates the
in-window and next-year parts of the gap, measures how the **assessor's validated-sales sample**
changes coverage, or splits the misses by **repeat-sale status**. The README never claims to be first: it names
the closest applied work (Hjort et al.) and how this project differs, and links here.

## 2. IAAO Standard on Ratio Studies: edition check

- **A newer edition exists.** The IAAO Board of Directors approved an updated *Standard on Ratio
  Studies*; the document's cover reads "Approved September 2026", and the IAAO's exposure-draft
  page announces the approval and notes that the previous version was approved in 2013. Exposure
  drafts were released in 2025 and on 1 May 2026.
  Sources: <https://www.iaao.org/about/board-of-directors/governing-documents/ratio-studies-exposure-draft/>
  and <https://www.iaao.org/wp-content/uploads/Standard_on_Ratio_Studies.pdf>.
- **What matters for this project** (2026 edition):
  - COD for improved residential property: 5.0 to 15.0 in general; 4.0 to 10.0 for newer or more
    homogeneous areas; 10.0 to 20.0 for rural, seasonal or manufactured housing (Table 11.1).
    Valuation level 0.90 to 1.10.
  - Vertical equity: the new **Vertical Equity Indicator (VEI)** is the preferred measure
    (acceptable range -10% to 10%, with a confidence-interval test; Appendix E). PRB remains with
    -0.05 to 0.05. PRD remains with 0.98 to 1.03, and the standard says this is the last edition
    that will accept it.
- **Decision.** The project cites the 2026 edition, reports COD, PRD and PRB against its ranges,
  and adds the VEI as a secondary, descriptive vertical-equity statistic (PREREGISTRATION.md,
  docs/decisions.md). The 2013 edition's COD, PRD and PRB ranges are unchanged in substance in the
  2026 edition.

## 3. Federal Register check: the interagency AVM rule

- **Citation verified:** "Quality Control Standards for Automated Valuation Models", final rule,
  89 FR 64538 (7 August 2024), FR Doc. 2024-16197, effective 1 October 2025, issued jointly by the
  OCC, the Federal Reserve Board, the FDIC, the NCUA, the CFPB and the FHFA. Source:
  <https://www.govinfo.gov/content/pkg/FR-2024-08-07/html/2024-16197.htm> (the same document as the
  federalregister.gov page).
- **Content:** institutions must adopt policies to ensure a high level of confidence in AVM
  estimates, protect against data manipulation, avoid conflicts of interest, require random sample
  testing and reviews, and comply with applicable nondiscrimination laws (the fifth factor).
- **Scope:** the rule covers AVMs used by mortgage originators and secondary
  market issuers in credit and securitization decisions. It does not regulate property-tax
  assessment models; the preamble's one tax-assessment example falls outside it. So this project
  cites it only as context for lenders' AVMs, not as a rule that applies to the CCAO.

## 4. Published CCAO performance figures

- The model-res-avm README lists the metrics it computes (RMSE, MAE, MAPE, COD, PRD, PRB, MKI) but
  publishes no figures; run-level performance is shown in internal dashboards.
- The CCAO's website posts township valuation reports, but those describe assessments at the lien
  date, not next-year forecasts with a frozen time feature, so they are not comparable with this
  project's point metrics.
- MODEL_CARD.md therefore reports the full model's COD, PRD, PRB and VEI against the IAAO ranges
  and states plainly that no comparable published CCAO figure was found.

## 5. Sources for DATA.md facts

- Class definitions: CCAO, "Definitions for the Codes for Classification of Real Property"
  (dated 04/03/2018), read from the archived copy at
  <https://www.lincolninst.edu/sites/default/files/gwipp/upload/sources/Illinois/2018/il_cook_county_assessor_def_of_classes_apr_2018.pdf>.
- Sale-validation reasons: <https://github.com/ccao-data/model-sales-val> (README).
- Triads: the CCAO's R package `ccao` (`town_get_triad`): each township lies in one of three
  triads, each reassessed every three years.
- The model-res-avm README's assessment-year-2026 changelog: analyst hand-review added to sale
  validation, with analyst decisions overriding the algorithm.

## 6. Sources of the methods

- Split conformal and Mondrian (group-wise) conformal prediction: Vovk, Gammerman & Shafer (2005),
  *Algorithmic Learning in a Random World*, Springer; Lei, G'Sell, Rinaldo, Tibshirani & Wasserman
  (2018), "Distribution-free predictive inference for regression", *Journal of the American
  Statistical Association*.
- Normalized conformal scores (NCP-B): Papadopoulos, Gammerman & Vovk (2008), "Normalized
  nonconformity measures for regression conformal prediction", *Proceedings of the IASTED
  International Conference on Artificial Intelligence and Applications (AIA 2008)*; Lei et al.
  (2018).
- Conformalized quantile regression (CQR-B, MCQR-dec): Romano, Patterson & Candès (2019),
  "Conformalized quantile regression", *NeurIPS*.
- Adaptive conformal inference (ACI-dec): Gibbs & Candès (2021), "Adaptive conformal inference
  under distribution shift", *NeurIPS*.
- Time-decay weights (TCP): Barber, Candès, Ramdas & Tibshirani (2023), "Conformal prediction
  beyond exchangeability", *Annals of Statistics*.
- Weighted conformal under covariate shift (WCP-oracle, not built): Tibshirani, Barber, Candès &
  Ramdas (2019), "Conformal prediction under covariate shift", *NeurIPS*.
- Conditional conformal (CC, not built): Gibbs, Cherian & Candès (2025), "Conformal prediction with
  conditional guarantees", *Journal of the Royal Statistical Society, Series B*.
- Interval score: Gneiting & Raftery (2007), "Strictly proper scoring rules, prediction, and
  estimation", *Journal of the American Statistical Association*.
- LightGBM: Ke, Meng, Finley, Wang, Chen, Ma, Ye & Liu (2017), "LightGBM: A highly efficient
  gradient boosting decision tree", *NeurIPS*.
