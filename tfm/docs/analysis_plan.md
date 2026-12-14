# Pre-specified analysis plan

**TFM:** Benchmarking deep survival models and transcription factor activity representations for cross-platform breast cancer prognosis
**Student:** Christian Sendón Villar. **Supervisor:** Carlos Fernández Lozano.

**Status:** v1.0.1. Frozen as v1.0 with the tagged commit `tfm-plan-v1.0` at the end of sprint 1, once the data checks had confirmed sample sizes and covariate availability; v1.0.1 adds the clarifications of sprint 2 and the 5-year horizon in SCAN-B, made before any model was trained. Sprint 1 decisions used data availability only, never survival outcomes. Any change after freezing is logged in the changelog at the end of this file with date and reason, and its results are labelled exploratory.

## 1. Questions and hypotheses

- **H1 (primary).** In an external cohort measured on a different platform (METABRIC), a survival model built on TF activities discriminates better than the same model built on gene expression.
- **H2.** Non-linear models (random survival forest, DeepSurv) improve on penalised Cox for each representation.
- **H3.** TF activities show a smaller generalisation gap (internal minus external performance) than gene expression.
- **H4.** Molecular representations add discrimination over clinical variables and PAM50 subtype.

A null result on H1 is a valid outcome and is reported as such.

## 2. Data

| Cohort | Source and version | Platform and scale | Analysis set | OS deaths within 10 years | Role |
|---|---|---|---|---|---|
| SCAN-B | Staaf et al. 2022 Mendeley release, gene-level FPKM unadjusted (`SCANB.9206`), clinical table version 2023-01-13 | RNA-seq, log2(FPKM + 1) | Women in the follow-up cohort, one sample per patient: 6,607 patients | 997 | Training and internal validation |
| METABRIC | cBioPortal datahub `brca_metabric`, commit `86690e1`, including ERBB2 copy number (`data_cna.txt`); PAM50 from Curtis et al. 2012 (Supplementary Tables S2 and S3, Nature) | Illumina HT-12 microarray, log2 intensity (not transformed again) | Patients with expression and OS: 1,980 | 760 | Primary external validation (change of platform) |
| TCGA-BRCA | GDC Data Release 46.0, STAR counts `fpkm_unstranded`, endpoints from the TCGA Clinical Data Resource, covariates and PAM50 from cBioPortal (`brca_tcga`, `brca_tcga_pan_can_atlas_2018`, same datahub commit) | RNA-seq, log2(FPKM + 1) | Women with a primary tumour, one sample per patient: 1,081 | 138 | Secondary external validation (change of cohort), descriptive |

- **Unit of analysis.** SCAN-B has 8,906 samples with OS, but they come from 7,602 patients, because 1,015 patients contribute more than one sample. Counting samples would inflate sample size and events and could place the same patient in training and test data. The analysis uses the curated follow-up cohort of Staaf et al. 2022, which keeps one sample per patient. In TCGA-BRCA the patient is the first 12 characters of the barcode (`TCGA-XX-XXXX`). Eleven patients have more than one primary tumour sample, and a fixed rule that does not depend on results keeps one: the lowest vial (`01A` before `01B`; the GDC records the B and C vials as FFPE) and, when a sample has several files, the aliquot with the highest plate code. A check stops the pipeline if any patient appears twice in any cohort, comparing patients, not sample codes.
- **Sex.** Men are excluded in the three cohorts: none in METABRIC and 12 in TCGA-BRCA, from the recorded sex, and 50 in SCAN-B. SCAN-B does not record sex, so it is inferred from the mean log2(FPKM + 1) of five Y-chromosome genes (RPS4Y1, DDX3Y, KDM5D, UTY, EIF1AY), with a threshold of 1 calibrated on the recorded sex in TCGA-BRCA (women up to 0.75, men from 2.37). Within SCAN-B the gap holds: the highest score among women is 0.45 and the lowest among men is 1.11, followed by 2.09. Limitation: the tumour of a man that has lost the Y chromosome would be classified as a woman.
- **Sources.** All inputs are downloaded by the student from the original sources in the table, with the full expression profile of each cohort. TF activities are computed within this project (section 3).
- **Snapshots.** Every downloaded dataset and every prior knowledge resource (CollecTRI network, HGNC symbol table) is saved at first download, with file, URL, version, date and SHA-256 recorded in `tfm/00_data/MANIFEST.tsv`. Loaders read the snapshot and stop with an error if it is missing. Live downloads only run with an explicit option and log the date and hash of what was downloaded.
- **Scale.** The pseudocount of the log transform is 1 in every cohort. `assert_scale()` checks each matrix at load time: log2 data must have a maximum below 25, so that a missing log transform is caught, and of at least 10, so that a double log transform is caught (METABRIC must not be log-transformed twice).

**Gene identifiers.** All cohorts are mapped to HGNC approved symbols with the HGNC snapshot (Ensembl IDs without version in SCAN-B and TCGA-BRCA, symbols and Entrez IDs in METABRIC). When several features map to the same symbol, the one with the highest variance in that cohort is kept. Each cohort reports input, mapped, unmapped and collapsed feature counts, and no feature is dropped silently. The common gene universe is the intersection of the three mapped sets: 18,318 genes, in which 769 CollecTRI TFs have at least 5 targets.

**Platforms and batches.** Cohorts are never pooled. Each gene is standardised (z-score) within each cohort. Reference-batch ComBat with SCAN-B as reference is a sensitivity analysis. PCA coloured by cohort is shown before and after harmonisation, so the effect of the correction is measured against the raw data. Known within-cohort batch variables (SCAN-B sequencer and library protocol, METABRIC sub-cohort, TCGA-BRCA tissue source site) are checked against the first principal components and reported, but not used as model inputs.

**Clinical covariates.** Core set, confirmed in sprint 1 from availability only: age, T category, nodal status (N0 versus N+), ER status and HER2 status, all recorded in at least 95% of patients in SCAN-B and METABRIC, the pair of the primary comparison. HER2 is included because without it the expression arm would capture HER2 status directly through ERBB2 while the TF activity arm would capture it only indirectly, which would bias ΔC towards expression for a reason unrelated to the question. HER2 status is clinical (IHC, with ISH for equivocal cases) in SCAN-B and TCGA-BRCA, and ERBB2 amplification by SNP6 (GISTIC = 2) in METABRIC, because the HER2 status that cBioPortal provides for METABRIC is derived from ERBB2 expression on the same array, which would make the clinical covariate molecular in the cohort where ΔC is measured. In TCGA-BRCA, HER2 is missing in 19% of patients and is imputed with the model fitted on SCAN-B. The covariates are harmonised with the same rule in every cohort: age in 5-year bands with the upper limit as value, the convention of SCAN-B (31 to 35 is 35); T category from tumour size in SCAN-B and METABRIC (T1 up to 20 mm, T2 up to 50 mm, T3 above), and in TCGA-BRCA, which has no size, from pT with T4 grouped into T3. Grade and treatment are not recorded in TCGA-BRCA and enter a SCAN-B to METABRIC sensitivity analysis. PAM50 uses the calls provided with each cohort (five-class single sample predictor in SCAN-B, the centroid-based `Pam50Subtype` of Curtis et al. 2012 in METABRIC, consortium calls in TCGA-BRCA), a known source of heterogeneity. In METABRIC the cBioPortal subtype column replaces the PAM50 class of claudin-low tumours, a category the models never see in SCAN-B, so the original PAM50 class is taken from Curtis et al. 2012. Six unclassified METABRIC tumours have no PAM50 class. Availability and composition tables are in `tfm/04_report/`.

**Missing values.** Imputation is fitted on training data only (training folds, then the whole SCAN-B follow-up cohort for the final models) and applied unchanged to test folds and external cohorts. Each categorical covariate takes its most frequent class in the training data and age its training median. The percentage of missing values per covariate and cohort is reported.

**Encoding.** Fitted on training data only, like imputation. Age, as the upper limit of its 5-year band, is standardised with the training mean and SD. T category enters as two indicators (T2, T3; T1 is the reference), nodal status, ER and HER2 as one indicator each (N+, positive), and PAM50 as four indicators with luminal A as the reference. In sensitivity analysis 4, grade enters as two indicators (grade 1 is the reference) and chemotherapy and endocrine therapy as one indicator each. A level that is not one of these stops the pipeline.

## 3. Representations

- **R0:** clinical covariates. **R0 + PAM50:** clinical covariates and subtype.
- **R1:** gene expression on the common universe, plus R0.
- **R2:** TF activities, plus R0. Inferred with decoupler (univariate linear model) and the CollecTRI snapshot on the within-cohort standardised expression restricted to the common universe, with at least 5 targets per TF. Using the same universe in every cohort keeps the activity scores on comparable scales.
- **Controls.** (a) Dimension-matched expression: the k most variable genes in the training data, with k equal to the number of TFs. (b) Shuffled regulons: CollecTRI with targets permuted, keeping regulon size and sign, and activities recomputed with the same method. The labels of the genes of the universe are permuted, so each TF also keeps its overlaps with the others. There are five permutations, with their seeds in `config.yaml`, each run through the same pipeline as R2, and the control is reported as the mean and SD of the five together with each one. Together they separate the effect of reducing dimensionality from the effect of the regulatory prior.
- Model inputs for R1, R2 and the controls are standardised within each cohort. For each external cohort, the fraction of values outside the training range is reported per feature, so that any truncation of extreme values is measured rather than assumed.

## 4. Models

| Model | Implementation | Inputs | Hyperparameters tuned |
|---|---|---|---|
| Cox | lifelines, cross-checked with R `survival` | R0, R0 + PAM50 | none |
| Elastic-net Cox | scikit-survival `CoxnetSurvivalAnalysis`, clinical covariates unpenalised (`penalty_factor` 0) | R1, R2, controls | l1_ratio {0.1, 0.5, 0.9}, alpha path |
| Random survival forest | scikit-survival | R1, R2 | min_samples_leaf {10, 20, 50}, max_features {sqrt, 0.1}, 500 trees |
| DeepSurv | pycox `CoxPH` | R1, R2 | layers {1, 2}, units {64, 128, 256}, dropout {0.1, 0.3}, learning rate {1e-3, 1e-4}, weight decay {1e-4, 1e-3} |

Clinical covariates are left unpenalised so that the adjustment for them is complete and the penalty only shrinks the molecular features. If the best value of a hyperparameter lies at the edge of its grid, the grid is extended before the value is accepted. Every hyperparameter value fixed in code records where it came from (script, data split and objective).

## 5. Validation design

- **Layout.** All thesis work lives under `tfm/` in the project repository, which also holds the bachelor thesis code at its tagged final state. Inside `tfm/`: `00_data`, `01_discovery`, `02_internal_val`, `03_external_val`, `04_report`, with a single `tfm/config.yaml` holding paths, dataset versions and seeds. Every script reads it and logs the versions in use. External validation is run at every major iteration, not only at the end. The repository is public, so no patient-level data or result is ever committed.
- **Internal validation.** Nested cross-validation in SCAN-B: 5 outer folds stratified by the overall survival event within 10 years and by library protocol, 3 inner folds for tuning stratified in the same way, reproducibility seed fixed in `config.yaml`. The library protocol separates SCAN-B samples along the first principal component of expression and follows the era of diagnosis (#28), so stratifying keeps the mix of protocols, and therefore of follow-up, the same in every fold. Scaling, imputation, encoding, gene filters and feature selection are fitted inside training folds only. Hyperparameters are chosen by the mean of the primary metric (Uno's C-index with τ = 5 years, section 6) over the 3 inner folds. Metrics are computed in each outer test fold and the cross-validation result is reported as their mean and SD over the 5 outer folds.
- **Final models.** Retrained on the whole SCAN-B follow-up cohort with hyperparameters tuned by cross-validation on it. DeepSurv early stopping uses a 15% validation split of SCAN-B, never a test fold or an external cohort.
- **External validation.** Final models are saved with a hash before the external cohorts are scored. Each external cohort is scored once. A model retrained with the same family, representation and seeds has a new hash but counts as the same model, so its scores are exploratory. Anything changed after that point is exploratory.
- **Seeds.** DeepSurv and the random survival forest are trained with 5 seeds, distinct from the reproducibility seed. Metrics are reported as mean, standard deviation and 95% CI across seeds, never as the best run. The per-patient risk scores of every seed are saved for paired tests. Each checkpoint carries a sidecar file with seeds, epochs, hash and selection criterion.

## 6. Endpoints and metrics

- **Primary endpoint:** overall survival, administratively censored at 10 years in every cohort. It is the only endpoint shared by the three cohorts and does not change after results are seen.
- **Secondary endpoint (exploratory):** relapse, with the same administrative censoring at 10 years. No cohort records the same relapse endpoint, so each uses the closest one available:

| Cohort | Endpoint | Events | Censored | Events within 10 years |
|---|---|---|---|---|
| SCAN-B | Breast cancer-free interval (BCFi, Staaf et al. 2022) | Local, regional or distant recurrence; contralateral breast cancer, invasive or in situ, more than 90 days after diagnosis; death from breast cancer | Death from other causes | 305 (5,925 patients with data) |
| METABRIC | Relapse-free survival (cBioPortal `RFS_STATUS`, `RFS_MONTHS`) | Locoregional or distant relapse; death from the disease | Death from other causes | 676 (1,979) |
| TCGA-BRCA | Progression-free interval (PFI, TCGA Clinical Data Resource, Liu et al. 2018) | Progression, locoregional recurrence, distant metastasis, new primary tumour in any organ, death with tumour | Alive without these events, or dead without tumour | 138 (1,081) |

  The three share locoregional and distant recurrence. They differ in the rest: contralateral breast cancer is an event in BCFi (also in situ) and in PFI (as a new primary tumour), but not in METABRIC; PFI also counts new primaries in other organs and death with tumour rather than death from the disease; and in SCAN-B recurrence is reported to the national register at 1 and 5 years, so the BCFi follow-up of patients without recurrence is extended from overall survival with a safety margin. None differs enough to be excluded. The CDR disease-free interval (DFI) is closer to BCFi in definition (new primaries count only in the same organ, and only patients rendered disease-free are included) but has 83 events within 10 years and no value for 143 patients, so PFI is used; Liu et al. 2018 recommend both for breast cancer molecular studies.
- **Primary metric:** Uno's C-index (Uno et al. 2011), chosen because censoring differs strongly between cohorts, with τ = 10 years in METABRIC and τ = 5 years in SCAN-B and TCGA-BRCA. In these two cohorts a small share of patients remains at risk at 10 years (11% in SCAN-B and 4% in TCGA-BRCA) and the censoring weights become unstable at the end of follow-up. In TCGA-BRCA 41 patients remain at risk at 10 years (249 at 5 years). In SCAN-B the censoring survival at 10 years is 0.14, and 0.02 to 0.03 in the TruSeq and NeoPrep eras, so with τ = 10 the deaths between 5 and 10 years would carry 74% of the weight of the C-index, those in the last half year would weigh 42 times as much as those in the first year on average (up to 52), and the latest ones are almost all from the dUTP era (20 of the 21 deaths between 9 and 10 years). At 5 years, 4,801 SCAN-B patients remain at risk, the censoring survival is 0.81 and the three library protocols remain represented (0.56 to 1.00). In METABRIC the censoring survival at 10 years is 0.81. Models are still trained on overall survival censored at 10 years; only the evaluation horizon differs.
- **Generalisation gap (H3):** Uno's C-index in the SCAN-B cross-validation minus that in each external cohort, with τ = 5 years in the three cohorts so that the gap does not mix horizons.
- **Secondary metrics:** Harrell's C-index, time-dependent AUC at 5 years, and integrated Brier score over 0 to 8 years in METABRIC and over 0 to 5 years in SCAN-B and TCGA-BRCA.
- **Censoring distribution.** Uno's C-index, the time-dependent AUC and the Brier score weight by the inverse probability of censoring. It is always estimated in the set being evaluated (the test fold, the external cohort or the bootstrap resample), never taken from SCAN-B for an external cohort, because censoring is what differs most between cohorts. The integrated Brier score uses the same monthly grid in every set, from one month to the end of its interval. Before the first observed time of a set nobody has died or been censored, so there the Brier score is computed exactly as the mean of (1 − S(t))².
- **Uncertainty:** 1,000 bootstrap resamples of patients with a fixed seed. Comparisons between models use the same resamples for both models (paired bootstrap), and the resample indices are saved. Confidence intervals are bootstrap percentile intervals.

## 7. Primary comparison, success criteria and power

- **Primary comparison.** In METABRIC, ΔC = C(R2) minus C(R1), both with elastic-net Cox and R0, with a paired bootstrap 95% CI. No multiplicity correction applies, as it is the only confirmatory test.
- **Success.** The lower limit of the CI is above 0.
- **Pre-committed negative result.** If the CI includes 0, the conclusion is that there is no evidence that TF activities improve cross-platform prediction, and other model families are not searched for a positive result. If the upper limit is below 0, gene expression is better.
- **Rough power.** METABRIC has 760 deaths within 10 years. With the heuristic SE(C) ≈ √(C(1 − C)/events) ≈ 0.017 at C = 0.70 and a correlation of 0.8 to 0.9 between the two models, the paired SE is 0.007 to 0.011 and the minimum detectable ΔC is about 0.02 to 0.03 (two-sided α = 0.05, power 0.8). Smaller differences are reported as not detectable with this cohort. The estimate is recomputed by bootstrap on the sprint 2 baselines.
- **TCGA-BRCA and subgroups.** With 138 deaths within 10 years and a median follow-up of 2.6 years, the C-index in TCGA-BRCA has a standard error around 0.04, so the change-of-cohort estimate is descriptive. The basal-like subgroup is reported descriptively in SCAN-B (573 patients, 144 deaths within 10 years) and METABRIC (329 patients, 139 deaths) and is not evaluated in TCGA-BRCA (171 patients, 21 deaths).

## 8. Secondary analyses and multiplicity

The secondary family covers the three model families (elastic-net Cox, random survival forest, DeepSurv) by representation (R1, R2 and the controls) and cohort (SCAN-B cross-validation, METABRIC, TCGA-BRCA), plus the generalisation gap, the added value over R0 + PAM50, the secondary relapse endpoint and the basal-like subgroup. All results are reported with bootstrap CIs and next to the simple baselines (R0, R0 + PAM50, controls) in the same table, so that no gain is claimed against a weak reference only. If p-values are reported for this family, Benjamini-Hochberg is applied once to the whole family at q = 0.05. The tests share patients and are positively dependent, a setting covered by Benjamini and Yekutieli (2001).

## 9. Sensitivity analyses (declared in advance)

1. Harmonisation: within-cohort z-score versus reference-batch ComBat.
2. Horizon: the other horizon of each cohort, τ = 10 years in SCAN-B and TCGA-BRCA and τ = 5 years in METABRIC. SCAN-B at 10 years is reported with its censoring survival at 10 years.
3. Gene universe: full common universe versus the 5,000 most variable genes, selected in training data.
4. Grade and treatment added to the clinical covariates, SCAN-B to METABRIC only.
5. Tumour cellularity in METABRIC.
6. Minimum regulon size of 5 versus 10 targets.
7. Library protocol in SCAN-B: within-cohort z-score versus a z-score per library protocol, with the means and SDs of each protocol fitted on the training data. Added in v1.0.1 after #28, before any model was trained.
8. Signs of the TF regulons: R2 with only the CollecTRI edges whose sign comes from the literature (`sign_decision` PMID, 521 TFs with at least 5 targets), with the same elastic-net Cox and the same comparison against R1 in METABRIC. CollecTRI sets activation by default when no source gives the direction (half of the edges), and edges of opposite direction can cancel each other within a TF (#29), so if R2 loses this shows whether the default signs are the reason. Added in v1.0.1 after #29, before any model was trained.

## 10. Model assumptions

Proportional hazards for the reference Cox models are checked with R `survival::cox.zph`, fitting `coxph` with `x = TRUE` and `model = TRUE` so that the check cannot fail silently. A time-dependent effect is expected, as in the bachelor thesis. The C-index remains a valid measure of discrimination, and any violation is reported. DeepSurv also assumes proportional hazards, while the random survival forest does not.

## 11. Reproducibility

Pinned environment (`environment.yml` and `pip freeze` committed), seeds in `config.yaml`, snapshot manifest with SHA-256, a provenance table in `tfm/README.md` stating which script produces each derived file, and checkpoint sidecars.

## 12. Review before results are final

After the first iteration that produces the thesis numbers, the results are reviewed from a statistical, a bioinformatic and a clinical perspective. The draft thesis then gets a separate writing review.

## Changelog

- v0.1: initial draft.
- v0.2: figures and data decisions updated with the sprint 1 results (#23, #24 and #25), before freezing.
- v1.0 (2026-12-10): frozen after the review in #26. Secondary endpoint changed from breast cancer specific survival to relapse (BCFi, RFS and PFI), because the SCAN-B endpoint is a breast cancer-free interval and SCAN-B does not record death from breast cancer. Uno's C-index uses τ = 5 years in TCGA-BRCA because of its short follow-up. METABRIC PAM50 taken from Curtis et al. 2012, because cBioPortal replaces it with claudin-low in 218 patients, and METABRIC HER2 from ERBB2 amplification, because the cBioPortal status is derived from expression. Basal-like subgroup in METABRIC updated accordingly.
- v1.0.1 (2026-12-14): clarifications and one change made in sprint 2 before any model was trained (#28, #29, #30). The primary comparison in METABRIC does not change. Uno's C-index uses τ = 5 years in SCAN-B, and its integrated Brier score ends at 5 years, because at 10 years the censoring survival in SCAN-B is 0.14 (0.02 to 0.03 in the TruSeq and NeoPrep eras), lower than in TCGA-BRCA at 5 years (0.28); the decision uses follow-up and censoring only (#30). This also changes the metric used to choose hyperparameters in the inner folds. The generalisation gap uses τ = 5 years in the three cohorts, and sensitivity analysis 2 becomes the other horizon of each cohort. A model retrained with the same family, representation and seeds counts as the same model when the external cohorts are scored. SCAN-B folds are stratified by library protocol as well as by the 10-year event, because the protocol separates SCAN-B samples along the first principal component of expression and follows the era of diagnosis. Imputation and encoding of the clinical covariates, how the five shuffled regulon permutations are run and summarised, how hyperparameters are chosen in the inner folds, how the cross-validation is summarised, where the censoring distribution of the metrics is estimated, the Brier grid, and how the bootstrap indices are kept and the intervals computed are fixed. Sensitivity analysis 7 (z-score per library protocol in SCAN-B) is added, with the per-protocol z-score instead of ComBat because with batches of more than 1,000 samples the empirical Bayes shrinkage of ComBat is negligible. Sensitivity analysis 8 (R2 with literature-signed edges only) is added after the check of known breast cancer TFs in #29, where the activities of ESR1, GATA3 and MYB separated ER status poorly or in the wrong direction with the full network (AUC 0.36 to 0.58 across the three cohorts) and better with the literature-signed edges alone (0.62 to 0.90); the primary R2 does not change.
