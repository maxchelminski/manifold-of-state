# Measurement, geometry, and historical forecasting

The project asks three separate questions: which measured societies resemble one another, how their measured states change, and whether past measurements improve predictions of later political changes. A good answer to one question is not automatically evidence for the others. The 3D atlas is an exploratory representation, not an identified physical law or a claim that societies have only three dimensions.

## What a state means in this release

One observation is a V-Dem country unit in a calendar year. The initial source panel covers 1945–2025, with 13,408 observations and 183 country units. The source's identity conventions are retained. A modern country name can cover earlier political entities or colonial periods; the historical source name is exported separately. Changing borders and discontinuous histories need interpretation, and trails must break at missing years.

The expanded source registry contains **258 distinct measures**: the original 225 expert-model interval indicators, five additional state-capacity estimates, three expert percentage estimates, 22 reviewed factual indicators, and three source-compiled demographic estimates. The explicit extension registry records units, permitted values, documented missing codes and selection reasons. Composite indices, alternative encodings of the same variable, confidence-bound columns, coder counts, identifiers, unencoded nominal categories and historical duplicates remain excluded. This avoids mechanically counting the same concept through its index and components, but does not eliminate substantive correlation between constructs. Upstream demographic estimates can include interpolation or projections; these are not all direct observations.

Examples include freedom of peaceful assembly, judicial independence, media censorship, political exclusion, and public deliberation. These describe institutions and social conditions. They are not a complete measurement of a population's culture, and expert assessments are not interchangeable with survey respondents' attitudes.

The current regime category is kept as a separate source-defined annotation and forecast covariate. Its four categories are closed autocracy, electoral autocracy, electoral democracy, and liberal democracy. It is not an input to the atlas geometry. Current regime categories and their constituent measures are related, however, so neighborhoods should not be interpreted as independent evidence validating the regime classification.

All inputs are pinned to one V-Dem release, repository commit, and file hashes. See the source metadata and [data documentation](DATA_SOURCES.md). V-Dem can revise historical estimates between releases; comparing differently released numbers as if they were unchanged measurements can be misleading. The source data and derived atlas retain CC BY-SA 4.0 attribution and terms. See [V-Dem's dataset page](https://www.v-dem.net/data/the-v-dem-dataset/) and the source registry for citations.

## A common analytical state space

The atlas performs the following transformations once on the pooled historical reference population:

1. Retain candidate features present in at least **30%** of reference rows and with nonzero variance. The expanded atlas retains all **258 reviewed features** across 17 domains. This admits newer modules such as Digital Society that the original 70% feature gate largely excluded.
2. Retain country-years with at least **50%** of those features present, using the same rule for every country. Fit medians, means, and scales on eligible reference rows, removing any feature that becomes undefined or constant on those rows. The expanded release has **13,380 eligible states across 182 source units**; 28 source rows fail this exploratory inclusion rule. These visual thresholds are configurable and separate from the forecast experiment's original 70%/70% gates.
3. Fill missing values with reference medians for numerical modeling only, then standardize each feature using the reference mean and standard deviation. Original values stay null in the exported inspector. Infinity and invalid numeric values are missing, never extreme measurements.
4. Assign each feature to a documented conceptual domain. Divide each standardized feature by the square root of the number of retained features in its domain. Thus adding many correlated columns to one domain does not automatically give that domain a larger aggregate variance budget.

For feature `j` in domain `g`, the coordinate used in distance calculations is

```text
z_j = (filled_value_j − reference_mean_j) / reference_standard_deviation_j
x_j = z_j / sqrt(number_of_retained_features_in_domain_g)
```

Equal domain weighting is an explicit research choice, not an empirically discovered hierarchy of importance. Within-domain correlations remain. A domain with more variable quality does not necessarily deserve equal substantive trust. The next robustness study should vary domain weights and imputation/coverage rules and test whether substantive neighborhoods persist.

The inspector's domain profile is **RMS standardized departure from the reference mean**, calculated over observed measures in that domain. It expresses the magnitude of a state's difference from the pooled reference, with no good/bad direction. It is not a development score or ranking of societies. A profile entry is null when no measure in that domain is observed.

Median filling can bring poorly measured states closer to the reference center and change their apparent neighbors. Coverage is therefore part of every bubble's record, and source nulls are always retained. The initial model does not claim to propagate V-Dem's measurement uncertainty into coordinates.

Source modules do not all end in the same year. Of the 258 retained features, **49 have no observations anywhere in 2025** (26 stop in 2021 and 23 in 2023). China's 2025 record has **194/258 values present (75.2%)**, or **194/209 (92.8%) of measures active somewhere in the source that year**. All 81 China source years from 1945–2025 are now plotted. The former 122/184 (66.3%) figure came from the narrower feature selection; it was a description of source completeness, not the country's condition.

Both denominators are exported. `coverage` always uses the full reference feature set and determines eligibility. `active_coverage` describes completeness among features with at least one finite value anywhere in the source for that year. The latter does not imply representative coverage, change feature weights, fill missing values, or improve the coordinates by itself. China's geometry still uses reference medians for 64 absent values, including the 49 source-inactive measures. Source-wide inactivity is defined from this retrospective release, not information available at a historical forecast date.

The artifact records each filtered source row in `excluded_observations`, so partial records remain distinguishable from absent country-years. The change from 70% to 30% feature coverage and 50% state coverage is a user-requested exploratory expansion applied uniformly, not a country-specific exemption. More permissive inclusion admits more imputation and requires sensitivity checks. Comparing a consistently active core with the richer historical set remains a useful study.

## What the 3D views preserve

PCA is the linear reference: one pooled basis, three components, fixed across the timeline. The expanded atlas retains **48.88%** of feature-space variance in three coordinates. The artifact reports each component's explained variance and its strongest feature loadings. Axis signs are arbitrary and do not encode societal quality. Expanding the feature set refits the coordinate system; old and new coordinate values should not be spliced into a trajectory.

UMAP supplies a complementary nonlinear projection of the same weighted state vectors. Its fixed settings are three dimensions, 30 neighbors, `min_dist=0.15`, Euclidean input distance, initialization from the shared PCA coordinates, and random seed 42. The entire historical panel is embedded together. A country does not move because the algorithm was refitted when a slider moved. Rebuilding with different data, software, or settings can nevertheless change the coordinates; changing an embedding is a new reference frame.

Neither PCA nor UMAP guarantees that all high-dimensional relations survive in three dimensions. UMAP's cluster separation, apparent empty regions, and distances between clusters are especially easy to overinterpret. The app does not infer a continuous manifold surface, stable attractors, or dynamical basins from a scatter plot. The trade-off between local and global structure is documented in [Wang et al. (2021)](https://www.jmlr.org/beta/papers/v22/20-1061.html).

Both views report:

- **Trustworthiness:** whether apparent projected neighbors were also close in the analytical state space.
- **Neighborhood overlap:** the fraction of nearest neighbors shared between analytical space and the projection.
- **Diagnostic scope:** a deterministic sample of 1,000 eligible country-years, with 15 neighbors. These scores describe neighborhoods within the sample, not a guarantee about each bubble.

The displayed country-neighbor list is calculated separately, using all retained analytical features and only countries observed in the same year. It never uses the plotted x/y/z coordinates. A geometric resemblance can therefore be inspected through the underlying named constructs even when the camera obscures depth or the projection distorts a relationship.

Historical trails connect measured annual coordinates. Any smooth motion used for playback is display interpolation, not evidence of observations between years. Missing annual observations must break the trail.

## The first political-change experiment

The outcome is **any observed regime-category change during the next three years, relative to the origin year's category**. A change in either direction counts. A change followed by a return also counts. This operational definition is deliberately narrower than revolution, coup, civil conflict, instability, welfare improvement, or a causal account of democratization.

For origin year `t`, all categories at `t`, `t+1`, `t+2`, and `t+3` must exist. An incomplete future window is excluded even if a change occurred before the gap. Missing future data is never labeled stability, and the completeness rule is the same for positive and negative outcomes. Source-category boundaries and measurement uncertainty can contribute to apparent changes.

The experiment also requires an uninterrupted history at `t−3`, `t−2`, `t−1`, and `t`. The trajectory features are each indicator's measured difference from `t−3` to `t`. A missing endpoint produces a missing change, not a zero change; missing intervening annual records disqualify the historical window. This summarizes recent direction and magnitude, not the full shape of a trajectory or an inferred differential equation.

Four models are evaluated on the **same eligible training and test origins in every fold**:

| Model | Inputs or rule |
| --- | --- |
| No-change baseline | Always predicts event probability zero; its Brier loss exposes the cost of missing actual events. |
| Regime base rate | The historical event rate conditional on the current regime, shrunk toward the pooled training rate with five prior observations. |
| Logistic state model | Training-selected, domain-balanced current measurements plus current-regime one-hot indicators. |
| Logistic trajectory model | The same current-state inputs plus separately selected, standardized, domain-balanced trailing three-year changes. |

Both logistic models use L2 regularization with fixed `C=1`, no class reweighting or oversampling, and no hyperparameter selection using the test results. Adding past changes tests whether a simple trajectory representation improves on the same current-state baseline. A negative result is a result, not a reason to keep changing settings until the displayed experiment wins.

The models use the full selected analytical inputs, not the three visual coordinates. Country identity, country name, geography labels, calendar year, future features, and outcome categories from the future are not predictors. Current regime is known at the origin and appears in both the state models and the conditional baseline.

## Time separation and measurement revisions

The experiment uses expanding calendar cutoffs beginning in 1989. Each cutoff predicts the next five origin years, ending at the last year whose three-year outcome is complete in the pinned panel. Every country's test origin falls on the same future side of a cutoff.

At a cutoff `c`, a training example is eligible only when `t+3 <= c`. For example, at cutoff 2000, training origins stop no later than 1997, and test origins start in 2001. The label for 1999 cannot enter training merely because its origin precedes 2000. The completed target year is what controls maturity.

For each fold, current-state and trailing-change feature selection, coverage checks, median filling, standardization, and domain weights are fitted from training-origin data only. The eligible cohort is the intersection of both channels' coverage rules; all four models use that same cohort. The globally fitted atlas transformation never enters forecast training, testing, or model selection.

These are **retrospective time-held-out experiments**, not a claim that the predictions could have been issued at the time. V-Dem v16 includes estimates and historical revisions produced later. A genuine as-of evaluation requires archived data vintages, release dates, availability lags, and reconstructing what was knowable at each prediction date. This distinction applies even when calendar splitting is otherwise correct. Leakage is a demonstrated source of exaggerated performance in political prediction; see [Kapoor and Narayanan (2023)](https://doi.org/10.1016/j.patter.2023.100804).

Later-year testing in countries seen in training does not establish generalization to wholly unseen countries. Leave-country-out and leave-region-out experiments, intersected with temporal cutoffs, are separate planned tests. Selecting only famous transitions would also distort the target population; the global panel includes both change and persistence.

## Reading predictive results

The artifact contains actual held-out country-year probabilities, realized labels, cohort sizes, event counts, training feature counts, and results for each time fold. It does not invent current risk scores for years whose future outcomes are unknown.

- **Brier score** measures squared probability error; lower is better. Compare the trajectory model directly with the state model and conditional regime baseline.
- **Average precision** describes event retrieval in a rare-event setting and must be read alongside prevalence.
- **ROC AUC** measures discrimination, not probability calibration or practical predictive value.
- **Calibration bins** compare average predicted probabilities and observed event frequencies, with the number of examples visible. Empty bins are not estimates.

Ranking metrics are null when a test cohort contains only one class. Accuracy alone is not a useful success criterion when persistence is common.

Pooled metrics include 300 paired bootstrap resamples of held-out countries. This preserves each sampled country's serial observations and compares model errors on identical resampled countries. The artifact reports Brier intervals and Brier-improvement intervals relative to the regime-rate and current-state baselines. Positive improvement means lower error than the comparison model.

These intervals describe sensitivity to held-out country composition **with fitted models fixed**. They do not account for all global temporal shocks, model fitting uncertainty, source revision uncertainty, or measurement uncertainty. Overlapping three-year outcomes create additional dependence. A good historical probability score is not a guaranteed future probability calibration, and no interval here certifies a future country's outcome.

### Initial measured result

The first pinned-source run contains seven chronological folds, 5,761 held-out country-year origins, and 805 observed events (13.97%). Its pooled results are:

| Model | Brier ↓ | Average precision ↑ | ROC AUC ↑ |
| --- | ---: | ---: | ---: |
| No-change baseline | 0.13973 | 0.13973 | 0.50000 |
| Regime base rate | 0.12034 | 0.16570 | 0.57451 |
| Logistic state model | 0.12536 | 0.26573 | 0.69120 |
| Logistic trajectory model | 0.12875 | 0.26539 | 0.68964 |

The richer state models rank later events better than the simple conditional base rate, but their probability errors are worse by Brier score. Adding trailing changes also worsens the current-state model: the paired country-bootstrap interval for Brier improvement is approximately `[-0.00684, -0.00009]`, where positive would indicate improvement. Thus this first model **does not demonstrate a predictive benefit from the chosen trajectory representation**. This does not establish that every possible historical representation is uninformative. The negative result should remain visible; evaluating different representations needs a new, predeclared experiment rather than tuning repeatedly against these same test years.

## Named concepts, survey culture, and text

The **Text space** tab now plots a separate real embedding representation: twelve 2025 excerpts, four countries, and 3,072-dimensional Gemini vectors. Publisher-balanced news and official centroids use a shared PCA basis, with full-dimensional cosine neighbors and fixed scale across channels. The first three PCs retain 54.61% of document-reference variance. These vectors do not enter the institutional atlas or the forecasting experiment. Named-concept scores remain outside both geometries during calibration. See [TEXT_ATLAS.md](TEXT_ATLAS.md) for the exact pipeline and scope.

The numerical baseline is one channel in a future multi-source state representation. A text channel can resemble a carefully evaluated version of the original outlet project: score documents against an explicit rubric of named concepts, retain supporting evidence, then aggregate distributions by country and period. Anonymous dense text embeddings are an optional complementary channel, not the only interpretation of a high-dimensional state.

Before adding a construct such as political apathy or elite polarization, define its measurement rubric, distinguish the article's framing from claims about a population, test agreement with human annotations, assess language and outlet effects, and record model/prompt versions. Duplicate news stories should not become independent corroboration. Retain disagreement and abstentions instead of treating every generated number as an equally reliable fact. No causal conclusion follows from an LLM confidently assigning a score.

Survey attitudes add a different measurement channel. Intermittent survey waves should retain their fieldwork dates, sampling information, question comparability, uncertainty, and age. Interpolation may be shown descriptively but must not leak later survey answers into earlier forecasts. Some cultural datasets also restrict redistribution; [WVS's terms](https://www.worldvaluessurvey.org/AJDocumentationSmpl.jsp?CndWAVE=-1&INID=&SAID=-1) prohibit publishing its original datasets on another platform.

Millions of model parameters, thousands of measured concepts, and the dimensions of a latent state are distinct quantities. Increasing any of them is not a substitute for valid constructs, sufficient independent observations, stable relationships, and honest evaluation. The present 3D display is an interface to this research process, not its scientific conclusion.

## Reproducibility and meaningful checks

Run the source ingestion before `python scripts/build_atlas.py`. The modeling script reads `.cache/panel.parquet`, `.cache/features.json`, and `.cache/sources.json` and writes `public/data/atlas.json`. `--min-feature-coverage` and `--min-state-coverage` configure only the exploratory map; defaults are 0.30 and 0.50. `--skip-umap` produces a declared PCA-only build for lightweight diagnostics; it does not fabricate nonlinear coordinates. The forecast still uses the frozen original 225 `expert_interval` candidates and its original training-only 70% gates. Its held-out predictions and pooled metrics were exactly unchanged after this expansion.

`python -m unittest discover -s tests -p test_modeling.py -v` verifies outcome maturity, uniform treatment of incomplete futures, strict past-only changes, no bridged history gaps, training-only feature/scaler fitting, null preservation, domain weighting, full-dimensional same-year neighbor search, diagnostic sensitivity to corrupted projections, and honest rare-event baseline metrics.

Further studies should add projection sensitivity across seeds and settings, source/block ablations, alternative coverage and imputation assumptions, measurement-uncertainty propagation, as-of vintages, and country/region transfer. Causal mechanisms and interventions require additional identification assumptions and evidence; predictive representation learning alone does not resolve that problem. See [Schölkopf et al. (2021)](https://arxiv.org/abs/2102.11107).
