"""Build a measured state-space atlas and strictly time-held-out event experiment.

The retrospective visualization and predictive experiment deliberately fit separate
preprocessors. No 3D coordinates enter the prediction model.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import trustworthiness
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MIN_FEATURE_COVERAGE = 0.70
MIN_STATE_COVERAGE = 0.70
# Exploratory atlas settings are separate from the established forecast policy.
ATLAS_MIN_FEATURE_COVERAGE = 0.30
ATLAS_MIN_STATE_COVERAGE = 0.50
REGIMES = {0: "Closed autocracy", 1: "Electoral autocracy", 2: "Electoral democracy", 3: "Liberal democracy"}
FOCUS_NAMES = {
    "united states", "united states of america", "china", "russia", "india",
    "japan", "south korea", "republic of korea", "brazil", "turkey", "türkiye",
    "rwanda", "poland", "ukraine", "syria", "israel",
}


def finite_matrix(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float).copy()
    values[~np.isfinite(values)] = np.nan
    return values


class BalancedStateTransformer:
    """Training-only feature selection, median filling, scaling, and block weights.

    Feature coverage is determined on the supplied training rows. Medians, means,
    and standard deviations are fitted on rows meeting the state coverage rule.
    Missingness itself is not a coordinate. All original nulls remain in exports.
    """

    def __init__(self, groups, min_feature_coverage=MIN_FEATURE_COVERAGE,
                 min_state_coverage=MIN_STATE_COVERAGE):
        self.groups = np.asarray(groups, dtype=object)
        self.min_feature_coverage = min_feature_coverage
        self.min_state_coverage = min_state_coverage

    def fit(self, values):
        values = finite_matrix(values)
        if values.ndim != 2 or values.shape[1] != len(self.groups) or not len(values):
            raise ValueError("Training matrix must contain rows and match the feature groups.")
        self.feature_coverage_ = np.isfinite(values).mean(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            variation = np.nanstd(values, axis=0)
        self.keep_ = (self.feature_coverage_ >= self.min_feature_coverage) & (variation > 1e-12)
        if not self.keep_.any():
            raise ValueError("No sufficiently observed, nonconstant training features remain.")
        # Recheck variability on eligible fit rows: a feature varying only in
        # excluded states must not dilute the remaining domain weights.
        while True:
            selected = values[:, self.keep_]
            self.eligible_fit_ = np.isfinite(selected).mean(axis=1) >= self.min_state_coverage
            if self.eligible_fit_.sum() < 2:
                raise ValueError("Fewer than two training states meet the coverage threshold.")
            fit_values = selected[self.eligible_fit_]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                self.medians_ = np.nanmedian(fit_values, axis=0)
                filled = np.where(np.isfinite(fit_values), fit_values, self.medians_)
                fit_variation = filled.std(axis=0)
            valid = np.isfinite(self.medians_) & (fit_variation > 1e-12)
            if valid.all():
                break
            original_indices = np.flatnonzero(self.keep_)
            self.keep_[original_indices[~valid]] = False
            if not self.keep_.any():
                raise ValueError("No nonconstant features remain on eligible training states.")
        self.means_ = filled.mean(axis=0)
        self.scales_ = filled.std(axis=0)
        self.scales_[self.scales_ < 1e-12] = 1.0
        selected_groups = self.groups[self.keep_]
        counts = Counter(selected_groups.tolist())
        self.weights_ = np.asarray([1.0 / np.sqrt(counts[group]) for group in selected_groups])
        self.group_counts_ = dict(sorted(counts.items()))
        return self

    def coverage(self, values):
        values = finite_matrix(values)
        return np.isfinite(values[:, self.keep_]).mean(axis=1)

    def standardize(self, values, preserve_missing=False):
        selected = finite_matrix(values)[:, self.keep_]
        if not preserve_missing:
            selected = np.where(np.isfinite(selected), selected, self.medians_)
        return (selected - self.means_) / self.scales_

    def transform(self, values):
        return self.standardize(values) * self.weights_


def event_targets(panel: pd.DataFrame, horizon: int = 3) -> pd.DataFrame:
    """Any regime-category change relative to origin, with a complete future window.

    Even an early positive event is excluded if the rest of the window is missing:
    applying one completeness rule avoids outcome-dependent sample selection.
    """
    if horizon < 1:
        raise ValueError("Event horizon must be positive.")
    if panel.duplicated(["country", "year"]).any():
        raise ValueError("Duplicate country-year observations cannot define trajectories.")
    records = []
    for country, rows in panel.groupby("country", sort=True):
        regimes = dict(zip(rows["year"].astype(int), rows["regime"]))
        for year, current in sorted(regimes.items()):
            if pd.isna(current) or current not in REGIMES:
                continue
            future = [regimes.get(year + step, np.nan) for step in range(1, horizon + 1)]
            if any(pd.isna(value) or value not in REGIMES for value in future):
                continue
            changed = [step for step, value in enumerate(future, 1) if value != current]
            records.append({"country": str(country), "year": year, "regime": int(current),
                            "event": int(bool(changed)), "outcome_end": year + horizon,
                            "event_year": year + min(changed) if changed else None})
    return pd.DataFrame(records, columns=["country", "year", "regime", "event", "outcome_end", "event_year"])


def calendar_masks(targets, train_end, test_start, test_end):
    """Labels may enter training only after their entire outcome window matures."""
    if test_start <= train_end or test_end < test_start:
        raise ValueError("Test years must follow the training information cutoff.")
    train = (targets["outcome_end"] <= train_end).to_numpy()
    test = targets["year"].between(test_start, test_end).to_numpy()
    return train, test


def past_changes(panel, feature_ids, lag=3):
    """Return strictly trailing endpoint changes without bridging missing years.

    All annual records from t-lag through t must exist. Individual endpoint
    measurements may still be missing; their changes remain missing as well.
    No regime outcome or future observation enters this function.
    """
    if lag < 1 or panel.duplicated(["country", "year"]).any():
        raise ValueError("Past changes need a positive lag and unique country-years.")
    frame = panel.copy()
    frame["country"] = frame["country"].astype(str)
    lookup = frame.set_index(["country", "year"])[feature_ids]
    previous_keys = frame[["country", "year"]].copy()
    previous_keys["year"] -= lag
    previous = lookup.reindex(pd.MultiIndex.from_frame(previous_keys)).to_numpy(dtype=float)
    differences = finite_matrix(frame[feature_ids].to_numpy()) - finite_matrix(previous)
    available = set(zip(frame["country"], frame["year"].astype(int)))
    complete = np.asarray([all((country, int(year) - step) in available for step in range(lag + 1))
                           for country, year in zip(frame["country"], frame["year"])])
    differences[~complete] = np.nan
    return differences, complete


def regime_probabilities(regimes, events, query_regimes, strength=5.0):
    """Smoothed training event rates conditional on the current regime category."""
    regimes, events = np.asarray(regimes), np.asarray(events, dtype=float)
    prior = (events.sum() + 1.0) / (len(events) + 2.0)
    rates = {}
    for regime in REGIMES:
        group = events[regimes == regime]
        rates[regime] = float((group.sum() + strength * prior) / (len(group) + strength))
    return np.asarray([rates[int(regime)] for regime in query_regimes]), rates


def probability_metrics(events, probabilities):
    events = np.asarray(events, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if not len(events) or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probability metrics require finite predictions between zero and one.")
    two_classes = len(np.unique(events)) == 2
    bins = np.minimum((probabilities * 5).astype(int), 4)
    calibration = []
    for group in range(5):
        mask = bins == group
        if mask.any():
            calibration.append({"lower": group / 5, "upper": (group + 1) / 5,
                                "n": int(mask.sum()), "mean_prediction": float(probabilities[mask].mean()),
                                "event_rate": float(events[mask].mean())})
    return {"brier": float(brier_score_loss(events, probabilities)),
            "average_precision": float(average_precision_score(events, probabilities)) if two_classes else None,
            "roc_auc": float(roc_auc_score(events, probabilities)) if two_classes else None,
            "calibration": calibration}


def country_bootstrap(countries, events, probabilities, baseline, samples=300, state_baseline=None):
    """Conditional uncertainty for test-country composition; never a model CI."""
    countries = np.asarray(countries)
    labels, groups = np.unique(countries, return_inverse=True)
    counts = np.bincount(groups)
    error = np.bincount(groups, weights=(np.asarray(events) - probabilities) ** 2)
    baseline_error = np.bincount(groups, weights=(np.asarray(events) - baseline) ** 2)
    indices = np.random.default_rng(SEED).integers(0, len(labels), size=(samples, len(labels)))
    errors = error[indices].sum(axis=1) / counts[indices].sum(axis=1)
    improvements = (baseline_error[indices] - error[indices]).sum(axis=1) / counts[indices].sum(axis=1)
    result = {"brier_interval": np.quantile(errors, [0.025, 0.975]).tolist(),
              "brier_improvement_over_regime_rate_interval": np.quantile(improvements, [0.025, 0.975]).tolist(),
              "bootstrap_samples": samples, "bootstrap_unit": "country (fixed fitted models)"}
    if state_baseline is not None:
        state_error = np.bincount(groups, weights=(np.asarray(events) - state_baseline) ** 2)
        state_improvements = (state_error[indices] - error[indices]).sum(axis=1) / counts[indices].sum(axis=1)
        result["brier_improvement_over_current_state_interval"] = np.quantile(state_improvements, [0.025, 0.975]).tolist()
    return result


def forecast_feature_candidates(features):
    """Keep the original expert-interval channel for comparable forecast results.

    Legacy descriptors without a role were all expert-interval measures. Reviewed
    extensions must carry their explicit role and are exploratory atlas inputs.
    """
    return [feature for feature in features
            if feature.get("analysis_role", "expert_interval") == "expert_interval"]


def forecast_experiment(panel, features, horizon=3):
    features = forecast_feature_candidates(features)
    if not features:
        return {"status": "unavailable", "target": "Any observed regime-category change within the next 3 years",
                "horizon": horizon, "splits": [], "predictions": [],
                "limitations": ["No original expert-interval forecast candidates are available."]}
    panel = panel.copy().reset_index(drop=True)
    panel["country"] = panel["country"].astype(str)
    panel["__row"] = np.arange(len(panel))
    ids = [feature["id"] for feature in features]
    groups = [feature["group"] for feature in features]
    changes, has_history = past_changes(panel, ids, lag=3)
    targets = event_targets(panel, horizon=horizon)
    if targets.empty:
        return {"status": "unavailable", "target": "Any observed regime-category change within the next 3 years",
                "horizon": horizon, "splits": [], "predictions": [], "limitations": ["No complete future windows are available."]}
    joined = targets.merge(panel[["country", "year", "__row"] + ids], on=["country", "year"], validate="one_to_one")
    values = finite_matrix(joined[ids].to_numpy())
    change_values = changes[joined["__row"].to_numpy(dtype=int)]
    history = has_history[joined["__row"].to_numpy(dtype=int)]
    predictions, splits = [], []
    max_test_year = int(joined["year"].max())
    for train_end in range(1989, max_test_year, 5):
        test_start, test_end = train_end + 1, min(train_end + 5, max_test_year)
        train_mask, test_mask = calendar_masks(joined, train_end, test_start, test_end)
        train_mask &= history
        test_mask &= history
        if train_mask.sum() < 100 or test_mask.sum() < 20:
            continue
        transformer = BalancedStateTransformer(groups).fit(values[train_mask])
        change_transformer = BalancedStateTransformer(groups).fit(change_values[train_mask])
        coverage = transformer.coverage(values)
        change_coverage = change_transformer.coverage(change_values)
        eligible = (coverage >= MIN_STATE_COVERAGE) & (change_coverage >= MIN_STATE_COVERAGE)
        train_mask &= eligible
        test_mask &= eligible
        if train_mask.sum() < 100 or test_mask.sum() < 20:
            continue
        y_train = joined.loc[train_mask, "event"].to_numpy(dtype=int)
        y_test = joined.loc[test_mask, "event"].to_numpy(dtype=int)
        if len(np.unique(y_train)) != 2:
            continue
        transformed = transformer.transform(values)
        current_regimes = joined["regime"].to_numpy(dtype=int)
        predictors = np.column_stack([transformed, np.eye(4)[current_regimes]])
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, random_state=SEED)
        model.fit(predictors[train_mask], y_train)
        state_probability = model.predict_proba(predictors[test_mask])[:, 1]
        trajectory_predictors = np.column_stack([predictors, change_transformer.transform(change_values)])
        trajectory_model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, random_state=SEED)
        trajectory_model.fit(trajectory_predictors[train_mask], y_train)
        trajectory_probability = trajectory_model.predict_proba(trajectory_predictors[test_mask])[:, 1]
        rate_probability, rates = regime_probabilities(current_regimes[train_mask], y_train, current_regimes[test_mask])
        probabilities = {"No-change baseline": np.zeros(len(y_test)), "Regime base rate": rate_probability,
                         "Logistic state model": state_probability, "Logistic trajectory model": trajectory_probability}
        split_id = len(splits)
        split = {"train_end": train_end, "test_start": test_start, "test_end": test_end,
                 "training_origin_end": int(joined.loc[train_mask, "year"].max()),
                 "training_outcome_end": int(joined.loc[train_mask, "outcome_end"].max()),
                 "training_n": int(train_mask.sum()), "training_events": int(y_train.sum()),
                 "feature_count": int(transformer.keep_.sum()), "group_counts": transformer.group_counts_,
                 "change_feature_count": int(change_transformer.keep_.sum()),
                 "change_group_counts": change_transformer.group_counts_,
                 "n": int(test_mask.sum()), "events": int(y_test.sum()), "event_rate": float(y_test.mean()),
                 "regime_base_rates": rates, "models": []}
        for name, probability in probabilities.items():
            split["models"].append({"name": name, **probability_metrics(y_test, probability)})
        splits.append(split)
        for position, (_, row) in enumerate(joined.loc[test_mask].iterrows()):
            predictions.append({"country": str(row["country"]), "year": int(row["year"]),
                                "probability": float(trajectory_probability[position]),
                                "state_probability": float(state_probability[position]),
                                "baseline_probability": float(rate_probability[position]),
                                "observed_event": bool(row["event"]), "split": split_id})
        print(f"Forecast cutoff {train_end}: {int(train_mask.sum()):,} train / {len(y_test):,} test, "
              f"{int(y_test.sum())} events, state Brier {probability_metrics(y_test, state_probability)['brier']:.4f}, "
              f"trajectory Brier {probability_metrics(y_test, trajectory_probability)['brier']:.4f}", flush=True)
    limitations = [
        "This is a historical time-held-out experiment using revised V-Dem v16 observations, not a real-time forecast made with historical data vintages.",
        "The target is any source-defined regime-category change within three years, including movement in either direction; it is not a prediction of revolutions, war, coups, or societal welfare.",
        "Each origin needs all three subsequent annual regime observations. No missing future year is treated as stability.",
        "All preprocessing is fitted on training-origin states with mature outcomes. Neither country identifiers, calendar year, future values, nor 3D coordinates are model inputs.",
        "Both logistic models and all baselines use the same eligible origins. The trajectory model adds observed-feature changes from t−3 to t, requiring uninterrupted annual records in between; missing endpoint measurements are not treated as zero changes.",
        "Current regime is a known predictor in the state model and regime-rate baseline. Regime indices are measurements with uncertainty and possible threshold effects.",
        "Tests assess later years in the observed country population; they do not establish transfer to wholly unseen countries or causal effects.",
        "A fixed regularization setting is used without selecting on the held-out results. Test results are not used to choose the atlas projection.",
        "Country-bootstrap intervals describe sensitivity to held-out country composition with fitted models fixed; they do not include measurement, revision, model-fitting, or all global-shock uncertainty.",
        "Overlapping three-year outcomes and shared global events create dependence. Historical probability calibration may not persist in a future distribution shift.",
    ]
    result = {"status": "ready" if predictions else "unavailable",
              "target": "Any observed regime-category change within the next 3 years", "horizon": horizon,
              "description": "Retrospective, time-held-out experiment using one revised data release. Probabilities shown are genuine held-out historical results, not current warnings.",
              "splits": splits, "predictions": predictions, "limitations": limitations,
              "model": {"type": "L2 logistic regression", "C": 1.0, "class_weight": None,
                        "features": "Training-selected domain-balanced state features and current-regime one-hot indicators; trajectory model additionally uses separately standardized trailing three-year changes",
                        "candidate_feature_count": len(features), "candidate_analysis_role": "expert_interval",
                        "minimum_feature_coverage": MIN_FEATURE_COVERAGE,
                        "minimum_state_coverage": MIN_STATE_COVERAGE,
                        "history_years": 3,
                        "baseline_smoothing_strength": 5.0},
              "summary": []}
    if predictions:
        heldout = pd.DataFrame(predictions)
        events = heldout["observed_event"].to_numpy(dtype=int)
        baseline = heldout["baseline_probability"].to_numpy()
        state_baseline = heldout["state_probability"].to_numpy()
        for name, probabilities in [("No-change baseline", np.zeros(len(events))), ("Regime base rate", baseline),
                                    ("Logistic state model", state_baseline), ("Logistic trajectory model", heldout["probability"].to_numpy())]:
            result["summary"].append({"name": name, "n": len(events), "events": int(events.sum()),
                                      **probability_metrics(events, probabilities),
                                      **country_bootstrap(heldout["country"], events, probabilities, baseline,
                                                          state_baseline=state_baseline)})
    return result


def projection_diagnostics(values, positions, max_sample=1000, neighbors=15):
    n = min(max_sample, len(values))
    if n < 4:
        return {"trustworthiness": None, "neighbor_overlap": None, "diagnostic_sample_size": n}
    selected = np.random.default_rng(SEED).choice(len(values), n, replace=False)
    high, low = values[selected], positions[selected]
    k = min(neighbors, (n - 1) // 2)
    high_indices = NearestNeighbors(n_neighbors=k + 1).fit(high).kneighbors(high, return_distance=False)
    low_indices = NearestNeighbors(n_neighbors=k + 1).fit(low).kneighbors(low, return_distance=False)
    overlaps = []
    for row in range(n):
        a = [item for item in high_indices[row] if item != row][:k]
        b = [item for item in low_indices[row] if item != row][:k]
        overlaps.append(len(set(a).intersection(b)) / k)
    return {"trustworthiness": float(trustworthiness(high, low, n_neighbors=k)),
            "neighbor_overlap": float(np.mean(overlaps)), "diagnostic_sample_size": n,
            "diagnostic_neighbors": k,
            "diagnostic_scope": "Distances and neighborhoods within one deterministic sample of eligible country-years; this is not a guarantee about every point."}


def same_year_neighbors(panel, values, count=5):
    result = [[] for _ in range(len(panel))]
    for _, indices in panel.groupby("year", sort=True).indices.items():
        indices = np.asarray(indices)
        if len(indices) < 2:
            continue
        k = min(count + 1, len(indices))
        distances, nearby = NearestNeighbors(n_neighbors=k).fit(values[indices]).kneighbors(values[indices])
        for local, original in enumerate(indices):
            result[original] = [{"country": str(panel.iloc[indices[target]]["country"]), "distance": round(float(distance), 6)}
                                for distance, target in zip(distances[local], nearby[local]) if target != local][:count]
    return result


def clean_number(value, decimals=6):
    return round(float(value), decimals) if np.isfinite(value) else None


def coverage_records(panel, selected_values):
    """Describe observed/imputed counts without changing the fixed geometry.

    Source-active means at least one finite observation anywhere in that source
    year, including rows below the atlas coverage gate. It is a descriptive
    availability denominator, not a claim that missing constructs are inapplicable.
    """
    selected_values = finite_matrix(selected_values)
    if selected_values.ndim != 2 or len(selected_values) != len(panel) or not selected_values.shape[1]:
        raise ValueError("Coverage needs matching panel rows and at least one selected feature.")
    observed = np.isfinite(selected_values)
    feature_count = selected_values.shape[1]
    active_counts = np.zeros(len(panel), dtype=int)
    observed_active_counts = np.zeros(len(panel), dtype=int)
    for indices in panel.groupby("year", sort=True).indices.values():
        indices = np.asarray(indices)
        active = observed[indices].any(axis=0)
        active_counts[indices] = int(active.sum())
        observed_active_counts[indices] = observed[indices][:, active].sum(axis=1)
    return [{"coverage": clean_number(count / feature_count),
             "observed_features": int(count), "feature_count": int(feature_count),
             "imputed_features": int(feature_count - count),
             "source_active_features": int(active_counts[index]),
             "observed_active_features": int(observed_active_counts[index]),
             "active_coverage": clean_number(observed_active_counts[index] / active_counts[index])
                                if active_counts[index] else None}
            for index, count in enumerate(observed.sum(axis=1))]


def exclusion_records(panel, selected_values, coverage, groups, threshold=MIN_STATE_COVERAGE,
                      coverage_details=None):
    """Preserve evidence of filtered source rows separately from absent years."""
    records = []
    groups = np.asarray(groups)
    if coverage_details is None:
        coverage_details = coverage_records(panel, selected_values)
    for index in np.flatnonzero(coverage < threshold):
        row = panel.iloc[index]
        observed = np.isfinite(selected_values[index])
        records.append({"country": str(row["country"]), "name": str(row["name"]),
                        "year": int(row["year"]), **coverage_details[index],
                        "minimum_coverage": threshold, "reason": "Partial coverage below the selected atlas threshold",
                        "group_coverage": {group: clean_number(observed[groups == group].mean()) for group in sorted(set(groups))}})
    return records


def build_atlas(panel, features, sources, include_umap=True,
                min_feature_coverage=ATLAS_MIN_FEATURE_COVERAGE,
                min_state_coverage=ATLAS_MIN_STATE_COVERAGE):
    for threshold in (min_feature_coverage, min_state_coverage):
        if not np.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("Atlas coverage thresholds must be finite numbers in (0, 1].")
    panel = panel.copy()
    panel["country"] = panel["country"].astype(str)
    panel = panel.sort_values(["country", "year"]).reset_index(drop=True)
    if panel.duplicated(["country", "year"]).any():
        raise ValueError("Country-year identities must be unique.")
    ids, groups = [feature["id"] for feature in features], [feature["group"] for feature in features]
    if len(ids) != len(set(ids)):
        raise ValueError("Feature identifiers must be unique.")
    raw_values = finite_matrix(panel[ids].to_numpy())
    transformer = BalancedStateTransformer(groups, min_feature_coverage=min_feature_coverage,
                                           min_state_coverage=min_state_coverage).fit(raw_values)
    coverage = transformer.coverage(raw_values)
    eligible = coverage >= min_state_coverage
    kept_features = [feature for feature, keep in zip(features, transformer.keep_) if keep]
    selected_groups = np.asarray([feature["group"] for feature in kept_features])
    coverage_details = coverage_records(panel, raw_values[:, transformer.keep_])
    excluded_observations = exclusion_records(panel, raw_values[:, transformer.keep_], coverage, selected_groups,
                                             threshold=min_state_coverage, coverage_details=coverage_details)
    values = transformer.transform(raw_values)[eligible]
    observed_standardized = transformer.standardize(raw_values, preserve_missing=True)[eligible]
    selected_raw = raw_values[:, transformer.keep_][eligible]
    atlas_panel = panel.loc[eligible].reset_index(drop=True)
    atlas_coverage_details = [details for details, keep in zip(coverage_details, eligible) if keep]
    print(f"Atlas: {len(atlas_panel):,} eligible states, {len(kept_features)} measured features; "
          f"{int((~eligible).sum()):,} states excluded for coverage.", flush=True)
    dimensions = min(3, values.shape[0], values.shape[1])
    pca = PCA(n_components=dimensions, svd_solver="full")
    pca_positions = pca.fit_transform(values)
    if dimensions < 3:
        pca_positions = np.pad(pca_positions, ((0, 0), (0, 3 - dimensions)))
    positions = {"pca": pca_positions}
    print("Shared PCA computed; evaluating projection diagnostics.", flush=True)
    loadings = []
    for component in pca.components_:
        order = np.argsort(np.abs(component))[::-1][:10]
        loadings.append([{"feature": kept_features[index]["id"], "loading": float(component[index])} for index in order])
    embeddings = {"pca": {"label": "PCA", "explained_variance": pca.explained_variance_ratio_.tolist(),
                           "loadings": loadings, **projection_diagnostics(values, pca_positions),
                           "description": "One shared PCA basis fitted to all eligible historical states. Axes are combinations of measured features, with no intrinsic good/bad direction.",
                           "reference": "All eligible country-years in this pinned source release; retrospective only."}}
    if include_umap:
        # Inherited environments may place Numba's default cache beside a
        # read-only system installation. Keep generated JIT artifacts local.
        cache_directory = ROOT / ".cache" / "numba"
        cache_directory.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("NUMBA_CACHE_DIR", str(cache_directory))
        print("Importing UMAP and fitting from the shared PCA initialization.", flush=True)
        import umap
        started = time.monotonic()
        n_neighbors = min(30, len(values) - 1)
        reducer = umap.UMAP(n_components=3, n_neighbors=n_neighbors, min_dist=0.15,
                            metric="euclidean", random_state=SEED, transform_seed=SEED,
                            init=pca_positions.astype(np.float32), n_jobs=1, low_memory=True)
        positions["umap"] = reducer.fit_transform(values)
        print(f"UMAP computed in {time.monotonic() - started:.1f}s; evaluating diagnostics.", flush=True)
        embeddings["umap"] = {"label": "UMAP", **projection_diagnostics(values, positions["umap"]),
                               "description": "One fixed-seed nonlinear projection of the same state vectors. Local neighborhoods and apparent gaps can change with settings; distances between clusters are not an ideological scale.",
                               "parameters": {"n_neighbors": n_neighbors, "min_dist": 0.15, "random_state": SEED,
                                              "initialization": "shared PCA coordinates"},
                               "reference": "All eligible country-years in this pinned source release; retrospective only."}
    print("Finding same-year neighbors in the full analytical space.", flush=True)
    neighbors = same_year_neighbors(atlas_panel, values)
    group_scores = {}
    for group in sorted(set(selected_groups)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            group_scores[group] = np.sqrt(np.nanmean(observed_standardized[:, selected_groups == group] ** 2, axis=1))
    observations = []
    for index, row in atlas_panel.iterrows():
        code = int(row["regime"]) if pd.notna(row["regime"]) and row["regime"] in REGIMES else None
        observation = {"country": str(row["country"]), "year": int(row["year"]),
                       "positions": {name: [clean_number(value) for value in coords[index]] for name, coords in positions.items()},
                       **atlas_coverage_details[index],
                       "values": [clean_number(value) for value in selected_raw[index]],
                       "regime": {"code": code, "label": REGIMES.get(code, "Unclassified")},
                       "neighbors": neighbors[index],
                       "group_scores": {group: clean_number(scores[index]) for group, scores in group_scores.items()}}
        if "historical_name" in row and pd.notna(row["historical_name"]):
            observation["historical_name"] = str(row["historical_name"])
        observations.append(observation)
    countries = []
    for country, rows in atlas_panel.groupby("country", sort=True):
        latest = rows.iloc[-1]
        name = str(latest["name"])
        country_record = {"id": str(country), "name": name, "region": str(latest["region"]),
                          "focus": name.casefold() in FOCUS_NAMES}
        if "source_code" in latest and pd.notna(latest["source_code"]):
            country_record["source_code"] = str(latest["source_code"])
        countries.append(country_record)
    excluded_features = [{"id": feature["id"], "observed_fraction": clean_number(transformer.feature_coverage_[index]),
                          "reason": "Below coverage threshold or constant/undefined in reference states"}
                         for index, feature in enumerate(features) if not transformer.keep_[index]]
    source_list = sources.get("sources", [sources]) if isinstance(sources, dict) else sources
    result = {"schema_version": "1.0",
              "meta": {"title": "State Space", "generated_at": datetime.now(timezone.utc).isoformat(),
                       "year_min": int(atlas_panel["year"].min()), "year_max": int(atlas_panel["year"].max()),
                       "feature_count": len(kept_features), "candidate_feature_count": len(features),
                       "observation_count": len(observations), "country_count": len(countries),
                       "source_observation_count": len(panel), "source_country_count": int(panel["country"].nunique()),
                       "excluded_observation_count": int((~eligible).sum()), "sources": source_list,
                       "feature_groups": transformer.group_counts_, "excluded_features": excluded_features,
                       "minimum_feature_coverage": min_feature_coverage, "minimum_state_coverage": min_state_coverage,
                       "coverage_definition": "Observed finite measurements divided by all retained atlas features. Every remaining coordinate is imputed for geometry; original values stay null.",
                       "active_coverage_definition": "Observed measurements divided by retained features with any finite source observation in the same year, including source rows below the atlas threshold. Descriptive availability only; this does not change eligibility, imputation, weights, or distances.",
                       "group_score_definition": "RMS standardized departure from the pooled reference mean, calculated over observed measures in each domain. Magnitude only: neither a quality score nor a normative ranking.",
                       "distance_definition": "Euclidean distance over median-filled, standardized measured features, with each domain weighted by inverse square root of its retained feature count. Comparisons use the same year.",
                       "limitations": [
                           "3D is a projection of the measured state space, not proof of an underlying three-dimensional social manifold.",
                           "The first atlas measures source-defined institutional and social constructs. It does not contain survey attitudes, text embeddings, or all aspects of culture.",
                           "Missing values remain null in the inspector; median filling is used only for modeling and can draw incompletely observed states toward the reference center.",
                           "Source-wide modules begin or end in different years. Active-feature coverage is descriptive; the fixed geometry still imputes unobserved coordinates, so coverage changes can create apparent trajectory movement.",
                           "Atlas coverage settings and reviewed measurement extensions do not change the forecast's original expert-interval candidate channel or its 70% training coverage gates.",
                           "The shared retrospective projection uses all included years; it is never reused for held-out forecast evaluation.",
                           "Country identities and historical continuity follow the source. Successor states, changing borders, and colonial histories need substantive interpretation.",
                           "Projection proximity, trajectories, and model associations do not identify causal mechanisms, stable attractors, or interventions.",
                       ]},
              "features": kept_features, "countries": countries, "years": sorted(atlas_panel["year"].unique().astype(int).tolist()),
              "observations": observations, "excluded_observations": excluded_observations, "embeddings": embeddings,
              "forecast": forecast_experiment(panel, features),
              "text_layer": {"status": "separate_representation", "artifact": "data/text-atlas.json",
                             "description": "The Text space view uses a separate document-embedding artifact. Those vectors and named-concept scores do not enter these institutional coordinates; survey attitudes are not yet integrated."}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=ROOT / ".cache/panel.parquet")
    parser.add_argument("--features", type=Path, default=ROOT / ".cache/features.json")
    parser.add_argument("--sources", type=Path, default=ROOT / ".cache/sources.json")
    parser.add_argument("--output", type=Path, default=ROOT / "public/data/atlas.json")
    parser.add_argument("--skip-umap", action="store_true", help="Export only PCA, e.g. for a lightweight diagnostic build.")
    parser.add_argument("--min-feature-coverage", type=float, default=ATLAS_MIN_FEATURE_COVERAGE,
                        help="Minimum observed fraction per atlas feature; forecast settings are unchanged (default: 0.30).")
    parser.add_argument("--min-state-coverage", type=float, default=ATLAS_MIN_STATE_COVERAGE,
                        help="Minimum observed fraction per atlas country-year over retained features (default: 0.50).")
    args = parser.parse_args()
    panel = pd.read_parquet(args.panel)
    features = json.loads(args.features.read_text(encoding="utf-8"))
    if isinstance(features, dict):
        features = features["features"]
    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    result = build_atlas(panel, features, sources, include_umap=not args.skip_umap,
                         min_feature_coverage=args.min_feature_coverage,
                         min_state_coverage=args.min_state_coverage)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    temporary.replace(args.output)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1_000_000:.1f} MB).", flush=True)


if __name__ == "__main__":
    main()
