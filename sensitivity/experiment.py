"""Cross-validated grid search, sensitivity measures and the final test score."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config


def make_estimator(model, params, seed):
    if model == "decision_tree":
        return DecisionTreeClassifier(random_state=seed, **params)
    if model == "knn":
        return KNeighborsClassifier(**params)
    if model == "svm":
        return SVC(cache_size=500, **params)
    if model == "logistic_regression":
        # scikit-learn 1.10 replaces C with alpha = 1 / C.
        return LogisticRegression(alpha=1.0 / params.get("C", 1.0), max_iter=5000)
    raise ValueError(f"unknown model: {model}")


def make_pipeline(model, categorical, params=None, seed=config.SPLIT_SEED):
    """Encoding, constant-column removal and scaling, then the classifier."""
    encode = ColumnTransformer(
        [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)],
        remainder="passthrough",
    )
    return Pipeline(
        [
            ("encode", encode),
            ("select", VarianceThreshold()),
            ("scale", StandardScaler()),
            ("model", make_estimator(model, params or {}, seed)),
        ]
    )


def pipeline_grid(model, grid, seed):
    """Express the grid as whole estimators, so that C can be mapped to alpha."""
    names = list(grid)
    settings = [{}]
    for name in names:
        settings = [{**s, name: value} for s in settings for value in grid[name]]
    return settings, {"model": [make_estimator(model, s, seed) for s in settings]}


def cross_validate_grid(model, grid, categorical, X, y, seeds, n_folds, n_jobs=-1):
    """One row per (seed, setting). Sees only the rows passed in."""
    rows = []
    for seed in seeds:
        settings, search_grid = pipeline_grid(model, grid, seed)
        search = GridSearchCV(
            make_pipeline(model, categorical, seed=seed),
            search_grid,
            scoring=list(config.METRICS),
            cv=StratifiedKFold(n_folds, shuffle=True, random_state=seed),
            refit=False,
            return_train_score=True,
            n_jobs=n_jobs,
            error_score="raise",
        )
        search.fit(X, y)
        for index, params in enumerate(settings):
            row = {"model": model, "seed": seed, "setting": index, "params": repr(params)}
            for metric in config.METRICS:
                row[f"val_{metric}"] = search.cv_results_[f"mean_test_{metric}"][index]
                row[f"train_{metric}"] = search.cv_results_[f"mean_train_{metric}"][index]
            rows.append(row)
    return pd.DataFrame(rows), settings


def summarise(scores, settings, default, metric=config.SELECTION_METRIC):
    """Sensitivity measures for one dataset and model."""
    by_setting = scores.groupby("setting")
    means = by_setting[f"val_{metric}"].mean()
    train_means = by_setting[f"train_{metric}"].mean()
    seed_sd = by_setting[f"val_{metric}"].std(ddof=1)
    best = int(means.idxmax())
    default_index = settings.index(default)
    return {
        "setting_sd": means.std(ddof=0),
        "setting_range": means.max() - means.min(),
        "seed_sd": seed_sd.mean(),
        "default_cv": means[default_index],
        "best_cv": means[best],
        "default_to_best": means[best] - means[default_index],
        "train_val_gap_default": train_means[default_index] - means[default_index],
        "train_val_gap_best": train_means[best] - means[best],
        "best_index": best,
        "best_params": repr(settings[best]),
    }


def test_scores(estimator, X_test, y_test):
    predicted = estimator.predict(X_test)
    return {
        "test_balanced_accuracy": balanced_accuracy_score(y_test, predicted),
        "test_f1_macro": f1_score(y_test, predicted, average="macro", zero_division=0),
    }


def majority_baseline(X_train, y_train, X_test, y_test):
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    return test_scores(dummy, X_test, y_test)


def run_dataset(categorical, X_train, X_test, y_train, y_test, grids=None,
                seeds=config.CV_SEEDS, n_folds=config.N_FOLDS, n_jobs=-1):
    """Search on the training rows, then score each chosen setting on the test rows once."""
    grids = grids or config.GRIDS
    all_scores, summary = [], []
    baseline = majority_baseline(X_train, y_train, X_test, y_test)
    summary.append({"model": "majority_baseline", **baseline})
    for model, grid in grids.items():
        scores, settings = cross_validate_grid(
            model, grid, categorical, X_train, y_train, seeds, n_folds, n_jobs
        )
        result = summarise(scores, settings, config.DEFAULTS[model])
        chosen = settings[result.pop("best_index")]
        final = make_pipeline(model, categorical, chosen).fit(X_train, y_train)
        summary.append({"model": model, **result, **test_scores(final, X_test, y_test)})
        all_scores.append(scores)
    return pd.concat(all_scores, ignore_index=True), pd.DataFrame(summary)


def class_share(y):
    """Share of the largest class."""
    return float(np.max(pd.Series(y).value_counts(normalize=True)))
