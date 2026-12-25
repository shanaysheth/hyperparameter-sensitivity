import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

import run
from sensitivity import config, data, experiment

SMALL_GRIDS = {
    "decision_tree": {"max_depth": [3, None], "min_samples_leaf": [1]},
    "knn": {"n_neighbors": [5, 11], "weights": ["uniform"]},
    "svm": {"C": [1.0, 10.0], "gamma": ["scale"]},
    "logistic_regression": {"C": [0.1, 1.0]},
}


def toy():
    X, y = make_classification(n_samples=300, n_features=6, weights=[0.7, 0.3], random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    X["colour"] = np.where(X["x0"] > 0, "red", "blue")
    return X, pd.Series(y, name="target"), ["colour"]


def small_run(parts, categorical):
    return experiment.run_dataset(categorical, *parts, grids=SMALL_GRIDS, seeds=(0, 1),
                                  n_folds=3, n_jobs=1)


# Leakage

@pytest.mark.parametrize("name", list(data.LOADERS))
def test_split_has_no_shared_rows_and_no_target_in_features(name):
    X, y, categorical = data.load(name)
    X_train, X_test, y_train, y_test = data.split(X, y)
    assert not set(X_train.index) & set(X_test.index)
    assert not pd.concat([X, y], axis=1).duplicated().any()
    assert y.name not in X.columns
    assert set(categorical) <= set(X.columns)
    assert len(X_train) <= config.TRAIN_CAP


def test_preprocessing_is_fitted_on_training_rows_only():
    X, y, categorical = toy()
    X_train, X_test = X.iloc[:200], X.iloc[200:].copy()
    X_test["colour"] = "green"  # a category that exists only outside training
    pipeline = experiment.make_pipeline("logistic_regression", categorical, {"C": 1.0})
    pipeline.fit(X_train, y.iloc[:200])
    learned = pipeline.named_steps["encode"].named_transformers_["onehot"].categories_[0]
    assert "green" not in learned
    assert pipeline.named_steps["scale"].n_samples_seen_ == 200
    pipeline.predict(X_test)


def test_changing_the_test_set_changes_nothing_about_selection():
    X, y, categorical = toy()
    X_train, X_test, y_train, y_test = data.split(X, y)
    _, first = small_run((X_train, X_test, y_train, y_test), categorical)
    spoiled = X_test.copy()
    spoiled[[f"x{i}" for i in range(6)]] *= -100
    _, second = small_run((X_train, spoiled, y_train, 1 - y_test), categorical)
    columns = ["best_params", "best_cv", "setting_sd", "seed_sd", "default_cv"]
    pd.testing.assert_frame_equal(first[columns], second[columns])


# Reproducibility

def test_same_seeds_give_same_results():
    X, y, categorical = toy()
    parts = data.split(X, y)
    first_scores, first = small_run(parts, categorical)
    second_scores, second = small_run(parts, categorical)
    pd.testing.assert_frame_equal(first_scores, second_scores)
    pd.testing.assert_frame_equal(first, second)


def test_capped_sample_is_reproducible_and_stratified():
    X, y, _ = toy()
    a = data.split(X, y, train_cap=100)
    b = data.split(X, y, train_cap=100)
    assert list(a[0].index) == list(b[0].index)
    assert len(a[0]) == 100
    assert abs(a[2].mean() - y.mean()) < 0.02


# Baseline

def test_majority_baseline_scores():
    X = pd.DataFrame({"x": range(10)})
    y = pd.Series([0] * 8 + [1] * 2)
    scores = experiment.majority_baseline(X, y, X, y)
    assert scores["test_balanced_accuracy"] == pytest.approx(0.5)
    assert scores["test_f1_macro"] == pytest.approx((2 * 0.8 / 1.8) / 2)


def test_defaults_are_in_every_grid():
    for model, grid in config.GRIDS.items():
        settings, _ = experiment.pipeline_grid(model, grid, seed=0)
        assert config.DEFAULTS[model] in settings


# End to end

def test_small_run_writes_all_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "GRIDS", SMALL_GRIDS)
    run.main(["--datasets", "abalone", "--quick", "--out", str(tmp_path)])
    for name in ["cv_scores.csv", "summary.csv", "datasets.csv", "table.md",
                 "spread.png", "default_to_best.png", "run_info.json"]:
        assert (tmp_path / name).stat().st_size > 0
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert len(summary) == 5
    baseline = summary.set_index("model").loc["majority_baseline", "test_balanced_accuracy"]
    assert (summary["test_balanced_accuracy"].iloc[1:] > baseline).all()
