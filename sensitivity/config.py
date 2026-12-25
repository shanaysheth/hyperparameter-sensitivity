"""Experiment settings, fixed before the first full run.

Each model has one grid, used unchanged on every dataset.
"""

SPLIT_SEED = 42           # train/test split, training-sample cap and final refit
CV_SEEDS = (0, 1, 2, 3, 4)  # each seed reshuffles the folds
N_FOLDS = 5
TEST_SIZE = 0.2
TRAIN_CAP = 5000          # larger training sets are reduced by stratified sampling

GRIDS = {
    "decision_tree": {
        "max_depth": [3, 5, 10, None],
        "min_samples_leaf": [1, 5, 20],
    },
    "knn": {
        "n_neighbors": [3, 5, 11, 25, 51],
        "weights": ["uniform", "distance"],
    },
    "svm": {
        "C": [0.1, 1.0, 10.0],
        "gamma": ["scale", 0.01, 0.1],
    },
    "logistic_regression": {
        "C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
    },
}

# scikit-learn's own defaults, each of which is also a point in the grid.
DEFAULTS = {
    "decision_tree": {"max_depth": None, "min_samples_leaf": 1},
    "knn": {"n_neighbors": 5, "weights": "uniform"},
    "svm": {"C": 1.0, "gamma": "scale"},
    "logistic_regression": {"C": 1.0},
}

SELECTION_METRIC = "balanced_accuracy"
METRICS = ("balanced_accuracy", "f1_macro")
