# How sensitive are classifiers to their hyperparameters?

Four classifiers, five public tabular datasets, one grid per model used unchanged on every dataset. In all 20 model and dataset pairs, changing the hyperparameters moved the cross-validated score more than changing the random seed did. In 14 of the 20, tuning still gained less than 0.01 in balanced accuracy over scikit-learn's defaults.

## Question

How much does a classifier's score depend on its hyperparameters, compared with the noise from how the cross-validation folds are drawn? And how much does tuning gain over the defaults?

## Method

| Dataset | Task | Rows after removing duplicates | Features | Largest class | Training rows used | Test rows |
|---|---|---|---|---|---|---|
| Abalone | 10 or more rings, or fewer | 4,177 | 8 | 50.2% | 3,341 | 836 |
| Credit default | Default next month | 29,965 | 23 | 77.9% | 5,000 | 5,993 |
| Diabetes | Diabetes or prediabetes | 229,474 | 21 | 84.7% | 5,000 | 45,895 |
| Mushroom | Edible or poisonous | 8,124 | 22 | 51.8% | 5,000 | 1,625 |
| Student dropout | Dropout, enrolled or graduate | 4,424 | 34 | 49.9% | 3,539 | 885 |

1. Remove duplicate rows, then make a stratified 80/20 train/test split.
2. If the training set has more than 5,000 rows, take a stratified sample of 5,000. The test set is not reduced.
3. One-hot encoding, removal of constant columns, scaling and the model sit in one scikit-learn pipeline, so each is fitted on training folds only.
4. Run 5-fold cross-validation for every setting, repeated with 5 seeds. Choose the setting with the highest mean balanced accuracy.
5. Refit the chosen setting on the training rows and score it on the test set once.

The grids, fixed before the first full run ([config.py](sensitivity/config.py)):

| Model | Grid | Settings |
|---|---|---|
| Decision tree | max_depth 3, 5, 10, none; min_samples_leaf 1, 5, 20 | 12 |
| KNN | n_neighbors 3, 5, 11, 25, 51; weights uniform, distance | 10 |
| SVM (RBF) | C 0.1, 1, 10; gamma scale, 0.01, 0.1 | 9 |
| Logistic regression | C 0.001, 0.01, 0.1, 1, 10, 100 | 6 |

The measures:

- **Spread across settings:** standard deviation, over the settings, of each setting's mean validation score.
- **Spread across seeds:** standard deviation of one setting's score over the 5 seeds, averaged over the settings.
- **Default to best:** best mean validation score minus the default setting's.
- **Train minus validation:** training score minus validation score for the chosen setting.

## Results

Both test columns use the chosen setting. All other columns are cross-validated balanced accuracy.

| Dataset | Model | Test bal. acc. | Test macro-F1 | Spread across settings (SD) | Spread across seeds (SD) | Default to best (CV) | Train minus validation |
|---|---|---|---|---|---|---|---|
| Abalone | Majority class | 0.500 | 0.334 |  |  |  |  |
| Abalone | Decision tree | 0.784 | 0.783 | 0.0171 | 0.0042 | +0.057 | +0.023 |
| Abalone | KNN | 0.785 | 0.785 | 0.0148 | 0.0022 | +0.026 | +0.016 |
| Abalone | SVM (RBF) | 0.798 | 0.798 | 0.0170 | 0.0015 | +0.008 | +0.012 |
| Abalone | Logistic regression | 0.781 | 0.781 | 0.0185 | 0.0012 | +0.001 | +0.002 |
| Credit default | Majority class | 0.500 | 0.438 |  |  |  |  |
| Credit default | Decision tree | 0.639 | 0.662 | 0.0109 | 0.0039 | +0.033 | +0.026 |
| Credit default | KNN | 0.623 | 0.638 | 0.0097 | 0.0025 | +0.001 | +0.397 |
| Credit default | SVM (RBF) | 0.617 | 0.636 | 0.0367 | 0.0023 | +0.009 | +0.087 |
| Credit default | Logistic regression | 0.595 | 0.609 | 0.0242 | 0.0014 | +0.000 | +0.005 |
| Diabetes | Majority class | 0.500 | 0.459 |  |  |  |  |
| Diabetes | Decision tree | 0.587 | 0.580 | 0.0275 | 0.0089 | +0.000 | +0.414 |
| Diabetes | KNN | 0.567 | 0.577 | 0.0202 | 0.0047 | +0.006 | +0.433 |
| Diabetes | SVM (RBF) | 0.573 | 0.585 | 0.0277 | 0.0021 | +0.048 | +0.330 |
| Diabetes | Logistic regression | 0.566 | 0.579 | 0.0217 | 0.0019 | +0.000 | +0.005 |
| Mushroom | Majority class | 0.500 | 0.341 |  |  |  |  |
| Mushroom | Decision tree | 1.000 | 1.000 | 0.0064 | 0.0007 | +0.000 | +0.000 |
| Mushroom | KNN | 1.000 | 1.000 | 0.0021 | 0.0002 | +0.001 | +0.000 |
| Mushroom | SVM (RBF) | 1.000 | 1.000 | 0.0241 | 0.0004 | +0.000 | +0.001 |
| Mushroom | Logistic regression | 1.000 | 1.000 | 0.0013 | 0.0001 | +0.000 | +0.000 |
| Student dropout | Majority class | 0.333 | 0.222 |  |  |  |  |
| Student dropout | Decision tree | 0.640 | 0.646 | 0.0081 | 0.0044 | +0.030 | +0.182 |
| Student dropout | KNN | 0.505 | 0.508 | 0.0153 | 0.0039 | +0.000 | +0.142 |
| Student dropout | SVM (RBF) | 0.648 | 0.655 | 0.1298 | 0.0032 | +0.026 | +0.265 |
| Student dropout | Logistic regression | 0.671 | 0.678 | 0.0309 | 0.0032 | +0.000 | +0.063 |

![Spread across settings compared with spread across seeds](results/spread.png)

![Gain from tuning over the default settings](results/default_to_best.png)

What the results show:

- **Settings matter more than seeds here.** The spread across settings was between 1.8 and 54.5 times the spread across seeds (median 9.7).
- **A wide spread did not mean tuning was needed.** Logistic regression gained at most 0.001 over its default on every dataset, although its spread reached 0.031. Its worst setting was always the smallest C.
- **Tuning helped in a few places.** The largest gains were the decision tree on abalone (+0.057), the SVM on diabetes (+0.048), and the decision tree on credit default (+0.033) and student dropout (+0.030).
- **The SVM had the widest spread on four datasets: credit default, diabetes, mushroom and student dropout.** On diabetes it was nearly tied with the decision tree (0.0277 against 0.0275). On student dropout, its worst setting scored 0.333, the same as always predicting one class.
- **Mushroom says little.** Every model reached a test score of 1.000.
- **Credit default and diabetes are hard under this setup.** The best test balanced accuracy was 0.639 and 0.587, against 0.500 for the baseline.

The full per-seed scores are in [results/cv_scores.csv](results/cv_scores.csv), and the summary, including best settings, is in [results/summary.csv](results/summary.csv).

## How to run

Tested with Python 3.14.3 on Windows. From the project folder:

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
python run.py
```

The full run took about 25 minutes on an 8-thread machine. `python run.py --quick` or `python run.py --datasets abalone` gives a shorter run, written to `results_partial/`.

## Structure

```
data/          the five datasets
sensitivity/   loading and splitting, grids, experiment, tables and charts
tests/         leakage, reproducibility, baseline and end-to-end tests
results/       output of the full run
run.py         entry point
```

## Limitations

- **Sensitivity depends on the grid.** A wider grid, or one with more extreme values, gives a larger spread. Grids differ in size and range between models, so comparing models is only a rough guide.
- The seeds change the cross-validation folds, not the train/test split or the 5,000-row sample. Spread across seeds therefore understates how much results would vary with new data.
- The best setting is chosen and measured on the same folds, so "default to best" is likely optimistic.
- Each dataset has one test split.
- No class weighting, resampling or threshold tuning, which holds down balanced accuracy on the imbalanced datasets.
- KNN with distance weighting scores almost perfectly on its own training rows, so its train minus validation gap does not measure overfitting in the usual way.
- Duplicates are removed on the whole row. Rows with the same features but a different label remain, and some fall on both sides of the split: 502 test rows in diabetes and 9 in credit default.
- The results for the three capped datasets apply to 5,000 training rows.

## Data credits

| File | Source | Licence | Changes in this copy |
|---|---|---|---|
| `abalone.csv` | Nash, Sellers, Talbot, Cawthorn and Ford, [Abalone](https://doi.org/10.24432/C55C7W), UCI | CC BY 4.0 | Columns renamed; measurements are UCI's values multiplied by 200 |
| `credit_default.csv` | I-Cheng Yeh, [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI | CC BY 4.0 | CSV format with an ID column |
| `mushrooms.csv` | [Mushroom](https://doi.org/10.24432/C5959T), UCI | CC BY 4.0 | CSV format with column names |
| `student_dropout.csv` | Realinho, Vieira Martins, Machado and Baptista, [Predict Students' Dropout and Academic Success](https://doi.org/10.24432/C5MC89), UCI | CC BY 4.0 | CSV format with 34 features, fewer than the current UCI release |
| `diabetes.csv.gz` | Alex Teboul, [Diabetes Health Indicators](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset), from the CDC's BRFSS 2015 survey | CC0 | Compressed |

CC BY 4.0: https://creativecommons.org/licenses/by/4.0/. These licences cover the data only.

## Course context

Built jointly by Shanay Sheth and Pranav. It began as a project for the Principles of Machine Learning course at FLAME University. It was rebuilt after grading, with a new experiment design and new results.
