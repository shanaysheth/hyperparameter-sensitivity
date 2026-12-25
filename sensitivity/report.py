"""Turn the summary table into Markdown and charts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_LABELS = {
    "majority_baseline": "Majority class",
    "decision_tree": "Decision tree",
    "knn": "KNN",
    "svm": "SVM (RBF)",
    "logistic_regression": "Logistic regression",
}
BLUE, ORANGE = "#2a78d6", "#f47230"
INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"


def _title(name):
    return name.replace("_", " ").capitalize()


def markdown_table(summary):
    header = (
        "| Dataset | Model | Test bal. acc. | Test macro-F1 | Spread across settings (SD) "
        "| Spread across seeds (SD) | Default to best (CV) | Train minus validation |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for _, row in summary.iterrows():
        cells = [_title(row["dataset"]), MODEL_LABELS[row["model"]],
                 f"{row['test_balanced_accuracy']:.3f}", f"{row['test_f1_macro']:.3f}"]
        if row["model"] == "majority_baseline":
            cells += ["", "", "", ""]
        else:
            cells += [f"{row['setting_sd']:.4f}", f"{row['seed_sd']:.4f}",
                      f"{row['default_to_best']:+.3f}", f"{row['train_val_gap_best']:+.3f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return header + "\n".join(lines) + "\n"


def _grouped_bars(summary, columns, labels, title, xlabel, path):
    models = summary[summary["model"] != "majority_baseline"]
    datasets = list(dict.fromkeys(models["dataset"]))
    ncols = min(3, len(datasets))
    nrows = -(-len(datasets) // ncols)
    fig, grid = plt.subplots(
        nrows, ncols, figsize=(2.6 * ncols + 1.6, 2.4 * nrows + 1.2), sharey=True, sharex=True,
        squeeze=False,
    )
    axes = list(grid.flat)
    for unused in axes[len(datasets):]:
        unused.set_visible(False)
    height = 0.38 if len(columns) == 2 else 0.6
    for axis, dataset in zip(axes, datasets):
        part = models[models["dataset"] == dataset]
        position = np.arange(len(part))
        offsets = [-height / 2, height / 2] if len(columns) == 2 else [0]
        for column, label, offset, colour in zip(columns, labels, offsets, (BLUE, ORANGE)):
            axis.barh(position + offset, part[column], height=height - 0.04,
                      color=colour, label=label)
        axis.set_title(_title(dataset), fontsize=10, color=INK)
        axis.set_yticks(position, [MODEL_LABELS[m] for m in part["model"]])
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0, labelsize=8.5)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].invert_yaxis()
    # With shared x axes, label the lowest visible panel in each column.
    for index, axis in enumerate(axes[:len(datasets)]):
        if index + ncols >= len(datasets):
            axis.tick_params(labelbottom=True)
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    fig.supxlabel(xlabel, fontsize=9, color=MUTED)
    if len(columns) > 1:
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.0, 0.94), ncol=2,
                   frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93 if len(columns) > 1 else 1))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def make_charts(summary, out_dir):
    _grouped_bars(
        summary, ["setting_sd", "seed_sd"],
        ["Across hyperparameter settings", "Across CV seeds"],
        "How much balanced accuracy moves", "Standard deviation of cross-validated balanced accuracy",
        out_dir / "spread.png",
    )
    _grouped_bars(
        summary, ["default_to_best"], ["Default to best"],
        "What tuning gained over the defaults",
        "Gain in cross-validated balanced accuracy",
        out_dir / "default_to_best.png",
    )
