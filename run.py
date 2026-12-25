"""Run the experiment and write the results.

    python run.py                          all five datasets
    python run.py --datasets abalone       one dataset
    python run.py --quick                  small smoke run (2 seeds, 1000 training rows)
"""

import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd
import sklearn

from sensitivity import config, data, experiment, report

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=list(data.LOADERS),
                        default=list(data.LOADERS))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    seeds = config.CV_SEEDS[:2] if args.quick else config.CV_SEEDS
    cap = 1000 if args.quick else config.TRAIN_CAP
    full = not args.quick and set(args.datasets) == set(data.LOADERS)
    # Partial runs go elsewhere so they never overwrite the published results.
    out = args.out or ROOT / ("results" if full else "results_partial")
    out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    all_scores, all_summaries, sizes = [], [], []
    for name in args.datasets:
        t0 = time.time()
        X, y, categorical = data.load(name)
        X_train, X_test, y_train, y_test = data.split(X, y, train_cap=cap)
        scores, summary = experiment.run_dataset(
            categorical, X_train, X_test, y_train, y_test, seeds=seeds
        )
        all_scores.append(scores.assign(dataset=name))
        all_summaries.append(summary.assign(dataset=name))
        sizes.append({
            "dataset": name,
            "rows_after_dedup": len(X),
            "features": X.shape[1],
            "classes": int(y.nunique()),
            "largest_class_share": round(experiment.class_share(y), 3),
            "train_rows_used": len(X_train),
            "test_rows": len(X_test),
        })
        print(f"{name}: {time.time() - t0:.0f} s")

    summary = pd.concat(all_summaries, ignore_index=True)
    pd.concat(all_scores, ignore_index=True).to_csv(out / "cv_scores.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(sizes).to_csv(out / "datasets.csv", index=False)
    (out / "table.md").write_text(report.markdown_table(summary), encoding="utf-8")
    report.make_charts(summary, out)
    (out / "run_info.json").write_text(json.dumps({
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "cv_seeds": list(seeds),
        "train_cap": cap,
        "minutes": round((time.time() - started) / 60, 1),
    }, indent=2), encoding="utf-8")
    print(f"Results written to {out} in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
