"""D6 test on 190 participants: puts the results of the three jobs together. Runs on the PC, no GPU, no data.

Usage (after `habs get` of the three jobs; the folders hold the d6x_<stage>_predictions.csv files):

    python d6x_combine.py out_ridge out_nl out_lab --out-dir results_test190

Reads every d6x_<stage>_predictions.csv of the folders, computes the scores again with d6x_score.py (R2 and balanced
accuracy, 95 % bootstrap over the test participants, 2 000 draws, seed 0, paired differences), and writes:
    d6x_test190_results.csv       one line per model, target and metric: value, low, high, n_participants, n_trials
    d6x_test190_differences.csv   "EEG added to body" and "body added to EEG" for EEG 310 and LaBraM, targets t2 and t6
    d6x_test190_table1.csv        the right part of Table 1 as LaTeX cells (R2 and balanced accuracy)
and prints them. The rule is in d6x_score.py and d6x_test190.py. Nothing is chosen after the scores are seen.

A stage that is missing is written as a missing line (the report keeps its [TO COMPLETE]). The words of the report are
"test on 190 participants".
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

import d6x_score

EXPECTED_TEST = 190


def find_files(folders):
    """{stage: path} of the prediction files of the folders. A stage found twice stops the script."""
    found = {}
    for folder in folders:
        for path in sorted(Path(folder).glob("d6x_*_predictions.csv")):
            stage = path.name[len("d6x_"):-len("_predictions.csv")]
            if stage not in d6x_score.STAGES:
                print(f"Ignored (unknown stage): {path}")
                continue
            if stage in found:
                sys.exit(f"The stage {stage} is in two files: {found[stage]} and {path}. Keep one.")
            found[stage] = path
    return found


def combine(folders, out_dir, n_boot=d6x_score.N_BOOT, seed=d6x_score.SEED):
    files = find_files(folders)
    missing = [s for s in d6x_score.STAGES if s not in files]
    if missing:
        print(f"Stages not found: {missing}. Their lines stay empty.")
    results, differences, sizes = [], [], []
    for stage, path in files.items():
        predictions = d6x_score.load_predictions(path)
        res, diff = d6x_score.score_stage(stage, predictions, n_boot, seed)
        results.append(res)
        differences.append(diff)
        sizes.append({"stage": stage, "test_participants": predictions["participant_id"].nunique(), "test_trials": len(predictions)})
    results = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    differences = pd.concat(differences, ignore_index=True) if differences else pd.DataFrame()
    sizes = pd.DataFrame(sizes)
    table = d6x_score.table_one(results) if len(results) else pd.DataFrame()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.assign(label=[d6x_score.label_of(t, s, m) for t, s, m in zip(results["target"], results["stage"], results["model"])]
                   ).to_csv(out_dir / "d6x_test190_results.csv", index=False)
    differences.to_csv(out_dir / "d6x_test190_differences.csv", index=False)
    table.to_csv(out_dir / "d6x_test190_table1.csv", index=False)
    sizes.to_csv(out_dir / "d6x_test190_sizes.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    print("\n=== Sizes ===")
    print(sizes.to_string(index=False))
    for row in sizes.itertuples():
        if row.test_participants != EXPECTED_TEST:
            print(f"WARNING: stage {row.stage} has {row.test_participants} test participants, the report says {EXPECTED_TEST}. "
                  f"Write the real number in the report.")
    if len(table):
        print("\n=== Table 1, right part (test; R2 [95 % interval] and balanced accuracy [95 % interval]) ===")
        print(table[["row", "R2", "balanced_accuracy", "n_participants", "n_trials"]].to_string(index=False))
    if len(differences):
        print("\n=== Differences (model minus reference), paired bootstrap ===")
        print(differences[["target", "comparison", "metric", "delta", "low", "high"]].round(4).to_string(index=False))
    t6 = results[results["target"] == "t6"] if len(results) else results
    if len(t6):
        print("\n=== Target t6 (rating minus video_mean), R2 ===")
        print(t6[["stage", "model", "value", "low", "high", "n_trials"]].round(4).to_string(index=False))
    print(f"\nSaved in {out_dir}: d6x_test190_results.csv, d6x_test190_differences.csv, d6x_test190_table1.csv, "
          f"d6x_test190_sizes.csv")
    return results, differences, table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path, help="folders with the d6x_<stage>_predictions.csv files")
    parser.add_argument("--out-dir", type=Path, default=Path("results_test190"))
    parser.add_argument("--n-boot", type=int, default=d6x_score.N_BOOT)
    parser.add_argument("--seed", type=int, default=d6x_score.SEED)
    args = parser.parse_args()
    combine(args.folders, args.out_dir, args.n_boot, args.seed)


if __name__ == "__main__":
    main()
