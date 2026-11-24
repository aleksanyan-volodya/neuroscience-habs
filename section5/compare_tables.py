"""Compare two builds of the feature table, participant by participant (TODO 5).

For the participants present in both folders: same rows, columns found in one file only,
and on the shared columns the same NaN positions and the largest absolute difference
of the numeric values. Used to check
that a GPU build matches the local one. Writes results/feature_table_compare.csv.

    python -m section5.compare_tables data/features/feature_table <downloaded GPU folder>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def compare(file_a, file_b):
    """One row of the comparison for one participant."""
    a, b = pd.read_csv(file_a), pd.read_csv(file_b)
    shared = [c for c in a.columns if c in b.columns]  # e.g. not_1khz exists only in files built after 22 Nov
    row = {"participant_id": file_a.name.split(".")[0], "same_rows": len(a) == len(b),
           "only_in_a": " ".join(c for c in a.columns if c not in b.columns),
           "only_in_b": " ".join(c for c in b.columns if c not in a.columns)}
    if row["same_rows"]:
        numeric = a[shared].select_dtypes("number").columns
        x, y = a[numeric].to_numpy(float), b[numeric].to_numpy(float)
        row["same_nan"] = bool((np.isnan(x) == np.isnan(y)).all())
        finite = np.isfinite(x) & np.isfinite(y)
        row["max_abs_difference"] = float(np.abs(x[finite] - y[finite]).max()) if finite.any() else np.nan
    return row


def main(folder_a, folder_b):
    names = sorted({p.name for p in Path(folder_a).glob("P*.csv.gz")} & {p.name for p in Path(folder_b).glob("P*.csv.gz")})
    table = pd.DataFrame([compare(Path(folder_a) / n, Path(folder_b) / n) for n in names])
    table.to_csv(ROOT / "results" / "feature_table_compare.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
