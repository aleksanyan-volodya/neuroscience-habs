"""Pick the 10 discovery participants of the first feature table (TODO 10.2).

Two or three per cohort (one for cohort 5, which has 4 discovery participants),
drawn with a fixed seed among the discovery participants that have a recording.
P159 is always in: it is the reference participant (already on disk, discovery).
Writes split_files/ten_participants.csv and prints the download command.

    python -m section5.pick_ten
"""

import numpy as np
import pandas as pd

from splits import SPLIT_DIR
from trials import load_trials

PER_COHORT = {1: 2, 2: 3, 3: 2, 4: 2, 5: 1}
REFERENCE = "P159"
SEED = 0


def pick(trials):
    """participant_id, cohort, recording days of the chosen 10."""
    people = (
        trials[trials["has_recording"]]
        .groupby("participant_id")
        .agg(cohort=("cohort", "first"), days=("recording_day", "nunique"))
    )
    rng = np.random.default_rng(SEED)
    chosen = [REFERENCE]
    for cohort, n in PER_COHORT.items():
        pool = sorted(set(people.index[people["cohort"] == cohort]) - {REFERENCE})
        n -= int(people.loc[REFERENCE, "cohort"] == cohort)
        chosen += list(rng.choice(pool, size=n, replace=False))
    return people.loc[sorted(chosen)].reset_index()


def main():
    table = pick(load_trials())
    table.to_csv(SPLIT_DIR / "ten_participants.csv", index=False)
    print(table.to_string(index=False))
    includes = " ".join(f'--include "PREPROCESSED/{p}/*emotion-video*"' for p in table["participant_id"])
    print(f"\nhf download HABSteam/multimodal-eeg-emotion --repo-type dataset --local-dir ./data {includes}")


if __name__ == "__main__":
    main()
