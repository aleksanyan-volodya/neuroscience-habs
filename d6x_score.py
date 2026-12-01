"""D6 test on 190 participants: the scores (R2 and balanced accuracy) and the 95 % bootstrap intervals.

Used by d6x_test190.py (inside the jobs) and by d6x_combine.py (on the PC). It reads prediction files and
changes nothing else. The rule is fixed here, BEFORE the run, and it is not changed after the scores are seen:

- The models are trained on the discovery participants only (the 69 of the report) and predict the test
  participants once (d6x_test190.py). Nothing is fitted again.
- R2: 1 - SSE / SST on all test trials together (same formula as d6_02_models.r2). The target is t2 (the
  rating standardised with the mean and standard deviation of the TRAINING trials) or t6 (t2 minus video_mean).
- Balanced accuracy (target t2 only): class "high" = value > 0, that is, above the training mean rating. The true
  class is y > 0 and the predicted class is prediction > 0. Chance is 0.5. Same rule as
  script_classification_secondaire.py (30 Nov).
- 95 % interval: bootstrap over the TEST participants, 2 000 draws, seed 0, percentiles 2.5 and 97.5. The models are
  not fitted again. A difference between two models uses the same draws for both (paired).
- No p-value. The words "confirmation" and "redundant" / "complementary" are not used for these results.

Prediction file of one stage (d6x_<stage>_predictions.csv): the keys of the trial (participant_id, start_marker,
video), then y_<target> and <model>_<target> columns, test trials only.
"""

import numpy as np
import pandas as pd

from d6_02_models import interval, r2
from d6e_common import bootstrap as r2_bootstrap
from trials import KEY

N_BOOT, SEED = 2000, 0

# ---------------------------------------------------------------- what is scored
# (label in Table 1, stage, model in that stage). The stage is the file d6x_<stage>_predictions.csv.
TABLE_ROWS_T2 = [
    ("video_mean (baseline)", "ridge", "video_mean"),
    ("Body, 5 measures", "ridge", "physio"),
    ("GSR only", "hrv", "gsr"),
    ("Respiration only", "hrv", "resp"),
    ("Heart rate only", "hrv", "ecg_hr"),
    ("EEG, 5 measures", "ridge", "ref_eeg"),
    ("EEG, 310 numbers", "ridge", "e1"),
    ("EEG, Riemannian", "lab", "b_eeg"),
    ("EEG, LaBraM", "lab", "l_eeg"),
    ("EEG, 310 numbers, RBF", "rbf", "rbf_eeg"),
    ("EEG, 310 numbers, XGBoost", "xgb", "xgb_eeg"),
    ("EEG 310 + body", "ridge", "e1_both_2"),
    ("LaBraM + body", "lab", "l_both_2"),
]
# target t6 (rating minus video_mean): the ridge models of the stages "ridge" and "lab"
TABLE_ROWS_T6 = [
    ("Body, 5 measures", "ridge", "physio"),
    ("EEG, 5 measures", "lab", "a_eeg"),
    ("EEG, 310 numbers", "ridge", "e_eeg"),
    ("EEG, Riemannian", "lab", "b_eeg"),
    ("EEG, LaBraM", "lab", "l_eeg"),
    ("EEG 310 + body", "ridge", "e_both_2"),
    ("LaBraM + body", "lab", "l_both_2"),
]
# (label, stage, model, reference) : the model minus the reference
COMPARISONS_T2 = [
    ("EEG added to body, EEG 310", "ridge", "e1_both_2", "physio"),
    ("body added to EEG, EEG 310", "ridge", "e1_both_2", "e1"),
    ("EEG added to body, LaBraM", "lab", "l_both_2", "physio"),
    ("body added to EEG, LaBraM", "lab", "l_both_2", "l_eeg"),
]
COMPARISONS_T6 = [
    ("EEG added to body, EEG 310", "ridge", "e_both_2", "physio"),
    ("body added to EEG, EEG 310", "ridge", "e_both_2", "e_eeg"),
    ("EEG added to body, LaBraM", "lab", "l_both_2", "physio"),
    ("body added to EEG, LaBraM", "lab", "l_both_2", "l_eeg"),
]
STAGES = ("ridge", "hrv", "rbf", "xgb", "lab")


# ---------------------------------------------------------------- balanced accuracy

def _balanced(counts):
    """counts (..., 4) = [TP, FP, FN, TN] -> balanced accuracy (0 for a class with no trial, as in the 30 Nov script)."""
    tp, fp, fn, tn = (counts[..., i].astype(float) for i in range(4))

    def div(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0)

    return (div(tp, tp + fn) + div(tn, tn + fp)) / 2


def balanced_accuracy(pred, models, n_boot=N_BOOT, seed=SEED):
    """Balanced accuracy of each model on y > 0, and its bootstrap draws.

    pred: columns participant_id, y and the models. Returns ({model: value}, DataFrame of draws (n_boot, models)).
    The draws are shared by all models (paired).
    """
    parts = pred["participant_id"].to_numpy()
    uniq, inverse = np.unique(parts, return_inverse=True)
    n = len(uniq)
    draws = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    y = pred["y"].to_numpy() > 0
    point, boot = {}, {}
    for model in models:
        yhat = pred[model].to_numpy() > 0
        counts = np.stack([yhat & y, yhat & ~y, ~yhat & y, ~yhat & ~y], axis=1).astype(int)
        per = np.zeros((n, 4), dtype=int)
        np.add.at(per, inverse, counts)
        point[model] = float(_balanced(counts.sum(axis=0)))
        boot[model] = _balanced(per[draws].sum(axis=1))
    return point, pd.DataFrame(boot)


# ---------------------------------------------------------------- one stage

def frame(predictions, target, models):
    """The table that d6e_common.bootstrap wants: participant_id, y and the models, for one target."""
    out = pd.DataFrame({"participant_id": predictions["participant_id"].to_numpy(), "y": predictions[f"y_{target}"].to_numpy()})
    for model in models:
        out[model] = predictions[f"{model}_{target}"].to_numpy()
    return out


def score_target(predictions, target, models, comparisons, with_balanced, n_boot=N_BOOT, seed=SEED):
    """R2 (and balanced accuracy) of `models` on one target, and the paired differences of `comparisons`.

    predictions: one stage file. comparisons: list of (label, model, reference). Returns (results, differences).
    """
    wanted = list(dict.fromkeys([*models, *[m for _, m, _ in comparisons], *[r for _, _, r in comparisons]]))
    wanted = [m for m in wanted if f"{m}_{target}" in predictions.columns]
    models = [m for m in models if m in wanted]
    comparisons = [c for c in comparisons if c[1] in wanted and c[2] in wanted]
    data = frame(predictions, target, wanted).dropna()
    n_people, n_trials = int(data["participant_id"].nunique()), len(data)
    draws = r2_bootstrap(data, wanted, n_boot, seed)
    metrics = {"R2": (
        {m: r2(data["y"].to_numpy(), data[m].to_numpy()) for m in wanted}, draws)}
    if with_balanced:
        point, boot = balanced_accuracy(data, wanted, n_boot, seed)
        metrics["balanced_accuracy"] = (point, boot)
    results, differences = [], []
    for metric, (point, boot) in metrics.items():
        for model in models:
            low, high = interval(boot[model])
            results.append({"target": target, "model": model, "metric": metric, "value": point[model], "low": low,
                            "high": high, "n_participants": n_people, "n_trials": n_trials})
        for label, model, reference in comparisons:
            low, high = interval(boot[model] - boot[reference])
            differences.append({"target": target, "comparison": label, "model": model, "reference": reference,
                                "metric": metric, "delta": point[model] - point[reference], "low": low, "high": high,
                                "n_participants": n_people, "n_trials": n_trials})
    return pd.DataFrame(results), pd.DataFrame(differences)


def score_stage(stage, predictions, n_boot=N_BOOT, seed=SEED):
    """All the scores of one stage file: (results, differences), with the column `stage`. Targets not in the file are skipped."""
    results, differences = [], []
    for target, rows, comparisons, with_balanced in (("t2", TABLE_ROWS_T2, COMPARISONS_T2, True),
                                                      ("t6", TABLE_ROWS_T6, COMPARISONS_T6, False)):
        models = [m for _, s, m in rows if s == stage]
        pairs = [(label, m, r) for label, s, m, r in comparisons if s == stage]
        if not models and not pairs:
            continue
        if f"y_{target}" not in predictions.columns:
            continue
        res, diff = score_target(predictions, target, models, pairs, with_balanced, n_boot, seed)
        results.append(res.assign(stage=stage))
        differences.append(diff.assign(stage=stage))
    empty = pd.DataFrame()
    return (pd.concat(results, ignore_index=True) if results else empty,
            pd.concat(differences, ignore_index=True) if differences else empty)


def label_of(target, stage, model):
    """The label of Table 1 for (target, stage, model), or the model name when it is not a row of the table."""
    rows = TABLE_ROWS_T2 if target == "t2" else TABLE_ROWS_T6
    for label, s, m in rows:
        if s == stage and m == model:
            return label
    return model


# ---------------------------------------------------------------- text for the report

def cell(value, low, high, digits=4):
    """'0.0123 [$-$0.0004, 0.0201]' for the LaTeX table of the report."""
    def number(x):
        text = f"{x:.{digits}f}"
        return "$-$" + text[1:] if text.startswith("-") else text

    return f"{number(value)} [{number(low)}, {number(high)}]"


def table_one(results):
    """Table 1, right part: one line per row of TABLE_ROWS_T2, R2 and balanced accuracy of the test, as LaTeX cells."""
    out = []
    for label, stage, model in TABLE_ROWS_T2:
        row = {"row": label, "stage": stage, "model": model, "R2": "", "balanced_accuracy": "", "n_participants": np.nan,
               "n_trials": np.nan}
        for metric, digits in (("R2", 4), ("balanced_accuracy", 3)):
            hit = results[(results["target"] == "t2") & (results["stage"] == stage) & (results["model"] == model)
                          & (results["metric"] == metric)]
            if len(hit):
                h = hit.iloc[0]
                row[metric] = cell(h["value"], h["low"], h["high"], digits)
                row["n_participants"], row["n_trials"] = h["n_participants"], h["n_trials"]
        out.append(row)
    return pd.DataFrame(out)


def load_predictions(path):
    """A stage file; checks that the keys are not duplicated."""
    data = pd.read_csv(path)
    if data.duplicated(KEY).any():
        raise ValueError(f"{path}: a trial appears twice.")
    return data
