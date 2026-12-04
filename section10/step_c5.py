"""C5: are the signals redundant or complementary? Measured directly on their opinions (Selima).

Works on the C1 opinions of step C (data/models/step_c_opinions_<group>_<target>.csv.gz,
written by `python -m section10.step_c`): each signal's out-of-fold prediction of the rating.
For each pair of signals:
  (a) partial r: correlation of the two opinions after removing what the rating explains
      (both centred within participant, then the rating regressed out).
  (b) co-information with a Gaussian-copula estimate (Ince et al. 2017):
      I(y;o1) + I(y;o2) - I(y;o1,o2), in bits. > 0 redundant, < 0 complementary (synergy).
      Null: the rating shuffled within each participant (N_SHUFFLES times).
  (c) interaction: does a ridge on o1, o2 and o1*o2 beat the ridge on o1, o2 (nested, unseen
      participants, within-participant r, paired participant resamples)?
Label of the pair, from the participant-resampled 95% intervals: "redundant" if the
co-information interval is above 0; "complementary" if it is below 0 or the interaction gain
interval is above 0; else "independent". The shuffled null is reported but not used for the
label: with the rating shuffled both informations vanish, so the null sits at ~0 with almost no
spread and would call any tiny value significant.
    python -m section10.step_c5
Writes results/step_c5_<group>.csv and figures/step_c5_<group>.png.
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

from baselines import ridge_predict
from evaluate import metrics_from_sums, participant_weights, per_participant
from splits import fold_roles, participant_folds

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ["arousal_z", "valence_z"]
N_SHUFFLES = 1000
N_RESAMPLES = 2000


def centred(values, people):
    """Each column minus its participant's mean."""
    return values - values.groupby(people).transform("mean")


def copula(x):
    """Gaussian copula: ranks mapped to standard normal values (column by column)."""
    ranks = np.argsort(np.argsort(x, axis=0), axis=0) + 1
    return ndtri(ranks / (len(x) + 1))


def gaussian_mi(x, y):
    """Mutual information (bits) between Gaussian variables x (n, k) and y (n, 1)."""
    def logdet(m):
        return np.linalg.slogdet(np.atleast_2d(np.cov(m, rowvar=False)))[1]
    return (logdet(x) + logdet(y) - logdet(np.hstack([x, y]))) / (2 * np.log(2))


def coinformation(y, o1, o2):
    """I(y;o1) + I(y;o2) - I(y;o1,o2) on copula-normalised values."""
    y, o1, o2 = (copula(v)[:, None] for v in (y, o1, o2))
    return gaussian_mi(o1, y) + gaussian_mi(o2, y) - gaussian_mi(np.hstack([o1, o2]), y)


def partial_r(y, o1, o2):
    """Correlation of o1 and o2 once the rating y is regressed out of both."""
    def residual(o):
        slope = np.dot(o, y) / np.dot(y, y)
        return o - slope * y
    return np.corrcoef(residual(o1), residual(o2))[0, 1]


def shuffled(y, people, rng):
    """y permuted within each participant."""
    out = y.copy()
    for idx in pd.Series(np.arange(len(y))).groupby(people).indices.values():
        out[idx] = y[rng.permutation(idx)]
    return out


def resample_people(people, rng):
    """Row indices of one participant resample (participants drawn with replacement)."""
    groups = pd.Series(np.arange(len(people))).groupby(people).indices
    ids = list(groups)
    return np.concatenate([groups[ids[k]] for k in rng.integers(0, len(ids), len(ids))])


def interaction_gain(op, s1, s2, seed=0):
    """Within-participant r of ridge(o1, o2, o1*o2) minus ridge(o1, o2), unseen participants."""
    data = op[["participant_id", "y", s1, s2]].copy()
    data["product"] = data[s1] * data[s2]
    folds = participant_folds(sorted(data["participant_id"].unique()), 5, seed=0)
    data["plain"], data["with_product"] = np.nan, np.nan
    for fold in sorted(folds.unique()):
        roles = fold_roles(data, folds, fold)
        train, test = data[roles == "train"], data[roles == "test"]
        data.loc[test.index, "plain"] = ridge_predict(train, test, "y", [s1, s2])
        data.loc[test.index, "with_product"] = ridge_predict(train, test, "y", [s1, s2, "product"])
    n = data["participant_id"].nunique()
    weights = np.vstack([np.ones(n), participant_weights(n, seed)])
    r = {name: metrics_from_sums(weights, per_participant(data, "y", name))[:, 0] for name in ["plain", "with_product"]}
    difference = r["with_product"] - r["plain"]
    return {"interaction_gain": difference[0], "interaction_low": np.nanpercentile(difference[1:], 2.5),
            "interaction_high": np.nanpercentile(difference[1:], 97.5),
            "interaction_p": float((difference[1:] <= 0).mean())}


def pair_row(op, s1, s2, rng):
    people = op["participant_id"].to_numpy()
    cols = centred(op[["y", s1, s2]], op["participant_id"])
    y, o1, o2 = (cols[c].to_numpy(float) for c in ["y", s1, s2])
    coi = coinformation(y, o1, o2)
    null = np.array([coinformation(shuffled(y, people, rng), o1, o2) for _ in range(N_SHUFFLES)])
    boot_coi, boot_pr = [], []
    for _ in range(N_RESAMPLES):  # participant resamples for the intervals
        idx = resample_people(people, rng)
        boot_coi.append(coinformation(y[idx], o1[idx], o2[idx]))
        boot_pr.append(partial_r(y[idx], o1[idx], o2[idx]))
    row = {"pair": f"{s1}-{s2}", "partial_r": partial_r(y, o1, o2),
           "partial_r_low": np.percentile(boot_pr, 2.5), "partial_r_high": np.percentile(boot_pr, 97.5),
           "coinformation_bits": coi, "coi_low": np.percentile(boot_coi, 2.5), "coi_high": np.percentile(boot_coi, 97.5),
           "coi_null_mean": null.mean(), "coi_p_redundant": float((null >= coi).mean()),
           "coi_p_complementary": float((null <= coi).mean())}
    row |= interaction_gain(op, s1, s2)
    if row["coi_low"] > 0:
        row["label"] = "redundant"
    elif row["coi_high"] < 0 or row["interaction_low"] > 0:
        row["label"] = "complementary"
    else:
        row["label"] = "independent"
    return row


def main(group="discovery"):
    rng = np.random.default_rng(0)
    rows = []
    for target in TARGETS:
        path = ROOT / "data" / "models" / f"step_c_opinions_{group}_{target}.csv.gz"
        op = pd.read_csv(path)
        signals = [c.removesuffix(" opinion") for c in op.columns if c.endswith(" opinion")]
        op = op.rename(columns={f"{s} opinion": f"o_{s}" for s in signals})
        for s1, s2 in combinations(signals, 2):
            row = {"target": target} | pair_row(op, f"o_{s1}", f"o_{s2}", rng)
            row["pair"] = f"{s1}-{s2}"
            rows.append(row)
            print(target, row["pair"], row["label"], round(row["coinformation_bits"], 5),
                  [round(row["coi_low"], 5), round(row["coi_high"], 5)], "partial r", round(row["partial_r"], 3), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / f"step_c5_{group}.csv", index=False)
    figure(table, ROOT / "figures" / f"step_c5_{group}.png")


def figure(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=False)
    for ax, (what, low, high, title) in zip(axes, [("partial_r", "partial_r_low", "partial_r_high", "(a) partial r of the opinions"),
                                                   ("coinformation_bits", "coi_low", "coi_high", "(b) co-information (bits)")]):
        labels = table["target"].str.replace("_z", "") + "\n" + table["pair"]
        x = np.arange(len(table))
        ax.errorbar(x, table[what], yerr=[table[what] - table[low], table[high] - table[what]], fmt="o", capsize=3)
        if what == "coinformation_bits":
            ax.plot(x, table["coi_null_mean"], "x", color="grey", label="shuffled null")
            ax.legend(fontsize=8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_title(title, fontsize=10)
    fig.suptitle("C5: redundant or complementary? (discovery, 95% CI over participants)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:])
