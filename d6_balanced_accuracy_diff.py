"""Differences of balanced accuracy between pairs of models, with a paired bootstrap over participants.

Companion of d6_balanced_accuracy.py (same files, same rule, same draws: 2 000 draws, seed 0).
The list of pairs is fixed in PAIRS below, before any result is computed (30 Nov 2026):
  A. fusion - body      : 4 pairs
  B. session - person   : 11 pairs (the 11 blocks of d6w)
  C. RBF - ridge        : 3 pairs (E2)
  D. XGBoost - ridge    : 3 pairs (E3)
Both targets (t1, t2). Metric: balanced accuracy (chance 0.5). No p-value, no correction for the 42 rows.
The interval is the 2.5 and 97.5 percentiles of the difference over the draws (same draw for both models).

Usage (from the repository root; the prediction files are in results/d6_predictions/):
  python d6_balanced_accuracy_diff.py H W T E2 E3 OUT_DIR
  H, W, T, E2, E3 = d6h_, d6w_, d6t_, d6e2_, d6e3_predictions.csv
Writes OUT_DIR/cls_differences.csv and prints it.
"""
import sys
import numpy as np
import pandas as pd

if len(sys.argv) != 7:
    sys.exit(__doc__)
H, W, T, E2, E3, OUT = sys.argv[1:7]
KEY = ["participant_id", "start_marker", "video"]
N_DRAWS, SEED = 2000, 0

h, w, t = pd.read_csv(H), pd.read_csv(W), pd.read_csv(T)
e2, e3 = pd.read_csv(E2), pd.read_csv(E3)
for name, d in (("h", h), ("w", w), ("t", t), ("e2", e2), ("e3", e3)):
    assert len(d) == 4923 and not d.duplicated(KEY).any(), name
m = h.merge(w, on=KEY, how="inner", validate="1:1").merge(t, on=KEY, how="inner", validate="1:1", suffixes=("", "_tt"))
for tag, d in (("e2", e2), ("e3", e3)):
    m = m.merge(d.add_suffix(f"__{tag}").rename(columns={k + f"__{tag}": k for k in KEY}), on=KEY, how="inner", validate="1:1")
assert len(m) == 4923, len(m)
for tg in ("t1", "t2"):  # same truth everywhere
    for other in (f"y_person_{tg}", f"y_session_{tg}", f"y_{tg}_tt", f"y_{tg}__e2", f"y_{tg}__e3"):
        assert np.abs(m[f"y_{tg}"] - m[other]).max() < 1e-9, (tg, other)

# (family, label, model A column, model B column); the difference is A - B. {t} = target.
PAIRS = [
    ("A fusion - body", "e1_both_2 (310 + body) - body_5", "F0_person_{t}", "body_5_{t}"),
    ("A fusion - body", "l_both_2 (LaBraM + body) - body_5", "l_both_2_{t}", "body_5_{t}"),
    ("A fusion - body", "e2:rbf_both - e2:rbf_physio", "rbf_both_{t}__e2", "rbf_physio_{t}__e2"),
    ("A fusion - body", "e3:xgb_both - e3:xgb_physio", "xgb_both_{t}__e3", "xgb_physio_{t}__e3"),
]
for mod in ("brain_0_10", "brain_1_10", "brain_1_4", "brain_4_7", "brain_7_10", "body_10", "body_halves", "F0", "F1", "F2", "F3"):
    PAIRS.append(("B session - person", f"w:{mod}", f"{mod}_session_" + "{t}", f"{mod}_person_" + "{t}"))
for blk, ridge in (("eeg", "brain_0_10_person_{t}"), ("physio", "body_5_{t}"), ("both", "F0_person_{t}")):
    PAIRS.append(("C RBF - ridge", f"e2:rbf_{blk} - ridge_{blk}", f"rbf_{blk}_" + "{t}__e2", ridge))
for blk, ridge in (("eeg", "brain_0_10_person_{t}"), ("physio", "body_5_{t}"), ("both", "F0_person_{t}")):
    PAIRS.append(("D XGBoost - ridge", f"e3:xgb_{blk} - ridge_{blk}", f"xgb_{blk}_" + "{t}__e3", ridge))

uniq, inv = np.unique(m["participant_id"].to_numpy(), return_inverse=True)
P = len(uniq)
draws = np.random.default_rng(SEED).integers(0, P, size=(N_DRAWS, P))  # same draws as d6_balanced_accuracy.py


def balanced(c):
    """c = (..., 4) counts [TP, FP, FN, TN] -> balanced accuracy."""
    tp, fp, fn, tn = (c[..., i].astype(float) for i in range(4))
    def div(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0)
    return (div(tp, tp + fn) + div(tn, tn + fp)) / 2


def per_participant(col, y):
    yhat = m[col].to_numpy() > 0
    cnt = np.stack([(yhat & y), (yhat & ~y), (~yhat & y), (~yhat & ~y)], axis=1).astype(int)
    per = np.zeros((P, 4), dtype=int)
    np.add.at(per, inv, cnt)
    return per


rows = []
for tg in ("t2", "t1"):
    y = m[f"y_{tg}"].to_numpy() > 0
    for fam, label, a, b in PAIRS:
        pa, pb = per_participant(a.format(t=tg), y), per_participant(b.format(t=tg), y)
        point = balanced(pa.sum(0)) - balanced(pb.sum(0))
        boot = balanced(pa[draws].sum(1)) - balanced(pb[draws].sum(1))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"target": tg, "family": fam, "pair": label, "bal_acc_A": balanced(pa.sum(0)), "bal_acc_B": balanced(pb.sum(0)),
                     "difference": point, "low": lo, "high": hi, "interval_excludes_0": bool(lo > 0 or hi < 0)})
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/cls_differences.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(4).to_string(index=False))
print("participants:", P, "rows:", len(res), "| intervals that exclude 0:", int(res["interval_excludes_0"].sum()))
