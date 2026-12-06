"""Secondary classification metrics (high vs low arousal) from existing out-of-fold predictions.

Two sets: "main" (13 models, first table) and "complement" (other models present in the files,
added on 30 Nov after the main table; reported separately). The complement holds 25 models of
d6w and d6t, and (optional arguments) 6 models of E2 and E3: rbf_eeg, rbf_physio, rbf_both
(d6e2) and xgb_eeg, xgb_physio, xgb_both (d6e3). The ridge controls and video_mean of d6e2 and
d6e3 are not added: the script checks that they equal models already in the table.

Usage (from the repository root; the prediction files are in results/d6_predictions/):
  python d6_balanced_accuracy.py H W T OUT_DIR                 (38 models)
  python d6_balanced_accuracy.py H W T E2 E3 OUT_DIR           (44 models, as in the report)
  H, W, T, E2, E3 = d6h_, d6w_, d6t_, d6e2_, d6e3_predictions.csv

Rule (fixed before computing): class "high" = value > 0.
  true class : y > 0   (t2: above the training-fold mean rating; t1: above the person's own mean)
  predicted  : prediction > 0 (the ridge intercept is the training mean, so 0 = training mean)
Metrics: accuracy, balanced accuracy (chance 0.5), macro F1, F1 of the "high" class.
Interval: 95 % bootstrap over participants (2 000 draws, seed 0), on the pooled out-of-fold trials.
"""
import sys
import numpy as np
import pandas as pd

if len(sys.argv) == 5:
    H, W, T, OUT = sys.argv[1:5]
    E2 = E3 = None
elif len(sys.argv) == 7:
    H, W, T, E2, E3, OUT = sys.argv[1:7]
else:
    sys.exit(__doc__)
KEY = ["participant_id", "start_marker", "video"]
N_DRAWS, SEED = 2000, 0

h = pd.read_csv(H)
w = pd.read_csv(W)
t = pd.read_csv(T)
for name, d in (("h", h), ("w", w), ("t", t)):
    assert len(d) == 4923 and not d.duplicated(KEY).any(), name
m = h.merge(w, on=KEY, how="inner", validate="1:1").merge(t, on=KEY, how="inner", validate="1:1", suffixes=("", "_tt"))
assert len(m) == 4923, len(m)
# same truth in the three files
for a, b in (("y_t1", "y_person_t1"), ("y_t2", "y_person_t2")):
    assert np.abs(m[a] - m[b]).max() < 1e-9, (a, b, np.abs(m[a] - m[b]).max())
for tg in ("t1", "t2"):
    d = np.abs(m[f"y_{tg}"] - m[f"y_{tg}_tt"]).max()
    print(f"max |y_{tg}| difference between d6h and d6t: {d:.2e}")
    assert d < 1e-9

for tg in ("t1", "t2"):
    assert np.abs(m[f"y_{tg}"] - m[f"y_session_{tg}"]).max() < 1e-9
# model -> column name, per target
MODELS = [
    ("video_mean", "video_mean_{t}"),
    ("body_5", "body_5_{t}"),
    ("body_5_hrv", "body_5_hrv_{t}"),
    ("ecg_hr", "ecg_hr_{t}"),
    ("ecg_hrv", "ecg_hrv_{t}"),
    ("hrv_only", "hrv_only_{t}"),
    ("gsr", "gsr_{t}"),
    ("resp", "resp_{t}"),
    ("eeg_310 (e1)", "brain_0_10_person_{t}"),
    ("eeg_5 (a_eeg)", "a_eeg_{t}"),
    ("eeg_labram (l_eeg)", "l_eeg_{t}"),
    ("fusion_310+body (e1_both_2)", "F0_person_{t}"),
    ("fusion_labram+body (l_both_2)", "l_both_2_{t}"),
]
W_ALL = ["brain_0_10", "brain_1_10", "brain_1_4", "brain_4_7", "brain_7_10", "body_10", "body_halves", "F0", "F1", "F2", "F3"]
MAIN_W = {"brain_0_10_person_{t}", "F0_person_{t}"}
COMPLEMENT = []
for norm in ("person", "session"):
    for mod in W_ALL:
        pat = f"{mod}_{norm}_" + "{t}"
        if pat in MAIN_W or pat == "body_10_person_{t}":  # body_10_person = body_5 (same predictions)
            continue
        COMPLEMENT.append((f"w:{mod} [{norm}]", pat))
for mod in ("a_both_1", "a_both_2", "b_eeg", "b_both_1", "b_both_2", "l_both_1"):
    COMPLEMENT.append((f"t:{mod}", mod + "_{t}"))

if E2 is not None:  # E2 and E3 (30 Nov, second job): 6 new models, added after the 38 others
    e2, e3 = pd.read_csv(E2), pd.read_csv(E3)
    for name, d in (("e2", e2), ("e3", e3)):
        assert len(d) == 4923 and not d.duplicated(KEY).any(), name
    for tag, d, new in (("e2", e2, ("rbf_eeg", "rbf_physio", "rbf_both")), ("e3", e3, ("xgb_eeg", "xgb_physio", "xgb_both"))):
        keep = KEY + [c for c in d.columns if c not in KEY]
        m = m.merge(d[keep].add_suffix(f"__{tag}").rename(columns={k + f"__{tag}": k for k in KEY}),
                    on=KEY, how="inner", validate="1:1")
        assert len(m) == 4923, (tag, len(m))
        for tg in ("t1", "t2"):
            assert np.abs(m[f"y_{tg}"] - m[f"y_{tg}__{tag}"]).max() < 1e-9, (tag, tg)  # same truth
            # the controls of the file are models already in the table (same predictions)
            for ctl, ref in (("ridge_eeg", "brain_0_10_person"), ("ridge_physio", "body_5"), ("ridge_both", "F0_person"),
                             ("video_mean", "video_mean")):
                assert np.abs(m[f"{ctl}_{tg}__{tag}"] - m[f"{ref}_{tg}"]).max() < 1e-9, (tag, tg, ctl)
        for mod in new:
            COMPLEMENT.append((f"{tag}:{mod}", mod + "_{t}__" + tag))
    print("E2 and E3: truth and ridge controls identical to the models already in the table.")

ALL_MODELS = [("main", a, b) for a, b in MODELS] + [("complement", a, b) for a, b in COMPLEMENT]
parts = m["participant_id"].to_numpy()
uniq, inv = np.unique(parts, return_inverse=True)
P = len(uniq)
rng = np.random.default_rng(SEED)
draws = rng.integers(0, P, size=(N_DRAWS, P))


def stats(c):
    """c = (..., 4) counts [TP, FP, FN, TN] -> accuracy, balanced acc, macro F1, F1 high."""
    tp, fp, fn, tn = (c[..., i].astype(float) for i in range(4))
    def div(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0)
    acc = (tp + tn) / (tp + fp + fn + tn)
    rec_h, rec_l = div(tp, tp + fn), div(tn, tn + fp)
    f1_h = div(2 * tp, 2 * tp + fp + fn)
    f1_l = div(2 * tn, 2 * tn + fn + fp)
    return np.stack([acc, (rec_h + rec_l) / 2, (f1_h + f1_l) / 2, f1_h], axis=-1)

NAMES = ["accuracy", "balanced_accuracy", "macro_f1", "f1_high"]
rows = []
for tg in ("t2", "t1"):
    y = (m[f"y_{tg}"].to_numpy() > 0)
    for mset, label, pat in ALL_MODELS:
        col = pat.format(t=tg)
        yhat = m[col].to_numpy() > 0
        cnt = np.stack([(yhat & y), (yhat & ~y), (~yhat & y), (~yhat & ~y)], axis=1).astype(int)
        per = np.zeros((P, 4), dtype=int)
        np.add.at(per, inv, cnt)
        point = stats(cnt.sum(0))
        boot = stats(per[draws].sum(1))  # (N_DRAWS, 4)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        r = {"target": tg, "set": mset, "model": label, "share_true_high": y.mean(), "share_pred_high": yhat.mean()}
        for i, n in enumerate(NAMES):
            r[n] = point[i]; r[n + "_low"] = lo[i]; r[n + "_high"] = hi[i]
        rows.append(r)
res = pd.DataFrame(rows)
# constant-prediction reference
ref = []
for tg in ("t2", "t1"):
    y = (m[f"y_{tg}"].to_numpy() > 0)
    for lab, yhat in (("always_high", np.ones_like(y)), ("always_low", np.zeros_like(y))):
        c = np.array([(yhat & y).sum(), (yhat & ~y).sum(), (~yhat & y).sum(), (~yhat & ~y).sum()])
        s = stats(c)
        ref.append({"target": tg, "model": lab, **dict(zip(NAMES, s))})
ref = pd.DataFrame(ref)
res.to_csv(f"{OUT}/cls_results.csv", index=False)
ref.to_csv(f"{OUT}/cls_constant_reference.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
fmt = res.copy()
for n in NAMES:
    fmt[n] = [f"{a:.3f} [{b:.3f};{c:.3f}]" for a, b, c in zip(res[n], res[n + "_low"], res[n + "_high"])]
print(fmt[["target", "set", "model", "share_true_high", "share_pred_high"] + NAMES].round(3).to_string(index=False))
print(ref.round(3).to_string(index=False))
print("participants:", P, "trials:", len(m))
