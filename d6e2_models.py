"""D6 experiment E2: an RBF kernel model on the 310 EEG numbers, on physiology, and on both.

Question of E1-E3: is the low R2 of the EEG due to its representation (5 features) or to the
model (ridge)? E1 changed the representation and kept ridge. E2 keeps the 310 numbers of E1 and
changes the model: a kernel model with the RBF kernel (kernel ridge regression), written in
PyTorch so that it runs on the GPU. It is NOT a support vector regression (no C, no epsilon).

The three blocks of the question (EEG, physiology, fusion) are all fitted on each target
(t1 and t2, see d6e_common.py), with the kernel model and, in the same job, with ridge:
    ridge_eeg    the 310 numbers + ridge          (= e1 of E1)
    ridge_physio the 5 physiology features + ridge (= physio of E1)
    ridge_both   the 310 numbers + physiology, one ridge penalty per block (= e1_both_2 of E1)
    rbf_eeg      the 310 numbers + kernel model
    rbf_physio   the 5 physiology features + kernel model
    rbf_both     the 310 numbers + physiology, SUM OF TWO KERNELS (one per block), one alpha
    video_mean   control, no signal: mean target of the same video in the training trials
The ridge models are fitted again here (a few seconds) so that every difference below is a
paired difference on the same folds, with the same bootstrap draws.

The kernel model (class RbfModel), for a training set of n trials with standardised columns:
    K(a, b) = exp(-gamma |a - b|^2),   coefficients c = (K + alpha I)^-1 (y - mean of y),
    prediction = mean of y + K(new, train) c.
- gamma = s / (number of columns of the block). With standardised columns, |a - b|^2 is about
  2 x (number of columns), so s = 1 gives K = exp(-2) = 0.14 between two typical trials, and a small s
  is close to a linear model. s is chosen in GAMMA_SCALES, alpha in ALPHAS.
- Fusion: K = K_eeg + K_physio, each with its own gamma (s_eeg for the 310 numbers, s_physio for the 5
  features), one shared alpha. This replaces "one penalty per block" of the ridge: with one kernel on all
  315 columns the EEG would dominate the distance (distance^2 about 620 for 310 columns against about 10 for 5).
- The standardisation (NaN -> training median, then training mean and standard deviation) is the one of
  d6c_models.Prep. The intercept is the training mean of y and is not penalised.
- All numbers are float64. The matrix K + alpha I is factorised by Cholesky (torch.linalg.cholesky_ex).
  One factorisation gives the coefficients of both targets at once (two right-hand sides).

Protocol (the one of E1, d6e1_models.py): outer GroupKFold with 5 folds, groups = participants; (s, alpha)
chosen by an INNER GroupKFold (5 folds) over the training participants, the combination with the smallest
summed squared error (one choice per model and per target); nothing is adjusted on the test fold;
R2 on all out-of-fold predictions together; 95 % interval: bootstrap over participants (2 000 draws).

Costs (to measure on the platform GPU): per outer fold, 5 inner folds x (3 + 3 + 9 = 15 kernel
combinations) x 9 alphas = 675 Cholesky factorisations of a matrix of about 11 000 x 11 000, plus a few for
the final fits. The job stops by itself, with a message, if the projected time is above the budget.

Checks with the same trials and folds as E1 (job of 24 Nov 2026, target t1) [to check at the next job]:
ridge_eeg 0.0093, ridge_physio 0.0176, ridge_both 0.0246, video_mean 0.3316 (t2: 0.0091, 0.0146, 0.0215, 0.3008).

Descriptive only: R2 with its interval, and the differences below with their interval. No p-value,
no Holm (decided 24 Nov 2026). Status: EXPLORATORY. The differences are:
    rbf_eeg - ridge_eeg      the kernel model against ridge, on the EEG alone
    rbf_physio - ridge_physio  the same, on physiology alone
    rbf_both - ridge_both    the same, in the fusion
    rbf_both - rbf_physio    does the EEG add to physiology, with the kernel model?
    rbf_both - rbf_eeg       does physiology add to the EEG, with the kernel model?

Limits (see d6e_features.py and d6e_common.py): the 310 numbers are z-scored within each participant over
all his trials, those of the test fold included (no rating used); t1 uses the mean and standard deviation
of all ratings of a participant; one person can have several participant ids. The grids are coarse (5 values
of s, 9 values of alpha): a choice at the edge of a grid is printed.

Run from the repository root, after d6_01_features.py and d6e_features.py:

    python d6e2_models.py --features out/d6_features.csv --eeg310 out/d6e_eeg310.npy --out-dir out
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

from d6_02_models import PHYSIO
from d6c_models import INNER_FOLDS, MIN_PARTICIPANTS, PENALTIES, Prep, TwoBlockRidge, choose, inner_search, penalty_columns
from d6e1_models import clean
from d6e_common import TARGET_KEYS, TARGET_LABELS, difference, fold_targets, load, score, video_mean_prediction

GAMMA_SCALES = np.array([0.03, 0.1, 0.3, 1.0, 3.0])  # s: gamma = s / (number of columns of the block); 0.1 to 1 in the first job, widened because choices sat at the edges
ALPHAS = np.logspace(-1, 3, 9)  # 0.1 to 1000, two values per decade
DTYPE = torch.float64
MODES = ("eeg", "physio", "both")

# (name, kind, mode); kind "ridge" uses d6c_models, kind "rbf" uses RbfModel
SPECS = [
    ("ridge_eeg", "ridge", "eeg"),
    ("ridge_physio", "ridge", "physio"),
    ("ridge_both", "ridge", "both"),
    ("rbf_eeg", "rbf", "eeg"),
    ("rbf_physio", "rbf", "physio"),
    ("rbf_both", "rbf", "both"),
]
MODELS = [name for name, _, _ in SPECS] + ["video_mean"]
COMPARISONS = [  # (model, reference), descriptive
    ("rbf_eeg", "ridge_eeg"),
    ("rbf_physio", "ridge_physio"),
    ("rbf_both", "ridge_both"),
    ("rbf_both", "rbf_physio"),
    ("rbf_both", "rbf_eeg"),
]


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sq_distances(a, b):
    """Squared Euclidean distances between the rows of a and the rows of b (torch tensors), never below 0."""
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)
    return d.clamp_min_(0.0)


class RbfModel:
    """RBF kernel ridge regression with the three blocks (eeg, physio, both = sum of two kernels).

    Fitted once on a training set (xe, xp, y); y may have several columns (the targets), they share
    every factorisation. Then:
    - sse_grids(...) gives the squared error on validation rows for every (s, alpha) combination;
    - predict(...) gives the predictions of one model for chosen values of s and alpha.
    """

    def __init__(self, xe, xp, y, device=None):
        self.device = device or default_device()
        self.prep_e, self.prep_p = Prep(xe), Prep(xp)
        self.n_cols = {"eeg": xe.shape[1], "physio": xp.shape[1]}
        self.ze, self.zp = self._tensor(self.prep_e(xe)), self._tensor(self.prep_p(xp))
        y = np.asarray(y, dtype=float).reshape(len(xe), -1)
        self.y_mean = y.mean(axis=0)
        self.yc = self._tensor(y - self.y_mean)
        self.d_e = sq_distances(self.ze, self.ze)
        self.d_p = sq_distances(self.zp, self.zp)

    def _tensor(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=DTYPE, device=self.device)

    def kernel(self, mode, d_e, d_p, s_e, s_p):
        """Kernel matrix from squared distances: exp(-s/columns x d2) of the block(s) of the mode (added for "both")."""
        k = None
        if mode in ("eeg", "both"):
            k = d_e.mul(-s_e / self.n_cols["eeg"]).exp_()
        if mode in ("physio", "both"):
            kp = d_p.mul(-s_p / self.n_cols["physio"]).exp_()
            k = kp if k is None else k.add_(kp)
        return k

    def _solve(self, k, alpha):
        """Coefficients (n, number of targets) for K + alpha I; k is left as it was."""
        diag = k.diagonal().clone()
        try:
            k.diagonal().add_(alpha)
            chol, info = torch.linalg.cholesky_ex(k)
        finally:
            k.diagonal().copy_(diag)
        if int(info) != 0:
            raise RuntimeError(f"Cholesky failed (alpha = {alpha:g}): K + alpha I is not positive definite.")
        return torch.cholesky_solve(self.yc, chol)

    def _cross_distances(self, xe, xp):
        return (sq_distances(self._tensor(self.prep_e(xe)), self.ze), sq_distances(self._tensor(self.prep_p(xp)), self.zp))

    def sse_grids(self, xe_val, xp_val, y_val):
        """Squared error summed over the validation rows, per target.

        Returns {"eeg": (s, alpha, target), "physio": (s, alpha, target), "both": (s_eeg, s_physio, alpha, target)}.
        """
        v_e, v_p = self._cross_distances(xe_val, xp_val)
        yv = self._tensor(np.asarray(y_val, dtype=float).reshape(len(xe_val), -1) - self.y_mean)
        n_s, n_a, n_t = len(GAMMA_SCALES), len(ALPHAS), yv.shape[1]

        def one(mode, s_e, s_p):
            k_fit = self.kernel(mode, self.d_e, self.d_p, s_e, s_p)
            k_val = self.kernel(mode, v_e, v_p, s_e, s_p)
            sse = np.empty((n_a, n_t))
            for ia, alpha in enumerate(ALPHAS):
                sse[ia] = ((yv - k_val @ self._solve(k_fit, alpha)) ** 2).sum(0).cpu().numpy()
            return sse

        grids = {"eeg": np.empty((n_s, n_a, n_t)), "physio": np.empty((n_s, n_a, n_t)), "both": np.empty((n_s, n_s, n_a, n_t))}
        for i, s in enumerate(GAMMA_SCALES):
            grids["eeg"][i] = one("eeg", s, None)
            grids["physio"][i] = one("physio", None, s)
            for j, s_p in enumerate(GAMMA_SCALES):
                grids["both"][i, j] = one("both", s, s_p)
        return grids

    def predict(self, xe, xp, mode, s_e, s_p, alpha):
        """Predictions (n, number of targets) of one model: training mean + K(new, train) c."""
        k_fit = self.kernel(mode, self.d_e, self.d_p, s_e, s_p)
        coef = self._solve(k_fit, alpha)
        del k_fit
        v_e, v_p = self._cross_distances(xe, xp)
        return self.y_mean + (self.kernel(mode, v_e, v_p, s_e, s_p) @ coef).cpu().numpy()


def rbf_inner_search(xe, xp, y, groups):
    """Summed validation errors over the inner GroupKFold, for every combination, per target (y: n x targets)."""
    total = None
    for fit_idx, val_idx in GroupKFold(n_splits=INNER_FOLDS).split(xp, groups=groups):
        assert set(groups[fit_idx]).isdisjoint(groups[val_idx])
        grids = RbfModel(xe[fit_idx], xp[fit_idx], y[fit_idx]).sse_grids(xe[val_idx], xp[val_idx], y[val_idx])
        total = grids if total is None else {k: total[k] + grids[k] for k in total}
    return total


def rbf_choose(grids):
    """The (s_eeg, s_physio, alpha) with the smallest validation error, per model and per target.

    Returns {mode: [one tuple per target]}; s_physio is None for "eeg", s_eeg is None for "physio".
    """
    chosen = {mode: [] for mode in MODES}
    for t in range(grids["eeg"].shape[-1]):
        i, a = np.unravel_index(np.argmin(grids["eeg"][..., t]), grids["eeg"].shape[:2])
        chosen["eeg"].append((GAMMA_SCALES[i], None, ALPHAS[a]))
        i, a = np.unravel_index(np.argmin(grids["physio"][..., t]), grids["physio"].shape[:2])
        chosen["physio"].append((None, GAMMA_SCALES[i], ALPHAS[a]))
        i, j, a = np.unravel_index(np.argmin(grids["both"][..., t]), grids["both"].shape[:3])
        chosen["both"].append((GAMMA_SCALES[i], GAMMA_SCALES[j], ALPHAS[a]))
    return chosen


def rbf_columns(name, s_e, s_p, alpha):
    """Fold-table columns of the values a kernel model uses."""
    cols = {f"alpha_{name}": alpha}
    if s_e is not None:
        cols[f"s_eeg_{name}"] = s_e
    if s_p is not None:
        cols[f"s_physio_{name}"] = s_p
    return cols


def cross_validate(table, eeg310, n_folds, budget_s=None):
    """Out-of-fold predictions of every model on every target.

    Returns ({target: predictions}, one row per fold and target). predictions has the columns
    participant_id, y (the target of that fold) and one column per model.
    budget_s: stop with a TimeoutError after a fold if the projected total time is above it.
    """
    groups = table["participant_id"].to_numpy()
    videos = table["video"].to_numpy()
    xp = table[PHYSIO].to_numpy(dtype=float)
    pred = {t: pd.DataFrame({"participant_id": groups, "y": np.nan, **{m: np.nan for m in MODELS}}) for t in TARGET_KEYS}
    folds = []
    began_all = time.time()
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=n_folds).split(table, groups=groups)):
        began = time.time()
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])  # no participant in both
        targets, (t2_mean, t2_std) = fold_targets(table, train_idx, test_idx)
        y_train = np.column_stack([targets[t][0] for t in TARGET_KEYS])  # one column per target
        rows = {}
        for j, t in enumerate(TARGET_KEYS):
            pred[t].loc[test_idx, "y"] = targets[t][1]
            rows[t] = {"fold": fold, "target": t, "test_participants": ",".join(sorted(set(groups[test_idx]))),
                       "n_train": len(train_idx), "n_test": len(test_idx),
                       "t2_train_mean": t2_mean if t == "t2" else np.nan, "t2_train_std": t2_std if t == "t2" else np.nan}
            # ridge: the models of E1 on the 310 numbers (same inner search, same penalties)
            chosen = choose(inner_search(eeg310[train_idx], xp[train_idx], y_train[:, j], groups[train_idx]))
            ridge = TwoBlockRidge(eeg310[train_idx], xp[train_idx], y_train[:, j])
            for name, kind, mode in SPECS:
                if kind != "ridge":
                    continue
                lam_e, lam_p = chosen["both_2" if mode == "both" else mode]
                pred[t].loc[test_idx, name] = ridge.predict(eeg310[test_idx], xp[test_idx], mode, lam_e, lam_p)
                rows[t].update(penalty_columns(name, lam_e, lam_p))
        # kernel model: one inner search and one training matrix for both targets
        chosen = rbf_choose(rbf_inner_search(eeg310[train_idx], xp[train_idx], y_train, groups[train_idx]))
        model = RbfModel(eeg310[train_idx], xp[train_idx], y_train)
        for name, kind, mode in SPECS:
            if kind != "rbf":
                continue
            for j, t in enumerate(TARGET_KEYS):
                s_e, s_p, alpha = chosen[mode][j]
                pred[t].loc[test_idx, name] = model.predict(eeg310[test_idx], xp[test_idx], mode, s_e, s_p, alpha)[:, j]
                rows[t].update(rbf_columns(name, s_e, s_p, alpha))
        del model
        for t in TARGET_KEYS:
            pred[t].loc[test_idx, "video_mean"], rows[t]["video_known_share"] = video_mean_prediction(
                videos[train_idx], targets[t][0], videos[test_idx])
            rows[t]["fold_seconds"] = round(time.time() - began, 1)  # both targets together
            folds.append(rows[t])
        elapsed = time.time() - began_all
        projected = elapsed / (fold + 1) * n_folds
        print(f"fold {fold + 1}/{n_folds}, both targets: {rows['t1']['fold_seconds']} s "
              f"(projected total {projected:.0f} s)", flush=True)
        if budget_s is not None and fold + 1 < n_folds and projected > budget_s:
            raise TimeoutError(f"E2 needs about {projected:.0f} s for {n_folds} folds, the budget is {budget_s:.0f} s. "
                               f"Nothing is saved. Reduce GAMMA_SCALES or ALPHAS in d6e2_models.py.")
    return pred, pd.DataFrame(folds)


def report(target, result, draws, fold_table):
    print(f"\n=== Target {target}: {TARGET_LABELS[target]} ===")
    rows = fold_table[fold_table["target"] == target]
    lam_columns = [c for c in fold_table.columns if c.startswith("lam_")]
    rbf_cols = [c for c in fold_table.columns if c.startswith(("s_", "alpha_"))]
    print("Ridge penalties chosen by the inner folds, one row per fold (lam_eeg_<model>, lam_physio_<model>):")
    print(rows[["fold", "n_test", *lam_columns]].dropna(axis=1, how="all").round(1).to_string(index=False))
    values = rows[lam_columns].to_numpy(dtype=float)
    if np.any(np.isin(values[np.isfinite(values)], [PENALTIES.min(), PENALTIES.max()])):
        print(f"Note: a penalty is at the edge of the grid ({PENALTIES.min():g} or {PENALTIES.max():g}).")
    print("Kernel model values chosen by the inner folds (s_eeg_<model>, s_physio_<model>, alpha_<model>):")
    print(rows[["fold", *rbf_cols]].dropna(axis=1, how="all").round(3).to_string(index=False))
    for prefix, grid in (("s_", GAMMA_SCALES), ("alpha_", ALPHAS)):
        values = rows[[c for c in rbf_cols if c.startswith(prefix)]].to_numpy(dtype=float)
        if np.any(np.isin(values[np.isfinite(values)], [grid.min(), grid.max()])):
            print(f"Note: a value of {prefix[:-1]} is at the edge of its grid ({grid.min():g} or {grid.max():g}).")
    print("Out-of-fold results (R2 interval: 95 % bootstrap over participants):")
    print(result.round(4).to_string())
    for model, reference in COMPARISONS:
        d = difference(result, draws, model, reference)
        print(f"{d['comparison']}: {d['delta_R2']:+.4f}, 95 % interval [{d['low']:+.4f}, {d['high']:+.4f}]")


def run(features_path, eeg310_path, out_dir, folds=5, n_boot=2000, seed=0, budget_s=None):
    """Fit and score the models on both targets, print the report and save the four result files."""
    began = time.time()
    table, eeg310 = load(features_path, eeg310_path)
    n_people = table["participant_id"].nunique()
    if n_people < max(folds, MIN_PARTICIPANTS):
        raise ValueError(f"Only {n_people} participants for {folds} outer and {INNER_FOLDS} inner folds: too few.")
    print(f"{len(table)} trials, {n_people} participants, {folds} outer x {INNER_FOLDS} inner folds, "
          f"{eeg310.shape[1]} numbers per trial, {len(PENALTIES)} ridge penalties per block, "
          f"{len(GAMMA_SCALES)} values of s x {len(ALPHAS)} values of alpha for the kernel model, device {default_device()}")

    pred, fold_table = cross_validate(table, eeg310, folds, budget_s)
    results, comparisons = [], []
    for t in TARGET_KEYS:
        result, draws = score(pred[t], MODELS, n_boot, seed)
        report(t, result, draws, fold_table)
        results.append(result.reset_index().assign(target=t))
        comparisons.append(pd.DataFrame([difference(result, draws, m, r) for m, r in COMPARISONS]).assign(target=t))
    if n_people < 20:
        print(f"Warning: {n_people} participants only. Use this to test the pipeline, not to conclude.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(results, ignore_index=True).to_csv(out_dir / "d6e2_results.csv", index=False)
    pd.concat(comparisons, ignore_index=True).to_csv(out_dir / "d6e2_comparisons.csv", index=False)
    fold_table.to_csv(out_dir / "d6e2_folds.csv", index=False)
    keys = table[["participant_id", "start_marker", "video"]]  # the trial keys, to join with E1 and E3
    both = pd.concat([keys, *[pred[t].drop(columns="participant_id").add_suffix(f"_{t}") for t in TARGET_KEYS]], axis=1)
    both.to_csv(out_dir / "d6e2_predictions.csv", index=False)
    print(f"\nSaved in {out_dir}: d6e2_results.csv, d6e2_comparisons.csv, d6e2_folds.csv, d6e2_predictions.csv "
          f"({time.time() - began:.0f} s)")


def run_in_job(out_dir, eeg310_file, keep_eeg310=False, budget_s=None):
    """process.py, JOB = "e2_models", after d6_features.csv and d6e_eeg310.npy are written. Never raises."""
    out_dir = Path(out_dir)
    if eeg310_file is None:
        print("E2 not run: no file of 310 numbers (see the messages above). The features are kept.", flush=True)
        return
    try:
        print("\n=== Experiment E2 ===", flush=True)
        run(out_dir / "d6_features.csv", eeg310_file, out_dir, budget_s=budget_s)
        clean(out_dir, eeg310_file, keep_eeg310)
    except TimeoutError as error:  # the time guard of cross_validate: a plain message, not a failure
        print(f"{error}\nE2 stopped. The features and the 310 numbers are kept.", flush=True)
    except (Exception, SystemExit):  # SystemExit: load() stops itself if the two files do not go together
        traceback.print_exc()
        print("E2 failed. The features and the 310 numbers are kept.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--eeg310", type=Path, default=Path("out") / "d6e_eeg310.npy")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-s", type=float, default=None)
    args = parser.parse_args()
    try:
        run(args.features, args.eeg310, args.out_dir, args.folds, args.n_boot, args.seed, args.budget_s)
    except ValueError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
