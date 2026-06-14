"""
Hybrid quantum-classical walk-forward backtest with temporal blinding.

This is the experiment whose numbers populate the Results section of the
paper: ε̃_q (hybrid) vs ε̃_0 (classical baseline) across LR, XGB, RF over
the 2009-2021 PSX dataset.

Conditions (per project decision):
    classical          30 classical features only
    quantum_long_only  48 PQFM-Long quantum features only
    hybrid_short       30 classical + 48 PQFM-Short quantum  (78 total)
    hybrid_long        30 classical + 48 PQFM-Long quantum   (78 total)

Models:
    LR (with StandardScaler), XGB, RF

Walk-forward protocol (mirrors Phase 4):
    - 252-day rolling training window
    - 20-day test step
    - Inner CV: TimeSeriesSplit(n_splits=3) for hyperparameter selection

Blinding:
    For each trained model, evaluate on multiple test windows:
        delta=0   immediate next 20 trading days
        delta=1   trading days 1..20 starting 1 day later
        delta=2   trading days 1..20 starting 2 days later
        delta=5   trading days 1..20 starting 5 days later
    Same model, different temporal gaps. Tests AUC decay vs prior-info age.

Outputs (in --out-dir):
    hybrid_predictions.parquet            every (date, ticker, condition,
                                          model, delta, y_true, y_pred_proba)
    hybrid_predictions.csv                same, csv
    hybrid_metrics.csv                    AUC/Acc/F1 per (condition, model,
                                          delta), pooled and per-ticker
    hybrid_summary.txt                    human-readable summary
    hybrid_bootstrap_ci.csv               95% block-bootstrap CIs around AUC
    hybrid_log.txt                        full run log
    hybrid_checkpoint.pkl                 resumable state


"""
import argparse
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                             log_loss)

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("[WARN] xgboost not installed; XGB will be skipped.")

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Walk-forward + grid configs
# ---------------------------------------------------------------------------
TRAIN_WINDOW_DAYS = 252
TEST_STEP_DAYS = 20
INNER_CV_SPLITS = 3
MIN_TRAIN_ROWS = 5000
BLINDING_DELTAS = [0, 1, 2, 5]
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_BLOCK_DAYS = 20

LR_PARAM_GRID = {"C": [0.01, 0.1, 1.0, 10.0, 100.0]}
LR_FIXED_PARAMS = dict(solver="liblinear", penalty="l2",
                       max_iter=2000, random_state=42)

# XGB_PARAM_GRID = {
#     "max_depth":     [3, 5, 7],
#     "n_estimators":  [100, 150, 200],
#     "learning_rate": [0.01, 0.05, 0.1], this confiq was eating too much storage and runtime
# }

XGB_PARAM_GRID = {
    "max_depth":     [5, 7],
    "n_estimators":  [150],
    "learning_rate": [0.01, 0.05],
}

XGB_FIXED_PARAMS = dict(
    subsample=0.85, colsample_bytree=0.85,
    objective="binary:logistic", eval_metric="auc",
    random_state=42, n_jobs=-1, tree_method="hist", verbosity=0,
)

RF_PARAM_GRID = {
    "n_estimators": [100, 150, 200],
    "max_depth":    [5, 10, 15],
}
RF_FIXED_PARAMS = dict(criterion="gini", min_samples_split=2,
                       random_state=42, n_jobs=-1)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
class _Tee:
    def __init__(self, *streams):
        self._streams = streams
    def write(self, data):
        for s in self._streams:
            s.write(data); s.flush()
    def flush(self):
        for s in self._streams:
            s.flush()


def setup_logging(log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "a", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    return log_file


def banner(title):
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------
def assemble_data(features_path, qmatched_path):
    """Join classical features and matched quantum features on (Date, ticker)."""
    if features_path.suffix == ".parquet":
        df_c = pd.read_parquet(features_path)
    else:
        df_c = pd.read_csv(features_path)
    if qmatched_path.suffix == ".parquet":
        df_q = pd.read_parquet(qmatched_path)
    else:
        df_q = pd.read_csv(qmatched_path)

    df_c["Date"] = pd.to_datetime(df_c["Date"])
    df_q["Date"] = pd.to_datetime(df_q["Date"])

    for c in ["is_illiquid_day", "next_log_ret"]:
        if c in df_c.columns:
            df_c = df_c.drop(columns=[c])

    # Drop the q-matched copy of y_next_dir (df_c is authoritative)
    if "y_next_dir" in df_q.columns:
        df_q = df_q.drop(columns=["y_next_dir"])

    df = df_c.merge(df_q, on=["Date", "ticker"], how="left")
    return df


def feature_groups(df):
    classical = [c for c in df.columns
                 if c not in {"Date", "ticker", "y_next_dir"}
                 and not c.startswith("q_")]
    q_short = [c for c in df.columns if c.startswith("q_short_")]
    q_long = [c for c in df.columns if c.startswith("q_long_")]
    return classical, q_short, q_long


def get_condition_features(condition, classical, q_short, q_long):
    if condition == "classical":
        return classical
    if condition == "quantum_long_only":
        return q_long
    if condition == "hybrid_short":
        return classical + q_short
    if condition == "hybrid_long":
        return classical + q_long
    raise ValueError(condition)


CONDITIONS = ["classical", "quantum_long_only", "hybrid_short", "hybrid_long"]


# ---------------------------------------------------------------------------
# Walk-forward windows with blinding
# ---------------------------------------------------------------------------
def walk_forward_windows(unique_dates, train_days, test_step, max_delta):
    """Yield (train_start, train_end, [(delta, test_start, test_end), ...])."""
    dates = sorted(unique_dates)
    i = train_days
    while i + max_delta + test_step <= len(dates):
        train_start = dates[i - train_days]
        train_end = dates[i - 1]
        delta_tests = []
        for d in BLINDING_DELTAS:
            ts = i + d
            te_idx = min(ts + test_step - 1, len(dates) - 1)
            if ts >= len(dates):
                continue
            delta_tests.append((d, dates[ts], dates[te_idx]))
        yield train_start, train_end, delta_tests
        i += test_step


# ---------------------------------------------------------------------------
# Per-model fit + predict
# ---------------------------------------------------------------------------
def fit_lr(X_tr, y_tr, cv):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    base = LogisticRegression(**LR_FIXED_PARAMS)
    gs = GridSearchCV(base, LR_PARAM_GRID, cv=cv, scoring="roc_auc",
                      n_jobs=-1, refit=True)
    gs.fit(X_tr_s, y_tr)
    return gs.best_estimator_, scaler, gs.best_params_


def fit_xgb(X_tr, y_tr, cv):
    base = XGBClassifier(**XGB_FIXED_PARAMS)
    gs = GridSearchCV(base, XGB_PARAM_GRID, cv=cv, scoring="roc_auc",
                      n_jobs=1, refit=True)
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_, None, gs.best_params_


def fit_rf(X_tr, y_tr, cv):
    base = RandomForestClassifier(**RF_FIXED_PARAMS)
    gs = GridSearchCV(base, RF_PARAM_GRID, cv=cv, scoring="roc_auc",
                      n_jobs=1, refit=True)
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_, None, gs.best_params_


def predict_proba(model, scaler, X_te):
    if scaler is not None:
        X_te = scaler.transform(X_te)
    return model.predict_proba(X_te)[:, 1]


MODEL_REGISTRY = {
    "LR": fit_lr,
    "XGB": fit_xgb if XGB_AVAILABLE else None,
    "RF": fit_rf,
}


# ---------------------------------------------------------------------------
# Bootstrap CI for AUC
# ---------------------------------------------------------------------------
def block_bootstrap_auc_ci(preds, block_days=BOOTSTRAP_BLOCK_DAYS,
                           n_resamples=BOOTSTRAP_RESAMPLES, seed=42):
    """Returns (auc_point, lo, hi) for the given prediction subset."""
    if len(preds) == 0:
        return float("nan"), float("nan"), float("nan")
    try:
        auc_point = roc_auc_score(preds["y_true"], preds["y_pred_proba"])
    except ValueError:
        return float("nan"), float("nan"), float("nan")
    # Bucket by trading-day blocks
    preds_sorted = preds.sort_values("Date").reset_index(drop=True)
    dates_unique = preds_sorted["Date"].drop_duplicates().sort_values().tolist()
    n_days = len(dates_unique)
    n_blocks = max(1, n_days // block_days)
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_resamples):
        block_starts = rng.integers(0, n_days - block_days + 1, size=n_blocks)
        sampled_dates = []
        for bs in block_starts:
            sampled_dates.extend(dates_unique[bs:bs + block_days])
        sub = preds_sorted[preds_sorted["Date"].isin(sampled_dates)]
        if sub["y_true"].nunique() < 2:
            continue
        try:
            aucs.append(roc_auc_score(sub["y_true"], sub["y_pred_proba"]))
        except ValueError:
            continue
    if not aucs:
        return auc_point, float("nan"), float("nan")
    lo = np.percentile(aucs, 2.5)
    hi = np.percentile(aucs, 97.5)
    return auc_point, lo, hi


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------
def load_checkpoint(path):
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return {"completed_steps": 0, "predictions": []}


def save_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(state, f)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--qmatched", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", default="LR,XGB,RF")
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "hybrid_log.txt"
    log_file = setup_logging(log_path)
    ckpt_path = args.out_dir / "hybrid_checkpoint.pkl"

    try:
        banner("PSX Hybrid Quantum-Classical Backtest -- Phase 6")
        print(f"  features: {args.features}")
        print(f"  qmatched: {args.qmatched}")
        print(f"  out_dir:  {args.out_dir}")
        print(f"  models:   {args.models}")
        print(f"  conditions: {args.conditions}")
        print(f"  blinding deltas: {BLINDING_DELTAS}")

        models = [m.strip() for m in args.models.split(",")]
        conditions = [c.strip() for c in args.conditions.split(",")]
        for m in models:
            if m not in MODEL_REGISTRY or MODEL_REGISTRY[m] is None:
                print(f"\n[FATAL] Model {m} not available")
                return 2
        for c in conditions:
            if c not in CONDITIONS:
                print(f"\n[FATAL] Condition {c} not recognized")
                return 2

        df = assemble_data(args.features, args.qmatched)
        classical, q_short, q_long = feature_groups(df)
        print(f"\n  Joined data: {len(df):,} rows")
        print(f"  Classical features: {len(classical)}")
        print(f"  Quantum-short features: {len(q_short)}")
        print(f"  Quantum-long features:  {len(q_long)}")
        # Quick NaN check
        for tag, cols in [("classical", classical), ("q_short", q_short),
                          ("q_long", q_long)]:
            n_nan = df[cols].isna().any(axis=1).sum()
            if n_nan:
                print(f"  [WARN] {n_nan:,} rows have NaN in {tag} cols; "
                      f"will be dropped per-condition")

        # Walk-forward windows
        unique_dates = sorted(df["Date"].unique())
        max_delta = max(BLINDING_DELTAS)
        windows = list(walk_forward_windows(
            unique_dates, TRAIN_WINDOW_DAYS, TEST_STEP_DAYS, max_delta
        ))
        print(f"  Walk-forward windows: {len(windows)}")
        # Estimate work: per step, fits = |conditions| * |models|
        fits_per_step = len(conditions) * len(models)
        print(f"  Model fits per step: {fits_per_step}")

        if args.restart and ckpt_path.exists():
            ckpt_path.unlink()
        state = load_checkpoint(ckpt_path)
        start_step = state["completed_steps"]
        if start_step:
            print(f"  Resuming from step {start_step}/{len(windows)}")
        all_predictions = state["predictions"]

        cv = TimeSeriesSplit(n_splits=INNER_CV_SPLITS)

        banner("Walk-forward backtest with blinding")
        t0 = time.time()
        for step_i, (tr_s, tr_e, delta_tests) in enumerate(windows):
            if step_i < start_step:
                continue
            t_step = time.time()

            train = df[(df["Date"] >= tr_s) & (df["Date"] <= tr_e)]
            if len(train) < MIN_TRAIN_ROWS:
                print(f"  [{step_i+1:>3}/{len(windows)}] skip "
                      f"(train={len(train)})")
                state["completed_steps"] = step_i + 1
                save_checkpoint(ckpt_path, state)
                continue

            print(f"\n  [{step_i+1:>3}/{len(windows)}] "
                  f"train {tr_s.date()}->{tr_e.date()} ({len(train):,})")

            for cond in conditions:
                feats = get_condition_features(cond, classical, q_short, q_long)
                # Drop rows with NaN in any feature for this condition
                tr_sub = train.dropna(subset=feats)
                if len(tr_sub) < MIN_TRAIN_ROWS:
                    print(f"      {cond}: skip (train_clean={len(tr_sub)})")
                    continue
                X_tr = tr_sub[feats].to_numpy(dtype=np.float64)
                y_tr = tr_sub["y_next_dir"].astype(int).to_numpy()

                for m in models:
                    ts = time.time()
                    fit_fn = MODEL_REGISTRY[m]
                    try:
                        model, scaler, best_params = fit_fn(X_tr, y_tr, cv)
                    except Exception as e:
                        print(f"      {cond:18} {m:4}: FIT ERROR {e}")
                        continue

                    line = f"      {cond:18} {m:4}"
                    for d, te_s, te_e in delta_tests:
                        test = df[(df["Date"] >= te_s) & (df["Date"] <= te_e)]
                        test_sub = test.dropna(subset=feats)
                        if len(test_sub) == 0:
                            continue
                        X_te = test_sub[feats].to_numpy(dtype=np.float64)
                        y_te = test_sub["y_next_dir"].astype(int).to_numpy()
                        try:
                            proba = predict_proba(model, scaler, X_te)
                        except Exception as e:
                            print(f"        delta={d}: PREDICT ERROR {e}")
                            continue
                        step_preds = pd.DataFrame({
                            "Date": test_sub["Date"].values,
                            "ticker": test_sub["ticker"].values,
                            "condition": cond,
                            "model": m,
                            "delta": d,
                            "y_true": y_te,
                            "y_pred_proba": proba,
                            "step": step_i,
                        })
                        all_predictions.append(step_preds)
                        try:
                            auc_d = roc_auc_score(y_te, proba)
                        except ValueError:
                            auc_d = float("nan")
                        line += f"  d{d}={auc_d:.3f}"
                    line += f"  ({time.time()-ts:.1f}s)"
                    print(line)

            state["completed_steps"] = step_i + 1
            state["predictions"] = all_predictions
            save_checkpoint(ckpt_path, state)
            elapsed = time.time() - t0
            done_now = step_i + 1 - start_step
            remaining = len(windows) - (step_i + 1)
            eta = (elapsed / max(done_now, 1)) * remaining
            print(f"      step {time.time()-t_step:.1f}s | "
                  f"total {elapsed/60:.1f}m | ETA {eta/60:.1f}m")

        banner("Aggregating predictions")
        if not all_predictions:
            print("[FATAL] no predictions generated")
            return 3
        preds = pd.concat(all_predictions, ignore_index=True)
        preds = preds.sort_values(["condition", "model", "delta",
                                   "Date", "ticker"]).reset_index(drop=True)
        try:
            preds.to_parquet(args.out_dir / "hybrid_predictions.parquet",
                             index=False)
        except Exception as e:
            print(f"  Parquet failed: {e}")
        preds.to_csv(args.out_dir / "hybrid_predictions.csv", index=False)
        print(f"  Wrote {len(preds):,} predictions")

        banner("Pooled metrics by (condition, model, delta)")
        rows = []
        bt_rows = []
        for cond in preds["condition"].unique():
            for m in preds["model"].unique():
                for d in sorted(preds["delta"].unique()):
                    sub = preds[(preds["condition"] == cond) &
                                (preds["model"] == m) &
                                (preds["delta"] == d)]
                    if len(sub) == 0:
                        continue
                    try:
                        auc = roc_auc_score(sub["y_true"], sub["y_pred_proba"])
                    except ValueError:
                        auc = float("nan")
                    yhat = (sub["y_pred_proba"] > 0.5).astype(int)
                    acc = accuracy_score(sub["y_true"], yhat)
                    f1 = f1_score(sub["y_true"], yhat, zero_division=0)
                    try:
                        ll = log_loss(sub["y_true"],
                                      sub["y_pred_proba"].clip(1e-7, 1 - 1e-7))
                    except ValueError:
                        ll = float("nan")
                    rows.append({
                        "condition": cond, "model": m, "delta": d,
                        "n": len(sub), "auc": auc,
                        "accuracy": acc, "f1": f1, "log_loss": ll,
                    })
                    print(f"  {cond:18} {m:4} d{d}: AUC={auc:.4f}  "
                          f"ACC={acc:.4f}  n={len(sub):,}")
                    # Bootstrap only for delta=0 to keep runtime sane
                    if d == 0:
                        ap, lo, hi = block_bootstrap_auc_ci(sub)
                        bt_rows.append({"condition": cond, "model": m,
                                        "delta": d, "auc": ap,
                                        "ci95_lo": lo, "ci95_hi": hi})
        metrics_df = pd.DataFrame(rows)
        metrics_df.to_csv(args.out_dir / "hybrid_metrics.csv", index=False)
        print(f"\n  Wrote: hybrid_metrics.csv")

        bt_df = pd.DataFrame(bt_rows)
        bt_df.to_csv(args.out_dir / "hybrid_bootstrap_ci.csv", index=False)
        print(f"  Wrote: hybrid_bootstrap_ci.csv")

        # Summary
        summary_path = args.out_dir / "hybrid_summary.txt"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"PSX Hybrid Quantum-Classical Backtest -- "
                    f"{datetime.now().isoformat(timespec='seconds')}\n")
            f.write("=" * 78 + "\n\n")
            f.write(f"Conditions: {conditions}\n")
            f.write(f"Models:     {models}\n")
            f.write(f"Blinding deltas: {BLINDING_DELTAS}\n")
            f.write(f"Walk-forward windows: {len(windows)}\n\n")
            f.write("AUC TABLE (rows = condition x model, cols = delta):\n")
            f.write("-" * 78 + "\n")
            piv = metrics_df.pivot_table(index=["condition", "model"],
                                         columns="delta", values="auc")
            f.write(piv.to_string(float_format=lambda x: f"{x:.4f}"))
            f.write("\n\n95% Block-Bootstrap CIs (delta=0 only):\n")
            f.write("-" * 78 + "\n")
            for _, r in bt_df.iterrows():
                f.write(f"  {r['condition']:18} {r['model']:4}  "
                        f"AUC={r['auc']:.4f}  "
                        f"95%CI=[{r['ci95_lo']:.4f}, {r['ci95_hi']:.4f}]\n")

            # Headline comparison: hybrid vs classical at delta=0
            f.write("\n\nHEADLINE: hybrid vs classical at delta=0\n")
            f.write("-" * 78 + "\n")
            classical_d0 = metrics_df[
                (metrics_df["condition"] == "classical") &
                (metrics_df["delta"] == 0)
            ]
            for _, base in classical_d0.iterrows():
                m = base["model"]
                base_auc = base["auc"]
                for cond in ["hybrid_short", "hybrid_long",
                             "quantum_long_only"]:
                    sub = metrics_df[
                        (metrics_df["condition"] == cond) &
                        (metrics_df["model"] == m) &
                        (metrics_df["delta"] == 0)
                    ]
                    if not len(sub):
                        continue
                    auc = sub.iloc[0]["auc"]
                    delta_abs = auc - base_auc
                    delta_rel = delta_abs / max(base_auc - 0.5, 1e-9) * 100
                    f.write(f"  {m:4} {cond:18} AUC={auc:.4f} "
                            f"(classical={base_auc:.4f}, "
                            f"abs_diff={delta_abs:+.4f}, "
                            f"rel_lift_over_random={delta_rel:+.1f}%)\n")
        print(f"  Wrote: {summary_path}")

        banner("Done")
        return 0

    finally:
        try:
            log_file.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
