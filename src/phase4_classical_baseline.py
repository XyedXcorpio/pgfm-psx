"""
Walk-forward backtest of classical ML baselines on PSX engineered features.

This generates the epsilon_0 (classical baseline) numbers that the hybrid
quantum-classical model in Phase 6 will be compared against.

Models :
    Logistic Regression (LR)
    XGBoost (XGB)
    Random Forest (RF)

Protocol:
    - Pooled training across all 43 tickers (sector_id is a feature)
    - 252-day rolling training window
    - 20-day test step (~monthly retrain)
    - Inner CV: TimeSeriesSplit(n_splits=3) for hyperparameter selection
    - Per-step retrain with selected hyperparameters

Outputs (in --out-dir):
    classical_baseline_predictions.parquet  every out-of-sample (date, ticker,
                                            model, y_true, y_pred_proba)
    classical_baseline_predictions.csv      same, csv version
    classical_baseline_metrics.csv          AUC/Acc/F1/LogLoss per model,
                                            pooled and per-ticker
    classical_baseline_summary.txt          human-readable summary
    classical_baseline_log.txt              full run log
    classical_baseline_checkpoint.pkl       resumable state across steps

    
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
                             log_loss, precision_score, recall_score)

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("[WARN] xgboost not installed; XGB will be skipped.")


# ---------------------------------------------------------------------------
# Walk-forward + grid configs
# ---------------------------------------------------------------------------
TRAIN_WINDOW_DAYS = 252       # 1 trading year
TEST_STEP_DAYS = 20            # ~monthly retrain
INNER_CV_SPLITS = 3
MIN_TRAIN_ROWS = 5000          # require at least this many rows in pool

LR_PARAM_GRID = {
    "C": [0.01, 0.1, 1.0, 10.0, 100.0],
}
LR_FIXED_PARAMS = dict(
    solver="liblinear", penalty="l2", max_iter=2000, random_state=42,
)

XGB_PARAM_GRID = {
    "max_depth":     [3, 5, 7],
    "n_estimators":  [100, 150, 200],
    "learning_rate": [0.01, 0.05, 0.1],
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
RF_FIXED_PARAMS = dict(
    criterion="gini", min_samples_split=2,
    random_state=42, n_jobs=-1,
)


# ---------------------------------------------------------------------------
# Logging tee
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
    log_file = open(log_path, "a", encoding="utf-8")  # append for resume
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    return log_file


def banner(title):
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


# ---------------------------------------------------------------------------
# Data loading and prep
# ---------------------------------------------------------------------------
def load_features(path):
    """Load features, drop dead and label-leaking columns."""
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    drop_cols = ["is_illiquid_day", "next_log_ret"]
    for c in drop_cols:
        if c in df.columns:
            df = df.drop(columns=[c])
    return df


def feature_columns(df):
    """All columns except metadata and label."""
    return [c for c in df.columns
            if c not in {"Date", "ticker", "y_next_dir"}]


# ---------------------------------------------------------------------------
# Walk-forward window generator
# ---------------------------------------------------------------------------
def walk_forward_windows(unique_dates, train_days, test_step):
    """Yield (train_start, train_end, test_start, test_end) tuples."""
    dates = sorted(unique_dates)
    i = train_days
    while i + test_step <= len(dates):
        train_start = dates[i - train_days]
        train_end = dates[i - 1]
        test_start = dates[i]
        test_end = dates[min(i + test_step - 1, len(dates) - 1)]
        yield train_start, train_end, test_start, test_end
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
                      n_jobs=1, refit=True)  # XGB internal n_jobs=-1
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_, None, gs.best_params_


def fit_rf(X_tr, y_tr, cv):
    base = RandomForestClassifier(**RF_FIXED_PARAMS)
    gs = GridSearchCV(base, RF_PARAM_GRID, cv=cv, scoring="roc_auc",
                      n_jobs=1, refit=True)  # RF internal n_jobs=-1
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
# Checkpoint helpers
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
    parser.add_argument("--features", type=Path, required=True,
                        help="psx_features.parquet or .csv from phase 3")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", default="LR,XGB,RF",
                        help="Comma-separated subset of LR,XGB,RF")
    parser.add_argument("--restart", action="store_true",
                        help="Ignore checkpoint and start fresh")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "classical_baseline_log.txt"
    log_file = setup_logging(log_path)
    ckpt_path = args.out_dir / "classical_baseline_checkpoint.pkl"

    try:
        banner("PSX Classical Baseline -- Phase 4")
        print(f"  features: {args.features}")
        print(f"  out_dir:  {args.out_dir}")
        print(f"  models:   {args.models}")
        models = [m.strip() for m in args.models.split(",")]
        for m in models:
            if m not in MODEL_REGISTRY or MODEL_REGISTRY[m] is None:
                print(f"\n[FATAL] Model {m} not available")
                return 2

        # Load data
        df = load_features(args.features)
        feat_cols = feature_columns(df)
        print(f"\n  Rows: {len(df):,}  Tickers: {df['ticker'].nunique()}  "
              f"Features: {len(feat_cols)}")
        print(f"  Date range: {df['Date'].min().date()} -> "
              f"{df['Date'].max().date()}")

        unique_dates = sorted(df["Date"].unique())
        windows = list(walk_forward_windows(
            unique_dates, TRAIN_WINDOW_DAYS, TEST_STEP_DAYS
        ))
        print(f"  Walk-forward windows: {len(windows)}")

        # Restart logic
        if args.restart and ckpt_path.exists():
            ckpt_path.unlink()
            print("  Checkpoint cleared (--restart)")
        state = load_checkpoint(ckpt_path)
        start_step = state["completed_steps"]
        if start_step:
            print(f"  Resuming from step {start_step}/{len(windows)}")
        all_predictions = state["predictions"]

        cv = TimeSeriesSplit(n_splits=INNER_CV_SPLITS)

        banner("Walk-forward backtest")
        t0 = time.time()
        for step_i, (tr_s, tr_e, te_s, te_e) in enumerate(windows):
            if step_i < start_step:
                continue
            t_step = time.time()
            train = df[(df["Date"] >= tr_s) & (df["Date"] <= tr_e)]
            test = df[(df["Date"] >= te_s) & (df["Date"] <= te_e)]
            if len(train) < MIN_TRAIN_ROWS or len(test) == 0:
                print(f"  [{step_i+1:>3}/{len(windows)}] skip "
                      f"(train={len(train)}, test={len(test)})")
                state["completed_steps"] = step_i + 1
                save_checkpoint(ckpt_path, state)
                continue

            X_tr = train[feat_cols].values
            y_tr = train["y_next_dir"].values.astype(int)
            X_te = test[feat_cols].values
            y_te = test["y_next_dir"].values.astype(int)

            print(f"\n  [{step_i+1:>3}/{len(windows)}] "
                  f"train {tr_s.date()}->{tr_e.date()} ({len(train):,}) | "
                  f"test {te_s.date()}->{te_e.date()} ({len(test):,})")

            for m in models:
                ts = time.time()
                fit_fn = MODEL_REGISTRY[m]
                try:
                    model, scaler, best_params = fit_fn(X_tr, y_tr, cv)
                    proba = predict_proba(model, scaler, X_te)
                except Exception as e:
                    print(f"      {m}: ERROR {e}")
                    continue
                step_preds = pd.DataFrame({
                    "Date": test["Date"].values,
                    "ticker": test["ticker"].values,
                    "model": m,
                    "y_true": y_te,
                    "y_pred_proba": proba,
                    "step": step_i,
                })
                all_predictions.append(step_preds)
                try:
                    auc = roc_auc_score(y_te, proba)
                except ValueError:
                    auc = float("nan")
                print(f"      {m:4} AUC={auc:.4f} "
                      f"best={best_params}  ({time.time()-ts:.1f}s)")

            state["completed_steps"] = step_i + 1
            state["predictions"] = all_predictions
            save_checkpoint(ckpt_path, state)
            elapsed = time.time() - t0
            remaining_steps = len(windows) - (step_i + 1)
            eta = (elapsed / (step_i + 1 - start_step + 1e-9)) * remaining_steps
            print(f"      step {time.time()-t_step:.1f}s | "
                  f"total {elapsed/60:.1f}m | ETA {eta/60:.1f}m")

        banner("Aggregating predictions")
        if not all_predictions:
            print("[FATAL] no predictions generated")
            return 3
        preds = pd.concat(all_predictions, ignore_index=True)
        preds = preds.sort_values(["model", "Date", "ticker"]).reset_index(drop=True)

        # Write predictions
        try:
            preds.to_parquet(args.out_dir / "classical_baseline_predictions.parquet",
                             index=False)
            print(f"  Wrote: classical_baseline_predictions.parquet")
        except Exception as e:
            print(f"  Parquet write failed: {e}")
        preds.to_csv(args.out_dir / "classical_baseline_predictions.csv",
                     index=False)
        print(f"  Wrote: classical_baseline_predictions.csv  "
              f"({len(preds):,} rows)")

        # Compute metrics
        banner("Metrics")
        metrics_rows = []

        # Pooled per model
        for m in preds["model"].unique():
            sub = preds[preds["model"] == m]
            try:
                auc = roc_auc_score(sub["y_true"], sub["y_pred_proba"])
            except ValueError:
                auc = float("nan")
            yhat = (sub["y_pred_proba"] > 0.5).astype(int)
            acc = accuracy_score(sub["y_true"], yhat)
            f1 = f1_score(sub["y_true"], yhat, zero_division=0)
            try:
                ll = log_loss(sub["y_true"],
                              sub["y_pred_proba"].clip(1e-7, 1-1e-7))
            except ValueError:
                ll = float("nan")
            prec = precision_score(sub["y_true"], yhat, zero_division=0)
            rec = recall_score(sub["y_true"], yhat, zero_division=0)
            metrics_rows.append({
                "scope": "pooled", "ticker": "ALL", "model": m,
                "n": len(sub), "auc": auc, "accuracy": acc,
                "precision": prec, "recall": rec, "f1": f1, "log_loss": ll,
            })
            print(f"  POOLED {m:4}: AUC={auc:.4f} ACC={acc:.4f} "
                  f"F1={f1:.4f} LogLoss={ll:.4f} (n={len(sub):,})")

        # Per-ticker per model
        print("\n  Per-ticker AUC:")
        for tk in sorted(preds["ticker"].unique()):
            line = f"    {tk:24}"
            for m in preds["model"].unique():
                sub = preds[(preds["model"] == m) & (preds["ticker"] == tk)]
                if len(sub) < 50:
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
                                  sub["y_pred_proba"].clip(1e-7, 1-1e-7))
                except ValueError:
                    ll = float("nan")
                metrics_rows.append({
                    "scope": "per_ticker", "ticker": tk, "model": m,
                    "n": len(sub), "auc": auc, "accuracy": acc,
                    "precision": float("nan"), "recall": float("nan"),
                    "f1": f1, "log_loss": ll,
                })
                line += f"  {m}={auc:.3f}"
            print(line)

        metrics_df = pd.DataFrame(metrics_rows)
        metrics_df.to_csv(args.out_dir / "classical_baseline_metrics.csv",
                          index=False)
        print(f"\n  Wrote: classical_baseline_metrics.csv")

        # Summary
        summary_path = args.out_dir / "classical_baseline_summary.txt"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"PSX Classical Baseline Summary -- "
                    f"{datetime.now().isoformat(timespec='seconds')}\n")
            f.write("=" * 78 + "\n\n")
            f.write(f"Walk-forward windows: {len(windows)}\n")
            f.write(f"Train window: {TRAIN_WINDOW_DAYS} days\n")
            f.write(f"Test step:    {TEST_STEP_DAYS} days\n")
            f.write(f"Total predictions: {len(preds):,}\n\n")
            f.write("POOLED METRICS:\n")
            f.write("-" * 78 + "\n")
            pooled = metrics_df[metrics_df["scope"] == "pooled"]
            for _, row in pooled.iterrows():
                f.write(f"  {row['model']:4}  AUC={row['auc']:.4f}  "
                        f"ACC={row['accuracy']:.4f}  F1={row['f1']:.4f}  "
                        f"LogLoss={row['log_loss']:.4f}\n")
            f.write("\nPER-TICKER AUC:\n")
            f.write("-" * 78 + "\n")
            per = metrics_df[metrics_df["scope"] == "per_ticker"]
            piv = per.pivot(index="ticker", columns="model", values="auc")
            f.write(piv.to_string(float_format=lambda x: f"{x:.4f}"))
            f.write("\n")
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
