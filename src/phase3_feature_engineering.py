"""
Build per-stock-day event vectors for the PSX hybrid quantum-classical study.

Inputs:
    psx_universe_final.csv          long-format pruned stocks (from phase 2b)
    kse100_benchmark_extended.csv   benchmark series (from phase 2a)

Outputs (in --out-dir):
    psx_features.parquet            engineered feature matrix (long format)
    psx_features.csv                same, csv version (slower I/O but portable)
    feature_engineering_log.txt     full terminal log
    feature_summary.txt             per-feature distribution stats + leakage check

Feature families (target ~35-45 features per stock-day):
    Returns:    log returns at 1/5/10/20/60d, squared returns, return signs
    Technical:  RSI(14), MACD line/signal/histogram, Bollinger %B,
                ATR(14), price vs SMA(20/50/200) ratios
    Volume:     volume z-score (20d/60d), turnover, dollar volume,
                on-balance volume change
    Cross:      rolling beta (20d/60d) vs KSE-100, rolling correlation (20d)
                vs KSE-100, sector peer mean return (5d/20d)
    Sector:     single-integer sector_id
    Hygiene:    is_illiquid_day flag

Label:
    y_next_dir = 1 if next-day log return > 0, else 0

CRITICAL: All features for row t use only data with date <= t. The label
attached to row t is computed from t->t+1 but is never used as a feature.
The script verifies no feature has |corr(feature, label)| > 0.95 at the end.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Sector mapping
# ---------------------------------------------------------------------------
SECTOR_MAP = {
    # Banks
    'NBP': 'BANK', 'MCB_Bank': 'BANK', 'Allied_Bank': 'BANK',
    'Meezan_Bank': 'BANK', 'Standard_Chartered': 'BANK', 'Summit_Bank': 'BANK',
    # Cement
    'Lucky_Cement': 'CEMENT', 'Kohat_Cement': 'CEMENT',
    'Cherat_Cement': 'CEMENT', 'DGKC': 'CEMENT', 'Maple_Leaf_Cement': 'CEMENT',
    # Fertilizer / chemicals
    'FFC': 'FERT', 'FFBL': 'FERT', 'Engro_Corp': 'FERT',
    # Energy / oil & gas
    'PSO': 'ENERGY', 'Shell_Pakistan': 'ENERGY',
    'Attock_Petroleum': 'ENERGY', 'SSGC': 'ENERGY',
    # Auto
    'Atlas_Honda': 'AUTO', 'Indus_Motor': 'AUTO', 'Pak_Suzuki': 'AUTO',
    'Sazgar': 'AUTO', 'Dewan_Farooque_Motors': 'AUTO',
    # Textile
    'Nishat_Mills': 'TEXTILE', 'Nishat_Chunian': 'TEXTILE',
    'Gul_Ahmed': 'TEXTILE',
    # Pharma
    'Abbott': 'PHARMA', 'GSK': 'PHARMA',
    # Consumer / food
    'Nestle': 'CONSUMER', 'Murree_Brewery': 'CONSUMER',
    'Shezan': 'CONSUMER', 'Treet': 'CONSUMER',
    'Adam_Sugar': 'CONSUMER', 'Noon_Sugar': 'CONSUMER',
    # Industrial / packaging
    'Packages': 'INDUSTRIAL', 'Pakistan_Cables': 'INDUSTRIAL',
    'Ecopack': 'INDUSTRIAL',
    # Telecom / IT
    'PTCL': 'TELECOM', 'NetSol': 'TELECOM',
    # Conglomerate / financial / insurance / aviation
    'Arif_Habib_Corp': 'FINANCIAL', 'OLP_Financial': 'FINANCIAL',
    'Reliance_Insurance': 'FINANCIAL', 'PIA': 'FINANCIAL',
}

SECTOR_ID = {s: i for i, s in enumerate(sorted(set(SECTOR_MAP.values())))}


# ---------------------------------------------------------------------------
# Logging tee
# ---------------------------------------------------------------------------
class _Tee:
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self._streams:
            s.flush()


def setup_logging(log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    return log_file


def banner(title):
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


# ---------------------------------------------------------------------------
# Indicator helpers
# ---------------------------------------------------------------------------
def rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(close, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    hist = line - sig
    return line, sig, hist


def bollinger_pct_b(close, window=20, n_std=2):
    ma = close.rolling(window, min_periods=window).mean()
    sd = close.rolling(window, min_periods=window).std()
    upper = ma + n_std * sd
    lower = ma - n_std * sd
    return (close - lower) / (upper - lower).replace(0, np.nan)


def atr(high, low, close, window=14):
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def rolling_beta(stock_ret, bench_ret, window):
    cov = stock_ret.rolling(window, min_periods=window).cov(bench_ret)
    var = bench_ret.rolling(window, min_periods=window).var()
    return cov / var.replace(0, np.nan)


# ---------------------------------------------------------------------------
# Per-ticker feature builder
# ---------------------------------------------------------------------------
def build_ticker_features(df_t, bench_aligned, sector_peer_ret_lookup):
    """Build features for one ticker. df_t is sorted ascending by Date."""
    df = df_t.sort_values("Date").reset_index(drop=True).copy()
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].astype(float)

    out = pd.DataFrame({"Date": df["Date"], "ticker": df["ticker"]})

    # --- Returns ---
    log_close = np.log(close.replace(0, np.nan))
    out["ret_1d"] = log_close.diff(1)
    out["ret_5d"] = log_close.diff(5)
    out["ret_10d"] = log_close.diff(10)
    out["ret_20d"] = log_close.diff(20)
    out["ret_60d"] = log_close.diff(60)
    out["ret_1d_sq"] = out["ret_1d"] ** 2
    out["ret_5d_sq"] = out["ret_5d"] ** 2
    out["ret_1d_sign"] = np.sign(out["ret_1d"]).fillna(0)

    # --- Technical indicators ---
    out["rsi_14"] = rsi(close, 14)
    macd_line, macd_sig, macd_hist = macd(close)
    out["macd_line"] = macd_line
    out["macd_signal"] = macd_sig
    out["macd_hist"] = macd_hist
    out["bbpct_20"] = bollinger_pct_b(close, 20)
    out["atr_14"] = atr(high, low, close, 14)

    sma20 = close.rolling(20, min_periods=20).mean()
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()
    out["price_to_sma20"] = close / sma20.replace(0, np.nan) - 1
    out["price_to_sma50"] = close / sma50.replace(0, np.nan) - 1
    out["price_to_sma200"] = close / sma200.replace(0, np.nan) - 1

    # --- Volume ---
    vol_mean20 = vol.rolling(20, min_periods=20).mean()
    vol_std20 = vol.rolling(20, min_periods=20).std()
    vol_mean60 = vol.rolling(60, min_periods=60).mean()
    vol_std60 = vol.rolling(60, min_periods=60).std()
    out["vol_z20"] = (vol - vol_mean20) / vol_std20.replace(0, np.nan)
    out["vol_z60"] = (vol - vol_mean60) / vol_std60.replace(0, np.nan)
    dollar_vol = (close * vol).replace(0, np.nan)
    out["log_dollar_vol"] = np.log(dollar_vol)
    out["log_dollar_vol_z20"] = (
        (out["log_dollar_vol"] - out["log_dollar_vol"].rolling(20, min_periods=20).mean())
        / out["log_dollar_vol"].rolling(20, min_periods=20).std().replace(0, np.nan)
    )
    obv = (np.sign(close.diff()).fillna(0) * vol).cumsum()
    out["obv_chg_5d"] = obv.diff(5)

    # --- Cross-stock: align bench to this ticker's calendar ---
    bench_ret = bench_aligned.set_index("Date").reindex(df["Date"].values)["bench_ret_1d"]
    bench_ret = bench_ret.reset_index(drop=True)

    out["beta_20d"] = rolling_beta(out["ret_1d"], bench_ret, 20)
    out["beta_60d"] = rolling_beta(out["ret_1d"], bench_ret, 60)
    out["corr_20d_kse"] = out["ret_1d"].rolling(20, min_periods=20).corr(bench_ret)
    out["bench_ret_1d"] = bench_ret
    out["bench_ret_5d"] = bench_ret.rolling(5, min_periods=5).sum()

    # --- Sector peer mean return (computed externally, aligned by date) ---
    sec_5d, sec_20d = sector_peer_ret_lookup
    out["sector_peer_ret_5d"] = out["Date"].map(sec_5d)
    out["sector_peer_ret_20d"] = out["Date"].map(sec_20d)

    # --- Sector + hygiene ---
    sector = SECTOR_MAP[df["ticker"].iloc[0]]
    out["sector_id"] = SECTOR_ID[sector]
    out["is_illiquid_day"] = df["is_illiquid_day"].astype(int).values

    # --- Label: next-day log return direction ---
    out["next_log_ret"] = log_close.diff().shift(-1)
    out["y_next_dir"] = (out["next_log_ret"] > 0).astype(int)
    # Mark last row's label as NaN (no t+1 available)
    out.loc[out.index[-1], "y_next_dir"] = np.nan

    return out


# ---------------------------------------------------------------------------
# Sector peer mean returns (computed once for all stocks sharing a sector)
# ---------------------------------------------------------------------------
def compute_sector_peer_returns(stocks_long, ticker, sector):
    """For each date, mean 5d/20d return of OTHER stocks in same sector."""
    peers = [t for t, s in SECTOR_MAP.items() if s == sector and t != ticker]
    if not peers:
        return ({}, {})
    peer_df = stocks_long[stocks_long["ticker"].isin(peers)][
        ["Date", "ticker", "Close"]
    ].copy()
    peer_df = peer_df.sort_values(["ticker", "Date"])
    peer_df["log_close"] = np.log(peer_df["Close"].replace(0, np.nan))
    peer_df["ret_5d"] = peer_df.groupby("ticker")["log_close"].diff(5)
    peer_df["ret_20d"] = peer_df.groupby("ticker")["log_close"].diff(20)
    daily_5d = peer_df.groupby("Date")["ret_5d"].mean().to_dict()
    daily_20d = peer_df.groupby("Date")["ret_20d"].mean().to_dict()
    return (daily_5d, daily_20d)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stocks", type=Path, required=True,
                        help="psx_universe_final.csv from phase 2b")
    parser.add_argument("--benchmark", type=Path, required=True,
                        help="kse100_benchmark_extended.csv")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = setup_logging(args.out_dir / "feature_engineering_log.txt")

    try:
        banner("PSX Feature Engineering -- Phase 3")
        print(f"  stocks:    {args.stocks}")
        print(f"  benchmark: {args.benchmark}")
        print(f"  out_dir:   {args.out_dir}")

        # Load
        stocks = pd.read_csv(args.stocks)
        stocks["Date"] = pd.to_datetime(stocks["Date"])
        bench = pd.read_csv(args.benchmark)
        bench["Date"] = pd.to_datetime(bench["Date"])

        print(f"\n  Stocks: {len(stocks):,} rows, "
              f"{stocks['ticker'].nunique()} tickers")
        print(f"  Bench:  {len(bench):,} rows")

        # Validate sector map covers everything
        unmapped = set(stocks["ticker"]) - set(SECTOR_MAP)
        if unmapped:
            print(f"\n[FATAL] Unmapped tickers in SECTOR_MAP: {sorted(unmapped)}")
            return 2

        # Build benchmark log returns once
        bench = bench.sort_values("Date").reset_index(drop=True)
        bench["bench_ret_1d"] = np.log(bench["Close"].astype(float)).diff()
        bench_aligned = bench[["Date", "bench_ret_1d"]]

        # Per-ticker loop
        banner("Building per-ticker features")
        all_features = []
        ticker_list = sorted(stocks["ticker"].unique())
        for i, ticker in enumerate(ticker_list, 1):
            sector = SECTOR_MAP[ticker]
            df_t = stocks[stocks["ticker"] == ticker].copy()
            sec_lookup = compute_sector_peer_returns(stocks, ticker, sector)
            feat = build_ticker_features(df_t, bench_aligned, sec_lookup)
            print(f"  [{i:>2}/{len(ticker_list)}] {ticker:24} "
                  f"rows={len(feat):>5}  sector={sector}")
            all_features.append(feat)

        feats = pd.concat(all_features, ignore_index=True)
        feats = feats.sort_values(["ticker", "Date"]).reset_index(drop=True)

        # Drop rows where ANY feature col is NaN (warmup) or label is NaN
        feature_cols = [c for c in feats.columns
                        if c not in {"Date", "ticker", "next_log_ret",
                                     "y_next_dir"}]
        feats_clean = feats.dropna(subset=feature_cols + ["y_next_dir"]).copy()
        feats_clean["y_next_dir"] = feats_clean["y_next_dir"].astype(int)

        banner("Feature dataset summary")
        print(f"  Pre-dropna:   {len(feats):,} rows")
        print(f"  Post-dropna:  {len(feats_clean):,} rows "
              f"(lost {len(feats) - len(feats_clean):,} to warmup/last-row NaN)")
        print(f"  Feature cols: {len(feature_cols)}")
        print(f"  Date range:   {feats_clean['Date'].min().date()} -> "
              f"{feats_clean['Date'].max().date()}")
        print(f"  Label balance:")
        bal = feats_clean["y_next_dir"].value_counts(normalize=True).sort_index()
        for k, v in bal.items():
            print(f"    y={k}: {100*v:.1f}%")

        # Per-ticker row counts after cleaning
        print(f"\n  Per-ticker row counts (post-dropna):")
        per_ticker = feats_clean.groupby("ticker").size().sort_values(ascending=False)
        for tk, n in per_ticker.items():
            print(f"    {tk:24} {n:>5}")

        # Leakage check
        banner("Leakage sanity check")
        leak_warnings = []
        label = feats_clean["y_next_dir"]
        for c in feature_cols:
            col = feats_clean[c]
            if col.nunique(dropna=True) < 2:
                continue
            r = col.corr(label)
            if pd.notna(r) and abs(r) > 0.95:
                leak_warnings.append((c, r))
        if leak_warnings:
            print("  [WARN] Possible label leakage:")
            for c, r in leak_warnings:
                print(f"    {c:24}  corr={r:+.3f}")
        else:
            print("  No feature has |corr| > 0.95 with label. Causal OK.")

        # Top |corr| features (informational)
        print("\n  Top 10 features by |corr| with label:")
        corrs = []
        for c in feature_cols:
            col = feats_clean[c]
            if col.nunique(dropna=True) < 2:
                continue
            r = col.corr(label)
            if pd.notna(r):
                corrs.append((c, r))
        corrs.sort(key=lambda x: abs(x[1]), reverse=True)
        for c, r in corrs[:10]:
            print(f"    {c:24}  corr={r:+.4f}")

        # Save outputs
        banner("Writing outputs")
        out_pq = args.out_dir / "psx_features.parquet"
        out_csv = args.out_dir / "psx_features.csv"
        try:
            feats_clean.to_parquet(out_pq, index=False)
            print(f"  Wrote: {out_pq}")
        except Exception as e:
            print(f"  Parquet write failed ({e}); skipping parquet.")
        feats_clean.to_csv(out_csv, index=False)
        print(f"  Wrote: {out_csv}  ({len(feats_clean):,} rows)")

        # Feature summary file
        summary_path = args.out_dir / "feature_summary.txt"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"PSX Feature Summary -- {datetime.now().isoformat(timespec='seconds')}\n")
            f.write("=" * 78 + "\n\n")
            f.write(f"Rows: {len(feats_clean):,}\n")
            f.write(f"Tickers: {feats_clean['ticker'].nunique()}\n")
            f.write(f"Feature columns: {len(feature_cols)}\n")
            f.write(f"Date range: {feats_clean['Date'].min().date()} -> "
                    f"{feats_clean['Date'].max().date()}\n\n")
            f.write("Per-feature stats (mean, std, min, max, |corr| w/ label):\n")
            f.write("-" * 78 + "\n")
            for c in feature_cols:
                col = feats_clean[c]
                if not pd.api.types.is_numeric_dtype(col):
                    continue
                r = col.corr(label) if col.nunique(dropna=True) >= 2 else float('nan')
                f.write(f"{c:24} mean={col.mean():>10.4f} std={col.std():>10.4f} "
                        f"min={col.min():>10.4f} max={col.max():>10.4f} "
                        f"corr={r:+.4f}\n")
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
