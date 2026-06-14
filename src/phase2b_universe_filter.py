"""
Apply universe pruning rules to the cleaned PSX dataset and produce the
final ready-for-features dataset.

Pruning rules:
    1. Drop stocks with > LIQUIDITY_THRESHOLD pct of zero-volume trading days.
    2. Drop stocks whose listing start date is later than LATE_LISTER_CUTOFF.
       
    3. After pruning, recompute the usable backtest window as
       (max(stock starts), min(stock ends, KSE-100 end)).
    4. Truncate every stock's series to that usable window.

Outputs (in --out-dir):
    psx_universe_final.csv          long-format pruned + truncated stocks
    excluded_stocks.txt             audit trail of what was dropped and why
    universe_filter_log.txt         full terminal log
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Pruning configuration
# ---------------------------------------------------------------------------
LIQUIDITY_THRESHOLD = 0.10  # >10% zero-volume days = WARN = drop
LATE_LISTER_CUTOFF = pd.Timestamp("2010-01-01")
# Any stock whose first row is after this is treated as a late lister.
# This catches Fauji_Foods (2016) and Systems_Ltd (2015) without affecting
# stocks that listed earlier. Adjust as needed.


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


def setup_logging(log_path: Path):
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
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stocks", type=Path, required=True,
                        help="psx_stocks_long.csv from phase 1")
    parser.add_argument("--benchmark", type=Path, required=True,
                        help="kse100_benchmark[_extended].csv")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--liquidity-threshold", type=float,
                        default=LIQUIDITY_THRESHOLD)
    parser.add_argument("--late-lister-cutoff", default=str(LATE_LISTER_CUTOFF.date()))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = setup_logging(args.out_dir / "universe_filter_log.txt")

    try:
        banner("PSX Universe Filter -- Phase 2b")
        print(f"  stocks file:    {args.stocks}")
        print(f"  benchmark file: {args.benchmark}")
        print(f"  liquidity threshold: {args.liquidity_threshold:.1%}")
        print(f"  late-lister cutoff:  {args.late_lister_cutoff}")

        late_cutoff = pd.Timestamp(args.late_lister_cutoff)

        # Load
        stocks = pd.read_csv(args.stocks)
        stocks["Date"] = pd.to_datetime(stocks["Date"])
        bench = pd.read_csv(args.benchmark)
        bench["Date"] = pd.to_datetime(bench["Date"])
        bench_end = bench["Date"].max()
        bench_start = bench["Date"].min()
        print(f"\n  Stocks input:    {len(stocks):,} rows, "
              f"{stocks['ticker'].nunique()} tickers")
        print(f"  Benchmark range: {bench_start.date()} -> {bench_end.date()}")

        # Per-ticker stats
        stats = stocks.groupby("ticker").agg(
            rows=("Date", "size"),
            start=("Date", "min"),
            end=("Date", "max"),
            pct_illiq=("is_illiquid_day", "mean"),
        ).reset_index()

        # Apply pruning rules
        banner("Applying pruning rules")
        excluded = []

        for _, row in stats.iterrows():
            reasons = []
            if row["pct_illiq"] > args.liquidity_threshold:
                reasons.append(
                    f"illiquid ({row['pct_illiq']:.1%} zero-volume days)"
                )
            if row["start"] > late_cutoff:
                reasons.append(
                    f"late lister (first listed {row['start'].date()})"
                )
            if reasons:
                excluded.append({
                    "ticker": row["ticker"],
                    "rows": int(row["rows"]),
                    "start": row["start"].date().isoformat(),
                    "end": row["end"].date().isoformat(),
                    "pct_illiq": f"{row['pct_illiq']:.1%}",
                    "reasons": "; ".join(reasons),
                })

        excluded_tickers = {e["ticker"] for e in excluded}
        kept_tickers = sorted(set(stats["ticker"]) - excluded_tickers)

        print(f"  Excluded: {len(excluded_tickers)} tickers")
        for e in excluded:
            print(f"    - {e['ticker']:24} {e['reasons']}")
        print(f"\n  Kept: {len(kept_tickers)} tickers")

        # Recompute usable window after pruning
        banner("Recomputing usable backtest window")
        kept_stats = stats[stats["ticker"].isin(kept_tickers)]
        univ_start = kept_stats["start"].max()
        univ_end = kept_stats["end"].min()
        usable_start = max(univ_start, bench_start)
        usable_end = min(univ_end, bench_end)

        print(f"  Pruned-universe intersection: "
              f"{univ_start.date()} -> {univ_end.date()}")
        print(f"  Benchmark range:              "
              f"{bench_start.date()} -> {bench_end.date()}")
        print(f"  USABLE WINDOW:                "
              f"{usable_start.date()} -> {usable_end.date()}  "
              f"({(usable_end - usable_start).days} calendar days, "
              f"~{int((usable_end - usable_start).days / 365.25 * 252)} trading days)")

        # Identify what's binding the window
        if usable_start == univ_start:
            binder_start = kept_stats.loc[
                kept_stats["start"].idxmax(), "ticker"
            ]
            print(f"  Window start bound by stock: {binder_start}")
        else:
            print(f"  Window start bound by benchmark")
        if usable_end == bench_end:
            print(f"  Window end bound by benchmark")
        else:
            binder_end = kept_stats.loc[
                kept_stats["end"].idxmin(), "ticker"
            ]
            print(f"  Window end bound by stock: {binder_end}")

        # Filter and truncate
        banner("Filtering and truncating dataset")
        final = stocks[
            stocks["ticker"].isin(kept_tickers) &
            (stocks["Date"] >= usable_start) &
            (stocks["Date"] <= usable_end)
        ].copy()
        final = final.sort_values(["ticker", "Date"]).reset_index(drop=True)

        out_path = args.out_dir / "psx_universe_final.csv"
        final.to_csv(out_path, index=False)
        print(f"  Final dataset: {len(final):,} rows across "
              f"{final['ticker'].nunique()} tickers")
        print(f"  Wrote: {out_path}")

        # Final per-ticker sanity table
        banner("Final per-ticker row counts")
        final_counts = final.groupby("ticker").size().sort_values(ascending=False)
        for tkr, n in final_counts.items():
            print(f"    {tkr:24} {n:>5} rows")

        # Save audit
        audit_path = args.out_dir / "excluded_stocks.txt"
        lines = [
            f"Universe Pruning Audit, {datetime.now().isoformat(timespec='seconds')}",
            "=" * 78,
            f"\nLiquidity threshold: {args.liquidity_threshold:.1%}",
            f"Late-lister cutoff:  {args.late_lister_cutoff}",
            f"\nExcluded {len(excluded)} tickers:\n",
        ]
        for e in excluded:
            lines.append(f"  {e['ticker']:24}  {e['reasons']}")
            lines.append(f"  {'':24}  rows={e['rows']}, "
                         f"window={e['start']} to {e['end']}")
        lines.append(f"\nKept {len(kept_tickers)} tickers.")
        lines.append(f"\nUsable backtest window after pruning:")
        lines.append(f"  {usable_start.date()} -> {usable_end.date()}")
        Path(audit_path).write_text("\n".join(lines), encoding="utf-8")
        print(f"\n  Audit saved: {audit_path}")

        banner("Done")
        return 0

    finally:
        try:
            log_file.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
