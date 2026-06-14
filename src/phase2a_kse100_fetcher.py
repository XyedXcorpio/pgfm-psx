"""
Fetch KSE-100 index data from Yahoo Finance and merge with the existing
processed benchmark file.

Yahoo's symbol for the Karachi 100 is not perfectly stable across regions, so
this script tries a list of candidate symbols, validates each by checking for
date overlap with the existing benchmark, and picks the best match.

If none of the candidates yield usable data, the script exits non-zero and
leaves your existing kse100_benchmark.csv untouched. We can then either
re-run with a different symbol (--force-symbol) or fall back to manual
download from Investing.com.

Outputs (in --out-dir):
    kse100_benchmark_extended.csv   merged benchmark (existing + Yahoo tail)
    kse100_fetcher_log.txt          full terminal log of this run
    kse100_fetch_raw.csv            raw Yahoo response for whichever symbol won


"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

CANDIDATE_SYMBOLS = ["^KSE", "KSE100.KA", "^KSE100", "KSE.KA"]
SEAM_GAP_TOLERANCE_DAYS = 7  # max allowed gap between existing end and Yahoo start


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
# Yahoo probing
# ---------------------------------------------------------------------------
def probe_symbol(symbol, start, end):
    """Return a cleaned DataFrame for a symbol or None on failure."""
    import yfinance as yf
    try:
        df = yf.download(
            symbol, start=start, end=end,
            auto_adjust=False, progress=False, threads=False,
        )
    except Exception as e:
        print(f"    error fetching {symbol}: {e}")
        return None
    if df is None or df.empty:
        print(f"    {symbol}: no data returned")
        return None

    # Newer yfinance returns MultiIndex columns even for single-ticker pulls
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df = df.rename(columns={"Date": "Date"})  # already named Date typically

    needed = {"Date", "Open", "High", "Low", "Close", "Volume"}
    missing = needed - set(df.columns)
    if missing:
        print(f"    {symbol}: response missing columns {sorted(missing)}")
        return None

    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df.dropna(subset=["Close"]).copy()
    if df.empty:
        return None

    # Drop totally null-volume rows that yfinance occasionally returns
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0)

    print(f"    {symbol}: {len(df)} rows, "
          f"{df['Date'].min().date()} -> {df['Date'].max().date()}")
    return df[["Date", "Open", "High", "Low", "Close", "Volume"]]


def pick_best_symbol(existing_end, candidates):
    """Probe each candidate and pick one that extends past existing_end."""
    best = None
    best_extension_days = -1
    fetch_start = (existing_end - pd.Timedelta(days=30)).date().isoformat()
    fetch_end = (datetime.utcnow() + pd.Timedelta(days=1)).date().isoformat()
    print(f"  Fetch window: {fetch_start} -> {fetch_end}")

    for sym in candidates:
        print(f"\n  Probing symbol: {sym}")
        df = probe_symbol(sym, fetch_start, fetch_end)
        if df is None or df.empty:
            continue
        new_tail = df[df["Date"] > existing_end]
        if new_tail.empty:
            print(f"    {sym}: no rows beyond existing end ({existing_end.date()})")
            continue
        gap_days = (new_tail["Date"].min() - existing_end).days
        ext_days = (new_tail["Date"].max() - existing_end).days
        print(f"    {sym}: extends by {ext_days} days, "
              f"seam gap = {gap_days} days")
        if gap_days > SEAM_GAP_TOLERANCE_DAYS:
            print(f"    {sym}: seam gap > {SEAM_GAP_TOLERANCE_DAYS}d, "
                  f"continuity questionable")
        if ext_days > best_extension_days:
            best = (sym, df, gap_days, ext_days)
            best_extension_days = ext_days

    return best


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--existing", type=Path, required=True,
                        help="Path to existing kse100_benchmark.csv")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Output directory")
    parser.add_argument("--force-symbol", default=None,
                        help="Skip auto-detection, use this Yahoo symbol")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = setup_logging(args.out_dir / "kse100_fetcher_log.txt")

    try:
        banner("KSE-100 Yahoo Finance Extension, Phase 2a")
        print(f"  existing benchmark: {args.existing}")
        print(f"  out dir:            {args.out_dir}")

        # Step 1: load existing
        if not args.existing.exists():
            print(f"\n[FATAL] existing benchmark file not found")
            return 2
        existing = pd.read_csv(args.existing)
        existing["Date"] = pd.to_datetime(existing["Date"])
        existing = existing.sort_values("Date").reset_index(drop=True)
        existing_end = existing["Date"].max()
        print(f"\n  Existing benchmark: {len(existing)} rows, "
              f"{existing['Date'].min().date()} -> {existing_end.date()}")

        # Step 2: probe Yahoo
        banner("Probing Yahoo Finance")
        candidates = ([args.force_symbol] if args.force_symbol
                      else CANDIDATE_SYMBOLS)
        best = pick_best_symbol(existing_end, candidates)

        if best is None:
            print("\n[FAIL] No candidate symbol returned usable data.")
            print("  Existing benchmark left untouched.")
            print("  Options: (1) try --force-symbol with a known-good ticker,")
            print("           (2) manually download from Investing.com,")
            print("           (3) proceed by truncating analysis to existing end.")
            return 3

        symbol, fetched, gap_days, ext_days = best
        banner(f"Selected symbol: {symbol}")
        print(f"  Extends benchmark by {ext_days} days "
              f"(seam gap {gap_days} days)")

        raw_path = args.out_dir / "kse100_fetch_raw.csv"
        fetched.to_csv(raw_path, index=False)
        print(f"  Raw Yahoo response saved: {raw_path}")

        # Step 3: merge
        banner("Merging with existing benchmark")
        new_tail = fetched[fetched["Date"] > existing_end].copy()

        existing_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
        if "Change" in existing.columns:
            # Existing file has a Change column from Investing.com; Yahoo doesn't.
            # Compute Change for the new tail from Close diffs to keep schema
            # consistent.
            full_close = pd.concat([
                existing[["Date", "Close"]],
                new_tail[["Date", "Close"]]
            ], ignore_index=True).sort_values("Date").reset_index(drop=True)
            full_close["Change"] = full_close["Close"].diff()
            change_map = dict(zip(full_close["Date"], full_close["Change"]))
            new_tail["Change"] = new_tail["Date"].map(change_map)
            existing_cols.insert(5, "Change")

        new_tail_aligned = new_tail.reindex(columns=existing_cols)
        merged = pd.concat([existing[existing_cols], new_tail_aligned],
                           ignore_index=True)
        merged = merged.sort_values("Date").reset_index(drop=True)

        out_path = args.out_dir / "kse100_benchmark_extended.csv"
        merged.to_csv(out_path, index=False)

        print(f"  Merged: {len(merged)} rows, "
              f"{merged['Date'].min().date()} -> {merged['Date'].max().date()}")
        print(f"  Added: {len(new_tail)} new rows from Yahoo")
        print(f"  Wrote: {out_path}")

        # Sanity check: any duplicate dates after merge?
        dupes = merged.duplicated(subset="Date").sum()
        if dupes:
            print(f"  [WARN] {dupes} duplicate dates after merge")

        banner("Done")
        return 0

    finally:
        try:
            log_file.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
