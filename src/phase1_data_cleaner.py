"""
PSX Multi-Stock Data Cleaner & Merger -- Phase 1 of QML-PSX project.

Reads raw OHLCV CSVs (Investing.com / similar formats), normalizes schema,
sorts on a common trading calendar, writes a long-format merged dataset
plus an audit report.

Outputs (all in --out-dir):
    psx_stocks_long.csv     long-format merged stocks (excludes KSE-100)
    kse100_benchmark.csv    KSE-100 benchmark on its own
    data_audit_report.txt   per-stock summary + overlap window + liquidity flags
    cleaner_log.txt         full terminal output of this run
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
STOCK_PATHS = {
    # Benchmark
    'KSE_100':                 'stock-exchange-kse-100pakistan.csv',

    # Banks
    'NBP':                     'national-bank-of-pakistan-stock-exchange-2001-2022.csv',
    'Askari_Bank':             'Askari Bank Limited.csv',
    'Allied_Bank':             'allied-bank-limited-stock-exchange-2005-2022.csv',
    'MCB_Bank':                'MCB Bank Limited.csv',
    'Meezan_Bank':             'Meezan Bank Limited.csv',
    'Standard_Chartered':      'Standard Chartered Bank (Pak) Ltd.csv',
    'Summit_Bank':             'Summit Bank Limited.csv',

    # Cement
    'Lucky_Cement':            'Lucky Cement Limited.csv',
    'Kohat_Cement':            'Kohat Cement Company Limited.csv',
    'Cherat_Cement':           'Cherat Cement Company Limited.csv',
    'DGKC':                    'd.g.-khan-cement-company-limited-pakistan-stock-exchange-2001-2022.csv',
    'Maple_Leaf_Cement':       'Maple Leaf Cement Factory Limited.csv',

    # Fertilizer / chemicals
    'FFC':                     'Fauji Fertilizer Company Limited.csv',
    'FFBL':                    'Fauji Fertilizer Bin Qasim Limited.csv',
    'Engro_Corp':              'Engro Corporation Limited.csv',

    # Energy / oil & gas
    'PSO':                     'Pakistan State Oil Company Limited.csv',
    'Shell_Pakistan':          'Shell Pakistan Limited.csv',
    'Attock_Petroleum':        'attock-petroleum-limited-stock-exchange-year-2005-2022.csv',
    'SSGC':                    'Sui Southern Gas Company Limited.csv',

    # Auto
    'Atlas_Honda':             'atlas-honda-limited-stock-exchange-year-2001-2022.csv',
    'Indus_Motor':             'Indus Motor Company Limited.csv',
    'Pak_Suzuki':              'Pak Suzuki Motor Company Limited.csv',
    'Sazgar':                  'Sazgar Engineering Works Limited.csv',
    'Dewan_Farooque_Motors':   'Dewan Farooque Motors Limited.csv',

    # Textile
    'Nishat_Mills':            'Nishat Mills Limited.csv',
    'Nishat_Chunian':          'Nishat Chunian Limited.csv',
    'Gul_Ahmed':               'Gul Ahmed Textile Mills Limited.csv',
    'Sapphire_Textile':        'Sapphire Textile Mills Limited.csv',

    # Pharma / consumer / food
    'Abbott':                  'Abbott Laboratories (Pakistan) Limited.csv',
    'GSK':                     'GlaxoSmithKline Pakistan Limited.csv',
    'Gillette':                'Gillette Pakistan Limited.csv',
    'Nestle':                  'Nestle Pakistan Limited.csv',
    'Unilever_Foods':          'Unilever Pakistan Foods Limited.csv',
    'Shezan':                  'Shezan International Limited.csv',
    'Murree_Brewery':          'Murree Brewery Company Limited.csv',
    'Rafhan_Maize':            'Rafhan Maize Products Company Limited.csv',
    'Fauji_Foods':             'Fauji Foods Limited.csv',
    'Nirala_Foods':            'Nirala MSR Foods Limited.csv',
    'Noon_Sugar':              'Noon Sugar Mills Limited.csv',
    'Adam_Sugar':              'adam-sugar-mills-limited-stock-exchange-year-2002-2022.csv',
    'Shield_Corp':             'Shield Corporation Limited.csv',
    'Treet':                   'Treet Corporation Limited.csv',

    # Industrial / packaging / cables
    'Packages':                'Packages Limited.csv',
    'Pakistan_Cables':         'Pakistan Cables Limited.csv',
    'Ecopack':                 'Ecopack Limited.csv',

    # Telecom / IT
    'PTCL':                    'Pakistan Telecommunication Company Ltd.csv',
    'NetSol':                  'NetSol Technologies Limited.csv',
    'Systems_Ltd':             'Systems Limited.csv',

    # Conglomerate / financial / aviation / insurance
    'Arif_Habib_Corp':         'Arif Habib Corporation Limited.csv',
    'OLP_Financial':           'OLP Financial Services Pakistan Limited.csv',
    'Fatima_Enterprises':      'fatima-enterprises-limited-pakistan-stock-exchange-2001-2022.csv',
    'Reliance_Insurance':      'Reliance Insurance Company Limited.csv',
    'PIA':                     'Pakistan International Airlines Corp.csv',
}

KSE100_KEY = 'KSE_100'

# Date formats tried in order; first one parsing >=95% of rows wins.
DATE_FORMATS = [
    '%Y-%m-%d',
    '%m/%d/%Y',
    '%d/%m/%Y',
    '%d-%b-%y',
    '%d-%b-%Y',
    '%b %d, %Y',
]

# Investing.com sometimes ships volume as "1.5M" / "200K".
VOL_SUFFIXES = {'K': 1e3, 'M': 1e6, 'B': 1e9}

# Investing.com header variants -> canonical names.
COLUMN_ALIASES = {
    'Price': 'Close',
    'Vol.': 'Volume',
    'Vol': 'Volume',
    'Change %': 'Change_pct',
}

REQUIRED_COLS = {'Date', 'Open', 'High', 'Low', 'Close', 'Volume'}


# ---------------------------------------------------------------------------
# Tee stdout/stderr to a log file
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
    log_file = open(log_path, 'w', encoding='utf-8')
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    return log_file


def banner(title):
    bar = '=' * 78
    print(f"\n{bar}\n  {title}\n{bar}")


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def parse_dates(series):
    """DATE_FORMATS in order; >=95% success wins. Fallback to dateutil."""
    s = series.astype(str).str.strip()
    best = None
    best_rate = 0.0
    for fmt in DATE_FORMATS:
        parsed = pd.to_datetime(s, format=fmt, errors='coerce')
        rate = parsed.notna().mean()
        if rate >= 0.95:
            return parsed
        if rate > best_rate:
            best, best_rate = parsed, rate
    return pd.to_datetime(s, errors='coerce')


def to_numeric_clean(series):
    """Strip commas/quotes/currency, expand K/M/B suffixes, coerce to float."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    s = series.astype(str)
    s = s.str.replace(',', '', regex=False)
    s = s.str.replace('"', '', regex=False)
    s = s.str.replace('Rs', '', regex=False)
    s = s.str.replace('PKR', '', regex=False)
    s = s.str.strip()

    has_suffix = s.str.contains(r'[KMB]$', regex=True, na=False)
    if has_suffix.any():
        out = pd.Series(np.nan, index=s.index, dtype=float)
        for suf, mult in VOL_SUFFIXES.items():
            mask = s.str.endswith(suf, na=False)
            if mask.any():
                out.loc[mask] = pd.to_numeric(
                    s.loc[mask].str[:-1], errors='coerce'
                ) * mult
        plain = ~has_suffix
        out.loc[plain] = pd.to_numeric(s.loc[plain], errors='coerce')
        return out
    return pd.to_numeric(s, errors='coerce')


# ---------------------------------------------------------------------------
# Per-file cleaner
# ---------------------------------------------------------------------------
def clean_one(ticker, path):
    if not path.exists():
        print(f"  [SKIP] {ticker:24} file not found: {path.name}")
        return None
    try:
        df = pd.read_csv(path, encoding='utf-8-sig')
    except Exception as e:
        print(f"  [ERR ] {ticker:24} read failed: {e}")
        return None

    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=COLUMN_ALIASES)

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        print(f"  [ERR ] {ticker:24} missing required columns {sorted(missing)} "
              f"(found {list(df.columns)})")
        return None

    has_change = 'Change' in df.columns or 'Change_pct' in df.columns

    df['Date'] = parse_dates(df['Date'])
    n_bad_dates = int(df['Date'].isna().sum())
    df = df.dropna(subset=['Date']).copy()

    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        df[col] = to_numeric_clean(df[col])

    df = df.sort_values('Date')
    n_dups = int(df.duplicated(subset='Date').sum())
    df = df.drop_duplicates(subset='Date', keep='last')

    out = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']].copy()
    out.insert(1, 'ticker', ticker)
    out['is_illiquid_day'] = (out['Volume'].fillna(0) == 0)

    print(f"  [OK  ] {ticker:24} rows={len(out):>5}  "
          f"{out['Date'].min().date()} -> {out['Date'].max().date()}  "
          f"illq={int(out['is_illiquid_day'].sum()):>4}  "
          f"bad_dates={n_bad_dates:>3}  dup_dates={n_dups:>3}"
          f"{'  [+Change col]' if has_change else ''}")
    return out


# ---------------------------------------------------------------------------
# Audit report
# ---------------------------------------------------------------------------
def write_audit(combined, kse, audit_path):
    lines = []
    lines.append(f"PSX Data Audit Report {datetime.now().isoformat(timespec='seconds')}")
    lines.append('=' * 78)

    lines.append("\nPer-stock summary (excludes KSE-100):")
    lines.append(f"{'Ticker':25} {'Rows':>6} {'First':>12} {'Last':>12} "
                 f"{'%Illiq':>8} {'MeanVol':>14}")
    lines.append('-' * 78)
    for tkr, g in combined.groupby('ticker'):
        pct_illq = 100 * g['is_illiquid_day'].mean()
        active = g.loc[~g['is_illiquid_day'], 'Volume']
        mean_vol = active.mean() if len(active) else float('nan')
        mean_vol_str = f"{mean_vol:,.0f}" if pd.notna(mean_vol) else "n/a"
        lines.append(
            f"{tkr:25} {len(g):>6} {str(g['Date'].min().date()):>12} "
            f"{str(g['Date'].max().date()):>12} {pct_illq:>7.1f}% {mean_vol_str:>14}"
        )

    starts = combined.groupby('ticker')['Date'].min()
    ends = combined.groupby('ticker')['Date'].max()
    overlap_start, overlap_end = starts.max(), ends.min()
    lines.append(f"\nIntersection window across all stocks: "
                 f"{overlap_start.date()} -> {overlap_end.date()}  "
                 f"({(overlap_end - overlap_start).days} calendar days)")

    if kse is not None and len(kse):
        lines.append(f"\nKSE-100 coverage: {kse['Date'].min().date()} -> "
                     f"{kse['Date'].max().date()}  rows={len(kse)}")
        usable_start = max(overlap_start, kse['Date'].min())
        usable_end = min(overlap_end, kse['Date'].max())
        lines.append(f"Usable backtest window (stocks INTERSECT KSE-100): "
                     f"{usable_start.date()} -> {usable_end.date()}  "
                     f"({(usable_end - usable_start).days} calendar days)")
    else:
        lines.append("\nKSE-100: NOT AVAILABLE backtest will lack benchmark.")

    lines.append("\nLiquidity flags (% trading days with zero volume), >10% marked WARN:")
    illq = combined.groupby('ticker')['is_illiquid_day'].mean().sort_values(ascending=False)
    for tkr, p in illq.items():
        flag = 'WARN' if p > 0.10 else '    '
        lines.append(f"  {flag}  {tkr:25} {100*p:>5.1f}%")

    text = '\n'.join(lines)
    audit_path.write_text(text, encoding='utf-8')
    print('\n' + text)
    print(f"\n  Audit report saved: {audit_path}")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('./data/raw'),
                        help='Directory containing raw stock CSVs')
    parser.add_argument('--out-dir', type=Path, default=Path('./data/processed'),
                        help='Directory for cleaned outputs')
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / 'cleaner_log.txt'
    log_file = setup_logging(log_path)

    try:
        banner('PSX Data Cleaner -- Phase 1')
        print(f"  data_dir = {args.data_dir.resolve()}")
        print(f"  out_dir  = {args.out_dir.resolve()}")
        print(f"  stocks defined in STOCK_PATHS: {len(STOCK_PATHS)}")

        banner('Per-file ingestion')
        frames = []
        kse_frame = None
        for ticker, fname in STOCK_PATHS.items():
            df = clean_one(ticker, args.data_dir / fname)
            if df is None:
                continue
            if ticker == KSE100_KEY:
                kse_frame = df.copy()
            else:
                frames.append(df)

        if not frames:
            print("\n[FATAL] No stock files were successfully processed.")
            return 2

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values(['ticker', 'Date']).reset_index(drop=True)

        long_path = args.out_dir / 'psx_stocks_long.csv'
        combined.to_csv(long_path, index=False)
        print(f"\n  Wrote long-format stocks:   {long_path}  ({len(combined):,} rows)")

        if kse_frame is not None:
            kse_path = args.out_dir / 'kse100_benchmark.csv'
            kse_frame.to_csv(kse_path, index=False)
            print(f"  Wrote KSE-100 benchmark:    {kse_path}  ({len(kse_frame):,} rows)")

        banner('Audit')
        write_audit(combined, kse_frame, args.out_dir / 'data_audit_report.txt')

        print(f"\n  Done. Log saved: {log_path}")
        return 0
    finally:
        try:
            log_file.close()
        except Exception:
            pass


if __name__ == '__main__':
    sys.exit(main())
