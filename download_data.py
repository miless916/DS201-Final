#!/usr/bin/env python3
"""
download_data.py
----------------
Downloads every raw dataset used in the project
"Predicting Stock Market Drawdowns with Macroeconomic Indicators" (DS 201 final project).

Research question:
    Can macroeconomic and financial-market indicators predict whether the S&P 500
    will fall 10% or more within the next 12 months?

What this script does:
    1. Downloads the S&P 500 index (daily) from Yahoo Finance via `yfinance`.
    2. Downloads macro / financial series from FRED (no API key needed).
    3. Downloads the SEC's quarterly Insider Transactions Data Sets (Forms 3/4/5, 2006 on)
       and condenses them to monthly market-wide counts of insider buying and selling.
    4. Saves each series as its own CSV in data/raw/.
    5. Writes data/raw/manifest.csv recording the source, frequency, date range and
       download time of every file, so anyone can see exactly what was used.

What this script does NOT do:
    No cleaning, resampling, feature engineering or target construction. Those steps
    are part of the tutorial notebook, so readers can follow each one. The one exception
    is the SEC data: the raw quarterly files total several hundred MB, far too large for a
    GitHub repo, so they are reduced here to one row per month (see summarize_insider_quarter).

If a download fails (no internet, Yahoo rate limit, FRED outage), the script keeps the
copy of that file already in data/raw/, which is committed to the GitHub repo, and
prints a warning. That keeps the notebook reproducible even when a source is down.

Usage:
    python download_data.py              # download everything, from 1985 on
    python download_data.py --start 1980-01-01
    python download_data.py --skip-insider   # skip the (slow) SEC download, use cached file

The SEC requires every automated request to identify itself with a name and email.
Set SEC_USER_AGENT below (or the SEC_USER_AGENT environment variable) before running.

Requirements: pandas, yfinance (see requirements.txt)
"""

import argparse
import csv
import os
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Paths are relative to this script, so it works locally, on GitHub, and in Colab.
RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"

# Download a year before the 1986 analysis start so 12-month changes can be computed
# for the first months of the sample.
DEFAULT_START = "1985-01-01"

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

# Every FRED series used in the project.
# role = "feature" -> used as a model input
# role = "eda"     -> used only for charts/EDA (NOT a model input; see note on USREC)
FRED_SERIES = {
    "T10Y3M":   {"name": "10-year minus 3-month Treasury spread (pct. points)", "freq": "daily",   "role": "feature"},
    "BAA10Y":   {"name": "Moody's Baa corporate yield minus 10-year Treasury (pct. points)", "freq": "daily", "role": "feature"},
    "UNRATE":   {"name": "Unemployment rate (%)",                                "freq": "monthly", "role": "feature"},
    "ICSA":     {"name": "Initial jobless claims (SA)",                          "freq": "weekly",  "role": "feature"},
    "FEDFUNDS": {"name": "Effective federal funds rate (%)",                     "freq": "monthly", "role": "feature"},
    "CPIAUCSL": {"name": "CPI, all urban consumers (index, SA)",                 "freq": "monthly", "role": "feature"},
    "NFCI":     {"name": "Chicago Fed National Financial Conditions Index",      "freq": "weekly",  "role": "feature"},
    "VIXCLS":   {"name": "CBOE VIX (starts 1990; optional feature)",             "freq": "daily",   "role": "feature"},
    # USREC is decided by the NBER months or years after the fact, so using it as a
    # feature would leak future information. It is used only to shade recessions on charts.
    "USREC":    {"name": "NBER recession indicator (1 = recession)",             "freq": "monthly", "role": "eda"},
}

SP500_TICKER = "^GSPC"

# --- SEC Insider Transactions Data Sets ------------------------------------
# One zip per quarter, organized by FILING date. The SEC has hosted the files under more
# than one path, so each base URL is tried in turn.
SEC_BASE_URLS = [
    "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/",
    "https://www.sec.gov/files/datastandardsinnovation/data/insider-transactions-data-sets/",
    "https://dcm.sec.gov/files/structureddata/data/insider-transactions-data-sets/",
]
SEC_FIRST_QUARTER = (2006, 1)
# SEC fair-access policy: identify yourself (name + email). Edit this line.
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "DS201 Final Project nienstam@lafayette.edu")
SEC_ZIP_DIR = RAW_DIR / "sec_insider"          # raw zips: cached locally, NOT committed (.gitignore)


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def download_fred(series_id: str, start: str) -> pd.DataFrame:
    """Download one FRED series as a DataFrame with columns [date, <series_id>]."""
    df = pd.read_csv(FRED_URL.format(series_id=series_id), na_values=".")
    # FRED has named the date column both "DATE" and "observation_date"; use whichever is first.
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"])
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    df = df[df["date"] >= pd.Timestamp(start)].dropna().reset_index(drop=True)
    if df.empty:
        raise ValueError(f"FRED returned no data for {series_id}")
    return df


def download_sp500(start: str) -> pd.DataFrame:
    """Download daily S&P 500 index prices from Yahoo Finance."""
    import yfinance as yf  # imported here so the FRED part still runs if yfinance is missing

    hist = yf.Ticker(SP500_TICKER).history(start=start, interval="1d", auto_adjust=False)
    if hist.empty:
        raise ValueError("Yahoo Finance returned no data for ^GSPC (possibly rate-limited)")
    hist.index = pd.to_datetime(hist.index).tz_localize(None)  # drop the time zone
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in hist.columns]
    df = hist[keep].reset_index()
    df.columns = ["date"] + [c.lower() for c in keep]
    return df


def sec_quarters(first=SEC_FIRST_QUARTER):
    """All (year, quarter) pairs from `first` through the current quarter."""
    today = datetime.now(timezone.utc)
    year, q = first
    while (year, q) <= (today.year, (today.month - 1) // 3 + 1):
        yield year, q
        year, q = (year, q + 1) if q < 4 else (year + 1, 1)


def fetch_sec_zip(year: int, q: int) -> Path | None:
    """Download one quarterly zip into SEC_ZIP_DIR (skipped if already cached).
    Returns the path, or None if the quarter is not published yet."""
    name = f"{year}q{q}_form345.zip"
    path = SEC_ZIP_DIR / name
    if path.exists() and path.stat().st_size > 0:
        return path
    for base in SEC_BASE_URLS:
        req = urllib.request.Request(base + name, headers={"User-Agent": SEC_USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                path.write_bytes(resp.read())
            time.sleep(0.2)  # stay well under the SEC's 10-requests-per-second limit
            return path
        except urllib.error.HTTPError as err:
            if err.code in (403, 404):
                continue  # not at this location -> try the next one
            raise
        except urllib.error.URLError:
            continue  # host unreachable (e.g. an old SEC address that no longer exists)
    return None  # not found anywhere: usually a quarter that isn't published yet


def read_sec_table(zf: zipfile.ZipFile, table: str, columns: list[str]) -> pd.DataFrame:
    """Read one tab-delimited table (e.g. NONDERIV_TRANS) from a quarterly zip."""
    member = next(n for n in zf.namelist() if Path(n).stem.upper() == table)
    with zf.open(member) as f:
        return pd.read_csv(f, sep="\t", usecols=columns, dtype=str, quoting=csv.QUOTE_NONE,
                           encoding="utf-8", encoding_errors="replace", on_bad_lines="skip")


def summarize_insider_quarter(zip_path: Path) -> pd.DataFrame:
    """
    Reduce one quarter of Form 4 filings to monthly, market-wide counts.

    Choices (explained in the notebook):
      * Only original Form 4 filings (amendments '4/A' are dropped to avoid double counting).
      * Only open-market purchases (code P) and sales (code S) of stock. Grants, option
        exercises, gifts, etc. carry little information about insiders' views.
      * Dated by FILING date, not transaction date: that is when the market learns about
        the trade, so the feature never uses information before it was public.
      * Counted by number of distinct COMPANIES, which is robust to a few huge trades and to
        data-entry errors in share counts or prices. Dollar values are kept as a secondary measure.
    """
    with zipfile.ZipFile(zip_path) as zf:
        sub = read_sec_table(zf, "SUBMISSION", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"])
        trans = read_sec_table(zf, "NONDERIV_TRANS",
                               ["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])

    sub = sub[sub["DOCUMENT_TYPE"].str.strip() == "4"]
    trans = trans[trans["TRANS_CODE"].str.strip().isin(["P", "S"])]
    df = trans.merge(sub, on="ACCESSION_NUMBER", how="inner")
    df["date"] = pd.to_datetime(df["FILING_DATE"], format="%d-%b-%Y", errors="coerce") + pd.offsets.MonthEnd(0)
    df["value"] = pd.to_numeric(df["TRANS_SHARES"], errors="coerce") * pd.to_numeric(df["TRANS_PRICEPERSHARE"], errors="coerce")
    df["side"] = df["TRANS_CODE"].str.strip().map({"P": "buy", "S": "sell"})
    df = df.dropna(subset=["date"])

    out = df.groupby(["date", "side"]).agg(
        firms=("ISSUERCIK", "nunique"),
        transactions=("ACCESSION_NUMBER", "size"),
        value_musd=("value", lambda v: v.sum() / 1e6),
    ).unstack("side")
    out.columns = [f"{side}_{stat}" for stat, side in out.columns]
    return out.reset_index()


def download_insider_monthly() -> pd.DataFrame:
    """Download every quarterly SEC file and build one monthly table."""
    SEC_ZIP_DIR.mkdir(parents=True, exist_ok=True)
    parts, missing = [], []
    for year, q in sec_quarters():
        path = fetch_sec_zip(year, q)
        if path is None:
            missing.append(f"{year}q{q}")
            continue
        try:
            parts.append(summarize_insider_quarter(path))
            print(f"  {year}q{q} processed")
        except Exception as err:  # e.g. a corrupted download: skip it rather than lose every quarter
            print(f"  WARNING: could not read {path.name} ({err}); delete it and rerun to re-download.")
            missing.append(f"{year}q{q}")
    if not parts:
        raise ValueError("no SEC insider files could be downloaded")
    if missing:
        print(f"  Not available (yet): {', '.join(missing)}")
    monthly = (pd.concat(parts).groupby("date").sum(min_count=1).sort_index().reset_index())
    # The current quarter's file is not published until the quarter ends, so the
    # last months may be missing; the notebook only uses months that are present.
    return monthly


def save_or_fallback(label: str, fetch, path: Path) -> tuple[pd.DataFrame | None, str]:
    """
    Try to download a dataset and save it to `path`.
    If the download fails, fall back to the copy already in the repo.
    Returns (DataFrame or None, status string).
    """
    try:
        df = fetch()
        df.to_csv(path, index=False)
        return df, "downloaded"
    except Exception as err:  # network errors, rate limits, empty responses, ...
        if path.exists():
            print(f"  WARNING: {label} download failed ({err}). Using cached copy {path.name}.")
            return pd.read_csv(path, parse_dates=["date"]), "cached"
        print(f"  ERROR: {label} download failed ({err}) and no cached copy exists.")
        return None, "failed"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Download raw data for the drawdown project.")
    parser.add_argument("--start", default=DEFAULT_START, help="first date to keep (YYYY-MM-DD)")
    parser.add_argument("--skip-insider", action="store_true",
                        help="don't download SEC insider data; use the cached insider_monthly.csv")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    run_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    manifest = []

    def record(file, source, series_id, name, freq, role, df, status):
        manifest.append({
            "file": file, "source": source, "series_id": series_id, "description": name,
            "frequency": freq, "role": role, "status": status,
            "first_date": None if df is None else pd.to_datetime(df["date"]).min().date(),
            "last_date":  None if df is None else pd.to_datetime(df["date"]).max().date(),
            "rows":       0 if df is None else len(df),
            "run_time": run_time,
        })

    # 1. S&P 500 (used to build the drawdown target and market features)
    print(f"Downloading S&P 500 ({SP500_TICKER}) from Yahoo Finance...")
    path = RAW_DIR / "sp500_daily.csv"
    df, status = save_or_fallback("S&P 500", lambda: download_sp500(args.start), path)
    record(path.name, "Yahoo Finance", SP500_TICKER, "S&P 500 index, daily prices",
           "daily", "target + feature", df, status)

    # 2. FRED series
    for series_id, info in FRED_SERIES.items():
        print(f"Downloading {series_id} from FRED...")
        path = RAW_DIR / f"{series_id}.csv"
        df, status = save_or_fallback(series_id, lambda s=series_id: download_fred(s, args.start), path)
        record(path.name, "FRED", series_id, info["name"], info["freq"], info["role"], df, status)

    # 3. SEC insider trading (monthly aggregates)
    path = RAW_DIR / "insider_monthly.csv"
    if args.skip_insider and path.exists():
        df, status = pd.read_csv(path, parse_dates=["date"]), "cached"
    else:
        print("Downloading SEC Insider Transactions Data Sets (one file per quarter, may take a few minutes)...")
        df, status = save_or_fallback("SEC insider data", download_insider_monthly, path)
    record(path.name, "SEC EDGAR", "Form 4 (codes P/S)",
           "Market-wide insider open-market purchases and sales, by filing month",
           "monthly", "feature (2006 on)", df, status)

    # 4. Manifest + summary
    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(RAW_DIR / "manifest.csv", index=False)

    print("\nSummary")
    print(manifest_df[["file", "status", "first_date", "last_date", "rows"]].to_string(index=False))

    n_failed = (manifest_df["status"] == "failed").sum()
    if n_failed:
        raise SystemExit(f"\n{n_failed} dataset(s) could not be downloaded or loaded from cache.")
    print(f"\nAll files saved in {RAW_DIR}")


if __name__ == "__main__":
    main()
