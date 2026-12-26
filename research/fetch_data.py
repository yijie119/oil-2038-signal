"""Download official Nomura 2038 historical NAV and Yahoo Finance market series into research/data (not committed)."""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).parent / "data"
NOMURA_2038_XLSX_URL = "https://nextnotes.com/lineup/detail/file/note_data2038.xlsx"

YF_SYMBOLS = {
    "2038": "2038.T",
    "2039": "2039.T",
    "1699": "1699.T",
    "1671": "1671.T",
    "BZF": "BZ=F",
    "CLF": "CL=F",
    "USDJPY": "JPY=X",
    "N225": "^N225",
}


def fetch_nomura_2038_nav(out_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Download Nomura NEXT NOTES official 2038 Excel file and parse clean daily NAV CSV."""
    out_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path = out_dir / "note_data2038.xlsx"
    req = urllib.request.Request(
        NOMURA_2038_XLSX_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; oil-2038-signal/1.0)"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                xlsx_path.write_bytes(resp.read())
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))

    df = parse_nomura_2038_excel(xlsx_path)
    df.rename_axis("Date").to_csv(out_dir / "2038_nav.csv")
    return df


def parse_nomura_2038_excel(xlsx_path: Path) -> pd.DataFrame:
    """Parse Nomura NEXT NOTES note_data2038.xlsx into a clean DatetimeIndex DataFrame."""
    raw = pd.read_excel(xlsx_path, header=None)
    # Locate the header row dynamically (the row whose first column is "日付")
    hdr_rows = raw.index[raw.iloc[:, 0].astype(str).str.strip() == "日付"].tolist()
    if not hdr_rows:
        raise RuntimeError(f"无法在 {xlsx_path} 中找到 '日付' 表头行")
    hdr = hdr_rows[0]
    body = raw.iloc[hdr + 1 :, :7].copy()
    body.columns = ["Date", "Index", "IdxRetPct", "NAV", "NAVRetPct", "Units", "AUM"]
    body["Date"] = pd.to_datetime(body["Date"], errors="coerce")
    body = body.dropna(subset=["Date"])
    for col in ["Index", "IdxRetPct", "NAV", "NAVRetPct", "Units", "AUM"]:
        body[col] = pd.to_numeric(body[col], errors="coerce")
    body = body.dropna(subset=["NAV"])
    body = body[body["NAV"] > 0]
    body["Date"] = body["Date"].dt.normalize()
    body = body.set_index("Date").sort_index()
    body = body[~body.index.duplicated(keep="last")]
    return body


def fetch_one_yf(symbol: str, start: str = "2000-01-01", end: str = "2100-01-01") -> pd.DataFrame:
    for attempt in range(3):
        try:
            df = yf.Ticker(symbol).history(start=start, end=end, interval="1d", auto_adjust=False, actions=True)
            if df is not None and not df.empty:
                break
            err: Exception | None = None
        except Exception as e:
            err = e
        if attempt == 2:
            raise RuntimeError(f"Yahoo Finance 返回空数据: {symbol}") from err
        time.sleep(4 * (attempt + 1))
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    nav = fetch_nomura_2038_nav(DATA_DIR)
    print(f"2038_nav (Nomura official): {len(nav)} rows {nav.index[0].date()} .. {nav.index[-1].date()} last={nav['NAV'].iloc[-1]:.1f}")
    for name, sym in YF_SYMBOLS.items():
        df = fetch_one_yf(sym)
        df.rename_axis("Date").to_csv(DATA_DIR / f"{name}.csv")
        c = df["Close"].dropna()
        print(f"{name:6s} ({sym:7s}): {len(df):5d} rows {c.index[0].date()} .. {c.index[-1].date()} last={c.iloc[-1]:.2f}")


if __name__ == "__main__":
    main()
