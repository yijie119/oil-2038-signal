#!/usr/bin/env python3
"""Standalone daily public signal exporter for Scheme 2038 PWA (GitHub Actions & Local).

Strictly reuses the audited causal dual-engine commodity CTA logic (50% MAC(10/30) + 50% Donchian(20/10)).
Outputs ONLY public market signal data to docs/signal_latest.json (ZERO personal data).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

JST = timezone(timedelta(hours=9))
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "docs" / "signal_latest.json"
NOMURA_2038_XLSX_URL = "https://nextnotes.com/lineup/detail/file/note_data2038.xlsx"

# Dual-engine parameters (verified against research/backtest.py in tests/test_backtest.py)
MAC_FAST = 10
MAC_SLOW = 30
DONCH_ENTER = 20
DONCH_EXIT = 10
DRIFT_BAND = 0.08
NAV_PREMIUM_WARN = 0.03  # warn if |2038.T market price / official NAV - 1| >= 3%

ASSET_META = {
    "2038": {
        "yf": "2038.T",
        "raw": "2038",
        "name": "NEXT NOTES ドバイ原油先物 ダブル・ブル ETN",
        "short": "原油 2x",
        "lot": 1,
        "is_lev": True,
        "fee": "0.80%",
        "maturity": "2033-02-07",
        "index_name": "日経・JPX原油レバレッジ指数",
    },
}

PRESET_SPECS = {
    "OIL_STD": {
        "label": "方案 2038-Std · 均衡主推 (50%上限 · 双引擎日检)",
        "short": "2038-Std 均衡",
        "mode": "daily",
        "max_weight": 0.50,
    },
    "OIL_AGG": {
        "label": "方案 2038-Agg · 进攻高波 (70%上限 · 双引擎日检)",
        "short": "2038-Agg 进攻",
        "mode": "daily",
        "max_weight": 0.70,
    },
    "OIL_WEEKLY": {
        "label": "方案 2038-W · 周频极简 (50%上限 · 每周一检)",
        "short": "2038-W 周频",
        "mode": "weekly_full",
        "max_weight": 0.50,
    },
    "OIL_DUAL": {
        "label": "方案 2038-DS · 双切片对照 (50%上限 · 每月1/11日)",
        "short": "2038-DS 双切片",
        "mode": "dual_slice",
        "max_weight": 0.50,
    },
}

# Built-in JPX TSE market holidays fallback (2025-2028) including Dec 31 & Jan 1-3 closures
TSE_HOLIDAYS_FALLBACK = {
    # 2025
    "2025-01-01", "2025-01-02", "2025-01-03", "2025-01-13", "2025-02-11", "2025-02-24",
    "2025-03-20", "2025-04-29", "2025-05-03", "2025-05-04", "2025-05-05", "2025-05-06",
    "2025-07-21", "2025-08-11", "2025-09-15", "2025-09-23", "2025-10-13", "2025-11-03",
    "2025-11-24", "2025-12-31",
    # 2026
    "2026-01-01", "2026-01-02", "2026-01-03", "2026-01-12", "2026-02-11", "2026-02-23",
    "2026-03-20", "2026-04-29", "2026-05-03", "2026-05-04", "2026-05-05", "2026-05-06",
    "2026-07-20", "2026-08-11", "2026-09-21", "2026-09-22", "2026-09-23", "2026-10-12",
    "2026-11-03", "2026-11-23", "2026-12-31",
    # 2027
    "2027-01-01", "2027-01-02", "2027-01-03", "2027-01-11", "2027-02-11", "2027-02-23",
    "2027-03-22", "2027-04-29", "2027-05-03", "2027-05-04", "2027-05-05", "2027-07-19",
    "2027-08-11", "2027-09-20", "2027-09-23", "2027-10-11", "2027-11-03", "2027-11-23",
    "2027-12-31",
    # 2028
    "2028-01-01", "2028-01-02", "2028-01-03", "2028-01-10", "2028-02-11", "2028-02-23",
    "2028-03-20", "2028-04-29", "2028-05-03", "2028-05-04", "2028-05-05", "2028-07-17",
    "2028-08-11", "2028-09-18", "2028-09-22", "2028-10-09", "2028-11-03", "2028-11-23",
    "2028-12-31",
}


def is_tse_trading_day(d: date) -> bool:
    """True if `d` is an open Tokyo Stock Exchange business day."""
    if d.weekday() >= 5:
        return False
    if (d.month == 12 and d.day == 31) or (d.month == 1 and d.day in (1, 2, 3)):
        return False
    if d.isoformat() in TSE_HOLIDAYS_FALLBACK:
        return False
    try:
        import jpholiday
        if jpholiday.is_holiday(d):
            return False
    except ImportError:
        if not 2025 <= d.year <= 2028:
            raise RuntimeError(f"{d.year} 年不在内置休市表内，请先安装 jpholiday。")
    return True


def tse_days_between(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        if is_tse_trading_day(d):
            out.append(d)
        d += timedelta(days=1)
    return out


def list_month_tse_days(year: int, month: int) -> list[date]:
    d = date(year, month, 1)
    out = []
    while d.month == month:
        if is_tse_trading_day(d):
            out.append(d)
        d += timedelta(days=1)
    return out


def prev_tse_day(d: date) -> date:
    cur = d - timedelta(days=1)
    while not is_tse_trading_day(cur):
        cur -= timedelta(days=1)
    return cur


def next_tse_day(d: date) -> date:
    cur = d + timedelta(days=1)
    while not is_tse_trading_day(cur):
        cur += timedelta(days=1)
    return cur


def first_tse_day_of_week(d: date) -> date:
    """Return the first open TSE day of the ISO week containing `d` (or None if full-week holiday)."""
    monday = d - timedelta(days=d.weekday())
    for k in range(5):
        cand = monday + timedelta(days=k)
        if is_tse_trading_day(cand):
            return cand
    return next_tse_day(monday + timedelta(days=4))


def rebalance_schedule(asof_date: date, months_back: int = 1, months_fwd: int = 12) -> dict[str, list[dict]]:
    """Publish upcoming rebalance schedules for dual_slice (Day 1/11) and weekly_full (1st TSE day of week)."""
    dual_events = []
    base = asof_date.year * 12 + asof_date.month - 1
    for k in range(base - months_back, base + months_fwd + 1):
        y, m = divmod(k, 12)
        days = list_month_tse_days(y, m + 1)
        py, pm = divmod(k - 1, 12)
        prev = list_month_tse_days(py, pm + 1)
        dual_events.append({"date": days[0].isoformat(), "tranche": "A", "signal_date": prev[-1].isoformat()})
        if len(days) >= 11:
            dual_events.append({"date": days[10].isoformat(), "tranche": "B", "signal_date": days[9].isoformat()})

    weekly_events = []
    start_w = asof_date - timedelta(days=35)
    end_w = asof_date + timedelta(days=380)
    seen_weeks: set[tuple[int, int]] = set()
    for d in tse_days_between(start_w, end_w):
        wk = d.isocalendar()[:2]
        if wk not in seen_weeks:
            seen_weeks.add(wk)
            weekly_events.append({"date": d.isoformat(), "tranche": "W", "signal_date": prev_tse_day(d).isoformat()})

    return {"dual_slice": dual_events, "weekly_full": weekly_events}


def compute_next_rebal_info(asof_date: date, mode: str, schedule: dict[str, list[dict]]) -> dict:
    is_open = is_tse_trading_day(asof_date)
    wd_cn = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    if mode == "daily":
        next_dt = next_tse_day(asof_date)
        return {
            "is_tse_open_today": is_open,
            "today_weekday": wd_cn[asof_date.weekday()],
            "next_rebal_date": next_dt.isoformat(),
            "next_rebal_weekday": wd_cn[next_dt.weekday()],
            "next_rebal_label": "每日收盘后巡检（仅信号切换时下单）",
            "trading_days_until_next": 1,
        }

    evs = schedule["weekly_full"] if mode == "weekly_full" else schedule["dual_slice"]
    next_ev = next((e for e in evs if date.fromisoformat(e["date"]) > asof_date), None)
    next_dt = date.fromisoformat(next_ev["date"]) if next_ev else None
    td_until = len(tse_days_between(asof_date + timedelta(days=1), next_dt)) if next_dt else 0
    if mode == "weekly_full":
        lbl = "周度调仓（每周首个交易日）"
    else:
        lbl = "切片 A（本月/下月第1交易日）" if (next_ev and next_ev["tranche"] == "A") else "切片 B（当月第11交易日）"
    return {
        "is_tse_open_today": is_open,
        "today_weekday": wd_cn[asof_date.weekday()],
        "next_rebal_date": next_dt.isoformat() if next_dt else "",
        "next_rebal_weekday": wd_cn[next_dt.weekday()] if next_dt else "",
        "next_rebal_label": lbl,
        "trading_days_until_next": td_until,
    }


def valid_closes(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").astype(float)
    return s[s.notna() & (s > 0)]


def _fetch_one_yf(symbol: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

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


def _fetch_hourly_closes(symbol: str) -> pd.Series:
    import yfinance as yf

    df = yf.Ticker(symbol).history(period="1mo", interval="60m", auto_adjust=False)
    if df is None or df.empty:
        return pd.Series(dtype=float)
    s = df["Close"].dropna()
    idx = pd.to_datetime(s.index).tz_convert("Asia/Tokyo")
    ok = pd.Series(idx.hour, index=idx.tz_localize(None).normalize()).groupby(level=0).max() >= 15
    last = pd.Series(s.to_numpy(), index=idx.tz_localize(None).normalize()).groupby(level=0).last()
    return last[ok.reindex(last.index)]


def _fetch_nomura_nav_live() -> pd.Series:
    """Download Nomura official note_data2038.xlsx and return clean NAV Series."""
    import io

    req = urllib.request.Request(
        NOMURA_2038_XLSX_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; oil-2038-signal/1.0)"},
    )
    raw_bytes = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw_bytes = resp.read()
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))
    raw = pd.read_excel(io.BytesIO(raw_bytes), header=None)
    hdr_rows = raw.index[raw.iloc[:, 0].astype(str).str.strip() == "日付"].tolist()
    if not hdr_rows:
        raise RuntimeError("野村 Excel 中未找到 '日付' 表头行")
    hdr = hdr_rows[0]
    body = raw.iloc[hdr + 1 :, :5].copy()
    body.columns = ["Date", "Index", "IdxRet", "NAV", "NAVRet"]
    body["Date"] = pd.to_datetime(body["Date"], errors="coerce")
    body["NAV"] = pd.to_numeric(body["NAV"], errors="coerce")
    body = body.dropna(subset=["Date", "NAV"])
    body = body[body["NAV"] > 0]
    body["Date"] = body["Date"].dt.normalize()
    s = body.set_index("Date")["NAV"].sort_index()
    return s[~s.index.duplicated(keep="last")]


def repair_missing(code: str, s: pd.Series, days: pd.DatetimeIndex, fetch_hourly) -> tuple[pd.Series, list, list]:
    want = days[days >= s.index[0]]
    missing = [d for d in want if d not in s.index]
    repaired = []
    if missing and fetch_hourly is not None:
        try:
            alt = fetch_hourly(code)
        except Exception as e:
            print(f"[WARN] hourly repair failed for {code}: {e}")
            alt = pd.Series(dtype=float)
        for d in missing:
            if d not in alt.index:
                continue
            ref = s[s.index < d]
            px = float(alt.loc[d])
            if len(ref) and abs(px / float(ref.iloc[-1]) - 1.0) <= 0.45:
                s.loc[d] = px
                repaired.append(d)
        s = s.sort_index()
    return s, repaired, [d for d in missing if d not in repaired]


def _fmt_days(days) -> str:
    return "、".join(pd.Timestamp(d).strftime("%m-%d") for d in days)


def compute_donchian_states(prices: np.ndarray, enter_w: int = DONCH_ENTER, exit_w: int = DONCH_EXIT) -> np.ndarray:
    """Strictly causal Donchian channel state sequence in {0, 1}; matches research/backtest.py."""
    n = len(prices)
    st = np.zeros(n, dtype=int)
    start = max(enter_w, exit_w)
    in_pos = False
    for t in range(start, n):
        hi = float(np.max(prices[t - enter_w : t]))
        lo = float(np.min(prices[t - exit_w : t]))
        px = float(prices[t])
        if not in_pos and px > hi:
            in_pos = True
        elif in_pos and px < lo:
            in_pos = False
        st[t] = 1 if in_pos else 0
    return st


def compute_engine_snapshot(series: pd.Series, signal_idx: int, max_weight: float) -> dict:
    """Evaluate dual CTA engines (MAC 10/30 + Donchian 20/10) strictly using series.iloc[: signal_idx + 1]."""
    sub = series.iloc[: signal_idx + 1]
    arr = sub.to_numpy(dtype=float)
    n = len(arr)
    if n < max(MAC_SLOW, DONCH_ENTER + 1, 61):
        raise RuntimeError(f"信号计算历史长度不足: {n} 天")

    px = float(arr[-1])
    sma_fast = float(np.mean(arr[-MAC_FAST:]))
    sma_slow = float(np.mean(arr[-MAC_SLOW:]))
    mac_on = sma_fast > sma_slow

    donch_states = compute_donchian_states(arr, DONCH_ENTER, DONCH_EXIT)
    donch_on = bool(donch_states[-1] == 1)
    hi20 = float(np.max(arr[-DONCH_ENTER - 1 : -1]))
    lo10 = float(np.min(arr[-DONCH_EXIT - 1 : -1]))

    strength = 0.5 * (1.0 if mac_on else 0.0) + 0.5 * (1.0 if donch_on else 0.0)
    w_2038 = round(strength * max_weight, 6)
    w_cash = round(max(0.0, 1.0 - w_2038), 6)

    rets = sub.pct_change().dropna()
    rv20 = float(rets.iloc[-20:].std(ddof=1) * np.sqrt(252.0))
    rv60 = float(rets.iloc[-60:].std(ddof=1) * np.sqrt(252.0))
    r21 = float(px / arr[-22] - 1.0) if n > 21 else 0.0
    r63 = float(px / arr[-64] - 1.0) if n > 63 else 0.0
    r126 = float(px / arr[-127] - 1.0) if n > 126 else 0.0

    return {
        "signal_date": str(sub.index[-1].date()),
        "signal_price": round(px, 2),
        "weights": {"2038": w_2038},
        "cash_weight": w_cash,
        "strength": round(strength, 4),
        "engine_mac": {
            "name": f"MAC({MAC_FAST}/{MAC_SLOW})",
            "sma_fast": round(sma_fast, 2),
            "sma_slow": round(sma_slow, 2),
            "spread_pct": round(sma_fast / sma_slow - 1.0, 6),
            "on": mac_on,
        },
        "engine_donch": {
            "name": f"Donchian({DONCH_ENTER}/{DONCH_EXIT})",
            "high_enter": round(hi20, 2),
            "low_exit": round(lo10, 2),
            "dist_high_pct": round(px / hi20 - 1.0, 6),
            "dist_low_pct": round(px / lo10 - 1.0, 6),
            "on": donch_on,
        },
        "metrics": {
            "2038": {
                "r21": round(r21, 6),
                "r63": round(r63, 6),
                "r126": round(r126, 6),
                "rv20": round(rv20, 6),
                "rv60": round(rv60, 6),
            }
        },
    }


def locate_calendar_indices(closed_cal: pd.DatetimeIndex, asof: pd.Timestamp, is_open: bool) -> dict:
    cur_ym = asof.to_period("M")
    ym_series = closed_cal.to_period("M")
    in_cur = np.where(ym_series == cur_ym)[0]
    completed_cur = len(in_cur)
    today_td_num = (completed_cur + 1) if is_open else completed_cur

    before_cur = np.where(ym_series < cur_ym)[0]
    if len(before_cur) == 0:
        raise RuntimeError("找不到上月末交易日以计算双切片 A。")
    tr_a_idx = int(before_cur[-1])

    if completed_cur >= 10:
        tr_b_idx = int(in_cur[9])
        tr_b_label = f"{cur_ym} 第10交易日收盘 (本月切片B)"
    else:
        prev_ym = ym_series[tr_a_idx]
        in_prev = np.where(ym_series == prev_ym)[0]
        tr_b_idx = int(in_prev[min(9, len(in_prev) - 1)])
        tr_b_label = f"{prev_ym} 第10交易日收盘 (上月切片B)"

    # Weekly index: last closed TSE day strictly before the first open TSE day of the current week
    first_w_day = first_tse_day_of_week(asof.date())
    is_week_first_day = is_open and (asof.date() == first_w_day)
    if asof.date() >= first_w_day:
        wk_sig_date = prev_tse_day(first_w_day)
    else:
        wk_sig_date = prev_tse_day(first_tse_day_of_week(asof.date() - timedelta(days=7)))
    wk_candidates = np.where(closed_cal <= pd.Timestamp(wk_sig_date))[0]
    wk_idx = int(wk_candidates[-1]) if len(wk_candidates) else len(closed_cal) - 1

    is_a_day = is_open and (today_td_num == 1)
    is_b_day = is_open and (today_td_num == 11)
    return {
        "cur_month": str(cur_ym),
        "completed_cur_month": int(completed_cur),
        "today_td_num": int(today_td_num),
        "is_tranche_a_day": is_a_day,
        "is_tranche_b_day": is_b_day,
        "is_week_first_day": is_week_first_day,
        "tr_a_idx": tr_a_idx,
        "tr_b_idx": tr_b_idx,
        "tr_b_label": tr_b_label,
        "wk_idx": wk_idx,
        "daily_idx": len(closed_cal) - 1,
        "prev_daily_idx": max(0, len(closed_cal) - 2),
    }


def _load_offline_series(offline_dir: Path) -> tuple[pd.Series | None, pd.Series, pd.Series | None]:
    nav_s = None
    nav_csv = offline_dir / "2038_nav.csv"
    if nav_csv.exists():
        df_nav = pd.read_csv(nav_csv, parse_dates=["Date"], index_col="Date").sort_index()
        nav_s = valid_closes(df_nav["NAV"])
    df_2038 = pd.read_csv(offline_dir / "2038.csv", parse_dates=["Date"], index_col="Date").sort_index()
    mkt_s = valid_closes(df_2038["Close"])
    inv_s = None
    inv_csv = offline_dir / "2039.csv"
    if inv_csv.exists():
        df_2039 = pd.read_csv(inv_csv, parse_dates=["Date"], index_col="Date").sort_index()
        inv_s = valid_closes(df_2039["Close"])
    return nav_s, mkt_s, inv_s


def build_payload(asof_date: date, offline_dir: Path | None = None, now: datetime | None = None) -> dict:
    now_jst = now or datetime.now(JST)
    asof = pd.Timestamp(asof_date).normalize()
    start_str = (asof - timedelta(days=760)).strftime("%Y-%m-%d")
    end_str = (asof + timedelta(days=2)).strftime("%Y-%m-%d")

    warnings: list[str] = []
    notes: list[str] = []

    if offline_dir is not None:
        nav_s, mkt_s, inv_s = _load_offline_series(offline_dir)
    else:
        mkt_df = _fetch_one_yf("2038.T", start_str, end_str)
        mkt_s = valid_closes(mkt_df["Close"])
        try:
            nav_s = _fetch_nomura_nav_live()
        except Exception as e:
            nav_s = None
            warnings.append(f"野村官方 NAV 暂未拉取成功（{type(e).__name__}），改用 2038.T 收盘价计算信号。")
        try:
            inv_df = _fetch_one_yf("2039.T", start_str, end_str)
            inv_s = valid_closes(inv_df["Close"])
        except Exception:
            inv_s = None

    # Strictly truncate to < asof (zero lookahead: only completed Tokyo sessions before `asof_date`)
    mkt_closed = mkt_s[mkt_s.index < asof]
    nav_closed = nav_s[nav_s.index < asof] if nav_s is not None else pd.Series(dtype=float)

    if len(mkt_closed) == 0 and len(nav_closed) == 0:
        raise RuntimeError("没有可用的 2038 历史价格数据。")

    first_dt = min(
        [d for d in (nav_closed.index[0] if len(nav_closed) else None, mkt_closed.index[0] if len(mkt_closed) else None) if d is not None]
    )
    # Keep at least last ~450 calendar days window if very long, while preserving enough warmup (>180 days)
    min_start = max(first_dt.date(), (asof_date - timedelta(days=600)))
    closed_cal = pd.DatetimeIndex(tse_days_between(min_start, asof_date - timedelta(days=1)))
    if len(closed_cal) < 150:
        raise RuntimeError(f"有效东京交易日不足 150 天（当前 {len(closed_cal)} 天）。")
    last_closed_tokyo = closed_cal[-1]

    # Repair missing recent market bars using hourly bars (live mode only)
    fetch_hourly = None if offline_dir is not None else (lambda code: _fetch_hourly_closes("2038.T"))
    mkt_closed, repaired_mkt, missing_mkt = repair_missing("2038", mkt_closed, closed_cal[-60:], fetch_hourly)
    if repaired_mkt:
        notes.append(f"2038.T 缺少 {_fmt_days(repaired_mkt)} 的日线，已用当天最后一根小时线补上")

    # Build unified causal signal price series on `closed_cal`:
    #   - Use official Nomura NAV wherever available (matches 12.6-year backtest exactly)
    #   - For any trailing closed TSE day not yet published in Nomura Excel, extend using 2038.T daily return
    sig_missing: list[pd.Timestamp] = []
    if len(nav_closed) >= 60:
        sig_s = nav_closed.reindex(closed_cal)
        last_nav_dt = nav_closed.index.max()
        tail_days = [d for d in closed_cal if d > last_nav_dt]
        if tail_days:
            cur_val = float(nav_closed.loc[last_nav_dt])
            prev_mkt_dt = last_nav_dt if last_nav_dt in mkt_closed.index else None
            extended = []
            for d in tail_days:
                if d in mkt_closed.index and prev_mkt_dt is not None:
                    r_mkt = float(mkt_closed.loc[d] / mkt_closed.loc[prev_mkt_dt] - 1.0)
                    cur_val = cur_val * (1.0 + r_mkt)
                    sig_s.loc[d] = cur_val
                    prev_mkt_dt = d
                    extended.append(d)
                else:
                    sig_missing.append(d)
            if extended:
                notes.append(f"野村官方 NAV 截至 {last_nav_dt.date()}，{_fmt_days(extended)} 已按 2038.T 东证收盘涨幅衔接")
        # Record any internal missing days in last 60 sessions
        for d in closed_cal[-60:]:
            if pd.isna(sig_s.loc[d]) and d not in sig_missing:
                sig_missing.append(d)
        sig_s = sig_s.ffill().bfill()
        data_source = "offline_cache" if offline_dir else "nomura_nav+yahoo_live"
    else:
        sig_s = mkt_closed.reindex(closed_cal)
        sig_missing = [d for d in closed_cal[-60:] if pd.isna(sig_s.loc[d])]
        sig_s = sig_s.ffill().bfill()
        data_source = "offline_cache" if offline_dir else "yahoo_live"

    if sig_missing:
        warnings.append(f"2038 缺少 {_fmt_days(sig_missing)} 的收盘价，暂用前一日价格代替。")

    # Cross-check 2038 vs inverse 2039 on latest closed day (detect split or feed glitch)
    if inv_s is not None and len(closed_cal) >= 2:
        d1, d0 = closed_cal[-1], closed_cal[-2]
        if d1 not in sig_missing and d1 in inv_s.index and d0 in inv_s.index:
            r_bull = float(sig_s.loc[d1] / sig_s.loc[d0] - 1.0)
            r_bear = float(inv_s.loc[d1] / inv_s.loc[d0] - 1.0)
            # 2038 is +2x and 2039 is -1x of the same index => r_bull ≈ -2 * r_bear
            if abs(r_bull + 2.0 * r_bear) > 0.15:
                warnings.append(
                    f"跟踪偏离警报: 2038 最近一日涨幅 {r_bull*100:+.2f}% vs -2×2039 ({-2*r_bear*100:+.2f}%)，请先核对盘口与 iNAV！"
                )

    # Check market-price vs official Nomura NAV premium/discount on latest overlapping date
    nav_premium_pct: float | None = None
    nav_latest_val: float | None = None
    nav_latest_date: str | None = None
    if len(nav_closed):
        nav_latest_date = str(nav_closed.index[-1].date())
        nav_latest_val = round(float(nav_closed.iloc[-1]), 2)
        overlap = nav_closed.index.intersection(mkt_closed.index)
        if len(overlap):
            ov_dt = overlap[-1]
            nav_premium_pct = round(float(mkt_closed.loc[ov_dt] / nav_closed.loc[ov_dt] - 1.0), 6)
            if abs(nav_premium_pct) >= NAV_PREMIUM_WARN:
                side = "溢价" if nav_premium_pct > 0 else "折价"
                warnings.append(
                    f"ETN 折溢价警报 ({ov_dt.date()}): 2038.T 收盘相对野村官方 NAV {side} {nav_premium_pct*100:+.2f}%，"
                    "挂单前请核对实时 iNAV，严禁追高或用成行单！"
                )

    # Latest known board price for order sizing
    price_src = mkt_closed if len(mkt_closed) else sig_s
    p_now = float(price_src.iloc[-1])
    p_prev = float(price_src.iloc[-2]) if len(price_src) >= 2 else p_now
    gap_days = len(tse_days_between(price_src.index[-2].date(), price_src.index[-1].date())) if len(price_src) >= 2 else 0
    chg_1d = round(p_now / p_prev - 1.0, 6) if gap_days == 2 else None
    latest_prices = {
        "2038": {
            "price": round(p_now, 2),
            "date": str(price_src.index[-1].date()),
            "chg_1d": chg_1d,
            "official_nav": nav_latest_val,
            "official_nav_date": nav_latest_date,
            "nav_premium_pct": nav_premium_pct,
        }
    }

    schedule = rebalance_schedule(asof_date)
    is_open = is_tse_trading_day(asof_date)
    cal = locate_calendar_indices(closed_cal, asof, is_open)

    presets_out = {}
    for key, sp in PRESET_SPECS.items():
        mode, mw = sp["mode"], sp["max_weight"]
        next_info = compute_next_rebal_info(asof_date, mode, schedule)
        blockers: list[str] = []

        if mode == "daily":
            snap_now = compute_engine_snapshot(sig_s, cal["daily_idx"], mw)
            snap_prev = compute_engine_snapshot(sig_s, cal["prev_daily_idx"], mw)
            target_w = snap_now["weights"]
            prev_w = snap_prev["weights"]
            signal_changed = abs(target_w["2038"] - prev_w["2038"]) > 1e-6
            is_rebal = is_open and signal_changed
            sig_ts = pd.Timestamp(snap_now["signal_date"])
            if sig_ts in sig_missing:
                blockers.append(f"信号日 {snap_now['signal_date']} 缺少 2038 收盘价")
            tr_a, tr_b = snap_now, None
        elif mode == "weekly_full":
            snap_wk = compute_engine_snapshot(sig_s, cal["wk_idx"], mw)
            prev_wk_idx = max(0, cal["wk_idx"] - 5)
            snap_prev = compute_engine_snapshot(sig_s, prev_wk_idx, mw)
            target_w = snap_wk["weights"]
            prev_w = snap_prev["weights"]
            signal_changed = abs(target_w["2038"] - prev_w["2038"]) > 1e-6
            is_rebal = cal["is_week_first_day"]
            sig_ts = pd.Timestamp(snap_wk["signal_date"])
            if sig_ts in sig_missing:
                blockers.append(f"周度信号日 {snap_wk['signal_date']} 缺少 2038 收盘价")
            tr_a, tr_b = snap_wk, None
        else:
            tr_a = compute_engine_snapshot(sig_s, cal["tr_a_idx"], mw)
            tr_b = compute_engine_snapshot(sig_s, cal["tr_b_idx"], mw)
            w_2038 = round(0.5 * tr_a["weights"]["2038"] + 0.5 * tr_b["weights"]["2038"], 6)
            target_w = {"2038": w_2038}
            prev_w = target_w
            signal_changed = False
            is_rebal = cal["is_tranche_a_day"] or cal["is_tranche_b_day"]
            for lbl, tr in (("A", tr_a), ("B", tr_b)):
                if pd.Timestamp(tr["signal_date"]) in sig_missing:
                    blockers.append(f"切片{lbl} 的信号日 {tr['signal_date']} 缺少 2038 收盘价")

        target_cash = round(max(0.0, 1.0 - target_w["2038"]), 6)
        # Always include latest daily engine snapshot so the UI shows live trend gauges even on weekly/dual presets
        live_snap = compute_engine_snapshot(sig_s, cal["daily_idx"], mw)
        presets_out[key] = {
            "label": sp["label"],
            "short": sp["short"],
            "mode": mode,
            "max_weight": mw,
            "assets": ["2038"],
            "is_rebal_today": is_rebal,
            "signal_changed": signal_changed,
            "blockers": blockers,
            "next_rebal": next_info,
            "target_weights": target_w,
            "prev_target_weights": prev_w,
            "target_cash": target_cash,
            "tranche_a": tr_a,
            "tranche_b": tr_b,
            "live_indicators": live_snap,
        }

    wd_cn = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    return {
        "schema_version": 1,
        "generated_at_jst": now_jst.strftime("%Y-%m-%d %H:%M JST"),
        "asof_date": asof_date.isoformat(),
        "data_source": data_source,
        "last_tokyo_date": str(last_closed_tokyo.date()),
        "official_nav_date": nav_latest_date or "",
        "calendar": {
            "cur_month": cal["cur_month"],
            "today_td_num": cal["today_td_num"],
            "is_tse_open_today": is_open,
            "today_weekday": wd_cn[asof_date.weekday()],
            "is_tranche_a_day": cal["is_tranche_a_day"],
            "is_tranche_b_day": cal["is_tranche_b_day"],
            "is_week_first_day": cal["is_week_first_day"],
            "tranche_b_label": cal["tr_b_label"],
        },
        "rebal_schedule": schedule,
        "tse_closed_weekdays": [
            d.isoformat()
            for d in (asof_date + timedelta(days=i) for i in range(-40, 400))
            if d.weekday() < 5 and not is_tse_trading_day(d)
        ],
        "warnings": warnings,
        "notes": notes,
        "asset_meta": ASSET_META,
        "latest_prices": latest_prices,
        "presets": presets_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="导出方案 2038 实盘公开信号 JSON（供 GitHub Pages PWA 使用）")
    parser.add_argument("--asof", type=str, default=None, help="指定 JST 日期 YYYY-MM-DD（默认当前东京日期）")
    parser.add_argument("--offline-dir", type=str, default=None, help="离线调试：指定本地 research/data 目录")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT), help="输出 JSON 路径")
    args = parser.parse_args()

    asof_date = date.fromisoformat(args.asof) if args.asof else datetime.now(JST).date()
    offline_dir = Path(args.offline_dir) if args.offline_dir else None

    payload = build_payload(asof_date, offline_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    p_std = payload["presets"]["OIL_STD"]
    print(
        f"[OK] Exported {out_path} | asof={payload['asof_date']} | tokyo={payload['last_tokyo_date']} "
        f"| nav={payload['official_nav_date']} | src={payload['data_source']}"
    )
    print(
        f"     OIL_STD target: 2038={p_std['target_weights']['2038']*100:.1f}%, Cash={p_std['target_cash']*100:.1f}% "
        f"| changed={p_std['signal_changed']} | rebal_today={p_std['is_rebal_today']} | warnings={len(payload['warnings'])}"
    )


if __name__ == "__main__":
    main()
