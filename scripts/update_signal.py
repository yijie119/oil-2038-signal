#!/usr/bin/env python3
"""Standalone daily public signal exporter for Scheme 2038 V7 (Aligned SMA20>100 + Symmetric SMA200 Envelope + 4-Phase Harvest + Weekly Risk-Off Guard).

Strictly reuses the audited causal V7 Wave-3/Wave-5 dual-engine logic:
  - Engine A (Higher-Low Structure Wave): min(40d) > min(prior 100d) + Donchian(40/10)
  - Engine B (Macro Trend Cycle Wave)   : SMA(20) > SMA(100)         + Donchian(40/10)  [V6 aligned 100d horizon]
  - Sniper Preset (Strict Intersection) : (HL AND SMA20>100)         + Donchian(40/10)
  - V7 Symmetric SMA200 Cycle Envelope + 4-Phase Progressive Harvest (strictly <= max_weight, zero hysteresis):
      * Phase 0 (V7 Bear-Market Wave-1 Probe, Close < 1.00*SMA200): 0.70x cap, exit L10
      * Phase 1 (Prime Wave-3 Sweet Spot, 1.00..1.75*SMA200)      : 1.00x cap, exit L10
      * Phase 2 (Late Super-Cycle Altitude, Close > 1.75*SMA200)  : 0.70x cap, exit L10
      * Phase 3 (V4 Bounded Volatility-Adaptive Wave-5 Climax):
            Close > SMA60 * min(1.35, 1.0 + 0.65 * max(RV60, 0.25)) -> 0.50x cap, exit L5
      * Phase 4 (V5 Super-Climax War-Spike Harvest):
            Close > SMA60 * 1.60 -> 0.25x cap (75% locked in JPY cash), exit L5
  - V7 Weekly Risk-Off Guard Preset (OIL_WEEKLY): Monday entry/scale-up + immediate daily execution of ANY risk-off trim or L10/L5 stop
Outputs ONLY public market signal data to docs/signal_latest.json (ZERO personal data).
"""
from __future__ import annotations

import argparse
import json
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

# V7 Symmetric Cycle Envelope + 4-Phase Wave-3/Wave-5 parameters (verified bit-for-bit against research/backtest.py)
HL_RECENT = 40
HL_PRIOR = 100
GATE_FAST = 20
GATE_SLOW = 100             # V6/V7 aligned 100d macro trend horizon (center of 60d flat plateau 90..140)
DONCH_ENTER = 40
DONCH_EXIT = 10
CLIMAX_MA = 60
CLIMAX_MULT = 1.35          # Phase 3 hard upper cap during high-vol/crisis spikes
CLIMAX_RV_WINDOW = 60       # realized vol window matching CLIMAX_MA
CLIMAX_RV_Z = 0.65          # V4/V5/V7 Brownian-scaled slope (~2.3σ calm-bull detection)
CLIMAX_RV_FLOOR = 0.25      # protective vol floor preventing ultra-low-vol whipsaw
CLIMAX_EXIT = 5
CLIMAX_SCALE = 0.50
SUPER_CLIMAX_MULT = 1.60    # V5/V7 Phase 4 extreme war-spike blow-off harvest (25pp flat plateau 1.50x..1.75x)
SUPER_CLIMAX_SCALE = 0.25   # V5/V7 Phase 4 quarter-runner lock (75% profit banked into JPY cash)
CYCLE_MA = 200
CYCLE_LO = 1.00             # V7 symmetric lower envelope (Close < 1.00*SMA200 bear-market Wave-1 probe)
CYCLE_LO_SCALE = 0.70       # V7 reuses 0.70x envelope scale (zero new magic constants)
CYCLE_HI = 1.75
CYCLE_HI_SCALE = 0.70
DRIFT_BAND = 0.08
NAV_PREMIUM_WARN = 0.03     # empirically validated at 96.5th percentile across 404 live TSE days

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
        "label": "方案 2038-Std · V7 均衡主推 (50%硬顶 · 均线共振+对称包络)",
        "short": "2038-Std 均衡",
        "mode": "daily",
        "max_weight": 0.50,
        "strict_and": False,
    },
    "OIL_AGG": {
        "label": "方案 2038-Agg · V7 进攻卫星 (70%硬顶 · 均线共振+对称包络)",
        "short": "2038-Agg 进攻",
        "mode": "daily",
        "max_weight": 0.70,
        "strict_and": False,
    },
    "OIL_WEEKLY": {
        "label": "方案 2038-W · V7 周频+日度全风控 (50%硬顶 · 周一入场+日风控)",
        "short": "2038-W 周频",
        "mode": "weekly_risk_gtc",
        "max_weight": 0.50,
        "strict_and": False,
    },
    "OIL_SNIPER": {
        "label": "方案 2038-Sniper · V7 严选狙击 (60%硬顶 · 双门控交集包络)",
        "short": "2038-Sniper 狙击",
        "mode": "daily",
        "max_weight": 0.60,
        "strict_and": True,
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
    """Return the first open TSE day of the ISO week containing `d`."""
    monday = d - timedelta(days=d.weekday())
    for k in range(5):
        cand = monday + timedelta(days=k)
        if is_tse_trading_day(cand):
            return cand
    return next_tse_day(monday + timedelta(days=4))


def rebalance_schedule(asof_date: date, months_back: int = 1, months_fwd: int = 12) -> dict[str, list[dict]]:
    """Publish upcoming rebalance schedules for weekly_gtc / weekly_full (1st TSE day of week) and reference dual_slice."""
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

    return {
        "dual_slice": dual_events,
        "weekly_full": weekly_events,
        "weekly_gtc": weekly_events,
        "weekly_risk_gtc": weekly_events,
    }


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
            "next_rebal_label": "每日收盘后巡检（仅大浪信号切换时下单）",
            "trading_days_until_next": 1,
        }

    evs = schedule.get(mode, schedule["weekly_full"])
    next_ev = next((e for e in evs if date.fromisoformat(e["date"]) > asof_date), None)
    next_dt = date.fromisoformat(next_ev["date"]) if next_ev else None
    td_until = len(tse_days_between(asof_date + timedelta(days=1), next_dt)) if next_dt else 0
    return {
        "is_tse_open_today": is_open,
        "today_weekday": wd_cn[asof_date.weekday()],
        "next_rebal_date": next_dt.isoformat() if next_dt else "",
        "next_rebal_weekday": wd_cn[next_dt.weekday()] if next_dt else "",
        "next_rebal_label": "周一入场调仓 + 日度全风控锁利与 L10/L5 逆指値止损",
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
        headers={"User-Agent": "Mozilla/5.0 (compatible; oil-2038-signal/2.0)"},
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


def adaptive_climax_threshold(
    prices: np.ndarray,
    climax_mult: float = CLIMAX_MULT,
    rv_window: int = CLIMAX_RV_WINDOW,
    rv_z: float = CLIMAX_RV_Z,
    rv_floor: float = CLIMAX_RV_FLOOR,
) -> np.ndarray:
    """Strictly causal V4 Bounded Volatility-Adaptive Climax multiplier; matches research/backtest.py bit-for-bit."""
    s = pd.Series(prices, dtype=float)
    rv = (s.pct_change().rolling(rv_window).std(ddof=1) * np.sqrt(252.0)).to_numpy(dtype=float)
    return np.minimum(float(climax_mult), 1.0 + float(rv_z) * np.maximum(rv, float(rv_floor)))


def compute_wave_states(
    prices: np.ndarray,
    gate: np.ndarray,
    enter_w: int = DONCH_ENTER,
    exit_w: int = DONCH_EXIT,
    climax_ma: int = CLIMAX_MA,
    climax_mult: float = CLIMAX_MULT,
    climax_rv_window: int = CLIMAX_RV_WINDOW,
    climax_rv_z: float = CLIMAX_RV_Z,
    climax_rv_floor: float = CLIMAX_RV_FLOOR,
    climax_exit: int = CLIMAX_EXIT,
    climax_scale: float = CLIMAX_SCALE,
    super_climax_mult: float | None = SUPER_CLIMAX_MULT,
    super_climax_scale: float = SUPER_CLIMAX_SCALE,
    cycle_ma: int = CYCLE_MA,
    cycle_lo: float | None = CYCLE_LO,
    lo_scale: float = CYCLE_LO_SCALE,
    cycle_hi: float | None = CYCLE_HI,
    hi_scale: float = CYCLE_HI_SCALE,
) -> np.ndarray:
    """Strictly causal V7 Symmetric Cycle-Envelope + 4-Phase Wave-3/Wave-5 strength in [0.0, 1.0]; matches research/backtest.py bit-for-bit."""
    n = len(prices)
    st = np.zeros(n, dtype=float)
    s = pd.Series(prices, dtype=float)
    s_climax = s.rolling(climax_ma).mean().to_numpy()
    eff_clx = adaptive_climax_threshold(prices, climax_mult, climax_rv_window, climax_rv_z, climax_rv_floor)
    need_cyc = (cycle_hi is not None or cycle_lo is not None) and cycle_ma > 0
    s_cycle = s.rolling(cycle_ma).mean().to_numpy() if need_cyc else None
    start = max(enter_w, exit_w, climax_exit)
    in_pos = False
    for t in range(start, n):
        hi = float(np.max(prices[t - enter_w : t]))
        px = float(prices[t])
        if not in_pos and px > hi and bool(gate[t]):
            in_pos = True
        if in_pos:
            clx_on = bool(
                np.isfinite(s_climax[t])
                and np.isfinite(eff_clx[t])
                and s_climax[t] > 0.0
                and px > s_climax[t] * eff_clx[t]
            )
            sup_on = bool(
                super_climax_mult is not None
                and np.isfinite(s_climax[t])
                and s_climax[t] > 0.0
                and px > s_climax[t] * super_climax_mult
            )
            cyc_hi_on = bool(
                cycle_hi is not None
                and s_cycle is not None
                and np.isfinite(s_cycle[t])
                and s_cycle[t] > 0.0
                and px > s_cycle[t] * cycle_hi
            )
            cyc_lo_on = bool(
                cycle_lo is not None
                and s_cycle is not None
                and np.isfinite(s_cycle[t])
                and s_cycle[t] > 0.0
                and px < s_cycle[t] * cycle_lo
            )
            use_ext = climax_exit if (clx_on or sup_on) else exit_w
            lo = float(np.min(prices[t - use_ext : t]))
            if px < lo:
                in_pos = False
                st[t] = 0.0
                continue
            sc = 1.0
            if cyc_lo_on:
                sc = min(sc, lo_scale)
            if cyc_hi_on:
                sc = min(sc, hi_scale)
            if clx_on:
                sc = min(sc, climax_scale)
            if sup_on:
                sc = min(sc, super_climax_scale)
            st[t] = sc
    return st


def compute_engine_snapshot(
    series: pd.Series,
    signal_idx: int,
    max_weight: float,
    strict_and: bool = False,
) -> dict:
    """Evaluate V7 Symmetric Cycle-Envelope + 4-Phase Wave-3/Wave-5 engines strictly using series.iloc[: signal_idx + 1]."""
    sub = series.iloc[: signal_idx + 1]
    arr = sub.to_numpy(dtype=float)
    n = len(arr)
    min_need = max(HL_RECENT + HL_PRIOR, GATE_SLOW, CLIMAX_MA, CLIMAX_RV_WINDOW + 1, CYCLE_MA, DONCH_ENTER + 1)
    if n < min_need:
        raise RuntimeError(f"信号计算历史长度不足: {n} 天（至少需 {min_need} 天）")

    s = pd.Series(arr, dtype=float)
    r_lo_s = s.rolling(HL_RECENT).min().to_numpy()
    p_lo_s = s.shift(HL_RECENT).rolling(HL_PRIOR).min().to_numpy()
    hl_gate = np.isfinite(r_lo_s) & np.isfinite(p_lo_s) & (r_lo_s > p_lo_s)

    sma_f_s = s.rolling(GATE_FAST).mean().to_numpy()
    sma_s_s = s.rolling(GATE_SLOW).mean().to_numpy()
    ma_gate = np.isfinite(sma_f_s) & np.isfinite(sma_s_s) & (sma_f_s > sma_s_s)

    and_gate = hl_gate & ma_gate

    st_hl = compute_wave_states(arr, hl_gate)
    st_ma = compute_wave_states(arr, ma_gate)
    st_and = compute_wave_states(arr, and_gate)

    hl_val = float(st_hl[-1])
    ma_val = float(st_ma[-1])
    and_val = float(st_and[-1])
    hl_on = hl_val > 0.0
    ma_on = ma_val > 0.0
    and_on = and_val > 0.0

    if strict_and:
        strength = and_val
    else:
        strength = 0.5 * hl_val + 0.5 * ma_val

    w_2038 = round(strength * max_weight, 6)
    w_cash = round(max(0.0, 1.0 - w_2038), 6)

    px = float(arr[-1])
    min_recent = float(r_lo_s[-1])
    min_prior = float(p_lo_s[-1])
    sma_fast = float(sma_f_s[-1])
    sma_slow = float(sma_s_s[-1])
    sma60 = float(s.rolling(CLIMAX_MA).mean().iloc[-1])
    sma200 = float(s.rolling(CYCLE_MA).mean().iloc[-1])
    eff_clx_arr = adaptive_climax_threshold(arr)
    eff_clx_now = float(eff_clx_arr[-1])
    climax_ratio = px / sma60
    climax_active = climax_ratio > eff_clx_now
    super_climax_active = climax_ratio > SUPER_CLIMAX_MULT
    cycle_ratio = px / sma200
    cycle_active = cycle_ratio > CYCLE_HI
    cycle_below = cycle_ratio < CYCLE_LO

    hi40 = float(np.max(arr[-DONCH_ENTER - 1 : -1]))
    lo10 = float(np.min(arr[-DONCH_EXIT - 1 : -1]))
    lo5 = float(np.min(arr[-CLIMAX_EXIT - 1 : -1]))
    active_exit_w = CLIMAX_EXIT if (climax_active or super_climax_active) else DONCH_EXIT
    active_exit_px = lo5 if (climax_active or super_climax_active) else lo10

    gate_hl_now = bool(hl_gate[-1])
    gate_ma_now = bool(ma_gate[-1])
    gate_and_now = bool(and_gate[-1])
    active_engines = (1 if and_on else 0) if strict_and else ((1 if hl_on else 0) + (1 if ma_on else 0))

    if strength > 0.0 and super_climax_active:
        phase_code = "SUPER_CLIMAX"
        phase_scale = SUPER_CLIMAX_SCALE
        wave_stage = "🌋 阶段4 · 极端战飙四分锁利（75%锁现金 · 留25%尾仓 + 5日低点）"
    elif strength > 0.0 and climax_active:
        phase_code = "WAVE5_TRIM"
        phase_scale = CLIMAX_SCALE
        wave_stage = "🔥 阶段3 · 大5浪自适应半仓锁利（50%减仓 + 5日低点止损）"
    elif strength > 0.0 and cycle_active:
        phase_code = "CYCLE_TAPER"
        phase_scale = CYCLE_HI_SCALE
        wave_stage = "🔵 阶段2 · 周期高位降速（超1.75×SMA200 · 降为七成 + 10日低点）"
    elif strength > 0.0 and cycle_below:
        phase_code = "WAVE1_PROBE"
        phase_scale = CYCLE_LO_SCALE
        wave_stage = "🟡 阶段0 · 熊市下方试探（低于SMA200 · 自动七成仓 + 10日低点）"
    elif strength > 0.0 and ((strict_and and and_on) or (not strict_and and active_engines == 2)):
        phase_code = "WAVE3_FULL"
        phase_scale = 1.0
        wave_stage = "🚀 阶段1 · 大3浪满格主升（双引擎确认）"
    elif strength > 0.0:
        phase_code = "WAVE3_PROBE"
        phase_scale = 1.0
        wave_stage = "📈 阶段1A · 大3浪先手试探（单引擎确认）"
    elif (gate_and_now if strict_and else (gate_hl_now or gate_ma_now)):
        phase_code = "READY"
        phase_scale = 0.0
        wave_stage = "🎯 蓄势待发（门控已亮，待破40日高点）"
    else:
        phase_code = "SLEEP"
        phase_scale = 0.0
        wave_stage = "🛡️ 空仓休眠（等待周期大浪）"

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
        "phase_code": phase_code,
        "phase_scale": phase_scale,
        "wave_stage": wave_stage,
        "engine_hl": {
            "name": f"结构大浪 HL({HL_RECENT}/{HL_PRIOR})",
            "min_recent": round(min_recent, 2),
            "min_prior": round(min_prior, 2),
            "hl_gap_pct": round(min_recent / min_prior - 1.0, 6),
            "gate_on": gate_hl_now,
            "on": hl_on,
            "scale": round(hl_val, 4),
        },
        "engine_ma": {
            "name": f"周期大浪 SMA({GATE_FAST}>{GATE_SLOW})",
            "sma_fast": round(sma_fast, 2),
            "sma_slow": round(sma_slow, 2),
            "spread_pct": round(sma_fast / sma_slow - 1.0, 6),
            "gate_on": gate_ma_now,
            "on": ma_on,
            "scale": round(ma_val, 4),
        },
        "engine_sniper": {
            "name": "双门控交集 (HL∧MA)",
            "gate_on": gate_and_now,
            "on": and_on,
            "scale": round(and_val, 4),
        },
        "channel": {
            "enter_window": DONCH_ENTER,
            "exit_window": DONCH_EXIT,
            "climax_exit_window": CLIMAX_EXIT,
            "high_enter": round(hi40, 2),
            "low_exit": round(lo10, 2),
            "low_climax": round(lo5, 2),
            "active_exit_window": active_exit_w,
            "active_exit_px": round(active_exit_px, 2),
            "dist_high_pct": round(px / hi40 - 1.0, 6),
            "dist_exit_pct": round(px / active_exit_px - 1.0, 6),
        },
        "climax": {
            "sma60": round(sma60, 2),
            "ratio_to_sma60": round(climax_ratio, 4),
            "threshold": round(eff_clx_now, 4),
            "eff_threshold": round(eff_clx_now, 4),
            "cap_threshold": CLIMAX_MULT,
            "rv60": round(rv60, 4),
            "z_mult": CLIMAX_RV_Z,
            "trim_scale": CLIMAX_SCALE,
            "trigger_px": round(sma60 * eff_clx_now, 2),
            "active": climax_active,
        },
        "super_climax": {
            "threshold": SUPER_CLIMAX_MULT,
            "trim_scale": SUPER_CLIMAX_SCALE,
            "trigger_px": round(sma60 * SUPER_CLIMAX_MULT, 2),
            "active": super_climax_active,
        },
        "cycle": {
            "sma200": round(sma200, 2),
            "ratio_to_sma200": round(cycle_ratio, 4),
            "threshold": CYCLE_HI,
            "hi_scale": CYCLE_HI_SCALE,
            "trigger_px": round(sma200 * CYCLE_HI, 2),
            "active": cycle_active,
            "lo_threshold": CYCLE_LO,
            "lo_scale": CYCLE_LO_SCALE,
            "lo_trigger_px": round(sma200 * CYCLE_LO, 2),
            "below_sma200": cycle_below,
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


def build_sparkline_60d(series: pd.Series, window: int = 60) -> dict:
    """Build lightweight 60-day public price & V5 dynamic breakout/climax/super-climax channel arrays for PWA inline SVG chart."""
    s = series.astype(float)
    hi40 = s.shift(1).rolling(DONCH_ENTER).max()
    lo10 = s.shift(1).rolling(DONCH_EXIT).min()
    lo5 = s.shift(1).rolling(CLIMAX_EXIT).min()
    sma60 = s.rolling(CLIMAX_MA).mean()
    eff_clx_s = pd.Series(adaptive_climax_threshold(s.to_numpy(dtype=float)), index=s.index)
    clx_px = sma60 * eff_clx_s
    sup_px = sma60 * SUPER_CLIMAX_MULT
    tail = s.index[-window:]
    return {
        "dates": [str(d.date()) for d in tail],
        "close": [round(float(s.loc[d]), 1) for d in tail],
        "hi40": [round(float(hi40.loc[d]), 1) for d in tail],
        "lo10": [round(float(lo10.loc[d]), 1) for d in tail],
        "lo5": [round(float(lo5.loc[d]), 1) for d in tail],
        "climax_px": [round(float(clx_px.loc[d]), 1) for d in tail],
        "super_climax_px": [round(float(sup_px.loc[d]), 1) for d in tail],
    }


def locate_calendar_indices(closed_cal: pd.DatetimeIndex, asof: pd.Timestamp, is_open: bool) -> dict:
    cur_ym = asof.to_period("M")
    ym_series = closed_cal.to_period("M")
    in_cur = np.where(ym_series == cur_ym)[0]
    completed_cur = len(in_cur)
    today_td_num = (completed_cur + 1) if is_open else completed_cur

    first_w_day = first_tse_day_of_week(asof.date())
    is_week_first_day = is_open and (asof.date() == first_w_day)
    if asof.date() >= first_w_day:
        wk_sig_date = prev_tse_day(first_w_day)
    else:
        wk_sig_date = prev_tse_day(first_tse_day_of_week(asof.date() - timedelta(days=7)))
    wk_candidates = np.where(closed_cal <= pd.Timestamp(wk_sig_date))[0]
    wk_idx = int(wk_candidates[-1]) if len(wk_candidates) else len(closed_cal) - 1

    return {
        "cur_month": str(cur_ym),
        "completed_cur_month": int(completed_cur),
        "today_td_num": int(today_td_num),
        "is_week_first_day": is_week_first_day,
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
    start_str = (asof - timedelta(days=820)).strftime("%Y-%m-%d")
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
    min_start = max(first_dt.date(), (asof_date - timedelta(days=730)))
    closed_cal = pd.DatetimeIndex(tse_days_between(min_start, asof_date - timedelta(days=1)))
    if len(closed_cal) < CYCLE_MA + 5:
        raise RuntimeError(f"有效东京交易日不足 {CYCLE_MA + 5} 天（当前 {len(closed_cal)} 天）。")
    last_closed_tokyo = closed_cal[-1]

    # Repair missing recent market bars using hourly bars (live mode only)
    fetch_hourly = None if offline_dir is not None else (lambda code: _fetch_hourly_closes("2038.T"))
    mkt_closed, repaired_mkt, _missing_mkt = repair_missing("2038", mkt_closed, closed_cal[-60:], fetch_hourly)
    if repaired_mkt:
        notes.append(f"2038.T 缺少 {_fmt_days(repaired_mkt)} 的日线，已用当天最后一根小时线补上")

    # Unified causal signal price series on `closed_cal`:
    sig_missing: list[pd.Timestamp] = []
    if len(nav_closed) >= CYCLE_MA:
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
        mode, mw, strict_and = sp["mode"], sp["max_weight"], sp["strict_and"]
        next_info = compute_next_rebal_info(asof_date, mode, schedule)
        blockers: list[str] = []
        emergency_stop = False
        risk_trim = False
        live_snap = compute_engine_snapshot(sig_s, cal["daily_idx"], mw, strict_and=strict_and)

        if mode == "daily":
            snap_now = live_snap
            snap_prev = compute_engine_snapshot(sig_s, cal["prev_daily_idx"], mw, strict_and=strict_and)
            target_w = snap_now["weights"]
            prev_w = snap_prev["weights"]
            signal_changed = abs(target_w["2038"] - prev_w["2038"]) > 1e-6
            is_rebal = is_open and signal_changed
            sig_ts = pd.Timestamp(snap_now["signal_date"])
            if sig_ts in sig_missing:
                blockers.append(f"信号日 {snap_now['signal_date']} 缺少 2038 收盘价")
            tr_a, tr_b = snap_now, None
        else:
            # weekly_risk_gtc (V7): Monday entry/scale-up + immediate daily execution of ANY risk-off trim or L10/L5 stop
            snap_wk = compute_engine_snapshot(sig_s, cal["wk_idx"], mw, strict_and=strict_and)
            prev_wk_idx = max(CYCLE_MA, cal["wk_idx"] - 5)
            snap_prev = compute_engine_snapshot(sig_s, prev_wk_idx, mw, strict_and=strict_and)
            target_w = dict(snap_wk["weights"])
            prev_w = dict(snap_prev["weights"])
            is_rebal = cal["is_week_first_day"]
            if mode in ("weekly_gtc", "weekly_risk_gtc") and (not cal["is_week_first_day"]) and target_w["2038"] > 1e-9:
                cur_wk_w = float(target_w["2038"])
                for chk_i in range(cal["wk_idx"] + 1, cal["daily_idx"]):
                    chk_w = float(compute_engine_snapshot(sig_s, chk_i, mw, strict_and=strict_and)["weights"]["2038"])
                    if mode == "weekly_risk_gtc":
                        cur_wk_w = min(cur_wk_w, chk_w)
                    elif chk_w <= 1e-9:
                        cur_wk_w = 0.0
                        break
                live_w = float(live_snap["weights"]["2038"])
                if cur_wk_w <= 1e-9:
                    target_w = {"2038": 0.0}
                    prev_w = {"2038": 0.0}
                elif live_w <= 1e-9:
                    prev_w = {"2038": round(cur_wk_w, 6)}
                    target_w = {"2038": 0.0}
                    emergency_stop = True
                    is_rebal = is_open
                elif mode == "weekly_risk_gtc" and live_w < cur_wk_w - 1e-6:
                    prev_w = {"2038": round(cur_wk_w, 6)}
                    target_w = {"2038": round(live_w, 6)}
                    risk_trim = True
                    is_rebal = is_open
                else:
                    target_w = {"2038": round(cur_wk_w, 6)}
                    prev_w = {"2038": round(cur_wk_w, 6)}
            signal_changed = abs(target_w["2038"] - prev_w["2038"]) > 1e-6
            sig_ts = pd.Timestamp(live_snap["signal_date"] if (emergency_stop or risk_trim) else snap_wk["signal_date"])
            if sig_ts in sig_missing:
                blockers.append(f"周度信号日 {sig_ts.date()} 缺少 2038 收盘价")
            tr_a, tr_b = snap_wk, None

        target_cash = round(max(0.0, 1.0 - target_w["2038"]), 6)
        presets_out[key] = {
            "label": sp["label"],
            "short": sp["short"],
            "mode": mode,
            "max_weight": mw,
            "strict_and": strict_and,
            "assets": ["2038"],
            "is_rebal_today": is_rebal,
            "emergency_stop": emergency_stop,
            "risk_trim": risk_trim,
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
        "schema_version": 7,
        "strategy_version": "V7_CYCLE_ENV_4PH",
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
            "is_week_first_day": cal["is_week_first_day"],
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
        "sparkline_60d": build_sparkline_60d(sig_s, window=60),
        "presets": presets_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="导出方案 2038 V7（均线共振+对称包络+周频全风控）实盘公开信号 JSON")
    parser.add_argument("--asof", type=str, default=None, help="指定 JST 日期 YYYY-MM-DD（默认当前东京日期）")
    parser.add_argument("--offline-dir", type=str, default=None, help="离线调试：指定本地 research/data 目录")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT), help="输出 JSON 路径")
    args = parser.parse_args()

    asof_date = date.fromisoformat(args.asof) if args.asof else datetime.now(JST).date()
    offline_dir = Path(args.offline_dir) if args.offline_dir else None

    payload = build_payload(asof_date, offline_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    p_std = payload["presets"]["OIL_STD"]
    ind = p_std["live_indicators"]
    print(
        f"[OK] Exported {out_path} (V7) | asof={payload['asof_date']} | tokyo={payload['last_tokyo_date']} "
        f"| nav={payload['official_nav_date']} | src={payload['data_source']}"
    )
    print(
        f"     OIL_STD: 2038={p_std['target_weights']['2038']*100:.1f}%, Cash={p_std['target_cash']*100:.1f}% "
        f"| stage={ind['wave_stage']} | warnings={len(payload['warnings'])}"
    )


if __name__ == "__main__":
    main()
