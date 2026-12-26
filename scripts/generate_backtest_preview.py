#!/usr/bin/env python3
"""Generate standalone interactive 12.6-year backtest preview docs/backtest_preview.html.

Uses the exact same parameters and date span as generate_flowchart_a4.py and research/RESULTS.md,
verified by tests/test_backtest_preview.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "research")]

import backtest as bt  # noqa: E402
from generate_flowchart_a4 import FULL_START, METRICS_END, SCHEMES  # noqa: E402

TEMPLATE = Path(__file__).with_name("backtest_preview_template.html")
OUT_HTML = ROOT / "docs" / "backtest_preview.html"
CAPITAL = 1_000_000.0
STRATEGIES = ("OIL_STD", "OIL_AGG", "OIL_WEEKLY", "OIL_DUAL")


def _yen(s: pd.Series) -> list[int]:
    return [int(x) for x in s.round()]


def build_payload() -> dict:
    m = bt.load_market("nav", gap_proxy=False)
    curves: dict[str, pd.Series] = {}
    holdings: dict[str, dict[str, list[int]]] = {}
    final: list[dict] = []

    for key in STRATEGIES:
        p = SCHEMES[key]["params"]
        r = bt.run(m, p, FULL_START, METRICS_END, CAPITAL)
        curves[key] = r.equity
        holdings[key] = {"oil": _yen(r.holdings["2038"])}
        final.append({
            "key": key,
            "cagr": r.cagr(),
            "maxdd": r.maxdd(),
            "value": r.final_after_tax,
            "trades": r.trades_per_year(),
        })

    # Reference: original 3/6/12M dual-slice 50% cap
    bm_old = bt.Params(signal_type="comp", horizons=(63, 126, 252), max_weight=0.50, rebalance_mode="dual_slice")
    r_old = bt.run(m, bm_old, FULL_START, METRICS_END, CAPITAL)
    curves["BM_OLD"] = r_old.equity
    final.append({
        "key": "BM_OLD",
        "cagr": r_old.cagr(),
        "maxdd": r_old.maxdd(),
        "value": r_old.final_after_tax,
        "trades": r_old.trades_per_year(),
    })

    # Benchmark: Buy & Hold 100% 2038
    r_bh = bt.buy_hold(m, FULL_START, METRICS_END, weight=1.0, capital=CAPITAL)
    curves["BH100"] = r_bh.equity
    final.append({
        "key": "BH100",
        "cagr": r_bh.cagr(),
        "maxdd": r_bh.maxdd(),
        "value": r_bh.final_after_tax,
        "trades": None,
    })

    dates = curves["OIL_STD"].index
    assert all(s.index.equals(dates) for s in curves.values())
    last_nav = float(m.val_px[m.days.get_loc(dates[-1])])
    return {
        "dates": [str(d.date()) for d in dates],
        "curves": {k: _yen(s) for k, s in curves.items()},
        "holdings": holdings,
        "etf": {"code": "2038", "price": last_nav},
        "final": [{k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()} for row in final],
    }


def render_html(payload: dict) -> str:
    return TEMPLATE.read_text(encoding="utf-8").replace(
        "__DATA_JSON__", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )


def main() -> None:
    payload = build_payload()
    OUT_HTML.write_text(render_html(payload), encoding="utf-8")
    print(f"[OK] {OUT_HTML} | {payload['dates'][0]} .. {payload['dates'][-1]} | {len(payload['dates'])} days | {OUT_HTML.stat().st_size / 1024:.0f} KB")
    for r in payload["final"]:
        print(f"     {r['key']:<11} {r['cagr']*100:+6.2f}%  {r['maxdd']*100:6.1f}%  {r['value']/1e4:7.1f}万円")


if __name__ == "__main__":
    main()
