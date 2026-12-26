"""Tests verifying A4 flowchart assets, preset consistency, blocker safety, and exact backtest metrics."""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "research")]

import backtest as bt  # noqa: E402
import generate_flowchart_a4 as gf  # noqa: E402

HAS_DATA = (ROOT / "research" / "data" / "2038_nav.csv").exists()


def test_presets_match_index_html_and_pngs_exist() -> None:
    sig = json.loads((ROOT / "docs" / "signal_latest.json").read_text(encoding="utf-8"))
    index_html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")

    # Extract <option value="..."> inside presetSelect
    m = re.search(r'<select[^>]*id="presetSelect"[^>]*>(.*?)</select>', index_html, flags=re.S)
    assert m is not None, "presetSelect not found in docs/index.html"
    html_opts = re.findall(r'<option\s+value="([^"]+)"', m.group(1))

    assert set(html_opts) == set(sig["presets"].keys()) == set(gf.SCHEMES.keys())

    for key in gf.SCHEMES:
        png = gf.out_png(key)
        assert png.exists(), f"Missing A4 flowchart PNG: {png}"
        with Image.open(png) as im:
            assert im.size == (1654, 2339), f"Unexpected A4 PNG size for {key}: {im.size}"


def test_flowchart_html_contains_live_values_and_respects_blockers() -> None:
    sig = json.loads((ROOT / "docs" / "signal_latest.json").read_text(encoding="utf-8"))
    for key in gf.SCHEMES:
        html = gf.render_html(key, sig)
        assert "@@" not in html
        assert sig["asof_date"] in html
        assert gf.SCHEMES[key]["name"] in html

    # When blockers are present, flowchart MUST withhold first-build orders
    blocked_sig = copy.deepcopy(sig)
    blocked_sig["presets"]["OIL_STD"]["blockers"] = ["信号日 2026-12-25 缺少 2038 收盘价"]
    html_blocked = gf.render_html("OIL_STD", blocked_sig)
    assert "暂勿按本图下单" in html_blocked
    assert "首次建仓" not in html_blocked


@pytest.mark.skipif(not HAS_DATA, reason="research/data/2038_nav.csv not downloaded")
def test_flowchart_metrics_match_engine() -> None:
    """Guarantee every hardcoded metric in generate_flowchart_a4.SCHEMES matches backtest.py."""
    m = bt.load_market("nav", gap_proxy=False)
    for key, sc in gf.SCHEMES.items():
        p = sc["params"]
        r_full = bt.run(m, p, gf.FULL_START, gf.METRICS_END)
        r_is = bt.run(m, p, gf.FULL_START, gf.IS_END)
        r_oos = bt.run(m, p, gf.OOS_START, gf.METRICS_END)

        assert round(r_full.cagr() * 100, 2) == pytest.approx(sc["full"][0], abs=0.02)
        assert round(r_full.maxdd() * 100, 1) == pytest.approx(sc["full"][1], abs=0.1)
        assert round(r_full.sharpe(), 2) == pytest.approx(sc["full"][2], abs=0.02)
        assert round(r_full.final_after_tax / 1e4, 1) == pytest.approx(sc["full"][3], abs=0.2)

        assert round(r_is.cagr() * 100, 2) == pytest.approx(sc["is"][0], abs=0.02)
        assert round(r_is.maxdd() * 100, 1) == pytest.approx(sc["is"][1], abs=0.1)
        assert round(r_is.sharpe(), 2) == pytest.approx(sc["is"][2], abs=0.02)
        assert round(r_is.final_after_tax / 1e4, 1) == pytest.approx(sc["is"][3], abs=0.2)

        assert round(r_oos.cagr() * 100, 2) == pytest.approx(sc["oos"][0], abs=0.02)
        assert round(r_oos.maxdd() * 100, 1) == pytest.approx(sc["oos"][1], abs=0.1)
        assert round(r_oos.sharpe(), 2) == pytest.approx(sc["oos"][2], abs=0.02)
        assert round(r_oos.final_after_tax / 1e4, 1) == pytest.approx(sc["oos"][3], abs=0.2)

        assert round(r_full.trades_per_year(), 1) == pytest.approx(sc["trades"], abs=0.1)
        assert round(r_full.exposure() * 100, 1) == pytest.approx(sc["exposure"], abs=0.1)
