"""Tests verifying docs/backtest_preview.html integrity, holdings sanity, and template parity."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "research")]

import generate_backtest_preview as gbp  # noqa: E402
from generate_flowchart_a4 import FULL_START, METRICS_END, SCHEMES  # noqa: E402

HAS_DATA = (ROOT / "research" / "data" / "2038_nav.csv").exists()


def _extract_embedded_payload(html: str) -> dict:
    m = re.search(r'<script[^>]*id="data"[^>]*>(.*?)</script>', html, flags=re.S)
    assert m is not None, "Embedded data JSON script not found"
    return json.loads(m.group(1))


def test_committed_preview_html_valid_and_matches_presets() -> None:
    out = ROOT / "docs" / "backtest_preview.html"
    assert out.exists()
    html = out.read_text(encoding="utf-8")
    assert "__DATA_JSON__" not in html

    data = _extract_embedded_payload(html)
    n = len(data["dates"])
    assert n > 3000
    assert data["dates"][0] == FULL_START
    assert data["dates"][-1] == METRICS_END

    expected_curves = {"OIL_STD", "OIL_AGG", "OIL_WEEKLY", "OIL_SNIPER", "V2_STD", "BH100"}
    assert set(data["curves"].keys()) == expected_curves
    for k, arr in data["curves"].items():
        assert len(arr) == n
        assert arr[0] > 900_000 and arr[0] <= 1_050_000

    # Holdings must be bounded by [0, equity] on every day
    for k in gbp.STRATEGIES:
        oil = data["holdings"][k]["oil"]
        eq = data["curves"][k]
        assert len(oil) == n
        for o, e in zip(oil, eq):
            assert 0 <= o <= e + 2

    # Final table matches SCHEMES full metrics
    final_map = {r["key"]: r for r in data["final"]}
    for k, sc in SCHEMES.items():
        row = final_map[k]
        assert round(row["cagr"] * 100, 2) == pytest.approx(sc["full"][0], abs=0.02)
        assert round(row["maxdd"] * 100, 1) == pytest.approx(sc["full"][1], abs=0.1)
        assert round(row["value"] / 1e4, 1) == pytest.approx(sc["full"][3], abs=0.2)

    # Index page links to backtest_preview.html
    index_html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert "backtest_preview.html" in index_html


@pytest.mark.skipif(not HAS_DATA, reason="research/data/2038_nav.csv not downloaded")
def test_build_payload_matches_committed_html() -> None:
    expected = gbp.render_html(gbp.build_payload())
    committed = (ROOT / "docs" / "backtest_preview.html").read_text(encoding="utf-8")
    assert committed == expected
