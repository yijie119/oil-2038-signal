"""CI-safe integrity tests for V6 joint mode PWA hooks and offline joint_returns.html."""
from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_joint_synergy_imports_without_sibling_repo(monkeypatch):
    """research/joint_synergy.py must be safely importable even when scheme-a-signal is absent (CI)."""
    monkeypatch.setenv("SCHEME_A_DIR", "/nonexistent/scheme-a-signal")
    research_dir = str(ROOT / "research")
    if research_dir not in sys.path:
        sys.path.insert(0, research_dir)
    mod = importlib.import_module("joint_synergy")
    assert hasattr(mod, "run_joint")
    assert hasattr(mod, "make_v5_zero_trim")
    assert set(mod.STRAT_ORDER) == {"V6_80", "V6_80W", "V6_85", "V6_2D", "V5_80", "SA100"}


def test_joint_returns_html_offline_and_audited():
    docs_html = ROOT / "docs" / "joint_returns.html"
    rep_html = ROOT / "reports" / "方案A与2038_V7_联合收益交互.html"
    assert docs_html.exists()
    assert rep_html.exists()
    raw = docs_html.read_text(encoding="utf-8")
    assert raw == rep_html.read_text(encoding="utf-8")

    # Zero external CDN stylesheets or scripts
    assert not re.search(r'<script[^>]+src="https?://', raw, re.I)
    assert not re.search(r'<link[^>]+href="https?://', raw, re.I)

    # Extract embedded JSON payload and verify V6 audited invariants
    m = re.search(r"const DATA = (\{.*?\});\n", raw, re.S)
    assert m is not None, "Embedded DATA JSON not found"
    data = json.loads(m.group(1))
    assert set(data["meta"].keys()) == {"V6_80", "V6_80W", "V6_85", "V6_2D", "V5_80", "SA100"}
    assert len(data["y24"]["dates"]) >= 350
    assert len(data["y12"]["dates"]) >= 250

    # V6_80 beats BOTH SA100 AND legacy V5_80 across both 12.6y & 24.8y CAGR and Sharpe!
    for win in ("y12", "y24"):
        v6 = data["meta"]["V6_80"][win]
        v5 = data["meta"]["V5_80"][win]
        sa = data["meta"]["SA100"][win]
        assert v6[0] > sa[0] + 2.0, f"V6_80 CAGR should beat SA100 in {win}"
        assert v6[1] > sa[1] + 3.0, f"V6_80 MaxDD should be shallower than SA100 in {win}"
        assert v6[2] > sa[2] + 0.15, f"V6_80 Sharpe should beat SA100 in {win}"
        assert v6[0] > v5[0] + 0.3, f"V6_80 CAGR should beat legacy V5_80 in {win}"
        assert v6[2] >= v5[2], f"V6_80 Sharpe should >= legacy V5_80 in {win}"

    # Verify exact 2008 & 2022 hedge effectiveness
    assert data["y24"]["yearly"]["V6_80"]["2008"] > data["y24"]["yearly"]["SA100"]["2008"] + 10.0
    assert data["y24"]["yearly"]["V6_80W"]["2008"] > 0.0
    assert data["y12"]["yearly"]["V6_80"]["2022"] > 20.0
    assert data["y12"]["yearly"]["SA100"]["2022"] < 0.0


def test_pwa_index_contains_joint_mode_hooks():
    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    for token in (
        'id="chkJointMode"',
        'id="jointPanel"',
        'id="inpJointTotal"',
        'id="selJointProfile"',
        'value="V6_80"',
        'value="V6_85"',
        'id="jointExpandBadge"',
        'id="splitWarnStrip"',
        'planJointOrders',
        'JOINT_PROFILES',
        './joint_returns.html',
        './joint.html',
    ):
        assert token in html, f"Missing expected PWA joint token: {token}"


def test_joint_cockpit_html_and_links():
    cockpit = ROOT / "docs" / "joint.html"
    engine = ROOT / "docs" / "joint_logic.js"
    assert cockpit.exists()
    assert engine.exists()
    raw = cockpit.read_text(encoding="utf-8")
    # Zero external CDN stylesheets or scripts
    assert not re.search(r'<script[^>]+src="https?://', raw, re.I)
    assert not re.search(r'<link[^>]+href="https?://', raw, re.I)
    for token in (
        './joint_logic.js',
        'https://yijie119.github.io/scheme-a-signal/signal_latest.json',
        'id="selSaPreset"',
        'id="selOilPreset"',
        'id="selJointProfile"',
        'id="allocBar"',
        'id="ordersContainer"',
        'id="taxOffsetStrip"',
        'id="splitWarnStrip"',
        'id="taxKpis"',
        'id="btnRecordModal"',
        'computeUnifiedTaxSummary',
        'planCockpitOrders',
    ):
        assert token in raw, f"Missing expected cockpit token: {token}"
    jr_raw = (ROOT / "docs" / "joint_returns.html").read_text(encoding="utf-8")
    assert './joint.html' in jr_raw

