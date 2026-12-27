"""Tests for scripts/update_signal.py, scripts/schedule_gate.py, and scripts/notify.py."""
from __future__ import annotations

import copy
import json
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import notify  # noqa: E402
import schedule_gate as gate  # noqa: E402
import update_signal as u  # noqa: E402


def _make_offline_dir(
    tmp_path: Path,
    end_date: date = date(2026, 6, 12),
    nav_premium: float = 0.002,
    drop_last_day: bool = False,
    inv_glitch: bool = False,
    shock_after: date | None = None,
) -> Path:
    """Create a self-contained synthetic offline CSV directory with TSE business days."""
    days = u.tse_days_between(date(2024, 1, 4), end_date)
    n = len(days)
    rng = np.random.default_rng(2038)
    rets = 0.001 + rng.normal(0.0, 0.025, size=n)
    nav = 2000.0 * np.cumprod(1.0 + np.clip(rets, -0.25, 0.25))
    mkt = nav * (1.0 + nav_premium)
    inv_rets = -0.5 * rets  # 2038 is +2x, 2039 is -1x
    if inv_glitch:
        inv_rets[-1] += 0.25  # breaks r_bull ≈ -2 * r_bear by > 15%
    inv = 1500.0 * np.cumprod(1.0 + np.clip(inv_rets, -0.25, 0.25))

    ts = pd.to_datetime(days)
    if shock_after is not None:
        mask = ts >= pd.Timestamp(shock_after)
        nav[mask] *= 0.25
        mkt[mask] *= 0.25

    df_nav = pd.DataFrame({"Date": ts, "NAV": nav})
    df_mkt = pd.DataFrame({"Date": ts, "Open": mkt, "High": mkt * 1.01, "Low": mkt * 0.99, "Close": mkt, "Volume": 10000})
    df_inv = pd.DataFrame({"Date": ts, "Open": inv, "High": inv * 1.01, "Low": inv * 0.99, "Close": inv, "Volume": 10000})

    if drop_last_day:
        df_nav = df_nav.iloc[:-1]
        df_mkt = df_mkt.iloc[:-1]

    df_nav.to_csv(tmp_path / "2038_nav.csv", index=False)
    df_mkt.to_csv(tmp_path / "2038.csv", index=False)
    df_inv.to_csv(tmp_path / "2039.csv", index=False)
    return tmp_path


def test_offline_payload_clean_and_no_nan(tmp_path: Path) -> None:
    d = _make_offline_dir(tmp_path, end_date=date(2026, 6, 12), nav_premium=0.002)
    payload = u.build_payload(date(2026, 6, 15), offline_dir=d, now=datetime(2026, 6, 15, 7, 15, tzinfo=u.JST))
    # Must serialize strictly without NaN/Infinity
    raw = json.dumps(payload, allow_nan=False)
    assert len(raw) > 500
    assert payload["warnings"] == []
    assert set(payload["presets"].keys()) == {"OIL_STD", "OIL_AGG", "OIL_WEEKLY", "OIL_SNIPER"}
    for p in payload["presets"].values():
        assert p["blockers"] == []
        assert 0.0 <= p["target_weights"]["2038"] <= p["max_weight"] + 1e-9
        assert abs(p["target_weights"]["2038"] + p["target_cash"] - 1.0) < 1e-5


def test_committed_signal_json_schema_and_privacy() -> None:
    sig_path = ROOT / "docs" / "signal_latest.json"
    assert sig_path.exists()
    data = json.loads(sig_path.read_text(encoding="utf-8"))
    json.dumps(data, allow_nan=False)
    assert data.get("schema_version") == 7
    assert data.get("strategy_version") == "V7_CYCLE_ENV_4PH"
    assert set(data["presets"].keys()) == {"OIL_STD", "OIL_AGG", "OIL_WEEKLY", "OIL_SNIPER"}
    assert data["presets"]["OIL_WEEKLY"]["mode"] == "weekly_risk_gtc"
    sp = data.get("sparkline_60d", {})
    assert len(sp.get("dates", [])) == 60
    assert len(sp.get("close", [])) == 60
    assert len(sp.get("hi40", [])) == 60
    assert len(sp.get("lo10", [])) == 60
    assert len(sp.get("super_climax_px", [])) == 60
    for p in data["presets"].values():
        assert isinstance(p.get("emergency_stop"), bool)
        assert isinstance(p.get("risk_trim"), bool)
        ind = p["live_indicators"]
        assert "cycle" in ind and ind["cycle"]["threshold"] == 1.75
        assert ind["cycle"]["lo_threshold"] == 1.00
        assert ind["cycle"]["lo_scale"] == 0.70
        assert isinstance(ind["cycle"]["below_sma200"], bool)
        clx = ind["climax"]
        assert clx["trim_scale"] == 0.50
        assert clx["cap_threshold"] == 1.35
        assert clx["z_mult"] == 0.65
        assert 1.16 <= clx["eff_threshold"] <= 1.35
        assert clx["rv60"] > 0.0
        sup = ind["super_climax"]
        assert sup["threshold"] == 1.60
        assert sup["trim_scale"] == 0.25
        assert sup["trigger_px"] > clx["trigger_px"]
        assert ind["phase_code"] in {"SLEEP", "READY", "WAVE1_PROBE", "WAVE3_PROBE", "WAVE3_FULL", "CYCLE_TAPER", "WAVE5_TRIM", "SUPER_CLIMAX"}
    # Zero personal keys
    forbidden = {"positions", "holdings", "avgCosts", "avg_cost", "cash_balance", "gist_token", "token"}
    assert forbidden.isdisjoint(set(data.keys()))


def test_missing_signal_day_triggers_blocker_and_notify_blocks(tmp_path: Path) -> None:
    # 2026-06-15 is Monday (open TSE day); its signal day is Friday 2026-06-12 -> drop it!
    d = _make_offline_dir(tmp_path, end_date=date(2026, 6, 12), drop_last_day=True)
    payload = u.build_payload(date(2026, 6, 15), offline_dir=d)
    assert payload["presets"]["OIL_STD"]["blockers"]
    assert payload["presets"]["OIL_WEEKLY"]["blockers"]
    assert payload["presets"]["OIL_SNIPER"]["blockers"]
    assert any("缺少" in w for w in payload["warnings"])

    # On a weekly rebalance Monday with blocker, notify MUST instruct not to place orders
    msg = notify.build_message(payload, None)
    assert msg is not None
    assert "不要下单" in msg


def test_nav_premium_warning_threshold(tmp_path: Path) -> None:
    (tmp_path / "ok").mkdir(exist_ok=True)
    d_ok = _make_offline_dir(tmp_path / "ok", nav_premium=0.015)
    p_ok = u.build_payload(date(2026, 6, 15), offline_dir=d_ok)
    assert not any("折溢价" in w for w in p_ok["warnings"])

    (tmp_path / "hi").mkdir(exist_ok=True)
    d_hi = _make_offline_dir(tmp_path / "hi", nav_premium=-0.045)
    p_hi = u.build_payload(date(2026, 6, 15), offline_dir=d_hi)
    assert any("折溢价" in w and "折价" in w for w in p_hi["warnings"])


def test_inverse_2039_tracking_divergence_warning(tmp_path: Path) -> None:
    d = _make_offline_dir(tmp_path, inv_glitch=True)
    payload = u.build_payload(date(2026, 6, 15), offline_dir=d)
    assert any("跟踪偏离" in w for w in payload["warnings"])


def test_zero_lookahead_in_update_signal(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    asof = date(2026, 6, 15)
    d_a = _make_offline_dir(tmp_path / "a", end_date=date(2026, 6, 19), shock_after=None)
    d_b = _make_offline_dir(tmp_path / "b", end_date=date(2026, 6, 19), shock_after=asof)
    now = datetime(2026, 6, 15, 7, 15, tzinfo=u.JST)
    pa = u.build_payload(asof, offline_dir=d_a, now=now)
    pb = u.build_payload(asof, offline_dir=d_b, now=now)
    assert pa["presets"] == pb["presets"]
    assert pa["latest_prices"] == pb["latest_prices"]


def test_schedule_gate_decisions() -> None:
    # 2026-06-15 is an open TSE Monday
    assert gate.decide(datetime(2026, 6, 15, 6, 20, tzinfo=u.JST)) == (True, 0)
    assert gate.decide(datetime(2026, 6, 15, 17, 40, tzinfo=u.JST)) == (True, 0)
    assert gate.decide(datetime(2026, 6, 15, 14, 0, tzinfo=u.JST)) == (False, 0)
    # 2026-06-13 is Saturday -> closed, tomorrow Sunday also closed -> False
    assert gate.decide(datetime(2026, 6, 13, 7, 0, tzinfo=u.JST)) == (False, 0)
    assert gate.decide(datetime(2026, 6, 13, 20, 0, tzinfo=u.JST)) == (False, 0)
    # 2026-06-14 is Sunday night -> tomorrow Monday is open -> True at 20:00 JST
    assert gate.decide(datetime(2026, 6, 14, 20, 0, tzinfo=u.JST)) == (True, 0)
    # 2026-05-05 is Children's Day (TSE closed), 2026-05-06 is also closed -> morning False
    assert gate.decide(datetime(2026, 5, 5, 7, 0, tzinfo=u.JST)) == (False, 0)


def test_notify_deduplication_and_flip(tmp_path: Path) -> None:
    # Tuesday 2026-06-16 (not weekly Monday)
    d = _make_offline_dir(tmp_path, end_date=date(2026, 6, 15))
    cur = u.build_payload(date(2026, 6, 16), offline_dir=d)

    # Quiet day (force no flip & no warnings) -> None
    quiet = copy.deepcopy(cur)
    quiet["warnings"] = []
    quiet["presets"]["OIL_STD"]["is_rebal_today"] = False
    quiet["presets"]["OIL_WEEKLY"]["is_rebal_today"] = False
    quiet["presets"]["OIL_WEEKLY"]["emergency_stop"] = False
    quiet["presets"]["OIL_WEEKLY"]["risk_trim"] = False
    quiet["presets"]["OIL_SNIPER"]["is_rebal_today"] = False
    assert notify.build_message(quiet, None) is None

    # Signal flip on OIL_STD -> message sent once, deduplicated on second run
    flip = copy.deepcopy(quiet)
    flip["presets"]["OIL_STD"]["is_rebal_today"] = True
    flip["presets"]["OIL_STD"]["prev_target_weights"] = {"2038": 0.0}
    flip["presets"]["OIL_STD"]["target_weights"] = {"2038": 0.25}
    flip["presets"]["OIL_STD"]["target_cash"] = 0.75
    msg1 = notify.build_message(flip, None, pages_url="https://example.github.io/oil-2038-signal/")
    assert msg1 is not None
    assert "0% → 25%" in msg1
    assert "https://example.github.io/oil-2038-signal/" in msg1
    assert notify.build_message(flip, flip, pages_url="https://example.github.io/oil-2038-signal/") is None

    # V7 OIL_WEEKLY mid-week GTC emergency stop -> urgent alert sent once & deduplicated
    emg = copy.deepcopy(quiet)
    emg["presets"]["OIL_WEEKLY"]["is_rebal_today"] = True
    emg["presets"]["OIL_WEEKLY"]["emergency_stop"] = True
    emg["presets"]["OIL_WEEKLY"]["target_weights"] = {"2038": 0.0}
    msg_emg = notify.build_message(emg, None)
    assert msg_emg is not None
    assert "逆指値急救止损" in msg_emg
    assert notify.build_message(emg, emg) is None

    # V7 OIL_WEEKLY mid-week risk-off trim -> trim alert sent once & deduplicated
    trm = copy.deepcopy(quiet)
    trm["presets"]["OIL_WEEKLY"]["is_rebal_today"] = True
    trm["presets"]["OIL_WEEKLY"]["risk_trim"] = True
    trm["presets"]["OIL_WEEKLY"]["prev_target_weights"] = {"2038": 0.50}
    trm["presets"]["OIL_WEEKLY"]["target_weights"] = {"2038": 0.25}
    msg_trm = notify.build_message(trm, None)
    assert msg_trm is not None
    assert "周中风控锁利" in msg_trm
    assert "50% → 25%" in msg_trm
    assert notify.build_message(trm, trm) is None
