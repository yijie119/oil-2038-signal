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


def _make_sa_signal(
    asof: str = "2026-06-16",
    weights: dict[str, float] | None = None,
    rebal_date: str = "2026-07-01",
    tranche: str = "A",
    signal_date: str = "2026-06-30",
    tranche_a_sig: str | None = None,
    blockers: list[str] | None = None,
) -> dict:
    w = weights if weights is not None else {"1579": 0.50, "1545": 0.50, "314A": 0.0}
    cash = max(0.0, 1.0 - sum(w.values()))
    return {
        "schema_version": 2,
        "asof_date": asof,
        "last_tokyo_date": asof,
        "generated_at_jst": f"{asof} 07:05 JST",
        "calendar": {"is_tse_open_today": True, "is_tranche_a_day": asof == rebal_date and tranche == "A"},
        "rebal_schedule": [
            {"date": rebal_date, "tranche": tranche, "signal_date": signal_date},
            {"date": "2026-07-15", "tranche": "B", "signal_date": "2026-07-14"},
        ],
        "tse_closed_weekdays": [],
        "warnings": [],
        "presets": {
            "A_1579": {
                "label": "方案 A · 标准版",
                "mode": "A",
                "assets": ["1579", "1545", "314A"],
                "is_rebal_today": asof == rebal_date,
                "blockers": blockers or [],
                "target_weights": w,
                "target_cash": cash,
                "tranche_a": {"signal_date": tranche_a_sig or signal_date},
                "tranche_b": {"signal_date": "2026-06-12"},
            }
        },
    }


def _make_quiet_oil(tmp_path: Path, asof: date = date(2026, 6, 16)) -> dict:
    d = _make_offline_dir(tmp_path, end_date=date(2026, 6, 15))
    sig = u.build_payload(asof, offline_dir=d)
    sig["warnings"] = []
    for k in ("OIL_STD", "OIL_WEEKLY", "OIL_SNIPER"):
        sig["presets"][k]["is_rebal_today"] = False
        sig["presets"][k]["blockers"] = []
        sig["presets"][k]["target_weights"] = {"2038": 0.0}
        sig["presets"][k]["prev_target_weights"] = {"2038": 0.0}
        sig["presets"][k]["target_cash"] = 1.0
    sig["presets"]["OIL_WEEKLY"]["emergency_stop"] = False
    sig["presets"]["OIL_WEEKLY"]["risk_trim"] = False
    return sig


def test_v6_joint_notify_defense_expansion_and_contraction(tmp_path: Path) -> None:
    oil_quiet = _make_quiet_oil(tmp_path)
    sa_bull = _make_sa_signal(asof="2026-06-16", weights={"1579": 0.50, "1545": 0.50, "314A": 0.0})
    sa_def = _make_sa_signal(asof="2026-06-16", weights={"1579": 0.0, "1545": 0.0, "314A": 0.0})

    # Quiet day with unchanged defense or first boot -> silence (zero spam)
    assert notify.build_message(oil_quiet, None, sa_cur=sa_def) is None
    assert notify.build_message(oil_quiet, oil_quiet, sa_cur=sa_def, sa_prev=sa_def) is None

    # Defense pool expands (20% -> 50% on V6_80) -> alert fired once & deduplicated
    msg_exp = notify.build_message(
        oil_quiet,
        oil_quiet,
        pages_url="https://yijie119.github.io/oil-2038-signal/",
        sa_cur=sa_def,
        sa_prev=sa_bull,
        joint_profile="V6_80",
    )
    assert msg_exp is not None
    assert "防御池自动扩充" in msg_exp
    assert "20% 自动扩至 50%" in msg_exp
    assert "joint.html" in msg_exp
    assert notify.build_message(oil_quiet, oil_quiet, sa_cur=sa_def, sa_prev=sa_def) is None

    # V6_85 expands 15% -> 45%
    msg_85 = notify.build_message(oil_quiet, oil_quiet, sa_cur=sa_def, sa_prev=sa_bull, joint_profile="V6_85")
    assert msg_85 is not None
    assert "15% 自动扩至 45%" in msg_85

    # Defense pool contracts (50% -> 20%) -> contraction notice
    msg_con = notify.build_message(oil_quiet, oil_quiet, sa_cur=sa_bull, sa_prev=sa_def, joint_profile="V6_80")
    assert msg_con is not None
    assert "防御池自动收缩" in msg_con
    assert "50% 回落至 20%" in msg_con


def test_v6_joint_notify_non_sa_day_zero_forced_sell_and_split_order(tmp_path: Path) -> None:
    oil_breakout = _make_quiet_oil(tmp_path)
    oil_breakout["presets"]["OIL_STD"]["is_rebal_today"] = True
    oil_breakout["presets"]["OIL_STD"]["prev_target_weights"] = {"2038": 0.0}
    oil_breakout["presets"]["OIL_STD"]["target_weights"] = {"2038": 0.50}
    oil_breakout["presets"]["OIL_STD"]["target_cash"] = 0.50

    sa_def = _make_sa_signal(asof="2026-06-16", weights={"1579": 0.0, "1545": 0.0, "314A": 0.0})

    # Without ACCOUNT_JPY -> shows zero-forced-sell guardrail + threshold split hint (>= 3,000万)
    msg_hint = notify.build_message(
        oil_breakout, None, pages_url="https://yijie119.github.io/oil-2038-signal/", sa_cur=sa_def
    )
    assert msg_hint is not None
    assert "Joint-V6 零强卖护栏" in msg_hint
    assert "严禁强卖方案 A" in msg_hint
    assert "同户 2038 目标 50.0%" in msg_hint
    assert "3,000 万円" in msg_hint

    # With ACCOUNT_JPY = 40M JPY (50% -> 20M >= 15M) -> explicit split-order alert (2 batches)
    msg_big = notify.build_message(oil_breakout, None, sa_cur=sa_def, account_jpy=40_000_000)
    assert msg_big is not None
    assert "大额流动性拆单提醒" in msg_big
    assert "2,000 万円" in msg_big
    assert "拆 2 批" in msg_big

    # With ACCOUNT_JPY = 20M JPY (50% -> 10M < 15M) -> no big-order split alert
    msg_small = notify.build_message(oil_breakout, None, sa_cur=sa_def, account_jpy=20_000_000)
    assert msg_small is not None
    assert "大额流动性拆单提醒" not in msg_small

    # Full stop-loss exit from 50% -> 0% on 40M JPY triggers sell-side split alert
    oil_exit = copy.deepcopy(oil_breakout)
    oil_exit["presets"]["OIL_STD"]["prev_target_weights"] = {"2038": 0.50}
    oil_exit["presets"]["OIL_STD"]["target_weights"] = {"2038": 0.0}
    oil_exit["presets"]["OIL_STD"]["target_cash"] = 1.0
    msg_exit = notify.build_message(oil_exit, None, sa_cur=sa_def, account_jpy=40_000_000)
    assert msg_exit is not None
    assert "卖出清仓规模约 2,000 万円" in msg_exit


def test_v6_joint_notify_dual_rebalance_and_tranche_block(tmp_path: Path) -> None:
    oil_rebal = _make_quiet_oil(tmp_path, asof=date(2026, 6, 16))
    oil_rebal["presets"]["OIL_STD"]["is_rebal_today"] = True
    oil_rebal["presets"]["OIL_STD"]["prev_target_weights"] = {"2038": 0.0}
    oil_rebal["presets"]["OIL_STD"]["target_weights"] = {"2038": 0.50}

    # Case 1: Today 2026-06-16 IS Scheme A Tranche A, but Scheme A JSON still on 2026-06-15 -> BLOCKED
    sa_lag = _make_sa_signal(
        asof="2026-06-15",
        rebal_date="2026-06-16",
        tranche="A",
        signal_date="2026-06-15",
        tranche_a_sig="2026-05-29",
    )
    msg_blk = notify.build_message(oil_rebal, None, sa_cur=sa_lag)
    assert msg_blk is not None
    assert "联合信号阻断" in msg_blk
    assert "暂勿按旧切片调仓方案 A" in msg_blk

    # Case 2: 45 min later Scheme A updates to 2026-06-16 with matching signal_date -> Dual Rebalance fires!
    sa_ready = _make_sa_signal(
        asof="2026-06-16",
        weights={"1579": 0.50, "1545": 0.50, "314A": 0.0},
        rebal_date="2026-06-16",
        tranche="A",
        signal_date="2026-06-15",
        tranche_a_sig="2026-06-15",
    )
    msg_dual = notify.build_message(oil_rebal, oil_rebal, sa_cur=sa_ready, sa_prev=sa_lag)
    assert msg_dual is not None
    assert "同日双引擎联合调仓" in msg_dual
    assert "先卖后买" in msg_dual
    assert "損益通算" in msg_dual
    assert "1579.T 40.0%" in msg_dual
    assert "2038.T 20.0%" in msg_dual
    # Subsequent identical run is deduplicated
    assert notify.build_message(oil_rebal, oil_rebal, sa_cur=sa_ready, sa_prev=sa_ready) is None

    # Case 3: Scheme A-only tranche day while oil is quiet
    oil_quiet = _make_quiet_oil(tmp_path, asof=date(2026, 6, 16))
    msg_sa_only = notify.build_message(oil_quiet, None, sa_cur=sa_ready)
    assert msg_sa_only is not None
    assert "方案 A 切片 A 调仓日" in msg_sa_only
    assert notify.build_message(oil_quiet, oil_quiet, sa_cur=sa_ready, sa_prev=sa_ready) is None


def test_v6_joint_notify_outage_fallback_and_webhook_payloads(tmp_path: Path) -> None:
    oil_quiet = _make_quiet_oil(tmp_path, asof=date(2026, 6, 16))
    sa_fresh_cache = _make_sa_signal(asof="2026-06-15", rebal_date="2026-07-01")

    # Transient fetch glitch on a completely quiet day with fresh cache -> zero false alarm
    assert (
        notify.build_message(oil_quiet, oil_quiet, sa_cur=None, sa_prev=sa_fresh_cache, sa_error="URLError: 502")
        is None
    )

    # Fetch failure on a known Scheme A tranche day (via sa_prev schedule) -> immediate block alert!
    sa_tranche_cache = _make_sa_signal(asof="2026-06-15", rebal_date="2026-06-16", tranche="A")
    msg_tr_err = notify.build_message(
        oil_quiet, oil_quiet, sa_cur=None, sa_prev=sa_tranche_cache, sa_error="URLError: timeout"
    )
    assert msg_tr_err is not None
    assert "联合信号阻断" in msg_tr_err
    assert "URLError: timeout" in msg_tr_err

    # Fetch failure on a 2038 breakout day NEVER suppresses the 2038 alert
    oil_flip = copy.deepcopy(oil_quiet)
    oil_flip["presets"]["OIL_STD"]["is_rebal_today"] = True
    oil_flip["presets"]["OIL_STD"]["target_weights"] = {"2038": 0.50}
    msg_flip_err = notify.build_message(
        oil_flip, None, sa_cur=None, sa_prev=sa_fresh_cache, sa_error="URLError: DNS"
    )
    assert msg_flip_err is not None
    assert "0% → 50%" in msg_flip_err
    assert "URLError: DNS" in msg_flip_err

    # Stale Scheme A signal (>= 3 trading days behind) triggers outage alert
    sa_stale = _make_sa_signal(asof="2026-06-10", rebal_date="2026-07-01")
    msg_stale = notify.build_message(oil_quiet, None, sa_cur=sa_stale)
    assert msg_stale is not None
    assert "跨源数据滞后提醒" in msg_stale

    # Webhook payload builders for Feishu, WeCom, DingTalk, Discord/Slack
    assert notify.build_webhook_payload("https://open.feishu.cn/open-apis/bot/v2/hook/abc", "hi") == {
        "msg_type": "text",
        "content": {"text": "hi"},
    }
    assert notify.build_webhook_payload("https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=x", "hi") == {
        "msgtype": "text",
        "text": {"content": "hi"},
    }
    assert notify.build_webhook_payload("https://oapi.dingtalk.com/robot/send?access_token=x", "hi") == {
        "msgtype": "text",
        "text": {"content": "hi"},
    }
    gen = notify.build_webhook_payload("https://discord.com/api/webhooks/123/abc", "hi", title="T")
    assert gen["content"] == "hi" and gen["text"] == "hi" and gen["title"] == "T"

    # Sanitized snapshot contains zero personal keys and round-trips cleanly
    snap = notify.sanitize_sa_snapshot(sa_fresh_cache, source_url="https://example.com/sa.json")
    assert snap["asof_date"] == "2026-06-15"
    assert "A_1579" in snap["presets"]
    assert {"positions", "cash", "avgCosts", "token"}.isdisjoint(set(snap.keys()))

