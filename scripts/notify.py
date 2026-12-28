"""Send one webhook message per event: Wave-3/5 signal flip, weekly rebalance day,
V6 Scheme A x 2038 joint defense-pool expansion, dual-rebalance coordination,
>= 15M JPY split-order warning, blocked signal, or NAV warning.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

DEFAULT_SA_URL = "https://yijie119.github.io/scheme-a-signal/signal_latest.json"
DEFAULT_PAGES_URL = "https://yijie119.github.io/oil-2038-signal/"
SPLIT_ORDER_THRESHOLD_JPY = 15_000_000  # 1,500万円 liquidity split guardrail for 2038.T
STALE_ALERT_TRADING_DAYS = 3

JOINT_PROFILES = {
    "V6_80": {
        "key": "V6_80",
        "label": "Joint-V6 零强卖 80A + 油(20→50%)",
        "core_ratio": 0.80,
        "cap_bull": 0.20,
        "cap_def": 0.50,
    },
    "V6_85": {
        "key": "V6_85",
        "label": "Joint-V6 零强卖 85A + 油(15→45%)",
        "core_ratio": 0.85,
        "cap_bull": 0.15,
        "cap_def": 0.45,
    },
}
LEGACY_PROFILE_ALIAS = {"V5_80": "V6_80", "V5_85": "V6_85"}


def normalize_profile_key(profile_key: str | None) -> str:
    """Normalize profile key (supports legacy V5_80/V5_85 aliases)."""
    raw = (profile_key or "V6_80").strip().upper()
    mapped = LEGACY_PROFILE_ALIAS.get(raw, raw)
    return mapped if mapped in JOINT_PROFILES else "V6_80"


def _parse_date(s: str | None) -> date | None:
    if not s or len(s) < 10:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _trading_days_behind(sa_asof: str | None, oil_asof: str | None, closed_weekdays: set[str]) -> int:
    """Count TSE open trading days that Scheme A lags behind oil_asof."""
    d_sa = _parse_date(sa_asof)
    d_oil = _parse_date(oil_asof)
    if d_sa is None or d_oil is None or d_sa >= d_oil:
        return 0
    behind = 0
    cur = d_sa + timedelta(days=1)
    while cur <= d_oil:
        if cur.weekday() < 5 and cur.isoformat() not in closed_weekdays:
            behind += 1
        cur += timedelta(days=1)
    return behind


def compute_joint_context(
    oil_sig: dict,
    sa_sig: dict,
    *,
    profile_key: str = "V6_80",
    sa_preset: str = "A_1579",
    oil_preset: str = "OIL_STD",
) -> dict:
    """Compute exact V6 4-asset joint targets, defense expansion, and Scheme A schedule status.

    Matches docs/joint_logic.js computeJointTargets() and research/joint_synergy.py exactly.
    """
    prof = JOINT_PROFILES[normalize_profile_key(profile_key)]
    sa_presets = sa_sig.get("presets") or {}
    if not sa_presets:
        raise ValueError("Scheme A signal JSON missing presets")
    sa_key = sa_preset if sa_preset in sa_presets else next(iter(sa_presets))
    sa_p = sa_presets[sa_key]

    oil_presets = oil_sig.get("presets") or {}
    oil_key = oil_preset if oil_preset in oil_presets else "OIL_STD"
    oil_p = oil_presets[oil_key]

    sa_assets = list(sa_p.get("assets") or sa_p.get("target_weights", {}).keys())
    sa_raw_w = {a: max(0.0, float((sa_p.get("target_weights") or {}).get(a, 0.0))) for a in sa_assets}
    sum_sa_raw = sum(sa_raw_w.values())
    cash_a = max(0.0, 1.0 - sum_sa_raw)

    oil_max_w = max(1e-9, float(oil_p.get("max_weight", 0.50)))
    oil_raw_w = max(0.0, float((oil_p.get("target_weights") or {}).get("2038", 0.0)))
    oil_prev_raw_w = max(0.0, float((oil_p.get("prev_target_weights") or {}).get("2038", oil_raw_w)))
    phase = max(0.0, min(1.0, oil_raw_w / oil_max_w))
    prev_phase = max(0.0, min(1.0, oil_prev_raw_w / oil_max_w))

    oil_budget_ratio = min(prof["cap_def"], prof["cap_bull"] + prof["core_ratio"] * cash_a)
    oil_target_w = oil_budget_ratio * phase
    oil_prev_target_w = oil_budget_ratio * prev_phase
    sa_target_w = {a: prof["core_ratio"] * sa_raw_w[a] for a in sa_assets}
    target_cash = max(0.0, 1.0 - sum(sa_target_w.values()) - oil_target_w)
    is_defense_expanded = oil_budget_ratio > prof["cap_bull"] + 0.005

    today = str(oil_sig.get("asof_date") or "")
    sa_asof = str(sa_sig.get("asof_date") or "")
    closed = set(oil_sig.get("tse_closed_weekdays") or []) | set(sa_sig.get("tse_closed_weekdays") or [])
    sa_behind = _trading_days_behind(sa_asof, today, closed)

    sa_events = [
        e for e in (sa_sig.get("rebal_schedule") or [])
        if sa_p.get("mode", "A") == "A" or e.get("tranche") == "A"
    ]
    today_event = next((e for e in sa_events if e.get("date") == today), None)
    sa_is_rebal = bool(today_event) or (sa_asof == today and bool(sa_p.get("is_rebal_today")))
    sa_tranche = today_event.get("tranche") if today_event else None
    if sa_is_rebal and not sa_tranche:
        cal = sa_sig.get("calendar") or {}
        sa_tranche = "A" if cal.get("is_tranche_a_day") else ("B" if cal.get("is_tranche_b_day") else "A")

    sa_blockers = list(sa_p.get("blockers") or [])
    sa_warnings = list(sa_sig.get("warnings") or [])

    sa_ready = True
    if today_event:
        tr_key = "tranche_a" if today_event.get("tranche") == "A" else "tranche_b"
        tr_obj = sa_p.get(tr_key)
        sig_date_ok = True if not tr_obj else (tr_obj.get("signal_date") == today_event.get("signal_date"))
        sa_ready = (sa_asof >= today) and sig_date_ok and (not sa_blockers)
    elif sa_is_rebal:
        sa_ready = (sa_asof >= today) and (not sa_blockers)

    next_event = next((e for e in sa_events if e.get("date", "") > today), None)

    return {
        "profile": prof,
        "sa_preset": sa_key,
        "sa_assets": sa_assets,
        "sa_asof": sa_asof,
        "sa_raw_w": sa_raw_w,
        "sum_sa_raw": sum_sa_raw,
        "cash_a": cash_a,
        "phase": phase,
        "prev_phase": prev_phase,
        "oil_budget_ratio": oil_budget_ratio,
        "oil_target_w": oil_target_w,
        "oil_prev_target_w": oil_prev_target_w,
        "sa_target_w": sa_target_w,
        "target_cash": target_cash,
        "is_defense_expanded": is_defense_expanded,
        "sa_behind": sa_behind,
        "sa_is_rebal": sa_is_rebal,
        "sa_tranche": sa_tranche,
        "sa_ready": sa_ready,
        "sa_blockers": sa_blockers,
        "sa_warnings": sa_warnings,
        "sa_next_event": next_event,
    }


def sanitize_sa_snapshot(sa_sig: dict, source_url: str = "") -> dict:
    """Return a compact, zero-privacy public snapshot of Scheme A signal for state deduplication."""
    presets_out = {}
    for pk, p in (sa_sig.get("presets") or {}).items():
        snap = {
            "label": p.get("label", pk),
            "mode": p.get("mode", "A"),
            "assets": list(p.get("assets") or []),
            "is_rebal_today": bool(p.get("is_rebal_today", False)),
            "blockers": list(p.get("blockers") or []),
            "target_weights": dict(p.get("target_weights") or {}),
            "target_cash": float(p.get("target_cash", 0.0)),
        }
        for tk in ("tranche_a", "tranche_b"):
            if isinstance(p.get(tk), dict):
                snap[tk] = {"signal_date": p[tk].get("signal_date")}
        presets_out[pk] = snap
    return {
        "source_url": source_url,
        "asof_date": sa_sig.get("asof_date"),
        "last_tokyo_date": sa_sig.get("last_tokyo_date"),
        "generated_at_jst": sa_sig.get("generated_at_jst"),
        "calendar": sa_sig.get("calendar") or {},
        "rebal_schedule": list((sa_sig.get("rebal_schedule") or [])[:12]),
        "tse_closed_weekdays": list(sa_sig.get("tse_closed_weekdays") or []),
        "warnings": list(sa_sig.get("warnings") or []),
        "presets": presets_out,
    }


def fetch_scheme_a_signal(url: str, timeout: int = 12) -> tuple[dict | None, str | None]:
    """Fetch public Scheme A signal JSON safely; returns (data, error_message)."""
    if not url or url.strip().lower() in {"off", "none", "false", "0"}:
        return None, None
    try:
        req = urllib.request.Request(
            url.strip(),
            headers={"User-Agent": "oil-2038-signal-v6-notify", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict) or not data.get("presets"):
            return None, "方案 A JSON 格式异常（缺少 presets）"
        return data, None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return None, f"方案 A 公开信号拉取失败 ({type(exc).__name__}: {exc})"


def _derive_cockpit_url(pages_url: str, cockpit_url: str) -> str:
    if cockpit_url:
        return cockpit_url
    if not pages_url:
        return ""
    base = pages_url.rstrip("/")
    if base.endswith(".html"):
        base = base.rsplit("/", 1)[0]
    return f"{base}/joint.html"


def _format_alloc_line(jt: dict) -> str:
    parts = [f"{a}.T {jt['sa_target_w'][a]*100:.1f}%" for a in jt["sa_assets"] if jt["sa_target_w"][a] > 1e-4]
    if not parts:
        parts = ["方案 A 0% (空仓防御)"]
    parts.append(f"2038.T {jt['oil_target_w']*100:.1f}%")
    parts.append(f"日元现金 {jt['target_cash']*100:.1f}%")
    return " / ".join(parts)


def build_message(
    cur: dict,
    prev: dict | None,
    pages_url: str = "",
    *,
    sa_cur: dict | None = None,
    sa_prev: dict | None = None,
    sa_error: str | None = None,
    joint_profile: str = "V6_80",
    sa_preset: str = "A_1579",
    account_jpy: float = 0.0,
    cockpit_url: str = "",
) -> str | None:
    """Return notification text, or None when nothing actionable changed since the previous signal."""
    p_std = cur["presets"]["OIL_STD"]
    p_wk = cur["presets"]["OIL_WEEKLY"]
    p_sn = cur["presets"]["OIL_SNIPER"]

    rebal_std = bool(p_std["is_rebal_today"])
    rebal_sn = bool(p_sn["is_rebal_today"])
    rebal_wk = bool(p_wk["is_rebal_today"])
    oil_action = rebal_std or rebal_sn or rebal_wk
    blockers = list(p_std.get("blockers", []))
    warns = list(cur.get("warnings", []))

    jt = compute_joint_context(cur, sa_cur, profile_key=joint_profile, sa_preset=sa_preset) if sa_cur else None
    jt_prev = None
    if sa_prev and sa_cur:
        try:
            jt_prev = compute_joint_context(prev or cur, sa_prev, profile_key=joint_profile, sa_preset=sa_preset)
        except (KeyError, ValueError):
            jt_prev = None

    # When Scheme A live fetch fails, inspect sa_prev (if available) to check whether today is a critical SA day or outage
    sa_prev_today = None
    if sa_cur is None and sa_prev is not None:
        try:
            sa_prev_today = compute_joint_context(cur, sa_prev, profile_key=joint_profile, sa_preset=sa_preset)
        except (KeyError, ValueError):
            sa_prev_today = None

    sa_rebal = bool(jt and jt["sa_is_rebal"]) or bool(sa_prev_today and sa_prev_today["sa_is_rebal"])
    sa_rebal_blocked = bool(jt and jt["sa_is_rebal"] and not jt["sa_ready"]) or bool(
        sa_cur is None and sa_prev_today and sa_prev_today["sa_is_rebal"]
    )
    sa_blockers = list(jt["sa_blockers"]) if jt else []
    sa_stale_outage = bool(jt and jt["sa_behind"] >= STALE_ALERT_TRADING_DAYS) or bool(
        sa_cur is None and sa_prev_today and sa_prev_today["sa_behind"] >= 2
    )
    defense_changed = bool(
        jt is not None
        and jt_prev is not None
        and abs(jt["oil_budget_ratio"] - jt_prev["oil_budget_ratio"]) >= 0.049
    )
    sa_action_or_warn = sa_rebal or defense_changed or sa_rebal_blocked or bool(sa_blockers) or sa_stale_outage
    # Avoid waking the user for a single transient fetch hiccup on a completely quiet day when cache is fresh
    standalone_fetch_alert = bool(sa_error) and (sa_prev is None or sa_rebal_blocked or sa_stale_outage)

    if not (oil_action or blockers or warns or sa_action_or_warn or standalone_fetch_alert):
        return None

    def _state_key(oil_s: dict, sa_s: dict | None, sa_err: str | None) -> tuple:
        q = oil_s["presets"]["OIL_STD"]
        base = (
            oil_s["asof_date"],
            bool(q["is_rebal_today"]),
            tuple(sorted((q["target_weights"] or {}).items())),
            bool(oil_s["presets"]["OIL_SNIPER"]["is_rebal_today"]),
            tuple(sorted((oil_s["presets"]["OIL_SNIPER"]["target_weights"] or {}).items())),
            bool(oil_s["presets"]["OIL_WEEKLY"]["is_rebal_today"]),
            bool(oil_s["presets"]["OIL_WEEKLY"].get("emergency_stop", False)),
            bool(oil_s["presets"]["OIL_WEEKLY"].get("risk_trim", False)),
            tuple(q.get("blockers", [])),
            tuple(oil_s.get("warnings", [])),
        )
        if sa_s is None and not sa_err:
            return base
        if sa_s is None:
            return base + ("SA_ERR", bool(sa_err))
        j = compute_joint_context(oil_s, sa_s, profile_key=joint_profile, sa_preset=sa_preset)
        return base + (
            j["profile"]["key"],
            j["sa_preset"],
            j["sa_is_rebal"],
            j["sa_ready"],
            tuple(j["sa_blockers"]),
            j["sa_behind"] >= STALE_ALERT_TRADING_DAYS,
            round(j["oil_budget_ratio"], 4),
            round(j["oil_target_w"], 4),
            tuple((a, round(w, 4)) for a, w in sorted(j["sa_target_w"].items())),
        )

    # Deduplicate when neither oil state nor Scheme A joint state changed
    if prev is not None and (sa_cur is None or sa_prev is not None):
        prev_sa_for_key = sa_prev if sa_cur is not None else (sa_prev if sa_error else None)
        if _state_key(prev, prev_sa_for_key, None) == _state_key(cur, sa_cur, sa_error):
            return None

    w_now = p_std["target_weights"]["2038"] * 100
    w_prev = p_std["prev_target_weights"]["2038"] * 100
    ind = p_std["live_indicators"]
    hl_s = "开" if ind["engine_hl"]["on"] else ("门控亮" if ind["engine_hl"]["gate_on"] else "关")
    ma_s = "开" if ind["engine_ma"]["on"] else ("门控亮" if ind["engine_ma"]["gate_on"] else "关")
    ch = ind["channel"]
    clx = ind["climax"]
    sup = ind.get("super_climax", {})
    cyc = ind.get("cycle", {})
    if sup.get("active"):
        exit_lbl = f"L{ch['active_exit_window']}={ch['active_exit_px']:.0f}(极端战飙四分锁利25%+L5)"
    elif clx["active"]:
        exit_lbl = f"L{ch['active_exit_window']}={ch['active_exit_px']:.0f}(大5浪半仓锁利+L5)"
    else:
        exit_lbl = f"L{ch['active_exit_window']}={ch['active_exit_px']:.0f}"
    eff_th = clx.get("eff_threshold", clx["threshold"])
    clx_lbl = f" | 过热={clx['ratio_to_sma60']:.2f}x/{eff_th:.2f}x(战飙{sup.get('threshold', 1.60):.2f}x)"
    cyc_tag = "(高位七成)" if cyc.get("active") else ("(熊反七成)" if cyc.get("below_sma200") else "")
    cyc_lbl = f" | 海拔={cyc['ratio_to_sma200']:.2f}x{cyc_tag}" if cyc else ""

    # 1) Primary Headline & Core Engine Summary
    if (blockers and oil_action) or sa_rebal_blocked:
        if jt or sa_rebal_blocked:
            lines = [f"⛔【方案 A × 2038-V7 (Joint-V6) 联合信号阻断】{cur['asof_date']}"]
            if blockers and oil_action:
                lines.append("⛔ 2038 信号日收盘价不完整，请先不要下单 2038.T")
            if sa_rebal_blocked:
                tr_lbl = (jt or sa_prev_today)["sa_tranche"]
                asof_lbl = (jt or sa_prev_today)["sa_asof"] or "未知"
                lines.append(
                    f"⛔ 今日为方案 A 切片 {tr_lbl} 调仓日，但方案 A 信号尚未同步至今日"
                    f"（当前最新 {asof_lbl}），暂勿按旧切片调仓方案 A！"
                )
        else:
            lines = [f"【方案 2038 V7 信号异常】{cur['asof_date']}", "⛔ 信号日收盘价不完整，请先不要下单"]
    elif jt and sa_rebal and oil_action:
        lines = [
            f"⚡【方案 A × 2038-V7 (Joint-V6) 同日双引擎联合调仓】{cur['asof_date']}",
            f"双触发: 方案 A 切片 {jt['sa_tranche']} ({jt['sa_preset']}) + 2038-V7 ({ind['wave_stage']})",
            f"2038-Std 原仓: {w_prev:.0f}% → {w_now:.0f}% | Joint-V6 同户联合目标: {_format_alloc_line(jt)}",
            f"2038 通道: 突破H40={ch['high_enter']:.0f} / 离场{exit_lbl}{clx_lbl}{cyc_lbl}",
            "🧾 同户操作顺序: 先卖后买（日本特定口座自动触发年内 損益通算 抵税），切勿分开账户操作！",
        ]
    elif rebal_std or rebal_sn:
        lines = [
            f"【方案 2038 V7 对称包络大浪提醒】{cur['asof_date']}",
            f"当前阶段: {ind['wave_stage']}",
            f"2038-Std 目标: {w_prev:.0f}% → {w_now:.0f}%（现金 {p_std['target_cash']*100:.0f}%）| Sniper: {p_sn['target_weights']['2038']*100:.0f}%",
            f"双引擎: 结构HL(40/100)={hl_s} | 周期SMA(20>100)={ma_s} | 突破H40={ch['high_enter']:.0f} / 离场{exit_lbl}{clx_lbl}{cyc_lbl}",
        ]
    elif rebal_wk and p_wk.get("emergency_stop"):
        lines = [
            f"🚨【方案 2038-W V7 逆指値急救止损】{cur['asof_date']}",
            f"2038.T 跌破止损线 {exit_lbl}，周频仓位立即清仓至 0%（全现金防线）！",
            f"当前阶段: {ind['wave_stage']}",
        ]
    elif rebal_wk and p_wk.get("risk_trim"):
        wk_prev = p_wk["prev_target_weights"]["2038"] * 100
        wk_now = p_wk["target_weights"]["2038"] * 100
        lines = [
            f"⚡【方案 2038-W V7 周中风控锁利】{cur['asof_date']}",
            f"触发递进锁利，周频目标由 {wk_prev:.0f}% → {wk_now:.0f}%（即时降险，无需等周一）！",
            f"当前阶段: {ind['wave_stage']}",
        ]
    elif rebal_wk:
        lines = [
            f"【方案 2038-W V7 周度大浪巡检日】{cur['asof_date']}",
            f"周频 2038-W 目标: {p_wk['target_weights']['2038']*100:.0f}%（{ind['wave_stage']}）",
        ]
    elif jt and defense_changed:
        old_b = jt_prev["oil_budget_ratio"] * 100
        new_b = jt["oil_budget_ratio"] * 100
        if new_b > old_b:
            lines = [
                f"🛡️【方案 A × 2038-V7 (Joint-V6) 防御池自动扩充】{cur['asof_date']}",
                f"方案 A ({jt['sa_preset']}) 腾出现金至 {jt['cash_a']*100:.0f}% → 2038 预算上限由 {old_b:.0f}% 自动扩至 {new_b:.0f}%！",
                f"当前 2038-V7 状态: {ind['wave_stage']}（突破H40={ch['high_enter']:.0f} / 离场{exit_lbl}）",
                f"Joint-V6 联合目标 ({jt['profile']['label']}): {_format_alloc_line(jt)}",
            ]
        else:
            lines = [
                f"🔄【方案 A × 2038-V7 (Joint-V6) 防御池自动收缩】{cur['asof_date']}",
                f"方案 A ({jt['sa_preset']}) 恢复进攻 → 2038 预算上限由 {old_b:.0f}% 回落至 {new_b:.0f}%（零强卖方案 A）。",
                f"Joint-V6 联合目标 ({jt['profile']['label']}): {_format_alloc_line(jt)}",
            ]
    elif jt and sa_rebal:
        lines = [
            f"🧭【方案 A × 2038-V7 (Joint-V6) 方案 A 切片 {jt['sa_tranche']} 调仓日】{cur['asof_date']}",
            f"今日仅方案 A ({jt['sa_preset']}) 调仓，2038-V7 维持 {ind['wave_stage']}（无需额外操作 2038）",
            f"Joint-V6 同户目标 ({jt['profile']['label']}): {_format_alloc_line(jt)}",
        ]
    elif sa_stale_outage and (jt or sa_prev_today):
        ref = jt or sa_prev_today
        lines = [
            f"⚠️【方案 A × 2038-V7 (Joint-V6) 跨源数据滞后提醒】{cur['asof_date']}",
            f"⚠️ 方案 A 公开信号已滞后 {ref['sa_behind']} 个交易日（最新 {ref['sa_asof']}），请检查 scheme-a-signal 定时任务！",
        ]
    elif sa_error:
        lines = [
            f"⚠️【方案 A × 2038-V7 (Joint-V6) 跨源拉取异常】{cur['asof_date']}（今日 2038-Std 维持 {w_now:.0f}%）",
        ]
    else:
        lines = [f"【方案 2038 V7 数据/折溢价提醒】{cur['asof_date']}（今日 2038-Std 目标维持 {w_now:.0f}%）"]

    # 2) Joint-V6 Execution Guardrails & Defense-Pool Overlay (always shown when sa_cur is loaded)
    if jt is not None:
        prof = jt["profile"]
        budget_pct = jt["oil_budget_ratio"] * 100
        oil_joint_pct = jt["oil_target_w"] * 100
        prev_joint_oil_w = jt_prev["oil_target_w"] if jt_prev is not None else jt["oil_prev_target_w"]
        oil_active_trade = (
            rebal_std
            or rebal_sn
            or bool(p_wk.get("emergency_stop"))
            or bool(p_wk.get("risk_trim"))
            or jt["oil_target_w"] > 1e-4
            or prev_joint_oil_w > 1e-4
        )

        # Show concise Joint-V6 summary if not already printed in headline block
        if not (sa_rebal or defense_changed or sa_rebal_blocked or sa_stale_outage):
            exp_note = (
                f"防御池已扩至 {budget_pct:.0f}%（方案 A 现金 {jt['cash_a']*100:.0f}%）"
                if jt["is_defense_expanded"]
                else f"常规油池上限 {budget_pct:.0f}%（方案 A 持仓 {jt['sum_sa_raw']*100:.0f}%）"
            )
            lines.append(f"🔗 Joint-V6 联合映射 ({prof['key']} · {jt['sa_preset']}): {exp_note} → 同户 2038 目标 {oil_joint_pct:.1f}%")
            lines.append(f"🎯 同户 4 资产目标: {_format_alloc_line(jt)}")

        # Strict Zero-Forced-Sell Guardrail whenever 2038 has an active trade on a non-Scheme-A day
        if oil_action and oil_active_trade and not sa_rebal and not (blockers and oil_action):
            next_sa = jt["sa_next_event"]
            next_hint = f"（下次方案 A 调仓: {next_sa['date']} 切片{next_sa['tranche']}）" if next_sa else ""
            lines.append(
                f"🔒 Joint-V6 零强卖护栏: 今日非方案 A 切片日{next_hint}，只用同户闲置现金交易 2038.T，严禁强卖方案 A！"
            )

        # >= 1,500万 JPY Split-Order Liquidity Guardrail for 2038.T
        eff_oil_w = max(jt["oil_target_w"], prev_joint_oil_w)
        if (oil_action or defense_changed or sa_rebal) and eff_oil_w > 1e-4:
            if account_jpy > 0:
                est_pos_jpy = account_jpy * jt["oil_target_w"]
                est_delta_jpy = account_jpy * abs(jt["oil_target_w"] - prev_joint_oil_w)
                trigger_jpy = max(est_pos_jpy, est_delta_jpy)
                if trigger_jpy >= SPLIT_ORDER_THRESHOLD_JPY:
                    batches = 3 if trigger_jpy >= 30_000_000 else 2
                    action_lbl = "卖出清仓" if jt["oil_target_w"] < prev_joint_oil_w - 1e-4 else "买入/持仓"
                    lines.append(
                        f"📦【大额流动性拆单提醒】估算 2038.T {action_lbl}规模约 {trigger_jpy/10000:,.0f} 万円（≥ 1,500 万円），"
                        f"建议在 09:15–11:00 JST 拆 {batches} 批按实时板价挂指値单，严禁一笔成行！"
                    )
            elif jt["oil_target_w"] >= 0.25:
                thresh_man = (SPLIT_ORDER_THRESHOLD_JPY / jt["oil_target_w"]) / 10000.0
                lines.append(
                    f"📦 流动性拆单提示: 本次同户 2038 目标 {oil_joint_pct:.1f}%，若特定口座总资金 ≥ {thresh_man:,.0f} 万円"
                    "（单笔 ≥ 1,500 万円），建议 09:15–11:00 分 2～3 批挂指値单。"
                )

        if jt["sa_behind"] >= 1 and not sa_rebal_blocked and not sa_stale_outage:
            lines.append(f"ℹ️ 方案 A 信号日期: {jt['sa_asof']}（较 2038 滞后 {jt['sa_behind']} 个交易日，属正常跨仓时差）")
        lines += [f"⛔ [方案 A] {b}" for b in sa_blockers]
        lines += [f"⚠️ [方案 A] {w}" for w in jt["sa_warnings"]]

    if sa_error:
        lines.append(f"⚠️ {sa_error}；本次已按纯 2038 模式推送，请在总控台核对方案 A 仓位。")

    lines += [f"⛔ {b}" for b in blockers] + [f"⚠️ {w}" for w in warns]

    derived_cockpit = _derive_cockpit_url(pages_url, cockpit_url)
    if (jt is not None or sa_rebal_blocked or sa_error) and derived_cockpit:
        lines.append(f"🎛️ 打开 Joint-V6 联合实盘总控台: {derived_cockpit}")
    if pages_url:
        lines.append(f"打开手机计算器: {pages_url}")
    return "\n".join(lines)


def build_webhook_payload(hook_url: str, msg: str, title: str = "方案 A × 2038-V7 (Joint-V6) 提醒") -> dict:
    """Build webhook JSON payload compatible with Discord, Slack, Feishu, WeCom, DingTalk, and generic hooks."""
    low = (hook_url or "").lower()
    if "open.feishu.cn" in low or "open.larksuite.com" in low:
        return {"msg_type": "text", "content": {"text": msg}}
    if "qyapi.weixin.qq.com" in low or "oapi.dingtalk.com" in low:
        return {"msgtype": "text", "text": {"content": msg}}
    return {"content": msg, "text": msg, "msgtype": "text", "title": title}


def _load_json_if_exists(path_str: str | None) -> dict | None:
    if not path_str:
        return None
    p = Path(path_str)
    if p.exists() and p.stat().st_size > 0:
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def _parse_account_jpy(raw: str | None) -> float:
    txt = (raw or "").replace(",", "").replace("_", "").strip()
    if not txt:
        return 0.0
    try:
        return max(0.0, float(txt))
    except ValueError:
        return 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Send Scheme 2038-V7 + Scheme A Joint-V6 webhook alerts.")
    ap.add_argument("--current", required=True, help="Current oil-2038 signal_latest.json")
    ap.add_argument("--previous", help="Previous oil-2038 signal_latest.json")
    ap.add_argument("--sa-url", default=(os.environ.get("SCHEME_A_URL") or DEFAULT_SA_URL), help="Scheme A public JSON URL (or 'off')")
    ap.add_argument("--sa-file", help="Optional local Scheme A JSON file (skips network fetch)")
    ap.add_argument("--sa-prev-file", help="Optional previous Scheme A snapshot JSON for transition & deduplication")
    ap.add_argument("--sa-state-out", help="Optional path to persist sanitized Scheme A snapshot when fetched")
    ap.add_argument("--joint-profile", default=(os.environ.get("JOINT_PROFILE") or "V6_80"), help="V6_80 or V6_85")
    ap.add_argument("--sa-preset", default=(os.environ.get("SCHEME_A_PRESET") or "A_1579"), help="A_1579, A_1458, or C_1321")
    ap.add_argument("--account-jpy", type=float, default=_parse_account_jpy(os.environ.get("ACCOUNT_JPY")), help="Optional total account JPY for exact >= 15M split alert")
    ap.add_argument("--pages-url", default=(os.environ.get("PAGES_URL") or ""), help="Oil PWA URL")
    ap.add_argument("--cockpit-url", default=(os.environ.get("COCKPIT_URL") or ""), help="Joint-V6 cockpit URL")
    ap.add_argument("--dry-run", action="store_true", help="Print notification text without sending webhook")
    a = ap.parse_args()

    cur = json.loads(Path(a.current).read_text(encoding="utf-8"))
    prev = _load_json_if_exists(a.previous)

    sa_cur = None
    sa_err = None
    if a.sa_file:
        sa_cur = _load_json_if_exists(a.sa_file)
        if sa_cur is None:
            sa_err = f"本地方案 A 信号文件不存在或为空: {a.sa_file}"
    else:
        sa_cur, sa_err = fetch_scheme_a_signal(a.sa_url)

    sa_prev = _load_json_if_exists(a.sa_prev_file)

    if sa_cur is not None and a.sa_state_out:
        out_p = Path(a.sa_state_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        snap = sanitize_sa_snapshot(sa_cur, source_url=a.sa_file or a.sa_url)
        out_p.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pages_url = a.pages_url or DEFAULT_PAGES_URL
    msg = build_message(
        cur,
        prev,
        pages_url,
        sa_cur=sa_cur,
        sa_prev=sa_prev,
        sa_error=sa_err,
        joint_profile=a.joint_profile,
        sa_preset=a.sa_preset,
        account_jpy=a.account_jpy,
        cockpit_url=a.cockpit_url,
    )
    hook = os.environ.get("NOTIFY_WEBHOOK", "")
    if msg is None:
        print("Nothing new to notify.")
    elif a.dry_run:
        print(msg)
    elif not hook:
        print("::warning::NOTIFY_WEBHOOK 未设置，下面这条提醒没有发出去：" + msg.replace("\n", " / "))
    else:
        title = "方案 A × 2038-V7 (Joint-V6) 联合提醒" if sa_cur is not None else "方案2038 V7 提醒"
        body = json.dumps(build_webhook_payload(hook, msg, title=title), ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            hook,
            data=body,
            headers={"Content-Type": "application/json", "User-Agent": "oil-2038-signal"},
        )
        urllib.request.urlopen(req, timeout=15)
        print("Notification sent.")


if __name__ == "__main__":
    main()
