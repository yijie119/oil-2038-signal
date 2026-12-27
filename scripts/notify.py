"""Send one webhook message per event: Wave-3/5 signal flip, weekly rebalance day, blocked signal, or NAV warning."""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path


def build_message(cur: dict, prev: dict | None, pages_url: str = "") -> str | None:
    """Return notification text, or None when nothing actionable changed since the previous signal."""
    p_std = cur["presets"]["OIL_STD"]
    p_wk = cur["presets"]["OIL_WEEKLY"]
    p_sn = cur["presets"]["OIL_SNIPER"]

    rebal_std = p_std["is_rebal_today"]
    rebal_sn = p_sn["is_rebal_today"]
    rebal_wk = p_wk["is_rebal_today"]
    blockers = p_std.get("blockers", [])
    warns = cur.get("warnings", [])

    if not (rebal_std or rebal_sn or rebal_wk or blockers or warns):
        return None

    def key(s: dict):
        q = s["presets"]["OIL_STD"]
        return (
            s["asof_date"],
            q["is_rebal_today"],
            q["target_weights"],
            s["presets"]["OIL_SNIPER"]["is_rebal_today"],
            s["presets"]["OIL_SNIPER"]["target_weights"],
            s["presets"]["OIL_WEEKLY"]["is_rebal_today"],
            s["presets"]["OIL_WEEKLY"].get("emergency_stop", False),
            s["presets"]["OIL_WEEKLY"].get("risk_trim", False),
            q.get("blockers", []),
            s.get("warnings", []),
        )

    if prev is not None and key(prev) == key(cur):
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

    if blockers and (rebal_std or rebal_sn or rebal_wk):
        lines = [f"【方案 2038 V7 信号异常】{cur['asof_date']}", "⛔ 信号日收盘价不完整，请先不要下单"]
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
    else:
        lines = [f"【方案 2038 V7 数据/折溢价提醒】{cur['asof_date']}（今日 2038-Std 目标维持 {w_now:.0f}%）"]

    lines += [f"⛔ {b}" for b in blockers] + [f"⚠️ {w}" for w in warns]
    if pages_url:
        lines.append(f"打开手机计算器: {pages_url}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", required=True)
    ap.add_argument("--previous")
    a = ap.parse_args()
    cur = json.loads(Path(a.current).read_text(encoding="utf-8"))
    prev = None
    if a.previous and Path(a.previous).exists() and Path(a.previous).stat().st_size:
        prev = json.loads(Path(a.previous).read_text(encoding="utf-8"))
    msg = build_message(cur, prev, os.environ.get("PAGES_URL", ""))
    hook = os.environ.get("NOTIFY_WEBHOOK", "")
    if msg is None:
        print("Nothing new to notify.")
    elif not hook:
        print("::warning::NOTIFY_WEBHOOK 未设置，下面这条提醒没有发出去：" + msg.replace("\n", " / "))
    else:
        body = json.dumps({"content": msg, "text": msg, "msgtype": "text", "title": "方案2038 V7 提醒"}).encode()
        req = urllib.request.Request(hook, data=body, headers={"Content-Type": "application/json", "User-Agent": "oil-2038-signal"})
        urllib.request.urlopen(req, timeout=15)
        print("Notification sent.")


if __name__ == "__main__":
    main()
