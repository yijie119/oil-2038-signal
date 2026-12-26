"""Send one webhook message per event: signal flip, rebalance day, blocked signal, or data/NAV warning."""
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
    p_ds = cur["presets"]["OIL_DUAL"]

    rebal_std = p_std["is_rebal_today"]
    rebal_wk = p_wk["is_rebal_today"]
    rebal_ds = p_ds["is_rebal_today"]
    blockers = p_std.get("blockers", [])
    warns = cur.get("warnings", [])

    if not (rebal_std or rebal_wk or rebal_ds or blockers or warns):
        return None

    def key(s: dict):
        q = s["presets"]["OIL_STD"]
        return (
            s["asof_date"],
            q["is_rebal_today"],
            q["target_weights"],
            s["presets"]["OIL_WEEKLY"]["is_rebal_today"],
            s["presets"]["OIL_DUAL"]["is_rebal_today"],
            q.get("blockers", []),
            s.get("warnings", []),
        )

    if prev is not None and key(prev) == key(cur):
        return None

    w_now = p_std["target_weights"]["2038"] * 100
    w_prev = p_std["prev_target_weights"]["2038"] * 100
    ind = p_std["live_indicators"]
    mac_s = "开" if ind["engine_mac"]["on"] else "关"
    don_s = "开" if ind["engine_donch"]["on"] else "关"

    if blockers and (rebal_std or rebal_wk or rebal_ds):
        lines = [f"【方案 2038 信号异常】{cur['asof_date']}", "⛔ 信号日收盘价不完整，请先不要下单"]
    elif rebal_std:
        lines = [
            f"【方案 2038-Std 信号切换 · 调仓提醒】{cur['asof_date']}",
            f"2038.T 目标仓位: {w_prev:.0f}% → {w_now:.0f}%（现金 {p_std['target_cash']*100:.0f}%）",
            f"双引擎: MAC(10/30)={mac_s} | Donchian(20/10)={don_s}",
        ]
    elif rebal_wk or rebal_ds:
        tags = []
        if rebal_wk:
            tags.append(f"周频 2038-W 目标 {p_wk['target_weights']['2038']*100:.0f}%")
        if rebal_ds:
            tags.append(f"双切片 2038-DS 目标 {p_ds['target_weights']['2038']*100:.1f}%")
        lines = [f"【方案 2038 定期调仓日】{cur['asof_date']}", "；".join(tags)]
    else:
        lines = [f"【方案 2038 数据/折溢价提醒】{cur['asof_date']}（今日 2038-Std 目标维持 {w_now:.0f}%）"]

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
        body = json.dumps({"content": msg, "text": msg, "msgtype": "text", "title": "方案2038 提醒"}).encode()
        req = urllib.request.Request(hook, data=body, headers={"Content-Type": "application/json", "User-Agent": "oil-2038-signal"})
        urllib.request.urlopen(req, timeout=15)
        print("Notification sent.")


if __name__ == "__main__":
    main()
