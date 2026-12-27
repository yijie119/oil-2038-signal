#!/usr/bin/env python3
"""Terminal CLI calculator for Scheme 2038 V2 (Wave-3/Wave-5 2038.T Crude Oil 2x Bull ETN).

Examples:
  # 1) Initial 1,000,000 JPY build (default preset: OIL_STD)
  python scripts/signal_cli.py --cash 1000000 --init

  # 2) Existing position rebalance check (e.g., 180 units @ avg 2,500 JPY + 500,000 JPY cash)
  python scripts/signal_cli.py --pos 180 --avg-cost 2500 --cash 500000

  # 3) High-conviction Wave-3/5 Sniper preset
  python scripts/signal_cli.py --preset OIL_SNIPER --cash 1000000 --init

  # 4) Offline test using research/data cache
  python scripts/signal_cli.py --offline-dir research/data --cash 1000000 --init
"""
from __future__ import annotations

import argparse
import math
import sys
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "research")]

import backtest as bt  # noqa: E402
import update_signal as u  # noqa: E402


def jpx_tick_1lot(price: float) -> float:
    """JPX ETF/ETN tick size for 1-unit lot issues (minimum 1 JPY since 2025-05-07)."""
    if price <= 10000:
        return 1.0
    if price <= 30000:
        return 5.0
    if price <= 100000:
        return 10.0
    if price <= 300000:
        return 50.0
    return 100.0


def round_tick(price: float, direction: str = "up") -> int:
    tick = jpx_tick_1lot(price)
    if direction == "up":
        return int(math.ceil(price / tick - 1e-9) * tick)
    return int(math.floor(price / tick + 1e-9) * tick)


def main() -> None:
    ap = argparse.ArgumentParser(description="方案 2038 V7（均线共振 + 对称包络 + 周频日度全风控）日本特定口座实盘信号与下单清单 CLI")
    ap.add_argument("--preset", choices=list(u.PRESET_SPECS), default="OIL_STD", help="策略版本（默认 OIL_STD）")
    ap.add_argument("--cash", type=float, default=1_000_000.0, help="当前现金 / 買付余力（円）")
    ap.add_argument("--deposit", type=float, default=0.0, help="本次追加本金（円）")
    ap.add_argument("--pos", type=int, default=0, help="当前持有 2038.T 口数（1口起）")
    ap.add_argument("--avg-cost", type=float, default=0.0, help="特定口座平均取得単価（円，用于估算20.315%预扣税）")
    ap.add_argument("--price", type=float, default=0.0, help="手动指定实时板价（円，留空则用最新收盘价）")
    ap.add_argument("--limit-pct", type=float, default=0.01, help="买单指値上浮比例（默认 0.01 即 +1.0%）")
    ap.add_argument("--init", action="store_true", help="首次建仓（忽略 8% 缓冲带）")
    ap.add_argument("--force", action="store_true", help="非调仓日也强制试算下单清单")
    ap.add_argument("--asof", type=str, default=None, help="指定 JST 日期 YYYY-MM-DD")
    ap.add_argument("--offline-dir", type=str, default=None, help="离线调试目录（如 research/data）")
    args = ap.parse_args()

    asof_date = date.fromisoformat(args.asof) if args.asof else datetime.now(u.JST).date()
    offline_dir = Path(args.offline_dir) if args.offline_dir else None
    payload = u.build_payload(asof_date, offline_dir)

    p = payload["presets"][args.preset]
    lp = payload["latest_prices"]["2038"]
    px = args.price if args.price > 0 else lp["price"]
    tw = p["target_weights"]["2038"]
    ind = p["live_indicators"]
    hl, ma, ch, clx, cyc = ind["engine_hl"], ind["engine_ma"], ind["channel"], ind["climax"], ind["cycle"]
    sup = ind.get("super_climax", {"threshold": 1.60, "trigger_px": clx["sma60"] * 1.60, "active": False})

    print("=" * 78)
    print(f"  {p['label']}")
    print(f"  基准日期: {payload['asof_date']} ({payload['calendar']['today_weekday']}) | 东京收盘: {payload['last_tokyo_date']} | 官方NAV: {payload['official_nav_date']}")
    print("=" * 78)
    prem = lp["nav_premium_pct"]
    prem_txt = f"{prem*100:+.2f}%" if prem is not None else "N/A"
    print(f"  2038.T 参考板价: {px:,.0f} 円 (官方NAV: {lp['official_nav']} 円, 折溢价: {prem_txt})")
    print(f"  当前周期阶段: {ind['wave_stage']} (阶段系数 {ind['phase_scale']:.2f}x)")
    if p.get("emergency_stop"):
        print("  🚨 周频逆指値急救止损已触发（跌破 L10/L5），今日须立即清仓至 0%！")
    elif p.get("risk_trim"):
        print(f"  ⚡ 周频周中风控锁利已触发，今日即刻减仓至 {tw*100:.1f}%（无需等周一）！")
    print(
        f"  引擎 A · 结构大浪 HL(40/100): {'[持仓]' if hl['on'] else '[空仓]'} "
        f"(门控{'亮✓' if hl['gate_on'] else '暗✕'}: 40d低={hl['min_recent']:.0f} vs 前100d低={hl['min_prior']:.0f})"
    )
    print(
        f"  引擎 B · 周期大浪 SMA(20>100): {'[持仓]' if ma['on'] else '[空仓]'} "
        f"(门控{'亮✓' if ma['gate_on'] else '暗✕'}: SMA20={ma['sma_fast']:.1f} vs SMA100={ma['sma_slow']:.1f})"
    )
    print(
        f"  突破与离场线: 40日高点={ch['high_enter']:.0f} ({ch['dist_high_pct']*100:+.1f}%) | "
        f"当前离场线 L{ch['active_exit_window']}={ch['active_exit_px']:.0f}"
    )
    eff_th = clx.get("eff_threshold", clx["threshold"])
    cap_th = clx.get("cap_threshold", 1.35)
    lo_tag = " 🟡熊反70%" if cyc.get("below_sma200") else (" 🔵高位70%" if cyc["active"] else "")
    print(
        f"  V7 对称包络风控: 周期海拔={cyc['ratio_to_sma200']:.2f}x (<1.00x或>{cyc['threshold']:.2f}x→70%{lo_tag}) | "
        f"大5浪={clx['ratio_to_sma60']:.2f}x (动阈 {eff_th:.2f}x/顶{cap_th:.2f}x→50%{' 🔥' if clx['active'] else ''} | "
        f"战飙 {sup['threshold']:.2f}x={sup['trigger_px']:.0f}円→25%{' 🌋四分锁利!' if sup['active'] else ''})"
    )
    print(f"  目标仓位: 2038.T = {tw*100:.1f}%  |  日元现金 = {p['target_cash']*100:.1f}%")
    if p["blockers"]:
        print("\n  ⛔ 信号受阻（请勿下单）:")
        for b in p["blockers"]:
            print(f"     - {b}")
        return
    for w in payload["warnings"]:
        print(f"  ⚠️  {w}")

    eff_cash = max(0.0, args.cash) + max(0.0, args.deposit)
    cur_val = args.pos * px
    total_eq = eff_cash + cur_val
    cur_w = cur_val / total_eq if total_eq > 0 else 0.0
    print(f"\n  账户估值: 总权益 {total_eq:,.0f} 円 (持仓 {args.pos} 口 = {cur_val:,.0f} 円 [{cur_w*100:.1f}%], 可用现金 {eff_cash:,.0f} 円)")

    should_act = p["is_rebal_today"] or args.init or args.force or args.deposit > 0
    if not should_act:
        print(f"\n  ✓ 今日无需操作（下次检查：{p['next_rebal']['next_rebal_date']} · {p['next_rebal']['next_rebal_label']}）")
        print("    如需试算请加 --force 或 --init。")
        return

    def tax_of(sell_u: float) -> float:
        if args.avg_cost <= 0:
            return 0.0
        pnl = sell_u * (px - args.avg_cost)
        return max(0.0, pnl * bt.TAX_RATE)

    sell_u, buy_u = bt.plan_single_asset(
        target_w=tw,
        pos=float(args.pos),
        px=px,
        cash=eff_cash,
        tax_of=tax_of,
        band=u.DRIFT_BAND,
        cost=0.0,
        lot=1,
        is_init=args.init,
    )
    sell_q, buy_q = int(round(sell_u)), int(round(buy_u))

    print("\n  📋 建议下单清单（特定口座・現物・09:15–11:00 JST 挂指値，绝不用成行）:")
    if sell_q == 0 and buy_q == 0:
        print("     ✓ 目标空仓 / 偏离在 8% 缓冲带内 / 不足 1 口，本次无需下单。")
    elif sell_q > 0:
        lim = round_tick(px * 0.995, "down")
        gross = sell_q * px
        est_tax = tax_of(sell_q)
        print(f"     【卖单】現物売 2038.T {sell_q:,} 口 | 参考指値 {lim:,} 円 | 预估回款 {gross:,.0f} 円 (预估税 {est_tax:,.0f} 円)")
    elif buy_q > 0:
        lim = round_tick(px * (1.0 + args.limit_pct), "up")
        buy_q = min(buy_q, int(eff_cash // lim))
        print(f"     【买单】現物買 2038.T {buy_q:,} 口 | 建议指値 {lim:,} 円 (+{args.limit_pct*100:.1f}%) | 预估约定 {buy_q*px:,.0f} 円 (余力拘束 {buy_q*lim:,.0f} 円)")

    proj_pos = args.pos - sell_q + buy_q
    proj_cash = eff_cash + sell_q * px - (tax_of(sell_q) if sell_q > 0 else 0.0) - buy_q * px
    proj_eq = proj_cash + proj_pos * px
    print(f"  成交后预计: 2038.T {proj_pos:,} 口 ({(proj_pos*px/proj_eq*100) if proj_eq > 0 else 0:.1f}%), 日元现金约 {proj_cash:,.0f} 円")


if __name__ == "__main__":
    main()
