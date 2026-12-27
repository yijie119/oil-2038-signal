#!/usr/bin/env python3
"""Generate a visual-first 1-page A4 executive summary poster (PNG 1654x2339 @ 200 DPI + A4 PDF) for Scheme 2038 V7.

Design goal: "A4 1页 · 字少图多 · 让人一目了然" — real backtest data plotted as crisp inline SVGs,
minimal punchy labels, zero dense prose paragraphs.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research")]

import backtest as bt  # noqa: E402
from redteam import FULL_START, METRICS_END, OOS_START  # noqa: E402

OUT_PNG = ROOT / "reports" / "方案2038_V7_一页A4总览.png"
OUT_PDF = ROOT / "reports" / "方案2038_V7_一页A4总览.pdf"
SUMMARY_JSON = ROOT / "research" / "redteam_summary.json"


def _svg_equity_chart(curves: dict[str, pd.Series]) -> str:
    """Crisp inline SVG log-scale 12.6y equity comparison chart."""
    W, H = 458, 236
    padL, padR, padT, padB = 34, 74, 16, 22
    idx = curves["OIL_STD"].index
    n_all = len(idx)
    step = max(1, n_all // 240)
    pick = sorted(set(list(range(0, n_all, step)) + [n_all - 1]))

    log_lo, log_hi = math.log10(0.8), math.log10(1400.0)
    x_of = lambda i: padL + (i / (n_all - 1)) * (W - padL - padR)
    y_of = lambda v: padT + (1.0 - (math.log10(max(v, 0.8)) - log_lo) / (log_hi - log_lo)) * (H - padT - padB)

    parts: list[str] = []
    # Crisis shading
    for s_dt, e_dt, lbl, dx_lbl in [
        ("2014-06-15", "2016-02-12", "14-16油崩", 0.0),
        ("2020-01-06", "2020-05-29", "20负油价", -6.0),
    ]:
        i0 = int(idx.searchsorted(pd.Timestamp(s_dt)))
        i1 = int(idx.searchsorted(pd.Timestamp(e_dt)))
        x0, x1 = x_of(i0), x_of(i1)
        parts.append(f'<rect x="{x0:.1f}" y="{padT}" width="{max(2.0, x1-x0):.1f}" height="{H-padT-padB}" fill="#fee2e2" opacity="0.52"/>')
        parts.append(f'<text x="{(x0+x1)/2 + dx_lbl:.1f}" y="{H-padB-4}" text-anchor="middle" font-size="7.2" fill="#991b1b" font-weight="700">{lbl}</text>')

    # Horizontal grid + y labels (万円)
    for yv in (1, 10, 50, 100, 300, 1000):
        yy = y_of(yv)
        sw = "1.0" if yv == 100 else "0.6"
        col = "#94a3b8" if yv == 100 else "#e2e8f0"
        dash = ' stroke-dasharray="3 2"' if yv == 100 else ""
        parts.append(f'<line x1="{padL}" y1="{yy:.1f}" x2="{W-padR}" y2="{yy:.1f}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        parts.append(f'<text x="{padL-4}" y="{yy+2.6:.1f}" text-anchor="end" font-size="7.5" fill="#64748b">{yv}</text>')

    # OOS split line
    i_oos = int(idx.searchsorted(pd.Timestamp(OOS_START)))
    x_oos = x_of(i_oos)
    parts.append(f'<line x1="{x_oos:.1f}" y1="{padT}" x2="{x_oos:.1f}" y2="{H-padB}" stroke="#334155" stroke-width="0.9" stroke-dasharray="3 2.5"/>')
    parts.append(f'<text x="{x_oos-5:.1f}" y="{padT+9}" text-anchor="end" font-size="7.3" fill="#475569" font-weight="700">← 设计期 14–20</text>')
    parts.append(f'<text x="{x_oos+5:.1f}" y="{padT+9}" text-anchor="start" font-size="7.3" fill="#0f172a" font-weight="800">样本外 21–26 →</text>')

    # X axis year ticks
    for yr in (2015, 2017, 2019, 2021, 2023, 2025):
        ix = int(idx.searchsorted(pd.Timestamp(f"{yr}-01-04")))
        xx = x_of(ix)
        parts.append(f'<text x="{xx:.1f}" y="{H-6}" text-anchor="middle" font-size="7.5" fill="#64748b">{yr}</text>')

    # Curves
    specs = [
        ("BH100", "持有", "#94a3b8", 1.35, ""),
        ("OIL_WEEKLY", "W", "#2563eb", 1.5, ' stroke-dasharray="4 2.5"'),
        ("OIL_SNIPER", "Sniper", "#059669", 1.65, ' stroke-dasharray="2.5 2"'),
        ("OIL_AGG", "Agg", "#dc2626", 1.85, ""),
        ("OIL_STD", "Std", "#d97706", 2.4, ""),
    ]
    end_labels = []
    x_end = x_of(pick[-1])
    for key, name, col, lw, dash in specs:
        vals = (curves[key].iloc[pick] / 1e4).to_numpy(dtype=float)
        pts = " ".join(f"{x_of(i):.1f},{y_of(v):.1f}" for i, v in zip(pick, vals))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{lw}"{dash} stroke-linejoin="round" stroke-linecap="round"/>')
        last_y = y_of(vals[-1])
        parts.append(f'<circle cx="{x_end:.1f}" cy="{last_y:.1f}" r="2.5" fill="{col}"/>')
        lbl = f"{name} {vals[-1]:,.0f}万"
        end_labels.append([last_y, last_y, lbl, col])

    # De-overlap right-end labels cleanly with subtle connectors
    end_labels.sort(key=lambda t: t[0])
    min_gap = 12.2
    for i in range(1, len(end_labels)):
        if end_labels[i][0] - end_labels[i - 1][0] < min_gap:
            end_labels[i][0] = end_labels[i - 1][0] + min_gap
    for ly, orig_y, lbl, col in end_labels:
        if abs(ly - orig_y) > 2.2:
            parts.append(f'<line x1="{x_end+3:.1f}" y1="{orig_y:.1f}" x2="{W-padR+5:.1f}" y2="{ly:.1f}" stroke="{col}" stroke-width="0.7" opacity="0.55"/>')
        parts.append(f'<text x="{W-padR+7}" y="{ly+2.8:.1f}" font-size="7.7" font-weight="800" fill="{col}">{lbl}</text>')

    return f'<svg viewBox="0 0 {W} {H}" width="100%" style="display:block;">{"".join(parts)}</svg>'


def _svg_frontier_chart(res: dict[str, bt.Result]) -> str:
    """Crisp inline SVG V1 -> V7 Risk-Return Frontier with collision-free labels."""
    W, H = 310, 236
    padL, padR, padT, padB = 30, 12, 16, 26
    x_min, x_max = 38.0, 4.5  # inverted: right = safer, extra breathing room right of -10%
    y_min, y_max = 7.5, 22.8
    x_of = lambda mdd: padL + ((x_min - mdd) / (x_min - x_max)) * (W - padL - padR)
    y_of = lambda cagr: padT + (1.0 - (cagr - y_min) / (y_max - y_min)) * (H - padT - padB)

    parts: list[str] = []
    # Golden corner highlight (MDD <= 15%, CAGR >= 12%)
    gx0, gy0 = x_of(15.0), y_of(22.8)
    gx1, gy1 = x_of(4.5), y_of(12.0)
    parts.append(f'<rect x="{gx0:.1f}" y="{gy0:.1f}" width="{gx1-gx0:.1f}" height="{gy1-gy0:.1f}" fill="#ecfdf5" opacity="0.7" rx="5"/>')
    parts.append(f'<text x="{(gx0+gx1)/2:.1f}" y="{gy0+11:.1f}" text-anchor="middle" font-size="7.1" fill="#047857" font-weight="800">★ V7 黄金区 (Sh≥1.01)</text>')

    # Grid
    for yv in (10, 14, 18, 22):
        yy = y_of(yv)
        parts.append(f'<line x1="{padL}" y1="{yy:.1f}" x2="{W-padR}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.6"/>')
        parts.append(f'<text x="{padL-4}" y="{yy+2.5:.1f}" text-anchor="end" font-size="7.4" fill="#64748b">{yv}%</text>')
    for xv in (35, 25, 15, 10):
        xx = x_of(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{padT}" x2="{xx:.1f}" y2="{H-padB}" stroke="#e2e8f0" stroke-width="0.6"/>')
        parts.append(f'<text x="{xx:.1f}" y="{H-13}" text-anchor="middle" font-size="7.4" fill="#64748b">-{xv}%</text>')
    parts.append(f'<text x="{(padL+W-padR)/2:.1f}" y="{H-3}" text-anchor="middle" font-size="7.3" fill="#475569" font-weight="700">最大回撤（越靠右越安全 →）</text>')

    # Evolution path V1 -> V2 -> V5 -> V6 -> V7
    path_keys = ["V1_STD", "V2_STD", "V5_STD", "V6_STD", "OIL_STD"]
    p_coords = [(x_of(abs(res[k].maxdd() * 100)), y_of(res[k].cagr() * 100)) for k in path_keys]
    for (x1, y1), (x2, y2), col, dash in [
        (p_coords[0], p_coords[1], "#94a3b8", ' stroke-dasharray="3 2"'),
        (p_coords[1], p_coords[2], "#9333ea", ""),
        (p_coords[2], p_coords[3], "#0f766e", ""),
        (p_coords[3], p_coords[4], "#d97706", ""),
    ]:
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="1.8"{dash}/>')

    # Soft halo around flagship V7 Std
    s_cx, s_cy = x_of(abs(res["OIL_STD"].maxdd() * 100)), y_of(res["OIL_STD"].cagr() * 100)
    parts.append(f'<circle cx="{s_cx:.1f}" cy="{s_cy:.1f}" r="9.5" fill="#d97706" opacity="0.18"/>')

    # (key, label, color, radius, dx, dy, anchor, draw_leader)
    dots = [
        ("V1_STD", "V1", "#7c3aed", 3.5, 0, -9, "middle", False),
        ("V2_STD", "V2", "#0284c7", 3.5, 0, 13, "middle", False),
        ("V5_STD", "V5", "#9333ea", 4.0, -8, 3, "end", False),
        ("V6_STD", "V6", "#0f766e", 4.0, -9, -15, "end", True),
        ("OIL_STD", "V7 Std ★", "#d97706", 5.6, 8, 3, "start", False),
        ("OIL_WEEKLY", "V7 W", "#2563eb", 4.2, 0, 14, "middle", False),
        ("OIL_SNIPER", "V7 Sniper", "#059669", 4.4, 8, 3, "start", False),
        ("OIL_AGG", "V7 Agg", "#dc2626", 4.8, 8, 3, "start", False),
    ]
    for k, lbl, col, r, dx, dy, anchor, leader in dots:
        cx, cy = x_of(abs(res[k].maxdd() * 100)), y_of(res[k].cagr() * 100)
        if leader:
            parts.append(f'<line x1="{cx-2:.1f}" y1="{cy-3:.1f}" x2="{cx+dx+1:.1f}" y2="{cy+dy+3:.1f}" stroke="{col}" stroke-width="0.9" opacity="0.7"/>')
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" stroke="#fff" stroke-width="1.2"/>')
        parts.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anchor}" font-size="7.7" font-weight="800" fill="{col}">{lbl}</text>')

    return f'<svg viewBox="0 0 {W} {H}" width="100%" style="display:block;">{"".join(parts)}</svg>'


def _svg_envelope_diagram() -> str:
    """Pure visual staircase/elevation diagram of V7 Symmetric SMA200 Envelope + 4-Phase Harvest."""
    W, H = 776, 164
    stages = [
        ("休眠空仓", "0%", 0, "#94a3b8", "#f8fafc", "74% 天数拿现金", "等 HL(40/100) 或", "SMA(20>100)+破40高"),
        ("阶段0 · 熊反试探", "70%", 70, "#0d9488", "#f0fdfa", "V7 下包络", "< 1.00×SMA200", "防大1浪假突破 · L10"),
        ("阶段1 · 大3浪甜区", "100%", 100, "#d97706", "#fffbeb", "主升满格", "1.00~1.75×SMA200", "吃满主升大浪 · L10"),
        ("阶段2 · 高位降速", "70%", 70, "#2563eb", "#eff6ff", "对称上包络", "> 1.75×SMA200", "超级周期高位 · L10"),
        ("阶段3 · 大5浪锁半", "50%", 50, "#dc2626", "#fef2f2", "波动自适应", "> 1.38~1.55×SMA60", "自动半仓锁利 · 切L5"),
        ("阶段4 · 极端战飙", "25%", 25, "#7c3aed", "#f5f3ff", "锁75%现金", "> 1.60×SMA60", "俄乌/战飙落袋 · 切L5"),
    ]
    parts: list[str] = []
    bw = 114
    gap = 15
    x0 = 8
    base_y = 116
    max_h = 66

    for idx, (title, pct, val, col, bg, tag, cond, foot) in enumerate(stages):
        x = x0 + idx * (bw + gap)
        bh = max(16, int(max_h * val / 100.0)) if val > 0 else 22
        y = base_y - bh
        parts.append(f'<rect x="{x}" y="6" width="{bw}" height="152" rx="9" fill="{bg}" stroke="{col}" stroke-width="1.25"/>')
        parts.append(f'<rect x="{x+7}" y="12" width="{bw-14}" height="16" rx="4" fill="{col}"/>')
        parts.append(f'<text x="{x+bw/2}" y="23" text-anchor="middle" font-size="8.0" font-weight="800" fill="#fff">{title}</text>')

        bar_x = x + 22
        bar_w = bw - 44
        if val > 0:
            parts.append(f'<rect x="{bar_x}" y="{y}" width="{bar_w}" height="{bh}" rx="5" fill="{col}" opacity="0.90"/>')
            parts.append(f'<text x="{x+bw/2}" y="{y+bh/2+4.2:.1f}" text-anchor="middle" font-size="13.5" font-weight="900" fill="#fff">{pct}</text>')
        else:
            parts.append(f'<rect x="{bar_x}" y="{y}" width="{bar_w}" height="{bh}" rx="5" fill="#cbd5e1"/>')
            parts.append(f'<text x="{x+bw/2}" y="{y+15}" text-anchor="middle" font-size="12.5" font-weight="900" fill="#475569">0%</text>')

        # Micro-tag cleanly above every bar (including 100%!)
        parts.append(f'<text x="{x+bw/2}" y="{y-5}" text-anchor="middle" font-size="7.5" font-weight="800" fill="{col}">{tag}</text>')

        parts.append(f'<text x="{x+bw/2}" y="132" text-anchor="middle" font-size="7.7" font-weight="800" fill="#0f172a">{cond}</text>')
        parts.append(f'<text x="{x+bw/2}" y="146" text-anchor="middle" font-size="7.1" fill="#475569">{foot}</text>')

        if idx < len(stages) - 1:
            ax = x + bw + 3
            parts.append(f'<path d="M{ax} 80 L{ax+9} 80 M{ax+6} 76.5 L{ax+9.5} 80 L{ax+6} 83.5" stroke="#94a3b8" stroke-width="1.6" fill="none" stroke-linecap="round"/>')

    return f'<svg viewBox="0 0 {W} {H}" width="100%" style="display:block;">{"".join(parts)}</svg>'


def _svg_synergy_chart(syn: dict) -> str:
    """Visual comparison of 100% Scheme A vs 80/20 V7 Std & Agg (2022 bear flip + Sharpe + MDD)."""
    W, H = 248, 194
    rows_std = {r["oil_pct"]: r for r in syn["std_2014_2026"]["rows"]}
    rows_agg = {r["oil_pct"]: r for r in syn["agg_2014_2026"]["rows"]}
    r0 = rows_std[0]
    r20s = rows_std[20]
    r20a = rows_agg[20]

    parts: list[str] = []
    parts.append('<rect x="2" y="2" width="244" height="25" rx="6" fill="#eff6ff" stroke="#bfdbfe"/>')
    parts.append('<text x="124" y="17.5" text-anchor="middle" font-size="8.6" font-weight="800" fill="#1e3a8a">日相关仅 +0.063 · 危机期相关 +0.040</text>')

    items = [
        ("100% 方案 A", r0["cagr"], r0["maxdd"], r0["sharpe"], r0["ret_2022"], "#64748b"),
        ("80%A + 20% Std", r20s["cagr"], r20s["maxdd"], r20s["sharpe"], r20s["ret_2022"], "#d97706"),
        ("80%A + 20% Agg", r20a["cagr"], r20a["maxdd"], r20a["sharpe"], r20a["ret_2022"], "#dc2626"),
    ]
    # Section 1: 2022 Inflation Bear Market Flip
    parts.append('<text x="4" y="44" font-size="8.3" font-weight="800" fill="#0f172a">2022 通胀熊市实测（负转正）</text>')
    zx = 140
    parts.append(f'<text x="{zx}" y="44" text-anchor="middle" font-size="7.0" font-weight="700" fill="#94a3b8">0%</text>')
    parts.append(f'<line x1="{zx}" y1="48" x2="{zx}" y2="112" stroke="#94a3b8" stroke-width="1"/>')
    for i, (lbl, cagr, mdd, sh, r22, col) in enumerate(items):
        y = 53 + i * 20
        parts.append(f'<text x="4" y="{y+10}" font-size="7.8" font-weight="700" fill="#334155">{lbl}</text>')
        bw = abs(r22) * 5.6
        if r22 < 0:
            parts.append(f'<rect x="{zx-bw:.1f}" y="{y+1}" width="{bw:.1f}" height="12.5" rx="3" fill="#ef4444"/>')
            parts.append(f'<text x="{zx-bw-4:.1f}" y="{y+10}" text-anchor="end" font-size="7.8" font-weight="800" fill="#dc2626">{r22:+.1f}%</text>')
        else:
            parts.append(f'<rect x="{zx}" y="{y+1}" width="{bw:.1f}" height="12.5" rx="3" fill="#10b981"/>')
            parts.append(f'<text x="{zx+bw+4:.1f}" y="{y+10}" font-size="7.8" font-weight="800" fill="#047857">{r22:+.1f}%</text>')

    # Section 2: Sharpe & MDD compact visual comparison
    parts.append('<text x="4" y="131" font-size="8.3" font-weight="800" fill="#0f172a">组合夏普跃迁 &amp; 回撤压缩</text>')
    for i, (lbl, cagr, mdd, sh, r22, col) in enumerate(items):
        y = 138 + i * 19
        parts.append(f'<text x="4" y="{y+10}" font-size="7.6" font-weight="700" fill="#334155">{lbl}</text>')
        sw = (sh / 1.2) * 84
        parts.append(f'<rect x="86" y="{y+2}" width="84" height="10.5" rx="3" fill="#f1f5f9"/>')
        parts.append(f'<rect x="86" y="{y+2}" width="{sw:.1f}" height="10.5" rx="3" fill="{col}"/>')
        parts.append(f'<text x="174" y="{y+10}" font-size="7.7" font-weight="800" fill="{col}">Sh {sh:.2f} | {mdd:.1f}%</text>')

    return f'<svg viewBox="0 0 {W} {H}" width="100%" style="display:block;">{"".join(parts)}</svg>'


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<style>
  @page { size: A4 portrait; margin: 0; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 827px; height: 1170px; overflow: hidden; background: #f8fafc;
    font-family: "Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", sans-serif;
    color: #0f172a; -webkit-font-smoothing: antialiased;
  }
  .page {
    width: 827px; height: 1170px; padding: 14px 18px 12px;
    display: flex; flex-direction: column; justify-content: space-between; gap: 11px;
    background: #f8fafc;
  }

  /* HERO HEADER */
  .hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 58%, #9a3412 100%);
    color: #fff; border-radius: 12px; padding: 13px 16px 12px;
    box-shadow: 0 5px 14px rgba(15,23,42,0.16);
  }
  .hero-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
  .hero h1 { font-size: 21px; font-weight: 900; letter-spacing: 0.4px; }
  .hero .sub { font-size: 9.7px; color: #fde68a; margin-top: 2px; font-weight: 600; }
  .hero-pills { display: flex; gap: 6px; }
  .hpill {
    background: rgba(255,255,255,0.13); border: 1px solid rgba(255,255,255,0.24);
    border-radius: 99px; padding: 3px 9px; font-size: 8.4px; font-weight: 800; color: #fef3c7; white-space: nowrap;
  }
  .kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
  .kpi {
    background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.18);
    border-radius: 9px; padding: 7px 10px; display: flex; justify-content: space-between; align-items: baseline;
  }
  .kpi .v { font-size: 19px; font-weight: 900; color: #fff; font-variant-numeric: tabular-nums; }
  .kpi .v.gold { color: #fde047; }
  .kpi .v.mint { color: #6ee7b7; }
  .kpi .k { text-align: right; font-size: 8.2px; color: #e2e8f0; line-height: 1.3; }
  .kpi .k b { display: block; color: #fff; font-size: 8.8px; }

  /* CARDS */
  .card {
    background: #fff; border: 1px solid #cbd5e1; border-radius: 10px;
    padding: 10px 12px; box-shadow: 0 1px 3px rgba(15,23,42,0.04);
  }
  .chd {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 7px; padding-bottom: 5px; border-bottom: 1px solid #f1f5f9;
  }
  .ctitle { font-size: 11.2px; font-weight: 900; color: #0f172a; display: flex; align-items: center; gap: 5px; }
  .cnum {
    width: 17px; height: 17px; border-radius: 50%; background: #b45309; color: #fff;
    font-size: 9.5px; font-weight: 900; display: inline-flex; align-items: center; justify-content: center;
  }
  .cnum.blue { background: #1d4ed8; }
  .cnum.green { background: #059669; }
  .cnum.purple { background: #7c3aed; }
  .csub { font-size: 8.2px; color: #64748b; font-weight: 600; }

  .row-2 { display: grid; grid-template-columns: 1.48fr 1fr; gap: 10px; }
  .row-3 { display: grid; grid-template-columns: 1.08fr 1fr 1.02fr; gap: 10px; }

  /* PRESET BARS */
  .pitem { margin-bottom: 10px; }
  .pitem:last-child { margin-bottom: 0; }
  .ptop { display: flex; justify-content: space-between; align-items: center; font-size: 8.5px; margin-bottom: 3.5px; }
  .ptop b { font-size: 9.3px; color: #0f172a; }
  .ptag { font-size: 7.4px; font-weight: 800; padding: 1.5px 5.5px; border-radius: 4px; color: #fff; }
  .pbar-wrap { display: grid; grid-template-columns: 1fr 56px; gap: 6px; align-items: center; }
  .ptrack { height: 10.5px; background: #f1f5f9; border-radius: 99px; overflow: hidden; }
  .pfill { height: 100%; border-radius: 99px; }
  .pstat { font-size: 8.1px; font-weight: 800; text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .psub { font-size: 7.5px; color: #64748b; margin-top: 2.5px; display: flex; justify-content: space-between; font-variant-numeric: tabular-nums; }

  /* GAUGE BARS */
  .gitem { margin-bottom: 10px; }
  .gitem:last-child { margin-bottom: 0; }
  .gtop { display: flex; justify-content: space-between; font-size: 8.3px; margin-bottom: 3px; }
  .gtop b { color: #0f172a; font-weight: 800; }
  .gtop span { font-weight: 900; font-variant-numeric: tabular-nums; }
  .gtrack { height: 8.5px; background: #f1f5f9; border-radius: 99px; overflow: hidden; }
  .gfill { height: 100%; border-radius: 99px; }
  .gnote { font-size: 7.3px; color: #64748b; margin-top: 2px; }

  /* BOTTOM 4-TILE ACTION STRIP */
  .act-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 9px; }
  .atile {
    background: #fff; border: 1px solid #cbd5e1; border-top: 3px solid #d97706;
    border-radius: 9px; padding: 9px 10px 8px; text-align: center;
  }
  .atile.b { border-top-color: #2563eb; }
  .atile.g { border-top-color: #059669; }
  .atile.r { border-top-color: #dc2626; }
  .ico-box {
    width: 26px; height: 26px; border-radius: 8px; margin: 0 auto 4px;
    display: flex; align-items: center; justify-content: center;
  }
  .atile h4 { font-size: 9.7px; font-weight: 900; margin-bottom: 3px; color: #0f172a; }
  .atile p { font-size: 7.9px; color: #475569; line-height: 1.38; }

  .footer {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 7.5px; color: #64748b; padding-top: 4px; border-top: 1px solid #e2e8f0;
  }
  .f-left { display: inline-flex; align-items: center; gap: 4px; }
</style>
</head>
<body>
<div class="page">

  <!-- 1. HERO KPI BANNER -->
  <div class="hero">
    <div class="hero-top">
      <div>
        <h1>方案 2038 · V7 原油 2 倍 ETN 一页总览</h1>
        <div class="sub">2038.T（野村原油 2×）· 74% 空仓拿现金 · 专打大3/大5浪 · 特定口座 20.315% 税后实盘框架</div>
      </div>
      <div class="hero-pills">
        <span class="hpill">100% 真实 NAV</span>
        <span class="hpill">零未来函数</span>
        <span class="hpill">16 轮红队通过</span>
      </div>
    </div>
    <div class="kpi-row">
      <div class="kpi"><span class="v gold">@@KPI_CAGR@@</span><span class="k"><b>税后年化</b>@@KPI_END@@</span></div>
      <div class="kpi"><span class="v mint">@@KPI_MDD@@</span><span class="k"><b>最大回撤</b>持有 -99.3%</span></div>
      <div class="kpi"><span class="v">@@KPI_SHARPE@@</span><span class="k"><b>夏普比率</b>@@KPI_CALMAR@@</span></div>
      <div class="kpi"><span class="v mint">@@KPI_PBO@@</span><span class="k"><b>过拟合 PBO</b>@@KPI_SPA@@</span></div>
    </div>
  </div>

  <!-- 2. EQUITY CURVE + V1->V7 FRONTIER -->
  <div class="row-2">
    <div class="card">
      <div class="chd">
        <div class="ctitle"><span class="cnum">1</span>12.6 年税后净值对比（万円 · 对数坐标）</div>
        <div class="csub">2014-06 ~ @@END_YM@@ · 起始 100 万</div>
      </div>
      @@EQUITY_SVG@@
    </div>
    <div class="card">
      <div class="chd">
        <div class="ctitle"><span class="cnum purple">2</span>V1 → V7 七代进化轨迹</div>
        <div class="csub">V6 周期对齐 · V7 对称包络</div>
      </div>
      @@FRONTIER_SVG@@
    </div>
  </div>

  <!-- 3. VISUAL ARCHITECTURE DIAGRAM (STAIRCASE) -->
  <div class="card">
    <div class="chd">
      <div class="ctitle"><span class="cnum blue">3</span>一张图看懂 V7「100日同频双门控 + 对称包络四阶段锁利」</div>
      <div class="csub">平时 74% 空仓 · 绝不超硬顶 · 零滞回</div>
    </div>
    @@ENVELOPE_SVG@@
  </div>

  <!-- 4. THREE VISUAL MINI-PANELS -->
  <div class="row-3">
    <div class="card">
      <div class="chd">
        <div class="ctitle"><span class="cnum">4</span>四档选型对比</div>
        <div class="csub">全档位夏普 ≥ 1.01</div>
      </div>
      @@PRESET_BARS@@
    </div>

    <div class="card">
      <div class="chd">
        <div class="ctitle"><span class="cnum green">5</span>搭方案 A 黄金协同</div>
        <div class="csub">推荐 15%～20% 卫星</div>
      </div>
      @@SYNERGY_SVG@@
    </div>

    <div class="card">
      <div class="chd">
        <div class="ctitle"><span class="cnum purple">6</span>16 轮红队硬核铁证</div>
        <div class="csub">蒙特卡洛 · 实盘盘口</div>
      </div>
      @@AUDIT_GAUGES@@
    </div>
  </div>

  <!-- 5. 4-ICON LIVE EXECUTION DISCIPLINE -->
  <div class="act-grid">
    <div class="atile">
      <div class="ico-box" style="background:#fef3c7;">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#b45309" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15.5 14"/></svg>
      </div>
      <h4>09:15 现价指値</h4>
      <p>核对 iNAV 乖离 ≤±3%<br/><b>禁隔夜盲挂 / 禁成行</b></p>
    </div>
    <div class="atile b">
      <div class="ico-box" style="background:#dbeafe;">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#1d4ed8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5" fill="#1d4ed8"/></svg>
      </div>
      <h4>10%～20% 卫星仓</h4>
      <p>搭配方案 A 核心资产<br/><b>仅现物 · 绝不信用取引</b></p>
    </div>
    <div class="atile g">
      <div class="ico-box" style="background:#d1fae5;">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#047857" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3v6c0 4.5-3 7.5-7 9-4-1.5-7-4.5-7-9V6l7-3z"/><polyline points="9 12 11.2 14.2 15.5 9.8"/></svg>
      </div>
      <h4>破 L10/L5 即止损</h4>
      <p>PWA 一键复制逆指値<br/><b>周频亦支持日度全风控</b></p>
    </div>
    <div class="atile r">
      <div class="ico-box" style="background:#fee2e2;">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#b91c1c" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="5" width="18" height="16" rx="2"/><line x1="16" y1="3" x2="16" y2="7"/><line x1="8" y1="3" x2="8" y2="7"/><line x1="3" y1="10" x2="21" y2="10"/></svg>
      </div>
      <h4>满期 2033-02-07</h4>
      <p>特定口座（非 NISA）<br/><b>2032 下半年前有序退出</b></p>
    </div>
  </div>

  <div class="footer">
    <span class="f-left">
      <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="#475569" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="2" width="12" height="20" rx="2"/><line x1="12" y1="18" x2="12.01" y2="18"/></svg>
      手机实盘助手：https://yijie119.github.io/oil-2038-signal/ ｜ 代码仓库：github.com/yijie119/oil-2038-signal
    </span>
    <span>数据截至 @@END_DATE@@（野村官方 NAV · 税后 20.315% · 摩擦 0.10%）· 历史回测不构成未来收益保证</span>
  </div>
</div>
</body>
</html>
"""


def _build_preset_bars(sm: dict) -> str:
    rows = [
        ("OIL_STD", "2038-Std", "均衡主推 · 50%顶", "#d97706"),
        ("OIL_AGG", "2038-Agg", "进攻破10倍 · 70%顶", "#dc2626"),
        ("OIL_SNIPER", "2038-Sniper", "夏普最高 · 60%顶", "#059669"),
        ("OIL_WEEKLY", "2038-W", "周一+日风控 · 50%顶", "#2563eb"),
    ]
    out = []
    for k, name, tag, col in rows:
        cagr, mdd, sh, end_m = sm[k]["full"]
        w_pct = min(100.0, (cagr / 22.0) * 100.0)
        out.append(
            f'<div class="pitem">'
            f'<div class="ptop"><b>{name}</b><span class="ptag" style="background:{col};">{tag}</span></div>'
            f'<div class="pbar-wrap">'
            f'<div class="ptrack"><div class="pfill" style="width:{w_pct:.1f}%;background:{col};"></div></div>'
            f'<div class="pstat" style="color:{col};">+{cagr:.2f}%/年</div>'
            f'</div>'
            f'<div class="psub"><span>回撤 {mdd:.1f}% · 夏普 {sh:.2f}</span><span>100万→<b>{end_m:,.1f}万</b></span></div>'
            f'</div>'
        )
    return "\n".join(out)


def _build_audit_gauges(sm: dict) -> str:
    mc5 = sm["rolling_and_mc"]["monte_carlo"]["5y"]
    r12 = sm["rolling_and_mc"]["rolling"]["12.6y"]
    r16 = sm["cost_ohlc_tlh"]
    c200 = [x for x in r16["cost_frontier"] if abs(x["cost_pct"] - 2.0) < 0.01][0]
    gauges = [
        ("滚动 5 年正收益胜率", f"{r12['5y']['win_rate_pct']:.1f}%", r12["5y"]["win_rate_pct"], "#059669",
         f"3年胜率 {r12['3y']['win_rate_pct']:.1f}% · 1年 {r12['1y']['win_rate_pct']:.1f}%"),
        ("5 年蒙特卡洛胜率 (1万路径)", f"{100.0 - mc5['prob_loss_pct']:.1f}%", 100.0 - mc5["prob_loss_pct"], "#0d9488",
         f"100万起中位 {mc5['p50_man']:.0f}万 · P05 {mc5['p05_man']:.0f}万"),
        ("早盘现价指値成交率", "100.0%", 100.0, "#2563eb",
         "隔夜盲挂仅 73.8% · 日内插针误触仅 1 次"),
        ("周频最差工作日回撤改善", "-22.0% → -11.7%", 88.3, "#7c3aed",
         "V7 全风控深降 10.3pp · 5日均卡玛 +53%"),
        ("20倍极端摩擦(2%)年化", f"+{c200['cagr_pct']:.2f}%", min(100.0, c200["cagr_pct"] / 15.0 * 100), "#d97706",
         f"单边 2.00% 仍有夏普 {c200['sharpe']:.2f} · DSR(N=95) 99.9%"),
    ]
    out = []
    for title, val_txt, pct, col, note in gauges:
        out.append(
            f'<div class="gitem">'
            f'<div class="gtop"><b>{title}</b><span style="color:{col};">{val_txt}</span></div>'
            f'<div class="gtrack"><div class="gfill" style="width:{pct:.1f}%;background:{col};"></div></div>'
            f'<div class="gnote">{note}</div>'
            f'</div>'
        )
    return "\n".join(out)


def main() -> None:
    sm = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    m_nav = bt.load_market("nav", gap_proxy=False)

    res: dict[str, bt.Result] = {}
    for k in ("OIL_STD", "OIL_AGG", "OIL_WEEKLY", "OIL_SNIPER", "V6_STD", "V5_STD", "V2_STD", "V1_STD"):
        res[k] = bt.run(m_nav, bt.make_preset_params(k), FULL_START, METRICS_END)
    res["BH100"] = bt.buy_hold(m_nav, FULL_START, METRICS_END, weight=1.0)

    std_cagr, std_mdd, std_sh, std_end = sm["OIL_STD"]["full"]
    std_calmar = sm["OIL_STD"]["calmar"]
    pbo_pct = sm["anti_overfit"]["cscv_s10"]["pbo_pct"]
    spa_p = sm["hansen_spa"]["family"]["vs_cash"]["p_value"]
    end_dt = str(res["OIL_STD"].equity.index[-1].date())

    curves = {k: res[k].equity for k in ("OIL_STD", "OIL_AGG", "OIL_WEEKLY", "OIL_SNIPER", "BH100")}
    html = (
        HTML_TEMPLATE
        .replace("@@KPI_CAGR@@", f"+{std_cagr:.2f}%")
        .replace("@@KPI_END@@", f"100万→{std_end:,.1f}万")
        .replace("@@KPI_MDD@@", f"{std_mdd:.1f}%")
        .replace("@@KPI_SHARPE@@", f"{std_sh:.2f}")
        .replace("@@KPI_CALMAR@@", f"卡玛 {std_calmar:.2f}")
        .replace("@@KPI_PBO@@", f"{pbo_pct:.1f}%")
        .replace("@@KPI_SPA@@", f"SPA p={spa_p:.4f}")
        .replace("@@END_YM@@", end_dt[:7])
        .replace("@@END_DATE@@", end_dt)
        .replace("@@EQUITY_SVG@@", _svg_equity_chart(curves))
        .replace("@@FRONTIER_SVG@@", _svg_frontier_chart(res))
        .replace("@@ENVELOPE_SVG@@", _svg_envelope_diagram())
        .replace("@@PRESET_BARS@@", _build_preset_bars(sm))
        .replace("@@SYNERGY_SVG@@", _svg_synergy_chart(sm["synergy_scheme_a"]))
        .replace("@@AUDIT_GAUGES@@", _build_audit_gauges(sm))
    )
    if "@@" in html:
        raise RuntimeError("Unfilled template placeholder")

    chrome = next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chromium-browser"))), None)
    if not chrome:
        raise RuntimeError("Chrome/Chromium not found")

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "summary_a4.html"
        shot = Path(td) / "shot.png"
        hp.write_text(html, encoding="utf-8")
        subprocess.run([
            chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
            "--force-device-scale-factor=2", "--window-size=827,1300",
            f"--user-data-dir={td}/p", f"--screenshot={shot}", hp.as_uri(),
        ], check=True, capture_output=True, timeout=60)
        im = Image.open(shot).convert("RGB").crop((0, 0, 1654, 2339))
        im.save(OUT_PNG, dpi=(200, 200), optimize=True)
        # Also save print-ready A4 PDF
        im.save(OUT_PDF, "PDF", resolution=200.0)
    print(f"[OK] {OUT_PNG} ({OUT_PNG.stat().st_size/1024:.0f} KB)")
    print(f"[OK] {OUT_PDF} ({OUT_PDF.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
