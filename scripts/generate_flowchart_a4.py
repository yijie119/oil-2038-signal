#!/usr/bin/env python3
"""按版本生成 A4 高清「方案 2038 算法逻辑与实盘操作全流程图」PNG（1654 x 2339 px，200 DPI 竖版）。

每个版本一张：docs/scheme_2038_logic_flowchart_a4_<版本键>.png
版本键与 signal_latest.json 的 presets、手机页下拉框一致（OIL_STD / OIL_AGG / OIL_WEEKLY / OIL_DUAL）。
规则参数取自 research/backtest.py，右侧算例取自 docs/signal_latest.json，首次建仓清单由 docs/logic.js 计算。
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "research")]

import backtest as bt  # noqa: E402
import update_signal as u  # noqa: E402

DOCS_DIR = ROOT / "docs"
SIGNAL_JSON = DOCS_DIR / "signal_latest.json"
LIMIT_PCT = 0.01

FULL_START, IS_END, OOS_START, METRICS_END = "2014-06-02", "2020-12-30", "2021-01-04", "2026-12-24"

# 体检卡数字由 tests/test_flowchart.py 用回测引擎逐项核对（特定口座 20.315% 税后，0.10% 单边摩擦，100 万円起）:
# (年化%, 最大回撤%, 夏普, 100万期末(万))
SCHEMES = {
    "OIL_STD": {
        "name": "方案 2038-Std · 均衡主推",
        "params": bt.make_preset_params("OIL_STD"),
        "example_cash": 1_000_000,
        "full": (9.51, -35.4, 0.50, 312.8),
        "is": (4.36, -18.9, 0.34, 132.4),
        "oos": (14.86, -35.4, 0.63, 228.5),
        "positive_years": 7,
        "total_years": 13,
        "worst": "2026-02",
        "trades": 19.5,
        "exposure": 23.8,
        "rhythm": "事件触发（每日收盘巡检，仅切换时下单）",
        "note": "约 92% 交易日无需操作；永久保留 ≥50% 日元现金防线，2020-03-09 单日 -69.8% 崩盘前自动空仓 0 损。",
    },
    "OIL_AGG": {
        "name": "方案 2038-Agg · 进攻高波",
        "params": bt.make_preset_params("OIL_AGG"),
        "example_cash": 1_000_000,
        "full": (11.73, -48.7, 0.50, 402.5),
        "is": (5.44, -26.1, 0.35, 141.7),
        "oos": (18.41, -48.7, 0.62, 274.0),
        "positive_years": 7,
        "total_years": 13,
        "worst": "2026-02",
        "trades": 18.8,
        "exposure": 33.2,
        "rhythm": "事件触发（每日收盘巡检，仅切换时下单）",
        "note": "仓位硬顶提至 70%（等效 1.4x 原油敞口），牛市弹性极高但回撤接近 50%，仅适合小比例卫星仓。",
    },
    "OIL_WEEKLY": {
        "name": "方案 2038-W · 周频极简",
        "params": bt.make_preset_params("OIL_WEEKLY"),
        "example_cash": 1_000_000,
        "full": (7.19, -42.4, 0.42, 239.2),
        "is": (-0.57, -30.4, 0.05, 96.3),
        "oos": (15.77, -42.4, 0.66, 239.5),
        "positive_years": 7,
        "total_years": 13,
        "worst": "2023-06",
        "trades": 14.7,
        "exposure": 24.0,
        "rhythm": "每周一次（每周首个东证交易日）",
        "note": "周一～周五 5 组工作日年化区间 +6.0%～+7.9%（均值 +6.9%）；省心无需盯日度提醒。",
    },
    "OIL_DUAL": {
        "name": "方案 2038-DS · 双切片对照",
        "params": bt.make_preset_params("OIL_DUAL"),
        "example_cash": 1_000_000,
        "full": (6.53, -33.8, 0.38, 221.2),
        "is": (-0.84, -27.0, 0.02, 94.6),
        "oos": (14.79, -33.8, 0.60, 227.7),
        "positive_years": 9,
        "total_years": 13,
        "worst": "2023-03",
        "trades": 14.3,
        "exposure": 23.8,
        "rhythm": "双切片错峰（每月第 1 & 第 11 交易日）",
        "note": "与 scheme-a-signal / CN- 完全同日操作；8 组日期配对年化 +5.3%～+7.3%，全期最大回撤最浅（-33.8%）。",
    },
}

ARROW = '<div class="arrow-down"><svg width="16" height="11"><path d="M8 0 L8 8 M4 5 L8 9 L12 5" stroke="#b45309" stroke-width="1.6" fill="none"/></svg></div>'

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 827px; height: 1170px; overflow: hidden; background: #f8fafc;
    font-family: "Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", -apple-system, sans-serif;
    color: #0f172a; -webkit-font-smoothing: antialiased;
  }
  .page {
    width: 827px; padding: 11px 16px 10px;
    display: flex; flex-direction: column; justify-content: space-between; gap: 8px; background: #f8fafc;
  }
  .banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 52%, #92400e 100%);
    color: #fff; border-radius: 10px; padding: 10px 14px 9px;
    box-shadow: 0 4px 12px rgba(15,23,42,0.16);
  }
  .banner-top { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 7px; }
  .banner h1 { font-size: 19px; font-weight: 900; letter-spacing: 0.3px; line-height: 1.2; }
  .banner .sub { font-size: 9px; color: #fde68a; margin-top: 2.5px; }
  .banner-badge {
    background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.24);
    border-radius: 7px; padding: 4px 9px; text-align: right; font-size: 8.5px; line-height: 1.35; flex-shrink: 0;
  }
  .banner-badge strong { font-size: 9.2px; color: #fff; display: block; }
  .banner-chips { display: grid; grid-template-columns: 1.15fr 1.25fr 1.1fr 1.1fr; gap: 5px; }
  .bchip {
    background: rgba(255,255,255,0.11); border: 1px solid rgba(255,255,255,0.18);
    border-radius: 6px; padding: 3px 6px; font-size: 7.75px; color: #f1f5f9; white-space: nowrap;
  }
  .bchip b { color: #fde68a; }

  .sec-hd { display: flex; align-items: center; justify-content: space-between; margin-bottom: 5px; }
  .sec-hd-l { display: flex; align-items: center; gap: 6px; }
  .sec-num {
    width: 17px; height: 17px; border-radius: 50%; background: #b45309; color: #fff;
    font-size: 10px; font-weight: 900; display: flex; align-items: center; justify-content: center; flex-shrink: 0;
  }
  .sec-num.blue { background: #1d4ed8; }
  .sec-num.red { background: #dc2626; }
  .sec-title { font-size: 11.8px; font-weight: 900; color: #0f172a; }
  .sec-note { font-size: 8px; color: #64748b; }

  .step-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; }
  .scard {
    background: #fff; border-radius: 8px; padding: 7px 8px; border: 1px solid #cbd5e1;
    border-top-width: 3px; display: flex; flex-direction: column; justify-content: space-between;
  }
  .scard.amber { border-top-color: #d97706; background: #fffdf5; }
  .scard.blue { border-top-color: #2563eb; background: #f8fbff; }
  .scard.green { border-top-color: #059669; background: #f5fdf9; }
  .scard.red { border-top-color: #dc2626; background: #fff8f8; }
  .stag { display: inline-block; font-size: 7.4px; font-weight: 800; padding: 1.5px 5px; border-radius: 4px; color: #fff; margin-bottom: 3px; }
  .scard.amber .stag { background: #d97706; }
  .scard.blue .stag { background: #2563eb; }
  .scard.green .stag { background: #059669; }
  .scard.red .stag { background: #dc2626; }
  .scard h3 { font-size: 9.6px; font-weight: 900; margin-bottom: 3px; color: #0f172a; }
  .scard p { font-size: 7.7px; line-height: 1.38; color: #334155; }
  .scard .snote { margin-top: 4px; padding-top: 3px; border-top: 1px dashed #cbd5e1; font-size: 7.2px; color: #64748b; }

  .s2-grid { display: grid; grid-template-columns: 1.46fr 1fr; gap: 9px; align-items: stretch; }
  .flow-col { display: flex; flex-direction: column; justify-content: space-between; }
  .fbox { background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 7px 9px; }
  .fbox.amber { border-color: #fcd34d; background: #fffdf5; }
  .fbox.green { border-color: #86efac; background: #f5fdf9; }
  .fbox.blue { border-color: #bfdbfe; background: #f8fbff; }
  .fbox.slate { border-color: #cbd5e1; background: #f8fafc; }
  .fbox-hd { display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 5px; }
  .fpill { font-size: 8.2px; font-weight: 900; color: #fff; background: #b45309; padding: 1.5px 6px; border-radius: 4px; white-space: nowrap; }
  .fpill.green { background: #059669; }
  .fpill.blue { background: #1d4ed8; }
  .fpill.slate { background: #334155; }
  .fsub { font-size: 7.6px; color: #475569; }
  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .three-col { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; }
  .fcard { background: #fff; border: 1px solid #e2e8f0; border-radius: 6px; padding: 5px 6px; font-size: 7.7px; line-height: 1.38; color: #334155; }
  .fcard strong { display: block; font-size: 8.3px; color: #0f172a; margin-bottom: 2px; }
  .fcard.hi { background: #fffbeb; border-color: #fcd34d; }
  .fcard.ok { background: #ecfdf5; border-color: #a7f3d0; }
  .fcard.off { background: #fef2f2; border-color: #fecaca; }
  .arrow-down { display: flex; justify-content: center; padding: 1px 0; }

  .ex-col {
    background: #ffffff; border: 1.5px solid #d97706; border-radius: 9px; padding: 8px 9px;
    display: flex; flex-direction: column; justify-content: space-between; gap: 6px;
  }
  .ex-title { font-size: 10.5px; font-weight: 900; color: #92400e; }
  .ex-sub { font-size: 7.7px; color: #64748b; margin-top: 1px; }
  .ex-card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 7px; padding: 6px 7px; }
  .ex-card.green { background: #f0fdf4; border-color: #86efac; }
  .ex-card.warn { background: #fef2f2; border-color: #fca5a5; }
  .ex-chd { font-size: 8.4px; font-weight: 900; color: #0f172a; margin-bottom: 4px; }
  .ex-tbl { width: 100%; border-collapse: collapse; font-size: 7.6px; font-variant-numeric: tabular-nums; }
  .ex-tbl th, .ex-tbl td { padding: 2.5px 3px; border-bottom: 1px solid #e2e8f0; text-align: right; }
  .ex-tbl th:first-child, .ex-tbl td:first-child { text-align: left; }
  .ex-tbl th { color: #64748b; font-weight: 700; }
  .ex-tbl .ok { color: #059669; font-weight: 900; }
  .ex-tbl .no { color: #dc2626; font-weight: 800; }
  .ex-res { margin-top: 4px; font-size: 7.7px; color: #334155; line-height: 1.4; }
  .ex-list { font-size: 7.8px; line-height: 1.45; color: #1e293b; }
  .ex-next { margin-top: 4px; padding-top: 3px; border-top: 1px dashed #cbd5e1; font-size: 7.5px; color: #475569; }

  .wf-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin-bottom: 6px; }
  .wfcard { background: #fff; border: 1px solid #cbd5e1; border-radius: 7px; padding: 6px 7px; font-size: 7.45px; line-height: 1.35; color: #334155; }
  .wfcard strong { display: block; font-size: 8.3px; color: #0f172a; margin: 2px 0; }
  .wf-time { display: inline-block; font-size: 7px; font-weight: 800; color: #fff; background: #1e293b; padding: 1px 5px; border-radius: 4px; }
  .wfcard.t2 .wf-time { background: #b45309; }
  .wfcard.t3 .wf-time { background: #dc2626; }
  .wfcard.t4 .wf-time { background: #059669; }
  .wfcard.t5 .wf-time { background: #1d4ed8; }

  .s4-grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 9px; }
  .red-card, .metric-card { background: #fff; border-radius: 8px; padding: 8px 10px; border: 1px solid #cbd5e1; }
  .red-card { border-left: 4px solid #dc2626; background: #fffafa; }
  .metric-card { border-left: 4px solid #b45309; }
  .red-card h4, .metric-card h4 { font-size: 9.2px; font-weight: 900; margin-bottom: 5px; color: #0f172a; }
  .rrow { display: flex; gap: 5px; font-size: 7.6px; line-height: 1.38; margin-bottom: 4px; color: #334155; }
  .rpill { background: #dc2626; color: #fff; font-size: 6.9px; font-weight: 800; padding: 1px 4px; border-radius: 3px; height: fit-content; white-space: nowrap; }
  .mrow { display: flex; justify-content: space-between; align-items: center; padding: 3.5px 0; border-bottom: 1px solid #f1f5f9; }
  .ml b { display: block; font-size: 8px; color: #0f172a; }
  .ml span { font-size: 7.1px; color: #64748b; }
  .mv { font-size: 11px; font-weight: 900; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .mv.amber { color: #b45309; }
  .mv.red { color: #dc2626; }
  .mv.green { color: #059669; }
  .mv.blue { color: #1d4ed8; }
  .mnote { margin-top: 5px; font-size: 7.2px; line-height: 1.38; color: #475569; background: #f8fafc; padding: 4px 6px; border-radius: 5px; }

  .footer { display: flex; justify-content: space-between; font-size: 7.2px; color: #64748b; border-top: 1px solid #cbd5e1; padding-top: 4px; }
</style>
</head>
<body>
<div class="page">
  <div class="banner">
    <div class="banner-top">
      <div>
        <h1>@@NAME@@ · 算法逻辑与实盘操作全流程图</h1>
        <div class="sub">2038.T（NEXT NOTES ドバイ原油先物 ダブル・ブル ETN）· 日本特定口座 20.315% 税后实盘框架</div>
      </div>
      <div class="banner-badge">
        <strong>@@ASOF@@ 实时快照</strong>
        更新: @@GENERATED_AT@@
      </div>
    </div>
    <div class="banner-chips">
      <div class="bchip"><b>标的：</b>2038.T（1口起买 · 费用0.80%）</div>
      <div class="bchip"><b>双引擎：</b>MAC(10/30) + 海龟(20/10)</div>
      <div class="bchip"><b>仓位阶梯：</b>@@LADDER@@</div>
      <div class="bchip"><b>调仓：</b>@@RHYTHM_SHORT@@</div>
    </div>
  </div>

  <!-- SECTION 1 -->
  <div>
    <div class="sec-hd">
      <div class="sec-hd-l"><div class="sec-num">1</div><div class="sec-title">为什么必须这样做：红队审计推演出的 4 块基石</div></div>
      <div class="sec-note">12.6 年 100% 真实野村官方 NAV 检验 · 设计期 2014–2020 → 样本外 2021–2026</div>
    </div>
    <div class="step-grid">
      <div class="scard amber">
        <div>
          <span class="stag">基石 A · 标的真相</span>
          <h3>拒绝买入持有 2 倍原油</h3>
          <p>2038 年化波动高达 <b>81.8%</b>，长期持有受波动复利损耗 + 期货升水（Contango）侵蚀，12.6 年暴跌 <b>-79%</b>、最大回撤 <b>-99.3%</b>。</p>
        </div>
        <div class="snote">只在明确上升趋势做多，逆势坚决 100% 空仓</div>
      </div>
      <div class="scard blue">
        <div>
          <span class="stag">基石 B · 正交双引擎</span>
          <h3>淘汰 3/6/12M 慢动量</h3>
          <p>原油波段快于股市：原版 3/6/12M 在 2014–20 亏 -7.6%/年。改用 <b>MAC(10/30) + 海龟(20/10)</b> 各半，参数高原极宽。</p>
        </div>
        <div class="snote">两套经典 CTA 规则 50/50，平滑过渡减少假突破</div>
      </div>
      <div class="scard green">
        <div>
          <span class="stag">基石 C · 永久现金防线</span>
          <h3>硬顶 @@CAP@@ 胜过线性低波</h3>
          <p>原油具「牛市高波、顶前低波」特征，线性 VT25 反而错失 2021/2026 主升浪。直接硬顶 <b>@@CAP@@</b> 永久留 ≥@@CASH_FLOOR@@ 现金。</p>
        </div>
        <div class="snote">防单日黑天鹅（2020-03-09 单日曾跌 -69.8%）</div>
      </div>
      <div class="scard red">
        <div>
          <span class="stag">基石 D · 低频减税</span>
          <h3>8% 缓冲带 + 零未来数据</h3>
          <p>仅用 T-1 收盘数据；8% 缓冲带把年交易压至 <b>@@TRADES@@ 笔/年</b>，清仓与建仓无条件执行，避免细碎换手与提前缴税。</p>
        </div>
        <div class="snote">真实晚 1 天成交仍有 +8.4%/年，不依赖隔夜噪音</div>
      </div>
    </div>
  </div>

  <!-- SECTION 2 -->
  <div>
    <div class="sec-hd">
      <div class="sec-hd-l"><div class="sec-num blue">2</div><div class="sec-title">完整算法流程图（左） &amp; @@ASOF@@ 实盘推演（右）</div></div>
      <div class="sec-note">左：固定机械规则（绝不主观干预） | 右：按最新收盘价逐步演算</div>
    </div>
    <div class="s2-grid">
      <div class="flow-col">
        <div class="fbox slate">
          <div class="fbox-hd"><span class="fpill slate">① 严苛无未来数据输入</span><span class="fsub">只取截至昨日东证 15:30 已收盘数据（野村官方 NAV 为主，2038.T 衔接）</span></div>
          <div class="two-col">
            <div class="fcard"><strong>主信号序列：野村官方 NAV</strong>已扣年率 0.80% 管理费与真实期货展期，零拆股干扰；若当日 Excel 未出则按 2038.T 收盘涨幅衔接。</div>
            <div class="fcard"><strong>盘口安全双校验</strong>① 校验 2038 vs -2×2039 防止馈源异常；② 计算盘口/NAV 乖离率，超过 ±3% 自动亮红警。</div>
          </div>
        </div>
        @@ARROW@@
        <div class="fbox amber">
          <div class="fbox-hd"><span class="fpill">② 双引擎正交趋势判定（各占 50% 决策权）</span><span class="fsub">无需任何复杂拟合参数</span></div>
          <div class="two-col">
            <div class="fcard hi"><strong>引擎 1 · 均线交叉 MAC(10/30)</strong>计算 10 日与 30 日简单移动平均：<br/>• SMA10 &gt; SMA30 → <b>开（1）</b><br/>• SMA10 ≤ SMA30 → <b>关（0）</b></div>
            <div class="fcard hi"><strong>引擎 2 · 海龟通道 Donchian(20/10)</strong>非对称 2:1 经典突破状态机：<br/>• 空仓且收盘 &gt; 前 20 日高点 → <b>开（1）</b><br/>• 持仓且收盘 &lt; 前 10 日低点 → <b>关（0）</b></div>
          </div>
        </div>
        @@ARROW@@
        <div class="fbox green">
          <div class="fbox-hd"><span class="fpill green">③ 三档阶梯仓位合成（硬顶 @@CAP@@）</span><span class="fsub">调度方式：@@RHYTHM@@</span></div>
          <div class="three-col">
            <div class="fcard ok"><strong>双引擎全开 (1+1)</strong>2038.T = <b>@@CAP@@</b><br/>日元现金 = @@CASH_FLOOR@@<br/>确认强趋势，吃足主升</div>
            <div class="fcard hi"><strong>仅单引擎开 (1+0)</strong>2038.T = <b>@@HALF_CAP@@</b><br/>日元现金 = @@HALF_CASH@@<br/>趋势过渡期，半仓试探</div>
            <div class="fcard off"><strong>双引擎全关 (0+0)</strong>2038.T = <b>0%</b><br/>日元现金 = <b>100%</b><br/>跌势/震荡期彻底避险</div>
          </div>
        </div>
        @@ARROW@@
        <div class="fbox blue">
          <div class="fbox-hd"><span class="fpill blue">④ 8% 防抖缓冲带 &amp; 1 口整手下单</span><span class="fsub">特定口座（源泉徴収あり 20.315%）· 现物指値</span></div>
          <div class="two-col">
            <div class="fcard"><strong>何时必须下单？</strong>• 目标归零（0%）→ <b>无条件清仓</b><br/>• 空仓新触发（&gt;0%）→ <b>无条件建仓</b><br/>• 其余仅偏离 ≥ 8% 才加减仓</div>
            <div class="fcard"><strong>精确挂单规则（1 口起买）</strong>• 卖单：指値 = 板价×0.995 向下取呼値<br/>• 买单：指値 = 板价×1.01 向上取呼値（≥1円）<br/>• 绝不用成行单，避开涨跌停追单</div>
          </div>
        </div>
      </div>

      <div class="ex-col">
        <div>
          <div class="ex-title">@@ASOF@@ 实时信号推演</div>
          <div class="ex-sub">对照左侧规则一步步算清当前仓位</div>
        </div>
        @@EXAMPLE@@
      </div>
    </div>
  </div>

  <!-- SECTION 3 -->
  <div>
    <div class="sec-hd">
      <div class="sec-hd-l"><div class="sec-num">3</div><div class="sec-title">实盘 3 分钟标准操作流（GitHub Actions 自动巡检 + 手机 PWA 离线记账）</div></div>
      <div class="sec-note">平时无需盯盘：信号切换或到期调仓时 Webhook 自动推送</div>
    </div>
    <div class="wf-grid">
      <div class="wfcard t1"><span class="wf-time">06:20–07:50 JST</span><strong>自动更新信号</strong>GitHub Actions 拉取最新野村 NAV 与 2038.T 收盘，仅在切换/调仓日推提醒。</div>
      <div class="wfcard t2"><span class="wf-time">09:15 JST 起</span><strong>核对板价与 iNAV</strong>避开 09:00 竞价；确认盘口相对 iNAV 折溢价在 ±3% 内，再把板价填入手机页。</div>
      <div class="wfcard t3"><span class="wf-time">减仓 / 清仓</span><strong>現物売・指値</strong>目标归零或偏离 ≤-8% 时挂卖单；2038 为 1 口单位，卖出预扣 20.315% 税。</div>
      <div class="wfcard t4"><span class="wf-time">建仓 / 加仓</span><strong>現物買・指値</strong>按手机页给出的口数与 +1% 指値挂买单，严守仓位硬顶 @@CAP@@，不用成行。</div>
      <div class="wfcard t5"><span class="wf-time">成交后记账</span><strong>更新本机 &amp; Gist</strong>点「确认成交并记账」自动维护移动平均成本，持仓仅存本机或私有 Secret Gist。</div>
    </div>
  </div>

  <!-- SECTION 4 -->
  <div>
    <div class="sec-hd">
      <div class="sec-hd-l"><div class="sec-num red">4</div><div class="sec-title">不可逾越的 4 条风控红线 &amp; 12.6 年税后回测体检卡</div></div>
      <div class="sec-note">存手机相册：大涨上头或震荡打脸时对照核查</div>
    </div>
    <div class="s4-grid">
      <div class="red-card">
        <h4>2038 原油 2 倍 ETN 专属红线（违背任何一条都可能爆亏）</h4>
        <div class="rrow"><span class="rpill">红线 1</span><span><b>绝不做信用取引、绝不突破 @@CAP@@ 硬顶：</b>2038 已自带 2 倍日杠杆，永久保留 ≥@@CASH_FLOOR@@ 日元现金是抵御单日 -70% 黑天鹅的唯一底线。</span></div>
        <div class="rrow"><span class="rpill">红线 2</span><span><b>仅作总资产卫星仓位（10%～20%）：</b>单标的原油在震荡熊年（如 2025）仍会回撤 25%～35%，绝不用全部身家替代多资产底仓。</span></div>
        <div class="rrow"><span class="rpill">红线 3</span><span><b>核对 iNAV 乖离、严禁追涨停/成行单：</b>极端行情东证设涨跌停板（2026-03-09 曾折价 -18.75%），乖离 &gt;3% 时等待收敛再挂指値。</span></div>
        <div class="rrow"><span class="rpill">红线 4</span><span><b>记住満期償還日 2033-02-07：</b>2038 是野村有期限 ETN（非永续 ETF，亦不可入新 NISA），须在 2032 下半年前有序退出。</span></div>
      </div>

      <div class="metric-card">
        <h4>体检卡 · 特定口座 20.315% 税后预期（100 万円起，成本 0.10%）</h4>
        @@METRIC_ROWS@@
      </div>
    </div>
  </div>

  <div class="footer">
    <span>公开信号 + 手机工具：oil-2038-signal（零个人持仓） | 右侧算例为 @@GENERATED_AT@@ 快照，下单以实时板价为准</span>
    <span>100% 真实野村官方 NAV 回测（2014-06 ~ @@METRICS_END@@），不构成未来收益保证</span>
  </div>
</div>
<script>
  const page = document.querySelector(".page");
  for (let k = 1; k >= 0.7; k -= 0.01) {
    page.style.zoom = k;
    page.style.width = 827 / k + "px";
    page.style.height = "auto";
    const fits = page.offsetHeight <= 1170 / k;
    page.style.height = 1170 / k + "px";
    if (fits) break;
  }
</script>
</body>
</html>
"""


def out_png(key: str, out_dir: Path = DOCS_DIR) -> Path:
    return out_dir / f"scheme_2038_logic_flowchart_a4_{key}.png"


def first_build_plan(preset: dict, signal: dict, cash: int) -> dict:
    """Compute initial build order using the exact same docs/logic.js as the PWA."""
    prices = {"2038": signal["latest_prices"]["2038"]["price"]}
    args = [signal["asset_meta"], ["2038"], preset["target_weights"], prices, {}, {}, cash, True, LIMIT_PCT, 0]
    js = "const L=require(process.argv[1]);process.stdout.write(JSON.stringify(L.planOrders(...JSON.parse(require('fs').readFileSync(0)))))"
    res = subprocess.run(["node", "-e", js, str(DOCS_DIR / "logic.js")], input=json.dumps(args), capture_output=True, text=True, check=True, timeout=30)
    return json.loads(res.stdout)


def _example_panel(key: str, signal: dict) -> str:
    preset = signal["presets"][key]
    lp = signal["latest_prices"]["2038"]
    tr_a, tr_b = preset["tranche_a"], preset["tranche_b"]
    ind = preset["live_indicators"]
    mac, don = ind["engine_mac"], ind["engine_donch"]
    tw = preset["target_weights"]["2038"]
    cash_w = preset["target_cash"]
    sc = SCHEMES[key]

    rows = [
        f'<tr><td>MAC(10/30)</td><td>{mac["sma_fast"]:.1f} vs {mac["sma_slow"]:.1f}</td><td class="{"ok" if mac["on"] else "no"}">{"开 ✓" if mac["on"] else "关 ✕"}</td></tr>',
        f'<tr><td>海龟(20/10)</td><td>H20:{don["high_enter"]:.0f} / L10:{don["low_exit"]:.0f}</td><td class="{"ok" if don["on"] else "no"}">{"开 ✓" if don["on"] else "关 ✕"}</td></tr>',
    ]
    c1 = (
        f'<div class="ex-card"><div class="ex-chd">1) 最新双引擎读数（{ind["signal_date"]} 收盘 {ind["signal_price"]:.0f} 円）</div>'
        f'<table class="ex-tbl"><thead><tr><th>引擎</th><th>关键阈值</th><th>状态</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
        f'<div class="ex-res">2038.T 板价 {lp["price"]:,.0f} 円 · 官方 NAV {lp["official_nav"] or "--"} 円'
        + (f'（乖离 {lp["nav_premium_pct"]*100:+.2f}%）' if lp["nav_premium_pct"] is not None else "")
        + "</div></div>"
    )

    if tr_b is not None:
        mix_html = (
            f'• 切片 A（{tr_a["signal_date"]}）：<b>{tr_a["weights"]["2038"]*100:.1f}%</b><br/>'
            f'• 切片 B（{tr_b["signal_date"]}）：<b>{tr_b["weights"]["2038"]*100:.1f}%</b><br/>'
            f'• 合并目标：<b>2038 = {tw*100:.1f}%</b> | <b>现金 = {cash_w*100:.1f}%</b>'
        )
    else:
        mix_html = (
            f'• 有效信号日：{tr_a["signal_date"]}（两引擎各 50% × 上限 {preset["max_weight"]*100:.0f}%）<br/>'
            f'• 当前目标：<b>2038.T = {tw*100:.1f}%</b>（等效原油 {tw*2:.2f}x）<br/>'
            f'• 日元现金防线：<b>{cash_w*100:.1f}%</b>'
        )
    c2 = f'<div class="ex-card"><div class="ex-chd">2) 合成当前目标仓位</div><div class="ex-list">{mix_html}</div></div>'

    nr = preset["next_rebal"]
    next_line = f'▸ 下次巡检/调仓：{nr["next_rebal_date"]}（{nr["next_rebal_weekday"]}）'
    if preset["blockers"]:
        c3 = (
            f'<div class="ex-card warn"><div class="ex-chd">3) 暂勿按本图下单</div>'
            f'<div class="ex-list">{"<br/>".join(preset["blockers"])}。<br/>请以手机页刷新后为准。</div>'
            f'<div class="ex-next">{next_line}</div></div>'
        )
    else:
        plan = first_build_plan(preset, signal, sc["example_cash"])
        lines = [f"• 买 <b>{o['code']}</b>：<b>{o['shares']:,} 口</b>（指値 {o['limitPx']:,} 円）" for o in plan["buyOrders"]]
        if not lines:
            lines.append("• 当前双引擎关闭，目标 100% 现金：<b>现在不买入，空仓等待突破</b>")
        lines.append(f"• 留日元现金：约 <b>{plan['projCash']:,.0f} 円</b>")
        if signal["warnings"]:
            lines.append("• ⚠️ 行情数据有警报，请先看手机页顶部提示")
        c3 = (
            f'<div class="ex-card green"><div class="ex-chd">3) 若现在用 {sc["example_cash"]//10000} 万円首次建仓</div>'
            f'<div class="ex-list">{"<br/>".join(lines)}</div><div class="ex-next">{next_line}</div></div>'
        )
    return "\n        ".join([c1, c2, c3])


def _metric_rows(key: str) -> str:
    sc = SCHEMES[key]
    fc, fm, fs, fend = sc["full"]
    ic, im, _, _ = sc["is"]
    oc, om, os_, oend = sc["oos"]
    rows = (
        ("12.6 年税后年化（2014-06 起）", f"100万→{fend:.1f}万 · {sc['positive_years']}/{sc['total_years']}正年 · 夏普 {fs:.2f}", "amber", f"{fc:+.2f}%/年"),
        ("必须扛住的最大回撤", f"最低点在 {sc['worst']}（买入持有同期为 -99.3%）", "red", f"{fm:.1f}%"),
        ("设计期 14–20 / 盲测期 21–26", f"熊市设计期 {ic:+.1f}%({im:.1f}%) · 样本外夏普 {os_:.2f}", "green", f"{oc:+.1f}% / {om:.1f}%"),
        ("交易频率与平均仓位", f"单边已扣 0.10% 滑点 · 平均仓位 {sc['exposure']:.1f}%", "blue", f"约 {sc['trades']:.1f} 笔/年"),
    )
    html = "\n        ".join(
        f'<div class="mrow"><div class="ml"><b>{t}</b><span>{s}</span></div><div class="mv {c}">{v}</div></div>'
        for t, s, c, v in rows
    )
    return f'{html}\n        <div class="mnote"><b>说明：</b>{sc["note"]}</div>'


def render_html(key: str, signal: dict) -> str:
    sc = SCHEMES[key]
    p: bt.Params = sc["params"]
    cap = p.max_weight
    half = cap / 2.0
    rhythm_short = {
        "daily": "事件触发（日检）",
        "weekly_full": "每周首个交易日",
        "dual_slice": "每月 1 & 11 日",
    }[p.rebalance_mode]
    values = {
        "NAME": sc["name"],
        "ASOF": signal["asof_date"],
        "GENERATED_AT": signal["generated_at_jst"],
        "METRICS_END": METRICS_END,
        "CAP": f"{cap:.0%}",
        "HALF_CAP": f"{half:.0%}",
        "CASH_FLOOR": f"{1.0 - cap:.0%}",
        "HALF_CASH": f"{1.0 - half:.0%}",
        "LADDER": f"0% / {half:.0%} / {cap:.0%}",
        "RHYTHM": sc["rhythm"],
        "RHYTHM_SHORT": rhythm_short,
        "TRADES": f"{sc['trades']:.1f}",
        "ARROW": ARROW,
        "EXAMPLE": _example_panel(key, signal),
        "METRIC_ROWS": _metric_rows(key),
    }
    html = HTML_TEMPLATE
    for k, v in values.items():
        html = html.replace(f"@@{k}@@", v)
    if "@@" in html:
        raise RuntimeError(f"未填充占位符: {html[html.index('@@'):][:40]}")
    return html


def render_png(chrome: str, html: str, dest: Path) -> None:
    from PIL import Image

    with tempfile.TemporaryDirectory() as td:
        html_path, shot = Path(td) / "flowchart_a4.html", Path(td) / "shot.png"
        html_path.write_text(html, encoding="utf-8")
        cmd = [
            chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
            "--force-device-scale-factor=2", "--window-size=827,1400",
            f"--user-data-dir={td}/profile", f"--screenshot={shot}", html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, timeout=120, capture_output=True)
        im = Image.open(shot).convert("RGB")
        if im.width < 1654 or im.height < 2339:
            raise RuntimeError(f"截图尺寸不足：{im.size}")
        im.crop((0, 0, 1654, 2339)).save(dest, dpi=(200, 200), optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="生成方案 2038 A4 高清流程图 PNG")
    ap.add_argument("--signal", type=Path, default=SIGNAL_JSON)
    ap.add_argument("--out-dir", type=Path, default=DOCS_DIR)
    args = ap.parse_args()

    chrome = next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chromium-browser"))), None)
    if not chrome:
        raise RuntimeError("未找到 google-chrome / chromium。")

    signal = json.loads(args.signal.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for key in signal["presets"]:
        dest = out_png(key, args.out_dir)
        render_png(chrome, render_html(key, signal), dest)
        print(f"[OK] {dest} ({dest.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
