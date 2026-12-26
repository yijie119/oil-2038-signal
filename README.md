# 方案 2038 · 原油 2 倍做多择时与风控实盘助手（PWA + GitHub Actions）

> **隐私边界**：本仓库仅托管**公开行情信号计算**、回测研究脚本与静态网页，**不包含任何个人持仓、金额或账户信息**。你的持仓、取得单价与现金余额只保存在你自己的手机/电脑浏览器本地，或通过你自己的 Secret Gist 同步（不公开列出，但未加密）。

专为东京证券交易所 **2038.T（NEXT NOTES ドバイ原油先物 ダブル・ブル ETN，2 倍做多迪拜原油期货）** 打造的**单标的趋势择时 + 硬顶现金防线**实盘系统。

---

## 核心策略与 12.6 年税后实证（2014-06-02 ～ 2026-12-24）

> 统一口径：日本 **特定口座（20.315% 移动平均法实时扣税 + 年内盈亏互抵退税）**、单边 **0.10%** 摩擦成本、严守 `≤ t-1` 信号收盘定型后次日执行、初始资金 **100 万円**、基于野村官方每日偿还基准价（3,342 交易日）。

核心引擎采用经设计期（2014–2020）与样本外（2021–2026）及 2002–2013 合成前史三重验证的 **双 CTA 趋势投票引擎**：
- **引擎 1（50% 权）· 均线交叉 `MAC(10/30)`**：10 日均线 > 30 日均线时激活，捕捉平稳趋势。
- **引擎 2（50% 权）· 通道突破 `Donchian(20/10)`**：突破前 20 日高点入场、跌破前 10 日低点立即离场，避免单日暴跌硬扛。
- **硬顶现金防线 + 8% 防税损缓冲带**：三档目标仓位 `0% / 25% / 50%`（进攻版 `0% / 35% / 70%`），永久保留至少 50%（或 30%）日元现金缓冲；常规调仓仅在偏离 ≥ 8% 时执行，双引擎转空（目标 0%）则无视缓冲带强制清仓。

| 版本键 | 定位与操作节奏 | 仓位三档 | 全期税后年化 | 最大回撤 | 夏普 | 100 万期末 | 样本外 21–26 年化 | 年均交易 | 平均仓位 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`OIL_STD`**（主推） | 事件触发（日度收盘巡检，约 92% 日不动） | `0 / 25 / 50%` | **+9.51%** | **-35.4%** | **0.50** | **312.8 万** | **+14.86%** | 19.5 笔 | 23.8% |
| **`OIL_AGG`**（进攻） | 事件触发（高弹性卫星仓，硬顶 70%） | `0 / 35 / 70%` | **+11.73%** | -48.7% | 0.50 | 402.5 万 | +18.41% | 18.8 笔 | 33.2% |
| **`OIL_WEEKLY`**（周频） | 每周首个东证交易日调仓（省心） | `0 / 25 / 50%` | +7.19% | -42.4% | 0.42 | 239.2 万 | +15.77% | 14.7 笔 | 24.0% |
| **`OIL_DUAL`**（双切片） | 每月第 1 & 第 11 交易日（与 `scheme-a-signal`/`CN-` 同日） | `0 / 25 / 50%` | +6.53% | **-33.8%** | 0.38 | 221.2 万 | +14.79% | 14.3 笔 | 23.8% |
| *对照：原版 3/6/12M 双切片* | 原 `scheme-a-signal` 规则直译（50% 上限） | 0～50% | +1.70% | -53.1% | 0.20 | 123.5 万 | +13.1% | 4.1 笔 | 27.3% |
| *基准：买入持有 100% 2038* | 不择时满仓硬扛 | 100% | **-11.70%** | **-99.3%** | 0.31 | **20.9 万** | +39.7% | 0.1 笔 | 100.0% |

> **实事求是的风险提示（必读）**：
> 1. **震荡年必然磨损**：2025 年原油反复拉锯，`OIL_STD` 单年税后 **-25.9%**，2025–2026 累计最大回撤 **-35.4%**，绝非稳健低波核心仓，建议仅作为卫星风险仓位配置。
> 2. **ETN 专属结构风险**：2038.T 为野村发行的无担保 ETN（存在发行人信用风险），**2033-02-07 到期强制偿还**，不适用日本新 NISA（仅特定口座），极端行情涨跌停可能导致二级市场收盘价严重偏离官方 NAV（如 2026-03-09 曾出现 -18.75% 折价），下单前务必核对东证 iNAV。

---

## 5 分钟一次性部署到你的 GitHub（永久免费）

### 第 1 步：在 GitHub 新建一个 Public 仓库
1. 登录 [GitHub](https://github.com) → 右上角 `+` → **New repository**。
2. 仓库名填例如 `oil-2038-signal`，勾选 **Public**（免费账号需 Public 才能启用 GitHub Pages），不要勾选 Initialize README → 点 **Create repository**。

### 第 2 步：把本目录推送上去
在终端进入本目录执行（把 `<你的用户名>` 换成你的 GitHub 用户名）：

```bash
git init -b main
git add .
git commit -m "init: 2038 crude oil 2x bull CTA timing model, PWA and daily workflow"
git remote add origin https://github.com/<你的用户名>/oil-2038-signal.git
git push -u origin main
```

### 第 3 步：开启 GitHub Pages（生成专属手机网址）
1. 进入刚建好的仓库 → **Settings** → 左侧 **Pages**。
2. **Source** 下拉框选 **`GitHub Actions`**（会自动保存）。
3. 进入仓库 **Actions** 标签 → 点击左侧 `Daily Scheme 2038 Signal & Pages Deploy` → 点一次 **Run workflow** 触发首次实时部署。
4. 等待约 1 分钟绿勾完成后，访问 `https://<你的用户名>.github.io/oil-2038-signal/` 即可使用！

### 第 4 步：日常自动更新、ETN 折溢价护栏与提醒
- **定时调度**：每个东证工作日安排在晨间 **06:20 / 07:05 / 07:50 JST**（开盘前更新）以及盘后 **17:40 JST**（东证收盘与野村官方 NAV 发布后）自动运行，重复安排以防 GitHub Actions 队列延迟。
- **双源无缝校验**：`scripts/update_signal.py` 同时抓取野村官方每日 NAV Excel（`note_data2038.xlsx`）与 Yahoo Finance `2038.T` / `2039.T` / `BZ=F` / `CL=F` 行情；若官方 NAV 尚未发布当日数据，自动以东证收盘涨跌幅顺延拼接，并在 **市价偏离 NAV ≥ 3%** 或 **与反向 ETN 2039 偏差 > 15%** 时发出黄色/红色风险警示。
- **安全门控**：若最新信号日数据缺失或超过开盘仍未更新，网页会自动冻结下单清单并提示手动点击 `Run workflow`。
- **Webhook 推送**：在 **Settings → Secrets and variables → Actions** 中添加 `NOTIFY_WEBHOOK`（支持 Slack / Discord / 企业微信 / 飞书 / 钉钉，详见 `scripts/notify.py`），可选添加 `PAGES_URL`。默认仅在**主推版 `OIL_STD` 发生仓位档位切换**、**周频/双切片到达调仓日**或**出现阻断/折溢价异常**时才发推送，平时静默不打扰。

### 第 5 步：添加到手机桌面 & 多端同步
- **iPhone (Safari)**：打开网址 → 底部 **分享** → **添加到主屏幕**。
- **Android (Chrome)**：打开网址 → 右上角 `⋮` → **添加到主屏幕 / 安装应用**。
- **多端同步**：点击页面右上角 **☁️ 同步**，可一键复制 JSON 状态码导入另一设备，或填入仅勾选 `gist` 权限的 GitHub Classic Token 开启私有 Gist 同步（Secret Gist 不被搜索，但内容未加密）。

---

## 本地研究、终端 CLI 与测试

```bash
# 1. 创建虚拟环境并安装依赖
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest

# 2. 运行完整验证测试（Python 引擎/信号/流程图/预览 + Node.js 订单逻辑随机不变量）
pytest -v tests && node --test tests/*.test.js

# 3. 拉取全量历史数据（保存到 research/data/，不提交到 Git）
python research/fetch_data.py

# 4. 复现参数探索、红队审计与 300 DPI 中文图表
python research/study.py
python research/redteam.py
python research/generate_charts.py

# 5. 更新实时信号、重绘 4 张 A4 流程图与交互式回测预览页
python scripts/update_signal.py
python scripts/generate_flowchart_a4.py
python scripts/generate_backtest_preview.py

# 6. 终端一键查看今日信号与建仓/调仓指令（零网页依赖）
python scripts/signal_cli.py --preset OIL_STD --cash 1000000 --init
python scripts/signal_cli.py --preset OIL_STD --shares 180 --avg-cost 2500 --cash 500000
```

---

## 仓库目录与文档导航

- [`research/RESULTS.md`](research/RESULTS.md) — 完整量化研究与 8 项红队审计报告（滑点、延迟、跳空、真实 2038.T Open、参数高原、工作日运气、Block Bootstrap 统计检验、2002–2013 合成前史）。
- [`reports/方案2038_原油2倍做多择时与风控策略定稿手册.md`](reports/方案2038_原油2倍做多择时与风控策略定稿手册.md) — 图文版策略定稿手册与实盘五条铁律。
- `docs/index.html` & `docs/logic.js` — 移动端 PWA 主页面与纯前端订单计算内核（与 `research/backtest.py` 逐笔一致）。
- `docs/scheme_2038_logic_flowchart_a4_<版本键>.png` — 4 张 200 DPI A4 竖版逻辑与实盘操作流程图（`OIL_STD` / `OIL_AGG` / `OIL_WEEKLY` / `OIL_DUAL`），每次部署前随最新信号刷新。
- `docs/backtest_preview.html` — 12.6 年交互式净值与持仓回测预览页（内嵌 100 万円归一化曲线，不含原始行情 CSV）。
- `scripts/update_signal.py` / `scripts/schedule_gate.py` / `scripts/notify.py` / `scripts/signal_cli.py` — 每日自动化信号更新、调度门控、Webhook 推送与终端命令行工具。
