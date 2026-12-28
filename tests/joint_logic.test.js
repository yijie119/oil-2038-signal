const test = require("node:test");
const assert = require("node:assert/strict");
const J = require("../docs/joint_logic.js");

const SA_META = {
  "1579": { lot: 10, short: "日股 2x", name: "日経ブル2倍(1579)" },
  "1458": { lot: 1,  short: "日股 2x", name: "楽天 日経225レバ 2x" },
  "1545": { lot: 10, short: "纳指 100", name: "NF ナスダック100" },
  "314A": { lot: 10, short: "实物黄金", name: "iShares 黄金(円)" },
};
const OIL_META = {
  "2038": { lot: 1, short: "原油 2x", name: "NEXT NOTES 原油2x" },
};

function mockSaSignal({ asof = "2027-01-04", weights = { "1579": 0.4, "1545": 0.3, "314A": 0.3 }, isRebal = true } = {}) {
  const sumW = Object.values(weights).reduce((s, v) => s + v, 0);
  return {
    schema_version: 2,
    asof_date: asof,
    last_tokyo_date: "2026-12-30",
    tse_closed_weekdays: ["2027-01-01"],
    rebal_schedule: [
      { date: "2027-01-04", tranche: "A", signal_date: "2026-12-30" },
      { date: "2027-01-19", tranche: "B", signal_date: "2027-01-18" },
    ],
    asset_meta: SA_META,
    presets: {
      A_1579: {
        label: "方案 A · 标准版",
        mode: "A",
        assets: ["1579", "1545", "314A"],
        is_rebal_today: isRebal,
        blockers: [],
        target_weights: weights,
        target_cash: Math.max(0, 1 - sumW),
        tranche_a: { signal_date: "2026-12-30" },
        tranche_b: { signal_date: "2026-12-14" },
      },
    },
  };
}

function mockOilSignal({ asof = "2027-01-04", oilW = 0.50, mode = "daily", signalChanged = true } = {}) {
  return {
    schema_version: 7,
    asof_date: asof,
    last_tokyo_date: "2026-12-30",
    tse_closed_weekdays: ["2027-01-01"],
    rebal_schedule: {
      weekly_full: [{ date: "2027-01-04", tranche: "W", signal_date: "2026-12-30" }],
    },
    asset_meta: OIL_META,
    presets: {
      OIL_STD: {
        label: "2038-Std",
        mode,
        max_weight: 0.50,
        assets: ["2038"],
        signal_changed: signalChanged,
        blockers: [],
        target_weights: { "2038": oilW },
        target_cash: Math.max(0, 1 - oilW),
      },
    },
  };
}

const PRICES = { "1579": 605.4, "1545": 227.5, "314A": 277.4, "2038": 2700 };
const MS_REBAL_DAY = Date.parse("2027-01-04T00:30:00Z"); // 2027-01-04 09:30 JST (Tranche A day!)
const MS_NON_TRANCHE = Date.parse("2027-01-06T00:30:00Z"); // 2027-01-06 09:30 JST (Wed, NOT SA tranche day)

test("computeJointTargets: V6_80 normal bull (80A+20%) vs full defense expansion (0A+50%) & V6_85 (15->45%)", () => {
  const saBull = mockSaSignal({ weights: { "1579": 0.4, "1545": 0.3, "314A": 0.3 } }).presets.A_1579;
  const oilFull = mockOilSignal({ oilW: 0.50 }).presets.OIL_STD;
  const jt = J.computeJointTargets(saBull, oilFull, "V6_80");
  assert.ok(Math.abs(jt.targetW["1579"] - 0.32) < 1e-9);
  assert.ok(Math.abs(jt.targetW["1545"] - 0.24) < 1e-9);
  assert.ok(Math.abs(jt.targetW["314A"] - 0.24) < 1e-9);
  assert.ok(Math.abs(jt.targetW["2038"] - 0.20) < 1e-9);
  assert.equal(jt.isDefenseExpanded, false);

  // Scheme A 100% defensive cash -> V6_80 expands oil budget to 50%, V6_85 to 45%
  const saDef = mockSaSignal({ weights: { "1579": 0, "1545": 0, "314A": 0 } }).presets.A_1579;
  const jtDef80 = J.computeJointTargets(saDef, oilFull, "V5_80"); // legacy alias -> V6_80
  assert.equal(jtDef80.profile.key, "V6_80");
  assert.equal(jtDef80.isDefenseExpanded, true);
  assert.ok(Math.abs(jtDef80.oilBudgetRatio - 0.50) < 1e-9);
  assert.ok(Math.abs(jtDef80.targetW["2038"] - 0.50) < 1e-9);

  const jtDef85 = J.computeJointTargets(saDef, oilFull, "V6_85");
  assert.ok(Math.abs(jtDef85.oilBudgetRatio - 0.45) < 1e-9);
});

test("planCockpitOrders: non-tranche oil breakout day NEVER touches Scheme A (strict zero-forced-sell)", () => {
  const saSig = mockSaSignal({ asof: "2027-01-06", weights: { "1579": 0.4, "1545": 0.3, "314A": 0.3 }, isRebal: false });
  const oilSig = mockOilSignal({ asof: "2027-01-06", oilW: 0.50, signalChanged: true });
  oilSig.last_tokyo_date = "2027-01-05";
  // Existing Scheme A drifted up to 84% (8.4M), leaving only 1.6M cash (16%), 2038 = 0
  const pos = { "1579": 5500, "1545": 11000, "314A": 9200, "2038": 0 };
  const plan = J.planCockpitOrders(saSig, "A_1579", oilSig, "OIL_STD", PRICES, pos, {}, 1600000, {
    profileKey: "V6_80", limitPct: 0.01, ms: MS_NON_TRANCHE,
  });
  assert.equal(plan.saCanAct, false);
  assert.equal(plan.oilCanAct, true);
  assert.equal(plan.sellOrders.length, 0);
  assert.equal(plan.buyOrders.length, 1);
  assert.equal(plan.buyOrders[0].code, "2038");
  assert.ok(plan.buyOrders[0].lockCost <= 1600000);
  // Scheme A positions untouched!
  assert.equal(plan.projPos["1579"], 5500);
  assert.equal(plan.projPos["1545"], 11000);
  assert.equal(plan.projPos["314A"], 9200);
});

test("planCockpitOrders: dual rebalance respects mixed JPX lots/ticks & computes unified 4-asset 損益通算 tax", () => {
  // On Tranche A day: 1579 goes to 0 (sells at profit +300,000), 2038 goes to 0 (sells at loss -100,000), 314A buys
  const saSig = mockSaSignal({ asof: "2027-01-04", weights: { "1579": 0, "1545": 0, "314A": 1.0 } });
  const oilSig = mockOilSignal({ asof: "2027-01-04", oilW: 0.0, signalChanged: true });
  const pos = { "1579": 1000, "1545": 0, "314A": 0, "2038": 200 };
  // 1579: 1000 * (605.4 - 305.4) = +300,000 profit; 2038: 200 * (2700 - 3200) = -100,000 loss
  const avg = { "1579": 305.4, "2038": 3200 };
  const plan = J.planCockpitOrders(saSig, "A_1579", oilSig, "OIL_STD", PRICES, pos, avg, 2000000, {
    profileKey: "V6_80", limitPct: 0.01, ms: MS_REBAL_DAY, ytdRealizedBefore: 0,
  });
  assert.equal(plan.saCanAct, true);
  assert.equal(plan.oilCanAct, true);
  assert.equal(plan.sellOrders.length, 2);
  assert.ok(Math.abs(plan.batchRealizedPnl - 200000) < 1e-6);
  // Exact 損益通算: tax on net +200,000 (40,630) instead of naive 300,000 (60,945) -> saves 20,315!
  assert.ok(Math.abs(plan.estNetTaxDelta - 200000 * J.TAX_RATE) < 1e-4);
  assert.ok(Math.abs(plan.estOffsetRefund - 100000 * J.TAX_RATE) < 1e-4);
  // 314A buy respects 10-share lot & 0.1 JPY tick
  assert.equal(plan.buyOrders.length, 1);
  assert.equal(plan.buyOrders[0].code, "314A");
  assert.equal(plan.buyOrders[0].shares % 10, 0);
  assert.ok(plan.estBuyLock <= plan.estCashAfterSell + 1e-6);
});

test("planCockpitOrders: defense expansion >= 15M JPY triggers splitOrderHint on 2038.T", () => {
  const saSig = mockSaSignal({ asof: "2027-01-04", weights: { "1579": 0, "1545": 0, "314A": 0 } });
  const oilSig = mockOilSignal({ asof: "2027-01-04", oilW: 0.50, signalChanged: true });
  const plan = J.planCockpitOrders(saSig, "A_1579", oilSig, "OIL_STD", PRICES, { "1579": 0, "1545": 0, "314A": 0, "2038": 0 }, {}, 50000000, {
    profileKey: "V6_80", isInit: true, limitPct: 0.01, ms: MS_REBAL_DAY,
  });
  assert.equal(plan.buyOrders.length, 1);
  assert.equal(plan.buyOrders[0].code, "2038");
  assert.equal(plan.splitOrderHint, true);
  assert.ok(plan.projW["2038"] <= 0.5001 && plan.projW["2038"] >= 0.49);
});

test("computeUnifiedTaxSummary: calculates 4-asset moving-average PnL and exact 損益通算 tax savings", () => {
  const logs = [
    // Newest first
    { date: "2026-11-05", items: [{ side: "SELL", code: "1579", shares: 1000, price: 500, avgBefore: 700, realizedPnl: -200000 }] },
    { date: "2026-06-15", items: [{ side: "SELL", code: "2038", shares: 500,  price: 3000, avgBefore: 2000, realizedPnl: 500000 }] },
    { date: "2026-03-02", items: [
      { side: "BUY", code: "2038", shares: 500, price: 2000 },
      { side: "BUY", code: "1579", shares: 1000, price: 700 },
    ] },
  ];
  const s = J.computeUnifiedTaxSummary(logs, "2026");
  assert.equal(s.ytdGain, 500000);
  assert.equal(s.ytdLoss, -200000);
  assert.equal(s.ytdRealized, 300000);
  assert.ok(Math.abs(s.taxSavedByOffset - 200000 * J.TAX_RATE) < 1e-4);
  assert.ok(Math.abs(s.estTax - 300000 * J.TAX_RATE) < 1e-4);
  assert.equal(s.perAsset["2038"].realized, 500000);
  assert.equal(s.perAsset["1579"].realized, -200000);
});

test("planCockpitOrders: 3,000 randomized 4-asset fuzz invariants", () => {
  let seed = 20261228;
  const rand = () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const profiles = ["V6_80", "V6_85"];
  const oilPhases = [0, 0.25, 0.5, 0.7, 1.0];

  for (let i = 0; i < 3000; i++) {
    const prof = profiles[i % 2];
    const capDef = J.JOINT_PROFILES[prof].capDef;
    const rawW = [rand(), rand(), rand()].map((v) => (v < 0.35 ? 0 : v));
    const sRaw = rawW.reduce((a, b) => a + b, 0);
    const scaleSA = sRaw > 1 ? 1 / sRaw : 1;
    const saWeights = { "1579": rawW[0] * scaleSA, "1545": rawW[1] * scaleSA, "314A": rawW[2] * scaleSA };
    const oilW = oilPhases[Math.floor(rand() * oilPhases.length)] * 0.50;
    const isRebal = rand() < 0.5;
    const saSig = mockSaSignal({ asof: isRebal ? "2027-01-04" : "2027-01-06", weights: saWeights, isRebal });
    const oilSig = mockOilSignal({ asof: isRebal ? "2027-01-04" : "2027-01-06", oilW, signalChanged: true });
    if (!isRebal) oilSig.last_tokyo_date = "2027-01-05";

    const px = {
      "1579": Math.round((300 + rand() * 1500) * 10) / 10,
      "1545": Math.round((150 + rand() * 800) * 10) / 10,
      "314A": Math.round((180 + rand() * 600) * 10) / 10,
      "2038": Math.floor(800 + rand() * 5000),
    };
    const pos = {
      "1579": rand() < 0.4 ? 0 : Math.floor(1 + rand() * 400) * 10,
      "1545": rand() < 0.4 ? 0 : Math.floor(1 + rand() * 400) * 10,
      "314A": rand() < 0.4 ? 0 : Math.floor(1 + rand() * 400) * 10,
      "2038": rand() < 0.5 ? 0 : Math.floor(1 + rand() * 500),
    };
    const avg = {
      "1579": pos["1579"] ? Math.round((300 + rand() * 1500) * 10) / 10 : 0,
      "1545": pos["1545"] ? Math.round((150 + rand() * 800) * 10) / 10 : 0,
      "314A": pos["314A"] ? Math.round((180 + rand() * 600) * 10) / 10 : 0,
      "2038": pos["2038"] ? Math.floor(800 + rand() * 5000) : 0,
    };
    const cash = Math.floor(rand() * 30000000);
    const deposit = rand() < 0.2 ? Math.floor(rand() * 5000000) : 0;

    const plan = J.planCockpitOrders(saSig, "A_1579", oilSig, "OIL_STD", px, pos, avg, cash, {
      profileKey: prof,
      deposit,
      isInit: rand() < 0.1,
      limitPct: 0.01,
      ms: isRebal ? MS_REBAL_DAY : MS_NON_TRANCHE,
      ytdRealizedBefore: (rand() - 0.5) * 1000000,
    });

    const soldCodes = new Set(plan.sellOrders.map((o) => o.code));
    const boughtCodes = new Set(plan.buyOrders.map((o) => o.code));
    for (const c of soldCodes) assert.ok(!boughtCodes.has(c), `Simultaneous buy+sell on ${c}`);
    for (const o of [...plan.sellOrders, ...plan.buyOrders]) {
      const lot = plan.meta[o.code].lot;
      assert.equal(o.shares % lot, 0, `${o.code} shares ${o.shares} not multiple of lot ${lot}`);
      assert.ok(o.shares > 0 && o.limitPx > 0);
    }
    assert.ok(plan.estBuyLock <= plan.estCashAfterSell + 1e-5, `Overdraft: lock ${plan.estBuyLock} > cash ${plan.estCashAfterSell}`);
    assert.ok(plan.projCash >= -1e-5);
    if (!plan.saCanAct) {
      assert.equal(plan.sellOrders.filter((o) => o.group === "SA").length, 0);
      assert.equal(plan.buyOrders.filter((o) => o.group === "SA").length, 0);
    }
    if (plan.oilCanAct && oilW === 0) assert.equal(plan.projPos["2038"], 0);
    if (plan.buyOrders.some((o) => o.code === "2038")) {
      assert.ok(plan.projW["2038"] <= capDef + 0.015, `Oil projW ${plan.projW["2038"]} > capDef ${capDef}`);
    }
  }
});
