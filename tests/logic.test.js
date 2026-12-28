"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const L = require("../docs/logic.js");

const META = { "2038": { lot: 1 } };
const ASSETS = ["2038"];

test("jpxEtfTick and roundTick respect JPX 1-lot floor (>= 1 JPY)", () => {
  // lot === 1 issues (like 2038.T) never use 0.1 or 0.5 JPY ticks
  assert.equal(L.jpxEtfTick(500, 1), 1);
  assert.equal(L.jpxEtfTick(2707, 1), 1);
  assert.equal(L.jpxEtfTick(10000, 1), 1);
  assert.equal(L.jpxEtfTick(10001, 1), 5);
  assert.equal(L.jpxEtfTick(35000, 1), 10);

  // lot !== 1 allows sub-yen ticks below 3000
  assert.equal(L.jpxEtfTick(500, 10), 0.1);
  assert.equal(L.jpxEtfTick(2707, 10), 0.5);

  assert.equal(L.roundTick(2707 * 1.01, "up", 1), 2735);
  assert.equal(L.roundTick(2707 * 0.995, "down", 1), 2693);
});

test("planOrders: fresh init build at 50% target", () => {
  const res = L.planOrders(META, ASSETS, { "2038": 0.5 }, { "2038": 2500 }, { "2038": 0 }, { "2038": 0 }, 1000000, true, 0.01, 0);
  assert.equal(res.sellOrders.length, 0);
  assert.equal(res.buyOrders.length, 1);
  const o = res.buyOrders[0];
  assert.equal(o.code, "2038");
  assert.equal(o.limitPx, 2525);
  assert.equal(o.shares, Math.floor(500000 / 2525));
  assert.ok(res.projCash >= 499000);
});

test("planOrders: full exit ignores 8% drift band and estimates 20.315% withholding tax", () => {
  // Holding ~5% of equity (< 8% band), but target = 0% MUST force full liquidation
  const res = L.planOrders(
    META, ASSETS,
    { "2038": 0.0 },
    { "2038": 3000 },
    { "2038": 20 },      // 60,000 JPY (~5.6% of 1,060,000)
    { "2038": 2000 },    // +20,000 JPY gain -> tax = 4,063 JPY
    1000000, false, 0.01, 0
  );
  assert.equal(res.buyOrders.length, 0);
  assert.equal(res.sellOrders.length, 1);
  assert.equal(res.sellOrders[0].shares, 20);
  assert.ok(Math.abs(res.estTaxWithheld - 20000 * L.TAX_RATE) < 1e-6);
  assert.equal(res.projPos["2038"], 0);
});

test("planOrders: losing sale incurs zero withholding tax", () => {
  const res = L.planOrders(
    META, ASSETS,
    { "2038": 0.0 },
    { "2038": 2000 },
    { "2038": 100 },
    { "2038": 3000 },
    500000, false, 0.01, 0
  );
  assert.equal(res.sellOrders[0].shares, 100);
  assert.equal(res.estTaxWithheld, 0);
});

test("planOrders: drift < 8% holds steady; drift >= 8% rebalances", () => {
  // 200 * 2500 = 500,000; cash = 440,000; total = 940,000 -> curW = 53.19%, target = 50% -> |diff| = 3.19% < 8%
  const hold = L.planOrders(
    META, ASSETS, { "2038": 0.50 }, { "2038": 2500 }, { "2038": 200 }, { "2038": 2000 }, 440000, false, 0.01, 0
  );
  assert.equal(hold.sellOrders.length, 0);
  assert.equal(hold.buyOrders.length, 0);
  assert.equal(hold.holdNotes.length, 1);

  // 240 * 2500 = 600,000; cash = 400,000; total = 1,000,000 -> curW = 60%, target = 50% -> diff = -10% <= -8% -> trim!
  const trim = L.planOrders(
    META, ASSETS, { "2038": 0.50 }, { "2038": 2500 }, { "2038": 240 }, { "2038": 2000 }, 400000, false, 0.01, 0
  );
  assert.equal(trim.sellOrders.length, 1);
  assert.equal(trim.sellOrders[0].shares, 40);
});

test("planOrders: flexible deposit deploys idle cash without selling", () => {
  // Currently 45% in 2038 (within 8% of 50% target), user deposits +200,000 -> triggers buy-only top-up
  const res = L.planOrders(
    META, ASSETS, { "2038": 0.50 }, { "2038": 2500 }, { "2038": 180 }, { "2038": 2400 }, 550000, false, 0.01, 200000
  );
  assert.equal(res.sellOrders.length, 0);
  assert.equal(res.buyOrders.length, 1);
  assert.ok(res.buyOrders[0].shares > 0);
  assert.match(res.buyOrders[0].reason, /新入金/);
});

test("planOrders: 5,000 randomized fuzz invariants", () => {
  // Deterministic PRNG (Mulberry32)
  let seed = 2038001;
  const rand = () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const targets = [0, 0.25, 0.35, 0.5, 0.7];
  const limits = [0, 0.005, 0.01, 0.02];

  for (let i = 0; i < 5000; i++) {
    const px = Math.floor(200 + rand() * 12000);
    const pos = rand() < 0.35 ? 0 : Math.floor(1 + rand() * 800);
    const avg = pos > 0 ? Math.floor(200 + rand() * 12000) : 0;
    const cash = Math.floor(rand() * 4000000);
    const tw = targets[Math.floor(rand() * targets.length)];
    const isInit = pos === 0 && rand() < 0.4;
    const limitPct = limits[Math.floor(rand() * limits.length)];
    const deposit = rand() < 0.2 ? Math.floor(rand() * 500000) : 0;

    const res = L.planOrders(
      META, ASSETS, { "2038": tw }, { "2038": px },
      { "2038": pos }, { "2038": avg }, cash, isInit, limitPct, deposit
    );

    // Never buy and sell the same asset simultaneously
    assert.ok(!(res.sellOrders.length > 0 && res.buyOrders.length > 0));
    // Never short, never negative cash, always integer lots
    assert.ok(res.projPos["2038"] >= 0);
    assert.ok(Number.isInteger(res.projPos["2038"]));
    assert.ok(res.projCash >= -1e-6);
    for (const o of res.buyOrders) {
      assert.ok(Number.isInteger(o.shares) && o.shares > 0);
      assert.ok(o.lockCost <= res.estCashAfterSell + 1e-6);
      assert.ok(o.limitPx >= px);
    }
    for (const o of res.sellOrders) {
      assert.ok(Number.isInteger(o.shares) && o.shares > 0 && o.shares <= pos);
      assert.ok(o.limitPx <= px);
    }
  }
});

test("tradingStatus handles daily, weekly_full, dual_slice, holidays, and stale signals", () => {
  const baseSignal = {
    asof_date: "2026-06-15",
    last_tokyo_date: "2026-06-12",
    tse_closed_weekdays: ["2026-07-20"],
    rebal_schedule: {
      weekly_full: [
        { date: "2026-06-15", tranche: "W", signal_date: "2026-06-12" },
        { date: "2026-06-22", tranche: "W", signal_date: "2026-06-19" },
      ],
      dual_slice: [
        { date: "2026-06-01", tranche: "A", signal_date: "2026-05-29" },
        { date: "2026-06-15", tranche: "B", signal_date: "2026-06-12" },
        { date: "2026-07-01", tranche: "A", signal_date: "2026-06-30" },
      ],
    },
    presets: {
      OIL_STD: { mode: "daily", signal_changed: true, blockers: [], tranche_a: { signal_date: "2026-06-12" }, tranche_b: null },
      OIL_WEEKLY: { mode: "weekly_full", signal_changed: false, blockers: [], tranche_a: { signal_date: "2026-06-12" }, tranche_b: null },
      OIL_DUAL: { mode: "dual_slice", signal_changed: false, blockers: [], tranche_a: { signal_date: "2026-05-29" }, tranche_b: { signal_date: "2026-06-12" } },
    },
  };

  // Monday 2026-06-15 09:30 JST (00:30 UTC)
  const monMorning = Date.parse("2026-06-15T00:30:00Z");
  const stDaily = L.tradingStatus(baseSignal, "OIL_STD", monMorning);
  assert.equal(stDaily.isOpen, true);
  assert.equal(stDaily.signalReady, true);
  assert.equal(stDaily.isRebal, true);
  assert.equal(stDaily.behind, 0);

  const stWeekly = L.tradingStatus(baseSignal, "OIL_WEEKLY", monMorning);
  assert.equal(stWeekly.isRebal, true);
  assert.equal(stWeekly.signalReady, true);
  assert.equal(stWeekly.daysUntilNext, 5);

  const stDual = L.tradingStatus(baseSignal, "OIL_DUAL", monMorning);
  assert.equal(stDual.isRebal, true);
  assert.equal(stDual.tranche, "B");
  assert.equal(stDual.signalReady, true);

  // Tuesday 2026-06-16 09:30 JST with stale signal still from 2026-06-15 -> daily signalReady MUST be false!
  const tueMorning = Date.parse("2026-06-16T00:30:00Z");
  const stStale = L.tradingStatus(baseSignal, "OIL_STD", tueMorning);
  assert.equal(stStale.isOpen, true);
  assert.equal(stStale.signalReady, false);
  assert.equal(stStale.isRebal, false);
  assert.equal(stStale.behind, 1);

  // Holiday Monday 2026-07-20 -> isOpen MUST be false
  const holiday = Date.parse("2026-07-20T01:00:00Z");
  const stHol = L.tradingStatus(baseSignal, "OIL_STD", holiday);
  assert.equal(stHol.isOpen, false);
  assert.equal(stHol.isRebal, false);
});

test("tradingStatus handles V7 weekly_risk_gtc mid-week emergency stop and risk trim", () => {
  const sig = {
    asof_date: "2026-06-16",
    last_tokyo_date: "2026-06-15",
    tse_closed_weekdays: [],
    rebal_schedule: {
      weekly_risk_gtc: [
        { date: "2026-06-15", tranche: "W", signal_date: "2026-06-12" },
        { date: "2026-06-22", tranche: "W", signal_date: "2026-06-19" },
      ],
    },
    presets: {
      OIL_WEEKLY: {
        mode: "weekly_risk_gtc",
        emergency_stop: true,
        risk_trim: false,
        signal_changed: true,
        blockers: [],
        tranche_a: { signal_date: "2026-06-12" },
        tranche_b: null,
      },
    },
  };
  // Tuesday 2026-06-16 09:30 JST (not Monday, yet emergency_stop = true!)
  const tueMorning = Date.parse("2026-06-16T00:30:00Z");
  const st = L.tradingStatus(sig, "OIL_WEEKLY", tueMorning);
  assert.equal(st.isOpen, true);
  assert.equal(st.emergencyStop, true);
  assert.equal(st.riskTrim, false);
  assert.equal(st.isRebal, true);
  assert.equal(st.tranche, "STOP");
  assert.equal(st.signalReady, true);

  // Mid-week risk-off trim (e.g., Phase 3/4 lock-profit trim on Tuesday) -> isRebal = true, tranche = TRIM!
  sig.presets.OIL_WEEKLY.emergency_stop = false;
  sig.presets.OIL_WEEKLY.risk_trim = true;
  const stTrim = L.tradingStatus(sig, "OIL_WEEKLY", tueMorning);
  assert.equal(stTrim.emergencyStop, false);
  assert.equal(stTrim.riskTrim, true);
  assert.equal(stTrim.isRebal, true);
  assert.equal(stTrim.tranche, "TRIM");
  assert.equal(stTrim.signalReady, true);

  // Without emergency_stop or risk_trim on the same Tuesday -> hold until Monday
  sig.presets.OIL_WEEKLY.risk_trim = false;
  const stHold = L.tradingStatus(sig, "OIL_WEEKLY", tueMorning);
  assert.equal(stHold.emergencyStop, false);
  assert.equal(stHold.riskTrim, false);
  assert.equal(stHold.isRebal, false);
});

test("computeAnnualTaxSummary calculates Japanese moving-average PnL, loss offset, and 20.315% tax", () => {
  const logs = [
    // Prior year carry-in: buy 100 @ 2000 -> avg 2000
    { date: "2025-11-10", items: [{ side: "BUY", code: "2038", shares: 100, price: 2000 }] },
    // 2026 add 100 @ 3000 -> moving avg = 2500 (200 shares)
    { date: "2026-02-03", items: [{ side: "BUY", code: "2038", shares: 100, price: 3000 }] },
    // Sell 100 @ 3500 -> +100,000 gain
    { date: "2026-03-10", items: [{ side: "SELL", code: "2038", shares: 100, price: 3500 }] },
    // Sell remaining 100 @ 2200 -> -30,000 loss (intra-year 損益通算 -> net +70,000)
    { date: "2026-05-12", items: [{ side: "SELL", code: "2038", shares: 100, price: 2200 }] },
  ];
  const s2026 = L.computeAnnualTaxSummary(logs, "2026");
  assert.equal(s2026.buyCount, 1);
  assert.equal(s2026.sellCount, 2);
  assert.equal(s2026.ytdGain, 100000);
  assert.equal(s2026.ytdLoss, -30000);
  assert.equal(s2026.ytdRealized, 70000);
  assert.ok(Math.abs(s2026.estTax - 70000 * L.TAX_RATE) < 1e-6);
  assert.ok(Math.abs(s2026.netAfterTax - (70000 - 70000 * L.TAX_RATE)) < 1e-6);

  // Net-loss year incurs zero tax
  const lossLogs = [
    { date: "2026-04-01", items: [{ side: "BUY", code: "2038", shares: 50, price: 4000 }] },
    { date: "2026-04-15", items: [{ side: "SELL", code: "2038", shares: 50, price: 3200 }] },
  ];
  const sLoss = L.computeAnnualTaxSummary(lossLogs, "2026");
  assert.equal(sLoss.ytdRealized, -40000);
  assert.equal(sLoss.estTax, 0);
  assert.equal(sLoss.netAfterTax, -40000);
});

test("planJointOrders: V6_80 normal bull (20% cash) deploys full 20% with zero Scheme A forced selling", () => {
  // Total 10,000,000 JPY: Scheme A = 8,000,000, Cash = 2,000,000, 2038 = 0
  // V7 Stage 1 (OIL_STD target = 0.50, maxW = 0.50 => phase = 1.00) -> buys ~2,000,000 (20% of total)
  const res = L.planJointOrders(
    META, { "2038": 0.50 }, 0.50, { "2038": 2500 }, { "2038": 0 }, { "2038": 0 },
    2000000, 10000000, { profileKey: "V6_80", limitPct: 0.01 }
  );
  assert.equal(res.joint.phase, 1.0);
  assert.equal(res.joint.schemeAVal, 8000000);
  assert.equal(res.joint.oilBudgetYen, 2000000);
  assert.equal(res.joint.isDefenseExpanded, false);
  assert.equal(res.sellOrders.length, 0);
  assert.equal(res.buyOrders.length, 1);
  assert.ok(res.buyOrders[0].shares >= 780 && res.buyOrders[0].shares <= 800);
  assert.ok(res.buyOrders[0].lockCost <= 2000000);
  assert.ok(res.joint.projWeightInTotal >= 0.195 && res.joint.projWeightInTotal <= 0.2001);
  assert.equal(res.joint.splitOrderHint, false);

  // Already holding that 20% oil (800 shares @ 2500 = 2,000,000, cash = 0) -> MUST HOLD (never false-sell!)
  const hold = L.planJointOrders(
    META, { "2038": 0.50 }, 0.50, { "2038": 2500 }, { "2038": 800 }, { "2038": 2400 },
    0, 10000000, { profileKey: "V6_80", limitPct: 0.01 }
  );
  assert.equal(hold.sellOrders.length, 0);
  assert.equal(hold.buyOrders.length, 0);
  assert.equal(hold.joint.oilBudgetYen, 2000000);

  // Legacy V5_80 key seamlessly resolves to V6_80
  const leg = L.planJointOrders(
    META, { "2038": 0.50 }, 0.50, { "2038": 2500 }, { "2038": 0 }, { "2038": 0 },
    30000000, 50000000, { profileKey: "V5_80", limitPct: 0.01 }
  );
  assert.equal(leg.joint.profile.key, "V6_80");
  assert.equal(leg.joint.oilBudgetYen, 25000000);
});

test("planJointOrders: V6_80 defense expansion (Scheme A frees 60% cash) caps oil at 50% and flags split hint >= 15M JPY", () => {
  // Total 50,000,000 JPY: Scheme A defensive (20M held, 30M cash = 60% pool) -> oil caps at 50% = 25.0M JPY!
  const res = L.planJointOrders(
    META, { "2038": 0.50 }, 0.50, { "2038": 2500 }, { "2038": 0 }, { "2038": 0 },
    30000000, 50000000, { profileKey: "V6_80", limitPct: 0.01 }
  );
  assert.equal(res.joint.isDefenseExpanded, true);
  assert.equal(res.joint.oilBudgetYen, 25000000);
  assert.equal(res.joint.targetOilYen, 25000000);
  assert.equal(res.buyOrders.length, 1);
  assert.ok(res.joint.projWeightInTotal <= 0.5001 && res.joint.projWeightInTotal >= 0.49);
  assert.equal(res.joint.splitOrderHint, true);

  // Stage 3 Climax (target = 0.25 / 0.50 => phase = 0.50) -> halves target to 25.0% of total (12.5M JPY)
  const clx = L.planJointOrders(
    META, { "2038": 0.25 }, 0.50, { "2038": 2500 }, { "2038": 10000 }, { "2038": 2000 },
    5000000, 50000000, { profileKey: "V6_80", limitPct: 0.01 }
  );
  assert.equal(clx.joint.phase, 0.5);
  assert.equal(clx.joint.targetOilYen, 12500000);
  assert.equal(clx.sellOrders.length, 1);
  assert.equal(clx.sellOrders[0].shares, 5000);
});

test("planJointOrders: V6_85 caps at 45% and 2,000 randomized fuzz invariants never overdraft or exceed capDef", () => {
  let seed = 2038086;
  const rand = () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const profiles = ["V6_80", "V6_85"];
  const phases = [0, 0.25, 0.5, 0.7, 1.0];

  for (let i = 0; i < 2000; i++) {
    const prof = profiles[i % 2];
    const capDef = L.JOINT_PROFILES[prof].capDef;
    const px = Math.floor(500 + rand() * 8000);
    const shares = rand() < 0.4 ? 0 : Math.floor(1 + rand() * 2000);
    const avg = shares > 0 ? Math.floor(500 + rand() * 8000) : 0;
    const cash = Math.floor(rand() * 20000000);
    const extraSchemeA = Math.floor(rand() * 40000000);
    const totEq = shares * px + cash + extraSchemeA;
    const ph = phases[Math.floor(rand() * phases.length)];

    const res = L.planJointOrders(
      META, { "2038": ph * 0.5 }, 0.5, { "2038": px }, { "2038": shares }, { "2038": avg },
      cash, totEq, { profileKey: prof, limitPct: 0.01 }
    );
    assert.ok(!(res.sellOrders.length > 0 && res.buyOrders.length > 0));
    assert.ok(res.projCash >= -1e-6);
    assert.ok(res.projPos["2038"] >= 0 && Number.isInteger(res.projPos["2038"]));
    assert.ok(res.joint.targetOilYen <= res.joint.totalAccountEq * capDef + 1e-6);
    assert.ok(res.joint.targetOilYen <= res.joint.oilPoolEq + 1e-6);
    if (ph === 0) assert.equal(res.projPos["2038"], 0);
  }
});
