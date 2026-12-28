// Pure 4-asset V6 joint cockpit engine (scheme-a-signal + oil-2038-signal)
// Zero DOM and zero network, so Node tests can verify every order, lot, tick,
// zero-forced-sell, and Japanese 特定口座 intra-year 損益通算 tax invariant directly.
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.JointCockpit = api;
})(typeof self !== "undefined" ? self : this, function () {
  const TAX_RATE = 0.20315;
  const SA_DRIFT_BAND = 0.08;
  const SPLIT_ORDER_THRESHOLD_JPY = 15000000; // 1,500万円 liquidity split warning for 2038.T

  const JOINT_PROFILES = {
    V6_80: { key: "V6_80", label: "Joint-V6 零强卖 80A + 油(20→50%)", coreRatio: 0.80, capBull: 0.20, capDef: 0.50 },
    V6_85: { key: "V6_85", label: "Joint-V6 零强卖 85A + 油(15→45%)", coreRatio: 0.85, capBull: 0.15, capDef: 0.45 },
  };
  const LEGACY_PROFILE_ALIAS = { V5_80: "V6_80", V5_85: "V6_85" };

  function normalizeProfileKey(k) {
    const mapped = LEGACY_PROFILE_ALIAS[k] || k;
    return JOINT_PROFILES[mapped] ? mapped : "V6_80";
  }

  const fmtSignedPct = (v, d = 1) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(d)}%`;

  // JPX ETF/ETN 呼値の単位: lot>=10 uses TOPIX500 tick table; lot===1 never goes below 1円 (since 2025-05-07).
  function jpxEtfTick(price, lot = 10) {
    if (lot !== 1 && price <= 1000) return 0.1;
    if (lot !== 1 && price <= 3000) return 0.5;
    if (price <= 10000) return 1;
    if (price <= 30000) return 5;
    if (price <= 100000) return 10;
    if (price <= 300000) return 50;
    return 100;
  }

  function roundTick(price, dir = "up", lot = 10) {
    const tick = jpxEtfTick(price, lot);
    let val;
    if (dir === "up") val = Math.ceil(price / tick - 1e-9) * tick;
    else if (dir === "down") val = Math.floor(price / tick + 1e-9) * tick;
    else val = Math.round(price / tick) * tick;
    return tick < 1 ? Number(val.toFixed(1)) : Math.round(val);
  }

  function jstNow(ms = Date.now()) {
    const iso = new Date(ms + 9 * 3600 * 1000).toISOString();
    return { date: iso.slice(0, 10), minutes: Number(iso.slice(11, 13)) * 60 + Number(iso.slice(14, 16)) };
  }

  function addDays(date, n) {
    return new Date(Date.parse(date + "T00:00:00Z") + n * 86400000).toISOString().slice(0, 10);
  }

  // Exact parity with scheme-a-signal/docs/logic.js tradingStatus()
  function schemeATradingStatus(signal, presetKey, ms = Date.now()) {
    const p = signal.presets[presetKey];
    const { date: today, minutes } = jstNow(ms);
    if (!signal.rebal_schedule) {
      const fresh = signal.asof_date === today;
      return {
        today, isOpen: !!(signal.calendar && signal.calendar.is_tse_open_today),
        isRebal: fresh && !!p.is_rebal_today,
        tranche: signal.calendar && signal.calendar.is_tranche_a_day ? "A" : "B",
        signalReady: fresh, blockers: p.blockers || [], next: null, last: null, lastReady: true,
        daysUntilNext: 0, behind: fresh ? 0 : 2,
      };
    }
    const closed = new Set(signal.tse_closed_weekdays || []);
    const isTradingDay = (d) => {
      const wd = new Date(d + "T00:00:00Z").getUTCDay();
      return wd !== 0 && wd !== 6 && !closed.has(d);
    };
    const events = signal.rebal_schedule.filter((e) => p.mode === "A" || e.tranche === "A");
    const has = (e) => {
      const tr = e.tranche === "A" ? p.tranche_a : p.tranche_b;
      return !!tr && tr.signal_date === e.signal_date && signal.asof_date >= e.date;
    };
    const todayEvent = events.find((e) => e.date === today) || null;
    const past = events.filter((e) => e.date <= today);
    const last = past.length ? past[past.length - 1] : null;
    const next = events.find((e) => e.date > today) || null;
    let daysUntilNext = 0;
    if (next) for (let d = addDays(today, 1); d <= next.date; d = addDays(d, 1)) if (isTradingDay(d)) daysUntilNext += 1;
    let latest = today;
    if (minutes < 9 * 60) latest = addDays(latest, -1);
    while (!isTradingDay(latest)) latest = addDays(latest, -1);
    let behind = 0;
    for (let d = addDays(signal.asof_date, 1); d <= latest; d = addDays(d, 1)) if (isTradingDay(d)) behind += 1;
    return {
      today,
      isOpen: isTradingDay(today),
      isRebal: !!todayEvent,
      tranche: todayEvent ? todayEvent.tranche : null,
      signalReady: todayEvent ? has(todayEvent) : true,
      last,
      lastReady: last ? has(last) : true,
      next,
      daysUntilNext,
      blockers: p.blockers || [],
      behind,
    };
  }

  // Exact parity with oil-2038-signal/docs/logic.js tradingStatus()
  function oilTradingStatus(signal, presetKey, ms = Date.now()) {
    const p = signal.presets[presetKey];
    const { date: today, minutes } = jstNow(ms);
    const closed = new Set(signal.tse_closed_weekdays || []);
    const isTradingDay = (d) => {
      const wd = new Date(d + "T00:00:00Z").getUTCDay();
      return wd !== 0 && wd !== 6 && !closed.has(d);
    };
    const isOpen = isTradingDay(today);

    let prevSession = addDays(today, -1);
    while (!isTradingDay(prevSession)) prevSession = addDays(prevSession, -1);

    let latestExpected = today;
    if (minutes < 8 * 60 + 30) latestExpected = addDays(latestExpected, -1);
    while (!isTradingDay(latestExpected)) latestExpected = addDays(latestExpected, -1);

    let behind = 0;
    for (let d = addDays(signal.asof_date, 1); d <= latestExpected; d = addDays(d, 1)) {
      if (isTradingDay(d)) behind += 1;
    }

    const freshToday = signal.asof_date >= today || (signal.last_tokyo_date >= prevSession && signal.asof_date >= prevSession);

    if (p.mode === "daily") {
      const flipped = !!p.signal_changed;
      return {
        today, isOpen,
        isRebal: isOpen && freshToday && flipped,
        tranche: flipped ? "WAVE" : null,
        signalReady: freshToday,
        last: null, lastReady: freshToday, next: null, daysUntilNext: 0,
        blockers: p.blockers || [], behind, mode: "daily",
      };
    }

    const schedKey = (p.mode === "weekly_gtc" || p.mode === "weekly_risk_gtc") ? "weekly_full" : p.mode;
    const events = (signal.rebal_schedule && signal.rebal_schedule[schedKey]) || [];
    const todayEvent = events.find((e) => e.date === today) || null;
    const past = events.filter((e) => e.date <= today);
    const last = past.length ? past[past.length - 1] : null;
    const next = events.find((e) => e.date > today) || null;
    let daysUntilNext = 0;
    if (next) for (let d = addDays(today, 1); d <= next.date; d = addDays(d, 1)) if (isTradingDay(d)) daysUntilNext += 1;

    const hasEvent = (e) => !!e && signal.asof_date >= e.date && signal.last_tokyo_date >= e.signal_date;
    const isEmergencyStop = (p.mode === "weekly_gtc" || p.mode === "weekly_risk_gtc") && isOpen && freshToday && !!p.emergency_stop;
    const isRiskTrim = p.mode === "weekly_risk_gtc" && isOpen && freshToday && !!p.risk_trim;

    return {
      today, isOpen,
      isRebal: !!todayEvent || isEmergencyStop || isRiskTrim,
      tranche: isEmergencyStop ? "STOP" : (isRiskTrim ? "TRIM" : (todayEvent ? todayEvent.tranche : null)),
      signalReady: todayEvent ? hasEvent(todayEvent) : freshToday,
      last, lastReady: last ? hasEvent(last) : true, next, daysUntilNext,
      blockers: p.blockers || [], behind, mode: p.mode,
      emergencyStop: isEmergencyStop, riskTrim: isRiskTrim,
    };
  }

  // Compute exact V6 4-asset joint target weights (guaranteed sum(targetW) <= 1.0, zero Scheme A forced selling)
  function computeJointTargets(saPreset, oilPreset, profileKey = "V6_80") {
    const profile = JOINT_PROFILES[normalizeProfileKey(profileKey)];
    const saAssets = saPreset.assets.slice();
    const assets = [...saAssets, "2038"];

    const saRawW = {};
    let sumSaRaw = 0;
    for (const a of saAssets) {
      const w = Math.max(0, Number(saPreset.target_weights && saPreset.target_weights[a]) || 0);
      saRawW[a] = w;
      sumSaRaw += w;
    }
    const cashA = Math.max(0, 1 - sumSaRaw);

    const oilMaxW = Math.max(1e-9, Number(oilPreset.max_weight) || 0.50);
    const oilRawW = Math.max(0, Number(oilPreset.target_weights && oilPreset.target_weights["2038"]) || 0);
    const phase = Math.max(0, Math.min(1, oilRawW / oilMaxW));

    const oilBudgetRatio = Math.min(profile.capDef, profile.capBull + profile.coreRatio * cashA);
    const oilTargetW = oilBudgetRatio * phase;

    const targetW = {};
    let sumTarget = 0;
    for (const a of saAssets) {
      targetW[a] = profile.coreRatio * saRawW[a];
      sumTarget += targetW[a];
    }
    targetW["2038"] = oilTargetW;
    sumTarget += oilTargetW;

    const targetCash = Math.max(0, 1 - sumTarget);
    const isDefenseExpanded = oilBudgetRatio > profile.capBull + 0.005;

    return {
      profile,
      saAssets,
      assets,
      saRawW,
      sumSaRaw,
      cashA,
      phase,
      oilBudgetRatio,
      oilTargetW,
      targetW,
      targetCash,
      isDefenseExpanded,
    };
  }

  // Unified 4-asset Japanese 特定口座（移動平均法 + 年内損益通算）ledger summary
  function computeUnifiedTaxSummary(logs, yearStr) {
    const targetYear = String(yearStr || jstNow().date.slice(0, 4));
    const ordered = [...(logs || [])].reverse(); // oldest -> newest
    const qtyMap = {};
    const avgMap = {};
    const perAsset = {};
    let ytdRealized = 0;
    let ytdGain = 0;
    let ytdLoss = 0;
    let buyCount = 0;
    let sellCount = 0;

    for (const entry of ordered) {
      const inYear = String(entry.date || "").slice(0, 4) === targetYear;
      for (const it of entry.items || []) {
        const code = String(it.code || "");
        const q = Number(it.shares) || 0;
        const px = Number(it.price) || 0;
        if (!code || q <= 0 || px <= 0) continue;
        if (!perAsset[code]) perAsset[code] = { realized: 0, gain: 0, loss: 0, buys: 0, sells: 0 };
        const oldQ = qtyMap[code] || 0;
        const oldAvg = avgMap[code] || 0;
        if (it.side === "BUY") {
          const newQ = oldQ + q;
          avgMap[code] = oldQ > 0 && oldAvg > 0 ? (oldQ * oldAvg + q * px) / newQ : px;
          qtyMap[code] = newQ;
          if (inYear) {
            buyCount += 1;
            perAsset[code].buys += 1;
          }
        } else if (it.side === "SELL") {
          const costBasis = Number.isFinite(it.avgBefore) && it.avgBefore > 0 ? it.avgBefore : oldAvg;
          const realized = Number.isFinite(it.realizedPnl) ? it.realizedPnl : (costBasis > 0 ? q * (px - costBasis) : 0);
          const newQ = Math.max(0, oldQ - q);
          qtyMap[code] = newQ;
          if (newQ === 0) avgMap[code] = 0;
          if (inYear) {
            sellCount += 1;
            ytdRealized += realized;
            perAsset[code].sells += 1;
            perAsset[code].realized += realized;
            if (realized >= 0) {
              ytdGain += realized;
              perAsset[code].gain += realized;
            } else {
              ytdLoss += realized;
              perAsset[code].loss += realized;
            }
          }
        }
      }
    }

    const estTax = Math.max(0, ytdRealized) * TAX_RATE;
    const offsetBase = Math.min(ytdGain, Math.abs(ytdLoss));
    const taxSavedByOffset = offsetBase * TAX_RATE;

    return {
      year: targetYear,
      ytdRealized,
      ytdGain,
      ytdLoss,
      estTax,
      taxSavedByOffset,
      netAfterTax: ytdRealized - estTax,
      buyCount,
      sellCount,
      perAsset,
    };
  }

  // Unified 4-asset V6 order planner:
  // - Honors independent Scheme A (1, 11) and 2038 daily/weekly execution masks
  // - Uses 8% band on Scheme A legs and V6 pool-relative band on 2038.T
  // - Strictly ZERO forced selling of Scheme A when only 2038 acts
  // - Applies exact Japanese 特定口座 intra-year 損益通算 withholding tax across all 4 assets
  function planCockpitOrders(saSignal, saPresetKey, oilSignal, oilPresetKey, prices, positions, avgCosts, cash, opts = {}) {
    const saPreset = saSignal.presets[saPresetKey];
    const oilPreset = oilSignal.presets[oilPresetKey];
    const profileKey = normalizeProfileKey(opts.profileKey);
    const deposit = Math.max(0, Number(opts.deposit) || 0);
    const effCash = Math.max(0, Number(cash) || 0) + deposit;
    const isInit = !!opts.isInit;
    const limitPct = Number.isFinite(opts.limitPct) ? opts.limitPct : 0.01;
    const ytdRealizedBefore = Number.isFinite(opts.ytdRealizedBefore) ? opts.ytdRealizedBefore : 0;
    const ms = Number.isFinite(opts.ms) ? opts.ms : Date.now();

    const jt = computeJointTargets(saPreset, oilPreset, profileKey);
    const meta = { ...(saSignal.asset_meta || {}), ...(oilSignal.asset_meta || {}) };
    const assets = jt.assets;
    const saSet = new Set(jt.saAssets);

    const mktVal = {};
    let sumVal = 0;
    let saVal = 0;
    for (const a of assets) {
      const q = Math.max(0, Math.round(positions[a] || 0));
      const p = Math.max(0, Number(prices[a]) || 0);
      mktVal[a] = q * p;
      sumVal += mktVal[a];
      if (saSet.has(a)) saVal += mktVal[a];
    }
    const oilVal = mktVal["2038"] || 0;
    const totalEq = effCash + sumVal;
    const curW = {};
    for (const a of assets) curW[a] = totalEq > 0 ? mktVal[a] / totalEq : 0;

    // V6 pool-relative drift band for 2038.T (matches research/joint_synergy.py and docs/logic.js)
    const oilPoolRatio = totalEq > 0 ? Math.max(0.15, (effCash + oilVal) / totalEq) : jt.profile.capBull;
    const oilBand = Math.max(0.015, 0.08 * Math.min(jt.profile.capDef, oilPoolRatio));

    const saStatus = schemeATradingStatus(saSignal, saPresetKey, ms);
    const oilStatus = oilTradingStatus(oilSignal, oilPresetKey, ms);

    const twOil = jt.targetW["2038"] || 0;
    const cwOil = curW["2038"] || 0;
    const oilCurQ = Math.max(0, Math.round(positions["2038"] || 0));
    const oilNeedCatchup = oilStatus.isOpen && oilStatus.signalReady && (
      (oilPreset.mode === "daily" && (
        (twOil <= 1e-9 && oilCurQ > 0) ||
        (twOil > 1e-6 && oilCurQ === 0) ||
        Math.abs(twOil - cwOil) >= oilBand
      )) ||
      (oilPreset.mode === "weekly_gtc" && twOil <= 1e-9 && oilCurQ > 0) ||
      (oilPreset.mode === "weekly_risk_gtc" && oilCurQ > 0 && (twOil <= 1e-9 || twOil < cwOil - oilBand))
    );

    const saBlocked = saStatus.blockers.length > 0 || !saStatus.signalReady || !saStatus.lastReady;
    const oilBlocked = oilStatus.blockers.length > 0 || !oilStatus.signalReady || !oilStatus.lastReady;

    const saWantsAct = saStatus.isRebal || isInit || !!opts.forceSA || (deposit > 0 && jt.sumSaRaw > 1e-6);
    const oilWantsAct = oilStatus.isRebal || oilNeedCatchup || isInit || !!opts.forceOil || (deposit > 0 && twOil > 1e-6);

    const saCanAct = saWantsAct && (!!opts.forceSA || !saBlocked);
    const oilCanAct = oilWantsAct && (!!opts.forceOil || !oilBlocked);

    const mask = {};
    for (const a of jt.saAssets) mask[a] = saCanAct;
    mask["2038"] = oilCanAct;

    // Effective target for 2038 when Scheme A is NOT acting today: never exceed available oil pool (zero forced-sell!)
    const effTargetW = { ...jt.targetW };
    if (!saCanAct && totalEq > 0) {
      const availOilPoolCapW = Math.min(jt.oilBudgetRatio, (effCash + oilVal) / totalEq);
      effTargetW["2038"] = Math.min(jt.targetW["2038"], availOilPoolCapW * jt.phase);
    }

    const sellOrders = [];
    const buyCandidates = [];
    const idleBuySet = new Set();
    let holdNotes = [];

    // Step 1: Plan all SELLS across masked assets
    let estSellProceeds = 0;
    let batchRealizedPnl = 0;
    let taxEstimated = false;

    for (const a of assets) {
      const lot = (meta[a] && meta[a].lot) || 1;
      const px = Number(prices[a]) || 0;
      const curQ = Math.max(0, Math.round(positions[a] || 0));
      const tw = effTargetW[a] || 0;
      const cw = curW[a];
      const diffW = tw - cw;
      const band = a === "2038" ? oilBand : SA_DRIFT_BAND;
      const group = a === "2038" ? "OIL" : "SA";

      if (!mask[a]) {
        if (curQ > 0 || tw > 1e-6) {
          holdNotes.push({
            code: a, group, cw, tw,
            reason: group === "SA" ? "非方案 A 切片调仓日 → 保持不动" : "非 2038 触发日 → 保持不动",
          });
        }
        continue;
      }

      if (px <= 0) {
        holdNotes.push({ code: a, group, cw, tw, reason: "缺少实时价格 → 跳过" });
        continue;
      }

      let sellQ = 0;
      let reason = "";
      if (tw <= 1e-9 && curQ > 0) {
        sellQ = curQ;
        reason = group === "OIL" ? "2038 止损/休眠归零 → 全清回日元现金" : "方案 A 动量转负归零 → 强制清仓";
      } else if (isInit) {
        if (tw > 1e-6) {
          if (curQ * px > tw * totalEq + lot * px) {
            sellQ = Math.min(curQ, Math.floor((curQ * px - tw * totalEq) / px / lot) * lot);
            reason = "首次建仓对齐目标 → 减仓";
          } else {
            buyCandidates.push(a);
            continue;
          }
        } else {
          continue;
        }
      } else if (curQ === 0 && tw > 1e-6) {
        buyCandidates.push(a);
        continue;
      } else if (Math.abs(diffW) >= band) {
        if (diffW < 0) {
          const sellVal = curQ * px - tw * totalEq;
          sellQ = Math.min(curQ, Math.floor(sellVal / px / lot) * lot);
          reason = `偏离 ${fmtSignedPct(diffW)} (≥${(band * 100).toFixed(1)}%) → 减仓`;
        } else {
          buyCandidates.push(a);
          continue;
        }
      } else {
        if (curQ > 0 || tw > 1e-6) {
          holdNotes.push({ code: a, group, cw, tw, reason: `偏离 ${fmtSignedPct(diffW)} (<${(band * 100).toFixed(1)}% 防税损缓冲) → 不动` });
        }
        continue;
      }

      if (sellQ > 0) {
        const gross = sellQ * px;
        estSellProceeds += gross;
        let realizedHere = 0;
        const avg = Number(avgCosts && avgCosts[a]) || 0;
        if (avg > 0) {
          taxEstimated = true;
          realizedHere = sellQ * (px - avg);
          batchRealizedPnl += realizedHere;
        }
        sellOrders.push({
          code: a,
          group,
          shares: sellQ,
          lots: Math.round(sellQ / lot),
          lotUnit: lot,
          refPx: px,
          limitPx: roundTick(px * 0.995, "down", lot),
          estGross: gross,
          estRealizedPnl: realizedHere,
          estTax: realizedHere > 0 ? realizedHere * TAX_RATE : 0, // standalone reference; net tax uses unified 損益通算 below
          reason,
        });
      } else {
        holdNotes.push({ code: a, group, cw, tw, reason: "差额不足 1 手 → 不动" });
      }
    }

    // Unified 4-asset Japanese 特定口座 intra-year 損益通算 withholding tax delta
    // If today's loss offsets prior YTD realized gains (or same-day realized gains), net tax delta can be negative (refund!).
    let estNetTaxDelta = 0;
    let estOffsetRefund = 0;
    if (taxEstimated) {
      const taxBefore = Math.max(0, ytdRealizedBefore) * TAX_RATE;
      const taxAfter = Math.max(0, ytdRealizedBefore + batchRealizedPnl) * TAX_RATE;
      estNetTaxDelta = taxAfter - taxBefore;
      const naiveSeparateTax = sellOrders.reduce((s, o) => s + Math.max(0, o.estRealizedPnl) * TAX_RATE, 0);
      estOffsetRefund = Math.max(0, naiveSeparateTax - Math.max(0, estNetTaxDelta));
    }

    // Never add speculative negative tax refund into buying power before broker settles it,
    // only deduct positive withholding tax from available buying power (conservative broker safety!).
    const estCashAfterSell = Math.max(0, effCash + estSellProceeds - Math.max(0, estNetTaxDelta));
    const soldMap = {};
    for (const o of sellOrders) soldMap[o.code] = o.shares;
    let remVal = 0;
    for (const a of assets) remVal += (Math.max(0, Math.round(positions[a] || 0)) - (soldMap[a] || 0)) * (Number(prices[a]) || 0);
    const eqAfterSell = estCashAfterSell + remVal;

    // Smart Idle-Cash / Deposit Top-Up (BUY-ONLY across masked assets, never sells winners)
    const targetCashSum = Math.max(0, 1 - Object.values(effTargetW).reduce((s, v) => s + v, 0));
    const excessCash = Math.max(0, estCashAfterSell - targetCashSum * eqAfterSell);
    const excessCashW = eqAfterSell > 0 ? excessCash / eqAfterSell : 0;
    const deployIdle = !isInit && (
      (deposit > 0 && excessCash >= 10000) ||
      (excessCashW >= 0.03 && excessCash >= 20000)
    );
    if (deployIdle) {
      const promoted = new Set();
      for (const a of assets) {
        if (!mask[a] || buyCandidates.includes(a) || soldMap[a]) continue;
        const px = Number(prices[a]) || 0;
        const curVal = Math.max(0, Math.round(positions[a] || 0)) * px;
        if (px > 0 && (effTargetW[a] || 0) > 1e-6 && ((effTargetW[a] || 0) * eqAfterSell - curVal) > 0) {
          buyCandidates.push(a);
          idleBuySet.add(a);
          promoted.add(a);
        }
      }
      if (promoted.size > 0) holdNotes = holdNotes.filter((h) => !promoted.has(h.code));
    }

    // Step 2: Plan all BUYS from estCashAfterSell
    const buyOrders = [];
    if (buyCandidates.length > 0 && estCashAfterSell > 0) {
      const desired = [];
      for (const a of buyCandidates) {
        const px = Number(prices[a]) || 0;
        const curVal = Math.max(0, Math.round(positions[a] || 0)) * px;
        const want = Math.max(0, (effTargetW[a] || 0) * eqAfterSell - curVal);
        if (px > 0 && want > 0) desired.push({ code: a, want });
      }

      const pureIdleMode = idleBuySet.size > 0 && idleBuySet.size === buyCandidates.length && targetCashSum > 1e-6;
      const totWant = desired.reduce((s, d) => s + d.want, 0);
      const totLockNeeded = desired.reduce((s, d) => s + d.want * (1 + limitPct), 0);
      let scale = totLockNeeded > 0 ? Math.min(1, estCashAfterSell / totLockNeeded) : 0;
      if (pureIdleMode && totWant > 0) scale = Math.min(scale, excessCash / totWant);

      let remCash = estCashAfterSell;
      // Allocate larger-lot-cost issues first so leftover cash fills smaller-lot issues cleanly
      desired.sort((x, y) => ((meta[y.code]?.lot || 1) * prices[y.code]) - ((meta[x.code]?.lot || 1) * prices[x.code]));

      for (const { code: a, want } of desired) {
        const lot = (meta[a] && meta[a].lot) || 1;
        const px = Number(prices[a]) || 0;
        const group = a === "2038" ? "OIL" : "SA";
        const buyLimit = roundTick(px * (1 + limitPct), "up", lot);
        let buyQ;
        if (pureIdleMode) {
          const maxByWant = Math.floor((want * scale) / (px * lot)) * lot;
          const maxByLock = Math.floor(remCash / (buyLimit * lot)) * lot;
          buyQ = Math.min(maxByWant, maxByLock);
        } else {
          const allocBudget = Math.min(want * scale, remCash);
          buyQ = Math.floor(allocBudget / (buyLimit * lot)) * lot;
        }
        if (buyQ > 0) {
          const estCost = buyQ * px;
          const lockCost = buyQ * buyLimit;
          remCash -= lockCost;
          let reason;
          if (isInit) reason = "首次建仓";
          else if ((positions[a] || 0) === 0) reason = group === "OIL" ? "2038 波段启动 → 建仓" : "新入选 → 建仓";
          else if (idleBuySet.has(a)) reason = "新入金/超额现金顺买（不卖旧仓省税）";
          else {
            const band = a === "2038" ? oilBand : SA_DRIFT_BAND;
            reason = `偏离 ${fmtSignedPct((effTargetW[a] || 0) - curW[a])} (≥${(band * 100).toFixed(1)}%) → 加仓`;
          }
          buyOrders.push({
            code: a,
            group,
            shares: buyQ,
            lots: Math.round(buyQ / lot),
            lotUnit: lot,
            refPx: px,
            limitPx: buyLimit,
            estCost,
            lockCost,
            reason,
          });
        } else {
          holdNotes.push({ code: a, group, cw: curW[a], tw: effTargetW[a] || 0, reason: "差额不足 1 手或余力不足 → 不动" });
        }
      }
    }

    // Order display sorting: Scheme A first, then 2038
    const idxOf = (c) => assets.indexOf(c);
    sellOrders.sort((x, y) => idxOf(x.code) - idxOf(y.code));
    buyOrders.sort((x, y) => idxOf(x.code) - idxOf(y.code));

    const projPos = {};
    for (const a of assets) projPos[a] = Math.max(0, Math.round(positions[a] || 0));
    for (const o of sellOrders) projPos[o.code] -= o.shares;
    for (const o of buyOrders) projPos[o.code] += o.shares;

    const estBuyCost = buyOrders.reduce((s, o) => s + o.estCost, 0);
    const estBuyLock = buyOrders.reduce((s, o) => s + o.lockCost, 0);
    const projCash = Math.max(0, estCashAfterSell - estBuyCost);
    let projValSum = 0;
    let projSaVal = 0;
    for (const a of assets) {
      const v = projPos[a] * (Number(prices[a]) || 0);
      projValSum += v;
      if (saSet.has(a)) projSaVal += v;
    }
    const projEq = projCash + projValSum;
    const projW = {};
    for (const a of assets) projW[a] = projEq > 0 ? (projPos[a] * (Number(prices[a]) || 0)) / projEq : 0;

    const oilOrderYen =
      buyOrders.filter((o) => o.code === "2038").reduce((s, o) => s + o.estCost, 0) +
      sellOrders.filter((o) => o.code === "2038").reduce((s, o) => s + o.estGross, 0);

    return {
      joint: jt,
      meta,
      assets,
      totalEq,
      effCash,
      saVal,
      oilVal,
      curW,
      effTargetW,
      oilBand,
      saStatus,
      oilStatus,
      saBlocked,
      oilBlocked,
      saCanAct,
      oilCanAct,
      mask,
      sellOrders,
      buyOrders,
      holdNotes,
      estSellProceeds,
      batchRealizedPnl,
      estNetTaxDelta,
      estOffsetRefund,
      taxEstimated,
      estCashAfterSell,
      estBuyCost,
      estBuyLock,
      projPos,
      projCash,
      projEq,
      projSaVal,
      projW,
      oilOrderYen,
      splitOrderHint: oilOrderYen >= SPLIT_ORDER_THRESHOLD_JPY,
    };
  }

  return {
    TAX_RATE,
    SA_DRIFT_BAND,
    SPLIT_ORDER_THRESHOLD_JPY,
    JOINT_PROFILES,
    normalizeProfileKey,
    jpxEtfTick,
    roundTick,
    jstNow,
    addDays,
    schemeATradingStatus,
    oilTradingStatus,
    computeJointTargets,
    computeUnifiedTaxSummary,
    planCockpitOrders,
  };
});
