// Pure calculations used by docs/index.html and scripts/generate_flowchart_a4.py.
// Zero DOM and zero network, so Node tests and Python parity tests can run them directly.
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.Scheme2038 = api;
})(typeof self !== "undefined" ? self : this, function () {
  const TAX_RATE = 0.20315;
  const DRIFT_BAND = 0.08;

  const fmtSignedPct = (v, d = 1) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(d)}%`;

  // JPX ETF/ETN 呼値の単位: issues with lot === 1 (such as 2038.T) never go below 1円 since 2025-05-07.
  function jpxEtfTick(price, lot = 1) {
    if (lot !== 1 && price <= 1000) return 0.1;
    if (lot !== 1 && price <= 3000) return 0.5;
    if (price <= 10000) return 1;
    if (price <= 30000) return 5;
    if (price <= 100000) return 10;
    if (price <= 300000) return 50;
    return 100;
  }

  function roundTick(price, dir = "up", lot = 1) {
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

  // Decide today's operational state from the phone's own JST clock and the published TSE calendar.
  function tradingStatus(signal, presetKey, ms = Date.now()) {
    const p = signal.presets[presetKey];
    const { date: today, minutes } = jstNow(ms);
    const closed = new Set(signal.tse_closed_weekdays || []);
    const isTradingDay = (d) => {
      const wd = new Date(d + "T00:00:00Z").getUTCDay();
      return wd !== 0 && wd !== 6 && !closed.has(d);
    };
    const isOpen = isTradingDay(today);

    // Latest completed TSE session strictly before today
    let prevSession = addDays(today, -1);
    while (!isTradingDay(prevSession)) prevSession = addDays(prevSession, -1);

    // Latest TSE day whose signal file should already be published by now
    let latestExpected = today;
    if (minutes < 8 * 60 + 30) latestExpected = addDays(latestExpected, -1);
    while (!isTradingDay(latestExpected)) latestExpected = addDays(latestExpected, -1);

    let behind = 0;
    for (let d = addDays(signal.asof_date, 1); d <= latestExpected; d = addDays(d, 1)) {
      if (isTradingDay(d)) behind += 1;
    }

    if (p.mode === "daily") {
      // For event-driven daily presets, today's morning signal requires yesterday's Tokyo close (`prevSession`)
      const signalReady = !isOpen || (signal.last_tokyo_date >= prevSession && signal.asof_date >= today);
      let nextOpen = addDays(today, 1);
      while (!isTradingDay(nextOpen)) nextOpen = addDays(nextOpen, 1);
      const isRebal = isOpen && signalReady && !!p.signal_changed;
      return {
        today,
        mode: "daily",
        isOpen,
        isRebal,
        isEvalDay: isOpen,
        signalChanged: !!p.signal_changed,
        tranche: "D",
        signalReady,
        last: null,
        lastReady: signal.last_tokyo_date >= prevSession || !isOpen,
        next: { date: nextOpen, tranche: "D", signal_date: isOpen ? today : prevSession },
        daysUntilNext: 1,
        blockers: p.blockers || [],
        behind,
        calendarEnded: false,
      };
    }

    const events = (signal.rebal_schedule && (signal.rebal_schedule[p.mode] || signal.rebal_schedule.weekly_full)) || [];
    const has = (e) => {
      const tr = e.tranche === "B" ? p.tranche_b : p.tranche_a;
      return !!tr && tr.signal_date === e.signal_date && signal.asof_date >= e.date;
    };
    const todayEvent = events.find((e) => e.date === today) || null;
    const past = events.filter((e) => e.date <= today);
    const last = past.length ? past[past.length - 1] : null;
    const next = events.find((e) => e.date > today) || null;
    let daysUntilNext = 0;
    if (next) {
      for (let d = addDays(today, 1); d <= next.date; d = addDays(d, 1)) {
        if (isTradingDay(d)) daysUntilNext += 1;
      }
    }
    const dailyFresh = !isOpen || (signal.last_tokyo_date >= prevSession && signal.asof_date >= today);
    const hasDailyRisk = p.mode === "weekly_gtc" || p.mode === "weekly_risk_gtc";
    const emergencyStop = hasDailyRisk && isOpen && dailyFresh && !!p.emergency_stop;
    const riskTrim = p.mode === "weekly_risk_gtc" && isOpen && dailyFresh && !emergencyStop && !!p.risk_trim;
    return {
      today,
      mode: p.mode,
      isOpen,
      isRebal: !!todayEvent || emergencyStop || riskTrim,
      isEvalDay: !!todayEvent || emergencyStop || riskTrim,
      emergencyStop,
      riskTrim,
      signalChanged: !!p.signal_changed,
      tranche: emergencyStop ? "STOP" : (riskTrim ? "TRIM" : (todayEvent ? todayEvent.tranche : null)),
      signalReady: (emergencyStop || riskTrim) ? dailyFresh : (todayEvent ? has(todayEvent) : true),
      last,
      lastReady: last ? has(last) : true,
      next,
      daysUntilNext,
      blockers: p.blockers || [],
      behind,
      calendarEnded: !next,
    };
  }

  function strayHoldings(positions, assets) {
    return Object.keys(positions).filter((c) => positions[c] > 0 && !assets.includes(c));
  }

  // Turn target weights into sell and buy orders. Matches research/backtest.py `plan_single_asset`.
  function planOrders(meta, assets, targetW, prices, positions, avgCosts, cash, isInit, limitPct, deposit) {
    const mktVal = {};
    let sumVal = 0;
    for (const a of assets) {
      mktVal[a] = (positions[a] || 0) * prices[a];
      sumVal += mktVal[a];
    }
    const totalEq = cash + sumVal;
    const curW = {};
    let sumTw = 0;
    for (const a of assets) {
      curW[a] = totalEq > 0 ? mktVal[a] / totalEq : 0;
      sumTw += targetW[a] || 0;
    }
    const targetCash = Math.max(0, 1 - sumTw);

    const sellOrders = [];
    const buyCandidates = [];
    const idleBuySet = new Set();
    let holdNotes = [];

    let estSellProceeds = 0;
    let estTaxWithheld = 0;
    let taxEstimated = false;

    for (const a of assets) {
      const lot = meta[a].lot;
      const curQ = Math.round(positions[a] || 0);
      const tw = targetW[a] || 0;
      const cw = curW[a];
      const diffW = tw - cw;

      if (isInit) {
        if (tw > 1e-6) buyCandidates.push(a);
        continue;
      }

      let sellQ = 0;
      let reason = "";
      if (tw <= 1e-9 && curQ > 0) {
        sellQ = curQ;
        reason = "双引擎转空 → 强制全部清仓";
      } else if (curQ === 0 && tw > 1e-6) {
        buyCandidates.push(a);
        continue;
      } else if (Math.abs(diffW) >= DRIFT_BAND) {
        if (diffW < 0) {
          const sellVal = curQ * prices[a] - tw * totalEq;
          sellQ = Math.min(curQ, Math.floor(sellVal / prices[a] / lot) * lot);
          reason = `偏离 ${fmtSignedPct(diffW)} (≥8%) → 减仓`;
        } else {
          buyCandidates.push(a);
          continue;
        }
      } else {
        holdNotes.push({ code: a, cw, tw, reason: `偏离 ${fmtSignedPct(diffW)} (<8% 防税损缓冲) → 不动` });
        continue;
      }

      if (sellQ > 0) {
        const gross = sellQ * prices[a];
        estSellProceeds += gross;
        let taxHere = 0;
        const avg = avgCosts[a] || 0;
        if (avg > 0) {
          taxEstimated = true;
          const pnl = sellQ * (prices[a] - avg);
          if (pnl > 0) {
            taxHere = pnl * TAX_RATE;
            estTaxWithheld += taxHere;
          }
        }
        sellOrders.push({
          code: a,
          shares: sellQ,
          lots: Math.round(sellQ / lot),
          lotUnit: lot,
          refPx: prices[a],
          limitPx: roundTick(prices[a] * 0.995, "down", lot),
          estGross: gross,
          estTax: taxHere,
          reason,
        });
      } else {
        holdNotes.push({ code: a, cw, tw, reason: "差额不足 1 口 → 不动" });
      }
    }

    const estCashAfterSell = cash + estSellProceeds - estTaxWithheld;
    const soldMap = {};
    for (const o of sellOrders) soldMap[o.code] = o.shares;
    let remVal = 0;
    for (const a of assets) remVal += ((positions[a] || 0) - (soldMap[a] || 0)) * prices[a];
    const eqAfterSell = estCashAfterSell + remVal;

    // Flexible deposit / excess cash top-up (BUY-ONLY when target > 0, never sells winners)
    const excessCash = Math.max(0, estCashAfterSell - targetCash * eqAfterSell);
    const excessCashW = eqAfterSell > 0 ? excessCash / eqAfterSell : 0;
    const deployIdle = !isInit && deposit > 0 && excessCash >= 10000;
    if (deployIdle) {
      const promoted = new Set();
      for (const a of assets) {
        if (buyCandidates.includes(a) || soldMap[a]) continue;
        if ((targetW[a] || 0) > 1e-6 && (targetW[a] || 0) * eqAfterSell - (positions[a] || 0) * prices[a] > 0) {
          buyCandidates.push(a);
          idleBuySet.add(a);
          promoted.add(a);
        }
      }
      if (promoted.size > 0) holdNotes = holdNotes.filter((h) => !promoted.has(h.code));
    }

    const buyOrders = [];
    if (buyCandidates.length > 0 && estCashAfterSell > 0) {
      const desired = [];
      for (const a of buyCandidates) {
        const curVal = (positions[a] || 0) * prices[a];
        const want = Math.max(0, (targetW[a] || 0) * eqAfterSell - curVal);
        if (want > 0) desired.push({ code: a, want });
      }

      const pureIdleMode = idleBuySet.size > 0 && idleBuySet.size === buyCandidates.length && targetCash > 1e-6;
      const totWant = desired.reduce((s, d) => s + d.want, 0);
      const totLockNeeded = desired.reduce((s, d) => s + d.want * (1 + limitPct), 0);
      let scale = totLockNeeded > 0 ? Math.min(1, estCashAfterSell / totLockNeeded) : 0;
      if (pureIdleMode && totWant > 0) scale = Math.min(scale, excessCash / totWant);

      let remCash = estCashAfterSell;
      for (const { code: a, want } of desired) {
        const lot = meta[a].lot;
        const buyLimit = roundTick(prices[a] * (1 + limitPct), "up", lot);
        let buyQ;
        if (pureIdleMode) {
          const maxByWant = Math.floor((want * scale) / (prices[a] * lot)) * lot;
          const maxByLock = Math.floor(remCash / (buyLimit * lot)) * lot;
          buyQ = Math.min(maxByWant, maxByLock);
        } else {
          const allocBudget = Math.min(want * scale, remCash);
          buyQ = Math.floor(allocBudget / (buyLimit * lot)) * lot;
        }
        if (buyQ > 0) {
          const estCost = buyQ * prices[a];
          const lockCost = buyQ * buyLimit;
          remCash -= lockCost;
          let reason;
          if (isInit) reason = "首次建仓";
          else if ((positions[a] || 0) === 0) reason = "趋势转多 → 建仓";
          else if (idleBuySet.has(a)) reason = "新入金顺买补齐目标仓位";
          else reason = `偏离 ${fmtSignedPct((targetW[a] || 0) - curW[a])} (≥8%) → 加仓`;

          buyOrders.push({
            code: a,
            shares: buyQ,
            lots: Math.round(buyQ / lot),
            lotUnit: lot,
            refPx: prices[a],
            limitPx: buyLimit,
            estCost,
            lockCost,
            reason,
          });
        } else {
          holdNotes.push({ code: a, cw: curW[a], tw: targetW[a] || 0, reason: "可用资金或差额不足 1 口 → 暂不买" });
        }
      }
    }

    const projPos = {};
    for (const a of assets) projPos[a] = Math.round(positions[a] || 0);
    for (const o of sellOrders) projPos[o.code] -= o.shares;
    for (const o of buyOrders) projPos[o.code] += o.shares;
    const projCash = estCashAfterSell - buyOrders.reduce((s, o) => s + o.estCost, 0);
    let projEq = projCash;
    for (const a of assets) projEq += projPos[a] * prices[a];
    const projW = {};
    for (const a of assets) projW[a] = projEq > 0 ? (projPos[a] * prices[a]) / projEq : 0;

    return {
      totalEq,
      curW,
      targetCash,
      sellOrders,
      buyOrders,
      holdNotes,
      estCashAfterSell,
      estTaxWithheld,
      taxEstimated,
      projCash,
      projEq,
      projW,
      projPos,
    };
  }

  // Reconstruct calendar-year realized PnL & estimated 20.315% 特定口座 withholding tax via Japanese moving-average cost basis.
  function computeAnnualTaxSummary(logs, year) {
    const targetYear = String(year || jstNow().date.slice(0, 4));
    const qtyMap = {};
    const avgMap = {};
    let ytdRealized = 0;
    let ytdGain = 0;
    let ytdLoss = 0;
    let buyCount = 0;
    let sellCount = 0;
    const sorted = (logs || []).slice().sort((a, b) => String(a.date || "").localeCompare(String(b.date || "")));
    for (const entry of sorted) {
      const inYear = String(entry.date || "").startsWith(targetYear);
      for (const it of entry.items || []) {
        const code = String(it.code || "2038");
        const q = Number(it.shares) || 0;
        const px = Number(it.price) || 0;
        if (q <= 0 || px <= 0) continue;
        const oldQ = qtyMap[code] || 0;
        const oldAvg = avgMap[code] || 0;
        if (it.side === "BUY") {
          const newQ = oldQ + q;
          avgMap[code] = oldQ > 0 && oldAvg > 0 ? (oldQ * oldAvg + q * px) / newQ : px;
          qtyMap[code] = newQ;
          if (inYear) buyCount += 1;
        } else if (it.side === "SELL") {
          const costBasis = Number.isFinite(it.avgBefore) && it.avgBefore > 0 ? it.avgBefore : oldAvg;
          const realized = Number.isFinite(it.realizedPnl) ? it.realizedPnl : (costBasis > 0 ? q * (px - costBasis) : 0);
          const newQ = Math.max(0, oldQ - q);
          qtyMap[code] = newQ;
          if (newQ === 0) avgMap[code] = 0;
          if (inYear) {
            sellCount += 1;
            ytdRealized += realized;
            if (realized >= 0) ytdGain += realized;
            else ytdLoss += realized;
          }
        }
      }
    }
    const estTax = Math.max(0, ytdRealized) * TAX_RATE;
    return {
      year: targetYear,
      ytdRealized,
      ytdGain,
      ytdLoss,
      estTax,
      netAfterTax: ytdRealized - estTax,
      buyCount,
      sellCount,
    };
  }

  return { TAX_RATE, DRIFT_BAND, fmtSignedPct, jpxEtfTick, roundTick, jstNow, tradingStatus, strayHoldings, planOrders, computeAnnualTaxSummary };
});
