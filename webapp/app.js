(function () {
  "use strict";

  // 載入失敗可視化: 僅在「啟動階段」顯示橫幅; 啟動完成後的錯誤改為 console + toast
  window.addEventListener("error", (ev) => {
    if (window.__bootDone) {
      console.error("執行期錯誤:", ev.message, ev.error || "");
      return;
    }
    const b = document.getElementById("bootMsg");
    if (b) {
      b.innerHTML = "⚠️ 前端載入失敗：" + (ev.message || "未知錯誤") +
        "<br>請重新整理；持續失敗請檢查網路或改用電腦瀏覽器。";
      document.getElementById("bootBanner").classList.add("err");
      document.getElementById("bootBanner").style.display = "flex";
    }
  });

  const D = window.MOCK_DATA;
  const FEES = (D && D.fees) || { commission: 0.001425, minFee: 20, tax: 0.003 };
  const LOT = 1000;
  const LIMIT = 0.10;

  const $ = (s) => document.querySelector(s);

  const state = {
    stocks: {},
    live: {},
    base: {},
    suffix: {},
    source: "sim",
    account: null,
    selected: null,
    side: "buy",
    lastPortfolio: null,
    realStatus: { ok: 0, fail: 0, lastOk: null, everOk: false },
  };

  const YAHOO = {
    base: "https://query1.finance.yahoo.com/v8/finance/chart/",
    spark: "https://query1.finance.yahoo.com/v7/finance/spark?symbols=",
    period: 30000,
    batch: 6,
    stagger: 400,
  };

  const RELAY = "https://r.jina.ai/";
  const RATE = {
    period: 20000, floor: 10000, ceil: 300000, floorClosed: 60000,
    consecFail: 0, sticky: 0, sweep: 0,
    lastRelayAt: 0, relayGap: 3500,
    cooldownUntil: 0,
  };
  const PROVIDERS = [
    { id: "yahoo", label: "Yahoo 直連", batch: 1 },
    { id: "mis", label: "TWSE 官方即時 (中繼)", batch: 150 },
    { id: "spark", label: "Yahoo 批次 (中繼)", batch: 8 },
  ];
  const otcCodes = new Set();

  const STORE_KEY = "tw_paper_trading_v1";

  function newAccount() {
    const capital = Number(prompt("請輸入虛擬初始資金 (NT$):", "1000000"));
    const cap = isNaN(capital) || capital < 10000 ? 1000000 : capital;
    return {
      capital: cap, cash: cap,
      positions: {}, trades: [],
      navHistory: [{ t: Date.now(), v: cap }],
      source: "sim",
    };
  }

  function load() {
    try {
      const raw = localStorage.getItem(STORE_KEY);
      if (raw) {
        state.account = JSON.parse(raw);
        if (!state.account.source) state.account.source = "sim";
        state.source = state.account.source;
        return;
      }
    } catch (e) { /* ignore */ }
    state.account = newAccount();
    save();
  }

  function save() { localStorage.setItem(STORE_KEY, JSON.stringify(state.account)); }

  const Api = {
    async getStocks() { return D.stocks; },
    async fetchRealQuote(code) {
      const sym = code + (state.suffix[code] || ".TW");
      const r = await fetch(YAHOO.base + sym + "?interval=1d&range=1d");
      if (!r.ok) {
        if (r.status === 404 && !state.suffix[code]) {
          state.suffix[code] = ".TWO";
          return Api.fetchRealQuote(code);
        }
        throw new Error("HTTP " + r.status);
      }
      const j = await r.json();
      const m = j.chart.result[0].meta;
      const price = m.regularMarketPrice;
      const prev = m.previousClose != null ? m.previousClose : m.chartPreviousClose;
      if (price == null) throw new Error("no price");
      return { price, prev, time: (m.regularMarketTime || 0) * 1000 };
    },
    async fetchRealHistory(code) {
      const sym = code + (state.suffix[code] || ".TW");
      const url = YAHOO.base + sym + "?interval=1d&range=1y";
      let j = null;
      try {
        const r = await fetch(url);
        if (r.ok) j = await r.json();
      } catch (e) { /* 直連失敗 → 中繼 */ }
      if (!j) j = await relayJson(url);
      const res = j.chart.result[0];
      const ts = res.timestamp || [];
      const q = (res.indicators.quote && res.indicators.quote[0]) || {};
      const out = [];
      for (let i = 0; i < ts.length; i++) {
        if (q.close && q.close[i] != null && q.open && q.open[i] != null &&
            q.high && q.high[i] != null && q.low && q.low[i] != null) {
          out.push([ts[i] * 1000,
                    Math.round(q.open[i] * 100) / 100, Math.round(q.high[i] * 100) / 100,
                    Math.round(q.low[i] * 100) / 100, Math.round(q.close[i] * 100) / 100]);
        } else if (q.close && q.close[i] != null) {
          out.push([ts[i] * 1000, Math.round(q.close[i] * 100) / 100]);
        }
      }
      return out;
    },
    getModelInfo() { return D.modelInfo; },
  };

  async function relayGate() {
    const wait = RATE.lastRelayAt + RATE.relayGap - Date.now();
    if (wait > 0) await new Promise((r) => setTimeout(r, wait));
    RATE.lastRelayAt = Date.now();
  }

  async function relayJson(url) {
    await relayGate();
    const r = await fetch(RELAY + url);
    if (!r.ok) throw new Error("relay HTTP " + r.status);
    const txt = await r.text();
    return JSON.parse(txt.slice(txt.indexOf("{"), txt.lastIndexOf("}") + 1));
  }

  function chunk(arr, n) {
    const out = [];
    for (let i = 0; i < arr.length; i += n) out.push(arr.slice(i, i + n));
    return out;
  }

  async function viaYahoo(codes) {
    let ok = 0;
    for (const g of chunk(codes, YAHOO.batch)) {
      const rs = await Promise.all(g.map((c) =>
        Api.fetchRealQuote(c).then((q) => {
          state.live[c] = q.price; state.base[c] = q.prev; ok++;
        }).catch(() => {})));
      await new Promise((r) => setTimeout(r, YAHOO.stagger));
    }
    return ok;
  }

  async function viaMis(codes) {
    let ok = 0;
    for (const g of chunk(codes, PROVIDERS[1].batch)) {
      const ex = g.map((c) => (otcCodes.has(c) ? "otc_" : "tse_") + c + ".tw").join("|");
      const url = "https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex_ch=" +
                  encodeURIComponent(ex) + "&json=1&delay=0";
      const d = await relayJson(url);
      const got = new Set();
      (d.msgArray || []).forEach((r) => {
        const c = String(r["@"]).split(".")[0];
        const pz = parseFloat(r.pz), y = parseFloat(r.y);
        if (pz > 0) {
          state.live[c] = pz;
          if (y > 0) state.base[c] = y;
          state.realStatus.quoteTime = (typeof r.tlong === "number" && r.tlong > 0) ? r.tlong : null;
          got.add(c); ok++;
        }
      });
      g.forEach((c) => { if (!got.has(c) && !otcCodes.has(c)) otcCodes.add(c); });
    }
    return ok;
  }

  async function viaSpark(codes) {
    let ok = 0;
    for (const g of chunk(codes, PROVIDERS[2].batch)) {
      const syms = g.map((c) => c + (state.suffix[c] || ".TW")).join(",");
      const url = YAHOO.spark + syms + "&range=1d&interval=5m";
      let d = null;
      try {
        const r = await fetch(url);
        if (r.ok) d = await r.json();
      } catch (e) { /* 直連失敗 → 中繼 */ }
      if (!d) d = await relayJson(url);
      (d.spark && d.spark.result ? d.spark.result : []).forEach((r) => {
        const m = r.response[0].meta;
        const c = String(m.symbol).split(".")[0];
        if (m.regularMarketPrice != null) {
          state.live[c] = m.regularMarketPrice;
          state.base[c] = m.previousClose != null ? m.previousClose : state.base[c];
          ok++;
        }
      });
    }
    return ok;
  }

  function baseClose(c) {
    return state.base[c] != null ? state.base[c] : state.stocks[c].lastClose;
  }

  function fmtMoney(v) {
    return "NT$" + Math.round(v).toLocaleString("zh-TW");
  }
  function fmtPct(v, digits = 2) {
    return (v >= 0 ? "+" : "") + (v * 100).toFixed(digits) + "%";
  }
  function pctClass(v) { return v > 0 ? "up" : v < 0 ? "down" : "flat"; }
  function changePct(c) { return livePrice(c) / baseClose(c) - 1; }

  function twMarketPhase() {
    const now = new Date();
    const day = now.getDay();
    if (day === 0 || day === 6) return "週末休市";
    const m = now.getHours() * 60 + now.getMinutes();
    if (m >= 9 * 60 && m <= 13 * 60 + 30) return "盤中";
    return "已收盤";
  }

  function renderSrcStatus() {
    const el = $("#srcStatus");
    if (state.source === "sim") {
      el.className = "src-status ok";
      el.textContent = "模型導向虛擬市場 · 每 3 秒推進 · 導向 " +
        Math.round(MarketSim.influence * 100) + "% · 震盪 " + MarketSim.volMult + "×";
      return;
    }
    const rs = state.realStatus;
    if (!rs.everOk) {
      el.className = "src-status err";
      el.textContent = "真實報價連線失敗 · 保持最後價格" +
        (Date.now() < RATE.cooldownUntil
          ? " · 冷卻 " + Math.ceil((RATE.cooldownUntil - Date.now()) / 1000) + "s"
          : "");
    } else {
      el.className = "src-status ok";
      const qt = rs.quoteTime ? new Date(rs.quoteTime).toLocaleTimeString("zh-TW") : null;
      el.textContent = (rs.provider || "Yahoo 直連") + " · " + twMarketPhase() +
        " · 每 " + Math.round(RATE.period / 1000) + "s · " + (rs.scope || "") +
        " · 報價時刻 " + (qt || (rs.lastOk ? new Date(rs.lastOk).toLocaleTimeString("zh-TW") : "—"));
      el.title = "成功 " + rs.ok + " · 失敗 " + rs.fail;
    }
  }

  const MarketSim = {
    day: 1, tickIndex: 0, closedUntil: 0,
    dayMinutes: 10, influence: 1.0, volMult: 1.0,
    vols: {}, industries: {},
    SIGMA_M: 0.008, SIGMA_G: 0.006,

    init() {
      D.stocks.forEach((s) => {
        const h = s.history.map((x) => x[1]);
        const rets = [];
        for (let i = 1; i < h.length; i++) rets.push(Math.log(h[i] / h[i - 1]));
        const n = rets.length || 1;
        const mean = rets.reduce((a, b) => a + b, 0) / n;
        this.vols[s.code] = Math.max(0.005, Math.sqrt(
          rets.reduce((a, r) => a + (r - mean) * (r - mean), 0) / Math.max(n - 1, 1)));
        const ind = s.industry || "其他";
        (this.industries[ind] = this.industries[ind] || []).push(s.code);
      });
    },

    ticksTotal() { return Math.max(2, Math.round(this.dayMinutes * 60 / 3)); },
    progress() { return Math.min(1, this.tickIndex / this.ticksTotal()); },

    vTime() {
      const mins = Math.round(this.progress() * 270);
      const h = 9 + Math.floor(mins / 60), m = mins % 60;
      return String(h).padStart(2, "0") + ":" + String(m).padStart(2, "0");
    },

    gauss() {
      let u = 0, v = 0;
      while (u === 0) u = Math.random();
      while (v === 0) v = Math.random();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    },

    start(fresh) {
      if (fresh) this.day = 1;
      this.tickIndex = 0;
      this.closedUntil = 0;
      D.stocks.forEach((s) => { state.live[s.code] = baseClose(s.code); });
      this.renderBar();
      refreshPrices();
    },

    renderBar() {
      $("#simDayLabel").textContent = "模擬日 #" + this.day;
      $("#simVTime").textContent = "虛擬 " + this.vTime() +
        (Date.now() < this.closedUntil ? " · 收盤結算" : "");
      $("#simInfluenceVal").textContent = Math.round(this.influence * 100) + "%";
    },

    step() {
      if (Date.now() < this.closedUntil) return;
      const T = this.ticksTotal();
      if (this.tickIndex >= T) { this.closeDay(); return; }
      const sigT = this.volMult / Math.sqrt(T);
      const m = this.gauss() * this.SIGMA_M * sigT;
      const indStep = {};
      for (const g in this.industries) {
        indStep[g] = this.gauss() * this.SIGMA_G * sigT;
      }

      D.stocks.forEach((s) => {
        const c = s.code, base = baseClose(c);
        const cur = state.live[c] != null ? state.live[c] : base;
        const idio = this.gauss() * this.vols[c] * sigT;
        let price = cur * (1 + m + indStep[s.industry || "其他"] + idio);
        if (this.influence > 0) {
          const target = base * (1 + s.predReturn * this.influence);
          const remain = T - this.tickIndex;
          const w = Math.min(1, 1 / remain);
          price += (target - price) * w;
        }
        const hi = base * (1 + LIMIT), lo = base * (1 - LIMIT);
        price = Math.min(hi, Math.max(lo, price));
        state.live[c] = Math.round(price * 100) / 100;
      });
      this.tickIndex++;
      this.renderBar();
      if (this.tickIndex >= T) this.closeDay();
    },

    closeDay() {
      D.stocks.forEach((s) => {
        const c = s.code, base = baseClose(c);
        if (this.influence > 0) {
          const target = base * (1 + s.predReturn * this.influence);
          const hi = base * (1 + LIMIT), lo = base * (1 - LIMIT);
          state.live[c] = Math.round(Math.min(hi, Math.max(lo, target)) * 100) / 100;
        }
      });
      snapshotNav();
      const avg = D.stocks.reduce((a, s) => a + s.predReturn * this.influence, 0) / D.stocks.length;
      toast("模擬日 #" + this.day + " 收盤 · 模型預期日報酬 " + fmtPct(avg) + " · 5 秒後重播");
      this.day++;
      this.tickIndex = 0;
      this.closedUntil = Date.now() + 5000;
      this.renderBar();
      refreshPrices();
    },
  };

  /* ---------- 策略引擎 / K線形態比對 / AI 意見 ---------- */

  const mean = (a) => a.reduce((x, y) => x + y, 0) / (a.length || 1);
  const clamp01 = (v) => Math.max(0, Math.min(1, v));
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  function rsiN(h, n) {
    n = n || 14;
    let up = 0, dn = 0;
    for (let i = h.length - n; i < h.length; i++) {
      const d = h[i] - h[i - 1];
      if (d > 0) up += d; else dn -= d;
    }
    if (dn === 0) return 100;
    const rs = up / dn;
    return 100 - 100 / (1 + rs);
  }

  function techScore(s) {
    const h = s.history.map((x) => x[1]);
    const c = h[h.length - 1];
    const ma5 = s.ma5 || mean(h.slice(-5)), ma10 = s.ma10 || mean(h.slice(-10));
    let sc = 0;
    sc += (c > ma5 && ma5 > ma10) ? 30 : (c > ma10 ? 15 : 0);
    const mom20 = c / h[h.length - 21] - 1;
    sc += 25 * clamp01(0.5 + mom20 / 0.2);
    const hi60 = Math.max(...h.slice(-60));
    sc += (c >= hi60 * 0.97) ? 25 : 25 * clamp01(1 - (hi60 * 0.97 - c) / (hi60 * 0.1));
    const rsi = rsiN(h, 14);
    sc += (rsi >= 40 && rsi <= 65) ? 20 : (rsi < 40 ? 10 : 4);
    return Math.round(Math.min(100, sc));
  }

  function newsScore(s) {
    const base = clamp((s.newsAvg20 || 0) * 5, -1, 1);
    let mom = 0;
    if (s.news && s.news.length >= 6) {
      const last5 = mean(s.news.slice(-5).map((x) => x[1]));
      const prior = mean(s.news.slice(0, -5).map((x) => x[1]));
      mom = clamp((last5 - prior) * 5, -1, 1);
    }
    return Math.round(50 + 30 * base + 20 * mom);
  }

  let ZMAP = null, REV_PCT = null, VOL_PCT = null;
  function buildCrossSections() {
    if (ZMAP) return;
    const fns = { pred: (x) => x.predReturn, tech: techScore, news: newsScore };
    ZMAP = {};
    for (const k in fns) {
      const vs = D.stocks.map(fns[k]);
      const m = mean(vs), sd = Math.sqrt(mean(vs.map((v) => (v - m) ** 2))) || 1;
      ZMAP[k] = (x) => (fns[k](x) - m) / sd;
    }
    // 月營收年增百分位 (財報策略)
    const withRev = D.stocks.filter((s) => s.revYoy != null).sort((a, b) => a.revYoy - b.revYoy);
    REV_PCT = {};
    withRev.forEach((s, i) => { REV_PCT[s.code] = (i + 1) / withRev.length * 100; });
    // 60 日波動百分位 (限流動性前段: 日均成交金額 ≥ 1 億)
    const volOf = (s) => {
      const h = s.history.map((x) => x[1]);
      const r = [];
      for (let i = h.length - 60; i < h.length; i++) r.push(Math.log(h[i] / h[i - 1]));
      const m = mean(r);
      return Math.sqrt(mean(r.map((x) => (x - m) ** 2)));
    };
    const liquid = D.stocks.filter((s) => (s.turnover20 || 0) >= 100);
    const vs = liquid.map((s) => ({ code: s.code, v: volOf(s) })).sort((a, b) => a.v - b.v);
    VOL_PCT = {};
    vs.forEach((x, i) => { VOL_PCT[x.code] = (i + 1) / vs.length * 100; });
  }

  function compositeScore(s) {
    buildCrossSections();
    const v = 0.4 * ZMAP.pred(s) + 0.35 * ZMAP.tech(s) + 0.25 * ZMAP.news(s);
    return Math.round(Math.max(0, Math.min(100, 50 + 20 * v)));
  }

  function fundamentalScore(s) {
    buildCrossSections();
    return Math.round(REV_PCT[s.code] || 0);
  }

  function highVolScore(s) {
    buildCrossSections();
    return Math.round(VOL_PCT[s.code] || 0);
  }

  const Strategies = {
    model: { label: "模型預測", desc: "依 LSTM+Attention 預測次日報酬排序（29 維特徵；研究顯示法人買賣超為最強訊號 t≈15）。分數＝預測報酬。",
             score: (s) => s.predReturn, fmt: (v) => fmtPct(v), higherBetter: true },
    kline: { label: "K 線技術", desc: "技術分 0~100 ＝ 均線多頭排列(30) + 20日動能(25) + 接近60日高點(25) + RSI14健康區(20)。屬順勢/動能選股。",
             score: techScore, fmt: (v) => v.toFixed(0) },
    news: { label: "新聞情緒", desc: "情緒分 0~100 ＝ 近20日淨情緒(±30) + 情緒動能(±20)，基準 50。資料來源：鉅亨+Yahoo 新聞詞典法評分。",
            score: newsScore, fmt: (v) => v.toFixed(0) },
    composite: { label: "綜合 AI", desc: "跨股 z-score 合成：模型預測×0.4 + K線技術×0.35 + 新聞情緒×0.25 → 0~100。",
                 score: compositeScore, fmt: (v) => v.toFixed(0) },
    fundamental: { label: "財報/月營收", desc: "最新月營收年增率百分位（TWSE OpenAPI，僅最新月）。外部實證：營收年增十分位多空扣成本年化約 +13%（t 2.36）；本專案事件研究亦以營收事件最強（創高 p<1e-21）。",
                   score: fundamentalScore, fmt: (v) => v.toFixed(0) },
    highvol: { label: "高波動溢酬 (學術實證)", desc: "流動性前段（日均成交金額 ≥1 億）中 60 日波動最高者。文獻：季頻通過 White Reality Check / Hansen SPA——但性質為 beta>1 的風險補償，非免費午餐。",
               score: highVolScore, fmt: (v) => v.toFixed(0) },
  };

  const PatternMatch = {
    L: 30, F: 20, windows: [],

    zlog(closes) {
      const r = [];
      for (let i = 1; i < closes.length; i++) r.push(Math.log(closes[i] / closes[i - 1]));
      const m = mean(r), sd = Math.sqrt(mean(r.map((x) => (x - m) ** 2))) || 1e-9;
      return r.map((x) => (x - m) / sd);
    },

    build() {
      this.windows = [];
      D.stocks.forEach((s) => {
        const h = s.history.map((x) => x[1]);
        for (let i = 0; i + this.L + this.F <= h.length; i++) {
          const seg = h.slice(i, i + this.L);
          const r = [];
          for (let k = 1; k < seg.length; k++) r.push(Math.log(seg[k] / seg[k - 1]));
          const m = mean(r);
          const sd = Math.sqrt(mean(r.map((x) => (x - m) ** 2))) || 1e-9;
          this.windows.push({
            code: s.code, name: s.name, i, sd,
            pat: this.zlog(seg),
            fwd: h.slice(i + this.L - 1, i + this.L + this.F),
            fwdRet: h[i + this.L + this.F - 1] / h[i + this.L - 1] - 1,
          });
        }
      });
    },

    find(code) {
      const s = state.stocks[code];
      const h = s.history.map((x) => x[1]);
      const curStart = h.length - this.L;
      const curSeg = h.slice(-this.L);
      const curZ = this.zlog(curSeg);
      const curRets = [];
      for (let k = 1; k < curSeg.length; k++) curRets.push(Math.log(curSeg[k] / curSeg[k - 1]));
      const curSd = Math.sqrt(mean(curRets.map((x) => (x - mean(curRets)) ** 2))) || 1e-9;
      const minSd = Math.max(0.4 * curSd, 0.002);
      const scored = [];
      for (const w of this.windows) {
        if (w.code === code && w.i + this.L > curStart - 5) continue;  // 排除自身重疊視窗
        if (w.sd < minSd) continue;                                     // 排除死水平雜訊視窗
        let d = 0;
        for (let k = 0; k < this.L; k++) d += (curZ[k] - w.pat[k]) ** 2;
        scored.push({ w, d: Math.sqrt(d) });
      }
      scored.sort((a, b) => a.d - b.d);
      const perStock = {};
      const top = [];
      for (const x of scored) {                                         // 每檔最多 2 段 (多樣性)
        if ((perStock[x.w.code] || 0) >= 2) continue;
        perStock[x.w.code] = (perStock[x.w.code] || 0) + 1;
        top.push({ code: x.w.code, name: x.w.name, dist: x.d,
                   pat: x.w.pat, fwd: x.w.fwd, fwdRet: x.w.fwdRet });
        if (top.length >= 6) break;
      }
      const fwdRets = top.map((t) => t.fwdRet);
      return {
        cur: h.slice(-this.L), curZ, top,
        upRate: fwdRets.length ? fwdRets.filter((r) => r > 0).length / fwdRets.length : 0,
        avgFwd: fwdRets.length ? mean(fwdRets) : 0,
      };
    },
  };

  function aiOpinion(code, pm) {
    const s = state.stocks[code];
    const h = s.history.map((x) => x[1]);
    const tech = techScore(s);
    const rsi = rsiN(h, 14);
    const ma5 = s.ma5 || mean(h.slice(-5));
    const c = h[h.length - 1];
    let sc = 50 + 15 * (pm.upRate - 0.5) * 2 +
             15 * clamp(s.predReturn / 0.05, -1, 1) +
             10 * (tech - 50) / 50 +
             10 * clamp((s.newsAvg20 || 0) * 5, -1, 1);
    sc = Math.round(Math.max(0, Math.min(100, sc)));
    const rating = sc >= 65 ? "偏多" : sc <= 45 ? "偏空" : "中性";
    const newsV = s.newsAvg20 || 0;
    let text = "";
    if (state.account.positions[code] && state.account.positions[code].shares > 0) {
      const adv = sellAdvice(code);
      text += `【持有狀態】持股中，損益 ${fmtPct(adv.ret)}，賣出壓力 ${adv.score}/100（${adv.action}）。\n`;
    }
    text +=
      `【形態比對】近 ${PatternMatch.L} 日走勢與歷史 ${pm.top.length} 段最相似` +
      `（${pm.top.slice(0, 3).map((t) => t.code + " " + t.name).join("、")} 等），` +
      `後續 ${PatternMatch.F} 日上漲比例 ${(pm.upRate * 100).toFixed(0)}%，平均 ${fmtPct(pm.avgFwd)}。\n` +
      `【模型】預測次日 ${fmtPct(s.predReturn)}（${s.signal}，${s.reason || "—"}）。\n` +
      `【技術】技術分 ${tech}/100，RSI14 ${rsi.toFixed(0)}，收盤${c >= ma5 ? "站上" : "跌破"} MA5。\n` +
      `【新聞】近 20 日淨情緒 ${newsV.toFixed(2)}（${newsV > 0.05 ? "偏多" : newsV < -0.05 ? "偏空" : "中性"}）。\n` +
      `【綜合】評分 ${sc}/100 → 時機評級：${rating}。\n` +
      `風險：形態樣本僅 ${pm.top.length} 段、歷史相似不保證重演；本意見由規則式引擎彙整四類訊號，不構成投資建議。`;
    return { score: sc, rating, text };
  }

  function buildAIFacts(code, pm) {
    const s = state.stocks[code];
    const h = s.history.map((x) => x[1]);
    return {
      股票: s.code + " " + s.name, 現價: livePrice(code),
      模型預測次日報酬: s.predReturn, 訊號: s.signal,
      技術分: techScore(s), RSI14: rsiN(h, 14),
      形態比對_相似段數: pm.top.length,
      形態比對_後20日上漲比例: Math.round(pm.upRate * 100) + "%",
      形態比對_平均後20日報酬: (pm.avgFwd * 100).toFixed(1) + "%",
      相似情境明細: pm.top.map((t) => ({ 股票: t.code, 後20日報酬: (t.fwdRet * 100).toFixed(1) + "%" })),
      近20日新聞淨情緒: s.newsAvg20 || 0,
    };
    const pos = state.account.positions[code];
    if (pos && pos.shares > 0) {
      const adv = sellAdvice(code);
      facts.持倉 = {
        股數: pos.shares, 均價成本: Math.round(pos.avgCost * 100) / 100,
        損益百分位: ((livePrice(code) / pos.avgCost - 1) * 100).toFixed(1) + "%",
        賣出壓力分: adv.score, 建議動作: adv.action,
      };
    }
  }

  function aiPrompt(facts) {
    return "你是嚴謹的台股分析助理。以下為量化事實（形態比對/模型預測/技術/新聞），" +
      "請用繁體中文 150 字內給出『買進時機』意見：先講結論（偏多/中性/偏空），再給 1-2 個理由與 1 個風險。" +
      "語氣保守、明確聲明不構成投資建議。事實：" + JSON.stringify(facts);
  }

  function extractInteractionText(j) {
    if (typeof j.output_text === "string" && j.output_text.trim()) return j.output_text;
    const texts = [];
    (function walk(o) {
      if (typeof o === "string") return;
      if (Array.isArray(o)) { o.forEach(walk); return; }
      if (o && typeof o === "object") {
        if (o.type === "text" && o.text) texts.push(o.text);
        Object.values(o).forEach(walk);
      }
    })(j.outputs !== undefined ? j.outputs : j);
    return texts.join("\n").trim() || "(空回應)";
  }

  async function callGemini(key, model, prompt) {
    const r = await fetch("https://generativelanguage.googleapis.com/v1beta/interactions", {
      method: "POST",
      headers: { "content-type": "application/json", "x-goog-api-key": key },
      body: JSON.stringify({ model, input: prompt }),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) {
      const msg = (j.error && j.error.message) || ("HTTP " + r.status);
      throw new Error(msg.slice(0, 160));
    }
    return extractInteractionText(j);
  }

  async function callClaude(key, model, prompt) {
    const r = await fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "anthropic-dangerous-direct-browser-access": "true",
      },
      body: JSON.stringify({ model, max_tokens: 700, messages: [{ role: "user", content: prompt }] }),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) {
      const msg = (j.error && j.error.message) || ("HTTP " + r.status);
      throw new Error(msg.slice(0, 160));
    }
    return (j.content && j.content[0] ? j.content[0].text : "(空回應)");
  }

  async function askAI(code) {
    const pm = PatternMatch.find(code);
    const model = $("#aiModel").value;
    const provider = model.startsWith("claude") ? "claude" : "gemini";
    const key = ($("#aiKey").value || localStorage.getItem("tw_ai_key_" + provider) || "").trim();
    if (!key) {
      const inp = $("#aiKey");
      if (inp) {
        inp.focus();
        inp.style.borderColor = "#f0534f";
        inp.style.background = "rgba(240,83,79,.08)";
        setTimeout(() => { inp.style.borderColor = ""; inp.style.background = ""; }, 3000);
      }
      toast("請先在『" + (provider === "gemini" ? "Gemini" : "Anthropic") +
            " API key』欄位貼上金鑰再按一次（只存本機瀏覽器，填過之後不用再填）", true);
      return;
    }
    localStorage.setItem("tw_ai_key_" + provider, key);
    const box = $("#aiBox");
    box.className = "opinion-box llm";
    box.textContent = "AI 分析中…（" + model + "，費用自付）";
    try {
      const text = provider === "claude"
        ? await callClaude(key, model, aiPrompt(buildAIFacts(code, pm)))
        : await callGemini(key, model, aiPrompt(buildAIFacts(code, pm)));
      box.textContent = "【" + (provider === "claude" ? "Claude" : "Gemini") + " 意見 · " + model + " · 僅供參考】\n" + text;
    } catch (e) {
      box.className = "opinion-box";
      toast("AI 呼叫失敗: " + e.message, true);
      renderPattern(code);
    }
  }


  function renderPattern(code) {
    const pm = PatternMatch.find(code);
    const s = state.stocks[code];
    const op = aiOpinion(code, pm);
    const rateCls = pm.upRate >= 0.66 ? "up" : pm.upRate <= 0.34 ? "down" : "flat";
    $("#patternStats").innerHTML =
      statHtml("相似情境", pm.top.length + " 段") +
      statHtml("後20日上漲比例", (pm.upRate * 100).toFixed(0) + "%", rateCls) +
      statHtml("平均後20日報酬", fmtPct(pm.avgFwd), pctClass(pm.avgFwd)) +
      statHtml("模型預測次日", fmtPct(s.predReturn), pctClass(s.predReturn)) +
      statHtml("時機評級", op.rating + " (" + op.score + "/100)",
               op.rating === "偏多" ? "up" : op.rating === "偏空" ? "down" : "flat");
    const L = PatternMatch.L, F = PatternMatch.F;
    const cur = pm.cur.map((v, k) => ({ t: k, v: v / pm.cur[0] * 100, label: "" }));
    const series = [{ points: cur, color: "#e6e8eb", width: 2.2 }];
    const fwdPaths = [];
    pm.top.forEach((t, i) => {
      const base = t.fwd[0];
      const col = PIE_COLORS[i % PIE_COLORS.length];
      series.push({ points: t.pat.map((z, k) => ({ t: k, v: 100 + z * 6, label: "" })),
                    color: col, width: 1, opacity: 0.55 });
      series.push({ points: t.fwd.map((v, k) => ({ t: L - 1 + k, v: v / base * 100, label: "" })),
                    color: col, width: 1.1, dash: "4,3" });
      fwdPaths.push(t.fwd.map((v, k) => v / base * 100));
    });
    if (fwdPaths.length) {
      const avgF = fwdPaths[0].map((_, k) => mean(fwdPaths.map((p) => p[k])));
      series.push({ points: avgF.map((v, k) => ({ t: L - 1 + k, v, label: "" })),
                    color: "#4c8dff", width: 2.4 });
    }
    const last = cur[cur.length - 1];
    last.label = "今日";
    cur[0].label = "30 日前";
    svgLine($("#patternChart"), series, { vline: { t: L - 1, label: "今日" } });
    $("#aiBox").className = "opinion-box";
    $("#aiBox").textContent = op.text;
    $("#patternStats").dataset.code = code;
  }


  /* ---------- 賣出壓力評分 / 換股建議 ---------- */

  function sellAdvice(code) {
    const p = state.account.positions[code];
    const s = state.stocks[code];
    const live = livePrice(code);
    const ret = live / p.avgCost - 1;
    const h = s.history.map((x) => x[1]);
    const rsi = rsiN(h, 14);
    const ma5 = s.ma5 || mean(h.slice(-5)), ma10 = s.ma10 || mean(h.slice(-10));
    let sc = 0;
    const reasons = [];
    if (s.signal === "SELL") { sc += 35; reasons.push("模型訊號轉 SELL（預測價 < MA5×0.95）"); }
    else if (s.signal === "HOLD") { sc += 8; reasons.push("模型訊號 HOLD（無方向）"); }
    if (ret <= -0.07) { sc += 25; reasons.push("觸及停損門檻（報酬 " + fmtPct(ret) + " ≤ −7%）"); }
    else if (ret <= -0.05) { sc += 10; reasons.push("接近停損（報酬 " + fmtPct(ret) + "）"); }
    else if (ret >= 0.15) { sc += 15; reasons.push("達停利門檻（報酬 " + fmtPct(ret) + " ≥ +15%）——可分批獲利了結"); }
    const pm = PatternMatch.find(code);
    if (pm.top.length) {
      if (pm.upRate <= 1 / 3) { sc += 20; reasons.push("形態比對偏空（歷史相似僅 " + Math.round(pm.upRate * 100) + "% 上漲，平均後20日 " + fmtPct(pm.avgFwd) + "）"); }
      else if (pm.upRate < 0.5) { sc += 10; reasons.push("形態比對略偏空（上漲比例 " + Math.round(pm.upRate * 100) + "%）"); }
    }
    if (live < ma5 && live < ma10) { sc += 15; reasons.push("收盤同時跌破 MA5 與 MA10"); }
    else if (live < ma10) { sc += 8; reasons.push("跌破 MA10"); }
    if (rsi > 75) { sc += 10; reasons.push("RSI14 " + rsi.toFixed(0) + " 過熱，回檔風險"); }
    if ((s.newsAvg20 || 0) < -0.05) { sc += 10; reasons.push("新聞情緒轉空（" + (s.newsAvg20 || 0).toFixed(2) + "）"); }
    const high = p.high || p.avgCost;
    const dd = live / high - 1;
    if (dd <= -0.08) { sc += 10; reasons.push("自持有期高點回落 " + fmtPct(dd) + "（trailing −8%）"); }
    sc = Math.min(100, Math.round(sc));
    const action = sc >= 70 ? "建議賣出" : sc >= 50 ? "考慮減碼" : sc >= 30 ? "持有觀察" : "續抱";
    return {
      score: sc, action, reasons, ret, rsi,
      stop: p.avgCost * (1 - 0.07), target: p.avgCost * (1 + 0.15),
    };
  }

  function actionBadge(action) {
    const cls = action === "建議賣出" ? "sell" : action === "考慮減碼" ? "hold" :
                action === "續抱" ? "buy" : "hold";
    return '<span class="badge ' + cls + '">' + action + "</span>";
  }

  function buildSellPlan() {
    const plan = [];
    positionList().forEach((p) => {
      const adv = sellAdvice(p.code);
      if (adv.action === "建議賣出") {
        plan.push({ code: p.code, shares: p.shares, mode: "全賣（建議賣出）" });
      } else if (adv.action === "考慮減碼") {
        const lots = Math.max(1, Math.floor(p.shares / LOT / 2));
        plan.push({ code: p.code, shares: lots * LOT, mode: "減碼 " + lots + " 張（考慮減碼）" });
      }
    });
    return plan;
  }

  function oneClickSell() {
    const plan = buildSellPlan();
    if (!plan.length) { toast("目前沒有持股達到賣出/減碼門檻（壓力分 ≥ 50）", true); return; }
    let msg = "確認一鍵分配賣出？\n\n";
    let totalNet = 0;
    plan.forEach((x) => {
      const px = livePrice(x.code);
      const pr = sellProceeds(x.shares, px);
      totalNet += pr.total;
      msg += "・" + state.stocks[x.code].name + " " + (x.shares / LOT) + " 張 @" + px.toFixed(2) +
             "（" + x.mode + "，淨得 " + fmtMoney(pr.total) + "）\n";
    });
    msg += "\n合計淨得約 " + fmtMoney(totalNet) + "（已含手續費與證交稅）";
    if (!confirm(msg)) return;
    const acc = state.account;
    plan.forEach((x) => {
      const px = livePrice(x.code);
      const pos = acc.positions[x.code];
      const pr = sellProceeds(x.shares, px);
      acc.cash += pr.total;
      pos.shares -= x.shares;
      if (pos.shares <= 0) delete acc.positions[x.code];
      acc.trades.unshift({ t: Date.now(), side: "SELL", code: x.code,
                           name: state.stocks[x.code].name, lots: x.shares / LOT,
                           price: px, fee: pr.fee, tax: pr.tax, total: pr.total });
    });
    save(); snapshotNav();
    toast("一鍵賣出完成：" + plan.length + " 檔，淨得 " + fmtMoney(totalNet) + " ✓");
    renderAll();
  }

  function oneClickRotate() {
    buildCrossSections();
    const held = positionList();
    if (!held.length) { toast("尚無持倉", true); return; }
    const scored = D.stocks.map((s) => ({ s, sc: compositeScore(s) })).sort((a, b) => b.sc - a.sc);
    const top = scored.slice(0, 10);
    const heldCodes = new Set(held.map((p) => p.code));
    const minKeep = top.length ? top[top.length - 1].sc - 5 : 0;
    const toSell = [];
    held.forEach((p) => {
      const sc = compositeScore(state.stocks[p.code]);
      if (sc < minKeep) toSell.push({ code: p.code, shares: p.shares });
    });
    if (!toSell.length) { toast("所有持股都在市場前段門檻內，目前無換股建議"); return; }
    let msg = "確認一鍵換股？\n\n【賣出】\n";
    let pool = 0;
    const sells = [];
    toSell.forEach((x) => {
      const px = livePrice(x.code);
      const pr = sellProceeds(x.shares, px);
      pool += pr.total;
      sells.push({ code: x.code, shares: x.shares, px, pr });
      msg += "・" + state.stocks[x.code].name + " " + (x.shares / LOT) + " 張，淨得 " + fmtMoney(pr.total) + "\n";
    });
    // 預算 = 賣出所得 + 可用現金 (現金也一併投入換股)
    const budget = pool + Math.max(0, state.account.cash);
    // 目標選擇: 依綜合分排序, 只挑「至少買得起一張」的標的 (買不起往下找, 不再誤報資金不足)
    const wantN = Math.max(toSell.length, 3);
    const targets = [];
    for (const want of [wantN, 2, 1]) {
      targets.length = 0;
      const per = budget / want;
      for (const x of scored) {
        if (targets.length >= want) break;
        if (heldCodes.has(x.s.code) || toSell.some((t) => t.code === x.s.code)) continue;
        if (targets.some((t) => t.t.code === x.s.code)) continue;
        const px = livePrice(x.s.code);
        if (px * LOT > per) continue;          // 買不起一張 → 往分數較低但買得起的找
        targets.push({ t: x.s, sc: x.sc });
      }
      if (targets.length) break;
    }
    if (!targets.length) {
      toast("換股資金（賣出所得 " + fmtMoney(pool) + " + 現金 " + fmtMoney(Math.max(0, state.account.cash)) +
            "）買不起任何候選一張——建議改用手動下單", true);
      return;
    }
    const alloc = budget / targets.length;
    msg += "\n【買進（等分分配，預算 " + fmtMoney(budget) + " = 賣出所得+現金）】\n";
    const buys = [];
    targets.forEach((t) => {
      const px = livePrice(t.t.code);
      const lots = Math.max(1, Math.floor(alloc / (px * LOT)));
      const cost = buyCost(lots * LOT, px);
      buys.push({ t: t.t, px, lots, shares: lots * LOT, cost: cost.total, fee: cost.fee });
      msg += "・" + t.t.name + " " + lots + " 張 @" + px.toFixed(2) + "（投入 " + fmtMoney(cost.total) + "）\n";
    });
    if (!buys.length) { toast("換股資金不足以買進任何一張", true); return; }
    // 現金防護: 買進總額不得超過 賣出所得+現金
    let cashAfter = state.account.cash + pool - buys.reduce((a, b) => a + b.cost, 0);
    while (cashAfter < 0 && buys.length > 1) { const dropped = buys.pop(); cashAfter += dropped.cost; }
    msg += "\n執行後現金約 " + fmtMoney(cashAfter);
    if (!confirm(msg)) return;
    const acc = state.account;
    sells.forEach((x) => {
      const pos = acc.positions[x.code];
      acc.cash += x.pr.total;
      pos.shares -= x.shares;
      if (pos.shares <= 0) delete acc.positions[x.code];
      acc.trades.unshift({ t: Date.now(), side: "SELL", code: x.code, name: state.stocks[x.code].name,
                           lots: x.shares / LOT, price: x.px, fee: x.pr.fee, tax: x.pr.tax, total: x.pr.total });
    });
    buys.forEach((b) => {
      acc.cash -= b.cost;
      const pos = acc.positions[b.t.code] || { shares: 0, avgCost: 0 };
      pos.avgCost = (pos.shares * pos.avgCost + b.cost) / (pos.shares + b.shares);
      pos.shares += b.shares;
      pos.high = Math.max(pos.high || 0, b.px);
      acc.positions[b.t.code] = pos;
      acc.trades.unshift({ t: Date.now(), side: "BUY", code: b.t.code, name: b.t.name,
                           lots: b.lots, price: b.px, fee: b.fee, tax: 0, total: b.cost });
    });
    save(); snapshotNav();
    toast("一鍵換股完成：賣出 " + sells.length + " 檔、買進 " + buys.length + " 檔 ✓");
    renderAll();
  }

  function renderSellAdvice() {
    const rows = positionList();
    const tbl = $("#sellTable");
    if (!tbl) return;
    if (!rows.length) {
      tbl.innerHTML = "<tbody><tr><td colspan='6' class='hint' style='text-align:center;padding:24px'>尚無持倉——買進後此處提供每檔持股的賣出時機建議</td></tr></tbody>";
      return;
    }
    const advs = rows.map((p) => ({ p, adv: sellAdvice(p.code) }))
                     .sort((a, b) => b.adv.score - a.adv.score);
    tbl.innerHTML =
      "<thead><tr><th>股票</th><th class='num-r'>損益</th><th class='num-r'>賣出壓力</th><th>建議動作</th><th>關鍵價位</th><th>主要依據</th></tr></thead><tbody>" +
      advs.map((x) => {
        const a = x.adv;
        const s = state.stocks[x.p.code];
        const key = "停損 " + a.stop.toFixed(2) + " / 停利 " + a.target.toFixed(2) +
                    " / MA10 " + (s.ma10 ? s.ma10.toFixed(2) : "—");
        return "<tr data-code='" + x.p.code + "'><td><b>" + x.p.code + "</b> " + s.name + "</td>" +
          "<td class='num-r " + pctClass(a.ret) + "'>" + fmtPct(a.ret) + "</td>" +
          "<td class='num-r'><b>" + a.score + "</b>/100</td>" +
          "<td>" + actionBadge(a.action) + "</td>" +
          "<td class='hint'>" + key + "</td>" +
          "<td class='hint'>" + (a.reasons.slice(0, 2).join("；") || "—") + "</td></tr>";
      }).join("") + "</tbody>";
    tbl.querySelectorAll("tbody tr[data-code]").forEach((tr) => {
      tr.style.cursor = "pointer";
      tr.onclick = () => { switchTab("market"); openDetail(tr.dataset.code); };
    });
    const nSell = advs.filter((x) => x.adv.action === "建議賣出").length;
    const nCut = advs.filter((x) => x.adv.action === "考慮減碼").length;
    const sum = $("#sellSummary");
    if (sum) sum.textContent = "建議賣出 " + nSell + " 檔 · 考慮減碼 " + nCut + " 檔 · 其餘續抱/觀察（門檻：停損 −7%、停利 +15%）";
  }

  function renderRotate() {
    const tbl = $("#rotateTable");
    if (!tbl) return;
    buildCrossSections();
    const held = positionList();
    if (!held.length) {
      tbl.innerHTML = "<tbody><tr><td colspan='5' class='hint' style='text-align:center;padding:24px'>尚無持倉——買進後此處比較持股與市場候選，提供換股建議</td></tr></tbody>";
      return;
    }
    const scored = D.stocks.map((s) => ({ s, sc: compositeScore(s) }))
                           .sort((a, b) => b.sc - a.sc);
    const top = scored.slice(0, 10);
    const heldCodes = new Set(held.map((p) => p.code));
    const minKeep = top.length ? top[top.length - 1].sc - 5 : 0;
    const rows = [];
    held.forEach((p) => {
      const s = state.stocks[p.code];
      const sc = compositeScore(s);
      const best = top.find((t) => !heldCodes.has(t.s.code));
      if (sc < minKeep && best) {
        rows.push({ s, sc, act: "換股", to: best.s, bestSc: best.sc });
      } else {
        rows.push({ s, sc, act: "續抱", to: null, bestSc: null });
      }
    });
    const nRot = rows.filter((r) => r.act === "換股").length;
    tbl.innerHTML =
      "<thead><tr><th>持股</th><th class='num-r'>綜合分</th><th>建議</th><th>轉進標的</th><th class='num-r'>候選分</th></tr></thead><tbody>" +
      rows.map((r) => "<tr><td><b>" + r.s.code + "</b> " + r.s.name + "</td>" +
        "<td class='num-r'>" + r.sc.toFixed(0) + "</td>" +
        "<td>" + (r.act === "換股"
          ? "<span class='badge sell'>建議換股</span> <span class='hint'>持股分數落後市場前段</span>"
          : "<span class='badge buy'>續抱</span>") + "</td>" +
        "<td>" + (r.to ? "<b>" + r.to.code + "</b> " + r.to.name : "—") + "</td>" +
        "<td class='num-r'>" + (r.to ? r.bestSc.toFixed(0) : "—") + "</td></tr>").join("") +
      "</tbody>";
    const oldNote = document.getElementById("rotateNote");
    if (oldNote && oldNote.parentNode) oldNote.parentNode.removeChild(oldNote);
    tbl.insertAdjacentHTML("afterend",
      "<p class='hint' id='rotateNote'>綜合分前段門檻 " + minKeep.toFixed(0) + "：換股建議 " + nRot +
      " 檔、續抱 " + (rows.length - nRot) + " 檔。換股僅為評分比較結果，請自行評估交易成本（來回約 0.6%）。</p>");
  }

  function tierCodes() {
    const all = D.stocks.map((s) => s.code);
    const holdings = Object.keys(state.account.positions);
    const top10 = D.stocks.filter((s) => s.predReturn > 0).slice(0, 10).map((s) => s.code);
    const tierA = [...new Set([...holdings, ...(state.selected ? [state.selected] : []), ...top10])]
      .filter((c) => state.stocks[c]).slice(0, 20);
    RATE.sweep++;
    if (RATE.sweep % 10 === 0) return { codes: all, label: "全部 " + all.length };
    const rest = all.filter((c) => !tierA.includes(c));
    const sliceN = 40;
    const start = ((RATE.sweep - 1) * sliceN) % Math.max(rest.length, 1);
    const slice = rest.concat(rest).slice(start, start + sliceN);
    return { codes: [...tierA, ...slice], label: "重點+輪動 " + (tierA.length + slice.length) };
  }

  const RUNNERS = { yahoo: viaYahoo, mis: viaMis, spark: viaSpark };

  async function realQuoteCycle() {
    if (Date.now() < RATE.cooldownUntil) return;
    const all = D.stocks.map((s) => s.code);
    const { codes, label } = PROVIDERS[RATE.sticky].id === "yahoo"
      ? tierCodes() : { codes: all, label: "全部 " + all.length };

    let got = 0, usedProvider = null;
    for (let i = 0; i < PROVIDERS.length; i++) {
      const p = PROVIDERS[(RATE.sticky + i) % PROVIDERS.length];
      try {
        got = await RUNNERS[p.id](codes);
      } catch (e) { got = 0; }
      if (got >= codes.length * 0.5) {
        RATE.sticky = (RATE.sticky + i) % PROVIDERS.length;
        usedProvider = p;
        break;
      }
    }

    const phase = twMarketPhase();
    if (usedProvider) {
      RATE.consecFail = 0;
      let floor = phase === "盤中" ? RATE.floor : RATE.floorClosed;
      if (usedProvider.id === "yahoo" && D.stocks.length > 50) floor = Math.max(floor, 30000);
      RATE.period = Math.max(floor, RATE.period * 0.85);
      state.realStatus.ok += got;
      state.realStatus.fail += codes.length - got;
      state.realStatus.lastOk = Date.now();
      state.realStatus.everOk = true;
      state.realStatus.provider = usedProvider.label;
      state.realStatus.scope = label;
    } else {
      RATE.consecFail++;
      RATE.period = Math.min(RATE.ceil, RATE.period * 2);
      if (RATE.consecFail === 1) {
        toast("真實報價三個來源都失敗（Yahoo 可能正對此網路節流）——已保留最後價格；模擬盤不受影響，稍後自動重試", true);
      }
      if (RATE.consecFail >= 3) {
        RATE.cooldownUntil = Date.now() + 60000 * Math.min(RATE.consecFail - 2, 5);
        toast("報價來源連續失敗，冷卻 " + Math.round((RATE.cooldownUntil - Date.now()) / 1000) + " 秒後重試", true);
      }
      state.realStatus.fail += codes.length;
    }
    renderSrcStatus();
    refreshPrices();
  }

  function limitTag(c) {
    const ch = changePct(c);
    if (ch >= LIMIT - 1e-9) return '<span class="limit-tag">漲停</span>';
    if (ch <= -LIMIT + 1e-9) return '<span class="limit-tag">跌停</span>';
    return "";
  }

  function buyCost(shares, price) {
    const fee = Math.max(Math.round(shares * price * FEES.commission), FEES.minFee);
    return { fee, tax: 0, total: shares * price + fee };
  }
  function sellProceeds(shares, price) {
    const gross = shares * price;
    const fee = Math.max(Math.round(gross * FEES.commission), FEES.minFee);
    const tax = Math.round(gross * FEES.tax);
    return { fee, tax, total: gross - fee - tax };
  }

  let toastTimer = null;
  function toast(msg, isErr) {
    let el = $("#toast");
    if (!el) {
      el = document.createElement("div");
      el.id = "toast";
      document.body.appendChild(el);
    }
    el.textContent = msg;
    el.className = isErr ? "err show" : "show";
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.className = ""; }, 2800);
  }

  function svgLine(el, series, opts) {
    opts = opts || {};
    const W = el.clientWidth || 600, H = el.clientHeight || 220;
    const pad = { l: 8, r: 52, t: 12, b: 20 };
    let all = [];
    series.forEach((s) => { all = all.concat(s.points); });
    if (!all.length) { el.innerHTML = ""; return; }
    let mn = Infinity, mx = -Infinity;
    all.forEach((p) => { mn = Math.min(mn, p.v); mx = Math.max(mx, p.v); });
    if (opts.extend != null) { mn = Math.min(mn, opts.extend); mx = Math.max(mx, opts.extend); }
    const padV = (mx - mn) * 0.08 || mx * 0.02 || 1;
    mn -= padV; mx += padV;
    const x0 = series[0].points[0].t ? series[0].points[0].t : 0;
    const t0 = all[0].t, t1 = all[all.length - 1].t + (opts.extendT || 0);
    const X = (t) => pad.l + ((t - t0) / Math.max(t1 - t0, 1)) * (W - pad.l - pad.r);
    const Y = (v) => pad.t + (1 - (v - mn) / (mx - mn)) * (H - pad.t - pad.b);

    let out = '<svg viewBox="0 0 ' + W + " " + H + '" preserveAspectRatio="none">';
    for (let g = 0; g <= 4; g++) {
      const yv = mn + ((mx - mn) * g) / 4;
      const y = Y(yv);
      out += '<line x1="' + pad.l + '" y1="' + y + '" x2="' + (W - pad.r) + '" y2="' + y +
             '" stroke="#2a3140" stroke-width="1" stroke-dasharray="3,4"/>' +
             '<text x="' + (W - pad.r + 4) + '" y="' + (y + 4) + '" fill="#8b949e" font-size="10">' +
             yv.toFixed(yv >= 100 ? 0 : 2) + "</text>";
    }
    series.forEach((s) => {
      if (!s.points.length) return;
      let d = "M" + X(s.points[0].t) + "," + Y(s.points[0].v);
      for (let i = 1; i < s.points.length; i++) {
        d += " L" + X(s.points[i].t) + "," + Y(s.points[i].v);
      }
      out += '<path d="' + d + '" fill="none" stroke="' + s.color +
             '" stroke-width="' + (s.width || 1.8) + '"' +
             (s.dash ? ' stroke-dasharray="' + s.dash + '"' : "") +
             (s.opacity ? ' opacity="' + s.opacity + '"' : "") + "/>";
    });
    if (opts.extend != null && opts.extendT) {
      const last = series[0].points[series[0].points.length - 1];
      out += '<path d="M' + X(last.t) + "," + Y(last.v) + " L" + X(t1) + "," + Y(opts.extend) +
             '" fill="none" stroke="#4c8dff" stroke-width="1.6" stroke-dasharray="5,5"/>' +
             '<circle cx="' + X(t1) + '" cy="' + Y(opts.extend) + '" r="4" fill="#4c8dff"/>' +
             '<text x="' + (X(t1) - 6) + '" y="' + (Y(opts.extend) - 10) +
             '" fill="#4c8dff" font-size="10" text-anchor="end">預測 ' + opts.extend.toFixed(2) + "</text>";
    }
    if (opts.vline) {
      const vx = X(opts.vline.t);
      out += '<line x1="' + vx + '" y1="' + pad.t + '" x2="' + vx + '" y2="' + (H - pad.b) +
             '" stroke="#4c8dff" stroke-width="1.2" stroke-dasharray="6,4" opacity="0.9"/>' +
             '<text x="' + (vx + 4) + '" y="' + (pad.t + 12) + '" fill="#4c8dff" font-size="10">' +
             (opts.vline.label || "") + "</text>";
    }
    const lb = series[0].points[0], le = series[0].points[series[0].points.length - 1];
    out += '<text x="' + pad.l + '" y="' + (H - 4) + '" fill="#8b949e" font-size="10">' + lb.label +
           '</text><text x="' + (W - pad.r) + '" y="' + (H - 4) +
           '" fill="#8b949e" font-size="10" text-anchor="end">' + le.label + "</text>";
    out += "</svg>";
    el.innerHTML = out;
  }

  function navSeries() {
    const hist = state.account.navHistory.slice(-240);
    return [{
      points: hist.map((p) => ({ t: p.t, v: p.v, label: "" })),
      color: "#4c8dff", width: 2,
    }];
  }

  function drawNavChart() {
    const el = $("#navChart");
    if (!el) return;
    const pts = navSeries()[0].points;
    if (pts.length < 2) { el.innerHTML = '<p class="hint" style="padding:40px 0;text-align:center">尚無歷史紀錄 — 進行交易後開始累積</p>'; return; }
    pts[0].label = new Date(pts[0].t).toLocaleDateString("zh-TW");
    pts[pts.length - 1].label = new Date(pts[pts.length - 1].t).toLocaleDateString("zh-TW");
    svgLine(el, navSeries());
  }

  const PIE_COLORS = ["#4c8dff", "#f0534f", "#2fbf71", "#b6853f", "#9d6cff", "#3aa8c1", "#8b949e"];
  function drawPie() {
    const el = $("#pieChart"), lg = $("#pieLegend");
    if (!el) return;
    const pos = positionList();
    const total = accountTotal();
    if (total <= 0 || (!pos.length && state.account.cash <= 0)) {
      el.innerHTML = '<p class="hint" style="padding:40px 0;text-align:center">無持倉</p>';
      lg.innerHTML = ""; return;
    }
    const items = [];
    pos.slice(0, 5).forEach((p) => {
      items.push({ label: state.stocks[p.code].name + " (" + p.code + ")", v: p.market });
    });
    const posSum = items.reduce((a, b) => a + b.v, 0);
    if (pos.length > 5) items.push({ label: "其他持倉", v: positionValue() - posSum });
    items.push({ label: "現金", v: state.account.cash });
    let acc = 0, stops = [];
    items.forEach((it, i) => {
      const a1 = (acc / total) * 360, a2 = ((acc + it.v) / total) * 360;
      stops.push(PIE_COLORS[i % PIE_COLORS.length] + " " + a1.toFixed(1) + "deg " + a2.toFixed(1) + "deg");
      acc += it.v;
    });
    el.innerHTML = '<div style="width:170px;height:170px;border-radius:50%;background:conic-gradient(' +
                   stops.join(",") + ');margin:auto"><div style="position:absolute;width:96px;height:96px;border-radius:50%;background:#161b22;margin:37px;display:flex;align-items:center;justify-content:center;font-size:12px;color:#8b949e;text-align:center">' +
                   fmtMoney(total).replace("NT$", "") + "<br>總資產</div></div>";
    el.style.position = "relative";
    lg.innerHTML = items.map((it, i) =>
      '<span><span class="legend-dot" style="background:' + PIE_COLORS[i % PIE_COLORS.length] +
      '"></span>' + it.label + " · " + (100 * it.v / total).toFixed(1) + "%</span>").join("");
  }

  function positionValue() {
    let v = 0;
    for (const c in state.account.positions) {
      v += state.account.positions[c].shares * livePrice(c);
    }
    return v;
  }
  function unrealizedPnl() {
    let pnl = 0;
    for (const c in state.account.positions) {
      const p = state.account.positions[c];
      pnl += p.shares * (livePrice(c) - p.avgCost);
    }
    return pnl;
  }
  function accountTotal() { return state.account.cash + positionValue(); }
  function accountPnl() { return accountTotal() - state.account.capital; }
  function positionList() {
    const rows = [];
    for (const c in state.account.positions) {
      const p = state.account.positions[c];
      if (p.shares <= 0) continue;
      rows.push({ code: c, shares: p.shares, avg: p.avgCost, market: p.shares * livePrice(c) });
    }
    return rows;
  }
  function livePrice(c) {
    return state.live[c] != null ? state.live[c] : baseClose(c);
  }

  function snapshotNav() {
    const h = state.account.navHistory;
    const last = h[h.length - 1];
    const now = Date.now();
    if (last && now - last.t < 15000) { last.v = accountTotal(); }
    else { h.push({ t: now, v: accountTotal() }); if (h.length > 400) h.shift(); }
    save();
  }

  function signalBadge(sig) {
    const cls = sig === "BUY" ? "buy" : sig === "SELL" ? "sell" : "hold";
    return '<span class="badge ' + cls + '">' + sig + "</span>";
  }

  function stockRowHtml(s) {
    const ch = changePct(s.code);
    return "<tr data-code='" + s.code + "'>" +
      "<td><b>" + s.code + "</b> " + s.name + "</td>" +
      "<td class='num-r' data-kind='price'>" + livePrice(s.code).toFixed(2) + limitTag(s.code) + "</td>" +
      "<td class='num-r " + pctClass(ch) + "' data-kind='chg'>" + fmtPct(ch) + "</td>" +
      "<td class='num-r " + pctClass(s.predReturn) + "'>" + fmtPct(s.predReturn) + "</td>" +
      "<td class='num-r'>" + s.predPrice.toFixed(2) + "</td>" +
      "<td>" + signalBadge(s.signal) + "</td>" +
      "<td class='hint'>" + (s.reason || "—") + "</td>" +
      "<td class='hint'>" + (s.industry || "—") + "</td></tr>";
  }

  function marketFilterSig() {
    return ($("#search").value || "").trim().toLowerCase() + "|" + ($("#filterSignal").value || "");
  }

  function marketList() {
    const q = ($("#search").value || "").trim().toLowerCase();
    const fs = $("#filterSignal").value;
    return D.stocks.filter((s) =>
      (!q || s.code.includes(q) || s.name.toLowerCase().includes(q)) &&
      (!fs || s.signal === fs));
  }

  let mktSig = null, priceCells = {};

  function renderMarket() {
    const sig = marketFilterSig();
    if (mktSig === sig && Object.keys(priceCells).length) {
      updateMarketPrices();
      repositionDetail();
      return;
    }
    mktSig = sig;
    priceCells = {};
    const list = marketList();
    $("#mktCount").textContent = list.length + " 檔";
    $("#marketTable").innerHTML =
      "<thead><tr><th>股票</th><th class='num-r'>現價</th><th class='num-r'>漲跌%</th>" +
      "<th class='num-r'>模型預測報酬</th><th class='num-r'>預測價</th><th>訊號</th><th>依據</th><th>產業</th></tr></thead>" +
      "<tbody>" + list.map(stockRowHtml).join("") + "</tbody>";
    $("#marketTable").querySelectorAll("tbody tr").forEach((tr) => {
      tr.onclick = () => openDetail(tr.dataset.code);
      const code = tr.dataset.code;
      const pc = tr.querySelector("[data-kind='price']");
      const cc = tr.querySelector("[data-kind='chg']");
      if (pc && cc) priceCells[code] = { pc, cc };
    });
    repositionDetail();
  }

  function updateMarketPrices() {
    for (const code in priceCells) {
      const cells = priceCells[code];
      if (!state.stocks[code]) continue;
      cells.pc.childNodes[0].nodeValue = livePrice(code).toFixed(2);
      const ch = changePct(code);
      cells.cc.childNodes[0].nodeValue = fmtPct(ch);
      cells.cc.className = "num-r " + pctClass(ch);
    }
  }

  function repositionDetail() {
    const panel = $("#detailPanel");
    if (!panel) return;
    document.querySelectorAll("#marketTable tr.detail-inline-row").forEach((r) => r.remove());
    if (!state.selected) { panel.style.display = "none"; return; }
    const row = $("#marketTable").querySelector("tbody tr[data-code='" + state.selected + "']");
    if (!row) { panel.style.display = "none"; return; }
    const drow = document.createElement("tr");
    drow.className = "detail-inline-row";
    const td = document.createElement("td");
    td.colSpan = 8;
    td.appendChild(panel);
    panel.style.display = "";
    drow.appendChild(td);
    row.after(drow);
  }

  function openDetail(code) {
    if (state.selected === code && !$("#detailPanel").hidden &&
        $("#detailPanel").style.display !== "none") {
      closeDetail();          // 再點同一檔 → 收合
      return;
    }
    state.selected = code;
    repositionDetail();              // 先把面板嵌入該列下方 (寬度正確)
    selectStock(code);               // 再畫圖/統計/形態比對
    const panel = $("#detailPanel");
    if (panel && panel.style.display !== "none") {
      panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function closeDetail() {
    state.selected = null;
    const panel = $("#detailPanel");
    if (panel) panel.hidden = true;
    repositionDetail();              // 移除內嵌列並隱藏面板
  }

  async function maybeRealHistory(code) {
    if (state.source !== "real") return;
    try {
      const h = await Api.fetchRealHistory(code);
      if (code === state.selected && h.length > 10) drawStockChart(code, h);
    } catch (e) { /* 保留專案資料走勢 */ }
  }

  function selectStock(code) {
    state.selected = code;
    const s = state.stocks[code];
    $("#detailPanel").hidden = false;
    $("#dTitle").textContent = s.code + " " + s.name + " — 個股走勢與模型預測";
    const ch = changePct(code);
    $("#dStats").innerHTML =
      statHtml("現價", livePrice(code).toFixed(2), pctClass(ch)) +
      statHtml("漲跌幅", fmtPct(ch), pctClass(ch)) +
      statHtml("模型預測報酬", fmtPct(s.predReturn), pctClass(s.predReturn)) +
      statHtml("模型預測價", s.predPrice.toFixed(2)) +
      statHtml("MA5", s.ma5.toFixed(2)) +
      statHtml("MA10", s.ma10.toFixed(2)) +
      statHtml("訊號", s.signal, s.signal === "BUY" ? "up" : s.signal === "SELL" ? "down" : "flat");
    drawStockChart(code);
    maybeRealHistory(code);
    renderPattern(code);
    const mi = Api.getModelInfo();
    $("#dModel").textContent = "模型：" + mi.name + "。訊號規則：" + mi.signalRule + "。" + mi.note +
      "。依據：" + (s.reason || "—");
    renderTradeSelect(code);
  }

  function statHtml(label, val, cls) {
    return "<div><div class='stat-label'>" + label + "</div><div class='stat-val " + (cls || "") + "'>" + val + "</div></div>";
  }

  /* ---------- 互動式蠟燭圖引擎: 日/週/月聚合 + 滾輪縮放 + 拖曳平移 + tooltip ---------- */

  function isoWeekKey(ds) {
    const dt = new Date(ds + "T00:00:00Z");
    const t = new Date(Date.UTC(dt.getUTCFullYear(), dt.getUTCMonth(), dt.getUTCDate()));
    const day = (t.getUTCDay() + 6) % 7;
    t.setUTCDate(t.getUTCDate() - day + 3);
    const firstThu = new Date(Date.UTC(t.getUTCFullYear(), 0, 4));
    const fd = (firstThu.getUTCDay() + 6) % 7;
    firstThu.setUTCDate(firstThu.getUTCDate() - fd + 3);
    const wk = 1 + Math.round((t - firstThu) / (7 * 864e5));
    return t.getUTCFullYear() + "-W" + String(wk).padStart(2, "0");
  }

  function aggOHLC(ohlc, tf) {
    if (tf === "d") return ohlc.map((r) => ({ d: r[0], o: r[1], h: r[2], l: r[3], c: r[4] }));
    const out = [];
    let cur = null, key = null;
    for (const r of ohlc) {
      const k = tf === "w" ? isoWeekKey(r[0]) : r[0].slice(0, 7);
      if (k !== key) {
        if (cur) out.push(cur);
        cur = { d: r[0], o: r[1], h: r[2], l: r[3], c: r[4] };
        key = k;
      } else {
        cur.h = Math.max(cur.h, r[2]);
        cur.l = Math.min(cur.l, r[3]);
        cur.c = r[4];
        cur.d = r[0];
      }
    }
    if (cur) out.push(cur);
    return out;
  }

  function renderCandleChart(el, ohlc, tf, predPrice) {
    const cv = el.__cv || (el.__cv = { tf: "d", vs: null, ve: null, nLast: 0 });
    if (tf) cv.tf = tf;
    cv.data = aggOHLC(ohlc, cv.tf);
    const n = cv.data.length;
    if (cv.nLast !== n) { cv.vs = null; cv.ve = null; cv.nLast = n; }
    if (cv.ve == null || cv.vs == null || !isFinite(cv.vs) || !isFinite(cv.ve) ||
        cv.ve > n || cv.vs < 0 || cv.ve - cv.vs < 3) {
      cv.ve = n;
      cv.vs = Math.max(0, n - 60);
    }
    const view = cv.data.slice(cv.vs, cv.ve);
    const m = view.length;
    if (!m) { el.innerHTML = ""; return; }

    const closesAll = cv.data.map((r) => r.c);
    const maOf = (nn) => closesAll.map((_, i) => {
      if (i < nn - 1) return null;
      return { i, v: mean(closesAll.slice(i - nn + 1, i + 1)) };
    }).filter(Boolean);
    const ma5all = maOf(5), ma10all = maOf(10);

    const W = el.clientWidth || 600, H = el.clientHeight || 320;
    const pad = { l: 8, r: 56, t: 12, b: 20 };
    let mn = Math.min(...view.map((r) => r.l)), mx = Math.max(...view.map((r) => r.h));
    ma5all.concat(ma10all).forEach((p) => {
      if (p.i >= cv.vs && p.i < cv.ve) { mn = Math.min(mn, p.v); mx = Math.max(mx, p.v); }
    });
    if (predPrice != null && cv.ve === n) { mn = Math.min(mn, predPrice); mx = Math.max(mx, predPrice); }
    const padV = (mx - mn) * 0.06 || 1;
    mn -= padV; mx += padV;
    const Y = (v) => pad.t + (1 - (v - mn) / (mx - mn)) * (H - pad.t - pad.b);
    const cw = Math.max(1.5, ((W - pad.l - pad.r) / m) * 0.62);
    const X = (i) => pad.l + ((i + 0.5) / m) * (W - pad.l - pad.r);

    let out = '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none" style="cursor:crosshair">';
    for (let g = 0; g <= 4; g++) {
      const yv = mn + ((mx - mn) * g) / 4, y = Y(yv);
      out += '<line x1="' + pad.l + '" y1="' + y + '" x2="' + (W - pad.r) + '" y2="' + y +
             '" stroke="#2a3140" stroke-width="1" stroke-dasharray="3,4"/>' +
             '<text x="' + (W - pad.r + 4) + '" y="' + (y + 4) + '" fill="#8b949e" font-size="10">' +
             yv.toFixed(yv >= 100 ? 0 : 2) + "</text>";
    }
    // 日期軸標註 (自適應間距)
    const step = Math.max(1, Math.round(m / 7));
    for (let i = 0; i < m; i += step) {
      const d = view[i].d;
      const lab = cv.tf === "m" ? d.slice(0, 7) : d.slice(5);
      out += '<line x1="' + X(i) + '" y1="' + (H - pad.b) + '" x2="' + X(i) + '" y2="' + (H - pad.b + 4) +
             '" stroke="#4a5364"/>' +
             '<text x="' + X(i) + '" y="' + (H - 5) + '" fill="#8b949e" font-size="9" text-anchor="middle">' + lab + "</text>";
    }
    view.forEach((r, i) => {
      const up = r.c >= r.o;
      const col = up ? "#f0534f" : "#2fbf71";
      const x = X(i);
      out += '<line x1="' + x + '" y1="' + Y(r.h) + '" x2="' + x + '" y2="' + Y(r.l) +
             '" stroke="' + col + '" stroke-width="1"/>' +
             '<rect x="' + (x - cw / 2) + '" y="' + Y(Math.max(r.o, r.c)) + '" width="' + cw +
             '" height="' + Math.max(1, Math.abs(Y(r.o) - Y(r.c))) +
             '" fill="' + (up ? col : "none") + '" stroke="' + col + '" stroke-width="1"/>';
    });
    [{ pts: ma5all, color: "#f0534f" }, { pts: ma10all, color: "#2fbf71" }].forEach((s) => {
      const pts = s.pts.filter((p) => p.i >= cv.vs && p.i < cv.ve)
                      .map((p) => ({ i: p.i - cv.vs, v: p.v }));
      if (pts.length < 2) return;
      let d = "M" + X(pts[0].i) + "," + Y(pts[0].v);
      for (let k = 1; k < pts.length; k++) d += " L" + X(pts[k].i) + "," + Y(pts[k].v);
      out += '<path d="' + d + '" fill="none" stroke="' + s.color + '" stroke-width="1.2" opacity="0.85"/>';
    });
    if (predPrice != null && cv.ve === n) {
      const py = Y(predPrice);
      out += '<line x1="' + pad.l + '" y1="' + py + '" x2="' + (W - pad.r) + '" y2="' + py +
             '" stroke="#4c8dff" stroke-width="1.4" stroke-dasharray="5,5"/>' +
             '<text x="' + (W - pad.r + 4) + '" y="' + (py + 4) + '" fill="#4c8dff" font-size="10">預測 ' +
             predPrice.toFixed(2) + "</text>";
    }
    out += '<line class="xh" x1="0" y1="' + pad.t + '" x2="0" y2="' + (H - pad.b) +
           '" stroke="#8b949e" stroke-width="1" stroke-dasharray="3,3" opacity="0"/>' +
           '<circle class="xh-c" r="3.5" fill="#4c8dff" stroke="#fff" stroke-width="1" opacity="0"/>' +
           '<rect class="xh-overlay" x="' + pad.l + '" y="' + pad.t + '" width="' + (W - pad.l - pad.r) +
           '" height="' + (H - pad.t - pad.b) + '" fill="transparent" style="cursor:crosshair"/>';
    out += "</svg>";
    el.innerHTML = out;
    if (!el.querySelector(".candle-tip")) {
      el.insertAdjacentHTML("beforeend", '<div class="candle-tip"></div>');
    }

    // 事件只綁一次於容器; 資料/視窗狀態存 el.__cv
    const m5 = {}, m10 = {};
    ma5all.forEach((p) => { m5[p.i] = p.v; });
    ma10all.forEach((p) => { m10[p.i] = p.v; });
    el.__cvCtx = { view, m5, m10, pad, m, W, H, Y, vs: cv.vs, ve: cv.ve, n, tf: cv.tf, predPrice };
    // 幾何/長度欄位同步到 __cv (互動事件處理器讀取 cv.pad/cv.W/cv.n)
    Object.assign(cv, { pad, W, H, Y, n, innerW: W - pad.l - pad.r, predPrice });
    if (!el.__cvBound) {
      el.__cvBound = true;
      bindChartInteractions(el);
    }
  }

  function bindChartInteractions(el) {
    let dragging = false, dragX = 0, dragVS = 0, dragVE = 0;

    function redraw() {
      const s = state.selected && state.stocks[state.selected];
      if (!s) return;
      drawStockChart(state.selected);
    }

    el.addEventListener("wheel", (ev) => {
      const cv = el.__cv;
      if (!cv || !cv.data || cv.n == null || !cv.pad) return;
      ev.preventDefault();
      const svg = el.querySelector("svg");
      if (!svg) return;
      const rect = svg.getBoundingClientRect();
      const mxv = (ev.clientX - rect.left) / rect.width * cv.W;
      const m = cv.ve - cv.vs;
      const anchor = cv.vs + clamp01((mxv - cv.pad.l) / (cv.W - cv.pad.l - cv.pad.r)) * m;
      const factor = ev.deltaY > 0 ? 1.18 : 1 / 1.18;
      let span = Math.round(clamp(m * factor, 5, cv.n));
      let vs = Math.round(anchor - (anchor - cv.vs) * (span / m));
      vs = Math.max(0, Math.min(cv.n - span, vs));
      cv.vs = vs; cv.ve = vs + span;
      redraw();
    }, { passive: false });

    el.addEventListener("mousedown", (ev) => {
      const cv = el.__cv;
      if (!cv) return;
      dragging = true; dragX = ev.clientX; dragVS = cv.vs; dragVE = cv.ve;
      ev.preventDefault();
    });
    window.addEventListener("mousemove", (ev) => {
      if (!dragging) return;
      const cv = el.__cv;
      const svg = el.querySelector("svg");
      if (!cv || cv.n == null || !cv.pad || !svg) { dragging = false; return; }
      const rect = svg.getBoundingClientRect();
      const shift = -((ev.clientX - dragX) / rect.width) * (cv.ve - cv.vs);
      let vs = Math.round(dragVS + shift);
      vs = Math.max(0, Math.min(cv.n - (cv.ve - cv.vs), vs));
      cv.vs = vs; cv.ve = vs + (dragVE - dragVS);
      redraw();
    });
    window.addEventListener("mouseup", () => { dragging = false; });

    el.addEventListener("dblclick", () => {
      const cv = el.__cv;
      if (cv) { cv.vs = null; cv.ve = null; redraw(); }
    });

    el.addEventListener("mousemove", (ev) => {
      const ctx = el.__cvCtx;
      const svg = el.querySelector("svg");
      const tip = el.querySelector(".candle-tip");
      if (!ctx || !svg || !tip || dragging) { if (tip) tip.style.display = "none"; return; }
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const mxv = (ev.clientX - rect.left) / rect.width * ctx.W;
      let i = Math.round((mxv - ctx.pad.l) / (ctx.W - ctx.pad.l - ctx.pad.r) * ctx.m - 0.5);
      i = Math.max(0, Math.min(ctx.m - 1, i));
      const d = ctx.view[i], prev = ctx.view[i - 1];
      const chg = prev ? (d.c / prev.c - 1) * 100 : null;
      const tfName = ctx.tf === "w" ? "週" : ctx.tf === "m" ? "月" : "日";
      tip.innerHTML = "<b>" + d.d + " (" + tfName + ")</b><br>開 " + d.o.toFixed(2) + "　高 " + d.h.toFixed(2) +
        "<br>低 " + d.l.toFixed(2) + "　收 <b>" + d.c.toFixed(2) + "</b>" +
        (chg != null ? "<br>漲跌 <span class='" + (chg >= 0 ? "up" : "down") + "'>" +
          (chg >= 0 ? "+" : "") + chg.toFixed(2) + "%</span>" : "") +
        "<br>MA5 " + (ctx.m5[ctx.vs + i] != null ? ctx.m5[ctx.vs + i].toFixed(2) : "—") +
        "　MA10 " + (ctx.m10[ctx.vs + i] != null ? ctx.m10[ctx.vs + i].toFixed(2) : "—");
      const elRect = el.getBoundingClientRect();
      let tx = ev.clientX - elRect.left + 16;
      if (tx > elRect.width - 190) tx = ev.clientX - elRect.left - 205;
      tip.style.left = Math.max(2, tx) + "px";
      tip.style.top = Math.max(4, ev.clientY - elRect.top - 24) + "px";
      tip.style.display = "block";
      const x = ctx.pad.l + ((i + 0.5) / ctx.m) * (ctx.W - ctx.pad.l - ctx.pad.r);
      const xh = el.querySelector(".xh");
      xh.setAttribute("x1", x); xh.setAttribute("x2", x); xh.setAttribute("opacity", "0.85");
      const dot = el.querySelector(".xh-c");
      dot.setAttribute("cx", x); dot.setAttribute("cy", ctx.Y(d.c)); dot.setAttribute("opacity", "1");
    });
    el.addEventListener("mouseleave", () => {
      const tip = el.querySelector(".candle-tip");
      if (tip) tip.style.display = "none";
      const xh = el.querySelector(".xh");
      if (xh) xh.setAttribute("opacity", "0");
      const dot = el.querySelector(".xh-c");
      if (dot) dot.setAttribute("opacity", "0");
    });
  }

  function drawStockChart(code, historyOverride) {
    const s = state.stocks[code];
    // OHLC 資料 (專案快照 130 日或 Yahoo 即時歷史) → 互動式蠟燭圖 (日/週/月、縮放平移)
    let ohlc = s.ohlc;
    if (historyOverride && historyOverride.length > 10 && historyOverride[0].length >= 5) {
      ohlc = historyOverride;                       // 真實報價模式: Yahoo 1 年 OHLC
    }
    if (ohlc && ohlc.length >= 30) {
      renderCandleChart($("#priceChart"), ohlc, null, s.predPrice);
      return;
    }
    const hist = (historyOverride && historyOverride.length > 10
      ? historyOverride.map((h) => ({ t: h[0], v: h[1], label: "" }))
      : s.history.map((h) => ({ t: new Date(h[0]).getTime(), v: h[1], label: "" })));
    const n = hist.length;
    const ma5 = hist.map((p, i) => {
      if (i < 4) return null;
      let sum = 0;
      for (let k = i - 4; k <= i; k++) sum += hist[k].v;
      return { t: p.t, v: sum / 5 };
    }).filter(Boolean);
    const ma10 = hist.map((p, i) => {
      if (i < 9) return null;
      let sum = 0;
      for (let k = i - 9; k <= i; k++) sum += hist[k].v;
      return { t: p.t, v: sum / 10 };
    }).filter(Boolean);
    hist[0].label = (historyOverride && historyOverride.length > 10)
      ? new Date(hist[0].t).toLocaleDateString("zh-TW")
      : s.history[0][0];
    hist[n - 1].label = ((historyOverride && historyOverride.length > 10)
      ? new Date(hist[n - 1].t).toLocaleDateString("zh-TW")
      : s.history[n - 1][0]) + " → 次日預測";
    svgLine($("#priceChart"), [
      { points: hist, color: "#e6e8eb", width: 1.8 },
      { points: ma5, color: "#f0534f", width: 1.1, opacity: 0.85 },
      { points: ma10, color: "#2fbf71", width: 1.1, opacity: 0.85 },
    ], { extend: s.predPrice, extendT: 3 * 24 * 3600 * 1000 });
  }

  function renderTradeSelect(code) {
    const sel = $("#tStock");
    if (!sel.options.length) {
      sel.innerHTML = D.stocks.map((s) =>
        "<option value='" + s.code + "'>" + s.code + " " + s.name + "</option>").join("");
      sel.onchange = () => { prefillPrice(); updateTradeCalc(); };
    }
    if (code) sel.value = code;
    prefillPrice();
  }

  function prefillPrice() {
    const code = $("#tStock").value;
    if (code) $("#tPrice").value = livePrice(code).toFixed(2);
  }

  function updateTradeCalc() {
    const code = $("#tStock").value;
    const lots = parseInt($("#tLots").value, 10) || 0;
    const price = parseFloat($("#tPrice").value) || 0;
    const s = state.stocks[code];
    if (!s || !lots || !price) { $("#tCalc").innerHTML = ""; return; }
    const shares = lots * LOT;
    const ch = price / baseClose(code) - 1;
    $("#tQuote").innerHTML = "現價 <b>" + livePrice(code).toFixed(2) + "</b> · 基準收盤 " + baseClose(code).toFixed(2) +
      " · <span class='" + pctClass(ch) + "'>" + fmtPct(ch) + "</span>";
    let html = "";
    if (state.side === "buy") {
      const c = buyCost(shares, price);
      html = row("股數", shares.toLocaleString() + " 股") +
             row("成交金額", fmtMoney(shares * price)) +
             row("手續費 (0.1425%, 最低20)", fmtMoney(c.fee)) +
             row("交割款 (T+2)", "", true) +
             "<div class='row total'><span>買入總成本</span><span>" + fmtMoney(c.total) + "</span></div>";
    } else {
      const p = sellProceeds(shares, price);
      const pos = state.account.positions[code];
      const pnl = pos ? p.total - pos.shares * pos.avgCost : null;
      html = row("股數", shares.toLocaleString() + " 股") +
             row("成交金額", fmtMoney(shares * price)) +
             row("手續費", fmtMoney(p.fee)) +
             row("證交稅 (0.3%)", fmtMoney(p.tax)) +
             (pnl != null ? row("淨損益（已含費用稅）", fmtMoney(pnl), pctClass(pnl)) : "") +
             "<div class='row total'><span>賣出淨所得</span><span>" + fmtMoney(p.total) + "</span></div>";
    }
    $("#tCalc").innerHTML = html;
    function row(a, b, cls) { return "<div class='row'><span>" + a + "</span><span class='" + (cls || "") + "'>" + b + "</span></div>"; }
  }

  function submitOrder() {
    const code = $("#tStock").value;
    const lots = parseInt($("#tLots").value, 10);
    const price = parseFloat($("#tPrice").value);
    if (!code || !lots || lots < 1 || !price || price <= 0) { toast("請填寫完整單據", true); return; }
    const s = state.stocks[code];
    const base = baseClose(code);
    if (price > base * (1 + LIMIT) + 1e-9 || price < base * (1 - LIMIT) - 1e-9) {
      toast("委託價超出今日 ±10% 漲跌停區間，台股無法成交", true); return;
    }
    const shares = lots * LOT;
    const acc = state.account;
    if (state.side === "buy") {
      const c = buyCost(shares, price);
      if (c.total > acc.cash) { toast("現金不足（尚差 " + fmtMoney(c.total - acc.cash) + "）", true); return; }
      acc.cash -= c.total;
      const pos = acc.positions[code] || { shares: 0, avgCost: 0 };
      pos.avgCost = (pos.shares * pos.avgCost + c.total) / (pos.shares + shares);
      pos.shares += shares;
      pos.high = Math.max(pos.high || 0, price);
      acc.positions[code] = pos;
      acc.trades.unshift({ t: Date.now(), side: "BUY", code, name: s.name, lots, price,
                           fee: c.fee, tax: 0, total: c.total });
      toast("買進 " + s.name + " " + lots + " 張 @ " + price.toFixed(2) + " ✓");
    } else {
      const pos = acc.positions[code];
      if (!pos || pos.shares < shares) { toast("持倉不足（可用 " + Math.floor((pos ? pos.shares : 0) / LOT) + " 張）", true); return; }
      const p = sellProceeds(shares, price);
      acc.cash += p.total;
      pos.shares -= shares;
      if (pos.shares === 0) delete acc.positions[code];
      acc.trades.unshift({ t: Date.now(), side: "SELL", code, name: s.name, lots, price,
                           fee: p.fee, tax: p.tax, total: p.total });
      toast("賣出 " + s.name + " " + lots + " 張 @ " + price.toFixed(2) + " ✓");
    }
    save();
    snapshotNav();
    renderAll();
  }

  function renderTrades() {
    const t = state.account.trades.slice(0, 40);
    $("#tradeLog").innerHTML =
      "<thead><tr><th>時間</th><th>方向</th><th>股票</th><th class='num-r'>張數</th><th class='num-r'>價格</th><th class='num-r'>費用/稅</th><th class='num-r'>金額</th></tr></thead><tbody>" +
      (t.length ? t.map((x) =>
        "<tr><td class='hint'>" + new Date(x.t).toLocaleString("zh-TW") + "</td>" +
        "<td><span class='badge " + (x.side === "BUY" ? "buy" : "sell") + "'>" + x.side + "</span></td>" +
        "<td>" + x.code + " " + x.name + "</td><td class='num-r'>" + x.lots + "</td>" +
        "<td class='num-r'>" + x.price.toFixed(2) + "</td>" +
        "<td class='num-r'>" + fmtMoney(x.fee + x.tax) + "</td>" +
        "<td class='num-r " + (x.side === "BUY" ? "down" : "up") + "'>" + fmtMoney(x.total) + "</td></tr>"
      ).join("") : "<tr><td colspan='7' class='hint' style='text-align:center;padding:24px'>尚無交易</td></tr>") +
      "</tbody>";
  }

  function renderPositions() {
    const rows = positionList();
    $("#posTable").innerHTML =
      "<thead><tr><th>股票</th><th class='num-r'>股數</th><th class='num-r'>均價成本</th><th class='num-r'>現價</th><th class='num-r'>市值</th><th class='num-r'>損益</th><th class='num-r'>報酬率</th></tr></thead><tbody>" +
      (rows.length ? rows.map((p) => {
        const s = state.stocks[p.code];
        const cost = p.shares * p.avg, pnl = p.market - cost;
        const ret = pnl / cost;
        return "<tr data-code='" + p.code + "'><td><b>" + p.code + "</b> " + s.name + "</td>" +
          "<td class='num-r'>" + p.shares.toLocaleString() + "</td>" +
          "<td class='num-r'>" + p.avg.toFixed(2) + "</td>" +
          "<td class='num-r'>" + livePrice(p.code).toFixed(2) + "</td>" +
          "<td class='num-r'>" + fmtMoney(p.market) + "</td>" +
          "<td class='num-r " + pctClass(pnl) + "'>" + fmtMoney(pnl) + "</td>" +
          "<td class='num-r " + pctClass(ret) + "'>" + fmtPct(ret) + "</td></tr>";
      }).join("") : "<tr><td colspan='7' class='hint' style='text-align:center;padding:24px'>尚無持倉</td></tr>") +
      "</tbody>";
    $("#posTable").querySelectorAll("tbody tr[data-code]").forEach((tr) => {
      tr.style.cursor = "pointer";
      tr.onclick = () => { switchTab("market"); openDetail(tr.dataset.code); };
    });
    renderSellAdvice();
    const posV = positionValue();
    const upnl = unrealizedPnl();
    $("#posSummary").innerHTML = rows.length ?
      "持倉市值 " + fmtMoney(posV) + " · 現金 " + fmtMoney(state.account.cash) +
      " · 總資產 " + fmtMoney(accountTotal()) +
      " · 目前損益 <span class='" + pctClass(upnl) + "'>" + fmtMoney(upnl) + " (" + fmtPct(upnl / state.account.capital) + ")</span>" +
      " · 總損益 <span class='" + pctClass(accountPnl()) + "'>" + fmtMoney(accountPnl()) + " (" + fmtPct(accountPnl() / state.account.capital) + ")</span>" : "";
  }

  function renderDashboard() {
    $("#cCash").textContent = fmtMoney(state.account.cash);
    $("#cPosition").textContent = fmtMoney(positionValue());
    $("#cTotal").textContent = fmtMoney(accountTotal());
    const upnl = unrealizedPnl();
    const cUpnl = $("#cUnrealizedPnl");
    cUpnl.textContent = fmtMoney(upnl) + " (" + fmtPct(upnl / state.account.capital) + ")";
    cUpnl.className = "card-value " + pctClass(upnl);
    const tpnl = accountPnl();
    const cTpnl = $("#cTotalPnl");
    cTpnl.textContent = fmtMoney(tpnl) + " (" + fmtPct(tpnl / state.account.capital) + ")";
    cTpnl.className = "card-value " + pctClass(tpnl);
    const top = D.stocks.filter((s) => s.predReturn > 0).slice(0, 5);
    $("#topTable").innerHTML =
      "<thead><tr><th>#</th><th>股票</th><th class='num-r'>現價</th><th class='num-r'>預測報酬</th><th>訊號</th></tr></thead><tbody>" +
      top.map((s, i) => "<tr data-code='" + s.code + "'><td>" + (i + 1) + "</td>" + stockRowCore(s) + "</tr>").join("") + "</tbody>";
    $("#topTable").querySelectorAll("tbody tr").forEach((tr) => {
      tr.onclick = () => { switchTab("market"); openDetail(tr.dataset.code); };
    });
    drawNavChart();
    drawPie();
  }
  function stockRowCore(s) {
    return "<td><b>" + s.code + "</b> " + s.name + "</td>" +
      "<td class='num-r'>" + livePrice(s.code).toFixed(2) + "</td>" +
      "<td class='num-r " + pctClass(s.predReturn) + "'>" + fmtPct(s.predReturn) + "</td>" +
      "<td>" + signalBadge(s.signal) + "</td>";
  }

  function optimizePortfolio() {
    const capital = parseFloat($("#pCapital").value) || 0;
    const mode = $("#pMode").value;
    const strat = Strategies[$("#pStrategy").value];
    if (capital < 10000) { toast("資金至少 NT$10,000", true); return; }
    if (!strat) { toast("未知策略", true); return; }

    const scored = D.stocks.map((s) => ({ s, sc: strat.score(s) }))
                           .filter((x) => x.sc > 0)
                           .sort((a, b) => b.sc - a.sc);
    let cands;
    if (mode === "industry") {
      const picked = [];
      for (const x of scored) {
        if (picked.length >= 10) break;
        const ind = x.s.industry || "其他";
        const cur = picked.filter((p) => (p.industry || "其他") === ind).length;
        if (cur < 3) { x.s.w = 0; picked.push(x.s); }
      }
      cands = picked.map((s) => Object.assign(s, { w: 1 / Math.max(picked.length, 1) }));
    } else if (mode === "equal") {
      cands = scored.slice(0, 10).map((x) => Object.assign(x.s, { w: 1 / Math.min(10, scored.length) }));
    } else {
      const top = scored.slice(0, 10);
      const sumS = top.reduce((a, b) => a + b.sc, 0);
      if (sumS <= 0) { toast("此策略無正向評分標的", true); return; }
      cands = top.map((x) => Object.assign(x.s, { w: x.sc / sumS }));
    }

    const freeSim = $("#pFreeSim") ? $("#pFreeSim").checked : false;
    const cashShort = capital > state.account.cash;
    const simMode = freeSim && cashShort;            // 現金不足 + 使用者允許 → 純情境模擬
    const budget = (freeSim || !cashShort) ? capital : state.account.cash;
    const rows = [];
    cands.forEach((s) => {
      const px = livePrice(s.code);
      const alloc = budget * s.w;
      const lots = Math.floor(alloc / (px * LOT));
      if (lots < 1) return;
      const shares = lots * LOT;
      const cost = buyCost(shares, px);
      rows.push({ s, px, lots, shares, cost: cost.total, fee: cost.fee,
                  sc: strat.score(s),
                  pred: s.predReturn * s.w * (cost.total / budget) });
    });
    if (!rows.length) { toast("資金不足以買進任何一張，請提高金額", true); return; }

    const totalCost = rows.reduce((a, b) => a + b.cost, 0);
    const expRet = rows.reduce((a, b) => a + b.pred, 0);
    const byInd = {};
    rows.forEach((r) => {
      const k = r.s.industry || "其他";
      byInd[k] = (byInd[k] || 0) + r.cost;
    });
    const conc = Math.max.apply(null, Object.values(byInd)) / totalCost;
    state.lastPortfolio = rows;
    state.lastPortfolioSim = simMode;

    const cashRow = simMode
      ? pRow("資金模式", "<span class='strategy-tag'>🔒 純情境模擬</span> 帳戶現金不足（差 " +
             fmtMoney(capital - state.account.cash) + "）——按輸入資金 <b>完整模擬</b>，不會實際下單")
      : pRow("資金模式", "實際可下單（可用現金 " + fmtMoney(state.account.cash) + "）");

    $("#pSummary").innerHTML =
      pRow("策略", "<span class='strategy-tag'>" + strat.label + "</span> " + strat.desc) +
      pRow("配置標的數", rows.length + " 檔") +
      pRow("預計投入（含手續費）", fmtMoney(totalCost) + " / 輸入資金 " + fmtMoney(capital)) +
      cashRow +
      pRow("模型預期次日報酬（加權）", "<span class='" + pctClass(expRet) + "'>" + fmtPct(expRet) + "</span>") +
      pRow("最大單一產業集中度", (conc * 100).toFixed(0) + (conc > 0.5 ? " — <span class='up'>過度集中，建議分散</span>" : "")) +
      "<div class='hint' style='margin-top:6px'>模型預測基於歷史資料與 ±10% 裁切，僅供模擬參考，不構成投資建議。</div>";
    $("#portfolioTable").innerHTML =
      "<thead><tr><th>股票</th><th>訊號</th><th class='num-r'>策略分</th><th class='num-r'>權重</th><th class='num-r'>現價</th><th class='num-r'>張數</th><th class='num-r'>投入金額</th><th class='num-r'>預測報酬</th></tr></thead><tbody>" +
      rows.map((r) => "<tr><td><b>" + r.s.code + "</b> " + r.s.name + "</td><td>" + signalBadge(r.s.signal) +
        "</td><td class='num-r'>" + strat.fmt(r.sc) + "</td>" +
        "<td class='num-r'>" + (r.s.w * 100).toFixed(1) + "%</td>" +
        "<td class='num-r'>" + r.px.toFixed(2) + "</td><td class='num-r'>" + r.lots + "</td>" +
        "<td class='num-r'>" + fmtMoney(r.cost) + "</td>" +
        "<td class='num-r " + pctClass(r.s.predReturn) + "'>" + fmtPct(r.s.predReturn) + "</td></tr>").join("") +
      "</tbody>";
    $("#btnApply").disabled = simMode;
    $("#btnApply").textContent = simMode ? "一鍵採用（模擬模式·不下單）" : "一鍵採用此組合";
    function pRow(a, b) { return "<div class='row'><span>" + a + "</span><span>" + b + "</span></div>"; }
  }

  function applyPortfolio() {
    if (!state.lastPortfolio) return;
    if (state.lastPortfolioSim) {
      toast("純情境模擬（現金不足）不會實際下單——請充值現金或調低資金後再採用", true);
      return;
    }
    const total = state.lastPortfolio.reduce((a, b) => a + b.cost, 0);
    if (total > state.account.cash) { toast("現金不足，請重新產生配置", true); return; }
    const acc = state.account;
    state.lastPortfolio.forEach((r) => {
      acc.cash -= r.cost;
      const pos = acc.positions[r.s.code] || { shares: 0, avgCost: 0 };
      pos.avgCost = (pos.shares * pos.avgCost + r.cost) / (pos.shares + r.shares);
      pos.shares += r.shares;
      pos.high = Math.max(pos.high || 0, r.px);
      acc.positions[r.s.code] = pos;
      acc.trades.unshift({ t: Date.now(), side: "BUY", code: r.s.code, name: r.s.name,
                           lots: r.lots, price: r.px, fee: r.fee, tax: 0, total: r.cost });
    });
    save(); snapshotNav();
    toast("已依模型組合買進 " + state.lastPortfolio.length + " 檔 ✓");
    switchTab("positions");
    renderAll();
  }

  let simTimer = null, realTimer = null, realBusy = false;

  async function tick() {
    if (state.source === "real") {
      if (!realBusy) {
        realBusy = true;
        try { await realQuoteCycle(); } finally { realBusy = false; }
      }
      return;
    }
    MarketSim.step();
    refreshPrices();
  }

  function scheduleReal() {
    if (realTimer) { clearTimeout(realTimer); realTimer = null; }
    realTimer = setTimeout(async () => {
      if (state.source !== "real" || document.hidden) { scheduleReal(); return; }
      await tick();
      scheduleReal();
    }, RATE.period);
  }

  function setSource(src) {
    state.source = src;
    state.account.source = src;
    save();
    document.querySelectorAll("#sourceSeg .seg-btn").forEach((b) =>
      b.classList.toggle("active", b.dataset.src === src));
    if (simTimer) { clearInterval(simTimer); simTimer = null; }
    if (realTimer) { clearTimeout(realTimer); realTimer = null; }
    if (src === "sim") {
      $("#simBar").hidden = false;
      MarketSim.start(true);
      simTimer = setInterval(tick, 3000);
      toast("模型導向虛擬市場：收盤 = 模型預測價，每虛擬日重播");
    } else {
      $("#simBar").hidden = true;
      RATE.period = 20000;
      RATE.consecFail = 0;
      RATE.cooldownUntil = 0;
      tick();
      scheduleReal();
      toast("已切換真實報價：自動選擇最快來源 (Yahoo 直連 → TWSE 官方中繼 → Yahoo 批次中繼)");
    }
    renderSrcStatus();
  }

  function refreshPrices() {
    // 持倉期高點追蹤 (trailing stop 用)
    for (const c in state.account.positions) {
      const p = state.account.positions[c];
      const lv = state.live[c] != null ? state.live[c] : (state.stocks[c] ? state.stocks[c].lastClose : null);
      if (lv != null) p.high = Math.max(p.high || p.avgCost, lv);
    }
    renderMarket();
    renderSellAdvice();
    renderRotate();
    if (state.selected) {
      const s = state.stocks[state.selected];
      const ch = changePct(state.selected);
      $("#dStats").innerHTML =
        statHtml("現價", livePrice(state.selected).toFixed(2), pctClass(ch)) +
        statHtml("漲跌幅", fmtPct(ch), pctClass(ch)) +
        statHtml("模型預測報酬", fmtPct(s.predReturn), pctClass(s.predReturn)) +
        statHtml("模型預測價", s.predPrice.toFixed(2)) +
        statHtml("MA5", s.ma5.toFixed(2)) +
        statHtml("MA10", s.ma10.toFixed(2)) +
        statHtml("訊號", s.signal, s.signal === "BUY" ? "up" : s.signal === "SELL" ? "down" : "flat");
    }
    updateTradeCalc();
    renderDashboard();
    renderPositions();
  }

  function renderAll() {
    renderMarket();
    renderDashboard();
    renderTrades();
    renderPositions();
    if (state.selected) selectStock(state.selected);
    updateTradeCalc();
  }

  function switchTab(name) {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    $("#tab-" + name).classList.add("active");
    document.querySelectorAll(".nav-btn").forEach((b) =>
      b.classList.toggle("active", b.dataset.tab === name));
    if (name === "dashboard") { drawNavChart(); drawPie(); }
    if (name === "market" && state.selected) drawStockChart(state.selected);
    if (name === "positions") renderSellAdvice();
    if (name === "portfolio") renderRotate();
  }

  function init() {
    if (!D || !D.stocks || !D.stocks.length) {
      const bb = document.getElementById("bootBanner");
      bb.classList.add("err");
      bb.style.display = "flex";
      document.getElementById("bootMsg").innerHTML =
        "⚠️ 市場資料檔 (mock_data.js) 載入失敗——請重新整理頁面；" +
        "若持續失敗可能是網路對 GitHub Pages 不穩，改用電腦瀏覽器或稍後再試。";
      return;
    }
    document.getElementById("bootBanner").style.display = "none";
    D.stocks.forEach((s) => { state.stocks[s.code] = s; });
    load();
    $("#priceAsOf").textContent = D.priceAsOf;
    $("#genAt").textContent = D.generatedAt;
    $("#dataNotice").textContent =
      "【前端 v19 · " + new Date().toLocaleDateString("zh-TW") + "】" +
      "模擬盤 = 模型導向虛擬市場：個股自昨收出發，疊加市場/產業連動與個股歷史波動之雜訊，" +
      "並依模型預測收斂——虛擬收盤即模型預測價（重播同一預測日）。預測為資料快照日的次一交易日；" +
      "每日收盤後重跑 export_webapp_data.py 可取得「明日」預測。" +
      "真實報價模式則為實際盤中價。接後端時僅需替換 app.js 頂部 Api 物件。";
    renderTradeSelect(null);
    renderAll();
    renderSrcStatus();
    MarketSim.init();
    PatternMatch.build();
    $("#simLen").onchange = () => { MarketSim.dayMinutes = +$("#simLen").value; MarketSim.start(false); };
    $("#simVol").onchange = () => { MarketSim.volMult = +$("#simVol").value; };
    $("#simInfluence").oninput = () => {
      MarketSim.influence = +$("#simInfluence").value / 100;
      MarketSim.renderBar();
      renderSrcStatus();
    };

    document.querySelectorAll(".nav-btn").forEach((b) => {
      b.onclick = () => switchTab(b.dataset.tab);
    });
    $("#search").oninput = renderMarket;
    $("#filterSignal").onchange = renderMarket;
    $("#btnRefresh").onclick = async () => {
      if (state.source === "real" && realBusy) { toast("真實報價更新中…"); return; }
      await tick();
      toast(state.source === "real" ? "真實報價已更新" : "報價已更新");
    };
    $("#btnReset").onclick = () => {
      if (confirm("確定重置帳戶？所有持倉與紀錄將清空。")) {
        localStorage.removeItem(STORE_KEY);
        location.reload();
      }
    };
    $("#tLots").oninput = updateTradeCalc;
    $("#tPrice").oninput = updateTradeCalc;
    document.querySelectorAll("#sideSeg .seg-btn").forEach((b) => {
      b.onclick = () => {
        document.querySelectorAll("#sideSeg .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.side = b.dataset.side;
        updateTradeCalc();
      };
    });
    $("#btnSubmit").onclick = submitOrder;
    document.querySelectorAll("#sourceSeg .seg-btn").forEach((b) => {
      b.onclick = () => setSource(b.dataset.src);
    });
    setSource(state.source || "sim");
    $("#btnCloseDetail").onclick = () => closeDetail();
    $("#btnBuyFromDetail").onclick = () => {
      switchTab("trade");
      $("#tStock").value = state.selected;
      state.side = "buy";
      document.querySelectorAll("#sideSeg .seg-btn").forEach((x) =>
        x.classList.toggle("active", x.dataset.side === "buy"));
      prefillPrice();
      updateTradeCalc();
    };
    $("#btnOptimize").onclick = optimizePortfolio;
    $("#btnApply").onclick = applyPortfolio;
    $("#btnOneClickSell").onclick = oneClickSell;
    $("#btnOneClickRotate").onclick = oneClickRotate;
    $("#pStrategy").onchange = () => {
      const st = Strategies[$("#pStrategy").value];
      $("#pStrategyDesc").innerHTML = st ? "<span class='strategy-tag'>" + st.label + "</span> " + st.desc : "";
    };
    $("#pStrategy").onchange();
    $("#btnRerunPattern").onclick = () => { if (state.selected) renderPattern(state.selected); };
    document.querySelectorAll(".tf-btn").forEach((b) => {
      b.onclick = () => {
        document.querySelectorAll(".tf-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        const cv = $("#priceChart").__cv;
        if (cv) cv.tf = b.dataset.tf;      // 切換聚合 (n 變動時引擎自動重設視窗)
        if (state.selected) drawStockChart(state.selected);
      };
    });
    $("#btnAskAI").onclick = () => { if (state.selected) askAI(state.selected); };
    const syncKeyPlaceholder = () => {
      const prov = $("#aiModel").value.startsWith("claude") ? "claude" : "gemini";
      $("#aiKey").placeholder = (prov === "gemini" ? "Gemini" : "Anthropic") + " API key (選配, 存本機)";
      $("#aiKey").value = localStorage.getItem("tw_ai_key_" + prov) || "";
    };
    $("#aiModel").onchange = syncKeyPlaceholder;
    syncKeyPlaceholder();
    $("#aiKey").onchange = () => {
      const prov = $("#aiModel").value.startsWith("claude") ? "claude" : "gemini";
      if ($("#aiKey").value.trim()) localStorage.setItem("tw_ai_key_" + prov, $("#aiKey").value.trim());
    };

    setInterval(snapshotNav, 30000);
    setInterval(renderSrcStatus, 5000);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && state.source === "real") tick();
    });
    setInterval(() => {
      $("#simClock").textContent = new Date().toLocaleString("zh-TW") +
        (state.source === "real" ? " · " + twMarketPhase() : "");
    }, 1000);
    window.__bootDone = true;   // init 完成 → 之後的錯誤不再顯示「載入失敗」橫幅
  }

  // 動態載入器會在 DOM 就緒後才執行本腳本 → 兩種觸發時機都要支援
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
