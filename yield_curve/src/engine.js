// Yield-curve risk X-ray: calculation engine (port of step2_pca.py ... step6_validation.py).
// Pure functions, no DOM. Used by the web page and by test_engine.js (Node).
"use strict";

const MAT = ["1J", "2J", "3J", "4J", "5J", "6J", "7J", "8J", "9J", "10J", "20J", "30J"];
const MAT_LABEL = ["1y", "2y", "3y", "4y", "5y", "6y", "7y", "8y", "9y", "10y", "20y", "30y"];
const T = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30];
const N = 12;
const TODAY = "2026-11";

const WINDOWS = {
  full: { label: "Full 1998-2026", a: "1998-01", b: "2026-11" },
  w1: { label: "1998-2007 (positive rates)", a: "1998-01", b: "2007-12" },
  w2: { label: "2008-2021 (crisis, negative rates)", a: "2008-01", b: "2021-12" },
  w3: { label: "2022-2026 (exit, rates back above 0)", a: "2022-01", b: "2026-11" },
};

const DEFAULT_A = [700, 700, 700, 700, 700, 700, 700, 700, 700, 700, 2000, 1000];
const DEFAULT_L = [450, 450, 450, 450, 450, 450, 450, 450, 450, 450, 3000, 1500];

// ---------------- small linear algebra ----------------
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const sum = (a) => a.reduce((s, x) => s + x, 0);
const add = (a, b) => a.map((x, i) => x + b[i]);
const scale = (a, k) => a.map((x) => x * k);
const matVec = (M, v) => M.map((row) => dot(row, v));
const col = (M, j) => M.map((row) => row[j]);
const transpose = (M) => M[0].map((_, j) => M.map((r) => r[j]));
const zeros = (n) => new Array(n).fill(0);
const unit = (j) => zeros(N).map((_, i) => (i === j ? 1 : 0));

// Solve a small square system M x = b (Gaussian elimination with partial pivoting).
function solve(M, b) {
  const n = b.length;
  const A = M.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    if (Math.abs(A[c][c]) < 1e-14) throw new Error("singular system");
    for (let r = c + 1; r < n; r++) {
      const f = A[r][c] / A[c][c];
      for (let k = c; k <= n; k++) A[r][k] -= f * A[c][k];
    }
  }
  const x = zeros(n);
  for (let r = n - 1; r >= 0; r--) {
    let s = A[r][n];
    for (let k = r + 1; k < n; k++) s -= A[r][k] * x[k];
    x[r] = s / A[r][r];
  }
  return x;
}

// Jacobi eigenvalue method for a symmetric matrix S = V diag(lam) V'.
// Repeatedly rotates away the largest off-diagonal entry until the matrix is diagonal.
function jacobiEigen(S, tol = 1e-12, maxSweeps = 100) {
  const n = S.length;
  const A = S.map((r) => r.slice());
  const V = A.map((_, i) => unit(i).slice(0, n));
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] * A[i][j];
    if (off < tol) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {           // rotate columns p, q
          const akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {           // rotate rows p, q
          const apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const lam = A.map((r, i) => r[i]);
  const order = lam.map((_, i) => i).sort((i, j) => lam[j] - lam[i]);   // descending
  return { lam: order.map((i) => lam[i]), V: V.map((row) => order.map((i) => row[i])) };
}

// ---------------- data ----------------
function parseCSV(text) {
  const lines = text.trim().split(/\r?\n/);
  const head = lines[0].split(",");
  const idx = MAT.map((m) => head.indexOf(m));
  const months = [], Y = [];
  for (const line of lines.slice(1)) {
    const p = line.split(",");
    months.push(p[0]);
    Y.push(idx.map((i) => parseFloat(p[i])));
  }
  return { months, Y };
}

function makeData(csvText) {
  const { months, Y } = parseCSV(csvText);
  const dyMonths = months.slice(1);
  const dy = Y.slice(1).map((row, t) => row.map((v, i) => (v - Y[t][i]) * 100));   // bp
  const histMin = MAT.map((_, i) => Math.min(...Y.map((r) => r[i])));
  const ti = months.indexOf(TODAY);
  const y0 = Y[ti].map((v) => v / 100);
  return { months, Y, dyMonths, dy, histMin, y0 };
}

const rowOf = (D, m) => {
  const i = D.months.indexOf(m);
  if (i < 0) throw new Error("month not in data: " + m);
  return D.Y[i];
};
const histMove = (D, a, b) => rowOf(D, b).map((v, i) => (v - rowOf(D, a)[i]) * 100);

function windowChanges(D, a, b) {
  return D.dy.filter((_, t) => D.dyMonths[t] >= a && D.dyMonths[t] <= b);
}

// ---------------- step 2: PCA ----------------
function covariance(X) {
  const n = X.length, m = X[0].length;
  const mean = zeros(m).map((_, j) => sum(X.map((r) => r[j])) / n);
  const S = zeros(m).map(() => zeros(m));
  for (const r of X) for (let i = 0; i < m; i++) for (let j = 0; j < m; j++)
    S[i][j] += (r[i] - mean[i]) * (r[j] - mean[j]);
  return S.map((row) => row.map((v) => v / (n - 1)));
}

function pca(X) {
  const S = covariance(X);
  const { lam, V } = jacobiEigen(S);
  const flip = (k) => { for (const row of V) row[k] *= -1; };
  // sign convention: level positive on average, slope positive at 30y, curvature positive at 1y
  if (sum(col(V, 0)) < 0) flip(0);
  if (V[N - 1][1] < 0) flip(1);
  if (V[0][2] < 0) flip(2);
  return { lam, V, S };
}

// ---------------- step 3: insurer ----------------
const dv01 = (pv, y0) => pv.map((x, i) => (x * T[i]) / (1 + y0[i]) * 1e-4);   // CHF m lost per +1 bp
const pvCurve = (cf, ycurve) => sum(cf.map((c, i) => c / Math.pow(1 + ycurve[i], T[i])));
const cashFlows = (pv, y0) => pv.map((x, i) => x * Math.pow(1 + y0[i], T[i]));

// ---------------- step 4: scenarios ----------------
function scenarios(D) {
  const s = {
    "2019": { dy: histMove(D, "2018-12", "2019-08"), kind: "observed", label: "2019 race to record lows (Dec 2018 to Aug 2019)" },
    "2015": { dy: histMove(D, "2014-11", "2015-01"), kind: "observed", label: "2015 negative rates + end of EUR/CHF floor (Nov 2014 to Jan 2015)" },
    "2008": { dy: histMove(D, "2008-06", "2008-12"), kind: "observed", label: "2008 financial crisis (Jun to Dec 2008)" },
    "2022": { dy: histMove(D, "2021-12", "2022-06"), kind: "observed", label: "2022 inflation shock (Dec 2021 to Jun 2022)" },
  };
  s.A = { dy: s["2019"].dy.slice(), kind: "hypothetical", label: "A: safe-haven shock, SNB stays at 0% (2019 shape replayed from today)" };
  const hike = histMove(D, "2022-08", "2022-12");
  s.B = { dy: hike.map((x) => (x * 75) / hike[0]), kind: "hypothetical", label: "B: tightening, about 3 SNB hikes (Aug-Dec 2022 shape, 1y +75 bp)" };
  return s;
}

// ---------------- step 5: hedge instruments ----------------
function instruments() {
  const short = [0.2, 0.2, 0.2, 0.2, 0.2, 0, 0, 0, 0, 0, 0, 0];
  const e10 = unit(9), e20 = unit(10), e30 = unit(11);
  return {
    "short 1-5y": short, "10y": e10, "30y": e30,
    "switch→10y": add(e10, scale(short, -1)), "switch→30y": add(e30, scale(short, -1)),
    "switch→20y": add(e20, scale(short, -1)),
  };
}

const HEDGES = {
  none: { label: "No hedge" },
  dur10: { label: "Duration-matching: switch 1-5y → 10y" },
  dur30: { label: "Duration-matching: switch 1-5y → 30y" },
  H1: { label: "H1: level only (switch 1-5y → 30y)" },
  H2: { label: "H2: level + slope (sell 1-5y, buy 30y)" },
  H3: { label: "H3: level + slope + curvature (sell 1-5y, buy 10y + 30y)" },
};

// ---------------- the full model ----------------
// inputs: { A, L, window:{a,b}, hedge, ratio (0..2), scenarios: {key: dyVector} }
function buildModel(D, inp) {
  const { A, L } = inp;
  const y0 = D.y0;
  const X = windowChanges(D, inp.window.a, inp.window.b);
  const { lam, V, S } = pca(X);
  const Vt = transpose(V);
  const totalVar = sum(lam);
  const shares = lam.map((l) => l / totalVar);

  const dA = dv01(A, y0), dL = dv01(L, y0);
  const g0 = add(dL, scale(dA, -1));             // CHF m gained by the surplus per +1 bp at each maturity
  const dvUnit = T.map((t, i) => (t / (1 + y0[i])) * 1e-4);
  const INS = instruments();
  const gainVec = (w) => w.map((x, i) => -x * dvUnit[i]);

  // hedge sizes at 100%
  let trades = {};
  let cond = null;
  const solveFactors = (names, k) => {
    const U = names.map((nm) => gainVec(INS[nm]));               // columns
    const M = zeros(k).map((_, r) => names.map((_, c) => dot(col(V, r), U[c])));
    const rhs = zeros(k).map((_, r) => -dot(col(V, r), g0));
    const x = solve(M, rhs);
    const o = {}; names.forEach((nm, i) => (o[nm] = x[i]));
    return o;
  };
  if (inp.hedge === "dur10") trades = { "switch→10y": -sum(g0) / sum(gainVec(INS["switch→10y"])) };
  if (inp.hedge === "dur30") trades = { "switch→30y": -sum(g0) / sum(gainVec(INS["switch→30y"])) };
  if (inp.hedge === "H1") trades = solveFactors(["switch→30y"], 1);
  if (inp.hedge === "H2") trades = solveFactors(["short 1-5y", "30y"], 2);
  if (inp.hedge === "H3") trades = solveFactors(["short 1-5y", "10y", "30y"], 3);
  const full = { ...trades };

  const CF_A = cashFlows(A, y0), CF_L = cashFlows(L, y0);
  const S0 = sum(A) - sum(L);

  function evaluate(n) {
    let pos = zeros(N), g = g0.slice();
    for (const [k, x] of Object.entries(n)) {
      pos = add(pos, scale(INS[k], x));
      g = add(g, scale(gainVec(INS[k]), x));
    }
    const cfH = pos.map((p, i) => p * Math.pow(1 + y0[i], T[i]));
    const e = matVec(Vt, g);
    const contrib = e.map((ek, k) => ek * ek * lam[k]);
    const variance = dot(g, matVec(S, g));
    const impact = (dy) => {
      const ynew = y0.map((v, i) => v + dy[i] / 1e4);
      const f = matVec(Vt, dy);
      const parts = e.map((ek, k) => ek * f[k]);
      return {
        durationOnly: sum(g) * (sum(dy) / N),
        firstOrder: dot(g, dy),
        exact: pvCurve(add(CF_A, cfH), ynew) - pvCurve(CF_L, ynew) - (S0 + sum(pos)),
        bondsAloneExact: pvCurve(CF_A, ynew) - sum(A),
        parts: { level: parts[0], slope: parts[1], curvature: parts[2], rest: sum(parts.slice(3)) },
        ynew,
      };
    };
    return { pos, g, e, contrib, variance, risk: Math.sqrt(variance), cash: -sum(pos),
             minHolding: Math.min(...add(A, pos)), impact };
  }

  const applied = {};
  for (const [k, x] of Object.entries(full)) applied[k] = x * inp.ratio;
  const hedged = evaluate(applied);
  const unhedged = evaluate({});

  // duration-only monthly risk: all maturities move by the average change
  const avg = X.map((r) => sum(r) / N);
  const m = sum(avg) / avg.length;
  const sdAvg = Math.sqrt(sum(avg.map((v) => (v - m) ** 2)) / (avg.length - 1));
  const riskDur = (gv) => Math.abs(sum(gv)) * sdAvg;

  // trade-off: hedge ratio 0..200%
  const tradeoff = (dyMain, dyAlt) => {
    const out = [];
    for (let r = 0; r <= 2.0001; r += 0.05) {
      const n = {}; for (const [k, x] of Object.entries(full)) n[k] = x * r;
      const ev = evaluate(n);
      out.push({ ratio: r, main: ev.impact(dyMain).exact, alt: ev.impact(dyAlt).exact, risk: ev.risk });
    }
    return out;
  };

  return {
    nMonths: X.length, lam, V, S, shares, dA, dL, g0, trades: full, applied,
    hedged, unhedged, riskDur, tradeoff,
    durA: dot(A, T) / sum(A), durL: dot(L, T) / sum(L), surplus0: S0,
  };
}

// ---------------- step 6: input checks ----------------
function validate(D, { assets, liabs, shock, window, ratio } = {}) {
  const msgs = [];
  for (const [nm, v] of [["bonds", assets], ["promises", liabs]]) {
    if (v === undefined) continue;
    if (v.length !== N) msgs.push(`ERROR ${nm}: need 12 amounts (1-10y, 20y, 30y), got ${v.length}`);
    else if (v.some((x) => x === null || Number.isNaN(x))) msgs.push(`ERROR ${nm}: missing or non-numeric value`);
    else if (v.some((x) => x < 0)) msgs.push(`ERROR ${nm}: negative amount (short positions not allowed)`);
    else if (sum(v) === 0) msgs.push(`ERROR ${nm}: all amounts are zero`);
  }
  if (assets !== undefined && liabs !== undefined && !msgs.length && sum(assets) - sum(liabs) <= 0)
    msgs.push("ERROR surplus: the bonds must be worth more than the promises (surplus today ≤ 0), otherwise changes in % of the surplus are meaningless");
  if (shock !== undefined) {
    if (shock.some((x) => Number.isNaN(x))) msgs.push("ERROR shock: missing or non-numeric value");
    else {
      const ynew = D.y0.map((v, i) => v + shock[i] / 1e4);
      if (ynew.some((v) => 1 + v <= 0)) msgs.push("ERROR shock: a rate would fall below −100%, prices undefined");
      else if (ynew.some((v, i) => v * 100 < D.histMin[i] - 0.5)) msgs.push("WARNING shock: rates more than 0.5 pt below their 1997-2026 minimum, outside the data");
      if (shock.some((x) => Math.abs(x) > 300)) msgs.push("WARNING shock: move above 300 bp, first-order numbers unreliable, use the exact column");
    }
  }
  if (window !== undefined) {
    const n = windowChanges(D, window.a, window.b).length;
    if (window.a > window.b) msgs.push("ERROR window: the start month is after the end month");
    else if (n <= 12) msgs.push(`ERROR window: ${n} months ≤ 12 maturities, covariance matrix singular`);
    else if (n < 36) msgs.push(`WARNING window: only ${n} months, patterns unstable`);
  }
  if (ratio !== undefined && !(ratio >= 0 && ratio <= 2)) msgs.push("ERROR hedge ratio: must be between 0% and 200%");
  return msgs.length ? msgs : ["OK"];
}

function inputCheckCases(D) {
  const A = DEFAULT_A, L = DEFAULT_L, sc = scenarios(D);
  return [
    ["Normal input (our insurer, scenario A)", { assets: A, liabs: L, shock: sc.A.dy }, "OK"],
    ["11 amounts instead of 12", { assets: A.slice(0, 11) }, "ERROR"],
    ["Negative holding", { assets: [-100, ...A.slice(1)] }, "ERROR"],
    ["Missing value", { liabs: [NaN, ...L.slice(1)] }, "ERROR"],
    ["Everything zero", { assets: zeros(12) }, "ERROR"],
    ["2008 replayed from today (below historical minimum)", { shock: sc["2008"].dy }, "WARNING"],
    ["Parallel −500 bp", { shock: new Array(12).fill(-500) }, "WARNING"],
    ["Parallel −15,000 bp (rate below −100%)", { shock: new Array(12).fill(-15000) }, "ERROR"],
    ["History window of 10 months", { window: { a: "2025-01", b: "2025-10" } }, "ERROR"],
    ["History window of 24 months", { window: { a: "2024-12", b: "2026-11" } }, "WARNING"],
    ["Hedge ratio 300%", { ratio: 3 }, "ERROR"],
    ["Promises worth more than bonds (surplus ≤ 0) [web tool]", { assets: A, liabs: L.map((x) => x * 1.2) }, "ERROR"],
    ["History window starting after it ends [web tool]", { window: { a: "2021-12", b: "2008-01" } }, "ERROR"],
  ].map(([name, kw, expect]) => {
    const out = validate(D, kw);
    return { name, out, expect, pass: out[0].startsWith(expect) };
  });
}

const Engine = { MAT, MAT_LABEL, T, N, TODAY, WINDOWS, DEFAULT_A, DEFAULT_L, HEDGES,
  makeData, scenarios, buildModel, validate, inputCheckCases, windowChanges, jacobiEigen, pca, sum, dot };
if (typeof module !== "undefined") module.exports = Engine;
