// Node test: the engine must reproduce results/reference_values_for_tool.csv (Python reference model).
// Run: node yield_curve/src/test_engine.js
const fs = require("fs");
const path = require("path");
const E = require("./engine.js");

const csv = fs.readFileSync(path.join(__dirname, "../data/snb_confed_spot_monthend.csv"), "utf8");
const D = E.makeData(csv);
const SC = E.scenarios(D);
const base = { A: E.DEFAULT_A, L: E.DEFAULT_L, window: E.WINDOWS.full, ratio: 1 };

let fails = 0;
function check(name, got, want, tol) {
  const ok = Math.abs(got - want) <= tol;
  if (!ok) fails++;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name.padEnd(48)} tool ${got.toFixed(2).padStart(9)}  reference ${String(want).padStart(8)}`);
}

const m0 = E.buildModel(D, { ...base, hedge: "none" });
check("PCA level share %", 100 * m0.shares[0], 81.1, 0.05);
check("PCA slope share %", 100 * m0.shares[1], 10.9, 0.05);
check("PCA curvature share %", 100 * m0.shares[2], 4.5, 0.05);
check("DV01 assets", E.sum(m0.dA), 10.785, 0.0005);
check("DV01 liabilities", E.sum(m0.dL), 12.894, 0.0005);
check("Surplus change all rates -1 bp", -E.sum(m0.g0), -2.11, 0.005);
check("Monthly risk full covariance", m0.unhedged.risk, 37.58, 0.005);
check("Monthly risk duration-only", m0.riskDur(m0.g0), 30.04, 0.005);
const split = m0.unhedged.contrib.map((c) => 100 * c / m0.unhedged.variance);
check("Risk split level %", split[0], 32.8, 0.05);
check("Risk split slope %", split[1], 33.0, 0.05);
check("Risk split curvature %", split[2], 26.0, 0.05);
check("Risk split rest %", E.sum(split.slice(3)), 8.2, 0.05);
const par = m0.unhedged.impact(new Array(12).fill(-50));
check("Parallel -50 first-order", par.firstOrder, -105.5, 0.05);
check("Parallel -50 exact", par.exact, -115.5, 0.05);

const ref = { "2019": [-133.0, -232.6, -271.2], "2015": [-110.3, -97.0, -106.1], "2008": [-297.3, -127.3, -155.6],
  "2022": [229.3, 346.9, 273.6], A: [-133.0, -232.6, -271.2], B: [172.2, 137.8, 120.3] };
for (const [k, [d, f, x]] of Object.entries(ref)) {
  const r = m0.unhedged.impact(SC[k].dy);
  check(`Scenario ${k} duration-only`, r.durationOnly, d, 0.05);
  check(`Scenario ${k} first-order`, r.firstOrder, f, 0.05);
  check(`Scenario ${k} exact`, r.exact, x, 0.05);
}

const H = {
  dur10: { trades: { "switch→10y": 3033 }, risk: 29.9, a: -53.6, b: -56.7 },
  dur30: { trades: { "switch→30y": 787 }, risk: 12.7, a: -25.9, b: 1.0 },
  H1: { trades: { "switch→30y": 731 }, risk: 13.2, a: -43.2, b: 9.4 },
  H2: { trades: { "short 1-5y": -2402, "30y": 949 }, risk: 12.1, a: 5.1, b: 11.3 },
  H3: { trades: { "short 1-5y": -2442, "10y": 37, "30y": 938 }, risk: 12.0, a: 4.1, b: 11.1 },
};
for (const [h, r] of Object.entries(H)) {
  const m = E.buildModel(D, { ...base, hedge: h });
  for (const [k, v] of Object.entries(r.trades)) check(`${h} trade ${k}`, m.trades[k], v, 0.5);
  check(`${h} monthly risk`, m.hedged.risk, r.risk, 0.05);
  check(`${h} exact 2019`, m.hedged.impact(SC["2019"].dy).exact, r.a, 0.05);
  check(`${h} exact B`, m.hedged.impact(SC.B.dy).exact, r.b, 0.05);
}

// plan example: H1 at 75% -> switch 548, A -100.2, B +37.1
const m75 = E.buildModel(D, { ...base, hedge: "H1", ratio: 0.75 });
check("H1 75% switch", m75.applied["switch→30y"], 548.3, 0.05);
check("H1 75% exact A", m75.hedged.impact(SC.A.dy).exact, -100.2, 0.05);
check("H1 75% exact B", m75.hedged.impact(SC.B.dy).exact, 37.1, 0.05);

// hand-check identity: g'Σg = Σ λ_k e_k²
check("Identity g'Σg - Σλe² (should be 0)", m0.unhedged.variance - E.sum(m0.unhedged.contrib), 0, 1e-6);

for (const c of E.inputCheckCases(D)) {
  if (!c.pass) fails++;
  console.log(`${c.pass ? "PASS" : "FAIL"}  input check: ${c.name.padEnd(36)} -> ${c.out[0]}`);
}
console.log(fails ? `\n${fails} FAILED` : "\nALL PASS");
process.exit(fails ? 1 : 0);
