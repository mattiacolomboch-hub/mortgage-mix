# Yield-curve risk X-ray: Swiss insurer case (MEF project, HEC Lausanne, Dec 2026)

Interactive tool for plan v2, section 6.2. For the ALM team of a Swiss life insurer: how much of the surplus
to hedge against a renewed fall in long CHF rates, and with which Confederation maturities.

## How to run
Open `yield_curve_tool.html` in any browser. Nothing to install, no internet needed: the SNB data
(`data/snb_confed_spot_monthend.csv`) and the calculation code are embedded in the page.

## Files
- `yield_curve_tool.html`: the tool (built file, the one to open or share).
- `src/engine.js`: all the maths, ported from the Python reference `step2_pca.py` ... `step6_validation.py`
  (PCA with a Jacobi eigen-solver, key-rate DV01s, surplus gradient g = dL − dA, exposures e = Vᵀg,
  risk √(gᵀΣg), duration-only / first-order / exact repricing, hedges Hd, H1-H3, input checks).
- `src/app.html`: page layout, controls and charts.
- `src/build.py`: inlines data + engine into the page: `python3 yield_curve/src/build.py`.
- `src/test_engine.js`: checks the engine against `data/reference_values_for_tool.csv`:
  `node yield_curve/src/test_engine.js` (all 70 checks pass).

## Data
Swiss National Bank data portal (data.snb.ch), cubes rendoblid and rendeiduebd, month-end Confederation
spot rates, 12 maturities (1-10, 20, 30 years), Dec 1997 - Nov 2026, % p.a. Retrieved 3 Dec 2026.
