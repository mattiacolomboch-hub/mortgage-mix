"""Build the self-contained tool: inline the SNB CSV and engine.js into app.html.
Run from the repo root:  python3 yield_curve/src/build.py   ->  yield_curve/yield_curve_tool.html
"""
from pathlib import Path

SRC = Path(__file__).parent
ROOT = SRC.parent
html = (SRC / "app.html").read_text(encoding="utf-8")
csv = (ROOT / "data" / "snb_confed_spot_monthend.csv").read_text(encoding="utf-8").strip()
engine = (SRC / "engine.js").read_text(encoding="utf-8").replace("module.exports", "/*node*/ module.exports")
assert "`" not in csv
html = html.replace("/*DATA*/", csv).replace("/*ENGINE*/", engine)
out = ROOT / "yield_curve_tool.html"
out.write_text(html, encoding="utf-8")
print("wrote", out, len(html) // 1024, "KB")
