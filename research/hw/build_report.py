"""Splice generated tables (tables.md) into REPORT_src.md -> REPORT.md."""
import re
from pathlib import Path
H = Path(__file__).resolve().parent
t = (H / "tables.md").read_text()
secs = re.split(r"(?m)^## ", t)
get = {s.split("\n", 1)[0].strip(): "## " + s for s in secs if s.strip()}


def body(title):
    s = next(v for k, v in get.items() if k.startswith(title))
    return s.split("\n", 1)[1].strip()


src = (H / "REPORT_src.md").read_text()
src = src.replace("<!--LANES-->", body("Lane synthesis"))
src = src.replace("<!--ROM-->", body("ROM cell model"))
src = src.replace("<!--TAALAS-->", body("Taalas HC1"))
src = src.replace("<!--SCEN-->", body("Matched-quality scenarios") + "\n\n#### ROM cell and corner sensitivity (3/6-mix-matched ECSQ 2.78 bpw)\n\n"
                  + body("ROM cell and corner sensitivity"))
src = src.replace("<!--VOLUME-->", body("Unit cost vs volume"))
src = src.replace("<!--HC1CMP-->", body("Comparison with HC1"))
assert "<!--" not in src
(H / "REPORT.md").write_text(src)
print("ok", len(src))
