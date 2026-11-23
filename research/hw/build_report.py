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
src = src.replace("<!--SCEN-->", body("Area breakdown") + "\n\n#### Corner sensitivity (8B, 2.5 b ECSQ, 150 tok/s, LPDDR int8 8K, N6)\n\n"
                  + body("Corner sensitivity"))
(H / "REPORT.md").write_text(src)
print("ok", len(src))
