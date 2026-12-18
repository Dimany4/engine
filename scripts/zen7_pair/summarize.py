"""Report arithmetic means, retaining both sides of the scheduling tradeoff."""
import json
from pathlib import Path
from statistics import mean
import sys

root = Path(sys.argv[1])
a, b = (json.loads((root / (key + ".json")).read_text()) for key in ("fixed", "priority"))
if not a or len(a) != len(b):
    raise SystemExit("need equal, nonempty trial sets")
for x, y in zip(a, b):
    for key in ("mixed", "solo", "long"):
        if x[key]["prompt"] != y[key]["prompt"]:
            raise SystemExit("prompt sizes differ")
print(f"{len(a)} trials per mode                      fixed    priority")
for label, key, field in [
    ("solo decode tok/s", "solo", "decode_tps"),
    ("mixed decode tok/s", "mixed", "decode_tps"),
    ("mixed first visible s", "mixed", "visible_s"),
    ("mixed total s", "mixed", "total_s"),
    ("mixed max stream gap s", None, "gap_s"),
    ("long first chunk s", "long", "first_s"),
    ("long total s", "long", "total_s"),
]:
    values = [mean((r[key] if key else r)[field] for r in rows) for rows in (a, b)]
    print(f"{label:32s} {values[0]:9.2f} {values[1]:10.2f}")
