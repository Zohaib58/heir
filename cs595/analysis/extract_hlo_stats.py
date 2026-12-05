#!/usr/bin/env python3
"""Per-HLO-op stats for one XProf trace, via XProf's own hlo_stats tool.

Usage: extract_hlo_stats.py <trace-dir> <out.csv.gz>
Writes one row per (program, HLO op) with time, occurrences, FLOP rate, bandwidth,
operational intensity, bound-by, framework op name and source line. Removes the
op_stats cache XProf writes next to the trace (~300 MB each).
"""
import csv, gzip, json, re, sys
from pathlib import Path
from xprof.convert import raw_to_tool_data as r

trace_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
xplanes = sorted(str(p) for p in trace_dir.rglob("*.xplane.pb"))
try:
  data, _ = r.xspace_to_tool_data(
      xplanes, "hlo_stats", {"use_saved_result": False}
  )
finally:
  for cache in trace_dir.rglob("ALL_HOSTS.op_stats*"):
    cache.unlink()
table = json.loads(data.decode() if isinstance(data, bytes) else data)
cols = [c.get("label") or c.get("id") for c in table["cols"]]
keep = [
    "Program id",
    "HLO op category",
    "HLO op name",
    "Framework op name",
    "#Occurrences",
    "Total time (us)",
    "Total self time (us)",
    "Avg. self time (us)",
    "%time stalled by DMA",
    "Model GFLOP/s",
    "Measured memory BW (GiB/s)",
    "HBM BW (GiB/s)",
    "Operational intensity (FLOPS/Byte)",
    "Bound by",
    "Source Info",
]
idx = {c: cols.index(c) for c in keep}
text_i = cols.index("HLO op text")


def summarize_text(t):
  """Output shape + operand count + kind, instead of the multi-KB HLO text."""
  m = re.match(r"\s*%\S+ = (.*?) (\w[\w-]*)\((.*)\)(.*)$", t or "", re.S)
  if not m:
    return (t or "")[:200], 0, ""
  shape = re.sub(r"\{[^}]*\}", "", m.group(1))[:160]
  operands = len(re.findall(r"%[\w.\-]+", m.group(3)))
  kind = re.search(r"kind=(\w+)", m.group(4) or "")
  return shape, operands, (kind.group(1) if kind else m.group(2))


with gzip.open(out, "wt", newline="") as f:
  w = csv.writer(f)
  w.writerow(keep + ["output_shape", "n_operands", "kind"])
  for row in table["rows"]:
    v = [c.get("v") for c in row["c"]]
    src = re.sub(r"<[^>]+>", "", str(v[idx["Source Info"]] or ""))
    vals = [v[idx[c]] if c != "Source Info" else src for c in keep]
    w.writerow(vals + list(summarize_text(v[text_i])))
print(f"{out.name}: {len(table['rows'])} ops")
