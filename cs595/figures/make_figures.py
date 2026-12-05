#!/usr/bin/env python3
"""Regenerate the CS595 figures from the committed result files in cs595/results/.

Usage:  python3 cs595/figures/make_figures.py      (needs matplotlib; no TPU)

Every number plotted is read from a file under cs595/results/, except fig4, whose values are
transcribed from cs595/analysis/performance_attribution.md (section 2). Those values come from
XProf traces that are not in the repository; see the README's omitted-artifacts table.
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
# Categorical slots 1-3 in fixed order (blue, orange, aqua). Color follows the entity.
C_HEIR, C_NATIVE, C_THIRD = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.grid": True,
    "grid.color": GRID,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})
CONFIGS = [
    "alexnet-tiny-8k",
    "alexnet-tiny-16k",
    "alexnet-tiny-32k",
    "lenet-8k",
    "lenet-16k",
    "lenet-32k",
]


def label(cfg):
  m, r = cfg.rsplit("-", 1)
  return (
      ("AlexNet-Tiny" if m.startswith("alexnet") else "LeNet") + " " + r.upper()
  )


def read_timing(path):
  out = {}
  with open(path) as f:
    for row in csv.DictReader(f):
      if row["stage"] == "timing" and row["raw_median_s"]:
        out[row["model"]] = float(row["raw_median_s"]) * 1e3
  return out


def save(fig, name):
  for ext in ("png", "pdf"):
    fig.savefig(
        os.path.join(HERE, f"{name}.{ext}"),
        metadata={"CreationDate": None} if ext == "pdf" else {"Software": None},
    )
  plt.close(fig)
  print("wrote", name)


def bar_labels(ax, bars, fmt):
  for b in bars:
    ax.annotate(
        fmt(b.get_height()),
        (b.get_x() + b.get_width() / 2, b.get_height()),
        ha="center",
        va="bottom",
        fontsize=7,
        color=INK2,
        xytext=(0, 2),
        textcoords="offset points",
    )


def fig1_progression():
  api = {}
  with open(
      os.path.join(
          RES, "historical", "public_api_rotation_init_ab_v2_comparison.csv"
      )
  ) as f:
    for row in csv.DictReader(f):
      if row["variant"] == "baseline" and row["stage"] == "clean":
        api[row["model"]] = float(row["warm_median_ms"])
  heir = read_timing(
      os.path.join(RES, "historical", "heir_prepared_20261013_summary.csv")
  )
  cfgs = [c for c in CONFIGS if c in api]
  x = range(len(cfgs))
  w = 0.38
  fig, ax = plt.subplots(figsize=(6.2, 3.2))
  b1 = ax.bar(
      [i - w / 2 - 0.01 for i in x],
      [api[c] for c in cfgs],
      w,
      color=C_NATIVE,
      label="Public CROSS API path (Sep 2026, warm)",
  )
  b2 = ax.bar(
      [i + w / 2 + 0.01 for i in x],
      [heir[c] for c in cfgs],
      w,
      color=C_HEIR,
      label="HEIR compiled region, raw arrays (Oct 13)",
  )
  ax.set_yscale("log")
  bar_labels(ax, b1, lambda v: f"{v / 1e3:.2f} s")
  bar_labels(ax, b2, lambda v: f"{v:.2f} ms")
  ax.set_xticks(list(x), [label(c) for c in cfgs])
  ax.set_ylabel("Latency per inference, ms (log)")
  ax.set_title("Single inference on one TPU v6e chip", loc="left")
  ax.legend(loc="upper left", ncols=1, fontsize=8)
  ax.set_ylim(5, 1e5)
  save(fig, "fig1_progression")


def fig2_single_chip():
  heir = read_timing(
      os.path.join(RES, "historical", "heir_prepared_20261013_summary.csv")
  )
  nat = read_timing(
      os.path.join(RES, "historical", "native_cross_20261013_summary.csv")
  )
  cfgs = [c for c in CONFIGS if c in heir and c in nat]
  x = range(len(cfgs))
  w = 0.38
  fig, ax = plt.subplots(figsize=(6.2, 3.2))
  b1 = ax.bar(
      [i - w / 2 - 0.01 for i in x],
      [heir[c] for c in cfgs],
      w,
      color=C_HEIR,
      label="HEIR (compiled region)",
  )
  ax.bar(
      [i + w / 2 + 0.01 for i in x],
      [nat[c] for c in cfgs],
      w,
      color=C_NATIVE,
      label="Native CROSS",
  )
  for i, c in enumerate(cfgs):
    ax.annotate(
        f"{nat[c] / heir[c]:.2f}x",
        (i, max(heir[c], nat[c])),
        ha="center",
        va="bottom",
        fontsize=7,
        color=INK2,
        xytext=(0, 3),
        textcoords="offset points",
    )
  ax.set_xticks(list(x), [label(c) for c in cfgs], rotation=20, ha="right")
  ax.set_ylabel("Raw median latency, ms")
  ax.set_title(
      "Single chip, one image (Oct 13); label = native / HEIR", loc="left"
  )
  ax.legend(loc="upper left")
  del b1
  save(fig, "fig2_single_chip_vs_native")


# Legend text for the JSON series keys: across chips every series is pmap-style
# data parallel; the HEIR series differ in whether vmap is used within a chip.
LEGEND = {
    "HEIR vmap": "HEIR (vmap within each chip)",
    "HEIR lax.map": "HEIR (no vmap)",
    "Native": "Native CROSS",
}


def fig3_scaling():
  d = json.load(
      open(
          os.path.join(
              RES, "multichip", "scaling_summary_server_ms_per_image.json"
          )
      )
  )
  strategies = [
      ("HEIR vmap", C_HEIR),
      ("HEIR lax.map", C_THIRD),
      ("Native", C_NATIVE),
  ]
  fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.6), sharex=True, sharey=True)
  for ax, cfg in zip(axes.flat, CONFIGS):
    ax.plot([1, 8], [1, 8], ls="--", lw=1, color=INK2, label="Ideal (linear)")
    for name, col in strategies:
      series = d.get(name, {}).get(cfg)
      if not series:
        continue
      if series.get("1") is None:  # Native 32K: no 1-chip run (see README)
        ax.text(
            0.97,
            0.04,
            f"{name}: no 1-chip baseline",
            transform=ax.transAxes,
            ha="right",
            fontsize=6.5,
            color=INK2,
        )
        continue
      n = sorted(int(k) for k in series if series[k] is not None)
      s = [series["1"] / series[str(k)] for k in n]
      ax.plot(
          n, s, marker="o", ms=4, lw=2, color=col, label=LEGEND.get(name, name)
      )
      ax.annotate(
          f"{s[-1]:.2f}",
          (n[-1], s[-1]),
          fontsize=7,
          color=INK2,
          xytext=(3, 0),
          textcoords="offset points",
          va="center",
      )
    ax.set_title(label(cfg), fontsize=8.5, loc="left")
    ax.set_xticks([1, 2, 4, 8])
  for ax in axes[1]:
    ax.set_xlabel("TPU v6e chips")
  for ax in axes[:, 0]:
    ax.set_ylabel("Speedup vs 1 chip")
  h, lab = axes[0, 0].get_legend_handles_labels()
  fig.legend(h, lab, loc="upper center", ncols=4, bbox_to_anchor=(0.5, 1.03))
  fig.suptitle(
      "Strong scaling, global batch 8 (server time per image, Nov 24)",
      y=1.08,
      x=0.02,
      ha="left",
      fontsize=10,
  )
  save(fig, "fig3_strong_scaling")


def fig4_attribution():
  # performance_attribution.md section 2 (Nov 24 XProf traces, 1 image per chip).
  cfgs = ["AlexNet 8K", "AlexNet 16K", "AlexNet 32K", "LeNet 8K", "LeNet 16K"]
  dev = {
      "HEIR": [19.5, 37.0, 82.3, 40.2, 88.7],
      "Native": [45.6, 88.0, 255.7, 58.6, 110.0],
  }
  hbm = {
      "HEIR": [1.90, 4.62, 14.3, 4.45, 13.5],
      "Native": [4.72, 11.73, 38.0, 6.13, 16.0],
  }
  x = range(len(cfgs))
  w = 0.38
  fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
  for ax, data, yl, title in [
      (axes[0], dev, "Device ms / image", "Device time"),
      (axes[1], hbm, "XProf HBM GB / image", "Estimated HBM traffic"),
  ]:
    ax.bar(
        [i - w / 2 - 0.01 for i in x],
        data["HEIR"],
        w,
        color=C_HEIR,
        label="HEIR",
    )
    ax.bar(
        [i + w / 2 + 0.01 for i in x],
        data["Native"],
        w,
        color=C_NATIVE,
        label="Native CROSS",
    )
    ax.set_xticks(list(x), cfgs, rotation=20, ha="right")
    ax.set_ylabel(yl)
    ax.set_title(title, loc="left")
  axes[0].legend(loc="upper left")
  fig.suptitle(
      "Per-chip work at 1 image per chip (8 chips, Nov 24 traces)",
      x=0.02,
      ha="left",
      y=1.03,
      fontsize=10,
  )
  save(fig, "fig4_device_and_hbm_attribution")


def fig5_wide_mac():
  rows = list(
      csv.DictReader(
          open(os.path.join(RES, "wide_mac", "wide_mac_24configs.csv"))
      )
  )
  rows = [r for r in rows if r["chips"] == "1" or r["images_per_chip"] == "1"]
  sel = {}
  for r in rows:
    key = (r["model"], r["ring"], int(r["images_per_chip"]))
    sel.setdefault(key, r)
  cfgs = sorted(
      {(m, g) for m, g, _ in sel}, key=lambda t: (t[0], int(t[1][:-1]))
  )
  cfgs = [c for c in cfgs if (c[0], c[1], 1) in sel and (c[0], c[1], 8) in sel]
  x = range(len(cfgs))
  w = 0.38
  fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
  for ax, col, yl, title in [
      (
          axes[0],
          "wide_ms_per_image",
          "Wide-MAC ms / image",
          "Wide-MAC kernel time",
      ),
      (
          axes[1],
          "wide_in_hbm_pct",
          "% of MAC input bytes in HBM",
          "MAC operand placement",
      ),
  ]:
    a = [float(sel[(m, g, 1)][col]) for m, g in cfgs]
    b = [float(sel[(m, g, 8)][col]) for m, g in cfgs]
    ax.bar(
        [i - w / 2 - 0.01 for i in x],
        a,
        w,
        color=C_HEIR,
        label="1 image / chip",
    )
    ax.bar(
        [i + w / 2 + 0.01 for i in x],
        b,
        w,
        color=C_THIRD,
        label="8 images / chip",
    )
    ax.set_xticks(
        list(x),
        [
            ("AlexNet " if m.startswith("alex") else "LeNet ") + g.upper()
            for m, g in cfgs
        ],
        rotation=20,
        ha="right",
    )
    ax.set_ylabel(yl)
    ax.set_title(title, loc="left")
  axes[0].legend(loc="upper left")
  fig.suptitle(
      "HEIR vmap: local batch vs wide-MAC cost and placement (Nov 24 traces)",
      x=0.02,
      ha="left",
      y=1.03,
      fontsize=10,
  )
  save(fig, "fig5_local_batch_wide_mac")


if __name__ == "__main__":
  fig1_progression()
  fig2_single_chip()
  fig3_scaling()
  fig4_attribution()
  fig5_wide_mac()
