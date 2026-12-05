#!/usr/bin/env python3
"""Multi-chip scaling of a prepared HEIR (JaxiteWord) program.

Prepares the model once on one device, then for each chip count evaluates a
fixed global batch of ciphertexts spread evenly over that many chips:

  1. correctness: every multi-chip output payload must be bit-identical to the
     single-device plan's output for the same ciphertext and decrypt to the
     expected logits within the model's tolerances;
  2. timing (warm medians):
       server      one batched call, ciphertexts already on the chips
       execute     public batch API: distribute inputs, evaluate, gather, wrap
       end_to_end  encrypt the batch, execute, decrypt every output
  3. optional XProf traces of server and end_to_end.

Writes one JSON per chip count. Needs the benchmark support files
(run_heir_model_benchmark.py, benchmark_model_adapters.py,
benchmark_models.json) on --support-dir.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent


def parse_args():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model", required=True, help="e.g. lenet-8k")
  parser.add_argument("--compiled-source", type=Path, required=True)
  parser.add_argument("--support-dir", type=Path, default=ROOT)
  parser.add_argument("--manifest", type=Path)
  parser.add_argument("--cross-root", type=Path, required=True)
  parser.add_argument("--device", choices=("cpu", "tpu"), required=True)
  parser.add_argument("--chip-counts", default="2,4,8")
  parser.add_argument(
      "--global-batch",
      type=int,
      default=8,
      help="ciphertexts per call; must divide evenly over every chip count",
  )
  parser.add_argument("--warmups", type=int, default=1)
  parser.add_argument("--repeats", type=int, default=5)
  parser.add_argument("--xprof-dir", type=Path)
  parser.add_argument("--xprof-server-steps", type=int, default=5)
  parser.add_argument("--xprof-end-to-end-steps", type=int, default=2)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument(
      "--sequential-one-chip",
      action="store_true",
      help=(
          "for 1 chip, run the batch as back-to-back calls of the prepared "
          "single-ciphertext plan (what lax.map does on the chip) instead of "
          "compiling one batched program"
      ),
  )
  return parser.parse_args()


class SequentialOneChipPlan:
  """One chip, batch evaluated as back-to-back single-ciphertext plan calls.

  Equivalent to the lax.map data-parallel program on one device, but reuses the
  already compiled single-ciphertext executable instead of compiling an
  8-iteration loop (which needed over 1.3 TB of host memory for LeNet 8K).
  """

  def __init__(self, single):
    self.single = single
    self.devices = (
        single._raw_input(single._input_specs).polynomial.devices().pop(),
    )
    self.device_count = 1
    self.local_batch = None

  def stack_inputs(self, batch_args):
    batch_args = [self.single._validate_inputs(a) for a in batch_args]
    self.local_batch = len(batch_args)
    return batch_args

  def execute_raw_batch(self, batch_args):
    return [self.single._execute_raw_validated(a) for a in batch_args]

  def unstack_outputs(self, raw_outputs):
    return [
        self.single._format_output(self.single.wrap_raw(r)) for r in raw_outputs
    ]

  def execute_batch(self, batch_args):
    return [self.single.execute(a) for a in batch_args]


def summary(samples, batch):
  median = statistics.median(samples)
  return {
      "median_s": median,
      "min_s": min(samples),
      "max_s": max(samples),
      "samples_s": samples,
      "images_per_s": batch / median,
      "ms_per_image": 1000 * median / batch,
  }


def trace_events(path):
  events = 0
  for item in path.rglob("*.trace.json.gz"):
    with gzip.open(item, "rt") as stream:
      events += len(json.load(stream).get("traceEvents", []))
  if not events:
    raise RuntimeError(f"XProf trace has no events: {path}")
  size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
  return {"path": str(path), "events": events, "bytes": size}


def main():
  args = parse_args()
  chip_counts = [int(c) for c in args.chip_counts.split(",")]
  batch = args.global_batch
  if batch < 1 or args.repeats < 1 or args.warmups < 0 or min(chip_counts) < 1:
    raise ValueError("batch, chip counts and repeats must be positive")
  for chips in chip_counts:
    if batch % chips:
      raise ValueError(
          f"global batch {batch} does not divide evenly over {chips} chips"
      )
  os.environ["JAX_PLATFORMS"] = args.device
  sys.path.insert(0, str(args.support_dir.resolve()))
  import run_heir_model_benchmark as benchmark  # pylint: disable=g-import-not-at-top
  from benchmark_model_adapters import get_adapter  # pylint: disable=g-import-not-at-top

  config = benchmark.load_model_config(
      args.model, args.manifest or benchmark.DEFAULT_MANIFEST
  )
  runtime = benchmark.import_runtime(args.cross_root)
  np, jax = __import__("numpy"), runtime["jax"]
  runtime["np"] = np
  if jax.default_backend() != args.device:
    raise RuntimeError(f"requested {args.device}, got {jax.default_backend()}")
  if max(chip_counts) > len(jax.devices()):
    raise ValueError(
        f"need {max(chip_counts)} devices, found {len(jax.devices())}"
    )

  def timed(fn):
    start = time.perf_counter()
    value = fn()
    benchmark.sync_value(value)
    return value, time.perf_counter() - start

  def measure(fn):
    for _ in range(args.warmups):
      timed(fn)
    return summary([timed(fn)[1] for _ in range(args.repeats)], batch)

  start = time.perf_counter()
  module = benchmark.load_generated(
      args.compiled_source.resolve(), config["entry_point"]
  )
  benchmark.patch_generated_module(module, runtime)
  entry = config["entry_point"]
  input_value, expected = get_adapter(config["adapter"])(
      config["seed"], str(args.cross_root)
  )
  ctx, keys, _ = benchmark.prepare_execution(module, config, runtime)
  encrypt_one = lambda: (
      getattr(module, f"{entry}__encrypt__arg0")(
          ctx, {}, input_value, keys["public_key"]
      ),
  )
  preprocessed = getattr(module, f"{entry}__preprocessing")(ctx, {})
  preprocessed = (
      tuple(preprocessed)
      if isinstance(preprocessed, (tuple, list))
      else (preprocessed,)
  )
  encrypted = [encrypt_one() for _ in range(batch)]
  benchmark.sync_value(encrypted)
  setup_s = time.perf_counter() - start
  single, single_prepare_s = timed(
      lambda: getattr(module, f"{entry}__preprocessed__prepare_compiled")(
          ctx, preprocessed, encrypted[0]
      )
  )
  print(
      "prepared"
      f" model={args.model} setup_s={setup_s:.1f} prepare_s={single_prepare_s:.1f}",
      flush=True,
  )
  references = [single.execute_raw(a) for a in encrypted]
  references = [np.asarray(jax.device_get(r[0])) for r in references]
  tolerance = config["correctness"]

  def decode(output):
    output = benchmark.unwrap(output)
    return benchmark.decode(
        module, entry, runtime, ctx, keys, output, float(output._ckks_scale)
    )

  args.output_dir.mkdir(parents=True, exist_ok=True)
  failed = False
  for chips in chip_counts:
    devices = jax.devices()[:chips]
    if args.sequential_one_chip and chips == 1:
      parallel, compile_s = SequentialOneChipPlan(single), 0.0
    else:
      parallel, compile_s = timed(
          lambda: module._DataParallelPlan(single, devices, batch)
      )
    if parallel.device_count != chips:
      raise RuntimeError(
          f"expected {chips} chips, plan uses {parallel.device_count}"
      )
    stacked = parallel.stack_inputs(encrypted)
    outputs = parallel.unstack_outputs(parallel.execute_raw_batch(stacked))
    correctness = {"bitwise_equal": 0, "logits_ok": 0, "max_abs_error": 0.0}
    for reference, output in zip(references, outputs, strict=True):
      payload = np.asarray(jax.device_get(benchmark.unwrap(output).polynomial))
      correctness["bitwise_equal"] += bool(np.array_equal(reference, payload))
      check = benchmark.correctness(
          decode(output),
          expected,
          float(tolerance["abs_tol"]),
          float(tolerance["rel_tol"]),
          bool(tolerance.get("require_argmax_match", False)),
      )
      correctness["logits_ok"] += bool(check["passed"])
      correctness["max_abs_error"] = max(
          correctness["max_abs_error"], check["max_error"]
      )
    passed = correctness["bitwise_equal"] == correctness["logits_ok"] == batch

    server = lambda: parallel.execute_raw_batch(stacked)
    execute = lambda: parallel.execute_batch(encrypted)
    end_to_end = lambda: [
        decode(o)
        for o in parallel.execute_batch([encrypt_one() for _ in range(batch)])
    ]
    timings = {
        "server": measure(server),
        "execute": measure(execute),
        "end_to_end": measure(end_to_end),
    }
    traces = {}
    if args.xprof_dir is not None:
      for name, fn, steps in (
          ("server", server, args.xprof_server_steps),
          ("end-to-end", end_to_end, args.xprof_end_to_end_steps),
      ):
        path = args.xprof_dir.resolve() / f"{args.model}-c{chips}" / name
        path.mkdir(parents=True, exist_ok=True)
        timed(fn)
        options = jax.profiler.ProfileOptions()
        options.python_tracer_level = 0
        with jax.profiler.trace(str(path), profiler_options=options):
          for step in range(steps):
            with jax.profiler.StepTraceAnnotation(name, step_num=step):
              timed(fn)
        traces[name] = dict(trace_events(path), steps=steps)

    report = {
        "implementation": "heir-prepared",
        "model": args.model,
        "chips": chips,
        "within_chip": (
            "sequential-calls"
            if isinstance(parallel, SequentialOneChipPlan)
            else "compiled-data-parallel-plan"
        ),
        "global_batch": batch,
        "local_batch": parallel.local_batch,
        "devices": [str(d) for d in parallel.devices],
        "backend": args.device,
        "jax": jax.__version__,
        "compiled_source": str(args.compiled_source.resolve()),
        "status": "PASS" if passed else "FAIL",
        "correctness": correctness,
        "setup_s": setup_s,
        "single_device_prepare_s": single_prepare_s,
        "multichip_compile_s": compile_s,
        "timings": timings,
        "xprof": traces,
        "warmups": args.warmups,
        "repeats": args.repeats,
    }
    out = args.output_dir / f"{args.model}-c{chips}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"model={args.model} chips={chips} status={report['status']} "
        f"server_ms_per_image={timings['server']['ms_per_image']:.2f} "
        f"end_to_end_ms_per_image={timings['end_to_end']['ms_per_image']:.2f} "
        f"result={out}",
        flush=True,
    )
    failed |= not passed
    del parallel, stacked, outputs
    gc.collect()
  return 1 if failed else 0


if __name__ == "__main__":
  raise SystemExit(main())
