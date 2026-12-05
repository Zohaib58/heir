#!/usr/bin/env python3
"""Whole-run XProf trace of one prepared HEIR program on one chip (batch 1).

One profiler capture spans the entire execution, with each phase annotated:
context generation, key generation, crypto-context configuration,
preprocessing, encryption, compiled-plan preparation (tracing and XLA
compilation), a warm-up, repeated server executions, repeated end-to-end
inferences (encrypt, execute, decrypt), and the final correctness check.

Phase durations are recorded too, but they are measured under the profiler
and are not clean timings. Needs the benchmark support files
(run_heir_model_benchmark.py, benchmark_model_adapters.py,
benchmark_models.json) on --support-dir.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import sys
import time


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model", required=True, help="e.g. lenet-8k")
  parser.add_argument("--compiled-source", type=Path, required=True)
  parser.add_argument("--support-dir", type=Path, required=True)
  parser.add_argument("--cross-root", type=Path, required=True)
  parser.add_argument("--device", choices=("cpu", "tpu"), default="tpu")
  parser.add_argument("--server-steps", type=int, default=5)
  parser.add_argument("--end-to-end-steps", type=int, default=5)
  parser.add_argument("--xprof-dir", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  os.environ["JAX_PLATFORMS"] = args.device
  sys.path.insert(0, str(args.support_dir.resolve()))
  import run_heir_model_benchmark as benchmark  # pylint: disable=g-import-not-at-top
  from benchmark_model_adapters import get_adapter  # pylint: disable=g-import-not-at-top

  config = benchmark.load_model_config(args.model, benchmark.DEFAULT_MANIFEST)
  runtime = benchmark.import_runtime(args.cross_root)
  np, jax = __import__("numpy"), runtime["jax"]
  runtime["np"] = np
  if jax.default_backend() != args.device:
    raise RuntimeError(f"requested {args.device}, got {jax.default_backend()}")
  entry = config["entry_point"]
  module = benchmark.load_generated(args.compiled_source.resolve(), entry)
  benchmark.patch_generated_module(module, runtime)
  input_value, expected = get_adapter(config["adapter"])(
      config["seed"], str(args.cross_root)
  )
  tolerance = config["correctness"]
  phases = {}

  def phase(name, fn, step=None):
    start = time.perf_counter()
    if step is None:
      with jax.profiler.TraceAnnotation(name):
        value = fn()
        benchmark.sync_value(value)
    else:
      with jax.profiler.StepTraceAnnotation(name, step_num=step):
        value = fn()
        benchmark.sync_value(value)
    phases.setdefault(name, []).append(time.perf_counter() - start)
    print(f"phase={name} step={step} s={phases[name][-1]:.3f}", flush=True)
    return value

  def decode(output):
    output = benchmark.unwrap(output)
    return benchmark.decode(
        module, entry, runtime, ctx, keys, output, float(output._ckks_scale)
    )

  trace_dir = args.xprof_dir.resolve() / args.model
  trace_dir.mkdir(parents=True, exist_ok=True)
  options = jax.profiler.ProfileOptions()
  options.python_tracer_level = 0
  with jax.profiler.trace(str(trace_dir), profiler_options=options):
    ctx = phase(
        "generate_context", getattr(module, f"{entry}__generate_crypto_context")
    )
    params = ctx.parameters
    keys = phase(
        "keygen_pke",
        lambda: runtime["key_gen"].gen_pke_pair(
            params["q_towers"], params["p_towers"], ctx.degree
        ),
    )
    evaluation_key = phase(
        "keygen_eval",
        lambda: benchmark.make_eval_key(
            runtime["key_gen"].gen_evaluation_key(
                keys["secret_key"],
                q=params["q_towers"],
                P=params["p_towers"],
                noise_std=float(params.get("sigma", 3.190000057220459)),
                noise_scale=1,
                dnum=int(params["dnum"]),
            ),
            runtime["jnp"],
        ),
    )
    phase(
        "configure_crypto_context",
        lambda: getattr(module, f"{entry}__configure_crypto_context")(
            ctx, keys["public_key"], keys["secret_key"], evaluation_key
        ),
    )
    benchmark.patch_level_accessors(ctx)
    preprocessed = phase(
        "preprocessing",
        lambda: getattr(module, f"{entry}__preprocessing")(ctx, {}),
    )
    preprocessed = (
        tuple(preprocessed)
        if isinstance(preprocessed, (tuple, list))
        else (preprocessed,)
    )
    encrypt = lambda: (
        getattr(module, f"{entry}__encrypt__arg0")(
            ctx, {}, input_value, keys["public_key"]
        ),
    )
    encrypted = phase("encrypt", encrypt)
    plan = phase(
        "prepare_compiled",
        lambda: getattr(module, f"{entry}__preprocessed__prepare_compiled")(
            ctx, preprocessed, encrypted
        ),
    )
    phase("warmup", lambda: plan.execute_raw(encrypted))
    for step in range(args.server_steps):
      raw = phase("server", lambda: plan.execute_raw(encrypted), step)
    for step in range(args.end_to_end_steps):
      phase("end_to_end", lambda: decode(plan.execute(encrypt())), step)
    decoded = phase("decrypt_check", lambda: decode(plan.wrap_raw(raw)))

  check = benchmark.correctness(
      np.asarray(decoded),
      expected,
      float(tolerance["abs_tol"]),
      float(tolerance["rel_tol"]),
      bool(tolerance.get("require_argmax_match", False)),
  )
  files = sorted(trace_dir.rglob("*"))
  events = 0
  for item in files:
    if item.name.endswith(".trace.json.gz"):
      with gzip.open(item, "rt") as stream:
        events += len(json.load(stream).get("traceEvents", []))
  report = {
      "implementation": "heir-prepared",
      "model": args.model,
      "chips": 1,
      "batch": 1,
      "compiled_source": str(args.compiled_source.resolve()),
      "jax": jax.__version__,
      "devices": [str(d) for d in jax.devices()],
      "status": "PASS" if check["passed"] else "FAIL",
      "correctness": check,
      "phases_s_under_profiler": phases,
      "xprof": {
          "path": str(trace_dir),
          "chrome_trace_events": events,
          "bytes": sum(f.stat().st_size for f in files if f.is_file()),
          "files": [
              str(f.relative_to(trace_dir)) for f in files if f.is_file()
          ],
      },
  }
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=2) + "\n")
  print(
      f"model={args.model} status={report['status']} trace={trace_dir} "
      f"events={events} result={args.output}",
      flush=True,
  )
  return 0 if check["passed"] else 1


if __name__ == "__main__":
  raise SystemExit(main())
