#!/usr/bin/env python3
"""Multi-chip scaling of native CROSS on the HEIR campaign's inputs and rings.

For each chip count builds a native Mapping with a fixed global batch spread
evenly over the first N chips (CROSS's own data-parallel placement), then:

  1. correctness: every decrypted output must match the expected logits, and
     the raw executable's output must equal the public execute output;
  2. timing (warm medians), measured like benchmark_data_parallel.py:
       server      one compiled call, ciphertexts already on the chips
       execute     public Mapping.execute (reshape, evaluate, wrap)
       end_to_end  encrypt the batch, execute, decrypt every output
  3. optional XProf traces of server and end_to_end.

Writes one JSON per chip count.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model", required=True)
  parser.add_argument("--cross-root", type=Path, required=True)
  parser.add_argument("--support-dir", type=Path, default=ROOT)
  parser.add_argument("--device", choices=("cpu", "tpu"), required=True)
  parser.add_argument("--chip-counts", default="2,4,8")
  parser.add_argument("--global-batch", type=int, default=8)
  parser.add_argument("--warmups", type=int, default=1)
  parser.add_argument("--repeats", type=int, default=5)
  parser.add_argument("--xprof-dir", type=Path)
  parser.add_argument("--xprof-server-steps", type=int, default=5)
  parser.add_argument("--xprof-end-to-end-steps", type=int, default=2)
  parser.add_argument("--output-dir", type=Path, required=True)
  args = parser.parse_args()
  chip_counts = [int(c) for c in args.chip_counts.split(",")]
  batch = args.global_batch
  if batch < 1 or args.repeats < 1 or args.warmups < 0 or min(chip_counts) < 1:
    parser.error("batch, chip counts and repeats must be positive")
  for chips in chip_counts:
    if batch % chips:
      parser.error(
          f"global batch {batch} does not divide evenly over {chips} chips"
      )
  os.environ["JAX_PLATFORMS"] = args.device
  cross_root = args.cross_root.resolve()
  for path in (
      args.support_dir.resolve(),
      cross_root,
      cross_root / "jaxite_word",
      cross_root / "demos",
  ):
    sys.path.insert(0, str(path))
  import jax  # pylint: disable=g-import-not-at-top
  import numpy as np  # pylint: disable=g-import-not-at-top

  jax.config.update("jax_enable_x64", True)
  import mapping as mapping_module  # pylint: disable=g-import-not-at-top
  import run_heir_model_benchmark as benchmark  # pylint: disable=g-import-not-at-top
  from benchmark_model_adapters import get_adapter  # pylint: disable=g-import-not-at-top
  from benchmark_native_model import read_native_profile, validate_profile  # pylint: disable=g-import-not-at-top
  from benchmark_data_parallel import summary, trace_events  # pylint: disable=g-import-not-at-top
  from encrypted_demos import AlexNetTinyDemo, LeNetDemo  # pylint: disable=g-import-not-at-top
  from alexnet_he import load_trained_alexnet_tiny_weights  # pylint: disable=g-import-not-at-top
  from lenet_he import load_trained_lenet_weights  # pylint: disable=g-import-not-at-top
  from native_alexnet_profiles import get_profile  # pylint: disable=g-import-not-at-top

  if jax.default_backend() != args.device:
    raise RuntimeError("requested backend was not initialized")
  if max(chip_counts) > len(jax.devices()):
    raise ValueError(
        f"need {max(chip_counts)} devices, found {len(jax.devices())}"
    )

  def sync(value):
    if isinstance(value, (list, tuple)):
      for item in value:
        sync(item)
    elif hasattr(value, "block_until_ready"):
      value.block_until_ready()
    elif hasattr(value, "polynomial"):
      value.polynomial.block_until_ready()

  def timed(call):
    start = time.perf_counter()
    value = call()
    sync(value)
    return value, time.perf_counter() - start

  def measure(call):
    for _ in range(args.warmups):
      timed(call)
    return summary([timed(call)[1] for _ in range(args.repeats)], batch)

  config = benchmark.load_model_config(args.model, benchmark.DEFAULT_MANIFEST)
  family, degree = args.model.rsplit("-", 1)
  profile_name = "native-" + degree
  profile = get_profile(profile_name)
  validate_profile(
      read_native_profile(
          cross_root / "demos/native_alexnet_profiles.py", profile_name
      ),
      config["crypto"],
  )
  definitions = {
      "alexnet-tiny": (
          AlexNetTinyDemo,
          load_trained_alexnet_tiny_weights,
          {
              "W1": "conv1.weight",
              "b1": "conv1.bias",
              "W2": "conv2.weight",
              "b2": "conv2.bias",
              "W3": "conv3.weight",
              "b3": "conv3.bias",
              "Wf": "fc.weight",
              "bf": "fc.bias",
          },
      ),
      "lenet": (
          LeNetDemo,
          load_trained_lenet_weights,
          {
              "W1": "conv1.weight",
              "b1": "conv1.bias",
              "W2": "conv2.weight",
              "b2": "conv2.bias",
              "W3": "fc1.weight",
              "b3": "fc1.bias",
              "W4": "fc2.weight",
              "b4": "fc2.bias",
          },
      ),
  }
  demo_type, loader, names = definitions[family]
  input_value, expected = get_adapter(config["adapter"])(
      config["seed"], str(cross_root)
  )
  sample = input_value[0].astype(np.float64)
  samples = [sample] * batch
  weights = loader(str(cross_root / "demos/maple_data"))
  if weights is None:
    raise FileNotFoundError("native trained weights are missing")
  weights = {
      names[name]: value.astype(np.float32).astype(np.float64)
      for name, value in weights.items()
  }
  tolerance = config["correctness"]

  def check(value):
    return benchmark.correctness(
        np.asarray(value).reshape(-1),
        expected,
        tolerance["abs_tol"],
        tolerance["rel_tol"],
        bool(tolerance.get("require_argmax_match", False)),
    )

  args.output_dir.mkdir(parents=True, exist_ok=True)
  failed = False
  for chips in chip_counts:
    devices = tuple(jax.devices()[:chips])
    demo = demo_type(
        runtime_ring_config=profile.ring_config(),
        global_batch=batch,
        devices=devices,
        dnum=profile.dnum,
    )
    demo.load_weights(weights)
    native_reference = np.asarray(demo.cleartext(sample)).reshape(-1)
    if not np.allclose(
        native_reference,
        expected,
        rtol=tolerance["rel_tol"],
        atol=tolerance["abs_tol"],
    ):
      raise ValueError("native cleartext differs from the HEIR reference")
    print(f"phase=materialize model={args.model} chips={chips}", flush=True)
    _, plan_s = timed(demo.build_plan)
    mapping, materialize_s = timed(demo.materialize_mapping)
    if mapping._compiled is None:
      raise RuntimeError(
          "native Mapping has no whole-network compiled executable"
      )
    if mapping.device_count != chips or mapping.global_batch != batch:
      raise RuntimeError(
          f"Mapping uses {mapping.device_count} chips, batch"
          f" {mapping.global_batch}"
      )
    actual = dict(mapping.ctx.parameters)
    actual.update(
        q_towers=list(mapping.ctx.q_towers),
        p_towers=list(mapping.ctx.p_towers),
        r=mapping.ctx.degree_layout[0],
        c=mapping.ctx.degree_layout[1],
        dnum=mapping.ctx.dnum,
        batch=1,
    )
    if float(actual["scaling_factor"]) == float(
        config["crypto"]["scaling_factor"]
    ):
      actual["scaling_factor"] = config["crypto"]["scaling_factor"]
    from types import SimpleNamespace  # pylint: disable=g-import-not-at-top

    benchmark.check_context_parameters(
        SimpleNamespace(parameters=actual), config["crypto"]
    )

    encrypted = mapping.encrypt_input(samples)
    sync(encrypted)
    execute_output = mapping.execute(encrypted)
    sync(execute_output)
    local_input = mapping.value_specs["input"]
    compiled_input = mapping_module._aot_pmap_input(
        encrypted.polynomial.reshape(
            (mapping.device_count,) + local_input.payload_shape
        ),
        mapping.device_count,
    )
    sync(compiled_input)
    server = lambda: mapping._compiled(compiled_input)
    raw_output = server()
    sync(raw_output)
    payload_equal = bool(
        np.array_equal(
            np.asarray(jax.device_get(raw_output)).reshape(
                mapping.output_spec.payload_shape
            ),
            np.asarray(jax.device_get(execute_output.polynomial)),
        )
    )
    checks = [check(value) for value in mapping.decrypt_output(execute_output)]
    correctness = {
        "payload_equal": payload_equal,
        "logits_ok": sum(bool(c["passed"]) for c in checks),
        "max_abs_error": max(c["max_error"] for c in checks),
    }
    passed = payload_equal and correctness["logits_ok"] == batch

    execute = lambda: mapping.execute(encrypted)
    end_to_end = lambda: mapping.decrypt_output(
        mapping.execute(mapping.encrypt_input(samples))
    )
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
        "implementation": "native-cross-v3",
        "model": args.model,
        "chips": chips,
        "global_batch": batch,
        "local_batch": mapping.per_device_batch,
        "devices": (
            [str(d) for d in mapping.devices]
            if hasattr(mapping, "devices")
            else [str(d) for d in devices]
        ),
        "backend": args.device,
        "jax": jax.__version__,
        "cross_revision": os.environ.get("CROSS_REVISION"),
        "input_sha256": hashlib.sha256(input_value.tobytes()).hexdigest(),
        "status": "PASS" if passed else "FAIL",
        "correctness": correctness,
        "build_plan_s": plan_s,
        "materialize_compile_s": materialize_s,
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
    del demo, mapping, encrypted, execute_output, compiled_input, raw_output
    gc.collect()
  return 1 if failed else 0


if __name__ == "__main__":
  raise SystemExit(main())
