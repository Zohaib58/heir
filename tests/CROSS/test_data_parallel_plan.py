"""Check the emitted data-parallel plan against single-device execution.

Runs on CPU with eight simulated devices; needs only JAX and NumPy.
"""

import ast
import copy
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

os.environ["XLA_FLAGS"] = (
    os.environ.get("XLA_FLAGS", "")
    + " --xla_force_host_platform_device_count=8"
)
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # pylint: disable=g-import-not-at-top
import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
import numpy as np  # pylint: disable=g-import-not-at-top

SHAPE = (1, 2, 2, 4, 3)  # batch, elements, rows, columns, limbs


class Ciphertext:

  def __init__(self, payload):
    self.polynomial = payload
    self._ckks_scale = 100.0
    self._ckks_nsd = 1

  def _clone_with_payload(self, payload, **metadata):
    result = copy.copy(self)
    result.polynomial = payload
    result.__dict__.update(metadata)
    return result


def raw_region(payload, static_args):
  """Stands in for a compiled region: limb-wise ops plus a rotation."""
  key, offset = static_args
  rotated = jnp.roll(payload, 1, axis=3)
  return ((payload * key + rotated + offset) % jnp.uint32(65521),)


class DataParallelPlanTest(unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    header = (
        Path(__file__).resolve().parents[2]
        / "lib/Target/JaxiteWord/JaxiteWordTemplates.h"
    ).read_text()
    prelude = header.split('R"python(', 1)[1].split(')python"', 1)[0]
    tree = ast.parse(prelude)
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    ]
    cls.helpers = {"jax": jax, "jnp": jnp, "np": np}
    exec(compile(tree, __file__, "exec"), cls.helpers)  # pylint: disable=exec-used
    if len(jax.devices()) < 8:
      raise unittest.SkipTest("needs eight (simulated) devices")

  def make_plan(self, output_kind="singleton_list"):
    rng = np.random.default_rng(0)
    static_args = (
        jnp.asarray(rng.integers(1, 1000, SHAPE[1:], dtype=np.uint32)),
        jnp.asarray(rng.integers(0, 1000, SHAPE[-1:], dtype=np.uint32)),
    )
    compiled = (
        jax.jit(raw_region)
        .lower(jax.ShapeDtypeStruct(SHAPE, jnp.uint32), static_args)
        .compile()
    )
    template = Ciphertext(jnp.zeros(SHAPE, jnp.uint32))
    template._ckks_scale = 25.0
    spec = Ciphertext(jnp.zeros(SHAPE, jnp.uint32))
    plan = self.helpers["_CompiledExecutionPlan"].__new__(
        self.helpers["_CompiledExecutionPlan"]
    )
    plan.regions = ((compiled, static_args, (template,)),)
    plan._raw_input_path = (0,)
    plan._raw_output_kind = output_kind
    plan._raw_functions = (raw_region,)
    plan._input_specs = (spec,)
    plan._validate_inputs = tuple
    return plan

  def inputs(self, count):
    rng = np.random.default_rng(1)
    return [
        (
            Ciphertext(
                jnp.asarray(rng.integers(0, 65521, SHAPE, dtype=np.uint32))
            ),
        )
        for _ in range(count)
    ]

  def check(self, devices, global_batch, count, expected_devices):
    plan = self.make_plan()
    parallel = self.helpers["_DataParallelPlan"](plan, devices, global_batch)
    self.assertEqual(parallel.device_count, expected_devices)
    self.assertEqual(parallel.local_batch, global_batch // expected_devices)
    batch = self.inputs(count)
    outputs = parallel.execute_batch(batch)
    self.assertEqual(len(outputs), count)
    home = jax.devices()[0]
    for args, output in zip(batch, outputs):
      expected = plan.execute(args)
      self.assertIsInstance(output, list)
      self.assertEqual(output[0].polynomial.shape, SHAPE)
      self.assertEqual(output[0]._ckks_scale, 25.0)
      self.assertEqual(output[0].polynomial.devices(), {home})
      np.testing.assert_array_equal(
          output[0].polynomial, expected[0].polynomial
      )
    return parallel

  def test_device_prefix_rule_matches_cross(self):
    prefix = self.helpers["_compiled_device_prefix"]
    devices = tuple(range(8))
    for batch, count in (
        (1, 1),
        (2, 2),
        (3, 3),
        (5, 5),
        (6, 6),
        (7, 7),
        (8, 8),
        (9, 3),
        (10, 5),
        (12, 6),
        (13, 1),
        (16, 8),
        (64, 8),
    ):
      self.assertEqual(prefix(batch, devices), devices[:count], batch)
    self.assertEqual(prefix(6, devices[:4]), devices[:3])

  def test_one_ciphertext_per_device(self):
    self.check(jax.devices()[:8], 8, 8, 8)

  def test_several_ciphertexts_per_device(self):
    self.check(jax.devices()[:8], 24, 24, 8)

  def test_uses_only_devices_that_divide_the_batch(self):
    parallel = self.check(jax.devices()[:8], 6, 6, 6)
    stacked = parallel.stack_inputs(self.inputs(6))
    self.assertEqual(stacked.shape, (6,) + SHAPE[1:])
    self.assertEqual(stacked.sharding.device_set, set(jax.devices()[:6]))

  def test_final_partial_call_is_not_padded(self):
    parallel = self.check(jax.devices()[:8], 8, 21, 8)
    # 21 = 8 + 8 + 5: the last call runs 5 ciphertexts on 5 devices.
    self.assertEqual(sorted(parallel._placements), [5, 8])
    self.assertEqual(len(parallel._placements[5][0]), 5)

  def test_prime_batch_runs_on_one_device(self):
    self.check(jax.devices()[:8], 13, 13, 1)

  def test_default_batch_is_device_count(self):
    parallel = self.helpers["_DataParallelPlan"](
        self.make_plan(), jax.devices()[:4]
    )
    self.assertEqual((parallel.global_batch, parallel.device_count), (4, 4))

  def test_payload_is_sharded_across_devices(self):
    parallel = self.helpers["_DataParallelPlan"](
        self.make_plan(), jax.devices()[:8], 16
    )
    stacked = parallel.stack_inputs(self.inputs(16))
    self.assertEqual(len(stacked.sharding.device_set), 8)
    outputs = parallel.execute_raw_batch(stacked)
    self.assertEqual(len(outputs[0].sharding.device_set), 8)

  def test_scalar_output_kind(self):
    plan = self.make_plan("scalar")
    parallel = self.helpers["_DataParallelPlan"](plan, jax.devices()[:2])
    (output,) = parallel.execute_batch(self.inputs(1))
    self.assertIsInstance(output, Ciphertext)

  def test_rejects_invalid_configuration(self):
    plan = self.make_plan()
    parallel_plan = self.helpers["_DataParallelPlan"]
    for devices, batch in (
        ((), 1),
        (jax.devices()[:1] * 2, 1),
        (jax.devices()[:2], 0),
        (jax.devices()[:2], 1.5),
    ):
      with self.assertRaises(ValueError):
        parallel_plan(plan, devices, batch)
    plan._raw_functions = ()
    with self.assertRaisesRegex(ValueError, "directly dispatched"):
      parallel_plan(plan, jax.devices()[:2])


if __name__ == "__main__":
  unittest.main()
