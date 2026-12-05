#ifndef LIB_TARGET_JAXITEWORD_JAXITEWORDTEMPLATES_H_
#define LIB_TARGET_JAXITEWORD_JAXITEWORDTEMPLATES_H_

#include <string_view>

namespace mlir {
namespace heir {
namespace jaxiteword {

constexpr std::string_view kModulePrelude = R"python(
import jax
import jax.numpy as jnp
import key_gen
import finite_field
import math
from types import SimpleNamespace
import numpy as np
from polynomial import Polynomial
import ckks_ctx as ckks

def _rescale_divisor(ctx, level):
  if level <= 0:
    raise ValueError(f"cannot rescale below logical level {level}")
  source_moduli = tuple(ctx._param_cache.q_moduli_at_level(level))
  destination_moduli = tuple(ctx._param_cache.q_moduli_at_level(level - 1))
  if source_moduli[:len(destination_moduli)] != destination_moduli:
    raise ValueError("CROSS Q modulus levels are not nested prefixes")
  dropped_moduli = source_moduli[len(destination_moduli):]
  if not dropped_moduli:
    raise ValueError(f"rescale at logical level {level} drops no Q moduli")
  result = 1
  for qi in dropped_moduli:
    result *= int(qi)
  return result

_compiled_region_cache = {}
# Traceable raw function of each compiled region, keyed like the cache. A
# data-parallel plan recompiles it for a device mesh.
_compiled_region_functions = {}
_compiled_prepare_only = False

class _CompiledPlanPrepared(Exception):
  pass

class _CompiledExecutionPlan:
  """Prepared entry execution specialized to validated ciphertext metadata."""

  def __init__(self, ctx, execute, regions, input_specs, input_levels,
               raw_input_path=None, raw_output_kind=None, raw_functions=None):
    self._context = ctx
    self._context_id = id(ctx)
    self._execute = execute
    self.regions = tuple(regions)
    self._input_levels = tuple(input_levels)
    self._parameter_cache = ctx._param_cache
    self._input_specs = tuple(input_specs)
    self._input_metadata = self._fingerprint_inputs(self._input_specs)
    self._raw_input_path = raw_input_path
    self._raw_output_kind = raw_output_kind
    self._raw_functions = tuple(raw_functions or ())

  def _fingerprint_inputs(self, encrypted_args):
    if len(encrypted_args) != len(self._input_levels):
      raise ValueError("compiled plan input count mismatch; prepare a new plan")
    def fingerprint(value, level):
      if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(fingerprint(item, level) for item in value))
      return _compiled_ciphertext_fingerprint(
          self._context, value, level, num_elements=2)
    return tuple(fingerprint(value, level) for value, level in
                 zip(encrypted_args, self._input_levels, strict=True))

  def _validate_inputs(self, encrypted_args):
    encrypted_args = tuple(encrypted_args)
    if (id(self._context) != self._context_id or
        self._context._param_cache is not self._parameter_cache):
      raise ValueError("compiled plan context changed; prepare a new plan")
    if self._fingerprint_inputs(encrypted_args) != self._input_metadata:
      raise ValueError("compiled input metadata changed; prepare a new plan")
    return encrypted_args

  def execute(self, encrypted_args):
    encrypted_args = self._validate_inputs(encrypted_args)
    if self._raw_input_path is None:
      return self._execute(encrypted_args)
    return self._format_output(
        self.wrap_raw(self._execute_raw_validated(encrypted_args)))

  def execute_reference(self, encrypted_args):
    """Run generated orchestration for controlled correctness comparisons."""
    return self._execute(self._validate_inputs(encrypted_args))

  def execute_raw(self, encrypted_args):
    encrypted_args = self._validate_inputs(encrypted_args)
    return self._execute_raw_validated(encrypted_args)

  def _raw_input(self, encrypted_args):
    ciphertext = encrypted_args
    for index in self._raw_input_path:
      ciphertext = ciphertext[index]
    return ciphertext

  def _format_output(self, wrapped_outputs):
    output, = wrapped_outputs
    return [output] if self._raw_output_kind == "singleton_list" else output

  def _execute_raw_validated(self, encrypted_args):
    if len(self.regions) != 1:
      raise ValueError("raw dispatch requires exactly one compiled region")
    compiled, static_args, _ = self.regions[0]
    if self._raw_input_path is not None:
      return compiled(self._raw_input(encrypted_args).polynomial, static_args)
    payloads = []
    def collect(value):
      if hasattr(value, "polynomial"):
        payloads.append(value.polynomial)
      elif isinstance(value, (tuple, list)):
        for item in value:
          collect(item)
    collect(tuple(encrypted_args))
    return compiled(*payloads, static_args)

  def wrap_raw(self, raw_outputs):
    if len(self.regions) != 1:
      raise ValueError("raw wrapping requires exactly one compiled region")
    _, _, templates = self.regions[0]
    if not isinstance(raw_outputs, tuple):
      raw_outputs = (raw_outputs,)
    return tuple(
        template._clone_with_payload(payload)
        for template, payload in zip(templates, raw_outputs, strict=True))

def _compiled_shard_map():
  try:
    from jax import shard_map
  except ImportError:
    from jax.experimental.shard_map import shard_map
  import inspect
  parameters = inspect.signature(shard_map).parameters
  # The per-device program has no collectives, so replication checking adds
  # nothing and can reject CROSS primitives that lack replication rules.
  options = {name: False for name in ("check_vma", "check_rep")
             if name in parameters}
  return shard_map, options

def _compiled_device_prefix(batch, devices):
  """Widest prefix of devices whose size divides batch (CROSS's placement rule).

  Every device then holds the same number of ciphertexts, and a batch with no
  wider equal split, such as a prime one, runs on the first device.
  """
  for count in range(min(batch, len(devices)), 1, -1):
    if batch % count == 0:
      return devices[:count]
  return devices[:1]

class _DataParallelPlan:
  """Evaluates a prepared plan on several devices, global_batch inputs per call.

  A batch of B ciphertexts runs on the widest prefix of the available devices
  whose size D divides B, so each device evaluates B / D ciphertexts; nothing
  is padded. Every participating device holds a replica of the plan's keys and
  plaintexts and runs the same per-ciphertext program, so devices do not
  communicate. Outputs are gathered on the device of the prepared input.
  """

  def __init__(self, plan, devices=None, global_batch=None):
    if (plan._raw_input_path is None or len(plan.regions) != 1 or
        len(plan._raw_functions) != 1):
      raise ValueError(
          "data-parallel execution requires one directly dispatched compiled region")
    devices = tuple(jax.local_devices() if devices is None else devices)
    if not devices:
      raise ValueError("data-parallel execution requires at least one device")
    if len(set(devices)) != len(devices):
      raise ValueError("data-parallel devices must be distinct")
    if global_batch is None:
      global_batch = len(devices)
    self.plan = plan
    self.available_devices = devices
    self.global_batch = self._check_batch(global_batch)
    spec = plan._raw_input(plan._input_specs).polynomial
    if spec.shape[0] != 1:
      raise ValueError("data-parallel execution requires batch-1 ciphertexts")
    self._spec = spec
    self._home_device = _compiled_array_device(spec)
    self._replicas = {}
    self._placements = {}
    self._placement(self.global_batch)

  @staticmethod
  def _check_batch(batch):
    if isinstance(batch, bool) or int(batch) != batch or batch < 1:
      raise ValueError("batch size must be a positive integer")
    return int(batch)

  @property
  def devices(self):
    """Devices a call with global_batch inputs runs on."""
    return self._placement(self.global_batch)[0]

  @property
  def device_count(self):
    return len(self.devices)

  @property
  def local_batch(self):
    return self.global_batch // self.device_count

  def _placement(self, batch):
    """Compiles (once) the program for batch inputs on its device prefix."""
    if batch in self._placements:
      return self._placements[batch]
    devices = _compiled_device_prefix(batch, self.available_devices)
    local_batch = batch // len(devices)
    mesh = jax.sharding.Mesh(np.array(devices, dtype=object), ("batch",))
    partition = jax.sharding.PartitionSpec
    sharding = jax.sharding.NamedSharding(mesh, partition("batch"))
    if len(devices) not in self._replicas:
      _, static_args, _ = self.plan.regions[0]
      self._replicas[len(devices)] = jax.device_put(
          static_args, jax.sharding.NamedSharding(mesh, partition()))
    static_args = self._replicas[len(devices)]
    raw = self.plan._raw_functions[0]

    def evaluate_local(payload, static):
      # This device's ciphertexts: (local_batch, elements, rows, columns, limbs).
      if local_batch == 1:
        return raw(payload, static)
      # One ciphertext at a time, each with the single-ciphertext program.
      # vmap batches the wide plaintext multiply-accumulate fusions poorly on
      # TPU (about 2x slower per ciphertext at a local batch of 4).
      outputs = jax.lax.map(lambda one: raw(one[None], static), payload)
      return tuple(output.reshape((local_batch,) + output.shape[2:])
                   for output in outputs)

    shard_map, options = _compiled_shard_map()
    function = jax.jit(shard_map(
        evaluate_local, mesh=mesh, in_specs=(partition("batch"), partition()),
        out_specs=partition("batch"), **options))
    example = jax.ShapeDtypeStruct(
        (batch,) + tuple(self._spec.shape[1:]), self._spec.dtype, sharding=sharding)
    compiled = function.lower(example, static_args).compile()
    self._placements[batch] = (devices, sharding, compiled, static_args)
    return self._placements[batch]

  def execute(self, encrypted_args):
    """Evaluates one input on the prepared single-device plan."""
    return self.plan.execute(encrypted_args)

  def stack_inputs(self, batch_args):
    """Validates the inputs; returns one payload sharded over their devices."""
    batch_args = [self.plan._validate_inputs(args) for args in batch_args]
    if not batch_args:
      raise ValueError("expected at least one input")
    _, sharding, _, _ = self._placement(len(batch_args))
    payloads = [self.plan._raw_input(args).polynomial for args in batch_args]
    return jax.device_put(jnp.concatenate(payloads, axis=0), sharding)

  def execute_raw_batch(self, stacked_payload):
    _, _, compiled, static_args = self._placement(
        self._check_batch(stacked_payload.shape[0]))
    return compiled(stacked_payload, static_args)

  def unstack_outputs(self, raw_outputs):
    gathered = tuple(jax.device_put(output, self._home_device)
                     for output in raw_outputs)
    return [self.plan._format_output(self.plan.wrap_raw(
                tuple(output[index:index + 1] for output in gathered)))
            for index in range(gathered[0].shape[0])]

  def execute_batch(self, batch_args):
    """Evaluates inputs in order, global_batch per call.

    A final call with fewer inputs runs on its own evenly dividing devices.
    """
    batch_args = list(batch_args)
    results = []
    for start in range(0, len(batch_args), self.global_batch):
      results.extend(self.unstack_outputs(self.execute_raw_batch(
          self.stack_inputs(batch_args[start:start + self.global_batch]))))
    return results

def _synchronize_compiled_value(value):
  if hasattr(value, "block_until_ready"):
    value.block_until_ready()
  elif hasattr(value, "polynomial"):
    _synchronize_compiled_value(value.polynomial)
  elif isinstance(value, (tuple, list)):
    for item in value:
      _synchronize_compiled_value(item)

def _compiled_ciphertext_fingerprint(ctx, value, level, num_elements=None):
  expected_moduli = tuple(ctx._param_cache.q_moduli_at_level(level))
  finite_field.check_ct_operand(
      ctx._param_cache.ff_context_cls, len(expected_moduli), value,
      "compiled plan input", batch=ctx._param_cache.batch, num_elements=num_elements,
      degree_layout=ctx.degree_layout, moduli=expected_moduli)
  if tuple(value.moduli) != expected_moduli:
    raise ValueError(
        "compiled ciphertext modulus prefix does not match its HEIR level")
  rows, cols = ctx.degree_layout
  expected_shape = (
      value.batch, value.num_elements, rows, cols, len(expected_moduli))
  if tuple(value.polynomial.shape) != expected_shape:
    raise ValueError(
        f"compiled ciphertext shape {value.polynomial.shape} does not match "
        f"{expected_shape}")
  if value.polynomial.dtype != jnp.uint32:
    raise ValueError("compiled ciphertext payload must use uint32")
  scale = getattr(value, "_ckks_scale", None)
  if scale is not None and (not math.isfinite(float(scale)) or scale <= 0):
    raise ValueError("compiled ciphertext scale must be finite and positive")
  nsd = getattr(value, "_ckks_nsd", 1)
  if not isinstance(nsd, (int, np.integer)) or nsd < 1:
    raise ValueError("compiled ciphertext NSD must be a positive integer")
  return (
      level, expected_shape, str(value.polynomial.dtype),
      scale, int(nsd), tuple(value.moduli), value.degree,
      tuple(value.degree_layout), value.precision, str(value.modulus_dtype),
      type(value.ntt_ctx), type(value.ntt_ctx.ff_ctx),
      _compiled_array_device(value.polynomial))

def _compiled_plaintext_fingerprint(value):
  return (
      id(value), id(value.polynomial), tuple(value.polynomial.shape),
      str(value.polynomial.dtype), getattr(value, "_ckks_scale", None))

def _compiled_array_device(value):
  device = getattr(value, "device", None)
  return device() if callable(device) else device

def _compiled_validate_scale(scale, operation, level=None):
  if scale is None:
    return None
  location = operation if level is None else f"{operation} at logical level {level}"
  try:
    result = float(scale)
  except (TypeError, ValueError, OverflowError) as error:
    raise ValueError(f"{location}: CKKS scale is not representable as a float") from error
  if not math.isfinite(result) or result <= 0:
    raise ValueError(f"{location}: CKKS scale must be finite and positive; got {result}")
  return result

def _compiled_scale_mul(lhs, rhs, operation="compiled multiplication", level=None):
  lhs = _compiled_validate_scale(lhs, operation, level)
  rhs = _compiled_validate_scale(rhs, operation, level)
  if lhs is None or rhs is None:
    return None
  return _compiled_validate_scale(lhs * rhs, operation, level)

def _compiled_validate_add(lhs_scale, lhs_nsd, rhs_scale, rhs_nsd):
  from he_ops import _validate_additive_metadata
  _validate_additive_metadata(
      SimpleNamespace(_ckks_scale=lhs_scale, _ckks_nsd=lhs_nsd),
      SimpleNamespace(_ckks_scale=rhs_scale, _ckks_nsd=rhs_nsd),
      "compiled ciphertext addition")

def _compiled_scale_rescale(scale, ctx, src_level, dst_level):
  scale = _compiled_validate_scale(scale, "compiled rescale input", src_level)
  if scale is None:
    return None
  result = scale
  for level in range(src_level, dst_level, -1):
    try:
      result /= _rescale_divisor(ctx, level)
    except OverflowError as error:
      raise ValueError(
          f"compiled rescale at logical level {level}: scale division overflow") from error
    result = _compiled_validate_scale(result, "compiled rescale output", level - 1)
  return result

def _prepare_compiled_plaintext(ctx, plaintext, level):
  _validate_compiled_plaintext(ctx, plaintext, level)
  return ctx._param_cache._prepare_plaintext_payload(
      plaintext.polynomial, level)

def _validate_compiled_plaintext(ctx, plaintext, level):
  if not isinstance(plaintext, Polynomial):
    raise TypeError("compiled plaintext must be a CROSS Polynomial")
  finite_field.check_ct_operand(
      ctx._param_cache.ff_context_cls, plaintext.num_moduli, plaintext,
      "compiled plaintext", batch=1, num_elements=1,
      degree_layout=ctx.degree_layout, moduli=plaintext.moduli)
  expected = tuple(ctx._param_cache.q_moduli_at_level(level))
  if tuple(plaintext.moduli[:len(expected)]) != expected:
    raise ValueError("compiled plaintext modulus prefix does not match its level")
  _compiled_validate_scale(
      getattr(plaintext, "_ckks_scale", None), "compiled plaintext", level)

def _prepare_compiled_add_plain(ctx, plaintext, level, ciphertext_scale):
  _validate_compiled_plaintext(ctx, plaintext, level)
  ciphertext_scale = _compiled_validate_scale(
      ciphertext_scale, "compiled add_plain ciphertext", level)
  evaluator = ctx.he_add[level]
  plaintext_scale = getattr(plaintext, "_ckks_scale", None)
  prepared = ctx._param_cache._prepare_plaintext_payload(
      plaintext.polynomial, level)
  if ciphertext_scale is None or plaintext_scale is None:
    return prepared
  ratio = evaluator._plaintext_scale_ratio_or_none(
      ciphertext_scale, plaintext_scale)
  if ratio is None:
    slots = getattr(plaintext, "_ckks_slots", None)
    if slots is None:
      raise ValueError(
          "compiled add_plain requires source slots for scale alignment")
    plaintext = ctx.encode_at_level(
        slots, level, scale=float(ciphertext_scale))
    return ctx._param_cache._prepare_plaintext_payload(
        plaintext.polynomial, level)
  if ratio != 1:
    prepared = evaluator._scale_plaintext_array(prepared, ratio)
  return prepared

def _prepare_compiled_output_template(ctx, template, level, num_elements, scale, nsd):
  """Build immutable ciphertext metadata before warm execution."""
  scale = _compiled_validate_scale(scale, "compiled output template", level)
  moduli = ctx._param_cache.q_moduli_at_level(level)
  payload = jnp.zeros(
      (template.batch, num_elements, template.r, template.c, len(moduli)),
      dtype=template.polynomial.dtype)
  result = template._clone_with_payload(
      payload,
      num_elements=num_elements,
      moduli=moduli,
      ntt_ctx=ctx._param_cache.get_sliced_ntt_q(level))
  return _wrap_compiled_ciphertext(result, payload, scale, nsd)

def _wrap_compiled_ciphertext(template, payload, scale, nsd):
  """Attach a raw result to metadata prepared with the compiled plan."""
  result = template._clone_with_payload(payload)
  if scale is None:
    result.__dict__.pop("_ckks_scale", None)
  else:
    result._ckks_scale = float(scale)
  result._ckks_nsd = int(nsd)
  return result

)python";

}  // namespace jaxiteword
}  // namespace heir
}  // namespace mlir

#endif  // LIB_TARGET_JAXITEWORD_JAXITEWORDTEMPLATES_H_
