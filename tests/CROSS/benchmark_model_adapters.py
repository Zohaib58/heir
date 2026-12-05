"""Cleartext input/reference adapters for generated network benchmarks."""

from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
from typing import Callable

import numpy as np


Adapter = Callable[[int, str], tuple[np.ndarray, np.ndarray]]


def alexnet_tiny(seed: int, cross_root: str) -> tuple[np.ndarray, np.ndarray]:
  demos = f"{cross_root}/demos"
  if demos not in sys.path:
    sys.path.insert(0, demos)
  from alexnet_he import (  # pylint: disable=import-outside-toplevel
      alexnet_tiny_cleartext,
      alexnet_tiny_random_inputs,
      load_trained_alexnet_tiny_weights,
      prepare_tiny_args,
  )

  rng = alexnet_tiny_random_inputs(seed=seed)
  weights = load_trained_alexnet_tiny_weights()
  if weights is None:
    raise FileNotFoundError(
        f"trained AlexNet-Tiny weights were not found under {demos}/maple_data"
    )
  input_value = rng["X"].reshape(1, 3, 16, 16).astype(np.float32)
  expected = alexnet_tiny_cleartext(
      rng["X"], *prepare_tiny_args(weights)
  ).astype(np.float64)
  return input_value, expected


def _read_idx_images(path: Path) -> np.ndarray:
  with path.open("rb") as stream:
    magic, count, height, width = struct.unpack(">IIII", stream.read(16))
    if magic != 0x803:
      raise ValueError(f"{path}: invalid IDX image magic {magic:#x}")
    values = np.frombuffer(stream.read(), dtype=np.uint8)
  return values.reshape(count, height, width)


def _find_mnist_test_images(cross_root: str) -> Path:
  candidates = []
  if os.environ.get("CROSS_MNIST_DIR"):
    candidates.append(Path(os.environ["CROSS_MNIST_DIR"]))
  candidates.extend([
      Path(cross_root) / "mnist" / "data",
      Path(__file__).resolve().parents[1]
      / "Examples"
      / "common"
      / "mnist"
      / "data",
  ])
  names = ("t10k-images-idx3-ubyte", "t10k-images.idx3-ubyte")
  for directory in candidates:
    for name in names:
      path = directory / name
      if path.is_file():
        return path
  raise FileNotFoundError(
      "MNIST test images were not found; set CROSS_MNIST_DIR to the IDX"
      " directory"
  )


def lenet(seed: int, cross_root: str) -> tuple[np.ndarray, np.ndarray]:
  demos = f"{cross_root}/demos"
  if demos not in sys.path:
    sys.path.insert(0, demos)
  from cleartext_ops import (  # pylint: disable=import-outside-toplevel
      conv2d_ref,
      conv_bias,
      matmul_ref,
      quad_ref,
  )

  trained_dir = Path(demos) / "maple_data"
  weight_specs = {
      "W1": (4 * 1 * 5 * 5, "lenet_conv1_W.bin"),
      "b1": (4, "lenet_conv1_b.bin"),
      "W2": (8 * 4 * 5 * 5, "lenet_conv2_W.bin"),
      "b2": (8, "lenet_conv2_b.bin"),
      "W3": (32 * 392, "lenet_fc1_W.bin"),
      "b3": (32, "lenet_fc1_b.bin"),
      "W4": (10 * 32, "lenet_fc2_W.bin"),
      "b4": (10, "lenet_fc2_b.bin"),
  }
  weights = {}
  for name, (expected_size, filename) in weight_specs.items():
    path = trained_dir / filename
    if not path.is_file():
      raise FileNotFoundError(f"trained LeNet weight not found: {path}")
    value = np.fromfile(path, dtype=np.float64)
    if value.size != expected_size:
      raise ValueError(
          f"{path}: expected {expected_size} float64 values, got {value.size}"
      )
    weights[name] = value

  images = _read_idx_images(_find_mnist_test_images(cross_root))
  image = images[seed % len(images)].astype(np.float32) / np.float32(255.0)
  input_value = ((image - np.float32(0.1307)) / np.float32(0.3081)).reshape(
      1, 1, 28, 28
  )
  model_weights = {
      name: value.astype(np.float32).astype(np.float64)
      for name, value in weights.items()
  }
  x = input_value.reshape(-1).astype(np.float64)
  x = conv2d_ref(x, model_weights["W1"], 1, 4, 28, 28, 5, 5, 2, 2)
  x = quad_ref(x + conv_bias(model_weights["b1"], 4, 14, 14))
  x = conv2d_ref(x, model_weights["W2"], 4, 8, 14, 14, 5, 5, 2, 2)
  x = quad_ref(x + conv_bias(model_weights["b2"], 8, 7, 7))
  x = quad_ref(
      matmul_ref(x, model_weights["W3"], 32, 392) + model_weights["b3"]
  )
  expected = (
      matmul_ref(x, model_weights["W4"], 10, 32) + model_weights["b4"]
  ).astype(np.float64)
  return input_value, expected


ADAPTERS: dict[str, Adapter] = {
    "alexnet_tiny": alexnet_tiny,
    "lenet": lenet,
}


def get_adapter(name: str) -> Adapter:
  try:
    return ADAPTERS[name]
  except KeyError as exc:
    raise ValueError(f"unknown model adapter: {name}") from exc
