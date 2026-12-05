// RUN: heir-translate --emit-jaxiteword %s | FileCheck %s

// Float constants must be printed with enough significant digits to round-trip
// exactly (9 for f32, 17 for f64). raw_ostream's default of 7 significant
// digits silently perturbed model weights.

// CHECK: def float_constants(
// CHECK: np.array([-1.65416114e-02, 3.14159274e+00, 1.00000001e-07], dtype=np.float32)
// CHECK: np.full((4,), 3.00000012e-01, dtype=np.float32)
// CHECK: np.array([1.0000000000000001e-01, 2.0000000000000001e-300], dtype=np.float64)
// CHECK: = 1.00000001e-01
func.func @float_constants() -> (tensor<3xf32>, tensor<4xf32>, tensor<2xf64>, f32) {
  %dense = arith.constant dense<[-0.016541611, 3.14159274, 1.0e-7]> : tensor<3xf32>
  %splat = arith.constant dense<0.3> : tensor<4xf32>
  %wide = arith.constant dense<[0.1, 2.0e-300]> : tensor<2xf64>
  %scalar = arith.constant 0.1 : f32
  return %dense, %splat, %wide, %scalar : tensor<3xf32>, tensor<4xf32>, tensor<2xf64>, f32
}
