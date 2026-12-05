// RUN: heir-translate --emit-jaxiteword %s | FileCheck %s

// CKKS decoding yields float64 values. A client decrypt function stores them
// in float64 buffers even when the model's result type is f32, so the
// decrypted outputs are not rounded to float32. Other functions keep f32
// tensors at float32.

// CHECK: def model__decrypt__result0(
// CHECK: np.full((10,), {{.*}}, dtype=np.float64)
// CHECK: np.array([1.00000001e-01, 2.00000003e-01], dtype=np.float64)
// CHECK: np.zeros((3,), dtype=np.float64)
func.func @model__decrypt__result0() -> (tensor<10xf32>, tensor<2xf32>, tensor<3xf32>) attributes {heir.interface = {func_name = "model", index = 0 : i64, roles = ["client.decrypt"]}} {
  %splat = arith.constant dense<0.0> : tensor<10xf32>
  %dense = arith.constant dense<[0.1, 0.2]> : tensor<2xf32>
  %empty = tensor.empty() : tensor<3xf32>
  return %splat, %dense, %empty : tensor<10xf32>, tensor<2xf32>, tensor<3xf32>
}

// CHECK: def model__preprocessing(
// CHECK: np.full((10,), {{.*}}, dtype=np.float32)
// CHECK: np.zeros((3,), dtype=np.float32)
func.func @model__preprocessing() -> (tensor<10xf32>, tensor<3xf32>) attributes {heir.interface = {func_name = "model", roles = ["server.preprocessing"]}} {
  %splat = arith.constant dense<0.0> : tensor<10xf32>
  %empty = tensor.empty() : tensor<3xf32>
  return %splat, %empty : tensor<10xf32>, tensor<3xf32>
}
