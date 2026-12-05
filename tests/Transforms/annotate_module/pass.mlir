// RUN: heir-opt --annotate-module="backend=openfhe scheme=ckks" %s | FileCheck %s
// RUN: heir-opt --annotate-module="backend=cheddar scheme=ckks" %s | FileCheck %s --check-prefix=CHECK-CHEDDAR
// RUN: heir-opt --annotate-module="backend=jaxiteword scheme=ckks" %s | FileCheck %s --check-prefix=CHECK-JAXITEWORD

// CHECK: module attributes {backend.openfhe, scheme.ckks}
// CHECK-CHEDDAR: module attributes {backend.cheddar, scheme.ckks}
// CHECK-JAXITEWORD: module attributes {backend.jaxiteword, scheme.ckks}
module {

}
