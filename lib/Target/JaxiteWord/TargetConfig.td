include "lib/Target/CompilationTarget/HEIRTarget.td"

def JaxiteWord : CompilationTarget<"jaxiteword"> {
  // The JaxiteWord (CROSS) lowering has no bootstrap, linear-transform or
  // Chebyshev kernels, and rotations must have statically known shifts.
  let bootstrapLevelsConsumed = 0;
  let hasKernelLinearTransform = 0;
  let hasKernelChebyshev = 0;
  // Plaintexts are encoded at the level of their ciphertext operand
  // (--jaxiteword-annotate-encode-rescale-levels).
  let requiresMatchingCiphertextPlaintextLevels = 0;
  // Keep the default (1): with 0, secret-insert-mgmt rescales after every
  // multiplication instead of once per accumulated sum, which for LeNet 8K
  // turns 37 rescales into 1587. lwe-to-jaxiteword has no lowering for
  // ckks.adjust_scale, so a program that needs one fails to legalize there.
  let supportsAdjustScale = 1;
}
