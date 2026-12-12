// BF16 matvec: matvec_f16.hlsl with the bf16 widening (W rows of n_in bf16
// values, n_in a multiple of 32).
#define BF16 1
#include "matvec_f16.hlsl"
