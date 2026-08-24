/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.
Copyright 2025 Ahmed Mahmoudi, Christopher Horn, Saleh Mulhem, Rainer Buchty,
Mladen Berekovic, Rolf Meyer. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

This file was modified from the reference TFLite Micro kernel helpers:
reimplemented using RISC-V Vector (RVV) intrinsics.
==============================================================================*/
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>

namespace tflite {
#if defined(__riscv_vector)

inline void VectorizedMultiplyByQuantizedMultiplier(
    vint32m4_t v_input,
    vint32m4_t* v_output,
    size_t     vl,
    const int32_t* quantized_multiplier,
    const int32_t* shift) {
  
  static const int kMaxVL = 16;
  alignas(32) int32_t total_shift_vals[kMaxVL];
  alignas(32) int64_t product_vals[kMaxVL];
  alignas(32) int32_t result_vals[kMaxVL];
  
  // Load multipliers and shifts
  vint32m4_t v_mul = __riscv_vle32_v_i32m4(quantized_multiplier, vl);
  vint32m4_t v_shift = __riscv_vle32_v_i32m4(shift, vl);

  // Calculate total_shift = 31 - shift
  vint32m4_t v_const31 = __riscv_vmv_v_x_i32m4(31, vl);
  vint32m4_t v_total_shift = __riscv_vsub_vv_i32m4(v_const31, v_shift, vl);

  // Widen to 64-bit and multiply
  vint64m8_t v_in64 = __riscv_vwcvt_x_x_v_i64m8(v_input, vl);
  vint64m8_t v_mul64 = __riscv_vwcvt_x_x_v_i64m8(v_mul, vl);
  vint64m8_t v_product = __riscv_vmul_vv_i64m8(v_in64, v_mul64, vl);

  // Store intermediate results in arrays for scalar processing
  __riscv_vse32_v_i32m4(total_shift_vals, v_total_shift, vl);
  __riscv_vse64_v_i64m8(product_vals, v_product, vl);

  // Process each element with scalar code
  for (size_t i = 0; i < vl; ++i) {
    int32_t ts = total_shift_vals[i];
    int64_t prod = product_vals[i];
    if (ts <= 0) {
      result_vals[i] = static_cast<int32_t>(prod);
    } else {
      int64_t round = int64_t(1) << (ts - 1);
      int64_t res = (prod + round) >> ts;
      
      if (res > std::numeric_limits<int32_t>::max()) {
        res = std::numeric_limits<int32_t>::max();
      }
      else if (res < std::numeric_limits<int32_t>::min()) {
        res = std::numeric_limits<int32_t>::min();
      }
      
      result_vals[i] = static_cast<int32_t>(res);
    }
  }

  // Load results back into vector register
  *v_output = __riscv_vle32_v_i32m4(result_vals, vl);
}

inline void VectorizedMultiplyByQuantizedMultiplierSmallerThanOneExp(
    vint32m4_t v_input,
    vint32m4_t* v_output,
    size_t     vl,
    int32_t    quantized_multiplier,
    int        shift) {
  
  alignas(32) int32_t mul[16];
  alignas(32) int32_t sh[16];
  
  for (size_t i = 0; i < vl; ++i) {
    mul[i] = quantized_multiplier;
    sh[i] = shift;
  }
  
  // Every channel has the same multiplier and shift
  VectorizedMultiplyByQuantizedMultiplier(v_input, v_output, vl, mul, sh);
}

inline void VectorizedMultiplyByQuantizedMultiplierSmallerThanOneExp(
    vint32m4_t      v_input,
    vint32m4_t     *v_output,
    size_t          vl,
    const int32_t  *quantized_multiplier,
    const int32_t  *shift) {
  
  // This call directly loads values into the kernel
  // Every channel has its own multiplier and shift
  VectorizedMultiplyByQuantizedMultiplier(v_input, v_output, vl,
                                         quantized_multiplier, shift);
}
#endif  // __riscv_vector
}  // namespace tflite