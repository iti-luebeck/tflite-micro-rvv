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
#ifndef TENSORFLOW_LITE_MICRO_KERNELS_RISCV_VECTOR_COMMON_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_RISCV_VECTOR_COMMON_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <riscv_vector.h>

namespace tflite {
#if defined(__riscv_vector)

namespace detail {

inline vint32m4_t VectorizedMultiplyByQuantizedMultiplierImpl(
    vint32m4_t v_input, vint32m4_t v_mul, vint32m4_t v_shift, size_t vl) {
#if TFLITE_SINGLE_ROUNDING
  // Matches tflite::MultiplyByQuantizedMultiplier single-rounding path.
  vint32m4_t v_total_shift = __riscv_vrsub_vx_i32m4(v_shift, 31, vl);
  vint64m8_t v_product = __riscv_vwmul_vv_i64m8(v_input, v_mul, vl);

  vbool8_t m_pos_ts = __riscv_vmsgt_vx_i32m4_b8(v_total_shift, 0, vl);
  vuint64m8_t v_ts_u64 = __riscv_vzext_vf2_u64m8(
      __riscv_vreinterpret_v_i32m4_u32m4(
          __riscv_vmax_vx_i32m4(v_total_shift, 1, vl)),
      vl);
  vuint64m8_t v_round_shift = __riscv_vsub_vx_u64m8(v_ts_u64, 1, vl);
  vint64m8_t v_round = __riscv_vreinterpret_v_u64m8_i64m8(
      __riscv_vsll_vv_u64m8(__riscv_vmv_v_x_u64m8(1, vl), v_round_shift, vl));
  vint64m8_t v_rounded = __riscv_vsra_vv_i64m8(
      __riscv_vadd_vv_i64m8(v_product, v_round, vl), v_ts_u64, vl);

  vint64m8_t v_min64 =
      __riscv_vmv_v_x_i64m8(std::numeric_limits<int32_t>::min(), vl);
  vint64m8_t v_max64 =
      __riscv_vmv_v_x_i64m8(std::numeric_limits<int32_t>::max(), vl);
  v_rounded = __riscv_vmax_vv_i64m8(v_rounded, v_min64, vl);
  v_rounded = __riscv_vmin_vv_i64m8(v_rounded, v_max64, vl);

  vint32m4_t v_res = __riscv_vnsra_wx_i32m4(v_rounded, 0, vl);
  vint32m4_t v_raw = __riscv_vnsra_wx_i32m4(v_product, 0, vl);
  return __riscv_vmerge_vvm_i32m4(v_raw, v_res, m_pos_ts, vl);
#else
  // Matches tflite::MultiplyByQuantizedMultiplier double-rounding path:
  // RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(x << left, qm), right).
  vuint32m4_t v_left = __riscv_vreinterpret_v_i32m4_u32m4(
      __riscv_vmax_vx_i32m4(v_shift, 0, vl));
  vuint32m4_t v_right = __riscv_vreinterpret_v_i32m4_u32m4(
      __riscv_vmax_vx_i32m4(__riscv_vneg_v_i32m4(v_shift, vl), 0, vl));

  vint32m4_t v_x = __riscv_vsll_vv_i32m4(v_input, v_left, vl);
  vint32m4_t v_highmul =
      __riscv_vsmul_vv_i32m4(v_x, v_mul, __RISCV_VXRM_RNU, vl);

  vuint32m4_t v_mask_u = __riscv_vsub_vx_u32m4(
      __riscv_vsll_vv_u32m4(__riscv_vmv_v_x_u32m4(1, vl), v_right, vl), 1, vl);
  vint32m4_t v_mask = __riscv_vreinterpret_v_u32m4_i32m4(v_mask_u);
  vint32m4_t v_rem = __riscv_vand_vv_i32m4(v_highmul, v_mask, vl);
  vint32m4_t v_thresh = __riscv_vreinterpret_v_u32m4_i32m4(
      __riscv_vsrl_vx_u32m4(v_mask_u, 1, vl));
  vbool8_t m_neg = __riscv_vmslt_vx_i32m4_b8(v_highmul, 0, vl);
  v_thresh = __riscv_vadd_vx_i32m4_mu(m_neg, v_thresh, v_thresh, 1, vl);
  vbool8_t m_round_up = __riscv_vmsgt_vv_i32m4_b8(v_rem, v_thresh, vl);

  vint32m4_t v_shifted = __riscv_vsra_vv_i32m4(v_highmul, v_right, vl);
  return __riscv_vadd_vx_i32m4_mu(m_round_up, v_shifted, v_shifted, 1, vl);
#endif
}

}  // namespace detail

inline void VectorizedMultiplyByQuantizedMultiplier(
    vint32m4_t v_input,
    vint32m4_t* v_output,
    size_t     vl,
    const int32_t* quantized_multiplier,
    const int32_t* shift) {
  vint32m4_t v_mul = __riscv_vle32_v_i32m4(quantized_multiplier, vl);
  vint32m4_t v_shift = __riscv_vle32_v_i32m4(shift, vl);
  *v_output = detail::VectorizedMultiplyByQuantizedMultiplierImpl(
      v_input, v_mul, v_shift, vl);
}

inline void VectorizedMultiplyByQuantizedMultiplierSmallerThanOneExp(
    vint32m4_t v_input,
    vint32m4_t* v_output,
    size_t     vl,
    int32_t    quantized_multiplier,
    int        shift) {
  vint32m4_t v_mul = __riscv_vmv_v_x_i32m4(quantized_multiplier, vl);
  vint32m4_t v_shift = __riscv_vmv_v_x_i32m4(shift, vl);
  *v_output = detail::VectorizedMultiplyByQuantizedMultiplierImpl(
      v_input, v_mul, v_shift, vl);
}

inline void VectorizedMultiplyByQuantizedMultiplierSmallerThanOneExp(
    vint32m4_t      v_input,
    vint32m4_t     *v_output,
    size_t          vl,
    const int32_t  *quantized_multiplier,
    const int32_t  *shift) {
  VectorizedMultiplyByQuantizedMultiplier(v_input, v_output, vl,
                                          quantized_multiplier, shift);
}
#endif  // __riscv_vector
}  // namespace tflite

#endif  // TENSORFLOW_LITE_MICRO_KERNELS_RISCV_VECTOR_COMMON_H_