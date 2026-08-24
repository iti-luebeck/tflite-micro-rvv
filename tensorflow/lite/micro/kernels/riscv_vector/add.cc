/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.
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

This file was modified from the reference TFLite Micro element-wise add kernel:
reimplemented using RISC-V Vector (RVV) intrinsics.
==============================================================================*/

#include "tensorflow/lite/kernels/internal/reference/add.h"

#include <limits>

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/op_macros.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_log.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#include "tensorflow/lite/micro/kernels/riscv_vector/common.h"
#endif

namespace tflite {

TfLiteStatus EvalAdd(TfLiteContext* context, TfLiteNode* node,
                     TfLiteAddParams* params, const OpDataAdd* data,
                     const TfLiteEvalTensor* input1,
                     const TfLiteEvalTensor* input2, TfLiteEvalTensor* output) {
  switch (output->type) {
    case kTfLiteFloat32: {
      tflite::ArithmeticParams op_params = {};
      SetActivationParams(data->output_activation_min_f32,
                          data->output_activation_max_f32, &op_params);
      if (data->requires_broadcast) {
        reference_ops::BroadcastAdd4DSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<float>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<float>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<float>(output));
      } else {
        reference_ops::Add(op_params, tflite::micro::GetTensorShape(input1),
                           tflite::micro::GetTensorData<float>(input1),
                           tflite::micro::GetTensorShape(input2),
                           tflite::micro::GetTensorData<float>(input2),
                           tflite::micro::GetTensorShape(output),
                           tflite::micro::GetTensorData<float>(output));
      }
    } break;
    case kTfLiteInt32: {
      tflite::ArithmeticParams op_params = {};
      SetActivationParams(std::numeric_limits<int32_t>::lowest(),
                          std::numeric_limits<int32_t>::max(), &op_params);
      if (data->requires_broadcast) {
        reference_ops::BroadcastAdd4DSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int32_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int32_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int32_t>(output));
      } else {
        reference_ops::Add(op_params, tflite::micro::GetTensorShape(input1),
                           tflite::micro::GetTensorData<int32_t>(input1),
                           tflite::micro::GetTensorShape(input2),
                           tflite::micro::GetTensorData<int32_t>(input2),
                           tflite::micro::GetTensorShape(output),
                           tflite::micro::GetTensorData<int32_t>(output));
      }
    } break;
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  TfLiteTypeGetName(output->type), output->type);
      return kTfLiteError;
  }

  return kTfLiteOk;
}

#if defined(__riscv_vector)
inline void VectorizedAddElementwise(int size, const ArithmeticParams& params,
                                     const int8_t* input1_data,
                                     const int8_t* input2_data,
                                     int8_t* output_data) {
  const size_t max_vl = __riscv_vsetvl_e8m1(1024);
  const int kBlockSize = static_cast<int>(max_vl);
  
  for (int base = 0; base < size; base += kBlockSize) {
    int cur = std::min(kBlockSize, size - base);
    size_t vl = __riscv_vsetvl_e8m1(cur);

    vint8m1_t v1 = __riscv_vle8_v_i8m1(input1_data + base, vl);
    vint8m1_t v2 = __riscv_vle8_v_i8m1(input2_data + base, vl);

    vint16m2_t w1_16 = __riscv_vwcvt_x_x_v_i16m2(v1, vl);
    vint16m2_t w2_16 = __riscv_vwcvt_x_x_v_i16m2(v2, vl);

    vint32m4_t w1_32 = __riscv_vwcvt_x_x_v_i32m4(w1_16, vl);
    vint32m4_t w2_32 = __riscv_vwcvt_x_x_v_i32m4(w2_16, vl);

    w1_32 = __riscv_vadd_vx_i32m4(w1_32, params.input1_offset, vl);
    w2_32 = __riscv_vadd_vx_i32m4(w2_32, params.input2_offset, vl);

    vint32m4_t s1 = __riscv_vsll_vx_i32m4(w1_32, params.left_shift, vl);
    vint32m4_t s2 = __riscv_vsll_vx_i32m4(w2_32, params.left_shift, vl);

    vint32m4_t m1, m2;
    VectorizedMultiplyByQuantizedMultiplierSmallerThanOneExp(
        s1, &m1, vl, params.input1_multiplier, params.input1_shift);
    VectorizedMultiplyByQuantizedMultiplierSmallerThanOneExp(
        s2, &m2, vl, params.input2_multiplier, params.input2_shift);

    vint32m4_t sum = __riscv_vadd_vv_i32m4(m1, m2, vl);

    vint32m4_t mout;
    VectorizedMultiplyByQuantizedMultiplierSmallerThanOneExp(
        sum, &mout, vl, params.output_multiplier, params.output_shift);

    vint32m4_t o1 = __riscv_vadd_vx_i32m4(mout, params.output_offset, vl);

    vint32m4_t c1 = __riscv_vmax_vx_i32m4(o1, params.quantized_activation_min, vl);
    vint32m4_t c2 = __riscv_vmin_vx_i32m4(c1, params.quantized_activation_max, vl);

    vint16m2_t n16 = __riscv_vnsra_wx_i16m2(c2, 0, vl);
    vint8m1_t n8 = __riscv_vncvt_x_x_w_i8m1(n16, vl);
    __riscv_vse8_v_i8m1(output_data + base, n8, vl);
  }
}
#endif  // defined(__riscv_vector)

TfLiteStatus EvalAddQuantized(TfLiteContext* context, TfLiteNode* node,
  TfLiteAddParams* params, const OpDataAdd* data,
  const TfLiteEvalTensor* input1,
  const TfLiteEvalTensor* input2,
  TfLiteEvalTensor* output) {
  tflite::ArithmeticParams op_params = {};
  op_params.left_shift = data->left_shift;
  op_params.input1_offset = data->input1_offset;
  op_params.input1_multiplier = data->input1_multiplier;
  op_params.input1_shift = data->input1_shift;
  op_params.input2_offset = data->input2_offset;
  op_params.input2_multiplier = data->input2_multiplier;
  op_params.input2_shift = data->input2_shift;
  op_params.output_offset = data->output_offset;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  SetActivationParams(data->output_activation_min, data->output_activation_max,
  &op_params);

  ArithmeticParams mutable_op_params = op_params;

  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
  tflite::micro::GetTensorShape(input1),
  tflite::micro::GetTensorShape(input2), &mutable_op_params);

  switch (output->type) {
    case kTfLiteInt8: {
      if (need_broadcast) {
        reference_integer_ops::BroadcastAdd4DSlow(
        op_params, tflite::micro::GetTensorShape(input1),
        tflite::micro::GetTensorData<int8_t>(input1),
        tflite::micro::GetTensorShape(input2),
        tflite::micro::GetTensorData<int8_t>(input2),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<int8_t>(output));
      } else {
        #if defined(__riscv_vector)
        VectorizedAddElementwise(
        tflite::micro::GetTensorShape(output).FlatSize(), op_params,
        tflite::micro::GetTensorData<int8_t>(input1),
        tflite::micro::GetTensorData<int8_t>(input2),
        tflite::micro::GetTensorData<int8_t>(output));
        #else
        reference_integer_ops::Add(
        op_params, tflite::micro::GetTensorShape(input1),
        tflite::micro::GetTensorData<int8_t>(input1),
        tflite::micro::GetTensorShape(input2),
        tflite::micro::GetTensorData<int8_t>(input2),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<int8_t>(output));
        #endif
      }
      break;
    }
    case kTfLiteInt16: {
      if (need_broadcast) {
        reference_ops::BroadcastAdd4DSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int16_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int16_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int16_t>(output));
      } else {
        reference_ops::Add(op_params, tflite::micro::GetTensorShape(input1),
                          tflite::micro::GetTensorData<int16_t>(input1),
                          tflite::micro::GetTensorShape(input2),
                          tflite::micro::GetTensorData<int16_t>(input2),
                          tflite::micro::GetTensorShape(output),
                          tflite::micro::GetTensorData<int16_t>(output),
                          false);
      }
      break;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  TfLiteTypeGetName(output->type), output->type);
      return kTfLiteError;
  }

  return kTfLiteOk;
}

void* AddInit(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpDataAdd));
}

TfLiteStatus AddEval(TfLiteContext* context, TfLiteNode* node) {
  auto* params = reinterpret_cast<TfLiteAddParams*>(node->builtin_data);

  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataAdd* data = static_cast<const OpDataAdd*>(node->user_data);

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kAddInputTensor1);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kAddInputTensor2);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kAddOutputTensor);

  if (output->type == kTfLiteFloat32 || output->type == kTfLiteInt32) {
    TF_LITE_ENSURE_OK(
        context, EvalAdd(context, node, params, data, input1, input2, output));
  } else if (output->type == kTfLiteInt8 || output->type == kTfLiteInt16) {
    TF_LITE_ENSURE_OK(context, EvalAddQuantized(context, node, params, data,
                                                input1, input2, output));
  } else {
    MicroPrintf("Type %s (%d) not supported.", TfLiteTypeGetName(output->type),
                output->type);
    return kTfLiteError;
  }

  return kTfLiteOk;
}

TFLMRegistration Register_ADD() {
  return tflite::micro::RegisterOp(AddInit, AddPrepare, AddEval);
}

}  // namespace tflite