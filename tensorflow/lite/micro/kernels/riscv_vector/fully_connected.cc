/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.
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

This file was modified from the reference TFLite Micro fully-connected kernel:
reimplemented using RISC-V Vector (RVV) intrinsics.
==============================================================================*/

#include "tensorflow/lite/micro/kernels/fully_connected.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/portable_tensor_utils.h"
#include "tensorflow/lite/kernels/internal/reference/fully_connected.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#include "tensorflow/lite/micro/kernels/riscv_vector/common.h"
#include <algorithm>
#endif

namespace tflite {

  #if defined(__riscv_vector)
  template <typename InputType, typename WeightType, typename OutputType,
            typename BiasType>
  void VectorizedFullyConnected(const FullyConnectedParams& params,
    const RuntimeShape& input_shape,
    const InputType* input_data,
    const RuntimeShape& filter_shape,
    const WeightType* filter_data,
    const RuntimeShape& bias_shape, const BiasType* bias_data,
    const RuntimeShape& output_shape, OutputType* output_data) {
  const int32_t input_offset = params.input_offset;
  const int32_t filter_offset = params.weights_offset;
  const int32_t output_offset = params.output_offset;
  const int32_t output_multiplier = params.output_multiplier;
  const int output_shift = params.output_shift;
  const int32_t output_activation_min = params.quantized_activation_min;
  const int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_GE(filter_shape.DimensionsCount(), 2);
  TFLITE_DCHECK_GE(output_shape.DimensionsCount(), 1);
  
  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int output_dim_count = output_shape.DimensionsCount();
  const int batches = FlatSizeSkipDim(output_shape, output_dim_count - 1);
  const int output_depth = output_shape.Dims(output_dim_count - 1);
  TFLITE_DCHECK_LE(output_depth, filter_shape.Dims(filter_dim_count - 2));
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);
  
  constexpr int kMaxPossibleChannels = 16;
  const int vlen_based_channels = __riscv_vlenb() * 4 / sizeof(int8_t);
  const int max_channels_per_group = std::min(kMaxPossibleChannels, vlen_based_channels);
      
  alignas(32) int32_t acc_values[kMaxPossibleChannels]; 
  alignas(32) int32_t quant_values[kMaxPossibleChannels];
  alignas(32) int32_t shift_values[kMaxPossibleChannels];
      
  for (int b = 0; b < batches; ++b) {
    const int batch_offset = b * accum_depth;
    const int out_batch_offset = output_depth * b;
    const size_t max_vl_e8m1 = __riscv_vsetvlmax_e8m1();
    const size_t max_vl_e32m4 = __riscv_vsetvlmax_e32m4();
        
    for (int out_c = 0; out_c < output_depth; out_c += max_channels_per_group) {
      const int channels_in_group = std::min(max_channels_per_group, output_depth - out_c);
      memset(acc_values, 0, channels_in_group * sizeof(int32_t));
  
      int d = 0;
      while (d < accum_depth) {
        size_t vl = std::min(max_vl_e8m1, static_cast<size_t>(accum_depth - d));
        vint8m1_t v_input = __riscv_vle8_v_i8m1(input_data + batch_offset + d, vl);
        vint16m2_t v_input_offset = __riscv_vsext_vf2_i16m2(v_input, vl);
        v_input_offset = __riscv_vadd_vx_i16m2(v_input_offset, input_offset, vl);
        
        for (int i = 0; i < channels_in_group; ++i) {
          vint8m1_t v_filter = __riscv_vle8_v_i8m1(
          filter_data + ((out_c + i) * accum_depth + d), vl);
          vint16m2_t v_filter_offset = __riscv_vsext_vf2_i16m2(v_filter, vl);
          v_filter_offset = __riscv_vadd_vx_i16m2(v_filter_offset, filter_offset, vl);
              
          vint32m4_t v_products = __riscv_vwmul_vv_i32m4(v_input_offset, v_filter_offset, vl);
          vint32m1_t v_sum = __riscv_vredsum_vs_i32m4_i32m1(
          v_products, __riscv_vmv_v_x_i32m1(0, 1), vl);
              
          acc_values[i] += __riscv_vmv_x_s_i32m1_i32(v_sum);
        }
        d += vl;
      }
      
      size_t post_vl = std::min(max_vl_e32m4, static_cast<size_t>(channels_in_group));
      vint32m4_t v_acc = __riscv_vle32_v_i32m4(acc_values, post_vl);
  
      bool has_bias = bias_data != nullptr;
      vint32m4_t v_bias = has_bias ? 
      __riscv_vle32_v_i32m4(&bias_data[out_c], post_vl) : 
      __riscv_vmv_v_x_i32m4(0, post_vl);
      v_acc = __riscv_vadd_vv_i32m4(v_acc, v_bias, post_vl);
  
      vint32m4_t v_quant = __riscv_vmv_v_x_i32m4(output_multiplier, post_vl);
      __riscv_vse32_v_i32m4(quant_values, v_quant, post_vl);
  
      vint32m4_t v_shift = __riscv_vmv_v_x_i32m4(output_shift, post_vl);
      __riscv_vse32_v_i32m4(shift_values, v_shift, post_vl);
  
      vint32m4_t v_result;
      VectorizedMultiplyByQuantizedMultiplier(v_acc, &v_result, post_vl, quant_values, shift_values);
      
      v_result = __riscv_vadd_vx_i32m4(v_result, output_offset, post_vl);
      v_result = __riscv_vmax_vx_i32m4(v_result, output_activation_min, post_vl);
      v_result = __riscv_vmin_vx_i32m4(v_result, output_activation_max, post_vl);
          
      vint16m2_t v_result_16 = __riscv_vncvt_x_x_w_i16m2(v_result, post_vl);
      vint8m1_t v_result_8 = __riscv_vncvt_x_x_w_i8m1(v_result_16, post_vl);
  
      if (channels_in_group == static_cast<int>(post_vl)) {
        __riscv_vse8_v_i8m1(output_data + out_batch_offset + out_c, v_result_8, channels_in_group);
      } else {
        for (int i = 0; i < channels_in_group; ++i) {
          output_data[out_batch_offset + out_c + i] = __riscv_vmv_x_s_i8m1_i8(__riscv_vslidedown_vx_i8m1(v_result_8, i, post_vl));
        }
      }
    }
  }
}

template <typename InputType, typename WeightType, typename OutputType,
          typename BiasType>
void VectorizedFullyConnectedPerChannel(
    const FullyConnectedParams& params, const int32_t* output_multiplier,
    const int* output_shift, const RuntimeShape& input_shape,
    const InputType* input_data, const RuntimeShape& filter_shape,
    const WeightType* filter_data, const RuntimeShape& bias_shape,
    const BiasType* bias_data, const RuntimeShape& output_shape,
    OutputType* output_data) {
  const int32_t input_offset = params.input_offset;
  const int32_t output_offset = params.output_offset;
  const int32_t output_activation_min = params.quantized_activation_min;
  const int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_GE(filter_shape.DimensionsCount(), 2);
  TFLITE_DCHECK_EQ(output_shape.DimensionsCount(), 2);

  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int batches = output_shape.Dims(0);
  const int output_depth = output_shape.Dims(1);
  TFLITE_DCHECK_LE(output_depth, filter_shape.Dims(filter_dim_count - 2));
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);

  constexpr int kMaxPossibleChannels = 16;
  const int vlen_based_channels = __riscv_vlenb() * 4 / sizeof(int8_t);
  const int max_channels_per_group = std::min(kMaxPossibleChannels, vlen_based_channels);

  alignas(32) int32_t acc_values[kMaxPossibleChannels]; 
  alignas(32) int32_t output_multiplier_values[kMaxPossibleChannels];
  alignas(32) int32_t output_shift_values[kMaxPossibleChannels];

  for (int b = 0; b < batches; ++b) {
    const int batch_offset = b * accum_depth;
    const int out_batch_offset = output_depth * b;
    const size_t max_vl_e8m1 = __riscv_vsetvlmax_e8m1();
    const size_t max_vl_e32m4 = __riscv_vsetvlmax_e32m4();
    
    for (int out_c = 0; out_c < output_depth; out_c += max_channels_per_group) {
      const int channels_in_group = std::min(max_channels_per_group, output_depth - out_c);
      memset(acc_values, 0, channels_in_group * sizeof(int32_t));

      int d = 0;
      while (d < accum_depth) {
        size_t vl = std::min(max_vl_e8m1, static_cast<size_t>(accum_depth - d));
        vint8m1_t v_input = __riscv_vle8_v_i8m1(input_data + batch_offset + d, vl);
        vint16m2_t v_input_offset = __riscv_vsext_vf2_i16m2(v_input, vl);
        v_input_offset = __riscv_vadd_vx_i16m2(v_input_offset, input_offset, vl);
        
        for (int i = 0; i < channels_in_group; ++i) {
          vint8m1_t v_filter = __riscv_vle8_v_i8m1(filter_data + ((out_c + i) * accum_depth + d), vl);
          vint16m2_t v_filter_offset = __riscv_vsext_vf2_i16m2(v_filter, vl);  
          vint32m4_t v_products = __riscv_vwmul_vv_i32m4(v_input_offset, v_filter_offset, vl);
          vint32m1_t v_sum = __riscv_vredsum_vs_i32m4_i32m1(v_products, __riscv_vmv_v_x_i32m1(0, 1), vl);
            
          acc_values[i] += __riscv_vmv_x_s_i32m1_i32(v_sum);
        }
        d += vl;
      }
    
      size_t post_vl = std::min(max_vl_e32m4, static_cast<size_t>(channels_in_group));
      vint32m4_t v_acc = __riscv_vle32_v_i32m4(acc_values, post_vl);

      bool has_bias = bias_data != nullptr;
      vint32m4_t v_bias = has_bias ? __riscv_vle32_v_i32m4(&bias_data[out_c], post_vl) : __riscv_vmv_v_x_i32m4(0, post_vl);
      v_acc = __riscv_vadd_vv_i32m4(v_acc, v_bias, post_vl);

      for (int i = 0; i < channels_in_group; ++i) {
        output_multiplier_values[i] = output_multiplier[out_c + i];
        output_shift_values[i] = output_shift[out_c + i];
      }

      vint32m4_t v_result;
      VectorizedMultiplyByQuantizedMultiplier(v_acc, &v_result, post_vl, output_multiplier_values, output_shift_values);
    
      v_result = __riscv_vadd_vx_i32m4(v_result, output_offset, post_vl);
      v_result = __riscv_vmax_vx_i32m4(v_result, output_activation_min, post_vl);
      v_result = __riscv_vmin_vx_i32m4(v_result, output_activation_max, post_vl);
        
      vint16m2_t v_result_16 = __riscv_vncvt_x_x_w_i16m2(v_result, post_vl);
      vint8m1_t v_result_8 = __riscv_vncvt_x_x_w_i8m1(v_result_16, post_vl);

      if (channels_in_group == static_cast<int>(post_vl)) {
        __riscv_vse8_v_i8m1(output_data + out_batch_offset + out_c, v_result_8, channels_in_group);
      } else {
        for (int i = 0; i < channels_in_group; ++i) {
          output_data[out_batch_offset + out_c + i] = __riscv_vmv_x_s_i8m1_i8(__riscv_vslidedown_vx_i8m1(v_result_8, i, post_vl));
      }
    }
  }
}
}
#endif // defined(__riscv_vector)

namespace {

void* FullyConnectedInit(TfLiteContext* context, const char* buffer,
                         size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context,
                                           sizeof(OpDataFullyConnected));
}

TfLiteStatus FullyConnectedPrepare(TfLiteContext* context, TfLiteNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  TFLITE_DCHECK(node->user_data != nullptr);
  TFLITE_DCHECK(node->builtin_data != nullptr);

  auto* data = static_cast<OpDataFullyConnected*>(node->user_data);
  const auto params =
      static_cast<const TfLiteFullyConnectedParams*>(node->builtin_data);

  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedInputTensor);
  TF_LITE_ENSURE(context, input != nullptr);
  TfLiteTensor* filter = micro_context->AllocateTempInputTensor(
      node, kFullyConnectedWeightsTensor);
  TF_LITE_ENSURE(context, filter != nullptr);
  TfLiteTensor* bias =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedBiasTensor);
  TfLiteTensor* output = micro_context->AllocateTempOutputTensor(
      node, kFullyConnectedOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);
  TF_LITE_ENSURE_TYPES_EQ(context, input->type, output->type);

  if ((input->type == kTfLiteFloat32 && filter->type != kTfLiteFloat32) ||
      (input->type == kTfLiteInt8 &&
       (filter->type != kTfLiteInt8 && filter->type != kTfLiteInt4)) ||
      (input->type == kTfLiteInt16 && filter->type != kTfLiteInt8)) {
    MicroPrintf("Input type: %s with filter type : %s not supported.",
                TfLiteTypeGetName(input->type),
                TfLiteTypeGetName(filter->type));
    return kTfLiteError;
  }

  if (filter->type == kTfLiteInt4) {
    int filter_size =
        RuntimeShape(filter->dims->size,
                     reinterpret_cast<const int32_t*>(filter->dims->data))
            .FlatSize();
    context->RequestScratchBufferInArena(context, filter_size,
                                         &data->filter_buffer_index);
  }

  TF_LITE_ENSURE_OK(context, CalculateOpDataFullyConnected(
                                 context, params->activation, input->type,
                                 input, filter, bias, output, data));

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(filter);
  if (bias != nullptr) {
    micro_context->DeallocateTempTfLiteTensor(bias);
  }
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

TfLiteStatus FullyConnectedEval(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->builtin_data != nullptr);
  const auto* params =
      static_cast<const TfLiteFullyConnectedParams*>(node->builtin_data);

  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedInputTensor);
  const TfLiteEvalTensor* filter =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const TfLiteEvalTensor* bias =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedBiasTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  TFLITE_DCHECK(node->user_data != nullptr);

  const auto& data =
      *(static_cast<const OpDataFullyConnected*>(node->user_data));

  // Checks in Prepare ensure input, output and filter types are all the same.
  switch (input->type) {
    case kTfLiteFloat32: {
      reference_ops::FullyConnected(
          FullyConnectedParamsFloat(params->activation),
          tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<float>(input),
          tflite::micro::GetTensorShape(filter),
          tflite::micro::GetTensorData<float>(filter),
          tflite::micro::GetTensorShape(bias),
          tflite::micro::GetOptionalTensorData<float>(bias),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<float>(output));
      break;
    }

    case kTfLiteInt8: {
      switch (filter->type) {
        case kTfLiteInt4: {
          int8_t* unpacked_filter_data = static_cast<int8_t*>(
              context->GetScratchBuffer(context, data.filter_buffer_index));
          tensor_utils::UnpackDenseInt4IntoInt8(
              tflite::micro::GetTensorData<int8_t>(filter),
              tflite::micro::GetTensorShape(filter).FlatSize(),
              unpacked_filter_data);
          
          #if defined(__riscv_vector)
          // Use vectorized implementation for INT8 weights
          if (data.is_per_channel) {
            VectorizedFullyConnectedPerChannel(
                FullyConnectedParamsQuantized(data),
                data.per_channel_output_multiplier, data.per_channel_output_shift,
                tflite::micro::GetTensorShape(input),
                tflite::micro::GetTensorData<int8_t>(input),
                tflite::micro::GetTensorShape(filter), unpacked_filter_data,
                tflite::micro::GetTensorShape(bias),
                tflite::micro::GetOptionalTensorData<int32_t>(bias),
                tflite::micro::GetTensorShape(output),
                tflite::micro::GetTensorData<int8_t>(output));
          } else {
            VectorizedFullyConnected(
                FullyConnectedParamsQuantized(data),
                tflite::micro::GetTensorShape(input),
                tflite::micro::GetTensorData<int8_t>(input),
                tflite::micro::GetTensorShape(filter), unpacked_filter_data,
                tflite::micro::GetTensorShape(bias),
                tflite::micro::GetOptionalTensorData<int32_t>(bias),
                tflite::micro::GetTensorShape(output),
                tflite::micro::GetTensorData<int8_t>(output));
          }
          #else
          // Fallback to reference implementation
          data.is_per_channel
              ? reference_integer_ops::FullyConnectedPerChannel(
                    FullyConnectedParamsQuantized(data),
                    data.per_channel_output_multiplier,
                    reinterpret_cast<const int*>(data.per_channel_output_shift),
                    tflite::micro::GetTensorShape(input),
                    tflite::micro::GetTensorData<int8_t>(input),
                    tflite::micro::GetTensorShape(filter), unpacked_filter_data,
                    tflite::micro::GetTensorShape(bias),
                    tflite::micro::GetOptionalTensorData<int32_t>(bias),
                    tflite::micro::GetTensorShape(output),
                    tflite::micro::GetTensorData<int8_t>(output))
              : reference_integer_ops::FullyConnected(
                    FullyConnectedParamsQuantized(data),
                    tflite::micro::GetTensorShape(input),
                    tflite::micro::GetTensorData<int8_t>(input),
                    tflite::micro::GetTensorShape(filter), unpacked_filter_data,
                    tflite::micro::GetTensorShape(bias),
                    tflite::micro::GetOptionalTensorData<int32_t>(bias),
                    tflite::micro::GetTensorShape(output),
                    tflite::micro::GetTensorData<int8_t>(output));
          #endif
          break;
        }
        case kTfLiteInt8: {
          #if defined(__riscv_vector)
          // Use vectorized implementation for INT8 weights
          if (data.is_per_channel) {
            VectorizedFullyConnectedPerChannel(
                FullyConnectedParamsQuantized(data),
                data.per_channel_output_multiplier, data.per_channel_output_shift,
                tflite::micro::GetTensorShape(input),
                tflite::micro::GetTensorData<int8_t>(input),
                tflite::micro::GetTensorShape(filter),
                tflite::micro::GetTensorData<int8_t>(filter),
                tflite::micro::GetTensorShape(bias),
                tflite::micro::GetOptionalTensorData<int32_t>(bias),
                tflite::micro::GetTensorShape(output),
                tflite::micro::GetTensorData<int8_t>(output));
          } else {
            VectorizedFullyConnected(
                FullyConnectedParamsQuantized(data),
                tflite::micro::GetTensorShape(input),
                tflite::micro::GetTensorData<int8_t>(input),
                tflite::micro::GetTensorShape(filter),
                tflite::micro::GetTensorData<int8_t>(filter),
                tflite::micro::GetTensorShape(bias),
                tflite::micro::GetOptionalTensorData<int32_t>(bias),
                tflite::micro::GetTensorShape(output),
                tflite::micro::GetTensorData<int8_t>(output));
          }
          #else
          // Fallback to reference implementation
          data.is_per_channel
              ? reference_integer_ops::FullyConnectedPerChannel(
                    FullyConnectedParamsQuantized(data),
                    data.per_channel_output_multiplier,
                    reinterpret_cast<const int*>(data.per_channel_output_shift),
                    tflite::micro::GetTensorShape(input),
                    tflite::micro::GetTensorData<int8_t>(input),
                    tflite::micro::GetTensorShape(filter),
                    tflite::micro::GetTensorData<int8_t>(filter),
                    tflite::micro::GetTensorShape(bias),
                    tflite::micro::GetOptionalTensorData<int32_t>(bias),
                    tflite::micro::GetTensorShape(output),
                    tflite::micro::GetTensorData<int8_t>(output))
              : reference_integer_ops::FullyConnected(
                    FullyConnectedParamsQuantized(data),
                    tflite::micro::GetTensorShape(input),
                    tflite::micro::GetTensorData<int8_t>(input),
                    tflite::micro::GetTensorShape(filter),
                    tflite::micro::GetTensorData<int8_t>(filter),
                    tflite::micro::GetTensorShape(bias),
                    tflite::micro::GetOptionalTensorData<int32_t>(bias),
                    tflite::micro::GetTensorShape(output),
                    tflite::micro::GetTensorData<int8_t>(output));
          #endif
          break;
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      TfLiteTypeGetName(filter->type), input->type);
          return kTfLiteError;
        }
      }
      break;
    }

    case kTfLiteInt16: {
      switch (filter->type) {
        case kTfLiteInt8: {
          reference_integer_ops::FullyConnected(
              FullyConnectedParamsQuantized(data),
              tflite::micro::GetTensorShape(input),
              tflite::micro::GetTensorData<int16_t>(input),
              tflite::micro::GetTensorShape(filter),
              tflite::micro::GetTensorData<int8_t>(filter),
              tflite::micro::GetTensorShape(bias),
              tflite::micro::GetOptionalTensorData<int64_t>(bias),
              tflite::micro::GetTensorShape(output),
              tflite::micro::GetTensorData<int16_t>(output));
          break;
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      TfLiteTypeGetName(filter->type), input->type);
          return kTfLiteError;
        }
      }
      break;
    }

    default: {
      MicroPrintf("Input type %s (%d) not supported.",
                  TfLiteTypeGetName(input->type), input->type);
      return kTfLiteError;
    }
  }
  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_FULLY_CONNECTED() {
  return tflite::micro::RegisterOp(FullyConnectedInit, FullyConnectedPrepare,
                                   FullyConnectedEval);
}

TFLMInferenceRegistration RegisterInference_FULLY_CONNECTED() {
  return tflite::micro::RegisterOp(FullyConnectedEval);
}

}  // namespace tflite
