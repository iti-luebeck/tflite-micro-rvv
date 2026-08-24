/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.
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

This file was modified from the reference TFLite Micro convolution kernel:
reimplemented using RISC-V Vector (RVV) intrinsics.
==============================================================================*/

#include "tensorflow/lite/micro/kernels/conv.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/portable_tensor_utils.h"
#include "tensorflow/lite/kernels/internal/reference/conv.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/conv.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#include "tensorflow/lite/micro/kernels/riscv_vector/common.h"
#include <algorithm>
#endif

namespace tflite {
  #if defined(__riscv_vector)
  inline void VectorizedConvPerChannel(
      const ConvParams& params,
      const int32_t* output_multiplier,
      const int32_t* output_shift,
      const RuntimeShape& input_shape,
      const int8_t* input_data,
      const RuntimeShape& filter_shape,
      const int8_t* filter_data,
      const RuntimeShape& bias_shape,
      const int32_t* bias_data,
      const RuntimeShape& output_shape,
      int8_t* output_data) {
    // Get parameters
    const int32_t input_offset = params.input_offset;
    const int stride_width = params.stride_width;
    const int stride_height = params.stride_height;
    const int dilation_width_factor = params.dilation_width_factor;
    const int dilation_height_factor = params.dilation_height_factor;
    const int pad_width = params.padding_values.width;
    const int pad_height = params.padding_values.height;
    const int32_t output_offset = params.output_offset;
    
    // Set min and max value of the output
    const int32_t output_activation_min = params.quantized_activation_min;
    const int32_t output_activation_max = params.quantized_activation_max;
    
    // Consistency check
    TFLITE_DCHECK_LE(output_activation_min, output_activation_max);
    TFLITE_DCHECK_EQ(input_shape.DimensionsCount(), 4);
    TFLITE_DCHECK_EQ(filter_shape.DimensionsCount(), 4);
    TFLITE_DCHECK_EQ(output_shape.DimensionsCount(), 4);
    
    const int batches = MatchingDim(input_shape, 0, output_shape, 0);
    const int input_depth = input_shape.Dims(3);
    const int output_depth = MatchingDim(filter_shape, 0, output_shape, 3);
    
    if (bias_data) {
      TFLITE_DCHECK_EQ(bias_shape.FlatSize(), output_depth);
    }
    
    // Check dimensions of the tensors
    const int input_height = input_shape.Dims(1);
    const int input_width = input_shape.Dims(2);
    const int filter_height = filter_shape.Dims(1);
    const int filter_width = filter_shape.Dims(2);
    const int filter_input_depth = filter_shape.Dims(3);
    const int groups = input_depth / filter_input_depth;
    TFLITE_DCHECK_NE(groups, 0);
    TFLITE_DCHECK_EQ(input_depth % filter_input_depth, 0);
    const int filters_per_group = output_depth / groups;
    TFLITE_DCHECK_NE(filters_per_group, 0);
    const int output_height = output_shape.Dims(1);
    const int output_width = output_shape.Dims(2);
    
    // Calculate max length
    const size_t vec_len = __riscv_vsetvl_e32m4(1024);
    
    const int output_tile_channels = std::min(output_depth, std::max(8,(int)vec_len));
    const int output_tile_height = std::min(32, std::max(filter_height, 8));
    const int output_tile_width = std::min(32, std::max(filter_width, 8));
  
    for (int batch = 0; batch < batches; ++batch) {
      for (int out_y = 0; out_y < output_height; out_y += output_tile_height) {
        const int out_y_end = std::min(out_y + output_tile_height, output_height);
        for (int out_x = 0; out_x < output_width; out_x += output_tile_width) {
          const int out_x_end = std::min(out_x + output_tile_width, output_width);
          for (int out_c = 0; out_c < output_depth; out_c += output_tile_channels) {
            const int oc_block = std::min(output_tile_channels, output_depth - out_c);
            // VL for accumulator (32-bit)
            const size_t vl = __riscv_vsetvl_e32m4(oc_block);
            
            // VL for loads (8-bit)
            const size_t vl8 = __riscv_vsetvl_e8m1(oc_block);
            
            // Stride in bytes between output channels
            const ptrdiff_t f_stride = filter_height * filter_width * filter_input_depth * sizeof(int8_t);
  
            for (int y = out_y; y < out_y_end; ++y) {
              const int in_y0 = y * stride_height - pad_height;
              for (int x = out_x; x < out_x_end; ++x) {
                const int in_x0 = x * stride_width - pad_width;
                // Load bias or zero
                vint32m4_t v_acc;
                if (bias_data) {
                  v_acc = __riscv_vle32_v_i32m4(&bias_data[out_c], vl);
                } else {
                  v_acc = __riscv_vmv_v_x_i32m4(0, vl);
                }
  
                // Pre-calculate filter ranges to avoid inner loop boundary checks
                const int fy_start = std::max(0, (0 - in_y0 + dilation_height_factor - 1) / dilation_height_factor);
                const int fy_end = std::min(filter_height, (input_height - in_y0 + dilation_height_factor - 1) / dilation_height_factor);
                const int fx_start = std::max(0, (0 - in_x0 + dilation_width_factor - 1) / dilation_width_factor);
                const int fx_end = std::min(filter_width, (input_width - in_x0 + dilation_width_factor - 1) / dilation_width_factor);
  
                // Iterate only over the filter window
                for (int fy = fy_start; fy < fy_end; ++fy) {
                  const int in_y = in_y0 + fy * dilation_height_factor;
                  for (int fx = fx_start; fx < fx_end; ++fx) {
                    const int in_x = in_x0 + fx * dilation_width_factor;
                    const int group = out_c / filters_per_group;
  
                    // Process input channels unrolling
                    int ic = 0;
                    const int unroll = 8;
  
                    // Pre-calculate base input pointer position
                    const int8_t* input_base = input_data + Offset(input_shape, batch, in_y, in_x, group * filter_input_depth);
  
                    for (; ic + unroll - 1 < filter_input_depth; ic += unroll) {
                      const int32_t in_vals[unroll] = {
                        input_base[ic + 0] + input_offset,
                        input_base[ic + 1] + input_offset,
                        input_base[ic + 2] + input_offset,
                        input_base[ic + 3] + input_offset,
                        input_base[ic + 4] + input_offset,
                        input_base[ic + 5] + input_offset,
                        input_base[ic + 6] + input_offset,
                        input_base[ic + 7] + input_offset
                      };
                      
                      // Compute base filter pointers
                      const int8_t* f_base = filter_data + Offset(filter_shape, out_c, fy, fx, ic);
                      
                      // Loads 8-bit filter values with distance f_stride
                      vint8m1_t vf0 = __riscv_vlse8_v_i8m1(f_base + 0, f_stride, vl8);
                      // Convert 8-bit to 16-bit
                      vint16m2_t w0 = __riscv_vwcvt_x_x_v_i16m2(vf0, vl8);
                      // Multiply and accumulate
                      v_acc = __riscv_vwmacc_vx_i32m4(v_acc, in_vals[0], w0, vl);
                      
                      vint8m1_t vf1 = __riscv_vlse8_v_i8m1(f_base + 1, f_stride, vl8);
                      vint16m2_t w1 = __riscv_vwcvt_x_x_v_i16m2(vf1, vl8);
                      v_acc = __riscv_vwmacc_vx_i32m4(v_acc, in_vals[1], w1, vl);
                      
                      vint8m1_t vf2 = __riscv_vlse8_v_i8m1(f_base + 2, f_stride, vl8);
                      vint16m2_t w2 = __riscv_vwcvt_x_x_v_i16m2(vf2, vl8);
                      v_acc = __riscv_vwmacc_vx_i32m4(v_acc, in_vals[2], w2, vl);
                      
                      vint8m1_t vf3 = __riscv_vlse8_v_i8m1(f_base + 3, f_stride, vl8);
                      vint16m2_t w3 = __riscv_vwcvt_x_x_v_i16m2(vf3, vl8);
                      v_acc = __riscv_vwmacc_vx_i32m4(v_acc, in_vals[3], w3, vl);
                      
                      vint8m1_t vf4 = __riscv_vlse8_v_i8m1(f_base + 4, f_stride, vl8);
                      vint16m2_t w4 = __riscv_vwcvt_x_x_v_i16m2(vf4, vl8);
                      v_acc = __riscv_vwmacc_vx_i32m4(v_acc, in_vals[4], w4, vl);
                      
                      vint8m1_t vf5 = __riscv_vlse8_v_i8m1(f_base + 5, f_stride, vl8);
                      vint16m2_t w5 = __riscv_vwcvt_x_x_v_i16m2(vf5, vl8);
                      v_acc = __riscv_vwmacc_vx_i32m4(v_acc, in_vals[5], w5, vl);
                      
                      vint8m1_t vf6 = __riscv_vlse8_v_i8m1(f_base + 6, f_stride, vl8);
                      vint16m2_t w6 = __riscv_vwcvt_x_x_v_i16m2(vf6, vl8);
                      v_acc = __riscv_vwmacc_vx_i32m4(v_acc, in_vals[6], w6, vl);
                      
                      vint8m1_t vf7 = __riscv_vlse8_v_i8m1(f_base + 7, f_stride, vl8);
                      vint16m2_t w7 = __riscv_vwcvt_x_x_v_i16m2(vf7, vl8);
                      v_acc = __riscv_vwmacc_vx_i32m4(v_acc, in_vals[7], w7, vl);
                    }
  
                    // Remaining channels in pairs
                    for (; ic + 1 < filter_input_depth; ic += 2) {
                      int32_t in_val0 = input_base[ic + 0] + input_offset;
                      int32_t in_val1 = input_base[ic + 1] + input_offset;
                      
                      const int8_t* f_base = filter_data + Offset(filter_shape, out_c, fy, fx, ic);
                      
                      vint8m1_t vf0 = __riscv_vlse8_v_i8m1(f_base + 0, f_stride, vl8);
                      vint16m2_t w0 = __riscv_vwcvt_x_x_v_i16m2(vf0, vl8);
                      v_acc = __riscv_vwmacc_vx_i32m4(v_acc, in_val0, w0, vl);
                      
                      vint8m1_t vf1 = __riscv_vlse8_v_i8m1(f_base + 1, f_stride, vl8);
                      vint16m2_t w1 = __riscv_vwcvt_x_x_v_i16m2(vf1, vl8);
                      v_acc = __riscv_vwmacc_vx_i32m4(v_acc, in_val1, w1, vl);
                    }
  
                    // Final channel
                    if (ic < filter_input_depth) {
                      int32_t in_val = input_base[ic] + input_offset;
                      const int8_t* fptr = filter_data + Offset(filter_shape, out_c, fy, fx, ic);
                      vint8m1_t vf = __riscv_vlse8_v_i8m1(fptr, f_stride, vl8);
                      vint16m2_t w = __riscv_vwcvt_x_x_v_i16m2(vf, vl8);
                      v_acc = __riscv_vwmacc_vx_i32m4(v_acc, in_val, w, vl);
                    }
                  }
                }
                  
                // Quantize and clamp
                VectorizedMultiplyByQuantizedMultiplier(v_acc, &v_acc, vl,
                                                      &output_multiplier[out_c],
                                                      &output_shift[out_c]);
                
                v_acc = __riscv_vadd_vx_i32m4(v_acc, output_offset, vl);
                v_acc = __riscv_vmax_vx_i32m4(v_acc, output_activation_min, vl);
                v_acc = __riscv_vmin_vx_i32m4(v_acc, output_activation_max, vl);
                
                // Convert 32-bit to 16-bit
                vint16m2_t v16 = __riscv_vncvt_x_x_w_i16m2(v_acc, vl);
                
                // Convert 16-bit to 8-bit
                vint8m1_t v8 = __riscv_vncvt_x_x_w_i8m1(v16, vl);
                
                // Store to output
                __riscv_vse8_v_i8m1(output_data + Offset(output_shape, batch, y, x, out_c), v8, vl);
              }
            }
          }
        }
      }
    }
  }
  #endif  // defined(__riscv_vector)
namespace {

TfLiteStatus ConvEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kConvInputTensor);
  const TfLiteEvalTensor* filter =
      tflite::micro::GetEvalInput(context, node, kConvWeightsTensor);
  const TfLiteEvalTensor* bias =
      (NumInputs(node) == 3)
          ? tflite::micro::GetEvalInput(context, node, kConvBiasTensor)
          : nullptr;
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kConvOutputTensor);

  TFLITE_DCHECK(node->builtin_data != nullptr);
  const auto& params =
      *(reinterpret_cast<TfLiteConvParams*>(node->builtin_data));
  TFLITE_DCHECK(node->user_data != nullptr);
  const auto& data = *(static_cast<const OpDataConv*>(node->user_data));

  switch (input->type) {  // Already know in/out types are same.
    case kTfLiteFloat32: {
      tflite::reference_ops::Conv(
          ConvParamsFloat(params, data), tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<float>(input),
          tflite::micro::GetTensorShape(filter),
          tflite::micro::GetTensorData<float>(filter),
          tflite::micro::GetTensorShape(bias),
          tflite::micro::GetOptionalTensorData<float>(bias),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<float>(output),
          tflite::micro::GetTensorShape(nullptr), nullptr);
      break;
    }
    case kTfLiteInt16: {
      if (bias == nullptr || bias->type == kTfLiteInt32) {
        reference_integer_ops::ConvPerChannel(
            ConvParamsQuantized(params, data),
            data.per_channel_output_multiplier, data.per_channel_output_shift,
            tflite::micro::GetTensorShape(input),
            tflite::micro::GetTensorData<int16_t>(input),
            tflite::micro::GetTensorShape(filter),
            tflite::micro::GetTensorData<int8_t>(filter),
            tflite::micro::GetTensorShape(bias),
            tflite::micro::GetOptionalTensorData<std::int32_t>(bias),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int16_t>(output));
      } else if (bias->type == kTfLiteInt64) {
        reference_integer_ops::ConvPerChannel(
            ConvParamsQuantized(params, data),
            data.per_channel_output_multiplier, data.per_channel_output_shift,
            tflite::micro::GetTensorShape(input),
            tflite::micro::GetTensorData<int16_t>(input),
            tflite::micro::GetTensorShape(filter),
            tflite::micro::GetTensorData<int8_t>(filter),
            tflite::micro::GetTensorShape(bias),
            tflite::micro::GetOptionalTensorData<std::int64_t>(bias),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int16_t>(output));
      } else {
        MicroPrintf("Bias type %s (%d) not supported.",
                    TfLiteTypeGetName(bias->type), bias->type);
        return kTfLiteError;
      }
      break;
    }
    case kTfLiteInt8: {
      switch (filter->type) {
        case kTfLiteInt4: {
          int8_t* unpacked_filter_data = static_cast<int8_t*>(
              context->GetScratchBuffer(context, data.filter_buffer_index));
          tflite::tensor_utils::UnpackDenseInt4IntoInt8(
              tflite::micro::GetTensorData<int8_t>(filter),
              tflite::micro::GetTensorShape(filter).FlatSize(),
              unpacked_filter_data);
          
#if defined(__riscv_vector)
          // Use vectorized implementation for int4 weights
          VectorizedConvPerChannel(
              ConvParamsQuantized(params, data),
              data.per_channel_output_multiplier, data.per_channel_output_shift,
              tflite::micro::GetTensorShape(input),
              tflite::micro::GetTensorData<int8_t>(input),
              tflite::micro::GetTensorShape(filter), unpacked_filter_data,
              tflite::micro::GetTensorShape(bias),
              tflite::micro::GetOptionalTensorData<int32_t>(bias),
              tflite::micro::GetTensorShape(output),
              tflite::micro::GetTensorData<int8_t>(output));
#else
          // Fallback to reference implementation
          reference_integer_ops::ConvPerChannel(
              ConvParamsQuantized(params, data),
              data.per_channel_output_multiplier, data.per_channel_output_shift,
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
          // Use vectorized implementation for int8 weights
          VectorizedConvPerChannel(
              ConvParamsQuantized(params, data),
              data.per_channel_output_multiplier, data.per_channel_output_shift,
              tflite::micro::GetTensorShape(input),
              tflite::micro::GetTensorData<int8_t>(input),
              tflite::micro::GetTensorShape(filter),
              tflite::micro::GetTensorData<int8_t>(filter),
              tflite::micro::GetTensorShape(bias),
              tflite::micro::GetOptionalTensorData<int32_t>(bias),
              tflite::micro::GetTensorShape(output),
              tflite::micro::GetTensorData<int8_t>(output));
#else
          // Fallback to reference implementation
          reference_integer_ops::ConvPerChannel(
              ConvParamsQuantized(params, data),
              data.per_channel_output_multiplier, data.per_channel_output_shift,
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
        default:
          MicroPrintf("Weight type %s (%d) not supported.",
                      TfLiteTypeGetName(filter->type), filter->type);
          return kTfLiteError;
      }
      break;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.", TfLiteTypeGetName(input->type),
                  input->type);
      return kTfLiteError;
  }
  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_CONV_2D() {
  return tflite::micro::RegisterOp(ConvInit, ConvPrepare, ConvEval);
}

}  // namespace tflite
