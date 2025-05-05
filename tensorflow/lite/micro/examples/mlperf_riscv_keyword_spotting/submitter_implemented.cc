/*
Copyright 2020 EEMBC and The MLPerf Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

This file reflects a modified version of th_lib from EEMBC. The reporting logic
in th_results is copied from the original in EEMBC.
==============================================================================*/
/// \file
/// \brief C++ implementations of submitter_implemented.h

#include "api/submitter_implemented.h"
#include "api/internally_implemented.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <time.h>

#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/tflite_bridge/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "util/quantization_helpers.h"
#include "util/tf_micro_model_runner.h"
#include "util/perf_get_smodeinstructions.h"
#include "kws/kws_model_data.h"
#include "kws/kws_model_settings.h"
#include "kws/kws_input_data.h"

// Define the tensor arena size and allocate memory
constexpr int kTensorArenaSize = 200 * 1024;
uint8_t tensor_arena[kTensorArenaSize];

tflite::MicroModelRunner<int8_t, int8_t, 6> *runner;

uint8_t original_data[MAX_DB_INPUT_SIZE]; // Platz für die Originaldaten

/// \brief Initialisiert Eingabedaten aus einer eingebetteten Quelle
void th_initialize_input_data() {
  // Nutze die extern definierten Eingabedaten aus kws_inputs.h
  extern const int8_t g_kws_inputs[kNumKwsTestInputs][kKwsInputSize];

  // Falls mehrere Testeingaben existieren, wähle die erste
  const uint8_t* embedded_data = reinterpret_cast<const uint8_t*>(g_kws_inputs[0]);
  const size_t embedded_size = kKwsInputSize;

  // Prüfen, ob die eingebetteten Daten die erwartete Größe haben
  if (embedded_size != kKwsInputSize) {
    printf("Warnung: Eingabedaten haben %zu Bytes, erwartet %d.\n", embedded_size, kKwsInputSize);
    return;
  }

  // Daten in original_data und gp_buff kopieren
  memcpy(original_data, embedded_data, embedded_size);
  memcpy(gp_buff, embedded_data, kKwsInputSize);
  g_buff_pos = kKwsInputSize; // Pufferposition auf Eingabedaten setzen
}

void reset_inference_data() {
    memcpy(gp_buff, original_data, MAX_DB_INPUT_SIZE);
}

// Implement this method to prepare for inference and preprocess inputs.
void th_load_tensor() {
  int8_t input[kKwsInputSize];


  size_t bytes = ee_get_buffer(reinterpret_cast<uint8_t *>(input),
                               kKwsInputSize * sizeof(int8_t));
  if (bytes / sizeof(int8_t) != kKwsInputSize) {
    th_printf("Input db has %d elemented, expected %d\n", bytes / sizeof(int8_t),
              kKwsInputSize);
    return;
  }
  runner->SetInput(input);
}

// Add to this method to return real inference results.
void th_results() {
  /**
   * The results need to be printed back in exactly this format; if easier
   * to just modify this loop than copy to results[] above, do that.
   */
  th_printf("m-results-[");
  int kCategoryCount = 12;

  for (size_t i = 0; i < static_cast<size_t>(kCategoryCount); i++) {
    float converted =
        DequantizeInt8ToFloat(runner->GetOutput()[i], runner->output_scale(),
                              runner->output_zero_point());

	// Some platforms don't implement floating point formatting.
    th_printf("0.%d", static_cast<int>(converted * 10));
    th_printf("%d", static_cast<int>(converted * 100) % 10);
    th_printf("%d", static_cast<int>(converted * 1000) % 10);

    if (i < static_cast<size_t>(kCategoryCount - 1)) {
      th_printf(",");
    }
  }
  th_printf("]\r\n");
}

// Implement this method with the logic to perform one inference cycle.
void th_infer() { runner->Invoke(); }

/// \brief optional API.
void th_final_initialize(void) {
  static tflite::MicroMutableOpResolver<6> resolver;
  resolver.AddFullyConnected();
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddReshape();
  resolver.AddSoftmax();
  resolver.AddAveragePool2D();

  static tflite::MicroModelRunner<int8_t, int8_t, 6> model_runner(
         g_kws_model_data, resolver, tensor_arena, kTensorArenaSize);
  runner = &model_runner;
  // Print whether vector extensions are detected
  #if defined(__riscv_vector)
    th_printf("RISC-V Vector extensions detected\n");
  #else
    th_printf("RISC-V Vector extensions NOT detected\n");
  #endif
}

void th_pre() {}
void th_post() {}

void th_command_ready(char volatile *p_command) {
  p_command = p_command;
  ee_serial_command_parser_callback((char *)p_command);
}

// th_libc implementations.
int th_strncmp(const char *str1, const char *str2, size_t n) {
  return strncmp(str1, str2, n);
}

char *th_strncpy(char *dest, const char *src, size_t n) {
  return strncpy(dest, src, n);
}

size_t th_strnlen(const char *str, size_t maxlen) {
    const char *end = (const char *)memchr(str, '\0', maxlen);
    return end ? (size_t)(end - str) : maxlen;
}
/*
  size_t th_strnlen(const char *str, size_t maxlen) {
  return strnlen(str, maxlen);
}
*/

char *th_strcat(char *dest, const char *src) { return strcat(dest, src); }

char *th_strtok(char *str1, const char *sep) { return strtok(str1, sep); }

int th_atoi(const char *str) { return atoi(str); }

void *th_memset(void *b, int c, size_t len) { return memset(b, c, len); }

void *th_memcpy(void *dst, const void *src, size_t n) {
  return memcpy(dst, src, n);
}

/* N.B.: Many embedded *printf SDKs do not support all format specifiers. */
int th_vprintf(const char *format, va_list ap) { return vprintf(format, ap); }
void th_printf(const char *p_fmt, ...) {
  va_list args;
  va_start(args, p_fmt);
  (void)th_vprintf(p_fmt, args); /* ignore return */
  va_end(args);
}

char th_getchar() { return getchar(); }


void th_serialport_initialize(void) {
//# if EE_CFG_ENERGY_MODE==1
//  pc.baud(9600);
//# else
//  pc.baud(115200);
//# endif
}

/*
void th_timestamp(void) {
# if EE_CFG_ENERGY_MODE==1
  timestampPin = 0;
  for (int i=0; i<100'000; ++i) {
    asm("nop");
  }
  timestampPin = 1;
# else
  unsigned long microSeconds = 0ul;
  // USER CODE 2 BEGIN 
  microSeconds = us_ticker_read();
  // USER CODE 2 END
  // This message must NOT be changed.
  th_printf(EE_MSG_TIMESTAMP, microSeconds);
# endif  
}
*/

unsigned long th_timestamp(void) {
# if EE_CFG_ENERGY_MODE==1
    timestampPin = 0;
    for (int i = 0; i < 100000; ++i) {
        asm("nop");
    }
    timestampPin = 1;
    return 0;
# else
    unsigned long microSeconds = 0ul;

    // RISC-V Bare-Metal (Use perf_get_smodecycles())
    [[maybe_unused]] uint64_t cycles = perf_get_smodecycles();
    [[maybe_unused]] uint64_t cpu_freq;
    
    #if defined(BIG_CORE)
        cpu_freq = 1600000000UL;  // 1.6 GHz (Big Core)
        microSeconds = (cycles * 1000000UL) / cpu_freq;
    #elif defined(SMALL_CORE)
        cpu_freq = 800000000UL;  // 800 MHz (Small Core)
        microSeconds = (cycles * 1000000UL) / cpu_freq;
    // MUSL Environment
    #elif defined(MUSL_ENV)
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        microSeconds = (ts.tv_sec * 1000000UL) + (ts.tv_nsec / 1000);
    #elif defined(ELF_ENV)
        // Verwende C++ std::chrono für präzise Zeitmessung
        auto now = std::chrono::steady_clock::now().time_since_epoch();
        microSeconds = (unsigned long)std::chrono::duration_cast<std::chrono::microseconds>(now).count();
    // If No Valid Time Source, Show Error
    #else
        #error "No valid time source for this target!"
    #endif

    // Print the timestamp (for debugging) - Use correct format specifier
    th_printf(EE_MSG_TIMESTAMP, microSeconds);
    return microSeconds;
# endif
}

void th_timestamp_initialize(void) {
  /* USER CODE 1 BEGIN */
  // Setting up BOTH perf and energy here
  /* USER CODE 1 END */
  /* This message must NOT be changed. */
  th_printf(EE_MSG_TIMESTAMP_MODE);
  /* Always call the timestamp on initialize so that the open-drain output
     is set to "1" (so that we catch a falling edge) */
  th_timestamp();
}
