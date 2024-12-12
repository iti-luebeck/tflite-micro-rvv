# Example name for the target binary
TFLM_MODEL_NAME := mlperf_tiny_riscv

# Include paths
TFLM_MODEL_INCLUDES := \
  -I$(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_tiny_riscv \
  -I$(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_tiny_riscv/ic \
  -I$(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_tiny_riscv/api \
  -I$(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_tiny_riscv/util

# Source files for the example
TFLM_MODEL_SRCS := \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_tiny_riscv/main.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_tiny_riscv/submitter_implemented.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_tiny_riscv/api/internally_implemented.cc

# Additional source files (e.g., model and utility code)
TFLM_MODEL_SRCS += \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_tiny_riscv/ic/ic_model_quant_data.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_tiny_riscv/ic/ic_model_settings.cc

# Header files
TFLM_MODEL_HEADERS := \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_tiny_riscv/api/submitter_implemented.h \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_tiny_riscv/api/internally_implemented.h \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_tiny_riscv/ic/ic_model_quant_data.h \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_tiny_riscv/ic/ic_model_settings.h

# Generate the standalone binary using the specified target name and source files
$(eval $(call microlite_test,$(TFLM_MODEL_NAME),$(TFLM_MODEL_SRCS),))

# Custom Makefile rules to list the source and header files used in the example

# Prints all source files (including generated ones) for the example
list_mlperf_tiny_riscv_example_sources:
	@echo $(TFLM_MODEL_SRCS)

# Prints all header files for the example
list_mlperf_tiny_riscv_example_headers:
	@echo $(TFLM_MODEL_HEADERS)
