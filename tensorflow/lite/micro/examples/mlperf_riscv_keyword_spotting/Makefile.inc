# Example name for the target binary
TFLM_MODEL_NAME := mlperf_riscv_keyword_spotting

# Include paths
TFLM_MODEL_INCLUDES := \
  -I$(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting \
  -I$(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/kws \
  -I$(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/api \
  -I$(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/util

# Source files for the example
TFLM_MODEL_SRCS := \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/main.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/submitter_implemented.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/api/internally_implemented.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/kws/kws_model_data.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/kws/kws_input_data.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/kws/kws_model_settings.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/util/perf_get_smodeinstructions.cc

# Header files
TFLM_MODEL_HEADERS := \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/submitter_implemented.h \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/api/internally_implemented.h \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/kws/kws_model_data.h \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/kws/kws_input_data.h \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/kws/kws_model_settings.h \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/util/perf_get_smodeinstructions.h

# Object files
TFLM_MODEL_OBJS := \
  $(GENDIR)obj/mlperf_riscv_keyword_spotting/main.o \
  $(GENDIR)obj/mlperf_riscv_keyword_spotting/submitter_implemented.o \
  $(GENDIR)obj/mlperf_riscv_keyword_spotting/api/internally_implemented.o \
  $(GENDIR)obj/mlperf_riscv_keyword_spotting/kws/kws_model_data.o \
  $(GENDIR)obj/mlperf_riscv_keyword_spotting/kws/kws_input_data.h \
  $(GENDIR)obj/mlperf_riscv_keyword_spotting/kws/kws_model_settings.o \
  $(GENDIR)obj/mlperf_riscv_keyword_spotting/util/perf_get_smodeinstructions.o

# Rule for .o files
$(GENDIR)obj/mlperf_riscv_keyword_spotting/%.o: $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_keyword_spotting/%.cc
	@echo "Building $@ from $<"
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(CORE_OPTIMIZATION_LEVEL) $(INCLUDES) -c $< -o $@

# Debugging paths
objects_keyword_spotting: $(TFLM_MODEL_OBJS)
	@echo "GENDIR: $(GENDIR)"
	@echo "Object files created: $(TFLM_MODEL_OBJS)"

# Generate the standalone binary using the specified target name and source files
$(eval $(call microlite_test,$(TFLM_MODEL_NAME),$(TFLM_MODEL_SRCS),))

# Custom Makefile rules to list the source and header files used in the example

# Prints all source files (including generated ones) for the example
list_mlperf_riscv_keyword_spotting_example_sources:
	@echo $(TFLM_MODEL_SRCS)

# Prints all header files for the example
list_mlperf_riscv_keyword_spotting_example_headers:
	@echo $(TFLM_MODEL_HEADERS)
