# Example name for the target binary
TFLM_MODEL_NAME := mlperf_riscv_person_detection

# Include paths
TFLM_MODEL_INCLUDES := \
  -I$(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection \
  -I$(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/vww \
  -I$(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/api \
  -I$(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/util

# Source files for the example
TFLM_MODEL_SRCS := \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/main.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/submitter_implemented.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/api/internally_implemented.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/vww/vww_model_data.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/vww/vww_model_settings.cc \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/util/perf_get_smodeinstructions.cc

# Header files
TFLM_MODEL_HEADERS := \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/api/submitter_implemented.h \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/api/internally_implemented.h \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/vww/vww_model_data.h \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/vww/vww_model_settings.h \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/util/perf_get_smodeinstructions.h

# Object files
TFLM_MODEL_OBJS := \
  $(GENDIR)obj/mlperf_riscv_person_detection/main.o \
  $(GENDIR)obj/mlperf_riscv_person_detection/submitter_implemented.o \
  $(GENDIR)obj/mlperf_riscv_person_detection/api/internally_implemented.o \
  $(GENDIR)obj/mlperf_riscv_person_detection/vww/vww_model_data.o \
  $(GENDIR)obj/mlperf_riscv_person_detection/vww/vww_model_settings.o \
  $(GENDIR)obj/mlperf_riscv_person_detection/util/perf_get_smodeinstructions.o

# Rule for .o files
$(GENDIR)obj/mlperf_riscv_person_detection/%.o: $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/mlperf_riscv_person_detection/%.cc
	@echo "Building $@ from $<"
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(CORE_OPTIMIZATION_LEVEL) $(INCLUDES) -c $< -o $@

# Debugging paths
objects_person_detection: $(TFLM_MODEL_OBJS)
	@echo "GENDIR: $(GENDIR)"
	@echo "Object files created: $(TFLM_MODEL_OBJS)"

# Generate the standalone binary using the specified target name and source files
$(eval $(call microlite_test,$(TFLM_MODEL_NAME),$(TFLM_MODEL_SRCS),))

# Custom Makefile rules to list the source and header files used in the example

# Prints all source files (including generated ones) for the example
list_mlperf_riscv_person_detection_example_sources:
	@echo $(TFLM_MODEL_SRCS)

# Prints all header files for the example
list_mlperf_riscv_person_detection_example_headers:
	@echo $(TFLM_MODEL_HEADERS)
