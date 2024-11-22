# Example name for the target binary
TFLM_MODEL_NAME := tf_lite_model_mnist_int8

# Source files for the example
TFLM_MODEL_SRCS := \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/tflm_model/main.cc

# Generated C++ source file that includes the serialized model as a C array
TFLM_MODEL_GENERATED_SRCS := \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/tflm_model/tf_lite_model_mnist_int8_data.cc

# Generated header file corresponding to the C array representation of the model
TFLM_MODEL_GENERATED_HDRS := \
  $(TENSORFLOW_ROOT)/tensorflow/lite/micro/examples/tflm_model/tf_lite_model_mnist_int8_data.h

# Add the generated model sources to the main source files for the example
TFLM_MODEL_SRCS += $(TFLM_MODEL_GENERATED_SRCS)

# Generate the standalone binary using the specified target name and source files
$(eval $(call microlite_test,$(TFLM_MODEL_NAME),$(TFLM_MODEL_SRCS),))

# Custom Makefile rules to list the source and header files used in the example

# Prints all source files (including generated ones) for the example
list_tflm_model_example_sources:
	@echo $(TFLM_MODEL_SRCS)

# Prints all header files (including generated ones) for the example
list_tflm_model_example_headers:
	@echo $(TFLM_MODEL_HEADERS) $(TFLM_MODEL_GENERATED_HDRS)
