// Include the C standard I/O library for basic file operations
// Used for opening, reading, and closing files (e.g., `fopen`, `fread`, `fclose`).
#include <cstdio>

// Include the TensorFlow Lite Micro Interpreter library
// Provides the `MicroInterpreter` class to load the model, allocate tensors,
// and execute inference on embedded devices.
#include "tensorflow/lite/micro/micro_interpreter.h"

// Include the TensorFlow Lite Micro logging utility
// Provides lightweight logging (`MicroPrintf`) for debugging on microcontrollers
// where standard logging (e.g., `printf`) may not be efficient or available.
#include "tensorflow/lite/micro/micro_log.h"

// Include the TensorFlow Lite Micro mutable operator resolver
// Used to define and register the operators (e.g., `CONV_2D`, `SOFTMAX`)
// required by the model. This resolver allows you to customize which operations are included.
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

// Include the TensorFlow Lite schema definitions
// Provides definitions for the FlatBuffer model structure (e.g., tensors, operators).
// Used to parse and validate the `.tflite` model in memory.
#include "tensorflow/lite/schema/schema_generated.h"

// Include the model header file, which contains the C array representation of the TFLite model
#include "tensorflow/lite/micro/examples/tflm_model/tf_lite_model_mnist_int8_data.h"

namespace {

// Define the size of the operator resolver (number of operators used in the model)
constexpr int kOpResolverSize = 4;
// Create a type alias for the operator resolver
using ModelOpResolver = tflite::MicroMutableOpResolver<kOpResolverSize>;

// Function to register all operators used by the model
TfLiteStatus RegisterOps(ModelOpResolver& op_resolver) {
  TF_LITE_ENSURE_STATUS(op_resolver.AddQuantize());        // Add the Quantize operator
  TF_LITE_ENSURE_STATUS(op_resolver.AddReshape());         // Add the Reshape operator
  TF_LITE_ENSURE_STATUS(op_resolver.AddFullyConnected());  // Add the Fully Connected operator
  TF_LITE_ENSURE_STATUS(op_resolver.AddSoftmax());         // Add the Softmax operator
  return kTfLiteOk;  // Return success
}

}  // namespace

int main(int argc, char* argv[]) {
  // Check if the program was called with an input data file
  if (argc < 2) {
    MicroPrintf("Usage: tflm_model <input_data_file>");
    return 1;  // Exit with error if no input file is provided
  }

  constexpr int input_data_size = 784; // Define the size of the input data (28x28 for MNIST images)
  uint8_t input_data[input_data_size] = {0};  // Create an array to store the input data

  // Open the input file in binary read mode
  FILE* file = fopen(argv[1], "rb");
  if (!file) {  // Check if the file was successfully opened
    MicroPrintf("Failed to open input file.");
    return 1;
  }
  fread(input_data, sizeof(uint8_t), input_data_size, file);  // Read input data into the array
  fclose(file);  // Close the file

  const tflite::Model* model = ::tflite::GetModel(tf_lite_model_mnist_int8_tflite);  // Load the model from the C array
  if (model->version() != TFLITE_SCHEMA_VERSION) {  // Check model compatibility
    MicroPrintf("Model schema version is not supported.");
    return 1;
  }

  ModelOpResolver op_resolver;  // Create an operator resolver
  if (RegisterOps(op_resolver) != kTfLiteOk) {  // Register the required operators
    MicroPrintf("Failed to register ops.");
    return 1;
  }

  constexpr int kTensorArenaSize = 20 * 1024;  // Define the size of the tensor arena (20 KB)
  uint8_t tensor_arena[kTensorArenaSize];  // Create the tensor arena in static memory
  tflite::MicroInterpreter interpreter(model, op_resolver, tensor_arena, kTensorArenaSize);  // Initialize the interpreter

  if (interpreter.AllocateTensors() != kTfLiteOk) {  // Allocate memory for tensors
    MicroPrintf("AllocateTensors() failed");
    return 1;
  }

  TfLiteTensor* input = interpreter.input(0);  // Get a pointer to the input tensor
  for (size_t i = 0; i < input->bytes; ++i) {  // Copy the input data into the tensor
    input->data.uint8[i] = input_data[i];
  }

  if (interpreter.Invoke() != kTfLiteOk) {  // Run inference
    MicroPrintf("Invoke failed.");
    return 1;
  }

  TfLiteTensor* output = interpreter.output(0);  // Get the output tensor
  int max_index = 0;  // Variable to store the index of the predicted class
  uint8_t max_value = 0;  // Variable to store the maximum output value
  for (int i = 0; i < output->dims->data[1]; i++) {  // Iterate over the output tensor
    if (output->data.uint8[i] > max_value) {  // Find the index with the maximum value
      max_value = output->data.uint8[i];
      max_index = i;
    }
  }

  MicroPrintf("Predicted number: %d", max_index);  // Print the predicted class
  return 0;  // Exit the program
}
