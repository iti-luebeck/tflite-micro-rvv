### 1. Creating the **.tflite** File

To generate the `tf_lite_model_mnist_int8.tflite` file, run the `TFLM_Model.ipynb` notebook in Google Colab.
Make sure to create the `tflm_model` directory first if it does not already exist, then save the resulting file in the model directory at:
Save the resulting file in the model directory at:

```
../tflite-micro/tensorflow/lite/micro/examples/tflm_model
```

### 2. Convert the **.tflite** File to a C Array with xxd

The `.tflite` file must be converted into a C array using the `xxd` tool:

```
xxd -i tf_lite_model_mnist_int8.tflite > tf_lite_model_mnist_int8_data.cc
```

**Note**: Save the resulting file at:

```
../tflite-micro/tensorflow/lite/micro/examples/tflm_model/tf_lite_model_mnist_int8_data.cc
```

### 3. Create the Corresponding Header File

Create a header file with the following content:

```c
#ifndef TF_LITE_MODEL_MNIST_INT8_DATA_H_
#define TF_LITE_MODEL_MNIST_INT8_DATA_H_

extern const unsigned char tf_lite_model_mnist_int8_tflite[];
extern const unsigned int tf_lite_model_mnist_int8_tflite_len;

#endif  // TF_LITE_MODEL_MNIST_INT8_DATA_H_
```

**Note**: Save the header file at:

```
../tflite-micro/tensorflow/lite/micro/examples/tflm_model/tf_lite_model_mnist_int8_data.h
```

### 4. Modify the Makefile

Open the Makefile located at:

../tflite-micro/tensorflow/lite/micro/tools/make/Makefile

If needed, update the path to TENSORFLOW_ROOT:

```make
# Root directory of TensorFlow
TENSORFLOW_ROOT := ../tflite-micro/
```

This adjustment is only necessary if the current path is incorrect

### 5. RISC-V (RV64) Simulator Makefile Adjustments

Locate the file at:

```
../tflite-micro/tensorflow/lite/micro/tools/make/targets/riscv_isa_sim_makefile.inc
```

Modify `TARGET_ARCH`, `RISCV_ARCH`, and `RISCV_ABI` to ensure compatibility with the 64-bit toolchain.

### 6. Makefile.inc for the Model

Locate the file at:

```
../tflite-micro/tensorflow/lite/micro/examples/tflm_model/Makefile.inc
```

In this file, specify the directories containing the source files, the generated C++ source file, the header file, and set the desired name for the final binary file.

### 7. The `main.cc` File

This file contains the execution code for the model. For more details, please refer to the comments within the code.

**Note**: The file can be found at:

```
../tflite-micro/tensorflow/lite/micro/examples/tflm_model/main.cc
```

### 8. Start Compilation

Run the following command to start the compilation process:

```sh
make -f ../tflite-micro/tensorflow/lite/micro/tools/make/Makefile TARGET=riscv_isa_sim tf_lite_model_mnist_int8
```

- `TARGET=` specifies our RISC-V (RV64) architecture.
- `tf_lite_model_mnist_int8` is defined in `Makefile.inc` and must be used exactly as specified in the command.

### 9. Test the Model in the Simulator

Run the following command to execute the model in the Spike Simulator using a sample image:

```sh
spike pk tflm_model Sample/sample0.bin
```

This will run the model in the Spike Simulator with the image located in the `Sample` folder.

### 10. Additional Notes

- The `conv_pic2bin.py` script converts images into binary files so they can be read by the model.
- The files `TFLM_Model.ipynb` and `tflm_model.py` are the notebooks from Google Colab.
- Make sure Spike, PK, and the RISC-V GNU toolchain are compiled and fully operational before proceeding.


