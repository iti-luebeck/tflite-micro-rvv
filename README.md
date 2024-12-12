# MLPerf Tiny Benchmark for RISC-V MCUs

This project implements the MLPerf Tiny Benchmark specifically for RISC-V microcontrollers (MCUs). It is located in the `examples` folder of the [TensorFlow Lite Micro (TFLite Micro)](https://github.com/tensorflow/tflite-micro) repository and serves as a foundation for benchmarking machine learning models on resource-constrained devices.

## Overview

### Ready-to-Use Repository

This repository is pre-configured and ready to use as is. The steps described below serve as a detailed guide on how to set up and configure the repository from scratch if needed. Please refer to the "Important Note" section for the correct usage of the model name when running the benchmark.

### Important Note

In this repository, the `model_directory` and the name of the model are set to `mlperf_tiny_riscv`. Please ensure consistency when referencing these names throughout the setup and build process.

MLPerf Tiny is a benchmark designed for machine learning on embedded systems. This repository extends the MLPerf Tiny Benchmark for execution on RISC-V MCUs using the TFLite Micro framework.

### Key Features
- Customization of the benchmark for RISC-V architectures.
- Utilization of [TFLite Micro](https://github.com/tensorflow/tflite-micro) for machine learning on embedded systems.
- Compatibility with Spike (the RISC-V simulator) and the RISC-V Proxy Kernel and Boot Loader.

## Prerequisites

Ensure the following tools and dependencies are installed:

- [RISC-V Toolchain](https://github.com/riscv/riscv-gnu-toolchain)
- [TensorFlow Lite Micro](https://github.com/tensorflow/tflite-micro)
- [Spike (RISC-V Simulator)](https://github.com/riscv-software-src/riscv-isa-sim)
- [RISC-V Proxy Kernel and Boot Loader](https://github.com/riscv-software-src/riscv-pk)

## Installation

### Clone the Repository

```bash
# Clone the TFLite Micro repository
$ git clone https://github.com/tensorflow/tflite-micro.git

# Navigate to the repository and copy the benchmark files
$ cd tflite-micro
$ cp -r <path-to-this-repo> examples/mlperf_tiny_riscv
```

### Install Dependencies

Follow the installation guides in the respective repositories to set up the RISC-V Toolchain and Spike Simulator:
- [RISC-V Toolchain Installation](https://github.com/riscv/riscv-gnu-toolchain#installation)
- [Spike Simulator Installation](https://github.com/riscv-software-src/riscv-isa-sim#installation)
- [RISC-V Proxy Kernel Installation](https://github.com/riscv-software-src/riscv-pk)

## Model Preparation and Integration

### 1. Creating the **.tflite** File

To generate the `.tflite` file, use an appropriate script or notebook, such as a Jupyter notebook, or use a pre-trained model. Save the file in the model directory at:

```
../tflite-micro/tensorflow/lite/micro/examples/<model_directory>
```

### 2. Convert the **.tflite** File to a C Array with xxd

The `.tflite` file must be converted into a C array using the `xxd` tool:

```bash
xxd -i <name>.tflite > <name>_data.cc
```

**Note**: Save the resulting file at:

```
../tflite-micro/tensorflow/lite/micro/examples/<model_directory>/<name>_data.cc
```

### 3. Create the Corresponding Header File

Create a header file with the following content:

```c
#ifndef <NAME>_DATA_H_
#define <NAME>_DATA_H_

extern const unsigned char <name>_tflite[];
extern const unsigned int <name>_tflite_len;

#endif  // <NAME>_DATA_H_
```

**Note**: Save the header file at:

```
../tflite-micro/tensorflow/lite/micro/examples/<model_directory>/<name>_data.h
```

## Build Instructions

### Modify the Makefile

Open the Makefile located at:

```
../tflite-micro/tensorflow/lite/micro/tools/make/Makefile
```

If needed, update the path to `TENSORFLOW_ROOT`:

```make
# Root directory of TensorFlow
TENSORFLOW_ROOT := ../tflite-micro/
```

This adjustment is only necessary if the current path is incorrect.

### RISC-V (RV64) Simulator Makefile Adjustments

Locate the file at:

```
../tflite-micro/tensorflow/lite/micro/tools/make/targets/riscv_isa_sim_makefile.inc
```

Modify `TARGET_ARCH`, `RISCV_ARCH`, and `RISCV_ABI` to ensure compatibility with the 64-bit toolchain.

### Makefile.inc for the Model

Locate the file at:

```
../tflite-micro/tensorflow/lite/micro/examples/<model_directory>/Makefile.inc
```

In this file, specify the directories containing the source files, the generated C++ source file, the header file, and set the desired name for the final binary file.

### The `main.cc` File

This file contains the execution code for the model. For more details, please refer to the comments within the code.

**Note**: The file can be found at:

```
../tflite-micro/tensorflow/lite/micro/examples/<model_directory>/main.cc
```

### Start Compilation

Run the following command to start the compilation process (for faster execution, you can use the `-j$(nproc)` flag to parallelize the build process):

```bash
make -f ../tflite-micro/tensorflow/lite/micro/tools/make/Makefile TARGET=riscv_isa_sim <model_name>
```

- `TARGET=` specifies our RISC-V (RV64) architecture.
- `<model_name>` is defined in `Makefile.inc` and must be used exactly as specified in the command.

## Running the Benchmark

### Run the Benchmark

Run the executable using the Spike simulator. The compiled binary file will be located in `gen/riscv_isa_sim_x86_64_default_gcc/bin` after the build process. It is recommended to copy this binary file to the `examples` folder for easier access and organization.

```bash
spike pk <binary_file> Sample/<sample_file>.bin
```

### Available Commands

#### Display Help

```bash
echo "help" > commands.txt | spike pk <binary_file> Sample/<sample_file>.bin < commands.txt
```

#### Perform Inference

The `infer` command runs the benchmark with a specified number of iterations and warm-ups.

```bash
echo "infer <num_iterations> <num_warmups>" > commands.txt | spike pk <binary_file> Sample/<sample_file>.bin < commands.txt
```

Example:

```bash
echo "infer 1 0" > commands.txt | spike pk <binary_file> Sample/<sample_file>.bin < commands.txt
```

![Result of the infer command execution](docs/assets/infer_command_output.png)

### Additional Notes

- The `conv_pic2bin.py` script converts images into binary files so they can be read by the model.
- Ensure Spike, PK, and the RISC-V GNU toolchain are compiled and fully operational before proceeding.

## Known Limitation

- UART control in Spike Simulator during runtime is not yet supported. As a result, you must use the `commands.txt` file as an intermediary to input commands.

