# This is a placeholder include file for RISC-V vector optimizations
# No additional libraries are required at this time

# RISC-V vector extension kernels don't require additional third-party libraries
THIRD_PARTY_CC_SRCS +=
THIRD_PARTY_CC_HDRS +=
THIRD_PARTY_KERNEL_CC_SRCS +=

# Include paths for RISC-V vector extensions
INCLUDES += -I$(TENSORFLOW_ROOT)tensorflow/lite/micro/kernels/riscv_vector