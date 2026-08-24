# Copyright 2025 Ahmed Mahmoudi, Christopher Horn, Saleh Mulhem, Rainer Buchty,
# Mladen Berekovic, Rolf Meyer. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =============================================================================

# Settings for RISCV 64-bit toolchain.
TARGET_ARCH := riscv64
TARGET_TOOLCHAIN_PREFIX := riscv64-unknown-linux-musl-

RISCV_ARCH := rv64imafdcv # comment 'v' for vector extension deactivation
RISCV_ABI := lp64d
RISCV_CODE_MODEL := medany

# Set the optimized kernel directory for RISC-V vector extensions
OPTIMIZED_KERNEL_DIR := riscv_vector

# Set the optimized kernel directory for RISC-V vector extensions
OPTIMIZED_KERNEL_DIR := riscv_vector

# Allow additional flags on the command line for debugging.
# Flag for the big core to compute the timestamp with rdcycle in submitter_implemented.cc
# Enable RISC-V vector extension
RISCV_EXTRA_CFLAGS += \
  -DBIG_CORE \
  -D__riscv_vector  # Enable vector handcrafted kernels, comment to disable with commenting also OPTIMIZED_KERNEL_DIR
# Enable RISC-V vector extension
RISCV_EXTRA_CFLAGS += \
  -DBIG_CORE \
  -D__riscv_vector  # Enable vector handcrafted kernels, comment to disable with commenting also OPTIMIZED_KERNEL_DIR
  
#  change the path for the available toolchain - newlib toolchain - remove comment to use
# TARGET_DEFAULT_TOOLCHAIN_ROOT := $(TENSORFLOW_ROOT)/../toolchain/riscv64-elf-ubuntu-22.04-gcc/riscv/bin/

#  change the path for the available toolchain - musl toolchain - remove comment to use 
TARGET_DEFAULT_TOOLCHAIN_ROOT := $(TENSORFLOW_ROOT)/../toolchain/riscv64-musl-ubuntu-22.04-gcc/riscv/bin/


TARGET_TOOLCHAIN_ROOT := $(TARGET_DEFAULT_TOOLCHAIN_ROOT)
ifeq ($(TARGET_TOOLCHAIN_ROOT), $(TARGET_DEFAULT_TOOLCHAIN_ROOT))
  $(eval $(call add_third_party_download,$(RISCV_TOOLCHAIN_URL),$(RISCV_TOOLCHAIN_MD5),riscv_toolchain,))
endif

export PATH := $(TARGET_TOOLCHAIN_ROOT):$(PATH)

PLATFORM_FLAGS = \
  -march=$(RISCV_ARCH) \
  -mabi=$(RISCV_ABI) \
  -mcmodel=$(RISCV_CODE_MODEL) \
  -mexplicit-relocs \
  -funsigned-char \
  -fno-delete-null-pointer-checks \
  -fomit-frame-pointer \
  -DTF_LITE_MCU_DEBUG_LOG \
  -DTF_LITE_USE_GLOBAL_CMATH_FUNCTIONS

CXXFLAGS += $(PLATFORM_FLAGS) \
  -fpermissive \
#  -ftree-vectorize \
#  -ftree-loop-vectorize \
  -funroll-loops \
  -fno-use-cxa-atexit \
  -DTF_LITE_USE_GLOBAL_MIN \
  -DTF_LITE_USE_GLOBAL_MAX

CCFLAGS += $(PLATFORM_FLAGS)

BUILD_TYPE := micro

#LDFLAGS += --specs=nano.specs
LDFLAGS := $(filter-out --specs=nano.specs,$(LDFLAGS))

$(info PLATFORM_FLAGS: $(PLATFORM_FLAGS))
$(info LDFLAGS: $(LDFLAGS))

# See http://b/158651472 for why memory arena threshold test is disabled.
EXCLUDED_TESTS := \
  $(TENSORFLOW_ROOT)tensorflow/lite/micro/memory_arena_threshold_test.cc

MICROLITE_TEST_SRCS := $(filter-out $(EXCLUDED_TESTS), $(MICROLITE_TEST_SRCS))

CCFLAGS += $(RISCV_EXTRA_CFLAGS)
CXXFLAGS += $(RISCV_EXTRA_CFLAGS)

# This disables the "linker relaxation" optimization, which produced incorrect code.
# TODO(b/279805615): Check whether this is fixed in newer versions of the toolchain.
LDFLAGS += -mno-relax

