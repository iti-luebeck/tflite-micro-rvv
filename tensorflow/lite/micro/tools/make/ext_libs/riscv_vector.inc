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

# This is a placeholder include file for RISC-V vector optimizations
# No additional libraries are required at this time

# RISC-V vector extension kernels don't require additional third-party libraries
THIRD_PARTY_CC_SRCS +=
THIRD_PARTY_CC_HDRS +=
THIRD_PARTY_KERNEL_CC_SRCS +=

# Include paths for RISC-V vector extensions
INCLUDES += -I$(TENSORFLOW_ROOT)tensorflow/lite/micro/kernels/riscv_vector