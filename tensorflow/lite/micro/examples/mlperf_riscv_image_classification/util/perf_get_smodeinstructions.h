#ifndef PERF_UTILS_H
#define PERF_UTILS_H

#include <stdint.h>

// Function to get the cycle count from the CPU
uint64_t perf_get_smodecycles(void);
// Function to get the instruction count from the minstret register
uint64_t perf_get_smodeinstret(void);

#endif // PERF_UTILS_H

