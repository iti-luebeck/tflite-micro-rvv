#include "perf_get_smodeinstructions.h"
// https://developer.canaan-creative.com/k230/en/dev/02_applications/tutorials/K230_Boot_Optimization_Guide.html#
// Reads the current cycle count from the RISC-V CPU
uint64_t perf_get_smodecycles(void) {
    uint64_t cnt;
    __asm__ __volatile__(
        "rdcycle %0" : "=r"(cnt)
    );
    return cnt;
}

uint64_t perf_get_smodeinstret(void) {
    uint64_t cnt;
    __asm__ __volatile__(
        "rdinstret %0" : "=r"(cnt)
    );
    return cnt;
}
