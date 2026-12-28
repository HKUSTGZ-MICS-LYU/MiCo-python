#include "sim_stdlib.h"

int main(void) {
#if TEST_NUM == 1
    __asm__ volatile (".insn r 0x0b, 5, 1, a0, x0, x0" ::: "a0");
#elif TEST_NUM == 2
    exit(3);
#elif TEST_NUM == 3
    return 17;
#elif TEST_NUM == 4
    *(volatile unsigned *)0x84000000u = 1;  // first byte above 64 MiB
#elif TEST_NUM == 5
    for (;;) __asm__ volatile ("nop");
#else
#error expected TEST_NUM 1..5
#endif
    return 0;
}
