// ISA smoke only. Verify the actual vexii_soc override and both RAM banks.
#include "sim_stdlib.h"
#include "mico_qnn.h"

#if TEST_NUM == 1
static _Alignas(16) int8_t a[49] __attribute__((section(".onchip")));
static _Alignas(16) int8_t b[49];
static volatile float scale = 0.25f;
#endif

int main(void) {
#if TEST_NUM == 1
    Tensor2D_Q8 x = {.shape = {1, 49}, .data = a};
    Tensor2D_Q8 w = {.shape = {1, 49}, .data = b};
    for (int i = 0; i < 49; i++) {
        a[i] = i * 11 - 128;
        b[i] = 127 - i * 13;
    }
    int32_t got, ref;
    MiCo_Q8_MatMul_Ref(&ref, &x, &w);
    MiCo_Q8_MatMul(&got, &x, &w);
    printf("tail=%d ref=%d\n", got, ref);
    if (got != ref || got * scale != ref / 4.0f) return 8;
    x.shape[1] = 16;
    for (int i = 0; i < 16; i++) a[i] = -128;
    MiCo_Q8_MatMul(&got, &x, &x);
    printf("bound=%d\n", got);
    if (got != 262144) return 9;
    puts("CFU smoke OK");
#elif TEST_NUM == 2
    __asm__ volatile(".insn r 0x0b, 2, 0, x0, x8, x8");  // disabled
#elif TEST_NUM == 3
    __asm__ volatile("csrs 0xbc0, %0; .insn r 0x0b, 4, 1, x0, x0, x0" :: "r"(0x80000000u));  // scalar SIMD
#elif TEST_NUM == 4
    *(volatile unsigned *)0x80040000u = 1;
#elif TEST_NUM == 5
    *(volatile unsigned *)0x86000000u = 1;
#elif TEST_NUM == 6
    __asm__ volatile("csrs 0xbc0, %0; .insn r 0x0b, 2, 0, x0, x8, x4" :: "r"(0x80000000u));
#elif TEST_NUM == 7
    __asm__ volatile("csrs 0xbc0, %0; .insn r 0x0b, 4, 0, x0, %1, x0" :: "r"(0x80000000u), "r"(0x85fffff8u));
#elif TEST_NUM == 8
    __asm__ volatile("csrs 0xbc0, %0; .insn r 0x0b, 4, 0, x0, %1, x0" :: "r"(0x80000000u), "r"(0x82000001u));
#elif TEST_NUM == 9
    __asm__ volatile("csrs 0xbc0, %0; .insn r 0x0b, 2, 0, x0, x8, x8; .insn r 0x0b, 1, 0, x0, x0, x1" :: "r"(0x80000000u));
#else
#error unexpected CFU test number
#endif
    return 0;
}
