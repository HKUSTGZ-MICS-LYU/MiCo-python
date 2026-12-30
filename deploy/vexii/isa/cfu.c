// ISA smoke only. Verify the actual vexii_soc override and both RAM banks.
#include "sim_stdlib.h"
#include "mico_qnn.h"

enum { B = VLEN / 8, K = 3 * B + 1 };
#if TEST_NUM == 1 || TEST_NUM == 10
static _Alignas(64) int8_t a[K] __attribute__((section(".onchip")));
static _Alignas(64) int8_t b[K];
#endif
#if TEST_NUM == 1
static volatile float scale = 0.25f;
#endif

int main(void) {
#if TEST_NUM == 1
    Tensor2D_Q8 x = {.shape = {1, K}, .data = a};
    Tensor2D_Q8 w = {.shape = {1, K}, .data = b};
    for (int i = 0; i < K; i++) {
        a[i] = i * 11 - 128;
        b[i] = 127 - i * 13;
    }
    int32_t got, ref;
    MiCo_Q8_MatMul_Ref(&ref, &x, &w);
    MiCo_Q8_MatMul(&got, &x, &w);
    printf("tail=%d ref=%d\n", got, ref);
    if (got != ref || got * scale != ref / 4.0f) return 8;
    x.shape[1] = B;
    for (int i = 0; i < B; i++) a[i] = -128;
    MiCo_Q8_MatMul(&got, &x, &x);
    printf("bound=%d\n", got);
    if (got != B * 128 * 128) return 9;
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
#elif TEST_NUM == 10
    // Touch the final byte, so an incorrectly truncated LOAD cannot pass.
    a[B - 1] = -128;
    b[B - 1] = 127;
    int d;
    __asm__ volatile("csrs 0xbc0, %1; fence.i; .insn r 0x0b, 2, 0, x0, x8, x8; "
                     ".insn r 0x0b, 4, 0, x0, %2, x2; .insn r 0x0b, 4, 0, x0, %3, x3; "
                     ".insn r 0x0b, 1, 0, %0, x2, x3"
                     : "=r"(d) : "r"(0x80000000u), "r"(a), "r"(b) : "memory");
    printf("v2.v3=%d\n", d);
    if (d != -16256) return 10;
#elif TEST_NUM == 11
    // Real schedule: one query LOAD for three rows, including an odd last row.
    enum { STRIDE = B + 8 };
    static _Alignas(64) int8_t q[B + 1], k[3 * STRIDE];
    for (int i = 0; i <= B; ++i) {
        q[i] = i * 7 - 128;
        for (int j = 0; j < 3; ++j) k[j * STRIDE + i] = 127 - 3 * i + 13 * j;
    }
    int32_t got[3] = {0};
    MiCo_Q8_MatVecStrided(got, q, k, 3, B + 1, STRIDE);
    for (int j = 0; j < 3; ++j) {
        int32_t ref;
        Tensor2D_Q8 x = {.shape = {1, B + 1}, .data = q};
        Tensor2D_Q8 w = {.shape = {1, B + 1}, .data = k + j * STRIDE};
        MiCo_Q8_MatMul_Ref(&ref, &x, &w);
        if (got[j] != ref) return 11;
    }
    puts("strided OK");
#elif TEST_NUM == 12
    __asm__ volatile("csrs 0xbc0, %0; .insn r 0x0b, 4, 0, x0, %1, x4" :: "r"(0x80000000u), "r"(0x82000000u));
#elif TEST_NUM == 13
    __asm__ volatile("csrs 0xbc0, %0; .insn r 0x0b, 4, 0, x0, %1, x0; "
                     ".insn r 0x0b, 1, 0, x0, x0, x0" :: "r"(0x80000000u), "r"(0x82000000u));
#else
#error unexpected CFU test number
#endif
    return 0;
}
