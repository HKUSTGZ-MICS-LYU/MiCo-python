#include "sim_stdlib.h"
#include "mico_qnn.h"

// The linked Vexii MiCo_Q8_MatMul must run the real v4s8 instruction.
static int8_t x[256] __attribute__((aligned(4))) = {-128, 127, -3, 6, 7};
static int8_t w[256] __attribute__((aligned(4))) = {127, -128, 5, -5, 11};
static int8_t min4[4] __attribute__((aligned(4))) = {-128, -128, -128, -128};
static volatile float scale = 0.25f;

int main(void) {
    Tensor2D_Q8 a = {.shape = {1, 5}, .data = x};
    Tensor2D_Q8 b = {.shape = {1, 5}, .data = w};
    Tensor2D_Q8 m = {.shape = {1, 4}, .data = min4};
    int32_t dot, bound;
    MiCo_Q8_MatMul(&dot, &a, &b);
    MiCo_Q8_MatMul(&bound, &m, &m);
    float fp = dot * scale;
    printf("dot=%d bound=%d scaled=%d\n", dot, bound, (int)fp);
    if (dot != -32480 || bound != 65536 || fp != -8120.0f) return 7;
    sim_puthex(bound);
    putchar('\n');
    a.shape[1] = b.shape[1] = 256;
    long start = time();
    for (int i = 0; i < 131072; ++i) {
        MiCo_Q8_MatMul(&dot, &a, &b);
        if (dot != -32480) return 8;
    }
    long elapsed = time() - start;
    printf("ticks=%ld\n", elapsed);
    if (elapsed <= 0) return 9;
    puts("smoke OK");
    return 0;
}
