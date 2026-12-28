#include "sim_stdlib.h"
#include "mico_qnn.h"

// The mixed kernel issues two DOTP8x4 operations on the same packed word,
// exercising the MiCo plugin's low/high half cursor as well as DOTP8x8.
static _Alignas(4) int8_t x[8] = {1, -2, 3, -4, 5, -6, 7, -8};
static _Alignas(4) int8_t w8[8] = {-3, 3, 1, 2, 7, -8, 3, 2};
static _Alignas(4) int8_t w4[4] = {0x3d, 0x21, -121, 0x23};
static volatile float scale = 0.5f;

int main(void) {
    Tensor2D_Q8 a = {.shape = {1, 8}, .data = x};
    Tensor2D_Q8 b = {.shape = {1, 8}, .data = w8};
    int32_t d8 = 0, d4 = 0;
    MiCo_Q8_MatMul(&d8, &a, &b);
    b.data = w4;
    MiCo_Q8x4_MatMul(&d4, &a, &b);
    float value = (float)d4 * scale;
    printf("MICO dot8x8=%d dot8x4=%d scaled=%d\n", d8, d4, (int)value);
    // start.S jumps to pass on *any* return from main. exit(error) selects
    // the actual fail symbol for a mismatch, which TestOptions treats as fatal.
    exit(d8 != 74 || d4 != 74 || value != 37.0f);
}
