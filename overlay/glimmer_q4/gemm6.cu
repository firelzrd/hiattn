// Products of a few rows with 6-bit weights (kernels6.py). W = (code - 32) * scale * unit; a scale has 16 columns, as many as one
// mma.sync sums. A code c with the bits of 128 above it is the bf16 number 128 + c, so nothing is converted: a group of 16 columns
// gives sum a * (128 + c) - 160 * sum a, and this is scaled once, in fp32.
// The weight is stored in tiles of 8 rows and 256 columns, all that a warp reads in one place (TILE bytes). i = 0..1: 128 columns,
// r: row, l = 0..3, group g = 0..7, half h = 0..1 (columns 128 i + 16 g + 8 h + 2 l and the next):
//   lo [i][r][l][g / 2]: a word with the low 4 bits of 4 pairs p = 2 (g % 2) + h, at the bits 4 p and 16 + 4 p
//   hi [i][r][l][g / 4]: a word with the high 2 bits of 8 pairs p = 2 (g % 4) + h, at the bits 2 p and 16 + 2 p
//   scale [i][r][g]: uint8, 128 more than the scale;  unit [r]: fp16
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

#define TILE 1680
#define HI 1024
#define SCALE 1536
#define UNIT 1664

struct args6 {
    const uint16_t * x; const uint8_t * w; uint16_t * out;   // x, out: bf16
    long long sx, sw, so;                                    // strides of a row (of w: of a row of tiles, in bytes)
    int M, N, K;
};
__device__ __forceinline__ float bf(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float half(uint16_t x) {                       // finite fp16
    const float f = __uint_as_float((uint32_t)(x & 0x7fff) << 13) * 0x1p112f; return x & 0x8000 ? -f : f;
}
__device__ __forceinline__ uint32_t to_bf(float x) { uint32_t u = __float_as_uint(x); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }
__device__ __forceinline__ void mma(float * c, const uint4 & a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
// the pair p of a word of each plane: two bf16 numbers 128 + code
template <int P, int Q> __device__ __forceinline__ uint32_t two(uint32_t lo, uint32_t hi) {
    const uint32_t h = Q < 2 ? hi << (4 - 2 * Q) : hi >> (2 * Q - 4);
    return (lo >> 4 * P & 0x000f000fu) | ((h & 0x00300030u) | 0x43004300u);
}
__device__ __forceinline__ uint32_t two(int p, uint32_t lo, uint32_t hi) {
    return (lo >> 4 * (p & 3) & 0x000f000fu) | ((((hi >> 2 * p) & 0x00030003u) << 4) | 0x43004300u);
}
// byte i of a word of scales: 256 + byte is a fp32 number with the byte at bit 15
template <int I> __device__ __forceinline__ float scale(uint32_t w) {
    const uint32_t b = I < 2 ? w << (15 - 8 * I) : w >> (8 * I - 15);
    return __uint_as_float((b & 0x007f8000u) | 0x43800000u) - 384.0f;
}

// a block: 16 * MT rows of x, 16 * NT * (warps) rows of the weight; a warp: 8 * NT of these
template <int MT, int NT> __global__ void __launch_bounds__(256) g6(const args6 A) {
    __shared__ __align__(16) uint32_t sa[2][MT][8][32][4];                // [buffer][16 rows][group][thread]: the registers of mma
    __shared__ float sum[2][MT][16][8][2];                                // [row][group][half]: sums of x
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, r8 = lane >> 2, l = lane & 3;
    const int m0 = blockIdx.x * 16 * MT, n0 = blockIdx.y * 64 * NT + warp * 8 * NT;
    const int hr = threadIdx.x >> 4, hc = threadIdx.x & 15;      // the piece of x this thread copies: 8 columns of a row
    const auto put = [&](int buf, int step) {
        #pragma unroll
        for (int k = 0; k < MT; k++) {
            const int m = m0 + k * 16 + hr;
            const uint4 v = m < A.M ? *(const uint4 *)(A.x + m * A.sx + step * 128 + hc * 8) : make_uint4(0, 0, 0, 0);
            const uint32_t p[4] = {v.x, v.y, v.z, v.w}; float t = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++) { sa[buf][k][hc >> 1][(hr & 7) * 4 + j][(hr >> 3) + (hc & 1) * 2] = p[j]; t += bf(p[j] & 0xffff) + bf(p[j] >> 16); }
            sum[buf][k][hr][hc >> 1][hc & 1] = t;
        }
    };
    struct cells { uint4 lo; uint2 hi; uint4 s; float u0, u1; } W[NT];
    const auto get = [&](int step) {
        #pragma unroll
        for (int j = 0; j < NT; j++) {
            const int row = n0 / 8 + j, i = step & 1; if (row * 8 >= A.N) continue;
            const uint8_t * w = A.w + row * A.sw + (step >> 1) * TILE;
            W[j].lo = *(const uint4 *)(w + i * 512 + lane * 16); W[j].hi = *(const uint2 *)(w + HI + i * 256 + lane * 8);
            W[j].s = *(const uint4 *)(w + SCALE + i * 64 + l * 16);
            if (!i) { const uint32_t u = *(const uint32_t *)(w + UNIT + l * 4); W[j].u0 = half(u & 0xffff); W[j].u1 = half(u >> 16); }
        }
    };
    float acc[MT][NT][4] = {}, part[MT][NT][4] = {};
    const int steps = A.K / 128;
    put(0, 0);
    for (int step = 0; step < steps; step++) {
        const int buf = step & 1;
        get(step);
        __syncthreads();                                                  // buf is written, and the other one was read by all
        if (step + 1 < steps) put(buf ^ 1, step + 1);
        const auto group = [&]<int G>() {
            uint4 a[MT]; float y[MT][2];
            #pragma unroll
            for (int k = 0; k < MT; k++) {
                a[k] = *(const uint4 *) sa[buf][k][G][lane];
                #pragma unroll
                for (int i = 0; i < 2; i++) { const float2 z = *(const float2 *) sum[buf][k][r8 + 8 * i][G]; y[k][i] = -160.0f * (z.x + z.y); }
            }
            #pragma unroll
            for (int j = 0; j < NT; j++) {
                const uint32_t lw = G < 4 ? (G < 2 ? W[j].lo.x : W[j].lo.y) : (G < 6 ? W[j].lo.z : W[j].lo.w), hw = G < 4 ? W[j].hi.x : W[j].hi.y;
                const uint32_t b0 = two<2 * (G & 1), 2 * (G & 3)>(lw, hw), b1 = two<2 * (G & 1) + 1, 2 * (G & 3) + 1>(lw, hw);
                const float s0 = scale<(G & 3)>(G < 4 ? W[j].s.x : W[j].s.y), s1 = scale<(G & 3)>(G < 4 ? W[j].s.z : W[j].s.w);
                #pragma unroll
                for (int k = 0; k < MT; k++) {
                    float c[4] = {}; mma(c, a[k], b0, b1);
                    part[k][j][0] += (c[0] + y[k][0]) * s0; part[k][j][1] += (c[1] + y[k][0]) * s1;
                    part[k][j][2] += (c[2] + y[k][1]) * s0; part[k][j][3] += (c[3] + y[k][1]) * s1;
                }
            }
        };
        group.template operator()<0>(); group.template operator()<1>(); group.template operator()<2>(); group.template operator()<3>();
        group.template operator()<4>(); group.template operator()<5>(); group.template operator()<6>(); group.template operator()<7>();
        if (step & 1)                                                     // the unit of these 256 columns
            #pragma unroll
            for (int k = 0; k < MT; k++)
                #pragma unroll
                for (int j = 0; j < NT; j++)
                    #pragma unroll
                    for (int i = 0; i < 4; i++) { acc[k][j][i] += part[k][j][i] * (i & 1 ? W[j].u1 : W[j].u0); part[k][j][i] = 0; }
    }
    #pragma unroll
    for (int k = 0; k < MT; k++)
        #pragma unroll
        for (int j = 0; j < NT; j++)
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const int m = m0 + k * 16 + r8 + (i >> 1) * 8, n = n0 + j * 8 + 2 * l + (i & 1);
                if (m < A.M && n < A.N) A.out[m * A.so + n] = to_bf(acc[k][j][i]);
            }
}

// the weight as bf16 [N, K]: a block has 8 rows and 256 columns, a thread 8 groups of one row and l
__global__ void __launch_bounds__(256) g6_weight(const args6 A, uint16_t * w) {
    const int n = blockIdx.y * 8 + (threadIdx.x >> 5), l = threadIdx.x >> 3 & 3, g = threadIdx.x & 7;
    if (n >= A.N) return;
    const int r = n & 7; const uint8_t * t = A.w + (long long) blockIdx.y * A.sw + (long long) blockIdx.x * TILE;
    const float u = half(((const uint16_t *)(t + UNIT))[r]);
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const long long step = blockIdx.x * 2 + i;
        const uint32_t lw = ((const uint32_t *)(t + i * 512))[(r * 4 + l) * 4 + g / 2], hw = ((const uint32_t *)(t + HI + i * 256))[(r * 4 + l) * 2 + g / 4];
        const float s = (float)((int) t[SCALE + i * 64 + r * 8 + g] - 128) * u;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint32_t v = two(2 * (g & 3) + h, lw, hw);
            *(uint32_t *)(w + (long long) n * A.K + step * 128 + g * 16 + h * 8 + l * 2) = to_bf((bf(v & 0xffff) - 160.0f) * s) | to_bf((bf(v >> 16) - 160.0f) * s) << 16;
        }
    }
}

static int done(const char * name) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fprintf(stderr, "%s: %s\n", name, cudaGetErrorString(e));
    return (int) e;
}
extern "C" int g6_run(const args6 * A, int mt, int nt, void * stream) {
    cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid((A->M + 16 * mt - 1) / (16 * mt), (A->N + 64 * nt - 1) / (64 * nt));
#define RUN(m, n) if (mt == m && nt == n) g6<m, n><<<grid, 256, 0, st>>>(*A); else
    RUN(1, 1) RUN(1, 2) RUN(1, 4) RUN(2, 1) RUN(2, 2) RUN(4, 1) RUN(4, 2) return -1;
    return done("g6_run");
}
extern "C" int g6_weight_run(const args6 * A, void * w, void * stream) {
    g6_weight<<<dim3(A->K / 256, (A->N + 7) / 8), 256, 0, (cudaStream_t) stream>>>(*A, (uint16_t *) w);
    return done("g6_weight_run");
}
