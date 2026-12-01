// Weight quantization kernels: FP32 <-> INT8 and FP32 <-> packed INT4.
// Same ideas as chapter "Quantization" of the book "CUDA for LLMs" (fp32_int8.cu, fp32_int4.cu,
// tensorwise.cu, groupwise.cu, channelwise.cu), written here for real LLM weight matrices.
//
// One rule covers all three granularities of the book:
//     scale of weight i  =  scales[i / group_size]
//   group_size = all weights of the matrix   -> tensor-wise  (1 scale)
//   group_size = weights of one output row   -> channel-wise (1 scale per row)
//   group_size = 128                         -> group-wise   (1 scale per 128 weights)
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

typedef long long i64;

// ---- scales: scale = (largest |w| in the group) / qmax ----------------------------------------
// One thread per group. It walks over its own weights.
__global__ void group_absmax(const float* w, float* out, i64 group_size, i64 n, i64 n_groups) {
    i64 g = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    i64 start = g * group_size;
    i64 end = start + group_size;
    if (end > n) end = n;
    float m = 0.0f;
    for (i64 i = start; i < end; i++) m = fmaxf(m, fabsf(w[i]));
    out[g] = m;
}

__global__ void absmax_to_scale(float* s, float qmax, i64 n_groups) {
    i64 g = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    s[g] = fmaxf(s[g], 1e-12f) / qmax;
}

// ---- INT8: one weight per byte, range [-127, 127] ----------------------------------------------
__global__ void quantize_int8(const float* w, int8_t* q, const float* scales, i64 group_size, i64 n) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = w[i] / scales[i / group_size];
    v = fmaxf(fminf(v, 127.0f), -127.0f);
    q[i] = (int8_t)roundf(v);
}

__global__ void dequantize_int8(const int8_t* q, float* w, const float* scales, i64 group_size, i64 n) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    w[i] = (float)q[i] * scales[i / group_size];
}

// ---- INT4: two weights per byte, range [-7, 7] --------------------------------------------------
__device__ int8_t to_int4(float w, float scale) {
    float v = w / scale;
    v = fmaxf(fminf(v, 7.0f), -7.0f);
    return (int8_t)roundf(v);
}

// One thread packs weights 2j and 2j+1 into byte j: first weight in the high 4 bits.
__global__ void quantize_int4_packed(const float* w, uint8_t* q, const float* scales, i64 group_size, i64 n) {
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (n + 1) / 2) return;
    i64 a = 2 * j;
    i64 b = 2 * j + 1;
    int8_t qa = to_int4(w[a], scales[a / group_size]);
    int8_t qb = 0;
    if (b < n) qb = to_int4(w[b], scales[b / group_size]);
    q[j] = (uint8_t)(((qa & 0x0F) << 4) | (qb & 0x0F));
}

// One thread unpacks byte j into weights 2j and 2j+1.
__global__ void dequantize_int4_packed(const uint8_t* q, float* w, const float* scales, i64 group_size, i64 n) {
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (n + 1) / 2) return;
    i64 a = 2 * j;
    i64 b = 2 * j + 1;
    int8_t qa = (int8_t)(q[j] >> 4);
    int8_t qb = (int8_t)(q[j] & 0x0F);
    if (qa & 0x08) qa |= 0xF0;          // sign extension: 4-bit negative -> 8-bit negative
    if (qb & 0x08) qb |= 0xF0;
    w[a] = (float)qa * scales[a / group_size];
    if (b < n) w[b] = (float)qb * scales[b / group_size];
}

// ---- host functions (called from Python with raw GPU pointers) ----------------------------------
static unsigned blocks(i64 n) { return (unsigned)((n + 255) / 256); }

extern "C" {

// scales[g] = absmax of group g / qmax
void quant_scales(const float* w, float* scales, i64 group_size, i64 n, float qmax) {
    i64 n_groups = (n + group_size - 1) / group_size;
    const i64 CHUNK = 4096;
    if (group_size <= 65536 || group_size % CHUNK != 0) {
        group_absmax<<<blocks(n_groups), 256>>>(w, scales, group_size, n, n_groups);
    } else {
        // a big group: first the max of each 4096-weight chunk, then the max over the chunks
        i64 n_chunks = (n + CHUNK - 1) / CHUNK;
        float* tmp;
        cudaMalloc(&tmp, n_chunks * sizeof(float));
        group_absmax<<<blocks(n_chunks), 256>>>(w, tmp, CHUNK, n, n_chunks);
        group_absmax<<<blocks(n_groups), 256>>>(tmp, scales, group_size / CHUNK, n_chunks, n_groups);
        cudaDeviceSynchronize();
        cudaFree(tmp);
    }
    absmax_to_scale<<<blocks(n_groups), 256>>>(scales, qmax, n_groups);
}

void quant_int8(const float* w, int8_t* q, const float* scales, i64 group_size, i64 n) {
    quantize_int8<<<blocks(n), 256>>>(w, q, scales, group_size, n);
}

void dequant_int8(const int8_t* q, float* w, const float* scales, i64 group_size, i64 n) {
    dequantize_int8<<<blocks(n), 256>>>(q, w, scales, group_size, n);
}

void quant_int4(const float* w, uint8_t* q, const float* scales, i64 group_size, i64 n) {
    quantize_int4_packed<<<blocks((n + 1) / 2), 256>>>(w, q, scales, group_size, n);
}

void dequant_int4(const uint8_t* q, float* w, const float* scales, i64 group_size, i64 n) {
    dequantize_int4_packed<<<blocks((n + 1) / 2), 256>>>(q, w, scales, group_size, n);
}

int last_cuda_error() {
    cudaDeviceSynchronize();
    return (int)cudaGetLastError();
}

}
