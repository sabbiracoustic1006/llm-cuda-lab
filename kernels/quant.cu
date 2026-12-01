/**
 * @file quant.cu
 * @brief Weight quantization for LLM weight matrices: FP32 <-> INT8 and FP32 <-> packed INT4.
 *
 * Symmetric quantization, as in the chapter "Quantization" of the book "CUDA for LLMs":
 *
 *     quantized = clamp(round(weight / scale), -qmax, qmax)        qmax = 127 (INT8) or 7 (INT4)
 *     weight   ~= quantized * scale
 *     scale     = (largest |weight| of the group) / qmax
 *
 * One rule covers the three granularities of the book. The scale of weight i is
 *
 *     scales[i / group_size]
 *
 *   group_size = all weights of the matrix   -> tensor-wise  (1 scale)
 *   group_size = weights of one output row   -> channel-wise (1 scale per row)
 *   group_size = 128                         -> group-wise   (1 scale per 128 weights)
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

typedef long long i64;

/**
 * @brief Largest absolute weight of each group.
 *
 * @param weights      Input FP32 weights, flat.
 * @param absmax       Output, one value per group.
 * @param group_size   Number of neighbouring weights that share one scale.
 * @param num_weights  Total number of weights.
 * @param num_groups   Number of groups.
 */
__global__ void group_absmax(const float* weights, float* absmax, i64 group_size, i64 num_weights, i64 num_groups) {
    i64 group = (i64)blockIdx.x * blockDim.x + threadIdx.x;     // One thread per group
    if (group >= num_groups) return;

    i64 first = group * group_size;                             // This group owns weights [first, last)
    i64 last = first + group_size;
    if (last > num_weights) last = num_weights;                 // The last group can be shorter

    float largest = 0.0f;
    for (i64 i = first; i < last; i++) {
        largest = fmaxf(largest, fabsf(weights[i]));            // Walk the group, keep the largest |w|
    }
    absmax[group] = largest;
}

/**
 * @brief Turns the largest absolute weight of each group into its scale, in place.
 *
 * @param scales      In: largest |weight| per group. Out: scale per group.
 * @param qmax        Largest integer level: 127 for INT8, 7 for INT4.
 * @param num_groups  Number of groups.
 */
__global__ void absmax_to_scale(float* scales, float qmax, i64 num_groups) {
    i64 group = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= num_groups) return;

    scales[group] = fmaxf(scales[group], 1e-12f) / qmax;        // A group of zeros must not give scale 0
}

/**
 * @brief FP32 -> INT8. One weight per byte, levels -127 ... 127.
 *
 * @param weights      Input FP32 weights.
 * @param quantized    Output INT8 weights.
 * @param scales       One scale per group.
 * @param group_size   Number of neighbouring weights that share one scale.
 * @param num_weights  Total number of weights.
 */
__global__ void quantize_int8(const float* weights, int8_t* quantized, const float* scales, i64 group_size, i64 num_weights) {
    i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;       // One thread per weight
    if (idx >= num_weights) return;

    float scale = scales[idx / group_size];                     // The scale of this weight's group
    float scaled = weights[idx] / scale;                        // Map the weight to the integer range
    scaled = fmaxf(fminf(scaled, 127.0f), -127.0f);             // Clamp to [-127, 127]
    quantized[idx] = (int8_t)roundf(scaled);                    // Round to the nearest level
}

/**
 * @brief INT8 -> FP32.
 *
 * @param quantized    Input INT8 weights.
 * @param weights      Output FP32 weights.
 * @param scales       The scales used by quantize_int8.
 * @param group_size   Number of neighbouring weights that share one scale.
 * @param num_weights  Total number of weights.
 */
__global__ void dequantize_int8(const int8_t* quantized, float* weights, const float* scales, i64 group_size, i64 num_weights) {
    i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_weights) return;

    weights[idx] = (float)quantized[idx] * scales[idx / group_size];
}

/**
 * @brief One FP32 weight -> one 4-bit level in -7 ... 7.
 */
__device__ int8_t to_int4(float weight, float scale) {
    float scaled = weight / scale;
    scaled = fmaxf(fminf(scaled, 7.0f), -7.0f);
    return (int8_t)roundf(scaled);
}

/**
 * @brief FP32 -> packed INT4. Two weights per byte, levels -7 ... 7.
 *
 * Byte j holds weight 2j in its high 4 bits and weight 2j + 1 in its low 4 bits.
 *
 * @param weights      Input FP32 weights.
 * @param packed       Output bytes, (num_weights + 1) / 2 of them.
 * @param scales       One scale per group.
 * @param group_size   Number of neighbouring weights that share one scale.
 * @param num_weights  Total number of weights.
 */
__global__ void quantize_int4_packed(const float* weights, uint8_t* packed, const float* scales, i64 group_size, i64 num_weights) {
    i64 byte = (i64)blockIdx.x * blockDim.x + threadIdx.x;      // One thread per output byte
    if (byte >= (num_weights + 1) / 2) return;

    i64 first = 2 * byte;                                       // The two weights that share this byte
    i64 second = 2 * byte + 1;

    int8_t high = to_int4(weights[first], scales[first / group_size]);
    int8_t low = 0;
    if (second < num_weights) {                                 // An odd count leaves the last half empty
        low = to_int4(weights[second], scales[second / group_size]);
    }

    packed[byte] = (uint8_t)(((high & 0x0F) << 4) | (low & 0x0F));   // Keep 4 bits of each, first weight on top
}

/**
 * @brief Packed INT4 -> FP32.
 *
 * @param packed       Input bytes from quantize_int4_packed.
 * @param weights      Output FP32 weights.
 * @param scales       The scales used by quantize_int4_packed.
 * @param group_size   Number of neighbouring weights that share one scale.
 * @param num_weights  Total number of weights.
 */
__global__ void dequantize_int4_packed(const uint8_t* packed, float* weights, const float* scales, i64 group_size, i64 num_weights) {
    i64 byte = (i64)blockIdx.x * blockDim.x + threadIdx.x;      // One thread per input byte
    if (byte >= (num_weights + 1) / 2) return;

    i64 first = 2 * byte;
    i64 second = 2 * byte + 1;

    int8_t high = (int8_t)(packed[byte] >> 4);                  // Upper 4 bits = first weight
    int8_t low = (int8_t)(packed[byte] & 0x0F);                 // Lower 4 bits = second weight
    if (high & 0x08) high |= 0xF0;                              // Sign extension: a 4-bit negative becomes an 8-bit negative
    if (low & 0x08) low |= 0xF0;

    weights[first] = (float)high * scales[first / group_size];  // Back to FP32 with the scale of the group
    if (second < num_weights) {
        weights[second] = (float)low * scales[second / group_size];
    }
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
