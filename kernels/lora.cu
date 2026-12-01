/**
 * @file lora.cu
 * @brief LoRA forward and backward passes as plain CUDA kernels.
 *
 * A frozen layer computes y = x W^T. LoRA adds a small trainable path next to it:
 *
 *     h       = x A^T              x: [n, d_in]   A: [r, d_in]    h: [n, r]
 *     delta_y = s * h B^T          B: [d_out, r]  delta_y: [n, d_out]      s = alpha / r
 *
 * Backward pass, with g = dLoss/d(delta_y):
 *
 *     grad_h = s * g B             [n, r]
 *     grad_B = s * g^T h           [d_out, r]
 *     grad_A = grad_h^T x          [r, d_in]
 *     grad_x = grad_h A            [n, d_in]
 *
 * n is the number of tokens (batch * sequence). All matrices are row-major float32.
 * Every kernel is the naive version: one thread per output element, one loop for the sum.
 */
#include <cuda_runtime.h>

typedef long long i64;

/**
 * @brief h = x A^T. Squeezes each token from d_in numbers down to `rank` numbers.
 *
 * @param x           Layer input, [num_tokens, d_in].
 * @param A           Down projection, [rank, d_in].
 * @param h           Output, [num_tokens, rank].
 * @param num_tokens  Number of tokens.
 * @param d_in        Input width of the layer.
 * @param rank        LoRA rank.
 */
__global__ void project_down(const float* x, const float* A, float* h, int num_tokens, int d_in, int rank) {
    i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;       // One thread per element of h
    if (idx >= (i64)num_tokens * rank) return;

    int token = (int)(idx / rank);                              // Row of h: which token
    int k = (int)(idx % rank);                                  // Column of h: which rank direction

    const float* x_row = x + (i64)token * d_in;                 // The input of this token
    const float* A_row = A + (i64)k * d_in;                     // Row k of A

    float sum = 0.0f;
    for (int m = 0; m < d_in; m++) {
        sum += x_row[m] * A_row[m];                             // Dot product over the d_in input features
    }
    h[idx] = sum;
}

/**
 * @brief delta_y = scale * h B^T. Expands each token from `rank` numbers back to d_out numbers.
 *
 * @param h           Output of project_down, [num_tokens, rank].
 * @param B           Up projection, [d_out, rank].
 * @param delta_y     Output, [num_tokens, d_out]. Added to the output of the frozen layer.
 * @param scale       alpha / rank.
 * @param num_tokens  Number of tokens.
 * @param d_out       Output width of the layer.
 * @param rank        LoRA rank.
 */
__global__ void project_up(const float* h, const float* B, float* delta_y, float scale, int num_tokens, int d_out, int rank) {
    i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;       // One thread per element of delta_y
    if (idx >= (i64)num_tokens * d_out) return;

    int token = (int)(idx / d_out);
    int j = (int)(idx % d_out);

    const float* h_row = h + (i64)token * rank;                 // The `rank` numbers of this token
    const float* B_row = B + (i64)j * rank;                     // Row j of B

    float sum = 0.0f;
    for (int k = 0; k < rank; k++) {
        sum += h_row[k] * B_row[k];                             // A short sum: only `rank` terms
    }
    delta_y[idx] = scale * sum;
}

/**
 * @brief grad_h = scale * g B. Carries the output gradient back to the rank space.
 *
 * @param grad_y      Gradient of the loss with respect to delta_y, [num_tokens, d_out].
 * @param B           Up projection, [d_out, rank].
 * @param grad_h      Output, [num_tokens, rank].
 * @param scale       alpha / rank.
 * @param num_tokens  Number of tokens.
 * @param d_out       Output width of the layer.
 * @param rank        LoRA rank.
 */
__global__ void grad_to_rank(const float* grad_y, const float* B, float* grad_h, float scale, int num_tokens, int d_out, int rank) {
    i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (i64)num_tokens * rank) return;

    int token = (int)(idx / rank);
    int k = (int)(idx % rank);

    const float* grad_row = grad_y + (i64)token * d_out;

    float sum = 0.0f;
    for (int j = 0; j < d_out; j++) {
        sum += grad_row[j] * B[(i64)j * rank + k];              // Column k of B
    }
    grad_h[idx] = scale * sum;
}

/**
 * @brief grad = scale * left^T right, a sum over all tokens.
 *
 * This is how a weight gradient is made. The same kernel gives both LoRA gradients:
 *     grad_B = s * g^T h           left = g,      right = h
 *     grad_A = grad_h^T x          left = grad_h, right = x
 *
 * @param left        [num_tokens, rows].
 * @param right       [num_tokens, cols].
 * @param grad        Output, [rows, cols].
 * @param scale       Factor in front of the sum.
 * @param num_tokens  Number of tokens.
 * @param rows        Rows of the weight matrix.
 * @param cols        Columns of the weight matrix.
 */
__global__ void sum_over_tokens(const float* left, const float* right, float* grad, float scale, int num_tokens, int rows, int cols) {
    i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;       // One thread per element of the weight gradient
    if (idx >= (i64)rows * cols) return;

    int row = (int)(idx / cols);
    int col = (int)(idx % cols);

    float sum = 0.0f;
    for (int token = 0; token < num_tokens; token++) {
        sum += left[(i64)token * rows + row] * right[(i64)token * cols + col];   // What came back, times what went in
    }
    grad[idx] = scale * sum;
}

/**
 * @brief grad_x = grad_h A. The gradient that LoRA sends to the layer below.
 *
 * @param grad_h      Output of grad_to_rank, [num_tokens, rank].
 * @param A           Down projection, [rank, d_in].
 * @param grad_x      Output, [num_tokens, d_in].
 * @param num_tokens  Number of tokens.
 * @param d_in        Input width of the layer.
 * @param rank        LoRA rank.
 */
__global__ void rank_to_input(const float* grad_h, const float* A, float* grad_x, int num_tokens, int d_in, int rank) {
    i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (i64)num_tokens * d_in) return;

    int token = (int)(idx / d_in);
    int m = (int)(idx % d_in);

    float sum = 0.0f;
    for (int k = 0; k < rank; k++) {
        sum += grad_h[(i64)token * rank + k] * A[(i64)k * d_in + m];
    }
    grad_x[idx] = sum;
}

static unsigned lora_blocks(i64 n) { return (unsigned)((n + 255) / 256); }

extern "C" {

void lora_forward(const float* x, const float* A, const float* B, float* h, float* dy,
                  float s, int n, int d_in, int d_out, int r) {
    project_down<<<lora_blocks((i64)n * r), 256>>>(x, A, h, n, d_in, r);
    project_up<<<lora_blocks((i64)n * d_out), 256>>>(h, B, dy, s, n, d_out, r);
}

// gh is a work buffer [n, r]. Pass dx = NULL when the gradient of the input is not needed.
void lora_backward(const float* g, const float* x, const float* h, const float* A, const float* B,
                   float* gh, float* dA, float* dB, float* dx,
                   float s, int n, int d_in, int d_out, int r) {
    grad_to_rank<<<lora_blocks((i64)n * r), 256>>>(g, B, gh, s, n, d_out, r);
    sum_over_tokens<<<lora_blocks((i64)d_out * r), 256>>>(g, h, dB, s, n, d_out, r);
    sum_over_tokens<<<lora_blocks((i64)r * d_in), 256>>>(gh, x, dA, 1.0f, n, r, d_in);
    if (dx) rank_to_input<<<lora_blocks((i64)n * d_in), 256>>>(gh, A, dx, n, d_in, r);
}

}
