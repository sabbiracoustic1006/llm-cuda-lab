// LoRA forward and backward, as plain CUDA kernels.
//
// A frozen layer computes  y = x W^T.  LoRA adds a small trainable path:
//     h  = x A^T              x: [n, d_in]   A: [r, d_in]    h: [n, r]
//     dy = s * h B^T          B: [d_out, r]  dy: [n, d_out]  s = alpha / r
// Backward, with g = dLoss/d(dy):
//     gh = s * g B            [n, r]
//     dB = s * g^T h          [d_out, r]
//     dA = gh^T x             [r, d_in]
//     dx = gh A               [n, d_in]
// n = number of tokens (batch * sequence). All matrices are row-major float32.
// Every kernel is the naive version: one thread per output element, one loop for the sum.
#include <cuda_runtime.h>

typedef long long i64;

// h[i, k] = sum_m x[i, m] * A[k, m]                    (h = x A^T)
__global__ void project_down(const float* x, const float* A, float* h, int n, int d_in, int r) {
    i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)n * r) return;
    int i = (int)(t / r);
    int k = (int)(t % r);
    const float* xi = x + (i64)i * d_in;
    const float* Ak = A + (i64)k * d_in;
    float sum = 0.0f;
    for (int m = 0; m < d_in; m++) sum += xi[m] * Ak[m];
    h[t] = sum;
}

// dy[i, j] = s * sum_k h[i, k] * B[j, k]               (dy = s * h B^T)
__global__ void project_up(const float* h, const float* B, float* dy, float s, int n, int d_out, int r) {
    i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)n * d_out) return;
    int i = (int)(t / d_out);
    int j = (int)(t % d_out);
    float sum = 0.0f;
    for (int k = 0; k < r; k++) sum += h[(i64)i * r + k] * B[(i64)j * r + k];
    dy[t] = s * sum;
}

// gh[i, k] = s * sum_j g[i, j] * B[j, k]               (gh = s * g B)
__global__ void grad_to_rank(const float* g, const float* B, float* gh, float s, int n, int d_out, int r) {
    i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)n * r) return;
    int i = (int)(t / r);
    int k = (int)(t % r);
    const float* gi = g + (i64)i * d_out;
    float sum = 0.0f;
    for (int j = 0; j < d_out; j++) sum += gi[j] * B[(i64)j * r + k];
    gh[t] = s * sum;
}

// out[p, q] = scale * sum_i u[i, p] * v[i, q]          (out = scale * u^T v, a sum over all tokens)
// This is how a weight gradient is made:  dB = s * g^T h   and   dA = gh^T x.
__global__ void sum_over_tokens(const float* u, const float* v, float* out, float scale, int n, int P, int Q) {
    i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)P * Q) return;
    int p = (int)(t / Q);
    int q = (int)(t % Q);
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += u[(i64)i * P + p] * v[(i64)i * Q + q];
    out[t] = scale * sum;
}

// dx[i, m] = sum_k gh[i, k] * A[k, m]                  (dx = gh A)
__global__ void rank_to_input(const float* gh, const float* A, float* dx, int n, int d_in, int r) {
    i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)n * d_in) return;
    int i = (int)(t / d_in);
    int m = (int)(t % d_in);
    float sum = 0.0f;
    for (int k = 0; k < r; k++) sum += gh[(i64)i * r + k] * A[(i64)k * d_in + m];
    dx[t] = sum;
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
