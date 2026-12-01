// Log-probability of the chosen token, and its gradient.
//
//     logp[i] = logits[i, y_i] - log( sum_v exp(logits[i, v]) )
// Used by all the training losses here:
//     cross-entropy (LoRA, QLoRA):  loss = -mean_i logp[i]
//     DPO and GRPO: sums of logp over the tokens of an answer.
// Gradient:  dLoss/dlogits[i, v] = g[i] * ( [v == y_i] - softmax[i, v] ),  with g[i] = dLoss/dlogp[i].
// logits: [n, V] row-major float32. One row = one token position. V = vocabulary size.
#include <cuda_runtime.h>
#include <math.h>

typedef long long i64;

// One thread per row. It finds the max first, so that exp() cannot overflow.
__global__ void token_logprob(const float* logits, const int* y, float* logp, float* lse, int n, int V) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* row = logits + (i64)i * V;
    float m = row[0];
    for (int v = 1; v < V; v++) m = fmaxf(m, row[v]);
    float sum = 0.0f;
    for (int v = 0; v < V; v++) sum += expf(row[v] - m);
    lse[i] = m + logf(sum);                 // log-sum-exp of the row, kept for the backward pass
    logp[i] = row[y[i]] - lse[i];
}

// One thread per logit.
__global__ void token_logprob_grad(const float* logits, const int* y, const float* lse, const float* g,
                                   float* dlogits, int n, int V) {
    i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)n * V) return;
    int i = (int)(t / V);
    int v = (int)(t % V);
    float p = expf(logits[t] - lse[i]);     // softmax probability of token v
    float onehot = (v == y[i]) ? 1.0f : 0.0f;
    dlogits[t] = g[i] * (onehot - p);
}

extern "C" {

void logprob_forward(const float* logits, const int* y, float* logp, float* lse, int n, int V) {
    token_logprob<<<(n + 63) / 64, 64>>>(logits, y, logp, lse, n, V);
}

void logprob_backward(const float* logits, const int* y, const float* lse, const float* g,
                      float* dlogits, int n, int V) {
    i64 total = (i64)n * V;
    token_logprob_grad<<<(unsigned)((total + 255) / 256), 256>>>(logits, y, lse, g, dlogits, n, V);
}

}
