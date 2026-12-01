// DPO (Direct Preference Optimization) loss, and the sum of token log-probabilities per answer.
//
// For one pair (chosen answer w, rejected answer l) of the same prompt:
//     h    = beta * ( (logp_w - ref_w) - (logp_l - ref_l) )
//     loss = -log sigmoid(h)
// logp = log-probability of the whole answer under the model we train.
// ref  = the same under the frozen start model (a constant).
// The loss is small when the trained model raises the chosen answer more than the rejected one,
// compared with the start model. Gradient:
//     dloss/dlogp_w = -beta * (1 - sigmoid(h))        dloss/dlogp_l = +beta * (1 - sigmoid(h))
#include <cuda_runtime.h>
#include <math.h>

typedef long long i64;

// seq[b] = sum_t tok[b, t] * mask[b, t]       (tok: [B, T] token log-probs, mask: 1 on answer tokens)
__global__ void sequence_sum(const float* tok, const float* mask, float* seq, int B, int T) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    float sum = 0.0f;
    for (int t = 0; t < T; t++) sum += tok[(i64)b * T + t] * mask[(i64)b * T + t];
    seq[b] = sum;
}

// backward of sequence_sum: every answer token gets the gradient of its sequence
__global__ void sequence_sum_grad(const float* g, const float* mask, float* dtok, int B, int T) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (i64)B * T) return;
    dtok[i] = g[i / T] * mask[i];
}

// One thread per pair.
__global__ void dpo_loss(const float* logp_w, const float* logp_l, const float* ref_w, const float* ref_l,
                         float beta, float* loss, float* d_w, float* d_l, int n_pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    float h = beta * ((logp_w[i] - ref_w[i]) - (logp_l[i] - ref_l[i]));
    // -log sigmoid(h) = log(1 + exp(-h)), written so that exp() cannot overflow
    loss[i] = fmaxf(-h, 0.0f) + log1pf(expf(-fabsf(h)));
    float sig = 1.0f / (1.0f + expf(-h));
    d_w[i] = -beta * (1.0f - sig);
    d_l[i] = beta * (1.0f - sig);
}

extern "C" {

void seqsum_forward(const float* tok, const float* mask, float* seq, int B, int T) {
    sequence_sum<<<(B + 63) / 64, 64>>>(tok, mask, seq, B, T);
}

void seqsum_backward(const float* g, const float* mask, float* dtok, int B, int T) {
    i64 total = (i64)B * T;
    sequence_sum_grad<<<(unsigned)((total + 255) / 256), 256>>>(g, mask, dtok, B, T);
}

void dpo_forward(const float* logp_w, const float* logp_l, const float* ref_w, const float* ref_l,
                 float beta, float* loss, float* d_w, float* d_l, int n_pairs) {
    dpo_loss<<<(n_pairs + 63) / 64, 64>>>(logp_w, logp_l, ref_w, ref_l, beta, loss, d_w, d_l, n_pairs);
}

}
