// GRPO (Group Relative Policy Optimization) kernels.
//   1. group_advantage : turn the rewards of each group of G answers into advantages
//   2. grpo_loss       : clipped policy-gradient loss (+ optional KL to a reference model)
//                        AND its gradient with respect to the new per-token log-probs
// The model forward/backward stays in PyTorch. These kernels only do the GRPO math.
// PyTorch owns all memory: every pointer is tensor.data_ptr() of a contiguous float32 CUDA tensor.
#include <cuda_runtime.h>
#include <math.h>

typedef long long i64;

// ---- 1. group-relative advantage ----------------------------------------------------------------
// rewards: (n_groups * G,). The G answers to the same prompt sit next to each other.
//     mean_g = (1/G) * sum_j r_j
//     std_g  = sqrt((1/G) * sum_j (r_j - mean_g)^2)
//     A_i    = (r_i - mean_g) / (std_g + eps)
// An answer gets a positive advantage when it is better than its own group's average.
// One thread per group: it reads its G rewards twice (mean, then std) and writes G advantages.
__global__ void group_advantage_kernel(const float* rewards, float* adv, i64 n_groups, i64 G, float eps) {
    i64 g = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    const float* r = rewards + g * G;      // this group's rewards

    float mean = 0.0f;
    for (i64 j = 0; j < G; j++) mean += r[j];
    mean /= (float)G;

    float var = 0.0f;
    for (i64 j = 0; j < G; j++) var += (r[j] - mean) * (r[j] - mean);
    float std = sqrtf(var / (float)G);

    for (i64 j = 0; j < G; j++) adv[g * G + j] = (r[j] - mean) / (std + eps);
}

// ---- 2. clipped policy-gradient loss + KL, and its gradient ------------------------------------
// Inputs are on the (N, T) grid: N answers, T answer tokens each (padding has mask = 0).
//     ratio = exp(logp_new - logp_old)                    how much more likely the token is now
//     pg    = -min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)
//     kl    = exp(logp_ref - logp_new) - (logp_ref - logp_new) - 1      ("k3" estimator, >= 0)
//     loss  = scale * sum over tokens with mask = 1 of (pg + beta * kl)    scale = 1 / #tokens
// Gradient of one token's term with respect to logp_new (d ratio / d logp_new = ratio):
//     d pg / d logp_new = -A * ratio   if the unclipped term is the smaller one
//                       = 0            if the clipped term is smaller (ratio left the trust region)
//     d kl / d logp_new = 1 - exp(logp_ref - logp_new)
// One thread per token. The sums use atomicAdd: simple, and fast enough for ~100k tokens.
__global__ void grpo_loss_kernel(const float* new_lp, const float* old_lp, const float* ref_lp,
                                 const float* mask, const float* adv, float* grad, float* stats,
                                 i64 N, i64 T, float clip_eps, float beta, float scale) {
    i64 k = (i64)blockIdx.x * blockDim.x + threadIdx.x;     // flat token index = i * T + t
    if (k >= N * T) return;
    if (mask[k] == 0.0f) {                                  // padding: no loss, no gradient
        grad[k] = 0.0f;
        return;
    }
    float A = adv[k / T];                                   // one advantage per answer (row i)

    float ratio = expf(new_lp[k] - old_lp[k]);
    float ratio_clipped = fminf(fmaxf(ratio, 1.0f - clip_eps), 1.0f + clip_eps);
    float unclipped = ratio * A;
    float clipped = ratio_clipped * A;

    float loss, g, was_clipped;
    if (unclipped <= clipped) {        // min() picks the unclipped term: normal policy gradient
        loss = -unclipped;
        g = -A * ratio;
        was_clipped = 0.0f;
    } else {                           // min() picks the clipped term: it is constant, gradient 0
        loss = -clipped;
        g = 0.0f;
        was_clipped = 1.0f;
    }

    float kl = 0.0f;
    if (beta > 0.0f) {                 // pull towards the reference (base) model
        float d = ref_lp[k] - new_lp[k];
        kl = expf(d) - d - 1.0f;
        loss += beta * kl;
        g += beta * (1.0f - expf(d));
    }

    grad[k] = scale * g;
    atomicAdd(&stats[0], scale * loss);          // the loss value
    atomicAdd(&stats[1], scale * kl);            // mean KL per token (for the log)
    atomicAdd(&stats[2], scale * was_clipped);   // fraction of clipped tokens (for the log)
}

// ---- host functions (called from Python with raw GPU pointers) ----------------------------------
static unsigned blocks(i64 n) { return (unsigned)((n + 255) / 256); }

extern "C" {

void group_advantage(const float* rewards, float* adv, i64 n_groups, i64 G, float eps) {
    group_advantage_kernel<<<blocks(n_groups), 256>>>(rewards, adv, n_groups, G, eps);
}

// stats must hold 3 zeros on entry: [loss, mean kl, clip fraction]. ref_lp may be NULL when beta = 0.
void grpo_loss(const float* new_lp, const float* old_lp, const float* ref_lp, const float* mask,
               const float* adv, float* grad, float* stats, i64 N, i64 T,
               float clip_eps, float beta, float scale) {
    grpo_loss_kernel<<<blocks(N * T), 256>>>(new_lp, old_lp, ref_lp, mask, adv, grad, stats,
                                             N, T, clip_eps, beta, scale);
}

int last_cuda_error() {
    cudaDeviceSynchronize();
    return (int)cudaGetLastError();
}

}
