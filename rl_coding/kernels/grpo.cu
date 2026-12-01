/**
 * @file grpo.cu
 * @brief GRPO (Group Relative Policy Optimization): the advantage of each answer, and the clipped loss.
 *
 *   1. group_advantage_kernel : turns the rewards of each group of answers into advantages
 *   2. grpo_loss_kernel       : clipped policy-gradient loss (plus an optional KL term to a reference
 *                               model) and its gradient with respect to the new token log-probabilities
 *
 * The model forward and backward passes stay in PyTorch. These kernels do only the GRPO math.
 * PyTorch owns all memory: every pointer is tensor.data_ptr() of a contiguous float32 CUDA tensor.
 */
#include <cuda_runtime.h>
#include <math.h>

typedef long long i64;

/**
 * @brief Group-relative advantage: how much better an answer is than the other answers to its prompt.
 *
 *     mean      = (1 / G) * sum_j reward_j
 *     std       = sqrt( (1 / G) * sum_j (reward_j - mean)^2 )
 *     advantage = (reward - mean) / (std + eps)
 *
 * @param rewards     One reward per answer. The answers to one prompt sit next to each other.
 * @param advantages  Output, same layout as rewards.
 * @param num_groups  Number of prompts.
 * @param group_size  Answers per prompt (G).
 * @param eps         Keeps the division safe when all rewards of a group are equal.
 */
__global__ void group_advantage_kernel(const float* rewards, float* advantages, i64 num_groups, i64 group_size, float eps) {
    i64 group = (i64)blockIdx.x * blockDim.x + threadIdx.x;     // One thread per prompt
    if (group >= num_groups) return;

    const float* group_rewards = rewards + group * group_size;  // The rewards of this prompt's answers

    float mean = 0.0f;
    for (i64 j = 0; j < group_size; j++) {
        mean += group_rewards[j];
    }
    mean /= (float)group_size;                                  // First pass: the mean reward of the group

    float variance = 0.0f;
    for (i64 j = 0; j < group_size; j++) {
        variance += (group_rewards[j] - mean) * (group_rewards[j] - mean);
    }
    float std = sqrtf(variance / (float)group_size);            // Second pass: the spread of the group

    for (i64 j = 0; j < group_size; j++) {
        advantages[group * group_size + j] = (group_rewards[j] - mean) / (std + eps);   // Positive = better than the group
    }
}

/**
 * @brief Clipped policy-gradient loss with an optional KL term, and its gradient.
 *
 * All token inputs are on a [num_answers, max_len] grid. Padding has mask = 0.
 *
 *     ratio = exp(logp_new - logp_old)                       how much more likely the token is now
 *     pg    = -min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A)
 *     kl    = exp(logp_ref - logp_new) - (logp_ref - logp_new) - 1          always >= 0
 *     loss  = norm * sum over answer tokens of (pg + beta * kl)             norm = 1 / number of tokens
 *
 * Gradient of one token's term with respect to logp_new (note d ratio / d logp_new = ratio):
 *
 *     d pg / d logp_new = -A * ratio    when the unclipped term is the smaller one
 *                       = 0             when the clipped term is smaller
 *     d kl / d logp_new = 1 - exp(logp_ref - logp_new)
 *
 * @param logp_new     Token log-probabilities under the model after the last update.
 * @param logp_old     The same under the model that sampled the answers.
 * @param logp_ref     The same under the frozen reference model. May be NULL when beta = 0.
 * @param mask         1 on answer tokens, 0 on padding.
 * @param advantages   One advantage per answer (per row).
 * @param grad         Output: gradient of the loss with respect to logp_new.
 * @param stats        Output, 3 numbers, zero on entry: [loss, mean KL, share of clipped tokens].
 * @param num_answers  Rows of the grid.
 * @param max_len      Columns of the grid.
 * @param clip_eps     Half width of the trust region around ratio = 1.
 * @param beta         Weight of the KL term.
 * @param norm         1 / number of answer tokens.
 */
__global__ void grpo_loss_kernel(const float* logp_new, const float* logp_old, const float* logp_ref,
                                 const float* mask, const float* advantages, float* grad, float* stats,
                                 i64 num_answers, i64 max_len, float clip_eps, float beta, float norm) {
    i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;       // One thread per token
    if (idx >= num_answers * max_len) return;

    if (mask[idx] == 0.0f) {                                    // Padding: no loss and no gradient
        grad[idx] = 0.0f;
        return;
    }

    float advantage = advantages[idx / max_len];                // Every token of an answer shares its advantage

    float ratio = expf(logp_new[idx] - logp_old[idx]);          // > 1 means the token is more likely now
    float ratio_clipped = fminf(fmaxf(ratio, 1.0f - clip_eps), 1.0f + clip_eps);
    float unclipped = ratio * advantage;
    float clipped = ratio_clipped * advantage;

    float loss;
    float token_grad;
    float was_clipped;
    if (unclipped <= clipped) {                                 // min() keeps the unclipped term: a normal policy gradient
        loss = -unclipped;
        token_grad = -advantage * ratio;
        was_clipped = 0.0f;
    } else {                                                    // min() keeps the clipped term: a constant, so the gradient is 0
        loss = -clipped;
        token_grad = 0.0f;
        was_clipped = 1.0f;
    }

    float kl = 0.0f;
    if (beta > 0.0f) {                                          // Optional pull back to the reference model
        float gap = logp_ref[idx] - logp_new[idx];
        kl = expf(gap) - gap - 1.0f;
        loss += beta * kl;
        token_grad += beta * (1.0f - expf(gap));
    }

    grad[idx] = norm * token_grad;
    atomicAdd(&stats[0], norm * loss);                          // Many threads add into one number, so the add must be atomic
    atomicAdd(&stats[1], norm * kl);
    atomicAdd(&stats[2], norm * was_clipped);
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
