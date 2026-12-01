/**
 * @file logprob.cu
 * @brief Log-probability of the target token, and its gradient.
 *
 *     logp[i] = logits[i, y_i] - log( sum_v exp(logits[i, v]) )
 *
 * All the training losses here are built from this number:
 *     cross-entropy (LoRA, QLoRA):  loss = -mean_i logp[i]
 *     DPO and GRPO:                 sums of logp over the tokens of an answer
 *
 * Gradient, with g[i] = dLoss/dlogp[i]:
 *
 *     dLoss/dlogits[i, v] = g[i] * ( [v == y_i] - softmax[i, v] )
 *
 * logits: [num_tokens, vocab], row-major float32. One row is one token position.
 */
#include <cuda_runtime.h>
#include <math.h>

typedef long long i64;

/**
 * @brief Forward pass: the log-probability of the target token of each row.
 *
 * @param logits       Model outputs, [num_tokens, vocab].
 * @param targets      The token that should come next, one per row.
 * @param logp         Output: log-probability of the target, one per row.
 * @param log_sum_exp  Output: log of the sum of exp over the row. The backward pass reads it.
 * @param num_tokens   Number of rows.
 * @param vocab        Vocabulary size.
 */
__global__ void token_logprob(const float* logits, const int* targets, float* logp, float* log_sum_exp, int num_tokens, int vocab) {
    int token = blockIdx.x * blockDim.x + threadIdx.x;          // One thread per row
    if (token >= num_tokens) return;

    const float* row = logits + (i64)token * vocab;

    float largest = row[0];
    for (int v = 1; v < vocab; v++) {
        largest = fmaxf(largest, row[v]);                       // First pass: the largest logit of the row
    }

    float sum = 0.0f;
    for (int v = 0; v < vocab; v++) {
        sum += expf(row[v] - largest);                          // Second pass: every exponent is <= 0, so no overflow
    }

    log_sum_exp[token] = largest + logf(sum);                   // Put the largest logit back
    logp[token] = row[targets[token]] - log_sum_exp[token];
}

/**
 * @brief Backward pass: gradient of the loss with respect to every logit.
 *
 * @param logits       Model outputs, [num_tokens, vocab].
 * @param targets      The target token of each row.
 * @param log_sum_exp  Saved by token_logprob.
 * @param grad_logp    Gradient of the loss with respect to logp, one per row.
 * @param grad_logits  Output, [num_tokens, vocab].
 * @param num_tokens   Number of rows.
 * @param vocab        Vocabulary size.
 */
__global__ void token_logprob_grad(const float* logits, const int* targets, const float* log_sum_exp, const float* grad_logp,
                                   float* grad_logits, int num_tokens, int vocab) {
    i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;       // One thread per logit
    if (idx >= (i64)num_tokens * vocab) return;

    int token = (int)(idx / vocab);
    int v = (int)(idx % vocab);

    float prob = expf(logits[idx] - log_sum_exp[token]);        // Softmax probability of token v
    float onehot = (v == targets[token]) ? 1.0f : 0.0f;         // 1 only at the target token
    grad_logits[idx] = grad_logp[token] * (onehot - prob);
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
