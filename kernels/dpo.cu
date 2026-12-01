/**
 * @file dpo.cu
 * @brief DPO (Direct Preference Optimization) loss, and the sum of token log-probabilities per answer.
 *
 * For one pair (chosen answer, rejected answer) of the same prompt:
 *
 *     margin = beta * ( (logp_chosen - ref_chosen) - (logp_rejected - ref_rejected) )
 *     loss   = -log sigmoid(margin)
 *
 * logp is the log-probability of the whole answer under the model in training.
 * ref is the same number under the frozen start model, so it is a constant.
 * The loss is small when the trained model raises the chosen answer more than the rejected one,
 * compared with the start model. Gradient:
 *
 *     dloss/dlogp_chosen   = -beta * (1 - sigmoid(margin))
 *     dloss/dlogp_rejected = +beta * (1 - sigmoid(margin))
 */
#include <cuda_runtime.h>
#include <math.h>

typedef long long i64;

/**
 * @brief Log-probability of a whole answer: the sum of its token log-probabilities.
 *
 * @param token_logp   Log-probability of each token, [num_answers, max_len].
 * @param mask         1 on answer tokens, 0 on prompt tokens and padding. Same shape.
 * @param answer_logp  Output, one sum per answer.
 * @param num_answers  Number of answers.
 * @param max_len      Tokens per row.
 */
__global__ void sequence_sum(const float* token_logp, const float* mask, float* answer_logp, int num_answers, int max_len) {
    int answer = blockIdx.x * blockDim.x + threadIdx.x;         // One thread per answer
    if (answer >= num_answers) return;

    float sum = 0.0f;
    for (int t = 0; t < max_len; t++) {
        sum += token_logp[(i64)answer * max_len + t] * mask[(i64)answer * max_len + t];   // The mask drops prompt and padding
    }
    answer_logp[answer] = sum;
}

/**
 * @brief Backward pass of sequence_sum: every answer token gets the gradient of its answer.
 *
 * @param grad_answer  Gradient of the loss with respect to each answer sum.
 * @param mask         The mask used by sequence_sum.
 * @param grad_token   Output, [num_answers, max_len].
 * @param num_answers  Number of answers.
 * @param max_len      Tokens per row.
 */
__global__ void sequence_sum_grad(const float* grad_answer, const float* mask, float* grad_token, int num_answers, int max_len) {
    i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;       // One thread per token
    if (idx >= (i64)num_answers * max_len) return;

    grad_token[idx] = grad_answer[idx / max_len] * mask[idx];
}

/**
 * @brief DPO loss of each pair, and its gradient with respect to the two answer log-probabilities.
 *
 * @param logp_chosen    Trained model, chosen answer. One value per pair.
 * @param logp_rejected  Trained model, rejected answer.
 * @param ref_chosen     Frozen start model, chosen answer.
 * @param ref_rejected   Frozen start model, rejected answer.
 * @param beta           How strongly the trained model is held near the start model.
 * @param loss           Output: loss of each pair.
 * @param grad_chosen    Output: dloss/dlogp_chosen.
 * @param grad_rejected  Output: dloss/dlogp_rejected.
 * @param num_pairs      Number of pairs.
 */
__global__ void dpo_loss(const float* logp_chosen, const float* logp_rejected, const float* ref_chosen, const float* ref_rejected,
                         float beta, float* loss, float* grad_chosen, float* grad_rejected, int num_pairs) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;           // One thread per pair
    if (pair >= num_pairs) return;

    float gain_chosen = logp_chosen[pair] - ref_chosen[pair];         // How much the chosen answer went up since the start
    float gain_rejected = logp_rejected[pair] - ref_rejected[pair];   // The same for the rejected answer
    float margin = beta * (gain_chosen - gain_rejected);

    loss[pair] = fmaxf(-margin, 0.0f) + log1pf(expf(-fabsf(margin)));   // -log sigmoid(margin), in a form where exp() cannot overflow

    float sig = 1.0f / (1.0f + expf(-margin));
    grad_chosen[pair] = -beta * (1.0f - sig);                   // Push the chosen answer up
    grad_rejected[pair] = beta * (1.0f - sig);                  // Push the rejected answer down by the same amount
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
