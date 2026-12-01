# llm-cuda-lab

Five LLM methods on a 3B model, each with a small hand-written CUDA kernel.
This is a learning project: short code, real runs, honest numbers.

Write-up with figures: https://sabbiracoustic1006.github.io/blogs/llm-in-cuda.html

- Model: `Qwen/Qwen2.5-3B-Instruct` (3.086 B parameters)
- GPU: one NVIDIA L4 (24 GB) on Google Colab, CUDA 13, PyTorch 2.14.1+cu130

## How it works

The kernels are plain `.cu` files in `kernels/`. `cuda_lib.py` builds them with `nvcc` into one shared
library and calls them with `ctypes`. Each kernel gets the raw address of a PyTorch tensor
(`tensor.data_ptr()`), so there is no copy. PyTorch does the matrix products of the frozen model and
the optimizer step. The part that makes each method what it is runs in my kernels.

`test_kernels.py` checks every kernel against plain PyTorch (output and gradient).

| File | What the kernels do |
|---|---|
| `kernels/quant.cu` | scale per group, INT8 and packed INT4 quantize / dequantize |
| `kernels/lora.cu` | LoRA forward `s (x A^T) B^T` and its backward pass |
| `kernels/logprob.cu` | log-probability of the chosen token and its gradient (cross-entropy) |
| `kernels/dpo.cu` | sum of token log-probs per answer, DPO loss and gradient |
| `rl_coding/kernels/grpo.cu` | GRPO: group-relative advantage, clipped loss + KL and its gradient |

## Results

### 1. Quantization (`quant_eval.py`)

All linear layers of the transformer blocks (2.775 B weights) are quantized and
rebuilt with the kernels. Perplexity on WikiText-2 test, 40 windows of 1,024 tokens. Lower is better.

| Setting | Bits per weight | Size | Perplexity |
|---|---|---|---|
| FP16 (baseline) | 16.00 | 5.17 GB | 9.56 |
| INT8 tensor | 8.00 | 2.58 GB | 9.90 |
| INT8 channel | 8.01 | 2.59 GB | 9.60 |
| INT8 group128 | 8.25 | 2.67 GB | 9.56 |
| INT4 tensor | 4.00 | 1.29 GB | 228 million |
| INT4 channel | 4.01 | 1.30 GB | 1.5 million |
| INT4 group128 | 4.25 | 1.37 GB | 15.15 |
| INT4 group32 | 5.00 | 1.61 GB | 12.06 |

"tensor" = one scale per matrix, "channel" = one per output row, "group128" = one per 128 weights.
This is plain rounding to the nearest value with an absmax scale, with no calibration data.

### 2. LoRA and 3. QLoRA (`lora_train.py lora`, `lora_train.py qlora`)

Banking77 intent classification (77 intents, the model writes the intent name). LoRA rank 8
on `q_proj` and `v_proj` (1,843,200 trained weights), 500 steps of 4
examples, tested on 500 test messages. The QLoRA run keeps the frozen base as packed INT4
(group size 128) and rebuilds each layer's weights with the kernel when the layer runs.

| | LoRA (16-bit base) | QLoRA (4-bit base) |
|---|---|---|
| Base weights on the GPU | 5.85 GB | 1.95 GB |
| Peak memory in training | 15.45 GB | 11.51 GB |
| Time per step | 0.68 s | 0.89 s |
| Accuracy before training | 52.6% | 32.8% |
| Accuracy after training | 74.2% | 73.8% |

Note: the QLoRA paper uses the NF4 code and also quantizes the scales. This repo uses plain INT4.

### 4. DPO (`dpo_train.py`)

Controlled sentiment on IMDb, as in the first experiment of the DPO paper, in small. The start model
writes 4 continuations for each of 1,500 review openings. A sentiment classifier
(`siebert/sentiment-roberta-large-english`) picks the most positive as "chosen" and the most negative as "rejected"
(599 pairs). 300 DPO steps train a LoRA path (beta = 0.1).

Share of positive continuations on 200 new openings (greedy, same classifier):
**68.0% before, 98.5% after.**

### 5. GRPO for a coding model (`rl_coding/train_grpo.py`)

The model writes 8 answers for each MBPP problem. A sandbox runs each answer against the tests, and the share of
passed tests is the reward. GRPO compares each answer with the mean of its own group.
80 steps, LoRA rank 16, one T4 GPU, 1.8 hours.

| | Before | After 80 steps |
|---|---|---|
| Held-out MBPP problems solved (500, one greedy answer) | 267 (53.4%) | 294 (58.8%) |

Training fixed 46 problems and broke 19. One run, one seed.
The prompt format is my own, so the score does not compare with published MBPP scores.
Details, limits and examples: [`rl_coding/RESULTS.md`](rl_coding/RESULTS.md).

![GRPO training curve](rl_coding/results/grpo_curve.png)

### Speed of the simple kernels (`bench_kernels.py`)

| Step | My kernel | PyTorch |
|---|---|---|
| LoRA, one layer, forward + backward | 0.71 ms | 0.61 ms |
| Token log-probability, forward + backward | 15.02 ms | 0.74 ms |
| INT4 quantize + dequantize, 22.5 M weights | 1.40 ms | 4.22 ms |

The kernels are the plain version (one thread per output number). They are written to be read.

## Run it

On a machine with an NVIDIA GPU, `nvcc`, PyTorch, `transformers` and `datasets`:

```
python test_kernels.py          # every kernel against PyTorch
python quant_eval.py            # results/quant.json
python lora_train.py lora       # results/lora.json
python lora_train.py qlora      # results/qlora.json
python dpo_train.py             # results/dpo.json
python bench_kernels.py         # results/bench.json
```

`sync.sh` and `job.sh` are small helpers for a Colab session opened with the Colab CLI.

All numbers above are in `results/*.json`, from single runs.
