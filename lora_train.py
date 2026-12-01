# Tasks 2 and 3: LoRA and QLoRA fine-tuning of a 3B LLM, with our own CUDA kernels.
#   python lora_train.py lora     -> 16-bit frozen base + LoRA
#   python lora_train.py qlora    -> 4-bit frozen base (our INT4 kernels) + LoRA
# Benchmark: Banking77 (77 customer intents). The model must answer with the exact intent name.
import json
import math
import os
import random
import sys
import time

import datasets
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import cuda_lib
import lora_layers

MODE = sys.argv[1] if len(sys.argv) > 1 else "lora"
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-3B-Instruct")
STEPS = int(os.environ.get("STEPS", 500))
BATCH = int(os.environ.get("BATCH", 4))
N_EVAL = int(os.environ.get("N_EVAL", 500))
LR = 2e-4
(RANK, ALPHA) = (8, 16)
GROUP = int(os.environ.get("GROUP", 128))


def build_prompt(tok, labels, text):
    system = ("You are a support assistant of a bank. Classify the customer message into exactly one intent "
              "from this list. Answer with the intent name only.\n" + ", ".join(labels))
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def accuracy(model, tok, labels, rows):
    """Greedy answers on the test rows. Correct = the answer is exactly the intent name."""
    tok.padding_side = "left"
    hits = 0
    for start in range(0, len(rows), 16):
        part = rows[start:start + 16]
        prompts = [build_prompt(tok, labels, r["text"]) for r in part]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=12, do_sample=False)
        answers = tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        for (r, a) in zip(part, answers):
            if a.strip().lower() == r["label_text"].lower():
                hits += 1
    return hits / len(rows)


def make_batch(tok, labels, rows):
    """Token ids for prompt + answer. The loss is taken on the answer tokens only."""
    tok.padding_side = "right"
    texts = []
    prompt_lens = []
    for r in rows:
        prompt = build_prompt(tok, labels, r["text"])
        prompt_lens.append(len(tok(prompt).input_ids))
        texts.append(prompt + r["label_text"] + tok.eos_token)
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    is_answer = torch.zeros_like(enc.input_ids, dtype=torch.bool)
    for (i, n) in enumerate(prompt_lens):
        is_answer[i, n:] = True
    is_answer &= enc.attention_mask.bool()
    return enc, is_answer


def main():
    random.seed(0)
    torch.manual_seed(0)
    cuda_lib.build()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda()
    model.eval()

    data = datasets.load_dataset("mteb/banking77")
    labels = sorted(set(data["train"]["label_text"]))
    train = list(data["train"])
    test = list(data["test"])
    random.shuffle(train)
    random.shuffle(test)
    test = test[:N_EVAL]

    if MODE == "qlora":
        lora_layers.quantize_base(model, GROUP)          # the base is now stored in 4 bits
    base_gb = torch.cuda.memory_allocated() / 2**30
    acc_before = accuracy(model, tok, labels, test)
    print(f"mode {MODE}: base on GPU {base_gb:.2f} GB, accuracy before training {acc_before:.3f}", flush=True)

    params = lora_layers.add_lora(model, ("q_proj", "v_proj"), RANK, ALPHA)
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    torch.cuda.reset_peak_memory_stats()
    log = []
    t_start = time.time()
    for step in range(STEPS):
        rows = train[step * BATCH:(step + 1) * BATCH]
        (enc, is_answer) = make_batch(tok, labels, rows)
        lr = LR * min(1.0, (step + 1) / 20) * 0.5 * (1 + math.cos(math.pi * step / STEPS))
        for group in opt.param_groups:
            group["lr"] = lr
        logits = model(**enc).logits                              # [B, T, V]
        # position t predicts token t+1: keep the positions whose next token is an answer token
        keep = is_answer[:, 1:]
        picked = logits[:, :-1][keep]                             # [m, V]
        target = enc.input_ids[:, 1:][keep]                       # [m]
        logp = cuda_lib.token_logprob(picked, target)             # our kernel
        loss = -logp.mean()                                       # cross-entropy
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        log.append({"step": step + 1, "loss": round(loss.item(), 4)})
        if (step + 1) % 25 == 0:
            recent = sum(x["loss"] for x in log[-25:]) / 25
            print(f"step {step + 1}/{STEPS} loss {recent:.4f} ({(time.time() - t_start) / (step + 1):.2f} s/step)", flush=True)
    train_s = time.time() - t_start
    peak_gb = torch.cuda.max_memory_allocated() / 2**30

    model.eval()
    acc_after = accuracy(model, tok, labels, test)
    result = {
        "mode": MODE, "model": MODEL, "gpu": torch.cuda.get_device_name(0), "benchmark": "Banking77 (mteb/banking77)",
        "base_storage": "INT4, group size %d (our kernels)" % GROUP if MODE == "qlora" else "bfloat16",
        "lora": {"rank": RANK, "alpha": ALPHA, "targets": ["q_proj", "v_proj"], "trainable_params": n_train},
        "steps": STEPS, "batch": BATCH, "train_examples": STEPS * BATCH, "lr": LR, "test_examples": len(test),
        "base_gpu_gb": round(base_gb, 2), "peak_train_gpu_gb": round(peak_gb, 2),
        "seconds_per_step": round(train_s / STEPS, 3), "train_minutes": round(train_s / 60, 1),
        "accuracy_before": round(acc_before, 4), "accuracy_after": round(acc_after, 4), "loss_log": log,
    }
    os.makedirs("results", exist_ok=True)
    json.dump(result, open(f"results/{MODE}.json", "w"), indent=1)
    print("RESULT", json.dumps({k: v for (k, v) in result.items() if k != "loss_log"}), flush=True)


if __name__ == "__main__":
    main()
