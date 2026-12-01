# Where does generation time go on this GPU? Decode-step time for batch sizes, LoRA on vs off.
import time

import torch

from mbpp_data import load_mbpp, make_prompt
from policy import load_policy


def timed_generate(model, tok, prompts, n_new):
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    torch.cuda.synchronize()
    t0 = time.time()
    out = model.generate(**enc, do_sample=True, max_new_tokens=n_new, min_new_tokens=n_new,
                         pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    return time.time() - t0, out.shape[1] - enc.input_ids.shape[1]


tok, model = load_policy("Qwen/Qwen2.5-3B-Instruct", 16, 32)
model.eval()
train, _ = load_mbpp()
base_prompts = [make_prompt(tok, p) for p in train[:32]]
for n in (64, 128):                                   # 256 runs out of memory in prefill on a T4
    prompts = (base_prompts * 8)[:n]
    timed_generate(model, tok, prompts[:8], 4)                       # warm-up
    t1, _ = timed_generate(model, tok, prompts, 1)                   # prefill (+1 token)
    t65, k = timed_generate(model, tok, prompts, 65)
    ms = 1000 * (t65 - t1) / 64
    with model.disable_adapter():
        u1, _ = timed_generate(model, tok, prompts, 1)
        u65, _ = timed_generate(model, tok, prompts, 65)
    ms_off = 1000 * (u65 - u1) / 64
    print(f"batch {n}: prefill {t1:.2f}s | decode {ms:.0f} ms/step with LoRA, {ms_off:.0f} ms/step LoRA off | "
          f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
