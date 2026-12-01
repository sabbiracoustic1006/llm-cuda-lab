# The policy: Qwen2.5-3B-Instruct in bf16 with LoRA adapters (peft).
# Helpers to sample answers in a batch (KV cache) and to get per-token log-probs of the answers.
from dataclasses import dataclass

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    import subprocess
    import sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)
    from peft import LoraConfig, get_peft_model

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def half_dtype():
    """bf16 on Ampere and newer (L4, A100). fp16 on older GPUs such as the T4 (no native bf16)."""
    if torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def load_policy(name, lora_r, lora_alpha, grad_ckpt=True):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"                      # prompts end at the same column -> answers start together
    model = AutoModelForCausalLM.from_pretrained(name, dtype=half_dtype(), attn_implementation="sdpa").cuda()
    # Sample from the model's own distribution, so the log-probs we train on match what we sampled.
    # (Qwen's defaults are temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.05.)
    gen = model.generation_config
    gen.temperature = 1.0
    gen.top_p = 1.0
    gen.top_k = 0
    gen.repetition_penalty = 1.0
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, target_modules=LORA_TARGETS,
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    return tok, model


@dataclass
class Batch:
    seqs: torch.Tensor     # (n, P + T) prompt tokens (left padded) then answer tokens
    attn: torch.Tensor     # (n, P + T) 1 = real token
    cmask: torch.Tensor    # (n, T) 1 = answer token (up to and including the end token)
    P: int                 # prompt width
    texts: list            # n decoded answers


def answer_mask(comp, eos_ids):
    """comp: (n, T) generated tokens. 1 up to and including the first end token, 0 after it."""
    n, T = comp.shape
    is_eos = torch.zeros_like(comp, dtype=torch.bool)
    for e in eos_ids:
        is_eos = is_eos | (comp == e)
    first = torch.full((n,), T, device=comp.device)            # no end token -> keep all T tokens
    has_eos = is_eos.any(dim=1)
    first[has_eos] = is_eos[has_eos].float().argmax(dim=1)      # argmax = index of the first end token
    cols = torch.arange(T, device=comp.device)
    return (cols[None, :] <= first[:, None]).long()             # (n, T)


@torch.no_grad()
def generate(model, tok, prompts, n_per_prompt, max_new_tokens, greedy=False):
    """Sample n_per_prompt answers for each prompt in ONE generate call (batched, KV cache)."""
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    ids = enc.input_ids.repeat_interleave(n_per_prompt, dim=0)          # (n, P)
    attn = enc.attention_mask.repeat_interleave(n_per_prompt, dim=0)    # (n, P)
    model.eval()                                    # eval mode: no gradient checkpointing, KV cache on
    out = model.generate(input_ids=ids, attention_mask=attn, do_sample=not greedy,
                         max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
    P = ids.shape[1]
    comp = out[:, P:]                                                    # (n, T)
    eos_ids = model.generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    cmask = answer_mask(comp, eos_ids)
    texts = []
    for i in range(len(comp)):
        texts.append(tok.decode(comp[i][cmask[i].bool()], skip_special_tokens=True))
    return Batch(seqs=out, attn=torch.cat([attn, cmask], dim=1), cmask=cmask, P=P, texts=texts)


def trim(seqs, attn, cmask, P):
    """Drop columns that are padding in every row (left prompt padding, right answer padding)."""
    left = int(attn[:, :P].any(dim=0).nonzero()[0])
    T = int(cmask.sum(dim=1).max())
    return seqs[:, left:P + T], attn[:, left:P + T], T


def token_logps(model, seqs, attn, T):
    """log p(token) of the last T tokens of each row (the answer). seqs, attn: (m, L). Returns (m, T)."""
    pos = (attn.cumsum(dim=1) - 1).clamp(min=0)                          # positions skip the left padding
    out = model(input_ids=seqs, attention_mask=attn, position_ids=pos, use_cache=False, logits_to_keep=T + 1)
    logits = out.logits[:, :-1, :].float()                               # (m, T, V): column j predicts token j+1
    targets = seqs[:, -T:]                                               # (m, T)
    return torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def versions():
    import peft
    return {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
