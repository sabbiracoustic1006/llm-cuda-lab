# Task 1: quantize the weights of a 3B LLM with our own CUDA kernels and measure what it costs.
# For each setting: quantize every linear layer of the transformer blocks, dequantize it again,
# put the result back in the model, and measure the perplexity on WikiText-2.
import json
import math
import os
import time

import datasets
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import cuda_lib

MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-3B-Instruct")
WINDOW = 1024
MAX_WINDOWS = 40


def perplexity(model, ids):
    total_nll = 0.0
    total_tok = 0
    with torch.no_grad():
        for w in range(MAX_WINDOWS):
            chunk = ids[w * WINDOW:(w + 1) * WINDOW].unsqueeze(0).cuda()
            if chunk.shape[1] < 2:
                break
            out = model(chunk, labels=chunk)
            n = chunk.shape[1] - 1
            total_nll += out.loss.float().item() * n
            total_tok += n
    return math.exp(total_nll / total_tok), total_tok


def reference(w, bits, group_size):
    """The same math in plain PyTorch, to check the kernels."""
    qmax = 127.0 if bits == 8 else 7.0
    flat = w.reshape(-1)
    pad = (-flat.numel()) % group_size
    groups = torch.nn.functional.pad(flat, (0, pad)).reshape(-1, group_size)
    # Divide by a GPU tensor, not by a Python number: PyTorch turns "x / number" into "x * (1 / number)",
    # which can differ from a true division in the last bit, and then a tie rounds the other way.
    scale = groups.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / torch.tensor(qmax, device=w.device)
    v = (groups / scale).clamp(-qmax, qmax)
    # roundf rounds half away from zero. Do the +0.5 in float64, so the sum itself is not rounded.
    q = (torch.sign(v).double() * torch.floor(v.double().abs() + 0.5)).float()
    return (q * scale).reshape(-1)[:flat.numel()].reshape(w.shape)


def group_size_of(kind, w):
    if kind == "tensor":
        return w.numel()
    if kind == "channel":
        return w.shape[1]                # one scale per output row
    return int(kind.replace("group", ""))


def main():
    cuda_lib.build(("quant",))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    data = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(data["text"]), return_tensors="pt").input_ids[0]

    layers = [(n, m) for (n, m) in model.model.layers.named_modules() if isinstance(m, torch.nn.Linear)]
    originals = {n: m.weight.detach().cpu().clone() for (n, m) in layers}
    n_weights = sum(w.numel() for w in originals.values())
    n_total = sum(p.numel() for p in model.parameters())
    print(f"model {MODEL}: {n_total / 1e9:.3f} B parameters, {len(layers)} linear layers with {n_weights / 1e9:.3f} B weights")

    rows = []
    (ppl, n_tok) = perplexity(model, ids)
    rows.append({"name": "FP16 (baseline)", "bits": 16, "granularity": "-", "bits_per_weight": 16.0,
                 "size_gb": round(n_weights * 2 / 2**30, 3), "rel_error": 0.0, "perplexity": round(ppl, 3), "seconds": 0.0})
    print(rows[-1], flush=True)

    configs = [(8, "tensor"), (8, "channel"), (8, "group128"),
               (4, "tensor"), (4, "channel"), (4, "group128"), (4, "group32")]
    for (bits, kind) in configs:
        n_bytes = 0
        err = 0.0
        ref = 0.0
        seconds = 0.0
        checked = False
        for (name, mod) in layers:
            w = originals[name].cuda().float().contiguous()
            gs = group_size_of(kind, w)
            torch.cuda.synchronize()
            t0 = time.time()
            (q, scales) = cuda_lib.quantize(w, bits, gs)
            w_hat = cuda_lib.dequantize(q, scales, bits, gs, w.shape)
            torch.cuda.synchronize()
            seconds += time.time() - t0
            if not checked:                      # check the kernels against PyTorch once per setting
                cuda_lib.check()
                diff = (w_hat - reference(w, bits, gs)).abs().max().item()
                assert diff < 1e-6, f"kernel and PyTorch differ by {diff}"
                checked = True
            n_bytes += q.numel() + scales.numel() * 4
            err += ((w_hat - w) ** 2).sum().item()
            ref += (w ** 2).sum().item()
            mod.weight.data.copy_(w_hat.half())
            del w, q, scales, w_hat
        (ppl, _) = perplexity(model, ids)
        rows.append({"name": f"INT{bits} {kind}", "bits": bits, "granularity": kind,
                     "bits_per_weight": round(n_bytes * 8 / n_weights, 3), "size_gb": round(n_bytes / 2**30, 3),
                     "rel_error": round(math.sqrt(err / ref), 5), "perplexity": round(ppl, 3), "seconds": round(seconds, 2)})
        print(rows[-1], flush=True)

    result = {"model": MODEL, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "params_billion": round(n_total / 1e9, 3), "quantized_weights_billion": round(n_weights / 1e9, 3),
              "eval": f"WikiText-2 test, first {n_tok} tokens, windows of {WINDOW}", "rows": rows}
    os.makedirs("results", exist_ok=True)
    json.dump(result, open("results/quant.json", "w"), indent=1)
    print("DONE results/quant.json")


if __name__ == "__main__":
    main()
