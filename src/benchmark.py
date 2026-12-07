import time
from typing import cast
import torch
import torch.nn.functional as F
from components import ABCTransformer
from config.cfg import (
    block_size,
    n_embd,
    n_head,
    n_layer,
    tokenizer_file,
    inference_weights_file,
)
from tokenizer import CharTokenizer

# Force CPU to simulate Render's environment
DEVICE = torch.device("cpu")
torch.set_num_threads(1)  # Simulates single-vCPU cloud container

tokenizer = CharTokenizer.load(tokenizer_file)
model = ABCTransformer(
    vocab_size=tokenizer.vocab_size,
    n_embd=n_embd,
    n_head=n_head,
    n_layer=n_layer,
    block_size=block_size,
)
state_dict = torch.load(inference_weights_file, map_location=DEVICE, weights_only=True)
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

prompt = 'X:3\nT:Tune\nM:3/4\nQ:1/4=200\nK:C\n|:"C"'
input_ids = [tokenizer.get_token_id("<bos>")] + tokenizer.encode(prompt)
idx = torch.tensor([input_ids], dtype=torch.long, device=DEVICE)
eos_id = tokenizer.get_token_id("<eos>")


@torch.inference_mode()
def generate_no_cache(idx_in: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    out = idx_in.clone()
    for _ in range(max_new_tokens):
        idx_cond = out[:, -model.block_size :]
        logits, _ = cast(
            tuple[torch.Tensor, torch.Tensor], model.forward(idx_cond, use_cache=False)
        )
        logits = logits[:, -1, :] / 0.8
        v, _ = torch.topk(logits, 15)
        logits[logits < v[:, [-1]]] = float("-inf")
        idx_next = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        out = torch.cat((out, idx_next), dim=1)
        if idx_next.item() == eos_id:
            break
    return out


# Warmup run (initializes PyTorch CPU kernels)
_ = model.generate(idx.clone(), eos_id=eos_id, max_new_tokens=20)

# 1. Benchmark WITHOUT KV-cache (fixed seed so both hit same token length)
torch.manual_seed(42)
t0 = time.perf_counter()
out_no_cache = generate_no_cache(idx, max_new_tokens=380)
t_no_cache = time.perf_counter() - t0
tokens_no_cache = out_no_cache.size(1) - idx.size(1)

# 2. Benchmark WITH KV-cache
torch.manual_seed(42)
t0 = time.perf_counter()
out_cached = model.generate(idx.clone(), eos_id=eos_id, max_new_tokens=380)
t_cached = time.perf_counter() - t0
tokens_cached = out_cached.size(1) - idx.size(1)

print(
    f"No Cache : {tokens_no_cache} tokens in {t_no_cache:.2f}s ({tokens_no_cache / t_no_cache:.1f} tok/s)"
)
print(
    f"KV-Cache : {tokens_cached} tokens in {t_cached:.2f}s ({tokens_cached / t_cached:.1f} tok/s)"
)
print(f"Speedup  : {t_no_cache / t_cached:.1f}x faster")
