from typing import cast
import torch
import torch.nn as nn
import torch.nn.functional as F
from rope import precompute_rope_freqs, rotate_half

KVCache = list[tuple[torch.Tensor, torch.Tensor]]
ModelOut = tuple[torch.Tensor, torch.Tensor, KVCache]


class RMSNorm(nn.Module):
    """ONNX-compatible RMSNorm matching nn.RMSNorm state_dict keys ('weight')."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with exact sliding-window RoPE + KV-cache."""

    def __init__(self, n_embd: int, n_head: int, block_size: int):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.n_head = n_head
        self.n_embd = n_embd
        self.head_dim = n_embd // n_head
        self.block_size = block_size

        cos, sin = precompute_rope_freqs(self.head_dim, block_size)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, C = x.size()

        all_projections: torch.Tensor = self.c_attn(x)
        q, k, v = [
            proj.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            for proj in all_projections.split(self.n_embd, dim=2)
        ]

        # Concatenate UNROTATED k and v with cache, then slide window to block_size
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
            # Unconditional slice so ONNX always exports the 384-token window cap
            k = k[:, :, -self.block_size :, :]
            v = v[:, :, -self.block_size :, :]

        present_kv = (k, v) if use_cache else None

        # Apply RoPE dynamically over the active window [0 .. k_len - 1]
        k_len = k.size(2)
        cos = cast(torch.Tensor, self.rope_cos)[:k_len]
        sin = cast(torch.Tensor, self.rope_sin)[:k_len]

        # Rotate all cached/current keys to positions [0 .. k_len - 1]
        k_rot = (k * cos.unsqueeze(0).unsqueeze(0)) + (
            rotate_half(k) * sin.unsqueeze(0).unsqueeze(0)
        )
        # Rotate queries to their matching trailing positions [k_len - T .. k_len - 1]
        q_cos = cos[-T:].unsqueeze(0).unsqueeze(0)
        q_sin = sin[-T:].unsqueeze(0).unsqueeze(0)
        q_rot = (q * q_cos) + (rotate_half(q) * q_sin)

        # Explicit causal attention (unconditional so ONNX always exports the mask)
        scale = 1.0 / (self.head_dim**0.5)
        att = torch.matmul(q_rot, k_rot.transpose(-2, -1)) * scale

        k_len = k_rot.size(2)
        q_pos = torch.arange(k_len - T, k_len, device=x.device).unsqueeze(1)  # (T, 1)
        k_pos = torch.arange(0, k_len, device=x.device).unsqueeze(0)  # (1, k_len)
        causal_mask = k_pos <= q_pos  # (T, k_len)

        att = att.masked_fill(~causal_mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = torch.matmul(att, v)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y), present_kv


class SwiGLUMLP(nn.Module):
    """Qwen/Llama-style SwiGLU Feed-Forward Network."""

    def __init__(self, n_embd: int, hidden_dim: int | None = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = int(8 * n_embd / 3)
            hidden_dim = ((hidden_dim + 7) // 8) * 8

        self.gate_proj = nn.Linear(n_embd, hidden_dim, bias=False)
        self.up_proj = nn.Linear(n_embd, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """Transformer Decoder Block with RMSNorm, RoPE Attention, and SwiGLU."""

    def __init__(self, n_embd: int, n_head: int, block_size: int):
        super().__init__()
        self.ln_1 = RMSNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
        self.ln_2 = RMSNorm(n_embd)
        self.mlp = SwiGLUMLP(n_embd)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, present_kv = self.attn(
            self.ln_1(x), past_kv=past_kv, use_cache=use_cache
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, present_kv


class ABCTransformer(nn.Module):
    """Modernized Decoder-Only Transformer (RoPE + RMSNorm + SwiGLU)."""

    def __init__(
        self,
        vocab_size: int,
        n_embd: int,
        n_head: int,
        n_layer: int,
        block_size: int,
    ):
        super().__init__()
        self.block_size = block_size
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(vocab_size, n_embd),
                h=nn.ModuleList(
                    [Block(n_embd, n_head, block_size) for _ in range(n_layer)]
                ),
                ln_f=RMSNorm(n_embd),
            )
        )
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ):
        _, t = idx.size()
        assert (
            t <= self.block_size
        ), f"Cannot forward sequence of length {t}, block size is {self.block_size}"

        hidden_blocks = cast(nn.ModuleList, self.transformer.h)
        wte_layer = cast(nn.Embedding, self.transformer.wte)
        ln_f_layer = cast(RMSNorm, self.transformer.ln_f)

        x: torch.Tensor = wte_layer(idx)
        new_kvs: KVCache | None = [] if use_cache else None

        for i, block in enumerate(hidden_blocks):
            layer_past = past_kvs[i] if past_kvs is not None else None
            x, present_kv = block(x, past_kv=layer_past, use_cache=use_cache)
            if use_cache and new_kvs is not None:
                new_kvs.append(present_kv)

        x = ln_f_layer(x)
        logits: torch.Tensor = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        if use_cache:
            return logits, loss, new_kvs
        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        idx: torch.Tensor,
        eos_id: int,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 15,
    ) -> torch.Tensor:
        # Prefill: Process initial prompt once and build KV-cache
        idx_cond = idx[:, -self.block_size :]
        logits, _, past_kvs = cast(ModelOut, self.forward(idx_cond, use_cache=True))

        for _ in range(max_new_tokens):
            logits_step = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits_step, min(top_k, logits_step.size(-1)))
                logits_step[logits_step < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits_step, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

            if idx_next.item() == eos_id:
                break

            #  Decode: Pass ONLY the single newly generated token
            logits, _, past_kvs = cast(
                ModelOut, self.forward(idx_next, past_kvs=past_kvs, use_cache=True)
            )

        return idx


if __name__ == "__main__":
    from config.cfg import block_size, n_embd, n_head, n_layer, tokenizer_file
    from tokenizer import CharTokenizer

    vocab_size = CharTokenizer.load(tokenizer_file).vocab_size

    model = ABCTransformer(
        vocab_size=vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        block_size=block_size,
    )

    for name, param in model.named_parameters():
        print(f"{name}: {param.shape} -> {param.numel()}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"total parameters: {total_params}")
