from typing import cast
import torch
import torch.nn as nn
import torch.nn.functional as F
from rope import apply_rope, precompute_rope_freqs


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and fused SDPA."""

    def __init__(self, n_embd: int, n_head: int, block_size: int):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.n_head = n_head
        self.n_embd = n_embd
        self.head_dim = n_embd // n_head

        cos, sin = precompute_rope_freqs(self.head_dim, block_size)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()

        all_projections: torch.Tensor = self.c_attn(x)
        q, k, v = [
            proj.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            for proj in all_projections.split(self.n_embd, dim=2)
        ]

        # Apply Rotary Positional Embeddings to Q and K
        cos = cast(torch.Tensor, self.rope_cos)[:T]
        sin = cast(torch.Tensor, self.rope_sin)[:T]
        q, k = apply_rope(q, k, cos, sin)

        # Fused causal scaled dot-product attention (optimized for MPS/Metal)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class SwiGLUMLP(nn.Module):
    """Qwen/Llama-style SwiGLU Feed-Forward Network."""

    def __init__(self, n_embd: int, hidden_dim: int | None = None):
        super().__init__()
        if hidden_dim is None:
            # Standard ~2.67x expansion rounded to a multiple of 8 for hardware efficiency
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
        self.ln_1 = nn.RMSNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
        self.ln_2 = nn.RMSNorm(n_embd)
        self.mlp = SwiGLUMLP(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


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
                ln_f=nn.RMSNorm(n_embd),
            )
        )
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, t = idx.size()
        assert (
            t <= self.block_size
        ), f"Cannot forward sequence of length {t}, block size is {self.block_size}"

        hidden_blocks = cast(nn.ModuleList, self.transformer.h)
        wte_layer = cast(nn.Embedding, self.transformer.wte)
        ln_f_layer = cast(nn.RMSNorm, self.transformer.ln_f)

        # RoPE injects position inside attention, so only token embeddings are needed here
        x: torch.Tensor = wte_layer(idx)  # (B, T, C)

        for block in hidden_blocks:
            x = block(x)

        x = ln_f_layer(x)
        logits: torch.Tensor = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        eos_id: int,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 15,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self.forward(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if idx_next.item() == eos_id:
                break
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
