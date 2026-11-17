# ==========================================
# TRANSFORMER MODEL ARCHITECTURE
# ==========================================

from typing import cast
import torch
import torch.nn as nn
import torch.nn.functional as F
from data import stoi


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with a mask to prevent looking into the future."""

    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head
        self.n_embd = n_embd
        # Causal mask register
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(block_size, block_size)).view(
                1, 1, block_size, block_size
            ),
        )

    def forward(self, x: torch.Tensor):
        # Input tensor x: (B, T, C) = (4, 32, 128), C: Token + Positional embeddings
        B, T, C = x.size()

        # Combined Q, K, V projection: (B, T, C * 3)
        all_projections: torch.Tensor = self.c_attn(x)

        # Separate Q, K, V for 4 heads: (B, 4, T, C/4)
        # (B, T, C * 3) -> 3 * (B, T, C) -> 3 * (B, T, 4, C/4) -> 3 * (B, 4, T, C/4)
        q, k, v = [
            x.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            for x in all_projections.split(self.n_embd, dim=2)
        ]

        # Scaled dot-product attention (pairwise token similarity scores)
        # (B, 4, T, C/4) * (B, 4, C/4, T) -> (B, 4, T, T)
        norm: float = 1.0 / (k.size(-1) ** 0.5)  # 1 / √dₖ, dₖ = c/4
        att = (q @ k.transpose(-2, -1)) * norm

        # bias = log(mask): (1, 1, block_size, block_size), upper triangle
        bias_tensor = cast(torch.Tensor, self.bias)

        # Masking: (B, 4, T, T), upper triangle replaced with -∞
        # Dynamic sequences might be shorter than max block_size.
        att = att.masked_fill(bias_tensor[:, :, :T, :T] == 0, float("-inf"))

        # Softmax (Row-normalized attention weights): (B, 4, T, T)
        att = F.softmax(att, dim=-1)

        #  Contextual value representation per head
        # (B, 4, T, T) * (B, 4, T, C/4) -> (B, 4, T, C/4)
        y = att @ v

        # Concatenated head outputs
        # (B, 4, T, C/4) -> (B, T, 4, C/4) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Final projected output: (B, T, C)
        return self.c_proj(y)


class Block(nn.Module):
    """A standard Transformer Decoder Block."""

    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd)
        )

    def forward(self, x):
        # Pre-LN to attn: Layer Norm is applied only to the branch of a residual connection
        x = x + self.attn(self.ln_1(x))
        # Pre-LN to mlp
        x = x + self.mlp(self.ln_2(x))
        return x


class ABCTransformer(nn.Module):
    """The main Decoder-Only Transformer network."""

    def __init__(self, vocab_size, n_embd=128, n_head=4, n_layer=4, block_size=64):
        super().__init__()
        self.block_size = block_size
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(vocab_size, n_embd),  # (V, C)
                wpe=nn.Embedding(block_size, n_embd),  # (S, C)
                h=nn.ModuleList(
                    [Block(n_embd, n_head, block_size) for _ in range(n_layer)]
                ),
                ln_f=nn.LayerNorm(n_embd),
            )
        )
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        device = idx.device
        b, t = idx.size()
        assert (
            t <= self.block_size
        ), f"Cannot forward sequence of length {t}, block size is {self.block_size}"

        # Inform type checker that the followng vars will come from nn.ModuleDict container:
        hidden_blocks = cast(nn.ModuleList, self.transformer.h)
        wte_layer = cast(nn.Embedding, self.transformer.wte)
        wpe_layer = cast(nn.Embedding, self.transformer.wpe)
        ln_f_layer = cast(nn.LayerNorm, self.transformer.ln_f)

        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)  # (1, T)
        tok_emb = wte_layer(idx)  # (B, T, C)
        pos_emb = wpe_layer(pos)  # (1, T, C)
        x: torch.Tensor = tok_emb + pos_emb  # (B, T, C)

        for block in hidden_blocks:
            x = block(x)  # (B, T, C)

        x = ln_f_layer(x)  # (B, T, C)

        logits: torch.Tensor = self.lm_head(x)  # (B, T, V)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),  # (B * T, V)
                targets.view(-1),  # (B * T,)
                ignore_index=stoi[
                    "<pad>"
                ],  # Ensures structural <pad> tokens don't ruin the loss metrics
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature=1.0):
        """Autoregressive loop predicting one text character at a time."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]  # (B, T)
            logits, _ = self.forward(idx_cond)  # (B, T, V)
            # logits[:, -1, :] - logits for the next token, (B, V)
            logits = logits[:, -1, :] / temperature  # (B, V)
            probs = F.softmax(logits, dim=-1)  # (B, V)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T + 1)
            # Break if End-Of-Tune character is generated
            if idx_next.item() == stoi["<eos>"]:
                break
        return idx


if __name__ == "__main__":
    from data import vocab_size  # vocabulary size V = 26

    block_size = 32  # context length S = 32
    # n_embd, embedding dim C = 128
    # n_layer,  layer count L = 4

    model = ABCTransformer(vocab_size=vocab_size, block_size=block_size)

    for name, param in model.named_parameters():
        print(f"{name}: {param.shape} -> {param.numel()}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"total parameters: {total_params}")

"""
1. Embeddings Layer (wte, wpe)
   V * C + S * C = (26 * 128) + (32 * 128) = 7,424
2. Causal Self-Attention (c_attn, c_proj)
   (3 * C * C + 3 * C) + (C * C + C) = 66,048
3.  Layers Norm (ln_1, ln_2, ln_f)
    C + C = 256
4. Feed-Forward MLP (mlp)
    (4 * C * C + 4 * C) + (4 * C * C + C) = 131,712
5.  Output Head (lm_head)
    V * C = 26 * 128 = 3,328

 ┌────────────────────────┬────────────────────────────────────┬────────────────────────┐
 │ Module Component       │ Computational Breakdown            │ Number of Parameters   │
 ├────────────────────────┼────────────────────────────────────┼────────────────────────┤
 │ Embeddings (wte + wpe) │ (26 * 128) + (32 * 128)            │ 7,424                  │
 ├────────────────────────┼────────────────────────────────────┼────────────────────────┤
 │ 4 * Transformer Blocks │ 4 * (256 + 66,048 + 256 + 131,712) │ 793,088                │
 ├────────────────────────┼────────────────────────────────────┼────────────────────────┤
 │ Final LayerNorm (ln_f) │ 128 + 128                          │ 256                    │
 ├────────────────────────┼────────────────────────────────────┼────────────────────────┤
 │ Output Head (lm_head)  │ 128 * 26                           │ 3,328                  │
 ├────────────────────────┼────────────────────────────────────┼────────────────────────┤
 │ GRAND TOTAL            │                                    │ 804,096 (~0.8 Million) │
 └────────────────────────┴────────────────────────────────────┴────────────────────────┘

 In terms of vocabulary size V, embedding dim C, context length S, and layer count L:
 Total Params = (V · C + S · C)          + L · (12 C² + 13 C)         + (2C + V · C)
                               Embeddings                    Per Block              Final LN + Head
"""
