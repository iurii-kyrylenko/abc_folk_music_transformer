from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. SAMPLE DATASET & TOKENIZATION
# ==========================================
# A small sample dataset of ABC notation tunes.
# Real training requires a much larger corpus (e.g., Nottingham Dataset or The Session).
abc_dataset = [
    "X:1\nT:Tune A\nM:4/4\nK:C\n|:C2 E2 G2 c2|B2 G2 E2 C2:|",
    "X:2\nT:Tune B\nM:4/4\nK:C\n|:G2 G2 A2 A2|G2 F2 E2 C2:|",
    "X:3\nT:Tune C\nM:4/4\nK:C\n|:C2 D2 E2 F2|G2 A2 B2 c2:|",
]

# Create a vocabulary mapping every unique character to an integer ID
# Adding '<pad>' for structural batching if needed, and '<eos>' to signify end of a tune
chars = sorted(list(set("".join(abc_dataset)))) + ["<pad>", "<eos>"]
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


def encode(s):
    return [stoi[c] for c in s]


def decode(l):
    return "".join([itos[i] for i in l])


# For demonstration, we concatenate our tokens separated by <eos>
tokenized_data = []
for tune in abc_dataset:
    tokenized_data.extend(encode(tune))
    tokenized_data.append(stoi["<eos>"])

# Convert to a PyTorch tensor
data_tensor = torch.tensor(tokenized_data, dtype=torch.long)


# ==========================================
# 2. TRANSFORMER MODEL ARCHITECTURE
# ==========================================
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
        B, T, C = x.size()  # x: (4, 32, 128), B = 4, T = 32, C = 128
        all_projections: torch.Tensor = self.c_attn(x)  # (4, 32, 128 * 3)
        q, k, v = [
            x.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            for x in all_projections.split(self.n_embd, dim=2)
        ]  # (4, 32, 4, 32) -> (4, 4, 32, 32)

        # Scaled dot-product attention
        norm: float = 1.0 / (k.size(-1) ** 0.5)
        att = (q @ k.transpose(-2, -1)) * norm  # (4, 4, 32, 32)
        bias_tensor = cast(torch.Tensor, self.bias)  # (1, 1, 32, 32)
        att = att.masked_fill(bias_tensor[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)  # (4, 4, 32, 32)

        y = att @ v  # (4, 4, 32, 32)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # (4, 32, 128)
        return self.c_proj(y)  # (4, 32, 128)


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
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class ABCTransformer(nn.Module):
    """The main Decoder-Only Transformer network."""

    def __init__(self, vocab_size, n_embd=128, n_head=4, n_layer=4, block_size=64):
        super().__init__()
        self.block_size = block_size
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(vocab_size, n_embd),
                wpe=nn.Embedding(block_size, n_embd),
                h=nn.ModuleList(
                    [Block(n_embd, n_head, block_size) for _ in range(n_layer)]
                ),
                ln_f=nn.LayerNorm(n_embd),
            )
        )
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, targets=None):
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

        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)
        tok_emb = wte_layer(idx)
        pos_emb = wpe_layer(pos)
        x = tok_emb + pos_emb

        for block in hidden_blocks:
            x = block(x)
        x = ln_f_layer(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=stoi[
                    "<pad>"
                ],  # Ensures structural <pad> tokens don't ruin your loss metrics
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        """Autoregressive loop predicting one text character at a time."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self.forward(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            # Break if End-Of-Tune character is generated
            if idx_next.item() == stoi["<eos>"]:
                break
        return idx


# ==========================================
# 3. TRAINING ENVIRONMENT
# ==========================================
# Hyperparameters
block_size = 32
batch_size = 4
device = "mps" if torch.mps.is_available() else "cpu"

model = ABCTransformer(vocab_size=vocab_size, block_size=block_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)


# Toy function to pull batches out of the concatenated tensor
def get_batch():
    ix = torch.randint(len(data_tensor) - block_size, (batch_size,))
    x = torch.stack([data_tensor[i : i + block_size] for i in ix])
    y = torch.stack([data_tensor[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# Simple Training Loop
model.train()
for step in range(500):
    xb, yb = get_batch()
    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step}: Loss = {loss.item():.4f}")

# ==========================================
# 4. MUSIC GENERATION (INFERENCE)
# ==========================================
model.eval()
# This prompt only uses characters that 'Tune A', 'B', and 'C' already trained on:
prompt = "X:3\nT:Tune\nM:4/4\nK:C\n|:"
context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

print("\n--- Generating Music ---")
# generated_ids = model.generate(context, max_new_tokens=100, temperature=0.8)[0].cpu().tolist()
generated_ids = (
    model.generate(context, max_new_tokens=100, temperature=0.8)
    .squeeze(0)
    .cpu()
    .tolist()
)
print(decode(generated_ids).replace("<eos>", ""))
