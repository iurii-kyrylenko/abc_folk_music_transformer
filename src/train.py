# ==========================================
# TRAINING
# ==========================================

import torch
from data import decode, encode, get_batch, vocab_size
from components import ABCTransformer

device = "mps" if torch.mps.is_available() else "cpu"

# Parameters
block_size = 32
batch_size = 8
num_iter = 1_000_000
loss_step = 1000

model = ABCTransformer(vocab_size=vocab_size, block_size=block_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# Simple Training Loop
model.train()
for step in range(num_iter):
    xb, yb = get_batch(block_size=block_size, batch_size=batch_size, device=device)
    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % loss_step == 0:
        print(f"Step {step}: Loss = {loss.item():.4f}")

torch.save(model.state_dict(), "model_weights.pth")
