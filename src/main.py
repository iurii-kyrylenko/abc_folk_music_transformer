import torch
from data import decode, encode, get_batch, vocab_size
from components import ABCTransformer

device = "mps" if torch.mps.is_available() else "cpu"

# ==========================================
# TRAINING
# ==========================================

# Hyperparameters
block_size = 32
batch_size = 4

model = ABCTransformer(vocab_size=vocab_size, block_size=block_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# Simple Training Loop
model.train()
for step in range(500):
    xb, yb = get_batch(block_size=block_size, batch_size=batch_size, device=device)
    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step}: Loss = {loss.item():.4f}")

# ==========================================
# MUSIC GENERATION (INFERENCE)
# ==========================================

model.eval()
# This prompt only uses characters that 'Tune A', 'B', and 'C' already trained on:
prompt = "X:3\nT:Tune\nM:4/4\nK:C\n|:"
context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

print("\n--- Generating Music ---")
generated_ids = (
    model.generate(context, max_new_tokens=100, temperature=0.8)
    .squeeze(0)
    .cpu()
    .tolist()
)
print(decode(generated_ids).replace("<eos>", ""))
