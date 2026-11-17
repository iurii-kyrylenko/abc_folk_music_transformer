# ==========================================
# MUSIC GENERATION (INFERENCE)
# ==========================================

import torch
from data import decode, encode, vocab_size
from components import ABCTransformer

device = "mps" if torch.mps.is_available() else "cpu"

# Parameters
block_size = 32
max_new_tokens = 1000
temperature = 0.8

model = ABCTransformer(vocab_size=vocab_size, block_size=block_size).to(device)
model.load_state_dict(torch.load("model_weights.pth", weights_only=True))
model.eval()

# prompt = "X:3\nT:Tune\nM:4/4\nK:C\n|:"

prompt = """X:1
M:4/4
L:1/8
K:Emin
"G"B3B BABc|d3c B2"D#m"A2|"Em"G2B2"B"F2B2|"Em"E3F G2"D"A2|
"G"B3B BABc|d3c B2"B7"A2|"Em"G2B2"B"F2B2|"Em"E4 E2z2|
"B"F3F BAGF|"Em"EFGE"""

context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

print("\n--- Generating Music ---")
generated_ids = (
    model.generate(context, max_new_tokens=max_new_tokens, temperature=temperature)
    .squeeze(0)
    .cpu()
    .tolist()
)
print(decode(generated_ids).replace("<eos>", ""))
