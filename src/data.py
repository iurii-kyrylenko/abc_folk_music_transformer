# ==========================================
# SAMPLE DATASET & TOKENIZATION
# ==========================================

import torch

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


# Toy function to pull batches out of the concatenated tensor
def get_batch(block_size: int, batch_size: int, device: str):
    ix = torch.randint(len(data_tensor) - block_size, (batch_size,))
    x = torch.stack([data_tensor[i : i + block_size] for i in ix])
    y = torch.stack([data_tensor[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
