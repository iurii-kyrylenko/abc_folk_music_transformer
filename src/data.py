# ==========================================
# DATASET & TOKENIZATION
# ==========================================

import torch
import datasets as ds

dataset = ds.load_dataset("sander-wood/irishman")
abc_dataset = dataset["train"][:]["abc notation"]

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
data_tensor = torch.tensor(tokenized_data, dtype=torch.long)  # (, 62_332_624)


# Pull batches randomly out of the concatenated tensor
def get_batch(block_size: int, batch_size: int, device: str):
    ix = torch.randint(len(data_tensor) - block_size, (batch_size,))
    x = torch.stack([data_tensor[i : i + block_size] for i in ix])
    y = torch.stack([data_tensor[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


if __name__ == "__main__":
    x, y = get_batch(block_size=32, batch_size=8, device="cpu")
    print(x.shape, y.shape)  # (B, S) = (8, 32)
