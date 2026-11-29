import torch

block_size = 384
n_embd = 256
n_head = 8
n_layer = 6
batch_size = 64
learning_rate = 4e-4
device = torch.device("mps" if torch.mps.is_available() else "cpu")
tokenizer_file = "tokenizer.json"
checkpoint_file = "checkpoint_384_4.8m.pth"
