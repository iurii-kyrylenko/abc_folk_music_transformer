import torch

block_size = 128
n_embd = 128
n_head = 4
n_layer = 4
batch_size = 8
learning_rate = 3e-4
device = torch.device("mps" if torch.mps.is_available() else "cpu")
tokenizer_file = "tokenizer.json"
checkpoint_file = "checkpoint_128.pth"
