import torch

# Baseline Micro - 0.8M

block_size = 256
n_embd = 128
n_head = 4
n_layer = 4
batch_size = 64
learning_rate = 6e-4
tokenizer_file = "transformer_data/tokenizer.json"
checkpoint_file = "transformer_data/checkpoint_256_0.8m.pth"
inference_weights_file = "transformer_data/inference_weights_256_0.8m.pth"
device = torch.device("mps" if torch.mps.is_available() else "cpu")
