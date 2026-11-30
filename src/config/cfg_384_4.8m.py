import torch

# Scaled Folk v1 - 4.8M

block_size = 384
n_embd = 256
n_head = 8
n_layer = 6
batch_size = 64
learning_rate = 4e-4
tokenizer_file = "transformer_data/tokenizer.json"
checkpoint_file = "transformer_data/checkpoint_384_4.8m.pth"
inference_weights_file = "transformer_data/inference_weights_384_4.8m.pth"
device = torch.device("mps" if torch.mps.is_available() else "cpu")
