import torch
from config.cfg import checkpoint_file, inference_weights_file

"""Load weights from checkpoint_file and save them to inference_weights_file"""
checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
weights = checkpoint["model_state_dict"]
torch.save(weights, inference_weights_file)
