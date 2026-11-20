import torch

path = "checkpoint.pth"
checkpoint = torch.load(path, map_location="cpu", weights_only=True)
weights = checkpoint["model_state_dict"]
torch.save(weights, "inference_weights.pth")

# model.load_state_dict(torch.load("inference_weights.pth", weights_only=True))
