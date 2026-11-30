import torch
from config.cfg import (
    block_size,
    n_embd,
    n_head,
    n_layer,
    tokenizer_file,
    inference_weights_file,
)
from tokenizer import CharTokenizer
from components import ABCTransformer

max_new_tokens = 1000
temperature = 0.8
top_k = 15
tokenizer = CharTokenizer.load(tokenizer_file)
bos_id = tokenizer.get_token_id("<bos>")
eos_id = tokenizer.get_token_id("<eos>")

model = ABCTransformer(
    vocab_size=tokenizer.vocab_size,
    block_size=block_size,
    n_embd=n_embd,
    n_head=n_head,
    n_layer=n_layer,
)

# Load weights to a model from checkpoint_file
# checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
# model.load_state_dict(checkpoint["model_state_dict"])

# Load weights to a model from inference_weights_file
inference_weights = torch.load(inference_weights_file, weights_only=True)
model.load_state_dict(inference_weights)

model.eval()

# prompt_ids = [bos_id]
# context = torch.tensor([prompt_ids], dtype=torch.long)

# prompt = 'X:3\nT:Tune\nM:4/4\nK:C\n|"C"'
# context = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)

prompt = 'X:3\nT:Tune\nM:3/4\nK:C\n|"C"'
context = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)

print("\n--- Generating Music ---")
generated_ids = (
    model.generate(
        context,
        eos_id=eos_id,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    .squeeze(0)
    .cpu()
    .tolist()
)
print(tokenizer.decode(generated_ids).replace("<bos>", "").replace("<eos>", ""))
