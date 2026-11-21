import torch
from config import block_size, n_embd, n_head, n_layer, checkpoint_file
from data import tokenizer
from components import ABCTransformer

max_new_tokens = 1000
temperature = 0.8

model = ABCTransformer(
    vocab_size=tokenizer.vocab_size,
    block_size=block_size,
    n_embd=n_embd,
    n_head=n_head,
    n_layer=n_layer,
)

checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

prompt = "X:3\nT:Tune\nM:4/4\nK:C\n|:"
context = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)

# prompt_ids = [tokenizer.get_token_id("<bos>")]
# context = torch.tensor([prompt_ids], dtype=torch.long)

print("\n--- Generating Music ---")
generated_ids = (
    model.generate(context, max_new_tokens=max_new_tokens, temperature=temperature)
    .squeeze(0)
    .cpu()
    .tolist()
)
print(tokenizer.decode(generated_ids).replace("<eos>", ""))
