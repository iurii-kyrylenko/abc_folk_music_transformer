import random
import torch
import datasets as hfds
from tokenizer import CharTokenizer
from config.cfg import block_size, batch_size, tokenizer_file, device


def encode_corpus(corpus: list[str], tokenizer: CharTokenizer) -> list[int]:
    bos_id = tokenizer.get_token_id("<bos>")
    eos_id = tokenizer.get_token_id("<eos>")
    encoded: list[int] = []
    for tune in corpus:
        encoded.append(bos_id)
        encoded.extend(tokenizer.encode(tune))
        encoded.append(eos_id)
    return encoded


class TokenizedDataset(torch.utils.data.Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self, encoded_corpus: list[int], block_size: int, device: torch.device
    ):
        self.block_size = block_size
        self.data = torch.tensor(encoded_corpus, dtype=torch.long, device=device)
        self.offset = 0

    def set_random_offset(self) -> None:
        self.offset = random.randint(0, self.block_size - 1)

    def __len__(self) -> int:
        return (len(self.data) - 1 - self.offset) // self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.offset + idx * self.block_size
        x = self.data[start : start + self.block_size]
        y = self.data[start + 1 : start + self.block_size + 1]
        return x, y


# Load train & validation splits
raw_dataset = hfds.load_dataset("sander-wood/irishman")
train_corpus: list[str] = raw_dataset["train"][:]["abc notation"]
val_corpus: list[str] = raw_dataset["validation"][:]["abc notation"]

tokenizer = CharTokenizer.load(tokenizer_file)

train_dataset = TokenizedDataset(
    encode_corpus(train_corpus, tokenizer), block_size=block_size, device=device
)
val_dataset = TokenizedDataset(
    encode_corpus(val_corpus, tokenizer), block_size=block_size, device=device
)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True
)

val_loader = torch.utils.data.DataLoader(
    val_dataset, batch_size=batch_size, shuffle=False
)
