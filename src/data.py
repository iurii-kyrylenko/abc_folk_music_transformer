# =====================
# DATASET & TOKENIZER
# =====================

import random
import torch
import datasets as hfds
from config import block_size, batch_size


class CharTokenizer:
    def __init__(self, combined_corpus: list[str]):
        chars = sorted(list(set("".join(combined_corpus)))) + [
            "<bos>",
            "<eos>",
            "<pad>",
        ]
        self.vocab_size = len(chars)
        self._stoi = {ch: i for i, ch in enumerate(chars)}
        self._itos = {i: ch for i, ch in enumerate(chars)}

    # If any rare character appears only in val_corpus, tokenizer.encode will raise a KeyError.
    # Building CharTokenizer on train_corpus + val_corpus or using
    # self._stoi.get(c, self._stoi["<pad>"]) prevents that.
    def encode(self, s: str) -> list[int]:
        return [self._stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join([self._itos[i] for i in ids])

    def get_token_id(self, token: str) -> int:
        return self._stoi[token]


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
    def __init__(self, encoded_corpus: list[int], block_size: int):
        self.block_size = block_size
        self.data = torch.tensor(encoded_corpus, dtype=torch.long)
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

tokenizer = CharTokenizer(train_corpus)

train_dataset = TokenizedDataset(encode_corpus(train_corpus, tokenizer), block_size)
val_dataset = TokenizedDataset(encode_corpus(val_corpus, tokenizer), block_size)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True
)

val_loader = torch.utils.data.DataLoader(
    val_dataset, batch_size=batch_size, shuffle=False
)
