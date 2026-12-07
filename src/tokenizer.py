import json
from pathlib import Path

SPECIAL_TOKENS = ["<bos>", "<eos>", "<pad>"]


class CharTokenizer:
    def __init__(self, vocab: list[str]):
        # Preserve exact order of provided tokens while deduplicating
        self._vocab = list(dict.fromkeys(vocab))
        self.vocab_size = len(self._vocab)
        self._stoi = {ch: i for i, ch in enumerate(self._vocab)}
        self._itos = {i: ch for i, ch in enumerate(self._vocab)}

    @classmethod
    def from_corpus(cls, corpus: list[str]) -> "CharTokenizer":
        chars = sorted(set("".join(corpus)))
        vocab = chars + [tok for tok in SPECIAL_TOKENS if tok not in chars]
        return cls(vocab)

    @property
    def vocab(self) -> list[str]:
        return list(self._vocab)

    def encode(self, s: str) -> list[int]:
        return [self._stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._itos[i] for i in ids)

    def get_token_id(self, token: str) -> int:
        return self._stoi[token]

    def save(self, file_path: str | Path) -> None:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self._vocab, f, indent=4, ensure_ascii=False)

    @classmethod
    def load(cls, file_path: str | Path) -> "CharTokenizer":
        path = Path(file_path)
        with path.open("r", encoding="utf-8") as f:
            vocab = json.load(f)
        return cls(vocab)


def encode_corpus(corpus: list[str], tokenizer: CharTokenizer) -> list[int]:
    bos_id = tokenizer.get_token_id("<bos>")
    eos_id = tokenizer.get_token_id("<eos>")
    encoded: list[int] = []
    for tune in corpus:
        encoded.append(bos_id)
        encoded.extend(tokenizer.encode(tune))
        encoded.append(eos_id)
    return encoded


if __name__ == "__main__":
    import datasets as hfds
    from config.cfg import tokenizer_file

    raw_dataset = hfds.load_dataset("sander-wood/irishman")
    train_corpus: list[str] = raw_dataset["train"][:]["abc notation"]
    val_corpus: list[str] = raw_dataset["validation"][:]["abc notation"]
    tokenizer = CharTokenizer.from_corpus(train_corpus + val_corpus)
    tokenizer.save(tokenizer_file)
