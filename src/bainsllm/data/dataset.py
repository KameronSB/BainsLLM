from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from bainsllm.config import DataConfig
from bainsllm.data.char_tokenizer import CharTokenizer
from bainsllm.data.byte_bpe import ByteBPETokenizer


@dataclass
class TokenDataset:
    train_ids: torch.Tensor
    val_ids: torch.Tensor
    tokenizer: CharTokenizer | ByteBPETokenizer

    @classmethod
    def from_text(
        cls,
        text: str,
        train_split: float = 0.9,
        *,
        kind: str = "byte_bpe",
        vocab_size: int = 2000,
    ) -> "TokenDataset":
        if not 0.0 < train_split < 1.0:
            raise ValueError("train_split must be between 0 and 1")

        cut = int(len(text) * train_split)
        if cut == 0 or cut == len(text):
            raise ValueError("Both splits need some text")

        train_text = text[:cut]
        val_text = text[cut:]

        if kind == "byte_bpe":
            tokenizer = ByteBPETokenizer.train([train_text], vocab_size)
        elif kind == "char":
            tokenizer = CharTokenizer.from_text(train_text)
        else:
            raise ValueError(f"Unknown tokenizer: {kind}")

        return cls(
            train_ids=torch.tensor(tokenizer.encode(train_text), dtype=torch.long),
            val_ids=torch.tensor(tokenizer.encode(val_text), dtype=torch.long),
            tokenizer=tokenizer,
        )

    @classmethod
    def from_historical(cls, data: DataConfig) -> "TokenDataset":
        if data.tokenizer != "byte_bpe":
            raise ValueError("The historical loader expects a byte_bpe tokenizer.")

        tokenizer_path = (
            Path("data/processed")
            / data.dataset_name
            / f"byte_bpe-{data.vocab_size}"
            / "tokenizer.json"
        )
        tokenizer = ByteBPETokenizer.load(tokenizer_path)
        corpus_dir = Path("data/raw") / data.dataset_name

        def encode_split(filename: str) -> torch.Tensor:
            books = []
            with (corpus_dir / filename).open(encoding="utf-8") as rows:
                for line in rows:
                    text = json.loads(line)["text"]
                    ids = tokenizer.encode(text)
                    ids.append(tokenizer.eos_id)
                    books.append(torch.tensor(ids, dtype=torch.long))

            if not books:
                raise ValueError(f"No books found in {filename}")
            return torch.cat(books)

        return cls(
            train_ids=encode_split("train.jsonl"),
            val_ids=encode_split("validation.jsonl"),
            tokenizer=tokenizer,
        )

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    def get_batch(
        self,
        split: str,
        batch_size: int,
        block_size: int,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if split == "train":
            data = self.train_ids
        elif split == "val":
            data = self.val_ids
        else:
            raise ValueError("split must be either 'train' or 'val'.")

        if len(data) <= block_size:
            raise ValueError(
                f"Dataset split is too small for block_size={block_size}. "
                f"Split length is {len(data)}."
            )

        starts = torch.randint(
            low=0,
            high=len(data) - block_size,
            size=(batch_size,),
        )

        x = torch.stack([data[i : i + block_size] for i in starts])
        y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])

        return x.to(device), y.to(device)