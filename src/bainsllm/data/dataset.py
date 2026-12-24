from __future__ import annotations

from dataclasses import dataclass

import torch

from bainsllm.config import DataConfig
from bainsllm.data.byte_bpe import ByteBPETokenizer
from bainsllm.data.char_tokenizer import CharTokenizer
from bainsllm.data.historical import load_split, load_tokenizer


@dataclass
class TokenDataset:
    train_ids: torch.Tensor
    val_ids: torch.Tensor
    tokenizer: CharTokenizer | ByteBPETokenizer
    train_boundaries: torch.Tensor | None = None
    val_boundaries: torch.Tensor | None = None

    @classmethod
    def from_text(
        cls,
        text: str,
        train_split: float = 0.9,
        *,
        kind: str = "byte_bpe",
        vocab_size: int = 2000,
    ) -> TokenDataset:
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
    def from_historical(cls, data: DataConfig) -> TokenDataset:
        tokenizer, directory, fingerprint = load_tokenizer(data)
        train, train_boundaries = load_split(directory, "train", fingerprint)
        val, val_boundaries = load_split(directory, "validation", fingerprint)
        return cls(
            train_ids=torch.from_numpy(train),
            val_ids=torch.from_numpy(val),
            tokenizer=tokenizer,
            train_boundaries=torch.tensor(train_boundaries),
            val_boundaries=torch.tensor(val_boundaries),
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
            data, boundaries = self.train_ids, self.train_boundaries
        elif split == "val":
            data, boundaries = self.val_ids, self.val_boundaries
        else:
            raise ValueError("split must be either 'train' or 'val'.")

        if batch_size <= 0 or block_size <= 0:
            raise ValueError("batch_size and block_size must be positive.")
        if boundaries is None:  # Each from_text split is one document.
            boundaries = torch.tensor([0, len(data)])

        # A window needs block_size inputs plus one final target in the same book.
        counts = (boundaries.diff() - block_size).clamp_min(0)
        cumulative = counts.cumsum(0)
        total = cumulative[-1].item()
        if total == 0:
            raise ValueError(f"No document in {split} is long enough for block_size={block_size}.")

        # Number all valid starts consecutively. right=True skips books with zero starts.
        ranks = torch.randint(total, (batch_size,))
        books = torch.searchsorted(cumulative, ranks, right=True)
        first_ranks = cumulative - counts
        local_starts = ranks - first_ranks[books]
        starts = boundaries[books] + local_starts

        # unfold is a view. Only the selected windows are copied and converted to long.
        windows = data.unfold(0, block_size + 1, 1).index_select(0, starts)
        windows = windows.to(device=device, dtype=torch.long)
        return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()
