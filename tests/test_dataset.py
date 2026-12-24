from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from bainsllm.config import DataConfig
from bainsllm.data.byte_bpe import ByteBPETokenizer
from bainsllm.data.dataset import TokenDataset
from bainsllm.data.historical import load_tokenizer, prepare_split, tokenizer_path


def test_dataset_batch_shapes() -> None:
    text = "abcdefghijklmnopqrstuvwxyz" * 10
    dataset = TokenDataset.from_text(text, train_split=0.9, kind="char")

    batch_size = 4
    block_size = 8

    x, y = dataset.get_batch(
        split="train",
        batch_size=batch_size,
        block_size=block_size,
    )

    assert x.shape == (batch_size, block_size)
    assert y.shape == (batch_size, block_size)
    assert x.dtype == torch.long
    assert y.dtype == torch.long


def test_dataset_targets_are_shifted_by_one() -> None:
    text = "abcdefghijklmnopqrstuvwxyz" * 10
    dataset = TokenDataset.from_text(text, train_split=0.9, kind="char")

    x, y = dataset.get_batch(
        split="train",
        batch_size=16,
        block_size=8,
    )

    assert torch.equal(y[:, :-1], x[:, 1:])


@pytest.fixture
def historical_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = DataConfig(dataset_name="books", vocab_size=258)
    ByteBPETokenizer([(120, 121)]).save(tokenizer_path(data))  # "xy" becomes ID 257.
    tokenizer, output, fingerprint = load_tokenizer(data)
    for split, books in [("train", ["abc", "s", "de"]), ("validation", ["xya"])]:
        source = Path(f"{split}.jsonl")
        rows = [json.dumps({"document_id": i, "text": text}) for i, text in enumerate(books)]
        source.write_text("\n".join(rows), encoding="utf-8")
        prepare_split(source, output, tokenizer, fingerprint)
    return data


def test_historical_windows_stay_in_one_book(historical_data):
    dataset = TokenDataset.from_historical(historical_data)
    # With block size 2 the three books have 2, 0 and 1 starts. Try every rank once.
    with patch("torch.randint", return_value=torch.arange(3)) as draw:
        x, y = dataset.get_batch("train", batch_size=3, block_size=2)
    draw.assert_called_once_with(3, (3,))
    assert x.dtype == y.dtype == torch.long
    assert x.tolist() == [[97, 98], [98, 99], [100, 101]]
    assert y.tolist() == [[98, 99], [99, 256], [101, 256]]

    x, y = dataset.get_batch("val", batch_size=1, block_size=2)
    assert x.tolist() == [[257, 97]]
    assert y.tolist() == [[97, 256]]


def test_no_individual_book_is_long_enough(historical_data):
    dataset = TokenDataset.from_historical(historical_data)
    with pytest.raises(ValueError, match="No document"):
        dataset.get_batch("train", batch_size=1, block_size=4)


def test_rejects_different_tokenizer_of_same_size(historical_data):
    ByteBPETokenizer([(97, 98)]).save(tokenizer_path(historical_data))
    with pytest.raises(ValueError, match="different tokenizer"):
        TokenDataset.from_historical(historical_data)
