"""Shared file handling for the historical corpus and its fitted byte BPE."""

import hashlib
import json
from pathlib import Path

import numpy as np

from bainsllm.config import DataConfig
from bainsllm.data.byte_bpe import ByteBPETokenizer


def documents(path: Path):
    with path.open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            yield row["document_id"], row["text"]


def tokenizer_path(data: DataConfig) -> Path:
    if data.tokenizer != "byte_bpe":
        raise ValueError("The historical dataset expects a byte_bpe tokenizer.")
    directory = Path("data/processed") / data.dataset_name / f"byte_bpe-{data.vocab_size}"
    return directory / "tokenizer.json"


def load_tokenizer(data: DataConfig) -> tuple[ByteBPETokenizer, Path, str]:
    path = tokenizer_path(data)
    tokenizer = ByteBPETokenizer.load(path)
    if tokenizer.vocab_size != data.vocab_size:
        raise ValueError(f"Expected {data.vocab_size} IDs, found {tokenizer.vocab_size} in {path}")
    if tokenizer.vocab_size - 1 > np.iinfo(np.uint16).max:
        raise ValueError("Token IDs must fit in uint16.")

    # Two tokenizers of the same size can assign different IDs to the same text.
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    return tokenizer, path.parent, fingerprint


def prepare_split(
    source: Path, output: Path, tokenizer: ByteBPETokenizer, fingerprint: str
) -> tuple[int, int]:
    books = []
    offsets = []
    start = 0
    for document_id, text in documents(source):
        ids = tokenizer.encode(text)
        ids.append(tokenizer.eos_id)
        books.append(np.asarray(ids, dtype=np.uint16))
        end = start + len(ids)  # Exclusive, so [start:end] includes the end-of-document ID.
        offsets.append({"document_id": document_id, "start": start, "end": end})
        start = end

    if not books:
        raise ValueError(f"No books found in {source}")

    tokens = np.concatenate(books)
    metadata = {
        "tokenizer_sha256": fingerprint,
        "tokens_sha256": hashlib.sha256(tokens).hexdigest(),
        "documents": offsets,
    }
    np.save(output / f"{source.stem}.npy", tokens)
    (output / f"{source.stem}_offsets.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return len(books), len(tokens)


def load_split(output: Path, split: str, fingerprint: str) -> tuple[np.ndarray, list[int]]:
    tokens_path = output / f"{split}.npy"
    offsets_path = output / f"{split}_offsets.json"
    rebuild = "Run scripts/prepare_historical_tokens.py again."
    if not tokens_path.exists() or not offsets_path.exists():
        raise FileNotFoundError(f"Missing prepared {split} data in {output}. {rebuild}")

    metadata = json.loads(offsets_path.read_text(encoding="utf-8"))
    if metadata.get("tokenizer_sha256") != fingerprint:
        raise ValueError(f"{split} was prepared with a different tokenizer. {rebuild}")

    tokens = np.load(tokens_path)
    if tokens.ndim != 1 or tokens.dtype != np.uint16:
        raise ValueError(f"Expected a 1D uint16 array in {tokens_path}. {rebuild}")
    if metadata.get("tokens_sha256") != hashlib.sha256(tokens).hexdigest():
        raise ValueError(f"{tokens_path} does not match {offsets_path}. {rebuild}")

    # Each end is exclusive and is also the start of the next book.
    boundaries = [0]
    for doc in metadata["documents"]:
        if doc["start"] != boundaries[-1]:
            raise ValueError(f"Invalid document offsets in {offsets_path}. {rebuild}")
        boundaries.append(doc["end"])
    ends = np.flatnonzero(tokens == ByteBPETokenizer.eos_id) + 1
    if not ends.size or ends[-1] != len(tokens) or not np.array_equal(ends, boundaries[1:]):
        raise ValueError(f"Document boundaries do not match {tokens_path}. {rebuild}")
    return tokens, boundaries
