from pathlib import Path

from bainsllm.config import load_config
from bainsllm.data.historical import load_tokenizer, prepare_split


def main() -> None:
    data = load_config("configs/tiny.yaml").data
    tokenizer, output, fingerprint = load_tokenizer(data)
    source = Path("data/raw") / data.dataset_name
    print(f"Using {output / 'tokenizer.json'} ({tokenizer.vocab_size:,} IDs)")

    for split in ("train", "validation"):
        books, tokens = prepare_split(source / f"{split}.jsonl", output, tokenizer, fingerprint)
        print(f"{split}: {books} books, {tokens:,} tokens including document ends")


if __name__ == "__main__":
    main()
