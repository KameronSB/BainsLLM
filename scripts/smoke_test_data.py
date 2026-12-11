from bainsllm.config import load_config
from bainsllm.data.dataset import TokenDataset

cfg = load_config("configs/tiny.yaml")
text = "banana banana\n" * 100

dataset = TokenDataset.from_historical(cfg.data)

x, y = dataset.get_batch(
    split="val",
    batch_size=2,
    block_size=cfg.model.block_size,
)

assert x[:, 1:].equal(y[:, :-1])

print(f"Selected vocabulary: {cfg.data.vocab_size}")
print(f"Loaded vocabulary:   {dataset.vocab_size}")
print(f"Batch shape:         {tuple(x.shape)}")