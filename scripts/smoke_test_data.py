import torch

from bainsllm.config import load_config
from bainsllm.data.dataset import TokenDataset
from bainsllm.utils.device import get_device

cfg = load_config("configs/tiny.yaml")
dataset = TokenDataset.from_historical(cfg.data)
device = get_device() if cfg.training.device == "cuda" else torch.device(cfg.training.device)
shape = (cfg.training.batch_size, cfg.model.block_size)
print(f"Vocabulary: {dataset.vocab_size:,} IDs")
print(f"Device: {device} (configured: {cfg.training.device})")

for split in ("train", "val"):
    x, y = dataset.get_batch(
        split=split,
        batch_size=cfg.training.batch_size,
        block_size=cfg.model.block_size,
        device=device,
    )
    assert x.shape == y.shape == shape
    assert x.dtype == y.dtype == torch.long
    assert x.device == y.device and x.device.type == device.type
    assert x[:, 1:].equal(y[:, :-1])
    assert not (x == dataset.tokenizer.eos_id).any()
    print(f"{split}: x {tuple(x.shape)}, y {tuple(y.shape)}, {x.dtype}")
