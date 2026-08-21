from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model.Unet import Unet
from trainer import Trainer


class TinyDataset(Dataset):
    def __init__(self, sample_path):
        self.sample_list = [str(sample_path)]

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return {"image": torch.zeros(1, 16, 16), "label": torch.zeros(16, 16, dtype=torch.long)}


def test_plain_unet_forward_returns_nine_class_logits():
    model = Unet(in_channels=1, num_classes=9, n_filters=4, normalization="batchnorm")
    images = torch.randn(2, 1, 32, 32)
    logits = model(images)
    assert logits.shape == (2, 9, 32, 32)


def test_trainer_completes_one_cpu_epoch_and_saves_loadable_weights(tmp_path):
    sample_path = tmp_path / "sample.npz"
    np.savez(sample_path, image=np.zeros((16, 16), dtype=np.float32), label=np.zeros((16, 16), dtype=np.int64))
    dataset = TinyDataset(sample_path)
    loader = DataLoader(dataset, batch_size=1)
    model = nn.Conv2d(1, 9, kernel_size=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    args = SimpleNamespace(epoch=1, num_classes=9, snapshot_path=str(tmp_path / "results"), batch_size=1, base_lr=0.01, device=torch.device("cpu"))

    checkpoint = Trainer(args, model, loader, loader, dataset, dataset, optimizer)

    assert checkpoint
    assert Path(checkpoint).is_file()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
