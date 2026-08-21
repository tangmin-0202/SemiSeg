import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model.Unet import Unet
from predict import Predict
from trainer import Trainer
from utils.losses import DiceLoss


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
    labels = torch.randint(0, 9, (2, 32, 32))
    loss = nn.CrossEntropyLoss()(logits, labels) + DiceLoss(n_classes=9)(logits, labels)
    loss.backward()
    assert model.decoder.out_conv.weight.grad is not None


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


def test_predict_loads_plain_unet_checkpoint_without_model_type(tmp_path):
    model = Unet(in_channels=1, num_classes=9, n_filters=4)
    checkpoint = tmp_path / "model.pth"
    torch.save(model.state_dict(), checkpoint)
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    np.savez(test_dir / "case.npz", image=np.zeros((2, 32, 32), dtype=np.float32), label=np.zeros((2, 32, 32), dtype=np.int64))
    args = SimpleNamespace(model_path=str(checkpoint), data_path_test=str(test_dir), in_channels=1, num_classes=9, patch_size=32, device=torch.device("cpu"), n_filters=4)

    results = Predict(args)

    assert set(results) == set(range(1, 9))


def test_runtime_pipeline_has_no_text_module_dependencies():
    forbidden = {"clip", "coop", "promptmaker", "textguidedattention2d"}
    project_root = Path(__file__).resolve().parents[1]
    for relative in ["train.py", "trainer.py", "predict.py", "model/Unet.py"]:
        tree = ast.parse((project_root / relative).read_text(encoding="utf-8"))
        identifiers = {node.id.lower() for node in ast.walk(tree) if isinstance(node, ast.Name)}
        imports = {node.module.lower() for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        assert not (identifiers & forbidden)
        assert not any(any(name in module for name in forbidden) for module in imports)


def test_resolve_device_rejects_unavailable_cuda(monkeypatch):
    from train import resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda:0")


def test_resolve_device_accepts_cpu():
    from train import resolve_device

    assert resolve_device("cpu").type == "cpu"
