# Plain UNet Training and Prediction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 修复普通 9 类 UNet 的训练、验证、权重保存和三维逐切片预测链路，并安全推送到指定 GitHub 仓库。

**Architecture:** 运行路径只包含 `train.py -> model/Unet.py -> trainer.py -> predict.py`，CLIP、CoOp、PromptMaker 和文本特征不参与初始化或前向。使用小尺寸 CPU 冒烟测试分别验证模型张量契约、一轮训练保存权重和独立预测加载权重。

**Tech Stack:** Linux、Python 3、NVIDIA CUDA、PyTorch、NumPy、SciPy、MedPy、Matplotlib、TensorBoard、pytest、Git。

---

### Task 1: 锁定普通 UNet 张量接口

**Files:**
- Create: `tests/test_plain_unet_pipeline.py`
- Modify: `model/Unet.py:196-267`

- [ ] **Step 1: 写模型前向失败测试**

```python
import torch

from model.Unet import Unet


def test_plain_unet_forward_returns_nine_class_logits():
    model = Unet(in_channels=1, num_classes=9, n_filters=4, normalization="batchnorm")
    images = torch.randn(2, 1, 32, 32)
    logits = model(images)
    assert logits.shape == (2, 9, 32, 32)
```

- [ ] **Step 2: 运行测试并确认按预期失败**

Run: `D:\Anaconda\python.exe -m pytest tests/test_plain_unet_pipeline.py::test_plain_unet_forward_returns_nine_class_logits -q`

Expected: FAIL，错误来自 `Unet.__init__` 缺少 `args`、`Encoder` 参数名错误或 `Decoder.forward` 缺少 `txt_embed`。

- [ ] **Step 3: 最小修复普通 UNet 接口**

```python
class Decoder(nn.Module):
    def forward(self, features):
        x1, x2, x3, x4, x5 = features
        # 保持现有上采样与跳跃连接
        return self.out_conv(x9)


class Unet(nn.Module):
    def __init__(self, in_channels=1, num_classes=9, n_filters=16, normalization="batchnorm", has_dropout=False):
        super().__init__()
        self.encoder = Encoder(n_channels=in_channels, n_classes=num_classes, n_filters=n_filters, normalization=normalization, has_dropout=has_dropout)
        self.decoder = Decoder(num_classes=num_classes, n_filters=n_filters, normalization=normalization, has_dropout=has_dropout, up_type=0)

    def forward(self, image):
        return self.decoder(self.encoder(image))
```

- [ ] **Step 4: 运行模型测试并确认通过**

Run: `D:\Anaconda\python.exe -m pytest tests/test_plain_unet_pipeline.py::test_plain_unet_forward_returns_nine_class_logits -q`

Expected: `1 passed`。

- [ ] **Step 5: 提交模型接口修复**

```powershell
git add model/Unet.py tests/test_plain_unet_pipeline.py
git commit -m "fix: restore plain UNet forward contract"
```

### Task 2: 修复一轮训练、验证历史和最佳权重

**Files:**
- Modify: `tests/test_plain_unet_pipeline.py`
- Modify: `trainer.py:88-353`

- [ ] **Step 1: 写一轮训练失败测试**

```python
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from trainer import Trainer


class TinyDataset(Dataset):
    def __init__(self, sample_path):
        self.sample_list = [str(sample_path)]

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return {"image": torch.zeros(1, 16, 16), "label": torch.zeros(16, 16, dtype=torch.long)}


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
```

- [ ] **Step 2: 运行测试并确认按预期失败**

Run: `D:\Anaconda\python.exe -m pytest tests/test_plain_unet_pipeline.py::test_trainer_completes_one_cpu_epoch_and_saves_loadable_weights -q`

Expected: FAIL，错误来自未定义或错误使用的 `dice`、`epoch_dices`、`save_path` 或空训练历史。

- [ ] **Step 3: 最小修复训练器状态流**

```python
if args.epoch <= 0:
    raise ValueError("epoch 必须大于 0")
if len(train_loader) == 0 or len(val_loader) == 0:
    raise ValueError("训练集和验证集不能为空")

best_val_dice = -1.0
save_path = None

epoch_dices = [np.mean(val_dice_list[i]) for i in range(1, args.num_classes) if val_dice_list[i]]
mean_dice = float(np.mean(epoch_dices)) if epoch_dices else 0.0

history["epoch"].append(epoch + 1)
history["train_loss"].append(avg_train_loss)
history["ce_loss"].append(avg_ce_loss)
history["dice_loss"].append(avg_dice_loss)
history["mean_val_dice"].append(mean_dice)
```

保存条件继续使用 `mean_dice > best_val_dice`，使第一轮即使 Dice 为 0 也会生成有效权重；函数返回前确认 `save_path` 存在。

- [ ] **Step 4: 运行训练测试并确认通过**

Run: `D:\Anaconda\python.exe -m pytest tests/test_plain_unet_pipeline.py::test_trainer_completes_one_cpu_epoch_and_saves_loadable_weights -q`

Expected: `1 passed`，并生成 checkpoint 和三张曲线图。

- [ ] **Step 5: 提交训练器修复**

```powershell
git add trainer.py tests/test_plain_unet_pipeline.py
git commit -m "fix: make one-epoch multiclass training save weights"
```

### Task 3: 修复独立预测和训练后预测接口

**Files:**
- Modify: `tests/test_plain_unet_pipeline.py`
- Modify: `predict.py:14-98`
- Verify: `train.py:46-64`

- [ ] **Step 1: 写三维逐切片预测失败测试**

```python
from types import SimpleNamespace

import numpy as np
import torch

from model.Unet import Unet
from predict import Predict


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
```

- [ ] **Step 2: 运行测试并确认按预期失败**

Run: `D:\Anaconda\python.exe -m pytest tests/test_plain_unet_pipeline.py::test_predict_loads_plain_unet_checkpoint_without_model_type -q`

Expected: FAIL，错误来自 `Predict` 缺少 `model`、缺少 `Unet` 导入或缺少 `args.model_type`。

- [ ] **Step 3: 最小修复预测接口**

```python
from model.Unet import Unet


def Predict(args, model=None):
    if model is None:
        model = Unet(in_channels=args.in_channels, num_classes=args.num_classes, n_filters=getattr(args, "n_filters", 16)).to(args.device)
    model_name = getattr(args, "model_type", "unet")
    model.load_state_dict(torch.load(args.model_path, map_location=args.device, weights_only=True))
    model.eval()
    # 保持现有逐切片预测与指标计算
    return class_results
```

独立命令行继续调用 `Predict(args)`；训练入口继续调用 `Predict(args, model)`。

- [ ] **Step 4: 运行预测测试并确认通过**

Run: `D:\Anaconda\python.exe -m pytest tests/test_plain_unet_pipeline.py::test_predict_loads_plain_unet_checkpoint_without_model_type -q`

Expected: `1 passed`。

- [ ] **Step 5: 提交预测修复**

```powershell
git add predict.py tests/test_plain_unet_pipeline.py
git commit -m "fix: support standalone plain UNet prediction"
```

### Task 4: 验证运行路径完全不接入文本模块

**Files:**
- Modify: `tests/test_plain_unet_pipeline.py`
- Verify: `train.py`
- Verify: `trainer.py`
- Verify: `predict.py`
- Verify: `model/Unet.py`

- [ ] **Step 1: 写无文本依赖测试**

```python
import ast
from pathlib import Path


def test_runtime_pipeline_has_no_text_module_dependencies():
    forbidden = {"clip", "coop", "promptmaker", "textguidedattention2d"}
    for relative in ["train.py", "trainer.py", "predict.py", "model/Unet.py"]:
        tree = ast.parse(Path(relative).read_text(encoding="utf-8"))
        identifiers = {node.id.lower() for node in ast.walk(tree) if isinstance(node, ast.Name)}
        imports = {node.module.lower() for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        assert not (identifiers & forbidden)
        assert not any(any(name in module for name in forbidden) for module in imports)
```

- [ ] **Step 2: 运行无文本依赖测试**

Run: `D:\Anaconda\python.exe -m pytest tests/test_plain_unet_pipeline.py::test_runtime_pipeline_has_no_text_module_dependencies -q`

Expected: PASS；注释掉的旧文本示例不会进入 AST 运行节点。

- [ ] **Step 3: 运行完整测试和语法检查**

Run: `D:\Anaconda\python.exe -m pytest tests/test_plain_unet_pipeline.py -q`

Expected: 全部 PASS。

Run: `D:\Anaconda\python.exe -m py_compile train.py trainer.py predict.py model/Unet.py utils/losses.py dataloader/dataset.py utils/transforms.py utils/utils.py`

Expected: exit code 0。

- [ ] **Step 4: 提交验证测试**

```powershell
git add tests/test_plain_unet_pipeline.py
git commit -m "test: cover plain UNet train and predict pipeline"
```

### Task 5: 适配未知 CUDA 版本的 Linux 训练服务器

**Files:**
- Modify: `tests/test_plain_unet_pipeline.py`
- Modify: `train.py:18-64`
- Modify: `predict.py:84-98`

- [ ] **Step 1: 写设备检查失败测试**

```python
import pytest
import torch

from train import resolve_device


def test_resolve_device_rejects_unavailable_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda:0")


def test_resolve_device_accepts_cpu():
    assert resolve_device("cpu").type == "cpu"
```

- [ ] **Step 2: 运行测试并确认按预期失败**

Run: `D:\Anaconda\python.exe -m pytest tests/test_plain_unet_pipeline.py::test_resolve_device_rejects_unavailable_cuda tests/test_plain_unet_pipeline.py::test_resolve_device_accepts_cpu -q`

Expected: FAIL，错误为 `resolve_device` 尚未定义。

- [ ] **Step 3: 增加服务器设备与 DataLoader 配置**

```python
def resolve_device(device_name):
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("已指定 CUDA，但当前 PyTorch 无法使用 CUDA；请检查驱动和 PyTorch CUDA 版本。")
    return device


parser.add_argument("--num_workers", type=int, default=4)
device = resolve_device(args.device)
pin_memory = device.type == "cuda"
```

训练和验证 DataLoader 使用 `num_workers=args.num_workers` 与 `pin_memory=pin_memory`。预测命令行使用相同设备检查规则，保持 Linux 文件名大小写一致。

- [ ] **Step 4: 运行设备测试与完整冒烟测试**

Run: `D:\Anaconda\python.exe -m pytest tests/test_plain_unet_pipeline.py -q`

Expected: 全部 PASS。

- [ ] **Step 5: 提交服务器兼容修复**

```powershell
git add train.py predict.py tests/test_plain_unet_pipeline.py
git commit -m "fix: validate Linux CUDA training configuration"
```

### Task 6: 整理可上传仓库文件

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`
- Modify: `README.md`

- [ ] **Step 1: 添加仓库忽略规则**

```gitignore
__pycache__/
*.py[cod]
.pytest_cache/
.idea/
Results*/
runs/
*.pth
*.pt
data/
```

- [ ] **Step 2: 添加根依赖清单**

```text
numpy
scipy
matplotlib
medpy
tensorboard
tqdm
pytest
```

PyTorch 和 torchvision 不写入根依赖文件。README 要求先根据服务器驱动从 PyTorch 官方安装匹配版本，再执行 `pip install -r requirements.txt`。

- [ ] **Step 3: 更新 README 运行说明**

README 明确记录 Linux 数据目录格式、九类标签、CUDA/PyTorch 环境检查、安装命令、训练命令、独立预测命令，以及当前运行路径不使用文本模块。

- [ ] **Step 4: 检查仓库中无大权重和生成物**

Run: `git status --short`

Expected: `.idea`、`__pycache__`、checkpoint 和结果目录不出现在待提交列表中。

- [ ] **Step 5: 提交仓库元数据**

```powershell
git add .gitignore requirements.txt README.md
git commit -m "docs: document plain UNet workflow"
```

### Task 7: 复核并安全推送 GitHub

**Files:**
- Review: all tracked files

- [ ] **Step 1: 请求代码复核**

以设计文档、基础提交和当前提交为范围进行独立代码审查；修复所有 Critical 和 Important 问题后重新运行完整验证。

- [ ] **Step 2: 执行最终验证**

Run: `D:\Anaconda\python.exe -m pytest -q`

Expected: 全部 PASS。

Run: `git status --short`

Expected: 仅有计划纳入最终提交的文件，且不存在未说明生成物。

- [ ] **Step 3: 检查远端状态**

Run: `git ls-remote https://github.com/tangmin-0202/SemiSeg.git`

Expected: 能访问远端；若远端已有提交，先 fetch 并采用非强制方式整合，禁止覆盖远端历史。

- [ ] **Step 4: 提交剩余项目源码**

```powershell
git add .
git commit -m "feat: add verified plain UNet segmentation pipeline"
```

- [ ] **Step 5: 绑定并推送远端**

```powershell
git remote add origin https://github.com/tangmin-0202/SemiSeg.git
git branch -M main
git push -u origin main
```

Expected: 推送成功，远端 `main` 指向本地最终提交；不使用 `--force`。
