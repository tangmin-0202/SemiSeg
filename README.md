# SemiSeg

用于腹部 CT 的普通二维 UNet 九类分割训练与三维逐切片预测。类别编号为背景 `0`，以及 8 个器官类别 `1-8`。

当前训练和预测运行路径不使用 CLIP、CoOp、PromptMaker、文本嵌入或任何文本损失。`model/CoOp.py` 与 `model/CLIP/` 仅作为未启用源码保留。

## 服务器环境

目标环境为 Linux + NVIDIA GPU。由于服务器 CUDA 版本未知，本项目不在 `requirements.txt` 中绑定 PyTorch；请先根据服务器驱动安装匹配的 PyTorch。

```bash
nvidia-smi
python --version
```

从 [PyTorch 官方安装页面](https://pytorch.org/get-started/locally/) 选择适合服务器的命令安装 PyTorch，然后验证：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
```

第二行应输出 `True`。随后安装其余依赖：

```bash
python -m pip install -r requirements.txt
```

## 数据目录

二维训练和验证样本使用 `.npz`，每个文件包含：

- `image`：`[H, W]` 或 `[1, H, W]`，浮点图像；
- `label`：`[H, W]`，取值范围 `0-8`。

三维测试样本使用 `.npz`，包含 `[Z, H, W]` 的 `image` 和 `label`。

```text
data_2D/
├── synapse/
│   ├── train/
│   │   ├── case_001.npz
│   │   └── ...
│   └── val/
│       ├── case_101.npz
│       └── ...
└── synapsetest/
    ├── case_201.npz
    └── ...
```

训练图像的高和宽应能被 16 整除。默认预测切片尺寸为 `224 x 224`。

## 训练并自动预测

```bash
python train.py \
  --data_path_train /path/to/data_2D/synapse \
  --data_path_test /path/to/data_2D/synapsetest \
  --snapshot_path ./Results \
  --device cuda:0 \
  --num_workers 8 \
  --batch_size 8 \
  --base_lr 0.01 \
  --epoch 500
```

训练每轮执行九类交叉熵与 Dice Loss，按验证集前景类别平均 Dice 保存最佳权重。训练结束后使用最佳权重自动进行三维逐切片预测。

如果显存不足，请减小 `--batch_size`。如果服务器 CPU 核数较少，请减小 `--num_workers`。

## 独立预测

```bash
python predict.py \
  --model_path ./Results/Stage0_Best_Epoch_1_Dice_0.0000.pth \
  --data_path_test /path/to/data_2D/synapsetest \
  --device cuda:0 \
  --patch_size 224
```

权重必须由相同 `in_channels`、`num_classes` 和 `n_filters` 的普通 UNet 生成。默认值分别为 `1`、`9` 和 `16`。

预测汇总 Dice 时只统计 GT 中实际存在的器官，避免缺失器官的空掩码将平均分虚假抬高。

## 本地验证

无需真实医学数据即可运行 CPU 冒烟测试：

```bash
python -m pytest -q
python -m py_compile train.py trainer.py predict.py model/Unet.py utils/losses.py dataloader/dataset.py utils/transforms.py utils/utils.py
```

测试覆盖模型输出形状、损失反向传播、一轮训练权重保存、权重重新加载、三维逐切片预测、CUDA 配置检查和无文本模块运行依赖。
