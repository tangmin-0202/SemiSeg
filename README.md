# SemiSeg - Semi-supervised Medical Image Segmentation

Stage 0 预训练代码，基于 2D UNet 和 VNet 进行 9 类别（8 个器官 + 背景）全监督训练。

## 项目结构

```
semiseg/
├── __init__.py
├── README.md
├── dataloader/
│   ├── __init__.py
│   └── dataset.py          # 数据集定义
├── model/
│   ├── __init__.py
│   ├── unet.py            # UNet 模型
│   └── vnet.py            # VNet 模型
├── utils/
│   ├── __init__.py
│   ├── losses.py          # Dice Loss
│   ├── utils.py           # 评估指标
│   └── transforms.py      # 数据增强
├── trainer.py             # 训练器
├── train.py               # 训练主入口
├── predict.py             # 预测主入口
├── test_pipeline.py       # 完整测试脚本
└── create_mock_data.py    # 创建模拟数据
```

## 使用方法

### 准备数据
数据应该以 `.npz` 格式存储，结构如下：
```
data_2D/
├── synapse/
│   ├── train/
│   │   ├── case_001.npz
│   │   └── ...
│   └── val/
│       ├── case_020.npz
│       └── ...
└── synapsetest/
    ├── test_001.npz
    └── ...
```

可以使用 `python create_mock_data.py` 生成模拟测试数据。

### 训练
```bash
cd semiseg
python train.py --model_type unet --data_path_train ./data_2D/synapse --data_path_test ./data_2D/synapsetest --epoch 500 --batch_size 8
```

### 仅测试（使用已有 checkpoint）
```bash
python train.py --model_type unet --data_path_test ./data_2D/synapsetest --only_test --checkpoint ./Results_unet/Stage0_Best_Epoch_X_Dice_XXX.pth
```

### 预测（独立模式）
```bash
python predict.py --model_path ./Results_unet/Stage0_Best_Epoch_X_Dice_XXX.pth --model_type unet --data_path_test ./data_2D/synapsetest
```

## 测试
运行完整测试验证代码是否正常：
```bash
python test_pipeline.py
```

## 验证结果
代码已通过以下测试：
- [OK] 模型导入
- [OK] 模型前向传播 (UNet & VNet)
- [OK] 工具函数
- [OK] 训练器完整运行
