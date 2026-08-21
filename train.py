# -*- codeing = utf-8 -*-
# @Time : 2026/06/16
# @Author : 202122450625唐敏
# @File : run_pipeline.py
# @Description: Stage 0 全自动流水线 (彻底取代旧版 train.py)

import random
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataloader.dataset import BaseDataset
from model.Unet import Unet
from trainer import Trainer
import predict
from utils.transforms import ToTensor, RandomGenerator


def resolve_device(device_name):
    device = torch.device(device_name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('已指定 CUDA，但当前 PyTorch 无法使用 CUDA；请检查 NVIDIA 驱动和 PyTorch CUDA 版本。')
    return device


def create_dataloaders(args, train_dataset, val_dataset, device):
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError('训练集和验证集不能为空')
    pin_memory = device.type == 'cuda'
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)
    return train_loader, val_loader

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Stage 0 联合流水线总启动器")
    # 全局及训练参数
    parser.add_argument('--data_path_train', type=str, default='../Text-SemiSeg-2D/data_2D/synapse')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--base_lr', type=float, default=0.01)
    parser.add_argument('--epoch', type=int, default=1000)
    parser.add_argument('--in_channels', type=int, default=1)
    parser.add_argument('--num_classes', type=int, default=9)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--snapshot_path', type=str, default='./Results')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)

    # 预测专属参数（给 Predict 模块准备）
    parser.add_argument('--data_path_test', type=str, default='../Text-SemiSeg-2D/data_2D/synapsetest')
    parser.add_argument('--patch_size', type=int, default=224)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    args.device = device



    train_dataset = BaseDataset(args.data_path_train, split='train', transform=RandomGenerator())
    val_dataset = BaseDataset(args.data_path_train, split='val', transform=ToTensor())
    train_loader, val_loader = create_dataloaders(args, train_dataset, val_dataset, device)
    model = Unet(in_channels=args.in_channels, num_classes=args.num_classes).to(args.device)

    # 3. 初始化优化器
    optimizer = torch.optim.SGD(model.parameters(), lr=args.base_lr, momentum=0.9, weight_decay=1e-4)

    # 4. 启动训练，并接收返回的最佳模型路径
    best_model_path = Trainer(args, model, train_loader, val_loader, train_dataset,val_dataset,optimizer)

    # 5. 无缝转接预测
    if best_model_path:
        print(f"\n📊 >>>>>> [阶段 2] 自动拉起 3D 评估推断 <<<<<<")
        args.model_path = best_model_path  # 把路径填入 args 传给 predict
        predict.Predict(args,model)
    else:
        print("\n⚠️ 训练结束，但未保存任何提升模型，跳过预测。")
