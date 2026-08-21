# -*- codeing = utf-8 -*-
# @Time : 2026/06/16
# @Author : 202122450625唐敏
# @File : predict.py

import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.ndimage import zoom
from tqdm import tqdm

from dataloader.dataset import BaseTestDataset
from model.Unet import Unet
from utils.transforms import ToTensor

from utils.utils import calculate_metric_per_case


def resolve_device(device_name):
    device = torch.device(device_name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('已指定 CUDA，但当前 PyTorch 无法使用 CUDA；请检查 NVIDIA 驱动和 PyTorch CUDA 版本。')
    return device


def Predict(args,model=None):
    print(f"\n--- 准备加载权重: {args.model_path} ---")           

    if model is None:
        model = Unet(in_channels=args.in_channels, num_classes=args.num_classes, n_filters=getattr(args, 'n_filters', 16)).to(args.device)
    else:
        model = model.to(args.device)
    model_name = getattr(args, 'model_type', 'unet')
    model.load_state_dict(torch.load(args.model_path, map_location=args.device, weights_only=True))
    model.eval()

    test_dataset = BaseTestDataset(args.data_path_test)
    if len(test_dataset) == 0:
        print("未找到 3D 测试数据。")
        return

    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    class_results = {i: [] for i in range(1, args.num_classes)}
    
  

    with torch.no_grad():
        for idx, batch in enumerate(tqdm(test_loader, desc=f"Predicting ({model_name})")):
            volume = batch['image'].squeeze(0).squeeze(0).cpu().numpy()
            label = batch['label'].squeeze(0).cpu().numpy()
            

            Z, H, W = volume.shape
            pred_volume = np.zeros_like(volume, dtype=np.uint8)

            for z in range(Z):
                slice_img = volume[z]
                slice_img_224 = zoom(slice_img, (args.patch_size / H, args.patch_size / W), order=3)
                slice_tensor = torch.from_numpy(slice_img_224).unsqueeze(0).unsqueeze(0).float().to(args.device)

                output = model(slice_tensor)
                pred_slice_224 = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

                pred_slice_512 = zoom(pred_slice_224, (H / args.patch_size, W / args.patch_size), order=0)
                pred_volume[z] = pred_slice_512


            for cls_id in range(1, args.num_classes):
                gt_mask = (label == cls_id).astype(np.uint8)
                if gt_mask.sum() == 0:
                    continue
                dice, _, _, _ = calculate_metric_per_case((pred_volume == cls_id).astype(np.uint8), gt_mask)
                class_results[cls_id].append(dice)

    print(f"\n--- {model_name.upper()} 最终 3D 预测结果 ---")
    overall_dices = []
    id_to_text = {
        1: "aorta", 2: "Gallbladder", 3: "Kidney (L)", 4: "Kidney (R)",
        5: "Liver", 6: "Pancreas", 7: "Spleen", 8: "Stomach"
    }

    for cls_id in range(1, args.num_classes):
        if len(class_results[cls_id]) > 0:
            m_dice = np.mean(class_results[cls_id])
            overall_dices.append(m_dice)
            print(f"Class {cls_id} ({id_to_text[cls_id]}): Dice={m_dice:.4f}")

    if overall_dices:
        print(f"全局平均 Dice: {np.mean(overall_dices):.4f}")

    return class_results

# 这一段让你可以通过终端单独运行 predict.py
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='模型 checkpoint 路径')
    parser.add_argument('--data_path_test', type=str, default='../Text-SemiSeg-2D/data_2D/synapsetest', help='3D 测试数据路径')
    parser.add_argument('--in_channels', type=int, default=1)
    parser.add_argument('--num_classes', type=int, default=9)
    parser.add_argument('--patch_size', type=int, default=224)
    parser.add_argument('--n_filters', type=int, default=16)
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    device = resolve_device(args.device)
    args.device = device

    Predict(args)
