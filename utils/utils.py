import numpy as np
from medpy import metric


def calculate_metric_per_case(pred: np.ndarray, gt: np.ndarray, isVal: bool = False):
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred={pred.shape}, gt={gt.shape}")
    if pred.ndim not in (2, 3):
        raise ValueError(f"Only 2D ([H,W]) or 3D ([Z,H,W]) masks are supported, got {pred.ndim}D")

    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)

    pred_sum = pred.sum()
    gt_sum = gt.sum()

    # Case 1: both empty (预测全空，GT也全空)
    if pred_sum == 0 and gt_sum == 0:
        if isVal:
            return 1.0  # 验证阶段只返回单个 float
        else:
            return 1.0, 1.0, np.nan, np.nan  # 测试阶段返回4个值

    # Case 2: one empty, one non-empty (预测全空，或者 GT全空)
    if pred_sum == 0 or gt_sum == 0:
        if isVal:
            return 0.0  # 验证阶段只返回单个 float，防止元组引发崩溃
        else:
            return 0.0, 0.0, np.nan, np.nan

    # Case 3: normal case
    if isVal:
        dice = metric.binary.dc(pred, gt)
        return float(dice)

    dice = metric.binary.dc(pred, gt)  # Dice Coefficient
    jc = metric.binary.jc(pred, gt)  # Jaccard Index (IoU)
    hd = metric.binary.hd95(pred, gt)  # 95% Hausdorff Distance
    asd = metric.binary.asd(pred, gt)  # Average Surface Distance

    return float(dice), float(jc), float(hd), float(asd)