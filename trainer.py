import logging
import os
import sys
import matplotlib
matplotlib.use('Agg')  # 服务器无图形界面时也可以保存图片
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from utils.losses import DiceLoss
from utils.utils import calculate_metric_per_case

# ==========================================
def save_final_training_curves(history, class_dice_history, id_to_text, save_dir):
    """
    训练结束后只保存三张图：
    1. training_loss_curves.png
    2. mean_validation_dice_curve.png
    3. class_validation_dice_curves.png

    训练过程中不重复调用 matplotlib，避免每个 epoch 绘图带来的额外耗时。    """
    curve_dir = os.path.join(save_dir, 'curves')
    os.makedirs(curve_dir, exist_ok=True)

    epochs = history['epoch']

    # 1. 总 Loss、CE Loss、Dice Loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_loss'], label='Total Loss')
    plt.plot(epochs, history['ce_loss'], label='CE Loss')
    plt.plot(epochs, history['dice_loss'], label='Dice Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(curve_dir, 'training_loss_curves.png'),
        dpi=300,
        bbox_inches='tight'
    )
    plt.close()

    # 2. Mean Validation Dice
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['mean_val_dice'], label='Mean Validation Dice')
    plt.xlabel('Epoch')
    plt.ylabel('Dice')
    plt.title('Mean Validation Dice Curve')
    plt.ylim(0.0, 1.0)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(curve_dir, 'mean_validation_dice_curve.png'),
        dpi=300,
        bbox_inches='tight'
    )
    plt.close()

    # 3. 每个器官的 Validation Dice
    plt.figure(figsize=(12, 7))
    for cls_id in range(1, len(id_to_text) + 1):
        plt.plot(
            epochs,
            class_dice_history[cls_id],
            label=f'{cls_id} {id_to_text[cls_id]}'
        )

    plt.xlabel('Epoch')
    plt.ylabel('Dice')
    plt.title('Validation Dice Curves for Each Organ')
    plt.ylim(0.0, 1.0)
    plt.legend(loc='best', fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(curve_dir, 'class_validation_dice_curves.png'),
        dpi=300,
        bbox_inches='tight'
    )
    plt.close()


def Trainer(args, model, train_loader, val_loader, train_dataset,val_dataset,optimizer):
    # 初始化损失函数    ce_loss = nn.CrossEntropyLoss()
    if args.epoch <= 0:
        raise ValueError("epoch 必须大于 0")
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise ValueError("训练集和验证集不能为空")

    dice_loss = DiceLoss(n_classes=args.num_classes, ignore_bg=True)
    ce_loss = nn.CrossEntropyLoss()
    max_iterations = args.epoch * len(train_loader)
    iter_num = 0
    best_val_dice = -1.0
    save_path = None
    os.makedirs(args.snapshot_path, exist_ok=True)
    # TensorBoard 日志目录
    tensorboard_dir = os.path.join(args.snapshot_path, 'tensorboard')
    writer = SummaryWriter(log_dir=tensorboard_dir)

    # ------------------------------------------------------
    # 日志：同时输出到终端和 snapshot_path/train.log
    # ------------------------------------------------------
    logger = logging.getLogger('stage0_train')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    log_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    file_handler = logging.FileHandler(
        os.path.join(args.snapshot_path, 'train.log'),
        mode='a',
        encoding='utf-8'
    )
    file_handler.setFormatter(log_formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_formatter)
    logger.addHandler(console_handler)

    id_to_text = {
        1: 'Aorta',
        2: 'Gallbladder',
        3: 'Left Kidney',
        4: 'Right Kidney',
        5: 'Liver',
        6: 'Pancreas',
        7: 'Spleen',
        8: 'Stomach'
    }

    # 只保存数值，训练结束后一次性绘制三张 PNG
    history = {
        'epoch': [],
        'train_loss': [],
        'ce_loss': [],
        'dice_loss': [],
        'mean_val_dice': []
    }

    class_dice_history = {
        cls_id: [] for cls_id in range(1, args.num_classes)
    }

    logger.info('=' * 80)
    logger.info('开始 Stage 0 联合训练')
    logger.info(
        '配置 | train=%d | val=%d | batch_size=%d | base_lr=%.6f | epochs=%d | device=%s',
        len(train_dataset),
        len(val_dataset),
        args.batch_size,
        args.base_lr,
        args.epoch,
        args.device
    )

    # ------------------------------------------------------
    # 日志统计：每类器官在多少张训练切片中出现
    # 仅用于记录数据分布，不参与训练和采样
    # ------------------------------------------------------
    train_positive_counts = {i: 0 for i in range(1, args.num_classes)}
    for sample_path in tqdm(train_dataset.sample_list, desc='统计训练集正样本切片'):
        data = np.load(sample_path)
        label_np = data['label']
        for cls_id in range(1, args.num_classes):
            if np.any(label_np == cls_id):
                train_positive_counts[cls_id] += 1

    logger.info('训练集各器官正样本切片统计：')
    for cls_id in range(1, args.num_classes):
        count = train_positive_counts[cls_id]
        ratio = count / max(len(train_dataset), 1) * 100.0
        logger.info(
            '  Class %d %-14s | positive=%4d/%4d | ratio=%6.2f%%',
            cls_id,
            id_to_text[cls_id],
            count,
            len(train_dataset),
            ratio
        )

    for epoch in range(args.epoch):
        model.train()
        train_loss = 0.0
        train_ce_loss = 0.0
        train_dice_loss = 0.0


        train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epoch}")
        for batch in train_bar:
            image, label = batch['image'].to(args.device), batch['label'].to(args.device)

            optimizer.zero_grad()
            outputs = model(image)

            loss_ce = ce_loss(outputs, label.long())
            loss_dice = dice_loss(outputs, label)
            loss = loss_ce + loss_dice

            loss.backward()
            optimizer.step()

            iter_num += 1

            # Polynomial Learning Rate Decay：lr = base_lr * (1 - current_iteration / max_iterations) ^ 0.9
            current_lr = args.base_lr * (1.0 - iter_num / max_iterations)
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr

            train_loss += loss.item()
            train_ce_loss += loss_ce.item()
            train_dice_loss += loss_dice.item()

            train_bar.set_postfix(
                loss=f'{loss.item():.4f}',
                ce=f'{loss_ce.item():.4f}',
                dice=f'{loss_dice.item():.4f}',
                lr=f'{optimizer.param_groups[0]["lr"]:.6f}'
            )

        avg_train_loss = train_loss / len(train_loader)
        avg_ce_loss = train_ce_loss / len(train_loader)
        avg_dice_loss = train_dice_loss / len(train_loader)

        # --- 验证阶段 ---
        model.eval()
        val_dice_list = {i: [] for i in range(1, args.num_classes)}
        val_gt_positive_count = {i: 0 for i in range(1, args.num_classes)}
        val_pred_positive_count = {i: 0 for i in range(1, args.num_classes)}

        with torch.no_grad():
            for batch in val_loader:
                image, label = batch['image'].to(args.device), batch['label'].to(args.device)
                outputs = model(image)
                preds = torch.argmax(outputs, dim=1)  # [B, H, W]

                for b in range(image.shape[0]):
                    pred_np = preds[b].cpu().numpy().astype(np.uint8)
                    label_np = label[b].cpu().numpy().astype(np.uint8)

                    for cls_id in range(1, args.num_classes):
                        gt_mask = (label_np == cls_id).astype(np.uint8)
                        pred_mask = (pred_np == cls_id).astype(np.uint8)

                        gt_has_class = gt_mask.sum() > 0
                        pred_has_class = pred_mask.sum() > 0

                        if gt_has_class:
                            val_gt_positive_count[cls_id] += 1
                        if pred_has_class:
                            val_pred_positive_count[cls_id] += 1

                        # 保持原验证规则：只在 GT 存在该器官的切片上计算 Dice
                        if gt_has_class:
                            dice = calculate_metric_per_case(pred_mask, gt_mask, isVal=True)
                            val_dice_list[cls_id].append(dice)

        # 汇总验证指标
        epoch_dices = [np.mean(val_dice_list[i]) for i in range(1, args.num_classes) if len(val_dice_list[i]) > 0]
        mean_dice = float(np.mean(epoch_dices)) if epoch_dices else 0.0

        class_mean_dices = {}
        logger.info('-' * 80)
        logger.info(
            'Epoch %d/%d | lr=%.6f | train_loss=%.4f | ce=%.4f | dice_loss=%.4f',
            epoch + 1,
            args.epoch,
            optimizer.param_groups[0]['lr'],
            avg_train_loss,
            avg_ce_loss,
            avg_dice_loss
        )
        logger.info('验证结果：')

        for cls_id in range(1, args.num_classes):
            if len(val_dice_list[cls_id]) > 0:
                class_dice = float(np.mean(val_dice_list[cls_id]))
            else:
                class_dice = 0.0

            class_mean_dices[cls_id] = class_dice
            logger.info(
                '  Class %d %-14s | Dice=%.4f | GT正切片 %4d | 预测正切片 %4d',
                cls_id,
                id_to_text[cls_id],
                class_dice,
                val_gt_positive_count[cls_id],
                val_pred_positive_count[cls_id]
            )

        logger.info(
            'Epoch %d 汇总 | Mean Val Dice=%.4f | Gallbladder=%.4f | Pancreas=%.4f',
            epoch + 1,
            mean_dice,
            class_mean_dices.get(2, 0.0),
            class_mean_dices.get(6, 0.0)
        )

        # ------------------------------------------------------
        # TensorBoard：每个 epoch 只写入标量，开销很小
        # ------------------------------------------------------
        writer.add_scalar('Loss/Total', avg_train_loss, epoch + 1)
        writer.add_scalar('Loss/CE', avg_ce_loss, epoch + 1)
        writer.add_scalar('Loss/Dice', avg_dice_loss, epoch + 1)
        writer.add_scalar('Validation/Mean_Dice', mean_dice, epoch + 1)
        writer.add_scalar(
            'Learning_Rate',
            optimizer.param_groups[0]['lr'],
            epoch + 1
        )

        for cls_id in range(1, args.num_classes):
            writer.add_scalar(
                f'Validation_Dice/Class_{cls_id}',
                float(class_mean_dices.get(cls_id, 0.0)),
                epoch + 1
            )

        for cls_id in range(1, args.num_classes):
            class_dice_history[cls_id].append(
                float(class_mean_dices.get(cls_id, 0.0))
            )

        history['epoch'].append(epoch + 1)
        history['train_loss'].append(avg_train_loss)
        history['ce_loss'].append(avg_ce_loss)
        history['dice_loss'].append(avg_dice_loss)
        history['mean_val_dice'].append(mean_dice)

        if mean_dice > best_val_dice:
            best_val_dice = mean_dice
            save_path = os.path.join(args.snapshot_path, f'Stage0_Best_Epoch_{epoch + 1}_Dice_{mean_dice:.4f}.pth')
            torch.save(model.state_dict(), save_path)
            logger.info('[Best] Save best model -> %s', save_path)

    # 训练结束后一次性保存三张 PNG
    save_final_training_curves(
        history=history,
        class_dice_history=class_dice_history,
        id_to_text=id_to_text,
        save_dir=args.snapshot_path
    )

    writer.close()

    if save_path is None:
        raise RuntimeError("训练结束但未生成模型权重")

    logger.info(
        'TensorBoard 日志目录 -> %s',
        tensorboard_dir
    )
    logger.info(
        '训练曲线目录 -> %s',
        os.path.join(args.snapshot_path, 'curves')
    )
    logger.info('训练结束 | best_val_dice=%.4f | model=%s', best_val_dice, save_path)
    logger.info('=' * 80)
    return save_path
