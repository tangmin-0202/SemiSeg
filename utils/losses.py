import torch
import torch.nn as nn
from torch.nn import functional as F


class DiceLoss(nn.Module):
    def __init__(self, n_classes, ignore_bg=True):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes
        self.ignore_bg = ignore_bg

    def _one_hot_encoder(self, input_tensor):

        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        """基础 Dice Loss 计算（无 mask）。"""
        target = target.float()
        smooth = 1.0
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss


    def forward(self, inputs, target, weight=None, softmax=True):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)

        if target.dtype != torch.long:
            target = target.long()
        target = self._one_hot_encoder(target.unsqueeze(1))

        if weight is None:
            weight = [1.0] * self.n_classes

        assert inputs.size() == target.size(), f'预测形状 {inputs.size()} 与目标形状 {target.size()} 不匹配'

        loss = 0.0

        start_class = 1 if self.ignore_bg else 0
        valid_classes = 0

        for i in range(start_class, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            loss += dice * weight[i]
            valid_classes += 1

        return loss / valid_classes
