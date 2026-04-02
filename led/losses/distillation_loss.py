"""
知识蒸馏损失函数
用于计算学生模型输出与教师模型输出之间的蒸馏损失

支持的蒸馏方法：
1. L1/MSE 蒸馏 - 直接像素级损失
2. 余弦相似度蒸馏 - 特征方向对齐
3. KL散度蒸馏 - 传统知识蒸馏，使用温度参数软化输出
"""

import torch.nn as nn
import torch.nn.functional as F

from led.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class DistillationL1Loss(nn.Module):
    """L1蒸馏损失

    计算学生模型输出与教师模型输出之间的L1距离

    Args:
        loss_weight (float): 损失权重. 默认: 1.0
        reduction (str): 规约方式. 支持 'none' | 'mean' | 'sum'. 默认: 'mean'
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(DistillationL1Loss, self).__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, student_output, teacher_output):
        """
        Args:
            student_output (Tensor): 学生模型输出, 形状 (N, C, H, W)
            teacher_output (Tensor): 教师模型输出, 形状 (N, C, H, W)

        Returns:
            Tensor: 蒸馏损失值
        """
        return self.loss_weight * F.l1_loss(student_output, teacher_output, reduction=self.reduction)


@LOSS_REGISTRY.register()
class DistillationMSELoss(nn.Module):
    """MSE蒸馏损失

    计算学生模型输出与教师模型输出之间的MSE距离

    Args:
        loss_weight (float): 损失权重. 默认: 1.0
        reduction (str): 规约方式. 支持 'none' | 'mean' | 'sum'. 默认: 'mean'
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(DistillationMSELoss, self).__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, student_output, teacher_output):
        """
        Args:
            student_output (Tensor): 学生模型输出, 形状 (N, C, H, W)
            teacher_output (Tensor): 教师模型输出, 形状 (N, C, H, W)

        Returns:
            Tensor: 蒸馏损失值
        """
        return self.loss_weight * F.mse_loss(student_output, teacher_output, reduction=self.reduction)


@LOSS_REGISTRY.register()
class CosineSimilarityLoss(nn.Module):
    """余弦相似度蒸馏损失

    计算学生模型输出与教师模型输出之间的余弦相似度，
    损失值 = 1 - cosine_similarity(student, teacher)

    Args:
        loss_weight (float): 损失权重. 默认: 1.0
        dim (int): 计算余弦相似度的维度. 默认: 1
    """

    def __init__(self, loss_weight=1.0, dim=1):
        super(CosineSimilarityLoss, self).__init__()
        self.loss_weight = loss_weight
        self.dim = dim

    def forward(self, student_output, teacher_output):
        """
        Args:
            student_output (Tensor): 学生模型输出, 形状 (N, C, H, W)
            teacher_output (Tensor): 教师模型输出, 形状 (N, C, H, W)

        Returns:
            Tensor: 蒸馏损失值
        """
        # 展平为 (N, C*H*W)
        s = student_output.view(student_output.size(0), -1)
        t = teacher_output.view(teacher_output.size(0), -1)

        # 计算余弦相似度
        cos_sim = F.cosine_similarity(s, t, dim=self.dim)

        # 损失 = 1 - cosine_similarity
        return self.loss_weight * (1 - cos_sim.mean())


@LOSS_REGISTRY.register()
class CombinedDistillationLoss(nn.Module):
    """组合蒸馏损失

    组合L1损失和余弦相似度损失

    Args:
        l1_weight (float): L1损失权重. 默认: 1.0
        cos_weight (float): 余弦相似度损失权重. 默认: 0.1
        reduction (str): 规约方式. 默认: 'mean'
    """

    def __init__(self, l1_weight=1.0, cos_weight=0.1, reduction='mean'):
        super(CombinedDistillationLoss, self).__init__()
        self.l1_weight = l1_weight
        self.cos_weight = cos_weight
        self.reduction = reduction

    def forward(self, student_output, teacher_output):
        """
        Args:
            student_output (Tensor): 学生模型输出
            teacher_output (Tensor): 教师模型输出

        Returns:
            Tensor: 组合蒸馏损失值
        """
        l1_loss = F.l1_loss(student_output, teacher_output, reduction=self.reduction)

        s = student_output.view(student_output.size(0), -1)
        t = teacher_output.view(teacher_output.size(0), -1)
        cos_sim = F.cosine_similarity(s, t, dim=1)
        cos_loss = 1 - cos_sim.mean()

        return self.l1_weight * l1_loss + self.cos_weight * cos_loss


# ============================================================
# 基于KL散度的传统知识蒸馏损失
# ============================================================

@LOSS_REGISTRY.register()
class KLDivDistillationLoss(nn.Module):
    """基于KL散度的知识蒸馏损失 (通道级)

    将传统分类任务的知识蒸馏方法适配到RAW图像去噪任务。
    在通道维度上应用softmax，将每个像素位置的通道响应视为"概率分布"。

    原理：
    - 传统KD: 对于分类任务，使用softmax将logits转为概率分布，再用KL散度衡量差异
    - 适配图像回归: 将每个像素位置的C个通道值视为一个"C类分布"
    - 温度T用于软化分布，T越大分布越平滑

    损失计算:
        L = T² × KL(softmax(s/T) || softmax(t/T))

    Args:
        T (float): 温度参数，控制软化程度。T越大分布越平滑。默认: 4.0
        loss_weight (float): 损失权重。默认: 1.0
    """

    def __init__(self, T=4.0, loss_weight=1.0):
        super(KLDivDistillationLoss, self).__init__()
        self.T = T
        self.loss_weight = loss_weight

    def forward(self, student_output, teacher_output):
        """
        Args:
            student_output (Tensor): 学生模型输出, 形状 (N, C, H, W)
            teacher_output (Tensor): 教师模型输出, 形状 (N, C, H, W)

        Returns:
            Tensor: KL散度蒸馏损失值
        """
        N, C, H, W = student_output.shape

        # 在通道维度上应用带温度的softmax
        # 学生输出转为log概率 (用于KLDivLoss)
        student_log_softmax = F.log_softmax(student_output / self.T, dim=1)  # (N, C, H, W)

        # 教师输出转为概率
        teacher_softmax = F.softmax(teacher_output / self.T, dim=1)  # (N, C, H, W)

        # KL散度损失，使用 sum 然后归一化
        # 对于每个像素位置计算KL散度，然后求平均
        kl_loss = F.kl_div(student_log_softmax, teacher_softmax, reduction='none')  # (N, C, H, W)

        # 在通道维度求和（因为KL散度是在概率分布上计算的）
        kl_loss = kl_loss.sum(dim=1)  # (N, H, W)

        # 对所有空间位置和batch求平均
        kl_loss = kl_loss.mean()  # scalar

        # 乘以T²保持梯度尺度
        kl_loss = kl_loss * (self.T * self.T)

        return self.loss_weight * kl_loss


@LOSS_REGISTRY.register()
class KLDivDistillationLoss_Spatial(nn.Module):
    """基于KL散度的知识蒸馏损失 (空间级)

    在空间维度上应用softmax，将每个通道的空间响应视为"概率分布"。
    适合捕获教师模型的空间注意力模式。

    Args:
        T (float): 温度参数。默认: 4.0
        loss_weight (float): 损失权重。默认: 1.0
    """

    def __init__(self, T=4.0, loss_weight=1.0):
        super(KLDivDistillationLoss_Spatial, self).__init__()
        self.T = T
        self.loss_weight = loss_weight

    def forward(self, student_output, teacher_output):
        """
        Args:
            student_output (Tensor): 学生模型输出, 形状 (N, C, H, W)
            teacher_output (Tensor): 教师模型输出, 形状 (N, C, H, W)

        Returns:
            Tensor: KL散度蒸馏损失值
        """
        N, C = student_output.shape[:2]

        # 重塑为 (N*C, H*W) 在空间维度上做softmax
        student_flat = student_output.view(N * C, -1)  # (N*C, H*W)
        teacher_flat = teacher_output.view(N * C, -1)  # (N*C, H*W)

        # 在空间维度上应用带温度的softmax
        student_log_softmax = F.log_softmax(student_flat / self.T, dim=1)
        teacher_softmax = F.softmax(teacher_flat / self.T, dim=1)

        # KL散度损失
        kl_loss = F.kl_div(student_log_softmax, teacher_softmax, reduction='batchmean') * (self.T * self.T)

        return self.loss_weight * kl_loss


@LOSS_REGISTRY.register()
class KLDivDistillationLoss_Global(nn.Module):
    """基于KL散度的知识蒸馏损失 (全局级)

    将整个输出展平为向量，应用全局softmax。
    适合捕获整体输出分布模式。

    Args:
        T (float): 温度参数。默认: 4.0
        loss_weight (float): 损失权重。默认: 1.0
    """

    def __init__(self, T=4.0, loss_weight=1.0):
        super(KLDivDistillationLoss_Global, self).__init__()
        self.T = T
        self.loss_weight = loss_weight

    def forward(self, student_output, teacher_output):
        """
        Args:
            student_output (Tensor): 学生模型输出, 形状 (N, C, H, W)
            teacher_output (Tensor): 教师模型输出, 形状 (N, C, H, W)

        Returns:
            Tensor: KL散度蒸馏损失值
        """
        # 展平为 (N, C*H*W)
        student_flat = student_output.view(student_output.size(0), -1)
        teacher_flat = teacher_output.view(teacher_output.size(0), -1)

        # 应用带温度的softmax
        student_log_softmax = F.log_softmax(student_flat / self.T, dim=1)
        teacher_softmax = F.softmax(teacher_flat / self.T, dim=1)

        # KL散度损失
        kl_loss = F.kl_div(student_log_softmax, teacher_softmax, reduction='batchmean') * (self.T * self.T)

        return self.loss_weight * kl_loss


@LOSS_REGISTRY.register()
class KLDivL1CombinedLoss(nn.Module):
    """KL散度 + L1 组合蒸馏损失

    结合传统KL散度蒸馏和像素级L1损失，获得更好的蒸馏效果。

    L_total = kl_weight × L_KL + l1_weight × L_L1

    Args:
        T (float): 温度参数。默认: 4.0
        kl_weight (float): KL散度损失权重。默认: 1.0
        l1_weight (float): L1损失权重。默认: 1.0
        kl_type (str): KL散度类型，可选 'channel', 'spatial', 'global'。默认: 'channel'
    """

    def __init__(self, T=4.0, kl_weight=1.0, l1_weight=1.0, kl_type='channel'):
        super(KLDivL1CombinedLoss, self).__init__()
        self.T = T
        self.kl_weight = kl_weight
        self.l1_weight = l1_weight
        self.kl_type = kl_type

    def _compute_kl_loss_channel(self, student_output, teacher_output):
        """计算通道级KL散度"""
        student_log_softmax = F.log_softmax(student_output / self.T, dim=1)
        teacher_softmax = F.softmax(teacher_output / self.T, dim=1)
        kl_loss = F.kl_div(student_log_softmax, teacher_softmax, reduction='none')
        kl_loss = kl_loss.sum(dim=1).mean() * (self.T * self.T)
        return kl_loss

    def _compute_kl_loss_spatial(self, student_output, teacher_output):
        """计算空间级KL散度"""
        N, C = student_output.shape[:2]
        student_flat = student_output.view(N * C, -1)
        teacher_flat = teacher_output.view(N * C, -1)
        student_log_softmax = F.log_softmax(student_flat / self.T, dim=1)
        teacher_softmax = F.softmax(teacher_flat / self.T, dim=1)
        return F.kl_div(student_log_softmax, teacher_softmax, reduction='batchmean') * (self.T * self.T)

    def _compute_kl_loss_global(self, student_output, teacher_output):
        """计算全局级KL散度"""
        student_flat = student_output.view(student_output.size(0), -1)
        teacher_flat = teacher_output.view(teacher_output.size(0), -1)
        student_log_softmax = F.log_softmax(student_flat / self.T, dim=1)
        teacher_softmax = F.softmax(teacher_flat / self.T, dim=1)
        return F.kl_div(student_log_softmax, teacher_softmax, reduction='batchmean') * (self.T * self.T)

    def forward(self, student_output, teacher_output):
        """
        Args:
            student_output (Tensor): 学生模型输出, 形状 (N, C, H, W)
            teacher_output (Tensor): 教师模型输出, 形状 (N, C, H, W)

        Returns:
            Tensor: 组合蒸馏损失值
        """
        # L1损失
        l1_loss = F.l1_loss(student_output, teacher_output, reduction='mean')

        # KL散度损失
        if self.kl_type == 'channel':
            kl_loss = self._compute_kl_loss_channel(student_output, teacher_output)
        elif self.kl_type == 'spatial':
            kl_loss = self._compute_kl_loss_spatial(student_output, teacher_output)
        elif self.kl_type == 'global':
            kl_loss = self._compute_kl_loss_global(student_output, teacher_output)
        else:
            raise ValueError(f"Unknown kl_type: {self.kl_type}")

        return self.kl_weight * kl_loss + self.l1_weight * l1_loss