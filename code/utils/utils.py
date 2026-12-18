import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch


def progressive_uncertainty_mask(uc_map_raw, pred_mask, iter_num, max_iter,
                                       num_classes=4, labeled=False):
    """
    修正版：确保返回的不确定性在[0,1]范围内
    高不确定性区域设为1.0，低不确定性区域保持归一化的不确定性值
    """
    B, H, W = uc_map_raw.shape

    # 1. 先按类别归一化
    uc_normalized = normalize_uc_by_class_vectorized(uc_map_raw, pred_mask, num_classes)

    # 2. 应用渐进式阈值
    progress = iter_num / max_iter
    if labeled and progress < 0.5:
        class_thresholds = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
    elif labeled:
        class_thresholds = {0: 0.8, 1: 0.8, 2: 0.8, 3: 0.8}
    elif progress < 0.3:
        class_thresholds = {0: 0.8, 1: 0.6, 2: 0.6, 3: 0.7}
    elif progress < 0.7:
        class_thresholds = {0: 0.6, 1: 0.4, 2: 0.4, 3: 0.5}
    else:
        class_thresholds = {0: 0.4, 1: 0.3, 2: 0.3, 3: 0.4}

    # 3. 创建掩码
    uc_mask = uc_normalized.clone()

    for b in range(B):
        for cls in range(num_classes):
            cls_mask = (pred_mask[b] == cls)
            if cls_mask.sum() > 0:
                cls_indices = torch.where(cls_mask)
                cls_uc = uc_normalized[b][cls_mask]
                threshold = class_thresholds[cls]

                # 高不确定性设为1.0
                high_unc = cls_uc > threshold
                if high_unc.sum() > 0:
                    high_idx = torch.where(high_unc)[0]
                    for idx in high_idx:
                        h, w = cls_indices[0][idx], cls_indices[1][idx]
                        uc_mask[b, h, w] = 1.0

    return uc_mask

def normalize_uc_by_class_vectorized(uc_map, mask, num_classes=4, eps=1e-8):
    """
    向量化实现的按类别归一化
    """
    B, H, W = uc_map.shape
    device = uc_map.device

    normalized_uc = torch.zeros_like(uc_map)

    for c in range(num_classes):
        class_mask = (mask == c)  # [B, H, W]

        if class_mask.sum() > 0:  # 确保有该类别像素
            class_uc = uc_map[class_mask]

            if class_uc.numel() > 1:
                min_val = class_uc.min()
                max_val = class_uc.max()

                if max_val - min_val > eps:
                    # 归一化
                    normalized_values = (class_uc - min_val) / (max_val - min_val + eps)
                else:
                    normalized_values = torch.zeros_like(class_uc)


                normalized_uc[class_mask] = normalized_values
            else: # 只有一个像素
                normalized_uc[class_mask] = 0.0

    return normalized_uc

def normalize_uc_by_class_per_batch(uc_map, mask, num_classes=4, eps=1e-8):
    """
    每个batch独立进行类别归一化

    参数:
        uc_map: [B, H, W]
        mask: [B, H, W]
        num_classes: 类别数
        eps: 小常数

    返回:
        normalized_uc: [B, H, W]
    """
    B, H, W = uc_map.shape
    normalized_uc = torch.zeros_like(uc_map)

    for b in range(B):
        for c in range(num_classes):
            # 当前batch的类别掩码
            class_mask = mask[b] == c

            if class_mask.sum() > 0:
                class_uc = uc_map[b][class_mask]

                if class_uc.numel() > 1:
                    min_val = class_uc.min()
                    max_val = class_uc.max()

                    if max_val - min_val > eps:
                        norm_values = (class_uc - min_val) / (max_val - min_val + eps)
                    else:
                        norm_values = torch.zeros_like(class_uc)

                    normalized_uc[b][class_mask] = norm_values
                else:
                    normalized_uc[b][class_mask] = 0.5

    return normalized_uc

def sigmoid_rampup(current, rampup_length):
    """Exponential rampup from https://arxiv.org/abs/1610.02242"""
    if rampup_length == 0:
        return 1.0
    else:
        current = np.clip(current, 0.0, rampup_length)
        phase = 1.0 - current / rampup_length
        return float(np.exp(-5.0 * phase * phase))


def linear_rampup(current, rampup_length):
    """Linear rampup"""
    assert current >= 0 and rampup_length >= 0
    if current >= rampup_length:
        return 1.0
    else:
        return current / rampup_length


def cosine_rampdown(current, rampdown_length):
    """Cosine rampdown from https://arxiv.org/abs/1608.03983"""
    assert 0 <= current <= rampdown_length
    return float(.5 * (np.cos(np.pi * current / rampdown_length) + 1))

class CrossEntropyLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        # 手动实现交叉熵损失，确保确定性
        log_softmax = F.log_softmax(input, dim=1)

        if len(target.shape) == len(input.shape) and target.shape[1] > 1:
            # target 是 one-hot 格式
            loss = -torch.sum(target * log_softmax, dim=1)
        else:
            # target 是类别索引格式
            loss = -log_softmax.gather(1, target.unsqueeze(1)).squeeze(1)

        return loss.mean()


class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-10
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def _dice_mask_loss(self, score, target, mask):
        target = target.float()
        mask = mask.float()
        smooth = 1e-10
        intersect = torch.sum(score * target * mask)
        y_sum = torch.sum(target * target * mask)
        z_sum = torch.sum(score * score * mask)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, mask=None, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict & target shape do not match'
        class_wise_dice = []
        loss = 0.0
        if mask is not None:
            # bug found by @CamillerFerros at github issue#25
            mask = mask.repeat(1, self.n_classes, 1, 1).type(torch.float32)
            for i in range(0, self.n_classes):
                dice = self._dice_mask_loss(inputs[:, i], target[:, i], mask[:, i])
                class_wise_dice.append(1.0 - dice.item())
                loss += dice * weight[i]
        else:
            for i in range(0, self.n_classes):
                dice = self._dice_loss(inputs[:, i], target[:, i])
                class_wise_dice.append(1.0 - dice.item())
                loss += dice * weight[i]
        return loss / self.n_classes

def extract_and_upsample_simple(images, masks, target_size=256, gt='image'):
    """
    简洁版：提取目标区域并高质量上采样

    输入:
        images: [B, 1, 256, 256] 原图 or mask: [B, 1, 256, 256]
        masks: [B, 256, 256] 目标区域mask, 1组成128x128区域

    返回:
        zoomed_regions: [B, 1, 256, 256] 放大后的目标区域 or mask: [B, 1, 256, 256]
    """
    batch_size = images.shape[0]
    zoomed_regions = []

    for i in range(batch_size):
        img = images[i:i + 1]  # [1, 1, 256, 256]
        mask = masks[i]  # [256, 256]

        if mask.sum() == 0:
            # 无目标区域: 使用中心128x128
            region = img[:, :, 64:192, 64:192]
        else:
            # 找到目标区域边界
            non_zero = torch.nonzero(mask)
            y_min, y_max = non_zero[:, 0].min(), non_zero[:, 0].max()
            x_min, x_max = non_zero[:, 1].min(), non_zero[:, 1].max()

            # 确保区域大致为128x128
            center_y, center_x = (y_min + y_max) // 2, (x_min + x_max) // 2
            y_start = max(0, center_y - 64)
            y_end = min(256, center_y + 64)
            x_start = max(0, center_x - 64)
            x_end = min(256, center_x + 64)

            # 提取区域
            region = img[:, :, y_start:y_end, x_start:x_end]

        # 高质量上采样 (关键改进)
        if gt == 'image':
            zoomed = upsample_high_quality(region, target_size)
            zoomed_regions.append(zoomed)
        else: # 标签
            zoomed = upsample_mask_simple(region, target_size)
            zoomed_regions.append(zoomed)
    return torch.cat(zoomed_regions, dim=0)


def upsample_mask_simple(masks, target_size=256):
    """
    简洁版：高质量上采样分割标签（无伪影）

    输入:
        masks: [B, H, W] 或 [B, 1, H, W] 原始标签 (0,1,2,...)
        target_size: 目标尺寸

    返回:
        zoomed_masks: [B, target_size, target_size] 或 [B, 1, target_size, target_size]
    """
    # 关键：使用最近邻插值，保持类别标签不变
    zoomed = F.interpolate(
        masks.float(),  # 需要转为float
        size=target_size,
        mode='nearest'  # 关键：使用最近邻，避免插值产生小数标签
    )

    return zoomed.long()

def upsample_high_quality(region, target_size=256):
    """
    高质量上采样函数
    """
    current_h, current_w = region.shape[-2:]
    scale = target_size / max(current_h, current_w)

    if scale < 1.5:
        # 小倍数放大: 双线性
        upsampled = F.interpolate(
            region,
            size=target_size,
            mode='bilinear',
            align_corners=False
        )
    else:
        # 大倍数放大: 双三次 + 轻度滤波
        upsampled = F.interpolate(
            region,
            size=target_size,
            mode='bicubic',  # 比双线性质量更好
            align_corners=False
        )

    return upsampled


# 更简洁的版本（一行代码调用）
def extract_and_zoom_minimal(images, masks, target_size=256):
    """
    最简洁版本
    """
    batch_size = images.shape[0]
    results = []

    for i in range(batch_size):
        mask = masks[i]

        if mask.sum() == 0:
            # 中心区域
            region = images[i:i + 1, :, 64:192, 64:192]
        else:
            # 提取包含所有1的最小区域
            y_coords, x_coords = torch.where(mask)
            y_min, y_max = y_coords.min(), y_coords.max()
            x_min, x_max = x_coords.min(), x_coords.max()

            # 扩展到128x128
            center_y, center_x = (y_min + y_max) // 2, (x_min + x_max) // 2
            y1, y2 = max(0, center_y - 64), min(256, center_y + 64)
            x1, x2 = max(0, center_x - 64), min(256, center_x + 64)

            region = images[i:i + 1, :, y1:y2, x1:x2]

        # 高质量上采样
        zoomed = F.interpolate(
            region,
            size=target_size,
            mode='bicubic',  # 关键：使用bicubic减少伪影
            align_corners=False
        )
        results.append(zoomed)

    return torch.cat(results, dim=0)


# 批量处理版本（效率更高）
def batch_extract_and_upsample(images, masks, target_size=256):
    """
    批量处理的高效版本
    """
    batch_size = images.shape[0]

    # 1. 提取所有区域
    regions = []
    for i in range(batch_size):
        if masks[i].sum() == 0:
            region = images[i:i + 1, :, 64:192, 64:192]
        else:
            # 使用边界框提取
            y_coords, x_coords = torch.where(masks[i])
            y_center = (y_coords.min() + y_coords.max()) // 2
            x_center = (x_coords.min() + x_coords.max()) // 2

            y1, y2 = max(0, y_center - 64), min(256, y_center + 64)
            x1, x2 = max(0, x_center - 64), min(256, x_center + 64)

            region = images[i:i + 1, :, y1:y2, x1:x2]
        regions.append(region)

    # 2. 批量上采样
    regions_tensor = torch.cat(regions, dim=0)  # [B, 1, H_i, W_i]

    # 使用bicubic插值，质量最好
    zoomed = F.interpolate(
        regions_tensor,
        size=target_size,
        mode='bicubic',
        align_corners=False
    )

    return zoomed

def restore_pseudo_labels(pseudo_labels, target_masks, original_size=128):
    """
    将256x256的伪标签缩小并还原到128x128的原始目标区域

    输入:
        pseudo_labels: [B, 1, 256, 256] 或 [B, 256, 256] 模型预测的伪标签
        target_masks: [B, 256, 256] 目标区域mask, 1组成128x128区域
        original_size: 原始目标区域大小 (默认128)

    返回:
        restored_labels: [B, 256, 256] 还原到原图尺寸的伪标签
    """
    batch_size = pseudo_labels.shape[0]

    # 确保伪标签是4D [B, 1, 256, 256]
    if pseudo_labels.dim() == 4:
        pseudo_labels = pseudo_labels.squeeze(1)  # [B, 256, 256]

    restored_labels = torch.zeros_like(pseudo_labels, dtype=pseudo_labels.dtype)

    for i in range(batch_size):
        # 获取当前batch的目标区域mask
        mask = target_masks[i]  # [256, 256]

        if mask.sum() == 0:
            # 没有目标区域，直接跳过
            continue

        # 找到目标区域边界（128x128区域）
        y_coords, x_coords = torch.where(mask == 1)

        # 计算边界框
        y_min, y_max = y_coords.min().item(), y_coords.max().item() + 1
        x_min, x_max = x_coords.min().item(), x_coords.max().item() + 1

        # 确保是128x128（处理边界情况）
        h, w = y_max - y_min, x_max - x_min
        if h != original_size or w != original_size:
            # 调整到128x128，保持中心不变
            center_y = (y_min + y_max) // 2
            center_x = (x_min + x_max) // 2
            y_min = max(0, center_y - original_size // 2)
            y_max = min(256, center_y + original_size // 2)
            x_min = max(0, center_x - original_size // 2)
            x_max = min(256, center_x + original_size // 2)

        # 提取当前batch的伪标签
        pseudo = pseudo_labels[i]  # [256, 256]

        # 缩小伪标签到原始尺寸 (256->128)
        # 使用最近邻插值，保持类别标签
        pseudo_resized = F.interpolate(
            pseudo.unsqueeze(0).unsqueeze(0).float(),  # [1, 1, 256, 256]
            size=(original_size, original_size),
            mode='nearest'
        ).squeeze().long()  # [128, 128]

        # 将缩小后的伪标签放回原图对应位置
        restored_labels[i, y_min:y_max, x_min:x_max] = pseudo_resized

    return restored_labels


def restore_with_bbox(pseudo_labels, bbox_coords, original_size=128):
    """
    使用边界框坐标还原伪标签（更高效）

    输入:
        pseudo_labels: [B, 1, 256, 256] 或 [B, 256, 256]
        bbox_coords: List[Tuple] 边界框坐标列表 (y_min, y_max, x_min, x_max)
        original_size: 原始尺寸

    返回:
        restored_labels: [B, 256, 256]
    """
    batch_size = pseudo_labels.shape[0]

    if pseudo_labels.dim() == 4:
        pseudo_labels = pseudo_labels.squeeze(1)  # [B, 256, 256]

    restored_labels = torch.zeros_like(pseudo_labels, dtype=pseudo_labels.dtype)

    for i in range(batch_size):
        if bbox_coords[i] is None:
            continue

        y_min, y_max, x_min, x_max = bbox_coords[i]

        # 提取伪标签
        pseudo = pseudo_labels[i]  # [256, 256]

        # 缩小到原始尺寸
        pseudo_resized = F.interpolate(
            pseudo.unsqueeze(0).unsqueeze(0).float(),
            size=(original_size, original_size),
            mode='nearest'
        ).squeeze().long()  # [128, 128]

        # 放回原图
        restored_labels[i, y_min:y_max, x_min:x_max] = pseudo_resized

    return restored_labels


def batch_restore_pseudo_labels(pseudo_labels, target_masks, original_size=128):
    """
    批量处理的优化版本
    """
    batch_size = pseudo_labels.shape[0]

    if pseudo_labels.dim() == 4:
        pseudo_labels = pseudo_labels.squeeze(1)  # [B, 256, 256]

    # 预计算所有目标区域的边界框
    bbox_list = []
    for i in range(batch_size):
        mask = target_masks[i]
        if mask.sum() == 0:
            bbox_list.append(None)
            continue

        y_coords, x_coords = torch.where(mask == 1)
        y_min, y_max = y_coords.min().item(), y_coords.max().item() + 1
        x_min, x_max = x_coords.min().item(), x_coords.max().item() + 1

        # 调整到128x128
        if (y_max - y_min) != original_size or (x_max - x_min) != original_size:
            center_y = (y_min + y_max) // 2
            center_x = (x_min + x_max) // 2
            y_min = max(0, center_y - original_size // 2)
            y_max = min(256, center_y + original_size // 2)
            x_min = max(0, center_x - original_size // 2)
            x_max = min(256, center_x + original_size // 2)

        bbox_list.append((y_min, y_max, x_min, x_max))

    # 批量处理伪标签
    restored_labels = torch.zeros_like(pseudo_labels, dtype=pseudo_labels.dtype)

    for i, bbox in enumerate(bbox_list):
        if bbox is None:
            continue

        y_min, y_max, x_min, x_max = bbox

        # 使用向量化操作批量缩小所有通道
        pseudo_i = pseudo_labels[i:i + 1]  # [1, 256, 256]

        # 缩小伪标签
        pseudo_resized = F.interpolate(
            pseudo_i.unsqueeze(1).float(),  # [1, 1, 256, 256]
            size=(original_size, original_size),
            mode='nearest'
        ).squeeze(1).long()  # [1, 128, 128]

        # 放回原图
        restored_labels[i, y_min:y_max, x_min:x_max] = pseudo_resized[0]

    return restored_labels, bbox_list


# 最简洁版本（推荐）
def simple_restore(pseudo_labels, target_masks):
    """
    最简洁的还原函数
    假设：target_masks中的1正好组成128x128区域
    """
    batch_size = pseudo_labels.shape[0]

    # 处理维度
    if pseudo_labels.dim() == 4:
        pseudo_labels = pseudo_labels.squeeze(1)  # [B, 256, 256]

    # 创建输出
    restored = torch.zeros_like(pseudo_labels, dtype=pseudo_labels.dtype)

    for i in range(batch_size):
        # 找到128x128区域的位置
        mask = target_masks[i]
        if mask.sum() == 0:
            continue

        # 直接使用mask作为索引
        y_indices, x_indices = torch.where(mask == 1)

        # 提取对应位置的伪标签并缩小
        pseudo = pseudo_labels[i]

        # 缩小到128x128（最近邻）
        pseudo_small = F.interpolate(
            pseudo.unsqueeze(0).unsqueeze(0).float(),
            size=(128, 128),
            mode='nearest'
        ).squeeze().long()

        # 将缩小后的标签映射回mask位置
        # 需要将128x128的标签展开到对应位置
        pseudo_small_flat = pseudo_small.flatten()

        # 创建索引映射
        y_min, y_max = y_indices.min(), y_indices.max() + 1
        x_min, x_max = x_indices.min(), x_indices.max() + 1

        # 直接赋值（假设区域是连续的128x128矩形）
        restored[i, y_min:y_max, x_min:x_max] = pseudo_small

    return restored
