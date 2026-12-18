import random

import math
import torchvision.transforms as T
import torch

def strong_augmentation(img_tensor):
    device = img_tensor.device
    aug_list = T.Compose([
        T.ColorJitter(0.8, 0.8, 0.8, 0.2)
        # T.RandomApply([T.ColorJitter(brightness=0.8)], p=0.8),
        # T.RandomApply([T.ColorJitter(contrast=0.8)], p=0.8),
        # T.RandomGrayscale(p=0.2),  # 针对多通道图像
    ])

    img_aug = aug_list(img_tensor)

    if torch.rand(1) > 0.5:
        noise = torch.randn_like(img_aug) * 0.02
        img_aug = img_aug + noise

    return img_aug.detach()

def strong_augmentation_weak(img_tensor):
    device = img_tensor.device
    aug_list = T.Compose([
        T.ColorJitter(0.3, 0.3, 0.3, 0.1)
        # T.RandomApply([T.ColorJitter(brightness=0.8)], p=0.8),
        # T.RandomApply([T.ColorJitter(contrast=0.8)], p=0.8),
        # T.RandomGrayscale(p=0.2),  # 针对多通道图像
    ])

    img_aug = aug_list(img_tensor)

    if torch.rand(1) > 0.5:
        noise = torch.randn_like(img_aug) * 0.005
        img_aug = img_aug + noise

    return img_aug.detach()


def cutout_gray_batch_pair(img1, img2, mask, p=0.5, size_min=0.02, size_max=0.4, ratio_1=0.3, ratio_2=1 / 0.3,
                           value_min=0, value_max=1, pixel_level=True):
    if random.random() >= p:
        return img1, img2, mask

    # 克隆避免修改原tensor
    img1 = img1.clone()
    img2 = img2.clone()
    mask = mask.clone()

    batch_size, _, h, w = img1.shape
    total_pixels = h * w

    # 处理mask格式
    original_mask_shape = mask.shape
    if mask.dim() == 3:  # [batch, h, w]
        mask = mask.unsqueeze(1)

    # 为每个样本生成随机参数（所有图像共享相同的擦除区域）
    batch_erase_h = []
    batch_erase_w = []
    batch_x = []
    batch_y = []
    batch_values1 = []  # 为img1存储填充值
    batch_values2 = []  # 为img2存储填充值

    for b in range(batch_size):
        while True:
            size = random.uniform(size_min, size_max) * total_pixels
            ratio = random.uniform(ratio_1, ratio_2)
            erase_h = int(math.sqrt(size / ratio))
            erase_w = int(math.sqrt(size * ratio))
            y = random.randint(0, h - 1)
            x = random.randint(0, w - 1)

            if x + erase_w <= w and y + erase_h <= h:
                batch_erase_h.append(erase_h)
                batch_erase_w.append(erase_w)
                batch_x.append(x)
                batch_y.append(y)

                # 为两个图像分别生成填充值
                if pixel_level:
                    # img1的填充值
                    if img1.dtype in [torch.long, torch.int, torch.int32, torch.int64]:
                        value1 = torch.randint(value_min, value_max + 1, (erase_h, erase_w),
                                               dtype=img1.dtype, device=img1.device)
                    else:
                        value1 = torch.empty(erase_h, erase_w, dtype=img1.dtype, device=img1.device)
                        value1.uniform_(value_min, value_max)
                    batch_values1.append(value1)

                    # img2的填充值（可以独立生成，也可以与img1相同）
                    if img2.dtype in [torch.long, torch.int, torch.int32, torch.int64]:
                        value2 = torch.randint(value_min, value_max + 1, (erase_h, erase_w),
                                               dtype=img2.dtype, device=img2.device)
                    else:
                        value2 = torch.empty(erase_h, erase_w, dtype=img2.dtype, device=img2.device)
                        value2.uniform_(value_min, value_max)
                    batch_values2.append(value2)
                else:
                    # 单一值
                    if img1.dtype in [torch.long, torch.int, torch.int32, torch.int64]:
                        value1 = random.randint(value_min, value_max)
                    else:
                        value1 = random.uniform(value_min, value_max)

                    if img2.dtype in [torch.long, torch.int, torch.int32, torch.int64]:
                        value2 = random.randint(value_min, value_max)
                    else:
                        value2 = random.uniform(value_min, value_max)

                    batch_values1.append(value1)
                    batch_values2.append(value2)

                break

    # 批量应用cutout到两个图像和掩码
    for b in range(batch_size):
        erase_h, erase_w = batch_erase_h[b], batch_erase_w[b]
        x, y = batch_x[b], batch_y[b]

        # 应用到img1
        if pixel_level:
            img1[b, 0, y:y + erase_h, x:x + erase_w] = batch_values1[b]
        else:
            img1[b, 0, y:y + erase_h, x:x + erase_w] = batch_values1[b]

        # 应用到img2（相同位置，可能不同的填充值）
        if pixel_level:
            img2[b, 0, y:y + erase_h, x:x + erase_w] = batch_values2[b]
        else:
            img2[b, 0, y:y + erase_h, x:x + erase_w] = batch_values2[b]

        # 应用到掩码（两个图像共享相同的掩码擦除区域）
        if mask.dtype == torch.bool:
            mask[b, 0, y:y + erase_h, x:x + erase_w] = False
        elif mask.dtype in [torch.long, torch.int, torch.int32, torch.int64]:
            mask[b, 0, y:y + erase_h, x:x + erase_w] = 0
        else:
            mask[b, 0, y:y + erase_h, x:x + erase_w] = 0.0

    # 恢复mask的原始形状
    if len(original_mask_shape) == 3:
        mask = mask.squeeze(1)

    return img1, img2, mask
