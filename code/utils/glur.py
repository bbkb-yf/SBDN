import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

def get_max_uncertainty_mask(uncertainty_map, window_size=128):
    """
    Args:
        uncertainty_map: Tensor of shape [B, 256, 256]
        window_size: int, 窗口大小
    Returns:
        mask: Tensor of shape [B, 256, 256], 最大区域为1，其余为0
    """
    B, H, W = uncertainty_map.shape
    device = uncertainty_map.device

    # 1. 增加通道维度 [B, 1, 256, 256] 以便进行卷积
    x = uncertainty_map.unsqueeze(1)

    # 2. 创建一个全为 1 的卷积核，用来计算窗口内的总和
    # 使用 F.conv2d 可以快速计算所有滑动窗口的和
    weights = torch.ones((1, 1, window_size, window_size)).to(device)

    # 计算滑动窗口总和 (Sum Pooling)
    # output size: [B, 1, H - window_size + 1, W - window_size + 1]
    sum_map = F.conv2d(x, weights, stride=1, padding=0)

    # 3. 找到每个 batch 中总和最大的位置
    # 将 H, W 展平，找到最大值的索引
    flat_sum = sum_map.view(B, -1)
    max_idx = torch.argmax(flat_sum, dim=1)

    # 计算最大值在卷积后图中的 (y, x) 坐标
    map_h = H - window_size + 1
    max_y = max_idx // map_h
    max_x = max_idx % map_h

    # 4. 生成 Mask
    mask = torch.zeros_like(uncertainty_map)
    for b in range(B):
        y_start = max_y[b].item()
        x_start = max_x[b].item()
        mask[b, y_start: y_start + window_size, x_start: x_start + window_size] = 1.0

    return mask


def apply_mask_gaussian_blur_back(image, mask, kernel_size=15, sigma=6.0):
    """
    Args:
        image: Tensor of shape [B, 1, 256, 256] (原始图像)
        mask: Tensor of shape [B, 256, 256] (之前计算出的最大不确定性区域，1为保留，0为模糊)
        kernel_size: 高斯核大小，必须是奇数 (如 11, 15, 21)
        sigma: 高斯标准差，越大越模糊
    Returns:
        blurred_image: 混合后的图像 [B, 1, 256, 256]
    """
    # 1. 确保 mask 的维度与 image 匹配 [B, 1, 256, 256]
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)

    # 2. 对整张图像应用高斯模糊
    # kernel_size 必须是奇数
    img_blurred = TF.gaussian_blur(image, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma])

    # 3. 根据 Mask 进行混合
    # mask=1 的地方用原图，mask=0 的地方用模糊图
    result = image * mask + img_blurred * (1 - mask)

    return result


def apply_mask_gaussian_blur_target(image, mask, kernel_size=11, sigma=1.5, alpha=0.4):
    """
    将 mask 区域（目标）进行轻微模糊，非目标区域保持原样。

    Args:
        image: [B, 1, 256, 256] 原始图像
        mask:  [B, 1, 256, 256] 目标区域为1，背景为0
        kernel_size: 高斯核大小 (建议 7 或 11)
        sigma: 模糊程度 (1.0~2.0 属于低强度模糊，可辨认)
        alpha: 保留原图的比例 (0.0=全模糊, 1.0=原图)。
               建议 0.3~0.5，让目标“若隐若现”。
    """
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)

    # 1. 生成模糊图像
    img_blurred = TF.gaussian_blur(image, [kernel_size, kernel_size], [sigma, sigma])

    # 2. 对模糊区域进行“软化”处理
    # 混合公式：目标区域 = 原图 * alpha + 模糊图 * (1 - alpha)
    # 这样即使在模糊区，模型也能看到目标的轮廓和部分纹理
    target_zone_processed = alpha * image + (1 - alpha) * img_blurred

    # 3. 组合图像
    # 在 mask=1 的地方使用处理后的目标，在 mask=0 的地方保持原图
    output = target_zone_processed * mask + image * (1 - mask)

    return output

def apply_cutmix_target(img, label, target_mask, label_mask=None):
    """
    img: [B, C, 256, 256]
    label: [B, 256, 256] (包含有标注的GT和无标注的伪标签)
    target_mask: [B, 256, 256] (1代表感兴趣区域，支持软mask用于图像混合)
    label_mask: [B, 256, 256] (可选，用于标签混合的硬mask，不传则用target_mask)
    """
    B = img.shape[0]
    q = B // 4

    # 1. 生成配对索引 idx
    # 目标顺序: [Q2, Q1, Q4, Q3]
    idx = torch.arange(B).to(img.device)
    # 标注数据内部交换索引
    idx[0:q] = torch.arange(q, 2 * q)
    idx[q:2 * q] = torch.arange(0, q)
    # 无标注数据内部交换索引
    idx[2 * q:3 * q] = torch.arange(3 * q, 4 * q)
    idx[3 * q:4 * q] = torch.arange(2 * q, 3 * q)

    # 2. 图像混合 (支持软mask，平滑边界)
    m = target_mask.unsqueeze(1).float()
    img_mixed = img * (1 - m) + img[idx] * m

    # 3. 标签混合 (用硬mask，保持整数类别)
    if label_mask is None:
        label_mask = target_mask
    label_mixed = label * (1 - label_mask) + label[idx] * label_mask

    return img_mixed, label_mixed


def apply_cutmix_half_swap(img, label, target_mask):
    """
    前一半与后一半进行交换的CutMix实现

    img: [B, C, 256, 256]
    label: [B, 256, 256]
    target_mask: [B, 256, 256] (1代表128x128的感兴趣区域)
    """
    B = img.shape[0]
    half = B // 2

    # 1. 生成配对索引：前一半与后一半交换
    idx = torch.arange(B).to(img.device)
    idx[0:half] = torch.arange(half, B)
    idx[half:B] = torch.arange(0, half)

    # 2. 准备Mask (增加Channel维度)
    m = target_mask.unsqueeze(1).float()

    # 3. 像素和标签交换
    img_mixed = img * (1 - m) + img[idx] * m
    label_mixed = label * (1 - target_mask) + label[idx] * target_mask

    return img_mixed, label_mixed
def apply_cutmix_background(img, label, target_mask):
    """
    img: [B, C, 256, 256]
    label: [B, 256, 256]
    target_mask: [B, 256, 256] -> 1 代表当前图要保留的核心区域 (128x128)
    """
    B = img.shape[0]
    q = B // 4

    # 1. 生成配对索引 idx (逻辑不变: Q1<->Q2, Q3<->Q4)
    idx = torch.arange(B).to(img.device)
    idx[0:q], idx[q:2*q] = torch.arange(q, 2*q), torch.arange(0, q)
    idx[2*q:3*q], idx[3*q:4*q] = torch.arange(3*q, 4*q), torch.arange(2*q, 3*q)

    # 2. 准备 Mask
    m = target_mask.unsqueeze(1).float() # [B, 1, 256, 256]

    # 3. 执行“背景替换”
    # img * m: 保留当前图的核心区域 (128x128)
    # img[idx] * (1 - m): 换上配对图的背景区域
    img_mixed = img * m + img[idx] * (1 - m)

    # 标签同步：核心区用自己的，背景区用人家的
    label_mixed = label * target_mask + label[idx] * (1 - target_mask)

    return img_mixed, label_mixed

def get_bbox_topleft(mask):
    """
    输入 mask [B, 256, 256]，返回每张图 1 区域的左上角坐标 (y, x)
    """
    B = mask.shape[0]
    coords = []
    for i in range(B):
        # 寻找 mask 中值为 1 的所有索引
        nonzero = torch.nonzero(mask[i])
        if nonzero.size(0) == 0:
            coords.append((0, 0))  # 兜底逻辑
        else:
            y_min = nonzero[:, 0].min()
            x_min = nonzero[:, 1].min()
            coords.append((y_min.item(), x_min.item()))
    return coords


def apply_move_cutmix_single_mask(img, label, target_mask):
    """
    target_mask: [B, 256, 256], 包含了整个 batch 每张图对应的 128x128 区域
    """
    B = img.shape[0]
    q = B // 4
    W = 128  # 固定的窗口大小

    # 1. 生成交换索引 (前一半内互换，后一半内互换)
    idx = torch.arange(B).to(img.device)
    # Labeled: Q1 <-> Q2
    idx[0:q], idx[q:2 * q] = torch.arange(q, 2 * q), torch.arange(0, q)
    # Unlabeled: Q3 <-> Q4
    idx[2 * q:3 * q], idx[3 * q:4 * q] = torch.arange(3 * q, 4 * q), torch.arange(2 * q, 3 * q)

    # 2. 获取 batch 中每一张图 mask 区域的起始坐标
    # coords[i] 表示第 i 张图那个 128x128 块在什么位置
    coords = get_bbox_topleft(target_mask)

    new_img = img.clone()
    new_label = label.clone()

    # 3. 执行搬运
    for i in range(B):
        pair_idx = idx[i].item()

        # 粘贴的目标位置 (当前图 i 的 mask 区域)
        y_dst, x_dst = coords[i]
        # 剪切的来源位置 (配对图 pair_idx 的 mask 区域)
        y_src, x_src = coords[pair_idx]

        # 确保切片不越界
        y_dst_e, x_dst_e = min(y_dst + W, 256), min(x_dst + W, 256)
        y_src_e, x_src_e = min(y_src + W, 256), min(x_src + W, 256)

        # 为了防止 y_dst_e - y_dst 不等于 y_src_e - y_src (由于边界截断)
        # 我们取最小的实际宽度和高度，保证形状严格匹配
        real_h = min(y_dst_e - y_dst, y_src_e - y_src)
        real_w = min(x_dst_e - x_dst, x_src_e - x_src)

        # 核心：将配对图 src 区域的内容，搬运到当前图 dst 区域的位置
        new_img[i, :, y_dst:y_dst + real_h, x_dst:x_dst + real_w] = \
            img[pair_idx, :, y_src:y_src + real_h, x_src:x_src + real_w]

        # 修正后
        new_label[i, y_dst:y_dst + real_h, x_dst:x_dst + real_w] = \
            label[pair_idx, y_src:y_src + real_h, x_src:x_src + real_w]  # 使用源坐标

    return new_img, new_label

