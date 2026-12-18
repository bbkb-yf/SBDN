import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
from PIL import Image
import torch
import matplotlib.pyplot as plt
import numpy as np
import os
from torchvision.utils import make_grid
import cv2


def compute_uncertainty_heatmap(predictions_list, reduction='mean', temperature=1.0):
    """
    计算多个预测结果的方差热图

    参数:
    - predictions_list: 包含多个预测结果的列表，每个形状为 [batch_size, num_classes, h, w]
    - reduction: 对类别维度的降维方式，'mean'或'max'
    - temperature: 温度参数，用于调整热图对比度

    返回:
    - uncertainty_maps: 不确定性热图，形状为 [batch_size, h, w]
    """
    # 将预测列表堆叠为张量 [num_predictions, batch_size, num_classes, h, w]
    predictions = torch.stack(predictions_list)
    num_predictions = predictions.shape[0]

    # 计算方差沿着第一个维度（不同预测之间）
    variance = torch.var(predictions, dim=0, unbiased=True)  # 形状: [batch_size, num_classes, h, w]

    # 对类别维度进行降维
    if reduction == 'mean':
        uncertainty = variance.mean(dim=1)  # 对类别维度取平均
    elif reduction == 'max':
        uncertainty = variance.max(dim=1)[0]  # 对类别维度取最大值
    else:
        raise ValueError("reduction 必须是 'mean' 或 'max'")

    # 应用温度参数调整对比度
    if temperature != 1.0:
        uncertainty = torch.pow(uncertainty, temperature)

    return uncertainty


def normalize_heatmap(heatmap, method='minmax'):
    """
    标准化热图到[0,1]范围

    参数:
    - heatmap: 输入热图
    - method: 标准化方法，'minmax'或'percentile'

    返回:
    - normalized_heatmap: 标准化后的热图
    """
    if method == 'minmax':
        # 最小-最大标准化
        min_val = heatmap.min()
        max_val = heatmap.max()
        if max_val - min_val > 1e-8:
            normalized = (heatmap - min_val) / (max_val - min_val)
        else:
            normalized = torch.zeros_like(heatmap)
    elif method == 'percentile':
        # 百分位标准化（减少异常值影响）
        p_low = torch.quantile(heatmap, 0.02)
        p_high = torch.quantile(heatmap, 0.98)
        if p_high - p_low > 1e-8:
            normalized = (heatmap - p_low) / (p_high - p_low)
            normalized = torch.clamp(normalized, 0, 1)
        else:
            normalized = torch.zeros_like(heatmap)
    else:
        raise ValueError("method 必须是 'minmax' 或 'percentile'")

    return normalized


def save_heatmap(heatmap, original_image=None, save_path='heatmap.png',
                 title="Uncertainty Analysis", overlay=False, alpha=0.5,
                 gt_label=None, pred_label=None, witch=0):
    """
    保存热图和相关对比图像到本地

    参数:
    - heatmap: 热图数据，形状为 [h, w] 或 [batch_size, h, w]
    - original_image: 原始图像（可选），用于叠加显示
    - save_path: 保存路径
    - title: 图像标题
    - overlay: 是否与原始图像叠加显示
    - alpha: 叠加透明度
    - gt_label: 真实标签，形状为 [h, w] 的整数数组（0-4）
    - pred_label: 预测结果，形状为 [h, w] 的整数数组（0-4）
    """
    # 确保热图是2D的
    if heatmap.dim() == 3:
        heatmap = heatmap[witch]  # 如果是批量数据，取第一个

    # 转换为numpy数组
    heatmap_np = heatmap.cpu().numpy() if torch.is_tensor(heatmap) else heatmap

    # 准备原始图像
    original_display = None
    if original_image is not None:
        if torch.is_tensor(original_image):
            original_image = original_image.cpu().numpy()

        # 如果原始图像是批量数据，取第一个
        if original_image.ndim == 4:
            original_image = original_image[witch]

        # 如果原始图像有通道维度，转换为HWC格式
        if original_image.shape[0] in [1, 3]:  # CHW格式
            original_display = np.transpose(original_image, (1, 2, 0))
            if original_display.shape[2] == 1:  # 单通道转3通道
                original_display = np.repeat(original_display, 3, axis=2)
        else:
            original_display = original_image

    # 创建图像和子图
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    try:
        label_cmap = plt.colormaps['tab10']
    except AttributeError:
        label_cmap = plt.cm.get_cmap('tab10')

    label_norm = plt.Normalize(vmin=0, vmax=4)

    # 第一列：原图
    if original_display is not None:
        axes[0].imshow(original_display)
        axes[0].set_title("Original Image")
    else:
        axes[0].text(0.5, 0.5, "No Image", ha='center', va='center',
                     transform=axes[0].transAxes, fontsize=12)
        axes[0].set_title("Original Image (None)")
    axes[0].axis('off')

    # 第二列：热力图叠加
    if original_display is not None and overlay:
        axes[1].imshow(original_display)
        im2 = axes[1].imshow(heatmap_np, cmap='jet', alpha=alpha)
        axes[1].set_title("Uncertainty Heatmap (Overlay)")
        # 添加颜色条
        plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    else:
        im2 = axes[1].imshow(heatmap_np, cmap='jet')
        axes[1].set_title("Uncertainty Heatmap")
        # 添加颜色条
        plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].axis('off')

    # 第三列：标签
    if gt_label is not None:
        # 处理标签数据
        if torch.is_tensor(gt_label):
            gt_label = gt_label.cpu().numpy()

        if gt_label.ndim == 3:
            gt_label = gt_label[witch]  # 如果是批量数据，取第一个

        # 确保标签是整数
        gt_label = gt_label.astype(np.int32)

        im3 = axes[2].imshow(gt_label, cmap=label_cmap, norm=label_norm)
        axes[2].set_title("Ground Truth Label")
        # 添加离散颜色条
        cbar = plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04,
                            ticks=[0, 1, 2, 3, 4])
        cbar.set_ticklabels(['0', '1', '2', '3', '4'])
    else:
        axes[2].text(0.5, 0.5, "No Label", ha='center', va='center',
                     transform=axes[2].transAxes, fontsize=12)
        axes[2].set_title("Ground Truth (None)")
    axes[2].axis('off')

    # 第四列：预测结果
    if pred_label is not None:
        # 处理预测数据
        if torch.is_tensor(pred_label):
            pred_label = pred_label.cpu().numpy()

        if pred_label.ndim == 3:
            pred_label = pred_label[witch]  # 如果是批量数据，取第一个

        # 确保预测结果是整数
        pred_label = pred_label.astype(np.int32)

        im4 = axes[3].imshow(pred_label, cmap=label_cmap, norm=label_norm)
        axes[3].set_title("Prediction Result")
        # 添加离散颜色条
        cbar = plt.colorbar(im4, ax=axes[3], fraction=0.046, pad=0.04,
                            ticks=[0, 1, 2, 3, 4])
        cbar.set_ticklabels(['0', '1', '2', '3', '4'])
    else:
        axes[3].text(0.5, 0.5, "No Prediction", ha='center', va='center',
                     transform=axes[3].transAxes, fontsize=12)
        axes[3].set_title("Prediction (None)")
    axes[3].axis('off')

    # 设置总标题
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()

    # 确保目录存在
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)

    # 保存图像
    plt.savefig(save_path, bbox_inches='tight', dpi=300, pad_inches=0.1)
    plt.close()
def save_simple_visualization(img, true_mask, pred_mask, save_path, class_colors=None):
    """
    保存三张图：
    1. 原始图片
    2. 原始图片 + 真值掩码
    3. 原始图片 + 预测掩码

    支持单通道和RGB图片
    """
    # 默认颜色
    if class_colors is None:
        class_colors = [
            [0, 0, 0],  # 背景 - 黑色
            [255, 0, 0],  # 类别1 - 红色
            [0, 255, 0],  # 类别2 - 绿色
            [0, 0, 255],  # 类别3 - 蓝色
            [255, 255, 0]  # 类别4 - 黄色
        ]

    # 转换到numpy
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    if isinstance(true_mask, torch.Tensor):
        true_mask = true_mask.detach().cpu().numpy()
    if isinstance(pred_mask, torch.Tensor):
        pred_mask = pred_mask.detach().cpu().numpy()

    # 处理图片维度
    def process_image(image):
        """处理图片，确保是3通道 (H, W, 3)"""
        # 移除批次维度
        if len(image.shape) == 4:  # (B, C, H, W)
            image = image[0]

        # 转置通道
        if len(image.shape) == 3 and image.shape[0] in [1, 3, 4]:  # (C, H, W)
            image = image.transpose(1, 2, 0)  # (H, W, C)

        # 如果是单通道，转为3通道
        if len(image.shape) == 2:  # (H, W)
            image = np.stack([image, image, image], axis=-1)  # (H, W, 3)
        elif image.shape[-1] == 1:  # (H, W, 1)
            image = np.repeat(image, 3, axis=-1)  # (H, W, 3)

        # 归一化到0-255
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)

        return image

    # 处理掩码维度
    def process_mask(mask):
        """处理掩码，确保是2D (H, W)"""
        # 移除批次维度
        if len(mask.shape) == 4:  # (B, C, H, W)
            mask = mask[0]

        # 处理通道维度
        if len(mask.shape) == 3:
            if mask.shape[0] in [1, 3, 4]:  # (C, H, W)
                mask = mask.transpose(1, 2, 0)  # (H, W, C)

            if len(mask.shape) == 3:
                if mask.shape[2] == 1:  # (H, W, 1)
                    mask = mask[:, :, 0]  # (H, W)
                else:
                    # 如果是多通道预测，取argmax
                    mask = np.argmax(mask, axis=2)  # (H, W)

        # 确保是2D
        mask = mask.squeeze()

        if len(mask.shape) != 2:
            raise ValueError(f"Mask should be 2D, but got shape {mask.shape}")

        return mask.astype(np.uint8)

    # 处理输入
    img_processed = process_image(img)
    true_mask_processed = process_mask(true_mask)
    pred_mask_processed = process_mask(pred_mask)

    # 创建叠加函数
    def overlay_mask(image, mask, colors, alpha=0.5):
        """创建叠加图"""
        # 确保image是3通道
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError(f"Image should be (H, W, 3), but got shape {image.shape}")

        # 确保mask是2D
        if len(mask.shape) != 2:
            raise ValueError(f"Mask should be 2D, but got shape {mask.shape}")

        # 确保尺寸匹配
        if image.shape[:2] != mask.shape:
            raise ValueError(f"Image shape {image.shape[:2]} doesn't match mask shape {mask.shape}")

        overlay = image.copy().astype(np.float32)

        for class_idx in range(1, min(5, len(colors))):  # 处理4个类别
            mask_class = mask == class_idx
            if mask_class.any():
                color = np.array(colors[class_idx], dtype=np.float32)

                # 对每个像素应用叠加
                for c in range(3):  # RGB通道
                    overlay_channel = overlay[:, :, c]
                    overlay_channel[mask_class] = (
                            overlay_channel[mask_class] * (1 - alpha) +
                            color[c] * alpha
                    )
                    overlay[:, :, c] = overlay_channel

        return overlay.astype(np.uint8)

    # 创建子图
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. 原始图片
    axes[0].imshow(img_processed)
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    # 2. 原始图片 + 真值掩码
    try:
        true_overlay = overlay_mask(img_processed, true_mask_processed, class_colors, alpha=0.6)
        axes[1].imshow(true_overlay)
        axes[1].set_title('Image + Ground Truth', fontsize=12, fontweight='bold')
    except Exception as e:
        print(f"Error creating true overlay: {e}")
        axes[1].text(0.5, 0.5, 'Error', ha='center', va='center', transform=axes[1].transAxes)
    axes[1].axis('off')

    # 3. 原始图片 + 预测掩码
    try:
        pred_overlay = overlay_mask(img_processed, pred_mask_processed, class_colors, alpha=0.6)
        axes[2].imshow(pred_overlay)
        axes[2].set_title('Image + Prediction', fontsize=12, fontweight='bold')
    except Exception as e:
        print(f"Error creating pred overlay: {e}")
        axes[2].text(0.5, 0.5, 'Error', ha='center', va='center', transform=axes[2].transAxes)
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def medical_labels_to_colormap(labels, dataset='acdc'):
    """
    医学图像分割常用颜色方案

    参数:
        labels: [B, H, W] 或 [B, 1, H, W]
        dataset: 数据集名称，决定颜色方案
    """
    if labels.dim() == 4:
        labels = labels.squeeze(1)

    B, H, W = labels.shape

    # ACDC心脏分割颜色方案
    if dataset.lower() == 'acdc':
        colors = torch.tensor([
            [0, 0, 0],  # 0: 背景 - 黑色
            [255, 0, 0],  # 1: 右心室 - 红色
            [0, 255, 0],  # 2: 心肌 - 绿色
            [0, 0, 255],  # 3: 左心室 - 蓝色
        ], dtype=torch.float32) / 255.0

    # 前列腺分割颜色方案
    elif dataset.lower() == 'prostate':
        colors = torch.tensor([
            [0, 0, 0],  # 0: 背景
            [255, 0, 0],  # 1: 外周带
            [0, 255, 0],  # 2: 中央腺体
            [255, 255, 0],  # 3: 肿瘤
        ], dtype=torch.float32) / 255.0

    # 脑肿瘤分割颜色方案
    elif dataset.lower() == 'brats':
        colors = torch.tensor([
            [0, 0, 0],  # 0: 背景
            [255, 0, 0],  # 1: 坏死
            [0, 255, 0],  # 2: 水肿
            [0, 0, 255],  # 3: 增强肿瘤
            [255, 255, 0],  # 4: 非增强肿瘤
        ], dtype=torch.float32) / 255.0

    else:
        # 默认颜色方案
        colors = torch.tensor([
            [0, 0, 0],  # 0: 黑色
            [255, 0, 0],  # 1: 红色
            [0, 255, 0],  # 2: 绿色
            [0, 0, 255],  # 3: 蓝色
            [255, 255, 0],  # 4: 黄色
            [255, 0, 255],  # 5: 紫色
            [0, 255, 255],  # 6: 青色
        ], dtype=torch.float32) / 255.0

    # 确保设备一致
    device = labels.device
    colors = colors.to(device)

    # 创建彩色图
    num_classes = colors.shape[0]
    colored = torch.zeros(B, 3, H, W, device=device)

    for c in range(num_classes):
        mask = (labels == c)
        mask_expanded = mask.unsqueeze(1)  # [B, 1, H, W]
        color = colors[c].view(1, 3, 1, 1)  # [1, 3, 1, 1]

        colored = torch.where(mask_expanded, color, colored)

    return colored

def save_pic(image1, image2, gt_mask, pred_mask, save_path=None, alpha=0.5):
    """
    创建叠加图像：原图 + mask覆盖

    参数：
    - alpha: mask的透明度
    """
    # 数据转换
    if isinstance(image1, torch.Tensor):
        image1 = image1.detach().cpu().numpy()
    if image2 is not None and isinstance(image2, torch.Tensor):
        image2 = image2.detach().cpu().numpy()
    if isinstance(gt_mask, torch.Tensor):
        gt_mask = gt_mask.detach().cpu().numpy()
    if isinstance(pred_mask, torch.Tensor):
        pred_mask = pred_mask.detach().cpu().numpy()

    # 处理形状
    if image1.ndim == 3 and image1.shape[0] == 1:
        image1 = image1[0]
    if image2 is not None and image2.ndim == 3 and image2.shape[0] == 1:
        image2 = image2[0]

    # 将灰度图转换为RGB以便叠加颜色
    def gray_to_rgb(img):
        if img.ndim == 2:
            return np.stack([img, img, img], axis=-1)
        return img

    # 定义颜色映射
    color_map = {
        0: [0, 0, 0],  # 背景 - 黑色
        1: [1, 0, 0],  # 类别1 - 红色
        2: [0, 1, 0],  # 类别2 - 绿色
        3: [0, 0, 1],  # 类别3 - 蓝色
        4: [1, 1, 0]  # 类别4 - 黄色
    }

    # 创建叠加图像
    def overlay_image_mask(image, mask, alpha=0.5):
        # 将灰度图转为RGB
        img_rgb = gray_to_rgb(image)

        # 创建彩色mask
        mask_rgb = np.zeros_like(img_rgb)
        for class_id, color in color_map.items():
            mask_rgb[mask == class_id] = color

        # 叠加
        overlayed = img_rgb * (1 - alpha) + mask_rgb * alpha
        return np.clip(overlayed, 0, 1)

    # 创建4个子图
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes.ravel()

    # 1. 原图1
    axes[0].imshow(image1, cmap='gray')
    axes[0].set_title('Original Image 1')
    axes[0].axis('off')

    # 2. 原图2（如果有）
    if image2 is not None:
        axes[1].imshow(image2, cmap='gray')
        axes[1].set_title('Original Image 2')
    else:
        axes[1].imshow(np.zeros_like(image1), cmap='gray')
        axes[1].set_title('No Image 2')
    axes[1].axis('off')

    # 3. 原图1 + 真实标签叠加
    if gt_mask is not None:
        overlay_gt = overlay_image_mask(image1, gt_mask, alpha)
        axes[2].imshow(overlay_gt)
        axes[2].set_title(f'Image1 + GT (alpha={alpha})')
    else:
        axes[2].imshow(image1, cmap='gray')
        axes[2].set_title('Image1 (No GT)')
    axes[2].axis('off')

    # 4. 原图1 + 预测结果叠加
    overlay_pred = overlay_image_mask(image1, pred_mask, alpha)
    axes[3].imshow(overlay_pred)
    axes[3].set_title(f'Image1 + Prediction (alpha={alpha})')
    axes[3].axis('off')

    # 添加图例
    legend_patches = [
        plt.Rectangle((0, 0), 1, 1, color='black', label='Background'),
        plt.Rectangle((0, 0), 1, 1, color='red', label='Class 1'),
        plt.Rectangle((0, 0), 1, 1, color='green', label='Class 2'),
        plt.Rectangle((0, 0), 1, 1, color='blue', label='Class 3'),
        plt.Rectangle((0, 0), 1, 1, color='yellow', label='Class 4'),
    ]

    fig.legend(handles=legend_patches, loc='lower center',
               ncol=3, bbox_to_anchor=(0.5, -0.05))

    plt.tight_layout()


    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close('all')
