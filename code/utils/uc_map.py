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
    plt.savefig(save_path, bbox_inches='tight', dpi=100, pad_inches=0.1)
    plt.close('all')


# 示例使用
if __name__ == "__main__":
    # 设置随机种子以确保可重复性
    torch.manual_seed(42)

    # 模拟3个预测结果，每个形状为 [batch_size=2, num_classes=3, h=64, w=64]
    batch_size, num_classes, h, w = 2, 3, 64, 64
    img = torch.rand(batch_size, 3, h, w)
    lb = torch.zeros(batch_size, h, w)
    # 创建3个相似的但略有不同的预测结果
    pred1 = torch.randn(batch_size, num_classes, h, w).softmax(dim=1)  # 应用softmax模拟概率
    pred2 = pred1 + 0.1 * torch.randn_like(pred1)  # 添加一些噪声
    pred3 = pred1 + 0.15 * torch.randn_like(pred1)  # 添加更多噪声
    print(pred1.shape)
    predictions_list = [pred1, pred2, pred3]

    # 计算不确定性热图
    uncertainty_maps = compute_uncertainty_heatmap(
        predictions_list,
        reduction='mean',  # 对类别维度取平均
        temperature=0.7  # 调整对比度
    )
    # 有标签和预测结果的情况
    save_heatmap(uncertainty_maps, img, "result1.png",
                 gt_label=lb, pred_label=lb)

    # 只有标签的情况
    save_heatmap(uncertainty_maps, img, "result2.png",
                 gt_label=lb)

    # 只有预测结果的情况
    save_heatmap(uncertainty_maps, img, "result3.png",
                 pred_label=lb)

    # 都没有的情况（保持原有功能）
    save_heatmap(uncertainty_maps, img, "result4.png")
    # # 标准化热图
    # normalized_heatmaps = torch.stack([normalize_heatmap(heatmap, method='percentile')
    #                                    for heatmap in uncertainty_maps])
    #
    # # 创建模拟的原始图像（仅用于演示叠加效果）
    # original_images = torch.rand(batch_size, 3, h, w)  # 随机RGB图像
    #
    # # 保存单个热图示例
    # save_heatmap(normalized_heatmaps[0], original_images[0],
    #              'single_heatmap.png',
    #              title="Sample Uncertainty Heatmap",
    #              overlay=True, alpha=0.6)
    #
    # print("所有热图已生成并保存完成！")