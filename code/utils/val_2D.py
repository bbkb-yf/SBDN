import os
import random

import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom
import torch.nn.functional as F
from torchvision.utils import save_image
from utils import compute_uncertainty_heatmap
from utils.segmentation_metrics import binary_metrics


def calculate_metric_percase_promise(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        return dice
    else:
        return 0

def calculate_metric_percase(pred, gt):
    dice, _, hd95, _ = binary_metrics(pred, gt)
    return dice, hd95

def test_single_volume(image, label, net, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().detach(
    ).numpy(), label.squeeze(0).cpu().detach().numpy()
    prediction = np.zeros_like(label)
    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        x, y = slice.shape[0], slice.shape[1]
        slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)
        input = torch.from_numpy(slice).unsqueeze(
            0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            out = torch.argmax(torch.softmax(
                net(input), dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
            prediction[ind] = pred
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(
            prediction == i, label == i))
    return metric_list

def test_single_volume_BNN(image, label, net1, net2, classes, patch_size=[256, 256], sample_num=10):
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    prediction = np.zeros_like(label)

    net1.eval()
    net2.eval()

    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        x, y = slice.shape[0], slice.shape[1]
        # 缩放到固定大小
        slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)
        input_tensor = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()

        with torch.no_grad():
            # 收集两个网络的多次softmax输出
            out_list1 = []
            out_list2 = []
            for _ in range(sample_num):
                out1 = net1(input_tensor, sample=True)   # 需网络支持sample参数
                out2 = net2(input_tensor, sample=True)
                out_list1.append(torch.softmax(out1, dim=1))
                out_list2.append(torch.softmax(out2, dim=1))

            # 平均概率
            prob_avg1 = torch.mean(torch.stack(out_list1), dim=0)
            prob_avg2 = torch.mean(torch.stack(out_list2), dim=0)

            # 计算不确定性（需已有函数 compute_uncertainty_heatmap）
            uc_map1 = compute_uncertainty_heatmap(out_list1)  # 返回 [H, W] 或 [1, H, W]
            uc_map2 = compute_uncertainty_heatmap(out_list2)

            # 按像素选择不确定性较小的模型
            mask1 = uc_map1 <= uc_map2
            mask2 = ~mask1

            # 获取各模型的argmax
            pred1 = torch.argmax(prob_avg1, dim=1)   # [1, H, W]
            pred2 = torch.argmax(prob_avg2, dim=1)

            # 融合
            out = mask1 * pred1 + mask2 * pred2
            out = out.squeeze(0).cpu().detach().numpy()

            # 缩放回原始尺寸
            pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
            prediction[ind] = pred

    # 计算每个类别的指标
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == i, label == i))
    return metric_list

def test_single_volume_promise(image, label, net, classes):
    image = image.squeeze(0).cpu().detach().numpy()
    label = label.squeeze(0).cpu().detach().numpy()
    prediction = np.zeros_like(label)
    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            out = torch.argmax(torch.softmax(net(input), dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            prediction[ind] = out
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase_promise(prediction == i, label == i))
    return metric_list


def test_single_volume_ds(image, label, net, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().detach(
    ).numpy(), label.squeeze(0).cpu().detach().numpy()
    prediction = np.zeros_like(label)
    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        x, y = slice.shape[0], slice.shape[1]
        slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)
        input = torch.from_numpy(slice).unsqueeze(
            0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            output_main, _, _, _ = net(input)
            out = torch.argmax(torch.softmax(
                output_main, dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
            prediction[ind] = pred
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(
            prediction == i, label == i))
    return metric_list
