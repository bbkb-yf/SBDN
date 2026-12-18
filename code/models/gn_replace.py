"""Replace every BatchNorm2d with GroupNorm, copying the BN affine parameters."""
import torch
import torch.nn as nn


def _pick_groups(channels, groups=8):
    g = min(groups, channels)
    while g > 1 and channels % g != 0:
        g -= 1
    return g


def replace_bn(module, groups=8):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            channels = child.num_features
            gn = nn.GroupNorm(_pick_groups(channels, groups), channels, affine=True, eps=child.eps)
            with torch.no_grad():
                gn.weight.copy_(child.weight)
                gn.bias.copy_(child.bias)
            setattr(module, name, gn)
        else:
            replace_bn(child, groups)
    return module
