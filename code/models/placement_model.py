"""Student-t BNN placement ablations built on the archived paper model.

Only Conv2d layers on the segmentation path change. BatchNorm, dropout,
bilinear upsampling and the unused contrastive heads retain baseline behavior.
"""
import torch
from torch import nn
from models.unet.UnetBNNStu import UNetBNN_2d
from models.unet.BBB_stu.conv2d_stu import BBBConv2d


PLACEMENTS = ('decoder_last_two', 'decoder_last', 'decoder_all', 'network_all')


class DeterministicConv2d(nn.Conv2d):
    """Accept the historical Bayesian block's sample argument after removal."""
    def forward(self, x, sample=False):
        return super().forward(x)


class SamplingConv2d(BBBConv2d):
    """Propagate explicit inference sampling through ordinary Sequential blocks."""
    ablation_sample = False

    def forward(self, x, sample=False):
        return super().forward(x, sample=sample or self.ablation_sample)


def wants_bayesian(name, placement):
    if placement == 'network_all':
        return name.startswith(('encoder.', 'decoder.'))
    if placement == 'decoder_all':
        return name.startswith('decoder.')
    blocks = ('up4',) if placement == 'decoder_last' else ('up3', 'up4')
    return any(name.startswith('decoder.' + block + '.conv.') for block in blocks)


class PlacementUNet(UNetBNN_2d):
    def __init__(self, placement, in_chns=1, class_num=4):
        if placement not in PLACEMENTS:
            raise ValueError(placement)
        super().__init__(in_chns, class_num)
        self.placement = placement
        # Snapshot names before replacing modules. Preserve baseline Bayesian
        # layers exactly, and leave the baseline placement entirely unchanged.
        for name, layer in list(self.named_modules()):
            if not isinstance(layer, (nn.Conv2d, BBBConv2d)):
                continue
            selected = wants_bayesian(name, placement)
            if selected and isinstance(layer, BBBConv2d):
                continue
            if not selected and isinstance(layer, nn.Conv2d):
                continue
            parent_name, _, leaf_name = name.rpartition('.')
            parent = self.get_submodule(parent_name)
            options = dict(in_channels=layer.in_channels,
                           out_channels=layer.out_channels,
                           kernel_size=layer.kernel_size, stride=layer.stride,
                           padding=layer.padding, dilation=layer.dilation)
            if selected:
                if layer.groups != 1 or layer.padding_mode != 'zeros':
                    raise ValueError('Unsupported convolution: ' + name)
                replacement = SamplingConv2d(**options, bias=layer.bias is not None)
            else:
                replacement = DeterministicConv2d(**options, bias=layer.use_bias)
            parent._modules[leaf_name] = replacement

    def forward(self, x, sample=False):
        sampling_layers = [m for m in self.modules() if isinstance(m, SamplingConv2d)]
        for layer in sampling_layers:
            layer.ablation_sample = bool(sample)
        try:
            return super().forward(x, sample=sample)
        finally:
            for layer in sampling_layers:
                layer.ablation_sample = False

    def architecture_manifest(self):
        bayesian = [name for name, m in self.named_modules() if isinstance(m, BBBConv2d)]
        deterministic = [name for name, m in self.named_modules() if isinstance(m, nn.Conv2d)]
        return dict(placement=self.placement, bayesian_layers=bayesian,
                    bayesian_layer_count=len(bayesian), deterministic_convolutions=deterministic,
                    parameter_count=sum(p.numel() for p in self.parameters()))


def build_model(placement, in_chns=1, class_num=4):
    return PlacementUNet(placement, in_chns, class_num)
