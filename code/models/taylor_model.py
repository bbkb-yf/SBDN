"""Explicit, fixed layer selection with warm-start preserving conversion."""
import torch
from torch import nn
from models.placement_model import PlacementUNet, DeterministicConv2d, SamplingConv2d
from models.unet.BBB_stu.conv2d_stu import BBBConv2d


def build_selected(names=(), *, in_channels=1, num_classes=4):
    model = PlacementUNet('decoder_last_two', in_chns=in_channels, class_num=num_classes)
    names = set(names)
    found = set()
    for name, layer in list(model.named_modules()):
        if not isinstance(layer, (nn.Conv2d, BBBConv2d)):
            continue
        if not name.startswith(('encoder.', 'decoder.')):
            continue
        selected = name in names
        if selected:
            found.add(name)
        opts = dict(in_channels=layer.in_channels, out_channels=layer.out_channels,
                    kernel_size=layer.kernel_size, stride=layer.stride,
                    padding=layer.padding, dilation=layer.dilation,
                    bias=layer.use_bias if isinstance(layer, BBBConv2d) else layer.bias is not None)
        replacement = SamplingConv2d(**opts) if selected else DeterministicConv2d(**opts)
        parent, _, leaf = name.rpartition('.')
        model.get_submodule(parent)._modules[leaf] = replacement
    if found != names:
        raise ValueError('Unknown selected layers: ' + str(names - found))
    if not names:
        model.get_kl_div = lambda: next(model.parameters()).new_zeros(())
    return model


def transfer_deterministic(source, target):
    """Copy every tensor, mapping selected conv weight/bias to posterior means."""
    src = source.state_dict()
    state = target.state_dict()
    mapped = set()
    for key in state:
        if key in src:
            state[key] = src[key].clone()
            mapped.add(key)
        elif key.endswith(('.W_mu', '.bias_mu')):
            source_key = key.rsplit('.', 1)[0] + ('.weight' if key.endswith('.W_mu') else '.bias')
            state[key] = src[source_key].clone()
            mapped.add(source_key)
        elif not key.endswith(('.W_rho', '.W_nu', '.bias_rho', '.bias_nu')):
            raise ValueError('Unmapped target tensor: ' + key)
    if mapped != set(src):
        raise ValueError('Uncopied source tensors: ' + str(set(src) - mapped))
    target.load_state_dict(state, strict=True)


def manifest(model):
    layers = {n: m for n, m in model.named_modules() if isinstance(m, BBBConv2d)}
    return dict(selected_layers=list(layers), bayesian_layer_count=len(layers),
                bayesian_weight_elements=sum(m.W_mu.numel() for m in layers.values()),
                bayesian_parameter_count=sum(p.numel() for m in layers.values() for p in m.parameters()),
                total_parameter_count=sum(p.numel() for p in model.parameters()))
