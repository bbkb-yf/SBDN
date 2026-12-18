"""Relative posterior scale, preserving means, df, BN, and all other tensors."""
import torch
from models.unet.BBB_stu.conv2d_stu import BBBConv2d


@torch.no_grad()
def initialize_relative_scale(model,ratio,minimum_scale=1e-8):
    if not 0<ratio<=1:raise ValueError('Expected relative scale in (0,1]')
    before={n:t.clone() for n,t in model.state_dict().items()}
    records=[];allowed=set()
    for name,layer in model.named_modules():
        if not isinstance(layer,BBBConv2d):continue
        for kind,mu,rho in [('weight',layer.W_mu,layer.W_rho),('bias',layer.bias_mu,layer.bias_rho)]:
            if mu is None:continue
            rms=mu.square().mean().sqrt()
            scale=(ratio*rms).clamp_min(minimum_scale)
            rho.fill_(float(torch.log(torch.expm1(scale))))
            actual=torch.nn.functional.softplus(rho)
            assert torch.allclose(actual,torch.full_like(actual,float(scale)),rtol=1e-5,atol=1e-10)
            key=name+('.W_rho' if kind=='weight' else '.bias_rho');allowed.add(key)
            records.append(dict(layer=name,kind=kind,mean_rms=float(rms),ratio=ratio,
                                scale=float(scale),rho=float(rho.flatten()[0]),minimum_scale=minimum_scale))
    after=model.state_dict()
    assert all(torch.equal(v,after[n]) for n,v in before.items() if n not in allowed)
    return records
