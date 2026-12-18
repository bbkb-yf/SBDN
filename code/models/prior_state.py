"""Serialize all dynamic-layer prior tensors; parameters/masks stay in state_dict."""
import torch
from models.dynamic_selection import layers

KEYS=('p0_W_mu','p0_W_sigma','p0_bias_mu','p0_bias_sigma',
      'prior_W_mu','prior_W_sigma','prior_bias_mu','prior_bias_sigma','has_p0','has_current_prior')

def capture(model):
    return {n:{k:(getattr(m,k).detach().cpu().clone() if torch.is_tensor(getattr(m,k)) else getattr(m,k))
               for k in getattr(m, 'prior_keys', KEYS)} for n,m in layers(model).items()}

def restore(model,saved):
    assert set(layers(model))==set(saved)
    for n,m in layers(model).items():
        for k,v in saved[n].items():setattr(m,k,v.detach().clone().to(next(m.parameters()).device) if torch.is_tensor(v) else v)

def equal(a,b):
    return set(a)==set(b) and all(set(a[n])==set(b[n]) and all(
        torch.equal(a[n][k],b[n][k]) if torch.is_tensor(a[n][k]) else a[n][k]==b[n][k]
        for k in a[n]) for n in a)
