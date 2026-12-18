"""Mean-Taylor ranking and reversible Bayesian activation without parameter replacement."""
from contextlib import nullcontext
from models.lora_model import LoRAModel, taylor_weights
import hashlib
import numpy as np
from scipy.ndimage import zoom
import torch
from torch import nn
from torch.nn import functional as F
from models.placement_model import SamplingConv2d
from models.taylor_model import build_selected,transfer_deterministic
from models.scale_initialization import initialize_relative_scale
from utils.run_state import restore, rng

class DynamicConv(SamplingConv2d):
    def forward(self,x,sample=False):
        if not bool(self.bayesian_active):
            return F.conv2d(x,self.W_mu,self.bias_mu if self.use_bias else None,self.stride,self.padding,self.dilation,self.groups)
        return super().forward(x,sample)

    def kl_loss(self):
        if not bool(self.bayesian_active):return self.W_mu.new_zeros(())
        # Never reuse a graph cached by a scoring/validation or previous optimizer step.
        self._W_sigma=F.softplus(self.W_rho);self._W_nu=F.softplus(self.W_nu)+2
        if self.use_bias:
            self._bias_sigma=F.softplus(self.bias_rho);self._bias_nu=F.softplus(self.bias_nu)+2
        return super().kl_loss()

def layers(model):
    if isinstance(model, LoRAModel):
        return dict(zip(model.layer_names, model.adapters()))
    return {n:m for n,m in model.named_modules() if isinstance(m,DynamicConv)}

def active(model):
    if isinstance(model, LoRAModel):
        return [name for name, layer in layers(model).items() if bool(layer.active)]
    return [n for n,m in layers(model).items() if bool(m.bayesian_active)]

def apply_selection(model,names):
    if isinstance(model, LoRAModel):
        return model.select(names)
    names=set(names);all_layers=layers(model);assert names and names<=set(all_layers)
    for n,m in all_layers.items():
        enabled=n in names;m.bayesian_active.fill_(enabled)
        for key in ('W_rho','W_nu','bias_rho','bias_nu'):
            p=getattr(m,key)
            if p is not None:
                p.requires_grad_(enabled);p.grad=None

def build(*, in_channels=1, num_classes=4, rank=None):
    # Fresh CNN tensors initialize all means; no deterministic optimization occurs.
    deterministic=build_selected([], in_channels=in_channels, num_classes=num_classes)
    if rank is not None:
        return LoRAModel(deterministic, rank)
    candidates=[n for n,m in deterministic.named_modules() if n.startswith('decoder.') and isinstance(m,nn.Conv2d)]
    assert len(candidates)==13
    model=build_selected(candidates, in_channels=in_channels, num_classes=num_classes)
    transfer_deterministic(deterministic,model)
    for n in candidates:
        m=model.get_submodule(n);m.__class__=DynamicConv
        m.register_buffer('bayesian_active',torch.tensor(True,device=m.W_mu.device))
    initialize_relative_scale(model,.50)
    return model

def count(model,names=None):
    names=set(active(model) if names is None else names)
    if isinstance(model, LoRAModel):
        return sum(m.a.numel() + m.b.numel() for n, m in layers(model).items() if n in names)
    return sum(m.W_mu.numel()+(m.bias_mu.numel() if m.use_bias else 0) for n,m in layers(model).items() if n in names)

def reference(model):
    names=[n for n in layers(model) if n.startswith(('decoder.up1.conv.','decoder.up2.conv.'))]
    assert len(names)==4
    if isinstance(model, LoRAModel):
        # Keep the full-kernel reference numerator across ranks.
        return names, sum(p.numel() for n, m in layers(model).items() if n in names
                          for p in m.base.parameters())
    return names,count(model,names)

def beta(model):return 1e-5*reference(model)[1]/count(model)

@torch.no_grad()
def snapshot(model):
    entries={}
    for n,m in layers(model).items():
        if isinstance(model, LoRAModel):
            a, sa, b, sb = m.posterior()
            mean = torch.cat([a.flatten(), b.flatten()])
            scale = torch.cat([sa.flatten(), sb.flatten()])
            nu = torch.cat([df.flatten() for df in m.degrees()])
            entries[n] = dict(active=bool(m.active), parameters=a.numel() + b.numel(),
                              raw_kl=float(m.kl()) if bool(m.active) else 0.,
                              factor_mu_rms=float(mean.square().mean().sqrt()),
                              mean_scale=float(scale.mean()),
                              mean_variance=float((scale.square() * nu / (nu - 2)).mean()))
            continue
        sigma=F.softplus(m.W_rho);nu=F.softplus(m.W_nu)+2
        entries[n]=dict(active=bool(m.bayesian_active),parameters=count(model,[n]),raw_kl=float(m.kl_loss()),
            mu_rms=float(m.W_mu.square().mean().sqrt()),mean_scale=float(sigma.mean()),
            mean_variance=float((sigma.square()*nu/(nu-2)).mean()))
    raw=sum(e['raw_kl'] for e in entries.values());p=count(model);b=beta(model)
    return dict(selected_layers=active(model),parameters=p,reference_parameters=reference(model)[1],beta=b,
                raw_kl=raw,kl_per_parameter=raw/p,weighted_kl=b*raw,layers=entries)

def score(models, cases, loss_fn, *, read_slice, patch_size):
    low_rank = isinstance(models[0], LoRAModel)
    state=rng();modes=[[m.training for m in model.modules()] for model in models]
    rng_hash=hashlib.sha256(state['torch'].cpu().numpy().tobytes()).hexdigest()
    before=[{n:t.clone() for n,t in model.state_dict().items()} for model in models]
    values=[{n:0. for n in layers(model)} for model in models]
    try:
        for model in models:model.eval()
        for start in range(0,len(cases),12):
            subset=cases[start:start+12];xs=[];ys=[]
            for c in subset:
                image, label = read_slice(c)
                height, width = label.shape
                factor = (patch_size[0] / height, patch_size[1] / width)
                if image.ndim == 2:
                    image = image[None]
                xs.append(zoom(image, (1, *factor), order=0).astype(np.float32))
                ys.append(zoom(label, factor, order=0).astype(np.int64))
            device = next(models[0].parameters()).device
            x = torch.from_numpy(np.stack(xs)).to(device)
            y = torch.from_numpy(np.stack(ys)).to(device)
            for model,totals in zip(models,values):
                selected = layers(model)
                weights = (taylor_weights(selected.values()) if low_rank else
                           nullcontext([m.W_mu for m in selected.values()]))
                with weights as params:
                    loss = loss_fn(model(x, sample=False), y)
                    grads = torch.autograd.grad(loss, params)
                for n, weight, g in zip(selected, params, grads):
                    v=float((weight.detach()*g.detach()).abs().sum());assert np.isfinite(v)
                    totals[n]+=v*len(subset)/len(cases)
        for model,old in zip(models,before):assert all(torch.equal(old[n],t) for n,t in model.state_dict().items())
        mean={n:(values[0][n]+values[1][n])/2 for n in values[0]}
        sizes = {n: (m.base.weight if low_rank else m.W_mu).numel() for n, m in layers(models[0]).items()}
        weight_name = 'W_effective' if low_rank else 'W_mu'
        return dict(model_scores=values,average_scores=mean,ranked_layers=sorted(mean,key=lambda n:(-mean[n],n)),
            mean_per_weight_scores={n:v/sizes[n] for n,v in mean.items()},
            parameter_counts={n:count(models[0],[n]) for n in mean},labeled_slices=len(cases),batch_size=12,
            formula=f'slice-count-weighted mean of sum(abs({weight_name} * d(CE+Dice)/d{weight_name})); weight only',
            scoring_mode='eval, sample=False, all 13 candidates; no KL; no state or optimizer updates',
            training_rng_restored=True,torch_rng_before_sha256=rng_hash,no_state_mutation_verified=True)
    finally:
        for model,training in zip(models,modes):
            for module,mode in zip(model.modules(),training):module.training=mode
        restore(state)
