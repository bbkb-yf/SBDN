"""Equivalent MC objective with backward after each sampled forward pass."""
import torch
import json
from pathlib import Path
PROBE_PATH=None
STEP=0

def set_probe(path):
    global PROBE_PATH,STEP
    PROBE_PATH=Path(path);STEP=0



def sampled_step(model1, model2, image1, image2, optimizer1, optimizer2,
                 samples, kl_weight, loss_fn, consistency_weight=0.5, streamed=True):
    global STEP
    STEP += 1
    probing=PROBE_PATH is not None and STEP in (1,200)
    selected=[(network,name,param) for network,model in enumerate([model1,model2],1)
              for name,param in model.named_parameters()
              if name.endswith(('.W_mu','.bias_mu','.W_rho','.bias_rho','.W_nu','.bias_nu'))] if probing else []
    accumulated=[torch.zeros_like(p) for _,_,p in selected]
    kl_grad=None
    optimizer1.zero_grad()
    optimizer2.zero_grad()
    totals = [torch.zeros((), device=image1.device) for _ in range(4)]
    eager_loss = None
    for index in range(samples):
        pred1 = model1(image1, sample=True)
        pred2 = model2(image2, sample=True)
        terms = loss_fn(pred1, pred2)
        for position, value in enumerate(terms):
            totals[position] += value.detach() / samples
        sampled_loss = (terms[0] + terms[1] + consistency_weight * (terms[2] + terms[3])) / samples
        if probing:
            grads=torch.autograd.grad(sampled_loss,[p for _,_,p in selected],retain_graph=True,allow_unused=True)
            for total,g in zip(accumulated,grads):
                if g is not None:total.add_(g.detach())
        if index == samples - 1:
            kl1 = model1.get_kl_div()
            kl2 = model2.get_kl_div()
            if probing:
                kl_grad=torch.autograd.grad(kl_weight*(kl1+kl2),[p for _,_,p in selected],retain_graph=True,allow_unused=True)
            sampled_loss = sampled_loss + kl_weight * (kl1 + kl2)
        if not torch.isfinite(sampled_loss):
            raise FloatingPointError('Non-finite sampled training loss')
        if streamed:
            sampled_loss.backward()
        else:
            eager_loss = sampled_loss if eager_loss is None else eager_loss + sampled_loss
    if not streamed:
        eager_loss.backward()
    if probing:
        records=[]
        for network in [1,2]:
            for suffix in ['mu','rho','nu']:
                inds=[i for i,(net,name,_) in enumerate(selected) if net==network and name.endswith('_'+suffix)]
                d=torch.cat([accumulated[i].flatten() for i in inds])
                k=torch.cat([(kl_grad[i] if kl_grad[i] is not None else torch.zeros_like(accumulated[i])).flatten() for i in inds])
                dn,kn=float(d.norm()),float(k.norm())
                assert torch.isfinite(d).all() and torch.isfinite(k).all()
                records.append(dict(network=network,parameter=suffix,data_grad_l2=dn,weighted_kl_grad_l2=kn,
                    kl_to_data_ratio=kn/dn if dn else None,cosine=float(torch.dot(d,k)/(d.norm()*k.norm())) if dn and kn else None))
        with PROBE_PATH.open('a') as f:f.write(json.dumps(dict(iteration=STEP,kl_weight=kl_weight,scope='selected Bayesian parameters; actual MC-averaged data objective',groups=records))+'\n')
    if not all(torch.isfinite(p.grad).all() for model in (model1,model2) for p in model.parameters() if p.grad is not None):
        raise FloatingPointError("Nonfinite gradient")
    optimizer1.step()
    optimizer2.step()
    loss1 = totals[0] + consistency_weight * totals[2] + kl_weight * kl1.detach()
    loss2 = totals[1] + consistency_weight * totals[3] + kl_weight * kl2.detach()
    return (*totals, kl1.detach(), kl2.detach(), loss1, loss2)
