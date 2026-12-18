"""Encode once per input group; average three decoder losses and backward once."""
import json
from pathlib import Path
import torch
from models.placement_model import SamplingConv2d

_counts=None
_context=None

def begin_iteration(iteration,phase,folder):
    global _counts,_context
    _counts=dict(teacher_encoder=0,teacher_decoder=0,student_encoder=0,student_decoder=0)
    _context=(iteration,phase,Path(folder))

def _record(key,n=1):
    if _counts is not None:_counts[key]+=n

def finish_iteration(samples):
    global _counts
    assert _counts==dict(teacher_encoder=2,teacher_decoder=2*samples,student_encoder=2,student_decoder=2*samples),_counts
    iteration,phase,folder=_context
    if iteration<=2 or iteration%100==0:
        with (folder/'shared_encoder_counts.jsonl').open('a') as f:
            f.write(json.dumps(dict(iteration=iteration,phase=phase,**_counts,
                total_encoder_calls=4,baseline_total_encoder_calls=4*samples,
                student_encoder_backwards=2,encoder_keeps_gradients=True,MC=samples))+'\n')
    _counts=None

def decode(model,features,sample=True):
    # Ordinary Sequential up1/up2 blocks require this explicit sampling flag,
    # exactly as PlacementUNet.forward sets it for a full model forward.
    modules=[m for m in model.modules() if isinstance(m,SamplingConv2d)]
    previous=[m.ablation_sample for m in modules]
    for m in modules:m.ablation_sample=bool(sample)
    try:
        return model.decoder(features,sample=sample)[0]
    finally:
        for m,value in zip(modules,previous):m.ablation_sample=value

def sampled_pair(model1,model2,image1,image2,samples):
    f1=model1.encoder(image1);f2=model2.encoder(image2)
    _record('teacher_encoder',2)
    for _ in range(samples):
        p1=decode(model1,f1);p2=decode(model2,f2)
        _record('teacher_decoder',2)
        yield p1,p2

def sampled_step_shared(model1,model2,image1,image2,optimizer1,optimizer2,
                        samples,kl_weight,loss_fn,consistency_weight=.5,streamed=True):
    # Historical CLI selects this implementation using stream_samples; the
    # shared-encoder implementation explicitly retains MC decoder graphs.
    optimizer1.zero_grad();optimizer2.zero_grad()
    original=[model1.encoder(image1),model2.encoder(image2)]
    _record('student_encoder',2)
    totals=[torch.zeros((),device=image1.device) for _ in range(4)]
    total_loss=None
    for index in range(samples):
        pred1=decode(model1,original[0]);pred2=decode(model2,original[1])
        _record('student_decoder',2)
        terms=loss_fn(pred1,pred2)
        for position,value in enumerate(terms):totals[position]+=value.detach()/samples
        loss=(terms[0]+terms[1]+consistency_weight*(terms[2]+terms[3]))/samples
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite sampled decoder loss')
        total_loss=loss if total_loss is None else total_loss+loss
    kl1=model1.get_kl_div();kl2=model2.get_kl_div()
    total_loss=total_loss+kl_weight*(kl1+kl2)
    if not torch.isfinite(total_loss):raise FloatingPointError('Nonfinite shared encoder total loss')
    total_loss.backward()
    if not all(torch.isfinite(p.grad).all() for model in (model1,model2) for p in model.parameters() if p.grad is not None):
        raise FloatingPointError('Nonfinite shared-encoder gradient')
    optimizer1.step();optimizer2.step()
    loss1=totals[0]+consistency_weight*totals[2]+kl_weight*kl1.detach()
    loss2=totals[1]+consistency_weight*totals[3]+kl_weight*kl2.detach()
    return (*totals,kl1.detach(),kl2.detach(),loss1,loss2)
