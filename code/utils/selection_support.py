"""Helpers used by the 5000+5000 experiment; never imported by the old run."""
import json
import hashlib
import logging
import os
import random
from pathlib import Path
import numpy as np
import torch


def random_window_masks(batch,height,width,window,device):
    if not 0 < window <= min(height,width): raise ValueError('Invalid window')
    masks=torch.zeros(batch,height,width,device=device)
    ys=torch.randint(height-window+1,(batch,),device=device)
    xs=torch.randint(width-window+1,(batch,),device=device)
    for b in range(batch):
        y,x=int(ys[b]),int(xs[b]); masks[b,y:y+window,x:x+window]=1
    return masks


def zero_step_validation(models,loader,pre_folder,folder,validate):
    checkpoints=[Path(pre_folder)/('unetBNN_stu_best_model%d.pth'%i) for i in (1,2)]
    checks=[]
    for model,path in zip(models,checkpoints):
        saved=torch.load(path,map_location=next(model.parameters()).device, weights_only=True)
        assert all(torch.equal(t,model.state_dict()[k]) for k,t in saved.items())
        checks.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),all_tensors_equal=True))
    record=validate(models,loader,0,folder,validation_seed=99142)
    record['checkpoint_checks']=checks
    (Path(folder)/'zero_step_validation.json').write_text(json.dumps(record,indent=2))
    logging.info('self_train iteration 0 : fusion_mean_dice : %f fusion_mean_hd95 : %f',*record['mc_fusion'])
