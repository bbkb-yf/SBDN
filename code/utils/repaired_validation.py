"""One MC-fusion criterion shared by BNN pretraining and self-training."""
from pathlib import Path
import hashlib,json,logging
import torch
from models.dynamic_selection import active,beta,count


def evaluate_pair(models, loader, args, iteration, folder, best, phase, *, writer=None):
    folder=Path(folder)
    record=args.validator(models,loader,iteration,folder,validation_seed=99142)
    dice,hd95=record['mc_fusion']
    if writer is not None:
        writer.add_scalar('Validation/mc_fusion_dice', dice, iteration)
        writer.add_scalar('Validation/mc_fusion_hd95_voxel', hd95, iteration)
    logging.info('%s iteration %d : fusion_mean_dice : %f fusion_mean_hd95 : %f',phase,iteration,dice,hd95)
    if phase=='bnn_pretrain' and iteration==args.stability_iteration:
        check=dict(iteration=iteration,initial_dice=args.initial_mc_dice,current_dice=dice,
                   performance_stop_enabled=False,decision='continue regardless of validation decline')
        (folder/'stability_observation.json').write_text(json.dumps(check,indent=2))
    if phase=='bnn_pretrain' and iteration < args.dynamic_interval:
        return best
    if dice>best:
        files=[]
        for i,m in enumerate(models,1):
            path=folder/('unetBNN_stu_best_model%d.pth'%i);torch.save(m.state_dict(),path)
            files.append(dict(network=i,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        metadata=dict(selected_layers=active(models[0]),beta=beta(models[0]),bayesian_parameters=count(models[0]),phase=phase,iteration=iteration,criterion='source-volume MC3 pixel-uncertainty fusion validation Dice',
                      validation_cases=record['validation_cases'],dice=dice,hd95_voxel=hd95,validation_seed=99142,checkpoints=files)
        if hasattr(args,'on_best'):metadata.update(args.on_best(models,iteration,folder))
        (folder/'best_pair.json').write_text(json.dumps(metadata,indent=2))
        return dice
    return best
