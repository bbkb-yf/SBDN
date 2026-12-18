"""ACDC validation with one forward batch per volume and MC3 per network."""

import json
from pathlib import Path
import random

import numpy as np
from scipy.ndimage import zoom
import torch

from utils.run_state import restore, rng
from models.lora_model import LoRAModel
from models.unet.BBB_stu.conv2d_stu import BBBConv2d
from models.shared_encoder import decode
from utils import compute_uncertainty_heatmap
from utils.val_2D import calculate_metric_percase


PATCH = 256
MC_SAMPLES = 3


def volume_metrics(prediction, label, patch, num_classes):
    height, width = label.shape[-2:]
    restored = zoom(prediction.cpu().numpy(), (1, height / patch, width / patch), order=0)
    return [calculate_metric_percase(restored == cls, label == cls) for cls in range(1, num_classes)]


@torch.no_grad()
def validate_kl(models, loader, iteration, folder, validation_seed=99142, *,
                patch=PATCH, num_classes=4, reuse_encoder=False):
    state = rng()
    modes = [[module.training for module in model.modules()] for model in models]
    try:
        random.seed(validation_seed)
        np.random.seed(validation_seed)
        torch.manual_seed(validation_seed)
        torch.cuda.manual_seed_all(validation_seed)
        for model in models:
            model.eval()

        deterministic = [[], []]
        sampled = [[], [], []]
        device = next(models[0].parameters()).device
        for batch in loader:
            image = batch['image'].squeeze(0).numpy()
            label = batch['label'].squeeze(0).numpy()
            height, width = image.shape[-2:]
            resized = zoom(image, (1, patch / height, patch / width), order=0)
            volume = torch.from_numpy(resized).float().unsqueeze(1).to(device)

            for model, values in zip(models, deterministic):
                values.append(volume_metrics(model(volume).argmax(dim=1), label, patch, num_classes))

            outputs = [[], []]
            features = [model.encoder(volume) for model in models] if reuse_encoder else [None, None]
            for _ in range(MC_SAMPLES):
                for model, encoded, values in zip(models, features, outputs):
                    logits = model(volume, sample=True) if encoded is None else decode(model, encoded, sample=True)
                    values.append(logits.softmax(dim=1))

            predictions = [torch.stack(values).mean(dim=0).argmax(dim=1) for values in outputs]
            choose_first = compute_uncertainty_heatmap(outputs[0]) <= compute_uncertainty_heatmap(outputs[1])
            predictions.append(torch.where(choose_first, predictions[0], predictions[1]))
            for prediction, values in zip(predictions, sampled):
                values.append(volume_metrics(prediction, label, patch, num_classes))

        if not sampled[0]:
            raise ValueError('The ACDC validation split is empty')

        summaries = []
        for model in models:
            if isinstance(model, LoRAModel):
                factors = [layer.posterior() for layer in model.selected_adapters]
                mu = torch.cat([p.flatten() for pair in factors for p in pair[::2]])
                scale = torch.cat([p.flatten() for pair in factors for p in pair[1::2]])
                summaries.append(dict(factor_mu_rms=float(mu.square().mean().sqrt()), mean_scale=float(scale.mean())))
                continue
            layers = [module for module in model.modules() if isinstance(module, BBBConv2d)]
            mu = torch.cat([layer.W_mu.flatten() for layer in layers])
            scale = torch.cat([torch.nn.functional.softplus(layer.W_rho).flatten() for layer in layers])
            summaries.append(dict(weight_mu_rms=float(mu.square().mean().sqrt()), mean_scale=float(scale.mean())))
    finally:
        for model, training_flags in zip(models, modes):
            for module, training in zip(model.modules(), training_flags):
                module.training = training
        restore(state)

    def average(values):
        return np.asarray(values).mean(axis=(0, 1)).tolist()

    record = dict(
        iteration=iteration, validation_seed=validation_seed, validation_cases=len(sampled[0]),
        deterministic=[average(values) for values in deterministic],
        mc_model1=average(sampled[0]), mc_model2=average(sampled[1]), mc_fusion=average(sampled[2]),
        metric_order=['dice', 'hd95_voxel'], mc_samples=MC_SAMPLES, volume_batched=True,
        training_rng_restored=True, posterior_summaries=summaries,
    )
    with (Path(folder) / 'paired_validation.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record) + '\n')
    return record
