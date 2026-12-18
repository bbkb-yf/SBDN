"""Shared MC5 inference for paired SBDN checkpoints."""
import torch
from scipy.ndimage import zoom


MC_SAMPLES = 5


@torch.no_grad()
def fused_prediction(models, images, *, random_ties=False):
    if len(models) != 2:
        raise ValueError('Expected two networks')
    predictions, variances = [], []
    for model in models:
        draws = torch.stack([model(images, sample=True).softmax(1) for _ in range(MC_SAMPLES)])
        predictions.append(draws.mean(0).argmax(1))
        variances.append(draws.var(0, unbiased=True).mean(1))
    u1, u2 = variances
    first = u1 <= u2
    if random_ties and (u1 == u2).any():
        first = torch.where(u1 == u2, torch.rand_like(u1) < 0.5, first)
    return torch.where(first, predictions[0], predictions[1])


def predict_volume(models, image, patch_size):
    """One [Z, 1, H, W] batch per draw, then restore the original grid."""
    h, w = image.shape[-2:]
    ph, pw = patch_size
    resized = zoom(image, (1, ph / h, pw / w), order=0)
    images = torch.from_numpy(resized).float().unsqueeze(1).to(next(models[0].parameters()).device)
    prediction = fused_prediction(models, images).cpu().numpy()
    return zoom(prediction, (1, h / ph, w / pw), order=0)
