"""Four-domain Fundus evaluation with five MC passes per network."""

from collections import defaultdict
import logging
from pathlib import Path

import numpy as np
import torch

from utils.run_state import append, restore, rng


MC_SAMPLES = 5
TEST_SEED = 99142


def fused_prediction(models, images):
    samples = [torch.stack([model(images, sample=True).softmax(dim=1) for _ in range(MC_SAMPLES)])
               for model in models]
    predictions = [sample.mean(dim=0).argmax(dim=1) for sample in samples]
    u1, u2 = [sample.var(dim=0, unbiased=True).mean(dim=1) for sample in samples]
    ties = u1 == u2
    choose_first = u1 < u2
    if ties.any():
        choose_first = torch.where(ties, torch.rand_like(u1) < 0.5, choose_first)
    return torch.where(choose_first, predictions[0], predictions[1])


def dice(prediction, target):
    size = int(prediction.sum() + target.sum())
    return float(2 * int((prediction & target).sum()) / size) if size else 0.0


class FundusMonitor:
    def __init__(self, data, *, batch_size, limit_per_domain):
        self.data = data
        self.batch_size = batch_size
        self.limit = limit_per_domain
        self.cache = None

    def _cases(self):
        if self.cache is None:
            self.cache = []
            for domain, names in self.data.test.items():
                for name in names[:self.limit or None]:
                    image = self.data.read_image(name).transpose(2, 0, 1) * 2 - 1
                    target = self.data.read_mask(name)
                    self.cache.append((domain, torch.from_numpy(image.copy()), target))
        return self.cache

    @torch.no_grad()
    def evaluate(self, models, iteration, folder, phase):
        state = rng()
        modes = [[module.training for module in model.modules()] for model in models]
        try:
            torch.manual_seed(TEST_SEED)
            torch.cuda.manual_seed_all(TEST_SEED)
            for model in models:
                model.eval()
            cases = self._cases()
            rows = defaultdict(list)
            device = next(models[0].parameters()).device
            for start in range(0, len(cases), self.batch_size):
                group = cases[start:start + self.batch_size]
                images = torch.stack([image for _, image, _ in group]).to(device)
                masks = fused_prediction(models, images).cpu().numpy()
                for prediction, (domain, _, target) in zip(masks, group):
                    rows[domain].append((dice(prediction == 2, target == 0), dice(prediction > 0, target <= 128)))
            domains = {}
            for domain, values in rows.items():
                cup, disc = np.mean(values, axis=0)
                domains[domain] = dict(cup_dice=float(cup), disc_dice=float(disc), mean_dice=float((cup + disc) / 2),
                                       images=len(values))
            aggregate = float(np.mean([values['mean_dice'] for values in domains.values()]))
        finally:
            for model, flags in zip(models, modes):
                for module, training in zip(model.modules(), flags):
                    module.training = training
            restore(state)

        record = dict(iteration=iteration, phase=phase, images=len(cases), domains=domains,
                      domain_equal_mean_dice=aggregate, mc_samples_per_network=MC_SAMPLES,
                      fusion='pixelwise lower predictive variance', seed=TEST_SEED,
                      test_used_for_selection=phase == 'self_train')
        append(Path(folder) / 'test_history.jsonl', record)
        logging.info('%s iteration %d Fundus test domain-equal Dice %.6f (MC%d per network)',
                     phase, iteration, aggregate, MC_SAMPLES)
        return record
