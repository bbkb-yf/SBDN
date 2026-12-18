"""Prepared test volumes and the native label order of each cardiac benchmark."""
import json
from pathlib import Path

import h5py
import numpy as np


SPLITS = Path(__file__).resolve().parents[2] / 'data_split'
CLASSES = {
    'ACDC': ('RV', 'MYO', 'LV'),
    'MM': ('LV', 'MYO', 'RV'),
    'SCD': ('LV',),
    'YORK': ('MYO', 'LV'),
    'PROMISE12': ('prostate',),
    'Fundus': ('cup', 'disc'),
}


def remap(prediction, source, target):
    """Drop non-target classes and permute by anatomical name."""
    ids = {name: i for i, name in enumerate(CLASSES[target], 1)}
    lut = np.array([0] + [ids.get(name, 0) for name in CLASSES[source]], dtype=np.uint8)
    return lut[prediction]


def volume_groups(target):
    directory = SPLITS / target
    if target == 'YORK':
        return {target: json.loads((directory / 'all.json').read_text())}
    files = {'MM_' + v: f'test_{v}.list' for v in 'ABCD'} if target == 'MM' else {
        target: 'all.list' if target == 'SCD' else 'test.list'}
    return {domain: dict.fromkeys((directory / name).read_text().splitlines())
            for domain, name in files.items()}


def read_volume(root, target, case, slices):
    if target in ('ACDC', 'PROMISE12'):
        with h5py.File(root / 'data' / f'{case}.h5', 'r') as sample:
            image, label = sample['image'][:], sample['label'][:]
    elif target == 'YORK':
        images, masks = [], []
        for name in slices:
            with np.load(root / name, allow_pickle=False) as sample:
                plane = sample['img'].astype(np.float32)
                images.append((plane - plane.min()) / (np.ptp(plane) + 1e-8))
                masks.append(sample['seg'])
        image, label = np.stack(images), np.stack(masks)
    else:
        image = np.load(root / case, allow_pickle=False).astype(np.float32)
        label = np.load(root / case.replace('_image/', '_label/'), allow_pickle=False)
        if target == 'MM':
            image /= 255.0
        elif target == 'SCD':
            if not np.isfinite(label).all():
                raise ValueError(f'Invalid SCD mask for {case}')
            label = label > 0
    if image.shape != label.shape or image.ndim != 3 or not image.size or not np.isfinite(image).all():
        raise ValueError(f'Expected aligned finite [Z,H,W] arrays for {case}')
    if not np.isin(label, range(len(CLASSES[target]) + 1)).all():
        raise ValueError(f'Unexpected label values for {case}')
    return image.astype(np.float32, copy=False), label.astype(np.uint8, copy=False)
