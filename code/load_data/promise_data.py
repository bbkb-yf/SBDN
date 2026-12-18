"""Build the training layout from explicit PROMISE12 case boundaries."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import h5py
import numpy as np


def read_list(root, name):
    return (root / name).read_text().splitlines()


def save_volume(path, image, label):
    if image.shape != label.shape or image.ndim != 3:
        raise ValueError(f'Misaligned volume: {path}')
    if not np.isfinite(image).all() or not set(np.unique(label)) <= {0, 1}:
        raise ValueError(f'Invalid pixels: {path}')
    with h5py.File(path, 'x') as output:
        output['image'] = image
        output['label'] = label


def prepare(raw, output):
    import cv2
    import SimpleITK as sitk

    train = [f'Case{i:02}' for i in range(35)]
    val = read_list(raw, 'val.list')
    test = read_list(raw, 'test.list')
    if val != [f'Case{i:02}' for i in range(35, 40)] or test != [f'Case{i:02}' for i in range(40, 50)]:
        raise ValueError('Unexpected PROMISE12 validation/test split')
    labeled = sorted(random.Random(42).sample(train, 7))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'data/slices').mkdir(parents=True)
    train_slices = []
    for case in labeled + [name for name in train if name not in labeled]:
        image = sitk.ReadImage(str(raw / f'{case}.mhd'))
        label = sitk.ReadImage(str(raw / f'{case}_segmentation.mhd'))
        for metadata in ('GetSize', 'GetSpacing', 'GetOrigin', 'GetDirection'):
            if not np.allclose(getattr(image, metadata)(), getattr(label, metadata)(), rtol=0, atol=1e-8):
                raise ValueError(f'Image and mask geometry mismatch for {case}: {metadata}')
        for z, (plane, mask) in enumerate(zip(sitk.GetArrayFromImage(image), sitk.GetArrayFromImage(label))):
            plane = cv2.resize(plane, (224, 224), interpolation=cv2.INTER_NEAREST).astype(np.float64)
            span = np.ptp(plane)
            plane = (plane - plane.min()) / span if span else np.zeros_like(plane)
            plane = sitk.GetArrayFromImage(sitk.CurvatureFlow(sitk.GetImageFromArray(plane), 0.125, 5))
            mask = cv2.resize(mask, (224, 224), interpolation=cv2.INTER_NEAREST)
            name = f'{case}_{z:03d}'
            path = output / 'data/slices' / f'{name}.h5'
            if not np.isfinite(plane).all() or not set(np.unique(mask)) <= {0, 1}:
                raise ValueError(f'Invalid pixels: {name}')
            with h5py.File(path, 'x') as sample:
                sample['image'] = plane.astype(np.float32)
                sample['label'] = mask.astype(np.uint8)
            train_slices.append(name)
    for case in val + test:
        image = np.load(raw / 'npy_image' / f'{case}.npy', allow_pickle=False)
        label = np.load(raw / 'npy_image' / f'{case}_segmentation.npy', allow_pickle=False)
        save_volume(output / 'data' / f'{case}.h5', image, label)
    lists = {'train.list': train, 'val.list': val, 'test.list': test,
             'labeled.list': labeled, 'train_slices.list': train_slices}
    for name, entries in lists.items():
        (output / name).write_text(''.join(f'{entry}\n' for entry in entries))
    print(json.dumps(audit_training_data(output), indent=2))


def audit_training_data(root):
    names = ('train.list', 'val.list', 'test.list', 'labeled.list', 'train_slices.list')
    train, val, test, labeled, slices = (read_list(root, name) for name in names)
    tr, va, te = map(set, (train, val, test))
    patients = [name.split('_')[0] for name in slices]
    if (list(map(len, (tr, va, te))) != [35, 5, 10] or tr & va or tr & te or va & te
            or set(patients) != tr or len(set(slices)) != len(slices)
            or labeled != sorted(random.Random(42).sample(sorted(tr), 7))):
        raise ValueError('Invalid or overlapping PROMISE12 case split')
    labeled_slices = [name for name, case in zip(slices, patients) if case in labeled]
    if len(labeled_slices) < 12 or len(slices) - len(labeled_slices) < 12 or slices[:len(labeled_slices)] != labeled_slices:
        raise ValueError('The training manifest must start with all slices of the labeled cases')
    return dict(status='PASSED', split_seed=42, labeled_patients=labeled, labeled_slices=labeled_slices,
                counts=dict(train=len(tr), val=len(va), test=len(te), train_slices=len(slices)),
                list_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    prepare(args.raw, args.output)
