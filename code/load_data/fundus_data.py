"""Fundus image loading for the fixed, disjoint training and test split."""

import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


SIZE = 256
SPLIT_SHA256 = 'f4cfd1d7711116164377211873e4be5c73b827a87c2a058f0362b734d425a236'


class FundusData:
    def __init__(self, root, split_path):
        self.root = root.resolve()
        raw = split_path.read_bytes()
        self.split_sha256 = hashlib.sha256(raw).hexdigest()
        if self.split_sha256 != SPLIT_SHA256:
            raise ValueError('Fundus split differs from the fixed four-domain manifest')
        split = json.loads(raw)
        self.labeled = split['labeled']
        self.unlabeled = split['unlabeled']
        self.test = split['test']
        train = self.labeled + self.unlabeled
        test = [name for names in self.test.values() for name in names]
        if (len(self.labeled), len(self.unlabeled), sorted(map(len, self.test.values()))) != (20, 769, [51, 60, 80, 80]):
            raise ValueError('Expected the Fundus split with 20 labeled images and four test domains')
        if len(set(train + test)) != len(train + test):
            raise ValueError('Fundus split contains duplicate or overlapping images')
        if any('/test/' in name for name in train) or any('/test/' not in name for name in test):
            raise ValueError('Fundus image paths must agree with their train/test assignment')
        for name in train + test:
            self.image_path(name)

    def image_path(self, name):
        relative = Path(name).relative_to('Fundus')
        if relative.parts.count('image') != 1:
            raise ValueError('Expected an image directory in the Fundus split path')
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Fundus image path escapes the data directory')
        return path

    def read_image(self, name):
        with Image.open(self.image_path(name)) as image:
            resized = image.convert('RGB').resize((SIZE, SIZE), Image.Resampling.LANCZOS)
            return np.asarray(resized, dtype=np.float32) / 255.0

    def read_mask(self, name):
        image_path = self.image_path(name)
        relative = image_path.relative_to(self.root)
        path = self.root.joinpath(*(part if part != 'image' else 'mask' for part in relative.parts)).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Fundus mask path escapes the data directory')
        with Image.open(path) as image:
            resized = image.convert('L').resize((SIZE, SIZE), Image.Resampling.NEAREST)
            mask = np.array(resized)
        if not set(np.unique(mask)) <= {0, 128, 255}:
            raise ValueError(f'Unexpected mask codes: {path}')
        return mask

    def training_arrays(self, name, labeled):
        image = self.read_image(name)
        mask = np.zeros((SIZE, SIZE), dtype=np.int64)
        if labeled:
            if name not in self.labeled:
                raise ValueError('Only labeled Fundus images can supply a training mask')
            raw = self.read_mask(name)
            mask[raw == 128] = 1
            mask[raw == 0] = 2
        return image, mask

    def labeled_slice(self, name):
        image, mask = self.training_arrays(name, labeled=True)
        return image.transpose(2, 0, 1) * 2 - 1, mask

    def training_dataset(self, *, split, **unused):
        if split != 'train':
            raise ValueError('Fundus uses the fixed four-domain test set for monitoring')
        return FundusTraining(self)


class FundusTraining(Dataset):
    def __init__(self, data):
        self.data = data
        self.sample_list = data.labeled + data.unlabeled

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, index):
        image, mask = self.data.training_arrays(self.sample_list[index], labeled=index < len(self.data.labeled))
        turns, axis = random.randrange(4), random.randrange(2)
        image = np.flip(np.rot90(image, turns, axes=(0, 1)), axis=axis)
        mask = np.flip(np.rot90(mask, turns), axis=axis)
        return dict(image=torch.from_numpy(image.transpose(2, 0, 1).copy()).mul(2).sub(1),
                    label=torch.from_numpy(mask.copy()), idx=index)
