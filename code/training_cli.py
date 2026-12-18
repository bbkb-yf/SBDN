"""Command-line options for the dataset-specific SBDN entry points."""

import argparse
from pathlib import Path
import re


PROJECT = Path(__file__).resolve().parents[1]
LABELED_SLICES = {
    'ACDC': {1: 32, 3: 68},
    'MM': {4: 35},
    'PROMISE12': {7: 197},
    'Fundus': {20: 20},
}
DATA_FILES = {
    'ACDC': ('train_slices.list', 'train.list', 'val.list', 'test.list'),
    'MM': ('AB_train_slices.list', 'AB_val.list', 'test_A.list', 'test_B.list', 'test_C.list', 'test_D.list'),
    'PROMISE12': ('train_slices.list', 'train.list', 'labeled.list', 'val.list', 'test.list'),
}


def parse_args(dataset, argv=None):
    parser = argparse.ArgumentParser(description=f'Train SBDN (full kernel or Bayesian LoRA) on {dataset}')
    labeled = LABELED_SLICES[dataset]
    fundus = dataset == 'Fundus'
    batch_size = 16 if dataset == 'PROMISE12' else 24
    parser.add_argument('--root_path', required=True, type=Path, help='Prepared dataset directory')
    parser.add_argument('--mode', choices=('full', 'lora'), default='full')
    parser.add_argument('--rank', type=int, help='LoRA factor rank (default 16 in lora mode)')
    parser.add_argument('--exp', default='SBDN', help='Short experiment name')
    parser.add_argument('--output_root', type=Path, default=PROJECT / 'models')
    parser.add_argument('--gpu', type=int, default=0, help='Index among visible CUDA devices')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--labelnum', type=int, choices=labeled, default=max(labeled),
                        help='Number of labeled ' + {'MM': 'volumes', 'Fundus': 'images'}.get(dataset, 'patients'))
    if fundus:
        parser.add_argument('--split', type=Path, default=PROJECT / 'data_split' / 'Fundus' / 'split.json',
                            help='Path to the fixed Fundus train/test split JSON')
    parser.add_argument('--pre_iterations', type=int, default=10000)
    parser.add_argument('--max_iterations', type=int, default=30000,
                        help='Number of self-training iterations')
    parser.add_argument('--batch_size', type=int, default=batch_size)
    parser.add_argument('--labeled_bs', type=int, default=batch_size // 2)
    parser.add_argument('--base_lr', type=float, default=0.01)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--test_interval' if fundus else '--validation_interval',
                        dest='validation_interval', type=int, default=500 if fundus else 200)
    parser.add_argument('--save_interval', type=int, default=1000)
    parser.add_argument('--taylor_interval', type=int, default=1000)
    parser.add_argument('--test_cases_per_domain' if fundus else '--validation_cases',
                        dest='validation_cases', type=int, default=0,
                        help='0 uses the full split; use a positive limit for smoke checks')
    args = parser.parse_args(argv)
    if args.mode == 'lora':
        if args.rank is None:
            args.rank = 16
        if args.rank < 1:
            parser.error('--rank must be positive')
    elif args.rank is not None:
        parser.error('--rank requires --mode lora')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.exp):
        parser.error('--exp must start with a letter or digit and contain only letters, digits, _, . or -')
    if min(args.pre_iterations, args.max_iterations, args.validation_interval,
           args.save_interval, args.taylor_interval) < 1:
        parser.error('Iteration counts and intervals must be positive')
    if args.pre_iterations < args.taylor_interval:
        parser.error('--pre_iterations must reach the first Taylor selection')
    if args.base_lr <= 0:
        parser.error('--base_lr must be positive')
    if min(args.num_workers, args.validation_cases, args.gpu, args.seed) < 0:
        parser.error('Worker count, validation case limit, GPU index and seed must be nonnegative')
    args.dataset = dataset
    args.labeled_slices = labeled[args.labelnum]
    unlabeled_bs = args.batch_size - args.labeled_bs
    if args.labeled_bs < 2 or unlabeled_bs < 2 or args.labeled_bs % 2 or unlabeled_bs % 2:
        parser.error('Labeled and unlabeled batch sizes must each be positive and even')
    if args.labeled_bs != unlabeled_bs:
        parser.error('CutMix requires equal labeled and unlabeled batch sizes')
    if args.labeled_bs > args.labeled_slices:
        parser.error('--labeled_bs exceeds the number of labeled slices')
    args.root_path = args.root_path.resolve()
    args.output_root = args.output_root.resolve()
    if fundus:
        args.split = args.split.resolve()
    return args


def main(dataset, argv=None):
    args = parse_args(dataset, argv)
    if not args.root_path.is_dir():
        raise SystemExit(f'Missing dataset root: {args.root_path}')
    if dataset == 'Fundus' and not args.split.is_file():
        raise SystemExit(f'Missing the fixed Fundus split JSON: {args.split}')
    for name in DATA_FILES.get(dataset, ()):
        path = args.root_path / name
        if not path.is_file():
            raise SystemExit(f'Missing {dataset} split file: {path}. See README.md for the data layout.')
    if dataset in ('ACDC', 'PROMISE12') and not (args.root_path / 'data' / 'slices').is_dir():
        raise SystemExit(f'Missing HDF5 slice directory under {args.root_path / "data"}.')

    from sbdn_pipeline import run_training

    run_training(args)
