"""Evaluate a saved SBDN pair on a source or cross-domain test split."""
import argparse
from datetime import datetime
import json
from pathlib import Path


def parse_args(dataset, argv=None):
    parser = argparse.ArgumentParser(description='Evaluate SBDN with five draws per network')
    parser.add_argument('--run_dir', required=True, type=Path, help='Training directory containing config.json')
    parser.add_argument('--root_path', required=True, type=Path, help='Prepared target dataset root')
    parser.add_argument('--output_dir', type=Path, help='New directory for case results and summary')
    parser.add_argument('--seed', type=int, default=99142, help='MC inference seed')
    parser.add_argument('--limit', type=int, default=0, help='Smoke test cap per domain (0 for all)')
    parser.add_argument('--save_predictions', action='store_true', help='Save raw target-space masks as NPY')
    device = parser.add_mutually_exclusive_group()
    device.add_argument('--gpu', type=int, default=0, help='Visible CUDA index')
    device.add_argument('--cpu', action='store_true', help='Run inference on CPU')
    if dataset is None:
        parser.add_argument('--target', required=True, choices=['ACDC', 'MM', 'SCD', 'YORK'])
    if dataset == 'Fundus':
        parser.add_argument('--checkpoint', choices=['best', 'final'], default='best')
    args = parser.parse_args(argv)
    if min(args.limit, args.gpu, args.seed) < 0:
        parser.error('Limit, GPU index and seed must be nonnegative')
    if not args.root_path.is_dir():
        parser.error(f'Missing dataset directory: {args.root_path}')
    config = json.loads((args.run_dir / 'config.json').read_text(encoding='utf-8'))
    source = config['dataset']
    if dataset is None:
        if source not in ('ACDC', 'MM') or args.target == source:
            parser.error('Cross-domain evaluation requires an ACDC or MM run and a different cardiac target')
    else:
        if source != dataset:
            parser.error(f'Expected a {dataset} run, got {source}')
        args.target = dataset
    if dataset != 'Fundus':
        args.checkpoint = 'best'
    if args.output_dir is None:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        args.output_dir = args.run_dir / 'evaluation' / f'{args.target}_{args.checkpoint}_{stamp}'
    return args, config


def main(dataset, argv=None):
    args, config = parse_args(dataset, argv)
    if args.cpu:
        # The training backbone picks its initial device when PyTorch is imported.
        import os
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from utils.evaluate_pair import evaluate
    evaluate(args, config)
