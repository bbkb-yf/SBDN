"""Paired checkpoint loading, raw segmentation metrics and domain summaries."""
import hashlib
import json
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch
from medpy import metric

from load_data.evaluation import CLASSES, SPLITS, read_volume, remap, volume_groups
from load_data.fundus_data import FundusData
from models.dynamic_selection import active, apply_selection
from utils.fundus_test import fundus_image_tensor
from utils.mc_inference import MC_SAMPLES, fused_prediction, predict_volume
from utils.run_state import append, write
from utils.segmentation_metrics import binary_metrics


def load_pair(args, config, device):
    from sbdn_pipeline import build_model
    folder = args.run_dir / 'self_train'
    manifest = 'best_pair.json' if args.checkpoint == 'best' else 'FINAL_PAIR.json'
    pair = json.loads((folder / manifest).read_text(encoding='utf-8'))
    if len(pair['checkpoints']) != 2 or len(set(pair['selected_layers'])) != 4:
        raise ValueError('Expected one complete Top-4 checkpoint pair')
    models = []
    for index, entry in enumerate(pair['checkpoints'], 1):
        path = folder / f"unetBNN_stu_{args.checkpoint}_model{index}.pth"
        if entry['network'] != index or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Checkpoint does not match {manifest}: {path.name}')
        model = build_model(SimpleNamespace(**config)).to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
        if set(active(model)) != set(pair['selected_layers']):
            raise ValueError(f'Checkpoint active layers differ from {manifest}')
        apply_selection(model, active(model))
        models.append(model.eval())
    return models, pair


def mri_cases(args, source, models):
    size = 224 if source == 'PROMISE12' else 256
    for domain, cases in volume_groups(args.target).items():
        for name in list(cases)[:args.limit or None]:
            image, label = read_volume(args.root_path, args.target, name, cases[name])
            pred = predict_volume(models, image, (size, size))
            yield domain, name, remap(pred, source, args.target), label


def fundus_cases(args, models, device):
    data = FundusData(args.root_path, SPLITS / 'Fundus' / 'split.json')
    cases = [(d, name) for d, names in data.test.items() for name in names[:args.limit or None]]
    # Match the training monitor's batch boundaries, including mixed-domain batches.
    for start in range(0, len(cases), 12):
        group = cases[start:start + 12]
        images = torch.stack([fundus_image_tensor(data, name) for _, name in group]).to(device)
        pred = fused_prediction(models, images, random_ties=True)
        for (domain, name), mask in zip(group, pred.cpu().numpy()):
            raw = data.read_mask(name)
            label = np.where(raw == 0, 2, np.where(raw == 128, 1, 0))
            yield domain, name, mask.astype(np.uint8), label


def measure(target, pred, truth):
    result = {}
    for i, name in enumerate(CLASSES[target], 1):
        if target == 'Fundus':
            a, b = (pred == 2, truth == 2) if name == 'cup' else (pred > 0, truth > 0)
        else:
            a, b = pred == i, truth == i
        dice, iou, hd95, asd = binary_metrics(a, b)
        assd = float(metric.binary.assd(a, b)) if a.any() and b.any() else asd
        result[name] = dict(DSC=dice, IoU=iou, HD95=hd95, ASD=asd, ASSD=assd)
    return result


def average(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def summarize(rows):
    by_class = {key: average([row[key] for row in rows]) for key in rows[0]}
    return dict(cases=len(rows), by_class=by_class, mean=average(list(by_class.values())))


@torch.no_grad()
def evaluate(args, config):
    if args.cpu:
        device = torch.device('cpu')
        torch.set_num_threads(2)
    else:
        if args.gpu >= torch.cuda.device_count():
            raise SystemExit('CUDA index unavailable. Choose a visible --gpu or use --cpu.')
        torch.cuda.set_device(args.gpu)
        device = torch.device('cuda', args.gpu)
    models, pair = load_pair(args, config, device)
    source, target = config['dataset'], args.target
    fundus = target == 'Fundus'
    cases = fundus_cases(args, models, device) if fundus else mri_cases(args, source, models)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    if args.save_predictions:
        (output / 'predictions').mkdir()
    torch.manual_seed(args.seed)
    groups = defaultdict(list)
    for index, (domain, name, pred, truth) in enumerate(cases):
        scores = measure(target, pred, truth)
        groups[domain].append(scores)
        row = dict(domain=domain, case=name, by_class=scores, mean=average(list(scores.values())))
        if args.save_predictions:
            row['prediction'] = f'predictions/{index:04d}.npy'
            np.save(output / row['prediction'], pred, allow_pickle=False)
        append(output / 'cases.jsonl', row)
    if not groups:
        raise ValueError('No test cases')
    domains = {key: summarize(rows) for key, rows in groups.items()}
    summary = dict(source=source, target=target, mode=config['mode'], rank=config['rank'],
                   checkpoint=args.checkpoint, iteration=pair['iteration'], selected_layers=pair['selected_layers'],
                   checkpoint_sha256=[entry['sha256'] for entry in pair['checkpoints']],
                   test_used_for_selection=pair.get('test_used_for_selection', False),
                   mc_samples_per_network=MC_SAMPLES, seed=args.seed, volume_batched=not fundus,
                   postprocessing='raw', distance_unit='pixel' if fundus else 'voxel',
                   limit_per_domain=args.limit, cases=sum(map(len, groups.values())),
                   domains=domains, domain_equal_mean=average([d['mean'] for d in domains.values()]))
    if target == 'MM':
        for vendors in ('AB', 'CD'):
            summary['MM_' + vendors] = average([domains['MM_' + v]['mean'] for v in vendors])
    write(output / 'summary.json', summary)
    print(f"{source} -> {target}, {summary['cases']} cases, MC{MC_SAMPLES} per network")
    print(json.dumps(summary['domain_equal_mean'], indent=2))
    print(output / 'summary.json')
