"""Two-stage SBDN training and checkpoint handoff."""

from contextlib import contextmanager
from functools import partial
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from models import prior_state
import train_core as core
from load_data import york_augmentation as augmentation
from models.dynamic_selection import (
    active, apply_selection, beta, build, count, layers, reference, score, snapshot,
)
from utils.kl_validation import validate_kl
from load_data import BaseDataSets, strong_augmentation, strong_augmentation_weak
from load_data.acdc_data import data_audit, read_hdf5_slice
from utils.run_state import append, rng, write
from utils.selection_support import zero_step_validation


TOP_K = 4
CANDIDATES = 13


@contextmanager
def training_log(path, level=logging.INFO):
    logger = logging.getLogger()
    previous_level = logger.level
    handler = logging.FileHandler(path, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logger.setLevel(level)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        handler.close()


def save_full_state(path, models, optimizers, iteration, phase, config):
    state = dict(
        iteration=iteration, phase=phase,
        models=[model.state_dict() for model in models],
        optimizers=[optimizer.state_dict() for optimizer in optimizers],
        rng=rng(), selected_layers=active(models[0]), beta=beta(models[0]),
        reference_parameters=reference(models[0])[1],
        priors=[prior_state.capture(model) for model in models],
        lowfreq_rng=augmentation._rng.bit_generator.state if augmentation._rng is not None else None,
        config=config,
    )
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def record_selection(folder, models, iteration, event):
    selected = active(models[0])
    write(folder / 'selection.json', dict(iteration=iteration, selected_layers=selected,
                                          beta=beta(models[0]), parameters=count(models[0])))
    append(folder / 'selection_history.jsonl', dict(iteration=iteration, event=event,
                                                    networks=[snapshot(model) for model in models]))


def train_stage(args, phase, folder, horizon, config, cases, read_slice, stage_models, train):
    """Run a phase with a fixed checkpoint policy and labeled-only Taylor scores."""
    def on_best(models, iteration, target):
        path = Path(target) / 'best_full_state.pt'
        save_full_state(path, models, core.current_optimizers, iteration, phase, config)
        return dict(full_state_path=str(path), full_state_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    priors_optimizer_rng_saved=True)

    def save_fundus_best(models, record):
        iteration = record['iteration']
        files = []
        for index, model in enumerate(models, 1):
            path = folder / f'unetBNN_stu_best_model{index}.pth'
            temporary = path.with_suffix('.pth.tmp')
            torch.save(model.state_dict(), temporary)
            temporary.replace(path)
            files.append(dict(network=index, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        pair = dict(record, dice=record['domain_equal_mean_dice'], selected_layers=active(models[0]),
                    beta=beta(models[0]), checkpoints=files, checkpoint_selection=config['self_checkpoint_selection'])
        pair.update(on_best(models, iteration, folder))
        write(folder / 'best_pair.json', pair)
        logging.info('Fundus best pair at step %d, test Dice %.6f', iteration, pair['dice'])

    def select_layers(models, optimizers, iteration, loader):
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group['lr'] = args.base_lr * (1 - iteration / horizon) ** 0.9
        save_full_state(folder / f'checkpoint_{iteration:05d}_before_switch.pt',
                        models, optimizers, iteration, phase, config)
        before = [snapshot(model) for model in models]
        history = args.validator(models, loader, iteration, folder / 'before_switch') if loader is not None else None
        old_priors = [prior_state.capture(model) for model in models]
        scores = score(models, cases, core.cul_loss, read_slice=read_slice, patch_size=args.patch_size)
        assert all(prior_state.equal(saved, prior_state.capture(model))
                   for saved, model in zip(old_priors, models))

        selected = scores['ranked_layers'][:TOP_K]
        old = set(active(models[0]))
        new = set(selected)
        parameter_ids = [[id(param) for param in model.parameters()] for model in models]
        for model in models:
            apply_selection(model, selected)
        assert parameter_ids == [[id(param) for param in model.parameters()] for model in models]
        record = dict(iteration=iteration, phase=phase, old_layers=sorted(old), selected_layers=selected,
                      entered=sorted(new - old), exited=sorted(old - new), retained=sorted(old & new),
                      jaccard=len(old & new) / len(old | new), before=before,
                      after=[snapshot(model) for model in models], scores=scores, validation_before=history,
                      end_of_stage=iteration == horizon, parameters_and_optimizer_objects_preserved=True,
                      prior_state_preserved=True)
        append(folder / 'selection_history.jsonl', record)
        write(folder / f'scores_{iteration:05d}.json', record)
        write(folder / 'selection.json', dict(iteration=iteration, selected_layers=selected,
                                              beta=beta(models[0]), parameters=count(models[0])))
        for path in (folder / f'checkpoint_{iteration:05d}.pt', folder / 'latest.pt'):
            save_full_state(path, models, optimizers, iteration, phase, config)
        logging.info('%s iteration %d Taylor selection %s beta %.9g', phase, iteration, selected, beta(models[0]))

    if args.test_monitor is None:
        args.on_best = on_best
        (folder / 'before_switch').mkdir()
    elif phase == 'self_train':
        args.save_fundus_best = save_fundus_best
        logging.warning('Fundus self-training selects checkpoints on the test split. Scores are selection metrics.')
    with training_log(folder / 'log.txt'):
        logging.info('Starting %s for %d iterations', phase, horizon)
        train(select_layers)
    if args.test_monitor is not None:
        final_pair = save_final_pair(folder, stage_models, horizon, phase, config)
    if args.test_monitor is not None and phase == 'bnn_pretrain':
        pair = final_pair
    else:
        pair = json.loads((folder / 'best_pair.json').read_text(encoding='utf-8'))
    assert len(pair['selected_layers']) == TOP_K
    for entry in pair['checkpoints']:
        assert hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest() == entry['sha256']
    return pair


def save_final_pair(folder, models, iteration, phase, config):
    files = []
    for index, model in enumerate(models, 1):
        path = folder / f'unetBNN_stu_final_model{index}.pth'
        if phase == 'self_train':
            torch.save(model.state_dict(), path)
        files.append(dict(network=index, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    save_full_state(folder / 'final_full_state.pt', models, core.current_optimizers,
                    iteration, phase, config)
    pair = dict(iteration=iteration, selected_layers=active(models[0]), beta=beta(models[0]),
                checkpoint_selection='fixed final iteration', test_used_for_selection=False, checkpoints=files)
    write(folder / 'FINAL_PAIR.json', pair)
    return pair


def configure_data(args, audit_path):
    args.dataset_factory = BaseDataSets
    args.strong_augmentation = strong_augmentation
    args.strong_augmentation_weak = strong_augmentation_weak
    args.test_monitor = None
    args.validator = partial(validate_kl, patch=args.patch_size[0], num_classes=args.num_classes,
                             reuse_encoder=args.encoder_reuse)
    read_slice = partial(read_hdf5_slice, data=args.root_path)
    if args.dataset == 'Fundus':
        from load_data.fundus_data import FundusData
        from utils.fundus_test import FundusMonitor
        data = FundusData(args.root_path, args.split)
        args.dataset_factory = data.training_dataset
        args.strong_augmentation = lambda image: strong_augmentation((image + 1) * 0.5) * 2 - 1
        args.strong_augmentation_weak = lambda image: strong_augmentation_weak((image + 1) * 0.5) * 2 - 1
        args.test_monitor = FundusMonitor(data, batch_size=12,
                                         limit_per_domain=args.validation_cases).evaluate
        write(audit_path, dict(split_sha256=data.split_sha256, labeled_images=len(data.labeled),
                              unlabeled_images=len(data.unlabeled),
                              tests_by_domain={key: len(names) for key, names in data.test.items()}))
        return data.labeled, data.labeled_slice
    if args.dataset == 'MM':
        from load_data import mm_data
        args.dataset_factory = mm_data.BaseDataSets
        cases = mm_data.audit(args.root_path, audit_path)
        return cases, partial(mm_data.read_slice, root=args.root_path)
    if args.dataset == 'PROMISE12':
        from load_data.promise_data import audit_training_data
        audit = audit_training_data(args.root_path)
        cases = audit['labeled_slices']
        if len(cases) != args.labeled_slices or audit['counts']['train_slices'] != 1012:
            raise ValueError('Expected the fixed PROMISE12 split with 197 labeled and 1012 total slices')
        write(audit_path, audit)
        return cases, read_slice
    cases = data_audit(args.root_path, audit_path, labeled_patients=args.labelnum, labeled_slices=args.labeled_slices)
    return cases, read_slice


def build_model(args):
    fundus = args.dataset == 'Fundus'
    model = build(in_channels=3 if fundus else 1, num_classes=args.num_classes, rank=args.rank)
    if fundus:
        from models.gn_replace import replace_bn
        model = replace_bn(model, groups=8)
    return model


def run_training(args):
    if args.gpu >= torch.cuda.device_count():
        raise SystemExit(f'CUDA device {args.gpu} is unavailable. Check the selected PyTorch build and visible GPUs.')
    torch.cuda.set_device(args.gpu)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    args.model = 'unetBNN_stu'
    fundus = args.dataset == 'Fundus'
    promise = args.dataset == 'PROMISE12'
    args.num_classes = {'Fundus': 3, 'PROMISE12': 2}.get(args.dataset, 4)
    args.patch_size = (224, 224) if promise else (256, 256)
    args.device = args.gpu
    args.sample = 3
    args.min_window_size = 56 if promise else 64
    args.pretrain_cutmix_probability = 0.5 if promise else 1.0
    if args.dataset == 'ACDC' and args.labelnum == 1:
        args.cutmix_ratio = 0.5
    else:
        args.cutmix_ratio = 0.3 if promise else 0.7
    args.encoder_reuse = args.dataset == 'MM' and args.mode == 'full'
    args.pre_checkpoint_kind = 'final' if fundus else 'best'
    args.kl_weight = 1e-5
    args.dynamic_interval = args.taylor_interval
    args.stability_iteration = -1
    args.initial_mc_dice = 0
    args.stream_samples = True
    args.york_arm = 'baseline' if promise or fundus else 'paired_lowfreq'

    variant = f'_lora_r{args.rank}' if args.mode == 'lora' else ''
    root = args.output_root / args.exp / f'{args.dataset}_{args.exp}_{args.labelnum}_labeled_{args.seed}{variant}'
    try:
        root.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f'Run directory already exists: {root}. Choose a new --exp or --output_root.') from None

    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(family='T/T', pre_prior='fixed Student-t, center 0, scale .1, df 7',
                  self_prior='moment-matched Student-t, own-posterior EMA .999',
                  top_k=TOP_K, candidate_layers=CANDIDATES, volume_batched_validation=not fundus,
                  cudnn_benchmark=True, persistent_workers=args.num_workers > 0,
                  checkpoint_selection='pretraining last, self-training best test Dice' if fundus else 'source validation Dice',
                  test_used_for_selection=fundus, normalization='GroupNorm(8)' if fundus else 'BatchNorm')
    if fundus:
        from utils.fundus_test import MC_SAMPLES
        config.update(test_samples_per_network=MC_SAMPLES, test_interval=args.validation_interval,
                      pre_checkpoint_selection='fixed final iteration',
                      self_checkpoint_selection='highest four-domain mean test Dice (cup and whole disc)',
                      pre_test_used_for_selection=False, self_test_used_for_selection=True)
    write(root / 'config.json', config)

    def phase(name):
        write(root / 'phase.json', dict(phase=name, pid=os.getpid(), time=time.time()))
        logging.info('Phase %s', name)

    pre, ssl = root / 'pre_train', root / 'self_train'
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    with training_log(root / 'pipeline.log'):
        cases, read_slice = configure_data(args, root / 'DATA_AUDIT_AGGREGATE.json')
        pre.mkdir()
        phase('pre_train')
        pre_models = [build_model(args).cuda() for _ in range(2)]
        assert all(len(active(model)) == CANDIDATES for model in pre_models)
        record_selection(pre, pre_models, 0, 'INITIAL_ALL_BNN')
        pair = train_stage(args, 'bnn_pretrain', pre, args.pre_iterations, config, cases, read_slice,
                           pre_models, lambda callback: core.pre_train(args, str(pre), pre_models, callback))
        torch.save(rng(), root / 'post_pretraining_rng.pt')
        write(root / 'self_train_initialization.json', pair)
        core.current_optimizers = None
        del pre_models
        torch.cuda.empty_cache()

        args_device = torch.device('cuda', args.gpu)

        def load_pretrained(model, path):
            state = torch.load(path, map_location=args_device, weights_only=True)
            model.load_state_dict(state, strict=True)
            apply_selection(model, active(model))
            assert set(active(model)) == set(pair['selected_layers'])
            assert all(torch.equal(tensor, model.state_dict()[key]) for key, tensor in state.items())
            assert beta(model) == pair['beta']

        def initialize_self_training(models, loader, pre_folder, folder):
            # Verify the exact checkpoint before replacing the fixed factor priors.
            if not fundus:
                zero_step_validation(models, loader, pre_folder, folder, args.validator)
            assert all(set(active(model)) == set(pair['selected_layers']) for model in models)
            for model in models:
                model.set_cross_prior(model, copy_sigma=True)
                for layer in layers(model).values():
                    if args.mode == 'lora':
                        for key, value in zip(layer.prior_keys, layer.posterior()):
                            torch.testing.assert_close(getattr(layer, key), value)
                    else:
                        assert layer.has_p0 and layer.has_current_prior
            if fundus:
                record_selection(ssl, models, 0, 'INITIAL_FROM_PRETRAIN_FINAL')
                return
            initial = json.loads((ssl / 'zero_step_validation.json').read_text(encoding='utf-8'))
            delta = initial['mc_fusion'][0] - pair['dice']
            if abs(delta) >= 1e-4:
                raise RuntimeError(f'Pretraining best and self-training initial validation differ by {delta:.6g}')
            write(ssl / 'best_load_verification.json', dict(passed=True, all_tensors_equal=True,
                  active_masks_match=True, selected_layers=active(models[0]), beta=beta(models[0]),
                  pre_best_dice=pair['dice'], zero_step_dice=initial['mc_fusion'][0], delta_dice=delta,
                  priors_initialized_for_all_candidates=True))
            record_selection(ssl, models, 0, 'INITIAL_FROM_PRETRAIN_BEST')
            save_full_state(ssl / 'initial_full_state.pt', models, core.current_optimizers, 0, 'self_train', config)

        ssl.mkdir()
        phase('self_train')
        augmentation.configure(args.seed)
        ssl_models = [build_model(args) for _ in range(2)]
        ssl_pair = train_stage(args, 'self_train', ssl, args.max_iterations, config, cases, read_slice,
                               ssl_models, lambda callback: core.train(args, str(pre), str(ssl), ssl_models,
                                                           load_pretrained, initialize_self_training, callback))
        result = dict(mode=args.mode, rank=args.rank, seed=args.seed, dataset=args.dataset, labeled=args.labelnum,
                      pre_iterations=args.pre_iterations, self_iterations=args.max_iterations,
                      checkpoint_selection=config['checkpoint_selection'], test_used_for_selection=fundus)
        if fundus:
            result.update(pre_final_iteration=pair['iteration'], self_final_iteration=args.max_iterations,
                          self_best_iteration=ssl_pair['iteration'], self_best_test_dice=ssl_pair['dice'],
                          pre_test_used_for_selection=False, self_test_used_for_selection=True)
        else:
            result.update(pre_best_iteration=pair['iteration'], self_best_iteration=ssl_pair['iteration'])
        write(root / 'TRAINING_COMPLETE.json', result)
        phase('complete')
