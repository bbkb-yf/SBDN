from functools import lru_cache, partial
import logging
import math
import os
import random
import shutil
import sys
import time
import json

import torch.backends.cudnn as cudnn

import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from tqdm import tqdm
from skimage.measure import label
from scipy import ndimage
from torchvision.transforms.functional import gaussian_blur
from load_data import RandomGenerator, TwoStreamBatchSampler
from models import load_model
from utils.sample_accumulation import sampled_step
from models.shared_encoder import sampled_pair, sampled_step_shared
from models.dynamic_selection import beta, count, snapshot, active
from utils.selection_support import random_window_masks
from utils.repaired_validation import evaluate_pair
from utils import *

ce_loss_blur = nn.CrossEntropyLoss(reduction='none')
dice_for_classes = lru_cache(maxsize=None)(DiceLoss)


def sample_full_pair(model1, model2, image1, image2, samples):
    for _ in range(samples):
        yield model1(image1, sample=True), model2(image2, sample=True)


def stage_evaluation(models, loader, args, iteration, folder, best, phase, *, writer):
    if args.test_monitor is not None:
        record = args.test_monitor(models, iteration, folder, phase)
        writer.add_scalar('Test/domain_equal_dice', record['domain_equal_mean_dice'], iteration)
        for domain, metrics in record['domains'].items():
            for metric in ('cup_dice', 'disc_dice', 'mean_dice'):
                writer.add_scalar(f'Test/domain_{domain}/{metric}', metrics[metric], iteration)
        score = record['domain_equal_mean_dice']
        if record['test_used_for_selection'] and score > best:
            args.save_fundus_best(models, record)
            return score
        return best
    return evaluate_pair(models, loader, args, iteration, folder, best, phase, writer=writer)


def log_training_loss(writer, iteration, model1_loss, model2_loss):
    loss1, loss2 = model1_loss.item(), model2_loss.item()
    logging.info('iteration %d : model1 loss : %f model2 loss : %f', iteration, loss1, loss2)
    writer.add_scalar('Train/loss_model1', loss1, iteration)
    writer.add_scalar('Train/loss_model2', loss2, iteration)
    writer.add_scalar('Train/loss_total', loss1 + loss2, iteration)


def cul_loss(pred, pseudo_mask, mask = None, op = 0, scale = 0.5):
    di_loss_blur = dice_for_classes(pred.shape[1])
    if mask is None:
        loss_ce = ce_loss_blur(pred, pseudo_mask.long()).mean()
        loss_di = di_loss_blur(torch.softmax(pred, dim=1), pseudo_mask.long().unsqueeze(1))
        return loss_ce + loss_di
    loss_target_ce = (ce_loss_blur(pred, pseudo_mask.long()) * mask).sum() / (mask.sum() + 1e-8)
    loss_back_ce = (ce_loss_blur(pred, pseudo_mask.long()) * (1 - mask)).sum() / ((1 - mask).sum() + 1e-8)
    loss_target_di = di_loss_blur(torch.softmax(pred, dim=1), pseudo_mask.long().unsqueeze(1), mask.unsqueeze(1))
    loss_back_di = di_loss_blur(torch.softmax(pred, dim=1), pseudo_mask.long().unsqueeze(1), (1 - mask).unsqueeze(1))
    if op == 1:
        return scale * loss_target_ce + loss_back_ce + scale * loss_target_di + loss_back_di
    elif op == 2:
        return loss_target_ce + scale * loss_back_ce + loss_target_di + scale * loss_back_di
    elif op == 3:
        return loss_back_ce + loss_back_di
    else:
        return loss_target_ce + loss_back_ce + loss_target_di + loss_back_di

def get_ACDC_2DLargestCC(segmentation, num_classes=4):
    """Largest 2D connected component of every (slice, class) - vectorised.

    Semantics are identical to the archived per-(slice, class) loop:
      * one binary mask per foreground class; pixels of any other value are
        dropped, exactly like temp_prob[temp_seg == c];
      * 8-connectivity inside a slice (skimage.measure.label defaults to full
        connectivity for 2D input, i.e. the 3x3 structure used here);
      * when several components tie for the largest pixel count the raster-first
        one wins, which is what np.argmax(np.bincount(labels.flat)[1:]) selected
        (np.argmax returns the first maximum, i.e. the smallest label id);
      * a class with no pixels contributes zeros;
      * the classes are summed, so the result is a float32 label map in 0..num_classes-1.
    The batch is copied device->host once; only the C-level labelling stays per plane.
    """
    if segmentation.ndim != 3:
        raise ValueError('get_ACDC_2DLargestCC expects (N, H, W), got %r'
                         % (tuple(segmentation.shape),))
    N, height, width = segmentation.shape
    if N == 0:
        return torch.Tensor([]).to(segmentation.device)

    labels_in = segmentation.detach().cpu().numpy()          # one device->host copy
    masks = np.empty((num_classes - 1, N, height, width), dtype=bool)
    for k, c in enumerate(range(1, num_classes)):
        np.equal(labels_in, c, out=masks[k])                # == temp_prob[temp_seg == c]
    structure = np.ones((3, 3), dtype=bool)                  # 8-connectivity: skimage's 2D default
    sums = np.zeros((N, height, width), dtype=np.int64)
    for k, c in enumerate(range(1, num_classes)):
        for i in range(N):
            labels, n_components = ndimage.label(masks[k, i], structure=structure)
            if not n_components:
                continue                                     # class absent -> contributes 0
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0                                     # background is not a candidate
            keep = int(sizes.argmax())                       # first maximum == raster-first
            sums[i] += (labels == keep) * c
    out = torch.from_numpy(sums.astype(np.float32))
    return out.to(segmentation.device)

def get_ACDC_masks(output, nms=0):
    probs = F.softmax(output, dim=1)
    _, probs = torch.max(probs, dim=1)  # argmax 取类别
    if nms == 1:
        probs = get_ACDC_2DLargestCC(probs)
    return probs

def worker_init_fn(worker_id, *, seed):
    random.seed(seed + worker_id)


def pre_train(args, snapshot_path, models, dynamic_callback):
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size
    max_iterations = args.pre_iterations
    device = f"cuda:{args.device}"

    model1, model2 = (model.to(device) for model in models)
    teacher_samples = sampled_pair if args.encoder_reuse else sample_full_pair
    optimize_samples = sampled_step_shared if args.encoder_reuse else sampled_step

    dataset_path = str(args.root_path)
    db_train = args.dataset_factory(base_dir=dataset_path,
                            split="train",
                            num=None,
                            transform=transforms.Compose([RandomGenerator(args.patch_size)]))
    db_val = None
    if args.test_monitor is None:
        db_val = args.dataset_factory(base_dir=dataset_path, split="val")
        if args.validation_cases > 0:
            db_val = torch.utils.data.Subset(db_val, range(min(args.validation_cases, len(db_val))))
    total_slices = len(db_train)
    labeled_slice = args.labeled_slices
    print("Total silices is: {}, labeled slices is: {}".format(
        total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))

    unlabeled_idxs = list(range(labeled_slice, total_slices))

    batch_sampler = TwoStreamBatchSampler(
        labeled_idxs, unlabeled_idxs, batch_size, batch_size - args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler,
                             num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
                             pin_memory=True, worker_init_fn=partial(worker_init_fn, seed=args.seed))
    model1.train()
    model2.train()

    kl_weight = args.kl_weight
    valloader = (DataLoader(db_val, batch_size=1, shuffle=False, num_workers=min(args.num_workers, 1))
                 if db_val is not None else None)

    optimizer1 = optim.SGD(model1.parameters(), lr=base_lr,
                           momentum=0.9, weight_decay=0.0001)
    optimizer2 = optim.SGD(model2.parameters(), lr=base_lr,
                           momentum=0.9, weight_decay=0.0001)
    global current_optimizers
    current_optimizers=(optimizer1,optimizer2)

    writer = SummaryWriter(snapshot_path + '/log')

    logging.info("{} iterations per epoch".format(len(trainloader)))

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_pair_score = -float('inf')
    iterator = tqdm(range(max_epoch), ncols=70)
    labeled_half = args.labeled_bs // 2
    cutmix_rng = random.Random(args.seed) if args.pretrain_cutmix_probability < 1.0 else None
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):
            img, mask_raw = sampled_batch['image'].to(device), sampled_batch['label'].to(device).long()
            mask = mask_raw[:args.labeled_bs]

            pred1_list = []
            pred2_list = []
            pred1_soft_list = []
            pred2_soft_list = []
            pred1_u_list = []
            pred2_u_list = []
            pred1_u_soft_list = []
            pred2_u_soft_list = []
            img_pre = img[:args.labeled_bs]
            img_a, mask_a = img[:labeled_half], mask[:labeled_half]
            img_b, mask_b = img[labeled_half:args.labeled_bs], mask[labeled_half:args.labeled_bs]

            target_mask1 = target_mask2 = None
            if cutmix_rng is None or cutmix_rng.random() < args.pretrain_cutmix_probability:
                # Deterministic pretraining uses random windows; BNN uses archived uncertainty windows.
                with torch.no_grad():
                    if getattr(args, 'random_pretrain_cutmix', False):
                        target_mask1 = random_window_masks(img_a.shape[0], img_a.shape[-2], img_a.shape[-1], args.min_window_size, img_a.device)
                        target_mask2 = random_window_masks(img_b.shape[0], img_b.shape[-2], img_b.shape[-1], args.min_window_size, img_b.device)
                    else:
                        for pred1_u, pred2_u in teacher_samples(model1, model2, img_a, img_b, args.sample):
                            pred1_u_list.append(pred1_u)
                            pred2_u_list.append(pred2_u)
                            pred1_u_soft_list.append(torch.softmax(pred1_u, dim=1))
                            pred2_u_soft_list.append(torch.softmax(pred2_u, dim=1))
                        # 不确定图
                        uc_map1_raw = compute_uncertainty_heatmap(pred1_u_soft_list)
                        uc_map2_raw = compute_uncertainty_heatmap(pred2_u_soft_list)
                        # 找到最有可能出现目标的区域 [24, 256, 256]
                        window_size = args.min_window_size
                        target_mask1 = get_max_uncertainty_mask(uc_map1_raw, window_size=window_size)
                        target_mask2 = get_max_uncertainty_mask(uc_map2_raw, window_size=window_size)

                    img_pre, mask = apply_cutmix_half_swap(img_pre, mask, torch.cat([target_mask1, target_mask2], dim=0))
                    img_a, mask_a = img_pre[:labeled_half], mask[:labeled_half]
                    img_b, mask_b = img_pre[labeled_half:args.labeled_bs], mask[labeled_half:args.labeled_bs]
            
            kl_weight = beta(model1)
            if args.stream_samples:
                def sampled_losses(pred1, pred2):
                    first = cul_loss(pred1, mask_a.long(), target_mask1)
                    second = cul_loss(pred2, mask_b.long(), target_mask2)
                    zero = first.new_zeros(())
                    return first, second, zero, zero
                loss_l1, loss_l2, _, _, kl_div1, kl_div2, model1_loss, model2_loss = optimize_samples(
                    model1, model2, img_a, img_b, optimizer1, optimizer2,
                    args.sample, kl_weight, sampled_losses)
            else:
                for s in range(args.sample):
                    pred1 = model1(img_a, sample=True)
                    pred2 = model2(img_b, sample=True)
                    pred1_soft = torch.softmax(pred1, dim=1)
                    pred2_soft = torch.softmax(pred2, dim=1)
    
                    pred1_list.append(pred1)
                    pred2_list.append(pred2)
                    pred1_soft_list.append(pred1_soft)
                    pred2_soft_list.append(pred2_soft)
    
                loss_l1 = 0.0
                loss_l2 = 0.0
                for s in range(args.sample):
                    pred1 = pred1_list[s]
                    pred2 = pred2_list[s]
                    loss1 = cul_loss(pred1, mask_a.long(), target_mask1)
                    loss2 = cul_loss(pred2, mask_b.long(), target_mask2)
                    loss_l1 += loss1 / args.sample
                    loss_l2 += loss2 / args.sample
                kl_div1 = model1.get_kl_div()
                kl_div2 = model2.get_kl_div()
                model1_loss = loss_l1 + kl_weight * kl_div1
                model2_loss = loss_l2 + kl_weight * kl_div2
                loss = model1_loss + model2_loss
                optimizer1.zero_grad()
                optimizer2.zero_grad()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite training loss')
                loss.backward()
                optimizer1.step()
                optimizer2.step()

            iter_num = iter_num + 1
            if iter_num == 1 or iter_num % 10 == 0:
                with open(os.path.join(snapshot_path, 'loss_components.jsonl'), 'a') as component_file:
                    json.dump(dict(iteration=iter_num, kl_weight=kl_weight,
                        active_layers=active(model1), bayesian_parameters=count(model1), kl_per_parameter=[float(kl_div1)/count(model1),float(kl_div2)/count(model2)],
                        supervised=[float(loss_l1),float(loss_l2)], raw_kl=[float(kl_div1),float(kl_div2)],
                        weighted_kl=[float(kl_weight*kl_div1),float(kl_weight*kl_div2)],
                        total=[float(model1_loss),float(model2_loss)]), component_file)
                    component_file.write('\n')
            if iter_num % args.dynamic_interval == 0:
                dynamic_callback((model1,model2),(optimizer1,optimizer2),iter_num,valloader)
                kl_weight = beta(model1)
            if iter_num % 100 == 0 or iter_num == max_iterations:
                with open(os.path.join(snapshot_path, "progress.json"), "w") as progress_file:
                    json.dump(dict(iteration=iter_num, target=max_iterations, pid=os.getpid()), progress_file)
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer1.param_groups:
                param_group['lr'] = lr_
            for param_group in optimizer2.param_groups:
                param_group['lr'] = lr_

            log_training_loss(writer, iter_num, model1_loss, model2_loss)
            logging.info('iteration %d : kl_div1 : %f : kl_div2 : %f' % (iter_num, kl_div1.item(), kl_div2.item()))

            if iter_num % args.validation_interval == 0 or iter_num == max_iterations:
                best_pair_score = stage_evaluation((model1, model2), valloader, args, iter_num,
                                                   snapshot_path, best_pair_score, 'bnn_pretrain', writer=writer)
            if iter_num % args.save_interval == 0:
                save_mode_path = os.path.join(
                    snapshot_path, 'model1_iter_' + str(iter_num) + '.pth')
                torch.save(model1.state_dict(), save_mode_path)
                logging.info("save model1 to {}".format(save_mode_path))

                save_mode_path = os.path.join(
                    snapshot_path, 'model2_iter_' + str(iter_num) + '.pth')
                torch.save(model2.state_dict(), save_mode_path)
                logging.info("save model2 to {}".format(save_mode_path))

            if iter_num >= max_iterations:
                break
            time1 = time.time()
        if args.test_monitor is None:
            logging.info('best MC fusion Dice: %f', best_pair_score)
        if iter_num >= max_iterations:
            iterator.close()
            break
    torch.save(model1.state_dict(), os.path.join(snapshot_path, 'unetBNN_stu_final_model1.pth'))
    torch.save(model2.state_dict(), os.path.join(snapshot_path, 'unetBNN_stu_final_model2.pth'))
    writer.close()

def train(args, pre_snapshot_path, snapshot_path, models, load_net,
          initialize_self_training, dynamic_callback):
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size
    max_iterations = args.max_iterations
    device = f"cuda:{args.device}"

    pre_trained_model1 = os.path.join(pre_snapshot_path, f'{args.model}_{args.pre_checkpoint_kind}_model1.pth')
    pre_trained_model2 = os.path.join(pre_snapshot_path, f'{args.model}_{args.pre_checkpoint_kind}_model2.pth')

    model1, model2 = (model.to(device) for model in models)
    teacher_samples = sampled_pair if args.encoder_reuse else sample_full_pair
    optimize_samples = sampled_step_shared if args.encoder_reuse else sampled_step

    dataset_path = str(args.root_path)
    db_train = args.dataset_factory(base_dir=dataset_path,
                            split="train",
                            num=None,
                            transform=transforms.Compose([RandomGenerator(args.patch_size)]))
    db_val = None
    if args.test_monitor is None:
        db_val = args.dataset_factory(base_dir=dataset_path, split="val")
        if args.validation_cases > 0:
            db_val = torch.utils.data.Subset(db_val, range(min(args.validation_cases, len(db_val))))
    total_slices = len(db_train)
    labeled_slice = args.labeled_slices
    print("Total silices is: {}, labeled slices is: {}".format(
        total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))

    unlabeled_idxs = list(range(labeled_slice, total_slices))

    from load_data import york_augmentation as york
    batch_sampler = york.make_sampler(db_train, labeled_idxs, unlabeled_idxs, batch_size,
                                      batch_size - args.labeled_bs, args.york_arm, snapshot_path)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler,
                             num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
                             pin_memory=True, worker_init_fn=partial(worker_init_fn, seed=args.seed))
    model1.train()
    model2.train()

    kl_weight = args.kl_weight
    valloader = (DataLoader(db_val, batch_size=1, shuffle=False, num_workers=min(args.num_workers, 1))
                 if db_val is not None else None)

    optimizer1 = optim.SGD(model1.parameters(), lr=base_lr,
                           momentum=0.9, weight_decay=0.0001)
    optimizer2 = optim.SGD(model2.parameters(), lr=base_lr,
                           momentum=0.9, weight_decay=0.0001)
    global current_optimizers
    current_optimizers=(optimizer1,optimizer2)
    load_net(model1, pre_trained_model1)
    load_net(model2, pre_trained_model2)


    logging.info('load from {}'.format(pre_trained_model1))
    logging.info('load from {}'.format(pre_trained_model2))
    initialize_self_training((model1, model2), valloader, pre_snapshot_path, snapshot_path)
    writer = SummaryWriter(snapshot_path + '/log')

    logging.info("{} iterations per epoch".format(len(trainloader)))

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = -float('inf')
    iterator = tqdm(range(max_epoch), ncols=70)
    labeled_half = args.labeled_bs // 2
    unlabel_half = (args.batch_size - args.labeled_bs) // 2
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):
            img, mask_raw = sampled_batch['image'].to(device), sampled_batch['label'].to(device).long()

            mask = mask_raw[:args.labeled_bs]
            supervised_before_mix = mask.detach().clone()
            img_u = img[args.labeled_bs:]
            if iter_num % 2 == 1:
                img1_l = args.strong_augmentation_weak(img[:args.labeled_bs])
                img1_u = args.strong_augmentation_weak(img_u)
                img2_l = img[:args.labeled_bs]
                img2_u = args.strong_augmentation(img_u)
            else:
                img1_l = img[:args.labeled_bs]
                img1_u = args.strong_augmentation(img_u)
                img2_l = args.strong_augmentation_weak(img[:args.labeled_bs])
                img2_u = args.strong_augmentation_weak(img_u)
            
            img1 = torch.cat([img1_l, img1_u], dim=0)
            img2 = torch.cat([img2_l, img2_u], dim=0)

            pred1_list = []
            pred2_list = []
            pred1_soft_list = []
            pred2_soft_list = []
            pred1_u_list = []
            pred2_u_list = []
            pred1_u_soft_list = []
            pred2_u_soft_list = []
            # 伪标签
            with torch.no_grad():
                # pred1_tmp = model1(img, sample=False)
                # pred2_tmp = model2(img, sample=False)
                # pred1_label = torch.softmax(pred1_tmp, dim = 1).max(dim = 1)[1].detach().long()
                # pred2_label = torch.softmax(pred2_tmp, dim = 1).max(dim = 1)[1].detach().long()
                for pred1_u, pred2_u in teacher_samples(model1, model2, img, img, args.sample):
                    pred1_u_list.append(pred1_u)
                    pred2_u_list.append(pred2_u)
                    pred1_u_soft_list.append(torch.softmax(pred1_u, dim=1))
                    pred2_u_soft_list.append(torch.softmax(pred2_u, dim=1))
                # 不确定图
                uc_map1_raw = compute_uncertainty_heatmap(pred1_u_soft_list)
                uc_map2_raw = compute_uncertainty_heatmap(pred2_u_soft_list)
                
                pred1_label = torch.mean(torch.stack(pred1_u_soft_list), dim=0).argmax(dim=1).detach().long();
                pred2_label = torch.mean(torch.stack(pred2_u_soft_list), dim=0).argmax(dim=1).detach().long();
                window_size = args.min_window_size
                # 找到不确定最大的窗口 [24, 256, 256]
                target_mask1_l = get_max_uncertainty_mask(uc_map1_raw[:args.labeled_bs], window_size=window_size)
                target_mask2_l = get_max_uncertainty_mask(uc_map2_raw[:args.labeled_bs], window_size=window_size)
                target_mask1_u = get_max_uncertainty_mask(uc_map1_raw[args.labeled_bs:], window_size=window_size)
                target_mask2_u = get_max_uncertainty_mask(uc_map2_raw[args.labeled_bs:], window_size=window_size)

                target_mask1 = torch.cat([target_mask1_l, target_mask1_u], dim = 0)
                target_mask2 = torch.cat([target_mask2_l, target_mask2_u], dim = 0)
                
                # 伪标签 [24, 256, 256]
                pred1_label = get_ACDC_2DLargestCC(pred1_label[args.labeled_bs:], args.num_classes)
                pred2_label = get_ACDC_2DLargestCC(pred2_label[args.labeled_bs:], args.num_classes)
                
                uc_mask1 = uc_map1_raw[args.labeled_bs:] <= uc_map2_raw[args.labeled_bs:]
                uc_mask2 = ~uc_mask1

                pseudo_mask = uc_mask1 * pred1_label + uc_mask2 * pred2_label
                if random.random() < args.cutmix_ratio:
                    if random.random() < 0.5:
                        target_mask2 = target_mask1
                    else:
                        target_mask1 = target_mask2
                    # 标注数据保留不确定最大区域，无标注数据尽可能保留不确定最低区域
                    cutmix_mask1 = torch.cat([1 - target_mask1[:args.labeled_bs], target_mask1[args.labeled_bs:]], dim=0)
                    cutmix_mask2 = torch.cat([1 - target_mask2[:args.labeled_bs], target_mask2[args.labeled_bs:]], dim=0)
                    img1, mask_cut = apply_cutmix_target(img1, torch.cat([mask, pseudo_mask], dim = 0), cutmix_mask1)
                    img2, _ = apply_cutmix_target(img2, torch.cat([mask, pseudo_mask], dim = 0), cutmix_mask2)
                    mask = mask_cut[:args.labeled_bs]
                    pseudo_mask = mask_cut[args.labeled_bs:]
            york.audit_mix(supervised_before_mix, mask, iter_num, snapshot_path)
            img1, img2 = york.replace_pair(img1, img2, args.labeled_bs, args.york_arm, iter_num, snapshot_path)
            # 0-5 12-17
            img1 = torch.cat([img1[:labeled_half], img1[args.labeled_bs:][:unlabel_half]], dim=0)
            # 6-11 18-23
            img2 = torch.cat([img2[labeled_half:args.labeled_bs], img2[args.labeled_bs:][unlabel_half:]], dim=0)

            kl_weight = beta(model1)
            if args.stream_samples:
                def sampled_losses(pred1, pred2):
                    l1 = cul_loss(pred1[:labeled_half], mask[:labeled_half].long(),
                                  target_mask1[:args.labeled_bs][:labeled_half])
                    l2 = cul_loss(pred2[:labeled_half], mask[labeled_half:].long(),
                                  target_mask2[:args.labeled_bs][labeled_half:])
                    u1 = cul_loss(pred1[labeled_half:], pseudo_mask[:unlabel_half],
                                  target_mask1[args.labeled_bs:][:unlabel_half])
                    u2 = cul_loss(pred2[labeled_half:], pseudo_mask[unlabel_half:],
                                  target_mask2[args.labeled_bs:][unlabel_half:])
                    return l1, l2, u1, u2
                loss_l1, loss_l2, loss_u_u1, loss_u_u2, kl_div1, kl_div2, model1_loss, model2_loss = optimize_samples(
                    model1, model2, img1, img2, optimizer1, optimizer2,
                    args.sample, kl_weight, sampled_losses)
            else:
                for s in range(args.sample):
                    pred1 = model1(img1, sample=True)
                    pred2 = model2(img2, sample=True)
                    pred1_soft = torch.softmax(pred1, dim=1)
                    pred2_soft = torch.softmax(pred2, dim=1)
                    pred1_list.append(pred1)
                    pred2_list.append(pred2)
                    pred1_soft_list.append(pred1_soft)
                    pred2_soft_list.append(pred2_soft)
    
                loss_l1 = 0.0
                loss_l2 = 0.0
                loss_u_u1 = 0.0
                loss_u_u2 = 0.0
    
                for s in range(args.sample):
                    pred1 = pred1_list[s]
                    pred2 = pred2_list[s]
                    # 有监督损失
                    loss1 = cul_loss(pred1[:labeled_half], mask[:labeled_half].long(),
                                     target_mask1[:args.labeled_bs][:labeled_half])
                    loss2 = cul_loss(pred2[:labeled_half], mask[labeled_half:].long(),
                                     target_mask2[:args.labeled_bs][labeled_half:])
                    loss_l1 += loss1/ args.sample
                    loss_l2 += loss2/ args.sample
                    # 无监督损失
                    loss_u_u1 += cul_loss(pred1[labeled_half:], pseudo_mask[:unlabel_half],
                                         target_mask1[args.labeled_bs:][:unlabel_half]) / args.sample
                    loss_u_u2 += cul_loss(pred2[labeled_half:], pseudo_mask[unlabel_half:],
                                         target_mask2[args.labeled_bs:][unlabel_half:]) / args.sample
                kl_div1 = model1.get_kl_div()
                kl_div2 = model2.get_kl_div()
    
                consistency_weight = 0.5
                loss_cps1_total = loss_u_u1
                loss_cps2_total = loss_u_u2
                model1_loss = loss_l1 + kl_weight * kl_div1 + consistency_weight * loss_cps1_total
                model2_loss = loss_l2 + kl_weight * kl_div2 + consistency_weight * loss_cps2_total
                loss = model1_loss + model2_loss
                optimizer1.zero_grad()
                optimizer2.zero_grad()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite training loss')
                loss.backward()
                optimizer1.step()
                optimizer2.step()

            iter_num = iter_num + 1
            if iter_num == 1 or iter_num % 10 == 0:
                with open(os.path.join(snapshot_path,'loss_components.jsonl'),'a') as component_file:
                    json.dump(dict(iteration=iter_num,kl_weight=kl_weight,
                        active_layers=active(model1),bayesian_parameters=count(model1),
                        kl_per_parameter=[float(kl_div1)/count(model1),float(kl_div2)/count(model2)],
                        supervised=[float(loss_l1),float(loss_l2)],unsupervised=[float(loss_u_u1),float(loss_u_u2)],
                        consistency_weight=.5,raw_kl=[float(kl_div1),float(kl_div2)],
                        weighted_kl=[float(kl_weight*kl_div1),float(kl_weight*kl_div2)],
                        total=[float(model1_loss),float(model2_loss)]),component_file)
                    component_file.write('\n')
            if iter_num % 100 == 0 or iter_num == max_iterations:
                with open(os.path.join(snapshot_path, "progress.json"), "w") as progress_file:
                    json.dump(dict(iteration=iter_num, target=max_iterations, pid=os.getpid()), progress_file)
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer1.param_groups:
                param_group['lr'] = lr_
            for param_group in optimizer2.param_groups:
                param_group['lr'] = lr_

            log_training_loss(writer, iter_num, model1_loss, model2_loss)
            logging.info('iteration %d : kl_div1 : %f : kl_div2 : %f' % (iter_num, kl_div1.item(), kl_div2.item()))
            if iter_num % 100 == 0:
                logging.info(
                    'iteration %d : loss_u_u1 : %f loss_u_u2 : %f' %
                    (iter_num, loss_u_u1, loss_u_u2))
            # ema自先验
            model1.cross_prior_ema(model1, 0.999)
            model2.cross_prior_ema(model2, 0.999)
            if iter_num % args.dynamic_interval == 0:
                dynamic_callback((model1,model2),(optimizer1,optimizer2),iter_num,valloader)
                kl_weight=beta(model1)

            # if iter_num > 0 and iter_num % args.validation_interval == 0:
            #     model1.eval()
            #     metric_list = 0.0
            #     for i_batch, sampled_batch in enumerate(valloader):
            #         metric_i = test_single_volume(
            #             sampled_batch["image"], sampled_batch["label"], model1, classes=num_classes)
            #         metric_list += np.array(metric_i)
            #     metric_list = metric_list / len(db_val)
            #
            #     performance1 = np.mean(metric_list, axis=0)[0]
            #
            #     mean_hd951 = np.mean(metric_list, axis=0)[1]
            #
            #     if performance1 > best_performance1:
            #         best_performance1 = performance1
            #         save_mode_path = os.path.join(snapshot_path,
            #                                       'model1_iter_{}_dice_{}.pth'.format(
            #                                           iter_num, round(best_performance1, 4)))
            #         save_best = os.path.join(snapshot_path,
            #                                  '{}_best_model1_s.pth'.format(args.model))
            #         torch.save(model1.state_dict(), save_mode_path)
            #         torch.save(model1.state_dict(), save_best)
            #     logging.info(
            #         'iteration %d : model1_mean_dice : %f model1_mean_hd95 : %f' % (iter_num, performance1, mean_hd951))
            #     model1.train()
            #     model2.eval()
            #     metric_list = 0.0
            #     for i_batch, sampled_batch in enumerate(valloader):
            #         metric_i = test_single_volume(
            #             sampled_batch["image"], sampled_batch["label"], model2, classes=num_classes)
            #         metric_list += np.array(metric_i)
            #     metric_list = metric_list / len(db_val)
            #
            #     performance2 = np.mean(metric_list, axis=0)[0]
            #
            #     mean_hd952 = np.mean(metric_list, axis=0)[1]
            #
            #     if performance2 > best_performance2:
            #         best_performance2 = performance2
            #         save_mode_path = os.path.join(snapshot_path,
            #                                       'model2_iter_{}_dice_{}.pth'.format(
            #                                           iter_num, round(best_performance2, 4)))
            #         save_best = os.path.join(snapshot_path,
            #                                  '{}_best_model2_s.pth'.format(args.model))
            #         torch.save(model2.state_dict(), save_mode_path)
            #         torch.save(model2.state_dict(), save_best)
            #
            #     logging.info(
            #         'iteration %d : model2_mean_dice : %f model2_mean_hd95 : %f' % (iter_num, performance2, mean_hd952))
            #     model2.train()
            #     performance = (performance1 + performance2) / 2
            #     if performance > best_performance_combine:
            #         best_performance_combine = performance
            #         save_best1 = os.path.join(snapshot_path,
            #                                       '{}_best_model1.pth'.format(args.model))
            #         save_best2 = os.path.join(snapshot_path,
            #                                       '{}_best_model2.pth'.format(args.model))
            #         torch.save(model1.state_dict(), save_best1)
            #         torch.save(model2.state_dict(), save_best2)
            # 在 train 函数中，找到相同位置的验证代码，替换为：
            if iter_num % args.validation_interval == 0 or iter_num == max_iterations:
                best_performance = stage_evaluation((model1, model2), valloader, args, iter_num,
                                                    snapshot_path, best_performance, 'self_train', writer=writer)
            if iter_num % args.save_interval == 0:
                save_mode_path = os.path.join(
                    snapshot_path, 'model1_iter_' + str(iter_num) + '.pth')
                torch.save(model1.state_dict(), save_mode_path)
                logging.info("save model1 to {}".format(save_mode_path))

                save_mode_path = os.path.join(
                    snapshot_path, 'model2_iter_' + str(iter_num) + '.pth')
                torch.save(model2.state_dict(), save_mode_path)
                logging.info("save model2 to {}".format(save_mode_path))

            if iter_num >= max_iterations:
                break
            time1 = time.time()
        if args.test_monitor is None:
            logging.info('best MC fusion Dice: %f', best_performance)
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()
