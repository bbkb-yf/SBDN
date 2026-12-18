# SBDN

This repository provides the full-kernel and Bayesian LoRA variants of SBDN for ACDC, M&Ms, PROMISE12, and Fundus. The two networks use Student-t posteriors and adapt their Student-t priors during semi-supervised training. Each dataset entry point runs supervised Bayesian pretraining followed by semi-supervised self-training.

## Code layout

- `code/models/` contains the network architecture and Bayesian layer selection.
- `code/load_data/` contains the dataset readers, preprocessing, and augmentations.
- `code/utils/` contains training helpers, validation, and evaluation metrics.

## Setup

Use a Python environment with matching CUDA builds of PyTorch and torchvision. Install the remaining packages with `python -m pip install -r requirements.txt`.

### MRI data

Copy the corresponding MRI split files from `data_split/` into the prepared dataset root. ACDC and PROMISE12 use the following HDF5 layout. PROMISE12 also uses `labeled.list`.

```text
ACDC/
├── train_slices.list
├── train.list
├── val.list
├── test.list
└── data/
    ├── slices/<slice_id>.h5
    └── <volume_id>.h5
```

Each HDF5 file contains `image` and `label`. Training files contain 2D slices. Validation files contain volumes in `[Z, H, W]` order.

- ACDC follows the SSL4MIS data preparation and patient-level semi-supervised setup. The first 32 training slices are labeled for `--labelnum 1`, and the first 68 for `--labelnum 3`, with whole patients kept together. [SSL4MIS ACDC data](https://github.com/HiLab-git/SSL4MIS/tree/master/data/ACDC).
- M&Ms uses the A/B training and validation files `AB_train_slices.list` and `AB_val.list`. The prepared NPY paths follow the manifests, with slices under `A/ED/train_image/slices/` and volumes under `A/ED/val_image/`, for example. Put labels in the matching `train_label` and `val_label` directories. The first 35 training slices cover four full labeled volumes. The four `test_*.list` files identify the held-out vendor splits.
- PROMISE12 uses the fixed seven labeled cases (197 slices), five validation cases, and ten held-out test cases. The optional `code/load_data/promise_data.py` utility builds the HDF5 layout from the project's raw MHD and prepared validation/test NPY layout. It requires SimpleITK.

SCD and YORK serve as cross-dataset evaluation targets in the paper's cardiac protocols.

### Fundus data

We use the four-domain Fundus data distributed with MiDSS (CVPR 2024). [MiDSS dataset release](https://github.com/MQinghe/MiDSS#readme).

Use the prepared RGB ROI directory as `--root_path`, with `Domain1` through `Domain4` directly inside it. The included `data_split/Fundus/split.json` records 20 labeled and 769 unlabeled training images, plus 271 testing images across the four domains. Each domain's paths follow `train/ROIs/image/` and `test/ROIs/image/`, with masks in the matching `mask/` directories. Only the labeled training samples load masks into the training data loader.

## Train

From the repository root, launch the two stages with one command. `--gpu` selects an index among the visible CUDA devices.

```bash
python code/ACDC_SBDN_train.py --root_path /path/to/ACDC --gpu 0 --labelnum 3 --seed 1337
python code/MM_SBDN_train.py --root_path /path/to/MM --gpu 0 --labelnum 4 --seed 1337
python code/PROMISE12_SBDN_train.py --root_path /path/to/PROMISE12 --gpu 0 --labelnum 7 --seed 1337
python code/Fundus_SBDN_train.py --root_path /path/to/Fundus --gpu 0 --labelnum 20 --seed 1337
```

### Bayesian LoRA

All four training commands default to `--mode full`. Append `--mode lora --rank 16` for the low-rank variant. The default LoRA rank is 16. Use a positive integer such as 8, 16, or 32. Each run uses one rank throughout both stages.

```bash
python code/ACDC_SBDN_train.py --root_path /path/to/ACDC --gpu 0 --labelnum 3 --seed 1337 --mode lora --rank 16
```

Both variants start with all 13 decoder candidates active. Every 1,000 steps by default, the two networks average their Taylor scores on labeled training data and select four layers. Self-training inherits the selected layers from pretraining.

In `code/models/lora_model.py`, the effective convolution kernel is `W_base + B @ A` after flattening the input and spatial dimensions. Active layers freeze the base convolution and sample Student-t factors with a moment-matched KL term. Inactive layers train the base convolution and retain their frozen factor means. Taylor scoring uses the effective kernel. The KL weight uses the full-kernel reference count divided by the active factor count, multiplied by 1e-5. M&Ms LoRA runs the encoder on each MC pass.

LoRA run directories end in `_lora_r<rank>`, for example `models/SBDN/ACDC_SBDN_3_labeled_1337_lora_r16/`. Use the mode and rank in `config.json` when loading checkpoints.

### Training settings and outputs

The defaults are 10,000 pretraining steps and 30,000 self-training steps. ACDC, M&Ms, and Fundus use 24 samples per batch at 256×256 (12 labeled). PROMISE12 uses 16 at 224×224 (8 labeled). The output root defaults to `models/`. Set `--exp` or `--output_root` to run again with the same seed and split.

```text
models/SBDN/ACDC_SBDN_3_labeled_1337/
├── config.json
├── pipeline.log
├── pre_train/
│   ├── log.txt
│   ├── log/
│   ├── best_pair.json
│   ├── unetBNN_stu_best_model1.pth
│   └── unetBNN_stu_best_model2.pth
└── self_train/
    ├── log.txt
    ├── log/
    ├── best_pair.json
    ├── unetBNN_stu_best_model1.pth
    └── unetBNN_stu_best_model2.pth
```

For MRI, each stage selects the checkpoint pair by mean foreground Dice on the source validation set using three Monte Carlo samples per network and pixel-wise uncertainty fusion. The validator sends the whole volume as a single batch, so its Monte Carlo estimates can differ from older slice-by-slice logs.

Fundus has no separate validation split. Every 500 steps by default and at each stage's last step, each network makes **five stochastic forward passes per test batch**. The two predictions are fused pixel-wise by lower predictive variance. `test_history.jsonl` records raw cup and whole-disc Dice for each domain and the domain-equal mean. The fixed last pretraining pair initializes self-training. Both stages save their fixed last pair as `unetBNN_stu_final_model{1,2}.pth`, with `FINAL_PAIR.json` recording the iteration and checksums. Pretraining scores are logged only.

**Fundus self-training uses the test split for checkpoint selection.** At each evaluation, we average cup and whole-disc Dice within each domain and give the four domains equal weight. The highest score selects both networks from the same iteration. Ties retain the earlier pair. Use `self_train/unetBNN_stu_best_model{1,2}.pth` for the selected pair. The file `self_train/best_pair.json` records the step, scores and checksums. The selected score is subject to selection bias and should not be reported as an independent held-out estimate.

Fundus Dice is 0 when both prediction and ground truth are empty. Each training stage writes TensorBoard scalars to its `log/` directory. The curves include the per-network and combined training loss, MRI validation fusion Dice and HD95, and Fundus test Dice by domain and structure. Run `tensorboard --logdir models/SBDN` from the repository root to view them.

`TRAINING_COMPLETE.json` is written after both stages finish and their selected or final weight files pass integrity checks.

For a short startup and checkpoint-handoff run on prepared data, use a distinct experiment name.

```bash
python code/ACDC_SBDN_train.py --root_path /path/to/ACDC --exp SBDN_smoke --gpu 0 --seed 1337 --pre_iterations 2 --max_iterations 2 --taylor_interval 2 --validation_interval 2 --validation_cases 1 --num_workers 0
python code/Fundus_SBDN_train.py --root_path /path/to/Fundus --exp SBDN_smoke --gpu 0 --seed 1337 --pre_iterations 2 --max_iterations 2 --taylor_interval 2 --test_interval 2 --test_cases_per_domain 1 --num_workers 0
```

Run `python code/ACDC_SBDN_train.py --help` for the full argument list.
