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

Following the [MiDSS checkpoint selection procedure](https://github.com/MQinghe/MiDSS/blob/master/code/train.py#L553-L570), we select the Fundus self-training pair with the highest mean Dice on the four test domains, weighting domains equally and averaging cup and whole-disc Dice within each domain. The selected weights and evaluation details are saved in `self_train/unetBNN_stu_best_model{1,2}.pth` and `self_train/best_pair.json`.

Fundus Dice is 0 when both prediction and ground truth are empty. Each training stage writes TensorBoard scalars to its `log/` directory. The curves include the per-network and combined training loss, MRI validation fusion Dice and HD95, and Fundus test Dice by domain and structure. Run `tensorboard --logdir models/SBDN` from the repository root to view them.

`TRAINING_COMPLETE.json` is written after both stages finish and their selected or final weight files pass integrity checks.

For a short startup and checkpoint-handoff run on prepared data, use a distinct experiment name.

```bash
python code/ACDC_SBDN_train.py --root_path /path/to/ACDC --exp SBDN_smoke --gpu 0 --seed 1337 --pre_iterations 2 --max_iterations 2 --taylor_interval 2 --validation_interval 2 --validation_cases 1 --num_workers 0
python code/Fundus_SBDN_train.py --root_path /path/to/Fundus --exp SBDN_smoke --gpu 0 --seed 1337 --pre_iterations 2 --max_iterations 2 --taylor_interval 2 --test_interval 2 --test_cases_per_domain 1 --num_workers 0
```

Run `python code/ACDC_SBDN_train.py --help` for the full argument list.

## Test

Use the training run directory containing `config.json` and `self_train/`. The evaluator reads the source dataset, model mode and LoRA rank from the config, verifies both SHA-256 checksums and restores the selected layers. It uses the paired **best** self-training weights by default. For Fundus, use `--checkpoint final` to evaluate the last pair instead.

```bash
python code/ACDC_SBDN_test.py --run_dir models/SBDN/ACDC_SBDN_3_labeled_1337 --root_path /path/to/ACDC --gpu 0
python code/MM_SBDN_test.py --run_dir models/SBDN/MM_SBDN_4_labeled_1337 --root_path /path/to/MM --gpu 0
python code/PROMISE12_SBDN_test.py --run_dir models/SBDN/PROMISE12_SBDN_7_labeled_1337 --root_path /path/to/PROMISE12 --gpu 0
python code/Fundus_SBDN_test.py --run_dir models/SBDN/Fundus_SBDN_20_labeled_1337 --root_path /path/to/Fundus --gpu 0
```

All test commands draw **five samples per network** (MC5). Each draw processes a complete MRI volume as a batch of slices or up to 12 Fundus images. At each pixel, the network with lower class-averaged predictive variance supplies the argmax of its mean softmax probabilities. Equal variances select network 1 for MRI and a seeded random choice for Fundus. The default test seed is 99142. Training and MRI checkpoint validation use MC3.

### Cross-domain cardiac MRI

Point `--root_path` at the target dataset. Use an ACDC run for MM, SCD or YORK and an MM run for ACDC, SCD or YORK. The first example uses a rank-16 LoRA run.

```bash
python code/CrossDomain_SBDN_test.py --run_dir models/SBDN/ACDC_SBDN_3_labeled_1337_lora_r16 --target MM --root_path /path/to/MM --gpu 0
python code/CrossDomain_SBDN_test.py --run_dir models/SBDN/MM_SBDN_4_labeled_1337 --target ACDC --root_path /path/to/ACDC --gpu 0
python code/CrossDomain_SBDN_test.py --run_dir models/SBDN/ACDC_SBDN_3_labeled_1337 --target SCD --root_path /path/to/SCD --gpu 0
python code/CrossDomain_SBDN_test.py --run_dir models/SBDN/ACDC_SBDN_3_labeled_1337 --target YORK --root_path /path/to/YORK --gpu 0
```

Test readers use the bundled `data_split/` manifests. The paths below are relative to the target root. Class IDs start at 1 in the order shown, with 0 for background. Predictions are remapped by anatomy and classes absent from the target are mapped to background.

| Target | Prepared inputs | Foreground classes |
| --- | --- | --- |
| ACDC | 40 volumes in `data/<id>.h5` with `image` and `label` in Z,H,W order | RV, myocardium, LV |
| MM | 102 volumes in `<vendor>/<phase>/test_image/*.npy` and `test_label/*.npy`. Images are divided by 255. | LV, myocardium, RV |
| PROMISE12 | 10 volumes in `data/<id>.h5` with the same keys as ACDC | Prostate |
| SCD | 90 prepared volumes in `gp/<phase>/<split>_image/*.npy` and `<split>_label/*.npy`. Use normalized images and positive LV masks. | LV |
| YORK | 66 stacks of ordered `gp/<phase>/<split>/*.npz` slices with 2D `img` and `seg` arrays. Images are min-max normalized per slice. | Myocardium, LV |
| Fundus | 271 test ROIs as described above. Saved masks use 1 for rim and 2 for cup. | Cup, whole disc including cup |

SCD and YORK use all annotated phases across the prepared train, val and test folders as external targets. Their manifests contain relative paths only.

### Results

Each invocation creates a fresh folder under `<run_dir>/evaluation/` or uses a new directory specified by `--output_dir`. Add `--save_predictions` to write target-space NPY masks. Use `--limit 1` for one case per domain as a smoke check, or replace `--gpu 0` with `--cpu` for CPU inference.

- `cases.jsonl` contains per-case scores by structure and their mean, using raw predictions.
- `summary.json` contains domain means and their equal-weight average. MM also reports equal-vendor averages for A/B and C/D.
- DSC and IoU are fractions. HD95, directed ASD (prediction to reference) and symmetric ASSD use voxels for MRI and pixels on the 256×256 grid for Fundus. If either mask is empty, both overlaps are zero and all distances equal the grid diagonal between voxel centers.
