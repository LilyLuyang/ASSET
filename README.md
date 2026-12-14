# ASSET

**Joint splice-site classification and tissue-specific usage prediction from DNA sequence.**

ASSET combines dilated residual convolutions, a Transformer encoder, and gated feature fusion to predict the splicing status and usage of a candidate splice site across tissues. This guide documents the training and ablation implementation in `ASSET_ablation_v2.py`.

The current configuration uses a **10,001-bp sequence window** centered on a candidate site and predicts outputs for **hippocampus, liver, and skin**. For each tissue, the model produces two classification logits, representing non-spliced and spliced states, and one usage logit. Usage supervision applies to reliable, experimentally labeled spliced sites.

| Property | Current configuration |
| --- | --- |
| Sequence length | 10,001 bp |
| Supervised position | Index 5,000, using zero-based indexing |
| Tissue order | `hippocampus`, `liver`, `skin` |
| Stored sequence channels | Four nucleotide channels: A, C, G, T |
| Default model input | Four nucleotide channels plus one candidate-site competition channel |
| Model output | Nine raw logits per sequence: three channels per tissue |
| Training | One NVIDIA GPU or multiple GPUs with PyTorch DistributedDataParallel |

## Contents

- [Installation](#installation)
- [Input data](#input-data)
- [Training](#training)
- [Model architecture and objective](#model-architecture-and-objective)
- [Ablation experiments](#ablation-experiments)
- [Validation and model selection](#validation-and-model-selection)
- [Outputs and resuming training](#outputs-and-resuming-training)
- [Loading a checkpoint for prediction](#loading-a-checkpoint-for-prediction)
- [Reproducibility and troubleshooting](#reproducibility-and-troubleshooting)

## Installation

### Requirements

- Linux is the target platform for the supplied NCCL distributed-training workflow.
- An NVIDIA GPU and a compatible NVIDIA driver are required by the training entry point.
- Conda must be available, for example through Miniconda or Miniforge.
- Training and validation HDF5 files must be prepared before starting a training run.

The environment below uses **Python 3.10, PyTorch 2.5.1, and the CUDA 11.8 PyTorch build**. It is a suggested setup derived from the code dependencies, not an export of the original experimental environment. Its packages and GPU execution should be checked on the target machine before a full run. PyTorch provides the selected CUDA build in its [official installation instructions for previous releases](https://pytorch.org/get-started/previous-versions/#v251).

### 1. Get the code

```bash
git clone https://github.com/LilyLuyang/ASSET.git
cd ASSET
```

The commands below assume the training script is named `ASSET_ablation_v2.py`. If a downloaded copy is named `ASSET_ablation_v2(1).py`, save a copy under the command-line filename first:

```bash
cp 'ASSET_ablation_v2(1).py' ASSET_ablation_v2.py
```

### 2. Create and activate the conda environment

Place the accompanying `environment.yml` in the repository root, then run:

```bash
conda env create -f environment.yml
conda activate asset
```

The environment uses conda for Python and pip for the specified Python packages, including the official CUDA-enabled PyTorch wheel.

Alternatively, create the same direct-dependency setup manually in a fresh environment:

```bash
conda create -n asset -c conda-forge --override-channels python=3.10 pip -y
conda activate asset

python -m pip install torch==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu118

python -m pip install \
  numpy==1.26.4 \
  scipy==1.13.1 \
  scikit-learn==1.5.2 \
  h5py==3.11.0 \
  tqdm==4.67.1
```

Optional FLOP reporting uses `fvcore`:

```bash
python -m pip install fvcore
```

Training can run without `fvcore`; the script skips FLOP reporting when it is unavailable. The required third-party imports are PyTorch, NumPy, SciPy, scikit-learn, h5py, and tqdm.

### 3. Check the installation

Run this on a machine or allocated cluster node with GPU access:

```bash
nvidia-smi
python -m pip check

python - <<'PY'
import sys
import h5py
import numpy
import scipy
import sklearn
import torch
import tqdm
from torch.amp import GradScaler, autocast

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("PyTorch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("Visible GPUs:", torch.cuda.device_count())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is required for this training script. Check the GPU allocation, driver, and PyTorch build.")
print("GPU 0:", torch.cuda.get_device_name(0))
PY
```

This checks imports and CUDA availability. Memory requirements depend on the model configuration and batch size. The training entry point uses CUDA explicitly; CPU and Apple MPS training are not implemented. After installing the dependencies, `--help` and `--list` can be used without a GPU.

## Input data

The script consumes prebuilt HDF5 files. Sequence extraction, nucleotide encoding, label construction, and dataset splitting are upstream preprocessing steps.

### Dataset paths

Set these constants in the configuration section of the training script:

```python
TISSUES = ["hippocampus", "liver", "skin"]

TRAIN_H5 = "hippocampus_liver_skin_10001bp_train.h5"
VAL_H5 = "hippocampus_liver_skin_10001bp_val.h5"
TEST_H5 = "hippocampus_liver_skin_10001bp_test.h5"
```

Relative paths are resolved from the working directory used to launch the script. Only `TRAIN_H5` and `VAL_H5` are loaded during training. `TEST_H5` names a held-out dataset for separate evaluation.

### Recommended compact HDF5 layout

Here, `N` is the number of candidate sites and `T = 3` is the number of tissues.

| Dataset | Shape | Content | Requirement |
| --- | --- | --- | --- |
| `X` | `(N, 10001, 4)` | Numeric nucleotide encoding in A, C, G, T channel order | Required |
| `Y` | `(N, 9)` | Center-site classification and usage targets | Required |
| `M` | `(N, 3)` | Reliability mask; positive entries mark usable tissue-site observations | Required |
| `D` | `(N, 3)` | Per-tissue sequencing depth | Optional; enables depth weighting |
| `region` | `(N,)` | Chromosome or region identifiers | Required with the default competition channel |
| `site_pos` | `(N,)` | Integer genomic coordinates of the center sites | Required with the default competition channel |
| `gene` | `(N,)` | Gene identifiers | Required to activate the current tissue-balanced or gene-based sampler |

Record the tissue order as an HDF5 attribute:

```python
f.attrs["tissues"] = "hippocampus,liver,skin"
```

Use the exact comma-separated order, without spaces after the commas. The loader validates label and mask channel counts and checks tissue order when this attribute is present.

Dense labels are also supported: `Y` may have shape `(N, 10001, 9)` with `M` shaped `(N, 10001, 3)`. The loader selects index 5,000. **Depth `D` remains `(N, 3)` in both layouts.** Keep `Y` and `M` consistently compact or dense.

### Target channels

| Tissue | Non-spliced target | Spliced target | Usage target |
| --- | --- | --- | --- |
| Hippocampus | `Y[:, 0]` | `Y[:, 1]` | `Y[:, 2]` |
| Liver | `Y[:, 3]` | `Y[:, 4]` | `Y[:, 5]` |
| Skin | `Y[:, 6]` | `Y[:, 7]` | `Y[:, 8]` |

Each classification pair is `[1, 0]` for a non-spliced site or `[0, 1]` for a spliced site. A pair of `[0, 0]` is treated as unlabeled. Usage targets are fractions in `[0, 1]`. Classification uses reliable, labeled observations; usage supervision uses the subset labeled as spliced.

Store finite values in `Y`, including zero placeholders for missing usage targets, and use `M` and the classification labels to exclude unavailable observations. NaN placeholders can propagate through the tissue-deviation loss even when the corresponding observations are masked.

### Candidate-site competition channel and sequence orientation

With `USE_COMPETITION_CHANNEL = True`, the loader appends a fifth channel marking other candidate sites in the same region within the sequence window. The center position is set to zero. **Keep four channels in the stored `X`; the loader constructs the fifth channel.**

The implementation maps increasing genomic coordinates to increasing sequence indices and does not read strand metadata. DNA orientation must therefore match the coordinate offsets used to build this channel. For negative-strand windows already reverse-complemented into transcript orientation, the channel requires a corresponding strand-aware adaptation. Alternatively, set `USE_COMPETITION_CHANNEL = False` and train a four-channel model consistently. Input-channel configuration and orientation must match between training and prediction.

Train, validation, and test splits are supplied externally. The loader does not enforce chromosome separation or prevent overlapping windows across splits; establish the intended split during preprocessing.

## Training

### Configure resources

Batch size, data-loader workers, and accumulation are source-level settings:

```python
BATCH_SIZE_PER_GPU = 64
NUM_WORKERS = 8
ACCUM_STEPS = 1
```

Reduce `BATCH_SIZE_PER_GPU` if the run exceeds available GPU memory. Worker count applies to each training process, so adjust it to the CPU allocation. The nominal effective batch size is the per-GPU batch size multiplied by the number of GPUs and accumulation steps.

Inspect the available options and ablations:

```bash
python ASSET_ablation_v2.py --help
python ASSET_ablation_v2.py --list
```

### Single-GPU training

```bash
CUDA_VISIBLE_DEVICES=0 python ASSET_ablation_v2.py \
  --ablate none \
  --seed 42 \
  --epochs 30 \
  --save-root ./ablations_v2
```

A plain Python launch runs one process on one GPU.

### Multi-GPU training on one node

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
  --standalone \
  --nproc_per_node=4 \
  ASSET_ablation_v2.py \
  --ablate none \
  --seed 42 \
  --epochs 30 \
  --save-root ./ablations_v2
```

Set the visible GPU list and `--nproc_per_node` to match the resources allocated to the job. `torchrun` configures the NCCL process group. On a cluster, launch it within a job allocation; a bare `srun python ...` does not configure this script's distributed mode.

### Command-line options

| Argument | Default | Description |
| --- | --- | --- |
| `--ablate` | `none` | Select an ablation configuration |
| `--seed` | `42` | Set the experiment seed |
| `--epochs` | `30` | Set the total training budget |
| `--val-every` | `1` | Validate every N epochs; the first epoch of a run or resume and the final epoch are also validated |
| `--save-root` | `./ablations_v2` | Set the parent output directory |
| `--list` | Off | Print the ablation catalogue and exit |
| `--help` | Off | Show command-line help |

Configure data paths, batch size, workers, and other hyperparameters in the script. There are no `--batch-size`, `--device`, `--train-h5`, `--resume`, or standalone evaluation arguments in this entry point.

## Model architecture and objective

### Architecture

```mermaid
flowchart TD
    A["DNA and candidate-site channel"] --> B["Projection and dilated CNN"]
    B --> C["Downsampling and Transformer"]
    C --> D["Projection and upsampling"]
    B --> E["Gated feature fusion"]
    D --> E
    E --> F["Center-site representation"]
    F --> G["Tissue classification heads"]
    F --> H["Shared and tissue-specific usage heads"]
```

In the full model, the Transformer processes the downsampled local CNN representation. The local representation also passes directly to the fusion module.

| Component | Default implementation |
| --- | --- |
| Input projection | 1 × 1 convolution to 128 features |
| Local encoder | Nine residual blocks, two kernel-size-7 convolutions per block, dilations `[1, 2, 4, 8, 16, 32, 64, 128, 256]` |
| Local normalization and activation | GroupNorm with eight groups and GELU |
| Global downsampling | Kernel-size-9 convolution with stride 8, producing 1,251 tokens |
| Transformer | Six encoder layers, eight attention heads, feature width 128, feed-forward width 512 |
| Global reconstruction | Projection followed by linear interpolation to 10,001 positions |
| Fusion | Learned element-wise gate combining local and global features, followed by GroupNorm |
| Readout | Features at position 5,000 |
| Classification | One two-logit MLP per tissue |
| Usage | One shared usage logit plus centered tissue-specific residual logits |

The implementation class is `FractalTransformerRevised`. Training explicitly supplies the tissue count and input-channel count. Use the same explicit arguments when constructing a model for prediction.

### Training objective

The objective combines classification and usage supervision:

- **Classification:** weighted cross-entropy over reliable labeled observations, with class weights `[1.0, 1.5]` and label smoothing `0.05`.
- **Usage fit:** soft-target binary cross-entropy with target entropy subtracted, giving a Bernoulli KL form. An ablation replaces this fit term with Huber loss.
- **Usage agreement:** weighted Pearson and concordance correlation coefficient (CCC) losses encourage correlation and agreement with observed usage.
- **Tissue deviation:** a correlation term compares predicted and observed deviations from each site's mean across its valid spliced tissues, using sites valid in at least two tissues.

Default coefficients are `LAMBDA_USAGE = 2.0`, `LAMBDA_PEARSON = 1.0`, `LAMBDA_CCC = 0.5`, and `LAMBDA_DELTA = 0.75`. Tissue contributions use equal weighting among active tissues by default. The tissue-deviation term is added to the usage sum before normalization by the active usage-tissue weights.

When `D` is available, usage weights follow the square root of depth capped at 100 and are normalized within the selected observations. Missing or all-zero depths use uniform weights. Per-tissue Pearson and CCC terms require at least 16 eligible observations and nonconstant usage targets.

### Optimization and augmentation

| Setting | Default |
| --- | --- |
| Optimizer | AdamW |
| Base learning rate | `5e-5` |
| Transformer learning-rate multiplier | `0.5` |
| Usage-head learning-rate multiplier | `0.5` |
| Weight decay | `1e-2` |
| Adam betas | `(0.9, 0.98)` |
| Schedule | Three warmup epochs followed by cosine decay; base-group floor `1e-6` |
| Gradient clipping | Maximum norm `1.0` |
| Precision | CUDA automatic mixed precision with gradient scaling |
| Early stopping | Disabled |
| Distal masking | On 30% of training examples, zero all input channels outside ±500 bp |
| Reverse-complement augmentation | Disabled |

Validation data are loaded without training augmentations. The learning-rate multipliers above reflect the actual optimizer groups; older comments and status messages in the script describe different usage-head ratios.

## Ablation experiments

For example, remove the global Transformer branch:

```bash
torchrun --standalone --nproc_per_node=4 ASSET_ablation_v2.py \
  --ablate no-global \
  --seed 42 \
  --epochs 30 \
  --save-root ./ablations_v2
```

Use the same dataset splits, epoch budget, hardware configuration, and seed set when comparing configurations.

| Ablation | Configuration change |
| --- | --- |
| `none` | Reference configuration |
| `no-global` | Remove the Transformer branch |
| `no-local` | Remove the dilated CNN; the Transformer receives projected input features |
| `no-dilation` | Use dilation 1 in all nine local blocks |
| `short-dilations` | Use six blocks with dilations `[1, 2, 4, 8, 16, 32]` |
| `no-gated-residual` | Use ordinary residual additions in local blocks |
| `fusion-sum` | Sum local and global representations |
| `fusion-concat` | Project concatenated local and global representations |
| `shallow-transformer` | Reduce the Transformer to two layers |
| `shared-heads` | Use shared classification and usage output modules |
| `balance-sample` | Weight tissue losses by their active sample counts |
| `balance-sqrt` | Weight tissue losses by the square root of their active sample counts |
| `liver-downweight` | Apply a liver loss multiplier of `0.3` |
| `liver-upweight` | Apply a liver loss multiplier of `3.0` |
| `usage-shared-delta` | Select shared-plus-residual usage heads; already enabled in the reference |
| `usage-film` | Use a shared usage head with tissue-specific FiLM modulation |
| `distal-mask` | Mask outside ±500 bp with probability `0.30`; already enabled in the reference |
| `distal-mask-strong` | Mask outside ±300 bp with probability `0.50` |
| `competition-channel` | Enable the fifth input channel; already enabled in the reference |
| `mindist-full` | Select candidate sites separated by at least 10,001 bp before sampler padding |
| `mindist-5k` | Select candidate sites separated by at least 5,000 bp before sampler padding |
| `gene-cap8` | Sample up to eight sites per gene before distributed padding |
| `gene-cap4` | Sample up to four sites per gene before distributed padding |
| `gene-sqrt` | Sample with weights inverse to the square root of sites per gene |
| `huber-usage` | Replace the usage BCE fit term with Huber loss |
| `no-fusion-norm` | Remove normalization after feature fusion |

**Sampling configuration matters.** The default `TISSUE_SAMPLING = "inverse"` takes precedence over gene and minimum-distance sampling. To run those comparisons, set `TISSUE_SAMPLING = "none"` for both the corresponding reference and ablation runs, use a fresh output root, and provide `gene` metadata. Minimum-distance sampling also requires `region` and `site_pos`.

The current tissue-balanced sampler also requires the `gene` dataset to be present, although its sampling weights are calculated from `M`. Without `gene`, the script warns and falls back to ordinary sampling. The default tissue sampler draws with replacement and caps relative sampling weights at 5.

Minimum-distance constraints apply to distinct selected sites within each region. The sampler may repeat selected sites to maintain a fixed epoch length, even on one GPU; distributed padding may introduce additional repeats.

The `usage-shared-delta`, `distal-mask`, and `competition-channel` entries currently reproduce their respective default settings. Treat them as configuration aliases, rather than evidence from a changed component.

For repeated runs with several seeds:

```bash
for seed in 42 1 7; do
  torchrun --standalone --nproc_per_node=4 ASSET_ablation_v2.py \
    --ablate none \
    --seed "$seed" \
    --epochs 30 \
    --save-root ./ablations_v2
done
```

## Validation and model selection

### Reported metrics

| Prediction task | Metrics |
| --- | --- |
| Splicing status | AUROC, average precision (labeled AUPRC), binary F1, Top-1, Top-0.5 |
| Usage at true spliced sites | Pearson correlation, Spearman correlation, MAE, RMSE, and sample count |
| Usage by read depth | Correlations for depth thresholds 0, 10, and 30 |
| Tissue-specific deviation | Pearson and Spearman correlations between within-site centered tissue usages |

Binary F1 uses a spliced-probability threshold of 0.5. It is not macro F1. For a tissue with `P` positive labels, Top-1 is the positive fraction among its `P` highest-ranked predictions. Top-0.5 uses the top `max(1, floor(P / 2))` predictions.

Usage metrics use reliable true spliced observations and are unweighted, even when training uses depth weighting. The optional training depth floor does not filter the overall validation usage metrics; depth strata are reported separately. Undefined correlations are handled explicitly, including tissues with constant usage targets.

### Best-checkpoint score

The best checkpoint maximizes a composite validation score:

| Component | Weight |
| --- | ---: |
| Mean AUROC | 0.15 |
| Mean average precision | 0.10 |
| Mean Top-1 | 0.10 |
| Mean binary F1 | 0.05 |
| Mean usage Pearson correlation | 0.30 |
| Mean usage Spearman correlation | 0.20 |
| Average of tissue-deviation Pearson and Spearman correlations | 0.10 |

`SCORE_TISSUES` controls the six per-tissue means in the selection score and defaults to all tissues. The tissue-deviation component is computed across all configured tissues. Nonfinite values are excluded from tissue means; a mean with no finite values and nonfinite tissue-deviation correlations contribute zero. Selection is based on this score, rather than minimum validation loss.

The training script does not evaluate the held-out test file. Perform final test evaluation separately with the selected checkpoint. Distributed validation uses a padded sampler when the sample count is not divisible by the GPU count, and the gathered predictions are not deduplicated. Use a separate single-process evaluation or explicit deduplication when exact per-site test counts are required.

## Outputs and resuming training

For `--ablate none --seed 42 --save-root ./ablations_v2`, the run directory is `ablations_v2/none/`.

| Output within the run directory | Description |
| --- | --- |
| `config.json` | Recorded configuration values |
| `train_log.csv` | Losses, learning rates, and metrics for epochs with validation |
| `best_model.pth` | Full checkpoint with the highest validation score |
| `last_checkpoint.pth` | Full checkpoint from the latest completed epoch |
| `epochs/epoch_001.pth`, etc. | Full checkpoint for each completed epoch |
| `ASSET_best_validation_usage.npz` | Observed usage, predicted usage, and depth for the best validation checkpoint |

The compressed NumPy archive contains keys such as `hippocampus_true`, `hippocampus_pred`, and `hippocampus_depth`, with corresponding keys for liver and skin. These are filtered arrays of reliable true spliced validation observations, rather than predictions for every input row. Tissue arrays can have different lengths and do not provide a shared row index or site identifiers.

For a nondefault seed, the run name includes the seed; for example, `--ablate none --seed 7` writes to `none-seed7/`.

### Resume an interrupted run

Rerun the same command with the same configuration and output directory. If `last_checkpoint.pth` exists, the script automatically restores model, optimizer, scheduler, and mixed-precision scaler states and continues from the next epoch.

An existing checkpoint causes the script to reject changes to its recorded configuration, including a changed `--epochs` value. For a new experiment, choose a different `--save-root`. To resume an interrupted experiment, preserve its original settings.

Console and CSV epoch indices start at zero, while checkpoint filenames start at `epoch_001.pth`. The checkpoint's `epoch` field records the next epoch to run.

## Loading a checkpoint for prediction

The following example predicts one batch from the held-out HDF5 file using a trusted checkpoint produced by this script. Use the training source version, tissue order, sequence orientation, and data conventions that produced the checkpoint. The example expects the script to be importable as `ASSET_ablation_v2`.

```python
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import ASSET_ablation_v2 as asset

run_dir = Path("ablations_v2/none")
with (run_dir / "config.json").open() as handle:
    config = json.load(handle)

# Restore the recorded architecture and input-channel settings.
for key in asset.CONFIG_KEYS:
    if key in config:
        setattr(asset, key, config[key])

# TISSUES and sequence/data constants must match the original training source;
# they are not all stored in config.json.
dataset = asset.SpliceH5Dataset(asset.TEST_H5, training=False)
loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

device = torch.device("cuda:0")
model = asset.FractalTransformerRevised(
    input_channels=dataset.n_channels,
    tissues=asset.TISSUES_N,
    seq_len=asset.SEQ_LEN,
).to(device)

checkpoint = torch.load(
    run_dir / "best_model.pth",
    map_location="cpu",
    weights_only=False,
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

x, _, _, _ = next(iter(loader))
with torch.inference_mode():
    logits = model(x.to(device)).reshape(x.shape[0], asset.TISSUES_N, 3)
    spliced_probability = logits[:, :, :2].softmax(dim=-1)[:, :, 1]
    predicted_usage = logits[:, :, 2].sigmoid()

print("Tissue order:", asset.TISSUES)
print("Spliced probabilities:", spliced_probability.cpu().numpy())
print("Predicted usage:", predicted_usage.cpu().numpy())
```

Each tissue's classification pair uses its own softmax, and its usage channel uses a sigmoid. Usage is trained conditionally on true spliced sites; interpret it together with the splicing-status prediction. Run a separate full-dataset evaluation to calculate held-out performance.

## Reproducibility and troubleshooting

### Record an experiment

Preserve the source code or commit, dataset split definitions, tissue order, and resolved package versions with each experiment. `config.json` records many settings but omits tissue names, data paths, sequence length, and some loss and optimizer constants.

After a successful installation, export the resolved environment:

```bash
conda env export --no-builds > environment-resolved.yml
python -m pip freeze > requirements-resolved.txt
```

The accompanying environment file pins direct Python dependencies; it is not a complete lockfile of transitive dependencies. The script seeds Python, NumPy, and PyTorch, but enables cuDNN benchmarking and does not save random-number-generator states in checkpoints. Repeated seeds and resumed runs should therefore not be assumed to be bitwise identical.

### Common issues

| Issue | What to check |
| --- | --- |
| `torch.cuda.is_available()` is `False` | GPU allocation, NVIDIA driver visibility, and whether the installed PyTorch build includes CUDA |
| Import error for `torch.amp.GradScaler` | Activate the intended environment and use the documented PyTorch version |
| HDF5 file not found | Update `TRAIN_H5` and `VAL_H5`, or launch from the directory containing those files |
| Missing `region` or `site_pos` | Provide these datasets for the default competition channel, or configure a four-channel training run |
| Incorrect label or mask channel count | Match `Y`, `M`, and `TISSUES`; the current configuration expects nine label channels and three mask channels |
| Tissue-order error | Match the `tissues` attribute exactly to the configuration order |
| CUDA out of memory | Lower `BATCH_SIZE_PER_GPU` and retry with an appropriate fresh run directory |
| Unrecognized command-line argument | Use `--help`; configure unsupported settings in the source |
| Configuration mismatch on resume | Resume with the original configuration or choose a new `--save-root` |
| Gene-sampling ablation has no effect | Set `TISSUE_SAMPLING = "none"` and supply the required metadata |
| Tissue-balanced sampling falls back | Supply the `gene` dataset as required by the current sampler initialization |
| FLOP report is skipped | Install optional `fvcore`; FLOP reporting is not needed for training |

The script reports parameter counts from the instantiated model and can attempt FLOP profiling. Use those configuration-specific results when reporting computational cost.

## Documentation and support

- [ASSET repository](https://github.com/LilyLuyang/ASSET)
- [Report an issue](https://github.com/LilyLuyang/ASSET/issues)
- [PyTorch installation instructions for previous versions](https://pytorch.org/get-started/previous-versions/)
- [Conda environment management](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html)

When reporting results or an issue, include the ASSET commit or source version, ablation name, tissue order, environment, and relevant configuration.
