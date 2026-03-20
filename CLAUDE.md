# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LED (Lighting Every Darkness) is a calibration-free pipeline for RAW image denoising in extremely low-light conditions. It includes two main papers:
- **LED** (ICCV 2023): Calibration-free RAW denoising using 2 paired images
- **UltraLED** (NeurIPS 2025): Extension for ultra-high dynamic range scenes

The codebase is built on top of [BasicSR](https://github.com/XPixelGroup/BasicSR) and uses PyTorch.

## Installation

```bash
# Install via provided script (includes custom rawpy)
bash install.sh
conda activate LED-ICCV23
```

**Note:** The project requires a customized `rawpy` package from ELD for benchmark evaluation. See `docs/install.md` for manual installation details.

## Project Structure

```
led/                    # Main package
  train.py              # Training pipeline entry point
  test.py               # Testing pipeline entry point
  archs/                # Network architectures (UNet, Restormer, NAFNet, RepNR)
  data/                 # Dataset classes and noise generators
  models/               # Model implementations (RAWImageDenoisingModel, LEDFinetuneModel)
  losses/               # Loss functions
  metrics/              # Evaluation metrics (PSNR, SSIM)
  utils/                # Utilities (options, registry, logging)
options/                # YAML configuration files
  base/                 # Base configs for datasets, networks, training
  LED/                  # LED-specific experiment configs
  UltraLED/             # UltraLED experiment configs
scripts/                # Utility scripts
  image_process.py      # Inference on custom RAW images
  benckmark.py          # Benchmark evaluation script
  data_preparation/     # Data preprocessing scripts
```

## Key Architecture Components

### RepNR (Reparameterizable Noise-aware) Block

The core innovation is in `led/archs/repnr_utils.py`:

- `RepNRConv2d`: Wraps Conv2d with camera-specific alignment parameters
- `RepNRBase`: Base class for RepNR architectures with pretrain/finetune/deploy modes
- `build_repnr_arch_from_base()`: Converts any Conv2d-based architecture to RepNR

Training phases:
1. **Pretrain**: Train with virtual camera noise model
2. **Finetune**: Two-stage optimization (align_iter + oomn_iter)
3. **Deploy**: Reparameterize to original architecture for inference

### Configuration System

Options use YAML with `base` key inheritance (see `led/utils/options.py`):

```yaml
base:
  - options/base/dataset/...
  - options/base/network_g/...
name: ExperimentName
model_type: RAWImageDenoisingModel
```

Configs are merged recursively - child configs override base configs.

## Common Commands

### Training

```bash
# Single GPU training
python led/train.py -opt options/LED/pretrain/MM22_PMN_Setting.yaml

# Multi-GPU distributed training
bash scripts/dist_train.sh [NUM_GPUS] [CONFIG_PATH]
bash scripts/dist_train.sh 4 options/LED/pretrain/MM22_PMN_Setting.yaml

# Auto-resume from latest checkpoint
python led/train.py -opt [CONFIG] --auto_resume

# Debug mode (adds debug_ prefix, reduces frequencies)
python led/train.py -opt [CONFIG] --debug

# Override config values
python led/train.py -opt [CONFIG] --force_yml train:total_iter=1000
```

### Testing/Evaluation

```bash
# Using test.py directly
python led/test.py -opt options/base/test/base.yaml \
    --force_yml \
    name=test_exp \
    path:pretrain_network_g=path/to/model.pth \
    base:1=options/base/dataset/test/SID_SonyA7S2_val_split.yaml

# Using benchmark script (simpler)
python scripts/benckmark.py \
    -t test_tag \
    -p pretrained/model.pth \
    --dataset SID SonyA7S2 \
    --led \
    --save_img
```

### Inference on Custom Images

```bash
# Process your own RAW images
python scripts/image_process.py \
    -p pretrained/network_g/model.pth \
    --data_path /path/to/raw/images/ \
    --save_path output/ \
    --ratio 100.0 \
    --led

# UltraLED inference
python scripts/image_process_ultraled.py \
    -p ratio_estimator.pth \
    -pd denoiser.pth \
    --data_path /path/to/images/ \
    --save_path output/
```

### Data Preparation

```bash
# Extract training patches from SID dataset
python scripts/data_preparation/extract_bayer_subimages_with_metadata.py \
    --data-path datasets/ICCV23-LED/Sony/long \
    --save-path datasets/ICCV23-LED/Sony_train_long_patches \
    --suffix ARW \
    --n-thread 10

# Convert RAW to numpy for faster loading
python scripts/data_preparation/bayer_to_npy.py \
    --data-path datasets/ICCV23-LED/Sony \
    --save-path datasets/ICCV23-LED/Sony_npy \
    --suffix ARW \
    --n-thread 8

# Run all acceleration steps
bash scripts/data_preparation/accelerate.sh
```

## Key Model Types

- `RAWImageDenoisingModel`: Standard training with virtual/calibrated noise generator
- `LEDFinetuneModel`: Two-stage finetuning on real camera data
- `raw_denoising_model.py`: Legacy models

## Important Paths

- Training outputs: `experiments/[EXPERIMENT_NAME]/`
- Test outputs: `results/[TEST_NAME]/`
- Datasets: `datasets/ICCV23-LED/`
- Pretrained models: `pretrained/network_g/`

## Model Zoo

Pretrained models and configs are documented in `docs/pretrained-models.md`. Key checkpoints:
- LED pretrain models (virtual cameras): `options/LED/pretrain/`
- LED finetune models: `options/LED/finetune/`
- UltraLED models: `options/UltraLED/`

## Testing Notes

- Use `--led` flag for LED-finetuned models (loads `params_deploy` instead of `params`)
- For NAFNet/Restormer models from v0.1.1, add `-opt options/base/network_g/nafnet.yaml` or `restormer.yaml`
- Benchmark metrics require EMoR calibration data in `datasets/EMoR/`

## Development

See `docs/develop.md` for:
- Adding RepNR blocks to custom architectures
- Using the noisy pair generator
- Creating new dataset configs

## License

The code is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for non-commercial use only. Commercial use requires formal permission.

使用中文回答我的问题添加的注释也用中文。