# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Project overview

This repository implements a compact convolutional denoising autoencoder (DAE) in PyTorch. It auto-detects an image dataset on the `D:/` drive, organizes it under the local `data/` directory, trains the model, and reports PSNR/SSIM along with sample denoised outputs.

## Environment and dependencies

- Python project using PyTorch; dependencies are listed in `requirements.txt` and should be installed with:
  - `pip install -r requirements.txt`
- Core libraries: `torch`, `torchvision`, `Pillow`, `numpy`, `scikit-image`, `tqdm`, and `tensorflow-datasets` (optional fallback for DIV2K).

## Core workflows and commands

All commands are intended to be run from the project root.

### 1. Dataset detection and setup

Prepare the `data/` tree by scanning `D:/` for a training dataset and known test sets (BSD68, Set12, Kodak):

- Detect datasets and populate `data/train` and `data/test`, writing a summary to `outputs/data_info.json`:
  - `python src/check_data.py`

Behavior:
- Prefers `D:/dataset` if it exists; otherwise scans top-level folders on `D:/` and picks the one with the most images as the training set.
- For DIV2K-like folders, copies into `data/train/DIV2K/`; otherwise links/copies into `data/train/custom/`.
- Known test sets found anywhere under `D:/` are mirrored into `data/test/<NAME>/`.
- If no dataset is found, attempts an optional TensorFlow Datasets DIV2K download, then exits with error on failure.

### 2. Training the denoising autoencoder

Train the convolutional DAE on patches from the prepared training set:

- Default training run (uses `data/train` and `data/test/BSD68` prepared by `check_data.py`):
  - `python src/train_dae.py`
- Commonly adjusted arguments:
  - `--epochs` (default `1`): number of training epochs.
  - `--batch-size` (default `16`): mini-batch size.
  - `--patch` (default `64`): square patch size for crops.
  - `--noise-std` (default `25.0` on 0–255 scale): Gaussian noise level.
  - `--data-root`, `--train-dir`, `--test-dir`: override dataset locations if you do not want to rely on `check_data.py`.

Outputs and side effects:
- Logs: `logs/train.log` (overwritten each run) plus console logging.
- Checkpoints per epoch: `checkpoints/dae_epoch{NN}_psnr{PSNR}.pth`.
- Best checkpoint: `checkpoints/best_dae.pth` (copied from the epoch with highest PSNR, or the last epoch if no PSNR could be computed).
- Run summary: `outputs/run_summary.json`, containing dataset info (merged with `outputs/data_info.json` if present), noise level, epoch count, best PSNR/SSIM, and best checkpoint path.

### 3. Evaluating a checkpoint and generating sample outputs

Evaluate a trained checkpoint on a test set (or a fallback subset of the training set) and write denoised image samples:

- Basic evaluation on BSD68, saving outputs under `outputs/eval_BSD68`:
  - `python src/eval.py --checkpoint checkpoints/best_dae.pth --output outputs/eval_BSD68`
- Useful arguments:
  - `--input`: image folder to denoise (default `data/test/BSD68`).
  - `--patch` (default `64`): evaluation patch size.
  - `--noise-std` (default `25.0` on 0–255 scale): noise level used when corrupting clean images before denoising.

Behavior and outputs:
- Computes PSNR and SSIM over all images in the chosen input directory (or up to 10 training images if no test set is available).
- Writes up to the first 10 noisy / denoised / ground-truth triplets as PNGs in the specified output directory.
- Prints average PSNR/SSIM to stdout.
- Updates `outputs/run_summary.json` with the latest PSNR, SSIM, and checkpoint path.

### 4. Tests and linting

There is currently no dedicated automated test suite or lint configuration in this repository. If you add tests (e.g., with `pytest`) or linters (e.g., `ruff`, `black`, or `flake8`), prefer to document the exact commands in this file and/or `README.md`.

## Architecture overview

High-level structure:

- **Top-level directories**
  - `src/`: all Python source code.
  - `data/`: training and test datasets arranged by `check_data.py` (not checked into version control).
  - `checkpoints/`: model checkpoints written by training.
  - `outputs/`: JSON summaries and sample images from data setup and evaluation.
  - `logs/`: training logs.

- **Core modules**
  - `src/utils.py`
    - Defines `get_project_root()` used across scripts to locate the repo root.
    - Implements `list_images()` for recursive image discovery with a fixed extension whitelist.
    - Encapsulates dataset discovery on `D:/` via `detect_datasets()`, choosing the largest-image-count top-level folder as the training set and locating known test sets (BSD68, Set12, Kodak).
    - Provides filesystem helpers: `copy_tree()` and `link_or_copy_tree()` for mirroring datasets into `data/` via symlinks or copies, and `make_dirs()`.
    - Centralizes reproducibility (`set_seed()`) and JSON I/O (`save_json()`, `load_json()`), used by both training and evaluation flows.
  - `src/check_data.py`
    - Entry point for dataset detection and `data/` tree setup.
    - Uses `utils.detect_datasets()` to pick a training directory and locate test sets.
    - Decides whether to treat the training data as DIV2K-like or "custom" and mirrors it under `data/train/`.
    - Mirrors test sets under `data/test/<NAME>/` and creates a placeholder test directory if none exist.
    - Summarizes dataset counts and locations into `outputs/data_info.json`, which is later consumed by the training script.
  - `src/model.py`
    - Contains `ConvDenoisingAutoencoder`, a compact convolutional encoder–decoder architecture with strided convolutions for downsampling and transpose convolutions for upsampling, followed by a sigmoid output.
    - Exposes `build_model()` as a single construction point used by training and evaluation, keeping model definition centralized.
  - `src/train_dae.py`
    - Defines `DenoisingImageDataset`, a `torch.utils.data.Dataset` that:
      - Loads images from a folder using `utils.list_images()`.
      - Applies random crops and flips during training, center crops during evaluation.
      - Adds Gaussian noise at a configurable standard deviation and returns `(noisy, clean)` tensor pairs.
    - Builds training and evaluation `DataLoader` objects in `build_loaders()`, including a fallback evaluation loader that uses a small subset of the training set when no proper test set is available.
    - Configures logging to both stdout and `logs/train.log` via `setup_logging()`.
    - Implements `train()` to:
      - Seed RNGs using `utils.set_seed()`.
      - Construct the model via `model.build_model()` and train it with MSE loss and Adam optimizer.
      - Log per-batch and per-epoch metrics.
      - Save per-epoch checkpoints, track the best PSNR/SSIM, and maintain `checkpoints/best_dae.pth`.
      - Merge dataset info from `outputs/data_info.json` (if present) with run statistics and write `outputs/run_summary.json`.
    - Exposes a CLI via `parse_args()` and runs `train(parse_args())` when executed as a script.
  - `src/eval.py`
    - Loads a trained model using `model.build_model()` and a provided checkpoint path.
    - Uses `utils.list_images()` to collect evaluation images, with a fallback to a small subset of the training images if no test set is found.
    - Applies noise at a configurable level, runs the model in eval mode, computes PSNR and SSIM, and saves a few representative noisy/denoised/ground-truth image triplets.
    - Updates `outputs/run_summary.json` with the evaluation metrics and checkpoint path.

- **Data and run metadata flow**
  - `check_data.py` discovers and arranges datasets, then records summary metadata in `outputs/data_info.json`.
  - `train_dae.py` consumes this metadata (if present) and augments it with training statistics into `outputs/run_summary.json` while writing checkpoints to `checkpoints/`.
  - `eval.py` reads and updates `outputs/run_summary.json` with evaluation metrics corresponding to a specific checkpoint.

This flow is designed so that future automation can treat `outputs/run_summary.json` as the single source of truth for which dataset was used, how many images were involved, which checkpoint is currently considered best, and what its PSNR/SSIM scores are.
