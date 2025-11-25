# Project Denoising - DnCNN Implementation

## Overview

This repository implements **DnCNN** (Denoising Convolutional Neural Network) with robust checkpoint resume, atomic saves, and automatic OOM fallback for training on limited-memory GPUs (e.g., GTX 1650 with 4GB).

## Features

- **Checkpoint Resume**: Automatically detect and resume from last epoch
- **Atomic Saves**: Temp file + `os.replace()` prevents corrupt checkpoints
- **OOM Fallback**: Automatic reduction of batch, patch, features, depth, and accumulation
- **Failure Recovery**: Save diagnostic info, stack traces, and aborted checkpoints
- **AMP Training**: Mixed precision for memory efficiency
- **Gradient Accumulation**: Effective larger batch sizes on small GPUs

## Requirements

- Python 3.8+
- PyTorch 1.9+
- CUDA 11.0+ (recommended) or CPU

## Installation

```bash
cd c:\Users\Rahul\projects\project-denoising
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy psutil pillow
```

## Quick Start with --fast-start (< 60 seconds startup)

**Fast-start dataset scan & caching** (one-time, then reused):

```powershell
python src/check_data.py --fast-start
```

Outputs `outputs/data_info.json` with cached results (< 24h reuse). Result printed within 30s.

**Fast-start training** (uses cached data, no re-scan):

```powershell
python src/train.py --fast-start --subset 200 --epochs 1 --batch-size 4 --patch 64
```

Begins first batch within 60s. No heavy file validation; PIL lazy-loads images only in `__getitem__`.

**What fast-start does:**

- Skips deep recursive scans (top-level folders only, cap 5000 images per folder)
- Reuses cached `outputs/data_info.json` if < 24h old
- Limits DataLoader workers to 0 on Windows (fewer process start-up costs)
- Uses `persistent_workers=True` if workers > 0
- Pre-computes file list only; opens images on-demand in training loop
- With `--subset`, limits dataset to N images for quick iteration

**Force a fresh scan** (ignore cache):

```powershell
python src/check_data.py --force-scan
```

## Full Usage

### 1. Check Dataset (Normal - full recursive scan)

```powershell
cd c:\Users\Rahul\projects\project-denoising
python src/check_data.py
```

Outputs:
- `outputs/data_info.json` - Dataset metadata
- `outputs/run_report.txt` - Timestamped events

### 2. Train (Fresh)

```powershell
python src/train.py --epochs 50 --batch-size 4 --patch 64 --accumulation-steps 2 --features 64 --depth 17
```

**GTX 1650 Optimized Defaults**:
- `--batch-size 4` - Fits in 4GB VRAM
- `--patch 64` - 64×64 patches
- `--accumulation-steps 2` - Gradient accumulation for effective batch=8
- `--features 64` - Feature channels
- `--depth 17` - Network depth
- `--num-workers 0` - Windows default (auto-selected); use `--num-workers 2` on Linux if desired

### 3. Train Fast (Cached dataset, limited subset)

```powershell
python src/train.py --fast-start --subset 100 --epochs 2 --batch-size 4 --patch 64
```

Startup < 60s. Dataset cached from `outputs/data_info.json`. Limited to 100 images for quick iteration.

### 4. Resume Training

If training was interrupted:

```powershell
python src/train.py --resume --epochs 50
```

This will:
- Auto-detect `checkpoints/best_dae.pth` or latest epoch checkpoint
- Continue from the saved epoch
- Reuse the same model config

Or resume from a specific checkpoint:

```powershell
python src/train.py --resume-from checkpoints/aborted_epoch05.pth --epochs 50
```

### 5. Evaluate

```powershell
python src/eval.py
```

Loads `checkpoints/best_dae.pth` and computes test PSNR/SSIM.

## Output Artifacts

After training, the following files are created:

```
outputs/
├── run_summary.json        # Final status, metrics, checkpoint path
├── run_report.txt          # Timestamped events, errors, diagnostics
├── data_info.json          # Dataset info
└── eval_results.json       # (if evaluated)

checkpoints/
├── best_dae.pth            # Best model
├── dae_epoch00_psnr25.xx_ssim0.xxxx.pth
├── dae_epoch01_psnr25.xx_ssim0.xxxx.pth
└── aborted_epochXX.pth     # (if training failed mid-epoch)

logs/
└── train.log               # (optional detailed logs)
```

### run_summary.json Schema

```json
{
  "status": "success" | "failure",
  "repo_path": "/path/to/repo",
  "dataset_detected": "/path/or/null",
  "num_train_images": 0,
  "num_test_images": 0,
  "checkpoint": "/path/to/best_dae.pth",
  "best_psnr": 25.5,
  "best_ssim": 0.8234,
  "notes": "Training completed successfully or failure reason"
}
```

## OOM Fallback Strategy

If **Out-of-Memory** error occurs, the trainer automatically:

1. Reduce batch size (`4 → 2 → 1`)
2. Reduce patch size (`64 → 32`)
3. Reduce feature channels (`64 → 32`)
4. Reduce network depth (`17 → 13`)
5. Increase gradient accumulation (`2 → 4`)

Each step is logged in `outputs/run_report.txt` with timestamps.

## Failure Handling

If training fails (e.g., agent credits depleted):

- **Aborted checkpoint** saved: `checkpoints/aborted_epochXX.pth`
- **Stack trace** appended to: `outputs/run_report.txt`
- **Diagnostics** (GPU mem, CPU mem) captured
- **Final status**: `outputs/run_summary.json` with `"status": "failure"`
- **Stdout**: Valid JSON for agent parsing

## Resume After Failure

To resume after a crash:

```powershell
# If aborted_epoch05.pth exists:
python src/train.py --resume-from checkpoints/aborted_epoch05.pth --epochs 50

# Or auto-detect best available checkpoint:
python src/train.py --resume --epochs 50
```

## Diagnostic Information

Each run writes diagnostic info to `outputs/run_report.txt`:

```
[2025-11-25 10:30:15] ======================================================================
[2025-11-25 10:30:15] Training started at 2025-11-25 10:30:15.123456
[2025-11-25 10:30:15] Repository: c:\Users\Rahul\projects\project-denoising
[2025-11-25 10:30:15] Device: CUDA
[2025-11-25 10:30:15] Arguments: {'epochs': 50, 'batch_size': 4, ...}
[2025-11-25 10:30:20] Loaded checkpoint from checkpoints/best_dae.pth, resuming from epoch 5
[2025-11-25 10:30:22] Training with config: {'batch_size': 4, 'patch_size': 64, ...}
[2025-11-25 10:31:10] Epoch 5: loss=0.0234, psnr=25.48, ssim=0.8234
[2025-11-25 10:32:00] Saved epoch checkpoint: checkpoints/dae_epoch05_psnr25.48_ssim0.8234.pth
...
[2025-11-25 10:45:30] Training completed successfully at 2025-11-25 10:45:30.456789
```

## Troubleshooting

### CUDA Out of Memory

Try explicit fallback:
```powershell
python src/train.py --batch-size 2 --patch-size 32 --accumulation-steps 4
```

### Checkpoint Loading Errors

Check `outputs/run_report.txt` for details. If checkpoint is corrupted, delete it:
```powershell
remove-item checkpoints/dae_epoch*.pth
```

Then resume from `best_dae.pth`:
```powershell
python src/train.py --resume --epochs 50
```

### No CUDA Detected

Training falls back to CPU automatically. Install CUDA-enabled PyTorch:
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Performance Notes

- **GTX 1650 (4GB)**: ~0.2–0.3 epochs/min with batch=4, patch=64, depth=17
- **Mixed Precision** (AMP): ~1.5–2× speedup, same accuracy
- **Gradient Accumulation**: Effective batch=4×accum=2 = 8 without OOM

## File Manifest

```
src/
├── train.py           # Main training script (resume, OOM fallback, atomic saves)
├── eval.py            # Evaluation script
├── check_data.py      # Dataset detection and reporting
└── utils.py           # Atomic save/load, report writing, diagnostics

README.md              # This file
```

## License

See LICENSE file.
