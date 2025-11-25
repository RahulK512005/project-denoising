from __future__ import annotations

import argparse
import logging
import math
import shutil
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

import model
import utils


PROJECT_ROOT = utils.get_project_root()
DATA_ROOT = PROJECT_ROOT / "data"
TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR = DATA_ROOT / "test" / "BSD68"
BATCH_SIZE = 16
EPOCHS = 1
PATCH_SIZE = 64
NOISE_STD = 25.0  # on 0-255 scale
MAX_TRAIN_IMAGES = 2000  # cap per epoch for time/resource constraints
SEED = 42


class DenoisingImageDataset(Dataset):
    """Image dataset that applies random crops and additive Gaussian noise."""

    def __init__(
        self,
        folder: str | Path,
        patch_size: int,
        noise_std: float,
        train: bool = True,
        max_images: int | None = None,
    ) -> None:
        self.folder = Path(folder)
        self.patch_size = patch_size
        self.noise_std = noise_std / 255.0
        self.train = train
        files = utils.list_images(self.folder)
        if max_images is not None:
            files = files[:max_images]
        self.files = files
        self.to_tensor = transforms.ToTensor()

    def __len__(self) -> int:  # type: ignore[override]
        return len(self.files)

    def _load_image(self, path: Path) -> Image.Image:
        img = Image.open(path).convert("RGB")
        w, h = img.size
        if min(w, h) < self.patch_size:
            scale = self.patch_size / float(min(w, h))
            new_w = int(round(w * scale))
            new_h = int(round(h * scale))
            img = img.resize((new_w, new_h), Image.BICUBIC)
        return img

    def __getitem__(self, idx: int):  # type: ignore[override]
        import random

        path = self.files[idx]
        img = self._load_image(path)
        if self.train:
            img = transforms.RandomCrop(self.patch_size)(img)
            if random.random() < 0.5:
                img = TF.hflip(img)
            if random.random() < 0.5:
                img = TF.vflip(img)
        else:
            img = transforms.CenterCrop(self.patch_size)(img)

        clean = self.to_tensor(img)
        noise = torch.randn_like(clean) * self.noise_std
        noisy = torch.clamp(clean + noise, 0.0, 1.0)
        return noisy, clean


def compute_metrics(
    net: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float | None, float | None]:
    """Compute average PSNR and SSIM on a data loader."""
    net.eval()
    psnrs: list[float] = []
    ssims: list[float] = []
    with torch.no_grad():
        for noisy, clean in loader:
            noisy = noisy.to(device)
            clean = clean.to(device)
            denoised = net(noisy).clamp(0.0, 1.0)
            for gt, pred in zip(clean.cpu(), denoised.cpu()):
                gt_np = gt.permute(1, 2, 0).numpy()
                pred_np = pred.permute(1, 2, 0).numpy()
                psnrs.append(
                    float(peak_signal_noise_ratio(gt_np, pred_np, data_range=1.0))
                )
                ssims.append(
                    float(
                        structural_similarity(
                            gt_np,
                            pred_np,
                            data_range=1.0,
                            channel_axis=-1,
                        )
                    )
                )
    if not psnrs:
        return None, None
    return float(np.mean(psnrs)), float(np.mean(ssims))


def build_loaders(
    train_dir: Path,
    test_dir: Path,
    batch_size: int,
    patch_size: int,
    noise_std: float,
) -> Tuple[DataLoader, DataLoader | None, int, int]:
    """Build training and evaluation data loaders.

    Returns loaders and the number of train/test images.
    """
    train_ds = DenoisingImageDataset(
        train_dir,
        patch_size=patch_size,
        noise_std=noise_std,
        train=True,
        max_images=MAX_TRAIN_IMAGES,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    num_train = len(train_ds)

    # Prefer BSD68 under test_dir; if empty, fall back to any images under
    # DATA_ROOT/test; if still empty, evaluation loader is None.
    eval_loader: DataLoader | None = None
    num_test = 0

    if test_dir.exists():
        test_imgs = utils.list_images(test_dir)
        if test_imgs:
            eval_ds = DenoisingImageDataset(
                test_dir,
                patch_size=patch_size,
                noise_std=noise_std,
                train=False,
                max_images=None,
            )
            eval_loader = DataLoader(
                eval_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=torch.cuda.is_available(),
            )
            num_test = len(eval_ds)

    if eval_loader is None:
        # Fallback: use at most 10 samples from training set for evaluation.
        if num_train > 0:
            subset_size = min(10, num_train)
            indices = list(range(subset_size))
            subset = torch.utils.data.Subset(train_ds, indices)
            eval_loader = DataLoader(
                subset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=torch.cuda.is_available(),
            )
            num_test = subset_size

    return train_loader, eval_loader, num_train, num_test


def setup_logging() -> None:
    """Configure logging to logs/train.log as well as stdout."""
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "train.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    logging.info("Logging to %s", log_path)


def train(args: argparse.Namespace) -> None:
    """Run the training loop and write checkpoints and run_summary.json."""
    utils.set_seed(SEED)
    setup_logging()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Using device: %s", device)

    data_root = Path(args.data_root)
    train_dir = Path(args.train_dir)
    test_dir = Path(args.test_dir)

    checkpoints_dir = PROJECT_ROOT / "checkpoints"
    outputs_dir = PROJECT_ROOT / "outputs"
    utils.make_dirs(checkpoints_dir, outputs_dir)

    train_loader, eval_loader, num_train, num_test = build_loaders(
        train_dir=train_dir,
        test_dir=test_dir,
        batch_size=args.batch_size,
        patch_size=args.patch,
        noise_std=args.noise_std,
    )

    net = model.build_model().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)

    best_psnr: float | None = None
    best_ssim: float | None = None
    best_ckpt_path: Path | None = None

    total_epochs = args.epochs
    for epoch in range(total_epochs):
        start_time = time.time()
        net.train()
        running_loss = 0.0
        num_batches = 0

        for batch_idx, (noisy, clean) in enumerate(train_loader):
            noisy = noisy.to(device)
            clean = clean.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = net(noisy)
            loss = criterion(output, clean)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            num_batches += 1
            logging.info(
                "Epoch %d/%d, batch %d, loss=%.6f",
                epoch + 1,
                total_epochs,
                batch_idx + 1,
                loss.item(),
            )

        epoch_time = time.time() - start_time
        avg_loss = running_loss / max(1, num_batches)

        psnr, ssim = (None, None)
        if eval_loader is not None:
            psnr, ssim = compute_metrics(net, eval_loader, device)

        logging.info(
            "Epoch %d completed in %.1fs: avg_loss=%.6f, PSNR=%s, SSIM=%s",
            epoch + 1,
            epoch_time,
            avg_loss,
            "{:.2f}".format(psnr) if psnr is not None else "n/a",
            "{:.4f}".format(ssim) if ssim is not None else "n/a",
        )

        # Save checkpoint for this epoch.
        psnr_for_name = psnr if psnr is not None else 0.0
        ckpt_path = checkpoints_dir / f"dae_epoch{epoch + 1:02d}_psnr{psnr_for_name:.2f}.pth"
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state": net.state_dict(),
                "psnr": psnr,
                "ssim": ssim,
            },
            ckpt_path,
        )

        # Track best checkpoint by PSNR.
        if psnr is not None and (best_psnr is None or psnr > best_psnr):
            best_psnr = psnr
            best_ssim = ssim
            best_ckpt_path = ckpt_path
            best_out = checkpoints_dir / "best_dae.pth"
            shutil.copy2(ckpt_path, best_out)
            logging.info("Updated best checkpoint: %s", best_out)

    # Fall back if no PSNR was computed.
    if best_ckpt_path is None:
        # Use the last checkpoint as best.
        best_ckpt_path = ckpt_path
        best_out = checkpoints_dir / "best_dae.pth"
        shutil.copy2(ckpt_path, best_out)

    # Load dataset info if available to populate run_summary.json.
    data_info_path = outputs_dir / "data_info.json"
    data_info = utils.load_json(data_info_path)

    dataset_path = data_info.get("dataset_path", str(train_dir.resolve()))
    num_train_images = int(data_info.get("num_train_images", num_train))
    num_test_images = int(data_info.get("num_test_images", num_test))

    summary = {
        "dataset_path": dataset_path,
        "num_train_images": num_train_images,
        "num_test_images": num_test_images,
        "noise_std": float(args.noise_std),
        "epochs_trained": int(total_epochs),
        "best_psnr": float(best_psnr) if best_psnr is not None else None,
        "best_ssim": float(best_ssim) if best_ssim is not None else None,
        "checkpoint_path": str((checkpoints_dir / "best_dae.pth").resolve()),
    }

    summary_path = outputs_dir / "run_summary.json"
    utils.save_json(summary, summary_path)
    logging.info("Wrote run summary to %s", summary_path)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training."""
    parser = argparse.ArgumentParser(description="Train a convolutional denoising autoencoder.")
    parser.add_argument("--data-root", type=str, default=str(DATA_ROOT), help="Path to data/ root.")
    parser.add_argument("--train-dir", type=str, default=str(TRAIN_DIR), help="Training images root.")
    parser.add_argument(
        "--test-dir",
        type=str,
        default=str(TEST_DIR),
        help="Test images root (BSD68 preferred; falls back as needed).",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs.")
    parser.add_argument("--patch", type=int, default=PATCH_SIZE, help="Patch size for crops.")
    parser.add_argument(
        "--noise-std",
        type=float,
        default=NOISE_STD,
        help="AWGN sigma on 0-255 scale (internal sigma = noise_std/255).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="checkpoints",
        help="(Unused reserved arg; checkpoints are written to checkpoints/ at project root.)",
    )
    return parser.parse_args()


if __name__ == "__main__":  # pragma: no cover
    train(parse_args())
