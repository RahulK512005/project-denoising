from __future__ import annotations

"""Utility helpers for dataset discovery, filesystem ops, caching, and reproducibility."""

import glob
import json
import os
import random
import shutil
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from PIL import Image

import numpy as np
import torch

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def get_project_root() -> Path:
    """Return the project root directory (one level above ``src``)."""
    return Path(__file__).resolve().parents[1]


def list_images(folder: str | Path) -> List[Path]:
    """Recursively list image files under ``folder``.

    Returns a sorted list of paths with common RGB image extensions.
    """
    root = Path(folder)
    if not root.exists():
        return []
    paths: List[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            paths.append(path)
    return sorted(paths)


def list_images_top(folder: str | Path, max_subfolders: int = 50, 
                    cap_per_folder: int = 5000) -> List[Path]:
    """List image files only at top-level and direct children (non-recursive deep scan).
    
    Fast scanning strategy for large folder hierarchies:
    - Scan only top-level folder and direct children (depth 2).
    - Stop counting once a folder reaches cap_per_folder files.
    - Limit to max_subfolders to prevent excessive I/O.
    
    Args:
        folder: Root folder to scan.
        max_subfolders: Max direct subfolders to examine.
        cap_per_folder: Stop counting images in a folder after this many.
    
    Returns:
        List of image paths (limited depth, fast scan).
    """
    root = Path(folder)
    if not root.exists():
        return []
    
    paths: List[Path] = []
    count = 0
    
    # Scan top-level root folder
    try:
        for entry in root.iterdir():
            if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(entry)
                count += 1
                if count >= cap_per_folder:
                    return sorted(paths)
    except (PermissionError, OSError):
        pass
    
    # Scan direct subfolders only
    subfolder_count = 0
    try:
        for entry in root.iterdir():
            if not entry.is_dir():
                continue
            
            subfolder_count += 1
            if subfolder_count > max_subfolders:
                break
            
            try:
                for subentry in entry.iterdir():
                    if subentry.is_file() and subentry.suffix.lower() in IMAGE_EXTENSIONS:
                        paths.append(subentry)
                        count += 1
                        if count >= cap_per_folder:
                            return sorted(paths)
            except (PermissionError, OSError):
                continue
    except (PermissionError, OSError):
        pass
    
    return sorted(paths)


def make_dirs(*paths: str | Path) -> None:
    """Create the given directories if they do not already exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def seed_all(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id: int) -> None:
    """Initialize DataLoader worker process: seed RNGs to avoid expensive reinit."""
    seed_all(42 + worker_id)


def append_to_report(message: str) -> None:
    """Append a line to ``outputs/run_report.txt`` with a newline."""
    root = get_project_root()
    outputs = root / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    report_path = outputs / "run_report.txt"
    with report_path.open("a", encoding="utf-8") as f:
        f.write(message.rstrip("\n") + "\n")


def append_exception(prefix: str, exc: BaseException) -> None:
    """Append a formatted traceback for ``exc`` to the run report."""
    append_to_report(prefix)
    tb = traceback.format_exc()
    append_to_report(tb)


def detect_datasets_fast(d_drive: str = "D:/", cap_per_folder: int = 5000) -> Tuple[Path | None, Dict[str, int]]:
    """Detect training datasets under D:/ using fast (top-level only) scan.
    
    Returns:
        (best_training_dir, folder_counts_dict) where folder_counts_dict maps folder names to image counts.
    """
    base = Path(d_drive)
    if not base.exists():
        return None, {}

    best_dir: Path | None = None
    best_count = 0
    folder_counts: Dict[str, int] = {}

    # Scan only top-level directories under D:/
    try:
        for entry in base.iterdir():
            if not entry.is_dir():
                continue
            
            count = 0
            try:
                for subentry in entry.rglob("*"):
                    if subentry.is_file() and subentry.suffix.lower() in IMAGE_EXTENSIONS:
                        count += 1
                        if count >= cap_per_folder:
                            break
            except (PermissionError, OSError):
                continue
            
            folder_counts[entry.name] = count
            if count > best_count:
                best_count = count
                best_dir = entry

    except (PermissionError, OSError):
        pass

    return best_dir, folder_counts


def load_data_info_cache(cache_path: str = "outputs/data_info.json", 
                         max_age_hours: int = 24) -> Optional[Dict[str, Any]]:
    """Load cached data info if present and not stale.
    
    Args:
        cache_path: Path to cache JSON file.
        max_age_hours: Max age in hours before cache is considered stale.
    
    Returns:
        Cached data dict or None if cache missing/stale.
    """
    cache_file = Path(cache_path)
    if not cache_file.exists():
        return None
    
    try:
        with open(cache_file, 'r') as f:
            data = json.load(f)
        
        timestamp_str = data.get("timestamp")
        if timestamp_str:
            timestamp = datetime.fromisoformat(timestamp_str)
            age = datetime.now() - timestamp
            if age.total_seconds() > max_age_hours * 3600:
                return None  # Cache is stale
        
        return data
    except Exception:
        return None


def save_data_info_cache(data: Dict[str, Any], cache_path: str = "outputs/data_info.json") -> None:
    """Save data info cache as JSON with timestamp.
    
    Args:
        data: Dictionary to cache.
        cache_path: Path to save cache.
    """
    data_with_ts = dict(data)
    data_with_ts["timestamp"] = datetime.now().isoformat()
    
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, 'w') as f:
        json.dump(data_with_ts, f, indent=2)


def sample_image_sizes(image_paths: List[Path], sample_count: int = 3) -> Tuple[int, int]:
    """Sample first N images to get representative size (fast check).
    
    Args:
        image_paths: List of image file paths.
        sample_count: Number of images to sample.
    
    Returns:
        (width, height) of first successfully openable image, or (64, 64) default.
    """
    for img_path in image_paths[:sample_count]:
        try:
            with Image.open(img_path) as img:
                return img.size
        except Exception:
            continue
    
    return (64, 64)  # Fallback default


def detect_datasets(d_drive: str = "D:/") -> Tuple[Path | None, Dict[str, Path]]:
    """Detect training and test datasets under ``D:/``.

    Training dataset:
    - Consider only top-level directories under ``D:/``.
    - For each, count image files (recursively).
    - Select the directory with the largest image count as the training folder.

    Test datasets:
    - Search all subdirectories under ``D:/``.
    - Any directory named BSD68, Set12, or Kodak (case-insensitive) that
      contains images is treated as a test set.
    """
    base = Path(d_drive)
    if not base.exists():
        return None, {}

    best_dir: Path | None = None
    best_count = 0

    # Search only top-level directories under D:/ for the main training set.
    for entry in base.iterdir():
        if not entry.is_dir():
            continue
        count = 0
        for _root, _dirs, files in os.walk(entry):
            for name in files:
                if name.lower().endswith(IMAGE_EXTENSIONS):
                    count += 1
        if count > best_count:
            best_count = count
            best_dir = entry

    # Discover known test sets anywhere under D:/.
    test_dirs: Dict[str, Path] = {}
    for root_dir, dirs, _files in os.walk(base):
        for d in dirs:
            name = d.lower()
            if name in {"bsd68", "set12", "kodak"}:
                cand = Path(root_dir) / d
                if list_images(cand):
                    key = name.upper()
                    test_dirs[key] = cand

    return best_dir, test_dirs


def copy_tree(src: Path, dst: Path) -> int:
    """Copy an image tree from ``src`` to ``dst``.

    Returns the number of image files copied.
    """
    src = Path(src)
    dst = Path(dst)
    files = list_images(src)
    for img in files:
        rel = img.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, target)
    return len(files)


def link_or_copy_tree(src: Path, dst: Path) -> int:
    """Try to create a directory symlink; fall back to copying.

    Returns the number of images referenced (or copied).
    """
    src = Path(src).resolve()
    dst = Path(dst)
    if dst.exists():
        # Assume already linked/copied; just report count.
        return len(list_images(dst))

    try:
        os.symlink(src, dst, target_is_directory=True)
        append_to_report(f"Created symlink: {dst} -> {src}")
        return len(list_images(src))
    except (OSError, NotImplementedError) as exc:
        append_to_report(
            f"Symlink failed for {src} -> {dst}; falling back to copy. Exception: {exc}"
        )
        return copy_tree(src, dst)


def save_json(obj: dict, path: Path) -> None:
    """Save a JSON object to disk with UTF-8 encoding."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path) -> dict:
    """Load a JSON object from disk if it exists, else return an empty dict."""
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


"""Utility functions for training pipeline."""


def atomic_save(path: str, obj: Any) -> None:
    """Save object atomically using temp file + os.replace.

    Args:
        path: Final destination path.
        obj: Object to save (torch model or dict).
    """
    path = str(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    pid = os.getpid()
    temp_path = f"{path}.tmp_{pid}"

    try:
        torch.save(obj, temp_path)
        os.replace(temp_path, path)
    except Exception as e:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
        raise e


def latest_checkpoint(pattern: str) -> Optional[str]:
    """Find latest checkpoint matching glob pattern.

    Args:
        pattern: Glob pattern (e.g., 'checkpoints/dae_epoch*.pth')

    Returns:
        Path to latest checkpoint or None.
    """
    files = glob.glob(pattern)
    if not files:
        return None

    # Sort by modification time, return most recent
    return max(files, key=os.path.getmtime)


def parse_epoch_from_checkpoint(path: str) -> Optional[int]:
    """Extract epoch number from checkpoint filename.

    Args:
        path: Checkpoint path (e.g., 'checkpoints/dae_epoch05_psnr13.36.pth')

    Returns:
        Epoch number or None if not found.
    """
    basename = os.path.basename(path)
    parts = basename.split('_')
    for i, part in enumerate(parts):
        if part.startswith('epoch') and i + 1 < len(parts):
            try:
                return int(parts[i + 1].split('.')[0])
            except (ValueError, IndexError):
                pass
    return None


def write_json_atomic(path: str, data: Dict[str, Any]) -> None:
    """Write JSON atomically.

    Args:
        path: Output path.
        data: Dictionary to serialize.
    """
    path = str(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    pid = os.getpid()
    temp_path = f"{path}.tmp_{pid}"

    try:
        with open(temp_path, 'w') as f:
            json.dump(data, f, indent=2)
        os.replace(temp_path, path)
    except Exception as e:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
        raise e


def append_run_report(msg: str, report_path: str = "outputs/run_report.txt") -> None:
    """Append timestamped message to run report.

    Args:
        msg: Message to append.
        report_path: Path to report file.
    """
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(report_path, 'a') as f:
        f.write(f"[{timestamp}] {msg}\n")


def get_system_diagnostics() -> Dict[str, Any]:
    """Capture GPU/memory diagnostics.

    Returns:
        Dictionary with system info.
    """
    diagnostics = {
        "timestamp": datetime.now().isoformat(),
        "pid": os.getpid(),
    }

    try:
        import psutil

        diagnostics["memory_percent"] = psutil.virtual_memory().percent
        diagnostics["memory_available_gb"] = psutil.virtual_memory().available / (1024**3)
    except:
        pass

    if torch.cuda.is_available():
        diagnostics["cuda_available"] = True
        diagnostics["cuda_device"] = torch.cuda.get_device_name(0)
        try:
            diagnostics["cuda_memory_allocated_mb"] = torch.cuda.memory_allocated(0) / 1024**2
            diagnostics["cuda_memory_reserved_mb"] = torch.cuda.memory_reserved(0) / 1024**2
        except:
            pass
    else:
        diagnostics["cuda_available"] = False

    return diagnostics
