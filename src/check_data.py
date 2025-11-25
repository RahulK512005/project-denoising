"""Check and report dataset information with fast-start caching support."""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from utils import (
    list_images_top, detect_datasets_fast, load_data_info_cache, 
    save_data_info_cache, append_run_report
)


def check_dataset_fast(force_scan: bool = False) -> dict:
    """Check dataset info using fast top-level scan with caching.
    
    Args:
        force_scan: If True, skip cache and do a fresh scan.
    
    Returns:
        Dictionary with dataset information.
    """
    os.makedirs("outputs", exist_ok=True)
    
    # Try to load cache
    if not force_scan:
        cached = load_data_info_cache("outputs/data_info.json", max_age_hours=24)
        if cached:
            append_run_report("Loaded cached data info (< 24h old)")
            return cached
    
    append_run_report("Starting fast dataset scan...")
    start_time = time.time()
    
    data_info = {
        "timestamp": datetime.now().isoformat(),
        "repo_path": os.getcwd(),
        "datasets_found": [],
        "primary_dataset": None,
        "train_count": 0,
        "test_count": 0,
        "scan_method": "fast_top_level",
    }
    
    # Check for common dataset locations (fast scan only)
    candidates = [
        ("data/train", "Local train"),
        ("data/DIV2K", "Local DIV2K"),
        ("data/BSD68", "Local BSD68"),
        ("D:\\datasets\\DIV2K", "D: DIV2K"),
        ("D:\\datasets\\train", "D: train"),
    ]
    
    for path, label in candidates:
        if os.path.exists(path):
            try:
                images = list_images_top(path, max_subfolders=50, cap_per_folder=5000)
                count = len(images)
                if count > 0:
                    data_info["datasets_found"].append({
                        "path": os.path.abspath(path),
                        "label": label,
                        "file_count": count,
                    })
                    append_run_report(f"Found: {label} ({count} images)")
            except Exception as e:
                append_run_report(f"Error scanning {path}: {str(e)}")
    
    # Also try D:/ root if accessible
    try:
        if os.path.exists("D:\\"):
            best_dir, folder_counts = detect_datasets_fast("D:\\", cap_per_folder=5000)
            if best_dir:
                count = folder_counts.get(best_dir.name, 0)
                if count > 0:
                    data_info["datasets_found"].append({
                        "path": str(best_dir),
                        "label": f"D: {best_dir.name}",
                        "file_count": count,
                    })
                    append_run_report(f"Found: D: {best_dir.name} ({count} images)")
    except Exception as e:
        append_run_report(f"Error scanning D:\\: {str(e)}")
    
    if data_info["datasets_found"]:
        primary = data_info["datasets_found"][0]
        data_info["primary_dataset"] = primary["path"]
        data_info["train_count"] = primary["file_count"]
        append_run_report(f"Selected primary: {primary['label']}")
    
    elapsed = time.time() - start_time
    append_run_report(f"Dataset scan completed in {elapsed:.2f}s")
    
    return data_info


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Check and report dataset information")
    parser.add_argument("--fast-start", action="store_true", 
                       help="Use fast top-level scan with caching (default)")
    parser.add_argument("--force-scan", action="store_true", 
                       help="Force a fresh scan (skip cache)")
    
    args = parser.parse_args()
    
    try:
        # Clear report on fresh run
        if os.path.exists("outputs/run_report.txt"):
            os.remove("outputs/run_report.txt")
        
        append_run_report("="*70)
        append_run_report(f"Dataset check started at {datetime.now()}")
        
        data_info = check_dataset_fast(force_scan=args.force_scan)
        save_data_info_cache(data_info, "outputs/data_info.json")
        
        # Print one-line summary
        if data_info["datasets_found"]:
            primary = data_info["primary_dataset"]
            count = data_info["train_count"]
            print(f"Dataset: {primary} | Images: {count}")
        else:
            print("No datasets found; will use synthetic data")
        
        return 0
    
    except Exception as e:
        append_run_report(f"Dataset check failed: {str(e)}")
        print(f"Error: {str(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
