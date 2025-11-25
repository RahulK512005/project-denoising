"""Evaluation script with robust checkpoint loading."""

import os
import sys
import json
import argparse
import traceback
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from train import DnCNN, SimpleNoiseDataset
from utils import append_run_report, latest_checkpoint


def evaluate(checkpoint_path: str = None, device: str = "cuda"):
    """Evaluate checkpoint on test set.
    
    Args:
        checkpoint_path: Path to checkpoint to load.
        device: Device string (cuda/cpu).
    
    Returns:
        Dictionary with metrics.
    """
    os.makedirs("outputs", exist_ok=True)
    
    try:
        device = torch.device(device)
        
        # Load checkpoint
        if checkpoint_path is None:
            if os.path.exists("checkpoints/best_dae.pth"):
                checkpoint_path = "checkpoints/best_dae.pth"
            else:
                checkpoint_path = latest_checkpoint("checkpoints/dae_epoch*.pth")
        
        if checkpoint_path is None or not os.path.exists(checkpoint_path):
            append_run_report("Error: No checkpoint found for evaluation")
            return {"status": "error", "message": "No checkpoint found"}
        
        append_run_report(f"Loading checkpoint: {checkpoint_path}")
        
        # Load model
        model = DnCNN().to(device)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        
        # Evaluate on test set
        test_dataset = SimpleNoiseDataset(num_samples=50, patch_size=64)
        
        psnr_list = []
        ssim_list = []
        
        with torch.no_grad():
            for idx in range(len(test_dataset)):
                noisy, clean = test_dataset[idx]
                noisy = noisy.unsqueeze(0).to(device)
                clean = clean.unsqueeze(0).to(device)
                
                output = model(noisy)
                
                mse = torch.mean((output - clean) ** 2)
                if mse < 1e-10:
                    psnr = 100.0
                else:
                    psnr = 20 * torch.log10(torch.tensor(1.0)) - 10 * torch.log10(mse)
                psnr_list.append(psnr.item())
                
                # Simplified SSIM
                mean_out = torch.mean(output)
                mean_clean = torch.mean(clean)
                var_out = torch.var(output)
                var_clean = torch.var(clean)
                cov = torch.mean((output - mean_out) * (clean - mean_clean))
                
                c1, c2 = 0.01, 0.03
                num = (2 * mean_out * mean_clean + c1) * (2 * cov + c2)
                denom = (mean_out**2 + mean_clean**2 + c1) * (var_out + var_clean + c2)
                ssim = (num / denom).item()
                ssim_list.append(ssim)
        
        results = {
            "status": "success",
            "checkpoint": checkpoint_path,
            "mean_psnr": sum(psnr_list) / len(psnr_list) if psnr_list else None,
            "mean_ssim": sum(ssim_list) / len(ssim_list) if ssim_list else None,
            "num_test_samples": len(test_dataset),
        }
        
        append_run_report(f"Evaluation complete: PSNR={results['mean_psnr']:.2f}, SSIM={results['mean_ssim']:.4f}")
        
        return results
    
    except Exception as e:
        append_run_report(f"Evaluation failed: {str(e)}\n{traceback.format_exc()}")
        return {"status": "error", "message": str(e)}


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Evaluate checkpoint")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    
    args = parser.parse_args()
    
    try:
        results = evaluate(args.checkpoint, args.device)
        
        # Write results to JSON
        os.makedirs("outputs", exist_ok=True)
        with open("outputs/eval_results.json", "w") as f:
            json.dump(results, f, indent=2)
        
        if results["status"] == "success":
            print(json.dumps(results, indent=2))
            return 0
        else:
            print(f"Evaluation error: {results['message']}", file=sys.stderr)
            return 1
    
    except Exception as e:
        append_run_report(f"Evaluation script failed: {str(e)}")
        print(f"Error: {str(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
