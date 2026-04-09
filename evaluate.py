"""
evaluate.py
===========
Provides functions to compute image quality metrics (PSNR, SSIM)
between predicted colorized images and ground truth images.
"""

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_metrics(predicted, ground_truth):
    """
    Compute PSNR and SSIM between predicted and ground truth images.
    
    Args:
        predicted: PIL Image (RGB, 256x256)
        ground_truth: PIL Image (RGB, 256x256)
    
    Returns:
        dict: {"psnr": float, "ssim": float}
    """
    # Convert PIL images to numpy arrays
    pred_np = np.array(predicted.convert("RGB"))
    gt_np = np.array(ground_truth.convert("RGB"))
    
    # Ensure same shape
    if pred_np.shape != gt_np.shape:
        from PIL import Image
        predicted = predicted.resize((gt_np.shape[1], gt_np.shape[0]))
        pred_np = np.array(predicted.convert("RGB"))
    
    # Compute PSNR
    psnr = peak_signal_noise_ratio(gt_np, pred_np, data_range=255)
    
    # Compute SSIM with channel_axis for RGB images
    ssim = structural_similarity(
        gt_np, pred_np,
        channel_axis=2,    # RGB images have channels on axis 2
        data_range=255
    )
    
    return {"psnr": float(psnr), "ssim": float(ssim)}


def summarize(results_list):
    """
    Compute average PSNR and SSIM across all evaluated images.
    
    Args:
        results_list: list of dicts, each containing 'psnr' and 'ssim' keys
    
    Returns:
        dict: {"avg_psnr": float, "avg_ssim": float}
    """
    if not results_list:
        return {"avg_psnr": 0.0, "avg_ssim": 0.0}
    
    psnr_values = [r["psnr"] for r in results_list]
    ssim_values = [r["ssim"] for r in results_list]
    
    avg_psnr = sum(psnr_values) / len(psnr_values)
    avg_ssim = sum(ssim_values) / len(ssim_values)
    
    return {
        "avg_psnr": round(avg_psnr, 4),
        "avg_ssim": round(avg_ssim, 4)
    }


if __name__ == "__main__":
    # Quick test with dummy images
    from PIL import Image
    
    img1 = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
    img2 = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
    
    metrics = compute_metrics(img1, img2)
    print(f"Test PSNR: {metrics['psnr']:.2f} dB")
    print(f"Test SSIM: {metrics['ssim']:.4f}")
