"""
visualize.py
============
Provides visualization functions to create comparison grids
showing grayscale input, predicted colorization, and ground truth.
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import numpy as np
from evaluate import compute_metrics


def save_grid(triplets, save_path="results.png", max_rows=10):
    """
    Save a visual comparison grid of colorization results.
    
    Args:
        triplets: list of (grayscale, predicted, ground_truth) PIL image tuples
        save_path: path to save the output image
        max_rows: maximum number of rows to display (to keep grid manageable)
    
    Layout:
        Column 1: Input Grayscale
        Column 2: Predicted Color (with PSNR/SSIM annotation)
        Column 3: Ground Truth
    """
    # Limit rows if too many
    display_triplets = triplets[:max_rows]
    n_rows = len(display_triplets)
    
    if n_rows == 0:
        print("  [Visualize] No triplets to display.")
        return
    
    # Create figure
    fig, axes = plt.subplots(n_rows, 3, figsize=(12, 4 * n_rows))
    
    # Handle single row case
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    # Column headers
    col_titles = ["Input Grayscale", "Predicted Color", "Ground Truth"]
    
    for row_idx, (gray, pred, gt) in enumerate(display_triplets):
        # Convert to numpy arrays for display
        gray_np = np.array(gray)
        pred_np = np.array(pred.convert("RGB"))
        gt_np = np.array(gt.convert("RGB"))
        
        # Compute metrics for this pair
        metrics = compute_metrics(pred, gt)
        
        # Column 1: Grayscale input
        axes[row_idx, 0].imshow(gray_np, cmap='gray')
        axes[row_idx, 0].axis('off')
        if row_idx == 0:
            axes[row_idx, 0].set_title(col_titles[0], fontsize=14, fontweight='bold')
        
        # Column 2: Predicted colorization
        axes[row_idx, 1].imshow(pred_np)
        axes[row_idx, 1].axis('off')
        if row_idx == 0:
            axes[row_idx, 1].set_title(col_titles[1], fontsize=14, fontweight='bold')
        # Add PSNR/SSIM annotation below predicted image
        axes[row_idx, 1].text(
            0.5, -0.05,
            f"PSNR: {metrics['psnr']:.2f} dB | SSIM: {metrics['ssim']:.4f}",
            transform=axes[row_idx, 1].transAxes,
            ha='center', va='top',
            fontsize=10, color='darkblue',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8)
        )
        
        # Column 3: Ground truth
        axes[row_idx, 2].imshow(gt_np)
        axes[row_idx, 2].axis('off')
        if row_idx == 0:
            axes[row_idx, 2].set_title(col_titles[2], fontsize=14, fontweight='bold')
    
    # Main title
    fig.suptitle(
        "Grayscale to Color Image Reconstruction — CNN Autoencoder Results",
        fontsize=16, fontweight='bold', y=1.01
    )
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.3)
    plt.close()
    
    print(f"  [Visualize] Grid saved to {save_path} ({n_rows} rows)")


if __name__ == "__main__":
    from PIL import Image
    
    # Quick test with dummy images
    triplets = []
    for i in range(3):
        gray = Image.fromarray(np.random.randint(100, 200, (256, 256), dtype=np.uint8), mode='L')
        pred = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8), mode='RGB')
        gt = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8), mode='RGB')
        triplets.append((gray, pred, gt))
    
    save_grid(triplets, "test_grid.png")
    print("Test grid saved.")
