"""
load_data.py
============
Loads images for the colorization evaluation pipeline.

Uses CIFAR-10 test set (fast download, ~170MB) as the image source.
CIFAR-10 has 10,000 diverse real-world images across 10 categories
(airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

Images are resized from 32x32 to 256x256 for colorization evaluation.

Returns a list of dicts with grayscale input, ground truth RGB, and image ID.
"""

import os
import sys
from PIL import Image
import numpy as np


def load_data(n=100):
    """
    Load n images from CIFAR-10 test set for colorization evaluation.
    
    Args:
        n: Number of images to load (default: 100)
    
    Returns:
        list of dicts: [{"grayscale": PIL.Image, "ground_truth": PIL.Image, "id": int}, ...]
    """
    data = []
    
    # ---- CIFAR-10 (fast, reliable, auto-downloads ~170MB) ----
    try:
        from torchvision import datasets
        
        print(f"  [Data] Downloading CIFAR-10 test set (10,000 images)...")
        cifar = datasets.CIFAR10(
            root="./data",
            train=False,
            download=True
        )
        
        # CIFAR-10 class names for reference
        classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
        
        print(f"  [Data] Processing {n} images...")
        for i in range(min(n, len(cifar))):
            img, label = cifar[i]  # PIL Image 32x32
            
            # Resize to 256x256 (model expects this resolution)
            ground_truth = img.convert("RGB").resize((256, 256), Image.LANCZOS)
            
            # Create grayscale version (this is the input to the colorization model)
            grayscale = ground_truth.convert("L").resize((256, 256), Image.LANCZOS)
            
            data.append({
                "grayscale": grayscale,
                "ground_truth": ground_truth,
                "id": i
            })
            
            if (i + 1) % 20 == 0:
                print(f"  [Data] Processed {i + 1}/{n} images...")
        
        print(f"  [Data] Successfully loaded {len(data)} images from CIFAR-10.")
        print(f"  [Data] Sample classes: {', '.join(classes[:5])}...")
        return data
        
    except Exception as e:
        print(f"  [Data] CIFAR-10 failed: {e}")
    
    # ---- Final fallback: Generate synthetic color test images ----
    print("  [Data] Generating synthetic test images as fallback...")
    data = []
    np.random.seed(42)  # Reproducible
    for i in range(n):
        # Create colorful gradient images with structure
        arr = np.zeros((256, 256, 3), dtype=np.uint8)
        
        # Add color gradients
        for c in range(3):
            base = np.random.randint(30, 200)
            gradient = np.linspace(0, 1, 256).reshape(1, -1) if i % 2 == 0 else np.linspace(0, 1, 256).reshape(-1, 1)
            arr[:, :, c] = np.clip(base + gradient * 100, 0, 255).astype(np.uint8)
        
        ground_truth = Image.fromarray(arr, "RGB")
        grayscale = ground_truth.convert("L")
        
        data.append({
            "grayscale": grayscale,
            "ground_truth": ground_truth,
            "id": i
        })
    
    print(f"  [Data] Generated {len(data)} synthetic images.")
    return data


if __name__ == "__main__":
    data = load_data(n=10)
    print(f"\nLoaded {len(data)} images")
    print(f"Grayscale size: {data[0]['grayscale'].size}, mode: {data[0]['grayscale'].mode}")
    print(f"Ground truth size: {data[0]['ground_truth'].size}, mode: {data[0]['ground_truth'].mode}")
