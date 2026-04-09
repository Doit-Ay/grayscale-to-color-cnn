"""
inference.py
============
Provides the colorize() function that takes a grayscale PIL image
and a loaded model, and returns a colorized RGB PIL image.

Uses the official preprocessing/postprocessing from richzhang/colorization:
  - Convert RGB to LAB color space
  - Extract L channel, resize to 256x256
  - Pass through model to predict AB channels
  - Merge L + AB and convert back to RGB
"""

import os
import sys
import numpy as np
import torch
from PIL import Image
from skimage import color

# Add the cloned colorization repo to Python path
COLORIZATION_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "colorization_repo")
sys.path.insert(0, COLORIZATION_REPO)

from colorizers.util import preprocess_img, postprocess_tens


def colorize(model, grayscale_image, model_type="siggraph17"):
    """
    Colorize a grayscale image using the given pretrained model.
    
    Args:
        model: Loaded PyTorch colorization model (siggraph17 or eccv16)
        grayscale_image: PIL Image in mode 'L' (grayscale), 256x256
        model_type: 'siggraph17' or 'eccv16' (same processing for both)
    
    Returns:
        PIL Image: Colorized RGB image, 256x256
    """
    # Convert grayscale PIL to RGB numpy (replicate L channel to 3 channels)
    gray_np = np.array(grayscale_image)
    
    # If single channel, tile to 3-channel pseudo-RGB
    if gray_np.ndim == 2:
        img_rgb = np.tile(gray_np[:, :, None], 3)  # (H, W, 3)
    else:
        img_rgb = gray_np
    
    # Preprocess: convert to LAB, extract L channel, create tensors
    # Returns (tens_l_orig, tens_l_rs) — original res and 256x256 L channels
    tens_l_orig, tens_l_rs = preprocess_img(img_rgb, HW=(256, 256))
    
    # Move to GPU if model is on GPU
    device = next(model.parameters()).device
    tens_l_rs = tens_l_rs.to(device)
    
    # Run inference — model predicts AB channels from L channel
    with torch.no_grad():
        out_ab = model(tens_l_rs).cpu()
    
    # Postprocess: merge L + predicted AB, convert LAB → RGB
    # Returns numpy array (H, W, 3) in [0, 1] range
    out_img = postprocess_tens(tens_l_orig, out_ab)
    
    # Clip to valid range and convert to uint8
    out_img = np.clip(out_img, 0, 1)
    out_img_uint8 = (out_img * 255).astype(np.uint8)
    
    # Resize to 256x256 if needed (postprocess returns original resolution)
    result = Image.fromarray(out_img_uint8).resize((256, 256), Image.LANCZOS)
    
    return result


if __name__ == "__main__":
    print("Inference module loaded successfully.")
    print("Usage: colorize(model, grayscale_pil_image, model_type)")
