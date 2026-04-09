"""
app.py
======
Flask web application for Grayscale to Color Image Reconstruction.
Provides a web interface to upload grayscale images and get colorized results.
"""

import os
import sys
import io
import base64
import time
import torch
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify

# Add project root and colorization repo to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
COLORIZATION_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "colorization_repo")
sys.path.insert(0, COLORIZATION_REPO)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# Global model reference (loaded once)
MODEL = None
MODEL_TYPE = None


def get_model():
    """Load model on first request (lazy loading)."""
    global MODEL, MODEL_TYPE
    if MODEL is None:
        print("[Server] Loading colorization model...")
        from load_model import load_model
        MODEL, MODEL_TYPE = load_model()
        print(f"[Server] Model loaded: {MODEL_TYPE}")
    return MODEL, MODEL_TYPE


def colorize_image(pil_image):
    """
    Colorize a PIL image using the loaded model.
    
    Args:
        pil_image: PIL Image (any mode, will be converted to grayscale)
    
    Returns:
        PIL Image: Colorized RGB image
    """
    from colorizers.util import preprocess_img, postprocess_tens
    
    model, model_type = get_model()
    
    # Convert to grayscale then to 3-channel for LAB conversion
    gray = pil_image.convert("L")
    original_size = gray.size  # (W, H)
    
    # Create 3-channel pseudo-RGB from grayscale
    gray_np = np.array(gray)
    img_rgb = np.tile(gray_np[:, :, None], 3)  # (H, W, 3)
    
    # Preprocess: RGB -> LAB -> extract L channel
    tens_l_orig, tens_l_rs = preprocess_img(img_rgb, HW=(256, 256))
    
    # Move to GPU if model is on GPU
    device = next(model.parameters()).device
    tens_l_rs = tens_l_rs.to(device)
    
    # Run inference
    with torch.no_grad():
        out_ab = model(tens_l_rs).cpu()
    
    # Postprocess: merge L + AB, convert LAB -> RGB
    out_img = postprocess_tens(tens_l_orig, out_ab)
    out_img = np.clip(out_img, 0, 1)
    out_img_uint8 = (out_img * 255).astype(np.uint8)
    
    # Resize back to original dimensions
    result = Image.fromarray(out_img_uint8).resize(original_size, Image.LANCZOS)
    return result


def pil_to_base64(pil_image, fmt="PNG"):
    """Convert PIL image to base64 string."""
    buffer = io.BytesIO()
    pil_image.save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@app.route("/")
def index():
    """Serve the main page."""
    return render_template("index.html")


@app.route("/colorize", methods=["POST"])
def colorize_endpoint():
    """
    API endpoint: accepts an uploaded image, returns colorized version.
    
    Returns JSON with base64-encoded grayscale and colorized images.
    """
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    
    try:
        # Read and process the uploaded image
        start_time = time.time()
        
        pil_image = Image.open(file.stream)
        
        # Create grayscale version for display
        grayscale = pil_image.convert("L")
        
        # Run colorization
        colorized = colorize_image(pil_image)
        
        elapsed = time.time() - start_time
        
        # Convert to base64 for frontend display
        gray_b64 = pil_to_base64(grayscale)
        color_b64 = pil_to_base64(colorized)
        
        # Compute metrics if ground truth is available (original was color)
        metrics = {}
        if pil_image.mode == "RGB" or pil_image.mode == "RGBA":
            from evaluate import compute_metrics
            gt_resized = pil_image.convert("RGB").resize(colorized.size, Image.LANCZOS)
            metrics = compute_metrics(colorized, gt_resized)
        
        return jsonify({
            "grayscale": gray_b64,
            "colorized": color_b64,
            "time": round(elapsed, 2),
            "metrics": metrics,
            "original_size": list(pil_image.size),
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # Pre-load model at startup
    print("=" * 50)
    print("  Grayscale to Color — Web Application")
    print("=" * 50)
    get_model()
    print(f"\n[Server] Starting Flask server...")
    print(f"[Server] Open http://localhost:5000 in your browser\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
