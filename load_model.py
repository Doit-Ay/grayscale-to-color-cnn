"""
load_model.py
=============
Loads a pretrained colorization model for inference.

Primary: Richard Zhang's SIGGRAPH17 model (PyTorch, auto-downloads weights)
Fallback: Richard Zhang's ECCV16 model (lighter weight alternative)

Both models are from: https://github.com/richzhang/colorization
"""

import os
import sys
import torch

# Add the cloned colorization repo to Python path
COLORIZATION_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "colorization_repo")
sys.path.insert(0, COLORIZATION_REPO)


def load_model():
    """
    Load a pretrained colorization model.
    
    Tries SIGGRAPH17 first (better quality), falls back to ECCV16.
    
    Returns:
        tuple: (model, model_type_string)
            - model: PyTorch nn.Module in eval mode
            - model_type: 'siggraph17' or 'eccv16'
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Using device: {device}")
    
    # ---- Attempt 1: SIGGRAPH17 (higher quality) ----
    try:
        print("  [Model] Loading SIGGRAPH17 pretrained model...")
        from colorizers import siggraph17
        
        model = siggraph17(pretrained=True).eval()
        
        if device.type == "cuda":
            model = model.cuda()
            print("  [Model] Moved model to GPU")
        
        print("  [Model] SIGGRAPH17 model loaded successfully!")
        return model, "siggraph17"
        
    except Exception as e:
        print(f"  [!] SIGGRAPH17 failed: {e}")
        print("  [!] Falling back to ECCV16 model...")
    
    # ---- Attempt 2: ECCV16 (lighter weight) ----
    try:
        print("  [Model] Loading ECCV16 pretrained model...")
        from colorizers import eccv16
        
        model = eccv16(pretrained=True).eval()
        
        if device.type == "cuda":
            model = model.cuda()
            print("  [Model] Moved model to GPU")
        
        print("  [Model] ECCV16 model loaded successfully!")
        return model, "eccv16"
        
    except Exception as e:
        print(f"  [!] ECCV16 also failed: {e}")
        raise RuntimeError(
            "Could not load any colorization model. "
            "Ensure the colorization_repo directory exists."
        ) from e


if __name__ == "__main__":
    model, model_type = load_model()
    print(f"\nModel loaded: {model_type}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
