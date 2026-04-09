"""
main.py
=======
Main pipeline for Grayscale to Color Image Reconstruction using a CNN Autoencoder.

Steps:
  1. Load pretrained colorization model
  2. Load COCO dataset (100 images)
  3. Run colorization inference on all images
  4. Save visual comparison grid
  5. Compute and save evaluation metrics (PSNR, SSIM)
"""

import os
import sys
import json
import time

# Ensure we can import local modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    """Run the full colorization evaluation pipeline."""
    
    start_time = time.time()
    
    print("=" * 60)
    print("  Grayscale to Color Image Reconstruction")
    print("  Using CNN Autoencoder (Pretrained Colorization Model)")
    print("=" * 60)
    print()
    
    # ------------------------------------------------------------------
    # Step 1/5: Load Model
    # ------------------------------------------------------------------
    print("Step 1/5: Loading model...")
    from load_model import load_model
    model, model_type = load_model()
    print(f"  [OK] Model loaded: {model_type}")
    print()
    
    # ------------------------------------------------------------------
    # Step 2/5: Load Dataset
    # ------------------------------------------------------------------
    print("Step 2/5: Loading COCO dataset...")
    from load_data import load_data
    data = load_data(n=100)
    print(f"  [OK] Loaded {len(data)} images")
    print()
    
    # ------------------------------------------------------------------
    # Step 3/5: Run Colorization Inference
    # ------------------------------------------------------------------
    print("Step 3/5: Running colorization inference...")
    from inference import colorize
    from evaluate import compute_metrics
    
    try:
        from tqdm import tqdm
        iterator = tqdm(data, desc="  Colorizing", unit="img")
    except ImportError:
        print("  (tqdm not available, using simple progress)")
        iterator = data
    
    results = []
    for idx, item in enumerate(iterator):
        try:
            # Run colorization
            predicted = colorize(model, item["grayscale"], model_type=model_type)
            
            # Compute quality metrics
            metrics = compute_metrics(predicted, item["ground_truth"])
            
            results.append({
                "id": item["id"],
                "psnr": metrics["psnr"],
                "ssim": metrics["ssim"],
                "grayscale": item["grayscale"],
                "predicted": predicted,
                "ground_truth": item["ground_truth"],
            })
            
            # Simple progress if no tqdm
            if not hasattr(iterator, 'set_postfix') and (idx + 1) % 10 == 0:
                print(f"  Processed {idx + 1}/{len(data)} images...")
                
        except Exception as e:
            print(f"  [!] Error on image {item['id']}: {e}")
            continue
    
    print(f"  [OK] Successfully colorized {len(results)}/{len(data)} images")
    print()
    
    # ------------------------------------------------------------------
    # Step 4/5: Save Visual Comparison Grid
    # ------------------------------------------------------------------
    print("Step 4/5: Saving visual comparison grid...")
    from visualize import save_grid
    
    triplets = [(r["grayscale"], r["predicted"], r["ground_truth"]) for r in results]
    save_grid(triplets, "results.png")
    print("  [OK] Visual grid saved to results.png")
    print()
    
    # ------------------------------------------------------------------
    # Step 5/5: Compute Final Metrics and Save
    # ------------------------------------------------------------------
    print("Step 5/5: Computing final metrics...")
    from evaluate import summarize
    
    summary = summarize(results)
    
    # Save results to JSON
    results_json = {
        "per_image": [
            {"id": r["id"], "psnr": r["psnr"], "ssim": r["ssim"]}
            for r in results
        ],
        "summary": summary
    }
    
    with open("results.json", "w") as f:
        json.dump(results_json, f, indent=2)
    
    elapsed = time.time() - start_time
    
    # ------------------------------------------------------------------
    # Final Summary
    # ------------------------------------------------------------------
    print()
    print("=" * 50)
    print("  RESULTS SUMMARY")
    print("=" * 50)
    print(f"  Images evaluated : {len(results)}")
    print(f"  Average PSNR     : {summary['avg_psnr']:.2f} dB")
    print(f"  Average SSIM     : {summary['avg_ssim']:.4f}")
    print(f"  Results saved to : results.json")
    print(f"  Visual grid saved: results.png")
    print(f"  Total time       : {elapsed:.1f} seconds")
    print("=" * 50)
    
    # Print sample results
    print()
    print("  Sample results (first 3 images):")
    for r in results[:3]:
        print(f"    Image {r['id']:>4d}: PSNR={r['psnr']:.2f} dB, SSIM={r['ssim']:.4f}")
    
    return results, summary


if __name__ == "__main__":
    main()
