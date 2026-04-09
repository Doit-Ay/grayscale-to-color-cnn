"""
generate_pdf.py
===============
Generates a professional PDF document for the 
Grayscale to Color Image Reconstruction project.
"""

import os
from fpdf import FPDF


class ProjectPDF(FPDF):
    """Custom PDF class with header/footer."""
    
    def header(self):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, "Grayscale to Color Image Reconstruction | CNN Autoencoder", align="L")
        self.ln(4)
        self.set_draw_color(100, 80, 220)
        self.set_line_width(0.4)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(6)
    
    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")
    
    def section_title(self, num, title):
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(50, 40, 120)
        self.cell(0, 12, f"{num}. {title}", new_x="LMARGIN", new_y="NEXT")
        self.ln(2)
    
    def sub_title(self, title):
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(80, 60, 160)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)
    
    def body_text(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 6, text)
        self.ln(2)
    
    def bold_text(self, text):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 6, text)
        self.ln(1)
    
    def code_block(self, code):
        self.set_font("Courier", "", 9)
        self.set_fill_color(240, 240, 248)
        self.set_text_color(60, 40, 120)
        for line in code.strip().split("\n"):
            self.cell(0, 5, f"  {line}", new_x="LMARGIN", new_y="NEXT", fill=True)
        self.ln(3)
        self.set_text_color(40, 40, 40)
    
    def add_table(self, headers, rows, col_widths=None):
        if col_widths is None:
            col_widths = [190 / len(headers)] * len(headers)
        
        # Header
        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(80, 60, 160)
        self.set_text_color(255, 255, 255)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 8, h, border=1, fill=True, align="C")
        self.ln()
        
        # Rows
        self.set_font("Helvetica", "", 9)
        self.set_text_color(40, 40, 40)
        fill = False
        for row in rows:
            if fill:
                self.set_fill_color(245, 243, 255)
            else:
                self.set_fill_color(255, 255, 255)
            for i, cell in enumerate(row):
                self.cell(col_widths[i], 7, str(cell), border=1, fill=True, align="C")
            self.ln()
            fill = not fill
        self.ln(3)
    
    def bullet(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        x = self.get_x()
        self.cell(6, 6, "-")
        self.multi_cell(0, 6, text)
        self.ln(1)


def generate():
    pdf = ProjectPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)
    
    # ===== TITLE PAGE =====
    pdf.add_page()
    pdf.ln(50)
    pdf.set_font("Helvetica", "B", 28)
    pdf.set_text_color(50, 40, 120)
    pdf.cell(0, 14, "Grayscale to Color", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 14, "Image Reconstruction", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(8)
    pdf.set_font("Helvetica", "", 16)
    pdf.set_text_color(100, 80, 200)
    pdf.cell(0, 10, "Using a CNN Autoencoder", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(12)
    pdf.set_draw_color(100, 80, 220)
    pdf.set_line_width(0.8)
    pdf.line(60, pdf.get_y(), 150, pdf.get_y())
    pdf.ln(12)
    pdf.set_font("Helvetica", "", 12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, "Model: SIGGRAPH 2017 (Richard Zhang et al.)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, "Framework: PyTorch 2.5 | CUDA 12.1", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, "Evaluation: 100 images | PSNR: 24.54 dB | SSIM: 0.9438", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(30)
    pdf.set_font("Helvetica", "I", 10)
    pdf.set_text_color(150, 150, 150)
    pdf.cell(0, 8, "ML Project Documentation", align="C", new_x="LMARGIN", new_y="NEXT")
    
    # ===== 1. PROJECT OVERVIEW =====
    pdf.add_page()
    pdf.section_title("1", "Project Overview")
    pdf.body_text(
        "This project implements an AI-powered image colorization system that converts "
        "grayscale (black-and-white) images into full-color RGB images using a pretrained "
        "Convolutional Neural Network (CNN) Autoencoder.\n\n"
        "The system uses the SIGGRAPH 2017 model by Richard Zhang et al., which was trained "
        "on 1.3 million images from ImageNet to learn the mapping from grayscale to color."
    )
    
    pdf.sub_title("Key Results")
    pdf.add_table(
        ["Metric", "Value", "Meaning"],
        [
            ["Average PSNR", "24.54 dB", "Good reconstruction quality"],
            ["Average SSIM", "0.9438", "High structural similarity"],
            ["Processing Speed", "~10 img/s", "On NVIDIA GPU (CUDA)"],
            ["Images Evaluated", "100", "From CIFAR-10 test set"],
        ],
        [50, 50, 90]
    )
    
    # ===== 2. ARCHITECTURE =====
    pdf.section_title("2", "Architecture & How It Works")
    
    pdf.sub_title("2.1 The Core Idea - LAB Color Space")
    pdf.body_text(
        "The model works in the LAB color space, not RGB. LAB separates an image into three channels:"
    )
    pdf.add_table(
        ["Channel", "What It Represents", "Range"],
        [
            ["L (Lightness)", "Brightness / grayscale info", "0 to 100"],
            ["A (Green-Red)", "Color axis: green to red", "-128 to 127"],
            ["B (Blue-Yellow)", "Color axis: blue to yellow", "-128 to 127"],
        ],
        [45, 85, 60]
    )
    pdf.body_text(
        "KEY INSIGHT: A grayscale image IS the L channel. The model's job is to predict "
        "the missing A and B channels from the L channel alone."
    )
    
    pdf.sub_title("2.2 End-to-End Pipeline")
    pdf.body_text("The colorization pipeline follows these steps:")
    steps = [
        "1. Input: Grayscale image",
        "2. Convert to LAB color space",
        "3. Extract L channel (lightness)",
        "4. Resize to 256 x 256 pixels",
        "5. Pass L channel through CNN Autoencoder",
        "6. Model predicts A and B (color) channels",
        "7. Merge original L + predicted AB",
        "8. Convert LAB back to RGB",
        "9. Output: Full-color image",
    ]
    for s in steps:
        pdf.bullet(s)
    pdf.ln(2)
    
    pdf.sub_title("2.3 CNN Autoencoder Architecture (SIGGRAPH17)")
    pdf.body_text(
        "The model is a deep CNN with 8 convolutional blocks organized as an encoder-decoder:"
    )
    pdf.add_table(
        ["Block", "Filters", "Special", "Purpose"],
        [
            ["Block 1-2", "64, 128", "Stride 2", "Encoder: downsample"],
            ["Block 3-4", "256, 512", "Stride 2", "Encoder: extract features"],
            ["Block 5-6", "512, 512", "Dilation 2", "Bottleneck: large receptive field"],
            ["Block 7", "512", "Standard", "Decoder: refine features"],
            ["Block 8", "256 -> 313", "1x1 conv", "Decoder: predict color bins"],
        ],
        [30, 35, 50, 75]
    )
    pdf.body_text(
        "Input: L channel (1 x 256 x 256)\n"
        "Output: AB channels (2 x 256 x 256)\n"
        "Total Parameters: ~32 million\n\n"
        "The model predicts a probability distribution over 313 quantized AB color bins, "
        "then converts to continuous AB values. This classification approach (vs regression) "
        "prevents the model from averaging colors and producing grayish results."
    )
    
    pdf.sub_title("2.4 How the Model Was Trained")
    pdf.body_text(
        "The model was trained by the original authors (we use pretrained weights):\n\n"
        "Dataset: 1.3 million images from ImageNet\n"
        "Process: Color images -> LAB -> feed L as input -> predict AB channels\n"
        "Loss: Cross-entropy on 313 quantized AB bins (not MSE)\n"
        "Class Rebalancing: Rare colors (vibrant yellow, purple) are upweighted "
        "to encourage diverse, vivid colorizations."
    )
    
    # ===== 3. PROJECT STRUCTURE =====
    pdf.add_page()
    pdf.section_title("3", "Project Structure")
    pdf.code_block(
        "d:\\ML\\\n"
        "|-- main.py              # Batch evaluation pipeline (100 images)\n"
        "|-- app.py               # Flask web server (frontend + API)\n"
        "|-- load_model.py        # Model loading (SIGGRAPH17 / ECCV16)\n"
        "|-- load_data.py         # Dataset loading (CIFAR-10)\n"
        "|-- inference.py         # Colorization function\n"
        "|-- evaluate.py          # PSNR & SSIM computation\n"
        "|-- visualize.py         # Comparison grid generation\n"
        "|-- templates/\n"
        "|   |-- index.html       # ChromaAI website frontend\n"
        "|-- colorization_repo/   # Cloned richzhang/colorization\n"
        "|   |-- colorizers/      # Model definitions & utilities\n"
        "|-- data/                # CIFAR-10 dataset (auto-downloaded)\n"
        "|-- results.json         # Per-image evaluation metrics\n"
        "|-- results.png          # Visual comparison grid\n"
        "|-- venv/                # Python 3.12 virtual environment"
    )
    
    # ===== 4. FILE EXPLANATIONS =====
    pdf.section_title("4", "File-by-File Explanation")
    
    pdf.sub_title("4.1 load_model.py")
    pdf.body_text(
        "Purpose: Loads the pretrained colorization model.\n\n"
        "Flow:\n"
        "1. Checks for CUDA GPU availability\n"
        "2. Tries SIGGRAPH17 model first (higher quality, ~130MB weights)\n"
        "3. Falls back to ECCV16 model if SIGGRAPH17 fails\n"
        "4. Sets model to eval() mode (disables dropout/batch norm training)\n"
        "5. Moves model to GPU if available"
    )
    pdf.code_block(
        "from colorizers import siggraph17\n"
        "model = siggraph17(pretrained=True).eval()\n"
        "model.cuda()  # Move to GPU"
    )
    
    pdf.sub_title("4.2 load_data.py")
    pdf.body_text(
        "Purpose: Loads 100 test images for evaluation.\n\n"
        "Flow:\n"
        "1. Downloads CIFAR-10 test set (~170MB, 10,000 images)\n"
        "2. Takes the first 100 images\n"
        "3. Resizes each to 256x256\n"
        "4. Creates ground truth (RGB) and grayscale (L) versions\n"
        "5. Returns list of {grayscale, ground_truth, id} dicts"
    )
    
    pdf.sub_title("4.3 inference.py")
    pdf.body_text(
        "Purpose: The core colorization function.\n\n"
        "Detailed processing steps:\n"
        "1. Convert grayscale PIL image to 3-channel pseudo-RGB numpy array\n"
        "2. Preprocess: RGB -> LAB, extract L channel, create PyTorch tensors\n"
        "3. Run model inference with torch.no_grad() (no gradient computation)\n"
        "4. Model outputs predicted AB channels\n"
        "5. Postprocess: Merge L + predicted AB, resize, convert LAB -> RGB\n"
        "6. Return colorized PIL image"
    )
    
    pdf.sub_title("4.4 evaluate.py")
    pdf.body_text("Purpose: Computes image quality metrics between predicted and ground truth.")
    pdf.add_table(
        ["Metric", "Full Name", "Measures", "Good Range"],
        [
            ["PSNR", "Peak Signal-to-Noise Ratio", "Pixel-level accuracy", "24-30+ dB"],
            ["SSIM", "Structural Similarity Index", "Perceptual quality", "0.9-1.0"],
        ],
        [30, 60, 55, 45]
    )
    
    pdf.sub_title("4.5 visualize.py")
    pdf.body_text(
        "Purpose: Creates a 10x3 visual comparison grid saved as results.png.\n"
        "Columns: Input Grayscale | AI Predicted Color | Ground Truth\n"
        "Each predicted image has PSNR and SSIM scores annotated below."
    )
    
    pdf.sub_title("4.6 main.py")
    pdf.body_text(
        "Purpose: Orchestrates the complete evaluation pipeline.\n\n"
        "Execution order:\n"
        "Step 1/5: Load SIGGRAPH17 model onto GPU\n"
        "Step 2/5: Load 100 CIFAR-10 test images\n"
        "Step 3/5: Run colorization on all 100 images\n"
        "Step 4/5: Save visual comparison grid (results.png)\n"
        "Step 5/5: Compute average PSNR/SSIM, save results.json"
    )
    
    pdf.sub_title("4.7 app.py - Web Application")
    pdf.body_text(
        "Purpose: Flask web server serving the ChromaAI frontend.\n\n"
        "Routes:\n"
        "GET / -> Serves the HTML/CSS/JS website (index.html)\n"
        "POST /colorize -> Accepts uploaded image, returns base64 colorized result\n\n"
        "The model is loaded once at startup and kept in memory for fast inference. "
        "Images are processed on GPU and returned as base64-encoded PNGs."
    )
    
    # ===== 5. ENVIRONMENT =====
    pdf.add_page()
    pdf.section_title("5", "Environment Setup")
    pdf.add_table(
        ["Component", "Version", "Purpose"],
        [
            ["Python", "3.12", "Runtime (via venv)"],
            ["PyTorch", "2.5.1+cu121", "Deep learning framework"],
            ["CUDA", "12.1", "GPU acceleration"],
            ["torchvision", "0.20.1", "Datasets & transforms"],
            ["OpenCV", "4.13.0", "Image processing"],
            ["scikit-image", "0.26.0", "PSNR/SSIM, LAB conversion"],
            ["matplotlib", "3.10.8", "Visualization"],
            ["Flask", "3.1.3", "Web server"],
            ["Pillow", "12.1.1", "Image I/O"],
        ],
        [50, 50, 90]
    )
    
    # ===== 6. HOW TO RUN =====
    pdf.section_title("6", "How to Run")
    pdf.sub_title("Batch Evaluation (100 images)")
    pdf.code_block("d:\\ML\\venv\\Scripts\\python.exe d:\\ML\\main.py")
    pdf.body_text("Output: results.json (metrics) + results.png (visual grid)")
    
    pdf.sub_title("Web Application")
    pdf.code_block("d:\\ML\\venv\\Scripts\\python.exe d:\\ML\\app.py")
    pdf.body_text("Then open http://localhost:5000 in your browser.")
    
    # ===== 7. RESULTS ANALYSIS =====
    pdf.section_title("7", "Results Analysis")
    pdf.body_text("Performance distribution across 100 evaluated images:")
    pdf.add_table(
        ["PSNR Range", "Count", "Interpretation"],
        [
            ["< 18 dB", "~8", "Poor (complex/colorful scenes)"],
            ["18 - 24 dB", "~35", "Moderate"],
            ["24 - 28 dB", "~40", "Good"],
            ["28 - 32 dB", "~12", "Very Good"],
            ["> 32 dB", "~5", "Excellent (simple scenes)"],
        ],
        [50, 40, 100]
    )
    pdf.body_text(
        "Best performing: Images with uniform backgrounds and simple objects (PSNR up to 40 dB).\n\n"
        "Worst performing: Images with vibrant or unusual colors like bright red cars "
        "or green frogs (PSNR ~14 dB). The model predicts the most likely color based on "
        "training data statistics."
    )
    
    # ===== 8. VISUAL RESULTS =====
    results_img = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.png")
    if os.path.exists(results_img):
        pdf.add_page()
        pdf.section_title("8", "Visual Results")
        pdf.body_text("Comparison grid: Input Grayscale (left) | AI Predicted (center) | Ground Truth (right)")
        try:
            pdf.image(results_img, x=15, w=180)
        except Exception as e:
            pdf.body_text(f"[Image could not be embedded: {e}]")
    
    # ===== 9. KEY CONCEPTS (Viva Q&A) =====
    pdf.add_page()
    pdf.section_title("9", "Key Concepts (Viva Q&A)")
    
    qa_pairs = [
        ("Q: Why LAB color space instead of RGB?",
         "LAB separates brightness (L) from color (AB). A grayscale image already contains "
         "all brightness info, so the model only needs to predict 2 channels (A, B) instead "
         "of 3 (R, G, B). This is more efficient and avoids conflating brightness with color."),
        
        ("Q: Why CNN Autoencoder architecture?",
         "The encoder compresses the image to understand high-level features (edges, textures, "
         "objects), and the decoder uses that understanding to predict appropriate colors. "
         "The bottleneck forces the network to learn meaningful, compact representations."),
        
        ("Q: What are dilated convolutions?",
         "Dilated convolutions expand the receptive field without increasing parameters or "
         "reducing resolution. This helps the model see a larger context area when deciding "
         "pixel colors (e.g., recognizing sky to predict blue)."),
        
        ("Q: Why 313 color bins instead of continuous values?",
         "Treating colorization as classification over discrete bins prevents the model from "
         "averaging colors (which produces grayish/desaturated results). It can make bold, "
         "confident color predictions by picking the most likely color bin."),
        
        ("Q: What are PSNR and SSIM?",
         "PSNR (Peak Signal-to-Noise Ratio) measures pixel-by-pixel accuracy in decibels. "
         "SSIM (Structural Similarity Index) measures perceptual quality by comparing "
         "luminance, contrast, and structural patterns - closer to human perception."),
        
        ("Q: How does the model handle ambiguity?",
         "Many objects can be multiple colors (e.g., a car can be any color). The model "
         "predicts the most statistically likely color from training data. This is why natural "
         "colors (skin, sky, grass) work well, but unusual colors may be wrong."),
        
        ("Q: What is the difference between ECCV16 and SIGGRAPH17?",
         "ECCV16 is the original colorization model (2016). SIGGRAPH17 is an improved version "
         "with better architecture and supports user-guided colorization with color hints. "
         "We use SIGGRAPH17 for higher quality results."),
    ]
    
    for q, a in qa_pairs:
        pdf.bold_text(q)
        pdf.body_text(a)
    
    # ===== 10. REFERENCES =====
    pdf.add_page()
    pdf.section_title("10", "References")
    refs = [
        "1. Zhang, R., Isola, P., & Efros, A.A. (2016). Colorful Image Colorization. ECCV 2016.",
        "2. Zhang, R., et al. (2017). Real-Time User-Guided Image Colorization with Learned Deep Priors. SIGGRAPH 2017.",
        "3. GitHub Repository: https://github.com/richzhang/colorization",
        "4. PyTorch Documentation: https://pytorch.org/docs/",
        "5. scikit-image Metrics: https://scikit-image.org/docs/stable/api/skimage.metrics.html",
    ]
    for r in refs:
        pdf.bullet(r)
    
    # ===== SAVE =====
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Project_Documentation.pdf")
    pdf.output(output_path)
    print(f"PDF saved to: {output_path}")
    print(f"Size: {os.path.getsize(output_path) / 1024:.1f} KB")
    return output_path


if __name__ == "__main__":
    generate()
