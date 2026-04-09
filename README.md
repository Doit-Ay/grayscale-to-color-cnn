# Grayscale to Color Image Reconstruction Using a CNN Autoencoder

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c?logo=pytorch)
![CUDA](https://img.shields.io/badge/CUDA-12.1-76b900?logo=nvidia)
![Flask](https://img.shields.io/badge/Flask-3.1-black?logo=flask)

An AI-powered image colorization system that converts grayscale images into full-color RGB images using a pretrained **CNN Autoencoder** (SIGGRAPH 2017 by Richard Zhang et al.).

## Results

| Metric | Value |
|--------|-------|
| Average PSNR | **24.54 dB** |
| Average SSIM | **0.9438** |
| Processing Speed | ~10 img/s (GPU) |
| Images Evaluated | 100 (CIFAR-10) |

## Features

- **GPU-Accelerated** — CUDA-powered inference in under 2 seconds
- **Web Interface** — Drag-and-drop upload via ChromaAI frontend
- **LAB Color Space** — Perceptually accurate color prediction
- **Quality Metrics** — Real-time PSNR and SSIM scoring
- **Batch Evaluation** — Evaluate 100 images with visual comparison grid

## Architecture

The model works in **LAB color space**:

1. **Input**: Grayscale image (L channel)
2. **CNN Autoencoder**: 8 conv blocks (encoder → dilated bottleneck → decoder)
3. **Output**: Predicted A and B color channels
4. **Merge**: L + predicted AB → convert LAB to RGB → colorized image

The SIGGRAPH17 model has ~32M parameters, trained on 1.3M ImageNet images.

## Project Structure

```
├── main.py              # Batch evaluation pipeline (100 images)
├── app.py               # Flask web server + ChromaAI frontend
├── load_model.py        # Model loading (SIGGRAPH17 / ECCV16)
├── load_data.py         # Dataset loading (CIFAR-10)
├── inference.py         # Colorization inference function
├── evaluate.py          # PSNR & SSIM computation
├── visualize.py         # Comparison grid generation
├── generate_pdf.py      # PDF documentation generator
├── templates/
│   └── index.html       # ChromaAI website frontend
├── colorization_repo/   # Cloned richzhang/colorization
├── requirements.txt     # Python dependencies
└── Project_Documentation.pdf
```

## Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/grayscale-to-color-cnn.git
cd grayscale-to-color-cnn
```

### 2. Create virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Clone the colorization model
```bash
git clone https://github.com/richzhang/colorization.git colorization_repo
```

> **Note**: Remove `from IPython import embed` lines from `colorization_repo/colorizers/util.py` and `eccv16.py` if you get import errors.

## Usage

### Run Batch Evaluation (100 images)
```bash
python main.py
```
This will:
- Download the SIGGRAPH17 model weights (~130MB, first run only)
- Download CIFAR-10 test set (~170MB, first run only)
- Colorize 100 images and compute PSNR/SSIM
- Save `results.json` and `results.png`

### Run Web Application
```bash
python app.py
```
Open **http://localhost:5000** in your browser. Upload any grayscale image and get instant colorization.

### Generate PDF Documentation
```bash
python generate_pdf.py
```

## How It Works

| Step | Process | Details |
|------|---------|---------|
| 1 | Upload grayscale image | Any PNG/JPG/BMP |
| 2 | Convert to LAB | Separate lightness from color |
| 3 | Extract L channel | This IS the grayscale input |
| 4 | CNN predicts AB | 313 quantized color bins → A,B channels |
| 5 | Merge L + AB | Reconstruct full LAB image |
| 6 | Convert to RGB | Final colorized output |

## Tech Stack

- **PyTorch 2.5** — Deep learning framework
- **CUDA 12.1** — GPU acceleration
- **SIGGRAPH17** — Pretrained CNN Autoencoder
- **Flask 3.1** — Web server
- **scikit-image** — PSNR/SSIM metrics
- **OpenCV** — Image processing
- **matplotlib** — Visualization

## References

1. Zhang, R., Isola, P., & Efros, A.A. (2016). *Colorful Image Colorization*. ECCV 2016.
2. Zhang, R., et al. (2017). *Real-Time User-Guided Image Colorization with Learned Deep Priors*. SIGGRAPH 2017.
3. [richzhang/colorization](https://github.com/richzhang/colorization)

## License

This project uses the pretrained model from [richzhang/colorization](https://github.com/richzhang/colorization) which is released under the BSD 2-Clause License.
