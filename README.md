# AI Media Upscaler Suite 🚀

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_Enabled-EE4C2C?style=for-the-badge&logo=pytorch)
![OpenCV](https://img.shields.io/badge/OpenCV-DNN_SuperRes-5C3EE8?style=for-the-badge&logo=opencv)
![Flask](https://img.shields.io/badge/Flask-Web_App-000000?style=for-the-badge&logo=flask)

A comprehensive, highly modular suite for upscaling images and videos using state-of-the-art Deep Learning models. This repository unifies multiple architectures (Real-ESRGAN, EDSR, ESPCN, FSRCNN, and LapSRN) under a single, easy-to-use ecosystem featuring a sleek Flask Web UI, a CustomTkinter Desktop GUI, and robust CLI scripts.

---

## ✨ Features

- **Unified Architecture:** Seamlessly switch between PyTorch-based models (Real-ESRGAN) and OpenCV `dnn_superres` models (EDSR, ESPCN, FSRCNN, LapSRN).
- **Video & Image Support:** Upscale individual images, batch-process folders, or upscale full videos frame-by-frame with automatic audio re-attachment.
- **Sleek Web Interface:** A minimalist, bright, modern Flask web application featuring drag-and-drop uploads, dynamic model/scale selection, and real-time Server-Sent Events (SSE) progress tracking.
- **Desktop Application:** An alternative offline CustomTkinter GUI.
- **Robust Batch Processing:** Built-in timeout handling and progress bars for massive datasets.

---

## 📂 Repository Structure

```text
.
├── apps/
│   ├── flask_app/         # The clean, minimalist Web UI (app.py, templates/, static/)
│   ├── desktop/           # CustomTkinter Desktop GUI (app.py)
│   └── web/               # Legacy Gradio & Streamlit interface alternatives
├── lib/
│   └── RealESRGAN/        # Shared core Python package for Real-ESRGAN
├── models/                # Place all `.pth` and `.pb` model weights here
├── notebooks/             # Original Jupyter Notebooks and scratchpad experiments
├── scripts/
│   ├── upscaling/         # Unified CLI scripts (unified_upscaler.py, realesrgan_video.py, etc.)
│   ├── metrics/           # Scripts for calculating PSNR, SSIM, FID, LPIPS
│   └── utils/             # Utilities (downscaler.py, convert_jpg_to_png.py)
└── data/                  # Test images, test videos, and generated outputs
```

---

## 🛠️ Installation

**1. Prerequisites**
- Windows/Linux/macOS
- **Python 3.10** or **3.11** is highly recommended for the best AI library compatibility.
- An NVIDIA GPU is recommended for fast processing.

**2. Clone the repository**
```bash
git clone https://github.com/yourusername/ai-media-upscaler.git
cd ai-media-upscaler
```

**3. Install PyTorch with CUDA (Windows/Nvidia)**
To ensure Real-ESRGAN utilizes your GPU, install the official CUDA-enabled PyTorch build *before* installing the general requirements:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```
*(You can swap `cu121` for `cu118` or `cu130` depending on your Nvidia driver).*

**4. Install Remaining Dependencies**
```bash
pip install -r requirements.txt
```

**5. Download Model Weights**
Ensure you have the required weights placed inside the `/models/` directory. The app dynamically scans for the following expected naming conventions:
- `RealESRGAN_x2.pth`, `RealESRGAN_x4.pth`, `RealESRGAN_x8.pth`
- `EDSR_x2.pb`, `EDSR_x4.pb`
- `LapSRN_x2.pb`, `LapSRN_x4.pb`, `LapSRN_x8.pb`
- `ESPCN_x3.pb`, `ESPCN_x4.pb`
- `FSRCNN_x3.pb`, `FSRCNN_x4.pb`

---

## 🚀 Usage

### 🌐 1. Flask Web Application (Recommended)
Launch the beautiful, real-time web interface:
```bash
python apps/flask_app/app.py
```
Open your browser and navigate to `http://127.0.0.1:5000`. You can upload videos or images, select your desired model and scale, and watch the real-time progress bar!

### 💻 2. Desktop GUI
If you prefer a native desktop application:
```bash
python apps/desktop/app.py
```

### ⌨️ 3. Command Line Interface (CLI)
For batch operations or server environments, utilize the unified upscaling scripts:

**Batch Image Upscaling:**
```bash
python scripts/upscaling/realesrgan_image_robust.py
```

**Video Upscaling:**
```bash
python scripts/upscaling/realesrgan_video.py
```
*(Note: You can easily modify the input/output paths directly in the `__main__` block of the scripts).*

---

## 📊 Performance Metrics
The `scripts/metrics/` folder contains various scripts to evaluate the quality of your upscaled images against ground truths. Available metrics include:
- **PSNR** (Peak Signal-to-Noise Ratio)
- **SSIM** (Structural Similarity Index)
- **FID** (Fréchet Inception Distance)
- **LPIPS** (Learned Perceptual Image Patch Similarity)

---

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

## 📝 License
This project is open-source and available under the [MIT License](LICENSE).
