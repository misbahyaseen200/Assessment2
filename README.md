# On-Device AI for Satellite-Based Flood Monitoring

This project is an end-to-end proof-of-concept pipeline for on-device AI inference, specifically designed to address the Satlyt Technical Challenge. It tackles the SpaceNet 8 Flood Detection Challenge dataset to identify flooded infrastructure (buildings and roads) from pre- and post-disaster satellite imagery within a compute-constrained environment.

## 🚀 Features

- **Siamese Model**: MobileNetV3-Small architecture tailored for edge-based change detection.
- **Robust Data Pipeline**: Manifest-based loader handles inconsistent filenames in SpaceNet 8.
- **ONNX Export**: Converts PyTorch model to ONNX format for cross-platform deployment.
- **INT8 Quantization**: Compresses model with static quantization for inference speedup.
- **Performance Monitoring**: Benchmarks and plots CPU/GPU resource use and latency.
- **Metadata Generation**: Small JSON packets summarize inference output for prioritization.
- **Caching Simulation**: Optional LRU cache to model repeat-pass improvements.
- **Visualization**: Professional charts using Matplotlib and Seaborn.

## 🗂️ Project Structure

```
.
├── artifacts/                  # ONNX model outputs
├── sn8_data/                   # SpaceNet 8 raw data
├── venv-stable/                # Virtual environment
│
├── file_manifest.csv           # Verified data file manifest
├── main.ipynb                  # 1. Build and quantize models
├── benchmark.ipynb             # 2. Run performance benchmarks
│
├── create_manifest.py          # Generates file_manifest.csv
├── download_data.py            # (Optional) Download script from Radiant MLHub
│
├── siamese_model.ipynb         # Siamese MobileNetV3 model
├── sn8_dataset.ipynb           # PyTorch Dataset definition
├── export.ipynb                # Export to ONNX
├── quantize.ipynb              # Static INT8 quantization
├── inference.ipynb             # ONNX inference runner
├── metadata_generator.ipynb    # Generate JSON metadata packets
├── monitoring_utils.ipynb      # Resource monitoring tools
└── cache_utils.ipynb           # LRU cache simulation
```

## ⚙️ Setup Instructions

### Prerequisites

- Unix-like OS (macOS/Linux)
- Python 3.11 (use `pyenv` recommended)
- Homebrew (macOS only, for installing pyenv)

### Installation Steps

```bash
# Clone the repository
git clone <your-repo-url>
cd <your-repo-name>

# Create a Python 3.11 virtual environment
python3.11 -m venv venv-stable
source venv-stable/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 🛰️ Dataset Download

- Register at: https://dashboard.mlhub.earth/
- Generate API key
- Paste key in `download_data.py`: `API_KEY = "your_key"`
- Run: `python download_data.py`

## ✅ Pipeline Execution

### 1. Create Data Manifest
```bash
python create_manifest.py
```

### 2. Run Model Creation + Quantization
- Open and run `main.ipynb`

### 3. Run Benchmark
- Open and run `benchmark.ipynb`

## 📊 Key Results

- **INT8 Slower than FP32** on modern CPU (Apple Silicon) due to QDQ overhead
- **Metadata Triage Works**: Enables flood severity-based tile prioritization

**Top 5 Critical Tiles:**
```
tile_id                          | overall_flood_score
--------------------------------|---------------------
10500500C4DD7000_0_31_65.tif    | 0.3499
10500500C4DD7000_0_29_64.tif    | 0.2773
...
```

---