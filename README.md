# SCAR-GS: Scene-level Contrastive Articulated Reconstruction via Actionable Semantic 3D Gaussian Splatting

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/) [![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/) [![CUDA 11.8+](https://img.shields.io/badge/cuda-11.8+-green.svg)](https://developer.nvidia.com/cuda-downloads) [![License](https://img.shields.io/badge/license-Research-orange.svg)](LICENSE.md)

**[🎥 Full Video](https://drive.google.com/file/d/1fuGGJUVn52BiiYLA9U2N23euNnWVsUAN/view?usp=sharing)** | **[📊 Dataset](https://drive.google.com/drive/folders/1LlVTydEwq-NpfUyoEiJO-n-GjXohCrZD?usp=sharing)** | **[📄 Paper (Coming Soon)](#)**

**SCAR-GS** is a novel framework for reconstructing and animating articulated objects from RGB-D sequences using 3D Gaussian Splatting. Our method automatically discovers articulated joints, learns per-Gaussian mobility, and generates photorealistic animations with dual quaternion-based articulation.

---

## 🎬 Demonstration Videos


### 1. Full System Demo
**Description:** A comprehensive showcase of the end-to-end pipeline, including automated reconstruction and seamless animation.
<p align="center">
  <video src="https://github.com/user-attachments/assets/e7370a21-5c2a-4cfd-886a-fda3218838da" width="100%" controls muted>
    Your browser does not support the video tag.
  </video>
</p>

---

### 2. Simulation Modeling
**Description:** High-fidelity articulated object modeling and reconstruction within a controlled simulation environment.
<p align="center">
  <video src="https://github.com/user-attachments/assets/0005878d-892b-48d7-ac30-7da6905b3faf" width="100%" controls muted>
    Your browser does not support the video tag.
  </video>
</p>

---

### 3. Real-World Modeling
**Description:** Robust reconstruction using iPhone-captured posed RGB-D data of articulated objects in the wild.
<p align="center">
  <video src="https://github.com/user-attachments/assets/b327d985-9365-48e1-aa5e-b44fb4bcbf16" width="100%" controls muted>
    Your browser does not support the video tag.
  </video>
</p>
<a href="https://github.com/user-attachments/assets/b327d985-9365-48e1-aa5e-b44fb4bcbf16">Fallback link ↗</a>

---

### 4. Real-World Operation
**Description:** Final deployment on physical hardware, demonstrating real-time response and operational stability.
<p align="center">
  <video src="https://github.com/user-attachments/assets/59fd4998-4277-430d-9b5e-88ebc91560d0" width="100%" controls muted>
    Your browser does not support the video tag.
  </video>
</p>
<a href="https://github.com/user-attachments/assets/59fd4998-4277-430d-9b5e-88ebc91560d0">Fallback link ↗</a>

---

## 🔥 Key Features

### **Three-Stage Progressive Training**
<p align="center">
  <img src="assets/pipeline.png" width="100%"/>
</p>

We decompose the complex joint optimization into three progressive stages:

| Stage | Focus | Key Optimizations |
|-------|-------|-------------------|
| **Stage 1** | Mobility Learning | Learn which Gaussians should move |
| **Stage 2** | Joint Rendering | Jointly optimize mobility and rendering quality |
| **Stage 3** | Articulation DQ | Fix mobility, optimize Dual Quaternion parameters |

---

## 📊 Results

### Qualitative Results
<p align="center">
  <img src="assets/results1.jpg" width="90%"/>
  <img src="assets/results2.jpg" width="91%"/>
  <br/>
  <em>Reconstruction and animation of articulated objects in indoor scenes</em>
</p>

### Quantitative Comparisons

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|--------|--------|--------|---------|
| ArtGS | 24.33 | 0.9213 | 0.1260 |
| ScrewSplat | 24.36 | 0.9232 | 0.1362 |
| ArticulatedGS | **29.35** | 0.9093 | 0.1680 |
| Splart | 27.07 | 0.8749 | 0.1559 |
| **SCAR-GS (Ours)** | 27.17 | **0.9273** | **0.0987** |

### Ablation Study

| Variants | VRAM ↓ | $E_{ang}$ ↓ | $CD_s$ ↓ | $CD_m$ ↓ |
|----------|--------|-------------|----------|----------|
| − VLM | 14.4 | 28.45 | 4.79 | 32.30 |
| − Compression | OOM | − | − | − |
| − Codebook | 14.4 | 1.80 | 3.06 | 6.71 |
| − Cross-Aug | 14.4 | 15.20 | 4.68 | 9.42 |
| **SCAR-GS (Full)** | **14.4** | **0.51** | **2.18** | **2.37** |

<sup>* VRAM in GB; $E_{ang}$ in DEG; $CD_s$ and $CD_m$ in 10⁻² m.</sup>

---

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/SCAR-GS.git
cd SCAR-GS

# Install dependencies
pip install -r requirements.txt

# Install submodules
cd submodules/diff-gaussian-rasterization
pip install -e .
cd ../simple_knn
pip install -e .

# Install SAM2 (for segmentation)
cd ../segment-anything-2
pip install -e .
```

### Data Preparation

```
dataset/
└── scene_name/
    ├── start/
    │   ├── images/          # RGB images
    │   ├── depth/           # Depth maps
    │   ├── id_masks/        # Instance masks (from SAM2)
    │   ├── siglip2_feat/    # Semantic features
    │   └── transforms_train.json  # Camera poses
    └── end/
        └── ... (same structure)
```

### Training Pipeline

```bash
# Step 1: Train base model on start state
python train.py --config configs/scene_name/train.yaml

# Step 2: Detect changes and initialize articulation
python render_end.py --config configs/scene_name/render_end.yaml
python catch_changes.py --config configs/scene_name/catch.yaml

# Step 3: Train articulated model
python train_cargs.py --config configs/scene_name/train_cargs.yaml
```

---

## 📁 Project Structure

```
SCAR-GS/
├── articulation/           # Articulation modeling
│   ├── dqamodel.py        # Dual Quaternion Articulation Model
│   └── dual_quaternion_utils.py  # DQ math utilities
├── encoder/                # Feature extraction
│   ├── sam_encoder/        # SAM2 segmentation
│   └── siglip2/            # SIGLIP2 feature extraction
├── gaussian_renderer/      # Differentiable rasterization
│   └── render.py           # Rendering with articulation
├── scene/                  # Scene representation
│   ├── gaussian_model.py   # Base Gaussian Model
│   ├── cargs_model.py      # Articulated Gaussian Model
│   └── dataset_readers.py  # Data loading
├── utils/                  # Utilities
│   ├── arti_utils.py       # Articulation utilities
│   └── vis_utils.py        # Visualization
├── train_cargs_with_sc.py  # Main training script
├── catch_changes.py        # Change detection
├── render_dqa_animation.py # Animation rendering
└── configs/                # Configuration files
```

---

## 📚 Citation

---

## 📄 License

This project is licensed under the Research License - see the [LICENSE.md](LICENSE.md) file for details.

## 🙏 Acknowledgements

This work builds upon several excellent open-source projects:
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) for base rasterization
- [SAM 2](https://github.com/facebookresearch/sam2) for segmentation
- [SIGLIP2](https://huggingface.co/google/siglip2) for feature extraction

---

<p align="center">
  <img src="assets/logo.png" width="20%"/>
  <br/>
  <strong>SCAR-GS</strong>: Bringing Articulated Objects to Life
</p>
