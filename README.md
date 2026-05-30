# Camera ISP Pipeline

A camera Image Signal Processing (ISP) pipeline implemented **from scratch** using NumPy and OpenCV — no ISP libraries required.

Demonstrates the complete pipeline from RAW sensor data to a final display-ready image, with a focus on industrial computer vision applications.

---

## Pipeline Overview

```
RAW Bayer (RGGB)
    │
    ├─ 1. Black Level Correction      Remove sensor dark current offset
    ├─ 2. Demosaicing (Bilinear)       Reconstruct full-resolution RGB from CFA
    ├─ 3. White Balance               Gray World auto-WB or manual gain
    ├─ 4. Color Correction Matrix     Correct sensor spectral response to sRGB
    ├─ 5. Tone Mapping (Reinhard)     Compress HDR linear light to display range
    ├─ 6. Noise Reduction             Bilateral Filter or Non-Local Means (NLM)
    ├─ 7. Sharpening                  Unsharp Masking
    └─ 8. CLAHE (optional)            Adaptive contrast for industrial low-light
```

---

## Results

### Full Pipeline — Step-by-Step Visualization
![Pipeline Steps](outputs/isp_pipeline_steps.png)

### CLAHE for Industrial Low-Light Enhancement
![CLAHE Demo](outputs/clahe_industrial_demo.png)

| Global Histogram Equalization | CLAHE |
|:-----------------------------:|:-----:|
| Over-enhances uniform regions, introduces artifacts | Contrast-limited, preserves local detail |

---

## Key Algorithms

| Module | Algorithm | Key Concept |
|:-------|:----------|:------------|
| Demosaicing | Bilinear Interpolation | Fill missing R/G/B pixels using neighboring CFA values |
| White Balance | Gray World | Scene average color should tend toward neutral gray |
| Tone Mapping | Reinhard | `out = x / (1 + x)` — soft HDR compression, no hard clipping |
| Noise Reduction | Bilateral Filter | Edge-preserving smoothing via joint spatial + color weights |
| Noise Reduction | NLM | Non-local patch similarity weighting — better than bilateral |
| Sharpening | Unsharp Masking | `sharp = orig + α × (orig − blurred)` |
| CLAHE | Adaptive Histogram EQ | Clip-limited local contrast, avoids noise amplification |

---

## Connection to Pose Estimation Research

This ISP pipeline was developed alongside research on a **real-time lower back injury monitoring system** for industrial workplaces.

In that system, MediaPipe Pose processes RTSP camera streams to extract 3D skeleton keypoints for action recognition. Skeleton detection quality depends heavily on image quality — especially under challenging industrial lighting:

- **Strong backlighting** → keypoints become invisible
- **Low-light warehouses** → detection confidence drops

CLAHE pre-processing improves MediaPipe's keypoint `valid_ratio` under adverse lighting conditions, reducing skeleton detection failures before they propagate to the downstream action classifier.

Related project: [**skeleton-action-recognition**](https://github.com/Yuan-Yuan52/skeleton-action-recognition)

---

## Usage

```bash
# Install dependencies
pip install numpy opencv-python matplotlib

# Run demo with synthetic test image
python src/demo_isp.py --generate_synthetic

# Run demo with your own image
python src/demo_isp.py --image path/to/image.jpg

# Use in your own code
from src.isp_pipeline import ISPPipeline

isp = ISPPipeline(config={
    "wb_mode": "gray_world",       # Auto white balance
    "tone_mapping": "reinhard",    # Reinhard tone mapping
    "denoise_mode": "bilateral",   # Bilateral filter denoising
    "clahe": True,                 # Enable CLAHE (industrial low-light)
    "clahe_clip": 2.0,
})

output = isp.process_rgb(your_rgb_image)  # input: uint8, output: uint8
```

---

## Repository Structure

```
src/
├── isp_pipeline.py   # Full ISP pipeline implementation (8 modules)
└── demo_isp.py       # Demo script — generates step-by-step comparison figures

outputs/
├── isp_pipeline_steps.png      # Step-by-step pipeline visualization
├── isp_before_after.png        # Before / After comparison
└── clahe_industrial_demo.png   # CLAHE vs Global EQ for low-light scenes
```

---

## Requirements

```
numpy
opencv-python
matplotlib
```

---

## Author

**Ching-Yuan Yen (顏慶源)**  
Graduate Institute of Photonics & Optoelectronics, National Taiwan University, 2026
