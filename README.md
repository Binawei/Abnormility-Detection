# Abnormality Detection Using Few-Shot Learning

This project implements an end-to-end pipeline for detecting abnormalities in medical images using deep learning.

---

## Setup

### Requirements
- **Python:** 3.8 or higher
### Installation

```bash
# Clone the repository
git clone https://github.com/Binawei/Abnormility-Detection.git
cd Abnormility-Detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Pre-trained Models
Pre-trained model weights are available in the `model_weights/` directory:
- `unet_segmentation.pth` - U-Net segmentation model
- `cvae_reconstruction.pth` - CVAE reconstruction model

---

## Project Overview

The pipeline combines three complementary approaches to detect abnormalities:

1. **U-Net Segmentation** → Segments tissue types
2. **CVAE Reconstruction** → Learns normal tissue patterns via reconstruction
3. **Uncertainty Analysis** → Generates error maps from both models
4. **Threshold Optimization** → Learns optimal thresholds to combine error maps for final abnormality detection

---

## Project Structure

```
abnormality detection/
│
├── segmentation/        
├── reconstruction/       
├── uncertainties/            
└── thresholding/            
    ├── aggregated/          
    ├── separated/        
    └── finetuned/          
```





## 🏃 Quick Start
### **Step 1: Generate Uncertainties**
Generate error maps using the pre-trained models.

```bash
cd uncertainties

# Step 1: Generate image reconstruction errors from CVAE
python step1_generate_image_errors.py

# Step 2: Generate segmentation uncertainties from U-Net
python step2_generate_seg_uncertainties.py

# Step 3: Aggregate segmentation maps
python step3_aggregate_seg_maps.py
```

**Output:** Error maps in `error_maps/*/`

---

### **Step 2: Optimize Thresholds**

**Prerequisites:** Few Manual annotations

```bash
cd ../thresholding/finetuned

# Edit config.py to set your annotation paths and case names
python run_finetuned.py
```

**Output:** Optimized thresholds and final abnormality detection results

---

##  License

---
`

