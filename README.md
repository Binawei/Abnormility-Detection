# Abnormality Detection Using Few-Shot Learning

This project implements an end-to-end pipeline for detecting abnormalities in medical images using deep learning.

---

## 🎯 Project Overview

The pipeline combines the follwing approaches:

1. **U-Net Segmentation** → Segments tissue types
2. **CVAE Reconstruction** → Learns normal tissue patterns via reconstruction
3. **Uncertainty Analysis** → Generates error maps from both models
4. **Threshold Optimization** → Learns optimal thresholds to combine error maps for final abnormality detection

---

## 📁 Project Structure

```
abnormality detection/
│
├── segmentation/              # U-Net for tissue segmentation
├── reconstruction/            # CVAE for learning normal patterns
├── uncertainties/             # Generate error maps (bridges reconstruction → thresholding)
└── thresholding/             # Optimize thresholds for abnormality detection
    ├── aggregated/           # Approach 1: Aggregated uncertainty
    ├── separated/            # Approach 2: Per-tissue thresholds
    └── finetuned/            # Approach 3: Fine-tuned VAE
```





##  Pipeline Execution

### **Step 1: Segmentation (Run Once)**
Train the U-Net model to segment tissue types.

```bash
cd segmentation

# Train U-Net
python training.py
```

**Output:** `models/best_model.pth`

---

### **Step 2: Reconstruction (Run Once)**
Train the CVAE model on normal tissue patterns.

```bash
cd ../reconstruction

# Train CVAE
python training.py
```

**Output:** `checkpoints/V7/best_model.pth`

---

### **Step 3: Uncertainties (Run Once per Trained Model)**
Generate error maps from both models.

```bash
cd ../uncertainties

# Step 1: Generate image reconstruction errors from CVAE
python step1_generate_image_errors.py

# Step 2: Generate segmentation uncertainties from U-Net
python step2_generate_seg_uncertainties.py

# Step 3: Aggregate segmentation maps
python step3_aggregate_seg_maps.py
```

**Output:**
- `error_maps/*/image_errors/*.npy`
- `error_maps/*/seg_uncertainties/*.npy`
- `error_maps/*/seg_errors_aggregated/*.npy`
- `error_maps/*/seg_errors_{muscle|endometrium|midline}/*.npy`

---

### **Step 4: Thresholding**

**Prerequisites:** Manual annotations

```bash
cd ../finetuned

# Edit config.py to set annotation paths
python run_finetuned.py
```

**Parameters Learned:** 4 thresholds + fine-tuned VAE weights

---

## 📊 How The Three Workflows Work Together

### **Workflow 1: Segmentation (U-Net)**
- Takes in images as input and output segmentation masks

### **Workflow 2: Reconstruction (CVAE)**
- Takes Normal images as input and outputs reconstructed images

### **Workflow 3: Uncertainties (Error Maps)**
- **Inputs:** 
  - Trained U-Net model, reconstruction model and new images and outputs error maps indicating possibility of abnormality.

### **Workflow 4: Thresholding (Optimization)**
- Takes the Error maps and manual annotations as input, and output the final abnormality detection masks






