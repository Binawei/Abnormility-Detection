# Abnormality Detection Using Few-Shot Learning

This project implements an end-to-end pipeline for detecting abnormalities in medical images using a combination of deep learning approaches: **Segmentation**, **Reconstruction**, **Uncertainty Estimation**, and **Threshold Optimization**.

---

## 🎯 Project Overview

The pipeline combines three complementary approaches to detect abnormalities:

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
    ├── aggregated/           # Approach 1: Aggregated uncertainty (simpler)
    ├── separated/            # Approach 2: Per-tissue thresholds (detailed)
    └── finetuned/            # Approach 3: Fine-tuned VAE (advanced)
```





##  Pipeline Execution

### **Step 1: Segmentation (Run Once)**
Train the U-Net model to segment tissue types.

```bash
cd segmentation

# Preprocess NIfTI to PNG
python preprocess.py

# Train U-Net
python training.py
```

**Output:** `models/best_model.pth`

---

### **Step 2: Reconstruction (Run Once)**
Train the CVAE model on normal tissue patterns.

```bash
cd ../reconstruction

# Preprocess NIfTI to PNG
python data_prep.py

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

### **Step 4: Thresholding (Three try the three aproaches, recommends finetuned approach)**

**Prerequisites:** Manual annotation of 8 cases in 3D Slicer

#### **Option A: Aggregated Uses combined aggregation using Max**
```bash
cd ../thresholding/aggregated

# Edit config.py to set annotation paths
python run_aggregated.py
```

**Parameters Learned:** 2 (threshold_img, threshold_seg)

---

#### **Option B: Separated Uses different segmented regions**
```bash
cd ../separated

# Edit config.py to set annotation paths
python run_separated.py
```

#### **Option C: Fine tuned**
```bash
cd ../finetuned

# Edit config.py to set annotation paths
python run_finetuned.py
```

**Parameters Learned:** 4 thresholds + fine-tuned VAE weights

---

## 📊 How The Three Workflows Work Together

### **Workflow 1: Segmentation (U-Net)**
- **Input:** Ultrasound images
- **Output:** Tissue segmentation masks
- **Purpose:** Provides anatomical context

### **Workflow 2: Reconstruction (CVAE)**
- **Input:** Normal ultrasound images
- **Output:** Trained VAE model that reconstructs normal patterns
- **Purpose:** Learns what "normal" tissue looks like

### **Workflow 3: Uncertainties (Error Maps)**
- **Inputs:** 
  - Trained U-Net model (from Workflow 1)
  - Trained CVAE model (from Workflow 2)
  - New images (normal + abnormal)
- **Process:**
  1. CVAE tries to reconstruct images → generates **reconstruction errors**
  2. U-Net segments images → generates **segmentation uncertainties**
  3. Combines/aggregates these error maps
- **Output:** Per-pixel error maps indicating abnormality likelihood

### **Workflow 4: Thresholding (Optimization)**
- **Inputs:**
  - Error maps (from Workflow 3)
  - Human annotations (8 cases)
- **Process:** Learns optimal thresholds to combine error maps
- **Output:** Final abnormality detection masks






