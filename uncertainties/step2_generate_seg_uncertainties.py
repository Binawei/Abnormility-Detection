"""
Step 1.2: Generate Segmentation Uncertainty Maps
Generate uncertainty maps for 3 tissue classes from U-Net model.

Input:
    - Trained U-Net model: ../../U-Net-Image-Segementation/models/best_model.pth
    - Images: ../png_data/normal/*.png and ../png_data/abnormal/*.png

Output:
    - error_maps/normal/seg_uncertainties/*.npy (3, H, W) per image
    - error_maps/abnormal/seg_uncertainties/*.npy (3, H, W) per image
    
Classes: [0] Muscle, [1] Endometrium, [2] Midline
"""

import os
import sys
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import U-Net from separate project
UNET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "U-Net-Image-Segementation"))

if not os.path.exists(UNET_DIR):
    print(f"ERROR: U-Net directory not found at {UNET_DIR}")
    print("Please ensure the U-Net project is in the expected location.")
    sys.exit(1)

sys.path.insert(0, UNET_DIR)

import importlib.util

# Load U-Net config
_unet_config_spec = importlib.util.spec_from_file_location("unet_config", os.path.join(UNET_DIR, "config.py"))
unet_config = importlib.util.module_from_spec(_unet_config_spec)
_unet_config_spec.loader.exec_module(unet_config)

# Critical: must be set BEFORE loading model so model.py's `import config` gets U-Net config
sys.modules["config"] = unet_config

# Load U-Net model
_unet_model_spec = importlib.util.spec_from_file_location("unet_model", os.path.join(UNET_DIR, "model.py"))
unet_models = importlib.util.module_from_spec(_unet_model_spec)
_unet_model_spec.loader.exec_module(unet_models)

# Restore VAE config after model is loaded
import config as vae_config

sys.modules["config"] = vae_config

TRANSFORM = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((unet_config.IMG_SIZE, unet_config.IMG_SIZE)),
    transforms.ToTensor(),
])


def get_uncertainty_maps(model, img_tensor):
    """
    Run U-Net and return raw uncertainty maps for 3 classes.
    
    Returns:
        uncertainties: (3, H, W) numpy array with values in [0, 0.5]
            Channel 0: Muscle uncertainty
            Channel 1: Endometrium uncertainty
            Channel 2: Midline uncertainty
    """
    model.eval()
    with torch.no_grad():
        out = model(img_tensor.to(unet_config.DEVICE))  # (1, 3, H, W)
        probs = torch.sigmoid(out[0]).cpu().numpy()  # (3, H, W)
        # uncertainties = np.abs(probs - 0.5)  # (3, H, W) - range [0, 0.5]
        uncertainties = 0.5 - np.abs(probs - 0.5)
    return uncertainties


def generate_segmentation_uncertainties():
    """Generate 3-channel uncertainty maps for all images."""
    
    print("="*60)
    print("STEP 1.2: Generate Segmentation Uncertainty Maps")
    print("="*60)
    
    # Load U-Net model
    print(f"\nLoading trained U-Net model...")
    unet_config.setup_reproducibility()
    model = unet_models.new_model()
    ckpt = os.path.join(UNET_DIR, "models", "best_model.pth")
    
    if not os.path.exists(ckpt):
        print(f"ERROR: U-Net checkpoint not found at {ckpt}")
        print(f"Please ensure U-Net model is trained and checkpoint exists.")
        return
    
    model.load_state_dict(torch.load(ckpt, map_location=unet_config.DEVICE))
    model.eval()
    print(f"✓ Loaded U-Net from: {ckpt}")
    print(f"✓ Using device: {unet_config.DEVICE}")
    print(f"✓ Classes: {unet_config.BINARY_CLASS_NAMES}")
    
    # Output directories
    v9_dir = os.path.dirname(__file__)
    parent_dir = os.path.abspath(os.path.join(v9_dir, '..'))
    normal_out = os.path.join(v9_dir, "error_maps", "normal", "seg_uncertainties")
    abnormal_out = os.path.join(v9_dir, "error_maps", "abnormal", "seg_uncertainties")
    
    os.makedirs(normal_out, exist_ok=True)
    os.makedirs(abnormal_out, exist_ok=True)
    
    # Data directories (from parent)
    normal_dir = os.path.join(parent_dir, "png_data", "normal")
    abnormal_dir = os.path.join(parent_dir, "png_data", "abnormal")
    
    # Process normal images
    print(f"\nProcessing normal images...")
    n_normal = process_folder(model, normal_dir, normal_out)
    print(f"✓ Processed {n_normal} normal images")
    
    # Process abnormal images
    print(f"\nProcessing abnormal images...")
    n_abnormal = process_folder(model, abnormal_dir, abnormal_out)
    print(f"✓ Processed {n_abnormal} abnormal images")
    
    print("\n" + "="*60)
    print("STEP 1.2 COMPLETE")
    print("="*60)
    print(f"Normal uncertainty maps saved to: {normal_out}")
    print(f"Abnormal uncertainty maps saved to: {abnormal_out}")
    print(f"Total files generated: {n_normal + n_abnormal}")
    print(f"Shape per file: (3, {unet_config.IMG_SIZE}, {unet_config.IMG_SIZE})")


def process_folder(model, img_dir, output_dir):
    """Process all images in folder."""
    files = sorted([f for f in os.listdir(img_dir) if f.endswith(".png")])
    count = 0
    
    for fname in tqdm(files, desc="Generating uncertainty maps"):
        try:
            img_path = os.path.join(img_dir, fname)
            img_pil = Image.open(img_path)
            img_tensor = TRANSFORM(img_pil).unsqueeze(0)
            
            # Get 3-channel uncertainties
            uncertainties = get_uncertainty_maps(model, img_tensor)  # (3, H, W)
            
            # Save as numpy array
            out_name = fname.replace('.png', '.npy')
            np.save(os.path.join(output_dir, out_name), uncertainties)
            
            count += 1
            
        except Exception as e:
            print(f"\nWarning: Failed to process {fname}: {e}")
            continue
    
    return count


if __name__ == "__main__":
    generate_segmentation_uncertainties()
