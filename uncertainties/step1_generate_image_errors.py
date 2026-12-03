"""
Step 1.1: Generate Image Reconstruction Error Maps
Generate pixel-wise reconstruction error from trained V7 VAE model.

Input:
    - Trained V7 model: ../checkpoints/V7/best_model.pth
    - Images: ../png_data/normal/*.png and ../png_data/abnormal/*.png

Output:
    - error_maps/normal/image_errors/*.npy (H, W) per image
    - error_maps/abnormal/image_errors/*.npy (H, W) per image
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

# Add parent directory to path to import project modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import config
from model import CVAE
from dataset import ImageDataset


def generate_image_error_maps():
    """Generate reconstruction error maps for all images."""
    
    print("="*60)
    print("STEP 1.1: Generate Image Reconstruction Error Maps")
    print("="*60)
    
    # Load trained V7 model
    print(f"\nLoading trained V7 model...")
    model = CVAE(config.LATENT_DIM).to(config.DEVICE)
    # Path relative to parent directory (CVAE root)
    parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    checkpoint_path = os.path.join(parent_dir, "checkpoints", config.VERSION, "best_model.pth")
    
    if not os.path.exists(checkpoint_path):
        print(f"ERROR: Model checkpoint not found at {checkpoint_path}")
        print(f"Please ensure V7 model is trained and checkpoint exists.")
        return
    
    model.load_state_dict(torch.load(checkpoint_path, map_location=config.DEVICE))
    model.eval()
    print(f"✓ Loaded model from: {checkpoint_path}")
    print(f"✓ Using device: {config.DEVICE}")
    
    # Output directories
    v9_dir = os.path.dirname(__file__)
    normal_out = os.path.join(v9_dir, "error_maps", "normal", "image_errors")
    abnormal_out = os.path.join(v9_dir, "error_maps", "abnormal", "image_errors")
    
    os.makedirs(normal_out, exist_ok=True)
    os.makedirs(abnormal_out, exist_ok=True)
    
    # Get data directories (relative to parent directory)
    parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    normal_dir = os.path.join(parent_dir, "png_data", "normal")
    abnormal_dir = os.path.join(parent_dir, "png_data", "abnormal")
    
    # Process normal images
    print(f"\nProcessing normal images...")
    normal_dataset = ImageDataset(normal_dir, augment=False)
    n_normal = process_dataset(model, normal_dataset, normal_out)
    print(f"✓ Processed {n_normal} normal images")
    
    # Process abnormal images
    print(f"\nProcessing abnormal images...")
    abnormal_dataset = ImageDataset(abnormal_dir, augment=False)
    n_abnormal = process_dataset(model, abnormal_dataset, abnormal_out)
    print(f"✓ Processed {n_abnormal} abnormal images")
    
    print("\n" + "="*60)
    print("STEP 1.1 COMPLETE")
    print("="*60)
    print(f"Normal error maps saved to: {normal_out}")
    print(f"Abnormal error maps saved to: {abnormal_out}")
    print(f"Total files generated: {n_normal + n_abnormal}")


def process_dataset(model, dataset, output_dir):
    """Process all images in dataset and save error maps."""
    count = 0
    
    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc="Generating error maps"):
            try:
                # Get image
                img = dataset[idx].unsqueeze(0).to(config.DEVICE)  # (1, 1, H, W)
                
                # Get reconstruction
                recon, _, _ = model(img)
                
                # Calculate pixel-wise absolute error
                error_map = torch.abs(img - recon).cpu().squeeze().numpy()  # (H, W)
                
                # Save as numpy array
                filename = os.path.basename(dataset.paths[idx]).replace('.png', '.npy')
                output_path = os.path.join(output_dir, filename)
                np.save(output_path, error_map)
                
                count += 1
                
            except Exception as e:
                print(f"\nWarning: Failed to process {dataset.paths[idx]}: {e}")
                continue
    
    return count


if __name__ == "__main__":
    config.setup_reproducibility()
    generate_image_error_maps()
