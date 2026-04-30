import os
from brisque import BRISQUE
from PIL import Image
import numpy as np

# Project root (2 levels up from scripts/metrics/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

def load_image(image_path):
    """Load an image and convert it to RGB format."""
    img = Image.open(image_path)
    img = img.convert("RGB")  # Ensure it's in RGB format
    return np.asarray(img)

def calculate_brisque_for_folder(folder_path):
    """Calculate the average BRISQUE score for all images in a given folder."""
    brisque_obj = BRISQUE(url=False)
    scores = []

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):  # Add other formats if needed
            img_path = os.path.join(folder_path, filename)
            img = load_image(img_path)  # Load and convert to RGB
            
            # Check if the image has three channels (RGB)
            if img.ndim == 3 and img.shape[2] == 3:
                score = brisque_obj.score(img)
                scores.append(score)
            else:
                print(f"Skipping {filename}: not an RGB image.")

    average_score = sum(scores) / len(scores) if scores else None
    return average_score

# Define folder paths
folder_original = os.path.join(ROOT_DIR, 'data', 'downscaled_inputs', 'X3')           # Path to the original images folder
folder_upscaled = os.path.join(ROOT_DIR, 'results', 'X3', 'LAPSRN-difficult')   # Path to the upscaled images folder

# Calculate BRISQUE scores
average_brisque_original = calculate_brisque_for_folder(folder_original)
average_brisque_upscaled = calculate_brisque_for_folder(folder_upscaled)

# Print results
print("Average BRISQUE score for original images:", average_brisque_original)
print("Average BRISQUE score for upscaled images:", average_brisque_upscaled)
