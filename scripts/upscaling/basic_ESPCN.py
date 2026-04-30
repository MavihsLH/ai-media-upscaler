import cv2
import os
from tqdm import tqdm
from cv2 import dnn_superres

# Project root (2 levels up from scripts/upscaling/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Initialize the SR model
sr = dnn_superres.DnnSuperResImpl_create()

# Load the model
model_name = 'ESPCN'
scale_factor = 3
model_path = os.path.join(ROOT_DIR, 'models', 'ESPCN_x3.pb')
sr.readModel(model_path)
sr.setModel(model_name.lower(), scale_factor)

# Set CUDA backend for acceleration (fallbacks to CPU if not supported)
sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

# Input and output directories
input_dir = os.path.join(ROOT_DIR, 'data', 'downscaled_inputs', 'X3')
output_dir = os.path.join(ROOT_DIR, 'results', 'X3', f'{model_name}-difficult')

# Create the output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Iterate through all files in the input directory
image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

# Process each image with a progress bar
print(f"Upscaling images in '{input_dir}' using {model_name}...")
for image_file in tqdm(image_files, desc="Processing Images"):
    # Read the image
    input_path = os.path.join(input_dir, image_file)
    image = cv2.imread(input_path)

    # Check if the image was read successfully
    if image is None:
        print(f"Warning: Could not read {input_path}. Skipping.")
        continue

    # Upscale the image
    upscaled = sr.upsample(image)

    # Save the upscaled image to the output directory
    output_path = os.path.join(output_dir, image_file)
    cv2.imwrite(output_path, upscaled)

print(f"Upscaling complete. Upscaled images saved to '{output_dir}'.")
