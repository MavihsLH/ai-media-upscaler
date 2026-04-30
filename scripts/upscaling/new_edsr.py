import os
from super_image import EdsrModel, ImageLoader
from PIL import Image
import torch
import glob
from tqdm import tqdm  # For the progress bar

# Project root (2 levels up from scripts/upscaling/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Define paths
input_root = os.path.join(ROOT_DIR, 'data', 'downscaled_inputs', 'X6')  # Root path to your folder with subfolders and images
output_root = os.path.join(ROOT_DIR, 'results', 'X6', 'EDSR')  # Root path to save the upscaled images
os.makedirs(output_root, exist_ok=True)  # Create output root folder if it doesn't exist

# Load the pre-trained EDSR model
model = EdsrModel.from_pretrained('eugenesiow/edsr-base', scale=2)  # 2x upscaling

# Move the model to GPU (if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Function to upscale all images in the input folder
def upscale_images(input_root, output_root):
    # Walk through all subdirectories and files
    for root, dirs, files in os.walk(input_root):
        for file in tqdm(files, desc=f"Upscaling images in {root}", unit="image"):
            # Construct full file paths
            input_path = os.path.join(root, file)
            relative_path = os.path.relpath(root, input_root)  # Subfolder structure
            output_folder = os.path.join(output_root, relative_path)
            os.makedirs(output_folder, exist_ok=True)  # Ensure output subfolder exists

            # Load the image
            try:
                image = Image.open(input_path).convert('RGB')
            except Exception as e:
                print(f"Skipping {input_path}: {e}")
                continue

            # Prepare the image for the model
            inputs = ImageLoader.load_image(image).to(device)

            # Upscale the image
            preds = model(inputs)

            # Save the upscaled image
            output_path = os.path.join(output_folder, file)
            ImageLoader.save_image(preds, output_path)

# Call the function to upscale images
upscale_images(input_root, output_root)
