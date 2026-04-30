import os
import sys
import cv2
import torch
from PIL import Image
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, TimeoutError

# Project root (2 levels up from scripts/upscaling/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT_DIR, 'lib'))

from RealESRGAN import RealESRGAN


def upscale_image(input_path, model, scale=2, timeout=10):
    """
    Upscale a single image using Real-ESRGAN with a timeout.

    Args:
        input_path (str): Path to the input image.
        model (RealESRGAN): Pre-loaded Real-ESRGAN model.
        scale (int): Scaling factor for the upscaling.
        timeout (int): Timeout duration in seconds.

    Returns:
        np.array: Upscaled image in BGR format (OpenCV) or None if timeout occurs.
    """
    def process():
        pil_image = Image.open(input_path)
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        # Perform upscaling on the image
        upscaled_image = model.predict(pil_image)
        return cv2.cvtColor(np.array(upscaled_image), cv2.COLOR_RGB2BGR)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(process)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            print(f"Upscaling timed out for {input_path}. Skipping...")
            return None
        except Exception as e:
            print(f"Failed to upscale {input_path}: {e}")
            return None


def process_folder(input_folder, output_folder, model_path, scale=2):
    """
    Process all images in the input folder and upscale them to the output folder.
    Includes per-image timeout handling for robustness on large batches.

    Args:
        input_folder (str): Path to the input folder.
        output_folder (str): Path to save upscaled images.
        model_path (str): Path to the Real-ESRGAN model weights.
        scale (int): Upscaling factor (2, 4, or 8).
    """
    # Use CUDA if available, else fallback to CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RealESRGAN(device, scale=scale)
    model.load_weights(model_path)
    
    # Prepare the output folder
    os.makedirs(output_folder, exist_ok=True)

    # Collect all image paths in the folder
    image_paths = []
    for root, _, files in os.walk(input_folder):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                image_paths.append(os.path.join(root, file))

    # Process images one by one
    for i in tqdm(range(len(image_paths)), desc="Processing Images"):
        input_file_path = image_paths[i]
        relative_path = os.path.relpath(input_file_path, input_folder)
        output_file_path = os.path.join(output_folder, relative_path)

        # Upscale the image
        try:
            upscaled = upscale_image(input_file_path, model)
            if upscaled is not None:  # Only save if upscaling succeeded
                os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
                cv2.imwrite(output_file_path, upscaled)
        except Exception as e:
            print(f"Error processing {input_file_path}: {e}")


# Define paths
input_folder = os.path.join(ROOT_DIR, 'data', 'downscaled_inputs', 'X3')
output_folder = os.path.join(ROOT_DIR, 'results', 'X3', 'Real-ESRGAN-difficult')
model_weights = os.path.join(ROOT_DIR, 'models', 'RealESRGAN_x2.pth')

# Process the folder
process_folder(input_folder, output_folder, model_weights, scale=2)
