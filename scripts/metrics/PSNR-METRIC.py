import cv2
import os
import numpy as np
import math

# Project root (2 levels up from scripts/metrics/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Function to calculate PSNR between two images
def calculate_psnr(img1, img2):
    # Ensure images are in the same shape
    assert img1.shape == img2.shape, "Images must have the same dimensions"
    
    # Calculate Mean Squared Error (MSE)
    mse = np.mean((img1 - img2) ** 2)
    
    # If MSE is 0, it means images are identical
    if mse == 0:
        return 100
    
    # Calculate PSNR
    max_pixel = 255.0
    psnr = 20 * math.log10(max_pixel / math.sqrt(mse))
    return psnr

# Directories for original (X3) and upscaled images (X3-Modelname-Difficult)
original_dir = os.path.join(ROOT_DIR, 'data', 'downscaled_inputs', 'X4')
upscaled_dir = os.path.join(ROOT_DIR, 'results', 'X4', 'EDSR-d4')

# Get a list of image filenames from the directories
original_files = os.listdir(original_dir)
upscaled_files = os.listdir(upscaled_dir)

# Ensure both directories have the same number of files (or handle mismatches)
assert len(original_files) == len(upscaled_files), "The number of images in both directories must match!"

# Initialize variables for calculating the average PSNR
total_psnr = 0
count = 0

# Iterate over the images in both directories
for original_file, upscaled_file in zip(original_files, upscaled_files):
    original_path = os.path.join(original_dir, original_file)
    upscaled_path = os.path.join(upscaled_dir, upscaled_file)

    # Read the images
    img0 = cv2.imread(original_path)
    img1 = cv2.imread(upscaled_path)

    # Resize images to the same size (to ensure no size mismatch)
    img0 = cv2.resize(img0, (256, 256))
    img1 = cv2.resize(img1, (256, 256))

    # Convert images to RGB (if they are in BGR format)
    img0 = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
    img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)

    # Calculate PSNR between the images
    psnr = calculate_psnr(img0, img1)

    # Add the PSNR to the total PSNR
    total_psnr += psnr
    count += 1

# Calculate the average PSNR
average_psnr = total_psnr / count
print(f"Average PSNR: {average_psnr} dB")
