import cv2
import os
from skimage.metrics import structural_similarity as ssim

# Project root (2 levels up from scripts/metrics/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Paths to the original and upscaled datasets
original_dataset_path = os.path.join(ROOT_DIR, 'data', 'downscaled_inputs', 'X4')
upscaled_dataset_path = os.path.join(ROOT_DIR, 'results', 'X4', 'EDSR-d4')

# Initialize variables for cumulative SSIM and file count
total_ssim = 0.0
file_count = 0

# Iterate through all files in the original dataset
for filename in os.listdir(original_dataset_path):
    original_image_path = os.path.join(original_dataset_path, filename)
    upscaled_image_path = os.path.join(upscaled_dataset_path, filename)
    
    # Ensure both original and upscaled images exist
    if not os.path.exists(original_image_path) or not os.path.exists(upscaled_image_path):
        print(f"Skipping {filename}: Missing corresponding file.")
        continue
    
    # Load the original and upscaled images
    imageA = cv2.imread(original_image_path)
    imageB = cv2.imread(upscaled_image_path)

    # Resize the upscaled image to match the original image's dimensions
    imageB_resized = cv2.resize(imageB, (imageA.shape[1], imageA.shape[0]))

    # Convert the images to grayscale
    grayA = cv2.cvtColor(imageA, cv2.COLOR_BGR2GRAY)
    grayB = cv2.cvtColor(imageB_resized, cv2.COLOR_BGR2GRAY)

    # Compute SSIM between the two images
    score, _ = ssim(grayA, grayB, full=True)

    # Update total SSIM and file count
    total_ssim += score
    file_count += 1

    print(f"SSIM for {filename}: {score:.4f}")

# Calculate and print average SSIM
if file_count > 0:
    average_ssim = total_ssim / file_count
    print(f"Average SSIM: {average_ssim:.4f}")
else:
    print("No valid image pairs found.")
