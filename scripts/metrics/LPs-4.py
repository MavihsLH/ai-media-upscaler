import lpips
import torch
import cv2
import os
import numpy as np
import matplotlib.pyplot as plt

# Project root (2 levels up from scripts/metrics/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

use_gpu = True  # Whether to use GPU
spatial = False  # Whether to return spatial distance maps

# Initialize LPIPS model (choose 'alex', 'vgg', or 'squeeze')
loss_fn_alex = lpips.LPIPS(net='alex', spatial=spatial)

# Move model to GPU if specified
if use_gpu:
    loss_fn_alex.cuda()

# Directories for original and upscaled images
original_root_dir = os.path.join(ROOT_DIR, 'data', 'downscaled')
upscaled_root_dir = os.path.join(ROOT_DIR, 'data', 'downscaled_edsr_upscaled')

# Initialize variables for calculating the average LPIPS score
total_loss = 0
count = 0

# Open a text file to store LPIPS scores
with open(os.path.join(ROOT_DIR, 'metrics_output', 'lpips_scores.txt'), 'w') as file:
    file.write("Folder Name, Image Name, LPIPS Score\n")  # Write header
    
    # Iterate over the subdirectories in the original folder
    for subdir in os.listdir(original_root_dir):
        original_subfolder = os.path.join(original_root_dir, subdir)
        upscaled_subfolder = os.path.join(upscaled_root_dir, subdir)

        # Skip if not a directory
        if not os.path.isdir(original_subfolder):
            continue

        # Check if corresponding upscaled subfolder exists
        if not os.path.isdir(upscaled_subfolder):
            print(f"Warning: No corresponding upscaled folder for {subdir}. Skipping.")
            continue

        # Get a list of image filenames from the subdirectories
        original_files = os.listdir(original_subfolder)
        upscaled_files = os.listdir(upscaled_subfolder)

        # Ensure both subdirectories have the same number of files (or handle mismatches)
        assert len(original_files) == len(upscaled_files), f"The number of images in both subfolders of {subdir} must match!"

        # Iterate over the images in both subfolders
        for original_file, upscaled_file in zip(original_files, upscaled_files):
            original_path = os.path.join(original_subfolder, original_file)
            upscaled_path = os.path.join(upscaled_subfolder, upscaled_file)

            # Read the images
            img0 = cv2.imread(original_path)
            img1 = cv2.imread(upscaled_path)

            # Resize images to the same size (for example, to 256x256)
            img0 = cv2.resize(img0, (256, 256))
            img1 = cv2.resize(img1, (256, 256))

            # Convert images to RGB and normalize to [-1, 1] range
            img0 = img0[..., ::-1]  # BGR to RGB
            img1 = img1[..., ::-1]  # BGR to RGB

            # Make a copy of the arrays to avoid negative strides
            img0 = np.copy(img0)
            img1 = np.copy(img1)

            # Convert to torch tensors and normalize
            img0 = torch.from_numpy(np.moveaxis(img0, -1, 0)).float() / 255. * 2 - 1  # Normalize
            img1 = torch.from_numpy(np.moveaxis(img1, -1, 0)).float() / 255. * 2 - 1  # Normalize

            # Add batch dimension
            img0 = img0.unsqueeze(0)
            img1 = img1.unsqueeze(0)

            # Move tensors to GPU if specified
            if use_gpu:
                img0 = img0.cuda()
                img1 = img1.cuda()

            # Calculate LPIPS loss between the images
            dist = loss_fn_alex.forward(img0, img1)

            # If spatial is enabled, we take the mean of the distance map
            if spatial:
                dist_map = dist.squeeze().cpu().detach().numpy()  # Convert to numpy for visualization
                dist = dist.mean()  # Calculate the mean distance

                # Visualize the spatial distance map
                plt.imshow(dist_map, cmap='viridis')
                plt.colorbar()  # Show colorbar to indicate scale
                plt.title(f"Spatial Distance Map for {original_file}")
                plt.show()

            # Write the LPIPS score to the file
            file.write(f"{subdir}, {original_file}, {dist.item()}\n")

            # Add the loss to the total loss
            total_loss += dist.item()
            count += 1

# Calculate the average LPIPS loss
average_loss = total_loss / count if count > 0 else 0
print(f"Average LPIPS loss: {average_loss}")
