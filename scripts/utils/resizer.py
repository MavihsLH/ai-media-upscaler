import os
from PIL import Image
from tqdm import tqdm
from pytorch_fid import fid_score

# Project root (2 levels up from scripts/utils/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

def resize_images_and_check_fid(folder, output_folder, size=(256, 256)):
    os.makedirs(output_folder, exist_ok=True)
    
    # To track how many images are being resized and saved
    saved_images = 0
    
    for filename in tqdm(os.listdir(folder)):
        if filename.endswith((".png", ".jpg", ".jpeg")):
            img_path = os.path.join(folder, filename)
            try:
                with Image.open(img_path) as img:
                    img = img.convert("RGB")  # Ensure the image is RGB
                    resized_img = img.resize(size, Image.Resampling.LANCZOS)  # Use Resampling.LANCZOS to avoid deprecation warning
                    resized_img.save(os.path.join(output_folder, filename))  # Save the resized image
                    saved_images += 1  # Track the number of saved images
                    
            except Exception as e:
                print(f"Skipping problematic image {filename}: {e}")

    # Check if any images were saved
    if saved_images == 0:
        print("No images were saved. Check the source folder for valid images.")
        return

    # Now calculate FID for the valid images
    valid_image_paths = [os.path.join(output_folder, f) for f in os.listdir(output_folder) if f.endswith((".png", ".jpg", ".jpeg"))]
    
    # Debug: Print how many valid images were found
    print(f"Valid images found for FID calculation: {len(valid_image_paths)}")
    
    if len(valid_image_paths) > 1:
        try:
            print(f"Calculating FID for {len(valid_image_paths)} images...")
            # Corrected FID calculation with 'dims' argument
            fid_value = fid_score.calculate_fid_given_paths(valid_image_paths, batch_size=32, device="cuda", dims=2048)
            print(f"FID score: {fid_value}")
        except Exception as e:
            print(f"Error during FID calculation: {e}")
    else:
        print("Not enough valid images to calculate FID.")

# Example usage
resize_images_and_check_fid(
    os.path.join(ROOT_DIR, 'data', 'downscaled_inputs', 'X3'),
    os.path.join(ROOT_DIR, 'results', 'X3', 'resized')
)
resize_images_and_check_fid(
    os.path.join(ROOT_DIR, 'results', 'X3', 'EDSR-difficult'),
    os.path.join(ROOT_DIR, 'results', 'X3', 'EDSR-difficult_resized')
)
