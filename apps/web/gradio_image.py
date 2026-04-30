import os
import sys
import cv2
import torch
import gradio as gr
from PIL import Image
import numpy as np

# Project root (2 levels up from apps/web/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT_DIR, 'lib'))

from RealESRGAN import RealESRGAN


def psnr(frame1, frame2):
    frame1_resized = cv2.resize(frame1, dsize=(frame2.shape[1], frame2.shape[0]))
    mse = np.mean((frame1_resized - frame2) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr_value = 10 * np.log10(max_pixel**2 / mse)
    return psnr_value


def upscale_image_gradio(input_image, model_path=None):
    if model_path is None:
        model_path = os.path.join(ROOT_DIR, 'models', 'RealESRGAN_x2.pth')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_scale = 2

    # Load the model
    model = RealESRGAN(device, scale=model_scale)
    model.load_weights(model_path)

    # Convert input image to PIL format
    pil_image = Image.fromarray(input_image)

    # Check if the image is not in RGB format and convert it
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # Upscale the image
    upscaled_image = model.predict(pil_image)
    upscaled_image_np = np.array(upscaled_image)

    # Save the upscaled image to a temporary path
    output_path = os.path.join(ROOT_DIR, 'results', 'upscaled_image.png')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, cv2.cvtColor(upscaled_image_np, cv2.COLOR_RGB2BGR))

    return upscaled_image_np, output_path


def process_image(uploaded_image):
    # Convert Gradio input (numpy array) to proper format
    upscaled_image_np, output_image_path = upscale_image_gradio(uploaded_image)

    # Calculate PSNR between the original and upscaled images
    psnr_value = psnr(uploaded_image, upscaled_image_np)

    # Return the upscaled image path and PSNR value
    return output_image_path, f"PSNR: {psnr_value:.2f} dB"


# Gradio Interface
gr.Interface(
    fn=process_image,
    inputs=gr.Image(type="numpy", label="Upload Image"),
    outputs=[
        gr.File(label="Download Upscaled Image"),
        gr.Textbox(label="PSNR (Peak Signal-to-Noise Ratio)"),
    ],
    title="Image Upscaler with PSNR",
    description="Upload an image to upscale it using Real-ESRGAN and download the upscaled result. Also calculates the PSNR value.",
).launch()
