import os
import sys
import cv2
import torch
import gradio as gr
from moviepy.editor import VideoFileClip, ImageSequenceClip
from PIL import Image
import numpy as np

# Project root (2 levels up from apps/web/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT_DIR, 'lib'))

from RealESRGAN import RealESRGAN


# PSNR Calculation
def psnr(frame1, frame2):
    frame1_resized = cv2.resize(frame1, dsize=(frame2.shape[1], frame2.shape[0]))
    mse = np.mean((frame1_resized - frame2) ** 2)
    if mse == 0:  
        return float('inf')
    max_pixel = 255.0
    psnr = 10 * np.log10(max_pixel**2 / mse)
    return psnr

# Video Upscaling Function
def upscale_video(input_video, model_file):
    try:
        # Use the uploaded file paths directly
        input_video_path = input_video.name
        model_path = model_file.name

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_scale = 2  
        model = RealESRGAN(device, scale=model_scale)
        model.load_weights(model_path)

        video_clip = VideoFileClip(input_video_path)
        audio = video_clip.audio

        output_dir = os.path.join(ROOT_DIR, "results")
        os.makedirs(output_dir, exist_ok=True)
        output_video_path = os.path.join(output_dir, "output_video.mp4")

        frames = []
        total_psnr = 0
        total_frames = int(video_clip.duration * video_clip.fps)

        for frame_idx, frame in enumerate(video_clip.iter_frames()):
            pil_frame = Image.fromarray(frame[..., ::-1])  # Convert to PIL format
            upscaled_frame = model.predict(pil_frame)  # Upscale using model
            upscaled_frame = cv2.cvtColor(np.array(upscaled_frame), cv2.COLOR_RGB2BGR)

            if frame_idx > 0:
                current_psnr = psnr(frame, upscaled_frame)
                total_psnr += current_psnr

            frames.append(upscaled_frame)

        average_psnr = total_psnr / (len(frames) - 1) if len(frames) > 1 else 0
        video_clip.close()

        upscaled_video_clip = ImageSequenceClip(frames, fps=video_clip.fps)
        upscaled_video_clip.write_videofile(output_video_path, audio=audio, codec="libx264", fps=video_clip.fps)
        upscaled_video_clip.close()

        return output_video_path, f"Average PSNR of the upscaled video: {average_psnr:.2f}"

    except Exception as e:
        return None, str(e)

# Define Gradio interface
iface = gr.Interface(
    fn=upscale_video,
    inputs=[
        gr.File(label="Upload Video"),
        gr.File(label="Upload Real-ESRGAN Model (.pth file)")
    ],
    outputs=[
        gr.Video(label="Upscaled Video"),
        gr.Textbox(label="Average PSNR")
    ],
    title="Video Upscaler",
    description="Upscale your videos using the Real-ESRGAN model for improved quality!"
)

# Launch the Gradio interface
if __name__ == "__main__":
    iface.launch(share=True)
