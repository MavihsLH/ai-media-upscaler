import os
import sys
import cv2
import torch
from moviepy.editor import VideoFileClip, ImageSequenceClip
from tqdm import tqdm
from PIL import Image
import numpy as np
import streamlit as st
import tempfile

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
    psnr = 10 * np.log10(max_pixel**2 / mse)
    return psnr


def upscale_video(input_video_path, model_path, output_video_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_scale = 2
    model = RealESRGAN(device, scale=model_scale)
    model.load_weights(model_path)

    video_clip = VideoFileClip(input_video_path)
    audio = video_clip.audio

    output_dir = os.path.dirname(output_video_path)
    os.makedirs(output_dir, exist_ok=True)

    frames = []
    total_psnr = 0
    progress = tqdm(total=int(video_clip.duration * video_clip.fps), desc="Upscaling Frames")
    for frame_idx, frame in enumerate(video_clip.iter_frames()):
        pil_frame = Image.fromarray(frame[..., ::-1])

        upscaled_frame = model.predict(pil_frame)
        upscaled_frame = cv2.cvtColor(np.array(upscaled_frame), cv2.COLOR_RGB2BGR)

        if frame_idx > 0:
            current_psnr = psnr(frame, upscaled_frame)
            total_psnr += current_psnr

        frames.append(upscaled_frame)
        progress.update(1)
    progress.close()

    average_psnr = total_psnr / (len(frames) - 1) if len(frames) > 1 else 0
    video_clip.close()

    upscaled_video_clip = ImageSequenceClip(frames, fps=video_clip.fps)
    upscaled_video_clip.write_videofile(output_video_path, audio=audio, codec="libx264", fps=video_clip.fps)
    upscaled_video_clip.close()

    return average_psnr, output_video_path


# Streamlit interface
def main():
    st.title("Video Upscaling with Real-ESRGAN")
    
    st.markdown("""
    Upload a video file to upscale it using Real-ESRGAN. After processing, you will be able to download the upscaled video.
    """)

    uploaded_file = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov", "mkv"])
    if uploaded_file is not None:
        # Create temporary file for the uploaded video
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(uploaded_file.read())
            temp_video_path = tmp.name
        
        model_path = os.path.join(ROOT_DIR, 'models', 'RealESRGAN_x2.pth')
        output_video_path = os.path.splitext(temp_video_path)[0] + "_upscaled.mp4"

        st.write("Upscaling video...")

        # Call the upscaling function and show the progress bar
        with st.spinner("Processing..."):
            average_psnr, upscaled_video_path = upscale_video(temp_video_path, model_path, output_video_path)

        st.success(f"Upscaling complete! PSNR: {average_psnr:.2f} dB")

        # Provide the upscaled video for download
        with open(upscaled_video_path, "rb") as file:
            video_bytes = file.read()
            st.download_button(
                label="Download Upscaled Video",
                data=video_bytes,
                file_name="upscaled_video.mp4",
                mime="video/mp4"
            )

        # Display the upscaled video
        st.video(upscaled_video_path)

if __name__ == "__main__":
    main()
