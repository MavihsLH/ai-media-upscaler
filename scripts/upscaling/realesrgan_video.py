import os
import sys
import cv2
import torch
from moviepy.editor import VideoFileClip, ImageSequenceClip
from tqdm import tqdm
from PIL import Image
import numpy as np

# Project root (2 levels up from scripts/upscaling/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT_DIR, 'lib'))

from RealESRGAN import RealESRGAN


def psnr(frame1, frame2):
    """Calculate PSNR between two frames."""
    frame1_resized = cv2.resize(frame1, dsize=(frame2.shape[1], frame2.shape[0]))
    mse = np.mean((frame1_resized - frame2) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr_value = 10 * np.log10(max_pixel**2 / mse)
    return psnr_value


def upscale_video(input_video_path, output_video_path, model_path, scale=2):
    """
    Upscale a video using Real-ESRGAN frame by frame.

    Args:
        input_video_path (str): Path to the input video.
        output_video_path (str): Path to save the upscaled video.
        model_path (str): Path to the Real-ESRGAN model weights.
        scale (int): Upscaling factor (2, 4, or 8).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RealESRGAN(device, scale=scale)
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
    upscaled_video_clip.write_videofile(
        output_video_path, audio=audio, codec="libx264", fps=video_clip.fps
    )
    upscaled_video_clip.close()

    print(f"Upscaled video saved to: {output_video_path}")
    print(f"Average PSNR of the upscaled video: {average_psnr:.2f}")


if __name__ == "__main__":
    input_video = os.path.join(ROOT_DIR, 'data', 'test_videos', 'test.mp4')
    output_video = os.path.join(ROOT_DIR, 'results', 'upscaled_video.mp4')
    weights = os.path.join(ROOT_DIR, 'models', 'RealESRGAN_x2.pth')
    upscale_video(input_video, output_video, weights, scale=2)
