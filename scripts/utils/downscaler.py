import os
import cv2
from moviepy.editor import VideoFileClip
import numpy as np

# Project root (2 levels up from scripts/utils/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def downscale_video(input_video_path, output_video_path, scale_factor=2):
    """
    Downscale a video by a given factor.

    Args:
        input_video_path (str): Path to the input video.
        output_video_path (str): Path to save the downscaled video.
        scale_factor (int): Factor to downscale by (default: 2).
    """
    # Open video file
    video_clip = VideoFileClip(input_video_path)
    fps = video_clip.fps
    width, height = video_clip.size

    # Calculate new dimensions
    new_width = int(width / scale_factor)
    new_height = int(height / scale_factor)

    # Create output directory if needed
    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)

    # Create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (new_width, new_height))

    # Process each frame
    for frame in video_clip.iter_frames():
        # Convert to OpenCV format
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        # Resize frame
        frame_resized = cv2.resize(frame_bgr, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        # Write frame to output video
        out.write(frame_resized)

    # Release resources
    video_clip.close()
    out.release()

    print(f"Downscaled video saved to: {output_video_path}")


if __name__ == "__main__":
    input_path = os.path.join(ROOT_DIR, 'data', 'test_videos', 'test.mp4')
    output_path = os.path.join(ROOT_DIR, 'data', 'test_videos', 'downscaled_test.mp4')
    downscale_video(input_path, output_path)
