import os
import sys
import cv2
import torch
import numpy as np
from PIL import Image
from moviepy.editor import VideoFileClip, ImageSequenceClip
from cv2 import dnn_superres

# Project root (2 levels up from scripts/upscaling/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT_DIR, 'lib'))

from RealESRGAN import RealESRGAN

def get_model_path(model_name, scale):
    """
    Returns the absolute path to the weights file for a given model and scale.
    Assumes standard naming conventions inside the models/ folder.
    """
    models_dir = os.path.join(ROOT_DIR, 'models')
    if model_name.lower() == 'realesrgan':
        return os.path.join(models_dir, f'RealESRGAN_x{scale}.pth')
    else:
        # e.g., EDSR_x2.pb, LapSRN_x4.pb
        # Handle case sensitivity mapping
        name_map = {
            'edsr': 'EDSR',
            'espcn': 'ESPCN',
            'fsrcnn': 'FSRCNN',
            'lapsrn': 'LapSRN'
        }
        prefix = name_map.get(model_name.lower(), model_name)
        return os.path.join(models_dir, f'{prefix}_x{scale}.pb')

def load_realesrgan(scale, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RealESRGAN(device, scale=scale)
    model.load_weights(model_path)
    return model

def load_opencv_dnn(model_name, scale, model_path):
    sr = dnn_superres.DnnSuperResImpl_create()
    sr.readModel(model_path)
    sr.setModel(model_name.lower(), scale)
    sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
    sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
    return sr

def process_image_file(input_path, output_path, model_name, scale):
    """
    Generator that yields progress for image upscaling.
    Yields: {"progress": int, "status": str}
    """
    yield {"progress": 10, "status": "Loading model..."}
    
    model_path = get_model_path(model_name, scale)
    if not os.path.exists(model_path):
        yield {"progress": 0, "status": "Error", "error": f"Model weights not found: {model_path}"}
        return

    yield {"progress": 30, "status": "Model loaded. Reading image..."}
    
    if model_name.lower() == 'realesrgan':
        model = load_realesrgan(scale, model_path)
        pil_image = Image.open(input_path)
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        yield {"progress": 60, "status": "Upscaling with RealESRGAN..."}
        upscaled_image = model.predict(pil_image)
        upscaled_bgr = cv2.cvtColor(np.array(upscaled_image), cv2.COLOR_RGB2BGR)
    else:
        sr = load_opencv_dnn(model_name, scale, model_path)
        image = cv2.imread(input_path)
        if image is None:
            yield {"progress": 0, "status": "Error", "error": f"Could not read image: {input_path}"}
            return
        yield {"progress": 60, "status": f"Upscaling with {model_name}..."}
        upscaled_bgr = sr.upsample(image)
        
    yield {"progress": 90, "status": "Saving image..."}
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, upscaled_bgr)
    
    yield {"progress": 100, "status": "complete", "output": output_path}

def process_video_file(input_path, output_path, model_name, scale):
    """
    Generator that yields progress for video upscaling frame by frame.
    Yields: {"progress": int, "status": str}
    """
    yield {"progress": 5, "status": "Loading model..."}
    
    model_path = get_model_path(model_name, scale)
    if not os.path.exists(model_path):
        yield {"progress": 0, "status": "Error", "error": f"Model weights not found: {model_path}"}
        return

    if model_name.lower() == 'realesrgan':
        model = load_realesrgan(scale, model_path)
        is_realesrgan = True
    else:
        sr = load_opencv_dnn(model_name, scale, model_path)
        is_realesrgan = False
        
    yield {"progress": 15, "status": "Extracting video info..."}
    
    try:
        video_clip = VideoFileClip(input_path)
        audio = video_clip.audio
        total_frames = int(video_clip.duration * video_clip.fps)
        
        frames = []
        for i, frame in enumerate(video_clip.iter_frames()):
            # Calculate progress between 15% and 85%
            current_progress = 15 + int((i / total_frames) * 70)
            if i % max(1, (total_frames // 100)) == 0:  # Update roughly every 1%
                yield {"progress": current_progress, "status": f"Processing frame {i}/{total_frames}..."}
            
            if is_realesrgan:
                pil_frame = Image.fromarray(frame[..., ::-1])
                upscaled_frame = model.predict(pil_frame)
                upscaled_bgr = cv2.cvtColor(np.array(upscaled_frame), cv2.COLOR_RGB2BGR)
            else:
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                upscaled_bgr = sr.upsample(frame_bgr)
            
            frames.append(upscaled_bgr)
            
        yield {"progress": 85, "status": "Reassembling video and audio..."}
        video_clip.close()
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        upscaled_video_clip = ImageSequenceClip(frames, fps=video_clip.fps)
        upscaled_video_clip.write_videofile(
            output_path, 
            audio=audio, 
            codec="libx264", 
            fps=video_clip.fps,
            logger=None # Disable MoviePy stdout logging to keep it clean
        )
        upscaled_video_clip.close()
        
        yield {"progress": 100, "status": "complete", "output": output_path}
        
    except Exception as e:
        yield {"progress": 0, "status": "Error", "error": str(e)}
