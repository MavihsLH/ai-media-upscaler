import torch, os, sys, cv2, shutil
from tqdm import tqdm
from PIL import Image
from moviepy.editor import VideoFileClip, ImageSequenceClip

# Add lib/ to path for RealESRGAN import
APP_DIR = os.path.abspath(os.path.dirname(__file__))
ROOT_DIR = os.path.abspath(os.path.join(APP_DIR, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT_DIR, 'lib'))

from RealESRGAN import RealESRGAN


def extract_audio(video, filename):
    try:
        video_clip = VideoFileClip(video)
        audio = video_clip.audio

        print("Writing audio...")
        audio.write_audiofile(
            os.path.join(APP_DIR, "..", "temp", filename, "audio.mp3"), verbose=False, logger=None
        )
        print("Audio Written")
        video_clip.close()
        audio.close()
        return True
    except Exception as e:
        raise e


def extract_image(video, filename):
    cap = cv2.VideoCapture(video)

    frames_count, fps, width, height = (
        cap.get(cv2.CAP_PROP_FRAME_COUNT),
        cap.get(cv2.CAP_PROP_FPS),
        cap.get(cv2.CAP_PROP_FRAME_WIDTH),
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
    )

    temp_dir = os.path.join(APP_DIR, "..", "temp", filename)
    progress = tqdm(total=frames_count, desc="Extracting Frames")
    if not os.path.exists(temp_dir):
        os.mkdir(temp_dir)

    success, image = cap.read()
    count = 0
    while success:
        progress.update(1)
        cv2.imwrite(os.path.join(temp_dir, f"{count}.png"), image)
        success, image = cap.read()
        count += 1

    progress.close()

    return True, (frames_count, fps, width, height)


def upscale(video, filename, model):
    print(f"Processing {filename}!")

    ei_success, info = extract_image(video, filename)
    ea_success = extract_audio(video, filename)

    print(info[0], info[1], info[2], info[3])

    temp_dir = os.path.join(APP_DIR, "..", "temp", filename)
    frames_count = len(
        [f for f in os.listdir(temp_dir) if f.endswith(".png")]
    )

    results_dir = os.path.join(temp_dir, "results")
    if not os.path.exists(results_dir):
        os.mkdir(results_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Device: {"cuda" if torch.cuda.is_available() else "cpu"}')

    model_scale = int(model.replace("x", ""))

    esrgan = RealESRGAN(device, scale=model_scale)
    weights_path = os.path.join(ROOT_DIR, "models", f"RealESRGAN_x{model_scale}.pth")
    esrgan.load_weights(weights_path, download=True)

    progress = tqdm(total=frames_count, desc="Upscaling Frames")

    for frame in os.listdir(temp_dir):
        if frame.endswith(".png"):
            image = Image.open(os.path.join(temp_dir, frame)).convert("RGB")
            scaled_image = esrgan.predict(image)
            scaled_image.save(os.path.join(results_dir, frame))
            image.close()
            scaled_image.close()

            progress.update(1)

    progress.close()

    print(f"Concatenating Video...")

    clips = []
    fps = info[1]

    for clip in os.listdir(results_dir):
        if clip.endswith(".png"):
            clip = os.path.join(results_dir, clip)
            clips.append(clip)

    clips.sort(key=lambda f: int("".join(filter(str.isdigit, f))))
    clip = ImageSequenceClip(clips, fps=fps)

    output_dir = os.path.join(APP_DIR, "..", "output")
    os.makedirs(output_dir, exist_ok=True)
    clip.write_videofile(
        os.path.join(output_dir, f"{filename}.mp4"),
        fps=fps,
        audio=os.path.join(temp_dir, "audio.mp3")
    )
    clip.close()
    shutil.rmtree(temp_dir)

    print(f"Finished {filename}!")

    return
