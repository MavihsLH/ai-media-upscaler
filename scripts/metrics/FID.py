import os
import numpy as np
from keras.preprocessing import image

# Project root (2 levels up from scripts/metrics/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

def load_images_from_folder(folder):
    img_list = []
    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        if os.path.isfile(img_path):
            img = image.load_img(img_path, target_size=(299, 299))  # Resize to Inception V3 input size
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array /= 255.0  # Normalize to [0, 1]
            img_list.append(img_array)
    return np.vstack(img_list)  # Stack all images into a single array

# Load images
real_images = load_images_from_folder(os.path.join(ROOT_DIR, 'data', 'downscaled_inputs', 'X4'))
generated_images = load_images_from_folder(os.path.join(ROOT_DIR, 'results', 'X4', 'EDSR-d4'))

from keras.applications.inception_v3 import InceptionV3

def get_features(images):
    model = InceptionV3(weights='imagenet', include_top=False, pooling='avg')
    features = model.predict(images)
    return features

# Extract features
real_features = get_features(real_images)
generated_features = get_features(generated_images)

def calculate_statistics(features):
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma

# Calculate statistics
mu_real, sigma_real = calculate_statistics(real_features)
mu_generated, sigma_generated = calculate_statistics(generated_features)

from scipy.linalg import sqrtm

def calculate_fid(mu1, sigma1, mu2, sigma2):
    ssdiff = np.sum((mu1 - mu2) ** 2)
    covmean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid

# Calculate FID score
fid_score = calculate_fid(mu_real, sigma_real, mu_generated, sigma_generated)
print(f'FID Score: {fid_score}')
