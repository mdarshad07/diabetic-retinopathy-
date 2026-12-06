import numpy as np
from PIL import Image

def preprocess_image(image: Image.Image, target_size=(299, 299)):
    image = image.convert("RGB")
    image = image.resize(target_size)
    image = np.array(image) / 255.0
    return image
