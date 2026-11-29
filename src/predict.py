
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "emnist_cnn.keras"

# EMNIST Balanced: 47 character classes
CLASS_MAPPING = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
    "a", "b", "d", "e", "f", "g", "h", "n", "q", "r", "t"
]


def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(image):
    image = ImageOps.grayscale(image)

    pixels = np.array(image)

    if pixels.mean() > 127:
        pixels = 255 - pixels

    pixels[pixels < 40] = 0

    image = Image.fromarray(pixels)
    bbox = image.getbbox()

    if bbox is None:
        raise ValueError("No handwritten character detected.")

    image = image.crop(bbox)
    image.thumbnail((20, 20))

    canvas = Image.new("L", (28, 28), 0)

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    array = np.array(canvas, dtype=np.float32) / 255.0

    return array.reshape(1, 28, 28, 1)


def predict_character(model, image, class_names=None):
    processed = preprocess_image(image)

    probabilities = model.predict(processed, verbose=0)[0]

    top_indices = np.argsort(probabilities)[::-1][:5]

    predictions = []

    for index in top_indices:
        predictions.append({
            "character": CLASS_MAPPING[int(index)],
            "class_id": int(index),
            "confidence": float(probabilities[index]) * 100
        })

    return predictions
