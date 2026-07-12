from pathlib import Path
import json

import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
IMAGE_SIZE = (224, 224)

# The leaf detector was trained so that a score close to 1 represents a non-leaf image.
NON_LEAF_THRESHOLD = 0.95

disease_model = tf.keras.models.load_model(
    MODEL_DIR / "plant_disease_classifier.keras"
)
leaf_model = tf.keras.models.load_model(
    MODEL_DIR / "leaf_detector.keras"
)

with (MODEL_DIR / "class_names.json").open("r", encoding="utf-8") as file:
    class_names = json.load(file)


def format_class_name(class_name: str) -> str:
    """Convert dataset folder labels into readable prediction names."""
    return (
        class_name
        .replace("___", " — ")
        .replace("_", " ")
        .replace("  ", " ")
        .strip()
    )


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Convert an uploaded image into the model input format."""
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)
    image_array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(image_array, axis=0)


def predict(image: Image.Image):
    """Reject non-leaf images, then return the top disease predictions."""
    if image is None:
        return {"Please upload an image.": 1.0}

    image_batch = preprocess_image(image)

    non_leaf_score = float(leaf_model.predict(image_batch, verbose=0)[0][0])
    if non_leaf_score > NON_LEAF_THRESHOLD:
        return {"Not a plant-leaf image": 1.0}

    disease_probabilities = disease_model.predict(image_batch, verbose=0)[0]

    return {
        format_class_name(class_names[index]): float(disease_probabilities[index])
        for index in range(len(class_names))
    }


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a plant-leaf image"),
    outputs=gr.Label(num_top_classes=3, label="Top predictions"),
    title="Plant Disease Detection",
    description=(
        "Upload a clear plant-leaf image. The application first checks whether "
        "the image contains a leaf, then predicts the most likely plant condition."
    ),
)


if __name__ == "__main__":
    demo.launch()
