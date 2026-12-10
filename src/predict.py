"""Predict the disease for a single leaf image.

    python -m src.predict path/to/leaf.jpg --model models/mobilenet.keras
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data import pretty_label


def prepare_image(image: Image.Image, img_size: int = 224) -> np.ndarray:
    """PIL image -> float32 batch of shape (1, img_size, img_size, 3) in [0, 255]."""
    image = image.convert("RGB").resize((img_size, img_size))
    return np.asarray(image, dtype=np.float32)[None, ...]


def top_k(probabilities: np.ndarray, class_names: list[str], k: int = 3) -> list[tuple[str, float]]:
    order = np.argsort(probabilities)[::-1][:k]
    return [(pretty_label(class_names[i]), float(probabilities[i])) for i in order]


def predict(model, image: Image.Image, class_names: list[str], img_size: int = 224, k: int = 3):
    probabilities = model.predict(prepare_image(image, img_size), verbose=0)[0]
    return top_k(probabilities, class_names, k)


def main() -> None:
    import keras

    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default="models/mobilenet.keras")
    parser.add_argument("--classes", default="models/class_names.json")
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()

    model = keras.models.load_model(args.model)
    class_names = json.loads(Path(args.classes).read_text())
    for label, prob in predict(model, Image.open(args.image), class_names, args.img_size):
        print(f"{prob:6.1%}  {label}")


if __name__ == "__main__":
    main()
