import numpy as np
import tensorflow as tf
from PIL import Image

from src.data import load_folder, preprocess, pretty_label
from src.evaluate import compute_metrics
from src.predict import prepare_image, top_k


def test_preprocess_resizes_and_casts():
    image = tf.zeros((300, 200, 3), dtype=tf.uint8)
    out, label = preprocess(image, tf.constant(4), img_size=128)
    assert out.shape == (128, 128, 3)
    assert out.dtype == tf.float32
    assert int(label) == 4


def test_pretty_label():
    assert pretty_label("Tomato___Late_blight") == "Tomato – Late blight"
    assert pretty_label("Corn_(maize)___healthy") == "Corn (maize) – healthy"
    assert pretty_label("Background") == "Background"


def test_prepare_image_shape_and_range():
    batch = prepare_image(Image.new("RGBA", (50, 80), (255, 0, 0, 255)), img_size=64)
    assert batch.shape == (1, 64, 64, 3)
    assert batch.dtype == np.float32
    assert batch.max() == 255.0


def test_top_k_is_sorted_and_labelled():
    probs = np.array([0.1, 0.6, 0.3])
    names = ["Apple___healthy", "Apple___Black_rot", "Apple___Cedar_apple_rust"]
    result = top_k(probs, names, k=2)
    assert [label for label, _ in result] == ["Apple – Black rot", "Apple – Cedar apple rust"]
    assert result[0][1] == 0.6


def test_compute_metrics_perfect_and_imperfect():
    names = ["a", "b"]
    perfect = compute_metrics(np.array([0, 1, 1]), np.array([0, 1, 1]), names)
    assert perfect["accuracy"] == 1.0
    assert perfect["macro_avg"]["f1-score"] == 1.0
    worse = compute_metrics(np.array([0, 1, 1, 0]), np.array([0, 1, 0, 0]), names)
    assert worse["accuracy"] == 0.75
    assert worse["num_test_images"] == 4


def test_load_folder_splits_images(tmp_path):
    for cls in ("healthy", "rust"):
        (tmp_path / cls).mkdir()
        for i in range(10):
            Image.new("RGB", (40, 40), (i * 20, 100, 50)).save(tmp_path / cls / f"{i}.png")
    splits = load_folder(str(tmp_path), img_size=32, batch_size=4)
    assert splits.class_names == ["healthy", "rust"]
    count = lambda ds: sum(int(x.shape[0]) for x, _ in ds)  # noqa: E731
    assert count(splits.train) + count(splits.val) + count(splits.test) == 20
    images, _ = next(iter(splits.train))
    assert images.shape[1:] == (32, 32, 3)
