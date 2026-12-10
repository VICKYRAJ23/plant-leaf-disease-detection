import numpy as np
import pytest

from src.model import build, build_cnn, build_mobilenet


@pytest.mark.parametrize("num_classes", [2, 38])
def test_cnn_output_is_a_probability_distribution(num_classes):
    model = build_cnn(num_classes, img_size=64)
    out = model.predict(np.random.uniform(0, 255, (3, 64, 64, 3)).astype("float32"), verbose=0)
    assert out.shape == (3, num_classes)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, rtol=1e-5)


def test_mobilenet_builds_with_frozen_base():
    model = build_mobilenet(5, img_size=96, weights=None)
    assert model.output_shape == (None, 5)
    base = next(layer for layer in model.layers if layer.name.startswith("mobilenetv2"))
    assert base.trainable is False


def test_build_compiles_and_trains_one_step():
    model = build("cnn", num_classes=3, img_size=32)
    x = np.random.uniform(0, 255, (4, 32, 32, 3)).astype("float32")
    y = np.array([0, 1, 2, 1])
    history = model.fit(x, y, epochs=1, verbose=0)
    assert "loss" in history.history


def test_unknown_model_name_raises():
    with pytest.raises(ValueError):
        build("resnet9000", num_classes=2)
