"""Model architectures: a custom CNN and a MobileNetV2 transfer-learning model."""

from __future__ import annotations

import keras
from keras import layers


def augmentation() -> keras.Sequential:
    """Random flips/rotations/zoom/contrast; active only during training."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.15),
        ],
        name="augmentation",
    )


def _conv_block(x, filters: int):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return layers.MaxPooling2D()(x)


def build_cnn(num_classes: int, img_size: int = 224, dropout: float = 0.4) -> keras.Model:
    """Custom CNN trained from scratch: 4 conv blocks (32→256 filters) + GAP + dense head."""
    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128, 256):
        x = _conv_block(x, filters)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="leaf_cnn")


def build_mobilenet(
    num_classes: int, img_size: int = 224, dropout: float = 0.3, weights: str | None = "imagenet"
) -> keras.Model:
    """MobileNetV2 pretrained on ImageNet with a frozen base and a new classification head."""
    base = keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3), include_top=False, weights=weights
    )
    base.trainable = False
    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = augmentation()(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="leaf_mobilenetv2")


def compile_model(model: keras.Model, learning_rate: float = 1e-3) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build(name: str, num_classes: int, img_size: int = 224, **kwargs) -> keras.Model:
    builders = {"cnn": build_cnn, "mobilenet": build_mobilenet}
    if name not in builders:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(builders)}")
    return compile_model(builders[name](num_classes, img_size, **kwargs))
