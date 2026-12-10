"""Dataset loading and preprocessing.

Supported sources:
* ``github`` (default): the PlantVillage images from the dataset authors' GitHub repository
  (spMohanty/PlantVillage-Dataset, ``raw/color``: 54k leaf images, 38 classes).
* ``tfds``: ``plant_village`` from TensorFlow Datasets. Its upstream host sometimes blocks
  automated downloads, so it is kept as an alternative.
* Any folder laid out as ``root/<class_name>/*.jpg`` (for your own photos).

All sources are split 80/10/10 into train / validation / test with a fixed seed.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE
SEED = 42
PLANTVILLAGE_REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"


def download_plantvillage(
    dest: str = "data/PlantVillage-Dataset", classes: list[str] | None = None
) -> str:
    """Fetch PlantVillage colour images with a sparse git checkout; returns the image root.

    ``classes`` limits the download to some class folders (e.g. for a quick test run).
    Re-running is cheap: an existing checkout is reused.
    """
    dest_path = Path(dest)
    if not (dest_path / ".git").exists():
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
             PLANTVILLAGE_REPO, str(dest_path)],
            check=True,
        )
    folders = [f"raw/color/{c}" for c in classes] if classes else ["raw/color"]
    subprocess.run(["git", "-C", str(dest_path), "sparse-checkout", "set", *folders], check=True)
    return str(dest_path / "raw" / "color")


@dataclass
class Splits:
    train: tf.data.Dataset
    val: tf.data.Dataset
    test: tf.data.Dataset
    class_names: list[str]


def preprocess(image: tf.Tensor, label: tf.Tensor, img_size: int = 224):
    """Resize to a square and cast to float32 in [0, 255].

    Pixel scaling happens inside the model, so the same function serves training and inference.
    """
    image = tf.image.resize(image, (img_size, img_size))
    return tf.cast(image, tf.float32), label


def _batch(ds: tf.data.Dataset, img_size: int, batch_size: int, shuffle: bool) -> tf.data.Dataset:
    ds = ds.map(lambda x, y: preprocess(x, y, img_size), num_parallel_calls=AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(2048, seed=SEED)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


def load_plant_village(
    img_size: int = 224, batch_size: int = 32, data_dir: str | None = None, fraction: int = 100
) -> Splits:
    """Load PlantVillage from TFDS with an 80/10/10 train/val/test split.

    ``fraction`` (1-100) uses only that percent of each split, handy for a quick smoke run.
    """
    import tensorflow_datasets as tfds

    def part(start: int, end: int) -> str:
        span = (end - start) * fraction // 100
        return f"train[{start}%:{start + max(span, 1)}%]"

    (train, val, test), info = tfds.load(
        "plant_village",
        split=[part(0, 80), part(80, 90), part(90, 100)],
        as_supervised=True,
        with_info=True,
        data_dir=data_dir,
        shuffle_files=True,
    )
    return Splits(
        train=_batch(train, img_size, batch_size, shuffle=True),
        val=_batch(val, img_size, batch_size, shuffle=False),
        test=_batch(test, img_size, batch_size, shuffle=False),
        class_names=info.features["label"].names,
    )


def load_folder(root: str, img_size: int = 224, batch_size: int = 32) -> Splits:
    """Load ``root/<class>/*.jpg`` with an 80/10/10 split."""
    common = dict(
        image_size=(img_size, img_size), batch_size=None, seed=SEED, label_mode="int"
    )
    train = tf.keras.utils.image_dataset_from_directory(
        root, validation_split=0.2, subset="training", **common
    )
    holdout = tf.keras.utils.image_dataset_from_directory(
        root, validation_split=0.2, subset="validation", **common
    )
    class_names = train.class_names
    half = holdout.cardinality() // 2
    return Splits(
        train=_batch(train, img_size, batch_size, shuffle=True),
        val=_batch(holdout.take(half), img_size, batch_size, shuffle=False),
        test=_batch(holdout.skip(half), img_size, batch_size, shuffle=False),
        class_names=class_names,
    )


def load_splits(
    source: str = "github",
    folder: str | None = None,
    img_size: int = 224,
    batch_size: int = 32,
    fraction: int = 100,
    classes: list[str] | None = None,
) -> Splits:
    """Single entry point used by train/evaluate so both always see the same split."""
    if folder:
        return load_folder(folder, img_size, batch_size)
    if source == "tfds":
        return load_plant_village(img_size, batch_size, fraction=fraction)
    if source == "github":
        return load_folder(download_plantvillage(classes=classes), img_size, batch_size)
    raise ValueError(f"Unknown data source {source!r}; use 'github' or 'tfds'")


def pretty_label(name: str) -> str:
    """'Tomato___Late_blight' -> 'Tomato – Late blight'."""
    plant, _, disease = name.partition("___")
    disease = disease.replace("_", " ").strip() if disease else ""
    plant = plant.replace("_", " ").replace(",", "").strip()
    return f"{plant} – {disease}" if disease else plant
