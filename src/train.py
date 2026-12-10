"""Train a leaf-disease classifier.

    python -m src.train --model mobilenet --epochs 10
    python -m src.train --model cnn --epochs 25
    python -m src.train --model cnn --folder path/to/my_leaves   # your own dataset
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import load_splits  # noqa: E402
from src.model import build  # noqa: E402


def plot_history(history: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ["accuracy", "loss"], strict=True):
        ax.plot(history[metric], label="train")
        ax.plot(history[f"val_{metric}"], label="validation")
        ax.set_title(metric.capitalize())
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a plant leaf disease classifier")
    parser.add_argument("--model", choices=["cnn", "mobilenet"], default="mobilenet")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--source", choices=["github", "tfds"], default="github")
    parser.add_argument("--folder", help="use root/<class>/*.jpg instead of PlantVillage")
    parser.add_argument(
        "--classes", help="comma-separated PlantVillage class folders to download (quick runs)"
    )
    parser.add_argument("--fraction", type=int, default=100, help="tfds only: percent of data")
    parser.add_argument("--out", default="models")
    args = parser.parse_args()

    splits = load_splits(
        args.source,
        args.folder,
        args.img_size,
        args.batch_size,
        args.fraction,
        args.classes.split(",") if args.classes else None,
    )
    num_classes = len(splits.class_names)
    print(f"Classes: {num_classes}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / f"{args.model}.keras"

    model = build(args.model, num_classes, args.img_size)
    model.optimizer.learning_rate = args.lr
    model.summary(print_fn=lambda line: print(line), line_length=100)

    callbacks = [
        keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.3, patience=2, min_lr=1e-6),
        keras.callbacks.ModelCheckpoint(model_path, save_best_only=True),
    ]
    history = model.fit(
        splits.train, validation_data=splits.val, epochs=args.epochs, callbacks=callbacks
    ).history

    model.save(model_path)
    (out / "class_names.json").write_text(json.dumps(splits.class_names, indent=2))
    (out / f"{args.model}_history.json").write_text(json.dumps(history, indent=2))
    plot_history(history, out / f"{args.model}_training_curves.png")
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    main()
