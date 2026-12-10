"""Evaluate a trained model on the held-out test split.

    python -m src.evaluate --model models/mobilenet.keras

Writes reports/metrics.json (accuracy, precision, recall, F1 per class and averaged)
and reports/confusion_matrix.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

from src.data import load_splits  # noqa: E402


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(float(report["accuracy"]), 4),
        "macro_avg": {k: round(float(v), 4) for k, v in report["macro avg"].items()},
        "weighted_avg": {k: round(float(v), 4) for k, v in report["weighted avg"].items()},
        "per_class": {
            name: {k: round(float(v), 4) for k, v in report[name].items()} for name in class_names
        },
        "num_test_images": int(len(y_true)),
    }


def plot_confusion(y_true, y_pred, class_names: list[str], path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))), normalize="true")
    size = max(8, len(class_names) * 0.35)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalized confusion matrix (test set)")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/mobilenet.keras")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--source", choices=["github", "tfds"], default="github")
    parser.add_argument("--folder", help="use root/<class>/*.jpg instead of PlantVillage")
    parser.add_argument(
        "--classes", help="comma-separated PlantVillage class folders to download (quick runs)"
    )
    parser.add_argument("--fraction", type=int, default=100, help="tfds only: percent of data")
    parser.add_argument("--reports", default="reports")
    args = parser.parse_args()

    splits = load_splits(
        args.source,
        args.folder,
        args.img_size,
        args.batch_size,
        args.fraction,
        args.classes.split(",") if args.classes else None,
    )
    model = keras.models.load_model(args.model)

    y_true, y_pred = [], []
    for images, labels in splits.test:
        y_true.append(labels.numpy())
        y_pred.append(np.argmax(model.predict(images, verbose=0), axis=1))
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)

    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(y_true, y_pred, splits.class_names)
    metrics["model"] = Path(args.model).name
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion(y_true, y_pred, splits.class_names, reports / "confusion_matrix.png")

    m = metrics["macro_avg"]
    print(
        f"Test images: {metrics['num_test_images']} | accuracy {metrics['accuracy']:.4f} | "
        f"macro precision {m['precision']:.4f} recall {m['recall']:.4f} F1 {m['f1-score']:.4f}"
    )


if __name__ == "__main__":
    main()
