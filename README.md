# 🌿 Plant Leaf Disease Detection

[![CI](https://github.com/VICKYRAJ23/plant-leaf-disease-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/VICKYRAJ23/plant-leaf-disease-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VICKYRAJ23/plant-leaf-disease-detection/blob/main/notebooks/train_colab.ipynb)

> Originally built as a course project at Bennett University; rebuilt and extended in December 2026.

A deep-learning image classifier that detects **38 plant leaf conditions** (diseases and healthy leaves across 14 crops such as tomato, potato, apple, grape and corn) from a single photo. It includes a custom CNN trained from scratch, a **MobileNetV2 transfer-learning** model, full evaluation with precision / recall / F1, and a Streamlit app for live predictions.

## Pipeline

```mermaid
flowchart LR
    A[PlantVillage<br/>54,303 images · 38 classes] --> B[80 / 10 / 10<br/>train · val · test split]
    B --> C[Resize 224×224<br/>+ augmentation]
    C --> D{Model}
    D --> E[Custom CNN<br/>4 conv blocks]
    D --> F[MobileNetV2<br/>ImageNet, frozen base]
    E & F --> G[Train<br/>early stopping, LR schedule]
    G --> H[Evaluate on test set<br/>precision · recall · F1 · confusion matrix]
    G --> I[Streamlit app<br/>top-3 predictions]
```

- **Data** – [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) colour images, fetched with a sparse `git` checkout from the dataset authors' repository (or `--source tfds` for TensorFlow Datasets), or your own photos in `root/<class>/*.jpg`.
- **Preprocessing** – resize to 224×224; pixel scaling lives inside the model so training and inference can't drift apart.
- **Augmentation** – random flips, rotation, zoom and contrast (active only while training).
- **Models**
  - `cnn`: 4 blocks of Conv→BN→ReLU ×2 + MaxPool (32→256 filters), global average pooling, dropout, softmax.
  - `mobilenet`: MobileNetV2 pretrained on ImageNet with a frozen base and a new classification head (fast and accurate on a free GPU).
- **Training** – Adam, sparse categorical cross-entropy, early stopping, ReduceLROnPlateau, best-checkpoint saving.
- **Evaluation** – accuracy, per-class and macro/weighted precision, recall and F1 (`reports/metrics.json`), plus a normalized confusion matrix.

## Results

Run the Colab notebook (free T4 GPU, about 10 minutes for MobileNetV2) and commit the generated files in `reports/`:

| File | What it shows |
|---|---|
| `reports/metrics.json` | Test accuracy and precision / recall / F1 per class and averaged |
| `reports/confusion_matrix.png` | Which diseases get confused with each other |
| `reports/mobilenet_training_curves.png` | Train vs validation accuracy and loss per epoch |

## Quick start

```bash
git clone https://github.com/VICKYRAJ23/plant-leaf-disease-detection.git
cd plant-leaf-disease-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Train** (downloads the PlantVillage images into `data/` on first run):

```bash
python -m src.train --model mobilenet --epochs 10     # transfer learning
python -m src.train --model cnn --epochs 25           # from scratch
python -m src.train --model cnn --folder my_leaves/   # your own dataset
python -m src.train --model mobilenet --epochs 1 \
  --classes Tomato___healthy,Tomato___Late_blight,Potato___Early_blight   # quick 3-class run
```

**Evaluate** on the held-out test split:

```bash
python -m src.evaluate --model models/mobilenet.keras
```

**Predict** a single image or launch the web app:

```bash
python -m src.predict leaf.jpg --model models/mobilenet.keras
streamlit run app.py
```

No GPU? Use the **Open in Colab** badge above.

## Project structure

```text
plant-leaf-disease-detection/
├── app.py                     # Streamlit demo (top-3 predictions with confidence)
├── src/
│   ├── data.py                # PlantVillage / folder loading, splits, preprocessing
│   ├── model.py               # custom CNN + MobileNetV2 transfer model
│   ├── train.py               # training loop, callbacks, curves
│   ├── evaluate.py            # precision / recall / F1, confusion matrix
│   └── predict.py             # single-image inference
├── notebooks/train_colab.ipynb
├── reports/                   # evaluation outputs
├── tests/                     # pytest: model shapes, preprocessing, metrics, data split
└── .github/workflows/ci.yml   # Ruff + pytest on every push
```

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -v
```

The tests build both models on tiny inputs and check preprocessing, label formatting, top-k ranking, metric computation and the folder split, so CI never has to download the dataset.

## Limitations

- PlantVillage photos are taken on plain backgrounds; accuracy on real field photos with clutter, shadows or several leaves is usually lower. Fine-tuning on your own photos with `--folder` helps.
- The model classifies the 38 PlantVillage classes only; it can't recognise crops outside that set.

## Author

**Vicky Kumar** · [LinkedIn](https://www.linkedin.com/in/vickyraj-ai) · [GitHub](https://github.com/VICKYRAJ23)
