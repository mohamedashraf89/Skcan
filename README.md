# Skcan: Skin Image Classifier (Student Project)

A student project that trains a MobileNetV2 image classifier and serves image predictions through a Flask API and web interface.

> **Important:** This is a student project, not a medical device or diagnostic tool. Do not use its predictions to diagnose a condition, make treatment decisions, or replace advice from a qualified health professional. No independently validated test-set performance metrics are published in this repository.

## Features

- MobileNetV2 transfer-learning training script (`tarin.py`)
- Train, validation, and test splits loaded with `ImageFolder`
- Flask server for image predictions (`server.py`)
- Browser interface for uploading an image and viewing ranked predictions
- CPU inference by default

## Requirements

Use Python and install the packages listed in the project instructions:

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install torch torchvision pillow flask flask-cors scikit-learn numpy
```

The compatible PyTorch and torchvision versions depend on your operating system and hardware. Choose a matching pair from the official PyTorch install selector if the default install does not work.

## Prepare data and train

Arrange images in class-named folders for each split:

```text
dataset_new/
  train/<class-name>/...
  val/<class-name>/...
  test/<class-name>/...
```

Then run:

```bash
python tarin.py --epochs 50 --batch-size 32 --lr 0.001
```

The training script saves model weights and class labels under `models/`. The repository's `.gitignore` excludes this directory, so those artifacts are not included in a fresh clone. The server's default checkpoint filename may not match the checkpoint name produced by a particular training run; set `MODEL_PATH` to the chosen trusted checkpoint and `CLASSES_PATH` to the generated `models/classes.txt` before starting the server.

## Run locally

After preparing a trusted checkpoint and class labels:

```bash
MODEL_PATH=models/skin_multiclass_model.pth CLASSES_PATH=models/classes.txt python server.py
```

Open `http://127.0.0.1:5000` in a browser. This is for local development only. Do not expose the Flask development server directly to the public internet; use a production WSGI server and a properly configured HTTPS reverse proxy for any deployment.

## Results and limitations

The training code tracks validation metrics and has a test split, but this repository does not publish final test-set results, dataset provenance, or independent clinical validation. Image predictions can be inaccurate and may reflect dataset bias. Add documented test-set results, dataset licenses, and limitations before making performance claims.
