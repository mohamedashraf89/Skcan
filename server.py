"""Flask inference API for the Skcan student project.

The model and class-list paths are server configuration only. Never load model
weights from an untrusted source: PyTorch model files can be unsafe to deserialize.
"""

import base64
import io
import logging
import os
from pathlib import Path

import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from torchvision import models, transforms

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(BASE_DIR / "models" / "skin_multiclass_model.pth"))).resolve()
CLASSES_PATH = Path(os.environ.get("CLASSES_PATH", str(BASE_DIR / "models" / "classes.txt"))).resolve()
DEVICE = torch.device("cpu")
TOPK_DEFAULT = 5
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
# No cross-origin access is needed for the bundled same-origin UI. Do not enable
# wildcard CORS; add an explicit trusted origin only if a separate UI requires it.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

val_transforms = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

model = None
classes = []


def load_classes(path=CLASSES_PATH):
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def fix_state_dict(state_dict):
    if any(key.startswith("module.") for key in state_dict):
        return {key.replace("module.", "", 1): value for key, value in state_dict.items()}
    return state_dict


def load_model(path=MODEL_PATH, num_classes=None):
    """Load only the server-configured checkpoint, never a request-supplied path."""
    global model
    if not path.is_file():
        raise FileNotFoundError("Configured model checkpoint is missing")
    if num_classes is None:
        num_classes = len(classes)
    if num_classes < 1:
        raise ValueError("No class labels are configured")

    network = models.mobilenet_v2(weights=None)
    network.classifier[1] = nn.Linear(network.last_channel, num_classes)
    # weights_only avoids general pickle object deserialization on supported
    # PyTorch versions. Do not fall back to unsafe loading for older versions.
    state_dict = torch.load(path, map_location=DEVICE, weights_only=True)
    state_dict = fix_state_dict(state_dict)
    network.load_state_dict(state_dict)
    network.to(DEVICE)
    network.eval()
    model = network
    return model


def annotate_image(pil_img, text):
    img = pil_img.copy()
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except (AttributeError, TypeError, ValueError):
        text_width, text_height = (len(text) * 6, 12)
    x0, y0 = 4, 4
    x1 = min(img.width, x0 + text_width + 12)
    y1 = min(img.height, y0 + text_height + 12)
    draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
    draw.text((6, 6), text, fill=(255, 255, 255), font=font)
    return img


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Uploaded file exceeds the size limit."}), 413


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/status")
def status():
    # Do not disclose server paths or file names.
    return jsonify({"model_loaded": model is not None, "classes_count": len(classes)})


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Prediction service is unavailable."}), 503
    if "image" not in request.files:
        return jsonify({"error": "Please attach an image."}), 400

    upload = request.files["image"]
    if not upload.filename:
        return jsonify({"error": "Please choose an image file."}), 400
    if upload.mimetype not in {"image/jpeg", "image/png", "image/webp"}:
        return jsonify({"error": "Use a JPEG, PNG, or WebP image."}), 400

    try:
        # Verify the actual image format, not only the client-provided MIME type.
        with Image.open(upload.stream) as source:
            if source.format not in ALLOWED_IMAGE_FORMATS:
                return jsonify({"error": "Use a JPEG, PNG, or WebP image."}), 400
            if source.width * source.height > MAX_IMAGE_PIXELS:
                return jsonify({"error": "Image dimensions exceed the allowed limit."}), 400
            source.verify()
        upload.stream.seek(0)
        with Image.open(upload.stream) as source:
            pil_image = source.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        return jsonify({"error": "The uploaded image is invalid or too large."}), 400

    raw_topk = request.form.get("topk", str(TOPK_DEFAULT))
    try:
        topk = int(raw_topk)
    except (TypeError, ValueError):
        return jsonify({"error": "Top-K must be a whole number."}), 400
    if topk < 1:
        return jsonify({"error": "Top-K must be at least 1."}), 400
    topk = min(topk, len(classes))

    try:
        image_tensor = val_transforms(pil_image).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(image_tensor)
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pairs = sorted(enumerate(probabilities), key=lambda item: -item[1])[:topk]
        predictions = [
            {"label": classes[index], "index": int(index), "prob": float(probability)}
            for index, probability in pairs
            if index < len(classes)
        ]
        annotated = (
            annotate_image(
                pil_image,
                f"{predictions[0]['label']}: {predictions[0]['prob'] * 100:.2f}%",
            )
            if predictions
            else pil_image
        )
        output = io.BytesIO()
        annotated.save(output, format="JPEG")
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        return jsonify(
            {
                "predictions": predictions,
                "annotated": f"data:image/jpeg;base64,{encoded}",
            }
        )
    except Exception:
        logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed. Please try again."}), 500


# Load only trusted server-configured artifacts at application startup.
classes = load_classes()
try:
    load_model(num_classes=len(classes))
    logger.info("Prediction model loaded; class count=%d", len(classes))
except Exception:
    model = None
    logger.exception("Could not load the configured prediction model")
