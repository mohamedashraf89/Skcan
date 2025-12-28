import io, os, base64
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
from PIL import Image, ImageDraw, ImageFont
import torch, torch.nn as nn
from torchvision import transforms, models

MODEL_PATH = os.environ.get(
    "MODEL_PATH", os.path.join("models", "best_model_epoch1_f10.3163.pth")
)
CLASSES_PATH = os.environ.get("CLASSES_PATH", os.path.join("models", "classes.txt"))
DEVICE = torch.device("cpu")
TOPK_DEFAULT = 5

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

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
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def fix_state_dict(sd):
    if any(k.startswith("module.") for k in sd.keys()):
        return {k.replace("module.", "", 1): v for k, v in sd.items()}
    return sd


def load_model(path=MODEL_PATH, num_classes=None):
    global model
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    if num_classes is None:
        num_classes = max(2, len(classes))
    m = models.mobilenet_v2(pretrained=False)
    m.classifier[1] = nn.Linear(m.last_channel, num_classes)
    state = torch.load(path, map_location=DEVICE)
    state = fix_state_dict(state)
    m.load_state_dict(state)
    m.to(DEVICE)
    m.eval()
    model = m
    return model


def annotate_image(pil_img, text):
    img = pil_img.copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except:
        font = None
    try:
        if hasattr(draw, "textbbox"):
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        elif font is not None and hasattr(font, "getsize"):
            tw, th = font.getsize(text)
        elif hasattr(draw, "textsize"):
            tw, th = draw.textsize(text, font=font)
        else:
            tw, th = (len(text) * 6, 12)
    except:
        tw, th = (len(text) * 6, 12)
    pad = 6
    x0, y0 = 4, 4
    x1 = min(img.width, x0 + 6 + tw + pad)
    y1 = min(img.height, y0 + 6 + th + pad)
    draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
    draw.text((6, 6), text, fill=(255, 255, 255), font=font)
    return img


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/status")
def status():
    return jsonify(
        {
            "model_path": MODEL_PATH,
            "classes_path": CLASSES_PATH,
            "model_loaded": model is not None,
            "classes_count": len(classes),
            "time": datetime.utcnow().isoformat() + "Z",
        }
    )


@app.route("/classes")
def get_classes():
    return jsonify(classes)


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 400
    if "image" not in request.files:
        return jsonify({"error": "No image file provided (field 'image')"}), 400
    file = request.files["image"]
    try:
        pil = Image.open(file.stream).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Failed to open image: {e}"}), 400
    topk = int(request.form.get("topk", TOPK_DEFAULT))
    img_t = val_transforms(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(img_t)
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]
    pairs = sorted([(i, float(p)) for i, p in enumerate(probs)], key=lambda x: -x[1])[
        :topk
    ]
    preds = []
    for idx, p in pairs:
        lbl = classes[idx] if idx < len(classes) else str(idx)
        preds.append({"label": lbl, "index": int(idx), "prob": float(p)})
    annotated = (
        annotate_image(pil, f"{preds[0]['label']}: {preds[0]['prob']*100:.2f}%")
        if preds
        else pil
    )
    buffered = io.BytesIO()
    annotated.save(buffered, format="JPEG")
    encoded = base64.b64encode(buffered.getvalue()).decode("ascii")
    data_url = f"data:image/jpeg;base64,{encoded}"
    return jsonify({"predictions": preds, "annotated": data_url})


@app.route("/reload", methods=["POST"])
def reload_endpoint():
    global classes, MODEL_PATH, CLASSES_PATH
    data = request.get_json() if request.is_json else request.form
    new_model = data.get("model_path") if data else None
    new_classes = data.get("classes_path") if data else None
    if new_classes:
        if not os.path.exists(new_classes):
            return jsonify({"error": f"classes path not found: {new_classes}"}), 400
        CLASSES_PATH = new_classes
    classes = load_classes(CLASSES_PATH)
    if new_model:
        if not os.path.exists(new_model):
            return jsonify({"error": f"model path not found: {new_model}"}), 400
        MODEL_PATH = new_model
    try:
        load_model(path=MODEL_PATH, num_classes=len(classes))
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify(
        {
            "status": "ok",
            "model_path": MODEL_PATH,
            "classes_path": CLASSES_PATH,
            "classes_count": len(classes),
        }
    )


if __name__ == "__main__":
    classes = load_classes()
    try:
        load_model(num_classes=len(classes))
        print(f"Loaded model ({MODEL_PATH}) and {len(classes)} classes.")
    except Exception as e:
        print(f"Warning: could not load model on startup: {e}")
    app.run(host="0.0.0.0", port=5000, debug=False)
