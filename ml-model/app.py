import json
import os

from flask import Flask, jsonify, request
from PIL import Image
import numpy as np

from gradcam import compute_gradcam_heatmap, heatmap_to_base64_png

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "stroke_model.h5")
CLASS_INDICES_PATH = os.path.join(BASE_DIR, "class_indices.json")
MODEL_META_PATH = os.path.join(BASE_DIR, "model_meta.json")

_model = None
_classes = None


def load_class_indices() -> list[str]:
    """
    Loads index -> class label mapping written during training.
    Expected JSON shape: {"0": "hemorrhagic", "1": "ischemic", "2": "normal"}
    """
    if os.path.isfile(CLASS_INDICES_PATH):
        with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
            obj = json.load(f)

        indices = sorted(int(k) for k in obj.keys())
        return [obj[str(i)] for i in indices]

    # Fallback for backward compatibility.
    return ["hemorrhagic", "ischemic", "normal"]


def get_model_and_classes():
    global _model, _classes
    if _model is None:
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained weights not found at {MODEL_PATH}. "
                "Place stroke_model.h5 next to app.py or run train.py first."
            )
        import tensorflow as tf

        _model = tf.keras.models.load_model(MODEL_PATH)
        _classes = load_class_indices()
    return _model, _classes


def load_preprocess_mode() -> str:
    """
    Chooses how to preprocess the input to match the training pipeline.

    Backward-compatible default is legacy scaling (`img_array / 255.0`).
    After you retrain with the updated train.py, `model_meta.json` will set
    the mode to `mobilenet_v2`.
    """
    if os.path.isfile(MODEL_META_PATH):
        with open(MODEL_META_PATH, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj.get("preprocess_mode", "legacy_rescale")
    return "legacy_rescale"


def load_temperature() -> float:
    """
    Loads temperature for probability calibration.
    Defaults to 1.0 (no calibration).
    """
    if os.path.isfile(MODEL_META_PATH):
        with open(MODEL_META_PATH, "r", encoding="utf-8") as f:
            obj = json.load(f)
        t = obj.get("temperature", 1.0)
        try:
            return float(t)
        except Exception:
            return 1.0
    return 1.0


def temperature_scale_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    """
    Applies temperature scaling to softmax probabilities.
    We approximate logits via log(probs) then apply T.
    """
    temperature = float(temperature)
    if temperature == 1.0:
        return probs

    probs = np.clip(probs, 1e-7, 1.0)
    logits = np.log(probs)
    scaled_logits = logits / temperature
    scaled_logits = scaled_logits - np.max(scaled_logits)
    exp_scaled = np.exp(scaled_logits)
    scaled_probs = exp_scaled / np.sum(exp_scaled)
    return scaled_probs


def preprocess_image(pil_rgb_image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      - input_array: float32 preprocessed input, shape (1, 224, 224, 3)
      - original_rgb: uint8 array of the original image for heatmap overlay alignment
    """
    original_rgb = np.array(pil_rgb_image, dtype=np.uint8)

    resized = pil_rgb_image.resize((224, 224))
    img_array = np.array(resized, dtype=np.float32)

    preprocess_mode = load_preprocess_mode()
    if preprocess_mode == "mobilenet_v2":
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        img_array = preprocess_input(img_array)
    else:
        img_array = img_array / 255.0

    input_array = np.expand_dims(img_array, axis=0).astype(np.float32)
    return input_array, original_rgb


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "Missing multipart field 'file'"}), 400

        file = request.files["file"]
        if not file or file.filename == "":
            return jsonify({"error": "Empty filename"}), 400

        import tensorflow as tf

        model, classes = get_model_and_classes()

        pil_img = Image.open(file.stream).convert("RGB")
        input_array, original_rgb = preprocess_image(pil_img)

        prediction = model.predict(input_array, verbose=0)
        probs_raw = prediction[0]
        raw_pred_index = int(np.argmax(probs_raw))
        pred_class = classes[raw_pred_index]

        temperature = load_temperature()
        probs_cal = temperature_scale_probs(probs_raw, temperature)

        confidence = float(probs_cal[raw_pred_index])

        class_probabilities = {}
        for i, cls in enumerate(classes):
            class_probabilities[cls] = float(probs_cal[i])

        heatmap_overlay = None
        if pred_class in {"ischemic", "hemorrhagic"}:
            heatmap = compute_gradcam_heatmap(
                img_tensor=tf.convert_to_tensor(input_array),
                model=model,
                class_index=raw_pred_index,
            )
            heatmap_overlay = heatmap_to_base64_png(
                original_rgb=original_rgb,
                heatmap=heatmap,
                alpha=0.45,
                colormap=2,
            )

        return jsonify(
            {
                "prediction": pred_class,
                "confidence": confidence,
                "class_probabilities": class_probabilities,
                "heatmap_overlay": heatmap_overlay,
            }
        )
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

