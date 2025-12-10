import io
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
import tensorflow as tf

app = Flask(__name__)

# -----------------------------
# Load Model
# -----------------------------
MODEL_PATH = "train_detector.h5"
model = tf.keras.models.load_model(MODEL_PATH)

IMG_SIZE = (180, 180)

# -----------------------------
# Preprocess Function
# -----------------------------
def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes))
    img = img.convert("RGB")                 # ensure 3 channels
    img = img.resize(IMG_SIZE)
    img = np.array(img) / 255.0              # normalize
    img = np.expand_dims(img, axis=0)        # (1,180,180,3)
    return img


# -----------------------------
# Home Route
# -----------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Train Detection API is running!"})


# -----------------------------
# Prediction Route
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file sent"}), 400

    file = request.files["image"]
    img_bytes = file.read()

    # preprocess
    img = preprocess_image(img_bytes)

    # predict
    prob = model.predict(img)[0][0]          # sigmoid output

    label = "train" if prob > 0.5 else "not_train"

    return jsonify({
        "prediction": label,
        "confidence": float(prob)
    })


# -----------------------------
# Run Local (Not used on Render)
# -----------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
