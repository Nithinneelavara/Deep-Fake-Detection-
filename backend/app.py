import os
import json
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "deepfake_model.h5")
ACCURACY_FILE = os.path.join(BASE_DIR, "model", "accuracy.txt")
CLASS_INDICES_FILE = os.path.join(BASE_DIR, "model", "class_indices.json")

# ✅ Load model
model = load_model(MODEL_PATH)

# ✅ Load accuracy
model_accuracy = None
if os.path.exists(ACCURACY_FILE):
    with open(ACCURACY_FILE, "r") as f:
        model_accuracy = f.read().strip()

# ✅ Load class indices
class_labels = None
if os.path.exists(CLASS_INDICES_FILE):
    with open(CLASS_INDICES_FILE, "r") as f:
        class_indices = json.load(f)
        # Reverse mapping: {0: "fake", 1: "real"} etc.
        class_labels = {v: k for k, v in class_indices.items()}


@app.route("/")
def home():
    return render_template("index.html", prediction=None, accuracy=model_accuracy)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return render_template("index.html", prediction="No file uploaded", accuracy=model_accuracy)

    file = request.files["file"]

    if file.filename == "":
        return render_template("index.html", prediction="No file selected", accuracy=model_accuracy)

    # Save file temporarily
    uploads_dir = os.path.join(BASE_DIR, "uploads")
    os.makedirs(uploads_dir, exist_ok=True)
    file_path = os.path.join(uploads_dir, file.filename)
    file.save(file_path)

    # Preprocess image (must match training size: 128x128)
    img = image.load_img(file_path, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Prediction
    prediction = model.predict(img_array)[0][0]

    # Apply threshold based on training class indices
    # By default: sigmoid → closer to 0 = class 0, closer to 1 = class 1
    predicted_class = int(prediction >= 0.5)
    result = class_labels.get(predicted_class, f"Unknown({predicted_class})")

    # Show prediction + accuracy
    return render_template("index.html", prediction=result, accuracy=model_accuracy)


if __name__ == "__main__":
    app.run(debug=True)