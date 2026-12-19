import os
import joblib
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "ann_model.keras")
SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")

app = Flask(__name__)

if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    raise FileNotFoundError(
        "Trained model files are missing. First run: python train_model.py"
    )

model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        names = ["variance", "skewness", "curtosis", "entropy"]
        values = [float(request.form.get(name, "").strip()) for name in names]

        if not np.all(np.isfinite(values)):
            raise ValueError("Enter finite numeric values.")

        input_array = np.array(values, dtype=float).reshape(1, 4)
        scaled_input = scaler.transform(input_array)

        probability_class_1 = float(model.predict(scaled_input, verbose=0)[0][0])
        predicted_class = int(probability_class_1 >= 0.5)

        # Standard UCI Banknote Authentication mapping:
        # class 0 = authentic, class 1 = forged.
        result = "Authentic Banknote" if predicted_class == 0 else "Forged Banknote"
        confidence = (1 - probability_class_1) if predicted_class == 0 else probability_class_1

        return render_template(
            "result.html",
            result=result,
            predicted_class=predicted_class,
            confidence=f"{confidence * 100:.2f}",
            class1_probability=f"{probability_class_1 * 100:.2f}"
        )
    except (ValueError, TypeError):
        return render_template(
            "index.html",
            error="Please enter valid numeric values in all four fields."
        )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
