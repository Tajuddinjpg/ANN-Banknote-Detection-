import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "data_banknote_authentication.txt")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "Dataset not found. Copy data_banknote_authentication.txt into the project's data folder."
    )

columns = ["Variance", "Skewness", "Curtosis", "Entropy", "Class"]
df = pd.read_csv(DATA_PATH, header=None, names=columns)

X = df[["Variance", "Skewness", "Curtosis", "Entropy"]].values
y = df["Class"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

tf.keras.utils.set_random_seed(42)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

model.fit(
    X_train_scaled, y_train,
    epochs=50, batch_size=16, validation_split=0.20, verbose=1
)

probabilities = model.predict(X_test_scaled, verbose=0).ravel()
predictions = (probabilities >= 0.5).astype(int)

print("\nTest Accuracy:", round(accuracy_score(y_test, predictions), 4))
print("\nClassification Report:\n", classification_report(y_test, predictions))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, predictions))

model.save(os.path.join(MODEL_DIR, "ann_model.keras"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

print("\nModel and scaler saved in the model folder.")
