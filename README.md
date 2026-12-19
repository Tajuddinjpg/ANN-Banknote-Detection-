# ANN Banknote Authentication

Flask web application that uses a Keras Artificial Neural Network to classify banknote records from four numerical features.

## Dataset
Banknote Authentication dataset. Place the original `data_banknote_authentication.txt` file inside the `data/` folder.

## Features
- Variance, Skewness, Curtosis, and Entropy inputs
- StandardScaler preprocessing
- Keras ANN binary classification
- Prediction class and confidence display
- Input validation

## Setup (Windows / VS Code)

Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Train and save the model:

```powershell
python train_model.py
```

Run the Flask application:

```powershell
python app.py
```

Open `http://127.0.0.1:7860` in your browser.

## Dataset location
The expected file path is `data/data_banknote_authentication.txt`.

## Class mapping
The standard dataset labels are used: class 0 = authentic and class 1 = forged. Confirm this mapping against the dataset version supplied for your course.
