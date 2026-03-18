# 🎵 Music Emotion Recognition (MER)

A machine learning project to classify music into emotional categories
using acoustic features and model comparison between Classical ML and
Deep Learning.

------------------------------------------------------------------------

## 📌 Overview

This project builds a **Music Emotion Recognition (MER)** system that
classifies 30-second Turkish music clips into four emotions:

-   😡 Angry\
-   😊 Happy\
-   😌 Relax\
-   😢 Sad

The project explores:

-   Feature engineering using audio signal processing\
-   Classical Machine Learning models\
-   Deep Learning (CNN + LSTM) comparison\
-   Final deployable prediction pipeline

------------------------------------------------------------------------

## 📂 Dataset

-   Source: Kaggle Turkish Music Dataset\
-   Total samples: **400 songs**\
-   Duration: **30 seconds per song**\
-   Balanced classes:
    -   100 Angry\
    -   100 Happy\
    -   100 Relax\
    -   100 Sad

------------------------------------------------------------------------

## ⚙️ Feature Engineering

Extracted **50 acoustic features** using `librosa`, including:

### 🎼 Spectral Features

-   Spectral centroid, spread, skewness, kurtosis\
-   Spectral flatness\
-   Entropy of spectrum

### 🎵 MFCC

-   MFCC Mean (1--13)

### 🎶 Harmonic Features

-   Chromagram (12 bins)\
-   Harmonic Change Detection Function (HCDF)

### 🔊 Temporal & Energy Features

-   RMS Energy\
-   Zero Crossing Rate\
-   Attack Time\
-   Event Density\
-   Pulse Clarity\
-   Roughness

------------------------------------------------------------------------

## 🤖 Models Used

### ✅ Classical Machine Learning (Final Model)

-   Model: **Random Forest Classifier**
-   Scaling: StandardScaler
-   Evaluation: 10-fold cross-validation

**Final Accuracy:**\
👉 **\~82%**

### 🔍 Hyperparameter Tuning

    n_estimators = 200
    max_depth = 10
    min_samples_split = 5
    min_samples_leaf = 1

------------------------------------------------------------------------

### 🧠 Deep Learning (Experimental)

-   Input: Log-Mel Spectrogram
-   Segmentation: 10-second chunks
-   Model: CNN + LSTM

**Result:**\
👉 \~55% accuracy

**Conclusion:**\
Classical ML outperformed DL due to limited dataset size.

------------------------------------------------------------------------

## 📊 Key Findings

-   Strong classification for:

    -   Angry
    -   Happy

-   Main confusion:

    -   Relax ↔ Sad

-   Emotion separation aligns with **Valence--Arousal model**

-   Most important features:

    -   Roughness
    -   Harmonic Change Detection (HCDF)
    -   Spectral entropy
    -   MFCC coefficients

------------------------------------------------------------------------

## 🚀 Final Pipeline

    MP3 File
       ↓
    Feature Extraction (50 features)
       ↓
    StandardScaler
       ↓
    Random Forest Model
       ↓
    Emotion Prediction + Probabilities

------------------------------------------------------------------------

## 📁 Project Structure

    ├── dataset/
    │   ├── angry/
    │   ├── happy/
    │   ├── relax/
    │   └── sad/
    │
    ├── feature_extraction.py
    ├── train_model.ipynb
    ├── deep_learning.ipynb
    ├── final_rf_model.pkl
    ├── README.md

------------------------------------------------------------------------

## 🧠 Key Learnings

-   Deep Learning is not always better than Classical ML\
-   Feature engineering is powerful for small datasets\
-   Emotion recognition follows psychological structure\
-   Proper evaluation (cross-validation) is critical\
-   Data consistency is more important than model complexity

------------------------------------------------------------------------

## 📌 Future Improvements

-   Add more data (larger dataset)
-   Try XGBoost / LightGBM
-   Use transfer learning (pretrained audio models)
-   Build web app (Streamlit)
-   Improve sad vs relax separation

------------------------------------------------------------------------

## 🛠️ Technologies Used

-   Python\
-   Librosa\
-   NumPy / Pandas\
-   Scikit-learn\
-   TensorFlow / Keras

------------------------------------------------------------------------

## 👨‍💻 Author

Developed as a full pipeline MER system including:

-   Feature engineering\
-   Model training\
-   Deep learning experimentation\
-   Performance analysis\
-   Deployment-ready prediction
