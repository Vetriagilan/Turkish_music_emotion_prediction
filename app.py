from __future__ import annotations

import tempfile
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import streamlit as st

FEATURE_COLUMNS = [
    "_RMSenergy_Mean",
    "_Lowenergy_Mean",
    "_Fluctuation_Mean",
    "_Tempo_Mean",
    "_MFCC_Mean_1",
    "_MFCC_Mean_2",
    "_MFCC_Mean_3",
    "_MFCC_Mean_4",
    "_MFCC_Mean_5",
    "_MFCC_Mean_6",
    "_MFCC_Mean_7",
    "_MFCC_Mean_8",
    "_MFCC_Mean_9",
    "_MFCC_Mean_10",
    "_MFCC_Mean_11",
    "_MFCC_Mean_12",
    "_MFCC_Mean_13",
    "_Roughness_Mean",
    "_Roughness_Slope",
    "_Zero-crossingrate_Mean",
    "_AttackTime_Mean",
    "_AttackTime_Slope",
    "_Rolloff_Mean",
    "_Eventdensity_Mean",
    "_Pulseclarity_Mean",
    "_Brightness_Mean",
    "_Spectralcentroid_Mean",
    "_Spectralspread_Mean",
    "_Spectralskewness_Mean",
    "_Spectralkurtosis_Mean",
    "_Spectralflatness_Mean",
    "_EntropyofSpectrum_Mean",
    "_Chromagram_Mean_1",
    "_Chromagram_Mean_2",
    "_Chromagram_Mean_3",
    "_Chromagram_Mean_4",
    "_Chromagram_Mean_5",
    "_Chromagram_Mean_6",
    "_Chromagram_Mean_7",
    "_Chromagram_Mean_8",
    "_Chromagram_Mean_9",
    "_Chromagram_Mean_10",
    "_Chromagram_Mean_11",
    "_Chromagram_Mean_12",
    "_HarmonicChangeDetectionFunction_Mean",
    "_HarmonicChangeDetectionFunction_Std",
    "_HarmonicChangeDetectionFunction_Slope",
    "_HarmonicChangeDetectionFunction_PeriodFreq",
    "_HarmonicChangeDetectionFunction_PeriodAmp",
    "_HarmonicChangeDetectionFunction_PeriodEntropy",
]

MODEL_CANDIDATES = [
    Path("final_rf_pipeline.pkl"),
    Path("final_rf_model.pkl"),
]


@st.cache_resource
def load_model():
    for model_path in MODEL_CANDIDATES:
        if model_path.exists():
            return joblib.load(model_path), model_path
    raise FileNotFoundError(
        "No model found. Expected one of: final_rf_pipeline.pkl, final_rf_model.pkl"
    )


def extract_features(file_path: str | Path) -> np.ndarray:
    y, sr = librosa.load(file_path, sr=22050, duration=30, mono=True)
    features = []

    rms = librosa.feature.rms(y=y)[0]
    features.append(float(np.mean(rms)))
    features.append(float(np.mean(rms < np.mean(rms))))
    features.append(float(np.std(rms)))

    tempo = float(librosa.beat.tempo(y=y, sr=sr)[0])
    features.append(tempo)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    for i in range(13):
        features.append(float(np.mean(mfcc[i])))

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    contrast_flat = contrast.flatten()
    features.append(float(np.mean(contrast_flat)))
    features.append(float(np.polyfit(np.arange(len(contrast_flat)), contrast_flat, 1)[0]))

    zcr = librosa.feature.zero_crossing_rate(y)[0]
    features.append(float(np.mean(zcr)))

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    features.append(float(np.mean(onset_env)))
    features.append(float(np.polyfit(np.arange(len(onset_env)), onset_env, 1)[0]))

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    features.append(float(np.mean(rolloff)))

    onsets = librosa.onset.onset_detect(y=y, sr=sr)
    features.append(float(len(onsets) / 30))

    tempogram = librosa.feature.tempogram(y=y, sr=sr)
    features.append(float(np.mean(tempogram)))

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    features.append(float(np.mean(centroid)))
    features.append(float(np.mean(centroid)))

    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    features.append(float(np.mean(bandwidth)))

    spec = np.abs(librosa.stft(y))
    spec_flat = spec.flatten()
    mean_spec = np.mean(spec_flat)
    std_spec = np.std(spec_flat) + 1e-10

    skewness = np.mean(((spec_flat - mean_spec) / std_spec) ** 3)
    features.append(float(skewness))

    kurtosis = np.mean(((spec_flat - mean_spec) / std_spec) ** 4)
    features.append(float(kurtosis))

    flatness = librosa.feature.spectral_flatness(y=y)[0]
    features.append(float(np.mean(flatness)))

    psd = spec_flat / (np.sum(spec_flat) + 1e-10)
    entropy = -np.sum(psd * np.log(psd + 1e-10))
    features.append(float(entropy))

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    for i in range(12):
        features.append(float(np.mean(chroma[i])))

    chroma_diff = np.diff(chroma, axis=1)
    hcdf = np.linalg.norm(chroma_diff, axis=0)

    features.append(float(np.mean(hcdf)))
    features.append(float(np.std(hcdf)))
    features.append(float(np.polyfit(np.arange(len(hcdf)), hcdf, 1)[0]))

    ac = librosa.autocorrelate(hcdf)
    features.append(float(np.mean(ac)))
    features.append(float(np.max(ac)))
    features.append(float(-np.sum(hcdf * np.log(hcdf + 1e-10))))

    return np.array(features)


def predict_emotion(model, file_path: str | Path):
    features = extract_features(file_path)

    if len(features) != len(FEATURE_COLUMNS):
        raise ValueError(
            f"Feature count mismatch: got {len(features)}, expected {len(FEATURE_COLUMNS)}"
        )

    x_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)

    try:
        prediction = model.predict(x_df)[0]
        probabilities = model.predict_proba(x_df)[0] if hasattr(model, "predict_proba") else None
    except Exception:
        # Fallback in case the model was trained without feature names.
        x_np = features.reshape(1, -1)
        prediction = model.predict(x_np)[0]
        probabilities = model.predict_proba(x_np)[0] if hasattr(model, "predict_proba") else None

    return prediction, probabilities


def main():
    st.set_page_config(page_title="Music Emotion Recognition", page_icon="🎵", layout="centered")

    st.title("🎵 Music Emotion Recognition")
    st.caption("Upload an audio file and predict one of: angry, happy, relax, sad")

    try:
        model, model_path = load_model()
        st.success(f"Loaded model: {model_path.name}")
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    uploaded = st.file_uploader("Upload audio", type=["mp3", "wav", "flac", "ogg", "m4a"])

    if uploaded is not None:
        st.audio(uploaded)

        suffix = Path(uploaded.name).suffix or ".mp3"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            temp_path = Path(tmp.name)

        with st.spinner("Extracting features and predicting emotion..."):
            try:
                emotion, probs = predict_emotion(model, temp_path)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                return
            finally:
                temp_path.unlink(missing_ok=True)

        st.subheader("Prediction")
        st.write(f"Detected emotion: **{emotion}**")

        if probs is not None:
            classes = getattr(model, "classes_", None)
            if classes is None and hasattr(model, "named_steps"):
                last_step = list(model.named_steps.values())[-1]
                classes = getattr(last_step, "classes_", None)

            if classes is not None:
                prob_df = (
                    pd.DataFrame({"emotion": classes, "probability": probs})
                    .sort_values("probability", ascending=False)
                    .reset_index(drop=True)
                )
                st.subheader("Class Probabilities")
                st.dataframe(prob_df, use_container_width=True)
                st.bar_chart(prob_df.set_index("emotion"))


if __name__ == "__main__":
    main()
