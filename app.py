"""Streamlit demo for the sound classifier."""

from __future__ import annotations

import io

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.config import DEFAULT_MODEL_PATH, HOP_LENGTH, N_FFT, N_MELS
from src.features import normalize_audio
from src.predict import predict_audio


@st.cache_resource
def load_model(path: str) -> dict[str, object]:
    """Cache the trained model between Streamlit reruns."""
    return joblib.load(path)


st.set_page_config(page_title="Acoustic Sound Classifier", page_icon="🔊")
st.title("Acoustic Sound Classification")
st.write(
    "Upload a short audio clip to compare it with the model's gunshot, explosion, "
    "vehicle, and ambient classes."
)
st.warning(
    "This is an academic prototype, not a certified safety system. Predictions may "
    "be wrong; a human must confirm every possible alert."
)

if not DEFAULT_MODEL_PATH.is_file():
    st.info("No trained model found. From the project folder, run `python -m src.train --demo`.")
else:
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav", "flac", "ogg", "mp3", "m4a"],
    )
    if uploaded_file is not None:
        try:
            audio, sample_rate = librosa.load(
                io.BytesIO(uploaded_file.getvalue()), sr=None, mono=True
            )
            if audio.size == 0:
                raise ValueError("The uploaded audio file is empty.")
            model_bundle = load_model(str(DEFAULT_MODEL_PATH))

            st.subheader("Waveform")
            display_samples = min(audio.size, sample_rate * 30)
            display_audio = audio[:display_samples]
            figure, axis = plt.subplots(figsize=(10, 2.5))
            librosa.display.waveshow(
                display_audio, sr=sample_rate, ax=axis, color="#4169a1"
            )
            axis.set_xlabel("Time (seconds)")
            axis.set_title("Audio waveform (first 30 seconds at most)")
            figure.tight_layout()
            st.pyplot(figure)
            plt.close(figure)

            st.subheader("Mel-spectrogram")
            normalized = normalize_audio(audio[:display_samples])
            mel = librosa.feature.melspectrogram(
                y=normalized,
                sr=sample_rate,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
                n_mels=N_MELS,
            )
            mel_db = librosa.power_to_db(mel, ref=np.max)
            figure, axis = plt.subplots(figsize=(10, 3.5))
            image = librosa.display.specshow(
                mel_db,
                sr=sample_rate,
                hop_length=HOP_LENGTH,
                x_axis="time",
                y_axis="mel",
                ax=axis,
            )
            axis.set_title("Mel-spectrogram")
            figure.colorbar(image, ax=axis, format="%+2.0f dB")
            figure.tight_layout()
            st.pyplot(figure)
            plt.close(figure)

            _, confidence, message = predict_audio(
                audio, model_bundle, sample_rate
            )
            st.subheader("Prediction")
            st.write(message)
            st.progress(min(max(confidence, 0.0), 1.0))
            st.caption("Model confidence is not a calibrated probability or a substitute for human judgment.")
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Could not process this audio file: {error}")
