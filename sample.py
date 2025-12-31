import streamlit as st
import pandas as pd
import plotly.express as px
import soundfile as sf
import numpy as np
import tempfile
import zipfile
import librosa
from transformers import pipeline

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Speech Emotion Recognition",
    layout="wide"
)

st.title("🎧 Speech Emotion Recognition Dashboard")
st.caption("AI-powered emotion analysis from single or multiple audio files")

# =========================
# LOAD MODEL (CACHED)
# =========================
@st.cache_resource
def load_model():
    return pipeline(
        "audio-classification",
        model="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
    )

classifier = load_model()

# =========================
# AUDIO LOADER (NO FFMPEG)
# =========================
def load_audio(file_like, target_sr=16000):
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(file_like.read())
        temp_path = tmp.name

    audio, sample_rate = sf.read(temp_path)

    # Stereo → Mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Resample
    if sample_rate != target_sr:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=target_sr)

    return audio, target_sr

# =========================
# EMOTION EXTRACTION
# =========================
def get_emotions(audio_array, sr):
    preds = classifier(
        {
            "array": audio_array,
            "sampling_rate": sr
        }
    )

    total = sum(p["score"] for p in preds)

    results = []
    for p in preds:
        label = p["label"].lower()
        if label == "neutral":
            label = "calm"

        results.append({
            "emotion": label.capitalize(),
            "percentage": round((p["score"] / total) * 100, 2)
        })

    return results

# =========================
# PROCESS SINGLE AUDIO
# =========================
def process_single_audio(file_name, file_like):
    audio_array, sr = load_audio(file_like)
    emotions = get_emotions(audio_array, sr)

    rows = []
    for e in emotions:
        rows.append({
            "audio_file": file_name,
            "emotion": e["emotion"],
            "percentage": e["percentage"]
        })
    return rows

# =========================
# FILE UPLOADER
# =========================
uploaded_file = st.file_uploader(
    "Upload an audio file OR a ZIP file (max 10 audios)",
    type=["wav", "mp3", "flac", "m4a", "ogg", "zip"]
)

if uploaded_file:

    all_results = []

    # =========================
    # ZIP FILE CASE
    # =========================
    if uploaded_file.name.lower().endswith(".zip"):

        with zipfile.ZipFile(uploaded_file, "r") as z:
            audio_files = [
                f for f in z.namelist()
                if f.lower().endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg"))
            ]

            if len(audio_files) == 0:
                st.error("No supported audio files found in ZIP.")
                st.stop()

            if len(audio_files) > 10:
                st.error("ZIP file must contain a maximum of 10 audio files.")
                st.stop()

            st.success(f"{len(audio_files)} audio files found. Processing...")

            progress = st.progress(0)

            for idx, audio_name in enumerate(audio_files):
                with z.open(audio_name) as audio_file:
                    rows = process_single_audio(audio_name, audio_file)
                    all_results.extend(rows)

                progress.progress((idx + 1) / len(audio_files))

    # =========================
    # SINGLE AUDIO FILE
    # =========================
    else:
        st.audio(uploaded_file)
        rows = process_single_audio(uploaded_file.name, uploaded_file)
        all_results.extend(rows)

    # =========================
    # CREATE FINAL DATAFRAME
    # =========================
    df = pd.DataFrame(all_results)

    df["rank"] = (
        df.groupby("audio_file")["percentage"]
        .rank(ascending=False)
        .astype(int)
    )

    interpretation_map = {
        "Calm": "Relaxed and steady speech",
        "Happy": "Positive and joyful tone",
        "Sad": "Low emotional energy",
        "Angry": "Frustration or irritation",
        "Fearful": "Anxiety or nervousness",
        "Disgust": "Strong dislike",
        "Surprised": "Sudden emotional reaction"
    }

    df["interpretation"] = df["emotion"].map(interpretation_map)

    # =========================
    # TOP EMOTION PER FILE
    # =========================
    st.subheader("🏆 Top Emotion per Audio File")

    top_df = df.loc[df.groupby("audio_file")["percentage"].idxmax()]
    st.dataframe(top_df, use_container_width=True)

    # =========================
    # AGGREGATED CHART
    # =========================
    st.subheader("📊 Average Emotion Distribution (All Audios)")

    avg_df = df.groupby("emotion")["percentage"].mean().reset_index()

    fig = px.bar(
        avg_df,
        x="emotion",
        y="percentage",
        color="emotion",
        text="percentage",
        title="Average Emotion Distribution (%)",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    # =========================
    # DETAILED TABLE
    # =========================
    st.subheader("📋 Detailed Emotion Scores (All Files)")
    st.dataframe(df, use_container_width=True)

    # =========================
    # LEGEND
    # =========================
    with st.expander("📘 Emotion Legend"):
        st.markdown("""
        **Calm** – Relaxed, neutral, or steady tone  
        **Happy** – Positive and cheerful emotion  
        **Sad** – Low mood or emotional energy  
        **Angry** – Frustration or irritation  
        **Fearful** – Anxiety or nervousness  
        **Disgust** – Strong dislike or rejection  
        **Surprised** – Sudden emotional reaction  
        """)

    # =========================
    # CSV DOWNLOAD
    # =========================
    st.download_button(
        "📥 Download Emotion Analysis CSV (All Files)",
        df.to_csv(index=False),
        file_name="emotion_analysis_all_files.csv",
        mime="text/csv"
    )

# streamlit 
# transformers 
# torch 
# soundfile 
# librosa 
# pandas 
# plotly 
# numpy
