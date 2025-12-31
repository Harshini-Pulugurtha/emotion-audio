import streamlit as st
import pandas as pd
import plotly.express as px
import soundfile as sf
import numpy as np
import tempfile
from transformers import pipeline

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Speech Emotion Recognition",
    layout="wide"
)

st.title("🎧 Speech Emotion Recognition Dashboard")
st.caption("AI-powered emotion analysis from audio recordings")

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
def load_audio(uploaded_file, target_sr=16000):
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        temp_path = tmp.name

    audio, sample_rate = sf.read(temp_path)

    # Convert stereo to mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Resample if needed
    if sample_rate != target_sr:
        import librosa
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

    total_score = sum(p["score"] for p in preds)

    results = []
    for p in preds:
        label = p["label"].lower()
        if label == "neutral":
            label = "calm"

        results.append({
            "emotion": label.capitalize(),
            "percentage": round((p["score"] / total_score) * 100, 2)
        })

    return results

# =========================
# FILE UPLOAD
# =========================
uploaded_file = st.file_uploader(
    "Upload an audio file (.wav, .mp3, .flac, .m4a, .ogg)",
    type=["wav", "mp3", "flac", "m4a", "ogg"]
)

if uploaded_file:
    st.audio(uploaded_file)

    st.success(
        "Audio uploaded successfully. "
        "Audio is processed directly using PyTorch (no FFmpeg required)."
    )

    # Load audio
    audio_array, sr = load_audio(uploaded_file)

    # Extract emotions
    emotions = get_emotions(audio_array, sr)

    # =========================
    # CREATE DATAFRAME
    # =========================
    df = pd.DataFrame(emotions)

    df["audio_file"] = uploaded_file.name
    df["original_format"] = uploaded_file.name.split(".")[-1]
    df["rank"] = df["percentage"].rank(ascending=False).astype(int)

    interpretation_map = {
        "Calm": "Relaxed and steady speech",
        "Happy": "Positive and joyful tone",
        "Sad": "Low emotional energy or sadness",
        "Angry": "Frustration or irritation detected",
        "Fearful": "Signs of anxiety or nervousness",
        "Disgust": "Strong dislike or rejection",
        "Surprised": "Sudden emotional reaction"
    }

    df["interpretation"] = df["emotion"].map(interpretation_map)

    df = df[
        [
            "audio_file",
            "original_format",
            "emotion",
            "percentage",
            "rank",
            "interpretation"
        ]
    ]

    # =========================
    # TOP EMOTION
    # =========================
    top_emotion = df.sort_values("percentage", ascending=False).iloc[0]

    st.metric(
        "Top Detected Emotion",
        top_emotion["emotion"],
        f"{top_emotion['percentage']}%"
    )

    st.info(
        f"The dominant emotional tone of the speaker appears to be "
        f"**{top_emotion['emotion']}**, based on acoustic features such as "
        "pitch, intensity, and energy."
    )

    # =========================
    # VISUALIZATION
    # =========================
    st.subheader("📊 Emotion Distribution")

    bar_fig = px.bar(
        df,
        x="emotion",
        y="percentage",
        color="emotion",
        text="percentage",
        title="Emotion Distribution (%)",
        template="plotly_white"
    )

    bar_fig.update_layout(
        xaxis_title="Emotion",
        yaxis_title="Percentage"
    )

    st.plotly_chart(bar_fig, use_container_width=True)

    pie_fig = px.pie(
        df,
        names="emotion",
        values="percentage",
        title="Overall Emotion Composition",
        template="plotly_white"
    )

    st.plotly_chart(pie_fig, use_container_width=True)

    # =========================
    # TABLE VIEW
    # =========================
    st.subheader("📋 Detailed Emotion Scores")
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
        "📥 Download Emotion Analysis CSV",
        df.to_csv(index=False),
        file_name="emotion_analysis.csv",
        mime="text/csv"
    )
