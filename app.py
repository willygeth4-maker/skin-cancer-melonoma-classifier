
import streamlit as st
import numpy as np
import os
import base64
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Skin Health Check-up",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "final_skin_cancer_model.keras")
VIDEO_PATH = os.path.join(BASE_DIR, "background.mp4")

IMG_SIZE = 128
THRESHOLD = 0.5

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

if os.path.exists(VIDEO_PATH):
    with open(VIDEO_PATH, "rb") as video_file:
        video_base64 = base64.b64encode(video_file.read()).decode()

    st.markdown(
        f"""
        <video autoplay muted loop playsinline id="background-video">
            <source src="data:video/mp4;base64,{video_base64}" type="video/mp4">
        </video>
        """,
        unsafe_allow_html=True
    )

st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"],
    [data-testid="stMain"], [data-testid="stMainBlockContainer"],
    .stApp {
        background: transparent !important;
    }

    #background-video {
        position: fixed;
        top: 0;
        left: 0;
        width: 100vw;
        height: 100vh;
        object-fit: cover;
        z-index: -1;
        pointer-events: none;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    [data-testid="stToolbar"] {
        display: none;
    }

    [data-testid="stSidebar"] {
        display: none;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    h1 {
        color: #FFFFFF !important;
        font-size: 46px !important;
        font-weight: 750 !important;
        letter-spacing: -1px;
        text-shadow: 0 2px 12px rgba(0,0,0,0.55);
    }

    h2 {
        color: #FFFFFF !important;
        font-weight: 650 !important;
        text-shadow: 0 2px 8px rgba(0,0,0,0.55);
    }

    h3, h4 {
        color: #FFFFFF !important;
        font-weight: 600 !important;
        text-shadow: 0 2px 8px rgba(0,0,0,0.55);
    }

    p, label, .stMarkdown {
        color: #FFFFFF !important;
        text-shadow: 0 1px 6px rgba(0,0,0,0.65);
    }

    [data-testid="stCaptionContainer"] {
        color: #FFFFFF !important;
        letter-spacing: 2px;
        font-size: 12px;
        font-weight: 600;
        text-shadow: 0 1px 6px rgba(0,0,0,0.7);
    }
[data-testid="stMetric"] {
    background: rgba(0, 0, 0, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.2);
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.25);
        }

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    text-shadow: none !important;
}

    [data-testid="stFileUploader"] {
        background: rgba(255,255,255,0.88);
        border: 1px solid rgba(255,255,255,0.8);
        border-radius: 18px;
        padding: 20px;
    }

    [data-testid="stFileUploader"] * {
        color: #30383F !important;
        text-shadow: none !important;
    }

    [data-testid="stImage"] {
        border-radius: 18px;
        overflow: hidden;
    }

    .stButton > button {
        background: linear-gradient(135deg, #FFFFFF, #DCE1E5);
        color: #30383F !important;
        border: 1px solid rgba(255,255,255,0.9);
        border-radius: 30px;
        padding: 0.7rem 2rem;
        font-size: 16px;
        font-weight: 700;
        transition: all 0.3s ease;
        box-shadow: 0 5px 18px rgba(0,0,0,0.2);
    }

    .stButton > button:hover {
        background: #FFFFFF;
        color: #202A31 !important;
        transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(0,0,0,0.25);
        border: 1px solid #FFFFFF;
    }

    .welcome-card {
        background: rgba(255,255,255,0.88);
        border: 1px solid rgba(255,255,255,0.75);
        border-radius: 22px;
        padding: 25px 30px;
        margin-bottom: 25px;
        box-shadow: 0 5px 22px rgba(0,0,0,0.13);
    }

    .welcome-card h3 {
        color: #30383F !important;
        text-shadow: none !important;
    }

    .welcome-card p {
        color: #59656E !important;
        text-shadow: none !important;
    }

    .section-label {
        color: #FFFFFF !important;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        text-shadow: 0 2px 7px rgba(0,0,0,0.7);
    }

    .result-card {
        background: rgba(255,255,255,0.9);
        border: 1px solid rgba(255,255,255,0.8);
        border-radius: 20px;
        padding: 25px;
        margin-top: 15px;
        box-shadow: 0 5px 22px rgba(0,0,0,0.15);
    }

    .result-card h2,
    .result-card h3,
    .result-card p {
        color: #30383F !important;
        text-shadow: none !important;
    }

    .footer {
        text-align: center;
        color: #FFFFFF !important;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 2px;
        margin-top: 55px;
        text-shadow: 0 2px 8px rgba(0,0,0,0.7);
    }

    .stProgress > div > div > div > div {
        background-color: #667783;
    }

    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div style="text-align:center; padding:20px 0 15px 0;">
        <div class="section-label">SKIN HEALTH ANALYSIS</div>
        <h1>Skin Health Check-up</h1>
        <p style="font-size:17px;">
            AI-powered skin lesion classification
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="welcome-card">
        <h3>Welcome to Skin Health Check-up</h3>
        <p>
            Upload an image of a skin lesion to receive an AI-generated
            classification indicating whether the image is predicted
            as Benign or Malignant.
        </p>
        <p>
            This application is an educational machine learning project
            and is not a medical diagnosis.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-label">01 — UPLOAD YOUR IMAGE</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a skin lesion image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown(
            '<div class="section-label">UPLOADED IMAGE</div>',
            unsafe_allow_html=True
        )
        st.image(image, use_container_width=True)

    with col2:
        st.markdown(
            '<div class="section-label">IMAGE INFORMATION</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="welcome-card">
                <p><b>File name:</b> {uploaded_file.name}</p>
                <p><b>Image width:</b> {image.width} pixels</p>
                <p><b>Image height:</b> {image.height} pixels</p>
                <p><b>Image format:</b> {image.format or "RGB"}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    if st.button("Start Skin Analysis", use_container_width=True):

        with st.spinner("Analyzing your image..."):

            resized_image = image.resize((IMG_SIZE, IMG_SIZE))
            image_array = np.array(resized_image, dtype=np.float32) / 255.0
            image_array = np.expand_dims(image_array, axis=0)

            prediction = model.predict(image_array, verbose=0)
            malignant_probability = float(np.squeeze(prediction))

            if malignant_probability >= THRESHOLD:
                predicted_class = "Malignant"
                predicted_score = malignant_probability
            else:
                predicted_class = "Benign"
                predicted_score = 1 - malignant_probability

        st.markdown("---")

        st.markdown(
            '<div class="section-label">02 — ANALYSIS RESULTS</div>',
            unsafe_allow_html=True
        )

        if predicted_class == "Malignant":
            st.error("The model predicted: Malignant")
        else:
            st.success("The model predicted: Benign")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Malignant Probability",
                f"{malignant_probability * 100:.2f}%"
            )

        with result_col2:
            st.metric(
                "Model Score for Predicted Class",
                f"{predicted_score * 100:.2f}%"
            )

        st.progress(malignant_probability)

        if predicted_class == "Malignant":
            st.warning(
                "The model identified patterns associated with the "
                "malignant class. This result is not a diagnosis. "
                "Please consult a qualified dermatologist for professional assessment."
            )
        else:
            st.info(
                "The model classified this image as benign. "
                "This result does not rule out skin cancer. "
                "Consult a dermatologist if you have concerns or notice changes."
            )

        st.markdown(
            """
            <div class="result-card">
                <h3>Important Medical Notice</h3>
                <p>
                    This application is designed for educational and
                    research purposes. Its predictions should not be
                    used as a substitute for professional medical
                    examination, diagnosis, or treatment.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown("---")

st.markdown(
    '<div class="section-label">03 — MODEL PERFORMANCE</div>',
    unsafe_allow_html=True
)

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric("Accuracy", "85.45%")
metric2.metric("Malignant Precision", "81.10%")
metric3.metric("Malignant Recall", "88.67%")
metric4.metric("ROC-AUC", "93.36%")

st.markdown(
    """
    <div class="footer">
        EPSILON AI ACADEMY
        <br><br>
        SKIN HEALTH CLASSIFICATION PROJECT
    </div>
    """,
    unsafe_allow_html=True
)
