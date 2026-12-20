
import streamlit as st
import numpy as np
import os
import base64
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Skin Health Check-up",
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

if not os.path.exists(MODEL_PATH):
    st.error("Trained model file not found.")
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

if os.path.exists(VIDEO_PATH):
    with open(VIDEO_PATH, "rb") as video_file:
        video_base64 = base64.b64encode(
            video_file.read()
        ).decode("utf-8")

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: transparent;
        }}

        #background-video {{
            position: fixed;
            right: 0;
            bottom: 0;
            min-width: 100%;
            min-height: 100%;
            width: 100%;
            height: 100%;
            object-fit: cover;
            z-index: -2;
            pointer-events: none;
        }}

        .stApp::before {{
            content: "";
            position: fixed;
            inset: 0;
            background: rgba(247, 245, 240, 0.82);
            z-index: -1;
            pointer-events: none;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        [data-testid="stSidebar"] {{
            background-color: rgba(245, 242, 235, 0.95);
        }}

        .block-container {{
            padding-top: 2rem;
        }}

        h1, h2, h3, h4, p, label, span {{
            color: #263746;
        }}

        [data-testid="stMetric"] {{
            background: rgba(255, 255, 255, 0.92);
            padding: 22px;
            border-radius: 12px;
            border: 1px solid #DED8CE;
        }}

        [data-testid="stMetricLabel"] {{
            color: #596773 !important;
            font-size: 17px !important;
        }}

        [data-testid="stMetricValue"] {{
            color: #263746 !important;
            font-size: 38px !important;
            font-weight: bold !important;
        }}

        [data-testid="stFileUploader"] {{
            background: rgba(255,255,255,0.92);
            padding: 18px;
            border-radius: 12px;
            border: 1px solid #DED8CE;
        }}

        .stButton > button {{
            background-color: #A99C8B;
            color: white;
            border-radius: 8px;
            border: none;
            height: 48px;
            font-size: 17px;
            font-weight: bold;
        }}

        .stButton > button:hover {{
            background-color: #897B6B;
            color: white;
        }}
        </style>

        <video autoplay muted loop playsinline id="background-video">
            <source src="data:video/mp4;base64,{video_base64}"
                    type="video/mp4">
        </video>
        """,
        unsafe_allow_html=True
    )

else:
    st.markdown("""
    <style>
    .stApp {
        background-color: #F2F0EB;
    }

    h1, h2, h3, h4, p, label, span {
        color: #263746;
    }
    </style>
    """, unsafe_allow_html=True)

    st.warning("Background video not found.")

st.title("Your Skin Health Check-up")
st.caption("AI-Powered Skin Lesion Classification")

st.markdown(
    """
    Welcome to your skin health check-up.

    Upload an image of a skin lesion to receive an AI-generated
    classification using our trained deep learning model.
    """
)

st.divider()

st.header("Start Your Skin Check-up")

uploaded_file = st.file_uploader(
    "Upload your skin lesion image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Uploaded Skin Image",
                use_container_width=True
            )

        with col2:
            st.subheader("Image Information")
            st.write(f"Width: {image.width} pixels")
            st.write(f"Height: {image.height} pixels")
            st.write("Color format: RGB")

            analyze = st.button(
                "Start Skin Analysis",
                use_container_width=True
            )

        if analyze:

            with st.spinner("Analyzing your image..."):

                processed_image = image.resize(
                    (IMG_SIZE, IMG_SIZE)
                )

                img_array = np.array(
                    processed_image
                ).astype("float32") / 255.0

                img_array = np.expand_dims(
                    img_array,
                    axis=0
                )

                probability = float(
                    model.predict(
                        img_array,
                        verbose=0
                    ).ravel()[0]
                )

                prediction = (
                    "Malignant"
                    if probability >= THRESHOLD
                    else "Benign"
                )

                prediction_score = (
                    probability
                    if prediction == "Malignant"
                    else 1 - probability
                ) * 100

            st.divider()

            st.header("Skin Analysis Results")

            st.metric(
                label="Model Prediction",
                value=prediction
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Malignant Probability",
                    f"{probability * 100:.2f}%"
                )

            with col2:
                st.metric(
                    "Prediction Score",
                    f"{prediction_score:.2f}%"
                )

            st.write("Malignant probability")
            st.progress(probability)

            if prediction == "Malignant":
                st.error(
                    "The model classified this image as malignant. "
                    "Please seek assessment from a qualified dermatologist."
                )
            else:
                st.success(
                    "The model classified this image as benign. "
                    "This result does not rule out skin cancer."
                )

    except Exception as e:
        st.error(f"Could not process image: {e}")

else:
    st.info("Please upload a skin lesion image to begin.")

st.divider()

st.header("Model Performance")

st.write(
    "Evaluation results of the selected CNN model "
    "on the test dataset."
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "85.45%")
col2.metric("Malignant Precision", "81.10%")
col3.metric("Malignant Recall", "88.67%")
col4.metric("ROC-AUC", "93.36%")

st.divider()

st.header("About This Application")

st.write(
    """
    This application uses a Convolutional Neural Network (CNN)
    trained to classify skin lesion images into benign and
    malignant categories.
    """
)

st.warning(
    "This application is an educational AI project, not a medical "
    "diagnostic tool. Model predictions are not medical diagnoses "
    "and cannot replace professional assessment."
)

st.divider()

st.markdown(
    
    """
    <div style="text-align:center; padding:20px;">
        <p style="color:#596773; font-size:16px;">
            Epsilon AI Academy
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
