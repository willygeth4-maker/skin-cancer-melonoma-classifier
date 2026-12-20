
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
        video_base64 = base64.b64encode(video_file.read()).decode("utf-8")

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: transparent;
        }}

        #background-video {{
            position: fixed;
            top: 0;
            left: 0;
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
            background: linear-gradient(
                120deg,
                rgba(255,255,255,0.83),
                rgba(225,229,232,0.72),
                rgba(255,255,255,0.85)
            );
            z-index: -1;
            pointer-events: none;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        [data-testid="stSidebar"] {{
            background: rgba(245,247,248,0.96);
        }}

        .block-container {{
            max-width: 1150px;
            padding-top: 3rem;
            padding-bottom: 3rem;
        }}

        h1 {{
            color: #30383F !important;
            font-size: 46px !important;
            font-weight: 700 !important;
            letter-spacing: -1px;
        }}

        h2 {{
            color: #3C464E !important;
            font-weight: 650 !important;
        }}

        h3, h4 {{
            color: #4A555E !important;
            font-weight: 600 !important;
        }}

        p {{
            color: #59656E !important;
            line-height: 1.8;
        }}

        label {{
            color: #46525B !important;
            font-weight: 500 !important;
        }}

        [data-testid="stCaptionContainer"] {{
            color: #78838C !important;
            letter-spacing: 2px;
            font-size: 12px;
            font-weight: 600;
        }}

        [data-testid="stMetric"] {{
            background: rgba(255,255,255,0.82);
            border: 1px solid rgba(160,170,178,0.3);
            border-radius: 18px;
            padding: 22px;
            box-shadow: 0 8px 25px rgba(45,55,65,0.08);
            backdrop-filter: blur(12px);
        }}

        [data-testid="stMetricLabel"] {{
            color: #68747D !important;
            font-size: 14px !important;
        }}

        [data-testid="stMetricValue"] {{
            color: #303B44 !important;
            font-size: 30px !important;
            font-weight: 650 !important;
        }}

        [data-testid="stFileUploader"] {{
            background: rgba(255,255,255,0.78);
            border: 1px solid rgba(145,155,165,0.35);
            border-radius: 18px;
            padding: 22px;
            box-shadow: 0 8px 25px rgba(45,55,65,0.06);
        }}

        [data-testid="stFileUploader"] section {{
            border: 1px dashed #9BA6AE;
            border-radius: 13px;
            background: rgba(245,247,248,0.65);
        }}

        .stButton > button {{
            background: linear-gradient(135deg, #3D4852, #77838D);
            color: #FFFFFF !important;
            border: 1px solid rgba(255,255,255,0.3);
            border-radius: 13px;
            min-height: 52px;
            font-size: 16px;
            font-weight: 600;
            letter-spacing: 0.5px;
            box-shadow: 0 7px 20px rgba(45,55,65,0.2);
            transition: all 0.3s ease;
        }}

        .stButton > button:hover {{
            background: linear-gradient(135deg, #697680, #A4ADB4);
            transform: translateY(-3px);
            box-shadow: 0 12px 25px rgba(45,55,65,0.25);
            border: 1px solid rgba(255,255,255,0.5);
            color: #FFFFFF !important;
        }}

        [data-testid="stImage"] {{
            border-radius: 18px;
            overflow: hidden;
            box-shadow: 0 8px 25px rgba(45,55,65,0.12);
        }}

        [data-testid="stAlert"] {{
            border-radius: 14px;
            backdrop-filter: blur(8px);
        }}

        [data-testid="stProgressBar"] > div > div {{
            background: linear-gradient(90deg, #77838D, #B5BEC4);
            border-radius: 20px;
        }}

        hr {{
            border-color: rgba(110,120,130,0.2);
            margin-top: 30px;
            margin-bottom: 30px;
        }}

        .welcome-card {{
            background: rgba(255,255,255,0.58);
            border: 1px solid rgba(255,255,255,0.7);
            border-radius: 22px;
            padding: 28px 32px;
            margin: 20px 0 30px 0;
            box-shadow: 0 10px 30px rgba(45,55,65,0.06);
            backdrop-filter: blur(12px);
        }}

        .welcome-card p {{
            font-size: 16px;
            line-height: 1.8;
            color: #56616A !important;
            margin-bottom: 0;
        }}

        .section-label {{
            color: #87929A !important;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 2px;
            text-transform: uppercase;
        }}

        .footer {{
            text-align: center;
            padding: 30px 10px;
            color: #68747D !important;
            font-size: 13px;
            letter-spacing: 2px;
        }}

        footer {{
            visibility: hidden;
        }}
        </style>

        <video autoplay muted loop playsinline id="background-video">
            <source src="data:video/mp4;base64,{video_base64}" type="video/mp4">
        </video>
        """,
        unsafe_allow_html=True
    )

else:
    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #FFFFFF, #E5E9EC);
    }

    h1, h2, h3, h4 {
        color: #30383F !important;
    }

    p, label {
        color: #59656E !important;
    }
    </style>
    """, unsafe_allow_html=True)

    st.warning("Background video not found.")

st.caption("EPSILON AI ACADEMY  /  SKIN HEALTH TECHNOLOGY")
st.title("Your Skin Health Check-up")

st.markdown(
    """
    <div class="welcome-card">
        <p>
        Welcome to your skin health check-up. This application uses
        artificial intelligence and deep learning to analyse an
        uploaded skin lesion image and provide a benign or malignant
        classification.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<p class="section-label">01 — IMAGE ANALYSIS</p>',
    unsafe_allow_html=True
)

st.header("Start Your Skin Check-up")

uploaded_file = st.file_uploader(
    "Choose a skin lesion image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1.1, 0.9], gap="large")

        with col1:
            st.image(
                image,
                caption="Uploaded Skin Image",
                use_container_width=True
            )

        with col2:
            st.subheader("Image Information")
            st.metric("Image Width", f"{image.width} px")
            st.metric("Image Height", f"{image.height} px")
            st.write("Image format: RGB")

            analyze = st.button(
                "Start Skin Analysis",
                use_container_width=True
            )

        if analyze:

            with st.spinner("Analysing your image..."):

                processed_image = image.resize((IMG_SIZE, IMG_SIZE))

                img_array = np.array(processed_image).astype("float32") / 255.0
                img_array = np.expand_dims(img_array, axis=0)

                probability = float(
                    model.predict(img_array, verbose=0).ravel()[0]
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

            st.markdown(
                '<p class="section-label">02 — ANALYSIS REPORT</p>',
                unsafe_allow_html=True
            )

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
                    "Model Score for Predicted Class",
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
    st.info("Upload a skin lesion image to begin your analysis.")

st.divider()

st.markdown(
    '<p class="section-label">03 — MODEL EVALUATION</p>',
    unsafe_allow_html=True
)

st.header("Model Performance")

st.write(
    "Evaluation results of the selected CNN model on the test dataset."
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "85.45%")
col2.metric("Malignant Precision", "81.10%")
col3.metric("Malignant Recall", "88.67%")
col4.metric("ROC-AUC", "93.36%")

st.divider()

st.markdown(
    '<p class="section-label">04 — ABOUT THE PROJECT</p>',
    unsafe_allow_html=True
)

st.header("About This Application")

st.markdown(
    """
    <div class="welcome-card">
        <p>
        This application uses a Convolutional Neural Network (CNN)
        trained to classify skin lesion images into benign and
        malignant categories. The project demonstrates the use of
        deep learning for image classification in healthcare.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.warning(
    "Educational project only. This application is not a medical "
    "diagnostic tool. Its predictions cannot replace professional "
    "medical assessment."
)

st.markdown(
    """
    <div class="footer">
        EPSILON AI ACADEMY
        <br>
        SKIN HEALTH CLASSIFICATION PROJECT
    </div>
    """,
    unsafe_allow_html=True
)
