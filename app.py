
import streamlit as st
import numpy as np
import joblib
import os

from PIL import Image
from skimage.feature import hog

st.set_page_config(
    page_title="Multi-Cancer AI",
    page_icon="🔬",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.markdown("""
<style>
.stApp {
    background: #0b1220;
    color: #f1f5f9;
}
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}
h1, h2, h3, h4, p, label, span,
div[data-testid="stMarkdownContainer"] {
    color: #f1f5f9;
}
.hero {
    background: linear-gradient(120deg, #142b45, #075e63);
    padding: 38px;
    border-radius: 18px;
    border: 1px solid #24566b;
    margin-bottom: 28px;
}
.hero h1 {
    font-size: 36px;
    color: #ffffff;
}
.hero p {
    color: #d5f5f0;
}
.result {
    background: #103b3b;
    border: 1px solid #1c8b7d;
    border-radius: 14px;
    padding: 25px;
    margin-top: 20px;
}
.result h2 {
    color: #5eead4;
    font-size: 27px;
}
div.stButton > button {
    background: #0d9488;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    padding: 12px;
}
div.stButton > button:hover {
    background: #0f766e;
    color: white;
}
[data-testid="stFileUploader"] {
    background: #1c2c42;
    border: 1px dashed #4b7188;
    border-radius: 12px;
    padding: 12px;
}
[data-testid="stMetric"] {
    background: #162235;
    border: 1px solid #2b4058;
    border-radius: 12px;
    padding: 15px;
}
[data-testid="stMetricValue"] {
    color: #5eead4;
}
.small-text {
    color: #b8c7d9;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model = joblib.load(
        os.path.join(BASE_DIR, "passive_aggressive_model.pkl")
    )
    scaler = joblib.load(
        os.path.join(BASE_DIR, "hog_scaler.pkl")
    )
    return model, scaler


model, scaler = load_model()


def preprocess_image(image):
    image = image.convert("L")
    image = image.resize((128, 128))

    image_array = np.array(image)

    features = hog(
        image_array,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features.reshape(1, -1)


# Header
st.markdown("""
<div class="hero">
    <h1>🔬 Multi-Cancer Image Classification</h1>
    <p>Medical image classification powered by machine learning</p>
</div>
""", unsafe_allow_html=True)


st.markdown("## Image Analysis")
st.markdown(
    '<p class="small-text">Upload an image to classify it into one of the supported image categories.</p>',
    unsafe_allow_html=True
)

left, right = st.columns([1, 1], gap="large")


with left:
    st.markdown("### 📁 Upload Image")

    uploaded_file = st.file_uploader(
        "Select an image",
        type=["jpg", "jpeg", "png"]
    )

    image = None

    if uploaded_file:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(
                image,
                caption="Uploaded image",
                use_container_width=True
            )
        except Exception:
            st.error("Unable to open this image.")


with right:
    st.markdown("### 🧠 Prediction")

    if image is not None:
        if st.button("Analyze Image", use_container_width=True):
            try:
                with st.spinner("Analyzing image..."):
                    features = preprocess_image(image)
                    scaled_features = scaler.transform(features)
                    prediction = model.predict(scaled_features)[0]

                st.markdown(
                    f"""
                    <div class="result">
                        <p class="small-text">PREDICTED CATEGORY</p>
                        <h2>{prediction}</h2>
                        <p class="small-text">Image classification completed.</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            except Exception as error:
                st.error(f"Prediction failed: {error}")
    else:
        st.markdown(
            '<p class="small-text">Upload an image to generate a prediction.</p>',
            unsafe_allow_html=True
        )


st.markdown("---")
st.markdown("### Model Performance")

a, b, c = st.columns(3)
a.metric("Test Accuracy", "84.73%")
b.metric("Categories", "4")
c.metric("Training Images", "1,892")

st.markdown("---")
st.caption(
    "Model: Passive Aggressive Classifier | Feature extraction: HOG | "
    "Not intended for clinical diagnosis."
)
