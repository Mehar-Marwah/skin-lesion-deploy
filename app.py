import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import io

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Skin Lesion Classification",
    page_icon="🔬",
    layout="wide"
)

st.title("Skin Lesion Classification")
st.caption("MobileNetV2 | HAM10000 | Educational Project")

CLASS_CODES = [
    "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"
]

CLASS_NAMES = {
    "akiec": "Actinic Keratoses / Intraepithelial Carcinoma",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis-like Lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions"
}

BASE_DIR = Path(__file__).resolve().parent


def find_model(filename):
    locations = [
        BASE_DIR / filename,
        BASE_DIR / "models" / filename,
        BASE_DIR / "HAM10000" / filename
    ]

    for path in locations:
        if path.is_file():
            return path

    raise FileNotFoundError(
        f"Missing model file: {filename}"
    )


@st.cache_resource
def load_models():
    import tensorflow as tf

    equal_path = find_model(
        "mobilenetv2_equal_weights.keras"
    )

    weighted_path = find_model(
        "mobilenetv2_class_weights.keras"
    )

    equal_model = tf.keras.models.load_model(
        str(equal_path),
        compile=False
    )

    weighted_model = tf.keras.models.load_model(
        str(weighted_path),
        compile=False
    )

    return equal_model, weighted_model


def prepare_image(image):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = image.resize(
        (224, 224),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(image, dtype=np.float32)
    batch = np.expand_dims(array, axis=0)

    return batch


def predict_image(image):
    batch = prepare_image(image)

    model_1, model_2 = load_models()

    scores_1 = np.asarray(
        model_1(batch, training=False)
    )[0]

    scores_2 = np.asarray(
        model_2(batch, training=False)
    )[0]

    return scores_1, scores_2


def display_prediction(title, scores):
    st.subheader(title)

    if scores.shape != (7,):
        st.error("Unexpected model output shape.")
        return

    index = int(np.argmax(scores))
    code = CLASS_CODES[index]

    st.write("Predicted category")
    st.info(CLASS_NAMES[code])

    st.write(f"Class code: **{code}**")
    st.write(
        f"Model output score: **{scores[index]:.2%}**"
    )

    chart_data = pd.DataFrame({
        "Category": CLASS_CODES,
        "Score": scores.astype(float)
    }).set_index("Category")

    st.bar_chart(chart_data)


st.sidebar.header("Project Information")
st.sidebar.write("Dataset: HAM10000")
st.sidebar.write("Architecture: MobileNetV2")
st.sidebar.write("Classes: 7")

st.sidebar.divider()
st.sidebar.write(
    "For educational use only. "
    "This application cannot diagnose skin conditions."
)

st.header("Upload Skin Lesion Image")
st.write("Choose a dermoscopic JPG or PNG image.")

uploaded = st.file_uploader(
    "Select an image",
    type=["jpg", "jpeg", "png"]
)

image = None

if uploaded is not None:
    if uploaded.size > 10 * 1024 * 1024:
        st.error("Please upload an image below 10 MB.")
    else:
        try:
            image = Image.open(
                io.BytesIO(uploaded.getvalue())
            )
            image.load()
            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
        except Exception:
            st.error("Could not read this image.")
            image = None

if image is not None:
    st.image(
        image,
        caption="Uploaded image",
        width=300
    )

    if st.button("Classify Image", type="primary"):
        try:
            with st.spinner("Loading models and predicting..."):
                scores_1, scores_2 = predict_image(image)

            st.divider()
            st.header("Model Results")

            col1, col2 = st.columns(2)

            with col1:
                display_prediction(
                    "Model 1 - Equal Weights",
                    scores_1
                )

            with col2:
                display_prediction(
                    "Model 2 - Class Weights",
                    scores_2
                )

        except Exception as e:
            st.error("Model processing failed.")
            st.exception(e)

st.divider()

st.caption(
    "Educational project using HAM10000. "
    "Model scores are not a medical diagnosis."
)
