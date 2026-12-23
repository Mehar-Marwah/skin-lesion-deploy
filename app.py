from pathlib import Path
from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image, ImageOps


APP_FOLDER = Path(__file__).resolve().parent
MODEL_FOLDER = APP_FOLDER / "models"

MODELS = {
    "Equal class weights": MODEL_FOLDER / "mobilenetv2_equal_weights.keras",
    "Class weighted": MODEL_FOLDER / "mobilenetv2_class_weights.keras",
}

CLASS_CODES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_NAMES = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}


@st.cache_resource
def load_model(model_path):
    import tensorflow as tf
    return tf.keras.models.load_model(model_path, compile=False)


def prepare_image(image_bytes):
    image = Image.open(BytesIO(image_bytes))
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize((224, 224))
    return np.asarray(image, dtype=np.float32)[None, ...]


st.set_page_config(
    page_title="Skin Lesion Classification Study",
    page_icon="🔬",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #edf7ff 0%, #f8fbff 55%, #fffdf7 100%);
        color: #18334a;
    }
    [data-testid="stHeader"] {
        background: rgba(237, 247, 255, 0.85);
    }
    h1, h2, h3 {
        color: #173b59 !important;
    }
    .hero {
        background: linear-gradient(120deg, #d8efff, #ffffff);
        border: 1px solid #c4e2f4;
        border-radius: 22px;
        padding: 28px 32px;
        margin: 10px 0 22px 0;
        box-shadow: 0 8px 24px rgba(38, 91, 125, 0.08);
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 750;
        color: #173b59;
        margin-bottom: 8px;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #49677d;
        margin: 0;
    }
    .gold-line {
        height: 4px;
        width: 72px;
        background: #d6a83b;
        border-radius: 8px;
        margin: 14px 0;
    }
    div[data-testid="stFileUploader"] {
        background: #ffffff;
        border: 1px dashed #9bc9e3;
        border-radius: 16px;
        padding: 12px;
    }
    div.stButton > button {
        background: #d6a83b;
        color: #17334a;
        border: 0;
        border-radius: 12px;
        padding: 0.65rem 1.3rem;
        font-weight: 700;
    }
    div.stButton > button:hover {
        background: #c5962e;
        color: #ffffff;
        border: 0;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #d8eaf5;
        border-left: 5px solid #d6a83b;
        padding: 16px;
        border-radius: 14px;
    }
    .small-note {
        color: #587184;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">Skin Lesion Classification Study</div>
        <div class="gold-line"></div>
        <p class="hero-subtitle">
            Explore your HAM10000 MobileNetV2 models with a dermoscopic image.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Educational project only. This model cannot diagnose or rule out skin cancer. "
    "Please consult a qualified clinician about any concerning skin lesion."
)

left, right = st.columns([1, 1.4], gap="large")

with left:
    st.subheader("1. Choose a model")
    model_choice = st.radio(
        "Prediction models",
        ["Both models", *MODELS.keys()],
    )

    st.subheader("2. Upload an image")
    uploaded_file = st.file_uploader(
        "Choose a dermoscopic image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG and PNG.",
    )

    st.markdown(
        '<p class="small-note">The image is resized to 224 × 224 pixels, '
        "matching the model input size.</p>",
        unsafe_allow_html=True,
    )

with right:
    st.subheader("Image preview")
    if uploaded_file:
        image_bytes = uploaded_file.getvalue()
        st.image(
            image_bytes,
            caption="Uploaded dermoscopic image",
            use_container_width=True,
        )
    else:
        st.info("Your uploaded image preview will appear here.")

if uploaded_file:
    if st.button("Run classification", type="primary"):
        try:
            image_batch = prepare_image(uploaded_file.getvalue())

            if model_choice == "Both models":
                selected_models = list(MODELS.items())
            else:
                selected_models = [(model_choice, MODELS[model_choice])]

            st.subheader("Model results")
            result_columns = st.columns(len(selected_models), gap="large")

            for column, (model_name, model_path) in zip(
                result_columns, selected_models
            ):
                if not model_path.exists():
                    column.error(
                        f"Missing model file: {model_path.name}. "
                        "Check that it is inside the models folder."
                    )
                    continue

                model = load_model(str(model_path))
                scores = model(image_batch, training=False).numpy()[0]
                sorted_indexes = np.argsort(scores)[::-1]
                best_index = int(sorted_indexes[0])
                best_code = CLASS_CODES[best_index]

                with column:
                    st.markdown(f"### {model_name}")
                    st.metric(
                        "Top model category",
                        CLASS_NAMES[best_code],
                        f"{scores[best_index]:.1%} model score",
                    )

                    st.markdown("**Top three model outputs**")
                    for index in sorted_indexes[:3]:
                        code = CLASS_CODES[int(index)]
                        st.write(f"{CLASS_NAMES[code]} — {scores[index]:.1%}")
                        st.progress(float(scores[index]))

        except Exception as error:
            st.error(f"Could not process the image: {error}")

st.markdown("---")
st.caption(
    "A model score is not a medical diagnosis or a person's probability of having a disease."
)