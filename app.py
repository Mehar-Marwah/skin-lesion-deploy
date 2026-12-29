import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
from io import BytesIO

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Skin Lesion AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# PROFESSIONAL UI DESIGN
# --------------------------------------------------

st.markdown("""
<style>

[data-testid="stAppViewContainer"] {
    background: linear-gradient(
        135deg,
        #F3F8FC 0%,
        #FFFFFF 55%,
        #E9F5F5 100%
    );
}

[data-testid="stSidebar"] {
    background: #12304A;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

.hero {
    background: linear-gradient(
        120deg,
        #102A43,
        #145A70,
        #087F8C
    );
    padding: 36px;
    border-radius: 22px;
    color: white;
    margin-bottom: 24px;
    box-shadow: 0 8px 24px rgba(18,48,74,0.16);
}

.hero-tag {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
    color: #9DE5DD;
}

.hero-title {
    font-size: clamp(30px, 4vw, 48px);
    font-weight: 800;
    color: white;
    margin: 12px 0;
    line-height: 1.2;
}

.hero-description {
    color: #D6F1F5;
    font-size: 17px;
    line-height: 1.6;
}

.stat-card {
    background: white;
    border: 1px solid #D7E7EE;
    border-radius: 16px;
    padding: 20px;
    text-align: center;
    box-shadow: 0 3px 10px rgba(18,48,74,0.06);
}

.stat-number {
    font-size: 32px;
    font-weight: 800;
    color: #087F8C;
}

.stat-label {
    font-size: 14px;
    color: #486581;
}

.section-heading {
    font-size: 24px;
    font-weight: 700;
    color: #12304A;
    margin-top: 24px;
    margin-bottom: 8px;
}

.result-card {
    background: #E5F5F2;
    border: 1px solid #A4D8D1;
    border-left: 6px solid #087F8C;
    border-radius: 15px;
    padding: 20px;
    margin: 12px 0;
}

.result-label {
    color: #456579;
    font-size: 13px;
    font-weight: 600;
}

.result-name {
    font-size: 21px;
    font-weight: 750;
    color: #12304A;
    margin: 8px 0;
}

.result-score {
    font-size: 16px;
    color: #087F8C;
    font-weight: 600;
}

[data-testid="stFileUploader"] {
    border: 1px dashed #75AEB9;
    background: #FFFFFF;
    border-radius: 16px;
    padding: 14px;
}

.stButton > button {
    border-radius: 12px;
    font-weight: 700;
    min-height: 46px;
}

.stButton > button[kind="primary"] {
    background: #087F8C;
    color: white;
    border: none;
}

.stButton > button[kind="primary"]:hover {
    background: #096574;
    color: white;
}

.footer {
    background: #E7F0F5;
    color: #36566B;
    border-radius: 12px;
    padding: 16px;
    font-size: 13px;
    line-height: 1.6;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# CLASS INFORMATION
# --------------------------------------------------

CLASS_CODES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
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

# --------------------------------------------------
# MODEL FILES
# --------------------------------------------------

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
        f"Model file not found: {filename}"
    )


@st.cache_resource
def load_models():

    import tensorflow as tf

    equal_path = find_model(
        "mobilenetv2_equal_weights.keras"
    )

    class_path = find_model(
        "mobilenetv2_class_weights.keras"
    )

    model_1 = tf.keras.models.load_model(
        str(equal_path),
        compile=False
    )

    model_2 = tf.keras.models.load_model(
        str(class_path),
        compile=False
    )

    return model_1, model_2

# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def prepare_image(image):

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    image = image.resize(
        (224, 224),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(
        image,
        dtype=np.float32
    )

    # Pixel rescaling occurs inside the saved model.
    return np.expand_dims(array, axis=0)

# --------------------------------------------------
# MODEL PREDICTION
# --------------------------------------------------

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

# --------------------------------------------------
# PREDICTION DISPLAY
# --------------------------------------------------

def display_prediction(title, scores):

    st.subheader(title)

    if scores.shape != (7,):
        st.error("Unexpected model output shape.")
        return

    if not np.all(np.isfinite(scores)):
        st.error("The model returned invalid scores.")
        return

    index = int(np.argmax(scores))

    code = CLASS_CODES[index]
    name = CLASS_NAMES[code]
    score = float(scores[index])

    st.markdown(f"""
    <div class="result-card">

        <div class="result-label">
            PREDICTED CATEGORY
        </div>

        <div class="result-name">
            {name}
        </div>

        <div class="result-score">
            Model output score: {score:.2%}
        </div>

    </div>
    """, unsafe_allow_html=True)

    st.caption(f"Class code: {code}")

    st.progress(
        float(np.clip(score, 0.0, 1.0))
    )

    st.markdown("#### Category Score Distribution")

    chart_data = pd.DataFrame({
        "Category": CLASS_CODES,
        "Score": scores.astype(float)
    })

    chart_data = chart_data.set_index("Category")

    st.bar_chart(chart_data)

    with st.expander("View all category scores"):

        table = pd.DataFrame({
            "Category": [
                CLASS_NAMES[c] for c in CLASS_CODES
            ],
            "Score (%)": np.round(
                scores * 100, 2
            )
        })

        st.dataframe(
            table,
            hide_index=True
        )

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🔬 Skin Lesion AI")

    st.caption("Medical Image Classification Research")

    st.divider()

    st.subheader("Project Information")

    st.write("**Dataset**")
    st.write("HAM10000")

    st.write("**Architecture**")
    st.write("MobileNetV2")

    st.write("**Classification**")
    st.write("7 Skin Lesion Categories")

    st.divider()

    st.subheader("Models")

    st.write("**Model 1**")
    st.write("MobileNetV2 · Equal Weights")

    st.write("**Model 2**")
    st.write("MobileNetV2 · Class Weights")

    st.divider()

    st.subheader("Lesion Categories")

    for code in CLASS_CODES:
        st.write(
            f"**{code}** — {CLASS_NAMES[code]}"
        )

    st.divider()

    st.caption(
        "Academic research and educational use."
    )

# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">

    <div class="hero-tag">
        MEDICAL AI RESEARCH
    </div>

    <div class="hero-title">
        Skin Lesion Classification
    </div>

    <div class="hero-description">
        Explore deep learning-based dermoscopic image
        classification using two MobileNetV2 models
        trained on the HAM10000 dataset.
    </div>

</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# PROJECT STATISTICS
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">10,015</div>
        <div class="stat-label">Dataset Images</div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">7</div>
        <div class="stat-label">Lesion Categories</div>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">2</div>
        <div class="stat-label">Models Compared</div>
    </div>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.markdown("""
<div class="section-heading">
    01 · Upload Dermoscopic Image
</div>
""", unsafe_allow_html=True)

st.write(
    "Upload a dermoscopic image in JPG, JPEG or PNG format."
)

uploaded = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

image = None

if uploaded is not None:

    if uploaded.size > 10 * 1024 * 1024:

        st.error(
            "Please upload an image smaller than 10 MB."
        )

    else:

        try:

            image = Image.open(
                BytesIO(uploaded.getvalue())
            )

            image.load()

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

        except Exception:

            st.error(
                "The image could not be read. "
                "Please choose another file."
            )

            image = None

# --------------------------------------------------
# IMAGE PREVIEW AND CLASSIFICATION
# --------------------------------------------------

if image is not None:

    st.markdown("""
    <div class="section-heading">
        02 · Image Preview
    </div>
    """, unsafe_allow_html=True)

    preview_col, info_col = st.columns([1, 2])

    with preview_col:

        st.image(
            image,
            caption="Uploaded dermoscopic image",
            width=300
        )

    with info_col:

        st.write("### Image Information")

        st.write(
            f"**Filename:** {uploaded.name}"
        )

        st.write(
            f"**Width:** {image.width} pixels"
        )

        st.write(
            f"**Height:** {image.height} pixels"
        )

        st.write(
            "**Model input:** 224 × 224 pixels"
        )

        st.write(
            "**Models:** MobileNetV2 Equal and Class Weights"
        )

    classify = st.button(
        "Classify Image",
        type="primary"
    )

    if classify:

        try:

            with st.spinner(
                "Loading models and processing image..."
            ):

                scores_1, scores_2 = predict_image(
                    image
                )

            st.divider()

            st.markdown("""
            <div class="section-heading">
                03 · Model Prediction Comparison
            </div>
            """, unsafe_allow_html=True)

            st.caption(
                "Both models analyse the same uploaded image."
            )

            result1, result2 = st.columns(2)

            with result1:

                display_prediction(
                    "Model 1 · Equal Weights",
                    scores_1
                )

            with result2:

                display_prediction(
                    "Model 2 · Class Weights",
                    scores_2
                )

            code_1 = CLASS_CODES[
                int(np.argmax(scores_1))
            ]

            code_2 = CLASS_CODES[
                int(np.argmax(scores_2))
            ]

            st.divider()

            st.subheader("Model Agreement")

            if code_1 == code_2:

                st.info(
                    "Both models predicted the same category."
                )

            else:

                st.warning(
                    "The two models predicted different categories."
                )

        except Exception as e:

            st.error(
                "Model processing failed."
            )

            with st.expander(
                "Technical error details"
            ):

                st.exception(e)

# --------------------------------------------------
# EMPTY STATE
# --------------------------------------------------

else:

    st.info(
        "Upload an image to begin comparing the two models."
    )

# --------------------------------------------------
# PROJECT WORKFLOW
# --------------------------------------------------

st.divider()

st.markdown("""
<div class="section-heading">
    How the System Works
</div>
""", unsafe_allow_html=True)

workflow1, workflow2, workflow3, workflow4 = st.columns(4)

with workflow1:

    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">01</div>
        <div class="stat-label">
            Upload Image
        </div>
    </div>
    """, unsafe_allow_html=True)

with workflow2:

    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">02</div>
        <div class="stat-label">
            Preprocess Image
        </div>
    </div>
    """, unsafe_allow_html=True)

with workflow3:

    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">03</div>
        <div class="stat-label">
            MobileNetV2 Analysis
        </div>
    </div>
    """, unsafe_allow_html=True)

with workflow4:

    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">04</div>
        <div class="stat-label">
            Compare Predictions
        </div>
    </div>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.divider()

st.markdown("""
<div class="footer">

    <b>Educational Research Disclaimer</b><br>

    This application is an academic deep learning project
    based on the HAM10000 dataset. Model output scores
    are not confirmed probabilities of disease.
    Predictions may be incorrect and must not be used
    for medical diagnosis or treatment decisions.
    Consult a qualified healthcare professional for
    assessment of a skin concern.

</div>
""", unsafe_allow_html=True)
