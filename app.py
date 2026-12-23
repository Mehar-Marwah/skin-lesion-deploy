from io import BytesIO
from pathlib import Path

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


def get_results(model, image_batch):
    scores = model(image_batch, training=False).numpy()[0]

    if len(scores) != len(CLASS_CODES):
        raise ValueError(
            "The model output does not match the seven trained categories."
        )

    order = np.argsort(scores)[::-1]
    return [
        {
            "code": CLASS_CODES[int(index)],
            "name": CLASS_NAMES[CLASS_CODES[int(index)]],
            "score": float(scores[index]),
        }
        for index in order
    ]


st.set_page_config(
    page_title="Skin Lesion Classification Study",
    page_icon="🔬",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(
            135deg,
            #edf7ff 0%,
            #f8fbff 58%,
            #fffdf7 100%
        );
    }

    .hero {
        background: linear-gradient(115deg, #d9efff 0%, #ffffff 72%);
        border: 1px solid #c7e3f3;
        border-radius: 24px;
        padding: 34px 38px;
        margin: 10px 0 24px 0;
        box-shadow: 0 12px 32px rgba(31, 83, 116, 0.10);
    }

    .eyebrow {
        color: #a77a17;
        font-size: 0.82rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }

    .hero h1 {
        color: #173b59;
        font-size: 2.55rem;
        margin: 10px 0 8px 0;
    }

    .hero p {
        color: #49677d;
        font-size: 1.08rem;
        margin: 0;
        max-width: 760px;
    }

    .gold-rule {
        height: 5px;
        width: 84px;
        background: #d6a83b;
        border-radius: 8px;
        margin: 16px 0;
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #d9eaf4;
        border-left: 6px solid #d6a83b;
        border-radius: 16px;
        padding: 18px;
        box-shadow: 0 7px 20px rgba(31, 83, 116, 0.06);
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
        min-height: 46px;
        font-weight: 750;
        padding: 0.65rem 1.25rem;
    }

    div.stButton > button:hover {
        background: #bd8e24;
        color: #ffffff;
        border: 0;
    }

    .muted {
        color: #587184;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🔬 Study guide")
    st.write(
        "This demo compares two MobileNetV2 models trained on the HAM10000 "
        "dermoscopic image dataset."
    )
    st.divider()

    st.markdown("### How to use")
    st.markdown(
        "1. Upload a JPG or PNG image.\n"
        "2. Choose one model or compare both.\n"
        "3. Select **Run classification**."
    )
    st.divider()

    st.markdown("### Categories")
    st.caption("akiec · bcc · bkl · df · mel · nv · vasc")
    st.divider()

    st.markdown("### Important")
    st.caption(
        "For education and research only. This app cannot diagnose a skin "
        "condition or guide treatment."
    )

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">HAM10000 · MobileNetV2 comparison</div>
        <h1>Skin Lesion Classification Study</h1>
        <div class="gold-rule"></div>
        <p>
            Explore how two trained image-classification models respond to a
            dermoscopic image.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "This is not a medical diagnostic tool. A model score is not a diagnosis "
    "or the probability that a person has a disease."
)

upload_column, preview_column = st.columns([0.95, 1.25], gap="large")

with upload_column:
    with st.container(border=True):
        st.markdown("### 1 · Select your image")
        uploaded_file = st.file_uploader(
            "Upload a dermoscopic image",
            type=["jpg", "jpeg", "png"],
            help="JPG or PNG, up to 10 MB.",
        )

        st.markdown("### 2 · Choose the comparison")
        model_choice = st.radio(
            "Models",
            ["Both models", *MODELS.keys()],
        )

        run_button = st.button(
            "Run classification",
            type="primary",
            use_container_width=True,
        )

with preview_column:
    with st.container(border=True):
        st.markdown("### Image preview")

        if uploaded_file:
            image_bytes = uploaded_file.getvalue()

            if len(image_bytes) > 10 * 1024 * 1024:
                st.error("Please choose an image smaller than 10 MB.")
                st.stop()

            st.image(
                image_bytes,
                caption="Uploaded dermoscopic image",
                use_container_width=True,
            )
        else:
            st.info("Your image preview will appear here after upload.")
            st.markdown(
                '<p class="muted">The image is resized to 224 × 224 pixels '
                "for the model.</p>",
                unsafe_allow_html=True,
            )

if uploaded_file and run_button:
    try:
        image_batch = prepare_image(uploaded_file.getvalue())

        if model_choice == "Both models":
            selected_models = list(MODELS.items())
        else:
            selected_models = [(model_choice, MODELS[model_choice])]

        st.markdown("---")
        st.markdown("## Model results")
        st.caption(
            "The scores show each model's output for the listed categories."
        )

        result_columns = st.columns(len(selected_models), gap="large")

        for column, (model_name, model_path) in zip(
            result_columns, selected_models
        ):
            if not model_path.is_file():
                column.error(
                    f"Missing {model_path.name}. Check the GitHub `models` folder."
                )
                continue

            with st.spinner(f"Running {model_name.lower()} model…"):
                model = load_model(str(model_path))
                results = get_results(model, image_batch)

            with column:
                with st.container(border=True):
                    st.markdown(f"### {model_name}")
                    st.metric(
                        "Top model category",
                        results[0]["name"],
                        f"{results[0]['score']:.1%} model score",
                    )

                    st.markdown("#### Top three outputs")
                    for result in results[:3]:
                        st.write(
                            f"**{result['name']}** · {result['score']:.1%}"
                        )
                        st.progress(result["score"])

    except Exception as error:
        st.error(f"Could not process the image: {error}")

st.markdown("---")
st.caption(
    "Educational project using HAM10000. Do not use these results to make "
    "health decisions; speak with a qualified clinician about concerns."
)
