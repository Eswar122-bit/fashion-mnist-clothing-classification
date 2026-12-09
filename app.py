
import streamlit as st
import joblib
import tempfile
from pathlib import Path

from src.config import MODEL_PATH
from src.preprocessing import preprocess_uploaded_image


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Wardrobe Lab",
    page_icon="👕",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

.stApp {
    background: #F5F1E9;
    color: #292820;
}

[data-testid="stHeader"] {
    background: #F5F1E9;
}

[data-testid="stToolbar"] {
    background: transparent;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #292820 !important;
    font-family: 'Playfair Display', serif !important;
}

p, label, li, .stMarkdown {
    color: #49443D;
    font-family: 'DM Sans', sans-serif;
}

.brand {
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 3px;
    color: #292820;
}

.eyebrow {
    color: #A65F43;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(36px, 5vw, 55px);
    line-height: 1.15;
    color: #292820;
    margin: 12px 0;
}

.hero-description {
    color: #71695F;
    font-size: 15px;
    line-height: 1.7;
    max-width: 650px;
}

.metric-card {
    background: #FFFFFF;
    border: 1px solid #E7DED2;
    border-radius: 15px;
    padding: 22px;
    min-height: 112px;
}

.metric-label {
    color: #8C8378;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
}

.metric-value {
    color: #292820;
    font-family: 'Playfair Display', serif;
    font-size: 29px;
    margin-top: 9px;
}

.section-card {
    background: #FFFFFF;
    border: 1px solid #E7DED2;
    border-radius: 16px;
    padding: 22px;
}

.result-card {
    background: #E9DED0;
    border: 1px solid #DDCBBB;
    border-radius: 16px;
    padding: 24px;
}

.result-label {
    color: #8B543D;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.result-value {
    font-family: 'Playfair Display', serif;
    font-size: 32px;
    font-weight: 600;
    color: #292820;
    margin-top: 8px;
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: #FAF8F4;
    border: 1px dashed #CDB8A5;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stFileUploader"] section {
    background: #FAF8F4 !important;
}

[data-testid="stFileUploader"] * {
    color: #292820 !important;
}

[data-testid="stFileUploader"] button {
    background: #E9DED0 !important;
    color: #292820 !important;
    border: 1px solid #CDB8A5 !important;
}

/* Buttons */
.stButton > button {
    background: #A65F43;
    color: #FFFFFF !important;
    border: none;
    border-radius: 9px;
    padding: 12px 18px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background: #874A34;
    color: #FFFFFF !important;
    border: none;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #EDE5D9;
}

[data-testid="stSidebar"] * {
    color: #292820 !important;
}

[data-testid="stSidebar"] h2 {
    font-family: 'Playfair Display', serif !important;
}

hr {
    border-color: #DED5C9;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    saved = joblib.load(MODEL_PATH)
    return saved["model"], saved["class_names"]


try:
    model, class_names = load_model()
except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

header_left, header_right = st.columns([3, 1])

with header_left:
    st.markdown(
        '<div class="brand">WARDROBE LAB.</div>',
        unsafe_allow_html=True
    )

with header_right:
    st.markdown(
        '<div style="text-align:right;color:#A65F43;'
        'font-size:11px;font-weight:700;letter-spacing:1px;">'
        'KNN CLASSIFIER · 01</div>',
        unsafe_allow_html=True
    )

st.divider()


# --------------------------------------------------
# HERO
# --------------------------------------------------

st.markdown(
    '<div class="eyebrow">FASHION INTELLIGENCE / IMAGE RECOGNITION</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-title">Discover what you are wearing.</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-description">'
    'A clothing recognition experience powered by machine learning. '
    'Upload an image and discover its predicted clothing category.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# --------------------------------------------------
# METRICS
# --------------------------------------------------

c1, c2, c3 = st.columns(3)

metrics = [
    ("MODEL", "KNN"),
    ("TRAINING IMAGES", "60,000"),
    ("TEST ACCURACY", "85.72%")
]

for column, (label, value) in zip([c1, c2, c3], metrics):
    with column:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.write("")
st.write("")


# --------------------------------------------------
# UPLOAD SECTION
# --------------------------------------------------

left, right = st.columns([1, 1], gap="large")

with left:

    with st.container(border=True):

        st.markdown(
            '<div class="eyebrow">STEP 01</div>',
            unsafe_allow_html=True
        )

        st.subheader("Upload your image")

        st.write(
            "Choose a clear image containing one clothing item."
        )

        uploaded_file = st.file_uploader(
            "Select a clothing image",
            type=["jpg", "jpeg", "png"],
            key="clothing_upload"
        )

        if uploaded_file:
            st.image(
                uploaded_file,
                caption="Selected clothing image",
                use_container_width=True
            )


with right:

    with st.container(border=True):

        st.markdown(
            '<div class="eyebrow">STEP 02</div>',
            unsafe_allow_html=True
        )

        st.subheader("Analyze clothing")

        st.write(
            "Run your trained KNN model to identify the clothing category."
        )

        predict_button = st.button(
            "Analyze Image  →",
            disabled=uploaded_file is None
        )

        st.caption("Supported formats: JPG, JPEG and PNG")

        st.write("")

        st.markdown(
            """
            **How it works**

            1. Upload a clothing image.
            2. Convert it into model-compatible features.
            3. KNN compares it with learned training examples.
            4. View the predicted clothing category.
            """
        )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if predict_button and uploaded_file is not None:

    temp_path = None

    try:
        with st.spinner("Analyzing your clothing image..."):

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=Path(uploaded_file.name).suffix
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            features = preprocess_uploaded_image(temp_path)

            prediction = int(model.predict(features)[0])

            vote_shares = model.predict_proba(features)[0]
            model_classes = model.classes_

            predicted_name = class_names[prediction]

        st.session_state["prediction"] = predicted_name
        st.session_state["vote_shares"] = vote_shares
        st.session_state["model_classes"] = model_classes

    except Exception as error:
        st.error(f"Prediction failed: {error}")

    finally:
        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink()


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

if "prediction" in st.session_state:

    st.write("")
    st.divider()

    st.markdown(
        '<div class="eyebrow">STEP 03 · CLASSIFICATION RESULT</div>',
        unsafe_allow_html=True
    )

    result_left, result_right = st.columns(2, gap="large")

    with result_left:

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">PREDICTED CATEGORY</div>
                <div class="result-value">
                    {st.session_state["prediction"]}
                </div>
                <p style="color:#716052;font-size:13px;">
                    Identified by the trained KNN classifier.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with result_right:

        st.subheader("Top matching categories")

        shares = st.session_state["vote_shares"]
        classes = st.session_state["model_classes"]

        top_indices = shares.argsort()[::-1][:3]

        for index in top_indices:

            category_id = int(classes[index])
            category_name = class_names[category_id]
            share = float(shares[index])

            st.write(
                f"**{category_name}** — {share * 100:.1f}% vote share"
            )

            st.progress(share)

        st.caption(
            "KNN vote shares are not calibrated probabilities."
        )


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## Wardrobe Lab.")

    st.write("A machine learning clothing classifier.")

    st.divider()

    st.markdown("### Available categories")

    for category_id in range(10):
        st.markdown(
            f"- {class_names[category_id]}"
        )

    st.divider()

    st.markdown("### Model information")

    st.write("Algorithm: K-Nearest Neighbors")
    st.write("Training dataset: Fashion MNIST")
    st.write("Training images: 60,000")
    st.write("Test images: 10,000")
    st.write("Test accuracy: 85.72%")

    st.divider()

    st.caption(
        "The model was trained on centered 28 × 28 grayscale images. "
        "Real-world photographs may produce less reliable predictions."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.write("")
st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#958B7F;font-size:11px;">
        WARDROBE LAB. · MACHINE LEARNING PROJECT · K-NEAREST NEIGHBORS
    </div>
    """,
    unsafe_allow_html=True
)
