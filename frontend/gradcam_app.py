
import streamlit as st
import numpy as np
import tensorflow as tf
import cv2

from PIL import Image
from pathlib import Path

from explainability.gradcam import (
    generate_gradcam,
    generate_gradcam_plus_plus,
    create_gradcam_overlay
)

from explainability.explainability import (
    localize_attention_regions
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Orthopaedic X-ray Analysis",
    page_icon="🦴",
    layout="wide"
)


# --------------------------------------------------
# PROFESSIONAL STYLING
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

h1, h2, h3 {
    color: #17365d;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

.result-card {
    padding: 22px;
    border-radius: 12px;
    background: white;
    border: 1px solid #dce3ec;
    margin-bottom: 15px;
}

.normal {
    color: #15803d;
    font-size: 30px;
    font-weight: 700;
}

.abnormal {
    color: #b91c1c;
    font-size: 30px;
    font-weight: 700;
}

.small-label {
    color: #64748b;
    font-size: 14px;
}

div.stButton > button {
    background-color: #17365d;
    color: white;
    border-radius: 7px;
    border: none;
    padding: 10px 25px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #24558a;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("Orthopaedic X-ray Analysis System")

st.markdown(
    '<p class="subtitle">AI-assisted classification and '
    'visual explanation of orthopaedic X-ray images.</p>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    model_path = Path("model/model.keras")

    if not model_path.exists():
        raise FileNotFoundError(
            "Model file not found at model/model.keras"
        )

    return tf.keras.models.load_model(
        str(model_path),
        compile=False
    )


try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # The model's expected preprocessing must match
    # the original training pipeline.
    return np.expand_dims(image_array, axis=0)


# --------------------------------------------------
# IMAGE OVERLAY
# --------------------------------------------------

def prepare_overlay(original_image, heatmap):
    original = np.array(
        original_image.convert("RGB")
    )

    heatmap = cv2.resize(
        heatmap,
        (original.shape[1], original.shape[0])
    )

    heatmap = np.uint8(255 * np.clip(heatmap, 0, 1))

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    return cv2.addWeighted(
        original,
        0.6,
        heatmap,
        0.4,
        0
    )


# --------------------------------------------------
# UPLOAD X-RAY
# --------------------------------------------------

st.subheader("Upload X-ray Image")

uploaded_file = st.file_uploader(
    "Choose an X-ray image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded X-ray",
        width=450
    )

    st.write("")

    if st.button("Analyze X-ray", use_container_width=True):

        with st.spinner("Analyzing X-ray image..."):

            try:
                image_array = preprocess_image(image)

                # MODEL PREDICTION
                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                predictions = np.asarray(
                    predictions,
                    dtype=np.float64
                ).flatten()

                if len(predictions) != 2:
                    raise ValueError(
                        "Expected a two-class model output. "
                        "Please verify the model architecture."
                    )

                if not np.all(np.isfinite(predictions)):
                    raise ValueError(
                        "The model returned invalid prediction values."
                    )

                predicted_class = int(
                    np.argmax(predictions)
                )

                # Friend-confirmed class mapping:
                # 0 = Normal, 1 = Abnormal
                class_names = [
                    "Normal",
                    "Abnormal"
                ]

                predicted_label = class_names[
                    predicted_class
                ]

                confidence = float(
                    predictions[predicted_class] * 100
                )

                # GRAD-CAM
                gradcam_heatmap = generate_gradcam(
                    model,
                    image_array,
                    pred_index=predicted_class
                )

                gradcam_overlay = prepare_overlay(
                    image,
                    gradcam_heatmap
                )

                # GRAD-CAM++
                gradcam_pp_heatmap = generate_gradcam_plus_plus(
                    model,
                    image_array,
                    pred_index=predicted_class
                )

                gradcam_pp_overlay = prepare_overlay(
                    image,
                    gradcam_pp_heatmap
                )

                # ATTENTION LOCALIZATION
                localization_result = localize_attention_regions(
                    image,
                    gradcam_heatmap
                )

                if not isinstance(localization_result, tuple) or len(localization_result) != 3:
                    raise ValueError(
                        "Unexpected output from attention localization."
                    )

                highlighted_overlay, mask, bounding_boxes = localization_result

                # STORE RESULTS
                st.session_state["analysis_results"] = {
                    "label": predicted_label,
                    "confidence": confidence,
                    "probabilities": predictions,
                    "original": image.copy(),
                    "gradcam": gradcam_overlay,
                    "gradcam_pp": gradcam_pp_overlay,
                    "localization": highlighted_overlay,
                    "boxes": bounding_boxes
                }

            except Exception as e:
                st.error(f"Analysis could not be completed: {e}")
                st.stop()


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if "analysis_results" in st.session_state:

    results = st.session_state["analysis_results"]

    st.divider()

    st.header("Model Prediction")

    if results["label"] == "Normal":

        st.markdown(
            '<div class="result-card">'
            '<div class="small-label">Predicted Classification</div>'
            '<div class="normal">NORMAL</div>'
            '</div>',
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            '<div class="result-card">'
            '<div class="small-label">Predicted Classification</div>'
            '<div class="abnormal">ABNORMAL</div>'
            '</div>',
            unsafe_allow_html=True
        )

    st.subheader("Prediction Confidence")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Normal",
            f"{results['probabilities'][0] * 100:.2f}%"
        )

        st.progress(
            float(np.clip(results["probabilities"][0], 0, 1))
        )

    with col2:
        st.metric(
            "Abnormal",
            f"{results['probabilities'][1] * 100:.2f}%"
        )

        st.progress(
            float(np.clip(results["probabilities"][1], 0, 1))
        )

    st.caption(
        "Confidence values are the model's output scores. "
        "They are not independently verified diagnostic probabilities."
    )

    st.divider()

    # IMAGE EXPLANATIONS
    st.header("Visual Explanation")

    tab1, tab2, tab3 = st.tabs([
        "Grad-CAM",
        "Grad-CAM++",
        "Attention Localization"
    ])

    with tab1:

        st.write(
            "Grad-CAM highlights image regions that influenced "
            "the model's selected prediction."
        )

        c1, c2 = st.columns(2)

        with c1:
            st.image(
                results["original"],
                caption="Original X-ray",
                use_container_width=True
            )

        with c2:
            st.image(
                results["gradcam"],
                caption="Grad-CAM Heatmap Overlay",
                use_container_width=True
            )

    with tab2:

        st.write(
            "Grad-CAM++ provides another visualization of "
            "the regions contributing to the model prediction."
        )

        st.image(
            results["gradcam_pp"],
            caption="Grad-CAM++ Heatmap Overlay",
            use_container_width=True
        )

    with tab3:

        st.write(
            "Attention localization displays regions highlighted "
            "by the heatmap-based localization method."
        )

        st.image(
            results["localization"],
            caption="Highlighted Attention Regions",
            use_container_width=True
        )

        if results["boxes"]:

            st.write("Localized Regions")

            for index, box in enumerate(
                results["boxes"],
                start=1
            ):
                st.write(f"Region {index}: {box}")

        else:
            st.info(
                "No distinct attention regions were identified "
                "by the current localization threshold."
            )

    st.divider()

    st.caption(
        "Research prototype for academic use only. "
        "This AI system is not a substitute for professional "
        "radiological examination or medical diagnosis."
    )
