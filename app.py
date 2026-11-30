"""Handwritten Digit Recognition with Neural Networks - COCS 443 live demo.

Draw a digit -> Predict -> the real trained scikit-learn model (loaded with joblib)
returns the digit and its predict_proba() confidence.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from preprocess import canvas_to_features

MODEL_DIR = Path(__file__).parent / "models"
MODEL_FILES = {"MLP Sigmoid": "mlp_sigmoid.joblib", "MLP ReLU": "mlp_relu.joblib"}
METRIC_KEYS = {"Perceptron (baseline)": "perceptron", "MLP ReLU": "mlp_relu", "MLP Sigmoid": "mlp_sigmoid"}
CANVAS_SIZE = 320
STROKE_WIDTH = 30  # thick pen: matches the amount of ink in UCI digits (see README)

st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="✏️", layout="centered")

st.markdown("""
<style>
h1, h2, h3 { font-family: Cambria, Georgia, serif !important; color: #4F6F5E !important; }
.card { background:#EFEBDF; border-radius:12px; padding:1.1rem 1.3rem; margin-bottom:1rem; }
.big-digit { font-family: Cambria, Georgia, serif; font-size:5.5rem; font-weight:700;
             color:#4F6F5E; line-height:1; text-align:center; }
.conf { text-align:center; font-size:1.15rem; color:#3A4048; margin-top:.3rem; }
.small { color:#6b7178; font-size:.88rem; }
div.stButton > button { border-radius:8px; border:1px solid #4F6F5E; }
div.stButton > button[kind="primary"] { background:#4F6F5E; color:#FAF7F0; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(filename: str):
    return joblib.load(MODEL_DIR / filename)


@st.cache_data
def load_metrics():
    path = MODEL_DIR / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def show_pixels(arr, size=160):
    """Upscale an array in 0..1 to a crisp grayscale picture."""
    img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    return img.resize((size, size), Image.Resampling.NEAREST)


# ---------------------------------------------------------------- header
st.title("Handwritten Digit Recognition")
st.caption("COCS 443 · Machine Learning · King Abdulaziz University")

missing = [f for f in MODEL_FILES.values() if not (MODEL_DIR / f).exists()]
if missing:
    st.error("Trained model files not found in the `models/` folder: " + ", ".join(missing) +
             ". Copy `mlp_sigmoid.joblib` and `mlp_relu.joblib` from your exported models.zip into the `models/` folder (see README).")
    st.stop()

metrics = load_metrics()
if metrics and metrics.get("sklearn_version") != sklearn.__version__:
    st.warning(f"The models were saved with scikit-learn {metrics.get('sklearn_version')} but this app "
               f"runs {sklearn.__version__}. Install the pinned version: pip install -r requirements.txt")

if "canvas_n" not in st.session_state:
    st.session_state.canvas_n = 0
if "drawing" not in st.session_state:
    st.session_state.drawing = None   # holds the preprocessed features after Predict

# ---------------------------------------------------------------- layout
left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("1. Draw a digit")
    st.caption("Use the mouse or your finger. Draw one digit, large, in the centre.")
    canvas = st_canvas(
        fill_color="rgba(0,0,0,0)", stroke_width=STROKE_WIDTH, stroke_color="#FFFFFF",
        background_color="#000000", height=CANVAS_SIZE, width=CANVAS_SIZE,
        drawing_mode="freedraw", display_toolbar=False,
        key=f"canvas_{st.session_state.canvas_n}",
    )
    b1, b2 = st.columns(2)
    predict_clicked = b1.button("Predict", type="primary", use_container_width=True)
    if b2.button("Clear", use_container_width=True):
        st.session_state.canvas_n += 1
        st.session_state.drawing = None
        st.rerun()

    model_name = st.selectbox("Model", list(MODEL_FILES), index=0)

if predict_clicked:
    if canvas.image_data is None:
        st.session_state.drawing = {"empty": True}
    else:
        features, steps = canvas_to_features(canvas.image_data)
        if features is None:
            st.session_state.drawing = {"empty": True}
        else:
            st.session_state.drawing = {"empty": False, "features": features, "steps": steps}

with right:
    st.subheader("2. Result")
    drawing = st.session_state.drawing
    if drawing is None:
        st.markdown('<div class="card small">Draw a digit, then press <b>Predict</b>.</div>', unsafe_allow_html=True)
    elif drawing["empty"]:
        st.warning("The canvas is empty. Draw a digit first.")
    else:
        model = load_model(MODEL_FILES[model_name])
        proba = model.predict_proba(drawing["features"])[0]
        order = np.argsort(proba)[::-1]
        digit = int(model.classes_[order[0]])
        conf = float(proba[order[0]])

        st.markdown(f'<div class="card"><div class="big-digit">{digit}</div>'
                    f'<div class="conf">Confidence: <b>{conf * 100:.1f}%</b> · {model_name}</div></div>',
                    unsafe_allow_html=True)
        if conf < 0.60:
            st.info("Low confidence. The model is unsure about this drawing.")

        st.markdown("**Top 3 predictions**")
        for i in order[:3]:
            st.progress(float(proba[i]), text=f"Digit {int(model.classes_[i])}: {proba[i] * 100:.1f}%")

        st.markdown("**What the model sees** (8×8 input)")
        st.image(show_pixels(drawing["steps"]["counts8x8"] / 16.0), width=160)
        st.caption("This is the drawing after cropping, resizing and 4×4 block counting. "
                   "The model receives these 64 values.")

# ---------------------------------------------------------------- notes
st.markdown("---")
st.markdown(
    '<div class="card small"><b>Please note.</b> The models were trained on the UCI dataset: 5,620 tiny 8×8 '
    'images, with 80% used for training. Freehand drawings on a canvas can look different from those images '
    '(stroke thickness, shape, position), so results on drawings can be worse than the test accuracy below. '
    'The prediction shown is simply what the model outputs; it can be wrong, and a high confidence '
    'does not guarantee that it is right.</div>', unsafe_allow_html=True)

with st.expander("Model accuracy results (UCI test set, 1,124 images)"):
    if not metrics:
        st.write("`models/metrics.json` not found.")
    else:
        rows = []
        for label, key in METRIC_KEYS.items():
            m = metrics["models"].get(key)
            if m:
                rows.append({"Model": label, "Test accuracy (%)": f"{m['test_accuracy']:.2f}",
                             "Final training loss": m.get("final_training_loss", "–"),
                             "Iterations": m.get("iterations", "–")})
        st.table(rows)
        st.caption("Results from the project notebook: 20% stratified test split (random_state=42), pixel values divided by 16.")

with st.expander("How is the drawing converted into 64 features?"):
    st.markdown("""
1. **Grayscale:** white strokes on a black canvas, so brightness = ink.
2. **Crop:** cut the image to the bounding box of the ink (position no longer matters).
3. **Resize and centre:** scale the longer side to 32 px (keeping the shape) and centre it in a 32×32 bitmap.
4. **4×4 blocks:** split into 64 blocks of 4×4 pixels and count the ink in each (0 to 16). This is how the UCI dataset was built.
5. **Divide by 16:** the same normalisation used in training, giving 64 values between 0 and 1.
""")
