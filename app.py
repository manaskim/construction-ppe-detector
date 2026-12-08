import os
from pathlib import Path
import tempfile

import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Construction PPE Detector", page_icon="🦺", layout="wide")
st.title("🦺 Construction PPE Detection")
st.write("Upload an image to detect construction workers and PPE-related classes.")

MODEL_PATH = Path("models/best.pt")
MODEL_REPO_ID = os.getenv("MODEL_REPO_ID", "").strip()

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return YOLO(str(MODEL_PATH))
    if MODEL_REPO_ID:
        return YOLO(f" hf://{MODEL_REPO_ID}".strip())
    return None

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    model = None

if not MODEL_PATH.exists() and not MODEL_REPO_ID:
    st.warning("Add your trained model at models/best.pt before running the app.")

if uploaded is not None and model is not None:
    image = Image.open(uploaded).convert("RGB")
    st.subheader("Original image")
    st.image(image, use_container_width=True)

    confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    if st.button("Detect", type="primary"):
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            image.save(tmp.name, format="JPEG")
            temp_path = tmp.name

        try:
            result = model.predict(source=temp_path, conf=confidence, verbose=False)[0]
            annotated = result.plot()
            annotated = Image.fromarray(annotated[:, :, ::-1])
            st.subheader("Detection result")
            st.image(annotated, use_container_width=True)

            names = result.names
            counts = {}
            if result.boxes is not None:
                for cls_id in result.boxes.cls.tolist():
                    label = names[int(cls_id)]
                    counts[label] = counts.get(label, 0) + 1

            st.subheader("Detected objects")
            if counts:
                st.table([{"Class": k, "Count": v} for k, v in sorted(counts.items())])
            else:
                st.info("No objects detected at this confidence threshold.")

            import io
            output = io.BytesIO()
            annotated.save(output, format="JPEG")
            st.download_button(
                "Download annotated image",
                data=output.getvalue(),
                file_name="ppe_detection_result.jpg",
                mime="image/jpeg"
            )
        finally:
            os.unlink(temp_path)
