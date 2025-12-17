import streamlit as st
from ultralytics import YOLO
from pathlib import Path
import tempfile
import cv2
import os

# ------------------ CONFIG ------------------
MODEL_PATH = "new_best.pt"   # <-- your weights file
CONF_THRESHOLD = 0.5
# --------------------------------------------

st.set_page_config(page_title="Person Detection", layout="centered")
st.title("👤 Person Detection – Image & Video")

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

uploaded_file = st.file_uploader(
    "Upload an Image or Video",
    type=["jpg", "jpeg", "png", "mp4"]
)

if uploaded_file:
    suffix = Path(uploaded_file.name).suffix
    temp_input = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_input.write(uploaded_file.read())
    temp_input.close()

    # ---------- IMAGE ----------
    if suffix.lower() in [".jpg", ".jpeg", ".png"]:
        results = model(temp_input.name, conf=CONF_THRESHOLD)[0]
        annotated = results.plot()

        st.image(annotated, caption="Detected Persons", channels="BGR")

        out_path = os.path.join(tempfile.gettempdir(), "output.jpg")
        cv2.imwrite(out_path, annotated)

        with open(out_path, "rb") as f:
            st.download_button("Download Image", f, "output.jpg")

    # ---------- VIDEO ----------
    else:
        st.info("Processing video...")
        cap = cv2.VideoCapture(temp_input.name)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        out_path = os.path.join(tempfile.gettempdir(), "output_video.mp4")
        out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        progress = st.progress(0)
        count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, conf=CONF_THRESHOLD)[0]
            annotated = results.plot()
            out.write(annotated)

            count += 1
            progress.progress(count / total_frames)

        cap.release()
        out.release()

        st.success("Video processing complete!")

        with open(out_path, "rb") as f:
            video_bytes = f.read()

        st.video(video_bytes)
        st.download_button("Download Video", video_bytes, "output_video.mp4")
