import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

from hand_logic import hand_state, smooth

st.set_page_config(page_title="Raised Hand Detection", layout="wide")
st.title("🙋 Raised Hand Detection")
st.caption("YOLOv8-Pose keypoints: wrist above shoulder = hand raised")


@st.cache_resource
def load_model():
    return YOLO("yolov8n-pose.pt")


model = load_model()


def annotate(frame, live):
    """Frame par skeleton + har person ka label. Returns (image RGB, labels list)."""
    if live:
        r = model.track(frame, persist=True, verbose=False)[0]
    else:
        r = model(frame, verbose=False)[0]

    img = r.plot()
    labels = []

    if r.keypoints is not None and len(r.keypoints.xy) > 0:
        ids = r.boxes.id if live else None
        for i in range(len(r.keypoints.xy)):
            kp = r.keypoints.xy[i].cpu().numpy()
            conf = r.keypoints.conf[i].cpu().numpy()
            pid = int(ids[i]) if ids is not None else i + 1

            state = hand_state(kp, conf)
            if live:
                state = smooth(pid, state)   # sirf live video mein smoothing
            labels.append((pid, state))

            x1, y1, _, _ = r.boxes.xyxy[i].int().tolist()
            color = (0, 255, 0) if state != "NONE" else (200, 200, 200)
            cv2.putText(img, f"ID{pid}: {state}", (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), labels


mode = st.sidebar.radio("Input", ["Webcam", "Upload image"])

# ---------- Image upload ----------
if mode == "Upload image":
    file = st.file_uploader("Image choose karo", type=["jpg", "jpeg", "png"])
    if file:
        frame = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        out, labels = annotate(frame, live=False)
        st.image(out, use_container_width=True)
        st.write(f"**People detected:** {len(labels)}")
        for pid, state in labels:
            st.write(f"Person {pid}: **{state}**")

# ---------- Webcam ----------
else:
    run = st.sidebar.toggle("Start webcam")
    frame_box = st.empty()
    info_box = st.empty()

    if run:
        cap = cv2.VideoCapture(0)
        while run:
            ok, frame = cap.read()
            if not ok:
                st.error("Webcam nahi mila.")
                break
            out, labels = annotate(frame, live=True)
            frame_box.image(out, channels="RGB", use_container_width=True)
            info_box.write(
                " | ".join(f"ID{pid}: {s}" for pid, s in labels) or "No person")
        cap.release()
    else:
        st.info("Sidebar mein 'Start webcam' on karo.")