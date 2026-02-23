import streamlit as st
import cv2
import tempfile
import time
from pathlib import Path
from ultralytics import YOLO
import pandas as pd
import plotly.express as px

# ---------------------------------------------------------
# CONSTANTS & CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="Wildlife AI Dashboard",
    page_icon="🐘",
    layout="wide",
)

MODEL_PATH = "runs/detect/train4/weights/best.pt"
if not Path(MODEL_PATH).exists():
    MODEL_PATH = "yolov8n.pt"  # Fallback

# ---------------------------------------------------------
# UTILS
# ---------------------------------------------------------
@st.cache_resource
def load_model(path):
    return YOLO(path)

# ---------------------------------------------------------
# UI
# ---------------------------------------------------------
st.title("🦁 Wildlife AI Analytics Dashboard")
st.markdown("Advanced detection and tracking for wildlife monitoring.")

# Sidebar
st.sidebar.header("Configuration")
conf_thres = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
mode = st.sidebar.radio("Inference Mode", ["Detection", "Tracking (Beta)"])

# Main Area
tab1, tab2 = st.tabs(["Media Analysis", "Live Stats (Simulated)"])

with tab1:
    st.header("Upload Media")
    uploaded_file = st.file_uploader("Choose a video or image...", type=["mp4", "jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False) 
        tfile.write(uploaded_file.read())
        
        is_video = uploaded_file.name.lower().endswith(('.mp4', '.mov', '.avi'))
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original")
            if is_video:
                st.video(tfile.name)
            else:
                st.image(tfile.name)
                
        with col2:
            st.subheader("Result")
            if st.button("Run Analysis"):
                model = load_model(MODEL_PATH)
                st.toast("Loading model...", icon="⚙️")
                
                if not is_video:
                    # Image
                    start_time = time.time()
                    res = model.predict(tfile.name, conf=conf_thres)
                    end_time = time.time()
                    
                    annotated = res[0].plot()
                    st.image(annotated, channels="BGR", caption=f"Inference: {(end_time-start_time)*1000:.1f}ms")
                    
                    # Detection Table
                    boxes = res[0].boxes
                    if boxes:
                        data = []
                        for box in boxes:
                            cls = int(box.cls[0])
                            conf = float(box.conf[0])
                            data.append({"Class": model.names[cls], "Confidence": conf})
                        st.dataframe(pd.DataFrame(data))
                    else:
                        st.info("No detections.")
                        
                else:
                    # Video
                    st_frame = st.empty()
                    cap = cv2.VideoCapture(tfile.name)
                    
                    # Stats containers
                    stats_ph = st.empty()
                    detection_counts = {}
                    
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                            
                        if mode == "Tracking (Beta)":
                            results = model.track(frame, persist=True, conf=conf_thres, verbose=False)
                        else:
                            results = model.predict(frame, conf=conf_thres, verbose=False)
                        
                        # Update stats
                        for box in results[0].boxes:
                            cls = int(box.cls[0])
                            name = model.names[cls]
                            detection_counts[name] = detection_counts.get(name, 0) + 1
                        
                        annotated_frame = results[0].plot()
                        st_frame.image(annotated_frame, channels="BGR")
                        
                        # Live stats
                        with stats_ph.container():
                            st.metric("Total Frames Processed", int(cap.get(cv2.CAP_PROP_POS_FRAMES)))
                            
                    cap.release()
                    st.success("Analysis Complete!")
                    st.bar_chart(detection_counts)

with tab2:
    st.header("Analytics Overview")
    st.markdown("Historical data visualization (Demo Data)")
    
    # Fake demo data
    df = pd.DataFrame({
        "Animal": ["Elephant", "Tiger", "Deer", "Boar", "Bird"],
        "Count": [12, 5, 45, 20, 110]
    })
    
    fig = px.pie(df, values="Count", names="Animal", title="Species Distribution")
    st.plotly_chart(fig)
    
    st.info("Connect a database to view real historical data.")

st.markdown("---")
st.caption("Wildlife AI Project - v2.0")
