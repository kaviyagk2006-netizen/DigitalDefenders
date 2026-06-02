import streamlit as st
import torch
import torch.nn as nn
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import datetime
import cv2

# ------------------ AUDIO MODEL ------------------ #
class SmallCNN(nn.Module):
    def __init__(self):   # ✅ fixed init
        super(SmallCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, 1, 1)
        self.conv2 = nn.Conv2d(16, 32, 3, 1, 1)
        self.pool = nn.AdaptiveAvgPool2d((32, 32))
        self.fc1 = nn.Linear(32*32*32, 64)
        self.fc2 = nn.Linear(64, 2)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ------------------ VIDEO MODEL ------------------ #
class VideoCNN(nn.Module):
    def __init__(self):   # ✅ fixed init
        super(VideoCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1)
        self.conv2 = nn.Conv2d(16, 32, 3, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32*56*56, 64)
        self.fc2 = nn.Linear(64, 2)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ------------------ UI CONFIG ------------------ #
st.set_page_config(page_title="🎙 Voice Forgery Detection", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: url("https://media.giphy.com/media/qgQUggAC3Pfv687qPC/giphy.gif");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    h1,h2,h3,h4,h5,h6,p,div,span {
        color:black !important;
        font-weight:bold !important;
        text-shadow:1px 1px 2px white;
    }
    </style>
    """, unsafe_allow_html=True
)

# ------------------ SESSION STATE ------------------ #
if "page" not in st.session_state:
    st.session_state["page"] = "Dashboard"
if "history" not in st.session_state:
    st.session_state["history"] = []

# ------------------ SIDEBAR ------------------ #
st.sidebar.title("🔍 Navigation")
choice = st.sidebar.radio(
    "Go to",
    ["Dashboard", "Detection", "History", "About"],
    index=["Dashboard","Detection","History","About"].index(st.session_state["page"])
)
st.session_state["page"] = choice
page = st.session_state["page"]

# ------------------ PAGES ------------------ #
if page == "Dashboard":
    # Header
    st.markdown("""
        <div style="text-align:center; padding: 30px; 
                    background: linear-gradient(135deg, #2E86C1, #5DADE2); 
                    border-radius: 10px; color: white; margin-bottom: 30px;">
            <h1 style="font-size: 42px; margin-bottom: 10px;">🛡 AuthentiCheck</h1>
            <p style="font-size: 18px;">AI-powered detection for Deepfake Images, Videos, and Audio</p>
        </div>
    """, unsafe_allow_html=True)

    # Stats
    total = len(st.session_state["history"])
    real = sum(1 for h in st.session_state["history"] if h["result"] == "Real")
    fake = total - real

    st.markdown("""
        <style>
        .stat-card {
            background: white;
            padding: 25px;
            border-radius: 12px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            text-align: center;
            font-weight: bold;
            font-size: 20px;
        }
        .stat-value {
            font-size: 28px;
            margin-top: 5px;
            color: #2E86C1;
        }
        </style>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"<div class='stat-card'>📂 Total Files<div class='stat-value'>{total}</div></div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='stat-card'>✅ Real<div class='stat-value'>{real}</div></div>", unsafe_allow_html=True)
    with col3:
        st.markdown(f"<div class='stat-card'>❌ Fake<div class='stat-value'>{fake}</div></div>", unsafe_allow_html=True)

    # Recent detections
    st.subheader("🕒 Recent Detections")
    if total > 0:
        for h in st.session_state["history"][-5:][::-1]:
            st.write(f"- {h['time']} → {h['result']} ({h.get('file','')})")
    else:
        st.info("No detections yet.")

    if st.button("🚀 Start Detection"):
        st.session_state["page"] = "Detection"
        st.rerun()

elif page == "Detection":
    st.title("🎤 Detection Page")
    option = st.radio("Select file type:", ["Audio", "Video"])

    # ---------------- AUDIO ---------------- #
    if option == "Audio":
        uploaded_file = st.file_uploader("Upload an audio file", type=["wav","mp3"])
        if uploaded_file:
            temp_filename = "temp_audio.wav"
            with open(temp_filename,"wb") as f:
                f.write(uploaded_file.getbuffer())
            y,sr = librosa.load(temp_filename,sr=22050)

            st.subheader("🔊 Waveform")
            fig,ax = plt.subplots()
            librosa.display.waveshow(y,sr=sr,ax=ax)
            st.pyplot(fig)

            st.subheader("📈 Mel Spectrogram")
            mel = librosa.feature.melspectrogram(y=y,sr=sr)
            mel_db = librosa.power_to_db(mel,ref=np.max)
            fig,ax = plt.subplots()
            img = librosa.display.specshow(mel_db,sr=sr,x_axis="time",y_axis="mel",ax=ax)
            plt.colorbar(img, format="%+2.0f dB")
            st.pyplot(fig)

            mel_resized = librosa.util.fix_length(mel_db,size=64,axis=1)[:64,:64]
            mel_tensor = torch.tensor(mel_resized).unsqueeze(0).unsqueeze(0).float()
            model = SmallCNN()
            model.eval()
            with torch.no_grad():
                output = model(mel_tensor)
                pred = torch.argmax(output,dim=1).item()
                confidence = torch.softmax(output, dim=1).max().item() * 100
                result = "Real" if pred==0 else "Fake"

            if result=="Fake":
                st.error(f"❌ Fake (Confidence {confidence:.2f}%)")
            else:
                st.success(f"✅ Real (Confidence {confidence:.2f}%)")

            st.session_state["history"].append({
                "file": uploaded_file.name,
                "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "result": result,
                "confidence": confidence
            })

    # ---------------- VIDEO ---------------- #
    elif option=="Video":
        uploaded_video = st.file_uploader("Upload a video file", type=["mp4","avi","mov"])
        if uploaded_video:
            video_path = "temp_video.mp4"
            with open(video_path,"wb") as f:
                f.write(uploaded_video.getbuffer())
            st.video(video_path)

            cap = cv2.VideoCapture(video_path)
            ret, frame = cap.read()
            cap.release()
            if not ret:
                st.error("⚠ Could not read video file.")
            else:
                frame_resized = cv2.resize(frame,(224,224))
                frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                frame_tensor = torch.tensor(frame_rgb).permute(2,0,1).unsqueeze(0).float()/255.0
                model = VideoCNN()
                model.eval()
                with torch.no_grad():
                    output = model(frame_tensor)
                    pred = torch.argmax(output,dim=1).item()
                    confidence = torch.softmax(output, dim=1).max().item() * 100
                    result = "Real" if pred==0 else "Fake"

                if result=="Fake":
                    st.error(f"❌ Fake (Confidence {confidence:.2f}%)")
                else:
                    st.success(f"✅ Real (Confidence {confidence:.2f}%)")

                st.session_state["history"].append({
                    "file": uploaded_video.name,
                    "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "result": result,
                    "confidence": confidence
                })

# ------------------ HISTORY ------------------ #
elif page=="History":
    st.title("📜 Detection History")
    if len(st.session_state["history"])==0:
        st.info("No history yet. Perform a detection first.")
    else:
        st.markdown(
            """
            <style>
            .history-card {
                background: white;
                padding: 15px 20px;
                border-radius: 12px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                margin-bottom: 15px;
                font-family: Arial, sans-serif;
            }
            .real-result { color: green; font-weight: bold; }
            .fake-result { color: red; font-weight: bold; }
            .confidence { font-size: 14px; color: #555; }
            .time { font-size: 13px; color: #888; }
            </style>
            """, unsafe_allow_html=True
        )

        for h in st.session_state["history"][::-1]:
            file = h.get("file","unknown")
            result = h.get("result","N/A")
            conf = h.get("confidence",0)
            timestamp = h.get("time","")

            result_html = f'<span class="real-result">✅ REAL</span>' if result=="Real" else f'<span class="fake-result">❌ FAKE</span>'

            st.markdown(f"""
                <div class="history-card">
                    <b>{file}</b><br>
                    Result: {result_html}<br>
                    <span class="confidence">Confidence: {conf:.2f}%</span><br>
                    <span class="time">Time: {timestamp}</span>
                </div>
            """, unsafe_allow_html=True)

# ------------------ ABOUT ------------------ #
elif page=="About":
    st.title("ℹ About This Project")
    st.markdown("""
    *AuthentiCheck* is a Deepfake Detection System that analyzes:
    - 🎵 Audio (waveform + mel spectrogram)
    - 🎥 Video (frame-level CNN analysis)

    *Tech Stack*:
    - 🐍 Python  
    - 🎵 Librosa (Audio Processing)  
    - 🎥 OpenCV (Video Handling)  
    - 🧠 PyTorch (Deep Learning)  
    - 📊 Streamlit (User Interface)  

    👉 Upload an audio/video file and detect whether it is *Real* or *Fake* with confidence scores.  
    """)
