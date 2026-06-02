import torch
import torch.nn.functional as F
from torchvision import transforms, models
import cv2
import os
from PIL import Image
import torch.nn as nn

# ---------------- Paths ----------------
MODEL_PATH = "video_feature_classifier.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- Video Classifier ----------------
class SimpleClassifier(nn.Module):
    def __init__(self, input_dim=512, num_classes=2):
        super(SimpleClassifier, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        return self.fc(x)

# Load classifier
classifier = SimpleClassifier().to(DEVICE)
classifier.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
classifier.eval()

# ---------------- Feature Extractor ----------------
resnet = models.resnet18(weights="IMAGENET1K_V1")
resnet.fc = torch.nn.Identity()  # remove classification head
resnet = resnet.to(DEVICE)
resnet.eval()

# ---------------- Transforms ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ---------------- Predict Function ----------------
def predict_video(video_path, every_n_frames=30):
    print(f"\n🎥 Processing {video_path}")

    if not os.path.exists(video_path):
        print(f"❌ File not found: {video_path}")
        return "Unknown", 0.0

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Could not open video file.")
        return "Unknown", 0.0

    features = []
    count, frame_count = 0, 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        if count % every_n_frames == 0:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img = transform(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                feat = resnet(img).cpu()
            features.append(feat)
        count += 1

    cap.release()

    print(f"📊 Total frames read: {frame_count}")
    print(f"📌 Sampled frames used: {len(features)}")

    if not features:
        print("⚠️ No frames processed. Try lowering every_n_frames value.")
        return "Unknown", 0.0

    feats = torch.mean(torch.vstack(features), dim=0).unsqueeze(0).to(DEVICE)
    print(f"✅ Extracted features shape: {feats.shape}")

    with torch.no_grad():
        outputs = classifier(feats)
        probs = F.softmax(outputs, dim=1)
        pred = torch.argmax(probs, dim=1).item()

    labels = ["Fake", "Real"]
    return labels[pred], probs[0][pred].item()

# ---------------- Run on Dataset ----------------
if __name__ == "__main__":
    for folder in ["real", "fake"]:
        folder_path = os.path.join("video_dataset", folder)
        if not os.path.exists(folder_path):
            continue
        for file in os.listdir(folder_path):
            if file.endswith((".mp4", ".mov", ".avi")):
                video_path = os.path.join(folder_path, file)
                label, conf = predict_video(video_path)
                print(f"🎯 Prediction: {label}, Confidence: {conf*100:.2f}%")
