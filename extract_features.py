# extract_features.py
import os
import cv2
import torch
from torchvision import transforms, models
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load ResNet backbone for feature extraction
resnet = models.resnet18(weights="IMAGENET1K_V1")
resnet.fc = torch.nn.Identity()  # remove last layer
resnet = resnet.to(DEVICE)
resnet.eval()

# Transform for frames
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def extract_features(video_path, every_n_frames=30, save_frames=False):
    """
    Extract features from video using ResNet.
    Optionally save sampled frames for visualization.
    Returns: mean feature vector, list of saved frame paths
    """
    cap = cv2.VideoCapture(video_path)
    features, saved_paths = [], []
    count, frame_idx = 0, 0

    if save_frames:
        os.makedirs("temp_frames", exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % every_n_frames == 0:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            # ✅ Save first 5 sampled frames for preview
            if save_frames and frame_idx < 5:
                frame_path = os.path.join("temp_frames", f"frame_{frame_idx}.jpg")
                img.save(frame_path)
                saved_paths.append(frame_path)
                frame_idx += 1

            img = transform(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                feat = resnet(img).cpu()
            features.append(feat)
        count += 1

    cap.release()
    if features:
        return torch.mean(torch.vstack(features), dim=0), saved_paths
    else:
        return None, []
