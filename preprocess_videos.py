import os
import cv2
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from tqdm import tqdm
from PIL import Image

# Input/output folders
VIDEO_DATASET = "video_dataset"
FEATURES_DIR = "video_features"
os.makedirs(os.path.join(FEATURES_DIR, "real"), exist_ok=True)
os.makedirs(os.path.join(FEATURES_DIR, "fake"), exist_ok=True)

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pretrained ResNet18 as feature extractor
resnet = models.resnet18(weights="IMAGENET1K_V1")
resnet.fc = torch.nn.Identity()   # remove classification head → pure features
resnet = resnet.to(DEVICE)
resnet.eval()

# Transform for frames
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def extract_features(video_path, every_n_frames=10):
    cap = cv2.VideoCapture(video_path)
    features = []
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % every_n_frames == 0:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            tensor = transform(img).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                feat = resnet(tensor).cpu()  # [1, 512]
            features.append(feat)
        count += 1

    cap.release()

    if features:
        return torch.mean(torch.vstack(features), dim=0)  # average pooling
    else:
        return None

def main():
    for label in ["real", "fake"]:
        input_folder = os.path.join(VIDEO_DATASET, label)
        output_folder = os.path.join(FEATURES_DIR, label)
        os.makedirs(output_folder, exist_ok=True)

        for file in tqdm(os.listdir(input_folder), desc=f"Processing {label} videos"):
            if file.endswith((".mp4", ".avi", ".mov")):
                video_path = os.path.join(input_folder, file)
                save_path = os.path.join(output_folder, file.rsplit(".", 1)[0] + ".pt")
                features = extract_features(video_path)
                if features is not None:
                    torch.save(features, save_path)
                    print(f"✅ Saved features for {file} at {save_path}")

if __name__ == "__main__":
    main()
