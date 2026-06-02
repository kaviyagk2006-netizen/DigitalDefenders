import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

FEATURES_DIR = "video_features"
MODEL_PATH = "video_feature_classifier.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset
class VideoFeatureDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []
        for label, folder in enumerate(["fake", "real"]):  # 0=fake, 1=real
            folder_path = os.path.join(root_dir, folder)
            for file in os.listdir(folder_path):
                if file.endswith(".pt"):
                    self.samples.append((os.path.join(folder_path, file), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, label = self.samples[idx]
        features = torch.load(file_path)   # shape [512]
        return features, label

# Classifier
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

# Training
def train():
    dataset = VideoFeatureDataset(FEATURES_DIR)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    model = SimpleClassifier().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    EPOCHS = 20
    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for features, labels in dataloader:
            features, labels = features.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        acc = 100. * correct / total
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(dataloader):.4f}, Accuracy: {acc:.2f}%")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"✅ Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()
