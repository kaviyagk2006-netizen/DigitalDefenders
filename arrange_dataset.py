import os
import shutil

# Path where your A, B, C, D folders are stored
SOURCE_DIR = os.path.join("dataset", "FakeAVCeleb_v1.2")
TARGET_DIR = "dataset_clean"

# Create target folders
os.makedirs(os.path.join(TARGET_DIR, "real"), exist_ok=True)
os.makedirs(os.path.join(TARGET_DIR, "fake"), exist_ok=True)

# A → REAL
real_path = os.path.join(SOURCE_DIR, "A")
for root, _, files in os.walk(real_path):
    for f in files:
        if f.endswith((".wav", ".mp3")):
            shutil.copy(os.path.join(root, f), os.path.join(TARGET_DIR, "real", f))

# B, C, D → FAKE
for folder in ["B", "C", "D"]:
    fake_path = os.path.join(SOURCE_DIR, folder)
    for root, _, files in os.walk(fake_path):
        for f in files:
            if f.endswith((".wav", ".mp3")):
                shutil.copy(os.path.join(root, f), os.path.join(TARGET_DIR, "fake", f))

print("✅ Done! Clean dataset created in dataset_clean/real and dataset_clean/fake")
