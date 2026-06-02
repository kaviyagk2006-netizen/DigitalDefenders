import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

SOURCE_DIR = "dataset_clean"
TARGET_DIR = "spectrogram_dataset"

def audio_to_spectrogram(audio_path, save_path):
    try:
        print(f"🎵 Loading: {audio_path}")
        y, sr = librosa.load(audio_path, sr=22050, mono=True)
        print(f"✅ Loaded {audio_path} (length={len(y)}, sr={sr})")

        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512)
        S_DB = librosa.power_to_db(S, ref=np.max)

        plt.figure(figsize=(3, 3))
        librosa.display.specshow(S_DB, sr=sr, hop_length=512, cmap="magma")
        plt.axis("off")
        plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
        plt.close()
        print(f"✅ Saved spectrogram: {save_path}")
    except Exception as e:
        print(f"❌ Error converting {audio_path}: {e}")

def main():
    for label in ["real", "fake"]:
        folder = os.path.join(SOURCE_DIR, label)
        target_folder = os.path.join(TARGET_DIR, label)
        os.makedirs(target_folder, exist_ok=True)

        files = [f for f in os.listdir(folder) if f.lower().endswith((".wav", ".mp3"))]

        print(f"\n📂 Found {len(files)} files in '{label}' folder")
        for file in files:
            audio_path = os.path.join(folder, file)
            save_path = os.path.join(target_folder, os.path.splitext(file)[0] + ".png")
            audio_to_spectrogram(audio_path, save_path)

    print("\n✅ Finished preprocessing all audios!")

if __name__ == "__main__":
    main()
