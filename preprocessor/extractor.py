import os
import numpy as np
import librosa
from tqdm import tqdm

class FeatureExtractor:
    def __init__(
        self,
        config,
        preprocess_path,
        pitch_feature,
        pitch_normalization,
        energy_feature,
        energy_normalization,
    ):
        self.config = config
        self.preprocess_path = preprocess_path
        self.pitch_feature = pitch_feature
        self.pitch_normalization = pitch_normalization
        self.energy_feature = energy_feature
        self.energy_normalization = energy_normalization

        self.sampling_rate = config["preprocessing"]["audio"]["sampling_rate"]
        self.hop_length = config["preprocessing"]["stft"]["hop_length"]

        self.raw_path = config["path"]["raw_path"]
        self.speaker = "speaker1"
        self.wav_path = os.path.join(self.raw_path, self.speaker)

    def run(self):
        print("🔍 Menjalankan ekstraksi fitur pitch dan energy...")

        pitch_dir = os.path.join(self.preprocess_path, "pitch")
        energy_dir = os.path.join(self.preprocess_path, "energy")
        os.makedirs(pitch_dir, exist_ok=True)
        os.makedirs(energy_dir, exist_ok=True)

        for file in tqdm(os.listdir(self.wav_path)):
            if not file.endswith(".wav"):
                continue

            utt_id = file.replace(".wav", "")
            wav_file = os.path.join(self.wav_path, file)
            lab_file = os.path.join(self.wav_path, utt_id + ".lab")

            if not os.path.exists(lab_file):
                print(f"⚠️  File .lab tidak ditemukan untuk {utt_id}, dilewati.")
                continue

            # Load audio
            wav, _ = librosa.load(wav_file, sr=self.sampling_rate)
            wav = wav / np.abs(wav).max()

            # Ekstrak pitch
            pitch = librosa.yin(
                wav,
                fmin=50,
                fmax=600,
                sr=self.sampling_rate,
                frame_length=1024,
                hop_length=self.hop_length,
            ).astype(np.float32)

            # Ekstrak energy
            frames = librosa.util.frame(wav, frame_length=self.hop_length, hop_length=self.hop_length)
            energy = np.sqrt(np.sum(frames ** 2, axis=0)).astype(np.float32)

            # Simpan
            np.save(os.path.join(pitch_dir, f"{self.speaker}-{utt_id}.npy"), pitch)
            np.save(os.path.join(energy_dir, f"{self.speaker}-{utt_id}.npy"), energy)

        print("✅ Ekstraksi fitur selesai.")
