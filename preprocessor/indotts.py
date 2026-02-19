import os
import librosa
import numpy as np
from scipy.io import wavfile
from tqdm import tqdm

from text import _clean_text


def prepare_align(config):
    in_dir = config["path"]["corpus_path"]
    out_dir = config["path"]["raw_path"]
    sampling_rate = config["preprocessing"]["audio"]["sampling_rate"]
    max_wav_value = config["preprocessing"]["audio"]["max_wav_value"]
    cleaners = config["preprocessing"]["text"]["text_cleaners"]
    speaker = "IndoTTS"  # pakai "indotts" dari preprocessing.yaml

    os.makedirs(os.path.join(out_dir, speaker), exist_ok=True)

    # Ambil semua file .wav
    wav_files = [f for f in os.listdir(in_dir) if f.endswith(".wav")]

    for wav_file in tqdm(wav_files):
        base_name = os.path.splitext(wav_file)[0]
        wav_path = os.path.join(in_dir, wav_file)
        lab_path = os.path.join(in_dir, base_name + ".lab")

        # Pastikan file .lab tersedia
        if not os.path.exists(lab_path):
            print(f"[WARNING] .lab file missing for {base_name}")
            continue

        # Baca dan bersihkan teks
        with open(lab_path, "r", encoding="utf-8") as f:
            text = f.read().strip()
            text = _clean_text(text, cleaners)

        # Baca dan normalisasi audio
        wav, _ = librosa.load(wav_path, sr=sampling_rate)
        wav = wav / np.abs(wav).max() * max_wav_value

        # Simpan audio .wav ke raw_path
        wavfile.write(
            os.path.join(out_dir, speaker, f"{base_name}.wav"),
            sampling_rate,
            wav.astype(np.int16),
        )

        # Simpan teks .lab
        with open(
            os.path.join(out_dir, speaker, f"{base_name}.lab"),
            "w", encoding="utf-8"
        ) as f1:
            f1.write(text)
