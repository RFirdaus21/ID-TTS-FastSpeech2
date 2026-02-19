import numpy as np
import os
from text import text_to_sequence

# Load preprocessed data for a sample file
preprocessed_path = "./preprocessed_data/IndoTTS"
sample_basename = "audio_00001"
speaker = "speaker1"

# Load the preprocessed files
duration_path = os.path.join(preprocessed_path, "duration", f"{speaker}-duration-{sample_basename}.npy")
pitch_path = os.path.join(preprocessed_path, "pitch", f"{speaker}-pitch-{sample_basename}.npy")
energy_path = os.path.join(preprocessed_path, "energy", f"{speaker}-energy-{sample_basename}.npy")

if os.path.exists(duration_path) and os.path.exists(pitch_path):
    duration = np.load(duration_path)
    pitch = np.load(pitch_path)
    energy = np.load(energy_path)
    
    print(f"Sample: {sample_basename}")
    print(f"Duration shape: {duration.shape}")
    print(f"Pitch shape: {pitch.shape}")
    print(f"Energy shape: {energy.shape}")
    print(f"Duration values: {duration}")
    print(f"Pitch values: {pitch}")
    print(f"Sum of durations: {np.sum(duration)}")
    print()
    
    # Check if lengths match
    if len(duration) == len(pitch):
        print("✓ Duration and pitch lengths match")
    else:
        print(f"✗ Duration length ({len(duration)}) != Pitch length ({len(pitch)})")
        
    # Load text data to check phoneme count
    with open(os.path.join(preprocessed_path, "train.txt"), "r", encoding="utf-8") as f:
        for line in f.readlines():
            parts = line.strip().split("|")
            if len(parts) >= 4 and parts[0] == sample_basename:
                text = parts[2]
                phone = text_to_sequence(text, ['english_cleaners'])
                print(f"Text: {text}")
                print(f"Phoneme sequence length: {len(phone)}")
                print(f"Phoneme sequence: {phone}")
                break
else:
    print(f"Files not found for {sample_basename}")

# Check multiple samples
print("\n" + "="*50)
print("Checking multiple samples:")
print("="*50)

count = 0
for filename in os.listdir(os.path.join(preprocessed_path, "duration")):
    if count >= 5:  # Check first 5 samples
        break
    
    if filename.endswith(".npy"):
        basename = filename.replace(f"{speaker}-duration-", "").replace(".npy", "")
        
        duration_file = os.path.join(preprocessed_path, "duration", filename)
        pitch_file = os.path.join(preprocessed_path, "pitch", f"{speaker}-pitch-{basename}.npy")
        
        if os.path.exists(pitch_file):
            duration = np.load(duration_file)
            pitch = np.load(pitch_file)
            
            print(f"{basename}: duration={len(duration)}, pitch={len(pitch)}, match={len(duration)==len(pitch)}")
            count += 1
