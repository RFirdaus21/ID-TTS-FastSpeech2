import numpy as np
import os

# Check a few samples for shape consistency
preprocessed_path = "./preprocessed_data/IndoTTS"
speaker = "speaker1"

print("Checking preprocessed data shapes:")
print("="*50)

samples_checked = 0
for filename in os.listdir(os.path.join(preprocessed_path, "duration")):
    if samples_checked >= 3:  # Check first 3 samples
        break
        
    if filename.endswith(".npy") and filename.startswith(f"{speaker}-duration-"):
        basename = filename.replace(f"{speaker}-duration-", "").replace(".npy", "")
        
        duration_file = os.path.join(preprocessed_path, "duration", filename)
        pitch_file = os.path.join(preprocessed_path, "pitch", f"{speaker}-pitch-{basename}.npy")
        energy_file = os.path.join(preprocessed_path, "energy", f"{speaker}-energy-{basename}.npy")
        
        if os.path.exists(pitch_file) and os.path.exists(energy_file):
            duration = np.load(duration_file)
            pitch = np.load(pitch_file)
            energy = np.load(energy_file)
            
            print(f"Sample {basename}:")
            print(f"  Duration length: {len(duration)}")
            print(f"  Pitch length: {len(pitch)}")
            print(f"  Energy length: {len(energy)}")
            print(f"  Lengths match: {len(duration) == len(pitch) == len(energy)}")
            print()
            
            samples_checked += 1

# Also check if there are any zero or negative durations
print("Checking for problematic duration values:")
duration_issues = []
for filename in os.listdir(os.path.join(preprocessed_path, "duration")):
    if filename.endswith(".npy"):
        duration_file = os.path.join(preprocessed_path, "duration", filename)
        duration = np.load(duration_file)
        
        if np.any(duration <= 0):
            duration_issues.append((filename, duration))
            
if duration_issues:
    print(f"Found {len(duration_issues)} files with zero/negative durations:")
    for fname, dur in duration_issues[:3]:  # Show first 3
        print(f"  {fname}: {dur}")
else:
    print("No zero/negative duration values found.")
