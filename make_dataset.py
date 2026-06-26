import numpy as np
import os
from scipy.io.wavfile import write

print("Current dir:", os.getcwd())

base_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(base_dir, "dataset")

os.makedirs(dataset_dir, exist_ok=True)

sr = 16000
t = np.linspace(0, 5, sr * 5)

# -------------------------
# Clean signal
# -------------------------
clean = (
    0.6 * np.sin(2 * np.pi * 220 * t) +
    0.3 * np.sin(2 * np.pi * 440 * t)
)

# -------------------------
# Noise
# -------------------------
noise = np.random.normal(0, 0.1, clean.shape)
noisy = clean + noise

# -------------------------
# IMPORTANT: convert to int16 (required by scipy)
# -------------------------
clean_int16 = np.int16(clean / np.max(np.abs(clean)) * 32767)
noisy_int16 = np.int16(noisy / np.max(np.abs(noisy)) * 32767)

# -------------------------
# Save
# -------------------------
write(os.path.join(dataset_dir, "clean.wav"), sr, clean_int16)
write(os.path.join(dataset_dir, "noisy.wav"), sr, noisy_int16)

print("Dataset created SUCCESS ✔")