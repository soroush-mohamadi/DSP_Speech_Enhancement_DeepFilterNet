import soundfile as sf
import numpy as np
import torch
import os
from df.enhance import enhance, init_df

print("STEP 1: loading model...")

model, df_state, _ = init_df()

print("STEP 2: loading audio...")

audio, sr = sf.read("dataset/noisy.wav")

# -----------------------------
# FIX 1: ensure mono channel shape (1, N)
# -----------------------------
if audio.ndim == 1:
    audio = np.expand_dims(audio, axis=0)

# numpy → torch
audio = torch.from_numpy(audio).float()

print("STEP 3: enhancing...")

enhanced = enhance(model, df_state, audio)

os.makedirs("results", exist_ok=True)

sf.write("results/enhanced.wav", enhanced.squeeze().numpy(), sr)

print("DONE ✔")