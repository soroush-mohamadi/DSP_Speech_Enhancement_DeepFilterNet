import numpy as np
import soundfile as sf

def snr(clean, enhanced):
    noise = clean - enhanced
    return 10 * np.log10(np.sum(clean**2) / np.sum(noise**2))

clean, sr = sf.read("dataset/clean.wav")
enhanced, _ = sf.read("results/enhanced.wav")

score = snr(clean, enhanced)

print("SNR Improvement (dB):", score)