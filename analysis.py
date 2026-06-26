import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

def plot(file, title):
    y, sr = librosa.load(file)

    plt.figure(figsize=(10,4))
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)

    librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log')
    plt.title(title)
    plt.colorbar()
    plt.tight_layout()
    plt.show()

plot("dataset/noisy.wav", "Noisy Signal")
plot("results/enhanced.wav", "Enhanced Signal")