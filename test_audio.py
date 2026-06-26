import soundfile as sf
import numpy as np

sr = 16000
x = np.sin(2*np.pi*220*np.linspace(0,1,sr))

sf.write("test.wav", x, sr)

print("OK")