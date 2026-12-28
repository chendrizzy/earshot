"""Per-channel tone level in dBFS (sine peak, Hann coherent-gain corrected; independent of clip length):
python check_tones.py clip.wav 440 660. A full-scale sine reads 0 dBFS (up to 1.4 dB low when between FFT bins: Hann scalloping); silence prints null."""
import sys, numpy as np, soundfile as sf
x, sr = sf.read(sys.argv[1], always_2d=True)
x = x[sr:]  # skip first second (startup)
w = np.hanning(len(x)); fr = np.fft.rfftfreq(len(x), 1 / sr)
for f in map(float, sys.argv[2:]):
    out = []
    for c in range(x.shape[1]):
        a = 2 * np.abs(np.fft.rfft(x[:, c] * w))[np.abs(fr - f) < 5].max() / w.sum()
        out.append("null" if a == 0 else f"{20 * np.log10(a):.1f}")
    print(f"{f:.0f} Hz: " + " / ".join(out) + " dBFS (per channel)")
