"""Line-for-line numpy port of tikonen/farina_sweep (GNU Octave, MIT, Copyright 2022-2024 Teemu Ikonen),
commit 100442d612b721078662bc2674f2869781c650b1: sinelog.m, isinelog.m, padzero.m and the deconvolution and
main-impulse cut of analyze.m. Test-only independent reference for earshot.spectral (spec v0.4 section 3.1 R3:
Octave is not installed, so this checked port is used; tests/test_spectral.py checks it on the unity-gain and
37-sample-delay vectors before using it). Octave indices are 1-based; each conversion is marked.
"""
import numpy as np


def sinelog(t, T, f1, f2):
    R = np.log(f2 / f1)
    return np.sin(2 * np.pi * f1 * T / R * (np.exp(R * t / T) - 1))


def isinelog(t, T, f1, f2):
    x = sinelog(t, T, f1, f2)
    return np.flip(x) / np.exp(t / T * np.log(f2 / f1))


def padzero(x, l):
    return np.concatenate([x, np.zeros(l - len(x))]) if l > 0 else np.concatenate([np.zeros(abs(l) - len(x)), x])


def timebase(T, fs):
    return np.arange(int(round(T * fs)) + 1) / fs  # Octave [0:1/fs:T]


def nthharmonic(N, T, f1, f2):
    return -T * np.log(N) / np.log(f2 / f1)


def analyze_ir(y, T, f1, f2, fs):
    """analyze.m up to the main impulse: returns (h, hfundamental, cutn0) with cutn0 the 0-based index of
    h where hfundamental starts. Assumes y starts at t=0 and its length is the sweep length."""
    tdelta = T * .1
    y = padzero(y, int(round(fs * tdelta)) + len(y))
    t = timebase(T, fs)
    f = isinelog(t, T, f1, f2)
    f = padzero(f, len(y))
    H = np.fft.fft(y) * np.fft.fft(f)
    H[0] = 0  # No DC
    h = np.real(np.fft.ifft(H))
    cut = nthharmonic(1.05, T, f1, f2) + T
    cutn = int(round(cut * fs))
    hf = h[cutn - 1:]  # Octave h(cutn:end)
    hf = hf * len(hf) / len(h)
    return h, hf, cutn - 1
