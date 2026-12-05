import numpy as np

def bandpass(sig, fs, lo=0.5, hi=8.0):
    X = np.fft.rfft(sig)
    f = np.fft.rfftfreq(len(sig), 1 / fs)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, n=len(sig))

def _spectrum(sig, fs, zp=8):
    sig = np.asarray(sig, float) - np.mean(sig)
    n = len(sig) * zp                              # zero-padding: aniqroq chastota
    X = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), n=n))
    return np.fft.rfftfreq(n, 1 / fs), X

def extract(sig, fs):
    f, X = _spectrum(sig, fs)
    P = X ** 2
    m = (f >= 0.5) & (f <= 3.2)
    f0 = f[m][np.argmax(X[m])]                     # asosiy chastota (yurak urishi)
    tot = P.sum() + 1e-12
    near = lambda c: P[(f >= c - 0.15) & (f <= c + 0.15)].sum() / tot
    b = P[(f >= 0.5) & (f <= 8)]
    p = b / (b.sum() + 1e-12)
    entropy = -np.sum(p * np.log2(p + 1e-12)) / np.log2(len(p))
    return [f0 * 60, near(f0), near(2 * f0), entropy, float(np.std(sig))]
