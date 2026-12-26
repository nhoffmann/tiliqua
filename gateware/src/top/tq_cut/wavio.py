# SPDX-License-Identifier: CERN-OHL-S-2.0
"""WAV helpers for the TQ-CUT sims: 16-bit PCM <-> int16 frames, latency."""

import wave

import numpy as np

FS = 48000


def read_wav(path, lanes=4):
    """16-bit WAV -> int16 array (n, lanes): file channel c -> lane c, rest 0."""
    with wave.open(path) as w:
        ch, sw, fs = w.getnchannels(), w.getsampwidth(), w.getframerate()
        data = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: 16-bit PCM expected, got {8 * sw}-bit")
    if fs != FS:
        raise ValueError(f"{path}: {FS} Hz expected, got {fs} (tools/make_corpus.py makes 48 kHz)")
    x = np.frombuffer(data, dtype="<i2").reshape(-1, ch)
    out = np.zeros((len(x), lanes), dtype=np.int16)
    out[:, :min(ch, lanes)] = x[:, :lanes]
    return out


def write_wav(path, x):
    """int16 array (n, channels) -> 16-bit WAV."""
    x = np.asarray(x, dtype="<i2")
    if x.ndim == 1:
        x = x[:, None]
    with wave.open(path, "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(FS)
        w.writeframes(np.ascontiguousarray(x).tobytes())


def volts(v):
    """CV in volts -> raw ASQ (+-8.192 V full scale)."""
    return int(np.clip(round(v / 8.192 * 32768), -32768, 32767))


def first_onset(x, threshold=0.5):
    """Index of the first sample with |x| >= threshold x max |x|, or None."""
    a = np.abs(np.asarray(x, dtype=np.float64))
    if a.max() == 0:
        return None
    return int(np.argmax(a >= threshold * a.max()))


def latency_samples(x_in, y_out, threshold=0.5):
    """Delay of the first onset (click) from input to output, in samples."""
    i, o = first_onset(x_in, threshold), first_onset(y_out, threshold)
    if i is None or o is None:
        return None
    return o - i
