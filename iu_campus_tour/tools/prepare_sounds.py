import shutil
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

OUT_RATE = 22050
LOOP_SECONDS = 60.0
FADE_SECONDS = 1.0
# Skip the opening of each recording, where fade-ins usually sit.
START_FRACTION = 0.1
PEAK = 0.9
LOOP_SOURCES = ("rain", "thunderstorm", "birds")

SOUND_DIR = config.ASSET_DIR / "sounds"
ORIGINALS_DIR = SOUND_DIR / "originals"


def read_wav(path):
    with wave.open(str(path), "rb") as f:
        channels, width, rate = f.getnchannels(), f.getsampwidth(), f.getframerate()
        raw = np.frombuffer(f.readframes(f.getnframes()), np.uint8)
    if width == 3:
        # Little-endian 24-bit: pad each sample to 32 bits, then shift the sign back down.
        triples = raw.reshape(-1, 3).astype(np.int32)
        data = (triples[:, 0] << 8 | triples[:, 1] << 16 | triples[:, 2] << 24) >> 8
        scale = float(1 << 23)
    elif width == 2:
        data, scale = raw.view(np.int16).astype(np.int32), 32768.0
    else:
        raise ValueError(f"{path.name}: unsupported sample width {width}")
    return data.reshape(-1, channels).mean(axis=1) / scale, rate


def resample(x, rate, out_rate):
    n = int(len(x) * out_rate / rate)
    return np.interp(np.arange(n) * rate / out_rate, np.arange(len(x)), x)


def make_loop(x, rate):
    need = int((LOOP_SECONDS + FADE_SECONDS) * rate)
    start = min(int(len(x) * START_FRACTION), max(len(x) - need, 0))
    x = x[start:start + need]
    fade = min(int(FADE_SECONDS * rate), len(x) // 4)
    loop_len = min(int(LOOP_SECONDS * rate), len(x) - fade)
    out = x[:loop_len].copy()
    # Fade the audio that follows the loop into its start, so the wrap is seamless.
    ramp = np.linspace(0.0, np.pi / 2, fade)
    out[:fade] = x[:fade] * np.sin(ramp) + x[loop_len:loop_len + fade] * np.cos(ramp)
    return out


def write_wav(path, x):
    x = x * (PEAK / max(float(np.max(np.abs(x))), 1e-9))
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(OUT_RATE)
        f.writeframes((np.clip(x, -1.0, 1.0) * 32767).astype(np.int16).tobytes())


def find_source(name):
    for folder in (SOUND_DIR, ORIGINALS_DIR):
        path = folder / f"{name}.wav"
        if path.exists():
            return path
    return None


def main():
    ORIGINALS_DIR.mkdir(exist_ok=True)
    for name in LOOP_SOURCES:
        source = find_source(name)
        if source is None:
            print(f"{name}.wav not found, skipped")
            continue
        x, rate = read_wav(source)
        target = SOUND_DIR / f"{name}_loop.wav"
        write_wav(target, make_loop(resample(x, rate, OUT_RATE), OUT_RATE))
        if source.parent != ORIGINALS_DIR:
            shutil.move(str(source), ORIGINALS_DIR / source.name)
        print(f"{target.name}: {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
