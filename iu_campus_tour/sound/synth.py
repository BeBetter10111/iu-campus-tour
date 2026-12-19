import numpy as np

SAMPLE_RATE = 22050
FOOTSTEP_VARIANTS = 4
SEED = 11


def _rng(offset):
    return np.random.default_rng(SEED + offset)


def _samples(seconds):
    return int(seconds * SAMPLE_RATE)


def _time(seconds):
    return np.arange(_samples(seconds)) / SAMPLE_RATE


# Filters work on the spectrum, so they are circular: a filtered loop stays seamless.
def band(x, low=None, high=None, order=2, rate=SAMPLE_RATE):
    freqs = np.fft.rfftfreq(len(x), 1.0 / rate)
    gain = np.ones_like(freqs)
    if high:
        gain /= np.sqrt(1.0 + (freqs / high) ** (2 * order))
    if low:
        gain /= np.sqrt(1.0 + (low / np.maximum(freqs, 1e-6)) ** (2 * order))
    return np.fft.irfft(np.fft.rfft(x) * gain, len(x))


def white_noise(n, rng):
    return rng.standard_normal(n)


# 1/f amplitude spectrum: deep, rumbling noise.
def brown_noise(n, rng):
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    spectrum = np.fft.rfft(rng.standard_normal(n)) / np.maximum(freqs, 20.0)
    return np.fft.irfft(spectrum, n)


def envelope(n, attack, decay):
    t = np.arange(n) / SAMPLE_RATE
    return np.minimum(t / max(attack, 1e-6), 1.0) * np.exp(-t / decay)


def normalize(x, peak):
    top = float(np.max(np.abs(x)))
    return x * (peak / top) if top > 0.0 else x


def to_int16(x):
    return (np.clip(x, -1.0, 1.0) * 32767).astype(np.int16)


# Bursts that run past the end continue at the start, keeping loops seamless.
def _add_wrapped(buffer, burst, start):
    idx = (start + np.arange(len(burst))) % len(buffer)
    np.add.at(buffer, idx, burst)


def rain_loop(seconds=4.0):
    rng = _rng(1)
    n = _samples(seconds)
    hiss = band(white_noise(n, rng), low=700, high=6000) * 0.35
    drips = np.zeros(n)
    drip_len = _samples(0.02)
    for _ in range(int(seconds * 45)):
        burst = band(white_noise(drip_len, rng), low=1500) * envelope(drip_len, 0.0005, 0.004)
        _add_wrapped(drips, burst * rng.uniform(0.2, 1.0), int(rng.integers(n)))
    return to_int16(normalize(hiss + drips * 0.6, 0.8))


def wind_loop(seconds=6.0):
    rng = _rng(2)
    n = _samples(seconds)
    t = np.arange(n) / n
    body = band(brown_noise(n, rng), low=50, high=700)
    whistle = band(white_noise(n, rng), low=380, high=520, order=4)
    # Whole cycles per loop keep the gusts seamless.
    gust = 0.55 + 0.3 * np.sin(2 * np.pi * 2 * t + 0.7) + 0.15 * np.sin(2 * np.pi * 5 * t)
    return to_int16(normalize((normalize(body, 1.0) + normalize(whistle, 0.25)) * gust, 0.75))


def _chirp(rng):
    d = rng.uniform(0.05, 0.14)
    t = _time(d)
    f0, f1 = rng.uniform(2600, 5200, 2)
    freq = f0 + (f1 - f0) * t / d + 250 * np.sin(2 * np.pi * rng.uniform(20, 45) * t)
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    return np.sin(phase) * np.sin(np.pi * t / d) ** 2


def birds_loop(seconds=8.0, calls=6):
    rng = _rng(3)
    n = _samples(seconds)
    out = np.zeros(n)
    for _ in range(calls):
        start = int(rng.integers(n))
        loudness = rng.uniform(0.3, 1.0)
        for _ in range(int(rng.integers(2, 6))):
            burst = _chirp(rng) * loudness
            _add_wrapped(out, burst, start)
            start += len(burst) + _samples(rng.uniform(0.03, 0.12))
    return to_int16(normalize(out, 0.6))


def crickets_loop(seconds=6.0):
    rng = _rng(4)
    n = _samples(seconds)
    t = np.arange(n) / SAMPLE_RATE
    out = np.zeros(n)
    pulse_len = _samples(0.012)
    pulse = np.sin(np.pi * np.arange(pulse_len) / pulse_len) ** 2
    for carrier, period, pulses, level in ((4600.0, 0.55, 3, 1.0), (4150.0, 0.8, 4, 0.6)):
        period = seconds / round(seconds / period)
        gate = np.zeros(n)
        for k in range(int(round(seconds / period))):
            if rng.random() < 0.2:  # an occasional skipped chirp sounds less mechanical
                continue
            start = _samples(k * period)
            for p in range(pulses):
                _add_wrapped(gate, pulse, start + p * 2 * pulse_len)
        out += np.sin(2 * np.pi * carrier * t) * gate * level
    return to_int16(normalize(out, 0.45))


def thunder(seconds=4.5):
    rng = _rng(5)
    n = _samples(seconds)
    crack = band(white_noise(n, rng), low=150, high=5000) * envelope(n, 0.002, 0.09)
    flutter = 1.0 + 0.6 * normalize(band(white_noise(n, rng), high=4), 1.0)
    rumble = normalize(band(brown_noise(n, rng), low=25, high=220), 1.0) * envelope(n, 0.25, 1.1) * flutter
    return to_int16(normalize(normalize(crack, 0.5) + rumble, 0.95))


def footstep(variant):
    rng = _rng(10 + variant)
    n = _samples(0.16)
    t = np.arange(n) / SAMPLE_RATE
    scuff = band(white_noise(n, rng), low=90, high=900 + 220 * variant) * envelope(n, 0.002, 0.025 + 0.006 * variant)
    thump = np.sin(2 * np.pi * (85 + 9 * variant) * t) * np.exp(-t / 0.035)
    return to_int16(normalize(normalize(scuff, 1.0) + 0.5 * thump, 0.7))


def jump():
    rng = _rng(20)
    n = _samples(0.22)
    swell = np.sin(np.pi * np.arange(n) / n) ** 2
    return to_int16(normalize(band(white_noise(n, rng), low=300, high=1800) * swell, 0.35))


def land():
    rng = _rng(21)
    n = _samples(0.3)
    t = np.arange(n) / SAMPLE_RATE
    thud = np.sin(2 * np.pi * 70 * t) * np.exp(-t / 0.07)
    scuff = normalize(band(white_noise(n, rng), low=80, high=700) * envelope(n, 0.002, 0.05), 0.6)
    return to_int16(normalize(thud + scuff, 0.85))


def _tone(freq, seconds, decay, partials=((1, 1.0),)):
    t = _time(seconds)
    wave = sum(level * np.sin(2 * np.pi * freq * mult * t) for mult, level in partials)
    return wave * envelope(len(t), 0.004, decay)


def click():
    return to_int16(normalize(_tone(1800, 0.06, 0.01) + 0.6 * _tone(900, 0.06, 0.015), 0.5))


def blip():
    return to_int16(normalize(_tone(1320, 0.09, 0.025), 0.3))


BELL = ((1, 1.0), (2, 0.35), (3, 0.12))


def chime():
    out = np.zeros(_samples(1.4))
    for freq, start in ((784.0, 0.0), (1046.5, 0.16)):  # G5 then C6
        note = _tone(freq, 1.2, 0.4, BELL)
        begin = _samples(start)
        out[begin:begin + len(note)] += note
    return to_int16(normalize(out, 0.5))


def build_all():
    sounds = {
        "rain": rain_loop(), "wind": wind_loop(), "birds": birds_loop(), "crickets": crickets_loop(),
        "thunder": thunder(), "jump": jump(), "land": land(),
        "click": click(), "blip": blip(), "chime": chime(),
    }
    for v in range(FOOTSTEP_VARIANTS):
        sounds[f"step{v}"] = footstep(v)
    return sounds
