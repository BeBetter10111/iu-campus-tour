import numpy as np

import config
from sound import synth

SOUND_DIR = config.ASSET_DIR / "sounds"
LOOP_FILES = {"rain": "rain_loop.wav", "storm": "thunderstorm_loop.wav", "birds": "birds_loop.wav"}
STEP_FILES = {"road": "footstep_on_road.wav", "snow": "footstep-in-the-snow.wav",
              "grass": "footstep-forestgrass.wav"}
CAR_FILE = "car.mp3"
# car.mp3 is a pass-by that swells to the end; its steady stretch (seconds) makes the engine loop.
CAR_LOOP = (1.5, 4.2)
LOOP_FADE_SECONDS = 0.3
BRAKE_FILE = "car_brake.wav"
HIT_FILE = "originals/the-car-hits-a-person.flac"
# The screech-and-impact stretch of the hit recording (seconds); before it a car only approaches.
HIT_CLIP = (6.3, 9.6)
CLIP_FADE_SECONDS = 0.05
SURFACES = tuple(STEP_FILES)

# Cutting a footstep recording into single steps.
ENVELOPE_SECONDS = 0.01
ONSET_LEVEL = 0.3
MIN_STEP_GAP = 0.18
PRE_ROLL = 0.01
MAX_STEP_SECONDS = 0.35
MIN_STEP_SECONDS = 0.08
STEP_FADE_SECONDS = 0.03
KEEP_LEVEL = 0.25
STEP_PEAK = 0.7

# World sounds that get a muffled copy (heard through a building or as an echo) and a reverb copy.
SPATIAL_ONE_SHOTS = ("brake", "car_hit", "jump", "land")
MUFFLED_LOUDNESS = 0.8
# The reverb impulse: a short pre-delay, then noise fading by 60 dB over REVERB_SECONDS, darkened.
REVERB_PREDELAY = 0.012
REVERB_DECAY_DB = 60.0
REVERB_TONE_HZ = 3500.0
REVERB_PEAK = 0.6
REVERB_SEED = 5
VARIANT_SUFFIXES = ("_muffled", "_wet")


def _envelope(x, rate):
    window = max(1, int(ENVELOPE_SECONDS * rate))
    return np.convolve(np.abs(x), np.ones(window) / window, "same")


def split_steps(samples, rate):
    x = np.asarray(samples, float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    env = _envelope(x, rate)
    peak = float(env.max()) if len(env) else 0.0
    if peak <= 0.0:
        return []
    above = env > ONSET_LEVEL * peak
    onsets = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    if above[0]:
        onsets = np.concatenate(([0], onsets))
    kept = []
    for onset in onsets:
        if not kept or onset - kept[-1] >= MIN_STEP_GAP * rate:
            kept.append(int(onset))

    pre, longest = int(PRE_ROLL * rate), int(MAX_STEP_SECONDS * rate)
    steps = []
    for i, onset in enumerate(kept):
        start = max(onset - pre, 0)
        end = min(start + longest, len(x))
        if i + 1 < len(kept):
            end = min(end, kept[i + 1] - pre)  # stop before the next step begins
        step = x[start:end].copy()
        if len(step) < MIN_STEP_SECONDS * rate or env[start:end].max() < KEEP_LEVEL * peak:
            continue
        fade = min(int(STEP_FADE_SECONDS * rate), len(step))
        step[len(step) - fade:] *= np.linspace(1.0, 0.0, fade)
        steps.append(synth.to_int16(synth.normalize(step / 32768.0, STEP_PEAK)))
    return steps


# Crossfade the audio after `end` into `start`, so the slice repeats without a seam.
def loop_slice(samples, rate, start, end, fade=LOOP_FADE_SECONDS):
    x = np.asarray(samples, float)
    a, b, n = int(start * rate), int(end * rate), int(fade * rate)
    b = min(b, len(x) - n)
    out = x[a:b].copy()
    ramp = np.linspace(0.0, np.pi / 2, n)
    out[:n] = x[a:a + n] * np.sin(ramp) + x[b:b + n] * np.cos(ramp)
    return np.clip(out, -32768, 32767).astype(np.int16)


# The stretch start..end (seconds) as a one-shot, faded in and out so it doesn't click.
def clip(samples, rate, start, end, fade=CLIP_FADE_SECONDS):
    x = np.asarray(samples, float)
    out = x[int(start * rate):int(end * rate)].copy()
    n = min(int(fade * rate), len(out) // 2)
    if n:
        ramp = np.linspace(0.0, 1.0, n)
        out[:n] *= ramp
        out[len(out) - n:] *= ramp[::-1]
    return np.clip(out, -32768, 32767).astype(np.int16)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def _fast_length(n):
    return 1 << max(0, (n - 1).bit_length())


# Low-passed at SOUND_MUFFLE_HZ, as heard through a wall. A loop is filtered circularly so it stays
# seamless; a one-shot is padded first, which is faster and keeps its tail from wrapping round.
def muffled(samples, rate, loop=False):
    x = np.asarray(samples, float)
    padded = x if loop else np.pad(x, (0, _fast_length(len(x)) - len(x)))
    out = synth.band(padded, high=config.SOUND_MUFFLE_HZ, order=3, rate=rate)[:len(x)]
    level = _rms(out)
    if level > 0.0:
        out *= MUFFLED_LOUDNESS * _rms(x) / level
    return np.clip(out, -32768, 32767).astype(np.int16)


# Spectrum of the reverb impulse at an FFT size, made once per rate, length and size.
_impulse_spectra = {}


def _reverb_spectrum(rate, size):
    key = (rate, config.REVERB_SECONDS, size)
    if key not in _impulse_spectra:
        _impulse_spectra[key] = np.fft.rfft(_reverb_impulse(rate), size)
    return _impulse_spectra[key]


def _reverb_impulse(rate):
    n = int(config.REVERB_SECONDS * rate)
    t = np.arange(n) / rate
    noise = np.random.default_rng(REVERB_SEED).standard_normal(n)
    impulse = synth.band(noise, high=REVERB_TONE_HZ, rate=rate) * 10.0 ** (-REVERB_DECAY_DB / 20.0 * t
                                                                            / config.REVERB_SECONDS)
    impulse[:int(REVERB_PREDELAY * rate)] = 0.0
    return impulse


# Only the reverberation of a one-shot (no dry sound), REVERB_SECONDS longer than it.
def reverb_tail(samples, rate):
    x = np.asarray(samples, float)
    n = len(x) + int(config.REVERB_SECONDS * rate) - 1
    size = _fast_length(n)
    wet = np.fft.irfft(np.fft.rfft(x, size) * _reverb_spectrum(rate, size), size)[:n]
    peak = float(np.abs(wet).max()) if n else 0.0
    if peak > 0.0:
        wet *= REVERB_PEAK * float(np.abs(x).max()) / peak
    return np.clip(wet, -32768, 32767).astype(np.int16)


def _add_variants(raw):
    for name in [n for n in raw if n.startswith("step") or n in SPATIAL_ONE_SHOTS]:
        samples, rate = raw[name]
        raw[f"{name}_muffled"] = (muffled(samples, rate), rate)
        raw[f"{name}_wet"] = (reverb_tail(samples, rate), rate)
    if "car" in raw:
        raw["car_muffled"] = (muffled(*raw["car"], loop=True), raw["car"][1])
    if "thunder" in raw:
        raw["thunder_wet"] = (reverb_tail(*raw["thunder"]), raw["thunder"][1])


# read_file(path) -> mono int16 samples at out_rate; make_sound(samples, rate) -> playable sound.
def load_sounds(read_file, make_sound, out_rate, sound_dir=SOUND_DIR):
    raw = {name: (samples, synth.SAMPLE_RATE) for name, samples in synth.build_all().items()}
    for name, file in LOOP_FILES.items():
        path = sound_dir / file
        if path.exists():
            raw[name] = (read_file(path), out_rate)

    car = sound_dir / CAR_FILE
    if car.exists():
        raw["car"] = (loop_slice(read_file(car), out_rate, *CAR_LOOP), out_rate)
    brake = sound_dir / BRAKE_FILE
    if brake.exists():
        raw["brake"] = (read_file(brake), out_rate)
    hit = sound_dir / HIT_FILE
    if hit.exists():
        raw["car_hit"] = (clip(read_file(hit), out_rate, *HIT_CLIP), out_rate)

    for surface, file in STEP_FILES.items():
        path = sound_dir / file
        if path.exists():
            for i, step in enumerate(split_steps(read_file(path), out_rate)):
                raw[f"step_{surface}{i}"] = (step, out_rate)

    _add_variants(raw)
    sounds = {name: make_sound(samples, rate) for name, (samples, rate) in raw.items()}
    sounds.setdefault("storm", sounds["rain"])
    return sounds


# Step sound names per surface; a surface without recordings borrows road's, then the synth steps.
def step_names(sounds):
    synthetic = [f"step{v}" for v in range(synth.FOOTSTEP_VARIANTS)]
    found = {s: sorted(n for n in sounds if n.startswith(f"step_{s}") and not n.endswith(VARIANT_SUFFIXES))
             for s in SURFACES}
    fallback = found["road"] or synthetic
    return {s: found[s] or fallback for s in SURFACES}
