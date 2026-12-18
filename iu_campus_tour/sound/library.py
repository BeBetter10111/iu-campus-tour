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


# read_file(path) -> mono int16 samples at out_rate; make_sound(samples, rate) -> playable sound.
def load_sounds(read_file, make_sound, out_rate, sound_dir=SOUND_DIR):
    sounds = {name: make_sound(clip, synth.SAMPLE_RATE) for name, clip in synth.build_all().items()}
    for name, file in LOOP_FILES.items():
        path = sound_dir / file
        if path.exists():
            sounds[name] = make_sound(read_file(path), out_rate)
    sounds.setdefault("storm", sounds["rain"])

    car = sound_dir / CAR_FILE
    if car.exists():
        sounds["car"] = make_sound(loop_slice(read_file(car), out_rate, *CAR_LOOP), out_rate)
    brake = sound_dir / BRAKE_FILE
    if brake.exists():
        sounds["brake"] = make_sound(read_file(brake), out_rate)
    hit = sound_dir / HIT_FILE
    if hit.exists():
        sounds["car_hit"] = make_sound(clip(read_file(hit), out_rate, *HIT_CLIP), out_rate)

    for surface, file in STEP_FILES.items():
        path = sound_dir / file
        if path.exists():
            for i, step in enumerate(split_steps(read_file(path), out_rate)):
                sounds[f"step_{surface}{i}"] = make_sound(step, out_rate)
    return sounds


# Step sound names per surface; a surface without recordings borrows road's, then the synth steps.
def step_names(sounds):
    synthetic = [f"step{v}" for v in range(synth.FOOTSTEP_VARIANTS)]
    found = {s: sorted(n for n in sounds if n.startswith(f"step_{s}")) for s in SURFACES}
    fallback = found["road"] or synthetic
    return {s: found[s] or fallback for s in SURFACES}
