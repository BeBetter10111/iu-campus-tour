import numpy as np
from PIL import Image, ImageDraw

import config
from graphics.texture import Texture

FLOOR_H = config.FLOOR_HEIGHT
TILE_W = 3 * FLOOR_H
PX_PER_M = 40

WHITE = (240, 240, 236)
MAROON = (118, 34, 52)
MAROON_BAND = (150, 42, 58)
FRAME = (104, 62, 44)
GLASS = (92, 108, 124)
CONCRETE = (150, 150, 146)
BEIGE = (226, 220, 206)
ROOF = (140, 140, 136)

IU_RED = (164, 36, 44)
IU_RED_DARK = (132, 28, 36)
IU_GLASS = (196, 118, 66)
IU_FRAME = (226, 226, 220)
LOGO_FILE = "logo-iu.png"

GRASS_TILE = 16.0
ASPHALT_TILE = 4.0
MARKED_TILE = 8.0
PAVING_TILE = 2.0
CONCRETE_TILE = 4.0
SIDEWALK_TILE = 2.0


def _load_image(name, mode, tag=None):
    for ext in (".png", ".jpg"):
        path = config.TEXTURE_DIR / f"{name}{ext}"
        if path.exists():
            img = Image.open(path).convert(mode).convert("RGBA")
            if tag:
                print(f"[{tag}] {name.split('_', 1)[1]}: using real image {path.name}")
            return np.asarray(img.transpose(Image.Transpose.FLIP_TOP_BOTTOM))
    return None



def _px(m):
    return int(round(m * PX_PER_M))


def _window(d, cx, cy, w, h, glass=GLASS, frame=FRAME, surround=None, surround_pad=0.35):
    H = _px(FLOOR_H)

    def box(w_, h_):
        return (_px(cx - w_ / 2), H - _px(cy + h_ / 2), _px(cx + w_ / 2), H - _px(cy - h_ / 2))

    if surround:
        d.rectangle(box(w + 2 * surround_pad, h + 2 * surround_pad), fill=surround)
    d.rectangle(box(w, h), fill=frame)
    d.rectangle(box(w - 0.18, h - 0.18), fill=glass)
    d.line((_px(cx - w / 2 + 0.09), H - _px(cy), _px(cx + w / 2 - 0.09), H - _px(cy)), fill=frame, width=2)


RECESS_DEPTH = 0.30
WINDOW_LAYOUTS = {
    "maroon": {"cy": FLOOR_H * 0.52, "w": 1.5, "h": 1.4, "surround": WHITE, "reveal": WHITE},
    "white":  {"cy": FLOOR_H * 0.50, "w": 1.7, "h": 1.25, "surround": None, "reveal": WHITE},
    "plain":  {"cy": FLOOR_H * 0.52, "w": 1.3, "h": 1.1, "surround": None, "reveal": BEIGE},
    "iu_grid": {"cy": FLOOR_H * 0.50, "w": 1.9, "h": 1.7, "surround": None, "reveal": WHITE},
    "iu_wing": {"cy": FLOOR_H * 0.50, "w": 1.7, "h": 1.5, "surround": None, "reveal": WHITE},
}
_WINDOW_CENTERS = tuple((i + 0.5) * FLOOR_H for i in range(3))
_NO_WINDOWS = {"roof", "white_plain", "interior_ceiling", "fence", "stair", "stone", "interior_floor",
               "concrete", "interior_wall", "iu_tower", "iu_crown", "iu_glass", "iu_sign", "iu_logo"}


def _layout_key(kind):
    if kind in _NO_WINDOWS or kind.startswith("reveal_"):
        return None
    return kind if kind in WINDOW_LAYOUTS else "plain"


def window_layout(kind):
    key = _layout_key(kind)
    if key is None or any((config.TEXTURE_DIR / f"facade_{kind}{ext}").exists() for ext in (".png", ".jpg")):
        return None
    L = WINDOW_LAYOUTS[key]
    return {"centers": _WINDOW_CENTERS, "cy": L["cy"], "w": L["w"], "h": L["h"],
            "depth": RECESS_DEPTH, "reveal_kind": f"reveal_{key}"}


def _box(d, cx, cy, w, h, fill):
    H = _px(FLOOR_H)
    d.rectangle((_px(cx - w / 2), H - _px(cy + h / 2), _px(cx + w / 2), H - _px(cy - h / 2)), fill=fill)


def _iu_windows(d, key, panel=None):
    L = WINDOW_LAYOUTS[key]
    for cx in _WINDOW_CENTERS:
        if panel:
            _box(d, cx, L["cy"], L["w"] + 2 * panel[0], L["h"] + 2 * panel[1], WHITE)
        _window(d, cx, L["cy"], L["w"], L["h"], glass=IU_GLASS, frame=IU_FRAME)


def _iu_glass():
    W = H = _px(FLOOR_H)
    t = np.linspace(1.08, 0.82, H)[:, None, None]
    rgb = np.array(IU_GLASS, float)[None, None, :] * t * np.ones((1, W, 1))
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for k in range(4):
        x = _px(k * 1.2)
        d.rectangle((x - 2, 0, x + 1, H), fill=(110, 70, 46))
    d.rectangle((0, H - _px(0.32), W, H), fill=IU_FRAME)
    d.rectangle((0, H - _px(2.5) - 1, W, H - _px(2.5) + 1), fill=(110, 70, 46))
    return img


def _iu_sign():
    from core.ui import load_font
    W, H = 2000, 120
    img = Image.new("RGB", (W, H), IU_RED)
    d = ImageDraw.Draw(img)
    for text, size, y, color in (("VIETNAM NATIONAL UNIVERSITY - HCM", 28, 6, (236, 236, 236)),
                                 ("INTERNATIONAL UNIVERSITY", 72, 42, (248, 248, 248))):
        font = load_font(size, bold=True)
        box = font.getbbox(text)
        d.text(((W - (box[2] - box[0])) // 2 - box[0], y - box[1]), text, font=font, fill=color)
    return img


def _iu_logo():
    size = 512
    img = Image.new("RGBA", (size, size), (*IU_RED, 255))
    path = config.TEXTURE_DIR / LOGO_FILE
    if path.exists():
        logo = Image.open(path).convert("RGBA").resize((size - 24, size - 24), Image.Resampling.LANCZOS)
        img.alpha_composite(logo, (12, 12))
    else:
        d = ImageDraw.Draw(img)
        d.ellipse((12, 12, size - 12, size - 12), fill=WHITE)
        d.ellipse((60, 60, size - 60, size - 60), fill=(28, 60, 150))
    return img.convert("RGB")


def _three_windows(d, key):
    L = WINDOW_LAYOUTS[key]
    for cx in _WINDOW_CENTERS:
        _window(d, cx, L["cy"], L["w"], L["h"], surround=L["surround"])


def _make(kind):
    W, H = _px(TILE_W), _px(FLOOR_H)
    solid = {
        "roof": ((_px(6), _px(6)), ROOF),
        "white_plain": ((W, H), WHITE),
        "interior_ceiling": ((_px(6), _px(6)), (246, 245, 242)),
        "fence": ((16, 16), (88, 94, 102)),
        "stair": ((16, 16), (234, 233, 229)),
    }
    if kind in solid:
        return Image.new("RGB", *solid[kind])
    if kind.startswith("reveal_"):
        L = WINDOW_LAYOUTS.get(kind[len("reveal_"):], WINDOW_LAYOUTS["plain"])
        return Image.new("RGB", (16, 16), tuple(int(c * 0.92) for c in L["reveal"]))
    if kind == "stone":
        rng = np.random.default_rng(31)
        return Image.fromarray(np.clip(np.array([176, 172, 164]) + rng.normal(0, 6, (64, 64, 3)), 0, 255).astype(np.uint8))
    if kind == "interior_floor":
        size = _px(2)
        img = Image.new("RGB", (size, size), (204, 202, 196))
        d = ImageDraw.Draw(img)
        step = size // 4
        for k in range(4):
            d.line((k * step, 0, k * step, size), fill=(166, 164, 158), width=2)
            d.line((0, k * step, size, k * step), fill=(166, 164, 158), width=2)
        return img

    if kind == "iu_glass":
        return _iu_glass()
    if kind == "iu_sign":
        return _iu_sign()
    if kind == "iu_logo":
        return _iu_logo()

    background = {"iu_grid": IU_RED, "iu_tower": IU_RED, "iu_crown": IU_RED, "iu_wing": WHITE,
                  "maroon": MAROON, "white": WHITE, "concrete": CONCRETE, "interior_wall": (238, 236, 230)}
    img = Image.new("RGB", (W, H), background.get(kind, BEIGE))
    d = ImageDraw.Draw(img)
    if kind == "maroon":
        _three_windows(d, "maroon")
    elif kind == "white":
        d.rectangle((0, H - _px(0.14), W, H), fill=MAROON_BAND)
        _three_windows(d, "white")
    elif kind == "iu_grid":
        _iu_windows(d, "iu_grid", panel=(0.55, 0.45))
    elif kind == "iu_wing":
        L = WINDOW_LAYOUTS["iu_wing"]
        cx = _WINDOW_CENTERS[2] - L["w"] / 2 - 0.75
        _box(d, cx, L["cy"], 1.2, L["h"], IU_RED)
        _iu_windows(d, "iu_wing")
    elif kind == "iu_tower":
        d.rectangle((0, H - _px(0.12), W, H), fill=IU_RED_DARK)
    elif kind == "iu_crown":
        for cx in _WINDOW_CENTERS:
            _box(d, cx, 2.25, 2.9, 1.9, (52, 54, 60))
    elif kind == "concrete":
        d.rectangle((0, H - _px(0.2), W, H), fill=(120, 120, 116))
    elif kind == "interior_wall":
        d.rectangle((0, H - _px(0.14), W, H), fill=(196, 192, 184))
    else:
        _three_windows(d, "plain")
    return img


_cache = {}


def facade_texture(kind="plain"):
    if kind not in _cache:
        arr = _load_image(f"facade_{kind}", "RGB", "Facade")
        if arr is None:
            arr = np.asarray(_make(kind).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM))
        _cache[kind] = Texture(arr)
    return _cache[kind]



def _periodic_noise(size, beta, rng):
    f = np.fft.fft2(rng.standard_normal((size, size)))
    fx = np.fft.fftfreq(size)[:, None]
    fy = np.fft.fftfreq(size)[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)
    r[0, 0] = 1.0
    n = np.real(np.fft.ifft2(f / r ** beta))
    return (n - n.mean()) / (n.std() + 1e-9)


def _to_rgba(rgb):
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, np.uint8)], axis=2)


def grass_array(size=512, seed=7):
    rng = np.random.default_rng(seed)
    big, mid, fine = (_periodic_noise(size, b, rng) for b in (1.6, 1.0, 0.4))
    base = np.array([80, 124, 58], dtype=np.float64)
    tint = np.array([14, 18, 10], dtype=np.float64)
    rgb = base + big[..., None] * tint * 0.45 + mid[..., None] * tint * 0.35 + fine[..., None] * np.array([7, 9, 5])
    return _to_rgba(rgb)


def asphalt_array(size=256, marked=False, seed=11):
    rng = np.random.default_rng(seed)
    n1, n2 = _periodic_noise(size, 1.0, rng), _periodic_noise(size, 0.2, rng)
    rgb = np.array([60, 62, 66], dtype=np.float64) + n1[..., None] * 3 + n2[..., None] * 5
    rgb[rng.random((size, size)) > 0.985] += 22
    img = _to_rgba(rgb)
    if marked:
        white = np.array([225, 225, 220, 255], np.uint8)
        w = max(2, size // 64)
        for u0 in (0.045, 0.955 - w / size):
            c = int(u0 * size)
            img[:, c:c + w] = white
        c = size // 2 - w // 2
        img[: int(size * 3 / 8), c:c + w] = white
    return img


def crossing_array(size=64):
    img = asphalt_array(size=size, seed=13)
    img[:, : size // 2, :3] = np.clip(img[:, : size // 2, :3].astype(int) + 165, 0, 236).astype(np.uint8)
    return img


def paving_array(size=256, seed=5):
    rng = np.random.default_rng(seed)
    cells = 8
    step = size // cells
    rgb = np.zeros((size, size, 3))
    for cy in range(cells):
        for cx in range(cells):
            rgb[cy * step:(cy + 1) * step, cx * step:(cx + 1) * step] = np.array([188, 184, 174]) + rng.normal(0, 5)
    rgb += _periodic_noise(size, 0.3, rng)[..., None] * 3
    rgb[:, ::step] -= 38
    rgb[::step, :] -= 38
    return _to_rgba(rgb)


def concrete_array(size=256, seed=3):
    rng = np.random.default_rng(seed)
    rgb = np.array([150, 148, 142], dtype=np.float64) + _periodic_noise(size, 0.8, rng)[..., None] * 6 \
        + _periodic_noise(size, 0.2, rng)[..., None] * 4
    return _to_rgba(rgb)


def sidewalk_array(size=256, seed=9):
    rng = np.random.default_rng(seed)
    cells = 8
    step = size // cells
    img = Image.new("RGB", (size, size), (176, 100, 94))
    d = ImageDraw.Draw(img)
    for cy in range(cells):
        for cx in range(cells):
            x0, y0 = cx * step, cy * step
            shade = int(rng.normal(0, 4))
            base = (178 + shade, 102 + shade, 96 + shade)
            d.rectangle((x0, y0, x0 + step, y0 + step), fill=base)
            light = (198 + shade, 128 + shade, 118 + shade)
            flip = (cx + cy) % 2
            box = (x0 - step // 2, y0 - step // 2, x0 + step // 2, y0 + step // 2) if flip else \
                  (x0 + step // 2, y0 + step // 2, x0 + step * 3 // 2, y0 + step * 3 // 2)
            d.arc(box, 0, 360, fill=light, width=2)
            inner = tuple(v + (step // 6 if k < 2 else -step // 6) for k, v in enumerate(box))
            d.arc(inner, 0, 360, fill=light, width=1)
            d.rectangle((x0, y0, x0 + step - 1, y0 + step - 1), outline=(150, 82, 78))
    arr = np.asarray(img, dtype=np.float64) + _periodic_noise(size, 0.4, rng)[..., None] * 3
    return _to_rgba(arr)


_GROUND = {"grass": grass_array, "asphalt": asphalt_array,
           "asphalt_marked": lambda: asphalt_array(marked=True), "paving": paving_array,
           "concrete": concrete_array, "crossing": crossing_array, "sidewalk": sidewalk_array}
_ground_cache = {}


def ground_texture(kind):
    if kind not in _ground_cache:
        arr = _load_image(f"ground_{kind}", "RGBA", "Ground")
        _ground_cache[kind] = Texture(arr if arr is not None else _GROUND[kind]())
    return _ground_cache[kind]



FOLIAGE_SHADES = 8
_FOLIAGE_RGB = [(52, 104, 44), (64, 118, 48), (78, 132, 54), (58, 110, 62),
                (88, 138, 58), (46, 94, 52), (72, 124, 66), (96, 142, 62)]
_veg_cache = {}


def foliage_array(size=128):
    rng = np.random.default_rng(21)
    img = np.zeros((size, size, 3))
    col_w = size // FOLIAGE_SHADES
    vv = np.linspace(0.62, 1.12, size)[:, None]
    for k, base in enumerate(_FOLIAGE_RGB):
        block = np.array(base, float)[None, None, :] * vv[:, :, None] * np.ones((1, col_w, 1))
        block += rng.normal(0, 5, block.shape)
        img[:, k * col_w:(k + 1) * col_w] = block
    return _to_rgba(img)


def trunk_array(size=32):
    rng = np.random.default_rng(22)
    vv = np.linspace(0.75, 1.1, size)[:, None, None]
    rgb = np.array([104, 76, 52], float)[None, None, :] * vv * np.ones((1, size, 1))
    return _to_rgba(rgb + rng.normal(0, 4, rgb.shape))


def vegetation_textures():
    if "v" not in _veg_cache:
        out = []
        for name, make in (("foliage", foliage_array), ("trunk", trunk_array)):
            arr = _load_image(f"veg_{name}", "RGBA")
            out.append(Texture(arr if arr is not None else make()))
        _veg_cache["v"] = tuple(out)
    return _veg_cache["v"]
