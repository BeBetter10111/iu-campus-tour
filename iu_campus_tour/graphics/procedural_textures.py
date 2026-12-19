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
GRAVEL_TILE = 3.0


def _load_image(name, mode):
    for ext in (".png", ".jpg"):
        path = config.TEXTURE_DIR / f"{name}{ext}"
        if path.exists():
            img = Image.open(path).convert(mode).convert("RGBA")
            return np.asarray(img.transpose(Image.Transpose.FLIP_TOP_BOTTOM))
    return None


def _px(m):
    return int(round(m * PX_PER_M))


def _rect_px(cx, cy, w, h):
    floor_px = _px(FLOOR_H)
    return (_px(cx - w / 2), floor_px - _px(cy + h / 2), _px(cx + w / 2), floor_px - _px(cy - h / 2))


def _window(d, cx, cy, w, h, glass=GLASS, frame=FRAME, surround=None, surround_pad=0.35):
    floor_px = _px(FLOOR_H)
    if surround:
        d.rectangle(_rect_px(cx, cy, w + 2 * surround_pad, h + 2 * surround_pad), fill=surround)
    d.rectangle(_rect_px(cx, cy, w, h), fill=frame)
    d.rectangle(_rect_px(cx, cy, w - 0.18, h - 0.18), fill=glass)
    d.line((_px(cx - w / 2 + 0.09), floor_px - _px(cy), _px(cx + w / 2 - 0.09), floor_px - _px(cy)),
           fill=frame, width=2)


RECESS_DEPTH = 0.30
WINDOW_LAYOUTS = {
    "maroon":  {"cy": FLOOR_H * 0.52, "w": 1.5, "h": 1.4, "surround": WHITE, "reveal": WHITE},
    "white":   {"cy": FLOOR_H * 0.50, "w": 1.7, "h": 1.25, "surround": None, "reveal": WHITE},
    "plain":   {"cy": FLOOR_H * 0.52, "w": 1.3, "h": 1.1, "surround": None, "reveal": BEIGE},
    "iu_grid": {"cy": FLOOR_H * 0.50, "w": 1.9, "h": 1.7, "surround": None, "reveal": WHITE},
    "iu_wing": {"cy": FLOOR_H * 0.50, "w": 1.7, "h": 1.5, "surround": None, "reveal": WHITE},
}
_WINDOW_CENTERS = tuple((i + 0.5) * FLOOR_H for i in range(3))
_NO_WINDOWS = {"roof", "white_plain", "fence", "stair", "stone",
               "concrete", "iu_tower", "iu_crown", "iu_glass", "iu_sign", "iu_logo"}


def _layout_key(kind):
    if kind in _NO_WINDOWS or kind.startswith("reveal_"):
        return None
    return kind if kind in WINDOW_LAYOUTS else "plain"


def window_layout(kind):
    key = _layout_key(kind)
    if key is None or any((config.TEXTURE_DIR / f"facade_{kind}{ext}").exists() for ext in (".png", ".jpg")):
        return None
    layout = WINDOW_LAYOUTS[key]
    return {"centers": _WINDOW_CENTERS, "cy": layout["cy"], "w": layout["w"], "h": layout["h"],
            "depth": RECESS_DEPTH, "reveal_kind": f"reveal_{key}"}


def _box(d, cx, cy, w, h, fill):
    d.rectangle(_rect_px(cx, cy, w, h), fill=fill)


def _iu_windows(d, key, panel=None):
    layout = WINDOW_LAYOUTS[key]
    for cx in _WINDOW_CENTERS:
        if panel:
            _box(d, cx, layout["cy"], layout["w"] + 2 * panel[0], layout["h"] + 2 * panel[1], WHITE)
        _window(d, cx, layout["cy"], layout["w"], layout["h"], glass=IU_GLASS, frame=IU_FRAME)


def _iu_glass():
    W = H = _px(FLOOR_H)
    brightness = np.linspace(1.08, 0.82, H)[:, None, None]
    rgb = np.array(IU_GLASS, float)[None, None, :] * brightness * np.ones((1, W, 1))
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
    layout = WINDOW_LAYOUTS[key]
    for cx in _WINDOW_CENTERS:
        _window(d, cx, layout["cy"], layout["w"], layout["h"], surround=layout["surround"])


def _make(kind):
    W, H = _px(TILE_W), _px(FLOOR_H)
    solid = {
        "roof": ((_px(6), _px(6)), ROOF),
        "white_plain": ((W, H), WHITE),
        "fence": ((16, 16), (88, 94, 102)),
        "stair": ((16, 16), (234, 233, 229)),
    }
    if kind in solid:
        return Image.new("RGB", *solid[kind])
    if kind.startswith("reveal_"):
        layout = WINDOW_LAYOUTS.get(kind[len("reveal_"):], WINDOW_LAYOUTS["plain"])
        return Image.new("RGB", (16, 16), tuple(int(c * 0.92) for c in layout["reveal"]))
    if kind == "stone":
        rng = np.random.default_rng(31)
        noise = rng.normal(0, 6, (64, 64, 3))
        return Image.fromarray(np.clip(np.array([176, 172, 164]) + noise, 0, 255).astype(np.uint8))
    if kind == "iu_glass":
        return _iu_glass()
    if kind == "iu_sign":
        return _iu_sign()
    if kind == "iu_logo":
        return _iu_logo()

    background = {"iu_grid": IU_RED, "iu_tower": IU_RED, "iu_crown": IU_RED, "iu_wing": WHITE,
                  "maroon": MAROON, "white": WHITE, "concrete": CONCRETE}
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
        layout = WINDOW_LAYOUTS["iu_wing"]
        cx = _WINDOW_CENTERS[2] - layout["w"] / 2 - 0.75
        _box(d, cx, layout["cy"], 1.2, layout["h"], IU_RED)
        _iu_windows(d, "iu_wing")
    elif kind == "iu_tower":
        d.rectangle((0, H - _px(0.12), W, H), fill=IU_RED_DARK)
    elif kind == "iu_crown":
        for cx in _WINDOW_CENTERS:
            _box(d, cx, 2.25, 2.9, 1.9, (52, 54, 60))
    elif kind == "concrete":
        d.rectangle((0, H - _px(0.2), W, H), fill=(120, 120, 116))
    else:
        _three_windows(d, "plain")
    return img


# Normal maps -------------------------------------------------------------------------------------
# Heights are in texels; a step of 1 texel across 1 texel tilts the normal 45° at strength 1.
FACADE_RELIEF = {
    FRAME: 0.9, IU_FRAME: 0.9, (110, 70, 46): 0.7,
    WHITE: 0.45, MAROON_BAND: 0.3, IU_RED_DARK: 0.3, (120, 120, 116): 0.25,
}
GLASS_DEPTH = -0.8
# Reflectivity per glass colour. The IU building's orange glass keeps some of its colour;
# the dark crown panels on the IU tower read as glass too.
GLASS_COLORS = {GLASS: 1.0, IU_GLASS: 0.55, (52, 54, 60): 1.0}
PLASTER_NOISE = 0.035
FACADE_STRENGTH = 1.4
# Relief from brightness for textures without a hand-made height (signs, logos, loaded images).
LUMA_KINDS = {"iu_sign", "iu_logo", "stone"}
GROUND_RELIEF = {"grass": 0.9, "asphalt": 0.9, "asphalt_marked": 0.9, "paving": 1.3,
                 "concrete": 0.7, "crossing": 0.9, "sidewalk": 1.2, "cycleway": 0.9, "gravel": 1.4}


def _luma(rgb):
    return rgb[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114])


# Tangent-space normal map (RGBA uint8) from a height field. Rows run along +v and columns along +u,
# so pass arrays in GL orientation (row 0 = v 0). Edges wrap because textures tile.
def height_to_normal(height, strength=1.0):
    h = np.asarray(height, np.float64)
    gx = 0.5 * (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1))
    gy = 0.5 * (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0))
    # Sobel-style smoothing across the derivative so single-texel noise doesn't sparkle.
    gx = (np.roll(gx, 1, axis=0) + 2 * gx + np.roll(gx, -1, axis=0)) / 4
    gy = (np.roll(gy, 1, axis=1) + 2 * gy + np.roll(gy, -1, axis=1)) / 4
    n = np.stack([-gx * strength, -gy * strength, np.ones_like(h)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return _to_rgba((n * 0.5 + 0.5) * 255.0 + 0.5)


def _luma_height(rgb, amplitude=1.0):
    luma = _luma(rgb)
    return (luma - luma.mean()) / (luma.std() + 1e-6) * amplitude


def _plaster(h, w, rng):
    side = max(8, min(h, w))
    noise = _periodic_noise(side, 0.6, rng)
    return np.tile(noise, (h // side + 1, w // side + 1))[:h, :w]


# (height, glass) for a generated facade image in image orientation (row 0 = top).
def facade_maps(kind, img):
    rgb = np.asarray(img.convert("RGB")).astype(np.int16)
    h, w = rgb.shape[:2]
    if kind in LUMA_KINDS:
        return _luma_height(rgb, 0.6), np.zeros((h, w))

    def is_color(color):
        return np.all(rgb == np.array(color, np.int16), axis=-1)

    height = np.zeros((h, w))
    for color, relief in FACADE_RELIEF.items():
        height[is_color(color)] = relief
    glass = np.zeros((h, w))
    if kind == "iu_glass":
        glass[~(is_color((110, 70, 46)) | is_color(IU_FRAME))] = GLASS_COLORS[IU_GLASS]
    else:
        for color, reflectivity in GLASS_COLORS.items():
            glass[is_color(color)] = reflectivity
    pane = glass > 0.0
    height[pane] = GLASS_DEPTH
    height[~pane] += _plaster(h, w, np.random.default_rng(len(kind)))[~pane] * PLASTER_NOISE
    return height, glass


# Glass reflectivity rides in the albedo alpha: 255 = opaque wall, 0 = fully reflective glass.
def with_glass_alpha(rgba, glass):
    out = np.array(rgba, np.uint8, copy=True)
    out[..., 3] = np.round(255.0 * (1.0 - np.clip(glass, 0.0, 1.0))).astype(np.uint8)
    return out


def _with_normal_map(texture, normal_rgba):
    texture.normal_map = Texture(normal_rgba)
    return texture


def facade_arrays(kind):
    loaded = _load_image(f"facade_{kind}", "RGB")
    if loaded is not None:
        return loaded, height_to_normal(_luma_height(loaded, 0.5), FACADE_STRENGTH)
    img = _make(kind)
    height, glass = facade_maps(kind, img)
    flip = Image.Transpose.FLIP_TOP_BOTTOM
    albedo = with_glass_alpha(np.asarray(img.convert("RGBA").transpose(flip)), glass[::-1])
    return albedo, height_to_normal(height[::-1], FACADE_STRENGTH)


_cache = {}


def facade_texture(kind="plain"):
    if kind not in _cache:
        albedo, normal = facade_arrays(kind)
        _cache[kind] = _with_normal_map(Texture(albedo), normal)
    return _cache[kind]


def _periodic_noise(size, beta, rng):
    spectrum = np.fft.fft2(rng.standard_normal((size, size)))
    fx = np.fft.fftfreq(size)[:, None]
    fy = np.fft.fftfreq(size)[None, :]
    freq = np.sqrt(fx ** 2 + fy ** 2)
    freq[0, 0] = 1.0
    noise = np.real(np.fft.ifft2(spectrum / freq ** beta))
    return (noise - noise.mean()) / (noise.std() + 1e-9)


def _to_rgba(rgb):
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, np.uint8)], axis=2)


def grass_array(size=512, seed=7):
    rng = np.random.default_rng(seed)
    big, mid, fine = (_periodic_noise(size, beta, rng) for beta in (1.6, 1.0, 0.4))
    base = np.array([80, 124, 58], dtype=np.float64)
    tint = np.array([14, 18, 10], dtype=np.float64)
    rgb = (base + big[..., None] * tint * 0.45 + mid[..., None] * tint * 0.35
           + fine[..., None] * np.array([7, 9, 5]))
    return _to_rgba(rgb)


def asphalt_array(size=256, marked=False, seed=11):
    rng = np.random.default_rng(seed)
    n1, n2 = _periodic_noise(size, 1.0, rng), _periodic_noise(size, 0.2, rng)
    rgb = np.array([60, 62, 66], dtype=np.float64) + n1[..., None] * 3 + n2[..., None] * 5
    rgb[rng.random((size, size)) > 0.985] += 22
    img = _to_rgba(rgb)
    if marked:
        white = np.array([225, 225, 220, 255], np.uint8)
        line_w = max(2, size // 64)
        for u0 in (0.045, 0.955 - line_w / size):
            col = int(u0 * size)
            img[:, col:col + line_w] = white
        col = size // 2 - line_w // 2
        img[: int(size * 3 / 8), col:col + line_w] = white
    return img


def cycleway_array(size=256, seed=17):
    rng = np.random.default_rng(seed)
    n1, n2 = _periodic_noise(size, 1.0, rng), _periodic_noise(size, 0.2, rng)
    rgb = np.array([132, 62, 56], dtype=np.float64) + n1[..., None] * 4 + n2[..., None] * 5
    rgb[rng.random((size, size)) > 0.985] += 18
    return _to_rgba(rgb)


def gravel_array(size=256, seed=19):
    rng = np.random.default_rng(seed)
    big, fine = _periodic_noise(size, 1.2, rng), _periodic_noise(size, 0.1, rng)
    rgb = np.array([170, 152, 120], dtype=np.float64) + big[..., None] * 7 + fine[..., None] * 9
    grit = rng.random((size, size))
    rgb[grit > 0.97] += 28
    rgb[grit < 0.03] -= 34
    return _to_rgba(rgb)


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
    rgb = (np.array([150, 148, 142], dtype=np.float64) + _periodic_noise(size, 0.8, rng)[..., None] * 6
           + _periodic_noise(size, 0.2, rng)[..., None] * 4)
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
            if flip:
                box = (x0 - step // 2, y0 - step // 2, x0 + step // 2, y0 + step // 2)
            else:
                box = (x0 + step // 2, y0 + step // 2, x0 + step * 3 // 2, y0 + step * 3 // 2)
            d.arc(box, 0, 360, fill=light, width=2)
            inner = tuple(v + (step // 6 if k < 2 else -step // 6) for k, v in enumerate(box))
            d.arc(inner, 0, 360, fill=light, width=1)
            d.rectangle((x0, y0, x0 + step - 1, y0 + step - 1), outline=(150, 82, 78))
    arr = np.asarray(img, dtype=np.float64) + _periodic_noise(size, 0.4, rng)[..., None] * 3
    return _to_rgba(arr)


_GROUND = {"grass": grass_array, "asphalt": asphalt_array,
           "asphalt_marked": lambda: asphalt_array(marked=True), "paving": paving_array,
           "concrete": concrete_array, "crossing": crossing_array, "sidewalk": sidewalk_array,
           "cycleway": cycleway_array, "gravel": gravel_array}
_ground_cache = {}


def ground_texture(kind):
    if kind not in _ground_cache:
        arr = _load_image(f"ground_{kind}", "RGBA")
        arr = arr if arr is not None else _GROUND[kind]()
        normal = height_to_normal(_luma_height(arr), GROUND_RELIEF.get(kind, 1.0))
        _ground_cache[kind] = _with_normal_map(Texture(arr), normal)
    return _ground_cache[kind]


FOLIAGE_SHADES = 8
_FOLIAGE_RGB = [(52, 104, 44), (64, 118, 48), (78, 132, 54), (58, 110, 62),
                (88, 138, 58), (46, 94, 52), (72, 124, 66), (96, 142, 62)]
_veg_cache = {}


def foliage_array(size=128):
    rng = np.random.default_rng(21)
    img = np.zeros((size, size, 3))
    col_w = size // FOLIAGE_SHADES
    brightness = np.linspace(0.62, 1.12, size)[:, None]
    for k, base in enumerate(_FOLIAGE_RGB):
        block = np.array(base, float)[None, None, :] * brightness[:, :, None] * np.ones((1, col_w, 1))
        block += rng.normal(0, 5, block.shape)
        img[:, k * col_w:(k + 1) * col_w] = block
    return _to_rgba(img)


def trunk_array(size=32):
    rng = np.random.default_rng(22)
    brightness = np.linspace(0.75, 1.1, size)[:, None, None]
    rgb = np.array([104, 76, 52], float)[None, None, :] * brightness * np.ones((1, size, 1))
    return _to_rgba(rgb + rng.normal(0, 4, rgb.shape))


def vegetation_textures():
    if "v" not in _veg_cache:
        out = []
        for name, make in (("foliage", foliage_array), ("trunk", trunk_array)):
            arr = _load_image(f"veg_{name}", "RGBA")
            out.append(Texture(arr if arr is not None else make()))
        _veg_cache["v"] = tuple(out)
    return _veg_cache["v"]
