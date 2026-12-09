from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from OpenGL.GL import (
    glEnable, glDisable, glBlendFunc, glIsEnabled,
    GL_BLEND, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA,
    GL_DEPTH_TEST, GL_CULL_FACE,
)

import config
from graphics.mesh import Mesh
from graphics.shader import Shader
from graphics.texture import Texture

_FALLBACK_REGULAR = ("arial.ttf", "DejaVuSans.ttf", "NotoSans-Regular.ttf", "segoeui.ttf")
_FALLBACK_BOLD = ("arialbd.ttf", "DejaVuSans-Bold.ttf", "NotoSans-Bold.ttf", "segoeuib.ttf")

_ANCHORS = {
    "center": ("center", "center"),
    "topleft": ("left", "top"),
    "topcenter": ("center", "top"),
    "topright": ("right", "top"),
    "bottomleft": ("left", "bottom"),
    "bottomcenter": ("center", "bottom"),
    "bottomright": ("right", "bottom"),
}

TITLE_EXTRA_SIZE = 8
WHITE_RGBA = (255, 255, 255, 255)


@lru_cache(maxsize=64)
def load_font(size, bold=False):
    primary = getattr(config, "FONT_BOLD" if bold else "FONT_REGULAR", None)
    fallbacks = _FALLBACK_BOLD if bold else _FALLBACK_REGULAR
    candidates = ([str(primary)] if primary else []) + list(fallbacks)
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


class Overlay:

    def __init__(self):
        self.shader = Shader.from_files("ui.vert", "ui.frag")
        vertices = np.array([
            [-1, -1, 0, 0, 0, 1, 0, 0],
            [ 1, -1, 0, 0, 0, 1, 1, 0],
            [ 1,  1, 0, 0, 0, 1, 1, 1],
            [-1,  1, 0, 0, 0, 1, 0, 1],
        ], dtype=np.float32)
        indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        self.quad = Mesh(vertices, indices)
        self._white = Texture(np.full((1, 1, 4), 255, dtype=np.uint8))

    def make_text_texture(self, lines, size=None, title=True, font_size=30,
                          min_size=None, pad=20, align="left",
                          bg=(0, 0, 0, 150), colors=None):
        lines = [str(line) for line in lines]
        fonts = []
        for index, line in enumerate(lines):
            is_title = title and index == 0 and bool(line)
            line_size = font_size + TITLE_EXTRA_SIZE if is_title else font_size
            fonts.append(load_font(line_size, bold=is_title))

        boxes = [font.getbbox(line or " ") for line, font in zip(lines, fonts)]
        line_heights = [max(font_size, box[3] - box[1]) for box in boxes]
        gap = max(4, font_size // 3)
        content_width = max((box[2] - box[0] for box in boxes), default=font_size)
        content_height = sum(line_heights) + gap * max(0, len(lines) - 1)

        width, height = size or (content_width + 2 * pad, content_height + 2 * pad)
        if min_size is not None:
            width, height = max(width, min_size[0]), max(height, min_size[1])

        y = pad
        if align != "left" and min_size is not None and size is None:
            y = max(pad, (height - content_height) // 2)

        img = Image.new("RGBA", (width, height), tuple(bg))
        draw = ImageDraw.Draw(img)
        for i, (line, font, box, line_height) in enumerate(zip(lines, fonts, boxes, line_heights)):
            if line:
                text_width = box[2] - box[0]
                x_by_align = {
                    "center": (width - text_width) // 2 - box[0],
                    "right": width - pad - text_width - box[0],
                }
                x = x_by_align.get(align, pad)
                color = self._line_color(colors, i)
                draw.text((x, y - box[1]), line, font=font, fill=tuple(color))
            y += line_height + gap

        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        return Texture(np.asarray(img))

    @staticmethod
    def _line_color(colors, i):
        color = colors[i] if colors and i < len(colors) and colors[i] else WHITE_RGBA
        if len(color) == 3:
            color = (*color, 255)
        return color

    def draw_at(self, texture, screen_width, screen_height, anchor="center", margin=20,
                offset=(0, 0), tint=(1.0, 1.0, 1.0, 1.0)):
        if screen_width <= 0 or screen_height <= 0 or margin < 0:
            raise ValueError("Screen dimensions must be positive and margin non-negative")

        max_width = max(1, screen_width - 2 * margin)
        max_height = max(1, screen_height - 2 * margin)
        scale = min(1.0, max_width / texture.width, max_height / texture.height)

        width = texture.width * scale * 2 / screen_width
        height = texture.height * scale * 2 / screen_height
        margin_x = 2 * margin / screen_width
        margin_y = 2 * margin / screen_height
        horizontal = {"left": -1 + margin_x, "center": -width / 2, "right": 1 - width - margin_x}
        vertical = {"top": 1 - height - margin_y, "center": -height / 2, "bottom": -1 + margin_y}

        if anchor not in _ANCHORS:
            raise ValueError(f"Unsupported overlay anchor: {anchor}")
        h_key, v_key = _ANCHORS[anchor]

        x = horizontal[h_key] + 2 * offset[0] / screen_width
        y = vertical[v_key] - 2 * offset[1] / screen_height
        self.draw(texture, (x, y, width, height), tint)

        return ((x + 1) * 0.5 * screen_width,
                (1 - (y + height)) * 0.5 * screen_height,
                width * 0.5 * screen_width,
                height * 0.5 * screen_height)

    def fill_rect(self, x, y, w, h, color, screen_width, screen_height):
        if screen_width <= 0 or screen_height <= 0:
            return
        rect = (2 * x / screen_width - 1,
                1 - 2 * (y + h) / screen_height,
                2 * w / screen_width,
                2 * h / screen_height)
        self.draw(self._white, rect, color)

    def draw(self, texture, rect, tint=(1.0, 1.0, 1.0, 1.0)):
        depth_was_on = glIsEnabled(GL_DEPTH_TEST)
        cull_was_on = glIsEnabled(GL_CULL_FACE)
        blend_was_on = glIsEnabled(GL_BLEND)
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_CULL_FACE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        self.shader.use()
        self.shader.set_int("uTex", 0)
        self.shader.set_vec4("uRect", *rect)
        self.shader.set_vec4("uTint", *tint)
        texture.bind(0)
        self.quad.draw()

        if not blend_was_on:
            glDisable(GL_BLEND)
        if depth_was_on:
            glEnable(GL_DEPTH_TEST)
        if cull_was_on:
            glEnable(GL_CULL_FACE)
