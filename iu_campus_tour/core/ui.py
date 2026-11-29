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

# Bundled font first (guaranteed Vietnamese glyphs), then common system fonts.
_FALLBACK_REGULAR = ("arial.ttf", "DejaVuSans.ttf", "NotoSans-Regular.ttf", "segoeui.ttf")
_FALLBACK_BOLD = ("arialbd.ttf", "DejaVuSans-Bold.ttf", "NotoSans-Bold.ttf", "segoeuib.ttf")

# anchor name -> (horizontal, vertical) placement
_ANCHORS = {"center": ("center", "center"),
            "topleft": ("left", "top"), "topcenter": ("center", "top"), "topright": ("right", "top"),
            "bottomleft": ("left", "bottom"), "bottomcenter": ("center", "bottom"), "bottomright": ("right", "bottom")}


@lru_cache(maxsize=64)
def load_font(size, bold=False):
    """Return a cached PIL font of the given pixel size."""
    primary = getattr(config, "FONT_BOLD" if bold else "FONT_REGULAR", None)
    candidates = ([str(primary)] if primary else []) + list(_FALLBACK_BOLD if bold else _FALLBACK_REGULAR)
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


class Overlay:
    """Draws textured 2D panels (menu, help, HUD) and solid rectangles over the 3D view."""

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
        self._white = Texture(np.full((1, 1, 4), 255, dtype=np.uint8))   # tinted for solid rectangles

    def make_text_texture(self, lines, size=None, title=True, font_size=30,
                          min_size=None, pad=20, align="left",
                          bg=(0, 0, 0, 150), colors=None):
        """Render text lines into an RGBA texture.

        align: "left" | "center" | "right" (per line, inside the box).
        bg: RGBA background. colors: optional per-line RGB(A) tuples (None = white).
        """
        lines = [str(line) for line in lines]
        fonts = []
        for index, line in enumerate(lines):
            is_title = title and index == 0 and bool(line)
            fonts.append(load_font(font_size + 8 if is_title else font_size, bold=is_title))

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
            y = max(pad, (height - content_height) // 2)    # keep the text centred in an enlarged box

        img = Image.new("RGBA", (width, height), tuple(bg))
        draw = ImageDraw.Draw(img)
        for i, (line, font, box, line_height) in enumerate(zip(lines, fonts, boxes, line_heights)):
            if line:
                text_w = box[2] - box[0]
                x = {"center": (width - text_w) // 2 - box[0],
                     "right": width - pad - text_w - box[0]}.get(align, pad)
                color = colors[i] if colors and i < len(colors) and colors[i] else (255, 255, 255, 255)
                if len(color) == 3:
                    color = (*color, 255)
                draw.text((x, y - box[1]), line, font=font, fill=tuple(color))
            y += line_height + gap
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        return Texture(np.asarray(img))

    def draw_at(self, texture, screen_width, screen_height, anchor="center", margin=20,
                offset=(0, 0), tint=(1.0, 1.0, 1.0, 1.0)):
        """Draw a texture anchored on screen and return its pixel rect.

        anchor: center, topleft, topcenter, topright, bottomleft, bottomcenter, bottomright.
        offset: (dx, dy) in pixels, +y moves down. Returns (x, y_from_top, w, h) in pixels.
        """
        if screen_width <= 0 or screen_height <= 0 or margin < 0:
            raise ValueError("Screen dimensions must be positive and margin non-negative")

        max_width = max(1, screen_width - 2 * margin)
        max_height = max(1, screen_height - 2 * margin)
        scale = min(1.0, max_width / texture.width, max_height / texture.height)
        width = texture.width * scale * 2 / screen_width
        height = texture.height * scale * 2 / screen_height
        left = -1 + 2 * margin / screen_width
        right = 1 - width - 2 * margin / screen_width
        bottom = -1 + 2 * margin / screen_height
        top = 1 - height - 2 * margin / screen_height

        horizontal = {"left": left, "center": -width / 2, "right": right}
        vertical = {"top": top, "center": -height / 2, "bottom": bottom}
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
        """Draw a solid RGBA rectangle; x, y are pixels from the top-left corner."""
        if screen_width <= 0 or screen_height <= 0:
            return
        rect = (2 * x / screen_width - 1,
                1 - 2 * (y + h) / screen_height,
                2 * w / screen_width,
                2 * h / screen_height)
        self.draw(self._white, rect, color)

    def draw(self, texture, rect, tint=(1.0, 1.0, 1.0, 1.0)):
        """Draw a texture into a rect given as (x, y, w, h) in NDC (bottom-left origin).

        Depth test and culling are switched off for the overlay and restored afterwards."""
        depth, cull, blend = (glIsEnabled(GL_DEPTH_TEST), glIsEnabled(GL_CULL_FACE),
                              glIsEnabled(GL_BLEND))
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

        if not blend:
            glDisable(GL_BLEND)
        if depth:
            glEnable(GL_DEPTH_TEST)
        if cull:
            glEnable(GL_CULL_FACE)
