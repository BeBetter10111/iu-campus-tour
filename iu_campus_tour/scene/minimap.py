import math
from typing import Protocol

import numpy as np
from PIL import Image, ImageDraw

from graphics.texture import Texture

MINIMAP_BG = (34, 58, 38, 200)
MINIMAP_ROAD = (150, 150, 150, 255)
MINIMAP_BUILDING = (214, 196, 160, 255)
MINIMAP_BUILDING_OUTLINE = (90, 80, 60, 255)
MINIMAP_BORDER = (255, 255, 255, 200)
DEFAULT_ROAD_WIDTH = 3.0
DEFAULT_SIZE = 220

PLAYER_COLOR = (1.0, 0.25, 0.2, 1.0)
PLAYER_OUTLINE = (0, 0, 0, 0.8)
HEADING_COLOR = (1.0, 0.9, 0.2, 0.95)


# Something painted once into the minimap image. Add a new class to show new
# content; Minimap itself does not change.
class MinimapLayer(Protocol):
    def paint(self, draw: ImageDraw.ImageDraw, to_px, pixels_per_metre: float) -> None: ...


class RoadLayer:

    def __init__(self, roads, widths, color=MINIMAP_ROAD):
        self.roads, self.widths, self.color = roads, widths, color

    def paint(self, draw, to_px, pixels_per_metre):
        for road in self.roads:
            points = [to_px(x, z) for x, z in road["points"]]
            if len(points) >= 2:
                width_m = self.widths.get(road.get("kind"), DEFAULT_ROAD_WIDTH)
                draw.line(points, fill=self.color, width=max(1, int(width_m * pixels_per_metre)))


class AreaLayer:

    def __init__(self, rings, fill, outline=None, min_points=1):
        self.rings, self.fill, self.outline, self.min_points = rings, fill, outline, min_points

    def paint(self, draw, to_px, pixels_per_metre):
        for ring in self.rings:
            points = [to_px(x, z) for x, z in ring]
            if len(points) >= self.min_points:
                draw.polygon(points, fill=self.fill, outline=self.outline)


class Minimap:

    def __init__(self, bounds, layers, size=DEFAULT_SIZE):
        x0, z0, x1, z1 = bounds
        span = max(x1 - x0, z1 - z0, 1.0)
        cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
        self.x0, self.z0, self.span, self.size = cx - span / 2, cz - span / 2, span, size

        img = Image.new("RGBA", (size, size), MINIMAP_BG)
        draw = ImageDraw.Draw(img)
        for layer in layers:
            layer.paint(draw, self.to_px, size / span)
        draw.rectangle([0, 0, size - 1, size - 1], outline=MINIMAP_BORDER, width=2)
        self.texture = Texture(np.asarray(img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)))

    def to_px(self, x, z):
        pixels_per_metre = self.size / self.span
        return (float(x) - self.x0) * pixels_per_metre, (float(z) - self.z0) * pixels_per_metre

    # markers: scene.scene.MapMarker items, drawn under the player arrow.
    def draw(self, overlay, w, h, pos, front, markers=(), margin=20):
        left, top, _, _ = overlay.draw_at(self.texture, w, h, anchor="topleft", margin=margin)
        size = self.size

        def dot(px, py, radius, color):
            if 0 <= px <= size and 0 <= py <= size:
                overlay.fill_rect(left + px - radius, top + py - radius, 2 * radius, 2 * radius, color, w, h)

        for marker in markers:
            dot(*self.to_px(marker.x, marker.z), marker.radius, marker.color)

        px, py = (min(max(v, 0.0), size) for v in self.to_px(pos[0], pos[2]))
        fx, fz = float(front[0]), float(front[2])
        front_len = math.hypot(fx, fz) or 1.0
        for i in range(1, 5):
            dot(px + fx / front_len * 4 * i, py + fz / front_len * 4 * i, 1.5, HEADING_COLOR)
        dot(px, py, 4, PLAYER_OUTLINE)
        dot(px, py, 3, PLAYER_COLOR)
        return size + margin


def campus_minimap(buildings, roads, widths, bounds, asphalt=(), size=DEFAULT_SIZE):
    layers = [
        RoadLayer(roads, widths),
        AreaLayer(asphalt, MINIMAP_ROAD),
        AreaLayer(buildings, MINIMAP_BUILDING, outline=MINIMAP_BUILDING_OUTLINE, min_points=3),
    ]
    return Minimap(bounds, layers, size=size)
