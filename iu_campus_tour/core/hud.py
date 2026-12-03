import math
import textwrap

import config

COMPASS_NAMES = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def compass_text(front):
    """Return (name, bearing_degrees). Map axes: +x = East, -z = North."""
    bearing = math.degrees(math.atan2(float(front[0]), -float(front[2]))) % 360.0
    return COMPASS_NAMES[int((bearing + 22.5) // 45) % 8], bearing


def stop_status(stops, progress, current=None):
    """Return (current_name, next_name) for tour progress in [0, 1]; None if no stops.

    stops: list of (name, fraction_of_route). The route is a loop, so the stop after
    the last one is the first. ``current``: index of the stop the tour is halted at, if
    known (avoids rounding errors when progress lands exactly on a stop).
    """
    if not stops:
        return None
    if current is None or not 0 <= current < len(stops):
        current = len(stops) - 1
        for i, (_, frac) in enumerate(stops):
            if frac <= progress + 1e-6:
                current = i
    return stops[current][0], stops[(current + 1) % len(stops)][0]


def wrap_lines(lines, width=64):
    """Wrap each text line to at most ``width`` characters (empty lines are kept)."""
    out = []
    for line in lines:
        out += textwrap.wrap(str(line), width) or [""]
    return out


class CachedText:
    """Holds one text texture and rebuilds it only when its content changes."""

    def __init__(self, overlay):
        self.overlay = overlay
        self._key = None
        self.texture = None

    def get(self, lines, **options):
        key = (tuple(lines), tuple(sorted(options.items())))
        if key != self._key:
            if self.texture is not None:
                self.texture.delete()
            self.texture = self.overlay.make_text_texture(list(lines), **options)
            self._key = key
        return self.texture


class Toast:
    """Short feedback message ("Shadows: OFF") that fades out."""

    FADE = 0.4

    def __init__(self, overlay, duration=None):
        self.duration = config.TOAST_SECONDS if duration is None else duration
        self.remaining = 0.0
        self.text = ""
        self._cache = CachedText(overlay)

    def show(self, text):
        self.text, self.remaining = text, self.duration

    def update(self, dt):
        self.remaining = max(0.0, self.remaining - dt)

    def alpha(self):
        return min(1.0, self.remaining / self.FADE) if self.remaining > 0 else 0.0

    def draw(self, overlay, w, h):
        a = self.alpha()
        if a > 0:
            tex = self._cache.get([self.text], title=False, font_size=22, pad=14, align="center")
            overlay.draw_at(tex, w, h, anchor="topcenter", tint=(1, 1, 1, a))


class MenuUI:
    """Vertical list of buttons selectable by keyboard (Up/Down/Enter) or mouse."""

    def __init__(self, overlay):
        self.overlay = overlay
        self.items = []
        self.selected = 0
        self.rects = []
        self._title = CachedText(overlay)
        self._footer = CachedText(overlay)
        self._buttons = []

    def set_items(self, items):
        if [i for i, _ in items] != [i for i, _ in self.items]:
            self.selected = 0
        self.items = list(items)
        while len(self._buttons) < len(self.items):
            self._buttons.append((CachedText(self.overlay), CachedText(self.overlay)))

    def move(self, step):
        if self.items:
            self.selected = (self.selected + step) % len(self.items)

    def selected_id(self):
        return self.items[self.selected][0] if self.items else None

    def hit(self, x, y):
        """Return the index of the button under pixel (x, y), or None."""
        for i, (rx, ry, rw, rh) in enumerate(self.rects):
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return i
        return None

    def hover(self, x, y):
        i = self.hit(x, y)
        if i is not None:
            self.selected = i

    def draw(self, w, h):
        ov, gap = self.overlay, 14
        title = self._title.get(["IU CAMPUS VIRTUAL TOUR"],
                                font_size=26, pad=22, align="center", min_size=(520, 0),
                                colors=((255, 255, 255), (200, 220, 255)))
        footer = self._footer.get(["Mouse, or arrow keys + Enter"],
                                  title=False, font_size=18, pad=10, align="center",
                                  bg=(0, 0, 0, 0), colors=((230, 230, 230),))
        buttons = []
        for (normal, lit), (_, label) in zip(self._buttons, self.items):
            buttons.append((normal.get([label], title=False, font_size=26, pad=14,
                                       align="center", min_size=(520, 58), bg=(0, 0, 0, 150)),
                            lit.get([label], title=False, font_size=26, pad=14,
                                    align="center", min_size=(520, 58), bg=(30, 110, 200, 235))))
        heights = [title.height] + [b[0].height for b in buttons] + [footer.height]
        total = sum(heights) + gap * (len(heights) - 1)
        top = -total / 2
        offsets, y = [], top
        for ht in heights:
            offsets.append(y + ht / 2)
            y += ht + gap

        ov.draw_at(title, w, h, anchor="center", offset=(0, offsets[0]))
        self.rects = []
        for i, (normal, lit) in enumerate(buttons):
            tex = lit if i == self.selected else normal
            self.rects.append(ov.draw_at(tex, w, h, anchor="center", offset=(0, offsets[i + 1])))
        ov.draw_at(footer, w, h, anchor="center", offset=(0, offsets[-1]))
