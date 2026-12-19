import math
import textwrap

import config

COMPASS_NAMES = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def compass_text(front):
    bearing = math.degrees(math.atan2(float(front[0]), -float(front[2]))) % 360.0
    sector = int((bearing + 22.5) // 45) % 8
    return COMPASS_NAMES[sector], bearing


def stop_status(stops, progress, current=None):
    if not stops:
        return None
    if current is None or not 0 <= current < len(stops):
        current = len(stops) - 1
        for i, (_, fraction) in enumerate(stops):
            if fraction <= progress + 1e-6:
                current = i
    next_index = (current + 1) % len(stops)
    return stops[current][0], stops[next_index][0]


def wrap_lines(lines, width=64):
    out = []
    for line in lines:
        out += textwrap.wrap(str(line), width) or [""]
    return out


class CachedText:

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
        if self.remaining <= 0:
            return 0.0
        return min(1.0, self.remaining / self.FADE)

    def draw(self, overlay, w, h):
        alpha = self.alpha()
        if alpha > 0:
            texture = self._cache.get([self.text], title=False, font_size=22, pad=14, align="center")
            overlay.draw_at(texture, w, h, anchor="topcenter", tint=(1, 1, 1, alpha))


class MenuUI:

    TITLE = "IU CAMPUS VIRTUAL TOUR"
    GAP = 14
    BUTTON_MIN_SIZE = (520, 58)
    BUTTON_FONT_SIZE = 26
    BUTTON_BG = (0, 0, 0, 150)
    SELECTED_BG = (40, 90, 150, 210)

    def __init__(self, overlay, title=None, button_size=None, font_size=None, gap=None):
        self.overlay = overlay
        self.title = title or self.TITLE
        self.button_size = button_size or self.BUTTON_MIN_SIZE
        self.font_size = font_size or self.BUTTON_FONT_SIZE
        self.gap = self.GAP if gap is None else gap
        self.items = []
        self.rects = []
        self.selected = None
        self.footer = ""
        self._title = CachedText(overlay)
        self._footer = CachedText(overlay)
        self._buttons = []

    def set_items(self, items):
        self.items = list(items)
        while len(self._buttons) < len(self.items):
            self._buttons.append(CachedText(self.overlay))

    def hit(self, x, y):
        index = self.hit_index(x, y)
        return None if index is None else self.items[index][0]

    def hit_index(self, x, y):
        for index, ((rx, ry, rw, rh), _) in enumerate(zip(self.rects, self.items)):
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return index
        return None

    def draw(self, w, h):
        overlay = self.overlay
        title = self._title.get([self.title],
                                font_size=24, pad=22, align="center", min_size=(520, 0),
                                colors=((255, 255, 255), (200, 220, 255)))
        footer = self._footer.get([self.footer],
                                  title=False, font_size=18, pad=10, align="center",
                                  bg=(0, 0, 0, 0), colors=((230, 230, 230),))
        buttons = []
        for i, (cache, (_, label)) in enumerate(zip(self._buttons, self.items)):
            bg = self.SELECTED_BG if i == self.selected else self.BUTTON_BG
            buttons.append(cache.get([label], title=False, font_size=self.font_size, pad=10, align="center",
                                     min_size=self.button_size, bg=bg))

        heights = [title.height] + [button.height for button in buttons] + [footer.height]
        total = sum(heights) + self.gap * (len(heights) - 1)
        centers, y = [], -total / 2
        for height in heights:
            centers.append(y + height / 2)
            y += height + self.gap

        overlay.draw_at(title, w, h, anchor="center", offset=(0, centers[0]))
        self.rects = []
        for i, button in enumerate(buttons):
            self.rects.append(overlay.draw_at(button, w, h, anchor="center", offset=(0, centers[i + 1])))
        overlay.draw_at(footer, w, h, anchor="center", offset=(0, centers[-1]))
