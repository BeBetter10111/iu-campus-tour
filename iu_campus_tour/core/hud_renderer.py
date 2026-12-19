import numpy as np

import config
from core.hud import CachedText, MenuUI, Toast, compass_text, stop_status, wrap_lines
from core.modes import Mode
from core.ui import Overlay
from scene.places import place_detail_lines, place_label_lines

HELP_LINES = [
    "Controls",
    "W A S D: move    Shift: run",
    "SPACE: jump    TAB: release mouse",
    "V: 1st/3rd person    Wheel: zoom",
    "F: get in/out of a car",
    "J: normal maps    K: glass reflections",
    "Y: weather (cycle / auto)",
    "T: pause time    U: real clock / fast day",
    "M: menu    H: hide help",
]

PANEL_WRAP_WIDTH = 60
TITLE_COLOR = (255, 230, 140)
FOOTER_COLOR = (180, 220, 255)

SETTINGS_BUTTON_SIZE = (560, 40)
SETTINGS_FONT_SIZE = 20
SETTINGS_GAP = 6
SETTINGS_FOOTER = "Up/Down: select    Left/Right or click: change    Right-click: back    ESC: back"

TEXT_SLOTS = ("help", "hint", "released", "compass", "tour", "info", "stop_panel", "place_label")


class HudRenderer:

    def __init__(self, minimap=None):
        self.overlay = Overlay()
        self.menu = MenuUI(self.overlay)
        self.settings_menu = MenuUI(self.overlay, title="SETTINGS", button_size=SETTINGS_BUTTON_SIZE,
                                    font_size=SETTINGS_FONT_SIZE, gap=SETTINGS_GAP)
        self.settings_menu.footer = SETTINGS_FOOTER
        self.toast = Toast(self.overlay)
        self.minimap = minimap
        self._texts = {slot: CachedText(self.overlay) for slot in TEXT_SLOTS}
        self._map_h = 0

        self.help_visible = True
        self.help_timer = 0.0
        self.show_info = False
        self._info_lines = []
        self._info_acc = 0.0

    def show_help(self):
        self.help_visible, self.help_timer = True, 0.0

    def toggle_help(self):
        self.help_visible, self.help_timer = not self.help_visible, 0.0

    def toggle_info(self):
        self.show_info = not self.show_info
        self._info_lines = []

    # info_source is called only when the info panel needs fresh lines.
    def update(self, dt, mode, info_source):
        self.toast.update(dt)
        if mode == Mode.FREE and self.help_visible:
            self.help_timer += dt
            if self.help_timer >= config.HELP_AUTOHIDE_SECONDS:
                self.help_visible = False
        if self.show_info and mode != Mode.MENU:
            self._info_acc += dt
            if self._info_acc >= config.INFO_REFRESH_SECONDS or not self._info_lines:
                self._info_acc = 0.0
                self._info_lines = info_source()

    # settings: (row texts, selected index) while the settings page is open, else None.
    def draw(self, w, h, mode, camera, *, last_mode, mouse_captured, tour, markers=(), settings=None):
        if w <= 0 or h <= 0:
            return
        if mode == Mode.MENU:
            if settings is not None:
                self._draw_settings(w, h, *settings)
            else:
                self._draw_menu(w, h, last_mode)
            return

        heading, _ = compass_text(camera.front)
        compass = self._texts["compass"].get([f"Heading: {heading}"], title=False, font_size=18,
                                             pad=10, align="center", min_size=(150, 0))
        self.overlay.draw_at(compass, w, h, anchor="topright")

        self._map_h = 0
        if self.minimap is not None and mode != Mode.TOUR:
            self._map_h = self.minimap.draw(self.overlay, w, h, camera.position, camera.front, markers)

        if mode == Mode.FREE:
            self._draw_free_hud(w, h, mouse_captured)
        elif mode == Mode.TOUR:
            self._draw_tour_hud(w, h, tour)
        self.toast.draw(self.overlay, w, h)

    def _draw_menu(self, w, h, last_mode):
        can_resume = last_mode in (Mode.FREE, Mode.TOUR)
        self.menu.set_items([
            ("free", "[1]  Resume exploration" if last_mode == Mode.FREE else "[1]  Free exploration"),
            ("tour", "[2]  Resume tour" if last_mode == Mode.TOUR else "[2]  Automatic tour"),
            ("settings", "[3]  Settings"),
            ("quit", "[Q]  Quit" if can_resume else "[ESC]  Quit"),
        ])
        self.menu.footer = ("Click a button or press its key    ESC: back" if can_resume
                            else "Click a button or press its key")
        self.menu.draw(w, h)

    def _draw_settings(self, w, h, rows, selected):
        menu = self.settings_menu
        menu.set_items(enumerate(rows))
        menu.selected = selected
        menu.draw(w, h)

    def _draw_free_hud(self, w, h, mouse_captured):
        overlay, texts = self.overlay, self._texts
        if mouse_captured and config.SHOW_CROSSHAIR:
            self._draw_crosshair(w, h)

        if self.help_visible:
            help_texture = texts["help"].get(HELP_LINES, font_size=18, pad=14)
        else:
            help_texture = texts["hint"].get(["H: help    M: menu"], title=False, font_size=16, pad=10,
                                             bg=(0, 0, 0, 110))
        overlay.draw_at(help_texture, w, h, anchor="bottomleft")

        if not mouse_captured:
            released = texts["released"].get(
                ["Mouse released", "Click or press TAB to continue looking around"],
                font_size=20, pad=16, align="center", bg=(0, 0, 0, 170))
            overlay.draw_at(released, w, h, anchor="bottomcenter", margin=60)

        if self.show_info and self._info_lines:
            info = texts["info"].get(self._info_lines, title=False, font_size=16, pad=12)
            overlay.draw_at(info, w, h, anchor="topleft", offset=(0, self._map_h))

    def _draw_crosshair(self, w, h):
        overlay = self.overlay
        cx, cy = w / 2, h / 2
        dark, light = (0, 0, 0, 0.6), (1, 1, 1, 0.9)
        overlay.fill_rect(cx - 7, cy - 2, 14, 4, dark, w, h)
        overlay.fill_rect(cx - 2, cy - 7, 4, 14, dark, w, h)
        overlay.fill_rect(cx - 6, cy - 1, 12, 2, light, w, h)
        overlay.fill_rect(cx - 1, cy - 6, 2, 12, light, w, h)

    @staticmethod
    def _tour_state(controller):
        if controller.paused:
            return "PAUSED"
        if controller.at_stop:
            return "AT STOP"
        if controller.waiting:
            return "WAITING"
        return "RUNNING"

    def _draw_tour_hud(self, w, h, tour):
        overlay, texts, controller = self.overlay, self._texts, tour.controller
        progress = controller.progress()

        lines = [f"Tour: {int(progress * 100)}%  ({self._tour_state(controller)})  {controller.speed:.1f} m/s"]
        status = stop_status(tour.stops, progress,
                             current=controller.stop_index if controller.at_stop else None)
        if status:
            current_label = "Now at" if controller.at_stop else "Last stop"
            lines += [f"{current_label}: {status[0]}", f"Next: {status[1]}"]
        lines.append("SPACE pause   +/- speed   ENTER next   1-9 go to stop   T time   M menu")

        panel = texts["tour"].get(lines, title=False, font_size=20, pad=14)
        x, y, panel_w, panel_h = overlay.draw_at(panel, w, h, anchor="topleft", offset=(0, self._map_h))
        self._draw_progress_bar(x, y + panel_h + 6, panel_w, progress, tour.stops, w, h)

        self._draw_place_info(w, h, tour)
        if self.show_info and self._info_lines:
            info = texts["info"].get(self._info_lines, title=False, font_size=16, pad=12)
            overlay.draw_at(info, w, h, anchor="bottomleft")

    def _draw_progress_bar(self, x, y, width, progress, stops, w, h):
        overlay = self.overlay
        overlay.fill_rect(x, y, width, 8, (0, 0, 0, 0.55), w, h)
        overlay.fill_rect(x, y, width * progress, 8, (0.3, 0.75, 1.0, 0.95), w, h)
        for _, fraction in stops:
            overlay.fill_rect(x + width * fraction - 1, y - 2, 2, 12, (1, 1, 1, 0.8), w, h)

    @staticmethod
    def _stop_panel_lines(tour):
        controller = tour.controller
        i = controller.stop_index
        has_detail = i is not None and i < len(tour.stop_details)
        detail = tour.stop_details[i] if has_detail else {}
        place = detail.get("place")
        has_stop = i is not None and i < len(tour.stops)
        name = tour.stops[i][0] if has_stop else "Tour stop"

        place_lines = place_detail_lines(place) if place else [name]
        body = [f"Stop {i + 1}/{len(tour.stops)}: {name}"] if place and i is not None else []
        if detail.get("info"):
            body.append(detail["info"])
        body += place_lines[1:]

        if controller.paused:
            footer = "Paused - SPACE to resume"
        else:
            seconds_left = int(np.ceil(controller.dwell_remaining))
            footer = f"Continuing in {seconds_left} s   -   ENTER: continue now"
        return [place_lines[0]] + wrap_lines(body, PANEL_WRAP_WIDTH) + ["", footer]

    def _draw_place_info(self, w, h, tour):
        overlay, texts = self.overlay, self._texts
        if tour.controller.at_stop:
            lines = self._stop_panel_lines(tour)
            colors = [TITLE_COLOR] + [None] * (len(lines) - 2) + [FOOTER_COLOR]
            panel = texts["stop_panel"].get(lines, font_size=20, pad=18, bg=(0, 0, 0, 170),
                                            colors=tuple(colors))
            overlay.draw_at(panel, w, h, anchor="bottomcenter", margin=40)
        elif tour.label_place is not None:
            lines = wrap_lines(place_label_lines(tour.label_place), PANEL_WRAP_WIDTH)
            label = texts["place_label"].get(lines, font_size=18, pad=12, align="center",
                                             bg=(0, 0, 0, 140), colors=(TITLE_COLOR,))
            overlay.draw_at(label, w, h, anchor="bottomcenter", margin=60)
