from enum import Enum

import numpy as np
import pygame
from OpenGL.GL import (
    glClearColor, glClear, glEnable,
    GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_DEPTH_TEST, GL_CULL_FACE,
)

import config
from core.window import Window
from core.timer import Timer
from core.ui import Overlay
from core.hud import CachedText, MenuUI, Toast, compass_text, stop_status, wrap_lines
from graphics.shader import Shader
from graphics.shadow_map import ShadowMap
from scene.camera import FirstPersonCamera
from scene.campus import build_campus
from scene.collision import CollisionWorld
from scene.light import DirectionalLight
from scene.path import CatmullRomPath
from scene.places import (find_place, load_places, nearby_places, place_detail_lines,
                          place_in_view, place_label_lines)
from scene.skybox import Skybox
from scene.tour import TourController


class Mode(Enum):
    MENU = 0
    FREE = 1
    TOUR = 2


HELP_LINES = [
    "Controls",
    "W A S D: move    Shift: run    Mouse: look",
    "G: fly (Q/E for up/down)    R: return to spawn",
    "SPACE: jump    T: pause/resume day-night    TAB: release mouse",
    "M: menu    H: hide help",
    "Advanced: B Phong/Blinn   N shadows   F2 debug   F3 info",
]


class App:
    DEBUG_NAMES = ("normal", "shadow factor", "normals")
    SPAWN_POS = (0.0, config.EYE_HEIGHT, 15.0)
    SPAWN_YAW = -90.0

    def __init__(self, strict=False):
        self.strict = strict
        self.window = Window()
        self.timer = Timer()
        self.running = True

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glClearColor(*config.CLEAR_COLOR)

        # Shaders, lighting and shadows
        self.shader = Shader.from_files("phong.vert", "phong.frag")
        self.depth_shader = Shader.from_files("shadow.vert", "shadow.frag")
        self.shadow_map = ShadowMap(config.SHADOW_MAP_SIZE)
        self.light = DirectionalLight()

        # World (the OSM scene provides its own spawn point, walking heights, traffic and tour route)
        self.scene = build_campus(strict=self.strict)
        self.SPAWN_POS = getattr(self.scene, "spawn_pos", self.SPAWN_POS)
        self.SPAWN_YAW = getattr(self.scene, "spawn_yaw", self.SPAWN_YAW)
        height_at = getattr(self.scene, "height_at", None)
        self._ground_at = (lambda x, z: height_at(float(x), float(z)) if height_at else 0.0)
        self.jump_velocity = 0.0
        self.skybox = Skybox()
        self.camera = FirstPersonCamera(position=self.SPAWN_POS, yaw=self.SPAWN_YAW)
        self.collision = CollisionWorld(self.scene.objects)
        self.collision.dynamic_source = getattr(self.scene, "traffic", None)

        tour_points = getattr(self.scene, "tour_waypoints", None) or config.TOUR_WAYPOINTS
        tour_path = CatmullRomPath(tour_points, closed=True)
        tour_info = getattr(self.scene, "tour_info", None) or {}
        self.tour_stops = tour_info.get("stops") or []

        # Building / place descriptions shown during the tour (assets/data/places.json)
        self.places = load_places(config.DATA_DIR / "places.json")
        self.stop_details = [self._stop_detail(i, name, frac * tour_path.total_length, tour_path)
                             for i, (name, frac) in enumerate(self.tour_stops)]
        self.tour = TourController(tour_path, height_fn=self._ground_at, clear_fn=self._tour_spot_clear,
                                   stops=[frac * tour_path.total_length for _, frac in self.tour_stops],
                                   stop_looks=[d["look"] for d in self.stop_details])
        self._label_place = None        # place the tour camera is looking at while walking

        # Overlays
        self.overlay = Overlay()
        self.menu = MenuUI(self.overlay)
        self.toast = Toast(self.overlay)
        self._texts = {k: CachedText(self.overlay)
                       for k in ("help", "hint", "released", "compass", "tour", "info",
                                 "stop_panel", "place_label")}

        # Render toggles and HUD state
        self.use_blinn = False
        self.shadows_on = True
        self.debug_mode = 0
        self._shadow_dirty = True
        self.help_visible = True
        self.help_timer = 0.0
        self.show_info = False
        self._info_lines = []
        self._info_acc = 0.0
        self._last_active_mode = None   # mode we left to open the menu

        self.mode = Mode.MENU
        self.mouse_captured = False
        self.set_mode(Mode.MENU)

    # ------------------------------------------------------------------ state

    def set_mode(self, new_mode):
        """Update application state and input capture consistently."""
        old_mode, self.mode = self.mode, new_mode
        if new_mode == Mode.MENU:
            if old_mode != Mode.MENU:
                self._last_active_mode = old_mode
            self._set_mouse_capture(False)

        elif new_mode == Mode.FREE:
            self._set_mouse_capture(True)
            resume = old_mode == Mode.MENU and self._last_active_mode == Mode.FREE
            if old_mode == Mode.MENU and not resume:
                self._respawn()
                self.help_visible, self.help_timer = True, 0.0
            else:  # resume where we were, unless that spot is now blocked
                self.camera.position[1] = config.EYE_HEIGHT
                if self.collision.collides(self.camera.position):
                    self._respawn()

        elif new_mode == Mode.TOUR:
            self._set_mouse_capture(True)
            self.tour.start(self.camera)

    def _stop_detail(self, index, name, s, path):
        """Info text and place for tour stop ``index`` (config.TOUR_STOP_INFO, else the nearest place)."""
        names = list(getattr(config, "TOUR_STOP_NAMES", []) or [])
        infos = list(getattr(config, "TOUR_STOP_INFO", []) or [])
        spec = infos[index] if index < len(infos) and index < len(names) and names[index] == name else {}
        place = find_place(self.places, spec.get("look"))
        if place is None:
            p = path.point_at_distance(s)
            near = nearby_places(self.places, float(p[0]), float(p[2]), 80.0)
            place = near[0] if near else None
        look = None
        if place is not None:
            look = tuple(place.get("look_at", place["at"]))
        return {"info": spec.get("info", ""), "place": place, "look": look}

    def _tour_spot_clear(self, x, z):
        """The guided tour may step aside to (x, z) only if no wall, fence or tree is there."""
        y = self._ground_at(x, z) + config.EYE_HEIGHT
        return not self.collision.collides(np.array([x, y, z], dtype=np.float32))

    def _respawn(self):
        self.camera.position[:] = self.SPAWN_POS
        self.camera.yaw, self.camera.pitch = self.SPAWN_YAW, 0.0
        self.camera._update_vectors()

    def _set_mouse_capture(self, enabled):
        self.mouse_captured = enabled
        pygame.event.set_grab(enabled)
        pygame.mouse.set_visible(not enabled)
        pygame.mouse.get_rel()  # discard movement accumulated before the switch

    # ------------------------------------------------------------------ loop and input

    def run(self):
        while self.running:
            dt = self.timer.tick(config.FPS_CAP)
            self._handle_events()
            if self.window.minimized:
                pygame.time.wait(30)
                continue
            self._update(dt)
            self._render()
            self.window.swap()
            if self.timer.fps_updated:
                self.window.set_title(f"{config.WINDOW_TITLE} | {self.mode.name} | {self.timer.fps:.0f} FPS")
        self.window.close()

    def _handle_events(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.running = False
            elif e.type == pygame.VIDEORESIZE:
                self.window.resize(e.w, e.h)
            elif e.type == getattr(pygame, "WINDOWMINIMIZED", -1):
                self.window.minimized = True
            elif e.type == getattr(pygame, "WINDOWRESTORED", -1):
                self.window.minimized = False
            elif e.type == pygame.KEYDOWN:
                self._on_key_down(e.key)
            elif e.type == pygame.MOUSEMOTION and self.mode == Mode.MENU:
                self.menu.hover(*e.pos)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                self._on_click(e.pos)

    def _on_click(self, pos):
        if self.mode == Mode.MENU:
            index = self.menu.hit(*pos)
            if index is not None:
                self.menu.selected = index
                self._activate(self.menu.selected_id())
        elif self.mode == Mode.FREE and not self.mouse_captured:
            self._set_mouse_capture(True)

    def _activate(self, item_id):
        """Run a menu item ("free", "tour" or "quit")."""
        if item_id == "free":
            self.set_mode(Mode.FREE)
        elif item_id == "tour":
            self.set_mode(Mode.TOUR)
        elif item_id == "quit":
            self.running = False

    def _on_key_down(self, key):
        if self.mode == Mode.MENU:
            self._menu_key(key)
            return
        if key in (pygame.K_ESCAPE, pygame.K_m):
            self.set_mode(Mode.MENU)
            return
        if self.mode == Mode.TOUR:
            self._tour_key(key)
        elif self.mode == Mode.FREE:
            self._free_key(key)
        self._common_key(key)

    def _menu_key(self, key):
        if key in (pygame.K_1, pygame.K_KP1):
            self._activate("free")
        elif key in (pygame.K_2, pygame.K_KP2):
            self._activate("tour")
        elif key == pygame.K_ESCAPE:
            self._activate("quit")
        elif key == pygame.K_UP:
            self.menu.move(-1)
        elif key == pygame.K_DOWN:
            self.menu.move(1)
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self._activate(self.menu.selected_id())

    def _tour_key(self, key):
        if key == pygame.K_SPACE:
            self.tour.paused = not self.tour.paused
            self.toast.show("Tour paused" if self.tour.paused else "Tour resumed")
        elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.tour.speed = min(self.tour.speed + 0.5, 12.0)
            self.toast.show(f"Speed: {self.tour.speed:.1f} m/s")
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.tour.speed = max(self.tour.speed - 0.5, 0.5)
            self.toast.show(f"Speed: {self.tour.speed:.1f} m/s")
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.tour.at_stop:
            self.tour.skip_stop()
            self.toast.show("Continuing the tour")

    def _free_key(self, key):
        if key == pygame.K_SPACE and not self.camera.fly_mode:
            # Jump only when standing on the ground (not already in the air).
            grounded_y = self._ground_at(self.camera.position[0], self.camera.position[2]) + config.EYE_HEIGHT
            if self.jump_velocity == 0.0 and self.camera.position[1] <= grounded_y + 0.05:
                self.jump_velocity = config.JUMP_SPEED
        if key == pygame.K_TAB:
            self._set_mouse_capture(not self.mouse_captured)
            self.toast.show("Mouse: camera control" if self.mouse_captured
                            else "Mouse released (TAB or click to resume)")
        elif key == pygame.K_g:
            self.camera.fly_mode = not self.camera.fly_mode
            self.toast.show("Fly mode: ON (Q/E for up/down)" if self.camera.fly_mode else "Fly mode: OFF")
        elif key == pygame.K_r:
            self._respawn()
            self.toast.show("Returned to spawn point")
        elif key == pygame.K_h:
            self.help_visible, self.help_timer = not self.help_visible, 0.0

    def _common_key(self, key):
        """Keys that work in both free exploration and the tour."""
        if key == pygame.K_t:
            self.light.paused = not self.light.paused
            self.toast.show(f"Time paused at {self.light.time_label}" if self.light.paused
                            else "Day/night cycle running")
        elif key == pygame.K_b:
            self.use_blinn = not self.use_blinn
            self.toast.show("Specular: Blinn-Phong" if self.use_blinn else "Specular: Phong")
        elif key == pygame.K_n:
            self.shadows_on = not self.shadows_on
            self.toast.show("Shadows: ON" if self.shadows_on else "Shadows: OFF")
        elif key == pygame.K_F2:
            self.debug_mode = (self.debug_mode + 1) % 3
            self.toast.show(f"Debug mode: {self.DEBUG_NAMES[self.debug_mode]}")
        elif key == pygame.K_F3:
            self.show_info = not self.show_info
            self._info_lines = []

    # ------------------------------------------------------------------ update

    def _update(self, dt):
        keys = pygame.key.get_pressed()
        if self.mode == Mode.FREE:
            self._update_free(keys, dt)
        elif self.mode == Mode.TOUR:
            pygame.mouse.get_rel()
            traffic = getattr(self.scene, "traffic", None)
            self.tour.update(self.camera, dt, obstacles=traffic.circles() if traffic is not None else None)
            self._label_place = (None if self.tour.at_stop
                                 else place_in_view(self.places, self.camera.position, self.camera.front))

        self.scene.update_dynamic(dt, (float(self.camera.position[0]), float(self.camera.position[2])))
        self.light.advance(dt)
        self._shadow_dirty |= self.light.update(self.camera.position)

        self.toast.update(dt)
        if self.mode == Mode.FREE and self.help_visible:
            self.help_timer += dt
            if self.help_timer >= config.HELP_AUTOHIDE_SECONDS:
                self.help_visible = False
        if self.show_info and self.mode != Mode.MENU:
            self._info_acc += dt
            if self._info_acc >= config.INFO_REFRESH_SECONDS or not self._info_lines:
                self._info_acc = 0.0
                self._info_lines = self._build_info()

    def _update_free(self, keys, dt):
        """Mouse look, walking with collision, then gravity/jump or flying."""
        if self.mouse_captured:
            self.camera.process_mouse(*pygame.mouse.get_rel())
        delta = self.camera.get_move_delta(keys, dt)
        self.camera.position = self.collision.move(self.camera.position, delta)
        if self.camera.fly_mode:
            self.camera.position[1] = max(self.camera.position[1], 0.3)
            return
        # Keep the camera at eye height above the walking surface (ground, stairs, raised floors).
        ground_y = self._ground_at(self.camera.position[0], self.camera.position[2]) + config.EYE_HEIGHT
        if self.jump_velocity != 0.0:
            self.jump_velocity -= config.GRAVITY * dt
            self.camera.position[1] += self.jump_velocity * dt
            if self.camera.position[1] <= ground_y:      # landed
                self.camera.position[1] = ground_y
                self.jump_velocity = 0.0
        else:
            self.camera.position[1] += (ground_y - self.camera.position[1]) * min(1.0, 14.0 * dt)

    def _build_info(self):
        x, y, z = (float(v) for v in self.camera.position)
        name, bearing = compass_text(self.camera.front)
        return [
            f"FPS: {self.timer.fps:.0f}    Mode: {self.mode.name}",
            f"Position: x={x:.1f}  y={y:.1f}  z={z:.1f}",
            f"Heading: {name} ({bearing:.0f}°)",
            f"Specular: {'Blinn-Phong' if self.use_blinn else 'Phong'}    "
            f"Shadows: {'ON' if self.shadows_on else 'OFF'}",
            f"Time: {self.light.time_label}",
            f"Debug: {self.DEBUG_NAMES[self.debug_mode]}",
        ]

    # ------------------------------------------------------------------ render

    def _render_shadow_pass(self):
        self.shadow_map.begin()
        self.depth_shader.use()
        self.depth_shader.set_mat4("uLightSpace", self.light.light_space)
        self.scene.draw_depth(self.depth_shader, eye=self.camera.position)
        self.shadow_map.end(self.window.width, self.window.height)

    def _render(self):
        # The shadow map is only re-rendered when the light or its frustum moved.
        if self.shadows_on and self._shadow_dirty:
            self._render_shadow_pass()
            self._shadow_dirty = False

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        view = self.camera.get_view_matrix()
        proj = self.camera.get_projection_matrix(self.window.aspect)

        s = self.shader
        s.use()
        s.set_mat4("uView", view)
        s.set_mat4("uProjection", proj)
        s.set_mat4("uLightSpace", self.light.light_space)
        s.set_vec3("uLightDir", *self.light.direction)
        s.set_vec3("uLightColor", *self.light.color)
        s.set_vec3("uAmbient", *self.light.ambient)
        s.set_vec3("uViewPos", *self.camera.position)
        s.set_int("uBlinn", int(self.use_blinn))
        s.set_int("uShadowsOn", int(self.shadows_on))
        s.set_int("uDebug", self.debug_mode)
        s.set_float("uShadowTexel", 1.0 / config.SHADOW_MAP_SIZE)
        s.set_float("uNormalOffset", self.light.normal_offset)
        s.set_float("uBias", config.SHADOW_BIAS)
        s.set_int("uShadowMap", 1)
        self.shadow_map.bind(1)

        self.scene.draw(s, eye=self.camera.position)
        self.skybox.draw(view, proj, self.light.sun_direction, self.light.color)
        self._render_ui()

    def _render_ui(self):
        w, h = self.window.width, self.window.height
        if w <= 0 or h <= 0:
            return
        if self.mode == Mode.MENU:
            resumable = self._last_active_mode == Mode.FREE
            self.menu.set_items([
                ("free", "[1]  Resume exploration" if resumable else "[1]  Free exploration"),
                ("tour", "[2]  Automatic tour"),
                ("quit", "[ESC]  Quit"),
            ])
            self.menu.draw(w, h)
            return

        # Compass + clock, top right (both modes)
        name, _ = compass_text(self.camera.front)
        clock = self.light.time_label + (" (paused)" if self.light.paused else "")
        self.overlay.draw_at(self._texts["compass"].get([f"Heading: {name}    {clock}"], title=False, font_size=18,
                                                       pad=10, align="center", min_size=(150, 0)),
                             w, h, anchor="topright")
        if self.mode == Mode.FREE:
            self._render_free_hud(w, h)
        elif self.mode == Mode.TOUR:
            self._render_tour_hud(w, h)
        self.toast.draw(self.overlay, w, h)

    def _render_free_hud(self, w, h):
        ov, texts = self.overlay, self._texts
        if self.mouse_captured and config.SHOW_CROSSHAIR:
            cx, cy = w / 2, h / 2
            dark, light = (0, 0, 0, 0.6), (1, 1, 1, 0.9)
            ov.fill_rect(cx - 7, cy - 2, 14, 4, dark, w, h)       # dark outline
            ov.fill_rect(cx - 2, cy - 7, 4, 14, dark, w, h)
            ov.fill_rect(cx - 6, cy - 1, 12, 2, light, w, h)      # white cross
            ov.fill_rect(cx - 1, cy - 6, 2, 12, light, w, h)
        if self.help_visible:
            tex = texts["help"].get(HELP_LINES, font_size=18, pad=14)
        else:
            tex = texts["hint"].get(["H: help    M: menu"], title=False, font_size=16, pad=10, bg=(0, 0, 0, 110))
        ov.draw_at(tex, w, h, anchor="bottomleft")
        if not self.mouse_captured:
            ov.draw_at(texts["released"].get(
                ["Mouse released", "Click or press TAB to continue looking around"],
                font_size=20, pad=16, align="center", bg=(0, 0, 0, 170)),
                w, h, anchor="bottomcenter", margin=60)
        if self.show_info and self._info_lines:
            ov.draw_at(texts["info"].get(self._info_lines, title=False, font_size=16, pad=12),
                       w, h, anchor="topleft")

    def _render_tour_hud(self, w, h):
        ov, texts = self.overlay, self._texts
        progress = self.tour.progress()
        state = ("PAUSED" if self.tour.paused else "AT STOP" if self.tour.at_stop
                 else "WAITING" if self.tour.waiting else "RUNNING")
        lines = [f"Tour: {int(progress * 100)}%  ({state})  {self.tour.speed:.1f} m/s"]
        status = stop_status(self.tour_stops, progress)
        if status:
            lines += [f"Now at: {status[0]}", f"Next: {status[1]}"]
        lines.append("SPACE pause   +/- speed   ENTER next   T time   M menu")
        x, y, tw, th = ov.draw_at(texts["tour"].get(lines, title=False, font_size=20, pad=14),
                                  w, h, anchor="topleft")
        # Progress bar with a tick per stop
        by = y + th + 6
        ov.fill_rect(x, by, tw, 8, (0, 0, 0, 0.55), w, h)
        ov.fill_rect(x, by, tw * progress, 8, (0.3, 0.75, 1.0, 0.95), w, h)
        for _, frac in self.tour_stops:
            ov.fill_rect(x + tw * frac - 1, by - 2, 2, 12, (1, 1, 1, 0.8), w, h)
        self._render_place_info(w, h)
        if self.show_info and self._info_lines:
            ov.draw_at(texts["info"].get(self._info_lines, title=False, font_size=16, pad=12),
                       w, h, anchor="bottomleft")

    def _stop_panel_lines(self):
        """Lines of the info panel shown while the tour is halted at a stop."""
        i = self.tour.stop_index
        detail = self.stop_details[i] if i is not None and i < len(self.stop_details) else {}
        place = detail.get("place")
        name = self.tour_stops[i][0] if i is not None and i < len(self.tour_stops) else "Tour stop"
        lines = place_detail_lines(place) if place else [name]
        body = [f"Stop {i + 1}/{len(self.tour_stops)}: {name}"] if place and i is not None else []
        if detail.get("info"):
            body.append(detail["info"])
        body += lines[1:]
        if self.tour.paused:
            footer = "Paused - SPACE to resume"
        else:
            footer = f"Continuing in {int(np.ceil(self.tour.dwell_remaining))} s   -   ENTER: continue now"
        return [lines[0]] + wrap_lines(body, 60) + ["", footer]

    def _render_place_info(self, w, h):
        """Building info during the tour: full panel at a stop, short label while walking."""
        ov, texts = self.overlay, self._texts
        if self.tour.at_stop:
            lines = self._stop_panel_lines()
            colors = [(255, 230, 140)] + [None] * (len(lines) - 2) + [(180, 220, 255)]
            ov.draw_at(texts["stop_panel"].get(lines, font_size=20, pad=18, bg=(0, 0, 0, 170),
                                               colors=tuple(colors)),
                       w, h, anchor="bottomcenter", margin=40)
        elif self._label_place is not None:
            lines = wrap_lines(place_label_lines(self._label_place), 60)
            ov.draw_at(texts["place_label"].get(lines, font_size=18, pad=12, align="center",
                                                bg=(0, 0, 0, 140), colors=((255, 230, 140),)),
                       w, h, anchor="bottomcenter", margin=60)
