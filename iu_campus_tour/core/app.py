from enum import Enum

import numpy as np
import pygame
from OpenGL.GL import (
    glClearColor, glClear, glEnable,
    GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_DEPTH_TEST, GL_CULL_FACE, glDisable, GL_DEPTH_CLAMP,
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
from scene.extras import Minimap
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
    "W A S D: move    Shift: run",
    "SPACE: jump    TAB: release mouse",
    "M: menu    H: hide help",
]

TOUR_SPEED_STEP = 0.5
TOUR_SPEED_MIN = 0.5
TOUR_SPEED_MAX = 12.0

GROUNDED_TOLERANCE = 0.05
GROUND_FOLLOW_RATE = 14.0
FLY_MIN_HEIGHT = 0.3
STOP_SEARCH_RADIUS = 80.0

LAMP_DAYLIGHT_ON = 0.55
LAMP_FADE_RANGE = 0.35
MAX_LAMPS = 24
SHADOW_FADE_START = 1.0
SHADOW_FADE_END = 0.5

PANEL_WRAP_WIDTH = 60
TITLE_COLOR = (255, 230, 140)
FOOTER_COLOR = (180, 220, 255)

TEXT_SLOTS = ("help", "hint", "released", "compass", "tour", "info", "stop_panel", "place_label")


class App:
    DEBUG_NAMES = ("normal", "shadow factor", "normals")
    SPAWN_POS = (0.0, config.EYE_HEIGHT, 15.0)
    SPAWN_YAW = -90.0

    def __init__(self):
        self.window = Window()
        self.timer = Timer()
        self.running = True

        self._init_renderer()
        self._init_world()
        self._init_tour()
        self._init_ui()
        self._init_state()

        self.mode = Mode.MENU
        self.mouse_captured = False
        self.set_mode(Mode.MENU)

    def _init_renderer(self):
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glClearColor(*config.CLEAR_COLOR)

        self.shader = Shader.from_files("phong.vert", "phong.frag")
        self.depth_shader = Shader.from_files("shadow.vert", "shadow.frag")
        self.shadow_map = ShadowMap(config.SHADOW_MAP_SIZE)
        self.light = DirectionalLight()

    def _init_world(self):
        self.scene = build_campus()
        self.SPAWN_POS = getattr(self.scene, "spawn_pos", self.SPAWN_POS)
        self.SPAWN_YAW = getattr(self.scene, "spawn_yaw", self.SPAWN_YAW)

        height_at = getattr(self.scene, "height_at", None)
        self._ground_at = (lambda x, z: height_at(float(x), float(z)) if height_at else 0.0)
        self.jump_velocity = 0.0

        self.skybox = Skybox()
        self.camera = FirstPersonCamera(position=self.SPAWN_POS, yaw=self.SPAWN_YAW)
        self.collision = CollisionWorld(self.scene.objects)
        self.collision.dynamic_source = getattr(self.scene, "traffic", None)

    def _init_tour(self):
        tour_points = getattr(self.scene, "tour_waypoints", None) or config.TOUR_WAYPOINTS
        tour_path = CatmullRomPath(tour_points, closed=True)
        tour_info = getattr(self.scene, "tour_info", None) or {}
        self.tour_stops = tour_info.get("stops") or []

        self.places = load_places(config.DATA_DIR / "places.json")
        self.stop_details = [
            self._stop_detail(i, name, fraction * tour_path.total_length, tour_path)
            for i, (name, fraction) in enumerate(self.tour_stops)
        ]
        self.tour = TourController(
            tour_path,
            height_fn=self._ground_at,
            clear_fn=self._tour_spot_clear,
            stops=[fraction * tour_path.total_length for _, fraction in self.tour_stops],
            stop_looks=[detail["look"] for detail in self.stop_details],
        )
        self._label_place = None

        minimap_info = getattr(self.scene, "minimap_info", None)
        self.minimap = Minimap(*minimap_info) if minimap_info else None
        self._map_h = 0

    def _init_ui(self):
        self.overlay = Overlay()
        self.menu = MenuUI(self.overlay)
        self.toast = Toast(self.overlay)
        self._texts = {slot: CachedText(self.overlay) for slot in TEXT_SLOTS}

    def _init_state(self):
        self.use_blinn = False
        self.shadows_on = True
        self.debug_mode = 0
        self._shadow_dirty = True
        self.help_visible = True
        self.help_timer = 0.0
        self.show_info = False
        self._info_lines = []
        self._info_acc = 0.0
        self._last_active_mode = None

    def set_mode(self, new_mode):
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
            else:
                self.jump_velocity = 0.0
                self._snap_camera_to_ground()
                if self.collision.collides(self.camera.position):
                    self._respawn()

        elif new_mode == Mode.TOUR:
            self._set_mouse_capture(True)
            resume = old_mode == Mode.MENU and self._last_active_mode == Mode.TOUR
            if not resume:
                self.tour.start(self.camera)

    def _stop_detail(self, index, name, s, path):
        names = list(getattr(config, "TOUR_STOP_NAMES", []) or [])
        infos = list(getattr(config, "TOUR_STOP_INFO", []) or [])
        name_matches = index < len(infos) and index < len(names) and names[index] == name
        spec = infos[index] if name_matches else {}

        place = find_place(self.places, spec.get("look"))
        if place is None:
            point = path.point_at_distance(s)
            near = nearby_places(self.places, float(point[0]), float(point[2]), STOP_SEARCH_RADIUS)
            place = near[0] if near else None

        look = None
        if place is not None:
            look = tuple(place.get("look_at", place["at"]))
        return {"info": spec.get("info", ""), "place": place, "look": look}

    def _tour_spot_clear(self, x, z):
        y = self._ground_at(x, z) + config.EYE_HEIGHT
        return not self.collision.collides(np.array([x, y, z], dtype=np.float32))

    def _respawn(self):
        self.jump_velocity = 0.0
        self.camera.position[:] = self.SPAWN_POS
        self.camera.yaw, self.camera.pitch = self.SPAWN_YAW, 0.0
        self.camera._update_vectors()

    def _eye_height_here(self):
        return self._ground_at(self.camera.position[0], self.camera.position[2]) + config.EYE_HEIGHT

    def _snap_camera_to_ground(self):
        self.camera.position[1] = self._eye_height_here()

    def _set_mouse_capture(self, enabled):
        self.mouse_captured = enabled
        pygame.event.set_grab(enabled)
        pygame.mouse.set_visible(not enabled)
        pygame.mouse.get_rel()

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
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.VIDEORESIZE:
                self.window.resize(event.w, event.h)
            elif event.type == getattr(pygame, "WINDOWMINIMIZED", -1):
                self.window.minimized = True
            elif event.type == getattr(pygame, "WINDOWRESTORED", -1):
                self.window.minimized = False
            elif event.type == pygame.KEYDOWN:
                self._on_key_down(event.key)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self._on_click(event.pos)

    def _on_click(self, pos):
        if self.mode == Mode.MENU:
            item_id = self.menu.hit(*pos)
            if item_id is not None:
                self._activate(item_id)
        elif self.mode == Mode.FREE and not self.mouse_captured:
            self._set_mouse_capture(True)

    def _activate(self, item_id):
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
        elif key in (pygame.K_ESCAPE, pygame.K_m):
            if self._last_active_mode in (Mode.FREE, Mode.TOUR):
                self.set_mode(self._last_active_mode)
            elif key == pygame.K_ESCAPE:
                self._activate("quit")
        elif key == pygame.K_q:
            self._activate("quit")

    def _tour_key(self, key):
        tour = self.tour
        if key == pygame.K_SPACE:
            tour.paused = not tour.paused
            self.toast.show("Tour paused" if tour.paused else "Tour resumed")
        elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            tour.speed = min(tour.speed + TOUR_SPEED_STEP, TOUR_SPEED_MAX)
            self.toast.show(f"Speed: {tour.speed:.1f} m/s")
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            tour.speed = max(tour.speed - TOUR_SPEED_STEP, TOUR_SPEED_MIN)
            self.toast.show(f"Speed: {tour.speed:.1f} m/s")
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER) and tour.at_stop:
            tour.skip_stop()
            self.toast.show("Continuing the tour")

    def _free_key(self, key):
        camera = self.camera
        if key == pygame.K_SPACE and not camera.fly_mode:
            on_ground = camera.position[1] <= self._eye_height_here() + GROUNDED_TOLERANCE
            if self.jump_velocity == 0.0 and on_ground:
                self.jump_velocity = config.JUMP_SPEED

        if key == pygame.K_TAB:
            self._set_mouse_capture(not self.mouse_captured)
            self.toast.show("Mouse: camera control" if self.mouse_captured
                            else "Mouse released (TAB or click to resume)")
        elif key == pygame.K_g:
            camera.fly_mode = not camera.fly_mode
            self.toast.show("Fly mode: ON (Q/E for up/down)" if camera.fly_mode else "Fly mode: OFF")
            if not camera.fly_mode:
                self._snap_camera_to_ground()
                if self.collision.collides(camera.position):
                    self._respawn()
                    self.toast.show("Fly mode: OFF - inside an obstacle, returned to spawn point")
        elif key == pygame.K_r:
            self._respawn()
            self.toast.show("Returned to spawn point")
        elif key == pygame.K_h:
            self.help_visible, self.help_timer = not self.help_visible, 0.0

    def _common_key(self, key):
        if key == pygame.K_t:
            self.light.paused = not self.light.paused
            self.toast.show("Day/night cycle paused" if self.light.paused
                            else "Day/night cycle running")
        elif key == pygame.K_b:
            self.use_blinn = not self.use_blinn
            self.toast.show("Specular: Blinn-Phong" if self.use_blinn else "Specular: Phong")
        elif key == pygame.K_n:
            self.shadows_on = not self.shadows_on
            self._shadow_dirty = True
            self.toast.show("Shadows: ON" if self.shadows_on else "Shadows: OFF")
        elif key == pygame.K_F2:
            self.debug_mode = (self.debug_mode + 1) % 3
            self.toast.show(f"Debug mode: {self.DEBUG_NAMES[self.debug_mode]}")
        elif key == pygame.K_i:
            self.show_info = not self.show_info
            self._info_lines = []

    def _update(self, dt):
        keys = pygame.key.get_pressed()
        if self.mode == Mode.FREE:
            self._update_free(keys, dt)
        elif self.mode == Mode.TOUR:
            self._update_tour(dt)

        player_xz = (float(self.camera.position[0]), float(self.camera.position[2]))
        campus_open = self.light.daylight >= config.CAMPUS_CLOSE_DAYLIGHT
        closes_soon = self.light.daylight_in(config.CAMPUS_EVACUATE_SECONDS) < config.CAMPUS_CLOSE_DAYLIGHT
        self.scene.update_dynamic(dt, player_xz, campus_open=campus_open,
                                  campus_closing=campus_open and closes_soon, day_phase=self.light.phase)
        self.light.advance(dt)
        self._shadow_dirty |= (self.light.update(self.camera.position)
                               or bool(self.scene.dynamic)
                               or (self.scene.airplane is not None and self.scene.airplane.flying))

        self.toast.update(dt)
        self._update_help(dt)
        self._update_info(dt)

    def _update_tour(self, dt):
        pygame.mouse.get_rel()
        traffic = getattr(self.scene, "traffic", None)
        obstacles = traffic.circles() if traffic is not None else None
        self.tour.update(self.camera, dt, obstacles=obstacles)
        if self.tour.at_stop:
            self._label_place = None
        else:
            self._label_place = place_in_view(self.places, self.camera.position, self.camera.front)

    def _update_help(self, dt):
        if self.mode == Mode.FREE and self.help_visible:
            self.help_timer += dt
            if self.help_timer >= config.HELP_AUTOHIDE_SECONDS:
                self.help_visible = False

    def _update_info(self, dt):
        if self.show_info and self.mode != Mode.MENU:
            self._info_acc += dt
            if self._info_acc >= config.INFO_REFRESH_SECONDS or not self._info_lines:
                self._info_acc = 0.0
                self._info_lines = self._build_info()

    def _update_free(self, keys, dt):
        camera = self.camera
        if self.mouse_captured:
            camera.process_mouse(*pygame.mouse.get_rel())

        delta = camera.get_move_delta(keys, dt)
        if camera.fly_mode:
            camera.position = camera.position + np.asarray(delta, dtype=np.float32)
            camera.position[1] = max(camera.position[1], FLY_MIN_HEIGHT)
            return
        camera.position = self.collision.move(camera.position, delta)

        ground_y = self._eye_height_here()
        if self.jump_velocity != 0.0:
            self.jump_velocity -= config.GRAVITY * dt
            camera.position[1] += self.jump_velocity * dt
            if camera.position[1] <= ground_y:
                camera.position[1] = ground_y
                self.jump_velocity = 0.0
        else:
            camera.position[1] += (ground_y - camera.position[1]) * min(1.0, GROUND_FOLLOW_RATE * dt)

    def _build_info(self):
        x, y, z = (float(v) for v in self.camera.position)
        heading, bearing = compass_text(self.camera.front)
        return [
            f"FPS: {self.timer.fps:.0f}    Mode: {self.mode.name}",
            f"Position: x={x:.1f}  y={y:.1f}  z={z:.1f}",
            f"Heading: {heading} ({bearing:.0f}°)",
            f"Specular: {'Blinn-Phong' if self.use_blinn else 'Phong'}    "
            f"Shadows: {'ON' if self.shadows_on else 'OFF'}",
            f"Debug: {self.DEBUG_NAMES[self.debug_mode]}",
        ]

    def _render_shadow_pass(self):
        self.shadow_map.begin()
        glEnable(GL_DEPTH_CLAMP)
        self.depth_shader.use()
        self.depth_shader.set_mat4("uLightSpace", self.light.light_space)
        self.scene.draw_depth(self.depth_shader, eye=self.camera.position)
        glDisable(GL_DEPTH_CLAMP)
        self.shadow_map.end(self.window.width, self.window.height)

    def _shadow_strength(self):
        if not self.shadows_on:
            return 0.0
        fade = (self.light.daylight - SHADOW_FADE_END) / (SHADOW_FADE_START - SHADOW_FADE_END)
        return float(np.clip(fade, 0.0, 1.0))

    def _shadows_active(self):
        return self._shadow_strength() > 0.0

    def _render(self):
        if self._shadows_active() and self._shadow_dirty:
            self._render_shadow_pass()
            self._shadow_dirty = False

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        view = self.camera.get_view_matrix()
        projection = self.camera.get_projection_matrix(self.window.aspect)

        self._set_scene_uniforms(self.shader, view, projection)
        self.shadow_map.bind(1)

        self.scene.draw(self.shader, eye=self.camera.position)
        self.skybox.draw(view, projection, self.light.sun_direction, self.light.color)
        self._render_ui()

    def _set_scene_uniforms(self, shader, view, projection):
        light = self.light
        shader.use()
        shader.set_mat4("uView", view)
        shader.set_mat4("uProjection", projection)
        shader.set_mat4("uLightSpace", light.light_space)
        shader.set_vec3("uLightDir", *light.direction)
        shader.set_vec3("uLightColor", *light.color)
        shader.set_vec3("uAmbient", *light.ambient)
        shader.set_vec3("uViewPos", *self.camera.position)
        shader.set_int("uBlinn", int(self.use_blinn))
        shader.set_int("uShadowsOn", int(self._shadows_active()))
        shader.set_float("uShadowStrength", self._shadow_strength())
        shader.set_int("uDebug", self.debug_mode)
        shader.set_float("uShadowTexel", 1.0 / config.SHADOW_MAP_SIZE)
        shader.set_float("uNormalOffset", light.normal_offset)
        shader.set_float("uBias", config.SHADOW_BIAS)
        shader.set_int("uShadowMap", 1)
        self._set_lamp_uniforms(shader)

    def _set_lamp_uniforms(self, shader):
        lamps = self.scene.lamps
        if len(lamps):
            strength = float(np.clip((LAMP_DAYLIGHT_ON - self.light.daylight) / LAMP_FADE_RANGE, 0.0, 1.0))
        else:
            strength = 0.0
        shader.set_float("uLampStrength", strength)
        if strength <= 0.0:
            shader.set_int("uLampCount", 0)
            return
        dist_sq = ((lamps[:, 0] - self.camera.position[0]) ** 2
                   + (lamps[:, 2] - self.camera.position[2]) ** 2)
        nearest = lamps[np.argsort(dist_sq)[:MAX_LAMPS]]
        shader.set_vec3_array("uLampPos", nearest)
        shader.set_int("uLampCount", len(nearest))

    def _render_ui(self):
        w, h = self.window.width, self.window.height
        if w <= 0 or h <= 0:
            return
        if self.mode == Mode.MENU:
            self._render_menu(w, h)
            return

        heading, _ = compass_text(self.camera.front)
        compass = self._texts["compass"].get([f"Heading: {heading}"], title=False, font_size=18,
                                             pad=10, align="center", min_size=(150, 0))
        self.overlay.draw_at(compass, w, h, anchor="topright")

        self._map_h = 0
        if self.minimap is not None and self.mode != Mode.TOUR:
            airplane = self.scene.airplane
            plane = airplane.xz if airplane is not None and airplane.flying else None
            self._map_h = self.minimap.draw(self.overlay, w, h, self.camera.position, self.camera.front, plane)

        if self.mode == Mode.FREE:
            self._render_free_hud(w, h)
        elif self.mode == Mode.TOUR:
            self._render_tour_hud(w, h)
        self.toast.draw(self.overlay, w, h)

    def _render_menu(self, w, h):
        can_resume = self._last_active_mode in (Mode.FREE, Mode.TOUR)
        last = self._last_active_mode
        self.menu.set_items([
            ("free", "[1]  Resume exploration" if last == Mode.FREE else "[1]  Free exploration"),
            ("tour", "[2]  Resume tour" if last == Mode.TOUR else "[2]  Automatic tour"),
            ("quit", "[Q]  Quit" if can_resume else "[ESC]  Quit"),
        ])
        self.menu.footer = ("Click a button or press its key    ESC: back" if can_resume
                            else "Click a button or press its key")
        self.menu.draw(w, h)

    def _render_free_hud(self, w, h):
        overlay, texts = self.overlay, self._texts
        if self.mouse_captured and config.SHOW_CROSSHAIR:
            self._draw_crosshair(w, h)

        if self.help_visible:
            help_texture = texts["help"].get(HELP_LINES, font_size=18, pad=14)
        else:
            help_texture = texts["hint"].get(["H: help    M: menu"], title=False, font_size=16, pad=10,
                                             bg=(0, 0, 0, 110))
        overlay.draw_at(help_texture, w, h, anchor="bottomleft")

        if not self.mouse_captured:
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

    def _render_tour_hud(self, w, h):
        overlay, texts, tour = self.overlay, self._texts, self.tour
        progress = tour.progress()
        if tour.paused:
            state = "PAUSED"
        elif tour.at_stop:
            state = "AT STOP"
        elif tour.waiting:
            state = "WAITING"
        else:
            state = "RUNNING"

        lines = [f"Tour: {int(progress * 100)}%  ({state})  {tour.speed:.1f} m/s"]
        status = stop_status(self.tour_stops, progress,
                             current=tour.stop_index if tour.at_stop else None)
        if status:
            current_label = "Now at" if tour.at_stop else "Last stop"
            lines += [f"{current_label}: {status[0]}", f"Next: {status[1]}"]
        lines.append("SPACE pause   +/- speed   ENTER next   T time   M menu")

        panel = texts["tour"].get(lines, title=False, font_size=20, pad=14)
        x, y, panel_w, panel_h = overlay.draw_at(panel, w, h, anchor="topleft", offset=(0, self._map_h))
        self._draw_progress_bar(x, y + panel_h + 6, panel_w, progress, w, h)

        self._render_place_info(w, h)
        if self.show_info and self._info_lines:
            info = texts["info"].get(self._info_lines, title=False, font_size=16, pad=12)
            overlay.draw_at(info, w, h, anchor="bottomleft")

    def _draw_progress_bar(self, x, y, width, progress, w, h):
        overlay = self.overlay
        overlay.fill_rect(x, y, width, 8, (0, 0, 0, 0.55), w, h)
        overlay.fill_rect(x, y, width * progress, 8, (0.3, 0.75, 1.0, 0.95), w, h)
        for _, fraction in self.tour_stops:
            overlay.fill_rect(x + width * fraction - 1, y - 2, 2, 12, (1, 1, 1, 0.8), w, h)

    def _stop_panel_lines(self):
        i = self.tour.stop_index
        has_detail = i is not None and i < len(self.stop_details)
        detail = self.stop_details[i] if has_detail else {}
        place = detail.get("place")
        has_stop = i is not None and i < len(self.tour_stops)
        name = self.tour_stops[i][0] if has_stop else "Tour stop"

        place_lines = place_detail_lines(place) if place else [name]
        body = [f"Stop {i + 1}/{len(self.tour_stops)}: {name}"] if place and i is not None else []
        if detail.get("info"):
            body.append(detail["info"])
        body += place_lines[1:]

        if self.tour.paused:
            footer = "Paused - SPACE to resume"
        else:
            seconds_left = int(np.ceil(self.tour.dwell_remaining))
            footer = f"Continuing in {seconds_left} s   -   ENTER: continue now"
        return [place_lines[0]] + wrap_lines(body, PANEL_WRAP_WIDTH) + ["", footer]

    def _render_place_info(self, w, h):
        overlay, texts = self.overlay, self._texts
        if self.tour.at_stop:
            lines = self._stop_panel_lines()
            colors = [TITLE_COLOR] + [None] * (len(lines) - 2) + [FOOTER_COLOR]
            panel = texts["stop_panel"].get(lines, font_size=20, pad=18, bg=(0, 0, 0, 170),
                                            colors=tuple(colors))
            overlay.draw_at(panel, w, h, anchor="bottomcenter", margin=40)
        elif self._label_place is not None:
            lines = wrap_lines(place_label_lines(self._label_place), PANEL_WRAP_WIDTH)
            label = texts["place_label"].get(lines, font_size=18, pad=12, align="center",
                                             bg=(0, 0, 0, 140), colors=(TITLE_COLOR,))
            overlay.draw_at(label, w, h, anchor="bottomcenter", margin=60)
