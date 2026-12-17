import math

import pygame

import config
from core.audio import Audio
from core.hud import compass_text
from core.hud_renderer import HudRenderer
from core.modes import Mode
from core.player import DEFAULT_SPAWN_POS, DEFAULT_SPAWN_YAW, PlayerController
from core.renderer import Renderer
from core.settings import build_settings
from core.timer import Timer
from core.tour_session import TourSession
from core.window import Window
from scene.avatar import Avatar
from scene.camera import FirstPersonCamera, ThirdPersonCamera
from scene.campus import build_campus
from scene.collision import CollisionWorld
from scene.minimap import campus_minimap
from scene.light import DirectionalLight
from scene.places import load_places
from scene.skybox import Skybox
from scene.surface import nearest_car_distance, surface_at
from scene.weather import Weather

TOUR_SPEED_STEP = 0.5
# Footsteps crunch once snow covers the ground at least this much.
SNOW_STEPS = 0.5


class App:
    audio = None
    menu_page = "main"

    def __init__(self):
        self.window = Window()
        self.audio = Audio()
        self.timer = Timer()
        self.running = True

        self.renderer = Renderer(self.window)
        self.light = DirectionalLight()
        self.weather = Weather()
        self._init_world()

        minimap_info = getattr(self.scene, "minimap_info", None)
        self.hud = HudRenderer(campus_minimap(*minimap_info) if minimap_info else None)

        self.settings = build_settings(self)
        self.settings_index = 0
        self.menu_page = "main"
        self.mode = Mode.MENU
        self.mouse_captured = False
        self._last_active_mode = None
        self.set_mode(Mode.MENU)

    def _init_world(self):
        scene = self.scene = build_campus()
        height_at = getattr(scene, "height_at", None)
        ground_at = (lambda x, z: height_at(float(x), float(z))) if height_at else (lambda x, z: 0.0)

        self.skybox = Skybox()
        self.collision = CollisionWorld(scene.objects)
        self.collision.dynamic_source = scene

        spawn_pos = getattr(scene, "spawn_pos", DEFAULT_SPAWN_POS)
        spawn_yaw = getattr(scene, "spawn_yaw", DEFAULT_SPAWN_YAW)
        self.camera = FirstPersonCamera(position=spawn_pos, yaw=spawn_yaw)
        self.player = PlayerController(self.camera, self.collision, ground_at, spawn_pos, spawn_yaw)
        self.view_camera = ThirdPersonCamera(self.camera, self.collision, ground_at)
        self.avatar = scene.add_entity(Avatar(self.camera, self.player))
        self.third_person = False

        places = load_places(config.DATA_DIR / "places.json")
        self.tour = TourSession(scene, places, height_fn=ground_at, clear_fn=self.player.spot_is_clear)

    def set_mode(self, new_mode):
        old_mode, self.mode = self.mode, new_mode

        if new_mode == Mode.MENU:
            self.menu_page = "main"
            if old_mode != Mode.MENU:
                self._last_active_mode = old_mode
            self._set_mouse_capture(False)

        elif new_mode == Mode.FREE:
            self._set_mouse_capture(True)
            resume = old_mode == Mode.MENU and self._last_active_mode == Mode.FREE
            if old_mode == Mode.MENU and not resume:
                self.player.respawn()
                self.hud.show_help()
            else:
                self.player.land()

        elif new_mode == Mode.TOUR:
            self._set_mouse_capture(True)
            resume = old_mode == Mode.MENU and self._last_active_mode == Mode.TOUR
            if not resume:
                self.tour.start(self.camera)

    def _set_mouse_capture(self, enabled):
        self.mouse_captured = enabled
        pygame.event.set_grab(enabled)
        pygame.mouse.set_visible(not enabled)
        pygame.mouse.get_rel()

    def _toast(self, text):
        self.hud.toast.show(text)
        self._sfx("blip")

    def _sfx(self, name):
        if self.audio is not None:
            self.audio.play(name)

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
                self.window.set_title(f"{config.WINDOW_TITLE} | {self.mode.name} | {self.timer.fps:.0f} FPS | {self.scene.draw_calls} draws")
        self.window.close()

    def _handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.VIDEORESIZE:
                self.window.resize(event.w, event.h)
            elif event.type == getattr(pygame, "WINDOWMINIMIZED", -1):
                self.window.minimized = True
                self.audio.pause()
            elif event.type == getattr(pygame, "WINDOWRESTORED", -1):
                self.window.minimized = False
                self.audio.resume()
            elif event.type == pygame.KEYDOWN:
                self._on_key_down(event.key)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                self._on_click(event.pos, event.button)
            elif event.type == pygame.MOUSEWHEEL and self._third_person_view:
                self.view_camera.zoom(-event.y)

    def _on_click(self, pos, button=1):
        if self.mode == Mode.MENU and self.menu_page == "settings":
            index = self.hud.settings_menu.hit_index(*pos)
            if index is not None:
                self.settings_index = index
                self._change_setting(1 if button == 1 else -1)
        elif button != 1:
            return
        elif self.mode == Mode.MENU:
            item_id = self.hud.menu.hit(*pos)
            if item_id is not None:
                self._activate(item_id)
        elif self.mode == Mode.FREE and not self.mouse_captured:
            self._set_mouse_capture(True)

    def _activate(self, item_id):
        self._sfx("click")
        if item_id == "free":
            self.set_mode(Mode.FREE)
        elif item_id == "tour":
            self.set_mode(Mode.TOUR)
        elif item_id == "settings":
            self.menu_page, self.settings_index = "settings", 0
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
        if self.menu_page == "settings":
            self._settings_key(key)
            return
        if key in (pygame.K_1, pygame.K_KP1):
            self._activate("free")
        elif key in (pygame.K_2, pygame.K_KP2):
            self._activate("tour")
        elif key in (pygame.K_3, pygame.K_KP3):
            self._activate("settings")
        elif key in (pygame.K_ESCAPE, pygame.K_m):
            if self._last_active_mode in (Mode.FREE, Mode.TOUR):
                self.set_mode(self._last_active_mode)
            elif key == pygame.K_ESCAPE:
                self._activate("quit")
        elif key == pygame.K_q:
            self._activate("quit")

    def _settings_key(self, key):
        if key in (pygame.K_ESCAPE, pygame.K_m):
            self._close_settings()
        elif key in (pygame.K_UP, pygame.K_w):
            self.settings_index = (self.settings_index - 1) % len(self.settings)
        elif key in (pygame.K_DOWN, pygame.K_s):
            self.settings_index = (self.settings_index + 1) % len(self.settings)
        elif key in (pygame.K_LEFT, pygame.K_a):
            self._change_setting(-1)
        elif key in (pygame.K_RIGHT, pygame.K_d, pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
            self._change_setting(1)

    def _change_setting(self, direction):
        setting = self.settings[self.settings_index]
        if setting.id == "back":
            self._close_settings()
            return
        setting.step(direction)
        # After the change, so a new volume is heard at its new level.
        self._sfx("click")

    def _close_settings(self):
        self.menu_page = "main"
        self._sfx("click")

    def _tour_key(self, key):
        tour = self.tour
        if key == pygame.K_SPACE:
            self._toast("Tour paused" if tour.toggle_pause() else "Tour resumed")
        elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self._toast(f"Speed: {tour.change_speed(TOUR_SPEED_STEP):.1f} m/s")
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self._toast(f"Speed: {tour.change_speed(-TOUR_SPEED_STEP):.1f} m/s")
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER) and tour.skip_stop():
            self._toast("Continuing the tour")

    def _free_key(self, key):
        player = self.player
        if key == pygame.K_SPACE and player.try_jump():
            self._sfx("jump")

        if key == pygame.K_TAB:
            self._set_mouse_capture(not self.mouse_captured)
            self._toast("Mouse: camera control" if self.mouse_captured
                        else "Mouse released (TAB or click to resume)")
        elif key == pygame.K_g:
            if player.toggle_fly():
                self._toast("Fly mode: ON (Q/E for up/down)")
            elif player.drop_to_ground():
                self._toast("Fly mode: OFF - inside an obstacle, returned to spawn point")
            else:
                self._toast("Fly mode: OFF")
        elif key == pygame.K_r:
            player.respawn()
            self._toast("Returned to spawn point")
        elif key == pygame.K_h:
            self.hud.toggle_help()
        elif key == pygame.K_v:
            self.third_person = not self.third_person
            if self.third_person:
                self.view_camera.snap()
            self._toast("View: third person (wheel to zoom)" if self.third_person else "View: first person")

    @property
    def _third_person_view(self):
        return self.mode == Mode.FREE and getattr(self, "third_person", False)

    def _common_key(self, key):
        renderer = self.renderer
        if key == pygame.K_t:
            self.light.paused = not self.light.paused
            self._toast("Day/night cycle paused" if self.light.paused else "Day/night cycle running")
        elif key == pygame.K_u:
            if self.light.toggle_real_clock():
                self._toast(f"Time: real clock ({self.light.clock})")
            else:
                self._toast(f"Time: fast cycle ({config.DAY_NIGHT_DURATION / 60:g} min day)")
        elif key == pygame.K_b:
            self._toast("Specular: Blinn-Phong" if renderer.toggle_blinn() else "Specular: Phong")
        elif key == pygame.K_n:
            self._toast("Shadows: ON" if renderer.toggle_shadows() else "Shadows: OFF")
        elif key == pygame.K_j:
            self._toast("Normal maps: ON" if renderer.toggle_normal_maps() else "Normal maps: OFF")
        elif key == pygame.K_k:
            self._toast("Glass reflections: ON" if renderer.toggle_reflections() else "Glass reflections: OFF")
        elif key == pygame.K_y:
            self._toast(f"Weather: {self.weather.cycle()}")
        elif key == pygame.K_F2:
            self._toast(f"Debug mode: {renderer.cycle_debug()}")
        elif key == pygame.K_i:
            self.hud.toggle_info()
        elif key == pygame.K_o and self.audio is not None:
            self._toast("Sound: ON" if self.audio.toggle_mute() else "Sound: OFF")

    def _update(self, dt):
        keys = pygame.key.get_pressed()
        if self.mode == Mode.FREE:
            mouse_delta = pygame.mouse.get_rel() if self.mouse_captured else None
            x0, z0 = float(self.camera.position[0]), float(self.camera.position[2])
            self.player.update(keys, mouse_delta, dt)
            moved = math.hypot(float(self.camera.position[0]) - x0, float(self.camera.position[2]) - z0)
            self.audio.footsteps(moved, keys[pygame.K_LSHIFT], self.player.grounded, self._step_surface)
            if self.player.just_landed:
                self._sfx("land")
            if self._third_person_view:
                self.view_camera.update(dt)
        elif self.mode == Mode.TOUR:
            pygame.mouse.get_rel()
            was_at_stop = self.tour.controller.at_stop
            self.tour.update(self.camera, dt, self.scene.circles())
            if self.tour.controller.at_stop and not was_at_stop:
                self._sfx("chime")

        self.avatar.visible = self._third_person_view and not self.view_camera.too_close
        self._update_world(dt)
        self.hud.update(dt, self.mode, self._info_lines)

    def _update_world(self, dt):
        light, scene = self.light, self.scene
        player_xz = (float(self.camera.position[0]), float(self.camera.position[2]))
        campus_open = light.daylight >= config.CAMPUS_CLOSE_DAYLIGHT
        closes_soon = light.daylight_in(config.CAMPUS_EVACUATE_SECONDS) < config.CAMPUS_CLOSE_DAYLIGHT
        scene.update_dynamic(dt, player_xz, campus_open=campus_open,
                             campus_closing=campus_open and closes_soon, day_phase=light.phase,
                             day_seconds=light.day_seconds)
        light.advance(dt)
        self.weather.update(dt)
        car = nearest_car_distance(getattr(scene, "traffic", None), *player_xz)
        self.audio.update(dt, self.weather, self.light, car)
        traffic = getattr(scene, "traffic", None)
        if traffic is not None:
            right = (float(self.camera.right[0]), float(self.camera.right[2]))
            self.audio.ped_footsteps(dt, traffic.agents, player_xz, right, self._surface_at)
        self.renderer.invalidate_shadows(scene.has_motion())

    def _step_surface(self):
        return self._surface_at(float(self.camera.position[0]), float(self.camera.position[2]))

    def _surface_at(self, x, z):
        if self.weather.snow_cover >= SNOW_STEPS:
            return "snow"
        return surface_at(getattr(self.scene, "walk_areas", None), x, z)

    def _info_lines(self):
        x, y, z = (float(v) for v in self.camera.position)
        heading, bearing = compass_text(self.camera.front)
        renderer = self.renderer
        return [
            f"FPS: {self.timer.fps:.0f}    Mode: {self.mode.name}",
            f"Position: x={x:.1f}  y={y:.1f}  z={z:.1f}",
            f"Heading: {heading} ({bearing:.0f}°)",
            f"Specular: {'Blinn-Phong' if renderer.use_blinn else 'Phong'}    "
            f"Shadows: {'ON' if renderer.shadows_on else 'OFF'}",
            f"Normal maps: {'ON' if renderer.normal_maps_on else 'OFF'}    "
            f"Glass reflections: {'ON' if renderer.reflections_on else 'OFF'}",
            f"Debug: {renderer.debug_name}    Weather: {self.weather.label}",
            f"Time: {self.light.clock} ({'real' if self.light.real_clock else 'fast'})",
        ]

    def _render(self):
        view = self.view_camera if self._third_person_view else self.camera
        self.renderer.render_world(self.scene, self.skybox, view, self.light, self.weather)
        self.hud.draw(self.window.width, self.window.height, self.mode, self.camera,
                      last_mode=self._last_active_mode, mouse_captured=self.mouse_captured,
                      tour=self.tour, markers=self.scene.map_markers(), settings=self._settings_rows())

    def _settings_rows(self):
        if self.mode != Mode.MENU or self.menu_page != "settings":
            return None
        return [setting.text for setting in self.settings], self.settings_index
