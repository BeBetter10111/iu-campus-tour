# IU Campus Virtual Tour

**Computer Graphics (IT024IU) – Final Project · Team CG10**
Lê Hồ Chí Hải – ITCSIU24025 · International University, VNU-HCM

A 3D virtual tour of the International University campus, written in Python with modern OpenGL 3.3
(core profile, GLSL shaders) on top of pygame-ce. Building footprints and roads come from OpenStreetMap
(`assets/data/campus_osm.json`) and are extruded into textured 3D buildings at start-up.

Visitors can walk around the campus freely (first-person, with collision, jumping and a fly mode), or
follow an automatic guided tour that moves along a Catmull-Rom spline, stops at key buildings and shows
information about them. A day/night cycle moves the sun, which casts real-time shadows (shadow mapping),
while cars and pedestrians move along the roads.

## Submission contents
* Source code, shaders (`assets/shaders/`), data and fonts (`assets/`), `requirements.txt`, this README
* `report/` – final report (PDF + DOCX)
* `slides/` – presentation (PPTX + PDF)
* `screenshots/` – screenshots captured from the running application

## Requirements
* Python 3.10 or newer (tested with Python 3.14 on Windows 11)
* A GPU/driver that supports **OpenGL 3.3 core** (tested on AMD Radeon integrated graphics)
* Python packages listed in `requirements.txt` (pygame-ce, PyOpenGL, NumPy, Pillow; pytest for tests)

## Installation and running
```bash
python -m venv .venv
# Windows:          .venv\Scripts\activate
# macOS / Linux:    source .venv/bin/activate
pip install -r requirements.txt
python main.py
```
Run `main.py` from this folder. Start-up takes about 15–20 seconds because the campus
(buildings, roads, sidewalks, 465 trees and the traffic) is generated from the OSM data.

## Controls

### Menu
| Key | Function |
|---|---|
| 1 / 2 (or ↑ ↓ + ENTER, or mouse click) | Free exploration / automatic tour |
| ESC | Quit |

### Free exploration
| Key | Function |
|---|---|
| W A S D, Shift, mouse | Move, run, and look |
| SPACE | Jump |
| G | Fly mode on/off (E or SPACE up, Q or Ctrl down) |
| R | Return to the spawn point |
| TAB | Release / capture the mouse |
| H | Show / hide the help panel |

### Automatic tour
| Key | Function |
|---|---|
| SPACE | Pause / resume the tour |
| ENTER | Leave the current stop now (otherwise the tour continues after 7 s) |
| + / - | Change tour speed |

### Both modes
| Key | Function |
|---|---|
| T | Pause / resume the day-night cycle |
| B | Switch specular model: Phong ↔ Blinn-Phong |
| N | Shadows on/off |
| F2 | Debug view: normal → shadow factor → normals |
| F3 | Info overlay (FPS, position, heading, time) |
| M / ESC | Return to the menu |

The day/night cycle runs automatically (one full day = 5 minutes).

## What visitors see
* **Guided tour stops:** the tour halts at each of its 5 stops for `TOUR_STOP_SECONDS` (7 s), turns
  towards the main building and shows an information panel (name, floors, what is inside).
* **Building labels:** while the tour is walking, the building in front of the camera is named on
  screen with a one-line description.
* **Compass and clock:** the current heading and time of day are shown in the top-right corner.

## Graphics techniques
| Technique | Where |
|---|---|
| Model / view / perspective projection matrices, first-person camera | `graphics/math3d.py`, `scene/camera.py` |
| Catmull-Rom spline camera path with arc-length parameterisation | `scene/path.py`, `scene/tour.py` |
| Polygon extrusion and ear-clipping triangulation of OSM footprints | `graphics/extrude.py`, `scene/osm_campus.py` |
| Texture mapping (procedural brick, glass, grass, asphalt, paving), mipmaps, anisotropic filtering | `graphics/texture.py`, `graphics/procedural_textures.py` |
| Cube-map skybox with sun disc, moon and dusk tint | `scene/skybox.py`, `assets/shaders/skybox.*` |
| Phong and Blinn-Phong lighting with a directional sun/moon | `assets/shaders/phong.*`, `scene/light.py` |
| Shadow mapping (4096² depth map, 3×3 PCF, normal-offset bias, texel snapping) | `graphics/shadow_map.py`, `assets/shaders/shadow.*` |
| Time-based animation (frame-rate independent movement, day/night, traffic) | `core/timer.py`, `scene/traffic.py` |
| AABB + wall-segment collision with sliding | `scene/collision.py` |
| 2D text/HUD overlay rendered as textured quads | `core/ui.py`, `core/hud.py`, `assets/shaders/ui.*` |

## Project structure
```
main.py              entry point
config.py            all tunable settings (window, camera, sun, shadows, tour)
core/                window, timer, main application loop, HUD / menu overlay
graphics/            shaders, meshes, textures, shadow map, procedural geometry (buildings, trees, fences, signs)
scene/               camera, light, skybox, OSM campus builder, collision, tour route, traffic
assets/shaders/      GLSL shaders (phong, shadow, skybox, ui)
assets/data/         OSM campus data, building overrides, landscape, places and tour info (JSON)
assets/fonts/        DejaVu Sans fonts used for the HUD
tools/fetch_osm.py   downloads fresh campus data from the OpenStreetMap Overpass API
tests/               pytest unit tests (117 tests)
```

## Testing
```bash
python -m pytest
```

## Asset credits
* **Map data:** © OpenStreetMap contributors, available under the Open Database License (ODbL) –
  https://www.openstreetmap.org/copyright. Downloaded through the Overpass API (`tools/fetch_osm.py`)
  and edited by hand in `assets/data/building_overrides.json` and `assets/data/landscape.json`.
* **Fonts:** DejaVu Sans and DejaVu Sans Bold – DejaVu Fonts project, Bitstream Vera / DejaVu license
  (see `assets/fonts/DEJAVU-LICENSE.txt`).
* **Textures and sky:** generated procedurally in code (`graphics/procedural_textures.py`,
  `graphics/texture.py`); no third-party image files are used. Real photos placed in
  `assets/textures/` or `assets/skybox/` would replace them automatically.
* **3D models:** all buildings, trees, cars, pedestrians, fences, benches and signs are built in code.
  `assets/models/test.obj` is a small pyramid written for testing the OBJ loader.
* **Building information** (`assets/data/places.json`): written by the author from the IU campus and
  Google Maps.
* **Libraries:** pygame-ce, PyOpenGL, NumPy, Pillow (see `requirements.txt`).
