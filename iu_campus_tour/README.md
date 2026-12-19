# IU Campus Virtual Tour

**Computer Graphics – Final Project**
Lê Hồ Chí Hải – ITCSIU24025 · International University, VNU-HCM

A 3D virtual tour of the International University campus, written in Python with modern OpenGL 3.3 on top of pygame-ce. Building footprints and roads come from OpenStreetMap and are extruded into textured 3D buildings at start-up.

Visitors can walk around the campus freely , or follow an automatic guided tour, stops at key buildings and shows information about them. A day/night cycle moves the sun, which casts real-time shadows,
while cars and pedestrians travel to destinations along planned routes: cars stop at traffic lights at
the main intersections, and pedestrians step aside for passing cars. The weather changes on its own between clear skies,
rain, thunderstorms, fog and snow.

## Requirements
* Python 3.10+
* A GPU/driver that supports **OpenGL 3.3 core** 
* Python packages listed in `requirements.txt`

## Installation and running

Open a terminal in the folder that contains `main.py` and `requirements.txt`.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

### macOS or Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

## Controls

### Menu
| Key | Function |
|---|---|
| 1 / 2 / 3 (or ↑ ↓ + ENTER, or mouse click) | Free exploration / automatic tour / settings |
| Q / ESC | Quit |

### Free exploration
| Key | Function |
|---|---|
| W A S D, Shift, mouse | Move, run, and look |
| SPACE | Jump |
| G | Fly mode on/off (E or SPACE up, Q or Ctrl down) |
| R | Return to the spawn point |
| TAB | Release / capture the mouse |
| H | Show / hide the help panel |
| V | First / third person |
| Mouse wheel | Zoom the third-person camera |
| F | Get into the nearest car |

### Driving (after F next to a car)
| Key | Function |
|---|---|
| W / S | Accelerate / brake, then reverse (automatic gearbox) |
| A / D | Steer |
| SPACE | Handbrake (slides the rear out in a turn) |
| Mouse | Look around |
| V | Driver's seat / chase view (mouse wheel zooms the chase view) |
| F | Get out |
| R | Get out and return to the spawn point (the car is repaired) |

With I on, the information panel shows speed, gear, rpm and car health.

### Automatic tour
| Key | Function |
|---|---|
| SPACE | Pause / resume the tour |
| ENTER | Leave the current stop now (otherwise the tour continues after 7 s) |
| + / - | Change tour speed |
| 1-9 | Jump to stop 1-9 |

### Both modes
| Key | Function |
|---|---|
| T | Pause / resume the day/night cycle |
| U | Switch between the computer's real clock and the fast 5-minute day |
| B | Switch specular between Phong and Blinn-Phong |
| N | Shadows on / off |
| J | Normal maps on / off |
| K | Glass reflections on / off |
| Y | Weather: Clear → Rain → Thunderstorm → Fog → Snow → Auto |
| F2 | Debug view: normal → shadow factor → normals |
| I | Show technical information (FPS, position, heading) |
| O | Sound on / off |
| M / ESC | Back to the menu |

## What visitors see
* **Guided tour stops:** the tour halts at each of its 5 stops for 7s, turns
  towards the main building and shows an information panel (name, floors, what is inside).
* **Building labels:** while the tour is walking, the building in front of the camera is named on
  screen with a one-line description.
* **Sound:** recordings in `assets/sounds/` for rain, thunderstorms, birds, passing cars and
  footsteps (road, grass, or snow while it snows); wind, crickets, thunder claps after each flash, jumps
  and menu / tour-stop cues are synthesized at start-up, as is any recording that is missing.
  `tools/prepare_sounds.py` cuts long recordings into 60 s loops (full files go to `assets/sounds/originals/`, not in git).
* **Compass and minimap:** the current heading is shown in the top-right corner, and a minimap in the
  top-left corner during free exploration.

## Running the tests
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```


## Project structure
| Folder | Content |
|---|---|
| `core/` | Window, main loop, menu, HUD, timer |
| `graphics/` | Matrices, shaders, meshes, textures, shadow map, building extrusion |
| `scene/` | Campus builder, camera, light, collision, tour path, traffic |
| `assets/shaders/` | GLSL shaders (Phong/Blinn-Phong, shadow depth, skybox, UI) |
| `assets/data/` | OSM campus data (already downloaded, `campus_osm.json`), hand-made overrides, place descriptions (`places.json`) and the tour stops (`tour.json`) |
| `tests/` | pytest tests |



## Asset credits
* **Map data:** © OpenStreetMap contributors, available under the Open Database License (ODbL) –
  https://www.openstreetmap.org/copyright
* **Font:** DejaVu Sans – free license, see `assets/fonts/DEJAVU-LICENSE.txt`
* **Logo:** International University (VNU-HCM) logo, used only for this non-commercial university project
* **Textures and sky:** generated in code (`graphics/procedural_textures.py`, `graphics/texture.py`); no image files were downloaded
* **3D models:** buildings, trees, cars and people are built in code; no external models are used

