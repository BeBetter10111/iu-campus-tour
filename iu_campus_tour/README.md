# IU Campus Virtual Tour

**Computer Graphics – Final Project**
Lê Hồ Chí Hải – ITCSIU24025 · International University, VNU-HCM

A 3D virtual tour of the International University campus, written in Python with modern OpenGL 3.3
(core profile, GLSL shaders) on top of pygame-ce. Building footprints and roads come from OpenStreetMap
(`assets/data/campus_osm.json`) and are extruded into textured 3D buildings at start-up.

Visitors can walk around the campus freely (first-person, with collision, jumping and a fly mode), or
follow an automatic guided tour that moves along a Catmull-Rom spline, stops at key buildings and shows
information about them. A day/night cycle moves the sun, which casts real-time shadows (shadow mapping),
while cars and pedestrians move along the roads.

## Requirements
* Python 3.10+
* A GPU/driver that supports **OpenGL 3.3 core** (tested on AMD Radeon integrated graphics)
* Python packages listed in `requirements.txt`

## Installation and running

Open a terminal in the `iu_campus_tour` directory containing `main.py` and `requirements.txt`.
For this Windows workspace, run `cd .\iu-campus-tour\iu_campus_tour` from the workspace root.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Once the dependencies are installed, run only the last command. In VS Code, open the workspace
root and press **F5** with **Run IU Campus Tour** selected to use the same virtual environment.

### macOS or Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

The campus is generated at startup. Allow about 20 seconds for the menu to appear.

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
