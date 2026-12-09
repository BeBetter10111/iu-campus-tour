# IU Campus Virtual Tour

**Computer Graphics – Final Project**
Lê Hồ Chí Hải – ITCSIU24025 · International University, VNU-HCM

A 3D virtual tour of the International University campus, written in Python with modern OpenGL 3.3
on top of pygame-ce. Building footprints and roads come from OpenStreetMap
and are extruded into textured 3D buildings at start-up.

Visitors can walk around the campus freely , or follow an automatic guided tour, stops at key buildings and shows information about them. A day/night cycle moves the sun, which casts real-time shadows,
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


## What visitors see
* **Guided tour stops:** the tour halts at each of its 5 stops for 7s, turns
  towards the main building and shows an information panel (name, floors, what is inside).
* **Building labels:** while the tour is walking, the building in front of the camera is named on
  screen with a one-line description.
* **Compass and clock:** the current heading and time of day are shown in the top-right corner.
