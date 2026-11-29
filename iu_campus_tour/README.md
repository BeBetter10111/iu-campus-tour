# IU Campus Virtual Tour

A 3D campus tour application built with Python and OpenGL 3.3 core using pygame-ce. Building and road data
is sourced from OpenStreetMap (`assets/data/campus_osm.json`).

Students can walk around the campus freely, or follow an automatic guided tour that stops at key places and
explains what is there. Looking at a building shows its name and what it is used for.


## Installation and Running
```bash
pip install -r requirements.txt
python main.py
```

### Free exploration
| Key | Function |
|---|---|
| W A S D, Shift, mouse | Move, run, and look |
| SPACE | Jump |
| 1 – 5 | Teleport to A1, A2, Canteen, Car Park, Motorbike Park |
| I | Show / hide the full description of the building you are looking at |
| G | Fly mode (E or SPACE up, Q or Ctrl down) |
| R | Return to the spawn point |
| TAB | Release / capture the mouse |
| H | Show / hide the help panel |

### Automatic tour
| Key | Function |
|---|---|
| SPACE | Pause / resume the tour |
| ENTER | Leave the current stop now (otherwise the tour continues after a few seconds) |
| +/- | Change tour speed |

### Everywhere
| Key | Function |
|---|---|
| 1 / 2 | Free exploration / automatic tour (from the menu) |
| T | Pause / resume the day-night cycle |
| B / N / F2 / F3 | Phong↔Blinn / shadows / debug view / info overlay |
| M / ESC | Return to the menu / exit |

The day/night cycle runs automatically.

## What students see
* **Building labels:** the building in front of the crosshair is named on screen with a one-line
  description; press **I** for the full description (floors, what is inside, how it connects to other blocks).
* **Guided tour stops:** the tour halts at each stop for `TOUR_STOP_SECONDS` (8 s), turns towards the
  main building and shows an information panel with the places nearby.


## Testing
```bash
python -m pytest
```
