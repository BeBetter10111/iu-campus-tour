# IU Campus Virtual Tour

A 3D campus tour application built with Python and OpenGL 3.3 core using pygame-ce. Building and road data
is sourced from OpenStreetMap (`assets/data/campus_osm.json`).

## Installation and Running
```bash
pip install -r requirements.txt
python main.py
```

## Controls
| Key | Function |
|---|---|
| 1 / 2 | Free exploration / automatic tour (from the menu) |
| WASD, Shift, mouse | Move, run, and look (TAB releases the mouse) |
| SPACE | Jump in free exploration / pause the automatic tour |
| +/- | Change tour speed |
| F11 | Toggle fullscreen |
| B / N / F2 | Phong↔Blinn / shadows / debug |
| M / ESC | Return to the menu / exit |

The day/night cycle runs automatically.

## Testing
```bash
python -m pytest
```

