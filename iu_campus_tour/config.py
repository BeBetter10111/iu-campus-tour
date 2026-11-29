from pathlib import Path

# Window
WINDOW_TITLE = "IU Campus Virtual Tour"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
VSYNC = True
MSAA_SAMPLES = 4

# OpenGL
GL_MAJOR = 3
GL_MINOR = 3
GL_ERROR_CHECKING = False   # main.py --debug turns it on

# Render
CLEAR_COLOR = (0.53, 0.81, 0.92, 1.0)
FPS_CAP = 0                 # 0 = unlimited (main.py --fps-cap)
FPS_TITLE_INTERVAL = 0.5

# Camera and player movement
FOV = 60.0
NEAR_PLANE = 0.1
FAR_PLANE = 500.0
EYE_HEIGHT = 1.7
WALK_SPEED = 5.0            # m/s
RUN_SPEED = 8.0             # m/s
JUMP_SPEED = 5.5            # m/s upwards at take-off
GRAVITY = 14.0              # m/s^2
MOUSE_SENSITIVITY = 0.1

# Assets
ASSET_DIR = Path(__file__).resolve().parent / "assets"
TEXTURE_DIR = ASSET_DIR / "textures"
MODEL_DIR = ASSET_DIR / "models"
SKYBOX_DIR = ASSET_DIR / "skybox"
DATA_DIR = ASSET_DIR / "data"
FONT_DIR = ASSET_DIR / "fonts"
FONT_REGULAR = FONT_DIR / "DejaVuSans.ttf"
FONT_BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"

# Buildings
FLOOR_HEIGHT = 3.6          # m per storey

# Lighting
SUN_AZIMUTH = 160.0
SUN_ELEVATION = 35.0
SUN_COLOR = (1.0, 0.95, 0.85)
SUN_INTENSITY = 1.0
AMBIENT_COLOR = (0.25, 0.28, 0.35)
DAY_NIGHT_DURATION = 600.0      # seconds for one full day (T pauses the clock)
DAY_NIGHT_START_PHASE = 0.35    # 0 = midnight, 0.5 = noon -> start around 08:24

# Shadow mapping
SHADOW_MAP_SIZE = 2048
SHADOW_RADIUS = 80.0
SHADOW_DISTANCE = 150.0
SHADOW_BIAS = 0.0002
SHADOW_NORMAL_OFFSET = 1.0

# Moving cars / pedestrians farther than this are not drawn
DYNAMIC_DRAW_DISTANCE = 180.0
DYNAMIC_SHADOW_DISTANCE = 90.0  # ~ SHADOW_RADIUS: outside it their shadows are not visible anyway

# Player and collision
PLAYER_RADIUS = 0.3
PLAYER_HEAD_GAP = 0.2

# Guided tour
TOUR_SPEED = 4.5            # m/s
TOUR_LOOK_AHEAD = 6.0       # m ahead on the path the camera looks at
TOUR_LOOK_SMOOTH = 3.0      # how quickly the view turns (1/s)
TOUR_WAYPOINTS = [          # corners of the loop; snapped onto the roads (see scene/osm_campus.py)
    (-125.0, 1.7, 39.5),
    (10.0, 1.7, 39.5),
    (10.0, 1.7, -39.0),
    (-125.0, 1.7, -39.0),
]
TOUR_STOP_NAMES = [
    "A1 entrance - south road",
    "Southeast corner of Area A",
    "North side - laboratory",
    "West side - IU Canteen",
]
TOUR_CLEARANCE = 2.5        # min distance to walls (m)
TOUR_CORNER_RADIUS = 12.0   # corner smoothing window (m)

# UI
SHOW_CROSSHAIR = True
TOAST_SECONDS = 1.8
HELP_AUTOHIDE_SECONDS = 12.0
INFO_REFRESH_SECONDS = 0.25
