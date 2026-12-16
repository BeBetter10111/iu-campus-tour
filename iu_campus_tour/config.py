from pathlib import Path

WINDOW_TITLE = "IU Campus Virtual Tour"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
VSYNC = True
MSAA_SAMPLES = 4

GL_MAJOR = 3
GL_MINOR = 3
GL_ERROR_CHECKING = False

CLEAR_COLOR = (0.53, 0.81, 0.92, 1.0)
FPS_CAP = 0
FPS_TITLE_INTERVAL = 0.5

FOV = 60.0
NEAR_PLANE = 0.1
FAR_PLANE = 400.0
EYE_HEIGHT = 1.7
WALK_SPEED = 6.0
RUN_SPEED = 14.0
JUMP_SPEED = 5.0
GRAVITY = 11.0
MOUSE_SENSITIVITY = 0.1

ASSET_DIR = Path(__file__).resolve().parent / "assets"
TEXTURE_DIR = ASSET_DIR / "textures"
MODEL_DIR = ASSET_DIR / "models"
SKYBOX_DIR = ASSET_DIR / "skybox"
DATA_DIR = ASSET_DIR / "data"
FONT_DIR = ASSET_DIR / "fonts"
FONT_REGULAR = FONT_DIR / "DejaVuSans.ttf"
FONT_BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"

FLOOR_HEIGHT = 4.0

SUN_ELEVATION = 35.0
SUN_COLOR = (1.00, 0.95, 0.80)
SUN_INTENSITY = 1.0
AMBIENT_COLOR = (0.25, 0.28, 0.35)
DAY_NIGHT_DURATION = 300.0
DAY_NIGHT_START_PHASE = 0.5
CAMPUS_CLOSE_DAYLIGHT = 0.5
CAMPUS_EVACUATE_SECONDS = 70.0

SHADOW_MAP_SIZE = 4096
SHADOW_RADIUS = 120.0
SHADOW_DISTANCE = 150.0
SHADOW_BIAS = 0.0002
SHADOW_NORMAL_OFFSET = 1.0

DYNAMIC_DRAW_DISTANCE = 180.0
DYNAMIC_SHADOW_DISTANCE = 90.0
# Skip objects whose bounding box is outside the camera view (main pass only).
FRUSTUM_CULLING = True

PLAYER_RADIUS = 0.3
PLAYER_HEAD_GAP = 0.2

# Third-person view (Free mode, V to toggle). Distances in metres behind the shoulder.
TP_DISTANCE = 3.5
TP_MIN_DISTANCE = 1.5
TP_MAX_DISTANCE = 8.0
TP_ZOOM_STEP = 0.5
TP_SHOULDER_OFFSET = 0.55
TP_PIVOT_DROP = 0.15
# How fast the camera slides back out after a wall pushed it in (1/s).
TP_RETURN_RATE = 4.0
# Below this boom length the avatar is hidden so it doesn't fill the screen.
TP_HIDE_DISTANCE = 0.6
AVATAR_TURN_RATE = 540.0

TOUR_SPEED = 15.0
TOUR_LOOK_AHEAD = 6.0
TOUR_LOOK_SMOOTH = 3.0
TOUR_WAYPOINTS = [
    (-125.0, 1.7, 39.5),
    (10.0, 1.7, 39.5),
    (-57.0, 1.7, -39.0),
    (-63.0, 1.7, -39.0),
    (-141.7, 1.7, 20.0),
]
TOUR_STOP_NAMES = [
    "A1 entrance - south road",
    "Southeast corner of Area A",
    "North road - A2 Building",
    "North road - AquaLab",
    "West side - IU Canteen",
]
TOUR_STOP_INFO = [
    {"info": "Start of the tour on the south road, west of the A1 entrance.", "look": "A1 Building"},
    {"info": "South-east corner of Area A; the Administration Building is across the road.",
     "look": "Administration Building"},
    {"info": "North road in front of A2, the northern block of Area A (IU Book Zone).",
     "look": "A2 Building"},
    {"info": "North road of Area A, in front of AquaLab, the biotechnology laboratory.", "look": "AquaLab"},
    {"info": "West side of the campus, in front of the IU Canteen.", "look": "Canteen"},
]
TOUR_STOP_SECONDS = 7.0
TOUR_CLEARANCE = 2.5
TOUR_CORNER_RADIUS = 12.0

SHOW_CROSSHAIR = False
TOAST_SECONDS = 1.8
HELP_AUTOHIDE_SECONDS = 12.0
INFO_REFRESH_SECONDS = 0.25
