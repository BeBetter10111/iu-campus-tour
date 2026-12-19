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
# Fast demo cycle: one full day in DAY_NIGHT_DURATION seconds. With DAY_NIGHT_REAL_CLOCK the sun
# follows the computer's local clock instead (U switches between the two while running).
DAY_NIGHT_DURATION = 300.0
DAY_NIGHT_REAL_CLOCK = False
DAY_NIGHT_START_PHASE = 0.5
CAMPUS_CLOSE_DAYLIGHT = 0.5
CAMPUS_EVACUATE_SECONDS = 70.0

# Cascaded shadow maps: the view is cut into SHADOW_CASCADES depth slices up to SHADOW_MAX_DISTANCE,
# each with its own SHADOW_MAP_SIZE² map, so near shadows get small texels and far ones still exist.
SHADOW_MAP_SIZE = 2048
SHADOW_CASCADES = 4
SHADOW_MAX_DISTANCE = 250.0
# 1 = logarithmic splits (sharpest near), 0 = even splits.
SHADOW_SPLIT_BLEND = 0.75
# Extra depth toward the sun so tall casters outside a slice still shadow it (30 m roof at 16° sun ≈ 110 m).
SHADOW_CASTER_MARGIN = 120.0
# Acne fixes, both in texels of the cascade being sampled.
SHADOW_BIAS_TEXELS = 1.5
SHADOW_NORMAL_OFFSET = 1.0
# Fraction of each slice cross-faded into the next cascade.
SHADOW_CASCADE_BLEND = 0.1
# Cascades from this index on (beyond ~35 m) redraw at most every SHADOW_FAR_CASCADE_INTERVAL frames.
# 3 keeps the frame cost close to the old single map; 1 redraws every cascade every frame.
SHADOW_FAR_CASCADE_START = 2
SHADOW_FAR_CASCADE_INTERVAL = 3

# Normal maps (J toggles): scales the tilt of every normal map at draw time.
NORMAL_MAP_STRENGTH = 1.0
# Window glass reflecting the sky (K toggles). GLASS_REFLECT: share of sky seen head-on;
# GLASS_F0: Fresnel reflectance at normal incidence; GLASS_SHININESS: sharpness of the sun glint.
GLASS_REFLECT = 0.35
GLASS_F0 = 0.08
GLASS_SHININESS = 256.0

DYNAMIC_DRAW_DISTANCE = 180.0
DYNAMIC_SHADOW_DISTANCE = 90.0
# Pedestrians within this range (the nearest PED_ANIM_MAX of them) get jointed, walking bodies.
PED_ANIM_DISTANCE = 45.0
PED_ANIM_MAX = 24

# Weather (Y cycles Clear, Rain, Thunderstorm, Fog, Snow, Auto). In auto mode a new kind is drawn
# by WEATHER_WEIGHTS every WEATHER_AUTO_MIN..MAX seconds and blends in over the transition time.
WEATHER_START = "clear"
WEATHER_AUTO = True
WEATHER_TRANSITION_SECONDS = 8.0
WEATHER_AUTO_MIN_SECONDS = 120.0
WEATHER_AUTO_MAX_SECONDS = 240.0
WEATHER_WEIGHTS = {"clear": 4.0, "rain": 3.0, "storm": 1.5, "fog": 1.5, "snow": 1.0}
WEATHER_SEED = 7
# Skip objects whose bounding box is outside the camera view (main pass only).
FRUSTUM_CULLING = True
# Static meshes with the same look are merged per grid cell of this size (m) and drawn with one call.
STATIC_CHUNK_SIZE = 64.0

PLAYER_RADIUS = 0.3
PLAYER_HEAD_GAP = 0.2
# Tallest ledge the player walks onto without jumping; anything higher blocks.
STEP_HEIGHT = 0.35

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

# Driving a car (Free mode, F to get in/out). Speeds in m/s, rates per second, angles in radians.
CAR_MAX_SPEED = 14.0
CAR_REVERSE_SPEED = 4.0
# Peak drive in first gear (and in reverse); higher gears pull less, see CAR_GEAR_PULL.
CAR_ACCEL = 6.0
CAR_BRAKE = 9.0
CAR_HANDBRAKE = 14.0
CAR_DRAG = 0.2
CAR_WHEELBASE = 2.6
CAR_MAX_STEER = 0.6
# Steering lock left at top speed, as a fraction of CAR_MAX_STEER.
CAR_STEER_AT_SPEED = 0.35
CAR_STEER_RATE = 2.5
# Automatic gearbox. Short campus gearing, so all five gears fit under CAR_MAX_SPEED.
CAR_GEAR_RATIOS = (3.4, 2.1, 1.45, 1.1, 0.87)
CAR_FINAL_DRIVE = 12.5
CAR_WHEEL_RADIUS = 0.31
CAR_IDLE_RPM = 900.0
CAR_PEAK_TORQUE_RPM = 3200.0
CAR_REDLINE_RPM = 6500.0
CAR_SHIFT_UP_RPM = 5000.0
CAR_SHIFT_DOWN_RPM = 2200.0
# Seconds without drive while the gearbox changes gear.
CAR_SHIFT_TIME = 0.25
# How much drive falls in the higher gears: drive ~ (ratio / first ratio) ** this.
CAR_GEAR_PULL = 0.5
# Suspension: body pitch and roll on a damped spring (stiffness 1/s², damping 1/s).
CAR_PITCH_STIFFNESS = 60.0
CAR_ROLL_STIFFNESS = 45.0
CAR_SUSPENSION_DAMPING = 9.0
# Degrees of lean per g of braking/acceleration and of cornering, and the most it ever leans.
CAR_PITCH_PER_G = 3.0
CAR_ROLL_PER_G = 4.0
CAR_MAX_LEAN = 5.0
# Tyre grip: sideways acceleration (m/s²) before the car pushes wide.
CAR_GRIP = 7.5
# Share of grip left with the handbrake on, so the rear steps out.
CAR_HANDBRAKE_GRIP = 0.5
# Biggest slide angle (radians), and how fast a slide straightens out (1/s).
CAR_MAX_SLIP = 0.8
CAR_SLIP_RECOVERY = 2.0
# Damage: hits slower than CAR_DAMAGE_SPEED (m/s) do nothing; faster ones take CAR_DAMAGE_PER_MS
# of health per m/s over it. A wrecked car keeps CAR_DAMAGED_TOP_SPEED of its top speed and pulls
# CAR_DAMAGED_PULL radians to one side.
CAR_DAMAGE_SPEED = 3.0
CAR_DAMAGE_PER_MS = 0.04
CAR_DAMAGED_TOP_SPEED = 0.55
CAR_DAMAGED_PULL = 0.06
# Share of the speed kept (backwards) after hitting something.
CAR_BUMP = 0.2
# How close (metres from the car's outline) the player must be to get in.
CAR_ENTER_REACH = 2.5
# Driver's eye relative to the car centre: forward, height, to the left.
CAR_SEAT = (-0.1, 1.25, 0.4)
CAR_CHASE_DISTANCE = 7.0
CAR_CHASE_MIN_DISTANCE = 4.0
CAR_CHASE_MAX_DISTANCE = 14.0
# Chase pivot above the driver's eye.
CAR_CHASE_HEIGHT = 0.9
# How fast the look-around eases back to straight ahead once the mouse stops (1/s).
CAR_LOOK_RETURN = 1.5

TOUR_SPEED = 15.0
TOUR_LOOK_AHEAD = 6.0
TOUR_LOOK_SMOOTH = 3.0
# The tour's stops: where, what they are called, what the panel says, which place to face.
TOUR_FILE = DATA_DIR / "tour.json"
TOUR_STOP_SECONDS = 7.0
TOUR_CLEARANCE = 2.5
TOUR_CORNER_RADIUS = 12.0

# Sound (O toggles). Every sound is synthesized at start-up; volumes are 0..1.
AUDIO_ENABLED = True
AUDIO_VOLUME = 0.8
AMBIENCE_VOLUME = 0.6
SFX_VOLUME = 0.7
UI_VOLUME = 0.5
# 3D sound (Settings toggle): buildings block and echo sound. Off: plain pan and distance only.
SOUND_3D = True
# Only colliders at least this tall (m) block or reflect sound; fences, kerbs and benches don't.
SOUND_WALL_HEIGHT = 2.5
SPEED_OF_SOUND = 343.0
# A sound behind a building keeps this share of its volume and plays its low-passed copy (cutoff Hz).
SOUND_OCCLUDED_GAIN = 0.35
SOUND_MUFFLE_HZ = 700.0
# Volume of a sound straight behind the listener; it fades in from the sides.
SOUND_BEHIND_GAIN = 0.8
# Echoes off the nearest walls: rays cast around the listener, how far they reach (m), the first
# echo's volume at 10 m (falling as 10/d), how many walls echo, and the shortest delay (s) heard apart.
ECHO_RAYS = 12
ECHO_MAX_DISTANCE = 60.0
ECHO_GAIN = 0.3
ECHO_MAX_TAPS = 3
ECHO_MIN_DELAY = 0.05
# Room tail: length (s) of the reverb copy, and its volume in a fully enclosed spot.
REVERB_SECONDS = 1.2
REVERB_MAX_WET = 0.45
# Seconds between re-measuring the walls around the listener.
ACOUSTICS_UPDATE = 0.25
# Metres per footstep: at WALK_SPEED / RUN_SPEED this gives about 3 and 4.5 steps a second.
STEP_LENGTH_WALK = 2.0
STEP_LENGTH_RUN = 3.2
# Pedestrian footsteps: heard within PED_HEAR_DISTANCE m, only the PED_STEP_MAX nearest walkers.
PED_HEAR_DISTANCE = 15.0
PED_STEP_MAX = 6
PED_STEP_VOLUME = 0.9
# Metres per pedestrian step (about 2 steps a second at their walking speed).
PED_STEP_LENGTH = 0.7

SHOW_CROSSHAIR = False
TOAST_SECONDS = 1.8
HELP_AUTOHIDE_SECONDS = 12.0
INFO_REFRESH_SECONDS = 0.25
