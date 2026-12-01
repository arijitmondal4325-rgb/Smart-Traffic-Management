"""Central configuration for the Smart Adaptive Traffic Management System.

Every module reads its parameters from here so that the whole project stays
consistent (vision pipeline, RL agent, safety layer, dashboard).

Paths are resolved relative to this file, so the project works from any
working directory as long as you run Python inside the project root.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project directories
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"          # videos uploaded through the dashboard
DEFAULT_VIDEOS_DIR = DATA_DIR / "videos"    # drop the 4 videos here if you do not upload them
MODELS_DIR = BASE_DIR / "models"

# ---------------------------------------------------------------------------
# Directions
# ---------------------------------------------------------------------------

DIRECTIONS = ["North", "South", "East", "West"]

# Axis codes used by the agent / controller. A single traffic light controls
# the whole junction, so two directions always share one green phase.
AXIS_NS = 0    # North + South green
AXIS_EW = 1    # East + West green

# ---------------------------------------------------------------------------
# Video input
# ---------------------------------------------------------------------------

# In recorded-video replay the "analysis clock" advances this many seconds per
# processing tick. The pipeline reads one frame from every available camera per
# tick, so all directions are kept frame-aligned. The real FPS of each video is
# still used for waiting-time accumulation (between-frame movement).
TARGET_FPS = 10.0

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")

# ---------------------------------------------------------------------------
# YOLO vehicle detector
# ---------------------------------------------------------------------------

YOLO_MODEL_PATH = BASE_DIR / "yolo11n.pt"
if not YOLO_MODEL_PATH.exists():
    YOLO_MODEL_PATH = MODELS_DIR / "yolo11n.pt"

YOLO_CONFIDENCE = 0.25
YOLO_IOU = 0.45
YOLO_IMGSZ = 640
YOLO_DEVICE = "cpu"          # change to "0" if you have a CUDA GPU

# COCO classes treated as road vehicles (car, motorcycle, bus, truck)
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# COCO classes that may indicate emergency vehicles (ambulance, fire truck)
# In COCO dataset, these are typically class 7 (truck) but we track them specially
EMERGENCY_VEHICLE_CLASSES = {
    7: "truck",  # truck class - may be ambulance/fire truck
}
# Threshold: if an emergency vehicle is detected, force green signal change
EMERGENCY_VEHICLE_FORCE_GREEN_AFTER = 3  # frames to confirm before overriding

# Passenger Car Unit factors for traffic engineering
PCU_FACTORS = {
    "car": 1.0,
    "motorcycle": 0.5,
    "bus": 2.5,
    "truck": 3.0,
}

# ---------------------------------------------------------------------------
# Waiting-time estimation (vision)
# ---------------------------------------------------------------------------

# A vehicle is "stopped" when its centre moves less than this many pixels
# between two consecutive frames of the same video.
MOVEMENT_THRESHOLD_PX = 6.0

# A vehicle only starts accumulating waiting time after it has been observed
# almost-stationary for this many consecutive frames.
WAITING_THRESHOLD_FRAMES = 4

# A track is considered "lost" (vehicle left the frame) after this many
# consecutive frames without a detection.
LOST_FRAME_TIMEOUT = 90

# ---------------------------------------------------------------------------
# Signal controller timings (seconds)
# ---------------------------------------------------------------------------

MIN_GREEN_DURATION = 15.0     # a phase must stay green at least this long
MAX_GREEN_DURATION = 60.0     # safety forces a switch after this long
YELLOW_DURATION = 3.0         # yellow transition between greens
ALL_RED_DURATION = 0.0        # net has no all-red phase; kept 0 for the network used

# Fixed-time baseline: how long each green stays on before switching.
FIXED_GREEN_DURATION = 42.0

# Starvation prevention: if any direction has waited longer than this,
# the safety layer forces its green phase.
MAX_ALLOWED_DIRECTION_WAIT = 90.0

# ---------------------------------------------------------------------------
# Traffic state representation
# ---------------------------------------------------------------------------

# Per-direction features (order matters - the RL vector depends on it).
STATE_DIR_FEATURES = [
    "vehicle_count",
    "waiting_vehicle_count",
    "total_waiting_time",
    "max_waiting_time",
]

# Normalisation scales used BEFORE the vector is fed to the network, so that the
# waiting-time magnitudes (seconds) are comparable with counts.
STATE_FEATURE_SCALES = {
    "vehicle_count": 1.0,
    "waiting_vehicle_count": 1.0,
    "total_waiting_time": 1.0 / 60.0,
    "max_waiting_time": 1.0 / 60.0,
}

# ---------------------------------------------------------------------------
# DQN hyperparameters
# ---------------------------------------------------------------------------

STATE_SIZE = len(DIRECTIONS) * len(STATE_DIR_FEATURES) + 2  # + active_green, phase_elapsed
ACTION_SIZE = 4

DQN_HIDDEN = [128, 128]

GAMMA = 0.95
LEARNING_RATE = 1e-3
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995          # applied once per replay step
BATCH_SIZE = 64
MEMORY_SIZE = 20000
TARGET_UPDATE_INTERVAL = 200   # hard-target update, every N replay steps

# ---------------------------------------------------------------------------
# Rewards (simulator training)
# ---------------------------------------------------------------------------

REWARD_WAIT = 0.10              # weight on average waiting vehicles
REWARD_QUEUE = 0.30             # weight on average queued vehicles
REWARD_SWITCH = 5.0             # fixed penalty every time a switch happens
REWARD_FAIRNESS = 0.20          # weight on std of per-direction waiting
REWARD_STARVATION = 2.0         # weight on (max_wait - limit) once breached

# ---------------------------------------------------------------------------
# SUMO training / evaluation
# ---------------------------------------------------------------------------

SUMO_BINARY = "sumo"            # headless; use "sumo-gui" in train.py --gui
SUMO_CONFIG = BASE_DIR / "junction.sumocfg"
SUMO_NET_FILE = BASE_DIR / "junction.net.xml"
SUMO_TRAFFIC_LIGHT_ID = "center"

# SUMO tlLogic phase index for each controller phase (see junction.net.xml).
SUMO_PHASE_INDEX = {
    "NS_GREEN": 0,
    "NS_YELLOW": 1,
    "EW_GREEN": 2,
    "EW_YELLOW": 3,
}

TRAFFIC_EDGES = {
    "North": "north_center",
    "South": "south_center",
    "East": "east_center",
    "West": "west_center",
}

INCOMING_EDGES = list(TRAFFIC_EDGES.values())

# Decisions are taken every DECISION_INTERVAL simulation seconds.
DECISION_INTERVAL = 10
MAX_STEPS_PER_EPISODE = 1000

# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------

TRAIN_EPISODES = 30
EVAL_EPISODES = 5
EVAL_SEED = 42

MODEL_SAVE_PATH = MODELS_DIR / "dqn_traffic_model.pth"
EVALUATION_RESULTS_PATH = MODELS_DIR / "evaluation_results.json"
TRAINING_LOG_PATH = DATA_DIR / "training_log.csv"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_video_paths() -> dict:
    """Return {direction: path_or_None} for the four directions.

    ONLY use uploaded videos from data/uploads. No fallback to data/videos
    or project root. A direction without an upload is simply offline.
    """
    paths = {}
    for direction in DIRECTIONS:
        candidate = None
        for ext in VIDEO_EXTENSIONS:
            p = UPLOADS_DIR / f"{direction.lower()}{ext}"
            if p.exists():
                candidate = p
                break
        paths[direction] = candidate
    return paths