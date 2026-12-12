import os
from pathlib import Path

# =====================================================================
# GLOBAL CONFIGURATION & SYSTEM PARAMETERS
# =====================================================================

# 1. Project Directory Paths (Absolute paths ensure 100% path consistency across modules & dashboard)
BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "database"
EVIDENCE_DIR = BASE_DIR / "evidence"
OUTPUTS_DIR = BASE_DIR / "outputs"
VIDEOS_DIR = BASE_DIR / "videos"
CSV_FILE = DATABASE_DIR / "violations.csv"
DB_FILE = DATABASE_DIR / "malpractice.db"

# Ensure storage and output directories exist
DATABASE_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# 2. Master Diagnostic Flag
# Controls: track_id logging, YOLO confidence scores, FPS/stage-timing prints, resolution prints
DEBUG = True

# 3. Camera Capture Settings
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_BUFFER_SIZE = 1

# 4. YOLO Detection & Tracking Settings
YOLO_MODEL_PATH = str(BASE_DIR / "yolov8n.pt")
PERSON_CLASS = 0
PHONE_CLASSES = [67, 65]  # 67: cell phone, 65: remote (common misclassification for sleek phones)
PERSON_CONF_THRESHOLD = 0.40
PHONE_CONF_THRESHOLD = 0.25

# 5. Rule Engine Persistence & Thresholds
persistence_seconds = 3  # Persistence window in seconds before confirming any violation
PERSISTENCE_SECONDS = persistence_seconds
CONFIRM_TIME = persistence_seconds  # Backward-compatibility alias

# Malpractice Risk Classification Thresholds
RISK_HIGH_THRESHOLD = 15    # Malpractice score >= 15 -> HIGH Risk
RISK_MEDIUM_THRESHOLD = 8   # Malpractice score >= 8 -> MEDIUM Risk
                            # Malpractice score < 8  -> LOW Risk

# Point Weights per Violation Type
POINT_PHONE_IN_HAND = 12
POINT_PHONE_DETECTED = 8
POINT_MULTIPLE_PEOPLE = 10
POINT_COLLABORATION = 10
POINT_POSSIBLE_PHONE_CALL = 8
POINT_FACE_COVERED = 5
POINT_FACE_NOT_VISIBLE = 5
POINT_TALKING = 3
POINT_EYES_AWAY_FROM_BOOK = 3
POINT_LOOKING_AWAY = 2
POINT_HEAD_TURNED = 2

# Extra Violation Durations & Thresholds (seconds & pixels)
FACE_NOT_VISIBLE_SECONDS = 3
MOUTH_OPEN_THRESHOLD = 5       # Minimum inner lip distance (px) to detect talking
HEAD_YAW_THRESHOLD = 20.0      # Minimum yaw angle (deg) to confirm head turn away from desk
TIMER_GRACE_PERIOD = 0.8       # Maximum detector flicker tolerance (s) before timer reset

# 6. Evidence Throttling & Quality
EVIDENCE_SAVE_INTERVAL = 10  # Minimum seconds between saving duplicate violation evidence
EVIDENCE_JPEG_QUALITY = 95


