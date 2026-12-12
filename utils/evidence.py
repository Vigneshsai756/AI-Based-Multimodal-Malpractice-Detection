import cv2
import os
import time
from datetime import datetime
from pathlib import Path
import config

EVIDENCE_DIR = Path(config.EVIDENCE_DIR)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

# Store the timestamp of the last saved evidence per (student_id, violation) pair
last_saved = {}

# Minimum time interval (in seconds) between saving duplicate evidence images
SAVE_INTERVAL = config.EVIDENCE_SAVE_INTERVAL


def reset_evidence_state():
    """
    Clears last_saved cache between video sessions.
    """
    global last_saved
    last_saved.clear()


def save_evidence(frame, violation, student_id=None, current_time=None, video_time_str=None):
    """
    Saves an annotated frame image to the evidence/ folder when a violation or
    collaboration event is confirmed.

    Parameters:
        frame (np.ndarray): The BGR image frame to be saved (full resolution with annotations).
        violation (str): The name of the violation.
        student_id (str, optional): The ID of the student (e.g., "Student 1", "Student 2").
        current_time (float, optional): Current session time in seconds (video time or time.time()).
        video_time_str (str, optional): Formatted video time string (e.g. "00:21").

    Returns:
        str or None: Saved image filepath if successful, or None if throttled by SAVE_INTERVAL.
    """
    if current_time is None:
        current_time = time.time()

    cache_key = f"{student_id}:{violation}"

    # Prevent saving evidence images too frequently for the same violation
    if cache_key in last_saved:
        if current_time - last_saved[cache_key] < SAVE_INTERVAL:
            return None

    last_saved[cache_key] = current_time

    # Determine time tag for filename
    if video_time_str and ":" in video_time_str:
        parts = video_time_str.split(":")
        time_tag = f"t{parts[0]}m{parts[1]}s"
    else:
        time_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Format filename based on student_id and violation name
    v_clean = violation.lower().replace(" ", "_").replace("/", "_")
    if student_id and "student" in student_id.lower():
        sid_clean = student_id.lower().replace(" ", "")
        img_name = f"{sid_clean}_{v_clean}_{time_tag}.jpg"
    elif student_id and "collaboration" in student_id.lower():
        img_name = f"collaboration_{v_clean}_{time_tag}.jpg"
    else:
        img_name = f"{v_clean}_{time_tag}.jpg"

    file_path = EVIDENCE_DIR / img_name
    rel_path = f"evidence/{img_name}"

    # Write full-resolution frame to disk with configured JPEG quality (default 95)
    quality = getattr(config, "EVIDENCE_JPEG_QUALITY", 95)
    cv2.imwrite(str(file_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    print(f"[Evidence Saved] {rel_path}")

    return rel_path