import time
import cv2
import mediapipe as mp
import config
from utils.phone_utils import detect_person_phone
from utils.eye_utils import get_eye_direction
from utils.pose_utils import get_head_direction
from utils.talking_utils import detect_talking
from utils.hand_utils import detect_phone_in_hand, detect_hand_near_ear

# Initialize single shared instances for cropped student analysis
mp_face_mesh = mp.solutions.face_mesh
shared_face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_hands = mp.solutions.hands
shared_hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.35,
    min_tracking_confidence=0.35
)


def process_multi_student(frame, return_timings=False):
    """
    Detects multiple students in the input video frame with zero-lag YOLO tracking,
    assigns persistent track IDs, crops each student's region of interest,
    and runs a single optimized MediaPipe FaceMesh & Hands inference pass per student.

    Parameters:
        frame (np.ndarray): BGR image frame from video feed / camera.
        return_timings (bool): Whether to return per-stage execution times.

    Returns:
        tuple:
            - annotated_frame (np.ndarray): Frame returned from YOLO detection with tracked bounding boxes.
            - students_data (list of dict): List containing state and detection details for each student.
            - phone_boxes (list of tuple): Bounding box coordinates for all detected mobile phones.
            - timing_info (dict, optional if return_timings=True): Stage timing dictionary {'yolo': t_yolo, 'mediapipe': t_mp}.
    """
    # 1. Measure YOLO Person and Phone detection stage
    t_yolo_start = time.time()
    annotated_frame, _, _, phone_boxes, person_tracks = detect_person_phone(frame)
    t_yolo = time.time() - t_yolo_start

    # Diagnostic console telemetry: Active track_ids guarded by master DEBUG flag
    active_track_ids = [track_id for (track_id, _, _) in person_tracks]
    if config.DEBUG:
        print(f"[Tracking] Active track_ids: {active_track_ids}")

    # 2. Measure MediaPipe analysis stage (run single-pass FaceMesh & Hands per student crop)
    t_mp_start = time.time()
    frame_h, frame_w, _ = frame.shape
    students_data = []

    for track_id, (x1, y1, x2, y2), conf in person_tracks:
        student_id = f"Student {track_id}"

        # Ensure bounding box coordinates remain within valid image bounds
        x1_crop = max(0, x1)
        y1_crop = max(0, y1)
        x2_crop = min(frame_w, x2)
        y2_crop = min(frame_h, y2)

        # Crop student image segment
        if x2_crop > x1_crop and y2_crop > y1_crop:
            student_crop = frame[y1_crop:y2_crop, x1_crop:x2_crop].copy()
        else:
            student_crop = frame.copy()

        # Check if any phone is detected near/inside this student's bounding box
        student_phone_detected = False
        relative_phone_boxes = []

        for (px1, py1, px2, py2) in phone_boxes:
            # Check overlap between phone box and student box (with slight margin)
            margin = 30
            if not (px2 < x1_crop - margin or px1 > x2_crop + margin or py2 < y1_crop - margin or py1 > y2_crop + margin):
                student_phone_detected = True

            # Convert phone boxes to crop-relative coordinates for hand-in-phone detection
            rx1 = max(0, px1 - x1_crop)
            ry1 = max(0, py1 - y1_crop)
            rx2 = min(x2_crop - x1_crop, px2 - x1_crop)
            ry2 = min(y2_crop - y1_crop, py2 - y1_crop)
            if rx2 > rx1 and ry2 > ry1:
                relative_phone_boxes.append((rx1, ry1, rx2, ry2))

        # Single-pass MediaPipe execution on student crop (converts RGB once)
        rgb_crop = cv2.cvtColor(student_crop, cv2.COLOR_BGR2RGB)

        # Pass 1: Shared FaceMesh (extracts landmarks once for eyes, head pose, and mouth)
        fm_results = shared_face_mesh.process(rgb_crop)
        face_lms = fm_results.multi_face_landmarks[0] if (fm_results and fm_results.multi_face_landmarks) else None

        # Pass 2: Shared Hands (extracts landmarks once for phone in hand and ear proximity)
        h_results = shared_hands.process(rgb_crop)
        hand_lms = h_results.multi_hand_landmarks if (h_results and h_results.multi_hand_landmarks) else None

        # Calculate behavioral metrics using pre-extracted landmarks (zero extra model inference)
        box_coords = (x1_crop, y1_crop, x2_crop, y2_crop)

        eye_direction = get_eye_direction(student_crop, box=box_coords, face_landmarks=face_lms)
        head_pose = get_head_direction(student_crop, box=box_coords, face_landmarks=face_lms)
        talking = detect_talking(student_crop, box=box_coords, face_landmarks=face_lms)
        phone_in_hand = detect_phone_in_hand(student_crop, relative_phone_boxes, student_phone_detected, box=box_coords, hand_landmarks_list=hand_lms)
        hand_near_ear = detect_hand_near_ear(student_crop, box=box_coords, hand_landmarks_list=hand_lms, face_landmarks=face_lms)

        # Gaze / head pose away from desk / book area check
        eyes_away_from_book = (eye_direction in ["LEFT", "RIGHT", "UP"] or head_pose in ["LEFT", "RIGHT", "UP"])

        # Face covered check: face mesh returns NO FACE when covered
        face_covered = (eye_direction == "NO FACE" and head_pose == "NO FACE")

        student_info = {
            "track_id": track_id,
            "student_id": student_id,
            "box": (x1_crop, y1_crop, x2_crop, y2_crop),
            "center": ((x1_crop + x2_crop) // 2, (y1_crop + y2_crop) // 2),
            "crop": student_crop,
            "eye_direction": eye_direction,
            "head_pose": head_pose,
            "talking": talking,
            "phone_detected": student_phone_detected,
            "phone_in_hand": phone_in_hand,
            "hand_near_ear": hand_near_ear,
            "eyes_away_from_book": eyes_away_from_book,
            "face_covered": face_covered
        }

        students_data.append(student_info)

    t_mp = time.time() - t_mp_start
    timing_info = {"yolo": t_yolo, "mediapipe": t_mp}

    if return_timings:
        return annotated_frame, students_data, phone_boxes, timing_info
    return annotated_frame, students_data, phone_boxes


