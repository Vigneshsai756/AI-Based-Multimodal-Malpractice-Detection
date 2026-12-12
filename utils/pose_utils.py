import cv2
import numpy as np
import mediapipe as mp
import config

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=4,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


def get_head_pose(face_landmarks, shape):
    """
    Computes 3D head pose angles (pitch, yaw, roll) using solvePnP from MediaPipe face landmarks.
    """
    if face_landmarks is None:
        return None

    h, w = shape[:2]
    image_points = np.array([
        (face_landmarks.landmark[1].x * w, face_landmarks.landmark[1].y * h),      # Nose tip
        (face_landmarks.landmark[199].x * w, face_landmarks.landmark[199].y * h),  # Chin
        (face_landmarks.landmark[33].x * w, face_landmarks.landmark[33].y * h),    # Left eye corner
        (face_landmarks.landmark[263].x * w, face_landmarks.landmark[263].y * h),  # Right eye corner
        (face_landmarks.landmark[61].x * w, face_landmarks.landmark[61].y * h),    # Left mouth corner
        (face_landmarks.landmark[291].x * w, face_landmarks.landmark[291].y * h)   # Right mouth corner
    ], dtype="double")

    model_points = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (-43.3, 32.7, -26.0),
        (43.3, 32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1)
    ])

    focal_length = w
    camera_matrix = np.array([
        [focal_length, 0, w / 2],
        [0, focal_length, h / 2],
        [0, 0, 1]
    ], dtype="double")

    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, _ = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs
    )

    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)
    pitch = angles[0]
    yaw = angles[1]
    roll = angles[2]
    return pitch, yaw, roll


def get_head_direction(frame=None, box=None, face_landmarks=None, *args, **kwargs):
    """
    Determines head direction ("LEFT", "RIGHT", "UP", "DOWN", "CENTER", or "NO FACE").
    Supports two calling conventions:
    1. get_head_direction(pitch, yaw)
    2. get_head_direction(frame, box=None, face_landmarks=None)
    """
    # Calling convention 1: pitch and yaw passed directly (positionally or as keywords)
    pitch = kwargs.get("pitch", None)
    yaw = kwargs.get("yaw", None)
    if isinstance(frame, (int, float)) and (isinstance(box, (int, float)) or (len(args) > 0 and isinstance(args[0], (int, float)))):
        pitch = float(frame)
        yaw = float(box) if isinstance(box, (int, float)) else float(args[0])

    yaw_thresh = getattr(config, "HEAD_YAW_THRESHOLD", 20.0)

    if pitch is not None and yaw is not None:
        if yaw > yaw_thresh:
            return "LEFT"
        elif yaw < -yaw_thresh:
            return "RIGHT"
        elif pitch > 15:
            return "UP"
        elif pitch < -165:
            return "DOWN"
        else:
            return "CENTER"

    if frame is None:
        return "NO FACE"

    # Calling convention 2: image frame passed
    h, w = frame.shape[:2]

    if face_landmarks is None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return "NO FACE"


        face_lms_selected = None
        if box is not None:
            x1, y1, x2, y2 = box
            box_cx = (x1 + x2) / 2.0
            box_cy = (y1 + y2) / 2.0
            best_dist = float('inf')

            for face_lms in results.multi_face_landmarks:
                lms = face_lms.landmark
                fcx = sum(lm.x for lm in lms) / len(lms) * w + x1
                fcy = sum(lm.y for lm in lms) / len(lms) * h + y1
                if x1 <= fcx <= x2 and y1 <= fcy <= y2:
                    dist = (fcx - box_cx) ** 2 + (fcy - box_cy) ** 2
                    if dist < best_dist:
                        best_dist = dist
                        face_lms_selected = face_lms

            if face_lms_selected is None:
                return "NO FACE"
        else:
            face_lms_selected = results.multi_face_landmarks[0]
        face_landmarks = face_lms_selected

    pose = get_head_pose(face_landmarks, (h, w))
    if pose is None:
        return "CENTER"

    pitch, yaw, _ = pose
    if yaw > yaw_thresh:
        return "LEFT"
    elif yaw < -yaw_thresh:
        return "RIGHT"
    elif pitch > 15:
        return "UP"
    elif pitch < -165:
        return "DOWN"
    else:
        return "CENTER"