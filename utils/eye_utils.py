import cv2
import mediapipe as mp

# Initialize Face Mesh once
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=4,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


def get_eye_direction(frame, box=None, face_landmarks=None):
    h, w, _ = frame.shape

    if face_landmarks is not None:
        selected_face = face_landmarks
    else:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return "NO FACE"

        # Match face landmarks to person box via bbox containment check
        selected_face = None
        if box is not None:
            x1, y1, x2, y2 = box
            box_cx = (x1 + x2) / 2.0
            box_cy = (y1 + y2) / 2.0
            best_dist = float('inf')

            for face_lms in results.multi_face_landmarks:
                lms = face_lms.landmark
                # Calculate face centroid in global coordinates
                fcx = sum(lm.x for lm in lms) / len(lms) * w + x1
                fcy = sum(lm.y for lm in lms) / len(lms) * h + y1
                if x1 <= fcx <= x2 and y1 <= fcy <= y2:
                    dist = (fcx - box_cx) ** 2 + (fcy - box_cy) ** 2
                    if dist < best_dist:
                        best_dist = dist
                        selected_face = face_lms

            if selected_face is None:
                return "NO FACE"
        else:
            selected_face = results.multi_face_landmarks[0]

    left_corner = selected_face.landmark[33]
    right_corner = selected_face.landmark[133]
    iris = selected_face.landmark[468]

    lx = int(left_corner.x * w)
    rx = int(right_corner.x * w)
    ix = int(iris.x * w)

    eye_width = rx - lx

    if eye_width <= 0:
        return "CENTER"

    ratio = (ix - lx) / eye_width

    if ratio < 0.35:
        return "LEFT"
    elif ratio > 0.65:
        return "RIGHT"
    else:
        return "CENTER"