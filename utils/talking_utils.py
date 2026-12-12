import cv2
import mediapipe as mp
import config

mp_face_mesh = mp.solutions.face_mesh

mesh = mp_face_mesh.FaceMesh(
    max_num_faces=4,
    refine_landmarks=True
)


def detect_talking(frame, box=None, face_landmarks=None):
    h, w = frame.shape[:2]

    if face_landmarks is not None:
        face = face_landmarks
    else:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mesh.process(rgb)

        if not results.multi_face_landmarks:
            return False

        face = None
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
                        face = face_lms

            if face is None:
                return False
        else:
            face = results.multi_face_landmarks[0]

    upper = face.landmark[13]
    lower = face.landmark[14]

    upper_y = int(upper.y * h)
    lower_y = int(lower.y * h)

    mouth_open = abs(lower_y - upper_y)
    threshold = getattr(config, "MOUTH_OPEN_THRESHOLD", 5)

    if mouth_open >= threshold:
        return True

    return False
