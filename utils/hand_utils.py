import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=4,
    min_detection_confidence=0.35,
    min_tracking_confidence=0.35
)

mp_draw = mp.solutions.drawing_utils

mp_face_mesh_ear = mp.solutions.face_mesh
face_mesh_ear = mp_face_mesh_ear.FaceMesh(
    max_num_faces=2,
    refine_landmarks=True,
    min_detection_confidence=0.35
)


def detect_phone_in_hand(frame, phone_boxes, student_phone_detected=False, box=None, hand_landmarks_list=None):
    """
    Detects if a mobile phone is in a student's hand using MediaPipe hands.
    Accepts pre-extracted hand_landmarks_list to eliminate redundant neural net passes.
    """
    if hand_landmarks_list is None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        lms_list = results.multi_hand_landmarks if results.multi_hand_landmarks else []
    else:
        lms_list = hand_landmarks_list

    phone_in_hand = False

    if lms_list:
        h, w, _ = frame.shape

        for hand_landmarks in lms_list:
            # Extract pixel coordinates for all 21 hand landmarks
            lm_pts = []
            for lm in hand_landmarks.landmark:
                px = int(lm.x * w)
                py = int(lm.y * h)
                lm_pts.append((px, py))

            # Bbox containment check if box is provided
            if box is not None:
                bx1, by1, bx2, by2 = box
                hcx = sum(p[0] for p in lm_pts) / len(lm_pts) + bx1
                hcy = sum(p[1] for p in lm_pts) / len(lm_pts) + by1
                if not (bx1 <= hcx <= bx2 and by1 <= hcy <= by2):
                    continue

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )
            for (px, py) in lm_pts:
                cv2.circle(frame, (px, py), 3, (255, 0, 255), -1)

            # Hand Bounding Box
            xs = [p[0] for p in lm_pts]
            ys = [p[1] for p in lm_pts]
            hx1, hy1, hx2, hy2 = min(xs), min(ys), max(xs), max(ys)

            # 1. Check landmark points against phone boxes with 40px margin buffer
            margin = 40
            for (px, py) in lm_pts:
                for (x1, y1, x2, y2) in phone_boxes:
                    if (x1 - margin) <= px <= (x2 + margin) and (y1 - margin) <= py <= (y2 + margin):
                        phone_in_hand = True
                        break

            # 2. Check Bounding Box Overlap between Hand & Phone
            for (x1, y1, x2, y2) in phone_boxes:
                overlap_x1 = max(hx1, x1)
                overlap_y1 = max(hy1, y1)
                overlap_x2 = min(hx2, x2)
                overlap_y2 = min(hy2, y2)

                if overlap_x2 > overlap_x1 and overlap_y2 > overlap_y1:
                    phone_in_hand = True
                    break

            # 3. Fallback: If phone is detected in student region and hand is active
            if student_phone_detected:
                phone_in_hand = True

    return phone_in_hand


def detect_hand_near_ear(frame, box=None, hand_landmarks_list=None, face_landmarks=None):
    """
    Checks if a hand landmark is positioned near the ear / side of the head using MediaPipe Hand & Face Mesh.
    Accepts pre-extracted landmarks for zero-latency inference.
    """
    if hand_landmarks_list is None or face_landmarks is None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h_res = hands.process(rgb)
        f_res = face_mesh_ear.process(rgb)
        if not h_res.multi_hand_landmarks or not f_res.multi_face_landmarks:
            return False
        h_lms = h_res.multi_hand_landmarks
        f_lms_selected = f_res.multi_face_landmarks[0].landmark
    else:
        if not hand_landmarks_list:
            return False
        h_lms = hand_landmarks_list
        f_lms_selected = face_landmarks.landmark

    h, w, _ = frame.shape

    ear_left = (int(f_lms_selected[234].x * w), int(f_lms_selected[234].y * h))
    ear_right = (int(f_lms_selected[454].x * w), int(f_lms_selected[454].y * h))
    head_h = max(20, abs(int((f_lms_selected[152].y - f_lms_selected[10].y) * h)))

    for hand_landmarks in h_lms:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]
        hcx = sum(p[0] for p in pts) / len(pts)
        hcy = sum(p[1] for p in pts) / len(pts)

        if box is not None:
            bx1, by1, bx2, by2 = box
            ghcx = hcx + bx1
            ghcy = hcy + by1
            if not (bx1 <= ghcx <= bx2 and by1 <= ghcy <= by2):
                continue

        for px, py in [pts[0], pts[8], (hcx, hcy)]:
            dist_l = ((px - ear_left[0]) ** 2 + (py - ear_left[1]) ** 2) ** 0.5
            dist_r = ((px - ear_right[0]) ** 2 + (py - ear_right[1]) ** 2) ** 0.5

            if min(dist_l, dist_r) / float(head_h) < 0.9:
                return True

    return False

