import cv2
from ultralytics import YOLO
import mediapipe as mp
import os

# ----------------------------
# Load YOLO Model
# ----------------------------

model = YOLO("yolov8n.pt")

PHONE_CLASSES = [67, 65]

# ----------------------------
# Initialize MediaPipe Hands
# ----------------------------

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.35,
    min_tracking_confidence=0.35
)

mp_draw = mp.solutions.drawing_utils

# ----------------------------
# Evidence Folder
# ----------------------------

os.makedirs("evidence", exist_ok=True)

cap = cv2.VideoCapture(0)

saved = False

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ----------------------------
    # YOLO Detection (conf >= 0.25)
    # ----------------------------

    yolo_results = model(frame, verbose=False)

    # ----------------------------
    # Hand Detection
    # ----------------------------

    hand_results = hands.process(rgb)

    phone_detected = False
    phone_in_hand = False

    phone_boxes = []

    # ----------------------------
    # Detect Phones
    # ----------------------------

    if yolo_results and len(yolo_results) > 0:

        for box in yolo_results[0].boxes:

            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if cls in PHONE_CLASSES and conf >= 0.25:

                phone_detected = True

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                phone_boxes.append((x1, y1, x2, y2))

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Phone {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    # ----------------------------
    # Detect Hands & Hand-Phone
    # ----------------------------

    if hand_results.multi_hand_landmarks:

        h, w, _ = frame.shape

        for hand_landmarks in hand_results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            lm_pts = []
            for lm in hand_landmarks.landmark:
                px = int(lm.x * w)
                py = int(lm.y * h)
                lm_pts.append((px, py))
                cv2.circle(frame, (px, py), 3, (255, 0, 255), -1)

            # Hand Bounding Box
            xs = [p[0] for p in lm_pts]
            ys = [p[1] for p in lm_pts]
            hx1, hy1, hx2, hy2 = min(xs), min(ys), max(xs), max(ys)

            # Check 1: 40px Margin Buffer
            margin = 40
            for (px, py) in lm_pts:
                for (x1, y1, x2, y2) in phone_boxes:
                    if (x1 - margin) <= px <= (x2 + margin) and (y1 - margin) <= py <= (y2 + margin):
                        phone_in_hand = True
                        break

            # Check 2: Hand-Phone Box Overlap
            for (x1, y1, x2, y2) in phone_boxes:
                overlap_x1 = max(hx1, x1)
                overlap_y1 = max(hy1, y1)
                overlap_x2 = min(hx2, x2)
                overlap_y2 = min(hy2, y2)

                if overlap_x2 > overlap_x1 and overlap_y2 > overlap_y1:
                    phone_in_hand = True
                    break

            # Fallback rule: Phone detected + Hand detected
            if phone_detected:
                phone_in_hand = True

    # ----------------------------
    # Display Results
    # ----------------------------

    if phone_detected:

        cv2.putText(
            frame,
            "PHONE DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

    if phone_in_hand:

        cv2.putText(
            frame,
            "PHONE IN HAND",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        if not saved:

            cv2.imwrite(
                "evidence/phone_in_hand.jpg",
                frame
            )

            saved = True

    else:
        saved = False

    cv2.imshow("Phone In Hand Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()