import cv2
import mediapipe as mp
import math

# -----------------------------
# Initialize Face Detection
# -----------------------------
mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

# -----------------------------
# Initialize Hands
# -----------------------------
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_results = face_detection.process(rgb)
    hand_results = hands.process(rgb)

    face_center = None

    # -----------------------------
    # FACE DETECTION
    # -----------------------------
    if face_results.detections:

        for detection in face_results.detections:

            mp_draw.draw_detection(frame, detection)

            bbox = detection.location_data.relative_bounding_box

            h, w, _ = frame.shape

            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)

            cx = x + width // 2
            cy = y + height // 2

            face_center = (cx, cy)

            cv2.circle(frame, face_center, 6, (255,0,0), -1)

    # -----------------------------
    # HAND DETECTION
    # -----------------------------
    if hand_results.multi_hand_landmarks:

        for hand_landmarks, handedness in zip(
                hand_results.multi_hand_landmarks,
                hand_results.multi_handedness):

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            label = handedness.classification[0].label

            wrist = hand_landmarks.landmark[0]

            h, w, _ = frame.shape

            hx = int(wrist.x * w)
            hy = int(wrist.y * h)

            cv2.putText(
                frame,
                label,
                (hx, hy-20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,255),
                2
            )

            cv2.circle(frame, (hx,hy), 8, (0,0,255), -1)

            # -----------------------------
            # FACE COVER CHECK
            # -----------------------------
            if face_center is not None:

                distance = math.sqrt(
                    (hx-face_center[0])**2 +
                    (hy-face_center[1])**2
                )

                cv2.line(
                    frame,
                    (hx,hy),
                    face_center,
                    (255,255,0),
                    2
                )

                if distance < 120:

                    cv2.putText(
                        frame,
                        "FACE COVERED",
                        (20,40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,0,255),
                        3
                    )

    cv2.imshow("Hand Cover Face Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()