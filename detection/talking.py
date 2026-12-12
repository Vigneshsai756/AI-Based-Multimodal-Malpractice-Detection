import cv2
import mediapipe as mp
import math

# Initialize Face Mesh
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    h, w, _ = frame.shape

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            upper = face_landmarks.landmark[13]
            lower = face_landmarks.landmark[14]

            x1 = int(upper.x * w)
            y1 = int(upper.y * h)

            x2 = int(lower.x * w)
            y2 = int(lower.y * h)

            cv2.circle(frame, (x1, y1), 5, (0,255,0), -1)
            cv2.circle(frame, (x2, y2), 5, (0,255,0), -1)

            distance = math.hypot(x2-x1, y2-y1)

            cv2.putText(
                frame,
                f"Mouth Distance: {distance:.2f}",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255,255,0),
                2
            )

            if distance > 15:

                status = "OPEN"

                color = (0,0,255)

            else:

                status = "CLOSED"

                color = (0,255,0)

            cv2.putText(
                frame,
                f"Mouth : {status}",
                (20,80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2
            )

    cv2.imshow("Talking Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()