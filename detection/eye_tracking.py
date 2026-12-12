import cv2
import time
import mediapipe as mp

# Initialize Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils

# Open webcam
cap = cv2.VideoCapture(0)

# Timer for printing every 2 seconds
last_print_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            h, w, _ = frame.shape

            # -----------------------------
            # Left Eye Landmarks
            # -----------------------------
            left_corner = face_landmarks.landmark[33]
            right_corner = face_landmarks.landmark[133]
            iris = face_landmarks.landmark[468]

            # Convert normalized coordinates to pixels
            lx = int(left_corner.x * w)
            rx = int(right_corner.x * w)
            ix = int(iris.x * w)

            # -----------------------------
            # Eye Direction Calculation
            # -----------------------------
            eye_width = rx - lx

            if eye_width > 0:

                iris_ratio = (ix - lx) / eye_width

                if iris_ratio < 0.35:
                    direction = "LEFT"

                elif iris_ratio > 0.65:
                    direction = "RIGHT"

                else:
                    direction = "CENTER"

                # Display Eye Direction
                cv2.putText(
                    frame,
                    f"Eye Direction: {direction}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                # Print every 2 seconds
                current_time = time.time()

                if current_time - last_print_time >= 2:

                    print("--------------------------------")
                    print("Left Corner :", lx)
                    print("Iris        :", ix)
                    print("Right Corner:", rx)
                    print("Eye Width   :", eye_width)
                    print("Eye Ratio   :", round(iris_ratio, 2))
                    print("Direction   :", direction)

                    last_print_time = current_time

            # -----------------------------
            # Draw Face Mesh
            # -----------------------------
            mp_draw.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION
            )

    cv2.imshow("Eye Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()