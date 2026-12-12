import cv2
import mediapipe as mp
import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

if project_root not in sys.path:
    sys.path.insert(0, project_root)


from utils.pose_utils import get_head_pose, get_head_direction

# Initialize Face Mesh
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            # Draw Face Mesh
            mp_draw.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION
            )

            # ----------------------------
            # Head Pose Estimation
            # ----------------------------

            pose = get_head_pose(face_landmarks, frame.shape)

            if pose is not None:

                pitch, yaw, roll = pose

                direction = get_head_direction(pitch, yaw)

                # Display Direction
                cv2.putText(
                    frame,
                    f"Head Pose : {direction}",
                    (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,0),
                    2
                )

                # Display Angles
                cv2.putText(
                    frame,
                    f"Pitch : {pitch:.2f}",
                    (20,80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255,255,0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Yaw : {yaw:.2f}",
                    (20,110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255,255,0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Roll : {roll:.2f}",
                    (20,140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255,255,0),
                    2
                )

    cv2.imshow("Head Pose Estimation", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()