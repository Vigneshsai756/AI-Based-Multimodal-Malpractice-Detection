import cv2
from ultralytics import YOLO
import os

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# COCO class IDs for cell phone and remote
PHONE_CLASSES = [67, 65]

# Create evidence folder
os.makedirs("evidence", exist_ok=True)

cap = cv2.VideoCapture(0)

phone_detected = False

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, verbose=False)

    detected = False

    if results and len(results) > 0:

        for box in results[0].boxes:

            cls = int(box.cls[0])
            confidence = float(box.conf[0])

            # Phone Detection with lower threshold (0.25)
            if cls in PHONE_CLASSES and confidence >= 0.25:

                detected = True

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Phone {confidence:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

    if detected:

        cv2.putText(
            frame,
            "PHONE DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        if not phone_detected:

            cv2.imwrite(
                "evidence/phone_detected.jpg",
                frame
            )

            phone_detected = True

    else:
        phone_detected = False

    cv2.imshow("Phone Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()